"""Offline attribution audit. Fails closed on missing cases or inconsistent results."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
import json
import math
import sys
from pathlib import Path

from run import ROOT, HERE, DATA, read, sha, load_case, sources
from generate import exact, distance

sys.path.insert(0, str(ROOT / "scripts"))
from verify_beacon import checker
from verify_adaptive_run import independent_score, independent_upper, verify_agent_commits
from analyze_actions_stress import audit_tool
from b05_reflection.baseline import build_baseline
from b05_reflection.scheduling import improve_assignment
from b05_reflection.reflection.adaptive.evaluation import identity
from b05_reflection.reflection.adaptive.protocol import validate

ARMS = "ABC"
EPS = 1e-9


def require(ok, label):
    if not ok:
        raise ValueError(label)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-9)


def replay_tools(result, problem):
    """Replay successful assignment operations and finite differences using the original matrix."""
    require(__debug__, "The independent tool checker requires Python assertions")
    registry = {x["id"]: x for x in result.get("candidate_registry", [])}
    observed = {item["id"]: item for item in result["verification_history"]}
    require(len(observed) == len(result["verification_history"]), "Duplicate tool ID")
    context = []
    if result["arm"] in ("C", "D"):
        bases = {s["round"]: s["before_solution"] for s in result["reflection_history"]}
        for event in result["decision_history"]:
            for action in event["steps"]:
                for t in action["tools"]:
                    key = t["request"].get("base_candidate_id")
                    base = registry[key]["solution"] if key else bases[event["round"]]
                    context.append((t, base))
    else:
        itr = iter(result["verification_history"])
        for call in result["model_calls"]:
            payload = json.loads(call["messages"][-1]["content"])
            current = payload["current_solution"]
            if "changes_from_baseline" in current:
                start = result["initial_solution"]["results"]
                edits = current["changes_from_baseline"]
                current = {"results": [edits.get(str(i), j) for i, j in enumerate(start, 1)]}
            for item in call.get("receipts", []):
                key = item["request"]["base_candidate_id"]
                base = payload["visible_candidates"][key] if key else current
                context.append(({**next(itr), "candidate_ids": []}, base))
    require([t["id"] for t, _ in context] == list(observed), "Incomplete tool provenance")
    for t, base in context:
        require(all(t[k] == v for k, v in observed[t["id"]].items()), "Altered tool record")
        if t["status"] == "succeeded":
            audit_tool(t, base, problem, registry, True, Counter(), set())


def verify_control(result, base, compact):
    requests, last = [], []
    evaluated = {"trial:" + t["solution_id"][:16]: t for t in result["evaluation_history"]}
    best, visible = result["evaluation_history"][0], {}
    for call in result["model_calls"]:
        content = json.loads(call["messages"][-1]["content"])
        require("history" not in content and "working_memory" not in content and "task_model" not in content,
                "Unexpected memory")
        if result["arm"] == "A":
            expected = {"changes_from_baseline": {}} if compact else base
            require("last_feedback" not in content and content["current_solution"] == expected and
                    not content["visible_candidates"], "Independent arm saw trial information")
        else:
            require(content.get("last_feedback", []) == last, "B did not get exactly its last batch")
            require(content["visible_candidates"] == visible, "B saw extra or missing candidates")
            current = best["solution"]
            if compact:
                current = {"changes_from_baseline": {str(i): b for i, (a, b) in
                           enumerate(zip(base["results"], current["results"]), 1) if a != b}}
            require(content["current_solution"] == current, "B did not start at its incumbent")
        require(close(content["evaluation"]["score"],
                      best["score"] if result["arm"] == "B" else result["initial_score"]), "Stale score")
        if "receipts" in call:
            raw = json.loads(call["response_text"])
            validate(raw, content["response_schema"])
            last = call["receipts"]
            require(raw["requests"] == [v["request"] for v in last], "Model control decision was changed")
            requests.extend(raw["requests"])
            visible = {}
            for receipt in last:
                for candidate in receipt["candidates"]:
                    trial = evaluated[candidate["id"]]
                    require(close(candidate["score"], trial["score"]), "Inconsistent tool feedback")
                    visible[candidate["id"]] = trial["solution"]
                    if trial["score"] > best["score"]:
                        best = trial
    require(requests == [x["request"] for x in result["verification_history"]], "Missing or invented trial")


def check_case(out, case, window):
    doc = read(out / "inputs" / (case["id"] + ".json"))
    adapter, task, constraints, config, fixed = load_case(out, case)
    fstar = upper = continuation = None
    if case["group"] == "beacon":
        check, fstar, witness = checker(doc)
        require(adapter.evaluate(task, witness, {})["score"] == fstar, "Beacon witness")
    else:
        def check(solution):
            return independent_score(doc, solution)
    if fixed["upper"]:
        upper = independent_upper(doc, fixed["upper"])
        if "initial_solution" not in doc:
            require(build_baseline(task, constraints)[0] == fixed["initial"], "Deterministic baseline drift")
            # Diagnostic only. Never part of the three model runs; no search output is fed back.
            result, info = improve_assignment(task, fixed["initial"]["results"], "relocate_then_swap", passes=2)
            continuation = {"f": check({"results": result}), "neighbors": info["candidate_evaluations"],
                            "results": result}
        if case["group"] == "stress":
            ref = read(DATA / "synthetic/greedy-stress-v1/certificates" / (case["id"] + ".json"))
            fstar = float(ref["exact_optimum"])
            require(ref["input_sha256"] == case["input_sha"] and
                    close(check(ref["attainable_witness"]), fstar), "Stress witness")
        elif case["group"] == "extra":
            ref = read(DATA / "synthetic/reflection-abc-v1/oracle.json")["records"][case["id"] + ".json"]
            value, witness = exact(task)
            fstar = float(value)
            k = distance(task, fixed["initial"]["results"], Fraction(ref["baseline"]), witness)
            require(value == Fraction(ref["optimum"]) and close(check(fixed["initial"]), float(Fraction(ref["baseline"])))
                    and k == ref["distance_to_improvement"] and k >= 2, "Exact synthetic oracle")
        elif case["group"] in {"adaptive", "example"}:
            fstar = float(exact(task)[0])
    if "initial_solution" in doc:
        require(fixed["initial"] == doc["initial_solution"], "Provided baseline changed")
    f0 = check(fixed["initial"])
    group = case["group"]
    if case["huge"]:
        group = "window" if window else "large"
    if group == "adaptive":
        group = "expression" if "holdout_tests" in doc else "example"
    return ({"id": case["id"], "group": group, "f0": f0, "upper": upper, "optimum": fstar,
             "search_control": continuation,
             "score0": fixed["evaluation"]["score"], "input_sha": case["input_sha"],
             "holdout0": independent_score(doc, fixed["initial"], holdout=True) if "holdout_tests" in doc else None,
             "min_edits": ref["distance_to_improvement"] if group == "extra" else None},
            doc, check, fixed)


def check_arm(out, plan, case, row, doc, check, fixed, arm, replay=False):
    path = out / "runs" / row["id"] / (arm + ".json.gz")
    raw = path.read_bytes()
    result = json.loads(gzip.decompress(raw))
    require(result["case"] == row["id"] and result["arm"] == arm and
            all(result[k] == case[k] for k in ("input_sha", "frozen_sha")), "Identity mismatch")
    require(result["configuration"] == {k: plan[k] for k in result["configuration"]}, "Unmatched settings")
    require(result["initial_solution"] == fixed["initial"] and close(result["initial_value"], row["f0"]) and
            close(result["initial_score"], row["score0"]), "Unequal baseline")
    if arm in ("C", "D"):
        verify_agent_commits(result)
        require(result["execution_statistics"]["automatic_reflection_optimizer_used"] is False,
                "Unexpected reflection optimizer")
        require(not result["memory_retrieved"], "Cross-case memory contamination")
        current = fixed["initial"]
        for step in result["reflection_history"]:
            require(step["before_solution"] == current, "Broken commitment chain")
            if step["accepted"]:
                chosen = step["decision_event"]["solution"]
                require(check(chosen) > check(current) + EPS, "Unverified acceptance")
                current = chosen
            require(step["after_solution"] == current, "Inconsistent executed revision")
        require(result["final_solution"] == current, "Unselected candidate substituted")
    else:
        verify_control(result, fixed["initial"], plan.get("projection", {}).get("rows") == 16)
    if replay and row["upper"] is not None:
        replay_tools(result, doc.get("problem", doc))
    calls = result["model_calls"]
    tools = result["verification_history"]
    evaluations = result["evaluation_history"]
    budget = result["execution_statistics"]["budget"]
    used = {"llm": len(calls), "tool": len(tools), "environment": len(evaluations)}
    require(used == budget["used"] and all(used[k] <= plan["budget"]["max_" + k + "_calls"] for k in used),
            "Invalid budget record")
    require(len(result["reflection_history"]) <= plan["budget"]["max_rounds"], "Round limit exceeded")
    for call in calls:
        payload = json.loads(call["messages"][-1]["content"])
        require(payload["baseline_solution"] == fixed["initial"], "Wrong baseline in prompt")
        require(not call.get("model") or call["model"] == plan["model"], "Wrong model")
        task = payload["task"]
        require("holdout_tests" not in task and "weights" not in task.get("quality_reference", {}),
                "Held-out results or certificate leaked")
        if row["upper"] is not None:
            given = task["problem"]
            problem = doc.get("problem", doc)
            require(given["v"] == problem["v"] and task["quality_reference"]["upper_bound"] == row["upper"],
                    "Wrong objective in prompt")
            require(payload["baseline_reference"]["greedy_candidates"] and
                    len(payload["baseline_reference"]["greedy_candidates"]) == 3, "Missing greedy references")
            if row["group"] == "large" and "matrix_view" in plan:
                p, base = problem["P"], fixed["initial"]["results"]
                rows = [1 + i * len(p) // 16 for i in range(16)]
                cols = {base[i-1] for i in rows}
                for j in range(min(16, len(problem["v"]))):
                    if len(cols) >= 16:
                        break
                    cols.add(1 + j * len(problem["v"]) // min(16, len(problem["v"])))
                expected = {str(i): {str(j): p[i-1][j-1] for j in cols} for i in rows}
                require(given.get("P_window") == expected and "P" not in given, "Runtime view mismatch")
            elif row["group"] == "window":
                p, base = problem["P"], fixed["initial"]["results"]
                count = plan["projection"]["rows"]
                ids = [i * len(p) // count + 1 for i in range(count)]
                cols = sorted({base[i-1] for i in ids})
                expected = {str(i): {str(j): p[i-1][j-1] for j in cols} for i in ids}
                require(given.get("P_window") == expected and "P" not in given, "View mismatch")
            else:
                require(given["P"] == problem["P"], "Incomplete matrix")
    values = []
    for trial in evaluations:
        value = check(trial["solution"])
        require(trial["solution_id"] == identity(trial["solution"]), "Mismatched trial hash")
        require(close(value, trial["metrics"].get("objective_value", trial["score"])), "Trial objective")
        require(close(trial["score"], value / row["upper"] if row["upper"] else value), "Trial normalization")
        if row["optimum"] is not None:
            require(value <= row["optimum"] + EPS, "Optimum exceeded")
        values.append(value)
    require(len(set(x["solution_id"] for x in evaluations)) == len(values), "Duplicate environment evaluation")
    final = check(result["final_solution"])
    require(close(final, result["final_value"]) and final >= row["f0"] - EPS and
            close(result["final_score"], final / row["upper"] if row["upper"] else final), "Incorrect final value")
    if arm not in ("C", "D"):
        require(close(final, max(values)), "Best-of-sampling missed a candidate")
    tokens = [c.get("usage", {}).get("total_tokens") for c in calls]
    return {"f": final, "score": result["final_score"], "status": result["status"],
            "termination": result["termination_reason"], "errors": result["errors"],
            "wall": result["elapsed"], "calls": len(calls), "tools": len(tools),
            "tool_types": dict(Counter(t["request"]["name"] for t in tools)),
            "tool_errors": sum(x["status"] != "succeeded" for x in tools),
            "protocol_errors": sum("protocol_error" in c for c in calls),
            "known_tokens": sum(n or 0 for n in tokens), "unknown": tokens.count(None),
            "rounds": len(result["reflection_history"]), "new": len(values)-1, "best_seen": max(values),
            "values": values, "trace_sha256": sha(raw),
            "holdout": independent_score(doc, result["final_solution"], holdout=True)
            if "holdout_tests" in doc else None}


def audit(out, window=False, replay=False, snapshot=None):
    plan = read(out / "plan.json")
    if snapshot is None:
        require(plan["sources"] == sources(), "Runtime files changed. Pass --snapshot for an archived batch.")
    else:
        # Hash-check the frozen archive, never import or execute Python from a run directory.
        snapshot = snapshot.resolve()
        require(plan["sources"], "Empty source manifest")
        for name, expected_hash in plan["sources"].items():
            path = (snapshot / name).resolve()
            require(path.is_relative_to(snapshot) and sha(path.read_bytes()) == expected_hash,
                    "Archived source mismatch: " + name)
    if window:
        script = "compact.py" if plan["projection"]["rows"] == 16 else "window.py"
        require(sha(((out if snapshot else HERE) / script).read_bytes()) == plan["projection"]["code_sha"], "Window code changed")
    ids = [c["id"] for c in plan["cases"]]
    require(ids and len(set(ids)) == len(ids), "Empty/duplicate cases")
    require(set((out / "runs").glob("*/*.json.gz")) ==
            {out / "runs" / i / (a + ".json.gz") for i in ids for a in ARMS}, "Missing or unexpected cases")
    rows = []
    for case in sorted(plan["cases"], key=lambda x: x["id"]):
        row, doc, check, fixed = check_case(out, case, window)
        for arm in ARMS:
            row[arm] = check_arm(out, plan, case, row, doc, check, fixed, arm, replay)
        row["complete"] = all(row[a]["status"] == "succeeded" for a in ARMS)
        k = row["k"] = min(row[a]["new"] for a in ARMS)
        for arm in ARMS:
            row[arm]["matched_best"] = max(row[arm]["values"][:k+1])
        rows.append(row)
    return rows


if __name__ == "__main__":
    from b05_reflection.io import write_json
    from resume import outcomes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--replay", action="store_true", help="Also recompute all assignment tool measurements")
    parser.add_argument("--snapshot", type=Path, help="Verify original runtime hashes in a saved source directory")
    args = parser.parse_args()
    for root in args.directories:
        root = root.resolve()
        data = audit(root, "projection" in read(root / "plan.json"), replay=args.replay, snapshot=args.snapshot)
        write_json(root / "audit.json", data, root)
        pending = outcomes(root)
        write_json(root / "pending.json", pending, root)
        print(root.name, len(data), "cases", sum(r["complete"] for r in data),
              "complete triples,", len(pending), "incomplete arms", flush=True)
