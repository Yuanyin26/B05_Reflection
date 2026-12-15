"""Independent scores, stored response attribution and per-query graph replay. No model calls."""
import argparse
import csv
import json
import math
from pathlib import Path
from collections import Counter

from ablation import HERE, ROOT, WIDTH, GraphSession, read, sha, sources, trace, trial_file, write_json
from audit import (check_arm, check_case, close, EPS, independent_score, improve_assignment,
                   load_case, require)
from verify_adaptive_run import verify_runtime_evidence

MODES = "BECD"


def location(out, arm):
    return (out / "no-probes", "C") if arm == "E" else (out, arm)


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_graph(out, case, result, adapter, task):
    graph = result["knowledge_graph"]
    db = out / "history" / (str(case["wave"]) + ".db")
    require(db.is_file(), "No graph snapshot")
    session = GraphSession(db, adapter.namespace, task)
    require(graph["enabled"] and graph["task"] == session.fingerprint, "Wrong task graph")
    expected = []
    for query in graph["queries"]:
        records = session.query(query["focus"], query["step"], automatic=query["automatic"])
        if query["automatic"]:
            for call in result["model_calls"]:
                payload = json.loads(call["messages"][-1]["content"])
                require(payload["graph_evidence"] == records, "Automatic evidence not shown")
        else:
            expected.append(records)
    received = [t["result"]["observations"]["records"] for t in result["verification_history"]
                if t["request"]["name"] == "query_knowledge" and t["status"] == "succeeded"]
    require(expected == received and session.log["queries"] == graph["queries"], "Unexpected graph contents")
    require(list(session.visible.values()) == graph["evidence"], "Graph evidence mismatch")


def controls(row, fixed, task, check):
    """Retain all three greedy scores and six additional numerical passes, separate from model tools."""
    row["greedy"] = {}
    ref = fixed["baseline_reference"]
    if ref:
        for greedy in ref["greedy_candidates"]:
            value = check(greedy["solution"])
            require(close(value, greedy["objective_value"]), "Invalid greedy score")
            row["greedy"][greedy["order"]] = value
        require(close(max(row["greedy"].values()), ref["before_refinement"]), "Greedy selection")
    if row["upper"] is None:
        return
    row["total_v"] = math.fsum(task.v)
    row["continuation"] = []
    result = fixed["initial"]["results"]
    for step in range(3):
        result, info = improve_assignment(task, result, "relocate_then_swap", passes=2)
        value = check({"results": result})
        require(close(value, info["score_after"]), "Search result differs")
        if step == 0 and row["search_control"]:
            require(close(value, row["search_control"]["f"]), "Search not reproducible")
        row["continuation"].append({"f": value, "score": value / row["upper"], "results": result,
                                     "neighbors": info["candidate_evaluations"], "passes": info["completed_passes"]})
        if value <= info["score_before"] + EPS:
            break
    row["fixed"] = row["continuation"][-1]["score"]


def first_choice(row, result, check):
    # Strict first API call, no repair, no feedback. Never count this prefix as another paid run.
    call = result["model_calls"][0]
    selection = result["initial_solution"]
    value = row["f0"]
    pool = {"trial:" + x["solution_id"][:16]: x["solution"] for x in result["evaluation_history"]}
    for receipt in call.get("receipts", []):
        for candidate in receipt["candidates"]:
            proposed = pool[candidate["id"]]
            actual = check(proposed)
            if actual > value + EPS:
                value, selection = actual, proposed
    row["first"] = {"solution": selection, "score": value / row["upper"] if row["upper"] else value,
                    "f": value, "tokens": call.get("usage", {}).get("total_tokens"), "seconds": call["elapsed_seconds"],
                    "valid_response": "receipts" in call}


def interaction(row, mode, result, check):
    """Counterfactual single changes from the original baseline, not recommendations sent to the model."""
    start = result["initial_solution"]["results"]
    edits = []
    for i, (a, b) in enumerate(zip(start, result["final_solution"]["results"], strict=True)):
        if b != a:
            isolated = start.copy()
            isolated[i] = b
            score = check({"results": isolated})
            edits.append({"resource": i+1, "from": a, "to": b, "isolated": score, "delta": score - row["f0"]})
    value = check(result["final_solution"])
    return {"case": row["id"], "arm": mode, "start": row["f0"], "end": value, "gain": value-row["f0"],
            "edits": edits, "interaction": value - row["f0"] - sum(e["delta"] for e in edits)}


def verify(out, partial=False):
    plan = read(out / "design.json")
    alt = read(out / "no-probes/design.json")
    require(plan["sources"] == sources(), "Source mismatch")
    require(plan["driver_sha"] == sha((HERE / "ablation.py").read_bytes()), "Frozen driver mismatch")
    require(alt["driver_sha"] == sha((HERE / "no_probes.py").read_bytes()), "Frozen auxiliary driver mismatch")
    require(alt["paired_design_sha"] == sha((out / "design.json").read_bytes()), "Unrelated experiment")
    base = plan["configurations"]["C"]
    require(plan["configurations"]["B"] == base and base["budget"]["active_verification"]
            and not base["budget"]["knowledge_graph"] and base["generation"]["temperature"] == 0,
            "Nonidentical control or generation")
    for key, value, data in [("knowledge_graph", True, plan["configurations"]["D"]),
                             ("active_verification", False, alt["configuration"])]:
        require(data == {**base, "budget": {**base["budget"], key: value}}, "Uncontrolled factors")
    require(plan["width"] == WIDTH and len({c["id"] for c in plan["cases"]}) == len(plan["cases"]), "Case manifest")
    result_rows, calls, trials, candidates, interactions = [], [], [], [], []
    ledger = Counter()
    for idx, case in enumerate(plan["cases"]):
        require(case["wave"] == idx // WIDTH, "Graph wave order")
        row, doc, check, fixed = check_case(out, case, False)
        adapter, task, constraints, _, _ = load_case(out, case)
        row.update(wave=case["wave"], source=case["source"], prep_seconds=case["prep_seconds"])
        controls(row, fixed, task, check)
        for mode in MODES:
            directory, arm = location(out, mode)
            path = trial_file(directory, case, arm)
            if partial and not path.exists():
                continue
            result = trace(path)
            conf = alt["configuration"] if mode == "E" else plan["configurations"][mode]
            require(result["configuration"] == conf, "Wrong trial configuration")
            verify_runtime_evidence(result)
            rec = check_arm(directory, conf, case, row, doc, check, fixed, arm, replay=True)
            if mode == "D":
                validate_graph(out, case, result, adapter, task)
            else:
                require(not result.get("knowledge_graph", {}).get("enabled"), "Unexpected graph")
            if mode == "E":
                require(not rec["tools"] and all(not json.loads(c["messages"][-1]["content"]).get("tools")
                                                for c in result["model_calls"]), "Tools enabled in E")
            if mode == "B":
                first_choice(row, result, check)
            graph = result.get("knowledge_graph", {})
            if row["upper"] is not None and rec["f"] > row["f0"] + EPS:
                interactions.append(interaction(row, mode, result, check))
            tool_counts = rec["tool_types"]
            usage = result["execution_statistics"]["budget"]["case_tokens"]
            require(usage["limit"] == base["budget"]["max_case_tokens"], "Token cap changed")
            ledger[(case["wave"], "BC" if mode in "BC" else mode)] += usage["known"] + usage["unreported_reserve"]
            final = result["final_solution"]
            require(not adapter.check_constraints(task, final, constraints), "Invalid terminal solution")
            rec.update(tokens_in=0, tokens_out=0, unreported_reserve=usage["unreported_reserve"],
                       graph_statuses=dict(Counter(t.get("status", t["kind"]) for t in graph.get("evidence", []))),
                       graph_records=len(graph.get("evidence", [])), graph_citations=len(graph.get("cited", [])),
                       graph_queries=tool_counts.get("query_knowledge", 0), graph_errors=len(graph.get("errors", [])),
                       terminal=any(c.get("budget_final") for c in result["model_calls"]),
                       improved=rec["f"] > row["f0"] + EPS,
                       correct_rounds=sum("error" not in r for r in result["reflection_history"]),
                       accepted=sum(bool(r.get("accepted")) for r in result["reflection_history"]),
                       curve=[r["score_after"] for r in result["reflection_history"]],
                       file=path.relative_to(out).as_posix())
            for n, call in enumerate(result["model_calls"], 1):
                usage = call.get("usage", {})
                rec["tokens_in"] += usage.get("prompt_tokens") or 0
                rec["tokens_out"] += usage.get("completion_tokens") or 0
                calls.append(dict(case=row["id"], arm=mode, call=n, stage=call["stage"], round=call["round"],
                                  step=call.get("step"), status=call["status"], seconds=call["elapsed_seconds"],
                                  prompt=usage.get("prompt_tokens"), completion=usage.get("completion_tokens"),
                                  total=usage.get("total_tokens"), reserve=call["token_reserve"],
                                  error=call.get("protocol_error", call.get("error", "")), file=rec["file"]))
            for ev in result["evaluation_history"]:
                candidates.append(dict(case=row["id"], arm=mode, evaluation=ev["id"], solution_id=ev["solution_id"],
                                       score=ev["score"], f=ev["metrics"].get("objective_value", ev["score"]),
                                       initial=ev["solution"] == fixed["initial"], final=ev["solution"] == final))
            row[mode] = rec
            trials.append({"case": row["id"], "group": row["group"], "wave": row["wave"], "arm": mode,
                           **{k: row[k] for k in ["f0", "score0", "upper", "optimum", "min_edits"]},
                           **{k: v for k, v in rec.items() if not isinstance(v, (list, dict))},
                           "errors": json.dumps(rec["errors"], ensure_ascii=False), "delta": rec["score"] - row["score0"]})
        row["complete"] = all(row.get(m, {}).get("status") == "succeeded" for m in MODES)
        result_rows.append(row)
        print(row["id"], "".join(m for m in MODES if m in row), flush=True)
    require(max(ledger.values()) <= base["budget"]["max_batch_tokens"], "Batch cap exceeded")
    if not partial:
        for root, arms in ((out, "BCD"), (out / "no-probes", "C")):
            paths = {trial_file(root, c, m) for c in plan["cases"] for m in arms}
            require(paths == set((root / "runs").glob("*/*.json.gz")), "Incomplete or extra trial")
        for name, records in (("calls", calls), ("trials", trials), ("evaluations", candidates)):
            save_csv(out / (name + ".csv"), records)
        write_json(out / "batches.json", {str(key): value for key, value in ledger.items()}, out)
        write_json(out / "interactions.json", interactions, out)
    write_json(out / ("progress.json" if partial else "audit.json"), result_rows, out)
    print(len(trials), "verified trials", len(calls), "calls", len(candidates), "unique evaluations within trials")
    return result_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    verify(args.root.resolve(), args.partial)
