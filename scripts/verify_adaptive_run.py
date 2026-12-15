"""Independently score saved allocations/expressions and evaluate held-out tests."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import sys
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b05_reflection.adaptive_runner import render_report
from b05_reflection.dispatch import dispatch
from b05_reflection.io import unique_object
from b05_reflection.matrix_input import MatrixInput
from b05_reflection.scenarios import REMATCH_SCENARIO_SETS


def independent_upper(document, certificate):
    """Different precision/log decomposition; exact rational fallback bounds."""
    problem = document.get("problem", document)
    rows, values = problem["P"], problem["v"]
    certain = {j for j, v in enumerate(values) if v > 0 and any(row[j] == 1 for row in rows)}
    if certificate["certain_targets"] != [j + 1 for j in sorted(certain)]:
        raise ValueError("Incorrect bound partition")
    rational_values = [Fraction(str(v)) for v in values]
    union = sum((max(v * Fraction(str(p)) for v, p in zip(rational_values, row)) for row in rows), Fraction(0))
    target_cap = sum((v * (1 - math.prod((1 - Fraction(str(row[j])) for row in rows), start=Fraction(1)))
                      for j, v in enumerate(rational_values)), Fraction(0))
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = 105, ROUND_CEILING
        down = ctx.copy()
        down.rounding = ROUND_FLOOR
        zero, one = Decimal(0), Decimal(1)
        decimal_values = [Decimal(str(v)) for v in values]
        weights = [Decimal(w) for w in certificate["weights"]]
        if len(weights) != len(values):
            raise ValueError("Invalid bound witness size")
        constant = zero
        for j, v in enumerate(decimal_values):
            if j in certain:
                constant = ctx.add(constant, v)
            elif v > 0:
                w = weights[j]
                if not w.is_finite() or w <= 0:
                    raise ValueError("Invalid positive bound witness")
                log_ratio_upper = ctx.next_plus(ctx.ln(ctx.divide(w, v)))
                constant = ctx.add(constant, ctx.add(ctx.subtract(v, w), ctx.multiply(w, log_ratio_upper)))
        linear, cache = zero, {zero: zero}
        for row in rows:
            best = zero
            for j, literal in enumerate(row):
                if j in certain or decimal_values[j] == 0:
                    continue
                p = Decimal(str(literal))
                if p not in cache:
                    cache[p] = ctx.minus(ctx.next_minus(ctx.ln(down.subtract(one, p))))
                best = max(best, ctx.multiply(weights[j], cache[p]))
            linear = ctx.add(linear, best)
        upper_fraction = Fraction.from_float(certificate["upper_bound"])
        bound = min(sum(rational_values), union, target_cap, Fraction(ctx.add(constant, linear)))
        if upper_fraction < bound:
            raise ValueError("Saved upper bound is below independently recomputed witness")
    return float(upper_fraction)


def independent_score(document, solution, *, holdout=False):
    if document.get("task_type") is None and document.get("scenario_set_id") in REMATCH_SCENARIO_SETS:
        if __package__:
            from .verify_beacon import checker
        else:
            from verify_beacon import checker
        return checker(document, solve=False)(solution)
    if "P" in document or document.get("task_type") == "scheduling":
        problem = document.get("problem", document)
        matrix, values = problem["P"], problem["v"]
        results = solution["results"]
        if set(solution) != {"results"} or not isinstance(results, list) or len(results) != len(matrix) or any(type(j) is not int or not 1 <= j <= len(values) for j in results):
            raise ValueError("Invalid allocation")
        constraints = document.get("constraints", {})
        if not isinstance(constraints, dict) or set(constraints) - {"one_target_per_resource", "identifier_base", "fixed_assignments"}:
            raise ValueError("Unsupported hard constraints")
        if constraints.get("one_target_per_resource", True) is not True or constraints.get("identifier_base", 1) != 1:
            raise ValueError("Unsupported scheduling constraints")
        fixed = constraints.get("fixed_assignments", {})
        if not isinstance(fixed, dict):
            raise ValueError("Invalid fixed assignments")
        for resource, target in fixed.items():
            if (not str(resource).isdigit() or not 1 <= int(resource) <= len(matrix)
                    or type(target) is not int or not 1 <= target <= len(values)):
                raise ValueError("Invalid fixed assignment constraint")
            if results[int(resource) - 1] != target:
                raise ValueError("Fixed assignment constraint violated")
        return math.fsum(value * (1 - math.prod(1 - matrix[i][j] for i, target in enumerate(results) if target == j + 1)) for j, value in enumerate(values))
    if set(solution) != {"expression"}:
        raise ValueError("Invalid expression solution")
    expression = solution["expression"]
    if not isinstance(expression, str) or not 0 < len(expression) <= 2000:
        raise ValueError("Invalid expression length")
    tree = ast.parse(expression, mode="eval")
    allowed = (ast.Expression, ast.Constant, ast.Name, ast.Load, ast.BinOp, ast.UnaryOp, ast.BoolOp,
               ast.Compare, ast.IfExp, ast.Call, ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Lt, ast.LtE, ast.Gt,
               ast.GtE, ast.Eq, ast.NotEq)
    nodes = list(ast.walk(tree))
    if len(nodes) > 100 or any(not isinstance(node, allowed) for node in nodes):
        raise ValueError("Unsupported expression syntax")
    functions = {"abs": abs, "min": min, "max": max}
    for node in nodes:
        if isinstance(node, ast.Name) and node.id not in document["variables"] and node.id not in functions:
            raise ValueError("Unknown expression name")
        if isinstance(node, ast.Constant) and (type(node.value) not in (int, float, bool) or abs(node.value) > 1e9):
            raise ValueError("Unsupported constant")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in functions or node.keywords or not 1 <= len(node.args) <= 8):
            raise ValueError("Unsupported call")
    # Independent from the production AST interpreter; only the audited expression is compiled.
    code = compile(tree, "<verified-expression>", "eval")
    tests = document.get("holdout_tests", []) if holdout else document["tests"]
    if not tests:
        return None
    passed = 0
    for test in tests:
        try:
            actual = eval(code, {"__builtins__": {}, **functions}, dict(test["inputs"]))
            expected = test["expected"]
            finite = type(actual) in (int, float, bool) and math.isfinite(actual)
            matched = (type(actual) is bool and actual == expected) if type(expected) is bool else type(actual) is not bool and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
            passed += bool(finite and matched)
        except (ArithmeticError, ValueError, TypeError, KeyError):
            pass
    return passed / len(tests)


def verify_acceptance_policy(document, before, after):
    if "P" not in document and document.get("task_type") != "scheduling":
        return
    configuration = document.get("evaluation_config", {})
    if not isinstance(configuration, dict) or set(configuration) - {"max_probability_drop"}:
        raise ValueError("Unsupported scheduling evaluation configuration")
    guard = configuration.get("max_probability_drop")
    if guard is None:
        return
    if type(guard) not in (int, float) or not 0 <= guard <= 1:
        raise ValueError("Invalid max_probability_drop")
    problem = document.get("problem", document)
    for j in range(len(problem["v"])):
        probabilities = [1 - math.prod(1 - row[j] for i, row in enumerate(problem["P"])
                                       if solution["results"][i] == j + 1) for solution in (before, after)]
        if probabilities[0] - probabilities[1] > guard + 1e-12:
            raise ValueError("Accepted candidate violates max_probability_drop")


def verify_agent_commits(result, document):
    registry = {item["id"]: item for item in result["candidate_registry"]}
    events = result["decision_history"]
    calls = result["model_calls"]
    evaluations = {item["id"]: item for item in result["evaluation_history"]}
    executed_tools = {tool["id"]: tool for event in events for step in event["steps"] for tool in step["tools"]}
    for item in registry.values():
        value = evaluations.get(item["evaluation"]["id"])
        if value is None or value["solution"] != item["solution"]:
            raise ValueError("Candidate registry differs from actual evaluation history")
        if item["origin"].startswith("tool:"):
            tool = executed_tools.get(item["origin"])
            if tool is None or item["id"] not in tool["candidate_ids"] or item["solution"] not in tool.get("result", {}).get("candidates", []):
                raise ValueError("Candidate registry is not grounded in its declared tool result")
    for event in events:
        for step in event["steps"]:
            index = step["model_call_index"]
            if type(index) is not int or not 0 <= index < len(calls):
                raise ValueError("Invalid decision call reference")
            call = calls[index]
            if (call["status"] != "succeeded" or "protocol_error" in call or call["round"] != event["round"]
                    or not call["stage"].startswith(event["phase"])):
                raise ValueError("Decision refers to an unsuccessful call or a different phase")
            raw = json.loads(call["response_text"], object_pairs_hook=unique_object)
            if raw != step["plan"]:
                if not calls[step["model_call_index"]].get("format_normalized"):
                    raise ValueError("Executed decision differs from raw model response")
                for request in raw.get("verification_requests", []):
                    for field in ("purpose", "base_candidate_id"):
                        if field not in request and field in request.get("arguments", {}):
                            request[field] = request["arguments"].pop(field)
                if raw != step["plan"]:
                    raise ValueError("Normalization changed a decision or action")
            if [t["request"] for t in step["tools"]] != raw["verification_requests"]:
                raise ValueError("Executed tools differ from the model's request")
            for tool in step["tools"]:
                if tool["request"]["name"] == "dispatch_by_keys":
                    if event["phase"] != "baseline":
                        raise ValueError("Initial construction entered reflection")
                    if tool["status"] == "succeeded":
                        task = MatrixInput.from_json(json.dumps(document.get("problem", document)))
                        replay = dispatch(task, document.get("constraints", {}), tool["request"]["arguments"])
                        if tool["result"]["candidates"] != [replay]:
                            raise ValueError("Initial batch result differs from replaying the model's rule")
        if event["committed"]:
            if event["selected_by"] != "llm" or not event["steps"]:
                raise ValueError("Commit lacks model decision provenance")
            plan = event["steps"][-1]["plan"]
            if plan["decision"] != "commit":
                raise ValueError("A non-commit response was applied")
            selection = plan["selection"]
            if event["selected_candidate_id"] != selection["candidate_id"]:
                raise ValueError("Recorded candidate ID differs from the model selection")
            if selection["candidate_id"] is not None:
                if selection["candidate_id"] not in registry:
                    raise ValueError("Committed candidate ID is absent from registry")
                selected = registry[selection["candidate_id"]]["solution"]
            else:
                selected = selection["solution"]
            if event["solution"] != selected:
                raise ValueError("Runtime substituted a solution the model did not choose")
    if result["initial_source"] == "agent_commit":
        first = result["initial_decision"]
        if (not events or first != events[0] or first["phase"] != "baseline" or first["round"] != 0
                or not first["committed"] or first["solution"] != result["initial_solution"]):
            raise ValueError("Initial solution has no matching model commitment")
        if result["adapter"] == "pv_assignment.v1":
            source = executed_tools.get(first["candidate_origin"])
            if first["selected_candidate_id"] is not None and (source is None or not source["id"].startswith("tool:0:")
                    or first["selected_candidate_id"] not in source["candidate_ids"]):
                raise ValueError("Initial decision cites a candidate outside the baseline")
            reference = result["baseline_reference"]
            if reference.get("construction_request") != (source["request"] if source else None):
                raise ValueError("Reflection received a different initial construction rule")
            for call in calls:
                payload = json.loads(call["messages"][-1]["content"])
                if call["stage"].startswith("baseline"):
                    if (payload["baseline_solution"] is not None or payload["graph_evidence"]
                            or "query_knowledge" in payload["tools"] or payload["baseline_reference"]):
                        raise ValueError("Baseline received a prior answer or reflection evidence")
                elif (payload["baseline_solution"] != first["solution"] or payload["baseline_reference"] != reference
                      or "dispatch_by_keys" in payload["tools"]):
                    raise ValueError("Reflection does not use the frozen agent baseline")
    elif result["initial_source"] != "provided_initial":
        raise ValueError("Unknown initial solution provenance")
    for round_ in result["reflection_history"]:
        for candidate in round_["candidates"]:
            if candidate["selected_by"] != "llm" or candidate["solution"] != round_["decision_event"]["solution"]:
                raise ValueError("Unselected candidate entered reflection acceptance")




def verify_runtime_evidence(result):
    """Cross-check the trace of new graph-enabled and token-limited submissions."""
    graph = result.get("knowledge_graph", {})
    if graph.get("enabled"):
        if graph["namespace"] != result["adapter"]:
            raise ValueError("Knowledge namespace does not match task")
        records = {item["id"]: item for item in graph["evidence"]}
        if any(not item["sources"] for item in records.values()):
            raise ValueError("Missing graph source")
        if {key for q in graph["queries"] for key in q["ids"]} != set(records):
            raise ValueError("Graph query and evidence records differ")
        used = set()
        for call in result["model_calls"]:
            payload = json.loads(call["messages"][-1]["content"])
            if "protocol_error" in call or call["status"] != "succeeded":
                continue
            answer = json.loads(call["response_text"])
            model = answer if "goal" in answer else answer.get("model_revision") or {}
            for h in model.get("relations", []) + model.get("evaluation_criteria", []) + answer.get("hypotheses", []):
                for key in h["evidence_ids"]:
                    if key.startswith("graph:"):
                        if key not in records or key not in payload["available_evidence_ids"]:
                            raise ValueError("Unknown graph citation")
                        used.add(key)
        if sorted(used) != graph["cited"]:
            raise ValueError("Graph citations differ from model responses")
    budget = result["execution_statistics"]["budget"].get("case_tokens")
    if budget is not None:
        known = unknown = unreported = 0
        for call in result["model_calls"]:
            reserve = call["token_reserve"]
            if budget["limit"] is not None and known + unreported + reserve > budget["limit"]:
                raise ValueError("Call admitted above case token budget")
            usage = call.get("usage", {})
            total = usage.get("total_tokens")
            if total is None and all(type(usage.get(k)) is int for k in ("prompt_tokens", "completion_tokens")):
                total = usage["prompt_tokens"] + usage["completion_tokens"]
            if type(total) is int and total > 0:
                known += total
            else:
                unknown += 1
                unreported += reserve
        if (known, unknown, unreported) != (budget["known"], budget["unknown_calls"], budget["unreported_reserve"]):
            raise ValueError("Incorrect token ledger")


def case_name(value):
    if (not isinstance(value, str) or not value or "\\" in value or ":" in value
            or PurePosixPath(value).is_absolute() or ".." in PurePosixPath(value).parts
            or PurePosixPath(value).as_posix() != value or not value.endswith(".json")):
        raise ValueError("Case names must be canonical relative JSON paths")
    return value


def check_coverage(root, source, report, expected_cases):
    plans = []
    if expected_cases is not None:
        plans.append(list(expected_cases))
    for filename in ("run_manifest.json", "provenance/manifest.json"):
        path = root / filename
        if path.exists():
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if "planned_cases" in manifest:
                plans.append([item["file"] if isinstance(item, dict) else item for item in manifest["planned_cases"]])
    if not plans:
        base = source if source is not None else root / "inputs"
        plans.append([path.relative_to(base).as_posix() for path in sorted(base.rglob("*.json"))])
    for plan in plans:
        for name in plan:
            case_name(name)
        if not plan or len(plan) != len(set(plan)):
            raise ValueError("Expected case list is empty or contains duplicates")
        if set(plan) != set(plans[0]):
            raise ValueError("Expected case list conflicts with frozen run manifest")
    cases = report["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("Report contains no cases")
    names = [case_name(case["file"]) for case in cases]
    if len(names) != len(set(names)):
        raise ValueError("Report contains duplicate cases")
    missing, extra = set(plans[0]) - set(names), set(names) - set(plans[0])
    if missing or extra:
        raise ValueError(f"Case coverage mismatch; missing={sorted(missing)}, unexpected={sorted(extra)}")
    return plans[0]


def verify(root: Path, source: Path | None = None, *, expected_cases=None, answers_root=None):
    root = Path(root).resolve()
    answers = Path(answers_root).resolve() if answers_root is not None else root
    source = Path(source).resolve() if source is not None else None
    report = json.loads((root / "adaptive_report.json").read_text(encoding="utf-8"))
    records, errors = [], []
    planned = []
    try:
        planned = check_coverage(root, source, report, expected_cases)
        if answers_root is not None:
            folders = ["norethink", "rethink"] if report.get("reflection_enabled", True) else ["norethink"]
            expected = {f"{folder}/{c['file']}" for folder in folders for c in report["cases"]
                        if c.get("adapter") == "pv_assignment.v1"}
            actual = {p.relative_to(answers).as_posix() for p in answers.rglob("*") if p.is_file()}
            if expected != actual:
                raise ValueError("Unexpected or missing files in the evaluation output")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        errors.append({"file": None, "error": str(exc)})
    for case in report["cases"]:
        row = {"file": case["file"], "passed": False}
        try:
            name = case_name(case["file"])
            for directory in (root / "inputs", root / "baseline", root / "reflection", root / "traces", source):
                if directory is not None and not (directory / name).resolve().is_relative_to(directory.resolve()):
                    raise ValueError("Case path resolves outside its input/output directory")
            result = case["result"]
            verify_runtime_evidence(result)
            raw = (root / "inputs" / case["file"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != case["input_sha256"]:
                raise ValueError("Input snapshot hash mismatch")
            if source is not None and raw != (source / case["file"]).read_bytes():
                raise ValueError("Input differs from original source")
            document = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_object)
            if report.get("decision_agent") == "observe_query_commit.v1":
                verify_agent_commits(result, document)
            certificate = result.get("upper_bound_certificate")
            upper = independent_upper(document, certificate) if certificate else None
            scores = []
            final_directory = "reflection" if report.get("reflection_enabled", True) else "baseline"
            if not report.get("reflection_enabled", True) and result["reflection_history"]:
                raise ValueError("Reflection ran despite being disabled")
            for directory, key, expected in (("baseline", "initial_solution", result.get("initial_value", result["initial_score"])), (final_directory, "final_solution", result.get("final_value", result["final_score"]))):
                solution = json.loads((root / directory / case["file"]).read_text(encoding="utf-8"))
                if solution != result[key]:
                    raise ValueError("Saved solution differs from report")
                if result["adapter"] == "pv_assignment.v1":
                    folder = "norethink" if directory == "baseline" else "rethink"
                    path = answers / folder / name
                    if not path.resolve().is_relative_to(answers):
                        raise ValueError("Answer escapes its output directory")
                    answer = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
                    independent_score(document, answer)
                    if answer != solution:
                        raise ValueError("Published answer differs from the verified allocation")
                actual = independent_score(document, solution)
                if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-7):
                    raise ValueError("Independent score differs from report")
                scores.append(actual)
            if scores[1] < scores[0] - 1e-7:
                raise ValueError("Final solution degraded")
            for item in result["evaluation_history"]:
                actual = independent_score(document, item["solution"])
                recorded_value = item["metrics"].get("objective_value", item["score"])
                if not math.isclose(actual, recorded_value, rel_tol=1e-12, abs_tol=1e-7):
                    raise ValueError("Recorded environment evaluation is incorrect")
                if upper is not None:
                    ratio = actual / upper if upper else 1.0
                    if item["metrics"]["upper_bound"] != upper or not math.isclose(item["score"], ratio, abs_tol=1e-12):
                        raise ValueError("Candidate normalization changed the fixed upper bound")
                    if not math.isclose(item["metrics"]["gap_upper"], upper - actual, abs_tol=1e-7):
                        raise ValueError("Incorrect upper-bound gap")
            committed = result["initial_solution"]
            for round_ in result["reflection_history"]:
                if round_["before_solution"] != committed:
                    raise ValueError("Reflection history does not continue the committed solution")
                before = independent_score(document, round_["before_solution"])
                for candidate in round_["candidates"]:
                    after = independent_score(document, candidate["solution"])
                    if candidate.get("accepted"):
                        verify_acceptance_policy(document, committed, candidate["solution"])
                        if after <= before + 1e-9 or not candidate["assessment"]["verified"] or candidate["assessment"]["verdict"] != "improved":
                            raise ValueError("Accepted candidate lacks verified improvement")
                        before = after
                        committed = candidate["solution"]
                if "after_solution" in round_ and round_["after_solution"] != committed:
                    raise ValueError("Reflection applied an unaccepted solution")
            if result["final_solution"] != committed:
                raise ValueError("Final solution differs from accepted commit history")
            stats = result["execution_statistics"]
            trace = json.loads((root / "traces" / case["file"]).read_text(encoding="utf-8"))
            if trace["calls"] != result["model_calls"] or len(trace["calls"]) != stats["llm_calls"]:
                raise ValueError("Model call trace mismatch")
            if len(result["verification_history"]) != stats["tool_calls"]:
                raise ValueError("Tool count mismatch")
            for kind, used in stats["budget"]["used"].items():
                if used > stats["budget"]["limits"][kind]:
                    raise ValueError("Task budget exceeded")
            for memory in result["memory_written"]:
                if memory["proof_status"] != "unproven_generalization":
                    raise ValueError("Unproven memory was promoted to a theorem")
            row.update({"passed": True, "initial_value": scores[0], "final_value": scores[1],
                        "initial_score": result["initial_score"], "final_score": result["final_score"], "upper_bound": upper})
            if document.get("holdout_tests"):
                row["holdout_initial"] = independent_score(document, result["initial_solution"], holdout=True)
                row["holdout_final"] = independent_score(document, result["final_solution"], holdout=True)
                row["holdout_scope"] = "Offline tests excluded from adapter task, prompts and candidate selection; finite examples, not a universal proof."
            if "numeric_control" in case:
                actual = independent_score(document, case["numeric_control"]["solution"])
                if not math.isclose(actual, case["numeric_control"]["score"], rel_tol=1e-12, abs_tol=1e-7):
                    raise ValueError("Numeric control score mismatch")
                row["numeric_control"] = actual
        except (ValueError, KeyError, TypeError, OSError, SyntaxError) as exc:
            row["error"] = str(exc)
            errors.append({"file": case["file"], "error": str(exc)})
        records.append(row)
    verification = {"passed": bool(records) and not errors, "checked_cases": len(records), "expected_cases": planned,
                    "records": records, "errors": errors,
                    "scope": "Recomputed task metrics, hard constraints, candidate acceptance, case coverage, snapshots, call budgets and offline holdouts; does not certify causal explanations or generalization."}
    (root / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["verification"] = verification
    (root / "adaptive_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_report(report, root / "report.html")
    return verification


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--answers-root", type=Path, help="Clean --test output when root is a separate --audit-dir")
    parser.add_argument("--cases", nargs="+", help="Expected relative JSON paths for an intentional subset")
    args = parser.parse_args()
    result = verify(args.root, args.data_root, expected_cases=args.cases, answers_root=args.answers_root)
    print(json.dumps({key: result[key] for key in ("passed", "checked_cases", "errors")}, ensure_ascii=False))
    raise SystemExit(not result["passed"])
