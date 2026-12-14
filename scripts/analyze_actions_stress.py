"""Exact offline scores, primitive replay, context retention and baseline quality."""
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from b05_reflection.adaptive_runner import load_task, render_report
from b05_reflection.baseline import build_baseline
from b05_reflection.scheduling import score_assignment
from verify_adaptive_run import verify
from verify_greedy_stress import independent_value, verify as verify_certificates


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def leaves(tree, prefix=()):
    return {path: value for key, item in tree.items() for path, value in (
        leaves(item, prefix + (key,)).items() if isinstance(item, dict) else [(prefix + (key,), item)])}


def replay(base, actions):
    result = list(base["results"])
    for action in actions:
        i = action["resource_id"] - 1
        if action["op"] == "withdraw":
            assert result[i] is not None
            result[i] = None
        else:
            assert action["op"] == "assign" and result[i] is None
            result[i] = action["target_id"]
    assert None not in result
    return {"results": result}


def baseline_quality(dataset):
    rows = []
    for path in sorted((dataset / "inputs").glob("*.json")):
        _, task, _, _, _ = load_task(load(path))
        solution, info = build_baseline(task)
        upper = float(load(dataset / "certificates" / path.name)["exact_optimum"])
        rows.append({"file": path.name, "dataset": "synthetic", "score": info["after_refinement"], "upper": upper,
                     "fraction_upper": info["after_refinement"] / upper, "certified_over_ninety_percent": info["after_refinement"] >= .9 * upper})
    best = ROOT / "data/reference"
    with ZipFile(best / "public-cases.zip") as archive:
        for bound in load(best / "optimality_bounds.json")["cases"]:
            raw = archive.read("run/inputs/" + bound["file"])
            assert hashlib.sha256(raw).hexdigest() == bound["input_sha256"]
            _, task, _, _, _ = load_task(json.loads(raw))
            solution, info = build_baseline(task)
            upper = float(bound["certified_upper"])
            rows.append({"file": bound["file"], "dataset": "public", "score": info["after_refinement"], "upper": upper,
                         "fraction_upper": info["after_refinement"] / upper, "certified_over_ninety_percent": info["after_refinement"] >= .9 * upper})
    return {"cases": rows, "verified_cases": len(rows), "qualified_cases": sum(r["certified_over_ninety_percent"] for r in rows),
            "minimum_fraction_upper": min(r["fraction_upper"] for r in rows),
            "scope": "Offline default-baseline check using input-matched existing bounds; no universal guarantee on hidden data and no optimum inputs to model."}


def audit_tool(tool, base, document, registry, normalized, ops, read_cells):
    request, returned = tool["request"], tool["result"]
    name, args = request["name"], request["arguments"]
    observations = returned.get("observations", {})
    candidates = []
    executed = None
    if name == "query_knowledge":
        assert isinstance(observations["records"], list) and not returned.get("candidates")
    elif name == "read_data":
        expected = {"P": {str(i): {str(j): document["P"][i - 1][j - 1] for j in args["target_ids"]} for i in args["resource_ids"]},
                    "v": {str(j): document["v"][j - 1] for j in args["target_ids"]}}
        assert observations["input_data"] == expected
        read_cells.update((i, j) for i in args["resource_ids"] for j in args["target_ids"])
    elif name == "evaluate_actions":
        if "assignments" in args:
            expected = {"results": list(base["results"])}
            seen = set()
            for item in args["assignments"]:
                i, j = item["resource_id"], item["target_id"]
                assert i not in seen
                seen.add(i)
                assert abs(document["P"][i - 1][j - 1] - item["expected_probability"]) <= 1e-12
                expected["results"][i - 1] = j
            executed = observations["executed_actions"]
            actual = replay(base, executed)
            assert actual == expected
            for item, receipt in zip(args["assignments"], observations["assignment_checks"], strict=True):
                i, j = item["resource_id"], item["target_id"]
                assert receipt == {"resource_id": i, "from_target": base["results"][i - 1], "target_id": j,
                                   "from_probability": document["P"][i - 1][base["results"][i - 1] - 1],
                                   "probability": document["P"][i - 1][j - 1], "target_value": document["v"][j - 1],
                                   "changed": base["results"][i - 1] != j}
        else:
            executed = args["actions"]
            actual = replay(base, executed)
        ops.update(item["op"] for item in executed)
        candidates = [actual]
    elif name == "evaluate_candidate":
        candidates = [args["solution"]]
    elif name == "merge_candidates":
        merged, chosen = list(base["results"]), {}
        for key in args["candidate_ids"]:
            for i, target in enumerate(registry[key]["solution"]["results"]):
                if target != base["results"][i]:
                    assert i not in chosen or chosen[i] == target
                    chosen[i] = target
                    merged[i] = target
        candidates = [{"results": merged}]
        assert observations["merged_candidate_ids"] == args["candidate_ids"]
    elif name == "measure_marginals":
        before = independent_value(document, base["results"])
        assert [x["resource_id"] for x in observations["measurements"]] == args["resource_ids"]
        for measured in observations["measurements"]:
            i = measured["resource_id"] - 1
            partial = list(base["results"])
            partial[i] = None
            without = independent_value(document, partial)
            assert abs(measured["withdrawal_loss"] - float(before - without)) < 1e-7
            assert [x["target_id"] for x in measured["destinations"]] == args["target_ids"]
            for destination in measured["destinations"]:
                partial[i] = destination["target_id"]
                after = independent_value(document, partial)
                assert abs(destination["insertion_gain_after_withdrawal"] - float(after - without)) < 1e-7
                assert abs(destination["net_single_reassignment_gain"] - float(after - before)) < 1e-7
    elif name == "compare_candidates":
        candidates = [args["first"], args["second"]]
    elif name == "check_constraints":
        assert isinstance(observations["constraint_violations"], list)
    elif name == "calculate":
        values, operation = args["values"], args["operation"]
        expected = (math.fsum(values) if operation == "sum" else math.prod(values) if operation == "product" else
                    values[0] - values[1] if operation == "difference" else values[0] / values[1])
        assert observations["value"] == expected
    elif name == "report_missing_tool":
        assert observations["request"] == args and observations["executed"] is False and observations["tool_added"] is False
    else:
        raise AssertionError("Unrecognized tool in audit: " + name)
    assert returned.get("candidates", []) == candidates
    before = independent_value(document, base["results"])
    for identifier in tool["candidate_ids"]:
        feedback = tool["candidate_feedback"][identifier]
        after = independent_value(document, registry[identifier]["solution"]["results"])
        scale = feedback["evaluation"]["metrics"]["upper_bound"] if normalized else 1
        expected_delta = float(after - before) / scale if scale else 0
        assert abs(feedback["score_delta_from_base"] - expected_delta) < 1e-10
        if "previously_evaluated" in feedback:
            assert feedback["previously_evaluated"] == (registry[identifier]["origin"] != tool["id"] or tool["candidate_ids"].count(identifier) > 1)
            assert feedback["first_origin"] == registry[identifier]["origin"]
    if executed is not None:
        return {"tool": tool["id"], "before": float(before),
                "after": float(independent_value(document, candidates[0]["results"])), "actions": executed}


def main(output):
    dataset = ROOT / "data/synthetic/greedy-stress-v1"
    assert verify_certificates(dataset, write=False)["passed"]
    assert verify(output, dataset / "inputs")["passed"]
    manifest = load(output / "provenance/manifest.json")
    assert load(output / "provenance/after_run_audit.json")["passed"]
    for category in ("source_sha256", "dataset_sha256"):
        origin = output / "provenance/source" if category == "source_sha256" else ROOT
        assert all(hashlib.sha256((origin / name).read_bytes()).hexdigest() == digest for name, digest in manifest[category].items())
    report = load(output / "adaptive_report.json")
    previous = load(output / "provenance/comparison.json")
    comparison_manifest = load(output / "provenance/comparison-manifest.json")
    matching_generation = manifest["generation"] == comparison_manifest["generation"] if comparison_manifest else None
    matching_reflection = manifest["reflection"] == comparison_manifest["reflection"] if comparison_manifest else None
    old = {row["file"]: row for row in previous["cases"]} if previous else {}
    rows, all_tools, all_ops, checked_contexts, max_error = [], Counter(), Counter(), 0, 0.
    for case in report["cases"]:
        name, document, result = case["file"], case["input"], case["result"]
        normalized = bool(result.get("upper_bound_certificate"))
        assert {"read_data", "evaluate_actions"} <= set(result["tool_catalog"])
        assert not {"construct", "search", "optimize"}.intersection(result["tool_catalog"])
        assert not result["memory_retrieved"] and result["execution_statistics"]["numeric_neighbor_evaluations"] == 0
        assert result["initial_solution"] == load(output / "initial" / name)
        optimum = Fraction(load(dataset / "certificates" / name)["exact_optimum"])
        registry = {item["id"]: item for item in result["candidate_registry"]}
        events = {step["model_call_index"]: step for event in result["decision_history"] for step in event["steps"]}
        facts, remembered, notes = {}, set(), 0
        for i, call in enumerate(result["model_calls"]):
            payload = json.loads(call["messages"][-1]["content"])
            assert payload["task"]["problem"] == document
            assert payload["baseline_solution"] == result["initial_solution"]
            assert payload["baseline_evaluation"] == result["initial_evaluation"]
            memory = payload["working_memory"]
            assert leaves(memory["known_facts"]) == facts
            assert set(memory["observations"]) == remembered and len(memory["decisions"]) == notes
            if normalized:
                assert "target_expected_values" not in payload["evaluation"]["metrics"]
                if call.get("budget_final"):
                    assert not payload["tools"] and payload["final_step"]
                    for shown, raw in zip(payload["baseline_reference"]["greedy_candidates"],
                                          result["baseline_reference"]["greedy_candidates"], strict=True):
                        assert all(shown[k] == raw[k] for k in ("order", "score", "objective_value"))
                else:
                    assert payload["baseline_reference"] == result["baseline_reference"]
                assert len(payload["baseline_reference"]["greedy_candidates"]) == 3
                assert "weights" not in payload["task"]["quality_reference"]
                for past in payload["history"]:
                    if "decision_refs" in past:
                        assert "decision_event" not in past and "tools" not in past
                        for ref in past["decision_refs"]:
                            assert any(note["round"] == ref["round"] and note["step"] == ref["step"] for note in memory["decisions"])
                        assert all(key in memory["observations"] for key in past["tool_ids"])
                        if past["committed_candidate_id"] is not None:
                            assert past["committed_candidate_id"] in {candidate["id"] for candidate in payload["available_candidates"]}
            else:
                assert len(payload["evaluation"]["metrics"]["target_expected_values"]) == len(document["v"])
            assert "positive_relocation_examples" not in payload["diagnostics"]
            checked_contexts += 1
            if i in events:
                notes += 1
                for tool in events[i]["tools"]:
                    remembered.add(tool["id"])
                    if tool["status"] == "succeeded" and tool["request"]["name"] == "read_data":
                        values = leaves({"input_data": tool["result"]["observations"]["input_data"]})
                        for path, value in values.items():
                            assert path not in facts or facts[path] == value
                            facts[path] = value
        tools, ops, read_cells, replays, failures = Counter(), Counter(), set(), [], []
        current = result["initial_solution"]
        for event in result["decision_history"]:
            for step in event["steps"]:
                for tool in step["tools"]:
                    request = tool["request"]
                    name_tool, args = request["name"], request["arguments"]
                    tools[name_tool] += 1
                    if tool["status"] != "succeeded":
                        failures.append({"name": name_tool, "error": tool.get("error")})
                        continue
                    base = registry[request["base_candidate_id"]]["solution"] if request.get("base_candidate_id") else current
                    replayed = audit_tool(tool, base, document, registry, normalized, ops, read_cells)
                    if replayed:
                        replays.append(replayed)
            if event.get("validation", {}).get("accepted"):
                current = event["solution"]
        assert current == result["final_solution"]
        for item in result["evaluation_history"]:
            error = abs(float(independent_value(document, item["solution"]["results"])) - item["metrics"].get("objective_value", item["score"]))
            max_error = max(max_error, error)
            assert error < 1e-7
        first, final = independent_value(document, result["initial_solution"]["results"]), independent_value(document, current["results"])
        assert first <= final <= optimum
        coefficient = min(1., .7 + .3 * float(first / optimum) / .9)
        stats = result["execution_statistics"]
        rows.append({"file": case["file"], "status": case["status"], "baseline": float(first), "previous": old.get(case["file"], {}).get("final", old.get(case["file"], {}).get("new_llm")),
                     "final": float(final), "optimum": float(optimum), "fraction_optimum": float(final / optimum),
                     "baseline_fraction_optimum": float(first / optimum), "local_lambda": coefficient,
                     "runtime_upper": result.get("upper_bound_certificate", {}).get("upper_bound") if normalized else None,
                     "baseline_fraction_upper": result["initial_score"] if normalized else None,
                     "final_fraction_upper": result["final_score"] if normalized else None,
                     "score_gain_from_baseline": result["score_improvement"] if normalized else None,
                     "value_gain_from_baseline": float(final - first),
                     "missing_tool_requests": result.get("missing_tool_requests", []),
                     "local_effect_points": 4 * coefficient * float(final) / sum(document["v"]), "tools": dict(tools), "operations": dict(ops),
                     "action_replays": replays, "tool_failures": failures, "matrix_cells_read": len(read_cells), "matrix_cells_total": len(document["P"]) * len(document["v"]),
                     "complete_matrix_supplied_from_first_analysis": True,
                     "rounds": len(result["reflection_history"]), "termination": result["termination_reason"], "seconds": case["pipeline_elapsed_seconds"],
                     "llm_calls": stats["llm_calls"], "tokens": stats["token_usage"], "protocol_errors": sum("protocol_error" in call for call in result["model_calls"]),
                     "known_total_tokens": sum(call.get("usage", {}).get("total_tokens", 0) for call in result["model_calls"]
                                               if type(call.get("usage", {}).get("total_tokens")) is int),
                     "unknown_usage_calls": sum(type(call.get("usage", {}).get("total_tokens")) is not int for call in result["model_calls"]),
                     "errors": result["errors"]})
        all_tools.update(tools)
        all_ops.update(ops)
    assert {row["file"] for row in rows} == {row["file"] for row in manifest["planned_cases"]}
    quality = baseline_quality(dataset)
    save(output / "baseline-quality.json", quality)
    summary = {"cases": len(rows), "succeeded": sum(r["status"] == "succeeded" for r in rows), "mean_fraction_optimum": statistics.mean(r["fraction_optimum"] for r in rows),
               "previous_mean_fraction_optimum": statistics.mean(r["previous"] / r["optimum"] for r in rows) if old else None,
               "better_equal_worse": [sum(r["final"] > r["previous"] + 1e-8 for r in rows), sum(abs(r["final"] - r["previous"]) < 1e-8 for r in rows), sum(r["final"] < r["previous"] - 1e-8 for r in rows)] if old else None,
               "optimal_cases": sum(abs(r["final"] - r["optimum"]) < 1e-8 for r in rows), "llm_calls": sum(r["llm_calls"] for r in rows),
               "total_tokens_known": sum(r["known_total_tokens"] for r in rows), "usage_complete": all(r["unknown_usage_calls"] == 0 for r in rows),
               "unknown_usage_calls": sum(r["unknown_usage_calls"] for r in rows),
               "mean_seconds": statistics.mean(r["seconds"] for r in rows), "max_seconds": max(r["seconds"] for r in rows),
               "tools": dict(all_tools), "operations": dict(all_ops), "verified_contexts": checked_contexts, "full_input_verified_requests": checked_contexts, "max_score_error": max_error,
               "local_effect_sum": sum(r["local_effect_points"] for r in rows), "local_effect_maximum": 4 * len(rows),
               "protocol_errors": sum(r["protocol_errors"] for r in rows),
               "tool_failures": sum(len(r["tool_failures"]) for r in rows), "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    summary.update({"matching_generation": matching_generation, "matching_reflection": matching_reflection,
                    "matching_baseline": manifest.get("matching_baseline", True),
                    "improved_cases": sum(r["value_gain_from_baseline"] > 1e-9 for r in rows),
                    "mean_value_gain_from_baseline": statistics.mean(r["value_gain_from_baseline"] for r in rows),
                    "mean_baseline_fraction_upper": statistics.mean(r["baseline_fraction_upper"] for r in rows) if all(r["runtime_upper"] is not None for r in rows) else None,
                    "mean_final_fraction_upper": statistics.mean(r["final_fraction_upper"] for r in rows) if all(r["runtime_upper"] is not None for r in rows) else None})
    analysis_source = output / "provenance/analysis-source.py"
    analysis_source.write_bytes(Path(__file__).read_bytes())
    save(output / "provenance/analysis-manifest.json", {
        "script_sha256": summary["analysis_script_sha256"],
        "run_snapshot_script_sha256": manifest["source_sha256"].get("scripts/analyze_actions_stress.py"),
        "runtime_sources": "Verified against immutable run snapshots and the successful end-of-run change audit; postprocessing may be updated separately.",
        "snapshot": "analysis-source.py"})
    save(output / "analysis.json", {"summary": summary, "cases": rows, "baseline_quality": quality})
    normalized_run = summary["mean_final_fraction_upper"] is not None
    if normalized_run:
        table = "\n".join(f"| {r['file']} | {r['baseline']:.3f} | {r['final']:.3f} | {r['value_gain_from_baseline']:+.3f} | {r['runtime_upper']:.3f} | {r['baseline_fraction_upper']:.4%} | {r['final_fraction_upper']:.4%} | {r['optimum']:.3f} |" for r in rows)
        table_header = "| 样例 | 基线F | 反思F | 提升 | 固定上界U | 基线F/U | 反思F/U | 离线精确最优 |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    else:
        table = "\n".join(f"| {r['file']} | {r['baseline']:.3f} | {r['previous']:.3f} | {r['final']:.3f} | {r['optimum']:.3f} | {r['local_lambda']:.4f} |" for r in rows)
        table_header = "| 样例 | 固定起点 | 前次 | 本次 | 精确最优 | 本地λ |\n| --- | ---: | ---: | ---: | ---: | ---: |"
    details = "\n".join(f"- `{r['file']}`：{r['status']}，{r['rounds']}轮，终止`{r['termination']}`，{r['llm_calls']}次模型，{r['seconds']:.2f}秒；从首次分析就提供全部{r['matrix_cells_total']}个P值，额外工具读取{r['matrix_cells_read']}个；工具{r['tools']}，原语{r['operations']}，错误{r['errors']}。" for r in rows)
    conclusions = [f"相对本批固定初始基线，{summary['improved_cases']}/{len(rows)}例提升；平均原始价值增加{summary['mean_value_gain_from_baseline']:.6f}。",
                   f"本批平均F/F*={summary['mean_fraction_optimum']:.4%}，精确最优仅作离线核验。历史结果在analysis.json中保留，基线不同不能归因于反思改进。",
                   f"{checked_contexts}次模型请求均核验完整P/v、固定基线及其评价从首次分析就可见；没有自动搜索或改派建议，按需边际计算单独记录。",
                   f"默认强基线在{quality['qualified_cases']}/{quality['verified_cases']}份已知数据上满足0.9U；不证明隐藏数据资格或官方得分。"]
    if normalized_run:
        conclusions.insert(0, f"运行时平均F/U：基线{summary['mean_baseline_fraction_upper']:.4%} → 反思{summary['mean_final_fraction_upper']:.4%}。U来自输入的数学松弛与外向舍入，不保证可达。")
    markdown = f"""# 反思流程验证：{len(rows)}例实验

版本{report['version']}，模型{report['requested_model']}，2026-12-11。本批基线来源={manifest.get('baseline_source', 'historical frozen greedy')}，输入与实际初始解哈希已核验。相对历史：基线一致={summary['matching_baseline']}，生成配置一致={matching_generation}，反思预算一致={matching_reflection}；不一致时不作受控因果比较。当前从首次分析提供完整P/v、三种贪心的规则/完整分配和固定基线，当前方案另列。每例隔离记忆；最优值与见证不发给模型。对照快照见provenance/comparison.json；单次运行不证明稳定性。

{chr(10).join(conclusions)}

{table_header}
{table}

本地λ把精确最优作为参考，按Pset=0.9F*、λ=min(1,0.7+0.3P1/Pset)计算；本批效果项合计{summary['local_effect_sum']:.6f}/{summary['local_effect_maximum']}。官方有限时间参考值未公开，这不是官方成绩。是否存在弱基线惩罚逐例列出。默认正式入口使用固定强基线，另以16份数据独立验证，不混入本批LLM提分。

## 实际行为与开销

{details}

合计{summary['llm_calls']}次模型请求，已知{summary['total_tokens_known']} Token，usage完整={summary['usage_complete']}；均时{summary['mean_seconds']:.3f}秒、最长{summary['max_seconds']:.3f}秒。工具失败{summary['tool_failures']}次、协议错误{summary['protocol_errors']}次。所有失败及提前停止均保留，没有按分数重跑。

## 实现与核验

工具包括指定读数、增减边际核算、原语批量试算、完整候选评分、合法性检查、比较、有限算术、候选合并及缺失能力登记；不运行任意代码。模型决定资源/目标并引用对应P值，程序核对后机械编译为withdraw/assign。联合方案完整校验并重新计分，冲突整批拒绝，单独正收益不等于合并正收益。重复候选明确标记；模型必须明确提交已验证候选中的最高分，程序不会自动接管未提交结果。上下轮分析、任务模型版本、完整方案与反馈持续保留。上界独立高精度核验，原语与合并按模型指定内容重放，所有候选以精确有理数复算。最大原始价值计分差{max_error:.3g}；输入、初始解、冻结源码哈希均核验。

完整模型输入/原文/工具记录见report.html及cases/*/model_io；数值与记忆审计见analysis.json，基线门槛见baseline-quality.json，输出与提交来源见verification.json，冻结源码及哈希见provenance。
"""
    (output / "复测报告.md").write_text(markdown, encoding="utf-8")
    report["findings"] = {"conclusions": conclusions, "summary": summary}
    save(output / "adaptive_report.json", report)
    render_report(report, output / "report.html")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
