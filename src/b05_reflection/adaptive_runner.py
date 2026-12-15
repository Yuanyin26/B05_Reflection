"""Run the same reflection kernel on mixed task families, with complete traces."""

from __future__ import annotations

import copy
import hashlib
import html
import json
import keyword
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

from . import __version__
from .adaptive_adapters import ExpressionRepairAdapter, SchedulingTaskAdapter
from .llm import ChatClient
from .matrix_input import MatrixInput
from .memory.experience import ExperienceMemory
from .memory.reflections import GraphSession
from .scenarios import REMATCH_SCENARIO_SETS
from .scenarios.rematch import prepare as prepare_beacon
from .scenarios.validate import validate_scene
from .reflection.adaptive import AdaptiveReflectionController
from .reflection.adaptive.agent import AGENT_SYSTEM, BASELINE_SYSTEM
from .reflection.adaptive.evaluation import TaskEvaluator
from .reflection.adaptive.protocol import MODEL_SCHEMA, decision_schema
from .reflection.adaptive.prompt import assignment_view
from .reflection.adaptive.tools import Toolbox
from .reflection.contracts import ReflectionInput
from .reflection.budget import Budget, TokenLedger
from .io import write_json, unique_object
from .scheduling import improve_assignment, score_assignment, validate_problem


def load_task(document: dict):
    if not isinstance(document, dict):
        raise ValueError("Task input must be a JSON object")
    kind = document.get("task_type")
    if kind is None and document.get("scenario_set_id") in REMATCH_SCENARIO_SETS:
        return prepare_beacon(validate_scene(document))
    if set(document) == {"P", "v"} or kind == "scheduling":
        if kind is not None and set(document) - {"task_type", "problem", "initial_solution", "constraints", "evaluation_config"}:
            raise ValueError("Unsupported scheduling input fields")
        problem = document if kind is None else document["problem"]
        task = MatrixInput.from_json(json.dumps(problem, allow_nan=False))
        validate_problem(task)
        initial = document.get("initial_solution")
        return SchedulingTaskAdapter(), task, initial, document.get("constraints", {}), document.get("evaluation_config", {})
    if kind != "expression_repair":
        raise ValueError("Adaptive input requires P/v, scheduling, a supported replay scene, or expression_repair")
    if set(document) - {"task_type", "instruction", "variables", "tests", "holdout_tests", "initial_solution", "id"}:
        raise ValueError("Unsupported expression input fields")
    variables = document.get("variables")
    if (not isinstance(variables, list) or not variables or len(variables) > 16
            or any(not isinstance(v, str) or not v.isidentifier() or keyword.iskeyword(v) or v.startswith("__") or v in {"abs", "min", "max"} for v in variables)
            or len(set(variables)) != len(variables)):
        raise ValueError("Expression variables must be distinct valid identifiers")
    if not isinstance(document.get("instruction"), str) or not document["instruction"].strip():
        raise ValueError("Expression task needs an instruction")
    tests = document.get("tests")
    if not isinstance(tests, list) or not 1 <= len(tests) <= 100:
        raise ValueError("Expression task needs 1..100 supplied tests")
    if not isinstance(document.get("holdout_tests", []), list):
        raise ValueError("holdout_tests must be a list")
    for test in tests + document.get("holdout_tests", []):
        if not isinstance(test, dict) or set(test) != {"inputs", "expected"} or not isinstance(test["inputs"], dict) or set(test["inputs"]) != set(variables):
            raise ValueError("Malformed expression test")
        for value in [*test["inputs"].values(), test["expected"]]:
            if type(value) not in (int, float, bool) or not math.isfinite(value) or abs(value) > 1e9:
                raise ValueError("Tests require bounded finite numerical/boolean values")
    # Deliberately build a fresh environment task: held-out labels never enter the adapter.
    task = {key: copy.deepcopy(document[key]) for key in ("instruction", "variables", "tests")}
    return ExpressionRepairAdapter(), task, document.get("initial_solution"), {}, {}


def render_report(report: dict, destination: Path) -> None:
    def block(value):
        return "<pre>" + html.escape(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)) + "</pre>"

    rows, details = [], []
    def number(value):
        return f"{value:.6f}" if type(value) in (int, float) else "—"

    for index, case in enumerate(report["cases"], 1):
        result = case.get("result", {})
        label = html.escape(case["file"])
        status = {"succeeded": "完成", "partial": "部分完成", "failed": "失败", "prepared": "预览"}.get(case["status"], case["status"])
        rows.append(f'<tr><td><a href="#case-{index}">{label}</a></td><td>{html.escape(status)}</td><td>{number(result.get("initial_score"))}</td><td>{number(result.get("final_score"))}</td><td>{result.get("execution_statistics", {}).get("llm_calls", 0)}</td></tr>')
        sections = [("原始测试输入", case.get("input")),
                    ("初始决策、执行规则与依据", result.get("baseline_reference", case.get("baseline_source"))),
                    ("固定上界与质量比值（上界不保证可达）", {"certificate": result.get("upper_bound_certificate"), "baseline": result.get("initial_evaluation"), "final": result.get("final_evaluation")}),
                    ("初始方案来源", result.get("initial_decision")),
                    ("共享决策智能体的全部决策及作用记录", {"history": result.get("decision_history"), "audit": result.get("decision_audit")}),
                    ("基线可用工具", result.get("baseline_tool_catalog")),
                    ("反思可用工具", result.get("tool_catalog")), ("任务表示及修订", result.get("task_model_history")),
                    ("每次 LLM 输入、原始输出和用量", result.get("model_calls")),
                    ("反思、工具验证与候选采纳", result.get("reflection_history")),
                    ("独立环境评价记录", result.get("evaluation_history")),
                    ("待单独实现的工具能力", result.get("missing_tool_requests")),
                    ("知识图谱检索、证据引用与写回", result.get("knowledge_graph")),
                    ("经验读取与写入", {"retrieved": result.get("memory_retrieved"), "written": result.get("memory_written")}),
                    ("完整运行结果", result)]
        details.append(f'<section id="case-{index}"><h2>{label}</h2>' + "".join(f'<details><summary>{title}</summary>{block(value)}</details>' for title, value in sections) + "</section>")
    verification = report.get("verification")
    findings = report.get("findings", {})
    conclusions = findings.get("conclusions", [])
    findings_html = ('<section><h2>实验结论与适用边界</h2><ul>' + ''.join('<li><p>' + html.escape(item) + '</p></li>' for item in conclusions) + '</ul><details><summary>指标计算与对照明细</summary>' + block(findings) + '</details></section>') if findings else ''
    stats = report["summary"]
    statistics = ''.join(f'<div><strong>{stats.get(key, 0)}</strong><span>{label}</span></div>' for key, label in (("cases", "测试组数"), ("succeeded", "完成组数"), ("llm_calls", "模型调用")))
    configuration = {"model": report.get("requested_model"), "settings": report.get("settings"), "summary": stats}
    content = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,"><title>通用反思智能体实验报告</title>
<style>body{{font-family:system-ui,"Microsoft YaHei",sans-serif;max-width:1160px;margin:32px auto;padding:0 20px;color:#182333;background:#f5f7fb}}h1,h2{{color:#16345a}}section,header{{background:white;padding:22px;margin:20px 0;border-radius:12px}}table{{border-collapse:collapse;width:100%;background:white}}th,td{{text-align:left;padding:12px;border-bottom:1px solid #dce3ed}}summary{{cursor:pointer;padding:12px;font-weight:600}}details{{border:1px solid #dce3ed;margin:10px 0;border-radius:7px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.6 Consolas,monospace;padding:16px;background:#f0f4f9;max-height:700px;overflow:auto}}a{{color:#1558a1}}p{{line-height:1.7}}</style>
<style>.statistics{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:22px 0}}.statistics div{{background:#edf3fa;border-radius:8px;padding:15px 20px}}.statistics strong{{display:block;font-size:28px;color:#16345a}}.statistics span{{color:#42566c;font-size:14px}}</style>
<header><h1>通用反思智能体实验报告</h1><p>B05 默认由模型规划并提交初始解。导入的基线单独标注。指派指标为 F/U，U 是固定数学上界，未必可达。反思检验基线假设并明确提交修改，程序验证约束与实际收益。仅供本地复核。</p><div class="statistics">{statistics}</div><details><summary>运行配置与统计</summary>{block(configuration)}</details></header>
{findings_html}
<table><thead><tr><th>测试输入</th><th>状态</th><th>初始指标</th><th>最终指标</th><th>LLM 调用</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
{''.join(details)}<section><h2>独立复核</h2>{block(verification) if verification else '<p>尚未运行独立复核。</p>'}</section></html>'''
    destination.write_text(content, encoding="utf-8")


def run_adaptive(config, *, reflection=True, dry_run=False, client=None, memory_file=None, graph_db=None, no_graph=False, answer_dir=None,
                 initial_solution_root=None, external_knowledge=None, numeric_control=False):
    batch_started = time.perf_counter()
    answers = Path(answer_dir).resolve() if answer_dir else config.out_dir
    if answer_dir and (answers.is_relative_to(config.out_dir) or config.out_dir.is_relative_to(answers)):
        raise ValueError("Separate audit and answer directories must not overlap")
    if any(d.is_relative_to(config.data_root) or config.data_root.is_relative_to(d) for d in (answers, config.out_dir)):
        raise ValueError("Input and output directories must not overlap")
    if numeric_control and not reflection:
        raise ValueError("Numeric control requires a reflection comparison")
    if initial_solution_root is not None:
        initial_solution_root = Path(initial_solution_root).resolve()
        if any(d.is_relative_to(initial_solution_root) or initial_solution_root.is_relative_to(d) for d in (answers, config.out_dir)):
            raise ValueError("Imported initial solutions and output directory must not overlap")
    if not config.data_root.is_dir():
        raise ValueError("Input directory does not exist")
    files = sorted(config.data_root.rglob("*.json"))
    if not files:
        raise ValueError("Input directory contains no JSON files")
    memory_file = Path(memory_file) if memory_file is not None else config.out_dir / "experience.json"
    if memory_file.resolve().is_relative_to(config.data_root):
        raise ValueError("Experience memory cannot overwrite the input directory")
    if initial_solution_root is not None and memory_file.resolve().is_relative_to(initial_solution_root):
        raise ValueError("Experience memory cannot overwrite imported initial solutions")
    memory = ExperienceMemory(memory_file)
    client = client if client is not None else ChatClient(config.model, config.baseline)
    if not dry_run and reflection:
        client.validate_configuration()
    settings = config.reflection if reflection else replace(config.reflection, max_rounds=0)
    enabled = bool(settings.max_rounds and not no_graph and (graph_db or settings.knowledge_graph))
    settings = replace(settings, knowledge_graph=enabled)
    if enabled:
        graph_db = Path(graph_db or config.out_dir / "knowledge.sqlite3").resolve()
        if (graph_db.is_relative_to(config.data_root) or graph_db == memory_file.resolve()
                or (initial_solution_root and graph_db.is_relative_to(initial_solution_root))
                or graph_db.suffix.lower() in {".json", ".html"}):
            raise ValueError("Graph database must be separate from inputs, memory and result files")
    batch_tokens = TokenLedger(settings.max_batch_tokens)
    if not dry_run:
        write_json(config.out_dir / "run_manifest.json",
                   {"planned_cases": [path.relative_to(config.data_root).as_posix() for path in files]}, config.out_dir)
    cases = []
    for path in files:
        case_started = time.perf_counter()
        relative = path.relative_to(config.data_root)
        case = {"file": relative.as_posix(), "status": "failed"}
        try:
            if not dry_run:
                # Remove only owned result files for this exact case. A failed
                # agent must not leave a previous run's answer looking current.
                for folder in ("baseline", "reflection", "norethink", "rethink", "numeric_control", "capability_requests"):
                    root = answers if folder in ("norethink", "rethink") else config.out_dir
                    stale = root / folder / relative
                    if not stale.resolve().is_relative_to(root):
                        raise ValueError("Result path resolves outside output directory")
                    stale.unlink(missing_ok=True)
            raw = path.read_bytes()
            document = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_object)
            adapter, task, initial, constraints, evaluation_config = load_task(document)
            if initial_solution_root is not None and isinstance(adapter, SchedulingTaskAdapter):
                initial = json.loads((Path(initial_solution_root) / relative).read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)
                case["baseline_source"] = {"method": "frozen imported allocation"}
            if initial is None and not dry_run and not reflection:
                client.validate_configuration()
            if initial is not None:
                violations = adapter.check_constraints(task, initial, constraints)
                if violations:
                    raise ValueError("Invalid initial solution: " + "; ".join(violations))
            case.update({"input": document, "input_sha256": hashlib.sha256(raw).hexdigest(), "adapter": adapter.namespace})
            if dry_run:
                preview_request = ReflectionInput(task, constraints, initial, evaluation_config=evaluation_config,
                                                  graph=GraphSession(graph_db, adapter.namespace, task) if enabled else None)
                preview_budget = Budget(settings)
                tools = Toolbox(adapter, TaskEvaluator(adapter, preview_request, preview_budget), preview_request, preview_budget)
                catalog = tools.baseline_catalog if initial is None else tools.catalog
                preview = {"task": adapter.describe(task), "baseline_solution": initial}
                assignment_view(preview)
                case.update({"status": "prepared", "preview": {"system": BASELINE_SYSTEM if initial is None else AGENT_SYSTEM, **preview,
                                                                 "analysis_schema": MODEL_SCHEMA,
                                                                 "initial_source": "provided_initial" if initial is not None else "agent_commit_required",
                                                                 "agent_tools": catalog, "reflection_tools": tools.catalog,
                                                                 "decision_schema": decision_schema(adapter.solution_schema(task), catalog,
                                                                                                    min(settings.max_verifications_per_round, 1) if "dispatch_by_keys" in catalog else settings.max_verifications_per_round,
                                                                                                    allow_stop=initial is not None)}})
            else:
                snapshot = config.out_dir / "inputs" / relative
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                if not snapshot.resolve().is_relative_to(config.out_dir):
                    raise ValueError("Input snapshot resolves outside output directory")
                snapshot.write_bytes(raw)
                budget = Budget(settings, started=case_started, batch_tokens=batch_tokens,
                                output_limit=config.baseline.max_tokens, send_schema=config.model.use_json_schema)
                request = ReflectionInput(task, constraints, initial, evaluation_config=evaluation_config,
                                          graph=GraphSession(graph_db, adapter.namespace, task) if enabled else None,
                                          external_knowledge=external_knowledge or [], budget=budget)

                def complete(stage, number, messages, schema, timeout):
                    return client.complete(messages, schema, timeout_seconds=timeout)

                published = False

                def on_best(solution):
                    nonlocal published
                    # The controller publishes the validated initial solution first.
                    # Subsequent callbacks can change only the reflection result.
                    if not published:
                        if isinstance(adapter, SchedulingTaskAdapter):
                            write_json(answers / "norethink" / relative, solution, answers)
                        write_json(config.out_dir / "baseline" / relative, solution, config.out_dir)
                        published = True
                    if reflection:
                        if isinstance(adapter, SchedulingTaskAdapter):
                            write_json(answers / "rethink" / relative, solution, answers)
                        write_json(config.out_dir / "reflection" / relative, solution, config.out_dir)

                result = AdaptiveReflectionController(adapter, settings, memory=memory).run(request, complete, task_id=relative.as_posix(), on_best=on_best)
                case.update({"status": result["status"], "result": result})
                case.setdefault("baseline_source", {"method": result["initial_source"]})
                if result["missing_tool_requests"]:
                    write_json(config.out_dir / "capability_requests" / relative, result["missing_tool_requests"], config.out_dir)
                case["pipeline_elapsed_seconds"] = time.perf_counter() - case_started
                if numeric_control and isinstance(adapter, SchedulingTaskAdapter) and result["initial_solution"] is not None:
                    current = result["initial_solution"]["results"]
                    searches = []
                    for _ in range(settings.max_rounds):
                        current, search = improve_assignment(task, current, "relocate_then_swap", passes=2)
                        searches.append(search)
                        if search["score_after"] <= search["score_before"] + 1e-9:
                            break
                    case["numeric_control"] = {"solution": {"results": current}, "score": score_assignment(task, current),
                                               "searches": searches, "budget_matching": "Same maximum search passes, not matched wall time or candidate counts; descriptive control only."}
                    write_json(config.out_dir / "numeric_control" / relative, {"results": current}, config.out_dir)
                write_json(config.out_dir / "traces" / relative, {"calls": result["model_calls"]}, config.out_dir)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            case["error"] = str(exc)
        cases.append(case)
        write_json(config.out_dir / "case_records" / relative, case, config.out_dir)
        result = case.get("result", {})
        statistics = result.get("execution_statistics", {})
        print(f"[{case['status']}] {relative.as_posix()} {result.get('initial_score')} -> {result.get('final_score')} "
              f"source={result.get('initial_source')} baseline_calls={statistics.get('baseline_llm_calls', 0)} "
              f"llm_calls={statistics.get('llm_calls', 0)} accepted_rounds={statistics.get('accepted_rounds', 0)} "
              f"end={result.get('termination_reason', case['status'])}", flush=True)
    summary = {"cases": len(cases), "succeeded": sum(c["status"] == "succeeded" for c in cases),
               "tokens": batch_tokens.snapshot(),
               "graph_citations": sum(len(c.get("result", {}).get("knowledge_graph", {}).get("cited", [])) for c in cases),
               "graph_errors": sum(len(c.get("result", {}).get("knowledge_graph", {}).get("errors", [])) for c in cases),
               "partial": sum(c["status"] == "partial" for c in cases), "failed": sum(c["status"] == "failed" for c in cases),
               "prepared": sum(c["status"] == "prepared" for c in cases), "adapters": sorted({c["adapter"] for c in cases if "adapter" in c}),
               "llm_calls": sum(c.get("result", {}).get("execution_statistics", {}).get("llm_calls", 0) for c in cases),
               "improved_cases": sum(any(r["accepted"] for r in c.get("result", {}).get("reflection_history", [])) for c in cases),
               "scope": "A cross-task integration experiment, not a statistically established generalization claim. Scores from different adapters are not averaged."}
    report = {"kind": "adaptive_experiment", "version": __version__, "requested_model": config.model.model or None,
              "settings": asdict(settings), "reflection_enabled": reflection, "decision_agent": "observe_query_commit.v1",
              "memory_file": str(memory_file), "graph_db": str(graph_db) if enabled else None, "summary": summary, "cases": cases,
              "elapsed_seconds_before_report_render": time.perf_counter() - batch_started}
    write_json(config.out_dir / "adaptive_report.json", report, config.out_dir)
    render_report(report, config.out_dir / "report.html")
    return int(bool(summary["failed"] or summary["partial"]))
