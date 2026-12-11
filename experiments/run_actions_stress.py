"""A frozen-suite rerun through the current three-round action agent.

Each case starts from the current strong baseline or an explicit frozen diagnostic
baseline, with fresh memory. Reflection is compared with its own fixed start.
Optimum certificates are kept outside model inputs and only used by offline audits.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from b05_reflection import __version__
from b05_reflection.adaptive_runner import load_task, render_report, run_adaptive
from b05_reflection.config import RuntimeConfig
from b05_reflection.llm import ChatClient
from b05_reflection.scheduling import greedy_assignment
from b05_reflection.baseline import build_baseline
from verify_adaptive_run import verify as verify_run
from verify_greedy_stress import verify as verify_certificates


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LoggedClient:
    def __init__(self, client, folder, label):
        self.client, self.folder, self.label, self.calls = client, folder, label, 0

    def validate_configuration(self):
        self.client.validate_configuration()

    def complete(self, messages, schema, *, timeout_seconds):
        self.calls += 1
        payload = json.loads(messages[-1]["content"])
        phase = payload.get("phase", "task_analysis")
        record = {"messages": messages, "schema": schema, "remaining_timeout": timeout_seconds,
                  "status": "started", "phase": phase}
        path = self.folder / f"{self.calls:03}.json"
        save(path, record)
        print(f"[request] {self.label} #{self.calls} {phase} step={payload.get('decision_step', 0)}", flush=True)
        started = time.perf_counter()
        try:
            response = self.client.complete(messages, schema, timeout_seconds=timeout_seconds)
            record.update({"status": "succeeded", "response_text": response.text, "usage": response.usage,
                           "model": response.model, "finish_reason": response.finish_reason})
            try:
                value = json.loads(response.text)
                action = value.get("decision", "analysis")
                names = [item.get("name") for item in value.get("verification_requests", [])]
            except (ValueError, TypeError, AttributeError):
                action, names = "invalid_json", []
            print(f"[response] {self.label} #{self.calls} {action} tools={names} finish={response.finish_reason}", flush=True)
            return response
        except Exception as exc:
            record.update({"status": "failed", "error": str(exc)})
            partial = getattr(exc, "completion", None)
            if partial is not None:
                record.update({"response_text": partial.text, "usage": partial.usage,
                               "model": partial.model, "finish_reason": partial.finish_reason})
            print(f"[request failed] {self.label} #{self.calls} {type(exc).__name__}", flush=True)
            raise
        finally:
            record["elapsed_seconds"] = time.perf_counter() - started
            save(path, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", help="Optional exact file names from the frozen suite, each run once")
    parser.add_argument("--baseline-source", choices=["strong", "frozen"], default="strong",
                        help="Current deterministic strong baseline by default; frozen old greedy only for explicit diagnostics")
    parser.add_argument("--compare-to", type=Path,
                        help="Optional saved run or portable reference directory used only for offline comparison")
    args = parser.parse_args()
    dataset = ROOT / "data/synthetic/greedy-stress-v1"
    output = args.out_dir.resolve()
    if output.exists():
        raise ValueError("Use a fresh output directory; previous runs are immutable")
    comparison = args.compare_to.resolve() if args.compare_to else None
    previous_analysis = load(comparison / "analysis.json") if comparison else None
    previous_manifest = load(comparison / "provenance/manifest.json") if comparison else None
    certificate_audit = verify_certificates(dataset, write=False)
    env_path = ROOT / ".env"
    config = RuntimeConfig.load(None, None, config_path=str(ROOT / "configs/submission.toml"),
                                env_file=str(env_path) if env_path.is_file() else None)
    if config.model.model != "qwen3.8-27b" or config.reflection.max_rounds != 3:
        raise ValueError("This rerun requires the selected Qwen model and current three-round profile")
    client = ChatClient(config.model, config.baseline)
    client.validate_configuration()
    metadata = load(dataset / "manifest.json")
    if metadata["case_count"] != 6:
        raise ValueError("Expected the frozen six-case suite")
    selected = set(args.cases) if args.cases else {row["file"] for row in metadata["cases"]}
    known = {row["file"] for row in metadata["cases"]}
    if not selected <= known or (args.cases and len(selected) != len(args.cases)):
        raise ValueError("Case selection must contain distinct file names from the frozen suite")
    planned = []
    for row in metadata["cases"]:
        name = row["file"]
        if name not in selected:
            continue
        path, baseline_path = dataset / "inputs" / name, dataset / "baselines" / name
        if digest(path) != row["input_sha256"]:
            raise ValueError("Frozen input hash differs")
        document, baseline = load(path), load(baseline_path)
        _, task, _, _, _ = load_task(document)
        if set(document) != {"P", "v"} or baseline != {"results": greedy_assignment(task, "regret_desc")}:
            raise ValueError("Input or original greedy baseline changed")
        if args.baseline_source == "strong":
            baseline, _ = build_baseline(task)
        target = output / "inputs" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        single_input = output / "model_inputs" / Path(name).stem / name
        single_input.parent.mkdir(parents=True, exist_ok=True)
        single_input.write_bytes(path.read_bytes())
        save(output / "initial" / name, baseline)
        planned.append({"file": name, "input_sha256": digest(path), "baseline_sha256": digest(output / "initial" / name)})
    comparison_cases = [item for item in previous_manifest["planned_cases"] if item["file"] in selected] if comparison else []
    if comparison and [(x["file"], x["input_sha256"]) for x in comparison_cases] != [(x["file"], x["input_sha256"]) for x in planned]:
        raise ValueError("Comparison inputs differ")
    matching_baseline = comparison_cases == planned if comparison else None
    if comparison and args.baseline_source == "frozen" and not matching_baseline:
        raise ValueError("Frozen comparison baseline hashes differ")
    matching_generation = previous_manifest["generation"] == asdict(config.baseline) if comparison else None
    matching_reflection = previous_manifest["reflection"] == asdict(config.reflection) if comparison else None
    save(output / "provenance/comparison.json", previous_analysis)
    save(output / "provenance/comparison-manifest.json", previous_manifest)
    sources = sorted((ROOT / "src").rglob("*.py")) + [Path(__file__).resolve(), ROOT / "configs/submission.toml",
              ROOT / "scripts/verify_adaptive_run.py", ROOT / "scripts/verify_greedy_stress.py", ROOT / "scripts/analyze_actions_stress.py"]
    dataset_files = sorted(dataset.rglob("*.json"))
    manifest = {"kind": "upper_normalized_reflection_workflow", "version": __version__, "requested_model": config.model.model,
                "baseline_source": args.baseline_source, "matching_baseline": matching_baseline,
                "tool_profile": "Requested marginal arithmetic, read/evaluate/validate/compare/merge/calculate and missing-capability logging; state edits compile to withdraw/assign; no optimizer or move recommendations",
                "context_profile": "Complete dense P/v and immutable baseline solution/evaluation supplied from first analysis and in every later request; persistent test memory retained",
                "comparison_run": str(comparison) if comparison else None,
                "matching_generation": matching_generation, "matching_reflection": matching_reflection,
                "generation": asdict(config.baseline), "reflection": asdict(config.reflection), "planned_cases": planned,
                "memory": "fresh isolated file per case; no cross-case experiences", "numeric_control": False,
                "oracle_separation": "Original P/v, baseline strategy references and an input-only computed scalar upper bound enter the agent. Saved exact optima, certificate weights, families, feasible witnesses and old outcomes are not supplied.",
                "comparison_scope": "Input hashes fixed. Baseline/generation/reflection equality reported separately; differing baselines preclude controlled attribution. Judge reflection gain against this run's own initial solution. U is computed from input only; no saved optimum or witness is supplied.",
                "source_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
                "dataset_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in dataset_files}}
    save(output / "provenance/manifest.json", manifest)
    save(output / "provenance/certificate_audit.json", certificate_audit)
    for path in sources:
        target = output / "provenance/source" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    started = time.perf_counter()
    cases = []
    report = {"kind": "adaptive_experiment", "version": __version__, "requested_model": config.model.model,
              "settings": asdict(config.reflection), "reflection_enabled": True, "decision_agent": "observe_query_commit.v1",
              "memory_file": "per-case isolated memory; see cases/*/experience.json", "cases": cases}
    for index, row in enumerate(planned, 1):
        name, stem = row["file"], Path(row["file"]).stem
        folder = output / "cases" / stem
        per_case = replace(config, data_root=output / "model_inputs" / stem, out_dir=folder)
        print(f"[case {index}/{len(planned)}] {name}", flush=True)
        run_adaptive(per_case, client=LoggedClient(client, folder / "model_io", name),
                     initial_solution_root=output / "initial" if args.baseline_source == "frozen" else None,
                     memory_file=folder / "experience.json")
        individual = load(folder / "adaptive_report.json")
        case = individual["cases"][0]
        result = case.get("result", {})
        if result.get("initial_solution") is not None and result["initial_solution"] != load(output / "initial" / name):
            raise ValueError("Agent baseline differs from frozen imported solution")
        if result.get("memory_retrieved"):
            raise ValueError("Unexpected cross-case memory")
        cases.append(case)
        for directory in ("baseline", "reflection", "norethink", "rethink", "traces", "case_records", "capability_requests"):
            path = folder / directory / name
            if path.exists():
                target = output / directory / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes())
        report["summary"] = {"cases": len(cases), "succeeded": sum(c["status"] == "succeeded" for c in cases),
                             "partial": sum(c["status"] == "partial" for c in cases), "failed": sum(c["status"] == "failed" for c in cases),
                             "llm_calls": sum(c.get("result", {}).get("execution_statistics", {}).get("llm_calls", 0) for c in cases)}
        report["elapsed_seconds_before_report_render"] = time.perf_counter() - started
        save(output / "adaptive_report.json", report)
        render_report(report, output / "report.html")
    audit = {"source_changed_during_run": [name for name, value in manifest["source_sha256"].items() if digest(ROOT / name) != value],
             "dataset_changed_during_run": [name for name, value in manifest["dataset_sha256"].items() if digest(ROOT / name) != value]}
    audit["passed"] = not audit["source_changed_during_run"] and not audit["dataset_changed_during_run"]
    save(output / "provenance/after_run_audit.json", audit)
    verification = verify_run(output, dataset / "inputs")
    print(json.dumps({"summary": report["summary"], "verification": verification["passed"], "frozen_sources": audit["passed"]}, ensure_ascii=False), flush=True)
    return int(not verification["passed"] or not audit["passed"] or report["summary"]["partial"] or report["summary"]["failed"])


if __name__ == "__main__":
    raise SystemExit(main())
