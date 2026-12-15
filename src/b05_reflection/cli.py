"""One production entry for scheduling and transferable task adapters."""

import argparse
import json
import logging
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .adaptive_runner import load_task, run_adaptive
from .config import RuntimeConfig
from .io import unique_object, write_json


def parser():
    result = argparse.ArgumentParser(description="Reliable baseline and tool-assisted reflection")
    result.add_argument("--task", default="all", help="Evaluator tag. The input schema selects the adapter.")
    result.add_argument("--mode", choices=("baseline", "reflection"), default="reflection")
    result.add_argument("--data-root")
    result.add_argument("--out-dir")
    result.add_argument("--config")
    result.add_argument("--env-file")
    result.add_argument("--log-level", type=str.upper, choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"))
    result.add_argument("--initial-solution-root", type=Path)
    result.add_argument("--knowledge-file", type=Path)
    result.add_argument("--memory-file", type=Path)
    graph = result.add_mutually_exclusive_group()
    graph.add_argument("--graph-db", type=Path, help="Use a persistent SQLite replay and reflection graph")
    graph.add_argument("--no-graph", action="store_true", help="Disable graph access for this run")
    result.add_argument("--numeric-control", action="store_true", help="Offline descriptive control, separate from model tools")
    result.add_argument("--test", action="store_true", help="Publish only the two answer trees in the evaluation mount")
    result.add_argument("--audit-dir", type=Path, help="Keep local diagnostics outside --out-dir when using --test")
    checks = result.add_mutually_exclusive_group()
    checks.add_argument("--dry-run", action="store_true")
    checks.add_argument("--check-only", action="store_true")
    return result


def main(argv=None):
    options = parser()
    args = options.parse_args(argv)
    try:
        config = RuntimeConfig.load(args.data_root, args.out_dir, config_path=args.config,
                                    log_level=args.log_level, env_file=args.env_file)
        logging.basicConfig(level=config.log_level)
        if args.check_only:
            files = sorted(config.data_root.rglob("*.json"))
            if not files:
                raise ValueError("Input directory contains no JSON files")
            records = []
            for path in files:
                record = {"file": path.relative_to(config.data_root).as_posix()}
                try:
                    load_task(json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object))
                    record["passed"] = True
                except (ValueError, TypeError, KeyError) as exc:
                    record.update({"passed": False, "error": str(exc)})
                records.append(record)
            report = {"passed": all(row["passed"] for row in records), "files": records, "llm_calls": 0}
            write_json(config.out_dir / "input_check.json", report, config.out_dir)
            print(json.dumps(report, ensure_ascii=False))
            return int(not report["passed"])
        knowledge = None if args.knowledge_file is None else json.loads(
            args.knowledge_file.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)
        with ExitStack() as stack:
            answers = None
            if args.test and not args.dry_run:
                answers = config.out_dir
                audit = args.audit_dir or Path(stack.enter_context(TemporaryDirectory(prefix="b05-audit-")))
                config = replace(config, out_dir=audit.resolve())
            elif args.audit_dir:
                raise ValueError("--audit-dir requires a --test run")
            return run_adaptive(config, reflection=args.mode == "reflection", dry_run=args.dry_run,
                                graph_db=args.graph_db, no_graph=args.no_graph, answer_dir=answers,
                                memory_file=args.memory_file, initial_solution_root=args.initial_solution_root,
                                external_knowledge=knowledge, numeric_control=args.numeric_control)
    except (ValueError, OSError) as exc:
        options.exit(1, f"Run failed: {exc}\n")
