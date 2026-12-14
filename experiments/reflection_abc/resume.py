"""Plan or run a new, separate attempt for incomplete cells only. No selection by score."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gzip
import json
from pathlib import Path
import shutil
import threading

from run import ROOT, DATA, ChatClient, RuntimeConfig, read, run_arm, sources, variables, write_json, sha
from b05_reflection.llm import ModelRequestError
from window import WindowClient


def outcomes(root):
    plan = read(root / "plan.json")
    expected = []
    for c in plan["cases"]:
        for arm in c["order"]:
            relative = Path("runs") / c["id"] / (arm + ".json.gz")
            path = root / relative
            result = json.loads(gzip.decompress(path.read_bytes())) if path.is_file() else {}
            if result and result["status"] == "succeeded":
                continue
            error = " ".join(result.get("errors", [])) or result.get("termination_reason", "missing")
            reason = ("http" if "HTTP " in error else "deadline" if "deadline" in error or "budget" in error
                      else "other")
            expected.append({"id": c["id"], "arm": arm, "reason": reason, "huge": c["huge"],
                             "error": error, "previous_sha": sha(path.read_bytes()) if result else None})
    return expected


class GuardedClient(ChatClient):
    """Stop dispatching new paid requests after a gateway refusal."""
    def __init__(self, model, generation):
        super().__init__(model, generation)
        self.blocked = threading.Event()

    def complete(self, *args, **kwargs):
        if self.blocked.is_set():
            raise ModelRequestError("Stopped after gateway refusal")
        try:
            return super().complete(*args, **kwargs)
        except ModelRequestError as exc:
            if "HTTP " in str(exc):
                self.blocked.set()
            raise


def rerun(root, destination, scope, workers=1):
    plan = read(root / "plan.json")
    cfg = RuntimeConfig.load(str(DATA), str(destination), config_path=str(ROOT / "configs/submission.toml"),
                             env_file=str(ROOT / ".env") if (ROOT / ".env").exists() else None)
    cfg = replace(cfg, baseline=replace(cfg.baseline, temperature=plan["generation"]["temperature"]))
    if sources() != plan["sources"] or any(plan[k] != v for k, v in variables(cfg).items()):
        raise ValueError("Unmatched sources, model or budget")
    if "projection" in plan and sha(Path(__file__).with_name("window.py").read_bytes()) != plan["projection"]["code_sha"]:
        raise ValueError("Projection changed")
    if destination.is_relative_to(root) or root.is_relative_to(destination):
        raise ValueError("Use a new output directory outside the original run")
    base = client = GuardedClient(cfg.model, cfg.baseline)
    client.validate_configuration()
    if "projection" in plan:
        client = WindowClient(client)
    if not destination.exists():
        destination.mkdir(parents=True)
        for sub in ("inputs", "frozen"):
            shutil.copytree(root / sub, destination / sub)
        write_json(destination / "plan.json", plan, destination)
    elif not (destination / "plan.json").exists() or read(destination / "plan.json") != plan:
        raise ValueError("Output already in use")
    pending = {(r["id"], r["arm"]): r for r in outcomes(root)}
    jobs = []
    for c in plan["cases"]:
        for arm in c["order"]:
            rel = Path("runs") / c["id"] / (arm + ".json.gz")
            target = destination / rel
            row = pending.get((c["id"], arm))
            if not row:
                if target.exists() and target.read_bytes() != (root / rel).read_bytes():
                    raise ValueError("Completed cell modified")
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    shutil.copyfile(root / rel, target)
            elif target.exists():
                continue
            elif scope == "all" or scope == row["reason"] or (scope == "small" and not c["huge"]):
                jobs.append((c, arm))
            elif (root / rel).exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / rel, target)
    def execute(job):
        if not base.blocked.is_set():
            run_arm(destination, job[0], cfg, job[1], client)

    if jobs:
        jobs.sort(key=lambda item: item[0]["id"] != "01_joint")
        execute(jobs[0])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(execute, jobs[1:]))
    if base.blocked.is_set():
        raise SystemExit("Gateway rejected a request. Stopped the retry queue.")
    write_json(destination / "retry.json", {"previous_plan_sha": sha((root / "plan.json").read_bytes()),
               "scope": scope, "previous_incomplete": list(pending.values())}, destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("--run-into", type=Path, help="Start paid retries and preserve the first attempt separately")
    p.add_argument("--scope", choices=["all", "small", "http", "deadline"], default="all")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    root = args.original.resolve()
    if args.run_into:
        rerun(root, args.run_into.resolve(), args.scope, args.workers)
    else:
        items = outcomes(root)
        write_json(root / "pending.json", items, root)
        print("Incomplete arms:", len(items), "in", len({x["id"] for x in items}), "cases")
