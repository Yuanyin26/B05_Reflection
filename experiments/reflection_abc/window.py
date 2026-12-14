"""Separate large-input sensitivity run. Only the LLM's view changes; all scores use full P."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import shutil

from run import HERE, ROOT, DATA, ChatClient, RuntimeConfig, read, run_arm, sha, sources, variables, write_json


def project(payload):
    description = payload["task"]
    p = description["problem"].pop("P")
    base = payload["baseline_solution"]["results"]
    ids = [i * len(p) // 24 + 1 for i in range(24)]
    targets = sorted({base[i - 1] for i in ids})
    description["instruction"] = (
        "Maximize expected service value. Each resource serves exactly one target; targets may be shared. "
        "Large-input view: all v and baseline assignments; P is shown only for 24 evenly spaced row IDs "
        "and their baseline destinations. These are not recommended moves. P_window keys are one-based strings. "
        "Use read_data for other cells. All edits and scoring use the ORIGINAL full matrix. "
        "For sparse edits prefer evaluate_actions with exact expected_probability instead of recopying hundreds of IDs."
    )
    description["problem"]["P_window"] = {str(i): {str(j): p[i - 1][j - 1] for j in targets} for i in ids}
    return payload


class WindowClient:
    projection = staticmethod(project)

    def __init__(self, client):
        self.client = client

    def complete(self, messages, schema, *, timeout_seconds):
        return self.client.complete(messages, schema, timeout_seconds=timeout_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    primary = args.primary.resolve()
    out = primary / "window"
    plan = read(primary / "plan.json")
    cfg = RuntimeConfig.load(str(DATA), str(out), config_path=str(ROOT / "configs/submission.toml"),
                             env_file=str(ROOT / ".env") if (ROOT / ".env").exists() else None)
    cfg = replace(cfg, baseline=replace(cfg.baseline, temperature=plan["generation"]["temperature"]))
    if sources() != plan["sources"] or any(plan[k] != v for k, v in variables(cfg).items()):
        raise ValueError("Experiment drift")
    plan["cases"] = [c for c in plan["cases"] if c["huge"]]
    code = HERE / "window.py"
    plan["projection"] = {"rows": 24, "columns": "baseline destinations of these rows",
                          "code_sha": sha(code.read_bytes())}
    if not (out / "plan.json").exists():
        for folder in ("inputs", "frozen"):
            (out / folder).mkdir(parents=True, exist_ok=True)
            for c in plan["cases"]:
                filename = c["id"] + ".json"
                shutil.copyfile(primary / folder / filename, out / folder / filename)
        shutil.copyfile(code, out / code.name)
        write_json(out / "plan.json", plan, out)
    elif read(out / "plan.json") != plan:
        raise ValueError("Window plan changed")
    base = ChatClient(cfg.model, cfg.baseline)
    base.validate_configuration()
    client = WindowClient(base)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_arm, out, case, cfg, arm, client)
                for case in plan["cases"] for arm in case["order"]]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
