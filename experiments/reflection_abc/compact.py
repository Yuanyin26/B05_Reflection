"""Scale sensitivity only. Same full assignment decisions, partial matrix view and compact prompts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import shutil

from run import ROOT, DATA, RuntimeConfig, read, run_arm, sha, sources, variables, write_json
from resume import GuardedClient


def view(payload):
    desc = payload["task"]
    p = desc["problem"].pop("P")
    start = payload["baseline_solution"]["results"]
    rows = [1 + i * len(p) // 16 for i in range(16)]
    columns = sorted({start[i-1] for i in rows})
    desc["problem"]["P_window"] = {str(i): {str(j): p[i-1][j-1] for j in columns} for i in rows}
    desc.pop("target_values", None)  # Same as v (in input order).
    desc["instruction"] = (
        "最大化全局F。每个资源只去一个目标，目标可共享。给定全量v、基线和等距16行及它们当前目标的P_window。"
        "键为从1开始的原始编号。窗口选择没有基于收益排序。缺失单元格可用read_data读取。"
        "稀疏改派优先用evaluate_actions并照抄expected_probability，无需重抄完整数百个编号。"
        "每次尽量给出具体改动试算，解释用短句。measure_marginals行数乘列数不得超过256。"
        "changes_from_baseline按资源编号列出相对于baseline_solution的所有新去向，空字典代表基线。"
    )
    desc["visible_assignment"] = {str(i): start[i-1] for i in rows}
    ref = payload["baseline_reference"]
    # Greedy references are projected as well. All 3 full allocations remain in the audit bundle.
    if all("solution" in item for item in ref["greedy_candidates"]):
        payload["baseline_reference"] = {
            "scope": "Full scores, assignments shown only on the 16 listed resource IDs.",
            "greedy_candidates": [
                {**{k: item[k] for k in ("order", "ordering_rule", "score", "objective_value")},
                 "visible_assignment": {str(i): item["solution"]["results"][i-1] for i in rows}}
                for item in ref["greedy_candidates"]]}
    for obj in [*payload.get("available_candidates", []), payload]:
        key = "current_solution" if obj is payload else "solution"
        if "results" not in obj[key]:
            continue
        actual = obj[key]["results"]
        changes = {str(i): b for i, (a, b) in enumerate(zip(start, actual), 1) if a != b}
        obj[key] = {"changes_from_baseline": changes}
    for spec in payload.get("tools", {}).values():
        if isinstance(spec, dict):
            spec.pop("arguments", None)
    return payload


class CompactClient(GuardedClient):
    projection = staticmethod(view)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    root = args.primary.resolve()
    out = root / "compact"
    plan = read(root / "plan.json")
    cfg = RuntimeConfig.load(str(DATA), str(out), config_path=str(ROOT / "configs/submission.toml"),
                             env_file=str(ROOT / ".env") if (ROOT / ".env").exists() else None)
    cfg = replace(cfg, baseline=replace(cfg.baseline, temperature=plan["generation"]["temperature"]))
    if plan["sources"] != sources() or any(plan[k] != v for k, v in variables(cfg).items()):
        raise ValueError("Experiment drift")
    plan["cases"] = [c for c in plan["cases"] if c["huge"]]
    plan["projection"] = {"rows": 16, "columns": "baseline destinations of these rows",
                          "code_sha": sha(Path(__file__).read_bytes())}
    if not (out / "plan.json").exists():
        for sub in ("inputs", "frozen"):
            (out / sub).mkdir(parents=True, exist_ok=True)
            for c in plan["cases"]:
                name = c["id"] + ".json"
                shutil.copyfile(root / sub / name, out / sub / name)
        shutil.copyfile(__file__, out / "compact.py")
        write_json(out / "plan.json", plan, out)
    elif read(out / "plan.json") != plan:
        raise ValueError("Compact plan changed")
    client = CompactClient(cfg.model, cfg.baseline)
    client.validate_configuration()

    def play(job):
        if not client.blocked.is_set():
            run_arm(out, job[0], cfg, job[1], client)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(play, [(c, a) for c in plan["cases"] for a in c["order"]]))
    if client.blocked.is_set():
        raise SystemExit("Stopped on gateway error")


if __name__ == "__main__":
    main()
