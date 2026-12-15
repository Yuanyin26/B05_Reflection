"""Additional paired C variant. Only active_verification changes. Scores after commits remain visible."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
import shutil

from ablation import (BLOCKED, ChatClient, ExperimentBudget, ROOT, HERE, batch_key, configuration,
                      freeze, read, settings, sha, trace, trial, trial_file, write_json)


def execute(out, workers, live):
    base = configuration(out)
    design = freeze(out, base)
    cfg = replace(base, reflection=replace(base.reflection, active_verification=False))
    dst = out / "no-probes"
    config = settings(cfg, "C")
    assert config["budget"]["active_verification"] is False
    assert not config["budget"]["knowledge_graph"]
    plan = {"arm": "E", "stored_as": "C", "configuration": config, "driver_sha": sha(Path(__file__).read_bytes()),
            "paired_design_sha": sha((out / "design.json").read_bytes())}
    if (dst / "design.json").exists():
        if read(dst / "design.json") != plan:
            raise ValueError("No-probe design changed")
    else:
        write_json(dst / "design.json", plan, dst)
        shutil.copyfile(__file__, out / "source" / HERE.relative_to(ROOT) / "no_probes.py")
    cases = design["cases"]
    for case in cases:
        for sub, key in [("inputs", "input_sha"), ("frozen", "frozen_sha")]:
            entry = Path(sub) / (case["id"] + ".json")
            if not (dst / entry).exists():
                (dst / sub).mkdir(exist_ok=True)
                shutil.copyfile(out / entry, dst / entry)
            if sha((dst / entry).read_bytes()) != case[key]:
                raise ValueError("Paired input changed")
        path = trial_file(dst, case, "C")
        if path.exists():
            prev = trace(path)
            if prev["configuration"] != config:
                raise ValueError("Existing case has different settings")
            ledger = ExperimentBudget(batch_key(dst, case, "C"), cfg, 0, None, None, "C").batch_tokens
            for call in prev["model_calls"]:
                ledger.record(call.get("usage", {}), call["token_reserve"])
    if live:
        client = ChatClient(cfg.model, cfg.baseline)
        client.validate_configuration()
        with ThreadPoolExecutor(workers) as pool:
            jobs = [pool.submit(trial, dst, cfg, client, c, "C") for c in cases]
            for worker in as_completed(jobs):
                worker.result()
        if BLOCKED.is_set() or any(not trial_file(dst, c, "C").exists() for c in cases):
            raise RuntimeError("Inspect failed requests before continuing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    execute(args.root.resolve(), args.workers, args.run)
