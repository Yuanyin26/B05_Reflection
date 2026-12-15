"""Submission-temperature comparison with controlled, forward-only graph snapshots."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import replace
import gzip
import json
from pathlib import Path
import shutil
import threading
import time

from run import (DATA, ROOT, HERE, ChatClient, ExperimentBudget, RuntimeConfig, ReflectionInput,
                 AdaptiveReflectionController, controls, load_case, prepare, read, sha, sources, variables, write_json)
from b05_reflection.memory.graph import store_graph
from b05_reflection.memory.ingest import ingest_replay
from b05_reflection.memory.reflections import GraphSession, reflection_graph
from b05_reflection.scenarios.simulate import simulate_directory

WIDTH = 5
ARMS = "BCD"
BLOCKED = threading.Event()


def configuration(out):
    cfg = RuntimeConfig.load(str(DATA), str(out), config_path=str(ROOT / "configs/submission.toml"),
                             env_file=str(ROOT / ".env") if (ROOT / ".env").exists() else None)
    if cfg.model.model != "qwen3.8-27b" or cfg.baseline.temperature != 0 or not cfg.reflection.knowledge_graph:
        raise ValueError("Use the frozen submission profile")
    return cfg


def trial_file(out, case, mode):
    return out / "runs" / case["id"] / (mode + ".json.gz")


def trace(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def settings(cfg, mode):
    return {**variables(cfg), "budget": {**variables(cfg)["budget"], "knowledge_graph": mode == "D"}}


def freeze(out, cfg):
    if not (out / "plan.json").is_file():
        prepare(out, cfg)
    plan = read(out / "plan.json")
    if plan["sources"] != sources():
        raise ValueError("Source differs from prepared baseline")
    # The preparation utility's historical sampling temperature never applies to these new runs.
    plan = {**plan, **variables(cfg), "width": WIDTH, "configurations": {m: settings(cfg, m) for m in ARMS},
            "driver_sha": sha(Path(__file__).read_bytes())}
    for i, case in enumerate(plan["cases"]):
        case.update(order=list(ARMS), wave=i // WIDTH)
    target = out / "design.json"
    if target.exists() and read(target) != plan:
        raise ValueError("Experimental design changed")
    if not target.exists():
        write_json(target, plan, out)
        shutil.copyfile(__file__, out / "source" / HERE.relative_to(ROOT) / "ablation.py")
    graph = out / "history"
    graph.mkdir(exist_ok=True)
    if not (graph / "0.db").exists():
        replay = graph / "public.json"
        scenes = {p.parent for p in (DATA / "beacon_race").rglob("scene_*.json")}
        if len(scenes) != 1:
            raise ValueError("Expected one public beacon scene collection")
        write_json(replay, simulate_directory(scenes.pop()), out)
        write_json(graph / "import.json", ingest_replay(replay, graph / "0.db"), out)
    return plan


def publish(out, wave, cases):
    """Construct the next snapshot in fixed plan order, independent of worker timing."""
    folder = out / "history"
    target = folder / f"{wave+1}.db"
    if target.is_file():
        return
    tmp = target.with_suffix(".building")
    shutil.copyfile(folder / f"{wave}.db", tmp)
    for case in cases:
        result = trace(trial_file(out, case, "D"))
        log = result["knowledge_graph"]
        if log["written"]:
            delta = reflection_graph(log["namespace"], log["task"], case["id"], result["reflection_history"])
            store_graph(tmp, delta)
    tmp.replace(target)


def batch_key(out, case, mode):
    # B and C share one 10-trial ledger. D reads one immutable graph per five trials.
    return out / f"ledger-{case['wave']}-{'D' if mode=='D' else 'BC'}"


def trial(out, cfg, client, case, mode):
    path = trial_file(out, case, mode)
    if BLOCKED.is_set() or path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    adapter, task, constraints, evaluation, frozen = load_case(out, case)
    start = time.perf_counter() - case["prep_seconds"]
    graph = None
    if mode == "D":
        # Read the previous wave's state, never the same wave's candidates or adjudication.
        db = path.parent / "working.db"
        shutil.copyfile(out / "history" / (str(case["wave"]) + ".db"), db)
        graph = GraphSession(db, adapter.namespace, task)
    profile = replace(cfg.reflection, knowledge_graph=graph is not None)
    budget = ExperimentBudget(batch_key(out, case, mode), cfg, start, None, task, "C" if graph else mode)
    request = ReflectionInput(task, constraints, frozen["initial"], evaluation_config=evaluation, budget=budget,
                              baseline_reference=frozen["baseline_reference"], graph=graph)
    print("start", case["id"], mode, flush=True)

    def complete(stage, number, messages, schema, timeout):
        response = client.complete(messages, schema, timeout_seconds=timeout)
        print("call", case["id"], mode, budget.used["llm"], stage, response.usage.get("total_tokens"),
              round(time.perf_counter() - start, 1), flush=True)
        return response

    if mode == "B":
        result = controls(adapter, request, complete, profile, mode)
    else:
        result = AdaptiveReflectionController(adapter, profile).run(request, complete, task_id=case["id"])
    elapsed = time.perf_counter() - start
    if result["initial_solution"] != frozen["initial"] or result["initial_score"] != frozen["evaluation"]["score"]:
        raise ValueError("Starting point changed")
    result.update(arm=mode, case=case["id"], input_sha=case["input_sha"], frozen_sha=case["frozen_sha"],
                  elapsed=elapsed, prep_seconds=case["prep_seconds"], configuration=settings(cfg, mode))
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf8", compresslevel=3) as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    tmp.replace(path)
    if graph:
        db.unlink(missing_ok=True)
    print("end", case["id"], mode, result["status"], result["initial_value"], result["final_value"],
          len(result["model_calls"]), round(elapsed, 1), result["termination_reason"], flush=True)
    if any(f"HTTP {code}" in str(result["errors"]) for code in (401, 402, 403, 429)):
        BLOCKED.set()


def execute(out, cfg, design, workers):
    client = ChatClient(cfg.model, cfg.baseline)
    client.validate_configuration()
    cases = design["cases"]
    missing = set()
    for case in cases:
        for mode in ARMS:
            path = trial_file(out, case, mode)
            if not path.exists():
                missing.add((case["id"], mode))
                continue
            old = trace(path)
            if old["configuration"] != settings(cfg, mode) or old["frozen_sha"] != case["frozen_sha"]:
                raise ValueError("Mismatched existing trial")
            ledger = ExperimentBudget(batch_key(out, case, mode), cfg, 0, None, None, mode).batch_tokens
            for call in old["model_calls"]:
                ledger.record(call.get("usage", {}), call["token_reserve"])
    waves = [cases[i:i+WIDTH] for i in range(0, len(cases), WIDTH)]
    queue = [(case, mode) for case in cases for mode in "CB" if (case["id"], mode) in missing]
    wave = 0
    pending = {}
    with ThreadPoolExecutor(workers) as pool:
        while not BLOCKED.is_set():
            while wave < len(waves) and all((c["id"], "D") not in missing for c in waves[wave]):
                publish(out, wave, waves[wave])
                wave += 1
            available = [(c, "D") for c in (waves[wave] if wave < len(waves) else [])
                         if (c["id"], "D") in missing and (c["id"], "D") not in pending.values()]
            while len(pending) < workers and (available or queue):
                c, mode = (available or queue).pop(0)
                pending[pool.submit(trial, out, cfg, client, c, mode)] = (c["id"], mode)
            if not pending:
                break
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                future.result()
                missing.remove(pending.pop(future))
    if BLOCKED.is_set() or missing:
        raise RuntimeError("Stopped dispatch. Inspect gateway or allowance before continuing.")
    print("All scheduled trials recorded.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    out = args.root.resolve()
    cfg = configuration(out)
    design = freeze(out, cfg)
    if args.run:
        execute(out, cfg, design, args.workers)
