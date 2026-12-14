"""Frozen, paired A/B/C evaluation. Only --run contacts the configured model."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import threading
import time
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from b05_reflection.adaptive_runner import load_task
from b05_reflection.baseline import build_baseline
from b05_reflection.config import RuntimeConfig
from b05_reflection.io import write_json
from b05_reflection.llm import ChatClient
from b05_reflection.reflection.adaptive import AdaptiveReflectionController
from b05_reflection.reflection.budget import Budget, TokenLedger
from b05_reflection.reflection.adaptive.prompt import assignment_view, encode
from b05_reflection.reflection.contracts import ReflectionInput
from b05_reflection.scenarios import load_scene
import beacon_adapter
from controls import controls

DATA = ROOT / "data"
GROUPS = {"public": "local/official", "stress": "synthetic/greedy-stress-v1/inputs",
          "extra": "synthetic/reflection-abc-v1/inputs", "example": "examples",
          "adaptive": "adaptive_examples", "beacon": "beacon_race"}
SEED = 20261214


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def sources():
    files = [*sorted((ROOT / "src").rglob("*.py")), ROOT / "configs/submission.toml",
             *(HERE / f for f in ("controls.py", "beacon_adapter.py", "run.py", "generate.py"))]
    return {p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in files}


def setup(case, path):
    return beacon_adapter.prepare(load_scene(path)) if case["group"] == "beacon" else load_task(read(path))


def variables(cfg):
    return {"model": cfg.model.model, "generation": asdict(cfg.baseline),
            "budget": asdict(replace(cfg.reflection, knowledge_graph=False)), "matrix_view": "submission",
            "provider_options": {k: v for k, v in ChatClient(cfg.model, cfg.baseline).payload([], {}).items()
                                 if k not in ("messages", "model", "temperature", "max_tokens")}}


def prepare(out, cfg):
    plan = out / "plan.json"
    if plan.exists():
        raise ValueError("Plan exists. Use --run to resume or choose a fresh directory.")
    with zipfile.ZipFile(DATA / "reference/public-cases.zip") as archive:
        for entry in archive.namelist():
            if entry.startswith("run/inputs/") and entry.endswith(".json"):
                path = DATA / GROUPS["public"] / Path(entry).name
                raw = archive.read(entry)
                if path.exists() and path.read_bytes() != raw:
                    raise ValueError("Local public input differs from portable reference")
                target = out / "inputs" / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
    cases = []
    for group, location in GROUPS.items():
        files = sorted((DATA / location).rglob("*.json"))
        if group == "public":
            files = sorted({x.name: x for x in [*(out / "inputs").glob("scene[12]_*.json"), *files]}.values())
        if not files:
            raise ValueError("Missing data: " + group)
        for path in files:
            target = out / "inputs" / path.name
            if any(c["id"] == path.stem for c in cases):
                raise ValueError("Duplicate case identifier")
            if path != target:
                shutil.copyfile(path, target)
            case = {"id": path.stem, "group": group, "input_sha": sha(target.read_bytes()),
                    "source": path.relative_to(ROOT).as_posix() if path != target else "data/reference/public-cases.zip"}
            started = time.perf_counter()
            adapter, task, initial, constraints, evaluation = setup(case, target)
            info = {}
            if initial is None:
                initial, info = build_baseline(task, constraints)
            if adapter.check_constraints(task, initial, constraints):
                raise ValueError("Invalid baseline")
            score = adapter.evaluate(task, initial, evaluation)
            bound = adapter.upper_certificate(task) if hasattr(adapter, "upper_certificate") else None
            frozen = {"initial": initial, "baseline_reference": info, "upper": bound, "evaluation": score}
            write_json(out / "frozen" / path.name, frozen, out)
            case.update(kind=adapter.namespace, prep_seconds=time.perf_counter() - started,
                        frozen_sha=sha((out / "frozen" / path.name).read_bytes()),
                        huge=hasattr(task, "shape") and task.shape[0] >= 400)
            cases.append(case)
            print("fixed", path.name, round(score["score"], 6), round(case["prep_seconds"], 2), flush=True)
    rng = random.Random(SEED)
    rng.shuffle(cases)
    for case in cases:
        case["order"] = rng.sample(list("ABC"), 3)
    snapshot = sources()
    for path in snapshot:
        dest = out / "source" / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, dest)
    write_json(plan, {"cases": cases, "seed": SEED, **variables(cfg), "sources": snapshot}, out)


def load_case(out, case):
    path = out / "inputs" / (case["id"] + ".json")
    ref = out / "frozen" / path.name
    if sha(path.read_bytes()) != case["input_sha"] or sha(ref.read_bytes()) != case["frozen_sha"]:
        raise ValueError("Input or frozen start changed")
    adapter, task, _, constraints, evaluation = setup(case, path)
    frozen = read(ref)
    if frozen["upper"]:
        # Use the exact same input-only U. The controller only exposes the scalar.
        adapter._bound_task, adapter._upper_certificate = task, frozen["upper"]
    return adapter, task, constraints, evaluation, frozen


class WorkerLedger(TokenLedger):
    pending = 0

    def check(self, reserve, scope):
        super().check(self.pending + reserve, scope)


class ExperimentBudget(Budget):
    """Account for in-flight requests across all A/B/C workers in a single run."""

    lock = threading.Lock()
    ledgers = {}

    def __init__(self, out, cfg, started, projection, task, arm):
        with self.lock:
            pool = self.ledgers.setdefault(out, WorkerLedger(cfg.reflection.max_batch_tokens))
        super().__init__(cfg.reflection, started=started, batch_tokens=pool, output_limit=cfg.baseline.max_tokens,
                         send_schema=cfg.model.use_json_schema)
        self.projection, self.task, self.arm = projection, task, arm

    def admit_model(self, messages, schema):
        if self.projection or self.arm != "C":
            payload = json.loads(messages[-1]["content"])
            if self.projection:
                problem = payload["task"]["problem"]
                problem["P"] = self.task.P
                problem.pop("P_window", None)
                self.projection(payload)
            else:
                assignment_view(payload)
            messages[-1]["content"] = encode(payload)
        with self.lock:
            reserve = super().admit_model(messages, schema)
            self.batch_tokens.pending += reserve
            return reserve

    def account_model(self, usage, reserve):
        with self.lock:
            self.batch_tokens.pending -= reserve
            super().account_model(usage, reserve)


def run_arm(out, case, cfg, mode, client):
    tag = case["id"] + "/" + mode
    path = out / "runs" / (tag + ".json.gz")
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    adapter, task, constraints, config, frozen = load_case(out, case)
    settings = replace(cfg.reflection, knowledge_graph=False)
    start = time.perf_counter() - case["prep_seconds"]
    budget = ExperimentBudget(out, cfg, start, getattr(client, "projection", None), task, mode)
    req = ReflectionInput(task, constraints, frozen["initial"], evaluation_config=config,
                          budget=budget, baseline_reference=frozen["baseline_reference"])
    print("start", tag, flush=True)

    def complete(stage, number, messages, schema, timeout):
        response = client.complete(messages, schema, timeout_seconds=timeout)
        print("call", tag, budget.used["llm"], stage, response.usage.get("total_tokens"),
              round(time.perf_counter() - start, 1), flush=True)
        return response

    if mode == "C":
        result = AdaptiveReflectionController(adapter, settings).run(req, complete, task_id=case["id"])
    else:
        result = controls(adapter, req, complete, settings, mode)
    elapsed = time.perf_counter() - start
    if result["initial_solution"] != frozen["initial"] or result["initial_score"] != frozen["evaluation"]["score"]:
        raise ValueError("Starting point changed")
    result.update(arm=mode, case=case["id"], input_sha=case["input_sha"], frozen_sha=case["frozen_sha"],
                  elapsed=elapsed, prep_seconds=case["prep_seconds"], configuration=variables(cfg))
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf8", compresslevel=3) as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    tmp.replace(path)
    print("end", tag, result["status"], result["initial_value"], result["final_value"],
          len(result["model_calls"]), round(elapsed, 1), result["termination_reason"], flush=True)


def run(out, cfg, args):
    plan = read(out / "plan.json")
    if plan["sources"] != sources() or any(plan[k] != v for k, v in variables(cfg).items()):
        raise ValueError("Source, model or budget changed. Use a new output directory.")
    client = ChatClient(cfg.model, cfg.baseline)
    client.validate_configuration()
    jobs = [(c, mode) for c in plan["cases"]
            if (not args.cases or c["id"] in args.cases)
            and (args.size == "all" or c["huge"] == (args.size == "large"))
            for mode in c["order"] if mode in args.arms]
    if not jobs:
        raise ValueError("No matching cases")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_arm, out, c, cfg, mode, client) for c, mode in jobs]
        for future in as_completed(futures):
            future.result()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--run", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--arms", default="ABC")
    p.add_argument("--size", choices=("small", "large", "all"), default="all")
    p.add_argument("--cases", nargs="+")
    args = p.parse_args()
    out = args.output.resolve()
    cfg = RuntimeConfig.load(str(DATA), str(out), config_path=str(ROOT / "configs/submission.toml"),
                             env_file=str(ROOT / ".env") if (ROOT / ".env").exists() else None)
    cfg = replace(cfg, baseline=replace(cfg.baseline, temperature=0.4))
    if cfg.model.model != "qwen3.8-27b":
        raise ValueError("Use the predeclared Qwen model")
    if args.prepare:
        prepare(out, cfg)
    else:
        run(out, cfg, args)


if __name__ == "__main__":
    main()
