import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import verify_adaptive_run as verifier

from b05_reflection.adaptive_runner import load_task
from b05_reflection.config import ReflectionConfig
from b05_reflection.reflection.adaptive import AdaptiveReflectionController
from b05_reflection.reflection.contracts import ReflectionInput


def model():
    return {"goal": "Maximize the given objective", "decomposition": [{"id": "main", "question": "Check the current decision", "depends_on": []}],
            "relations": [], "evaluation_criteria": [{"name": "objective", "description": "Environment score", "evidence_ids": ["task:specification"]}], "uncertainties": []}


def candidate(solution):
    return {"solution": solution}


def plan(**changes):
    candidates = changes.pop("candidates", [])
    selection = changes.pop("selection", {"candidate_id": None, "solution": candidates[0]["solution"] if candidates else None})
    requests = [{**item, "base_candidate_id": item.get("base_candidate_id")} for item in changes.pop("verification_requests", [])]
    decision = "query" if requests else "commit" if any(value is not None for value in selection.values()) else "stop"
    return {"decision": decision, "diagnosis": "Check the previous assumption and test a different proposal", "hypotheses": [],
            "model_revision": None, "verification_requests": requests, "selection": selection, "lessons": [], **changes}


def query(name, arguments, base=None):
    return plan(verification_requests=[{"name": name, "arguments": arguments, "purpose": "Verify a concrete hypothesis", "base_candidate_id": base}])


def choose(identifier):
    return plan(selection={"candidate_id": identifier, "solution": None})


def actions(changes):
    return [{"op": "withdraw", "resource_id": i} for i, _ in changes] + [
        {"op": "assign", "resource_id": i, "target_id": j} for i, j in changes]


def assignments(changes, document=None):
    problem = (document or barrier())["problem"]
    return [{"resource_id": i, "target_id": j, "expected_probability": problem["P"][i - 1][j - 1]}
            for i, j in changes]


def barrier():
    data = json.loads((ROOT / "data/synthetic/greedy-stress-v1/inputs/scene3_4_5_4.json").read_text(encoding="utf-8"))
    return {"task_type": "scheduling", "problem": data, "initial_solution": {"results": [2, 2, 1, 1, 3]}}


def run(replies, document=None, **settings):
    adapter, task, initial, constraints, evaluation = load_task(document or barrier())
    values = iter(replies)
    config = ReflectionConfig.from_settings({"max_rounds": 3, "max_llm_calls": 10, "max_tool_calls": 9, "max_environment_calls": 36, **settings})
    def complete(*args):
        value = next(values, plan())
        if isinstance(value, Exception):
            raise value
        return json.dumps(value)
    return AdaptiveReflectionController(adapter, config).run(ReflectionInput(task, constraints, initial, evaluation_config=evaluation), complete)
