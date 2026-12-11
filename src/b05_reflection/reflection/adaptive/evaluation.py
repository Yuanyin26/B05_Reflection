"""Cached environment observations and adapter-defined acceptance decisions."""

from __future__ import annotations

import copy
import hashlib
import json
import math


def identity(solution: dict) -> str:
    if not isinstance(solution, dict):
        raise ValueError("A solution must be a JSON object")
    return hashlib.sha256(json.dumps(solution, sort_keys=True, allow_nan=False).encode()).hexdigest()


class TaskEvaluator:
    def __init__(self, adapter, request, budget):
        self.adapter, self.request, self.budget = adapter, request, budget
        self.history, self.cache = [], {}

    def evaluate(self, solution: dict) -> dict:
        self.budget.check_time()
        key = identity(solution)
        violations = self.adapter.check_constraints(self.request.task, copy.deepcopy(solution), self.request.constraints)
        if violations:
            raise ValueError("; ".join(violations))
        if key not in self.cache:
            self.budget.consume("environment")
            result = self.adapter.evaluate(self.request.task, copy.deepcopy(solution), self.request.evaluation_config)
            if not isinstance(result, dict) or not isinstance(result.get("metrics", {}), dict):
                raise ValueError("Environment evaluation must be an object with metrics")
            score = result.get("score")
            if score is not None and (type(score) not in (int, float) or not math.isfinite(score)):
                raise ValueError("Optional evaluation score must be finite")
            json.dumps(result, allow_nan=False)
            result = {**result, "id": f"evaluation:{len(self.history) + 1}", "solution_id": key,
                      "solution": copy.deepcopy(solution), "constraint_violations": []}
            self.history.append(copy.deepcopy(result))
            self.cache[key] = copy.deepcopy(result)
        return copy.deepcopy(self.cache[key])

    @staticmethod
    def compact(evaluation: dict | None) -> dict | None:
        return {key: value for key, value in evaluation.items() if key != "solution"} if evaluation else None

    def assess(self, before: dict, after: dict) -> dict:
        result = self.adapter.assess(self.request.task, copy.deepcopy(before), copy.deepcopy(after), self.request.evaluation_config)
        if result.get("verdict") not in {"improved", "equivalent", "worse", "unknown"} or type(result.get("verified")) is not bool:
            raise ValueError("Adapter must return a verdict and an explicit verified flag")
        json.dumps(result, allow_nan=False)
        return result
