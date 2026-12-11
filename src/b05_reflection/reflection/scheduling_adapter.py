"""Local deterministic P/v adapter, independent of a competition environment API."""

from __future__ import annotations

from ..scheduling import (
    input_summary,
    residuals, score_assignment, validate_assignment,
)


class SchedulingAdapter:
    def describe(self, task):
        return input_summary(task)

    def check_constraints(self, task, solution, constraints):
        if constraints.get("one_target_per_resource", True) is not True or constraints.get("identifier_base", 1) != 1:
            return ["Unsupported scheduling constraints"]
        unknown = set(constraints) - {"one_target_per_resource", "identifier_base", "fixed_assignments"}
        if unknown:
            return ["Unsupported hard constraints: " + ", ".join(sorted(unknown))]
        try:
            if not isinstance(solution, dict) or set(solution) != {"results"} or not isinstance(solution["results"], list):
                raise ValueError("Solution must be an object containing only a results array")
            validate_assignment(task, solution["results"])
            fixed = constraints.get("fixed_assignments", {})
            if not isinstance(fixed, dict):
                raise ValueError("fixed_assignments must map resource IDs to target IDs")
            for key, target in fixed.items():
                if not str(key).isdigit() or not 1 <= int(key) <= len(task.P) or type(target) is not int or not 1 <= target <= len(task.v):
                    raise ValueError("Invalid fixed assignment constraint")
                if solution["results"][int(key) - 1] != target:
                    raise ValueError("Fixed assignment constraint violated")
        except (ValueError, TypeError) as exc:
            return [str(exc)]
        return []

    def evaluate(self, task, solution, evaluation_config):
        if set(evaluation_config) - {"max_probability_drop"}:
            raise ValueError("Unsupported scheduling evaluation configuration")
        guard = evaluation_config.get("max_probability_drop")
        if guard is not None and (type(guard) not in (int, float) or not 0 <= guard <= 1):
            raise ValueError("max_probability_drop must lie in [0, 1]")
        q = residuals(task, solution["results"])
        score = score_assignment(task, solution["results"])
        total = sum(task.v)
        return {"score": score, "metrics": {
            "value_fraction": score / total,
            "target_success_probabilities": [1 - failure for failure in q],
            "target_expected_values": [v * (1 - failure) for v, failure in zip(task.v, q)],
        }}

    def diagnostics(self, task, solution):
        return {"scope": "Given objective only; no optimizer hints."}

    def compare(self, task, first, second):
        changed = [{"resource": i + 1, "from_target": a, "to_target": b}
                   for i, (a, b) in enumerate(zip(first["results"], second["results"])) if a != b]
        return {"changed_resources": changed, "changed_count": len(changed)}

    @staticmethod
    def _ids(value, maximum, limit):
        if not isinstance(value, list) or len(value) > limit or any(type(i) is not int or not 1 <= i <= maximum for i in value) or len(set(value)) != len(value):
            raise ValueError("Invalid or excessive one-based IDs")
