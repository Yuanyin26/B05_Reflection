"""Two primitive actions, evaluated only after a complete transaction."""

from __future__ import annotations

import math

from .reflection.adaptive.protocol import array, obj, validate
from .scheduling import validate_assignment


def actions_schema(task):
    n, m = task.shape
    resource = {"type": "integer", "minimum": 1, "maximum": n}
    target = {"type": "integer", "minimum": 1, "maximum": m}
    return array({"anyOf": [
        obj({"op": {"type": "string", "enum": ["withdraw"]}, "resource_id": resource}),
        obj({"op": {"type": "string", "enum": ["assign"]}, "resource_id": resource, "target_id": target}),
    ]}, max(4 * n, 4))


def assignment_plan_schema(task):
    n, m = task.shape
    return array(obj({
        "resource_id": {"type": "integer", "minimum": 1, "maximum": n},
        "target_id": {"type": "integer", "minimum": 1, "maximum": m},
        "expected_probability": {"type": "number", "minimum": 0, "maximum": 1,
                                 "description": "Copy P[resource_id-1][target_id-1] from the input; this premise is checked before execution."},
    }), n)


def apply_assignment_plan(task, solution, assignments):
    """Compile the model's chosen destinations, never choose destinations for it.

    Check the model's numerical premises before executing either primitive. Zero
    probabilities and losing/joint moves are legal when stated accurately.
    """
    validate(assignments, assignment_plan_schema(task), "assignments")
    resources = [item["resource_id"] for item in assignments]
    if len(set(resources)) != len(resources):
        raise ValueError("Declare each resource at most once in an assignment plan")
    checks, errors = [], []
    for item in assignments:
        i, j = item["resource_id"], item["target_id"]
        actual = task.P[i - 1][j - 1]
        if not math.isclose(item["expected_probability"], actual, rel_tol=0, abs_tol=1e-12):
            errors.append(f"resource {i} -> target {j}: expected_probability={item['expected_probability']}, actual P={actual}")
    if errors:
        raise ValueError("Probability premise mismatch; no actions executed. Recheck the chosen IDs and input cells: " + "; ".join(errors))
    # The primitive executor validates the base, even for an empty plan.
    apply_assignment_actions(task, solution, [])
    actions = []
    for item in assignments:
        i, j = item["resource_id"], item["target_id"]
        before = solution["results"][i - 1]
        checks.append({"resource_id": i, "from_target": before, "target_id": j,
                       "from_probability": task.P[i - 1][before - 1],
                       "probability": task.P[i - 1][j - 1], "target_value": task.v[j - 1],
                       "changed": before != j})
        if before != j:
            actions.extend([{"op": "withdraw", "resource_id": i},
                            {"op": "assign", "resource_id": i, "target_id": j}])
    result = apply_assignment_actions(task, solution, actions)
    return {**result, "assignment_checks": checks, "executed_actions": actions}


def apply_assignment_actions(task, solution, actions):
    """Drafts may be incomplete; final assignments must be complete and valid.

    All state is local. No scoring, search, recommendations or adoption occurs.
    Any valid allocation is reachable by withdrawing and assigning its differences.
    """
    if not isinstance(solution, dict) or set(solution) != {"results"} or not isinstance(solution["results"], list):
        raise ValueError("A base solution containing only a results array is required")
    validate_assignment(task, solution["results"])
    validate(actions, actions_schema(task), "actions")
    original = solution["results"]
    edited = list(original)
    for action in actions:
        index = action["resource_id"] - 1
        if action["op"] == "withdraw":
            if edited[index] is None:
                raise ValueError("Cannot withdraw an already unassigned resource")
            edited[index] = None
        else:
            if edited[index] is not None:
                raise ValueError("Withdraw the resource before assigning it to a target")
            edited[index] = action["target_id"]
    if any(target is None for target in edited):
        raise ValueError("The final draft has unassigned resources; finish the batch before evaluation")
    validate_assignment(task, edited)
    changes = {str(i + 1): {"from_target": before, "to_target": after}
               for i, (before, after) in enumerate(zip(original, edited)) if before != after}
    return {"solution": {"results": edited}, "changes_by_resource": changes,
            "changed_count": len(changes), "action_count": len(actions), "executor_objective_evaluations": 0,
            "adopted": False}
