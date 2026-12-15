"""Historical numerical controls for offline experiments and imported starts only."""

from __future__ import annotations

import time

from .scheduling import ORDERS, exact_assignment_value, greedy_assignment, greedy_resource_order, improve_assignment, score_assignment


ORDER_RULES = {
    "regret_desc": "Descending gap between the largest and second-largest v[j]*P[i,j]; ties by resource ID.",
    "strength_desc": "Descending maximum v[j]*P[i,j]; ties by resource ID.",
    "input": "Resource IDs in input order.",
}


def greedy_portfolio(task, constraints=None):
    fixed = (constraints or {}).get("fixed_assignments", {})
    drafts = []
    for order in ORDERS:
        results = greedy_assignment(task, order)
        for resource, target in fixed.items():
            if not str(resource).isdigit() or not 1 <= int(resource) <= len(results) or type(target) is not int or not 1 <= target <= len(task.v):
                raise ValueError("Invalid fixed baseline assignment")
            results[int(resource) - 1] = target
        drafts.append({"order": order, "ordering_rule": ORDER_RULES[order],
                       "resource_order": [i + 1 for i in greedy_resource_order(task, order)],
                       "solution": {"results": results}, "objective_value": float(exact_assignment_value(task, results))})
    return drafts


def build_baseline(task, constraints=None, *, deadline=None):
    started = time.perf_counter()
    fixed = (constraints or {}).get("fixed_assignments", {})
    drafts = greedy_portfolio(task, constraints)
    selected = max(drafts, key=lambda item: item["objective_value"])
    score, order, initial = selected["objective_value"], selected["order"], selected["solution"]["results"]
    editable = [i for i in range(1, len(task.P) + 1) if str(i) not in {str(key) for key in fixed}]
    final, search = improve_assignment(task, initial, "relocate_then_swap", passes=2,
                                       editable_resources=editable, deadline=deadline if deadline is not None else float("inf"))
    return {"results": final}, {"method": "best of three fixed greedy orders, then two-pass relocation/swap",
                               "selected_order": order, "before_refinement": score,
                               "greedy_candidates": drafts,
                               "construction_rule": "Initially q[j]=1; assign each resource to argmax_j v[j]*q[j]*P[i,j], then q[j]*=1-P[i,j].",
                               "final_solution": {"results": list(final)},
                               "after_refinement": score_assignment(task, final), "search": search,
                               "elapsed_seconds": time.perf_counter() - started,
                               "qualification": "No universal 90% guarantee; compare against input-matched bounds offline."}
