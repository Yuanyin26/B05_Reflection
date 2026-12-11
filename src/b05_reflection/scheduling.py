"""Resource assignment and exact feedback for P/v scheduling tasks.

Public assignments use one-based target identifiers. Each resource serves one
target; different resources may serve the same target. Outcomes are treated as
independent, following the supplied benchmark objective.
"""

from __future__ import annotations

import heapq
import math
import time
from fractions import Fraction
from typing import Callable, Sequence

from .matrix_input import MatrixInput


ORDERS = ("regret_desc", "strength_desc", "input")
STRATEGIES = ("relocate_then_swap", "swap_then_relocate", "relocate", "swap")
EPSILON = 1e-9


def validate_problem(problem: MatrixInput) -> None:
    if any(not 0 <= p <= 1 for row in problem.P for p in row):
        raise ValueError("Scheduling probabilities P must lie in [0, 1]")
    if any(v < 0 for v in problem.v) or not math.isfinite(math.fsum(problem.v)) or math.fsum(problem.v) <= 0:
        raise ValueError("Scheduling values v must be nonnegative with a positive finite sum")


def validate_assignment(problem: MatrixInput, results: Sequence[int]) -> None:
    n, m = problem.shape
    if len(results) != n or any(type(j) is not int or not 1 <= j <= m for j in results):
        raise ValueError("results must contain one integer in 1..len(v) for every resource")


def residuals(problem: MatrixInput, results: Sequence[int]) -> list[float]:
    validate_assignment(problem, results)
    q = [1.0] * len(problem.v)
    for i, target in enumerate(results):
        q[target - 1] *= 1.0 - problem.P[i][target - 1]
    return q


def score_assignment(problem: MatrixInput, results: Sequence[int]) -> float:
    q = residuals(problem, results)
    return math.fsum(v * (1.0 - failure) for v, failure in zip(problem.v, q))


def exact_assignment_value(problem: MatrixInput, results: Sequence[int]) -> Fraction:
    """Interpret JSON numeric literals as exact decimal rationals for validation."""
    validate_assignment(problem, results)
    failures = [Fraction(1) for _ in problem.v]
    for row, target in zip(problem.P, results):
        failures[target - 1] *= 1 - Fraction(str(row[target - 1]))
    return sum((Fraction(str(v)) * (1 - q) for v, q in zip(problem.v, failures)), Fraction(0))


def greedy_resource_order(problem: MatrixInput, order: str = "regret_desc") -> list[int]:
    if order not in ORDERS:
        raise ValueError("Unknown greedy resource order")
    rows = list(range(len(problem.P)))
    if order != "input":
        priorities = []
        for i, row in enumerate(problem.P):
            best = heapq.nlargest(2, (p * v for p, v in zip(row, problem.v)))
            priority = best[0] - (best[1] if len(best) > 1 else 0.0) if order == "regret_desc" else best[0]
            priorities.append((priority, i))
        rows = [i for _, i in sorted(priorities, key=lambda entry: (-entry[0], entry[1]))]
    return rows


def greedy_assignment(problem: MatrixInput, order: str = "regret_desc") -> list[int]:
    """A marginal-gain greedy constructor with reproducible resource order."""
    rows = greedy_resource_order(problem, order)
    q = [1.0] * len(problem.v)
    result = [1] * len(problem.P)
    for i in rows:
        j = max(range(len(problem.v)), key=lambda j: problem.v[j] * q[j] * problem.P[i][j])
        result[i] = j + 1
        q[j] *= 1.0 - problem.P[i][j]
    return result


class AssignmentState:
    def __init__(self, problem: MatrixInput, results: Sequence[int]):
        validate_assignment(problem, results)
        self.problem = problem
        self.targets = [j - 1 for j in results]
        self.members = [set() for _ in problem.v]
        for i, j in enumerate(self.targets):
            self.members[j].add(i)
        self.q = residuals(problem, results)

    def without(self, target: int, resource: int) -> float:
        # Recompute rather than divide, so probabilities equal to one are safe.
        return math.prod(1.0 - self.problem.P[k][target] for k in sorted(self.members[target]) if k != resource)

    def refresh(self, *targets: int) -> None:
        for j in targets:
            self.q[j] = math.prod(1.0 - self.problem.P[i][j] for i in sorted(self.members[j]))

    def move(self, resource: int, target: int) -> None:
        old = self.targets[resource]
        self.members[old].remove(resource)
        self.members[target].add(resource)
        self.targets[resource] = target
        self.refresh(old, target)

    def swap(self, first: int, second: int) -> None:
        a, b = self.targets[first], self.targets[second]
        self.members[a].remove(first)
        self.members[b].remove(second)
        self.members[a].add(second)
        self.members[b].add(first)
        self.targets[first], self.targets[second] = b, a
        self.refresh(a, b)

    def results(self) -> list[int]:
        return [j + 1 for j in self.targets]


def improve_assignment(
    problem: MatrixInput, initial: Sequence[int], strategy: str,
    *, focus_targets: Sequence[int] = (), passes: int = 2,
    deadline: float = math.inf, clock: Callable[[], float] = time.perf_counter,
    editable_resources: Sequence[int] | None = None,
) -> tuple[list[int], dict]:
    """Positive-gain coordinate moves and pair swaps, bounded by a deadline."""
    if strategy not in STRATEGIES:
        raise ValueError("Unknown search strategy")
    if type(passes) is not int or not 1 <= passes <= 4:
        raise ValueError("Search passes must be an integer in 1..4")
    if any(type(j) is not int or not 1 <= j <= len(problem.v) for j in focus_targets):
        raise ValueError("Focus targets must be one-based target identifiers")
    if editable_resources is not None and (any(type(i) is not int or not 1 <= i <= len(problem.P) for i in editable_resources)
                                           or len(set(editable_resources)) != len(editable_resources)):
        raise ValueError("Editable resources must be distinct one-based resource identifiers")
    editable = list(range(len(problem.P))) if editable_resources is None else [i - 1 for i in editable_resources]
    started = clock()
    state = AssignmentState(problem, initial)
    before = score_assignment(problem, initial)
    focused = set(focus_targets)
    moved = swapped = evaluations = completed = 0
    expired = False
    operations = strategy.split("_then_")
    for _ in range(passes):
        changes_before = moved + swapped
        for operation in operations:
            resources = sorted(editable, key=lambda i: (state.targets[i] + 1 not in focused, i))
            for position, i in enumerate(resources):
                if clock() >= deadline:
                    expired = True
                    break
                a = state.targets[i]
                qa = state.without(a, i)
                if operation == "relocate":
                    loss = problem.v[a] * (qa - state.q[a])
                    gain, destination = EPSILON, None
                    for b, value in enumerate(problem.v):
                        if b == a:
                            continue
                        evaluations += 1
                        delta = value * state.q[b] * problem.P[i][b] - loss
                        if delta > gain:
                            gain, destination = delta, b
                    if destination is not None:
                        state.move(i, destination)
                        moved += 1
                else:
                    gain, partner = EPSILON, None
                    for k in resources[position + 1:]:
                        b = state.targets[k]
                        if a == b:
                            continue
                        evaluations += 1
                        qb = state.without(b, k)
                        next_a = qa * (1.0 - problem.P[k][a])
                        next_b = qb * (1.0 - problem.P[i][b])
                        delta = problem.v[a] * (state.q[a] - next_a) + problem.v[b] * (state.q[b] - next_b)
                        if delta > gain:
                            gain, partner = delta, k
                    if partner is not None:
                        state.swap(i, partner)
                        swapped += 1
            if expired:
                break
        completed += 1
        if expired or moved + swapped == changes_before:
            break
    result = state.results()
    after = score_assignment(problem, result)
    reverted = after + EPSILON < before
    if reverted:
        result, after = list(initial), before
    return result, {
        "strategy": strategy, "focus_targets": list(focus_targets),
        "max_passes": passes, "completed_passes": completed,
        "relocations": moved, "swaps": swapped, "candidate_evaluations": evaluations,
        "deadline_reached": expired, "reverted": reverted,
        "score_before": before, "score_after": after,
        "elapsed_seconds": clock() - started,
        "editable_resources": [i + 1 for i in editable],
    }


def input_summary(problem: MatrixInput) -> dict:
    n, m = problem.shape
    all_p = [p for row in problem.P for p in row]
    return {
        "resources": n, "targets": m, "total_value": math.fsum(problem.v),
        "probability_min": min(all_p), "probability_max": max(all_p),
        "probability_mean": math.fsum(all_p) / len(all_p),
        "zero_probability_entries": sum(p == 0 for p in all_p),
        "value_min": min(problem.v), "value_max": max(problem.v),
        "target_values": {str(j + 1): value for j, value in enumerate(problem.v)},
    }
