"""Input-only upper bounds; no integer solutions, edits or move advice.

For p<1, a=-ln(1-p), any positive w gives the concave-tangent bound
sum_j(v-w+w*ln(w/v)) + sum_i max_j(a_ij*w_j). Fractional relaxation
only chooses the certificate weights. An outward-rounded Decimal evaluation
certifies the bound even if that optimization is stopped early.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import math
import time


def _weights(task, columns, iterations, deadline):
    edges = [[(j, -math.log1p(-row[j])) for j in columns if row[j] > 0] for row in task.P]
    scale = max(task.v)
    values = [v / scale for v in task.v]
    loads = [0.0] * len(values)
    for row in edges:
        for j, a in row:
            loads[j] += a / max(len(columns), 1)
    best, best_bound, completed = None, math.inf, 0
    for step in range(iterations + 1):
        weights = [values[j] * math.exp(-min(loads[j], 690)) if j in columns else 0.0 for j in range(len(values))]
        direction = [0.0] * len(values)
        linear = 0.0
        for row in edges:
            if row:
                j, a = max(row, key=lambda item: item[1] * weights[item[0]])
                direction[j] += a
                linear += a * weights[j]
        bound = math.fsum(values[j] - weights[j] - weights[j] * min(loads[j], 690) for j in columns) + linear
        if bound < best_bound:
            best_bound, best = bound, [min(loads[j], 690) for j in range(len(values))]
        if step == iterations or time.perf_counter() >= deadline:
            break
        delta = [direction[j] - loads[j] for j in range(len(values))]
        derivative = lambda t: math.fsum(values[j] * math.exp(-max(0, loads[j] + t * delta[j])) * delta[j] for j in columns)
        if derivative(0) <= 1e-12:
            break
        low, high = 0.0, 1.0
        if derivative(1) >= 0:
            low = 1.0
        else:
            for _ in range(36):
                middle = (low + high) / 2
                if derivative(middle) > 0:
                    low = middle
                else:
                    high = middle
        rate = (low + high) / 2
        loads = [max(0.0, loads[j] + rate * delta[j]) for j in range(len(values))]
        completed += 1
    # Decimal strings define the witness exactly; no fractional allocations are returned.
    return [str(max(float(task.v[j]) * math.exp(-best[j]), 1e-300)) if j in columns else "0"
            for j in range(len(values))], completed


def certify_upper_bound(task, *, iterations=160, seconds=None):
    """Return a scalar upper bound and an independently recheckable witness.

    Targets with a p=1 entry are bounded by their full value, avoiding infinite
    logarithms. A union bound and all-resources-per-target bound provide safe
    alternatives. None of the bounds depend on the candidate being evaluated.
    """
    started = time.perf_counter()
    certain = {j for j, value in enumerate(task.v) if value > 0 and any(row[j] == 1 for row in task.P)}
    columns = {j for j, value in enumerate(task.v) if value > 0 and j not in certain}
    weights, completed = _weights(task, columns, iterations, started + seconds if seconds is not None else math.inf)
    certificate = {"method": "outward-rounded concave tangent / union / target-cap minimum",
                   "precision": 80, "weights": weights, "certain_targets": [j + 1 for j in sorted(certain)],
                   "iterations": completed, "candidate_independent": True,
                   "scope": "F <= F* <= U; U need not be attainable. No feasible solution or next move is computed."}
    upper = verify_upper_bound(task, certificate)
    certificate.update({"upper_bound": upper, "elapsed_seconds": time.perf_counter() - started})
    return certificate


def verify_upper_bound(task, certificate):
    """Recompute the witness conservatively from exact decimal input literals."""
    with localcontext() as ctx:
        ctx.prec = certificate["precision"]
        ctx.rounding = ROUND_CEILING
        floor = ctx.copy()
        floor.rounding = ROUND_FLOOR
        zero, one = Decimal(0), Decimal(1)
        values = [Decimal(str(v)) for v in task.v]
        matrix = [[Decimal(str(p)) for p in row] for row in task.P]
        weights = [Decimal(w) for w in certificate["weights"]]
        if len(weights) != len(values) or any(not w.is_finite() or w < 0 for w in weights):
            raise ValueError("Invalid upper-bound weights")
        certain = {j for j, v in enumerate(values) if v > 0 and any(row[j] == 1 for row in matrix)}
        if certificate["certain_targets"] != [j + 1 for j in sorted(certain)]:
            raise ValueError("Upper-bound probability-one partition differs from the input")
        constant, total, target_cap = zero, zero, zero
        for j, value in enumerate(values):
            total = ctx.add(total, value)
            failure = one
            for row in matrix:
                failure = floor.multiply(failure, floor.subtract(one, row[j]))
            target_cap = ctx.add(target_cap, ctx.multiply(value, ctx.subtract(one, failure)))
            if j in certain:
                constant = ctx.add(constant, value)
            elif value > 0:
                weight = weights[j]
                if weight <= 0:
                    raise ValueError("Positive-value finite-log targets need positive weights")
                log_ratio = ctx.subtract(ctx.next_plus(ctx.ln(weight)), ctx.next_minus(ctx.ln(value)))
                term = ctx.add(ctx.subtract(value, weight), ctx.multiply(weight, log_ratio))
                constant = ctx.add(constant, term)
        cache, linear, union = {zero: zero}, zero, zero
        for row in matrix:
            best, union_best = zero, zero
            for j, p in enumerate(row):
                union_best = max(union_best, ctx.multiply(values[j], p))
                if j in certain or values[j] == 0:
                    continue
                if p not in cache:
                    complement_lower = floor.subtract(one, p)
                    log_lower = ctx.next_minus(ctx.ln(complement_lower))
                    cache[p] = ctx.minus(log_lower)
                best = max(best, ctx.multiply(cache[p], weights[j]))
            linear, union = ctx.add(linear, best), ctx.add(union, union_best)
        bound = min(total, target_cap, union, ctx.add(constant, linear))
        if bound == 0:
            return 0.0
        rounded = math.nextafter(float(bound), math.inf)
        if not math.isfinite(rounded):
            raise ValueError("Upper bound cannot be represented as a finite float")
        return rounded
