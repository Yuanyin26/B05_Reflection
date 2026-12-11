"""Independently check saved B05 upper-bound witnesses; no model/API calls.

For a_ij=-ln(1-p_ij), every positive weight vector w gives the bound
sum_j(v_j-w_j+w_j*ln(w_j/v_j)) + sum_i max_j(a_ij*w_j).
This follows by taking a tangent of the concave function v_j*(1-exp(-s)).
The saved instances have p<1. Numeric literals are exact decimal rationals.
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile


def check_saved_bounds(root: Path) -> dict:
    directory = root / "data" / "reference"
    report = json.loads((directory / "optimality_bounds.json").read_text(encoding="utf-8"))
    checked = []
    with ZipFile(directory / "public-cases.zip") as archive:
        for case in report["cases"]:
            name = case["file"]
            raw = archive.read("run/inputs/" + name)
            assert hashlib.sha256(raw).hexdigest() == case["input_sha256"], name
            task = json.loads(raw, parse_float=Decimal, parse_int=Decimal)
            probability, values = task["P"], task["v"]
            allocation = json.loads(archive.read("run/rethink/" + name))["results"]
            assert len(allocation) == len(probability), name
            assert all(type(j) is int and 1 <= j <= len(values) for j in allocation), name
            residual = [Fraction(1) for _ in values]
            for row, target in zip(probability, allocation):
                residual[target - 1] *= 1 - Fraction(row[target - 1])
            feasible = sum(Fraction(v) * (1 - q) for v, q in zip(values, residual))
            assert Fraction(case["agent_feasible_value_lower"]) <= feasible, name
            assert math.isclose(float(feasible), case["agent_reported_score"],
                                rel_tol=1e-13, abs_tol=1e-8), name

            # Use a higher precision and a different log decomposition from the
            # original certificate: ln(w)-ln(v), rather than ln(rounded(w/v)).
            with localcontext() as context:
                context.prec = 105
                context.rounding = ROUND_CEILING
                zero, one = Decimal(0), Decimal(1)
                weights = [Decimal(w) for w in case["weights"]]
                assert len(weights) == len(values), name
                constant = zero
                for value, weight in zip(values, weights):
                    assert value >= zero, name
                    if value == zero:
                        assert weight == zero, name
                        continue
                    assert weight > zero, name
                    log_weight_upper = context.next_plus(context.ln(weight))
                    log_value_lower = context.next_minus(context.ln(value))
                    log_ratio_upper = context.subtract(log_weight_upper, log_value_lower)
                    term = context.add(context.subtract(value, weight),
                                       context.multiply(weight, log_ratio_upper))
                    constant = context.add(constant, term)
                cache = {zero: zero}
                linear = zero
                for row in probability:
                    assert len(row) == len(values), name
                    best = zero
                    for p, weight in zip(row, weights):
                        assert zero <= p < one, name
                        if p not in cache:
                            complement = context.subtract(one, p)
                            assert Fraction(complement) == 1 - Fraction(p), name
                            log_lower = context.next_minus(context.ln(complement))
                            cache[p] = context.minus(log_lower)
                        best = max(best, context.multiply(cache[p], weight))
                    linear = context.add(linear, best)
                total = zero
                for value in values:
                    total = context.add(total, value)
                independent_upper = min(total, context.add(constant, linear))
                saved_upper = Decimal(case["certified_upper"])
                assert saved_upper >= independent_upper, name
                assert Fraction(saved_upper) >= feasible, name
            checked.append(name)
    return {"checked_cases": len(checked), "precision": 105,
            "feasible_scores": "exact Fraction arithmetic",
            "upper_witnesses": "independent outward-rounded recomputation passed",
            "model_calls": 0}


if __name__ == "__main__":
    print(json.dumps(check_saved_bounds(Path(__file__).resolve().parents[1]),
                     ensure_ascii=False, indent=2))
