"""Preselect small exact tests by baseline gap and edit distance before any model runs."""

import argparse
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from b05_reflection.adaptive_runner import load_task
from b05_reflection.baseline import build_baseline
from b05_reflection.scheduling import exact_assignment_value

DEST = ROOT / "data/synthetic/reflection-abc-v1"
SEED = 20261214


def exact(task):
    """Allocate disjoint row subsets to target columns. Integer units of 100**-n."""
    n, m = task.shape
    full = (1 << n) - 1
    unit = 100 ** n
    p = [[int(Fraction(str(x)) * 100) for x in row] for row in task.P]
    assert all(Fraction(a, 100) == Fraction(str(b)) for l, r in zip(p, task.P) for a, b in zip(l, r))
    dp = {0: (0, ())}
    for j in range(m):
        residual = [unit]
        for mask in range(1, full + 1):
            bit = mask & -mask
            residual.append(residual[mask ^ bit] // 100 * (100 - p[bit.bit_length() - 1][j]))
        new = {}
        for used, (value, choices) in dp.items():
            available = full ^ used
            subset = available
            while True:
                score = value + task.v[j] * (unit - residual[subset])
                if used | subset not in new or new[used | subset][0] < score:
                    new[used | subset] = score, choices + (subset,)
                if not subset:
                    break
                subset = (subset - 1) & available
        dp = new
    value, choices = dp[full]
    result = [next(j+1 for j, mask in enumerate(choices) if mask & (1 << i)) for i in range(n)]
    assert exact_assignment_value(task, result) == Fraction(value, unit)
    return Fraction(value, unit), result


def distance(task, start, score, witness):
    """Smallest number of changed entries capable of a strictly positive gain."""
    n, m = task.shape
    for k in range(1, sum(a != b for a, b in zip(start, witness))):
        for ids in combinations(range(n), k):
            for targets in product(*[[j for j in range(1, m + 1) if j != start[i]] for i in ids]):
                trial = start.copy()
                for i, j in zip(ids, targets):
                    trial[i] = j
                if exact_assignment_value(task, trial) > score:
                    return k
    return sum(a != b for a, b in zip(start, witness))


def generate(per_group):
    rng = random.Random(SEED)
    groups = {"pair": 0, "chain": 0}
    for index in range(1, 30001):
        n, m = rng.choice([(5, 4), (6, 4), (6, 5), (7, 5)])
        doc = {"P": [[rng.choice([0, 0, 0.12, 0.25, 0.37, 0.48, 0.59, 0.68, 0.78, 0.87, 0.96])
                      for _ in range(m)] for _ in range(n)], "v": [5 * rng.randint(5, 25) for _ in range(m)]}
        if not all(map(any, doc["P"])) or not all(map(any, zip(*doc["P"]))):
            continue
        _, task, *_ = load_task(doc)
        initial = build_baseline(task)[0]["results"]
        f0 = exact_assignment_value(task, initial)
        optimum, witness = exact(task)
        if not Fraction(90, 100) <= f0 / optimum <= Fraction(99, 100):
            continue
        k = distance(task, initial, f0, witness)
        kind = "pair" if k == 2 else "chain"
        if k < 2 or groups[kind] >= per_group:
            continue
        groups[kind] += 1
        name = f"{kind}_{groups[kind]:02d}_{n}_{m}.json"
        yield name, doc, {"draw": index, "distance_to_improvement": k, "baseline": str(f0),
                          "optimum": str(optimum), "witness": witness}
        if min(groups.values()) == per_group:
            return
    raise RuntimeError(f"Too few eligible draws: {groups}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEST)
    args = parser.parse_args()
    out = args.dest / "inputs"
    out.mkdir(parents=True, exist_ok=False)
    records = {}
    for name, doc, record in generate(6):
        (out / name).write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf8", newline="\n")
        records[name] = record
        print(name, record["draw"], record["distance_to_improvement"], record["baseline"], record["optimum"], flush=True)
    (args.dest / "oracle.json").write_text(json.dumps({"seed": SEED, "records": records}, indent=2) + "\n",
                                          encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
