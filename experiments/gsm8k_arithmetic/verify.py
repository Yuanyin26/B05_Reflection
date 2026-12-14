"""Offline reproduction of the two GSM8K arithmetic comparisons."""
from collections import Counter
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import random

from arithmetic import check

ROOT = Path(__file__).resolve().parent


def samples():
    remaining = list(range(1319))
    for seed, size in [(20261213, 30), (20261214, 200),
                       (20261215, 200), (20261216, 200)]:
        ids = random.Random(seed).sample(remaining, size)
        remaining = [i for i in remaining if i not in ids]
        if seed >= 20261215:
            yield ids


def reproduce():
    for entry in (ROOT / 'SHA256SUMS').read_text().splitlines():
        expected, name = entry.split()
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch: {name}')
    rows = list(map(json.loads, (ROOT / 'fixtures.jsonl').read_text().splitlines()))
    expected_ids = [(b, i) for b, ids in zip('AB', samples()) for i in ids]
    if [(r['batch'], r['id']) for r in rows] != expected_ids:
        raise ValueError('Sample mismatch')
    total = summarize(rows)
    if (total['before'], total['after'], total['fixed'], total['lost']) != (367, 383, 17, 1):
        raise ValueError('Frozen result mismatch')


def summarize(rows):
    total = Counter()
    for batch in 'AB':
        stats = Counter()
        for row in rows:
            if row['batch'] != batch:
                continue
            gold = Decimal(row['gold'].replace(',', ''))
            answer = row['answer']
            initial = answer is not None and Decimal(answer) == gold
            raw = json.dumps(dict(answer=answer, equation=row['equation']))
            result, status = check(raw)
            value = json.loads(result)['answer']
            final = value is not None and Decimal(value) == gold
            stats.update(before=int(initial), after=int(final),
                         fixed=int(final and not initial), lost=int(initial and not final))
            stats[status] += 1
        print(batch, dict(stats))
        total.update(stats)
    n = total['fixed'] + total['lost']
    tail = min(total['fixed'], total['lost'])
    p = min(1, 2 * sum(math.comb(n, j) for j in range(tail + 1)) / 2**n)
    print('Total', dict(total), 'McNemar p =', p)
    return total


if __name__ == '__main__':
    reproduce()
