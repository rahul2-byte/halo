"""Paired comparison of two general-check v2 runs: per set, base vs candidate score, difference and a 95% paired
bootstrap CI over items (10,000 resamples, seed 0). Flags a drop larger than FLAG_PTS points.

    python -m sensorbench.genbench.compare_v2 --base base_items.jsonl --cand cand_items.jsonl --out compare.json
"""
import argparse
import json
import random
from pathlib import Path

FLAG_PTS = 2.0
RESAMPLES = 10_000


def load(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def paired_bootstrap(a, b, resamples=RESAMPLES, seed=0):
    """95% percentile CI of mean(b - a) over resampled item indices; a and b are paired per-item scores."""
    assert len(a) == len(b) and a, "paired lists must be equal and non-empty"
    d = [y - x for x, y in zip(a, b)]
    n = len(d)
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def compare(base_rows, cand_rows):
    out = {}
    for task in sorted({r["task"] for r in base_rows}):
        b = {r["id"]: r for r in base_rows if r["task"] == task and not r.get("skipped")}
        c = {r["id"]: r for r in cand_rows if r["task"] == task and not r.get("skipped")}
        ids = sorted(set(b) & set(c))
        if not ids:
            out[task] = {"n_paired": 0}
            continue
        xa, xb = [b[i]["score"] for i in ids], [c[i]["score"] for i in ids]
        lo, hi = paired_bootstrap(xa, xb)
        base, cand = 100 * sum(xa) / len(ids), 100 * sum(xb) / len(ids)
        out[task] = {"n_paired": len(ids), "n_base_only": len(set(b) - set(c)), "n_cand_only": len(set(c) - set(b)),
                     "base": round(base, 2), "cand": round(cand, 2), "diff": round(cand - base, 2),
                     "ci95": [round(100 * lo, 2), round(100 * hi, 2)], "flag_drop": cand - base < -FLAG_PTS,
                     "ci_excludes_zero_below": 100 * hi < 0}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = compare(load(a.base), load(a.cand))
    Path(a.out).write_text(json.dumps(res, indent=1))
    for t, r in res.items():
        print(t, json.dumps(r))


if __name__ == "__main__":
    main()
