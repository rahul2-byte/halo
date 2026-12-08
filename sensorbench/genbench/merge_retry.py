"""Merge a retry run into a base run of genbench v2 rows (JSON lines).

A base row is BAD if it has a truthy `skipped` or `error`. Each BAD base row is replaced by the retry row with the same
(task, id). Good base rows are kept as-is. Raises ValueError if a BAD base row has no retry row, or a retry row matches no BAD base row.

    python merge_retry.py --base base_items.jsonl --retry retry_items.jsonl --out merged_items.jsonl
"""
import argparse
import json


def _key(row):
    return (row["task"], str(row["id"]))


def _bad(row):
    return bool(row.get("skipped") or row.get("error"))


def merge(base_rows, retry_rows):
    retry = {}
    for r in retry_rows:
        if _key(r) in retry:
            raise ValueError(f"duplicate retry row for {_key(r)}")
        retry[_key(r)] = r
    bad = {_key(b) for b in base_rows if _bad(b)}
    no_retry = sorted(bad - set(retry))
    if no_retry:
        raise ValueError(f"{len(no_retry)} bad base rows have no retry row, first: {no_retry[:5]}")
    unmatched = sorted(set(retry) - bad)
    if unmatched:
        raise ValueError(f"{len(unmatched)} retry rows match no bad base row, first: {unmatched[:5]}")
    return [retry[_key(b)] if _bad(b) else b for b in base_rows]


def _read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--retry", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = _read(a.base)
    merged = merge(base, _read(a.retry))
    replaced = sum(_bad(b) for b in base)
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in merged)
    print(f"kept {len(merged) - replaced}, replaced {replaced}")


if __name__ == "__main__":
    main()
