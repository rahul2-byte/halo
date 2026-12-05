"""Step 3 (instantiate): ~15 concrete questions per kept kind on randomly chosen TRAIN-split item data files only.

    uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6 python -m sensorbench.generator.llm_variants.instantiate \
        --judged data/new_types/kinds_judged.json --out data/new_types --per-kind 15 --seed 0

Reads ONLY data/sensorbench_v3/train.jsonl (seeds < 1e6) and data/real_items/train_real/train_real.jsonl (see
common.load_train_items, which hard-raises on anything else). Renders each kind's question_template against the
actual columns of a sampled item's readings CSV(s) and writes data/new_types/questions_raw.jsonl.

New question ids are ``nv-<tier>-<seed06d>`` with seed < 1e6, so build_sft_mix.guard_leakage accepts the traces later.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sensorbench.generator.llm_variants import common as C  # noqa: E402

TS_NAMES = {"ts", "timestamp", "time", "time_utc", "recorded_at", "logged_at", "charged_at", "datetime", "date",
            "timestamp_epoch", "epoch", "time_epoch", "ts_epoch"}
ASSET_NAMES = {"asset_id", "unit_id", "meter_id", "vehicle", "truck_id", "turbine_id", "evse_id", "device", "asset",
               "building_id", "station", "assetid", "id"}
SKIP_METRIC = {"seq", "ts", "timestamp"}

QID_BASE = 400_000  # new-type item seeds start here, always < EVAL_SEED_FLOOR = 1e6


def load_frames(item: dict) -> dict[str, "object"]:
    import pandas as pd
    root = Path(item["_data_root"]) / "files"
    out = {}
    for name, rel in (item.get("files") or {}).items():
        if rel is None:
            continue
        out[name] = pd.read_csv(root / rel)
    return out


def _is_num(df, col) -> bool:
    import pandas as pd
    return pd.api.types.is_numeric_dtype(df[col]) and col.lower() not in SKIP_METRIC


def detect_roles(frames: dict) -> dict:
    """Pick the readings file(s) and the column roles from the actual CSV headers."""
    import pandas as pd
    scored = []
    for name, df in frames.items():
        cols = [str(c) for c in df.columns]
        low = {c.lower(): c for c in cols}
        ts_col = next((low[n] for n in TS_NAMES if n in low), None)
        if ts_col is None:
            ts_col = next((c for c in cols if c.lower().endswith("_at") and c.lower() != "asset_id"), None)
        asset_col = None
        for c in cols:
            if c == ts_col:
                continue
            cl = c.lower()
            if cl in ASSET_NAMES or (cl.endswith("_id") and not any(k in cl for k in ("site", "region", "depot", "batch"))):
                asset_col = c
                break
        metrics = [c for c in cols if c not in (ts_col, asset_col) and _is_num(df, c)]
        has_ts_asset = ts_col is not None and asset_col is not None
        scored.append({"name": name, "df": df, "ts_col": ts_col, "asset_col": asset_col, "metrics": metrics,
                       "reading": has_ts_asset or (ts_col is None and asset_col is not None and len(metrics) >= 1 and len(df) > 50)})
    readings = [s for s in scored if s["reading"]]
    if not readings:  # fallback: the largest file with a numeric column
        readings = [max(scored, key=lambda s: len(s["df"]))]
    readings.sort(key=lambda s: -len(s["df"]))
    main = readings[0]
    ts_col = main["ts_col"]
    asset_col = main["asset_col"]
    metrics = main["metrics"]
    n_rows = int(sum(len(s["df"]) for s in readings))
    return {"readings": readings, "main": main["name"], "ts_col": ts_col, "asset_col": asset_col,
            "metrics": metrics, "n_rows": n_rows, "cols": [str(c) for c in main["df"].columns]}


def ts_desc(roles: dict) -> str:
    df = roles["readings"][0]["df"]
    col = roles["ts_col"]
    if col is None:
        return "Timestamps are given as separate year, month, day, hour columns."
    name = str(col).lower()
    vals = df[col].dropna()
    sample = vals.head(3).tolist()
    if name.endswith("epoch") or (len(sample) and all(isinstance(v, (int, float)) and float(v) > 1e8 for v in sample)):
        return "Timestamps are integer Unix epoch seconds (UTC)."
    s = str(sample[0]) if sample else ""
    if re.search(r"[+-]\d{2}:?\d{2}$", s):
        return f"Timestamps carry an explicit numeric UTC offset, formatted like {s}."
    if s.endswith("Z"):
        return f"Timestamps are UTC timestamps formatted like {s}."
    if "T" in s:
        return f"Timestamps are UTC timestamps formatted like {s}."
    return f"Timestamps are UTC timestamps formatted like {s}."


def build_preamble(roles: dict) -> str:
    names = [s["name"] for s in roles["readings"]]
    cols = ", ".join(roles["cols"])
    parts = []
    if roles["asset_col"] and roles["ts_col"]:
        parts.append(f"asset id column `{roles['asset_col']}`, time column `{roles['ts_col']}`")
    elif roles["asset_col"]:
        parts.append(f"asset id column `{roles['asset_col']}`")
    what = "sensor readings" + ("; " + ", ".join(parts) if parts else "")
    if len(names) == 1:
        head = f"You are given `{names[0]}` ({what}; columns: {cols})."
    else:
        head = (f"You are given {', '.join(f'`{n}`' for n in names)} ({what}, split across files in this order with "
                f"identical columns: {cols}; concatenate them in the listed order).")
    return head


def pick_asset(roles: dict, rng) -> str | None:
    import pandas as pd
    col = roles["asset_col"]
    if col is None:
        return None
    frames = [s["df"] for s in roles["readings"]]
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    counts = df[col].value_counts()
    if counts.empty:
        return None
    thr = max(3, int(0.02 * len(df)))
    cands = counts[counts >= thr]
    if cands.empty:
        cands = counts
    return str(cands.index[int(rng.integers(len(cands)))])


def render_question(kind: dict, roles: dict, asset: str | None, rng) -> str:
    tpl = kind["question_template"]
    names = [s["name"] for s in roles["readings"]]
    subs = {
        "file": f"`{roles['main']}`",
        "files": ", ".join(f"`{n}`" for n in names),
        "asset_col": f"`{roles['asset_col']}`" if roles["asset_col"] else "",
        "ts_col": f"`{roles['ts_col']}`" if roles["ts_col"] else "",
        "metric_col": f"`{roles['metrics'][0]}`" if roles["metrics"] else "",
        "metric_col2": f"`{roles['metrics'][1]}`" if len(roles["metrics"]) > 1 else "",
        "cols": ", ".join(roles["cols"]),
        "ts_desc": ts_desc(roles),
        "asset": f"`{asset}`" if asset else "",
        "n_rows": str(roles["n_rows"]),
    }
    q = tpl
    for k, v in subs.items():
        q = q.replace("{" + k + "}", v)
    leftover = re.findall(r"\{[a-z_0-9]+\}", q)
    if leftover:
        raise ValueError(f"unfilled placeholders {sorted(set(leftover))} in kind {kind['kind_id']}")
    return build_preamble(roles) + " " + q.strip()


def needs(kind: dict, roles: dict, asset: str | None) -> str | None:
    """Why this item cannot host this kind, or None if it can."""
    tpl = kind["question_template"]
    if "{ts_col}" in tpl and roles["ts_col"] is None:
        return "no ts col"
    if "{asset}" in tpl and asset is None:
        return "no asset col"
    if "{asset_col}" in tpl and roles["asset_col"] is None:
        return "no asset col"
    if "{metric_col2}" in tpl and len(roles["metrics"]) < 2:
        return "only one metric col"
    if "{metric_col}" in tpl and not roles["metrics"]:
        return "no metric col"
    return None


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judged", default=str(C.NEW_TYPES / "kinds_judged.json"))
    ap.add_argument("--out", default=str(C.NEW_TYPES))
    ap.add_argument("--per-kind", type=int, default=15)
    ap.add_argument("--real-share", type=float, default=0.33, help="share of questions instantiated on train_real items")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    judged = json.loads(Path(args.judged).read_text())
    kinds = [r["kind"] for r in judged["results"] if r["verdict"] == "kept"]
    items = C.load_train_items()
    synth = [it for it in items if it["_source"] == "v3_train"]
    real = [it for it in items if it["_source"] == "train_real"]
    banned = C.forbidden_templates()
    keywords = json.loads((Path(__file__).parent / "heldout_reference.json").read_text())["keywords"]
    import numpy as np
    rows, skipped = [], []
    for ki, kind in enumerate(kinds):
        rng = np.random.default_rng([args.seed, ki])
        n_real = int(round(args.per_kind * args.real_share))
        n_synth = args.per_kind - n_real
        plan = [("v3_train", n_synth), ("train_real", n_real)]
        q_idx = 0
        for source, n in plan:
            pool = synth if source == "v3_train" else real
            tries = 0
            placed = 0
            while placed < n and tries < n * 40 + 50:
                tries += 1
                item = pool[int(rng.integers(len(pool)))]
                frames = load_frames(item)
                roles = detect_roles(frames)
                asset = pick_asset(roles, rng)
                why = needs(kind, roles, asset)
                if why:
                    skipped.append({"kind": kind["kind_id"], "source_item": item["id"], "why": why})
                    continue
                question = render_question(kind, roles, asset, rng)
                hits = [kw for kw in keywords if kw.casefold() in question.casefold()]
                if hits:
                    skipped.append({"kind": kind["kind_id"], "source_item": item["id"], "why": f"keyword {hits}"})
                    continue
                seed = QID_BASE + ki * 200 + q_idx
                qid = f"nv-{kind.get('tier', 'medium')}-{seed:06d}"
                assert C.id_seed(qid) < C.EVAL_SEED_FLOOR and f"llm_variants.{kind['kind_id']}" not in banned
                rows.append({
                    "id": qid, "qid": qid, "kind": kind["kind_id"], "template": f"llm_variants.{kind['kind_id']}",
                    "family": "llm_variants", "tier": kind.get("tier", "medium"),
                    "prompt": question, "question": question,
                    "files": item["files"], "data_root": item["_data_root"],
                    "source": source, "source_item_id": item["id"], "source_seed": item["seed"],
                    "answer_type": kind["answer_type"], "unit": kind.get("unit"), "tol": kind.get("tol"),
                })
                q_idx += 1
                placed += 1
    C.write_jsonl(out / "questions_raw.jsonl", rows)
    C.write_jsonl(out / "instantiate_skips.jsonl", skipped)
    per_kind = {}
    for r in rows:
        per_kind.setdefault(r["kind"], 0)
        per_kind[r["kind"]] += 1
    print(json.dumps({"questions": len(rows), "kinds": len(kinds), "per_kind_min": min(per_kind.values()) if per_kind else 0,
                      "per_kind_max": max(per_kind.values()) if per_kind else 0, "skipped": len(skipped)}))
    return {"questions": len(rows), "per_kind": per_kind, "skipped": len(skipped)}


if __name__ == "__main__":
    main()
