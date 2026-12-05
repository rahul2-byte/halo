"""SensorBench v2: more families, LLM-proposed (code-verified) templates, new schemas, optional paraphrases.

Additive only. The v1 registries (ALL_TEMPLATES, TRAIN_TEMPLATES, ORACLE, ALT, SCHEMAS, TRAIN_SCHEMA_IDS ...) and
build.py are untouched, so every v1 item stays byte-identical. v2 train = the exact first N_LEGACY v1 train items
(same ids, same files; the teacher runs on them) + new items drawn from seeds >= NEW_SEED_BASE.
"""
from __future__ import annotations

import json
import math
import time
import zlib
from pathlib import Path

import numpy as np

from . import oracle, oracle_alt, paraphrase
from .build import FAMILY_ABBR as _ABBR_V1, TIER_ABBR, _degenerate, generate as generate_v1, task_id as task_id_v1
from .schemas import SCHEMAS, SPLIT_SEED_BASE, TRAIN_SCHEMA_IDS, HELDOUT_SCHEMA_IDS, UNIT_RANGE, Ctx, Task
from .schemas_v2 import NEW_HELDOUT_SCHEMA_IDS, NEW_SCHEMAS, NEW_TRAIN_SCHEMA_IDS, UNIT_RANGE_NEW
from .templates import ALL_TEMPLATES, HELDOUT_TEMPLATES, TRAIN_TEMPLATES
from .templates.llm import NEW_ALT, NEW_META, NEW_ORACLE, NEW_TEMPLATES

# eval-only templates / schemas among the NEW ones (chosen after acceptance; see runs/template_expansion.md)
NEW_HELDOUT_TEMPLATES: tuple = ("missing.interpolation_completeness_gain_asset", "quality.longest_sentinel_aware_gap",
                                "bins.dominant_decile_label", "ratio.time_weighted_mean_ratio")

N_LEGACY = 2000          # first v1 train items kept byte-identical (teacher traces were made on them)
NEW_SEED_BASE = 10_000   # v1 train seeds used so far are < 6000; v2-only train seeds start here
MAX_ATTEMPTS = 60

ABBR = {**_ABBR_V1, "quality": "dq", "missing": "ms", "events": "ev", "peaks": "pk", "fleet": "fl",
        "units": "un", "profiles": "pr", "correlation": "co",
        "autocorr": "ac", "bins": "bn", "coverage": "cv", "crossings": "cx", "period_compare": "pc", "ratio": "rt",
        "records": "rc", "spread": "sp", "streaks": "sk", "trend": "td"}

if set(NEW_TEMPLATES) & set(ALL_TEMPLATES) or set(NEW_SCHEMAS) & set(SCHEMAS):
    raise ValueError(f"v2 ids collide with v1: {sorted((set(NEW_TEMPLATES) & set(ALL_TEMPLATES)) | (set(NEW_SCHEMAS) & set(SCHEMAS)))}")
if not set(NEW_HELDOUT_TEMPLATES) <= set(NEW_TEMPLATES):
    raise ValueError(f"unknown held-out templates: {sorted(set(NEW_HELDOUT_TEMPLATES) - set(NEW_TEMPLATES))}")

SCHEMAS_V2 = {**SCHEMAS, **NEW_SCHEMAS}
V2_TRAIN_SCHEMA_IDS = tuple(TRAIN_SCHEMA_IDS) + tuple(NEW_TRAIN_SCHEMA_IDS)
V2_HELDOUT_SCHEMA_IDS = tuple(HELDOUT_SCHEMA_IDS) + tuple(NEW_HELDOUT_SCHEMA_IDS)
ALL_V2 = {**ALL_TEMPLATES, **NEW_TEMPLATES}
HELDOUT_V2 = tuple(HELDOUT_TEMPLATES) + tuple(NEW_HELDOUT_TEMPLATES)
TRAIN_V2 = tuple(t for t in ALL_V2 if t not in HELDOUT_V2)


class Ctx2(Ctx):
    """Ctx that also knows the v2 templates/oracles and unit ranges (v1 registries stay untouched)."""

    def level(self, unit):
        return UNIT_RANGE_NEW.get(unit) or UNIT_RANGE.get(unit, (10, 100))

    def task(self, tid, prompt, p, atype, unit):
        if tid not in NEW_META:
            return super().task(tid, prompt, p, atype, unit)
        family, tier = NEW_META[tid]
        value = NEW_ORACLE[tid](oracle.tables_from(self.files), p)
        if atype == "float|str":
            atype = "str" if isinstance(value, str) else "float"
        return Task(tid, family, tier, self.schema.id, -1, dict(self.files), prompt, value, atype, unit, p)


def task_id(task: Task) -> str:
    return f"{ABBR[task.family]}-{TIER_ABBR[task.tier]}-{task.seed:06d}"


def generate_v2(template_id: str, seed: int, split: str, schema_id: str | None = None, pool: tuple | None = None,
                paraphrased: bool = False, variants: dict | None = None) -> Task:
    """Deterministic in (template_id, seed, split, schema_id). `pool` overrides the schema pool (verification)."""
    tpl = ALL_V2[template_id]
    if split == "train" and template_id in HELDOUT_V2:
        raise ValueError(f"{template_id} is held out of train")
    pool = pool or (V2_TRAIN_SCHEMA_IDS if split == "train" else V2_HELDOUT_SCHEMA_IDS)
    for attempt in range(MAX_ATTEMPTS):
        rng = np.random.default_rng([seed, zlib.crc32(template_id.encode()), attempt])
        sid = pool[int(rng.integers(len(pool)))]
        schema = SCHEMAS_V2[schema_id or sid]
        task = tpl.build(Ctx2(rng, split, schema))
        if task is not None and not _degenerate(tpl, task):
            task.seed = seed
            if paraphrased:
                task.prompt = paraphrase.apply_variant(task.prompt, template_id, seed, variants)
            return task
    raise RuntimeError(f"no non-degenerate item for {template_id} seed={seed}")


def allocate_train(n_total: int, n_legacy: int = N_LEGACY) -> dict:
    """New-item quota per train template so that totals (legacy + new) are as equal as possible per template."""
    legacy_tpl = list(TRAIN_TEMPLATES)
    have = {t: sum(1 for i in range(n_legacy) if legacy_tpl[i % len(legacy_tpl)] == t) for t in TRAIN_V2}
    target = {t: 0 for t in TRAIN_V2}
    remaining = n_total
    # water-filling: raise the lowest totals first
    while remaining > 0:
        t = min(TRAIN_V2, key=lambda x: (have[x] + target[x], x))
        target[t] += 1
        remaining -= 1
    return target


def _write(out: Path, split: str, task: Task, rows: list):
    tid = task_id(task)
    d = out / "files" / split / tid
    d.mkdir(parents=True, exist_ok=True)
    for name, text in task.files.items():
        (d / name).write_text(text, newline="\n")
    rows.append(task.row(split, tid))


UNSEEN_TEMPLATES = tuple(sorted(NEW_TEMPLATES))   # all v2-only templates (incl. NEW_HELDOUT_TEMPLATES), none in v1


def _close(a, b) -> bool:
    if isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(b, list):
        return sorted(map(str, a)) == sorted(map(str, b))
    return a == b


def build_unseen(n: int, seed: int, out: Path) -> dict:
    """`unseen` split: only v2-only templates, round-robin, seeds SPLIT_SEED_BASE['unseen'] + seed + i (disjoint from
    train < 1e6, eval 1e6.., fresh 2e6..). Same on-disk format as eval (no paraphrase). Every answer comes from the
    template's pandas oracle (Ctx2.task) and is cross-checked against its stdlib second oracle (NEW_ALT)."""
    rows: list = []
    base = SPLIT_SEED_BASE["unseen"] + seed
    tl = UNSEEN_TEMPLATES
    for i in range(n):
        t = tl[i % len(tl)]
        task = generate_v2(t, base + i, "unseen")
        if not _close(NEW_ALT[t](task.files, task.params), task.value):
            raise RuntimeError(f"second oracle disagrees: {t} seed={base + i}")
        _write(out, "unseen", task, rows)
    with open(out / "unseen.jsonl", "w", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    return {"rows": len(rows)}


def build_eval_v2(split: str, n: int, seed: int, out: Path) -> dict:
    """`eval`/`fresh` split over ALL registered v2 question types (40 = 33 trained + 7 held out): round-robin over
    sorted(ALL_V2) so the types are balanced (n=200 -> exactly 5 items per type), held-out schemas only
    (V2_HELDOUT_SCHEMA_IDS), paraphrased=False (comparable with earlier numbers). Seeds are
    SPLIT_SEED_BASE[split] + seed + i (eval 1e6.., fresh 2e6..; disjoint from every train seed). Where a second
    stdlib oracle exists (NEW_ALT / oracle_alt.ALT), an item is rejected unless both oracles agree."""
    rows: list = []
    t0 = time.time()
    order = sorted(ALL_V2)
    pool = V2_HELDOUT_SCHEMA_IDS
    base = SPLIT_SEED_BASE[split] + seed
    s, i, checked, skipped = base, 0, 0, 0
    while len(rows) < n:
        t = order[i % len(order)]
        sid = pool[i % len(pool)]
        try:
            task = generate_v2(t, s, split, schema_id=sid, paraphrased=False)
        except RuntimeError:            # degenerate (template, seed): skip to the next seed, deterministic
            skipped += 1
            s += 1
            continue
        alt = NEW_ALT.get(t) or oracle_alt.ALT.get(t)
        if alt is not None:
            checked += 1
            if not _close(alt(task.files, task.params), task.value):
                raise RuntimeError(f"second oracle disagrees: {t} seed={s}")
        _write(out, split, task, rows)
        i += 1
        s += 1
    with open(out / f"{split}.jsonl", "w", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    return {"rows": len(rows), "two_oracle_checked": checked, "degenerate_skips": skipped,
            "secs": round(time.time() - t0, 1)}


def build_v2_split(split: str, out: Path, n_train: int = 10_000, per_template: int = 40, seed: int = 0,
                   paraphrased: bool = True) -> dict:
    """train: N_LEGACY exact v1 items + (n_train - N_LEGACY) new balanced items. eval/fresh: per_template each."""
    rows: list = []
    t0 = time.time()
    if split == "train":
        tl = list(TRAIN_TEMPLATES)
        for i in range(N_LEGACY):                      # byte-identical to build.build_split("train", ..., seed=0)
            task = generate_v1(tl[i % len(tl)], SPLIT_SEED_BASE["train"] + seed + i, "train")
            tid = task_id_v1(task)
            d = out / "files" / split / tid
            d.mkdir(parents=True, exist_ok=True)
            for name, text in task.files.items():
                (d / name).write_text(text, newline="\n")
            rows.append(task.row(split, tid))
        quota = allocate_train(n_train - N_LEGACY)
        # round-robin over templates, schemas rotate per template so schema counts are balanced
        order = sorted(quota)
        cnt = {t: 0 for t in order}
        s = SPLIT_SEED_BASE["train"] + NEW_SEED_BASE + seed
        pending = True
        while pending:
            pending = False
            for t in order:
                if cnt[t] < quota[t]:
                    pending = True
                    sid = V2_TRAIN_SCHEMA_IDS[(cnt[t] + zlib.crc32(t.encode())) % len(V2_TRAIN_SCHEMA_IDS)]
                    while True:                        # a degenerate (template, seed) is skipped: next seed, deterministic
                        try:
                            task = generate_v2(t, s, "train", schema_id=sid, paraphrased=paraphrased)
                            break
                        except RuntimeError:
                            s += 1
                    _write(out, split, task, rows)
                    cnt[t] += 1
                    s += 1
    else:
        order = sorted(ALL_V2)
        base = SPLIT_SEED_BASE[split] + seed
        for j, t in enumerate(order):
            for k in range(per_template):
                sid = V2_HELDOUT_SCHEMA_IDS[(k + j) % len(V2_HELDOUT_SCHEMA_IDS)]
                _write(out, split, generate_v2(t, base + j * per_template + k, split, schema_id=sid,
                                               paraphrased=paraphrased), rows)
    with open(out / f"{split}.jsonl", "w", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    return {"rows": len(rows), "secs": round(time.time() - t0, 1)}
