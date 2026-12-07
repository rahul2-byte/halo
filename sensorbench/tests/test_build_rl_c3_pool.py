"""RL c3 pool builder: weakness formula, allocation sums/floor, trained templates only, seeds in the c3 range."""
import pytest

from sensorbench.generator.v2 import HELDOUT_V2, TRAIN_V2
from sensorbench.scripts import build_rl_c3_pool as b


def test_weakness_formula_and_trained_only():
    c2a = [{"template": "resample.trapezoid_energy", "objective": o} for o in (0, 0, 1, 1)]
    items = {"x": {"template": "resample.trapezoid_energy", "stratum": "trained-hard"},
             "h": {"template": sorted(HELDOUT_V2)[0], "stratum": "held-out"}}
    ev = [{"id": "x", "objective": 0.0}, {"id": "h", "objective": 0.0}]
    w = b.weakness(c2a, ev, items)
    assert set(w) == set(TRAIN_V2) and not set(w) & set(HELDOUT_V2)
    assert w["resample.trapezoid_energy"] == pytest.approx(3 / 6 + 1.0)
    assert w["rolling.window_max_mean"] == pytest.approx(0.5)  # no data: (0+1)/(0+2)


def test_allocation_sums_floor_and_order():
    w = {t: (2.0 if t == "resample.trapezoid_energy" else 0.1) for t in TRAIN_V2}
    a = b.allocate(w, total=480, floor=4)
    assert sum(a.values()) == 480 and min(a.values()) >= 4
    assert a["resample.trapezoid_energy"] == max(a.values())
    with pytest.raises(ValueError):
        b.allocate(w, total=10, floor=4)


def test_candidates_are_train_split_and_in_seed_range():
    from collections import Counter
    t = "resample.bucket_mean"
    cands = b.candidates(t, 3, Counter())
    k = sorted(TRAIN_V2).index(t)
    assert cands and all(b.SEED_BASE + k * b.SEED_STRIDE <= c.seed < b.SEED_BASE + (k + 1) * b.SEED_STRIDE for c in cands)
    assert all(c.split == "train" and c.template == t for c in cands)
    assert b.SEED_BASE + len(TRAIN_V2) * b.SEED_STRIDE <= 1_000_000  # stays below the eval/fresh seed bases
