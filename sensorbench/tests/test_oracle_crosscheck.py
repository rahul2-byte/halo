import math

import pytest

from sensorbench.generator.build import generate
from sensorbench.generator.oracle import ORACLE, solve
from sensorbench.generator.oracle_alt import ALT

SEEDS = range(100, 125)


def test_at_least_five_alt_templates():
    assert len(ALT) >= 5 and set(ALT) <= set(ORACLE)


@pytest.mark.parametrize("tid", sorted(ALT))
@pytest.mark.parametrize("split", ["train", "eval"])
def test_alt_matches_pandas(tid, split):
    from sensorbench.generator.templates import ALL_TEMPLATES
    from sensorbench.generator import HELDOUT_TEMPLATES
    if split == "train" and tid in HELDOUT_TEMPLATES:
        pytest.skip("held out")
    for seed in SEEDS:
        t = generate(tid, seed, split)
        alt = ALT[tid](t.files, t.params)
        ref = t.value
        if isinstance(ref, float):
            assert math.isclose(alt, ref, rel_tol=1e-9, abs_tol=1e-7), (tid, seed, alt, ref)
        else:
            assert alt == ref, (tid, seed, alt, ref)


@pytest.mark.parametrize("tid", sorted(ORACLE))
def test_oracle_reproducible_from_files(tid):
    t = generate(tid, 7, "eval")
    v = solve(tid, t.files, t.params)
    assert v == t.value
