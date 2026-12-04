"""`unseen` split: v2-only templates, disjoint seeds, and the first 2000 v1 train items stay byte-identical."""
import hashlib
import json

from sensorbench.generator import v2
from sensorbench.generator.build import build_split
from sensorbench.generator.schemas import SPLIT_SEED_BASE
from sensorbench.generator.templates import ALL_TEMPLATES


def test_unseen_split(tmp_path):
    n = 2 * len(v2.UNSEEN_TEMPLATES)
    build_split("unseen", n, 0, tmp_path)
    rows = [json.loads(l) for l in (tmp_path / "unseen.jsonl").read_text().splitlines()]
    assert len(rows) == n
    assert not set(r["template"] for r in rows) & set(ALL_TEMPLATES)
    assert {r["template"] for r in rows} == set(v2.UNSEEN_TEMPLATES)
    assert all(sum(r["template"] == t for r in rows) == 2 for t in v2.UNSEEN_TEMPLATES)
    assert all(r["seed"] >= SPLIT_SEED_BASE["unseen"] and r["family"] and r["answer"] for r in rows)
    assert len({r["id"] for r in rows}) == n
    assert all((tmp_path / "files" / f).exists() for r in rows for f in r["files"].values())


def test_seed_bases_disjoint():
    b = sorted(SPLIT_SEED_BASE.values())
    assert all(y - x >= 1_000_000 for x, y in zip(b, b[1:]))


def test_train_prefix_unchanged(tmp_path):
    """First 20 v1 train items: v1 build and v2 train build agree byte for byte (full 2000 check: see PROGRESS)."""
    def digest(root, n):
        h = hashlib.sha256()
        for l in (root / "train.jsonl").read_bytes().splitlines(keepends=True)[:n]:
            h.update(l)
            for rel in sorted(json.loads(l)["files"].values()):
                h.update(rel.encode()); h.update((root / "files" / rel).read_bytes())
        return h.hexdigest()
    build_split("train", 30, 0, tmp_path / "a")
    import sensorbench.generator.v2 as v
    old = v.N_LEGACY
    v.N_LEGACY = 30
    try:
        v.build_v2_split("train", tmp_path / "b", n_train=30)
    finally:
        v.N_LEGACY = old
    assert digest(tmp_path / "a", 30) == digest(tmp_path / "b", 30)
