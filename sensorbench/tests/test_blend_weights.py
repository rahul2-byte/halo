"""WiSE-FT blend: s=0 reproduces the base, s=1 the candidate, the bf16 rounding is round-to-nearest-even, the effective
delta reports the storage loss, and any base/candidate mismatch raises before a byte is written."""
import json
import struct

import numpy as np
import pytest

from sensorbench.scripts import blend_weights as bw

RNG = np.random.default_rng(7)


def _write_shard(path, tensors):
    """tensors: list of (name, dtype, values fp32 array). Writes a safetensors file the way the library does."""
    entries, blobs = [], []
    for name, dtype, arr in tensors:
        raw = bw._encode(arr.astype(np.float32), dtype)
        entries.append((name, dtype, list(arr.shape), len(raw)))
        blobs.append(raw)
    header = bw._header_bytes(entries)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"".join(blobs))


def _model(root, tensors, shard="model.safetensors-00001-of-00001.safetensors"):
    root.mkdir(parents=True, exist_ok=True)
    _write_shard(root / shard, tensors)
    weight_map = {name: shard for name, _, _ in tensors}
    (root / bw.INDEX_NAME).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (root / "config.json").write_text(json.dumps({"model_type": "toy"}))
    return root


def _pair(tmp_path, dtype="BF16"):
    base_t = [("a.weight", dtype, RNG.uniform(-1, 1, (6, 5)).astype(np.float32)),
              ("b.bias", dtype, RNG.uniform(-1, 1, (7,)).astype(np.float32))]
    cand_t = [(n, d, (v + RNG.uniform(-0.05, 0.05, v.shape)).astype(np.float32)) for n, d, v in base_t]
    base = _model(tmp_path / "base", base_t)
    cand = _model(tmp_path / "cand", cand_t)
    return base, cand


def _read_back(model_dir):
    out = {}
    for shard in sorted({v for v in json.loads((model_dir / bw.INDEX_NAME).read_text())["weight_map"].values()}):
        header, start = bw.read_header(model_dir / shard)
        raw = (model_dir / shard).read_bytes()
        for name, info in header.items():
            b, e = info["data_offsets"]
            out[name] = (info["dtype"], bw._decode(raw[start + b:start + e], info["dtype"], info["shape"]))
    return out


def test_bf16_rounding_is_round_to_nearest_even():
    one = np.array([1.0], dtype=np.float32)
    tie_to_even = np.array([1.0 + 2.0 ** -8], dtype=np.float32)  # halfway between 1.0 and 1+2^-7: even wins -> 1.0
    just_above = np.array([1.0 + 2.0 ** -8 + 2.0 ** -12], dtype=np.float32)  # above halfway -> 1+2^-7
    bits = lambda a: int(np.frombuffer(bw._encode(a, "BF16"), dtype="<u2")[0])  # noqa: E731
    assert bits(one) == 0x3F80
    assert bits(tie_to_even) == 0x3F80
    assert bits(just_above) == 0x3F81


def test_s0_gives_base_and_s1_gives_candidate(tmp_path):
    base, cand = _pair(tmp_path)
    blend = bw.blend(base, cand, tmp_path / "out", [0.0, 1.0])
    assert blend["s000"]["effective_delta_overall"] is None  # undefined at s = 0
    got0 = _read_back(tmp_path / "out" / "s000")
    got1 = _read_back(tmp_path / "out" / "s100")
    want_base = _read_back(base)
    want_cand = _read_back(cand)
    for name in want_base:
        assert got0[name][0] == "BF16"
        assert np.array_equal(got0[name][1].view(np.uint32), want_base[name][1].view(np.uint32)), name
        assert np.array_equal(got1[name][1].view(np.uint32), want_cand[name][1].view(np.uint32)), name


def test_output_keeps_candidate_layout_and_index(tmp_path):
    base, cand = _pair(tmp_path)
    bw.blend(base, cand, tmp_path / "out", [0.5])
    out = tmp_path / "out" / "s050"
    assert json.loads((out / bw.INDEX_NAME).read_text()) == json.loads((cand / bw.INDEX_NAME).read_text())
    assert json.loads((out / "config.json").read_text()) == {"model_type": "toy"}
    assert set(_read_back(out)) == set(_read_back(cand))


def test_effective_delta_near_one_for_large_update(tmp_path):
    base_t = [("w", "BF16", np.full((64, 64), 0.5, dtype=np.float32))]
    cand_t = [("w", "BF16", np.full((64, 64), 0.9, dtype=np.float32))]  # delta 0.4 is far above bf16 resolution
    base, cand = _model(tmp_path / "b", base_t), _model(tmp_path / "c", cand_t)
    res = bw.blend(base, cand, tmp_path / "out", [0.5])
    assert res["s050"]["effective_delta_overall"] == pytest.approx(1.0, abs=1e-3)
    assert res["s050"]["worst5"][0]["tensor"] == "w"


def test_small_update_loses_mass_to_rounding(tmp_path):
    # Candidate is one bf16 ulp above 1.0 (delta 2^-7). At s=0.4 the blend is 1 + 0.4*2^-7, below half an ulp,
    # so bf16 rounding returns 1.0: the whole update is lost and the effective delta is 0.
    base_t = [("w", "BF16", np.full((32,), 1.0, dtype=np.float32))]
    cand_t = [("w", "BF16", np.full((32,), 1.0 + 2.0 ** -7, dtype=np.float32))]
    base, cand = _model(tmp_path / "b", base_t), _model(tmp_path / "c", cand_t)
    res = bw.blend(base, cand, tmp_path / "out", [0.4])
    assert res["s040"]["effective_delta_overall"] == pytest.approx(0.0, abs=1e-9)
    assert np.array_equal(_read_back(tmp_path / "out" / "s040")["w"][1], _read_back(base)["w"][1])


def test_name_mismatch_raises_and_writes_nothing(tmp_path):
    base = _model(tmp_path / "b", [("x", "BF16", np.zeros((2, 2), np.float32))])
    cand = _model(tmp_path / "c", [("y", "BF16", np.zeros((2, 2), np.float32))])
    with pytest.raises(ValueError, match="only in base"):
        bw.blend(base, cand, tmp_path / "out", [0.5])
    assert not (tmp_path / "out").exists()


def test_shape_mismatch_raises(tmp_path):
    base = _model(tmp_path / "b", [("x", "BF16", np.zeros((2, 2), np.float32))])
    cand = _model(tmp_path / "c", [("x", "BF16", np.zeros((2, 3), np.float32))])
    with pytest.raises(ValueError, match="shape"):
        bw.blend(base, cand, tmp_path / "out", [0.5])


def test_dtype_mismatch_raises(tmp_path):
    base = _model(tmp_path / "b", [("x", "BF16", np.zeros((2, 2), np.float32))])
    cand = _model(tmp_path / "c", [("x", "F32", np.zeros((2, 2), np.float32))])
    with pytest.raises(ValueError, match="dtype"):
        bw.blend(base, cand, tmp_path / "out", [0.5])


def test_non_finite_input_is_refused(tmp_path):
    base = _model(tmp_path / "b", [("x", "F32", np.zeros((2,), np.float32))])
    cand = tmp_path / "c"
    cand.mkdir()
    raw = np.array([np.inf, 0.0], dtype="<f4").tobytes()  # written raw: the encoder itself refuses non-finite values
    header = bw._header_bytes([("x", "F32", [2], len(raw))])
    (cand / "model.safetensors-00001-of-00001.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + raw)
    (cand / bw.INDEX_NAME).write_text(json.dumps({"metadata": {}, "weight_map": {"x": "model.safetensors-00001-of-00001.safetensors"}}))
    (cand / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="non-finite"):
        bw.blend(base, cand, tmp_path / "out", [0.5])
