"""WiSE-FT weight blend (Wortsman et al. 2022): W = base + s * (cand - base), per tensor.

One streaming pass over the candidate's shards writes one checkpoint per blend factor, in the candidate's shard layout
and with its index. Arithmetic is fp32; each output tensor is cast to the candidate's dtype (round to nearest even for
bf16). Tensor names, shapes and dtypes of base and candidate must match exactly, or nothing is written.

Also reports the effective delta, ||W_stored - base|| / (s * ||cand - base||), overall and for the worst tensors,
which measures how much of the intended update survives the storage dtype.
"""

import argparse
import json
import math
import shutil
import struct
from pathlib import Path

import numpy as np

INDEX_NAME = "model.safetensors.index.json"
SKIP_COPY = {INDEX_NAME, "MERGE_MANIFEST.json"}
ELEM_BYTES = {"BF16": 2, "F16": 2, "F32": 4}
CHUNK_ELEMS = 1 << 22  # 4M elements per streamed chunk: a few tens of MB resident


def read_header(path: Path) -> tuple[dict, int]:
    """Return ({tensor name: info}, data_start) of one safetensors file; the __metadata__ entry is dropped."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def _decode(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
    """Raw little-endian bytes of one tensor chunk -> fp32 array."""
    if dtype == "BF16":
        bits = np.frombuffer(raw, dtype="<u2").astype("<u4") << 16
        return bits.view("<f4")
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype("<f4")
    return np.frombuffer(raw, dtype="<f4").copy()


def _encode(arr: np.ndarray, dtype: str) -> bytes:
    """fp32 array -> raw bytes in ``dtype``; bf16 rounds to nearest even. Fails on non-finite values."""
    if not np.isfinite(arr).all():
        raise ValueError("blend produced non-finite values; refusing to write them")
    if dtype == "BF16":
        u = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
        rounded = u + (((u >> 16) & 1) + np.uint32(0x7FFF))
        return (rounded >> 16).astype("<u2").tobytes()
    if dtype == "F16":
        return arr.astype("<f2").tobytes()
    return np.ascontiguousarray(arr, dtype="<f4").tobytes()


def _header_bytes(entries: list[tuple[str, str, list[int], int]]) -> bytes:
    """safetensors header for (name, dtype, shape, nbytes) entries laid out back to back, padded to 8 bytes."""
    meta, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, dtype, shape, nbytes in entries:
        meta[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    body = json.dumps(meta, separators=(",", ":")).encode()
    return body + b" " * (-len(body) % 8)


def check_compatible(base: dict, cand: dict) -> None:
    """Raise ValueError listing every name, shape or dtype that differs between base and candidate."""
    problems = []
    only_base = sorted(set(base) - set(cand))
    only_cand = sorted(set(cand) - set(base))
    if only_base:
        problems.append(f"{len(only_base)} tensor(s) only in base, e.g. {only_base[:3]}")
    if only_cand:
        problems.append(f"{len(only_cand)} tensor(s) only in candidate, e.g. {only_cand[:3]}")
    for name in sorted(set(base) & set(cand)):
        b, c = base[name], cand[name]
        if b["shape"] != c["shape"]:
            problems.append(f"{name}: shape {b['shape']} vs {c['shape']}")
        if b["dtype"] != c["dtype"]:
            problems.append(f"{name}: dtype {b['dtype']} vs {c['dtype']}")
        if c["dtype"] not in ELEM_BYTES:
            problems.append(f"{name}: unsupported dtype {c['dtype']} (BF16, F16, F32 only)")
    if problems:
        raise ValueError("base and candidate differ: " + "; ".join(problems[:20]))


def _index_weight_map(model_dir: Path) -> dict[str, str]:
    return json.loads((model_dir / INDEX_NAME).read_text())["weight_map"]


def _tensor_locations(model_dir: Path) -> tuple[dict, dict]:
    """(name -> info with the shard file, shard file -> data_start), from the index of ``model_dir``."""
    weight_map = _index_weight_map(model_dir)
    infos, starts = {}, {}
    for shard in sorted(set(weight_map.values())):
        header, start = read_header(model_dir / shard)
        starts[shard] = start
        for name, info in header.items():
            infos[name] = {**info, "file": shard}
    listed = set(weight_map)
    if set(infos) != listed:
        raise ValueError(f"{model_dir}: index lists {len(listed)} tensors, shards hold {len(infos)}")
    return infos, starts


def _blend_tensor(name, info, base_dir, base_info, base_start, cand_dir, cand_start, writers, factors, stats):
    """Stream one tensor in chunks: write every blend factor's bytes, and accumulate the delta statistics."""
    dtype, shape = info["dtype"], info["shape"]
    elem = ELEM_BYTES[dtype]
    n = math.prod(shape)
    c_begin = cand_start + info["data_offsets"][0]
    b_begin = base_start + base_info["data_offsets"][0]
    num = {s: 0.0 for s in factors}
    den = 0.0
    with open(cand_dir / info["file"], "rb") as cf, open(base_dir / base_info["file"], "rb") as bf:
        cf.seek(c_begin)
        bf.seek(b_begin)
        done = 0
        while done < n:
            k = min(CHUNK_ELEMS, n - done)
            c = _decode(cf.read(k * elem), dtype, [k])
            b = _decode(bf.read(k * elem), dtype, [k])
            d = c - b
            if not (np.isfinite(c).all() and np.isfinite(b).all()):
                raise ValueError(f"{name}: non-finite values in an input tensor")
            d64 = d.astype(np.float64)
            den += float(np.dot(d64, d64))
            for s in factors:
                enc = _encode(b + np.float32(s) * d, dtype)
                writers[s].write(enc)
                w_stored = _decode(enc, dtype, [k]).astype(np.float64) - b.astype(np.float64)
                num[s] += float(np.dot(w_stored, w_stored))
            done += k
    stats["tensors"] += 1
    if den == 0.0:
        stats["zero_delta"] += 1
        return
    stats["den"] += den
    for s in factors:
        stats["num"][s] += num[s]
        if s > 0:  # the effective delta is undefined at s = 0
            stats["per_tensor"][s].append((math.sqrt(num[s]) / (s * math.sqrt(den)), name))


def _summarize(factor: float, stats: dict) -> dict:
    if factor == 0:
        return {"factor": factor, "effective_delta_overall": None, "worst5": [],
                "tensors_with_delta": stats["tensors"] - stats["zero_delta"], "tensors_zero_delta": stats["zero_delta"]}
    if stats["den"] == 0.0:  # candidate equals base everywhere: nothing to measure
        return {"factor": factor, "effective_delta_overall": None, "worst5": [],
                "tensors_with_delta": 0, "tensors_zero_delta": stats["zero_delta"]}
    overall = math.sqrt(stats["num"][factor]) / (factor * math.sqrt(stats["den"]))
    worst = sorted(stats["per_tensor"][factor])[:5]
    return {
        "factor": factor,
        "effective_delta_overall": round(overall, 4),
        "worst5": [{"tensor": name, "effective_delta": round(r, 4)} for r, name in worst],
        "tensors_with_delta": len(stats["per_tensor"][factor]),
        "tensors_zero_delta": stats["zero_delta"],
    }


def copy_side_files(cand_dir: Path, base_dir: Path, out_dir: Path) -> dict:
    """Copy the candidate's non-weight files (config, tokenizer, chat template, preprocessors). Report what is skipped."""
    copied, skipped = [], []
    for p in sorted(cand_dir.iterdir()):
        if not p.is_file() or p.suffix == ".safetensors" or p.name in SKIP_COPY:
            if p.is_file():
                skipped.append(p.name)
            continue
        shutil.copyfile(p, out_dir / p.name)
        copied.append(p.name)
    base_only = sorted(
        p.name for p in base_dir.iterdir() if p.is_file() and p.suffix != ".safetensors" and p.name not in SKIP_COPY
        and not (cand_dir / p.name).exists()
    )
    return {"copied": copied, "skipped_from_candidate": skipped, "base_only_not_copied": base_only}


def blend(base_dir: Path, cand_dir: Path, out_root: Path, factors: list[float]) -> dict:
    """Write one blended checkpoint per factor under ``out_root/s<NNN>``; return stats and side-file report."""
    base_infos, base_starts = _tensor_locations(base_dir)
    cand_infos, cand_starts = _tensor_locations(cand_dir)
    check_compatible(base_infos, cand_infos)
    out_dirs = {s: out_root / f"s{round(s * 100):03d}" for s in factors}
    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    for d in out_dirs.values():
        shutil.copyfile(cand_dir / INDEX_NAME, d / INDEX_NAME)
    side = {}
    for s, d in out_dirs.items():
        side[s] = copy_side_files(cand_dir, base_dir, d)
    stats = {"num": {s: 0.0 for s in factors}, "den": 0.0, "zero_delta": 0, "tensors": 0,
             "per_tensor": {s: [] for s in factors}}
    shards = sorted({info["file"] for info in cand_infos.values()})
    for shard in shards:
        names = [n for n, info in cand_infos.items() if info["file"] == shard]
        entries = [(n, cand_infos[n]["dtype"], cand_infos[n]["shape"],
                    math.prod(cand_infos[n]["shape"]) * ELEM_BYTES[cand_infos[n]["dtype"]]) for n in names]
        header = _header_bytes(entries)
        handles = {}
        for s, d in out_dirs.items():
            fh = open(d / shard, "wb")
            fh.write(struct.pack("<Q", len(header)))
            fh.write(header)
            handles[s] = fh
        try:
            for n in names:
                _blend_tensor(n, cand_infos[n], base_dir, base_infos[n], base_starts[base_infos[n]["file"]],
                              cand_dir, cand_starts[shard], handles, factors, stats)
        finally:
            for fh in handles.values():
                fh.close()
    results = {}
    for s in factors:
        results[f"s{round(s * 100):03d}"] = {**_summarize(s, stats), "side_files": side[s]}
    return results


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--cand", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--factors", default="0.4,0.6,0.8")
    ap.add_argument("--stats_json", type=Path, default=None)
    args = ap.parse_args(argv)
    factors = [float(x) for x in args.factors.split(",") if x.strip()]
    results = blend(args.base, args.cand, args.out, factors)
    text = json.dumps(results, indent=1)
    if args.stats_json:
        args.stats_json.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
