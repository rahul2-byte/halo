"""Scale a PEFT LoRA adapter's strength: multiply every lora_B weight by s (delta = B@A scales by s), push to a new PRIVATE repo.

Usage: python scale_adapter.py --src org/repo --scale 0.75 --dst org/new-repo   (HF_TOKEN in env)
Reads/writes safetensors by hand (no torch needed); supports BF16/F16/F32.
"""
import argparse
import json
import os
import struct
import tempfile
from pathlib import Path

import struct as _st
from array import array

FMT = {"F32": "f", "F16": "e"}


def _to_f32(raw: bytes, dt: str) -> list:
    if dt == "BF16":
        u = array("H")
        u.frombytes(raw)
        return list(_st.unpack(f"<{len(u)}f", b"".join(_st.pack("<HH", 0, x) for x in u)))
    return list(_st.unpack(f"<{len(raw) // _st.calcsize(FMT[dt])}{FMT[dt]}", raw))


def _from_f32(a, dt: str) -> bytes:
    if dt == "BF16":  # round to nearest even
        u = _st.unpack(f"<{len(a)}I", _st.pack(f"<{len(a)}f", *a))
        return array("H", [((x + 0x7FFF + ((x >> 16) & 1)) >> 16) & 0xFFFF for x in u]).tobytes()
    return _st.pack(f"<{len(a)}{FMT[dt]}", *a)


def scale_safetensors(src: Path, dst: Path, s: float) -> int:
    """Rewrite safetensors file with every tensor whose name contains 'lora_B' multiplied by s. Returns count scaled."""
    data = src.read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + n])
    body = data[8 + n:]
    out, n_scaled = bytearray(body), 0
    for name, meta in header.items():
        if name == "__metadata__" or "lora_B" not in name:
            continue
        a, b = meta["data_offsets"]
        out[a:b] = _from_f32([v * s for v in _to_f32(body[a:b], meta["dtype"])], meta["dtype"])
        n_scaled += 1
    dst.write_bytes(struct.pack("<Q", n) + data[8:8 + n] + bytes(out))
    return n_scaled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    from huggingface_hub import HfApi, snapshot_download
    tok = os.environ["HF_TOKEN"]
    with tempfile.TemporaryDirectory() as d:
        sd = Path(snapshot_download(a.src, token=tok, local_dir=Path(d) / "src"))
        od = Path(d) / "out"
        od.mkdir()
        for f in sd.iterdir():
            if f.is_file() and f.name != "adapter_model.safetensors":
                (od / f.name).write_bytes(f.read_bytes())
        n = scale_safetensors(sd / "adapter_model.safetensors", od / "adapter_model.safetensors", a.scale)
        assert n > 0, "no lora_B tensors found"
        api = HfApi(token=tok)
        api.create_repo(a.dst, private=True, exist_ok=True)
        api.upload_folder(repo_id=a.dst, folder_path=str(od), commit_message=f"{a.src} x{a.scale}")
        print(f"scaled {n} lora_B tensors by {a.scale}; pushed {a.dst}; private={api.model_info(a.dst).private}")


if __name__ == "__main__":
    main()
