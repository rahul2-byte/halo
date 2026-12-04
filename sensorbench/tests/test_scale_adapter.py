import json
import struct

from sensorbench.scripts.scale_adapter import _from_f32, _to_f32, scale_safetensors


def _write(path, tensors):
    header, blob = {}, b""
    for k, (dt, arr) in tensors.items():
        raw = _from_f32(arr, dt)
        header[k] = {"dtype": dt, "shape": [len(arr)], "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + blob)


def _read(path):
    d = path.read_bytes()
    n = struct.unpack("<Q", d[:8])[0]
    h = json.loads(d[8:8 + n])
    b = d[8 + n:]
    return {k: _to_f32(b[m["data_offsets"][0]:m["data_offsets"][1]], m["dtype"]) for k, m in h.items()}


def test_scale_only_lora_b(tmp_path):
    A = [1.0, -2.0, 0.5, 4.0]
    B = [2.0, 4.0, -8.0, 1.0]
    _write(tmp_path / "a.safetensors", {"x.lora_A.weight": ("BF16", A), "x.lora_B.weight": ("BF16", B), "y.lora_B.weight": ("F32", B)})
    n = scale_safetensors(tmp_path / "a.safetensors", tmp_path / "b.safetensors", 0.5)
    r = _read(tmp_path / "b.safetensors")
    assert n == 2
    assert r["x.lora_A.weight"] == A
    assert r["x.lora_B.weight"] == [v * 0.5 for v in B]
    assert r["y.lora_B.weight"] == [v * 0.5 for v in B]
