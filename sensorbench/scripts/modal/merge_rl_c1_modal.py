"""Merge the RL cycle-1 LoRA adapter (step 60, rahulsingh22/sensorbench-q35-rl-c1) into the merged wise075 weights
rahulsingh22/sensorbench-q35-sft-v3-wise075 (Modal CPU, no GPU). Copy of sensorbench/scripts/modal/merge_lora_modal.py with
BASE/ADAPTER/OUT changed and the adapter key prefix made tolerant (both naming styles are mapped; every key must still match the base).

Merge rule (same as peft merge_and_unload for r=64, lora_alpha=128, no rslora/dora):
    W' = W + (lora_alpha / r) * B @ A, computed in float32, rounded to bf16 (round-to-nearest-even).

Output = a copy of the ORIGINAL base checkpoint under the original key names:
  - every shard is copied, then only the bf16 bytes of the LoRA-targeted tensors are rewritten in place
    (headers, dtypes, shapes and offsets stay byte-identical; config, tokenizer and vision tower are copied as-is);
  - verification: same tensor set and headers as the base, and the set of tensors whose bytes differ == the 248 targets.
Upload: private HF model repo rahulsingh22/sensorbench-q35-sft-v3-merged.

Run:  set -a; . halo-private/.env; set +a; uvx --offline --from modal==1.7.0 modal run sensorbench/scripts/modal/merge_rl_c1_modal.py
HF_TOKEN is passed to the function as a call argument (never written to disk or printed). Report: sensorbench/scripts/modal/merge_report_rl_c1.json
"""
import json
import os
import re
import sys
import time

import modal

# bf16 merge arithmetic (fp32 accumulate, bf16 storage) shared with the tests in halo-private/sensorbench/tests.
MERGE_MATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "merge_math.py")
sys.path.insert(0, os.path.dirname(MERGE_MATH))
from merge_math import bf16_bytes, bf16_round, merge_delta, relative_change, retained_fraction  # noqa: E402

BASE = "rahulsingh22/sensorbench-q35-sft-v3-wise075"
ADAPTER = "rahulsingh22/sensorbench-q35-rl-c1"
OUT = "rahulsingh22/sensorbench-q35-rl-c1-merged"
EXPECT_ADAPTER_TENSORS = 496
EXPECT_TARGETS = 248
EXPECT_BASE_TENSORS = 738
OUT_DIR = "/root/merged"

image = (modal.Image.debian_slim(python_version="3.12").pip_install(
    "numpy==2.4.6", "huggingface_hub==1.33.0")
    .add_local_file(MERGE_MATH, "/root/merge_math.py").env({"PYTHONPATH": "/root"}))
app = modal.App("sb-merge-q35-sft-v3", image=image)


def _read_header(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    return hdr, 8 + n


def _read_f32(path, data_start, info):
    import numpy as np
    assert info["dtype"] == "BF16", info["dtype"]
    b, e = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_start + b)
        raw = f.read(e - b)
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).reshape(info["shape"])


def _digest(path, data_start, info):
    import hashlib
    b, e = info["data_offsets"]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(data_start + b)
        h.update(f.read(e - b))
    return h.hexdigest()


@app.function(image=image, cpu=4, memory=16384, timeout=15 * 60)
def merge(hf_token: str, out_repo: str, mult: float) -> dict:
    import shutil
    import numpy as np
    from huggingface_hub import create_repo, hf_hub_download, snapshot_download, upload_folder

    t0 = time.time()
    base_dir = snapshot_download(BASE, token=hf_token)
    ad_cfg = json.load(open(hf_hub_download(ADAPTER, "adapter_config.json", token=hf_token)))
    assert ad_cfg["r"] == 64 and ad_cfg["lora_alpha"] == 128, ad_cfg
    assert not ad_cfg.get("use_rslora") and not ad_cfg.get("use_dora"), ad_cfg
    scale = mult * ad_cfg["lora_alpha"] / ad_cfg["r"]   # mult < 1: WiSE-FT blend toward the base
    ad_path = hf_hub_download(ADAPTER, "adapter_model.safetensors", token=hf_token)
    ad_hdr, ad_ds = _read_header(ad_path)
    assert len(ad_hdr) == EXPECT_ADAPTER_TENSORS, len(ad_hdr)

    base_index = json.load(open(os.path.join(base_dir, "model.safetensors.index.json")))["weight_map"]
    assert len(base_index) == EXPECT_BASE_TENSORS, len(base_index)

    # adapter module -> base key (text-only naming -> Qwen3.5 language-model naming); every key must exist in the base
    pairs = {}
    for k in ad_hdr:
        if not k.endswith(".lora_A.weight"):
            continue
        kb = k.replace(".lora_A.weight", ".lora_B.weight")
        assert kb in ad_hdr, kb
        # accept both adapter naming styles: base_model.model.model.layers.N (text-only) and
        # base_model.model.model.language_model.layers.N (Qwen3.5 multimodal naming); every key must still exist in the base
        stem = k.replace("base_model.model.", "", 1)
        if stem.startswith("model.language_model.layers."):
            pass
        elif stem.startswith("model.layers."):
            stem = "model.language_model.layers." + stem[len("model.layers."):]
        else:
            raise AssertionError(f"unexpected adapter key {k}")
        bkey = stem.replace(".lora_A.weight", ".weight")
        assert bkey in base_index, f"no base tensor for adapter key {k}: {bkey}"
        pairs[bkey] = (k, kb)
    assert len(pairs) == EXPECT_TARGETS, len(pairs)
    print("adapter modules mapped:", len(pairs), "scale:", scale, flush=True)

    shutil.rmtree(OUT_DIR, ignore_errors=True)
    os.makedirs(OUT_DIR)
    shards = sorted(set(base_index.values()))
    changed, rel_by_kind = [], {}
    tot = {"base": 0.0, "change": 0.0, "delta": 0.0}  # float64 sums of squares over all targets
    for sh in shards:
        dst = os.path.join(OUT_DIR, sh)
        shutil.copyfile(os.path.join(base_dir, sh), dst)
        hdr, ds = _read_header(dst)
        for bkey in [k for k, s in base_index.items() if s == sh and k in pairs]:
            ka, kb = pairs[bkey]
            A = _read_f32(ad_path, ad_ds, ad_hdr[ka])
            B = _read_f32(ad_path, ad_ds, ad_hdr[kb])
            D = scale * (B @ A)
            W = _read_f32(dst, ds, hdr[bkey])
            assert D.shape == W.shape, (bkey, D.shape, W.shape)
            new = W + D  # float32 accumulation
            b, _ = hdr[bkey]["data_offsets"]
            with open(dst, "r+b") as f:
                f.seek(ds + b)
                f.write(bf16_bytes(new))  # the one rounding: bf16 storage
            stored = bf16_round(new)
            tot["base"] += float(np.sum(W.astype(np.float64) ** 2))
            tot["change"] += float(np.sum((stored.astype(np.float64) - W.astype(np.float64)) ** 2))
            tot["delta"] += float(np.sum(D.astype(np.float64) ** 2))
            kind = re.sub(r"^model\.language_model\.layers\.\d+\.", "", bkey)
            rel_by_kind.setdefault(kind, []).append(retained_fraction(W, D, stored))
            changed.append(bkey)
        print("shard done", sh, flush=True)
    for name in os.listdir(base_dir):
        src = os.path.join(base_dir, name)
        if os.path.isfile(src) and not os.path.exists(os.path.join(OUT_DIR, name)):
            shutil.copyfile(src, os.path.join(OUT_DIR, name))

    # verification: same tensor set and headers as base; the tensors whose bytes differ are exactly the 248 targets
    assert len(changed) == EXPECT_TARGETS and len(set(changed)) == EXPECT_TARGETS
    diff, n_tensors = [], 0
    for sh in shards:
        bh, bds = _read_header(os.path.join(base_dir, sh))
        oh, ods = _read_header(os.path.join(OUT_DIR, sh))
        assert bh.keys() == oh.keys(), sh
        for k in bh:
            assert bh[k] == oh[k], (k, bh[k], oh[k])
            n_tensors += 1
            if _digest(os.path.join(base_dir, sh), bds, bh[k]) != _digest(os.path.join(OUT_DIR, sh), ods, oh[k]):
                diff.append(k)
    assert n_tensors == EXPECT_BASE_TENSORS, n_tensors
    assert sorted(diff) == sorted(changed), (len(diff), len(changed))
    print("verified: tensors", n_tensors, "changed", len(diff), flush=True)
    rel_change = float(np.sqrt(tot["change"] / tot["base"]))
    retained = float(np.sqrt(tot["change"] / tot["delta"]))
    print(f"CHECK relative ||merged - base|| / ||base|| = {rel_change:.6g}  (intended delta: {float(np.sqrt(tot['delta'] / tot['base'])):.6g})", flush=True)
    print(f"CHECK delta retained in bf16 storage = {retained:.4f} (1.0 = all of the intended delta)", flush=True)

    manifest = {
        "base": BASE, "adapter": ADAPTER, "mult": mult, "scale": scale,
        "rule": "W' = W + mult * (alpha/r) * B @ A, fp32, rounded to bf16",
        "tensors_total": n_tensors, "tensors_changed": len(diff),
        "relative_change": rel_change, "delta_retained": retained,
        "changed_kinds": {k: {"n": len(v), "retained_mean": round(float(np.mean(v)), 4),
                              "retained_min": round(float(np.min(v)), 4)} for k, v in sorted(rel_by_kind.items())},
    }
    json.dump(manifest, open(os.path.join(OUT_DIR, "MERGE_MANIFEST.json"), "w"), indent=1)
    create_repo(out_repo, private=True, exist_ok=True, token=hf_token)
    upload_folder(repo_id=out_repo, repo_type="model", folder_path=OUT_DIR, token=hf_token,
                  commit_message=f"LoRA sft_v3 merged into Qwen/Qwen3.5-4B (manual merge, mult {mult})")
    manifest.update({"repo": out_repo, "private": True, "seconds": round(time.time() - t0)})
    return manifest


@app.local_entrypoint()
def main(mult: float = 1.0, out_repo: str = OUT):
    res = merge.remote(os.environ["HF_TOKEN"], out_repo, mult)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "merge_report.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("MERGE_OK", res["tensors_changed"], res["repo"], res["seconds"], "s")
