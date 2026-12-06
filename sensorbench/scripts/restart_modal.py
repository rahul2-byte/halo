"""Modal CPU job for restart_from_checkpoint.py: fp32 LoRA merge at an exact adapter commit, then the remaining-data build.

Run only by restart_from_checkpoint.py (uvx --offline --from modal==1.7.0 modal run ...). Merge rule as in
runs/rl_c1_merged/merge_modal.py: W' = W + (alpha/r) * B @ A in float32, one rounding to bf16; the output keeps the
base's shards, headers and tensor set, and only the targeted tensors' bytes change.
"""
import json
import os
import shutil
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import restart_from_checkpoint as rfc  # noqa: E402  (pure checks shared with the laptop side)

OUT_DIR = "/root/merged"
DATA_DIR = "/root/data"

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.4.6", "huggingface_hub==1.33.0", "pyarrow==26.0.1")
         .add_local_file(os.path.join(HERE, "merge_math.py"), f"/root/app/sensorbench/scripts/merge_math.py", copy=True)
         .add_local_file(os.path.join(HERE, "stability_rules.py"), f"/root/app/sensorbench/scripts/stability_rules.py", copy=True)
         .add_local_file(os.path.join(HERE, "restart_point.py"), f"/root/app/sensorbench/scripts/restart_point.py", copy=True)
         .add_local_file(os.path.join(HERE, "restart_from_checkpoint.py"), f"/root/app/sensorbench/scripts/restart_from_checkpoint.py", copy=True)
         .env({"PYTHONPATH": "/root/app/sensorbench/scripts"}))  # same layout as the repo (stability_rules.py resolves its root)
app = modal.App("sb-restart-from-checkpoint", image=image)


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


def _pairs(ad_hdr, base_index):
    """base tensor key -> (adapter lora_A key, adapter lora_B key). Both adapter naming styles are mapped."""
    pairs = {}
    for k in ad_hdr:
        if not k.endswith(".lora_A.weight"):
            continue
        kb = k.replace(".lora_A.weight", ".lora_B.weight")
        if kb not in ad_hdr:
            raise rfc.RestartRefused(f"adapter key {k} has no lora_B partner")
        stem = k.replace("base_model.model.", "", 1)
        if stem.startswith("model.language_model.layers."):
            pass
        elif stem.startswith("model.layers."):
            stem = "model.language_model.layers." + stem[len("model.layers."):]
        else:
            raise rfc.RestartRefused(f"unexpected adapter key {k}")
        bkey = stem.replace(".lora_A.weight", ".weight")
        if bkey not in base_index:
            raise rfc.RestartRefused(f"no base tensor for adapter key {k}: {bkey}")
        pairs[bkey] = (k, kb)
    if len(ad_hdr) != 2 * len(pairs):
        raise rfc.RestartRefused(f"adapter has {len(ad_hdr)} tensors for {len(pairs)} modules (expected A and B each)")
    return pairs


@app.function(image=image, cpu=4, memory=16384, timeout=20 * 60)
def build(hf_token, base, adapter, revision, step, pool, out_model, out_data, exclude_ids, batch):
    import numpy as np
    import pyarrow as pa
    from merge_math import bf16_bytes, bf16_round  # noqa: PLC0415 (numpy lives in the Modal image only)
    import pyarrow.parquet as pq
    from huggingface_hub import create_repo, hf_hub_download, snapshot_download, upload_folder

    t0 = time.time()
    # 1. adapter at the exact commit: refused unless LoRA r64 / alpha 128 on the 12 modules
    cfg = json.load(open(hf_hub_download(adapter, "adapter_config.json", revision=revision, token=hf_token)))
    rfc.check_adapter_config(cfg)
    scale = cfg["lora_alpha"] / cfg["r"]
    ad_path = hf_hub_download(adapter, "adapter_model.safetensors", revision=revision, token=hf_token)
    ad_hdr, ad_ds = _read_header(ad_path)

    # 2. base model (its commit recorded), tensor map, adapter pairs
    base_dir = snapshot_download(base, token=hf_token)
    base_sha = os.path.basename(os.path.normpath(base_dir))
    base_index = json.load(open(os.path.join(base_dir, "model.safetensors.index.json")))["weight_map"]
    pairs = _pairs(ad_hdr, base_index)
    if len(pairs) != rfc.TARGETS_QWEN35_4B:
        raise rfc.RestartRefused(f"{len(pairs)} LoRA modules mapped, expected {rfc.TARGETS_QWEN35_4B}")
    print("adapter modules mapped:", len(pairs), "scale:", scale, "base commit:", base_sha, flush=True)

    # 3. fp32 merge, bf16 storage, shard by shard
    shutil.rmtree(OUT_DIR, ignore_errors=True)
    os.makedirs(OUT_DIR)
    shards = sorted(set(base_index.values()))
    changed = []
    tot = {"base": 0.0, "change": 0.0, "delta": 0.0}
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
            new = W + D
            b, _ = hdr[bkey]["data_offsets"]
            with open(dst, "r+b") as f:
                f.seek(ds + b)
                f.write(bf16_bytes(new))
            stored = bf16_round(new)
            tot["base"] += float(np.sum(W.astype(np.float64) ** 2))
            tot["change"] += float(np.sum((stored.astype(np.float64) - W.astype(np.float64)) ** 2))
            tot["delta"] += float(np.sum(D.astype(np.float64) ** 2))
            changed.append(bkey)
        print("shard done", sh, flush=True)
    for name in os.listdir(base_dir):
        src = os.path.join(base_dir, name)
        if os.path.isfile(src) and not os.path.exists(os.path.join(OUT_DIR, name)):
            shutil.copyfile(src, os.path.join(OUT_DIR, name))

    # 4. verification: same tensor set and headers as the base; changed bytes are exactly the targets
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
    assert sorted(diff) == sorted(changed) and len(set(changed)) == len(changed), (len(diff), len(changed))
    rel_change = float(np.sqrt(tot["change"] / tot["base"]))
    retained = float(np.sqrt(tot["change"] / tot["delta"]))
    print(f"CHECK relative ||merged - base|| / ||base|| = {rel_change:.6g}", flush=True)
    print(f"CHECK delta retained in bf16 storage = {retained:.4f}", flush=True)
    json.dump({"base_sha": base_sha, "adapter": adapter, "revision": revision, "step": step, "scale": scale,
               "tensors_total": n_tensors, "tensors_changed": len(diff), "relative_change": rel_change,
               "delta_retained": retained},
              open(os.path.join(OUT_DIR, "MERGE_MANIFEST.json"), "w"), indent=1)

    # 5. remaining data: trained prompts of steps 1..step at the revision, matched to pool ids
    pool_path = hf_hub_download(pool, "train.parquet", repo_type="dataset", token=hf_token)
    pool_tbl = pq.read_table(pool_path)
    pool_ids = pool_tbl.column("id").to_pylist()
    index = rfc.build_prompt_index(zip(pool_ids, pool_tbl.column("prompt").to_pylist()))
    prompts_by_step = {}
    for k in range(1, step + 1):
        p = hf_hub_download(adapter, f"completions/completions_{k:05d}/rank00.parquet", repo_type="model",
                            revision=revision, token=hf_token)
        prompts_by_step[k] = pq.read_table(p, columns=["prompt"]).column("prompt").to_pylist()
    trained, per_step = rfc.trained_ids(prompts_by_step, index, step, batch)
    excluded_all = sorted(set(trained) | set(exclude_ids))
    keep, n_excl = rfc.remaining_ids(pool_ids, excluded_all)
    keep_set = set(keep)
    rem_tbl = pool_tbl.filter(pa.array([i in keep_set for i in pool_ids]))
    assert rem_tbl.num_rows == len(keep) and rem_tbl.schema.equals(pool_tbl.schema)
    os.makedirs(DATA_DIR, exist_ok=True)
    pq.write_table(rem_tbl, os.path.join(DATA_DIR, "train.parquet"))
    shutil.copyfile(hf_hub_download(pool, "files.tar", repo_type="dataset", token=hf_token),
                    os.path.join(DATA_DIR, "files.tar"))
    print(f"data: pool {len(pool_ids)}, trained {len(trained)}, excluded {n_excl}, remaining {len(keep)}", flush=True)

    # 6. push both private repos
    create_repo(out_model, private=True, exist_ok=True, token=hf_token)
    upload_folder(repo_id=out_model, repo_type="model", folder_path=OUT_DIR, token=hf_token,
                  commit_message=f"LoRA {adapter}@{revision[:10]} (step {step}) merged into {base}@{base_sha[:10]}")
    create_repo(out_data, repo_type="dataset", private=True, exist_ok=True, token=hf_token)
    upload_folder(repo_id=out_data, repo_type="dataset", folder_path=DATA_DIR, token=hf_token,
                  commit_message=f"pool {pool} minus {len(excluded_all)} ids trained through step {step}")
    return {
        "base_sha": base_sha, "adapter": adapter, "revision": revision, "step": step,
        "tensors_total": n_tensors, "tensors_changed": len(diff), "relative_change": rel_change,
        "delta_retained": retained, "pool_ids": pool_ids, "trained_ids": trained,
        "per_step_ids": {str(k): v for k, v in per_step.items()}, "rows_remaining": len(keep),
        "model_repo": out_model, "data_repo": out_data, "private": True,
        "seconds": round(time.time() - t0),
    }


def _digest(path, data_start, info):
    import hashlib

    b, e = info["data_offsets"]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(data_start + b)
        h.update(f.read(e - b))
    return h.hexdigest()


@app.local_entrypoint()
def main(base: str, adapter: str, revision: str, step: int, pool: str, out_model: str, out_data: str,
         exclude_json: str = "[]", batch: int = 8, report: str = "restart_modal.json"):
    res = build.remote(os.environ["HF_TOKEN"], base, adapter, revision, step, pool, out_model, out_data,
                       json.loads(exclude_json), batch)
    with open(report, "w") as f:
        json.dump(res, f, indent=1)
    print("RESTART_BUILD_OK", res["tensors_changed"], res["model_repo"], res["data_repo"], res["seconds"], "s")
