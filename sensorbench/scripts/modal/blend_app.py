"""Modal CPU job: WiSE-FT blends of the base model and a candidate, pushed to private model repos.

Launched by hand, never from a Make target:
  HF_TOKEN from the environment, then
  uvx --offline --from modal==1.7.0 modal run sensorbench/scripts/modal/blend_app.py
The blend runs in one streaming pass over the candidate's shards (sensorbench/scripts/blend_weights.py); each blend
factor is one private repo, rahulsingh22/sensorbench-q35-blend-s<NNN>. Nothing is evaluated here.
"""

import json
import os

import modal

BASE = "Qwen/Qwen3.5-4B"
CAND = "rahulsingh22/sensorbench-q35-rl-c3-pilot-merged"
FACTORS = [0.4, 0.6, 0.8]
REPO_OWNER = "rahulsingh22"
REPO_PREFIX = "sensorbench-q35-blend"
HUB_VERSION = "1.4.1"  # same as the local `hf` CLI
SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "blend_weights.py")

app = modal.App("sensorbench-wise-blend")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.4.6", f"huggingface_hub=={HUB_VERSION}", "hf_transfer==0.1.9")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_file(SCRIPT, "/root/blend_weights.py")
)


@app.function(image=image, cpu=6, memory=24576, timeout=2100)  # default ephemeral disk (>= 512 GiB, enough for ~46 GB)
def blend_remote(hf_token: str, factors: list[float]) -> dict:
    import sys
    from pathlib import Path

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    sys.path.insert(0, "/root")
    import blend_weights as bw

    api = HfApi(token=hf_token)
    base_dir = Path("/work/base")
    cand_dir = Path("/work/cand")
    out_root = Path("/work/out")
    snapshot_download(BASE, local_dir=base_dir, allow_patterns=["*.safetensors", "*.json"], token=hf_token)
    snapshot_download(CAND, local_dir=cand_dir, allow_patterns=["*.safetensors", "*.json"], token=hf_token)
    print("[blend] downloads done", flush=True)

    results = bw.blend(base_dir, cand_dir, out_root, factors)
    print("[blend] blend stats:", json.dumps(results, indent=1), flush=True)

    report = {"blends": results, "repos": {}}
    cand_index = json.loads((cand_dir / bw.INDEX_NAME).read_text())["weight_map"]
    base_config = json.loads((base_dir / "config.json").read_text())
    for f in factors:
        tag = f"s{round(f * 100):03d}"
        repo_id = f"{REPO_OWNER}/{REPO_PREFIX}-{tag}"
        api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=out_root / tag,
                          commit_message=f"WiSE-FT blend s={f}: base + s*(candidate - base), bf16")
        files = set(api.list_repo_files(repo_id))
        info = api.repo_info(repo_id)
        config_path = hf_hub_download(repo_id, "config.json", token=hf_token)
        index_path = hf_hub_download(repo_id, bw.INDEX_NAME, token=hf_token)
        config = json.loads(Path(config_path).read_text())
        index = json.loads(Path(index_path).read_text())["weight_map"]
        shards = sorted(set(index.values()))
        missing_shards = [s for s in shards if s not in files]
        report["repos"][repo_id] = {
            "private": bool(info.private),
            "model_type": config.get("model_type"),
            "config_matches_base": config == base_config,
            "index_tensors": len(index),
            "index_tensors_equal_candidate": set(index) == set(cand_index),
            "shards": shards,
            "shards_missing_from_repo": missing_shards,
        }
        print(f"[blend] {repo_id}: private={info.private} tensors={len(index)} "
              f"missing_shards={missing_shards}", flush=True)
    return report


@app.local_entrypoint()
def main():
    token = os.environ["HF_TOKEN"]
    report = blend_remote.remote(token, FACTORS)
    print(json.dumps(report, indent=1))
