"""Keep an eval run: print the first 3 trajectories to stdout and upload the run dir to a PRIVATE dataset repo.

    python upload_run.py <out_dir> <model_id> [eval.sh args, for --split]

Never raises (best effort, always exit 0). Trajectories contain gold answers, so a public repo is refused.
"""
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO = "rahulsingh22/sensorbench-runs"


def split_name(argv: list[str]) -> str:
    """The --split value from the eval.sh args (default 'eval'); it is the top-level folder of the upload."""
    for i, a in enumerate(argv):
        if a == "--split" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--split="):
            return a.split("=", 1)[1]
    return "eval"


def main() -> None:
    out, model = Path(sys.argv[1]), sys.argv[2]
    split = split_name(sys.argv[3:])
    traj = out / "trajectories.jsonl"
    if not traj.exists():  # LoRA sweep: per-run subdirs (base/, <adapter>/)
        traj = next(iter(sorted(out.glob("*/trajectories.jsonl"))), traj)
    if traj.exists():
        for i, line in enumerate(traj.read_text().splitlines()[:3]):
            try:
                t = json.loads(line)
                head = {k: t.get(k) for k in ("id", "template", "tier", "objective", "format_ok", "n_tool_calls", "n_errors", "gold")}
                body = json.dumps(head, default=str) + "\n" + json.dumps(t.get("messages"), default=str, ensure_ascii=False)
            except Exception as exc:  # noqa: BLE001
                body = f"unparseable: {exc}"
            print(f"[traj {i}] {body[:3000]}", flush=True)
    else:
        print("[upload_run] no trajectories.jsonl (run died early)", flush=True)
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
        if not api.repo_info(REPO, repo_type="dataset").private:
            print(f"[upload_run] REFUSING upload: {REPO} is public", flush=True)
            return
        stage = Path(tempfile.mkdtemp())
        for name in ("trajectories.jsonl", "result.json", "sweep_summary.json", "*/trajectories.jsonl", "*/result.json"):
            for src in out.glob(name):  # top level, plus one subdir per run in a LoRA sweep
                dst = stage / src.relative_to(out)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, dst)
        log = out / "vllm.log"
        if log.exists():
            (stage / "vllm.log.tail").write_text("\n".join(log.read_text(errors="replace").splitlines()[-300:]))
        path = f"{split}/{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{model.split('/')[-1]}"
        api.upload_folder(folder_path=str(stage), path_in_repo=path, repo_id=REPO, repo_type="dataset")
        print(f"[upload_run] uploaded to dataset {REPO} at {path}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[upload_run] upload failed: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
