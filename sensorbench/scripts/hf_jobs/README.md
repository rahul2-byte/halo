# HF Jobs launch scripts

Jobs run the pinned image (Halo 1.3.0 lives at `/workspace`); our code comes from a private HF dataset repo.

- `./push_code.sh` snapshots `sensorbench/` and `examples/{grpo/environmental,sft}/sensorbench` to `$CODE_REPO` (default `rahulsingh22/sensorbench-code`). Re-run after every code change.
- `job_bootstrap.sh` (in-job) downloads it to `/workspace/sb`, overlays onto `/workspace`, sets PYTHONPATH, execs the command.
- `./cpu_check.sh` imports, tests, bwrap probe on `cpu-basic`. `./sft_smoke.sh` 20-step Halo SFT on `h200`, pushes `$SB_NS/halo-smoke-sft`. `./env_grpo.sh <cfg>` is an untested stub.
- Logs: `uvx --from huggingface_hub hf jobs logs <namespace>/<id>`. HF_TOKEN comes from `.env` and is passed with `--secrets`.
- Namespace: the token belongs to `rahulsingh22`; override with `SB_NS`.
- bubblewrap does NOT work in HF Jobs (no user namespaces); use another sandbox backend there.
