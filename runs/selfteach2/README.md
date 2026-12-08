# selfteach2 — parallel self-teaching (rejection-sampling) round, PREPARED NOT LAUNCHED

Model: `final075 = rahulsingh22/sensorbench-final-final1p-s075` (LoRA r64 on Qwen/Qwen3-4B-Instruct-2507), served
with vLLM multi-LoRA through `sensorbench/scripts/modal/eval_modal.sh` → `eval_app.py` → `eval.sh`.
Settings: t16libs = `--max_turns 16 --stateful_sandbox --sci_libs --prompt_variant efficient_libs --turn_reminder
--final_answer_on_limit` (passed as one `EVAL_VARIANTS` entry).

## Pipeline (in order)
1. `bash runs/selfteach2/package_shards.sh` — builds `data/selfteach2/items.jsonl` (2,000 train items, all 33
   trained types balanced, 30% real-data train items, every final-SFT-set id excluded, train seeds only) plus
   `data/selfteach2/shards/shard{0..7}.tar` (250 items each, `train.jsonl` + `files/` for `eval.sh --items_tar`).
2. `bash runs/selfteach2/upload_shards.sh` — uploads the tars to `rahulsingh22/sensorbench` as
   `selfteach2/shard<i>.tar` (the `ITEMS_TAR` of each shard).
3. `bash runs/selfteach2/run_all.sh` — REVIEWER APPROVES FIRST, then run: 8 Modal L40S containers at the same time
   (one per shard, `systemd-run --user --collect`, 60 s stagger, total-cost guard `$40` via
   `sensorbench.spend_guard`), each `--split train --seeds 0,1,2,3` with `SKIP_BASE=1` and the single adapter
   `final075` (so eval.sh gives the whole `EVAL_DEADLINE_S=6600` to the one run; `TIMEOUT_MIN=120` = Modal cap).
   Ends with `modal app stop -y <appid>` for every shard app.
4. `bash runs/selfteach2/fetch_results.sh` — downloads each shard's trajectories from
   `rahulsingh22/sensorbench-runs` (`train/<ts>-Qwen3-4B-Instruct-2507/final075__t16libs/`) into
   `$RUNS_DIR/results/shard<i>/`, writes `shard_paths.txt`.
5. `bash runs/selfteach2/collect.sh` — `sensorbench/scripts/selfteach_collect.py` over the shards →
   `data/selfteach2/{sft_selfteach2.jsonl, pass_rates.jsonl, rl_items.jsonl, collect_report.json}`:
   per-item pass rate (0–4), kept trace = correct + non-forced + FINAL_ANSWER grounded in a tool output
   (`check_answer_grounding.py` logic), shortest per item, SFT rows in the `sft_selfdistill.jsonl` format already in
   t16libs form; `rl_items.jsonl` = items with pass rate 1–3 of 4 (RL pilot set).

`RUNS_DIR` defaults to `runs/selfteach2` in the parent of `halo-private/` (logs, appids, results).

## Sizing / cost (L40S $1.95/h)
- Per shard: 250 items × 4 seeds = 1,000 episodes at 0.25–0.4 episodes/s per container = 2,500–4,000 s (42–67 min)
  + ~5 min start-up → 47–72 min. `EVAL_DEADLINE_S=6600` (110 min) so no shard is cut off.
- Wall time (8 in parallel): ~50–75 min, hard cap 120 min (`TIMEOUT_MIN=120`).
- Cost: expected 8 × ~60 min × $1.95/h ≈ $15.60; worst case 8 × 120 min × $1.95/h = $31.20; guard `TOTAL_CAP_USD=40`
  checked against 80% of the Modal credit before launch.

Tests: `uv run --offline --no-project --python 3.12 --with pytest --with numpy --with pandas==2.3.3
python -m pytest -q sensorbench/tests/test_selfteach_collect.py`
