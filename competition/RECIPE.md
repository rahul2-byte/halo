# SensorBench final model: recipe

Final model: `rahulsingh22/sensorbench-q35-blend-s040` (private until submission). Base: `Qwen/Qwen3.5-4B`.
Everything is LoRA r64 / alpha 128 on the 12 required modules (GDN included), never full weights.
Paths are relative to the repo root the repo root (the directory that holds `halo-private/`) unless they start with `halo-private/`.

Status key: **recorded** = found in a file or job record. **inferred** = best reconstruction from the records, not a logged command. **not recorded** = no record found.

Run the chain with `halo-private/sensorbench/scripts/reproduce_recipe.sh --yes` (it runs nothing unless `--yes` is given). Each step below matches one function in that script.

## Step 1. SFT v3 (LoRA on teacher traces)

- Config: `halo-private/examples/sft/sensorbench/qwen3.5-4b-sensorbench-sft.yaml` (recorded). Model `Qwen/Qwen3.5-4B`, 3 epochs, LR 2e-4, max_length 32768, LoRA r64/a128. `hub_model_id` in the file is `rahulsingh22/sensorbench-q35-sft`; the run pushed to `rahulsingh22/sensorbench-q35-sft-v3` (recorded in jobs.json, hub id), so it was overridden on the command line (inferred).
- Dataset: `halo-private/data/final_mix/q35/sft_final_t16_q35v3.jsonl`, 4,266 rows (recorded: PROGRESS.md:252, 4,266 rows; the file has 4,266 lines). Upload path in the job: `sft/sft_traces.jsonl` in the private dataset repo `rahulsingh22/sensorbench` (recorded in `sft_job.sh`). Which file was passed as TRACES: **inferred** from the row count and the manifest.
- Command (inferred; the job record gives flavor, timeout, env and hub id):
  ```
  set -a; . halo-private/.env; set +a
  cd halo-private
  FLAVOR=h200x4 HALO_TORCH_GATED_BACKWARD=1 TIMEOUT_MIN=40 \
    TRACES=$PWD/data/final_mix/q35/sft_final_t16_q35v3.jsonl \
    bash sensorbench/scripts/hf_jobs/sft_job.sh examples/sft/sensorbench/qwen3.5-4b-sensorbench-sft.yaml \
    --hub_model_id=rahulsingh22/sensorbench-q35-sft-v3
  ```
  Recorded job: HF job `6b1476d7dccc34da9454dc21`. Launch-command text: **not recorded** (the job record has no argv).
- Input: `Qwen/Qwen3.5-4B` + the 4,266-row file. Output: adapter `rahulsingh22/sensorbench-q35-sft-v3` (private).
- Seed: 42 (yaml line 47, recorded).
- Hardware and time: 4 x H200 (`h200x4`), 234 steps, 16.7 min train, about 18.6 min billed (recorded).
- Cost: about $6.2 at $20/h (recorded, timestamp estimate; cap $13.33).

## Step 2. WiSE-FT 0.75 of SFT v3 (merge into base)

- Script: `sensorbench/scripts/modal/merge_lora_modal.py` (copied from the lab `runs/` folder into halo-private; the logic is unchanged).
- Command (inferred from the merge report and the job record "WiSE-FT merge mult=0.75"):
  ```
  uvx --offline --from modal==1.7.0 modal run sensorbench/scripts/modal/merge_lora_modal.py \
    --mult 0.75 --out-repo rahulsingh22/sensorbench-q35-sft-v3-wise075
  ```
- Rule: W' = W + mult x (alpha/r) x B@A, fp32, rounded to bf16. Scale 1.5 (recorded: `merge_report_wise075.json`, MERGE_MANIFEST).
- Input: `Qwen/Qwen3.5-4B` + `rahulsingh22/sensorbench-q35-sft-v3`. Output: `rahulsingh22/sensorbench-q35-sft-v3-wise075` (private). 248 of 738 tensors changed (recorded).
- Seed: none (deterministic arithmetic).
- Hardware and time: Modal CPU (4 cores, 16 GiB), about 137 s (recorded).
- Cost: $0.08 (recorded, estimate at CPU rate).

## Step 3. RL cycle 1 (GRPO on the environment, 60 steps)

- Config: `halo-private/examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-rl-c1.yaml` (recorded). Start model `rahulsingh22/sensorbench-q35-sft-v3-wise075`; LoRA r64/a128 on 12 modules; 60 steps; LR 5e-6 cosine; beta 0; 8 prompts x 4 generations per step; seed 42 (yaml line 112).
- Data: `rahulsingh22/sensorbench-q35-rl-c1`, 480 rows (recorded: `runs/rl_c1_pool.md`).
- Code commit: `85155a24` ("RL cycle 1 config"), code snapshot `98dc5039…` (recorded: `runs/rl_c1.md:3`).
- Command (inferred; the launcher is recorded and its env pattern is taken from `runs/rl_c3_plan.md:116-121`, but the exact c1 env line is not in the records):
  ```
  set -a; . halo-private/.env; set +a
  cd halo-private
  systemd-run --user --collect --unit sb-q35_rl_c1 --setenv=PATH="$PATH" bash -c \
    'cd halo-private && set -a && . ./.env && set +a && \
     TAG=q35_rl_c1 DATA_REPO=rahulsingh22/sensorbench-q35-rl-c1 CAP_USD=9.26 STEP_S_EST=94 \
     TRAINER_FLAVOR=rtx-pro-6000 VLLM_FLAVOR=rtx-pro-6000 \
     bash sensorbench/scripts/hf_jobs/env_grpo_ng.sh examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-rl-c1.yaml'
  ```
  `CAP_USD` = the trainer job's recorded cap (9.26). `TAG` and `STEP_S_EST` are inferred. Recorded jobs: trainer `6b154f015f905d98006049bb`, vLLM `6b154eff5f905d98006049ad`, group `sb-grpo-1206120255`.
- Input: start model + `rl-c1` data. Output: adapter `rahulsingh22/sensorbench-q35-rl-c1` (step 60).
- Hardware and time: 2 x rtx-pro-6000 (trainer + vLLM), about 94 s per step, about 1 h 38 min wall (recorded).
- Cost: about $8.96 (recorded: $4.45 trainer + $4.51 vLLM, timestamp estimate).

### Step 3b. Merge RL c1 into wise075

- Script: `sensorbench/scripts/modal/merge_rl_c1_modal.py` (recorded; same lab-repo caveat as step 2).
- Command (inferred from the script's defaults and the merge report):
  ```
  uvx --offline --from modal==1.7.0 modal run sensorbench/scripts/modal/merge_rl_c1_modal.py
  ```
  Defaults: base `rahulsingh22/sensorbench-q35-sft-v3-wise075`, adapter `rahulsingh22/sensorbench-q35-rl-c1`, out `rahulsingh22/sensorbench-q35-rl-c1-merged`, mult 1.0.
- Output: `rahulsingh22/sensorbench-q35-rl-c1-merged` (private). Cost $0.10 (estimate, about 2.7 min CPU).

## Step 4. Model #2 start: RL c2 step-10 adapter merged into rl-c1-merged

This is the start point `rahulsingh22/sensorbench-q35-rl-c1-merged-r10`.

- 4a. RL c2 run (config `qwen35-4b-sensorbench-rl-c2.yaml`, start `rl-c1-merged`, LR 5e-5, warmup 5, beta 0, data `rahulsingh22/sensorbench-q35-rl-c2`, 465 rows) was **stopped at step 20**. Its step-10 checkpoint is the one used: adapter `rahulsingh22/sensorbench-q35-rl-c2` at revision `2624fe171e540a7d9e16efd55ae59fcdc6ac4a65` (recorded: `runs/restart_c2b.json`, `runs/rl_c2b.md:3`).
  - Launch command: **not recorded**. The jobs were trainer `6b1579a45f905d9800612f2b` and vLLM `6b1579a2dccc34da94599ae7` (recorded in spend.json). The launch line itself is not in the records.
  - Hardware: 2 x rtx-pro-6000, 15:05-15:55 UTC (about 50 min). Cost $4.56 (timestamp estimate).
  - Seed: 42 (yaml line 112 of the c2 config; **inferred** that the c2 yaml has the same seed line; check before reuse).
  - The c2 data pool was built from fresh rl-c1 candidates (2,400 items, pass@4; `runs/rl_c2_pool.md`). Build command: **not recorded** as a single line.
- 4b. Restart by the merge path (fp32 merge of the step-10 adapter into `rl-c1-merged`, and removal of the already-trained rows):
  - Script: `halo-private/sensorbench/scripts/restart.sh` -> `restart_from_checkpoint.py` -> `restart_modal.py` (recorded in those files).
  - Command (inferred from `restart_c2b.json`; the tag and arguments match that record):
    ```
    cd halo-private
    set -a; . ./.env; set +a
    bash sensorbench/scripts/restart.sh c2b \
      rahulsingh22/sensorbench-q35-rl-c2@2624fe171e540a7d9e16efd55ae59fcdc6ac4a65 \
      rahulsingh22/sensorbench-q35-rl-c1-merged
    ```
  - Warning: `restart.sh` rewrites the c2b yaml in place. Run it on a clean checkout only.
  - Output: model `rahulsingh22/sensorbench-q35-rl-c1-merged-r10` (private, 248 tensors changed, delta retained 0.99 per `restart_c2b.json`) and data `rahulsingh22/sensorbench-q35-rl-c2-rem-r10` (393 rows).
  - Cost: about $0.02 (Modal CPU, 206 s, estimate).

## Step 5. RL c2b (dropped from the final chain as a model; kept as history)

- `qwen35-4b-sensorbench-rl-c2b.yaml`, 48 steps, LR 1e-5, warmup 3, epsilon_high 0.28, delta 3.0, overlong penalty 0.2, seed 42. Output adapter `rahulsingh22/sensorbench-q35-rl-c2b` (recorded). It is **not** in the final chain. Listed only because the r10 start model comes from the same restart path.
- Hardware: 2 x rtx-pro-6000, 92.5 min. Cost $8.50 (estimate).

## Step 6. RL c3 pilot (9 steps, the candidate)

- Config: `halo-private/examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-rl-c3-pilot.yaml` (recorded). Start `rahulsingh22/sensorbench-q35-rl-c1-merged-r10`; LoRA r64/a128; 9 steps; LR 1e-5 cosine; warmup 3; epsilon_high 0.28; delta 3.0; no_answer_penalty 0.2; seed 42 (yaml line 112).
- Data: `rahulsingh22/sensorbench-q35-rl-c3`, 480 rows, built by `halo-private/sensorbench/scripts/build_rl_c3_pool.py` (recorded: `runs/rl_c3_plan.md:41-43`).
- Code commit: **best reconstruction `a0bfbc29`** (the newest halo-private commit before the run-3 launch at 2026-12-07 19:35:18 UTC; a0bfbc29 is at 19:31:18 UTC). Not confirmed by a record. The run's code snapshot is `95b9477e…` (EXPECT_SNAPSHOT_SHA in the launch log) and the CPU preflight used snapshot `3ca6d63d`. Neither hash is mapped to a commit in the records. Check the first commit that contains `95b9477e` before you trust `a0bfbc29`.
- Command (the planned launch, `runs/rl_c3_plan.md:116-121`; run 3 used the same launcher, but the exact env line of run 3 is **not recorded** separately):
  ```
  cd halo-private
  set -a; . ./.env; set +a
  bash sensorbench/scripts/hf_jobs/push_code.sh
  bash sensorbench/scripts/hf_jobs/preflight_cpu.sh examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-rl-c3-pilot.yaml
  systemd-run --user --collect --unit sb-q35_rl_c3_pilot --setenv=PATH="$PATH" bash -c \
    'cd halo-private && set -a && . ./.env && set +a && \
     TAG=q35_rl_c3_pilot DATA_REPO=rahulsingh22/sensorbench-q35-rl-c3 CAP_USD=3 STEP_S_EST=110 \
     TRAINER_MIN=30 VLLM_MIN=33 TRAINER_FLAVOR=rtx-pro-6000 VLLM_FLAVOR=rtx-pro-6000 \
     bash sensorbench/scripts/hf_jobs/env_grpo_ng.sh examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-rl-c3-pilot.yaml'
  ```
- Counted run: run 3, trainer `6b170a84ee3e16bc21b07fce`, COMPLETED 9/9 steps, no stability stop (recorded: `runs/rl_c3_pilot_results.md`).
- Hardware and time: 2 x rtx-pro-6000, trainer 20.0 min (1,202 s).
- Cost: $1.86 total (trainer $0.92 + vLLM $0.94, timestamp estimates; the two failed runs cost $1.6 more and are not part of the chain).

### Step 6b. Merge the c3 pilot

- Script: `sensorbench/scripts/modal/merge_lora_modal.py` (recorded; same lab-repo caveat).
- Command (recorded in `runs/rl_c3_plan.md:125-127`; `MERGE_RC=0` in the attempt-2 log):
  ```
  uvx --offline --from modal==1.7.0 modal run sensorbench/scripts/modal/merge_lora_modal.py \
    --base-repo rahulsingh22/sensorbench-q35-rl-c1-merged-r10 \
    --adapter-repo rahulsingh22/sensorbench-q35-rl-c3-pilot \
    --out-repo rahulsingh22/sensorbench-q35-rl-c3-pilot-merged
  ```
- Output: `rahulsingh22/sensorbench-q35-rl-c3-pilot-merged` (private). MERGE_MANIFEST (fetched): mult 1.0, scale 2.0, 248 tensors changed, delta retained 0.499 (about half of the update survives bf16).
- Cost: $0.10 (estimate).

## Step 7. WiSE-FT 0.4 of the c3 pilot over base = FINAL MODEL

- Script: `halo-private/sensorbench/scripts/blend_weights.py` (blend math, commit `e9c64fd6`) and `halo-private/sensorbench/scripts/modal/blend_app.py` (Modal wrapper, recorded).
- Formula: W = base + s x (cand - base), per tensor, fp32 arithmetic, bf16 storage. Base `Qwen/Qwen3.5-4B`, candidate `rahulsingh22/sensorbench-q35-rl-c3-pilot-merged`, factors `[0.4, 0.6, 0.8]` (recorded: `blend_app.py` line 17).
- Command (recorded job, the app's own entrypoint):
  ```
  cd halo-private
  set -a; . ./.env; set +a
  uvx --offline --from modal==1.7.0 modal run sensorbench/scripts/modal/blend_app.py
  ```
- Output: `rahulsingh22/sensorbench-q35-blend-s040` (private). The s060 and s080 repos were made in the same run.
- Seed: none (deterministic).
- Hardware and time: Modal CPU, 6 cores, 24 GB, about 7.75 min (recorded).
- Cost: $0.07 (estimate).
- Note: the blend uses the base as its anchor, not `rl-c1-merged-r10`. No `MERGE_MANIFEST.json` exists for this repo (fetch failed with the HF token; the blend app writes its own report instead).

## Not recorded or unresolved

1. The exact SFT v3 launch command (argv) and the TRACES file were inferred (step 1).
2. The exact RL c1 env line (`TAG`, `STEP_S_EST`) was inferred; the cap is recorded (step 3).
3. The c2 launch command, c2 pool build command, and its seed check were not recorded (step 4a).
4. The c3 pilot's code commit is a best reconstruction (`a0bfbc29`); the snapshot hash `95b9477e…` is not mapped to a commit (step 6).
5. The merge scripts were copied from the lab `runs/` folder into `halo-private/sensorbench/scripts/modal/`. Their code is unchanged except the `merge_math.py` path.
6. The WiSE-FT 0.75 merge command (step 2) is inferred from the report, not copied from a logged command.
7. The full c3 60-step run was not launched; only the 9-step pilot is in the chain.
8. Costs are timestamp estimates, not invoice figures, except the ones the job records give as caps.
