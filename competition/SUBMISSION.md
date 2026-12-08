# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-4B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius, baseten, white-circle
- Team lead: @rahul2-byte
- Branch of the public fork that holds the final code: work

## What changed and why

I taught Qwen3.5-4B to answer questions about sensor logs, like meter readings or air quality data, by writing
pandas code and running it in a sandbox. Everything lives in `sensorbench/`: a generator of about 100 question
types with an exact grader, a `run_python` sandbox environment for Halo's environment GRPO trainer, and a hard
320-item test set with a leakage check against every training pool. The model was trained with LoRA SFT on
teacher solutions, then three rounds of GRPO in the sandbox, then blended back toward the base (WiSE-FT, 40%
trained) so it keeps its general skills and does better on question types it never saw. I also fixed two bugs
in Halo's environment RL path: the prefetch trained the first batch twice, and the stability watch stopped
healthy runs.

## Result

Task success on eval-hard-v1, 320 items, mean of seeds 0, 1 and 2: base 80.94%, mine 86.25%. Paired difference
+5.31 points, 95% CI [2.40, 8.33]. Thinking on, temperature 0.7, top_p 0.8, max_tokens 8192, up to 16 tool turns,
vLLM on one H100.

- Never-trained question types (76): 62.28 before, 67.11 after
- Real-data questions (112): 91.37 before, 97.03 after
- Hard questions of trained types (132): 82.83 before, 88.13 after
- Replies cut off at max_tokens: 5.52% before, 2.50% after
- Tool calls per question: 8.55 before, 6.42 after
- IFEval, thinking off: 83.5 before, 84.0 after
- IFEval, thinking on: 70.5 before, 49.0 after (slowdown, see Limits)
- GSM8K, thinking on: 89.5 before, 83.0 after (slowdown, see Limits)
- MMLU-Pro, thinking on: 66.0 before, 63.0 after
- BFCL v3, thinking on: 90.5 before, 91.5 after

## How to reproduce

```bash
bash sensorbench/scripts/judge_eval.sh --model rahulsingh22/sensorbench-q35-blend-s040 --seed 0
```

One H100. It starts vLLM, downloads the public test items, checks their hash, runs all 320 questions in a bwrap
sandbox and prints accuracy, precision, coverage and the cut-off rate. Pass `--model Qwen/Qwen3.5-4B` for the
base. About 25 minutes per seed, vLLM start-up included. Training: `competition/RECIPE.md` and
`bash sensorbench/scripts/reproduce_recipe.sh --yes`.

## What it builds on

- Qwen/Qwen3.5-4B, the base model.
- WiSE-FT weight blending (Wortsman et al., 2022).
- Real sensor data for test items only: BDG2, Beijing Multi-Site Air Quality, PLEIA, Open Power System Data.
- IFEval, MMLU-Pro, GSM8K and BFCL v3, used only to check general skills.

## Limits

- With thinking on, the model thinks too long on ordinary questions and hits the 8,192-token limit about twice as
  often as base. That costs 21.5 points on IFEval and 6.5 on GSM8K. Replies that finish score the same as base.
- 2.5% of sensor replies still hit the token limit.
- The test items come from my own generator, so even the never-trained types share its style.
- Much bigger models (Qwen3.8-27B, Nemotron-3.5-Super, Inkling-2-Small) score 97.5–99.5% on this task.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rahul2-byte, 2026-12-03
