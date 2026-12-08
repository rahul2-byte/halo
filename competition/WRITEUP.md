# Teaching a 4B model to answer questions about sensor data

Team lead: @rahul2-byte
Track: ft-hf (post-training a Hugging Face model with Halo)
Model: [rahulsingh22/sensorbench-q35-blend-s040](https://huggingface.co/rahulsingh22/sensorbench-q35-blend-s040), built on Qwen/Qwen3.5-4B

## The short version

I post-trained Qwen3.5-4B to answer questions about sensor logs, such as energy meters, air quality stations and
power grid data. The model gets a CSV file and a question like "how many hours did the meter read above 40 kW in
March?". It writes Python, runs it in a sandbox, looks at the output and gives one final answer.

On my hard test set of 320 questions, averaged over 3 seeds:

| | Base Qwen3.5-4B | My model |
|---|---|---|
| Accuracy | 80.9% | **86.3%** |
| On question types it never trained on | 62.3% | **67.1%** |
| Tool calls per question | 8.6 | 6.4 |
| Tokens per question | 7,700 | 3,600 |

And next to much bigger models, on the same 200 hard questions (mean of 3 seeds for the 4B models, 1 run for the
others):

| Model | Accuracy |
|---|---|
| Inkling-2-Small | 99.5% |
| Qwen3.8-27B | 98.5% |
| Nemotron-3.5-Super | 97.5% |
| My model (4B) | 84.3% |
| Base Qwen3.5-4B | 78.7% |

It closes about a quarter of the gap between the base 4B and the 27B. The gain is real, but the big models are still
far ahead.

So it is right more often, and it gets there with about half the tool calls and half the tokens. The gain is
+5.3 points, 95% CI [+2.4, +8.3], paired over the same 320 items and 3 seeds.

It is not all good news. With thinking turned on, the model loses about 20 points on an instruction-following
test (IFEval), because it thinks for too long and runs out of tokens. More on that under "What did not work".

## Why this task

A lot of real work with sensors is small questions over messy tables: gaps in the data, wrong time zones, units
that change halfway through a file, meters that reset. Big models handle these well. Small models that you could
run next to the data mostly do not. They guess, or they write code that crashes and then give up.

A 4B model that can do this reliably is useful. It is cheap, it runs on one GPU, and the data never has to
leave the building.

## What I built

### 1. A task generator and a grader

The generator (`sensorbench/generator/`) makes question and answer pairs
from about 100 templates. Each template creates a CSV with a known problem, like a gap, a spike, a time zone shift
or a unit change, and a question whose answer the generator computes itself. Real data comes from four public
sources: BDG2 building meters, Beijing air quality, PLEIA, and Open Power System Data. The grader
(`sensorbench/grader.py`) checks the final answer by type: exact for whole numbers, a small tolerance for
decimals, parsed for timestamps, and as a set for lists. A wrong unit scores zero.

### 2. A hard test set, kept apart from training

eval-hard-v1 has 320 items in three groups:
- 112 questions on real data;
- 76 questions from 7 templates the model never saw in training;
- 132 hard questions from trained templates.

A leakage checker (`sensorbench/eval/leakage.py`) compares every test item against every training pool by item
id, generator seed, parameters, file hashes and question text. A training build that leaks stops with an error.

### 3. A sandboxed tool environment inside Halo

The model has one tool, `run_python`, which has pandas and numpy.
Each call gets 10 seconds, 1 GB of memory and no network. The environment plugs into Halo's environment GRPO
trainer.

### 4. The training

All of it is LoRA r=64, alpha=128 on all 12 linear modules, including the
Gated DeltaNet ones.
1. SFT on teacher answers. 4,266 rows: worked solutions from GLM-5.3-Flash (Nebius) and DeepSeek-V4-Pro
   (Baseten), plus 603 general rows so the model would not forget everything else. Only answers that were correct
   were kept.
2. Blend back toward base at 0.75, using WiSE-FT (Wortsman et al. 2022).
3. Reinforcement learning with GRPO in the sandbox. Three rounds: 60 steps, then 10, then 9. The reward is 1 for
   a correct final answer, plus small penalties for very long replies, for each tool call, and for ending without
   an answer.
4. Blend back toward base again, this time 40% trained, 60% base. Why is explained below.

### 5. Fixes to Halo

Along the way I fixed some bugs in the environment RL path:
- The prefetch step trained the same batch twice at the start of every run, so step 2 repeated step 1
  (`02990211`).
- The stability watch stopped healthy runs because it counted steps with zero gradient (`ec5ab17c`).
- A few launcher fixes: it no longer cancels jobs that have already ended (`1a4915d2`), and it no longer crashes
  under `set -u` (`a0bfbc29`).

## Results

### Sensor questions (eval-hard-v1, 320 items, 3 seeds each)

| | Base | Before the last blend | Submitted (40% blend) |
|---|---|---|---|
| Accuracy | 80.94 ± 1.43 | 88.02 ± 0.95 | 86.25 ± 0.54 |
| Precision (right / answered) | 90.67 | 91.95 | 90.99 |
| Answered at all | 89.3% | 95.7% | 94.8% |
| Real data | 91.4 | 100 | 97.0 |
| Never-trained question types | 62.3 | 57.9 | **67.1** |
| Trained types, hard | 82.8 | 95.2 | 88.1 |
| Replies cut off at the token limit | 5.5% | 0.7% | 2.5% |

Settings: thinking on, temperature 0.7, top_p 0.8, max 8,192 tokens per reply, up to 16 tool turns, H100, seeds
0, 1 and 2.

The model before the last blend scored higher on this test, so why not submit it? Two reasons. It was worse
than base on question types it had never seen (57.9 vs 62.3). That means it had learned my templates rather
than the skill, and the judges test on fresh items. It also lost a lot of general ability (next table).
Blending it back toward base fixed both, and cost 1.8 points on my own test.

### General skills (200 items per set, same items for every model)

| | Base | Before the last blend | Submitted |
|---|---|---|---|
| IFEval, thinking off | 83.5 | 70.5 | **84.0** |
| MMLU-Pro | 66.0 | 56.0 | 63.0 |
| BFCL v3 (tool calls) | 90.5 | 89.5 | 91.5 |
| GSM8K, thinking on | 89.5 | 83.0 | 83.0 |
| IFEval, thinking on | 70.5 | 50.5 | 49.0 |

The last two rows are the problem. Those drops come from replies that hit the 8,192-token limit before they
finish: 95 of 200 for my model against 46 for base on IFEval. When the replies do finish, they score the same
as base (93% vs 93%).

## What did not work

- More SFT on a stronger teacher made the model worse. Two rounds of SFT on Qwen3.8-27B traces (r3 and r3b)
  scored 82.2% and 81.6%, against 86.2% before. Imitating someone else's solutions wiped out a habit RL had taught
  it: noticing that its code is stuck and trying something else. One teacher habit even broke an unseen task
  type (`merge_asof` in the wrong direction). This matches "SFT Memorizes, RL Generalizes" (Chu et al., 2025).
  I stopped doing SFT after that.
- Raising the RL learning rate 10x collapsed training after 10 steps, in round c2. I kept the step-10
  checkpoint and added a PPO clip as a trust region.
- Long thinking on plain questions. Every trained model I made thinks about twice as long as base on
  ordinary chat questions. Blending fixes the instruction-following loss when thinking is off, but not this. My
  guess is that it comes from the long teacher traces in the first SFT round. I did not have time to fix it.
- Merging in bf16 loses part of a small update. About half of the last RL round's change was rounded away
  when it was merged. I measured it, but did not fix it.

## How to reproduce

Score a model with the same command the judges run, on base and on mine. It needs one H100 and takes about
25 minutes per seed. I tested it from a fresh clone: base seed 0 scored 80.62%, exactly the number above.

```bash
bash sensorbench/scripts/judge_eval.sh --model rahulsingh22/sensorbench-q35-blend-s040 --seed 0
bash sensorbench/scripts/judge_eval.sh --model Qwen/Qwen3.5-4B --seed 0
```

Training, step by step: `competition/RECIPE.md` and `sensorbench/scripts/reproduce_recipe.sh`. The configs are
in `examples/sft/sensorbench/` and `examples/grpo/environmental/sensorbench/`.

General-skill check: `sensorbench/genbench/` (subsets, seeds and commands are in its README).

## Data and models used

- Base model: Qwen/Qwen3.5-4B (Apache-2.0).
- Teacher models for the SFT data: GLM-5.3-Flash on Nebius Token Factory, DeepSeek-V4-Pro on Baseten.
- Question paraphrases for the RL pools: mistral-small on the Mistral API.
- Real sensor data: BDG2, Beijing Multi-Site Air Quality, PLEIA, Open Power System Data.
- General benchmarks used only for checking, never for training: IFEval, MMLU-Pro, GSM8K, BFCL v3.
- Method references: WiSE-FT (Wortsman et al., 2022); GRPO (Shao et al., 2024); "SFT Memorizes, RL Generalizes"
  (Chu et al., 2025).
- Training data, all four stages: [rahulsingh22/sensorbench-training-data](https://huggingface.co/datasets/rahulsingh22/sensorbench-training-data). Test items: [rahulsingh22/sensorbench](https://huggingface.co/datasets/rahulsingh22/sensorbench).

## Platforms used

| Platform | What it did | Spend |
|---|---|---|
| Hugging Face Jobs | All training: SFT on 4×H200, RL on pairs of RTX Pro 6000 (vLLM + trainer) | $91.56 |
| Modal | All evaluation: sharded vLLM on H100, the pass@4 filtering runs, general checks, weight blends on CPU | $83.99 |
| Nebius Token Factory | Teacher solutions (GLM-5.3-Flash), stronger-teacher traces (Qwen3.8-27B), big-model comparison | $64.27 |
| White Circle | Policy checks on generated data | $39.14 |
| Baseten | Teacher solutions (DeepSeek-V4-Pro), backup when Nebius was busy | $37.83 |
| Mistral | Paraphrased question variants for the later RL pools (mistral-small) | $2.39 |
| OpenRouter | One diagnosis run | $0.05 |

Total: about $319.

## Limits

- The test set comes from my own generator, so even the "never-trained" questions share its style. The judges'
  fresh items are the real test.
- Thinking-on instruction following and math drop because of long thinking (see above).
- 2.5% of sensor replies still hit the token limit.
- Big models are still far ahead on this task.
