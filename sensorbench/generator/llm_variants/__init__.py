"""LLM-proposed NEW question kinds for SensorBench variety expansion (llm_variants).

Pipeline (all outputs under halo-private/data/new_types/, all paid batches logged in runs/jobs.json + runs/spend.json):

  extract_heldout.py   bundle the 7 held-out templates' question-text skeletons (judge reference only, never printed)
  author_kinds.py      DeepSeek-V4-Pro proposes ~60 new kinds -> data/new_types/kinds_raw.json
  judge_leakage.py     keyword filter + LLM similarity judge vs the held-out skeletons -> kinds_judged.json (+ rejected log)
  instantiate.py       ~15 concrete questions per kept kind on train-split files only -> questions_raw.jsonl
  solve.py             GLM-5.3-Flash + DeepSeek-V4-Pro solve each question in the t16libs sandbox env; consensus keeps it
  finalize.py          items.jsonl + sft_traces.jsonl + stats.json (agreement per kind, kept traces with `reasoning`)
  report.py            runs/new_types_report.md

Strict leakage rule: only train-split data (v3 train seeds < 1e6, train_real items) is ever read; the 7 held-out
types are never instantiated, trained on, or printed. New item ids are ``nv-<tier>-<seed>`` with seed < 1e6 so
build_sft_mix.guard_leakage accepts them.
"""
