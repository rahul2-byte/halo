"""Run one API model from runs/eval_hard_v1/api_models.json on the eval-hard-v1 subset through compare_models.py
(same agent loop, sandbox, grader and t16libs setup as our Modal eval). Prints the compare_models command it runs.

    python -m sensorbench.eval.run_hard_api --model qwen38_27b --smoke     # first 20 items -> smoke.json, then STOP
    python -m sensorbench.eval.run_hard_api --model qwen38_27b             # full subset; refused without a passing smoke
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from sensorbench.scripts import compare_models

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT.parent / "runs" / "eval_hard_v1" / "api_models.json"


def argv_for(cfg: dict, name: str, smoke: bool) -> list[str]:
    run, m = cfg["run"], cfg["models"][name]
    if sum(x["max_usd"] for x in cfg["models"].values()) > run["api_global_cap_usd"] + 1e-9:
        raise SystemExit("config: the per-model caps add up to more than api_global_cap_usd")
    a = ["--provider", m["provider"], "--model", m["model"], "--items", run["items"], "--data-root", run["data_root"],
         "--ids-file", run["ids_file"], "--out", str(Path(run["out_root"]) / name), "--seeds", run["seeds"],
         "--max-tokens", str(run["max_tokens"]), "--temperature", str(run["temperature"]), "--top-p", str(run["top_p"]),
         "--concurrency", str(m.get("concurrency", run["concurrency"])), "--max-usd", str(m["max_usd"]),
         "--global-cap-usd", str(run["api_global_cap_usd"]), "--ledger", run["ledger"],
         "--rpm-limit", str(m["rpm_limit"]), "--tpm-limit", str(m["tpm_limit"]), "--rate-frac", str(run["rate_frac"]),
         "--rate-window-s", str(m["rate_window_s"]),
         "--price-in", str(m["price"][0]), "--price-out", str(m["price"][1]), "--price-cached", str(m["price"][2]),
         "--thinking", m["thinking"]]
    if m.get("thinking_body") is not None:
        a += ["--thinking-body", json.dumps(m["thinking_body"])]
    if m.get("omit_sampling"):
        a.append("--omit-sampling")
    if m.get("keep_reasoning") is True:
        a.append("--keep-reasoning")
    if smoke:
        a += ["--smoke", str(run["smoke_items"])]
    return a


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--print-only", action="store_true")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text())
    args = argv_for(cfg, a.model, a.smoke)
    print("compare_models " + shlex.join(args), flush=True)
    if not a.print_only:
        compare_models.main(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
