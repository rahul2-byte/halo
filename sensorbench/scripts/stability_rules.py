#!/usr/bin/env python3
"""Stability rules for env-GRPO runs (user rule, 2026-12-06: stability problems are caught by code, not found later).

Three entry points:
- check_config(cfg): refusals for a GRPO config before any paid launch (env_grpo_ng.sh calls the `config` CLI).
- check_window(metrics, baseline): violations in the last 3 completed steps of a run (the launcher's watch calls the
  `watch` CLI every 3 completed steps and cancels both jobs on a violation).
- parse_metric_dicts(text): the `{'loss': ..., 'entropy': ...}` metric dicts of a trainer log, each with its step.
- repeated_batches(text, after, upto): steps whose `TRAINED_PROMPT_IDS` line repeats the previous step's (a batch
  trained twice; the trainer logs the first 3 prompt ids of each round it trains, async_rollouts.py).

Stdlib only (the laptop has no PyYAML and no torch). Every threshold is a named constant below.

CLI:
  stability_rules.py config <config.yaml>             exit 0 ok, 1 refused (reasons on stdout)
  stability_rules.py watch --log L --state S --out O  exit 0 ok / no new checkpoint, 3 STOP (O written), 2 error
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
import time
from pathlib import Path

# ---- thresholds (named constants; the replay tests pin their behaviour on the real c1 and c2 logs) ----
BASELINE_STEPS = 3               # the baseline averages the first 3 valid steps
BASELINE_MIN_IN_FIRST = 2        # fewer valid steps than this among steps 1-3 extends the baseline to later valid steps
CHECK_EVERY = 3                  # run check_window every 3 completed steps (also the save_steps ceiling)
WINDOW = 3                       # the last 3 completed steps
ENTROPY_ABS_FLOOR = 0.25         # entropy limit = max(ENTROPY_ABS_FLOOR, ENTROPY_BASELINE_MULT x baseline entropy)
ENTROPY_BASELINE_MULT = 1.5
TRUNCATION_MAX = 0.15            # episode/truncation_rate, window mean
IS_RATIO_CAP = 3.0               # the trainer's importance-ratio cap (sampling/is_ratio_max pinned here = collapse)
IS_AT_CAP_FRAC = 0.99            # "at the cap" = >= 0.99 x cap, on all 3 steps
LOGRATIO_FLOOR = -0.06           # sampling/logratio_mean, window mean: absolute floor, always checked
LOGRATIO_DROP_MAX = 0.02         # ... and below the run's own steps 1-3 baseline by more than this
OBJECTIVE_DROP_MAX = 0.12        # reward/objective: the run's own steps 1-3 baseline minus window mean
GEN_TOKENS_MULT = 1.6            # episode/generation_tokens, window mean vs the run's own baseline
GEN_TOKENS_ABS_CAP = 2500        # the same metric's absolute cap, used only before a baseline exists (1.6 x c1's 1560)
BLIND_LIMIT = 2                  # consecutive failed log reads before the run stops ("watch blind")
EMPTY_TURNS_MAX = 0.10           # episode/empty_turns, window mean
MAX_LR = 2e-5                    # LoRA learning-rate ceiling unless allow_high_lr: true
MAX_SAVE_STEPS = 3               # checkpoints every <= 3 steps, so a stop restarts from a recent one
LORA_R = 64
LORA_ALPHA = 128
REQUIRED_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
                    "out_proj", "gate_proj", "up_proj", "down_proj")   # all 12 linear modules incl. the GDN ones
LOWER_IS_CLAMP_KEYS = ("isr_geo_band_min", "isr_veto_min")   # Halo's lower importance-weight clamps
# Test reference only (the replay tests): means over steps 1-3 of runs/q35_rl_c1_trainer.log. Production never uses it:
# every relative rule reads the run's own baseline from its steps 1-3.
C1_BASELINE = {"entropy": 0.1471, "objective": 0.8854, "gen_tokens": 1560.3}

PROMPT_IDS_RE = re.compile(r"TRAINED_PROMPT_IDS step=(\d+) ids=(\S*)")
METRIC_RE = re.compile(r"PHASE step=(\d+)|(\{'loss': [^}]*\})")
CKPT_RE = re.compile(r"checkpoint-(\d+)/")
PUSH_RE = re.compile(r"(?i)(pushed|pushing) .*(hub|checkpoint)|commit_url")
ROOT = Path(__file__).resolve().parents[2]
# The PPO clip's denominator is the sampler's logps (loss_forward_weights.py): the shipped source must still say so.
PPO_SOURCE = ROOT / "halo/trainers/grpo/environmental/loss/loss_forward_weights.py"
PPO_DENOMINATOR_RE = re.compile(
    r"seam\[PPO_OLD_LOGPS_KEY\]\s*=\s*torch\.where\(\s*corrected\s*,\s*sampling_logps\s*,\s*logps\s*\)")


# ---------------------------------------------------------------- config (before any paid launch)
def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _is_true(v):
    return v is True or (isinstance(v, str) and v.strip().lower() == "true")


def _is_off(v):
    return v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "off", "false"))


def ppo_clip_binds(cfg: dict, source: Path = PPO_SOURCE) -> bool:
    """True when the PPO clip is a real trust region: the loss-forward weight is on, epsilon_high and delta are set, and
    the shipped loss_forward_weights.py takes the sampler's logps as the clip denominator (a textual check of that line)."""
    if not _is_true(cfg.get("loss_forward_importance_weights")):
        return False
    if _num(cfg.get("epsilon_high")) is None or _num(cfg.get("delta")) is None:
        return False
    try:
        return PPO_DENOMINATOR_RE.search(source.read_text(encoding="utf-8")) is not None
    except OSError:
        return False


def check_config(cfg: dict, source: Path = PPO_SOURCE) -> list[str]:
    """Reasons this GRPO config must not launch. An empty list means it may launch."""
    out = []
    beta = _num(cfg.get("beta"))
    if beta is None:
        out.append("beta is missing: no KL trust region can be checked")
    elif beta == 0 and not ppo_clip_binds(cfg, source):
        if _is_true(cfg.get("loss_forward_importance_weights")):
            out.append("no trust region: beta 0 with loss_forward_importance_weights true (the IS weight is unclamped) "
                       "and no PPO clip against the sampler logps (needs epsilon_high, delta and the "
                       "loss_forward_weights.py denominator fix)")
        if not any(cfg.get(k) not in (None, "") and not _is_off(cfg.get(k)) for k in LOWER_IS_CLAMP_KEYS):
            out.append(f"no trust region: beta 0 and no lower importance-weight clamp ({' or '.join(LOWER_IS_CLAMP_KEYS)})")
    lr = _num(cfg.get("learning_rate"))
    if lr is None:
        out.append("learning_rate is missing")
    elif lr > MAX_LR and not _is_true(cfg.get("allow_high_lr")):
        out.append(f"learning_rate {lr:g} > {MAX_LR:g} without allow_high_lr: true")
    save = _num(cfg.get("save_steps"))
    if save is None:
        out.append(f"save_steps is missing (must be <= {MAX_SAVE_STEPS})")
    elif save > MAX_SAVE_STEPS or save < 1:
        out.append(f"save_steps {save:g} must be between 1 and {MAX_SAVE_STEPS} (a stop restarts from the last checkpoint)")
    if not _is_true(cfg.get("use_peft")):
        out.append("use_peft must be true (LoRA only, rule 19)")
    if _num(cfg.get("lora_r")) != LORA_R:
        out.append(f"lora_r must be {LORA_R} (rule 19), got {cfg.get('lora_r')!r}")
    if _num(cfg.get("lora_alpha")) != LORA_ALPHA:
        out.append(f"lora_alpha must be {LORA_ALPHA} (rule 19), got {cfg.get('lora_alpha')!r}")
    mods = cfg.get("lora_target_modules") or []
    missing = [m for m in REQUIRED_MODULES if m not in mods]
    if missing:
        out.append(f"lora_target_modules lacks {' '.join(missing)} (all 12 linear modules, rule 19)")
    for k in ("zero_gradient_round_limit", "truncation_alarm_rate"):
        if k in cfg and _is_off(cfg[k]):
            out.append(f"auto-stop threshold {k} is switched off; leave Halo's default on so a dead run stops itself")
    return out


def parse_flat_yaml(path) -> dict:
    """Top-level scalars and `lora_target_modules` lists of a Halo YAML config (stdlib only; nested blocks skipped)."""
    cfg: dict = {}
    cur_list = None
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = re.sub(r"\s+#.*$", "", raw).rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        top = re.match(r"^([A-Za-z_]\w*):\s*(.*)$", line)
        if top:
            key, val = top.group(1), top.group(2).strip()
            cur_list = None
            if val == "" and key == "lora_target_modules":
                cur_list = key
                cfg[key] = []
            elif val.startswith("[") and val.endswith("]"):
                cfg[key] = [x.strip().strip("'\"") for x in val[1:-1].split(",") if x.strip()]
            elif val != "":
                cfg[key] = _scalar(val)
            continue
        item = re.match(r"^\s*-\s+(.+?)\s*$", line)
        if item and cur_list:
            cfg[cur_list].append(item.group(1).strip("'\""))
    return cfg


def _scalar(v: str):
    v = v.strip().strip("'\"")
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    if v.lower() in ("null", "none", "~"):
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


# ---------------------------------------------------------------- metrics from the trainer log
def parse_metric_dicts(text: str) -> list[tuple[int, dict]]:
    """Every metric dict in a trainer log, as (step, dict). A step's metrics line comes after the first PHASE line of the
    next step, so the step is the latest `PHASE step=N` before the dict, minus 1 (the offset holds on the c1 and c2
    logs, and on a resumed log, where PHASE carries the global step). A dict with no PHASE before it is numbered one
    after the previous dict, from 1."""
    out: list[tuple[int, dict]] = []
    phase = None
    for m in METRIC_RE.finditer(text):
        if m.group(1) is not None:
            phase = int(m.group(1))
            continue
        try:
            d = ast.literal_eval(m.group(2))
        except (ValueError, SyntaxError):
            continue
        if not isinstance(d, dict):
            continue
        step = phase - 1 if phase is not None else (out[-1][0] + 1 if out else 1)
        out.append((step, d))
    return out


def parse_prompt_ids(text: str) -> dict[int, list[str]]:
    """The ids the trainer logged per step, in log order; a step with several rounds holds all of them."""
    out: dict[int, list[str]] = {}
    for m in PROMPT_IDS_RE.finditer(text):
        out.setdefault(int(m.group(1)), []).extend(i for i in m.group(2).split(",") if i)
    return out


def repeated_batches(text: str, after: int, upto: int) -> list[str]:
    """One reason per step in (after, upto] whose logged prompt ids equal the previous step's. A log with no ids (an
    older trainer) or a step without a line (no generation that step) is skipped, so this never stops a run it cannot
    read."""
    ids = parse_prompt_ids(text)
    return [f"batch trained twice: steps {s - 1} and {s} carry the same prompt ids {ids[s]}"
            for s in range(max(after, 0) + 1, upto + 1)
            if ids.get(s) and s - 1 in ids and ids[s] == ids[s - 1]]


def _vals(ds, key):
    return [_num(d.get(key)) for d in ds]


def _mean(xs):
    return sum(xs) / len(xs)


def baseline_from_steps(ds: list[dict]) -> dict:
    """Entropy, objective and generation-token means over the first steps of a run (the caller passes steps 1-3).
    The log-ratio mean is added when the steps carry it."""
    out = {}
    for name, key in (("entropy", "entropy"), ("objective", "reward/objective"), ("gen_tokens", "episode/generation_tokens")):
        xs = [x for x in _vals(ds, key) if x is not None and math.isfinite(x)]
        if not xs:
            raise ValueError(f"baseline: no finite {key} in the first steps")
        out[name] = _mean(xs)
    lr = [x for x in _vals(ds, "sampling/logratio_mean") if x is not None and math.isfinite(x)]
    if lr:
        out["logratio"] = _mean(lr)
    return out


def is_valid_step(d: dict) -> bool:
    """A step that trained tokens: grad_norm and entropy are both non-zero (a fully degenerate batch logs zero for both).
    A missing key is not zero, so a metric dict without them stays valid."""
    return _num(d.get("grad_norm")) != 0 and _num(d.get("entropy")) != 0


def select_baseline_steps(by_step: dict[int, dict]) -> list[dict] | None:
    """The metric dicts the baseline averages, or None while the log holds too few valid steps. The valid steps among
    steps 1-3 when at least BASELINE_MIN_IN_FIRST of them exist; otherwise the first BASELINE_STEPS valid steps of the log."""
    if not all(s in by_step for s in (1, 2, 3)):
        return None
    first = [by_step[s] for s in (1, 2, 3) if is_valid_step(by_step[s])]
    if len(first) >= BASELINE_MIN_IN_FIRST:
        return first
    later = [by_step[s] for s in sorted(by_step) if is_valid_step(by_step[s])][:BASELINE_STEPS]
    return later if len(later) == BASELINE_STEPS else None


def check_window(metrics: list[dict], baseline: dict | None) -> list[str]:
    """Violations in the last WINDOW completed steps. Continuous signals use the window mean over the valid steps
    (is_valid_step); is_ratio_max needs every valid step at the cap; a missing key skips its rule (it never stops a run
    by itself). The non-finite and zero-progress rules read all steps."""
    if len(metrics) != WINDOW:
        raise ValueError(f"check_window needs the last {WINDOW} steps, got {len(metrics)}")
    base = baseline or {}   # no baseline yet: only the absolute limits apply
    out = []
    for key in ("loss", "grad_norm"):
        for d in metrics:
            v = _num(d.get(key))
            if v is not None and not math.isfinite(v):
                out.append(f"non-finite {key} ({d.get(key)})")
                break
    valid = [d for d in metrics if is_valid_step(d)]
    ent = _vals(valid, "entropy")
    if ent and None not in ent:
        limit = max(ENTROPY_ABS_FLOOR, ENTROPY_BASELINE_MULT * base["entropy"]) if "entropy" in base else ENTROPY_ABS_FLOOR
        if _mean(ent) > limit:
            out.append(f"entropy mean {_mean(ent):.3f} > {limit:.3f}")
    tr = _vals(valid, "episode/truncation_rate")
    if tr and None not in tr and _mean(tr) > TRUNCATION_MAX:
        out.append(f"truncation_rate mean {_mean(tr):.3f} > {TRUNCATION_MAX}")
    ratio = _vals(valid, "sampling/is_ratio_max")
    if ratio and None not in ratio and all(r >= IS_AT_CAP_FRAC * IS_RATIO_CAP for r in ratio):
        out.append(f"is_ratio_max at the {IS_RATIO_CAP:g} cap on all {WINDOW} steps")
    lr = _vals(valid, "sampling/logratio_mean")
    if lr and None not in lr:
        limit = max(LOGRATIO_FLOOR, base["logratio"] - LOGRATIO_DROP_MAX) if "logratio" in base else LOGRATIO_FLOOR
        if _mean(lr) < limit:
            out.append(f"logratio_mean mean {_mean(lr):.4f} < {limit:.4f}")
    ob = _vals(valid, "reward/objective")
    if ob and None not in ob and "objective" in base and base["objective"] - _mean(ob) >= OBJECTIVE_DROP_MAX:
        out.append(f"objective mean {_mean(ob):.3f} fell {base['objective'] - _mean(ob):.3f} below baseline {base['objective']:.3f}")
    gt = _vals(valid, "episode/generation_tokens")
    cap = GEN_TOKENS_MULT * base["gen_tokens"] if "gen_tokens" in base else GEN_TOKENS_ABS_CAP
    if gt and None not in gt and _mean(gt) > cap:
        out.append(f"generation_tokens mean {_mean(gt):.0f} > {cap:.0f}")
    et = _vals(valid, "episode/empty_turns")
    if et and None not in et and _mean(et) > EMPTY_TURNS_MAX:
        out.append(f"empty_turns mean {_mean(et):.3f} > {EMPTY_TURNS_MAX}")
    gn = _vals(metrics, "grad_norm")
    zg = _vals(metrics, "sampling/zero_gradient_round")
    if None not in gn and all(g == 0 for g in gn):
        out.append(f"zero progress: grad_norm 0 on all {WINDOW} steps")
    elif None not in zg and all(z >= 1 for z in zg):
        out.append(f"zero progress: no gradient in any of the last {WINDOW} steps")
    return out


# ---------------------------------------------------------------- watch (called by env_grpo_ng.sh)
def last_checkpoint(text: str):
    """(last saved checkpoint step, last checkpoint step with a hub-push line after it or None)."""
    saved, pushed = None, None
    for line in text.splitlines():
        if "checkpoint-" in line and "saved" in line:
            m = CKPT_RE.search(line)
            if m:
                saved = int(m.group(1))
        elif PUSH_RE.search(line) and saved is not None:
            pushed = saved
    return saved, pushed


def watch(log: Path, state_path: Path, out_path: Path) -> tuple[int, list[str]]:
    """Check every new checkpoint step (multiples of CHECK_EVERY) whose window is in the log. Returns (rc, lines)."""
    lines = []
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    by_step = dict(parse_metric_dicts(text))
    if not by_step:
        if state.get("seen"):   # this run has logged steps before: an empty or unparsed log now is a blind check
            return blind(state, state_path, out_path, f"no metric dicts in {log}")
        return 0, ["stability: no completed steps in the log yet"]
    state["seen"] = True
    state["blind_checks"] = 0
    if "baseline" not in state:
        first = select_baseline_steps(by_step)
        if first is not None:
            state["baseline"] = baseline_from_steps(first)
            lines.append(f"stability baseline from the first valid steps: {state['baseline']}")
    base = state.get("baseline")   # None until the run logs enough valid steps: no window is checked before that
    checked = int(state.get("checked_through", 0))
    last = max(by_step)
    rc = 0
    for c in range(CHECK_EVERY, last + 1, CHECK_EVERY):
        if c <= checked:
            continue
        if base is None:
            lines.append(f"stability step {c}: no baseline yet; window not started")
            break
        window = [c - 2, c - 1, c]
        if not all(s in by_step for s in window):
            lines.append(f"stability step {c}: window {window} not complete in this log; skipped")
            checked = c
            continue
        reasons = check_window([by_step[s] for s in window], base)
        reasons += repeated_batches(text, int(state.get("ids_checked_through", 0)), c)
        state["ids_checked_through"] = c
        checked = c
        if reasons:
            saved, pushed = last_checkpoint(text)
            rec = {"step": c, "reasons": reasons, "window_steps": window,
                   "last_checkpoint_saved_step": saved, "last_checkpoint_pushed_to_hub": pushed,
                   "hub_push_verified": pushed is not None, "trainer_log": str(log),
                   "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            out_path.write_text(json.dumps(rec, indent=2) + "\n")
            lines.append(f"STABILITY STOP at step {c}: " + "; ".join(reasons))
            rc = 3
            break
        lines.append(f"stability ok step {c}")
    state["checked_through"] = checked
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    return rc, lines


def blind(state: dict, state_path: Path, out_path: Path, why: str) -> tuple[int, list[str]]:
    """A check that could not read the run's log (a failed fetch or an unparsed log). BLIND_LIMIT in a row stop the run:
    a run nobody can read is not known to be stable. Returns (rc, lines) and records the state."""
    n = int(state.get("blind_checks", 0)) + 1
    state["blind_checks"] = n
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    if n < BLIND_LIMIT:
        return 0, [f"stability: watch blind ({n}/{BLIND_LIMIT}): {why}"]
    reason = f"watch blind: {n} failed log checks in a row ({why})"
    rec = {"step": int(state.get("checked_through", 0)), "reasons": [reason], "window_steps": [],
           "last_checkpoint_saved_step": None, "last_checkpoint_pushed_to_hub": None, "hub_push_verified": False,
           "trainer_log": why, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out_path.write_text(json.dumps(rec, indent=2) + "\n")
    return 3, [f"STABILITY STOP: {reason}"]


def _main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config")
    c.add_argument("path")
    w = sub.add_parser("watch")
    w.add_argument("--log", required=True)
    w.add_argument("--state", required=True)
    w.add_argument("--out", required=True)
    b = sub.add_parser("blind")   # the launcher calls this when a log fetch fails
    b.add_argument("--state", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--why", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "config":
            reasons = check_config(parse_flat_yaml(a.path))
            for r in reasons:
                print(f"STABILITY REFUSED: {r}")
            if not reasons:
                print("stability config ok")
            return 1 if reasons else 0
        if a.cmd == "blind":
            state_path = Path(a.state)
            state = json.loads(state_path.read_text()) if state_path.exists() else {}
            if not state.get("seen"):   # a run that has not logged a step yet is not blind, just not started
                print("stability: log not readable yet (no step logged)")
                return 0
            rc, lines = blind(state, state_path, Path(a.out), a.why)
            for ln in lines:
                print(ln)
            return rc
        rc, lines = watch(Path(a.log), Path(a.state), Path(a.out))
        for ln in lines:
            print(ln)
        return rc
    except (OSError, ValueError) as e:
        print(f"stability error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
