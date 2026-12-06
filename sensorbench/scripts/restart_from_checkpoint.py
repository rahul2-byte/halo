#!/usr/bin/env python3
"""Restart an env-GRPO run from its last good checkpoint by the MERGE path (never Halo resume).

One command: restart.sh <run-tag> <hub-adapter-repo>@<40-hex commit> <base-model>

1. Refuse unless the adapter at that exact commit is LoRA r64 / alpha 128 on the 12 REQUIRED_MODULES (stability_rules).
2. Modal CPU job (restart_modal.py): fp32 merge of the adapter into the base -> private model repo <base>-r<step>
   (bf16 storage; prints the relative change and the retained fraction of the delta). Then the pool rows trained in
   steps 1..<step> (matched from the hub completions by prompt text, since completions carry no id) are removed, and a
   private dataset repo <pool>-rem-r<step> holds the rest (same schema: train.parquet + files.tar).
3. Local: the run's yaml is rewritten in place (model, max_steps, resume keys removed, everything else unchanged), with
   max_steps = floor(rows_remaining / 8) rounded down to a multiple of 3. stability_rules.py config must pass, or the
   yaml is left untouched.

Pure functions below are stdlib only (tests need no torch, numpy or hub). The hub and Modal are used only in main().
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import restart_point as rp  # noqa: E402 (stdlib; the hub is read only in main)
from stability_rules import LORA_ALPHA, LORA_R, REQUIRED_MODULES  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]          # halo-private
BATCH = 8                    # prompts per RL step (the yaml's rollout_actor_budget / 8 prompts x 4 generations)
GEN_PER_PROMPT = 4           # num_generations
STEP_MULTIPLE = 3            # max_steps is a multiple of 3 (checkpoints every 3 steps)
TARGETS_QWEN35_4B = 248      # LoRA-targeted tensors: 24 GDN layers x 5 + 8 attention layers x 4 + 32 MLPs x 3
RESUME_KEYS = ("resume_from_checkpoint", "allow_optimizer_warm_restart")
RESTART_NOTE_PREFIX = "# RESTART:"
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class RestartRefused(RuntimeError):
    """A restart input is wrong. Raised before any paid step where possible."""


# ---------------------------------------------------------------- inputs
def parse_adapter_ref(ref: str) -> tuple[str, str]:
    repo, sep, rev = ref.partition("@")
    if not sep or not repo or not SHA_RE.match(rev):
        raise RestartRefused(f"adapter must be <hub model repo>@<40-hex commit>, got {ref!r}")
    return repo, rev


def check_adapter_config(cfg: dict) -> bool:
    """LoRA r64 / alpha 128 on exactly the 12 REQUIRED_MODULES, no rsLoRA/DoRA. Raises RestartRefused otherwise."""
    problems = []
    if cfg.get("r") != LORA_R:
        problems.append(f"r={cfg.get('r')!r} (need {LORA_R})")
    if cfg.get("lora_alpha") != LORA_ALPHA:
        problems.append(f"lora_alpha={cfg.get('lora_alpha')!r} (need {LORA_ALPHA})")
    if cfg.get("use_rslora") or cfg.get("use_dora"):
        problems.append("rsLoRA or DoRA is on (the merge rule is plain alpha/r)")
    if str(cfg.get("peft_type", "LORA")).upper() != "LORA":
        problems.append(f"peft_type={cfg.get('peft_type')!r}")
    targets = cfg.get("target_modules")
    if not isinstance(targets, list):
        problems.append(f"target_modules is {type(targets).__name__}, not a list of the 12 modules")
    elif set(targets) != set(REQUIRED_MODULES) or len(targets) != len(REQUIRED_MODULES):
        problems.append(f"target_modules {sorted(map(str, targets))} != the 12 required modules")
    if problems:
        raise RestartRefused("adapter refused: " + "; ".join(problems))
    return True


def step_for_commit(checkpoints: list[tuple[int, str]], sha: str) -> int:
    """Step of the Hub checkpoint commit `sha` (from restart_point.checkpoints_from_commits). Exactly one must match."""
    hits = [step for step, commit in checkpoints if commit == sha]
    if len(hits) != 1:
        raise RestartRefused(f"commit {sha[:10]} is a checkpoint commit {len(hits)} times, need exactly 1")
    return hits[0]


# ---------------------------------------------------------------- ids and steps
def build_prompt_index(pairs) -> dict[str, str]:
    """(id, prompt) pairs -> {prompt: id}. A repeated pool prompt would make the match ambiguous, so it is refused."""
    index: dict[str, str] = {}
    for pid, prompt in pairs:
        if prompt in index:
            raise RestartRefused(f"pool prompt repeats (ids {index[prompt]} and {pid}); completions cannot be matched")
        index[prompt] = pid
    return index


def trained_ids(prompts_by_step: dict[int, list[str]], prompt_index: dict[str, str], step: int,
                batch: int = BATCH, gens: int = GEN_PER_PROMPT) -> tuple[list[str], dict[int, list[str]]]:
    """Pool ids of the rows trained in steps 1..step, from the completion prompts of each step.

    Each step must hold batch x gens rows: `batch` distinct prompts, each seen `gens` times, each matching one pool id.
    Returns (sorted unique ids, {step: sorted ids}). An id can appear in several steps; it is counted once.
    """
    if step < 1:
        raise RestartRefused(f"step must be >= 1, got {step}")
    ids_by_step: dict[int, list[str]] = {}
    for k in range(1, step + 1):
        if k not in prompts_by_step:
            raise RestartRefused(f"completions for step {k} are missing")
        rows = prompts_by_step[k]
        counts = Counter(rows)
        if len(rows) != batch * gens or len(counts) != batch or any(c != gens for c in counts.values()):
            raise RestartRefused(f"step {k}: {len(rows)} rows, {len(counts)} prompts; need {batch * gens} rows "
                                 f"of {batch} prompts x {gens}")
        unknown = [p for p in counts if p not in prompt_index]
        if unknown:
            raise RestartRefused(f"step {k}: {len(unknown)} completion prompts match no pool row")
        ids_by_step[k] = sorted(prompt_index[p] for p in counts)
    trained = sorted({i for ids in ids_by_step.values() for i in ids})
    return trained, ids_by_step


def remaining_ids(pool_ids: list[str], excluded: set[str] | list[str]) -> tuple[list[str], int]:
    """Pool ids minus the excluded ones, pool order kept. Returns (kept ids, number of pool ids excluded)."""
    pool = list(pool_ids)
    if len(set(pool)) != len(pool):
        raise RestartRefused("pool has duplicate ids")
    excl = set(excluded)
    unknown = excl - set(pool)
    if unknown:
        raise RestartRefused(f"{len(unknown)} excluded ids are not in the pool, e.g. {sorted(unknown)[:3]}")
    kept = [i for i in pool if i not in excl]
    return kept, len(pool) - len(kept)


def max_steps_for(rows_remaining: int, batch: int = BATCH, multiple: int = STEP_MULTIPLE) -> int:
    """floor(rows / batch), rounded down to a multiple of `multiple`. Refused if fewer than one multiple fits."""
    steps = rows_remaining // batch
    steps -= steps % multiple
    if steps < multiple:
        raise RestartRefused(f"{rows_remaining} rows give {steps} steps; need at least {multiple}")
    return steps


# ---------------------------------------------------------------- yaml
def _key(line: str) -> str | None:
    if not line or line[0] in " \t#-" or ":" not in line:
        return None
    return line.split(":", 1)[0].strip()


def rewrite_yaml(text: str, *, model: str, max_steps: int, data_repo: str, note: str) -> str:
    """The run's yaml with the model and max_steps replaced, resume keys removed, a RESTART note above the model line.
    Every other line is kept as it is. Re-running on its own output gives the same output."""
    out: list[str] = []
    seen_model = seen_steps = False
    for line in text.splitlines():
        if line.startswith(RESTART_NOTE_PREFIX):
            continue
        key = _key(line)
        if key in RESUME_KEYS:
            continue
        if key == "model_name_or_path":
            out.append(f"{RESTART_NOTE_PREFIX} {note}; launch with DATA_REPO={data_repo}")
            out.append(f"model_name_or_path: {model}")
            seen_model = True
            continue
        if key == "max_steps":
            out.append(f"max_steps: {int(max_steps)}")
            seen_steps = True
            continue
        out.append(line)
    if not (seen_model and seen_steps):
        raise RestartRefused("yaml has no model_name_or_path or max_steps line")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- orchestration (network; not in tests)
def env_from_file(path: Path) -> dict[str, str]:
    """KEY=VALUE pairs of a .env file (values are passed on, never printed)."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip("'\"")
    return out


def run_modal(*, base, adapter, revision, step, pool, out_model, out_data, exclude, report_path, env_path, token) -> dict:
    cmd = ["uvx", "--offline", "--from", "modal==1.7.0", "modal", "run", str(HERE / "restart_modal.py"),
           "--base", base, "--adapter", adapter, "--revision", revision, "--step", str(step), "--pool", pool,
           "--out-model", out_model, "--out-data", out_data, "--exclude-json", json.dumps(exclude),
           "--report", str(report_path)]
    env = {**os.environ, **env_from_file(env_path), "HF_TOKEN": token}
    subprocess.run(cmd, check=True, env=env, cwd=str(ROOT), timeout=25 * 60)
    return json.loads(Path(report_path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 (optional on the laptop tests; run under the hf CLI python)

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="run tag, e.g. c2b (yaml default: ...-rl-<tag>.yaml)")
    ap.add_argument("--adapter", required=True, help="<hub model repo>@<40-hex checkpoint commit>")
    ap.add_argument("--base", required=True, help="hub model repo the adapter was trained on")
    ap.add_argument("--pool", default=None, help="pool dataset repo (default: the adapter repo name)")
    ap.add_argument("--yaml", default=None, help="run yaml, rewritten in place when the gate passes")
    ap.add_argument("--env", default=str(ROOT / ".env"))
    ap.add_argument("--already-trained", default=None, help="JSON list of pool ids trained by earlier restarts")
    ap.add_argument("--report", default=None, help="record JSON (default: <repo parent>/runs/restart_<tag>.json)")
    ap.add_argument("--skip-modal", default=None, help="an existing Modal report JSON: redo only the yaml step")
    a = ap.parse_args(argv)

    adapter_repo, rev = parse_adapter_ref(a.adapter)
    pool = a.pool or adapter_repo
    yaml_path = Path(a.yaml) if a.yaml else ROOT / f"examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-rl-{a.tag}.yaml"
    report = Path(a.report) if a.report else ROOT.parent / "runs" / f"restart_{a.tag}.json"
    token = rp._token_from_env_file(Path(a.env))  # never printed

    cfg = json.loads(Path(hf_hub_download(adapter_repo, "adapter_config.json", revision=rev, token=token)).read_text())
    check_adapter_config(cfg)
    step = step_for_commit(rp.checkpoints_from_commits(rp._hub_commits(adapter_repo, token)), rev)
    out_model, out_data = f"{a.base}-r{step}", f"{pool}-rem-r{step}"
    exclude = json.loads(Path(a.already_trained).read_text(encoding="utf-8")) if a.already_trained else []

    if a.skip_modal:
        m = json.loads(Path(a.skip_modal).read_text(encoding="utf-8"))
    else:
        t0 = time.time()
        m = run_modal(base=a.base, adapter=adapter_repo, revision=rev, step=step, pool=pool, out_model=out_model,
                      out_data=out_data, exclude=exclude, report_path=report.with_suffix(".modal.json"), env_path=Path(a.env), token=token)
        m["wall_seconds_local"] = round(time.time() - t0)

    # Recompute the counts here from the id lists the Modal job returned.
    pool_ids = m["pool_ids"]
    excluded_all = sorted(set(m["trained_ids"]) | set(exclude))
    keep, n_excl = remaining_ids(pool_ids, excluded_all)
    if len(keep) != m["rows_remaining"] or n_excl + len(keep) != len(pool_ids):
        raise RestartRefused("row counts do not add up to the pool")
    if m["tensors_changed"] != TARGETS_QWEN35_4B:
        raise RestartRefused(f"merge changed {m['tensors_changed']} tensors, expected {TARGETS_QWEN35_4B}")
    steps = max_steps_for(len(keep))
    note = (f"{a.tag} = {adapter_repo}@{rev[:10]} step {step} merged into {a.base} (fp32, bf16 store); "
            f"{len(keep)} rows left; max_steps {steps}")

    # Write the yaml to a side file, gate it, and move it into place only if the gate passes.
    new_text = rewrite_yaml(yaml_path.read_text(encoding="utf-8"), model=out_model, max_steps=steps,
                            data_repo=out_data, note=note)
    side = yaml_path.with_name(f".{yaml_path.name}.restart")
    side.write_text(new_text, encoding="utf-8")
    gate = subprocess.run([sys.executable, str(HERE / "stability_rules.py"), "config", str(side)],
                          capture_output=True, text=True)
    if gate.returncode != 0:
        side.unlink(missing_ok=True)
        raise RestartRefused("stability gate refused the restarted yaml:\n" + gate.stdout)
    os.replace(side, yaml_path)

    rec = {
        "tag": a.tag, "adapter": f"{adapter_repo}@{rev}", "adapter_step": step, "base": a.base,
        "base_commit": m.get("base_sha"), "pool": pool, "model_repo": out_model, "data_repo": out_data,
        "relative_change": m["relative_change"], "delta_retained": m["delta_retained"],
        "pool_rows": len(pool_ids), "excluded_this_adapter": len(m["trained_ids"]),
        "excluded_prior": len(exclude), "excluded_total": len(excluded_all), "rows_remaining": len(keep),
        "max_steps": steps, "yaml": str(yaml_path.relative_to(ROOT)), "gate": gate.stdout.strip() or "ok",
        "modal_seconds": m.get("seconds"), "trained_ids": m["trained_ids"], "excluded_ids": excluded_all,
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    report.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"RESTART_OK tag={a.tag} model={out_model} data={out_data} step={step} "
          f"excluded={len(excluded_all)} remaining={len(keep)} max_steps={steps} gate=ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
