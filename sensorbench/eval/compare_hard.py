"""Per-template / per-stratum report for any set of eval result files on an item set (eval-hard-v1 or eval100),
with paired bootstrap CIs and a failure-cause breakdown. Stdlib only.

    python -m sensorbench.eval.compare_hard --items data/eval_hard_v1/eval.jsonl \
        --run ours=runs/eval_hard_v1/raw/m2.jsonl --run dsv4=runs/eval_hard_v1/DSV4/trajectories.jsonl \
        --baseline ours --out runs/eval_hard_v1/report

A run file is per-episode JSONL (run_eval trajectories or compare_models trajectories/records); a directory means its
trajectories.jsonl. A run is scored only if it is complete (every item x every seed it ran, one template set);
otherwise it is reported as incomplete and left out of every score (use --allow-partial to override, flagged).
Pairing is per item: each item's mean objective over the run's seeds, so a 1-seed API run pairs with a 3-seed run.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from sensorbench.sandbox import count_kills, kill_verdict

N_BOOT = 10_000
MAX_TOKENS = 8192
MAX_TURNS = 16


def load_jsonl(path: Path) -> list[dict]:
    path = path / "trajectories.jsonl" if path.is_dir() else path
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def cause(ep: dict) -> str:
    """Why an episode is wrong. No-answer causes first (first match wins), then 'wrong value' for an answered miss."""
    if ep.get("objective", 0) >= 1:
        return "correct"
    if ep.get("failure"):
        return f"infra: {ep['failure']}"
    if "context_overflow" in (ep.get("error") or ""):
        return "context overflow"
    msgs = ep.get("messages") or []
    if ep.get("format_ok"):
        return "wrong value (answered)"
    asst = [m for m in msgs if m.get("role") == "assistant"]
    if any(m.get("finish_reason") == "length" or ((m.get("reasoning_tokens") or 0) >= MAX_TOKENS - 2
                                                  and not m.get("tool_calls")) for m in asst):
        return "no answer: token cut"
    if any(re.search(r"<tool_call>|<function=", m.get("content") or "") for m in asst):
        return "no answer: tool call as text"
    run = best = 0
    for m in (m for m in msgs if m.get("role") == "tool"):
        run = run + 1 if (m.get("content") or "").startswith("Error") else 0
        best = max(best, run)
    if best >= 4:
        return "no answer: error loop"
    if len(asst) >= MAX_TURNS:
        return "no answer: turn limit"
    return "no answer: other"


def cut_off(ep: dict) -> bool:
    """An episode with at least one assistant reply cut at max_tokens (finish_reason 'length')."""
    return any(m.get("role") == "assistant" and m.get("finish_reason") == "length" for m in ep.get("messages") or [])


def answer_metrics(eps: list[dict]) -> dict:
    """Answer-level metrics (percent). accuracy = recall = correct / all episodes; precision = correct / answered
    (answered = a parseable FINAL_ANSWER, format_ok); coverage = answered / all; cutoff = episodes with a reply cut at
    max_tokens / all. precision is None when nothing was answered."""
    n = len(eps)
    if not n:
        return {"n": 0}
    correct = sum(1 for e in eps if e.get("objective", 0) >= 1)
    answered = sum(1 for e in eps if e.get("format_ok"))
    cut = sum(1 for e in eps if cut_off(e))
    return {"n": n, "correct": correct, "answered": answered, "cut_off": cut,
            "accuracy": round(100 * correct / n, 2), "recall": round(100 * correct / n, 2),
            "precision": round(100 * correct / answered, 2) if answered else None,
            "coverage": round(100 * answered / n, 2), "cutoff_pct": round(100 * cut / n, 2)}


def episode_stats(eps: list[dict]) -> dict:
    n = len(eps)
    if not n:
        return {"n": 0}
    calls = [e.get("n_tool_calls", 0) for e in eps]
    errs = sum(e.get("n_errors", 0) for e in eps)
    answered = [e for e in eps if e.get("format_ok")]
    # sandbox time-limit kills (CPU contention check, 2026-12-07): from n_kills, else counted from the messages
    kills = kill_verdict(sum(e["n_kills"] if "n_kills" in e else count_kills(e.get("messages")) for e in eps), sum(calls))
    return {
        "n": n, "acc": round(100 * sum(e["objective"] for e in eps) / n, 1),
        "no_answer_pct": round(100 * (n - len(answered)) / n, 1),
        "acc_among_answered": round(100 * sum(e["objective"] for e in answered) / len(answered), 1) if answered else None,
        "tool_calls_mean": round(statistics.mean(calls), 2),
        "code_error_pct": round(100 * errs / max(1, sum(calls)), 1),
        "sandbox_kills": kills["sandbox_kills"], "sandbox_kill_pct": round(100 * kills["sandbox_kill_rate"], 2),
        "sandbox_contention": kills["sandbox_contention"],
        "completion_tokens_mean": round(statistics.mean(e.get("completion_tokens", 0) or 0 for e in eps)),
        "reasoning_tokens_mean": round(statistics.mean(e.get("reasoning_tokens", 0) or 0 for e in eps)),
        "causes": dict(Counter(cause(e) for e in eps if e["objective"] < 1).most_common()),
        "answers": answer_metrics(eps),
    }


GATE_MAX_RATE_PCT = 1.0  # capped-reply gate: a model whose capped-reply rate is above 1% is REJECTED


def capped_reply(m: dict) -> bool:
    """A capped reply: an assistant reply that hit max_tokens (finish_reason 'length') with empty content and no tool call."""
    return (m.get("role") == "assistant" and m.get("finish_reason") == "length"
            and not (m.get("content") or "").strip() and not m.get("tool_calls"))


def capped_gate(eps: list[dict]) -> dict:
    """Gate per model. Rate = capped replies / total episodes (the gate). Episode share = episodes with >=1 capped reply
    / episodes (secondary, reported only). REJECTED when rate > 1%; exactly 1% passes. Integer comparison, no float."""
    n = len(eps)
    per_ep = [sum(capped_reply(m) for m in (e.get("messages") or [])) for e in eps]
    capped, capped_eps = sum(per_ep), sum(1 for c in per_ep if c > 0)
    if not n:
        return {"episodes": 0, "capped_replies": 0, "capped_episodes": 0, "reply_rate_pct": None,
                "episode_share_pct": None, "threshold_pct": GATE_MAX_RATE_PCT, "verdict": "n/a"}
    rejected = capped * 100 > GATE_MAX_RATE_PCT * n
    return {"episodes": n, "capped_replies": capped, "capped_episodes": capped_eps,
            "reply_rate_pct": round(100 * capped / n, 2), "episode_share_pct": round(100 * capped_eps / n, 2),
            "threshold_pct": GATE_MAX_RATE_PCT, "verdict": "REJECTED" if rejected else "PASS"}


def gate_cell(g: dict) -> str:
    if g["verdict"] == "n/a":
        return "n/a"
    return (f"{g['verdict']}: {g['capped_replies']}/{g['episodes']} replies ({g['reply_rate_pct']}%), "
            f"episodes {g['capped_episodes']}/{g['episodes']} ({g['episode_share_pct']}%)")


def completeness(eps: list[dict], ids: list[str]) -> dict:
    seeds = sorted({e["seed"] for e in eps})
    keys = Counter((e["id"], e["seed"]) for e in eps)
    exp = {(i, s) for i in ids for s in seeds}
    got = set(keys)
    return {"episodes": len(eps), "seeds": seeds, "expected": len(exp), "missing": len(exp - got),
            "unexpected": len(got - exp), "duplicates": sum(1 for v in keys.values() if v > 1),
            "ok": bool(seeds) and got == exp and all(v == 1 for v in keys.values())}


def item_means(eps: list[dict]) -> dict[str, float]:
    by = defaultdict(list)
    for e in eps:
        by[e["id"]].append(float(e["objective"]))
    return {i: sum(v) / len(v) for i, v in by.items()}


def boot_ci(vals: list[float], rng: random.Random, n_boot: int = N_BOOT) -> tuple[float, float]:
    n = len(vals)
    if not n:
        return float("nan"), float("nan")
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


RATIO_METRICS = {"precision": ("correct", "answered"), "coverage": ("answered", "n"), "cutoff": ("cut_off", "n")}


def item_counts(eps: list[dict]) -> dict[str, dict[str, int]]:
    """id -> episode counts over its seeds: n, correct, answered, cut_off."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0, "answered": 0, "cut_off": 0})
    for e in eps:
        c = out[e["id"]]
        c["n"] += 1
        c["correct"] += e.get("objective", 0) >= 1
        c["answered"] += bool(e.get("format_ok"))
        c["cut_off"] += cut_off(e)
    return out


def _ratio(counts: list[dict], num: str, den: str) -> float | None:
    d = sum(c[den] for c in counts)
    return sum(c[num] for c in counts) / d if d else None


def ratio_diff(ca: dict, cb: dict, ids: list[str], num: str, den: str, rng: random.Random,
               n_boot: int = N_BOOT) -> dict:
    """A minus B of the pooled ratio sum(num)/sum(den) over `ids` (points), with an item-level paired bootstrap 95% CI.
    Draws where either side has a zero denominator are skipped (counted in `skipped`)."""
    a, b = _ratio([ca[i] for i in ids], num, den), _ratio([cb[i] for i in ids], num, den)
    out = {"a": None if a is None else round(100 * a, 2), "b": None if b is None else round(100 * b, 2),
           "diff_pts": None if a is None or b is None else round(100 * (a - b), 2), "ci95_pts": [None, None], "skipped": 0}
    n = len(ids)
    if not n or out["diff_pts"] is None:
        return out
    diffs = []
    for _ in range(n_boot):
        pick = [ids[rng.randrange(n)] for _ in range(n)]
        ra, rb = _ratio([ca[i] for i in pick], num, den), _ratio([cb[i] for i in pick], num, den)
        if ra is None or rb is None:
            out["skipped"] += 1
            continue
        diffs.append(ra - rb)
    diffs.sort()
    if diffs:
        out["ci95_pts"] = [round(100 * diffs[int(0.025 * len(diffs))], 2), round(100 * diffs[int(0.975 * len(diffs)) - 1], 2)]
    return out


def paired(a: list[dict], b: list[dict], items: dict[str, dict], rng: random.Random,
           ratio_rng: random.Random | None = None) -> dict:
    """A minus B on the items both ran; per-stratum diffs with item-level bootstrap CIs (points, 0-100). Accuracy (=
    recall) uses per-item means; precision, coverage and cut-off are pooled ratios (RATIO_METRICS) with their own
    paired bootstrap drawn from `ratio_rng`, so the accuracy CIs are unchanged by them."""
    ma, mb = item_means(a), item_means(b)
    common = sorted(set(ma) & set(mb))
    out = {"n_items": len(common)}
    groups = {"all": common}
    ca, cb = item_counts(a), item_counts(b)
    for i in common:
        groups.setdefault(f"stratum:{items[i]['stratum']}", []).append(i)
    for g, ids in groups.items():
        d = [ma[i] - mb[i] for i in ids]
        lo, hi = boot_ci(d, rng)
        out[g] = {"n": len(ids), "diff_pts": round(100 * sum(d) / len(d), 2) if d else None,
                  "ci95_pts": [round(100 * lo, 2), round(100 * hi, 2)],
                  "items_better": sum(x > 0 for x in d), "items_worse": sum(x < 0 for x in d)}
        if ratio_rng is not None:
            out[g]["ratios"] = {k: ratio_diff(ca, cb, ids, num, den, ratio_rng) for k, (num, den) in RATIO_METRICS.items()}
    ea = {(e["id"], e["seed"]): e["objective"] for e in a}
    eb = {(e["id"], e["seed"]): e["objective"] for e in b}
    ks = set(ea) & set(eb)
    wins = sum(1 for k in ks if ea[k] >= 1 and eb[k] < 1)
    losses = sum(1 for k in ks if ea[k] < 1 and eb[k] >= 1)
    out["same_seed_episodes"] = len(ks)
    out["mcnemar"] = {"a_only": wins, "b_only": losses, "p": round(mcnemar_exact(wins, losses), 4)} if ks else None
    return out


def report(items_path: Path, runs: dict[str, Path], baseline: str | None, allow_partial: bool = False,
           seed: int = 0) -> dict:
    items = {r["id"]: r for r in (json.loads(l) for l in items_path.read_text().splitlines() if l.strip())}
    ids = sorted(items)
    data, comp = {}, {}
    for name, p in runs.items():
        eps = [e for e in load_jsonl(p) if e["id"] in items]
        comp[name] = completeness(eps, ids)
        if comp[name]["ok"] or allow_partial:
            data[name] = eps
    out = {"items": str(items_path), "n_items": len(ids), "completeness": comp,
           "scored": sorted(data), "partial_allowed": allow_partial, "models": {}}
    strata = sorted({r["stratum"] for r in items.values()}) if all("stratum" in r for r in items.values()) else []
    for name, eps in data.items():
        m = {"overall": episode_stats(eps), "capped_gate": capped_gate(eps), "per_stratum": {}, "per_template": {}}
        for s in strata:
            m["per_stratum"][s] = episode_stats([e for e in eps if items[e["id"]].get("stratum") == s])
        by_t = defaultdict(list)
        for e in eps:
            by_t[items[e["id"]]["template"]].append(e)
        for t in sorted(by_t):
            st = episode_stats(by_t[t])
            m["per_template"][t] = {"stratum": items[by_t[t][0]["id"]].get("stratum"), "n": st["n"], "acc": st["acc"],
                                    "no_answer_pct": st["no_answer_pct"], "tool_calls_mean": st["tool_calls_mean"],
                                    "top_cause": next(iter(st["causes"]), None)}
        out["models"][name] = m
    rng = random.Random(seed)
    if baseline and baseline in data:
        ratio_rng = random.Random(f"{seed}-ratios")
        out["paired_vs_" + baseline] = {n: paired(data[n], data[baseline], items, rng, ratio_rng)
                                        for n in data if n != baseline}
    return out


def to_markdown(rep: dict) -> str:
    L = [f"# Eval report: {rep['items']} ({rep['n_items']} items)", "", "## Completeness", "",
         "| run | episodes | seeds | missing | unexpected | dup | ok |", "|---|---|---|---|---|---|---|"]
    for n, c in rep["completeness"].items():
        L.append(f"| {n} | {c['episodes']} | {c['seeds']} | {c['missing']} | {c['unexpected']} | {c['duplicates']} | {c['ok']} |")
    models = rep["models"]
    if not models:
        return "\n".join(L + ["", "No complete run: nothing scored."])
    strata = sorted({s for m in models.values() for s in m["per_stratum"]})
    L += ["", "## Headline", "", "| run | acc | " + " | ".join(strata) + " | no-answer | tool calls | code err % | sandbox kills | compl tok | reasoning tok | capped-reply gate (max 1%) |",
          "|---" * (9 + len(strata)) + "|"]
    for n, m in models.items():
        o = m["overall"]
        L.append(f"| {n} | {o['acc']} | " + " | ".join(f"{m['per_stratum'][s].get('acc')} (n={m['per_stratum'][s].get('n')})" for s in strata)
                 + f" | {o['no_answer_pct']}% | {o['tool_calls_mean']} | {o['code_error_pct']} | {o['sandbox_kills']} ({o['sandbox_kill_pct']}%, {o['sandbox_contention']}) | {o['completion_tokens_mean']} | {o['reasoning_tokens_mean']} | {gate_cell(m['capped_gate'])} |")
    L += ["", "## Answer metrics (accuracy = recall = correct/all; precision = correct/answered; coverage = answered/all;"
          " cut-off = episodes with a reply cut at max_tokens / all)", "",
          "| run | group | n | accuracy (=recall) | precision | coverage | cut-off |", "|---|---|---|---|---|---|---|"]
    for n, m in models.items():
        for g, st in [("all", m["overall"])] + [(s, m["per_stratum"][s]) for s in strata]:
            am = st.get("answers") or {}
            if am.get("n"):
                L.append(f"| {n} | {g} | {am['n']} | {am['accuracy']} | {am['precision']} | {am['coverage']} | {am['cutoff_pct']} |")
    L += ["", "## Failure causes (episodes)", ""]
    for n, m in models.items():
        L.append(f"- **{n}**: " + ", ".join(f"{k} {v}" for k, v in m["overall"]["causes"].items()))
    for k, v in rep.items():
        if k.startswith("paired_vs_"):
            L += ["", f"## Paired difference ({k[len('paired_vs_'):]} = reference), item-level bootstrap 95% CI", "",
                  "| run | group | n items | diff (pts) | 95% CI | items better / worse |", "|---|---|---|---|---|---|"]
            for n, pr in v.items():
                for g, d in pr.items():
                    if isinstance(d, dict) and "diff_pts" in d:
                        L.append(f"| {n} | {g} | {d['n']} | {d['diff_pts']} | {d['ci95_pts']} | {d['items_better']} / {d['items_worse']} |")
                        for k, r in (d.get("ratios") or {}).items():
                            L.append(f"| {n} | {g}: {k} ({r['a']} vs {r['b']}) | {d['n']} | {r['diff_pts']} | {r['ci95_pts']} | |")
                if pr.get("mcnemar"):
                    L.append(f"| {n} | McNemar (same-seed episodes {pr['same_seed_episodes']}) | | | p={pr['mcnemar']['p']} | {pr['mcnemar']['a_only']} / {pr['mcnemar']['b_only']} |")
    tpls = sorted({t for m in models.values() for t in m["per_template"]})
    L += ["", "## Per template (acc %, n episodes)", "", "| template | stratum | " + " | ".join(models) + " |",
          "|---|---|" + "---|" * len(models)]
    for t in tpls:
        st = next(m["per_template"][t]["stratum"] for m in models.values() if t in m["per_template"])
        cells = [f"{m['per_template'][t]['acc']} ({m['per_template'][t]['n']})" if t in m["per_template"] else "-" for m in models.values()]
        L.append(f"| {t} | {st} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, help="the item jsonl the runs were scored on (needs id, template, stratum)")
    ap.add_argument("--run", action="append", required=True, help="name=path (jsonl or dir with trajectories.jsonl)")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--out", default=None, help="writes <out>.json and <out>.md")
    a = ap.parse_args(argv)
    runs = dict(x.split("=", 1) for x in a.run)
    rep = report(Path(a.items), {k: Path(v) for k, v in runs.items()}, a.baseline, a.allow_partial)
    md = to_markdown(rep)
    if a.out:
        Path(a.out + ".json").write_text(json.dumps(rep, indent=1))
        Path(a.out + ".md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
