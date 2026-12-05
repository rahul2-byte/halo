"""Spend guard: refuse a paid batch or job once a service would pass 80% of its credit.

Credits come from ``dashboard/services.json`` (``credit_usd``), with fixed overrides where that file is not in dollars
(Nebius: treated as $150). OpenRouter uses its live ``/api/v1/credits`` (free, read-only) when reachable.
Spend = ``runs/spend.json`` entries + the running ledger ``runs/spend_ledger.jsonl`` (appended by ``record``).
For HF Jobs the spend is the largest of that sum, the summed ``cost_usd`` in ``runs/jobs.json`` and ``spent_floor_usd``.
A service with no known credit fails closed (``check`` raises).

    python -m sensorbench.spend_guard status
    python -m sensorbench.spend_guard check <service> <usd>     # exit 1 if over the limit
    python -m sensorbench.spend_guard record <service> <usd> <what>

Paths can be moved with SPEND_GUARD_SERVICES / SPEND_GUARD_SPEND / SPEND_GUARD_LEDGER / SPEND_GUARD_JOBS;
SPEND_GUARD_OFFLINE=1 skips the live OpenRouter lookup. Stdlib only. Never prints key values.
"""
from __future__ import annotations

import datetime
import fcntl
import json
import os
import sys
import urllib.request
from pathlib import Path

LIMIT_FRACTION = 0.8
WHITE = Path(__file__).resolve().parents[2]  # .../white (halo-private's parent)
ALIASES = {
    "hf": "HF Jobs", "hf jobs": "HF Jobs", "huggingface": "HF Jobs", "hf_jobs": "HF Jobs",
    "nebius": "Nebius Token Factory", "nebius token factory": "Nebius Token Factory",
    "mistral": "Mistral", "openrouter": "OpenRouter", "modal": "Modal", "baseten": "Baseten",
    "whitecircle": "White Circle", "white circle": "White Circle", "white_circle": "White Circle",
    "tavily": "Tavily",
}
CREDIT_OVERRIDES = {"Nebius Token Factory": 150.0}  # services.json lists Nebius in credits, not USD
CREDIT_DEFAULTS = {"HF Jobs": 150.0, "Mistral": 100.0, "Modal": 200.0, "Baseten": 100.0, "OpenRouter": 5.0}


class SpendLimitError(RuntimeError):
    pass


def _path(env: str, default: Path) -> Path:
    return Path(os.environ.get(env) or default)


def services_path() -> Path:
    return _path("SPEND_GUARD_SERVICES", WHITE / "dashboard" / "services.json")


def spend_path() -> Path:
    return _path("SPEND_GUARD_SPEND", WHITE / "runs" / "spend.json")


def ledger_path() -> Path:
    return _path("SPEND_GUARD_LEDGER", WHITE / "runs" / "spend_ledger.jsonl")


def jobs_path() -> Path:
    return _path("SPEND_GUARD_JOBS", WHITE / "runs" / "jobs.json")


def canonical(service: str) -> str:
    return ALIASES.get(service.strip().lower(), service.strip())


def _load_json(p: Path, default):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def _services() -> dict[str, dict]:
    return {s["name"]: s for s in _load_json(services_path(), {}).get("services", []) if "name" in s}


def _num(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _env_key(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    for f in (WHITE / "halo-private" / ".env", WHITE / ".env"):
        try:
            for line in f.read_text().splitlines():
                k, sep, v = line.strip().partition("=")
                if sep and k.strip() == name and v.strip().strip("'\""):
                    return v.strip().strip("'\"")
        except OSError:
            pass
    return None


def openrouter_live() -> tuple[float, float] | None:
    """(total_credits, total_usage) from OpenRouter's free credits endpoint, or None."""
    if os.environ.get("SPEND_GUARD_OFFLINE") == "1":
        return None
    key = _env_key("OPENROUTER_API_KEY")
    if not key:
        return None
    req = urllib.request.Request("https://openrouter.ai/api/v1/credits", headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            d = json.loads(r.read()).get("data", {})
        return float(d["total_credits"]), float(d["total_usage"])
    except Exception:
        return None


def credit_usd(service: str, live: tuple[float, float] | None = None) -> float | None:
    name = canonical(service)
    if name == "OpenRouter" and live:
        return live[0]
    if name in CREDIT_OVERRIDES:
        return CREDIT_OVERRIDES[name]
    s = _services().get(name, {})
    if s.get("is_money") is False:
        return None
    return _num(s.get("credit_usd")) or CREDIT_DEFAULTS.get(name)


def ledger_entries() -> list[dict]:
    p = ledger_path()
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def spent_usd(service: str, live: tuple[float, float] | None = None) -> float:
    name = canonical(service)
    entries = list(_load_json(spend_path(), [])) + ledger_entries()
    total = sum(_num(e.get("usd")) or 0.0 for e in entries if canonical(str(e.get("service", ""))) == name)
    if name == "OpenRouter" and live:
        total = max(total, live[1])
    if name == "HF Jobs":
        jobs = sum(_num(j.get("cost_usd")) or 0.0 for j in _load_json(jobs_path(), []) if isinstance(j, dict))
        floor = _num(_services().get(name, {}).get("spent_floor_usd")) or 0.0
        total = max(total, jobs, floor)
    return total


def _live_for(name: str):
    return openrouter_live() if name == "OpenRouter" else None


def check(service: str, planned_usd: float) -> float:
    """Raise SpendLimitError if spent + planned would pass 80% of the credit. Returns USD left before the limit."""
    name = canonical(service)
    live = _live_for(name)
    credit = credit_usd(name, live)
    if credit is None:
        raise SpendLimitError(f"{name}: no USD credit known, refusing (add credit_usd to services.json)")
    spent, limit = spent_usd(name, live), LIMIT_FRACTION * credit
    if planned_usd < 0:
        raise ValueError("planned_usd must be >= 0")
    if spent + planned_usd > limit:
        raise SpendLimitError(f"{name}: spent ${spent:.2f} + planned ${planned_usd:.2f} > 80% limit ${limit:.2f} "
                              f"(credit ${credit:.2f})")
    return limit - spent - planned_usd


def record(service: str, usd: float, what: str) -> dict:
    """Append one spend row to the ledger under an exclusive file lock."""
    entry = {"service": canonical(service), "usd": float(usd), "what": what,
             "date": datetime.date.today().isoformat()}
    p = ledger_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(json.dumps(entry) + "\n")
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    return entry


def status_rows() -> list[dict]:
    names = list(_services()) or sorted(set(CREDIT_DEFAULTS) | set(CREDIT_OVERRIDES))
    rows = []
    for name in names:
        live = _live_for(name)
        credit = credit_usd(name, live)
        spent = spent_usd(name, live)
        limit = LIMIT_FRACTION * credit if credit is not None else None
        rows.append({"service": name, "spent": spent, "credit": credit, "limit": limit,
                     "left": (limit - spent) if limit is not None else None})
    return rows


def _fmt(x) -> str:
    return "-" if x is None else f"{x:.2f}"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    cmd = argv[0]
    if cmd == "status":
        print(f"{'service':<22}{'spent':>10}{'credit':>10}{'80% limit':>11}{'left':>10}")
        for r in status_rows():
            print(f"{r['service']:<22}{_fmt(r['spent']):>10}{_fmt(r['credit']):>10}{_fmt(r['limit']):>11}{_fmt(r['left']):>10}")
        return 0
    if cmd == "check" and len(argv) == 3:
        try:
            left = check(argv[1], float(argv[2]))
        except SpendLimitError as e:
            print(f"SPEND GUARD: REFUSED: {e}", file=sys.stderr)
            return 1
        print(f"SPEND GUARD: ok, {canonical(argv[1])} ${left:.2f} left before the 80% limit after this")
        return 0
    if cmd == "record" and len(argv) == 4:
        print(json.dumps(record(argv[1], float(argv[2]), argv[3])))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
