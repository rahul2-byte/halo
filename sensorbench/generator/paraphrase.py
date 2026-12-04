"""Template-level prompt paraphrasing with programmatic fidelity checks (no LLM at build time).

A prompt is split into a *skeleton* (literal text with every item-specific value replaced by a numbered marker
<<k>>) and the slot values. Variants (written offline by an LLM per skeleton, see expand_templates.py paraphrase)
are stored in paraphrases.json keyed by template id and skeleton. At build time an item whose skeleton has stored
variants gets one chosen by seed; otherwise it keeps its original prompt. Pure Python, deterministic.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

VARIANTS_PATH = Path(__file__).with_name("paraphrases.json")
STYLES = ("terse", "verbose", "stakeholder", "checklist")

_UNITS = ("kWh|MWh|Wh|kW|MW|W|C|F|K|V|A|kPa|Pa|hPa|bar|psi|rpm|m/s|mm/s|m3/h|L/min|%|NTU|pH|Hz|kvar|GB|h|min|s|"
          "degrees|count")
_PROT = r"ISO-8601|ddof=1|m3/h|m³/h"
_PATTERNS = [
    ("lit", _PROT),
    ("slot", r"\([^()]*?columns:[^()]*\)"),
    ("slot", r"`[^`]+`"),
    ("slot", r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})?"),
    ("slot", r"\d{4}-\d{2}-\d{2}"),
    ("slot", r"[A-Z][A-Za-z]+/[A-Za-z_]+(?:/[A-Za-z_]+)?"),
    ("slot", rf"(?<=\bin )(?:{_UNITS})(?![\w/])"),
    ("slot", rf"(?<=\bto )(?:{_UNITS})(?![\w/])"),
    ("slot", r"(?<![\w.])-?\d+(?:\.\d+)?"),
]
_RX = re.compile("|".join(f"(?P<g{i}>{p})" for i, (_, p) in enumerate(_PATTERNS)))
_MARK = re.compile(r"<<(\d+)>>")

# rule words: if the original has one, every variant must keep it verbatim
LEXICON = ["strictly", "at least", "at most", "ddof=1", "inclusive", "exclusive", "earliest", "latest", "tie",
           "left-closed", "left-labeled", "forward-fill", "trapezoidal", "sample standard deviation", "median", "mean",
           "maximum", "minimum", "largest", "smallest", "highest", "lowest", "sum", "total", "sorted", "sort",
           "duplicate", "missing", "sentinel", "blank", "drop", "consecutive", "ISO-8601", "UTC", "rounded", "round",
           "percentile", "per ", "last", "first", "ignore", "exclude", "converted", "convert", "fraction", "ratio",
           "correlation", "lag", "interpolat", "linear", "distinct", "unique", "above", "below", "within", "outside"]


def slotify(prompt: str) -> tuple[str, list[str]]:
    out, slots, pos = [], [], 0
    for m in _RX.finditer(prompt):
        kind = _PATTERNS[int(m.lastgroup[1:])][0]
        out.append(prompt[pos:m.start()])
        if kind == "lit":
            out.append(m.group(0))
        else:
            out.append(f"<<{len(slots)}>>")
            slots.append(m.group(0))
        pos = m.end()
    out.append(prompt[pos:])
    return "".join(out), slots


def fill(text: str, slots: list[str]) -> str:
    return _MARK.sub(lambda m: slots[int(m.group(1))], text)


def rule_words(skeleton: str) -> list[str]:
    low = skeleton.lower()
    return [w for w in LEXICON if w.lower() in low]


def check_variant(skeleton: str, slots: list[str], variant: str) -> str | None:
    """None if the variant keeps every value/rule of the original, else the reason it is rejected."""
    if not isinstance(variant, str) or len(variant) < 40:
        return "empty/short"
    if "FINAL_ANSWER" in variant:
        return "mentions FINAL_ANSWER"
    used = {int(i) for i in _MARK.findall(variant)}
    if used - set(range(len(slots))):
        return "unknown marker"
    missing = set(range(len(slots))) - used
    if missing:
        return f"dropped markers {sorted(missing)[:4]}"
    bare = _MARK.sub(" ", variant)
    bare = re.sub(_PROT, " ", bare)
    if re.search(r"\d", bare) or "`" in bare:
        return "stray number/backtick outside markers"
    low = variant.lower()
    for w in rule_words(skeleton):
        if w.lower() not in low:
            return f"rule word lost: {w!r}"
    if len(variant) < 0.45 * len(skeleton):
        return "too short (information loss)"
    return None


_CACHE: dict | None = None


def load_variants(path: Path = VARIANTS_PATH) -> dict:
    global _CACHE
    if _CACHE is None:
        _CACHE = json.loads(path.read_text()) if path.exists() else {}
    return _CACHE


def apply_variant(prompt: str, template_id: str, seed: int, variants: dict | None = None) -> str:
    """Variant 0 is the original; seed picks among original + stored variants. Unknown skeleton -> original."""
    variants = load_variants() if variants is None else variants
    skel, slots = slotify(prompt)
    opts = variants.get(template_id, {}).get(skel)
    if not opts:
        return prompt
    i = seed % (len(opts) + 1)
    return prompt if i == 0 else fill(opts[i - 1], slots)
