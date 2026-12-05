"""Extract the 7 held-out templates' question-text skeletons from the generator sources (AST, no item generation).

The skeletons (prompt f-string source segments with their {placeholders}) plus a keyword list are written to
``heldout_reference.json`` next to this file. They are used ONLY by the leakage judge (judge_leakage.py) to reject
new question kinds that duplicate a held-out task; they never enter training data. Never print them.

    uv run --offline --no-project --python 3.12 python -m sensorbench.generator.llm_variants.extract_heldout
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # .../halo-private
TPL = ROOT / "sensorbench" / "generator" / "templates"

# template id -> module file (relative to templates/)
MODULES = {
    "anomaly.episode_count": "anomaly.py",
    "joins.region_median": "joins.py",
    "timezones.mixed_offset_nearest_join": "timezones.py",
    "missing.interpolation_completeness_gain_asset": "llm/missing_interpolation_completeness_gain_asset.py",
    "quality.longest_sentinel_aware_gap": "llm/quality_longest_sentinel_aware_gap.py",
    "bins.dominant_decile_label": "llm/bins_dominant_decile_label.py",
    "ratio.time_weighted_mean_ratio": "llm/ratio_time_weighted_mean_ratio.py",
}

# Keyword filter for the leakage pre-check. A candidate kind whose definition or question template matches any of
# these (case-insensitive) is rejected without an LLM call. Derived from the held-out task semantics.
KEYWORDS = [
    "decile", "dominant bin", "quantile bin", "quantile label",
    "time-weighted", "time weighted", "duration-weighted", "weighted mean ratio", "weighted average ratio",
    "interpolation completeness", "completeness gain", "gain in completeness", "filled fraction gain",
    "sentinel-aware gap", "sentinel aware", "gap ignoring sentinel",
    "episode count", "count episodes", "number of episodes", "anomaly episode",
    "region median", "median by region", "per-region median",
    "nearest join", "asof join on time", "mixed offset", "mixed utc offset", "offset-aware nearest",
]


def prompt_skeleton(path: Path, template_id: str) -> str:
    """Source segments of every assignment to ``prompt`` inside the function that calls ctx.task(template_id, ...)."""
    src = path.read_text()
    tree = ast.parse(src)
    segs: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls_task = any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "task"
            and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == template_id
            for n in ast.walk(node)
        )
        if not calls_task:
            continue
        for n in ast.walk(node):
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "prompt" for t in n.targets):
                seg = ast.get_source_segment(src, n)
                if seg:
                    segs.append(seg)
    if not segs:  # fallback: every prompt assignment in the module
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "prompt" for t in n.targets):
                seg = ast.get_source_segment(src, n)
                if seg:
                    segs.append(seg)
    return "\n".join(segs)


def main() -> dict:
    out = {"heldout_templates": {}, "keywords": KEYWORDS}
    for tid, rel in sorted(MODULES.items()):
        skel = prompt_skeleton(TPL / rel, tid)
        if not skel:
            raise SystemExit(f"no prompt skeleton found for {tid} in {rel}")
        out["heldout_templates"][tid] = skel
    dest = Path(__file__).parent / "heldout_reference.json"
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps({"wrote": str(dest), "templates": sorted(out["heldout_templates"]), "n_keywords": len(KEYWORDS)}))
    return out


if __name__ == "__main__":
    main()
