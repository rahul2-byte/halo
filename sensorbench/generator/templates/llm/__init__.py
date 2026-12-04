"""LLM-proposed, code-verified templates (accepted by sensorbench/scripts/expand_templates.py).

Every module here defines ID, FAMILY, TIER, ATYPE, NONZERO, build(ctx), reference(tb, p) (pandas oracle) and
alt(files, p) (stdlib-only second oracle). They are NOT part of ALL_TEMPLATES / ORACLE / ALT (the v1 registries stay
frozen); sensorbench.generator.v2 holds the v2 registries.
"""
from __future__ import annotations

import importlib
import pkgutil

from ...schemas import Template

NEW_TEMPLATES: dict = {}
NEW_ORACLE: dict = {}
NEW_ALT: dict = {}
NEW_META: dict = {}

for _m in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
    if _m.name.startswith("_"):
        continue
    _mod = importlib.import_module(f"{__name__}.{_m.name}")
    NEW_TEMPLATES[_mod.ID] = Template(_mod.ID, _mod.FAMILY, _mod.TIER, _mod.ATYPE, _mod.build,
                                      nonzero=getattr(_mod, "NONZERO", False))
    NEW_ORACLE[_mod.ID] = _mod.reference
    NEW_ALT[_mod.ID] = _mod.alt
    NEW_META[_mod.ID] = (_mod.FAMILY, _mod.TIER)
