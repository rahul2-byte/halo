"""Create SensorBench's White Circle policies with explicit event selectors (tool calls included).

Halo's create-whitecircle-policies helper creates policies with default selectors (assistant message content only),
so tool-call events get no verdict. This wrapper reuses Halo's ``sync`` and fills in the selectors and role list from
each spec of policies.json (``event_selector_list``, ``role_list``).

    set -a; . ./.env; set +a
    python -m sensorbench.whitecircle_setup --environment-id <id> [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

POLICIES_PATH = Path(__file__).resolve().parents[1] / "examples/grpo/environmental/sensorbench/policies.json"


def selectors_for(spec: dict):
    from whitecircle import EventSelector

    return [EventSelector(**s) for s in spec["event_selector_list"]]


class _SelectorPolicies:
    """Wraps ``client.policies`` so ``create`` carries each spec's selectors (matched by name) and role_list=[]."""

    def __init__(self, policies, specs: list[dict]):
        self._policies, self._by_name = policies, {s["name"]: s for s in specs}

    def create(self, *, name, rules, **kwargs):
        spec = self._by_name[name]
        kwargs.pop("content_type", None)
        kwargs.pop("applies_to", None)
        return self._policies.create(
            name=name, rules=rules, event_selector_list=selectors_for(spec), role_list=spec.get("role_list", []), **kwargs
        )

    def __getattr__(self, item):
        return getattr(self._policies, item)


class _Client:
    def __init__(self, client, specs):
        self._client, self.policies = client, _SelectorPolicies(client.policies, specs)

    def __getattr__(self, item):
        return getattr(self._client, item)


def _load_helper():
    """Import Halo's helper; where ``halo`` (torch) is not importable, stub the three names it takes from Halo."""
    import importlib
    import sys
    import types

    try:
        return importlib.import_module("scripts.before_training.create_whitecircle_policies")
    except ImportError:
        import enum

        import whitecircle

        def mod(name, **attrs):
            m = types.ModuleType(name)
            m.__dict__.update(attrs)
            sys.modules[name] = m
            return m

        class Region(enum.StrEnum):
            US = "us"
            EU = "eu"

        for stale in [k for k in sys.modules if k == "halo" or k.startswith("halo.")]:
            del sys.modules[stale]
        mod("halo")
        mod("halo.env", env_str=os.environ.get)
        mod("halo.rewards")
        mod("halo.rewards.scorers")
        mod(
            "halo.rewards.scorers.whitecircle",
            API_KEY_VARIABLE="WHITECIRCLE_API_KEY",
            require_whitecircle=lambda: whitecircle,
        )
        mod("halo.rewards.terms", WhiteCircleRegion=Region)
        return importlib.import_module("scripts.before_training.create_whitecircle_policies")


def main() -> None:
    helper = _load_helper()
    policy_specs, sync = helper.policy_specs, helper.sync
    import whitecircle as wc

    parser = argparse.ArgumentParser()
    parser.add_argument("--environment-id", required=True)
    parser.add_argument("--policies", default=str(POLICIES_PATH))
    parser.add_argument("--region", default="us")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    sets = json.loads(Path(args.policies).read_text())
    specs = [s for entry in sets.values() for s in policy_specs(entry)]
    with wc.WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"], region=args.region) as client:
        outcome = sync(_Client(client, specs), args.environment_id, sets, dry_run=args.dry_run)
    print(outcome)


if __name__ == "__main__":
    main()
