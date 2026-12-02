"""Wrapper: register the ``sensorbench`` environment, then run Halo's environmental GRPO script in-process.

Usage (from the halo-private root, with sensorbench importable, e.g. PYTHONPATH=.):
    torchrun --nproc_per_node=N sensorbench/scripts/train_env_grpo.py <config.yaml> [halo args...]
"""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sensorbench.env  # noqa: E402,F401  (registers "sensorbench")

if not sensorbench.env.HALO_AVAILABLE:
    raise SystemExit("Halo is not importable here; run inside the Halo image / environment.")

if __name__ == "__main__":
    target = ROOT / "scripts" / "training" / "grpo" / "environmental.py"
    sys.argv = [str(target), *sys.argv[1:]]
    runpy.run_path(str(target), run_name="__main__")
