#!/usr/bin/env bash
# Install scipy / statsmodels / scikit-learn into an existing Python env WITHOUT touching its numpy / pandas / torch.
# Usage: install_sci_libs.sh [python]   (default: python3 on PATH). Used for the HF Jobs trainer image (the env-arm GRPO
# sandbox runs model code with the trainer's sys.executable, so the libs must live in that env). The eval venv and the
# Modal image install the same pins inline (eval_job.sh, modal/eval_app.py): keep the three in sync.
set -euo pipefail
PY="${1:-$(command -v python3)}"
SCI_PINS="${SCI_PINS:-scipy==1.17.0 statsmodels==0.14.6 scikit-learn==1.8.0}"
CON="$(mktemp)"
"$PY" - >"$CON" <<'PYEOF'
from importlib.metadata import version, PackageNotFoundError
for n in ("numpy", "pandas"):
    try:
        print(f"{n}=={version(n)}")   # keep what the image ships: the resolver must not upgrade them
    except PackageNotFoundError:
        pass
PYEOF
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$PY" -q -c "$CON" $SCI_PINS
else
  "$PY" -m pip install -q -c "$CON" $SCI_PINS
fi
rm -f "$CON"
"$PY" -c "import numpy, pandas, scipy, statsmodels, sklearn; print('sci libs: numpy', numpy.__version__, 'pandas', pandas.__version__, 'scipy', scipy.__version__, 'statsmodels', statsmodels.__version__, 'sklearn', sklearn.__version__)"
