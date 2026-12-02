#!/usr/bin/env bash
# Runs inside the job after bootstrap.
python - <<'PY'
import sensorbench.env as e; print("HALO_AVAILABLE", e.HALO_AVAILABLE)
PY
python -m pytest sensorbench/tests/test_grader.py sensorbench/tests/test_sandbox.py sensorbench/tests/test_env.py -q -p no:cacheprovider 2>&1 | tail -25
echo "--- bubblewrap probe"; echo "uid $(id -u)"; echo "subuid:"; cat /etc/subuid 2>&1; which bwrap
python - <<'PY'
try:
    from sensorbench.sandbox import make_sandbox
    be = make_sandbox("bubblewrap")
    s = be.open_session({})
    r = s.run("import pandas; print(pandas.__version__)")
    print("BWRAP_RESULT", r.render() if hasattr(r, "render") else r); s.close()
except Exception as ex:
    print("BWRAP_FAILED", type(ex).__name__, ex)
PY
