#!/usr/bin/env bash
# submit_env_setup.sh — create the ISOLATED FOMO26 submission-tooling venv.
#
# Runs on the DSAI LOGIN node: pip needs outbound network (PyPI + GitHub), which the
# compute nodes block. Kept OUT of fomo_env so fomo-lp's deps cannot disturb the
# asparagus torch==2.6.0 pin.
#
# HARD CONSTRAINT: NO Synapse login. synapseclient is installed as a LIBRARY ONLY
# (needed later for the scored submission). No `synapse login`, no ~/.synapseConfig,
# no PAT — that step is blocked until the user creates a Personal Access Token.
set -uo pipefail
module load gcc/9.3.0 python/3.11.9
FR=/scratch/<cluster-user>/cliu238/fomo26
SE=$FR/submit_env

echo "=== creating venv: $SE ==="
python3.11 -m venv "$SE"
source "$SE/bin/activate"
python -m pip install --upgrade pip -q

echo "=== synapseclient (LIBRARY ONLY — no login) ==="
pip install -q synapseclient \
  && python -c "import synapseclient; print('SYNAPSECLIENT_OK', synapseclient.__version__)" \
  || echo "SYNAPSECLIENT_FAILED"

echo "=== fomo-lp (Tasks 6/7 linear-probe + fairness eval) ==="
pip install -q "git+https://github.com/fomo26/fomo-lp.git" && echo "FOMO_LP_OK" || echo "FOMO_LP_FAILED"

echo "=== fomo-metrics (leaderboard scoring functions) ==="
pip install -q "git+https://github.com/fomo26/fomo-metrics.git" && echo "FOMO_METRICS_OK" || echo "FOMO_METRICS_FAILED"

echo "=== installed (synapse / fomo / metrics) ==="
pip list 2>/dev/null | grep -iE "synapse|fomo|metric" || true

echo "=== import smoke (discover module names) ==="
python - <<'PY'
import importlib
for name in ["synapseclient", "fomo_lp", "fomo", "fomo_metrics", "fomometrics",
             "challenges_metrics", "fomo_challenge_metrics"]:
    try:
        m = importlib.import_module(name)
        exports = [x for x in dir(m) if not x.startswith("_")][:15]
        print(f"IMPORT_OK {name} :: {exports}")
    except Exception as e:
        print(f"IMPORT_NO {name}: {type(e).__name__}")
PY

echo "SUBMIT_ENV_SETUP_DONE"
