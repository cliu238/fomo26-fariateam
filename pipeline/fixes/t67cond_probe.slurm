#!/bin/bash
#SBATCH --job-name=t67cond-probe
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t67cond-probe-%j.out
# =============================================================================
# t67cond_probe.slurm — an earlier task, Task 2 (work item D).
#
# Runs the 40-cell sweep of the ORGANIZERS' UNMODIFIED pipeline/lp_fomo.py fully offline
# against login-node-staged clones. Compute nodes have no outbound HTTP, so all cloning and
# pip work already happened on the login node (recorded in cluster/t67cond/SETUP.md).
#
# `cpu` partition on purpose: lp_fomo picks `accelerator = "gpu" if torch.cuda.is_available()
# else "cpu"`, so with no GPU visible every one of the 40 cells runs on the same CPU path.
# That is the matched condition we want — the arms must differ in exactly one variable.
#
# SIZING (revised at dispatch, 2026-08-07). The plan specified 16 CPU / 48 G / 6 h. Job 2027801
# MEASURED one cell on cpu010 at 11-13 s, so 40 cells is ~9 min of compute; the plan's estimate
# came from a run on the contended login node (load average 18-49) that took >30 min and was
# not representative. Cut to 8 CPU / 24 G / 2 h — still ~10x the measured need, and small
# enough to win backfill under depleted fair-share.
#
# EXIT CODES (distinct; no `|| true`, no grep-piped gate, no fallback default):
#   85  pipeline/config.py is still unfilled (would silently change the split)
#   86  a required input (clone / embeddings / conditioning stats) is missing
#   92  /scratch below 100 G available
#   93  fewer than 40 eval_report.json, or an empty verdict_labels.yaml
#   96  pipeline/lp_fomo.py sha256 moved during the sweep
#   +   probe_sweep.py's own non-zero exits
#
# PER-ARM OUTPUT ROOT. `$T` used to serve BOTH read-only tooling
# clones AND output gates, so re-rooting all of it breaks the input gate (exit 86)
# while re-rooting none makes the completeness gates validate the *v3* outputs for a
# non-v3 run — a gate that cannot fail. The two roles are now split explicitly:
#   FOLLOW $SWEEP_ROOT : the 40-eval_report.json completeness count, the
#                        verdict_labels.yaml gate and the probe_sweep_results.json
#                        gate — these must check the run's OWN outputs.
#   FOLLOW $EMBD       : the per-dtype 542-embedding count.
#   FOLLOW $COND       : the conditioning-stats input check (see its note below).
#   STAY PINNED to $T  : the fomo-lp / fomo-metrics / asparagus_lp existence checks,
#                        the PYTHONPATH export and the lp_fomo.py sha256 drift check —
#                        shared read-only tooling, not per-arm outputs.
# Every default is EXACTLY the constant it replaces: an unset-env invocation resolves
# byte-identically to the pre-2026-08-16 wrapper.
# =============================================================================
set -uo pipefail

R=/scratch/<cluster-user>/cliu238/fomo26
T=$R/t67cond
LP=$T/fomo-lp

SWEEP_ROOT="${T67_SWEEP_ROOT:-$T}"
EMBD="${T67_EMB:-$SWEEP_ROOT/emb}"
# COND defaults to the LITERAL v3 path, not $SWEEP_ROOT/conditioning_stats.json, so a
# re-rooted run with nothing staged there cannot abort — matching probe_sweep.py's own
# T67_COND_STATS default. It is read-only. The existence check below follows $COND
# rather than staying pinned to the v3 file because probe_sweep.py:apply_rule() die()s
# on a missing COND_STATS *after* the 40-cell sweep has already been paid for; gating
# on the file the run will actually read is the whole purpose of this early check, and
# when the variable is unset $COND *is* $T/conditioning_stats.json, so the v3 path is
# unchanged.
COND="${T67_COND_STATS:-$T/conditioning_stats.json}"
export T67_SWEEP_ROOT="$SWEEP_ROOT" T67_EMB="$EMBD" T67_COND_STATS="$COND"
mkdir -p "$SWEEP_ROOT"

echo "=== t67cond probe  node=$(hostname)  job=${SLURM_JOB_ID:-none}  $(date -u +%FT%TZ) ==="
echo "RESOLVED-PATHS  SWEEP_ROOT=$SWEEP_ROOT"
echo "RESOLVED-PATHS  EMBD=$EMBD"
echo "RESOLVED-PATHS  COND=$COND"
echo "RESOLVED-PATHS  PINNED-READONLY  LP=$LP  METRICS=$T/fomo-metrics  ASPARAGUS_LP=$T/asparagus_lp"
echo "RESOLVED-PATHS  OUTPUT-GATES  lp_runs=$SWEEP_ROOT/lp_runs  labels=$SWEEP_ROOT/verdict_labels.yaml  results=$SWEEP_ROOT/probe_sweep_results.json"

# --- disk gate ------------------------------------------------------------------
df -h /scratch
AVAIL_G=$(df -BG --output=avail /scratch | tail -1 | tr -dc '0-9')
echo "scratch avail = ${AVAIL_G} G"
if [ -z "$AVAIL_G" ] || [ "$AVAIL_G" -lt 100 ]; then
    echo "FATAL: /scratch below 100 G available (${AVAIL_G} G)" >&2
    exit 92
fi

# --- inputs must exist ------------------------------------------------------------
for f in $LP/pipeline/lp_fomo.py $T/fomo-metrics/fomo_challenge_metrics/__init__.py \
         $T/asparagus_lp/asparagus/modules/lightning_modules/linear_probe_module.py \
         "$COND"; do
    if [ ! -s "$f" ]; then echo "FATAL: missing or empty: $f" >&2; exit 86; fi
done
for d in bf16 fp32; do
    n=$(ls $EMBD/$d/*.npy 2>/dev/null | wc -l)
    echo "embeddings $d: $n"
    if [ "$n" -ne 542 ]; then echo "FATAL: $d has $n embeddings, expected 542" >&2; exit 86; fi
done

# NO `module load python/3.11.9` — that module no longer exists on this cluster (verified on
# cpu026, job 2027643: "Lmod has detected the following error: The following module(s) are
# unknown"). It was never needed: $R/fomo_env/bin/python is an absolute pin and every command
# below uses it explicitly.
source $R/fomo_env/bin/activate

# --- config.py must actually be filled in ------------------------------------------
# It ships with empty strings and three `# PLEASE SPECIFY` comments. Left unfilled,
# feature1_lookup becomes all-"" and _stratified_split collapses every subject into one
# stratum — a DIFFERENT split, silently. The split-reproduction gate would catch it later;
# this catches it before 40 runs are burned.
cd $LP
$R/fomo_env/bin/python -c "
from pipeline.config import FEATURE1_CSV_COL, FEATURE2_CSV_COL, FEATURE1_BINS
assert FEATURE1_CSV_COL == 'feature1', FEATURE1_CSV_COL
assert FEATURE2_CSV_COL == 'feature2', FEATURE2_CSV_COL
assert FEATURE1_BINS == ((25,0),(50,1),(75,2),(1000,3)), FEATURE1_BINS
print('config.py OK:', FEATURE1_CSV_COL, FEATURE2_CSV_COL, FEATURE1_BINS)
"
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL: pipeline/config.py is not filled in as specified" >&2; exit 85; fi

# --- lp_fomo.py must be byte-identical before and after -----------------------------
LP_SHA_BEFORE=$(sha256sum $LP/pipeline/lp_fomo.py | awk '{print $1}')
echo "lp_fomo.py sha256 BEFORE = $LP_SHA_BEFORE"

# asparagus_lp FIRST: lp_fomo.py needs the PUBLIC LinearProbeModule.get_features, which
# $R/fomo_env's editable fork (3a3aef05) does not have. See probe_sweep.py's header. The
# driver re-asserts this itself, so it does not depend on this export.
export PYTHONPATH=$T/asparagus_lp:$T/fomo-metrics

# --- selftest FIRST (it must be able to fail, and the sweep refuses to run without it)
echo "=== probe_sweep.py --selftest ==="
$R/fomo_env/bin/python $R/cluster/t67cond/probe_sweep.py --selftest
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL: --selftest rc=$rc" >&2; exit $rc; fi

echo "=== probe_sweep.py (40 cells) ==="
$R/fomo_env/bin/python $R/cluster/t67cond/probe_sweep.py
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL: sweep rc=$rc" >&2; exit $rc; fi

echo "=== probe_sweep.py --apply-rule ==="
$R/fomo_env/bin/python $R/cluster/t67cond/probe_sweep.py --apply-rule
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL: --apply-rule rc=$rc" >&2; exit $rc; fi

# --- lp_fomo.py unchanged ------------------------------------------------------------
LP_SHA_AFTER=$(sha256sum $LP/pipeline/lp_fomo.py | awk '{print $1}')
echo "lp_fomo.py sha256 AFTER  = $LP_SHA_AFTER"
if [ "$LP_SHA_BEFORE" != "$LP_SHA_AFTER" ]; then
    echo "FATAL: pipeline/lp_fomo.py changed during the sweep" >&2
    exit 96
fi

# --- artifact gate --------------------------------------------------------------------
# These three follow $SWEEP_ROOT: they must check THIS run's outputs. Pinned to $T they
# would validate the v3 outputs for a non-v3 run and could never fail.
echo "GATE-PATHS  counting eval_report.json under $SWEEP_ROOT/lp_runs"
N_REPORTS=$(find $SWEEP_ROOT/lp_runs -name eval_report.json -size +0 | wc -l)
echo "non-empty eval_report.json: $N_REPORTS"
if [ "$N_REPORTS" -ne 40 ]; then echo "FATAL: expected 40 eval_report.json, found $N_REPORTS" >&2; exit 93; fi
echo "GATE-PATHS  labels=$SWEEP_ROOT/verdict_labels.yaml  results=$SWEEP_ROOT/probe_sweep_results.json"
if [ ! -s $SWEEP_ROOT/verdict_labels.yaml ]; then echo "FATAL: verdict_labels.yaml missing or empty" >&2; exit 93; fi
if [ ! -s $SWEEP_ROOT/probe_sweep_results.json ]; then echo "FATAL: probe_sweep_results.json missing or empty" >&2; exit 93; fi

echo "=== PROBE JOB OK $(date -u +%FT%TZ) ==="
