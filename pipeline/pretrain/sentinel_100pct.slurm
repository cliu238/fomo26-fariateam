#!/bin/bash
#SBATCH --job-name=v3full-100pct-sentinel
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/sentinel-100pct-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/sentinel-100pct-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# ROBUST self-resubmitting 100% sentinel.
#
# REPLACES the OLD sentinel job 1832316, which DIED when it hit the 3-day cpu
# walltime cap before 890708 reached 100%. FIX = short 20min windows that
# RE-ARM themselves every 4h (`sbatch --begin=now+4hour`) until 890708 finishes
# — a self-chain survives arbitrarily long with NO 3-day-cap death.
#
# NO `module`/`module load` lines (that class of bug killed the collector job
# 1838205 on the cpu partition). Python comes purely from sourcing the venv.
#
# WHAT IT DOES each 20min window:
#   1. Read 890708's current global_step (torch.load its last.ckpt via the venv).
#   2. Trigger IFF  global_step >= 46800  AND  no `v3full-890708` job is R/PD
#      (i.e. the training chain 1832214–1832217 has fully drained → truly at
#      max_steps; avoids snapshotting mid-training / an overwrite race, since
#      890708 keeps ONLY last.ckpt and overwrites it every window).
#   3. If triggered → cp last.ckpt → v3full_100pct.ckpt (snapshot BEFORE any
#      further overwrite), write a fired-marker, then dispatch the snap100 arm
#      (16 seeds) + its collector, and exit (chain terminates on fire).
#   4. If NOT yet → resubmit itself `--begin=now+4hour` and exit.
#
# IDEMPOTENT: a fired-marker short-circuits any stray later window (no double-fire).
# PAPER-TRACK / EVAL-ONLY: v3=89708 submission stem UNTOUCHED.
# ─────────────────────────────────────────────────────────────────────────────

# Deliberately NOT `set -e`: the sentinel must ALWAYS either fire or re-arm,
# never die silently on a transient error. Errors are handled explicitly.
set -uo pipefail

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
SENTINEL=$FOMO_ROOT/cluster/slurm/sentinel_100pct.slurm
DISPATCH=$FOMO_ROOT/cluster/v3full_curve/dispatch_snap100.sh
SNAP100_CKPT=$FOMO_ROOT/cluster/v3full_curve/v3full_100pct.ckpt
MARKER=$FOMO_ROOT/cluster/v3full_curve/snap100_fired.marker
TRIGGER_STEP=46800
TRAIN_JOBNAME=v3full-890708

source $FOMO_ROOT/fomo_env/bin/activate || echo "WARN: venv activate returned non-zero (continuing; reader guards this)"
set -a; source $FOMO_ROOT/.env; set +a
cd $FOMO_ROOT
mkdir -p $FOMO_ROOT/logs

echo "=== 100pct sentinel window $(date -u +%Y-%m-%dT%H:%M:%SZ) (job ${SLURM_JOB_ID:-?}) ==="

# Idempotency: already fired?
if [ -f "$MARKER" ]; then
    echo "MARKER present ($MARKER) — snap100 already fired. Nothing to do. Exiting."
    cat "$MARKER" || true
    exit 0
fi

# 1. Read current global_step (reader NEVER crashes — prints GLOBAL_STEP=NONE on error)
STEP_OUT=$(python3 cluster/v3full_curve/read_global_step.py 2>&1 || true)
echo "$STEP_OUT"
GS=$(printf '%s\n' "$STEP_OUT" | grep -oE 'GLOBAL_STEP=[0-9]+' | grep -oE '[0-9]+' | head -1 || true)
CKPT_SRC=$(printf '%s\n' "$STEP_OUT" | grep -E '^CKPT=' | head -1 | sed 's/^CKPT=//' || true)
echo "CURRENT_GLOBAL_STEP=${GS:-UNKNOWN}"

# 2. Is a 890708 training job still R/PD?
N_TRAIN=$(squeue -u cliu238 -n "$TRAIN_JOBNAME" -h -o '%.10i' 2>/dev/null | wc -l | tr -d ' ')
echo "N_${TRAIN_JOBNAME}_IN_QUEUE=${N_TRAIN}"

# 3. Trigger decision
TRIGGER=0
if [ -n "${GS:-}" ] && [ "${GS}" -ge "$TRIGGER_STEP" ] 2>/dev/null && [ "${N_TRAIN}" -eq 0 ]; then
    TRIGGER=1
fi

if [ "$TRIGGER" -eq 1 ]; then
    echo "TRIGGER MET: global_step=${GS} >= ${TRIGGER_STEP} AND no ${TRAIN_JOBNAME} job in queue."
    if [ -z "${CKPT_SRC:-}" ] || [ ! -f "$CKPT_SRC" ]; then
        echo "ERROR: 890708 last.ckpt not resolvable ('${CKPT_SRC:-}') — re-arming in 4h."
        sbatch --begin=now+4hour "$SENTINEL" || echo "WARN: re-arm sbatch failed"
        exit 0
    fi
    echo "Snapshotting ${CKPT_SRC} -> ${SNAP100_CKPT}"
    if ! cp "$CKPT_SRC" "$SNAP100_CKPT"; then
        echo "ERROR: cp failed (disk full? Errno28). Removing partial + re-arming in 4h."
        rm -f "$SNAP100_CKPT"
        sbatch --begin=now+4hour "$SENTINEL" || echo "WARN: re-arm sbatch failed"
        exit 0
    fi
    # Write marker BEFORE dispatch so any stray later window will not double-fire.
    echo "fired $(date -u +%Y-%m-%dT%H:%M:%SZ) global_step=${GS} src=${CKPT_SRC} snap=${SNAP100_CKPT}" > "$MARKER"
    echo "=== dispatching snap100 16-seed finetunes + collector ==="
    bash "$DISPATCH"
    echo "=== snap100 dispatched. Sentinel chain TERMINATES (fired). ==="
    exit 0
else
    echo "NOT YET (need global_step>=${TRIGGER_STEP} AND queue==0; have step=${GS:-?}, queue=${N_TRAIN}). Re-arming in 4h."
    sbatch --begin=now+4hour "$SENTINEL" || echo "WARN: re-arm sbatch failed — MANUAL re-arm needed"
    exit 0
fi
