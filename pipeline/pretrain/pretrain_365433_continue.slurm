#!/bin/bash
#SBATCH --job-name=fomo26-365433-cont
#SBATCH --partition=nvl
#SBATCH --account=<cluster-user>
#SBATCH --qos=qos_gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=120
#SBATCH --time=2-23:00:00
# n09 ADDED 2026-08-03: attempt 1 of this job (1983889) landed on n09 and died 2m02s in with
# the documented dead-GPU signature -- torch.cuda.DeferredCudaCallError, "device=3, num_gpus="
# (num_gpus EMPTY), character-for-character the n08 fault already recorded in
# cluster/pretrain_lejepa_xmodal.slurm. GUARD 1 passed and the resume point was correct
# (current_global_step=17064), so this was purely the node's CUDA stack.
# ⚠️ n09 is NOT obviously dead to SLURM (State=MIXED+PLANNED, Gres=gpu:h100:4, Reason=none,
# and other users' multi-day jobs completed on it the same week) -- treat this as intermittent,
# not as a permanent write-off. Re-test before removing.
#SBATCH --exclude=n02,n03,n06,n07,n09,n14
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-365433cont-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-365433cont-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# CONTINUE run_id=365433 from 36.40% (step 17,064) to 78.87% (step 36,972),
# copying out EVERY periodic save along the way (28 checkpoints, ~33 GB).
#
# Authorized by the user (cliu238), 2026-08-01, verbatim:
#   "365433 续训，直到 78.87%（中途留下 v3 完全同步数的 checkpoint, 66%
#    还有其他值得注意的checkpoint，这样我不用再反复去训练了)"
#
# WHY (the scientific point — see an internal record "VERDICT ... CLOSED 2026-08-01"):
# The landed 6-point duration curve is a CROSS-RUN PATCHWORK. Its left half
# (snap15/25/35 at 15.17/25.79/36.40%) comes from THIS run, 365433, a fresh
# pretrain; its right half (v3 48.54%, snap78.9 78.87%, snap98 98.59%) comes
# from the 89708 -> 890708 trajectory. Pretrain run-to-run variance is
# therefore CONFOUNDED with duration on the left half and has never been
# quantified — the 16 finetune seeds per point measure finetune variance only.
#
# Continuing 365433 across the same span fixes this in two ways at once:
#   * step 22,752 == v3's EXACT step. A 16-seed T3 finetune of that snapshot,
#     compared against v3's landed 4.188, measures pretrain run-to-run variance
#     DIRECTLY. This is the load-bearing control the verdict currently lacks.
#   * step 36,972 == snap78.9's EXACT step. A second, independent calibration
#     point on the same axis.
# Everything in between converts the curve from "cross-run patchwork" to a
# single WITHIN-RUN duration ablation, which is a strictly stronger claim.
#
# ⚠️ NOT a re-lock search. The interpolated 66% vertex of the landed quadratic
# is a MODEL ARTIFACT, not a target: that symmetric parabola mispredicts the
# SIGN of the v3-vs-snap78.9 contrast (fit says snap78.9 is 0.035 BETTER than
# v3; observed is 0.119 WORSE) because a symmetric model fitted to a strongly
# asymmetric curve (0.0260 MAE/pct-pt left vs 0.0039 right, 6.6x) gets its
# vertex dragged right by the flat tail. And even at face value its predicted
# gain (0.077 MAE) is 3.6x below what 16 seeds can resolve (80%-power MDD
# 0.276; ~208 seeds/arm would be needed). Per-seed MAEs are NOT usefully
# correlated across arms (r in [-0.50, +0.37], centred on 0), so no paired
# variance reduction is available either. v3=89708 STAYS LOCKED regardless of
# what lands here.
#
# ─── INVARIANTS ──────────────────────────────────────────────────────────────
# * PAPER-TRACK / EVAL-ONLY. v3=89708 and the 7 built .sif are UNTOUCHED. This
#   script never references 89708 by path; it only ever writes under
#   run_id=365433 and $SNAPSHOT_DIR.
# * NO training-horizon override of ANY kind. training.steps / max_samples
#   drive the cosine LR T_max (lr_scheduling.py:93). Shortening the horizon
#   would give a DIFFERENT LR trajectory and destroy comparability with
#   v3/snap78.9 — the exact trap documented in
#   cluster/slurm/pretrain_lejepa_dense_resume.slurm. The command below is
#   byte-identical to pretrain_lejepa_v3.slurm's apart from `run_id=365433`.
# * Overwriting 365433's own last.ckpt is SAFE: its three landed snapshots
#   (step7110/12087/17064.ckpt) were already copied out to
#   cluster/v3full_curve/snapshots_earlysnap/ and are not touched here.
#
# ─── TIMING ──────────────────────────────────────────────────────────────────
# Measured rate 323.6 optimizer steps/hour (n08, 4x H100, from job 1910727's
# 2-04:44:41 to step 17,064). 19,908 steps remain -> ~61.5h, inside the 71h
# wall with ~9.5h of margin. Snapshots land progressively and the MOST
# VALUABLE one (22,752 = v3's exact step) arrives FIRST, at ~17.6h — so even a
# job that dies early still delivers the control.
#
# ─── SNAPSHOT GRID ───────────────────────────────────────────────────────────
# Saves land every EXACTLY 711 global_steps (3 epochs x 237,
# check_val_every_n_epoch=3 — discovered empirically on job 1910727). Each
# threshold below is placed a HALF-STRIDE (355 steps) BELOW its expected save,
# so a capture still maps to the intended save even if the cadence drifts by
# up to +/-355 steps. 28 thresholds = every save in the span, ~33 GB total —
# deliberately exhaustive so this span NEVER has to be retrained (which is the
# whole point of the request).
#   k=8  threshold 22397 -> save 22752 = 48.538%  <== v3 EXACT STEP
#   k=19 threshold 30218 -> save 30573 = 65.222%  <== vertex region
#   k=20 threshold 30929 -> save 31284 = 66.739%  <== vertex region
#   k=28 threshold 36617 -> save 36972 = 78.874%  <== snap78.9 EXACT STEP, then self-stop
#
# ─── FAILURE GUARDS (both are documented traps this project has been bitten by) ──
# 1. RUN_ID ASSERTION. If asparagus cannot find run_id=365433's model dir it
#    silently mints a NEW random run_id and trains FROM STEP 0. The watcher
#    would then happily capture "step 22752" of a fresh run — a wrong-but-
#    plausible result indistinguishable from the real control. A mismatch is
#    FATAL here.
# 2. REAPER. The dead-GPU-node signature (CONVENTIONS.md: n02/n06/n07/n08/n14)
#    is "prints ###RUN-ID###, dies in ~20s, exits 0:0". Without a reaper the
#    foreground watcher would poll a dead run for the full 70h. The reaper
#    cancels this job as soon as the training PID exits.
# ─────────────────────────────────────────────────────────────────────────────

set -uo pipefail

EXPECTED_RUN_ID=365433

module purge
module load gcc/9.3.0 python/3.11.9

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate

set -a
source $FOMO_ROOT/.env
set +a

export WANDB_MODE=offline
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export NUMEXPR_MAX_THREADS=16

mkdir -p $FOMO_ROOT/logs
SNAPSHOT_DIR=$FOMO_ROOT/cluster/v3full_curve/snapshots_365433_cont
mkdir -p "$SNAPSHOT_DIR"

cd $FOMO_ROOT

TRAIN_LOG=$FOMO_ROOT/logs/pretrain-365433cont-train-${SLURM_JOB_ID}.log
echo "=== continuing run_id=$EXPECTED_RUN_ID in the background; log=$TRAIN_LOG ==="
echo "=== node=$(hostname) job=${SLURM_JOB_ID} ==="

HYDRA_FULL_ERROR=1 asp_pretrain \
  --config-name projects/lejepa/pretrain/lejepa_resenc_b_v3 \
  task=PT902_FOMO300K_HF \
  hardware.num_devices=4 \
  hardware.num_workers=120 \
  training.accumulate_grad_batches=8 \
  training.batch_size=4 \
  logger.wandb_logging=true \
  run_id=$EXPECTED_RUN_ID \
  > "$TRAIN_LOG" 2>&1 &
TRAIN_PID=$!
echo "TRAIN_PID=$TRAIN_PID"

# ─── GUARD 2: reaper — never poll a dead training run for 70h ────────────────
# NOTE the zombie trap: this wrapper does not `wait` on $TRAIN_PID until after
# the watcher returns, so a training process that exits early stays a ZOMBIE
# until then — and `kill -0` SUCCEEDS on a zombie. Testing liveness with
# `kill -0` would therefore loop forever and silently disable this guard.
# `ps -o stat=` distinguishes gone (empty) from zombie (state starts with Z).
(
    while :; do
        _state=$(ps -o stat= -p "$TRAIN_PID" 2>/dev/null | head -1 | tr -d ' ')
        if [ -z "$_state" ] || [ "${_state:0:1}" = "Z" ]; then
            break
        fi
        sleep 120
    done
    echo "REAPER: asp_pretrain (PID $TRAIN_PID) has exited (ps state='${_state:-gone}'). Cancelling job ${SLURM_JOB_ID}"
    echo "REAPER: so the snapshot watcher does not poll a dead run until --max-wait-hours."
    echo "REAPER: (If this fires within minutes of job start with an empty training log,"
    echo "REAPER:  suspect a dead GPU node — see CONVENTIONS.md 'Exclude dead-GPU nodes'.)"
    scancel "${SLURM_JOB_ID}"
) &
REAPER_PID=$!
echo "REAPER_PID=$REAPER_PID"

# ─── Discover RUN_ID from the training log (bounded: 60 attempts x 10s = ~10min) ──
RUN_ID=""
for _attempt in $(seq 1 60); do
    RUN_ID=$(grep -oE '###RUN-ID=[0-9]+###' "$TRAIN_LOG" 2>/dev/null | grep -oE '[0-9]+' | head -1 || true)
    if [ -n "$RUN_ID" ]; then
        break
    fi
    sleep 10
done

if [ -z "$RUN_ID" ]; then
    echo "FATAL: never found ###RUN-ID=<digits>### in $TRAIN_LOG after ~10min." >&2
    echo "       Tail of the training log follows:" >&2
    tail -40 "$TRAIN_LOG" >&2 || true
    wait $TRAIN_PID
    exit 1
fi

# ─── GUARD 1: the resume must have actually attached to 365433 ───────────────
if [ "$RUN_ID" != "$EXPECTED_RUN_ID" ]; then
    echo "FATAL: RESUME DID NOT TAKE." >&2
    echo "  expected run_id=$EXPECTED_RUN_ID but asparagus reported run_id=$RUN_ID." >&2
    echo "  A different run_id means asparagus did NOT find the existing model dir" >&2
    echo "  and has started a FRESH run from step 0. Every snapshot captured from" >&2
    echo "  it would be mislabelled as a continuation of 365433 — a wrong-but-" >&2
    echo "  plausible result. Killing the training run now." >&2
    kill "$TRAIN_PID" 2>/dev/null || true
    wait $TRAIN_PID 2>/dev/null || true
    exit 1
fi
echo "=== GUARD 1 PASSED: asparagus reports run_id=$RUN_ID (== $EXPECTED_RUN_ID) ==="

# Informational: Lightning should report restoring optimizer/scheduler state.
# Not fatal on its own (the exact wording is version-dependent); GUARD 1 above
# is the decisive check, and the watcher's first `current_global_step=` line
# is the definitive confirmation (must be >= 17064, never ~0).
if grep -qiE 'restor' "$TRAIN_LOG" 2>/dev/null; then
    echo "=== resume indicator found in the training log: ==="
    grep -iE 'restor' "$TRAIN_LOG" | head -5
else
    echo "=== NOTE: no 'restor' line in the training log yet. Confirm from the"
    echo "===       watcher's first current_global_step= line that it reads >= 17064"
    echo "===       (a value near 0 means a fresh run — scancel immediately)."
fi

echo "=== starting the snapshot watcher in the foreground (28 thresholds) ==="

python3 $FOMO_ROOT/cluster/slurm/pretrain_snapshot_watcher.py \
  --run-id "$RUN_ID" \
  --snapshot-steps 17420,18131,18842,19553,20264,20975,21686,22397,23108,23819,24530,25241,25952,26663,27374,28085,28796,29507,30218,30929,31640,32351,33062,33773,34484,35195,35906,36617 \
  --snapshot-dir "$SNAPSHOT_DIR" \
  --poll-interval 300 \
  --max-wait-hours 70 \
  --stop-after-last \
  --stop-job-id "$SLURM_JOB_ID"
WATCHER_EXIT=$?
echo "=== watcher exited with code $WATCHER_EXIT ==="

kill "$REAPER_PID" 2>/dev/null || true
wait $TRAIN_PID 2>/dev/null || true

echo "=== pretrain_365433_continue.slurm complete ==="

# After the job completes: sync W&B from the login node.
#   ssh dsai "cd $FOMO_ROOT && wandb sync wandb/offline-run-*"
