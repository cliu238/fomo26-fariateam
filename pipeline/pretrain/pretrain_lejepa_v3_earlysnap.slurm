#!/bin/bash
#SBATCH --job-name=fomo26-lejepa-v3-earlysnap
#SBATCH --partition=nvl
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=120
#SBATCH --time=2-23:00:00
#SBATCH --exclude=n02,n03,n06
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-earlysnap-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-earlysnap-%j.err

# ═══════════════════════════════════════════════════════════════════════════
# GATE STATUS
#
# This wrapper was originally authored DORMANT/GATE-BLOCKED by an earlier task
# An earlier task, requiring BOTH:
#
#   GATE CONDITION 1: snap100 has landed AND its 16-seed T3 finetune is
#     complete. (Sentinel job-name v3full-100pct-sentinel fires when
#     global_step>=46800 with the v3full-890708 training chain fully
#     drained; writes cluster/v3full_curve/v3full_100pct.ckpt +
#     snap100_fired.marker, then auto-dispatches the snap100 16-seed T3 arm
#     + collect_snap100.slurm.)
#
#   GATE CONDITION 2: the 3-point trend test (48.5% / 78.9% / 100% pretrain
#     duration) shows a SIGNIFICANT POSITIVE slope of finetune T3 MAE vs
#     pretrain-duration percent, via:
#       python3 cluster/v3full_curve/trend_test_duration_curve.py \
#         --raw-json cluster/v3full_curve/t3_16seed_leaderboard_raw.json \
#         --arms v3 snap78.9 snap100
#     (p<0.05 AND slope>0 -> MET; anything else -> the hypothesis is DEAD —
#     do not proceed under that path.)
#
# Neither condition is true today (2026-07-26): snap100 has not landed and no
# slope test has run. An earlier task adds an HONEST, explicitly-named
# SECOND path — GATE_OVERRIDE_260725_HVD — for a direct user authorization
# that does not claim the above conditions were met. The original
# GATE_CONFIRMED_260725_HVD path below is UNCHANGED and remains available for
# a future, legitimate condition-1+condition-2 confirmation.
#
#      cluster/sc5_manifest.json -> pretrain_duration_hypothesis.early_snapshot_plan_260725_hvd.dispatch_260726_i1g
# ═══════════════════════════════════════════════════════════════════════════

set -uo pipefail

GATE_OK=0

if [ "${GATE_CONFIRMED_260725_HVD:-}" == "yes-snap100-landed-and-slope-significant" ]; then
    GATE_OK=1
    echo "=== GATE: original condition-1+condition-2 path CONFIRMED (GATE_CONFIRMED_260725_HVD) ==="
    echo "    snap100 landed + its 16-seed T3 finetune complete, AND the 3-point trend test"
    echo "    showed a significant positive slope (p<0.05, slope>0). Proceeding. ==="
elif [ "${GATE_OVERRIDE_260725_HVD:-}" == "user-authorized-2026-07-26-tail-slope-does-not-bound-early-region" ]; then
    GATE_OK=1
    echo "═══════════════════════════════════════════════════════════════════════════"
    echo " EXPLICIT USER OVERRIDE — an earlier task (GATE_OVERRIDE_260725_HVD)"
    echo "═══════════════════════════════════════════════════════════════════════════"
    echo "  This dispatch does NOT claim gate condition 1 or gate condition 2 (from"
    echo " an earlier task) were met — as of 2026-07-26 neither is true (snap100"
    echo "  has not landed; no slope test has run)."
    echo ""
    echo "  Authorized by: the user (cliu238), verbatim instruction:"
    echo " \"请把 an earlier task 早期快照预训练发出去， 用gsd\""
    echo "  Authorized / dispatched: 2026-07-26"
    echo ""
    echo "  Reason: gate condition 2 (a tail-slope significance test on the existing"
    echo "  48.5/78.9/100% points) is a logical error for this experiment — if the true"
    echo "  finetune-optimum duration sits at or before 48.5% of the horizon, all three"
    echo "  existing points already lie on the post-peak side of the curve, so a"
    echo "  flat/non-significant tail slope cannot rule out an earlier peak. This"
    echo "  experiment is decisive either way (rise-then-plateau vs. a true early"
    echo "  optimum) and carries independent publication value (a 6-point"
    echo "  pretraining-duration curve on both frozen and finetune axes) regardless"
    echo "  of the slope-test outcome."
    echo ""
    echo " See: an internal record"
    echo "       cluster/sc5_manifest.json -> pretrain_duration_hypothesis.early_snapshot_plan_260725_hvd.dispatch_260726_i1g"
    echo "═══════════════════════════════════════════════════════════════════════════"
fi

if [ "$GATE_OK" != "1" ]; then
    echo "FATAL: this script is GATE-BLOCKED." >&2
    echo "  GATE CONDITION 1: snap100 landed + its 16-seed T3 finetune complete." >&2
    echo "  GATE CONDITION 2: cluster/v3full_curve/trend_test_duration_curve.py must show a" >&2
    echo "    significant POSITIVE slope (p<0.05, slope>0) across v3 / snap78.9 / snap100." >&2
    echo " See an internal record" >&2
    echo "  and cluster/sc5_manifest.json -> pretrain_duration_hypothesis.early_snapshot_plan_260725_hvd" >&2
    echo "" >&2
    echo "  Two ways to proceed:" >&2
    echo "  (1) A human confirms BOTH gate conditions are genuinely met, then exports:" >&2
    echo "        GATE_CONFIRMED_260725_HVD=yes-snap100-landed-and-slope-significant" >&2
    echo " (2) An explicit user override, which does NOT claim" >&2
    echo "      the gate conditions were met, exports instead:" >&2
    echo "        GATE_OVERRIDE_260725_HVD=user-authorized-2026-07-26-tail-slope-does-not-bound-early-region" >&2
    echo " See an internal record" >&2
    echo "  Then re-queue this job." >&2
    exit 1
fi

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 LeJEPA-v3 EARLY-SNAPSHOT pretrain.
#
# Clone of cluster/slurm/pretrain_lejepa_v3.slurm — the recipe below is
# IDENTICAL (same --config-name, same task, same hardware/training overrides;
# deliberately NO training-horizon-shortening override of any kind), so the
# cosine LR schedule matches the locked v3 / snap78.9 / snap100 trajectory
# exactly. The only
# difference from the original is this file's background+watcher harness,
# which copies out early-trajectory snapshots at 15/25/35% of the horizon
# (steps 7029/11715/16401 of horizon_steps=46860) and then self-stops once
# all 3 are captured. This recovers the "earlier than v3" duration points
# that are otherwise permanently unrecoverable (asparagus's pretrain
# ModelCheckpoint uses filename="last" and overwrites in place — see
# sc5_manifest.json pretrain_duration_hypothesis.earlier_than_v3_IMPOSSIBLE).
#
# Manual resume path if this job dies before capturing all 3 snapshots:
# re-queue the SAME command with run_id=$RUN_ID appended (per the asparagus
# resume convention documented in CLAUDE.md — rerunning the exact same
# command with run_id=<id> makes asparagus detect the existing model folder
# and continue from the latest weights). Remember to re-export WHICHEVER
# token was actually used to authorize the original dispatch — the trip-wire
# above re-checks on every invocation, and asserting a token that was not
# true for this run would be dishonest:
#   - if the original run genuinely used GATE_CONFIRMED_260725_HVD (both gate
#     conditions independently confirmed), re-export
#     GATE_CONFIRMED_260725_HVD=yes-snap100-landed-and-slope-significant
# if the original run used the explicit user override (an earlier task
# An earlier task), re-export
#     GATE_OVERRIDE_260725_HVD=user-authorized-2026-07-26-tail-slope-does-not-bound-early-region
# ─────────────────────────────────────────────────────────────────────────────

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
SNAPSHOT_DIR=$FOMO_ROOT/cluster/v3full_curve/snapshots_earlysnap
mkdir -p "$SNAPSHOT_DIR"

cd $FOMO_ROOT

TRAIN_LOG=$FOMO_ROOT/logs/pretrain-earlysnap-train-${SLURM_JOB_ID}.log
echo "=== launching asp_pretrain in the background; log=$TRAIN_LOG ==="

HYDRA_FULL_ERROR=1 asp_pretrain \
  --config-name projects/lejepa/pretrain/lejepa_resenc_b_v3 \
  task=PT902_FOMO300K_HF \
  hardware.num_devices=4 \
  hardware.num_workers=120 \
  training.accumulate_grad_batches=8 \
  training.batch_size=4 \
  logger.wandb_logging=true \
  ${EXTRA_HYDRA_ARGS:-} \
  > "$TRAIN_LOG" 2>&1 &
TRAIN_PID=$!
echo "TRAIN_PID=$TRAIN_PID"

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
    echo "ERROR: never found ###RUN-ID=<digits>### in $TRAIN_LOG after ~10min. Waiting on the training process, then exiting 1." >&2
    wait $TRAIN_PID
    exit 1
fi

echo "=== discovered RUN_ID=$RUN_ID — starting the snapshot watcher in the foreground ==="

python3 $FOMO_ROOT/cluster/slurm/pretrain_snapshot_watcher.py \
  --run-id "$RUN_ID" \
  --snapshot-steps 7029,11715,16401 \
  --snapshot-dir "$SNAPSHOT_DIR" \
  --poll-interval 300 \
  --max-wait-hours 70 \
  --stop-after-last \
  --stop-job-id "$SLURM_JOB_ID"
WATCHER_EXIT=$?
echo "=== watcher exited with code $WATCHER_EXIT ==="

# Final safety net: if the watcher returned without triggering the
# self-cancellation (e.g. it hit --max-wait-hours), make sure this wrapper
# still waits on the training process instead of orphaning it.
wait $TRAIN_PID 2>/dev/null || true

echo "=== pretrain_lejepa_v3_earlysnap.slurm complete ==="

# After the job completes: sync W&B from the login node.
#   ssh dsai "cd $FOMO_ROOT && wandb sync wandb/offline-run-*"
