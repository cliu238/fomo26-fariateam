#!/bin/bash
# dispatch_t4_layer1_ds.sh — Phase 17 correction (CR-01, an earlier plan): Layer 1
# deep_supervision A/B, 3 folds, dispatched because Layer 0's LOCKED gate CLEARS its bar once
# cluster/t4_arm_pair_gate.py's top-level-statistic defect is fixed (an internal record CR-01;
# cluster/t4_layer0_gate_result.json: "verdict": "CLEARS_BAR").
#
# Adapted from cluster/kfold_cv/dispatch_t4_kfold.sh's proven pre-flight-guard + submission-loop
# shape, narrowed to ONE new arm (t4ds, model.deep_supervision=true, checkpoint_run_id=89708) x
# ONE task (SEG010_FOMO26_TrigeminalNeuralgia) x 3 folds (0,1,2) -- per the LOCKED
# cluster/t4_layer_gates_prereg.json layer1.what_changes spec. The existing v3 K=8 checkpoints
# (already preserved under results_multiarm_ckpts/) are the CONTROL arm and are NOT rerun here
# (GPU retraining is not bit-reproducible and a redundant rerun is unnecessary per the locked
# prereg's own layer1.arms.control note).
#
# KEEP_CKPT=1 (in addition to PRESERVE_CKPT=1) -- unlike dispatch_t4_kfold.sh's own
# PRESERVE_CKPT=1-only precedent -- so `last.ckpt` is captured for each fold at ZERO marginal
# training cost. This makes the currently-unmeasurable C2 checkpoint-selector control
# (ROADMAP deviation #5, this project's own standing n=4-val-split concern; precedent: T1's
# +0.0553 unmatched-selector confound, LARGER than the effect it was chasing) measurable by a
# FUTURE session against this arm's own last.ckpt -- it is not scored by this dispatch itself.
#
# ⚠️ finetune_kfold_multiarm.slurm's own `seg` branch hardcodes `data.fold=0` at its two
# asp_finetune_seg invocations (lines ~133/~144), REGARDLESS of KFOLD/FOLD -- so this t4ds arm
# inherits the SAME n=4 split_80_10_10-fold-0 validation subset gating `best.ckpt` selection as
# every other T4 k-fold arm (v3 included). This is NOT fixed here (it needs an asparagus fork,
# out of scope, per CLAUDE.md's Technology Stack table) -- it is recorded so the Layer 1 read is
# interpreted correctly: the k-fold arm changes which subjects are SCORED (Layer 0/1's own
# held-out cells), never which 4 subjects gate selection during training.
#
# Usage:
#   ssh dsai "bash /scratch/<cluster-user>/cliu238/fomo26/cluster/kfold_cv/dispatch_t4_layer1_ds.sh"
#
# PAPER-TRACK / EVAL-ONLY: v3=89708 submission stem + all 7 shipped .sif UNTOUCHED (read-only
# checkpoint_run_id=89708 load, same as every prior k-fold arm). No fold head is ever submitted
# to Synapse by this script -- output is preserved checkpoints + metrics JSON only, for this
# correction's own Task 3 (Layer 1 gate application) to consume later.
set -uo pipefail
FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
WRAPPER=$FOMO_ROOT/cluster/slurm/finetune_kfold_multiarm.slurm
JOBMAP=$FOMO_ROOT/cluster/kfold_cv/t4_layer1_ds_jobs.txt
CKPT_DIR=$FOMO_ROOT/cluster/kfold_cv/results_multiarm_ckpts
TASK=SEG010_FOMO26_TrigeminalNeuralgia
KIND=seg
ARM=t4ds
CKPT_SPEC="checkpoint_run_id=89708"
KFOLD=8
EXTRA_OVERRIDES="model.deep_supervision=true"
cd "$FOMO_ROOT"

echo "=== T4 Layer 1 dispatch (Phase 17 correction, CR-01, an earlier plan): arm=${ARM} task=${TASK} folds=0,1,2 deep_supervision=true $(date -u +%FT%TZ) ==="

# ── PRE-FLIGHT: refuse to run if t4ds SEG010 preserved checkpoints already exist ─────────────
# Glob is scoped to the "${ARM}__..." prefix, which resolves at runtime to "t4ds__..." ONLY --
# this dispatcher must NEVER reference or touch the existing CONTROL arm's own checkpoint glob
# (a different ARM value, already preserved from Phase 16's own dispatch), per this
# correction's own threat register (adapted from Plan an internal record's T-17-03-A mitigation).
mkdir -p "$CKPT_DIR"
EXISTING=$(ls ${CKPT_DIR}/${ARM}__${TASK}_fold*_best.ckpt 2>/dev/null | wc -l | tr -d ' ')
echo "PRE-FLIGHT: existing ${ARM}__${TASK}_fold*_best.ckpt count under ${CKPT_DIR} = ${EXISTING}"
if [ "$EXISTING" -ne 0 ]; then
    echo "FATAL: ${EXISTING} preserved checkpoint(s) already exist matching ${ARM}__${TASK}_fold*_best.ckpt -- refusing to dispatch (would be confusable with a stale prior sweep's output). Inspect/clear manually before re-running this dispatcher." >&2
    exit 1
fi

echo "# t4_layer1_ds_jobs (Phase 17 correction, an earlier plan) $(date -u +%FT%TZ)" > "$JOBMAP"

# ── Known dead/slow GPU nodes to exclude (CLAUDE.md's current live-verified union, 2026-08-09
# An earlier task + the T4-specific h04 addition) ── sbatch's command-line --exclude
# OVERRIDES (does not add to) the wrapper's own #SBATCH --exclude line, so the CURRENT union is
# passed explicitly here, never silently narrowed to the wrapper's own (possibly stale) list.
EXCLUDE_NODES="n03,n06,n07,n09,h04"

# ── Extra walltime headroom -- this phase has already had to correct one undersized walltime
# (an earlier plan's mirror-TTA scoring job, --time=8:00:00 -> 16:00:00 mid-flight). The wrapper's
# own built-in #SBATCH --time=4:00:00 has served every prior T4 k-fold finetune (single-output
# decoder) without a walltime issue; deep_supervision only adds compute to the TRAINING forward
# pass (6-output decoder branch, torch.is_grad_enabled()-gated) at the SAME epoch count (30), so
# a doubled budget is ample headroom without being wasteful of queue slots.
WALLTIME="6:00:00"

echo "=== dispatching 3 t4ds-arm folds (PRESERVE_CKPT=1 KEEP_CKPT=1, KFOLD=${KFOLD}, EXTRA_OVERRIDES='${EXTRA_OVERRIDES}', --time=${WALLTIME}, --exclude=${EXCLUDE_NODES}) ==="
OK=0
for f in 0 1 2; do
    jid=$(ARM="$ARM" CKPT_SPEC="$CKPT_SPEC" TASK="$TASK" KIND="$KIND" FOLD="$f" KFOLD="$KFOLD" \
          EXTRA_OVERRIDES="$EXTRA_OVERRIDES" PRESERVE_CKPT=1 KEEP_CKPT=1 \
          sbatch --parsable --time="$WALLTIME" --exclude="$EXCLUDE_NODES" "$WRAPPER")
    case "${jid:-}" in ''|*[!0-9]*) jid="" ;; esac
    if [ -n "$jid" ]; then
        OK=$((OK + 1))
        echo "arm=${ARM} fold=${f} job_id=${jid}" >> "$JOBMAP"
        echo "  fold=${f} -> job_id=${jid}"
    else
        echo "arm=${ARM} fold=${f} job_id=SUBMIT_FAILED" >> "$JOBMAP"
        echo "  fold=${f} -> SUBMIT_FAILED" >&2
    fi
done
echo "t4ds-arm folds dispatched: ${OK} of 3"

echo "=== T4_LAYER1_DS_DISPATCH $(date -u +%FT%TZ) ==="
echo "JOBMAP=${JOBMAP}"
cat "$JOBMAP"
