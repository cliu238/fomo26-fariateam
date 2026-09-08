#!/bin/bash
# dispatch_t4_kfold.sh — an earlier plan: narrow K=8 SEG010/v3 T4 k-fold dispatcher.
#
# Mirrors dispatch_kfold_multiarm.sh's proven submission-loop shape (lines 67-79 there),
# narrowed to ONE arm (v3, the shipped v3=89708 pretrained stem) x ONE task
# (SEG010_FOMO26_TrigeminalNeuralgia) x K=8 folds — the lever with "all 40 subjects enter
# training" (7 of 8 folds' training set, exactly 1 fold's held-out set, per subject).
#
# PRESERVE_CKPT=1 is MANDATORY on every dispatched job (D-23's corrected mandate) — the
# harness's destructive KEEP_CKPT=0/PRESERVE_CKPT=0 default already destroyed 16 T2 kfold8
# checkpoints once (2026-08-06, see finetune_kfold_multiarm.slurm's own in-file comment).
#
# Conditionally ALSO dispatches a 3-fold (0/1/2) epochs=50 comparison arm, gated on BOTH:
# (a) an earlier plan's measured EPOCHS_EXPERIMENT_TRIGGERED boolean (grepped from
#       docs/t4_val_curve_audit_readout_20260809.md's exact `EPOCHS_EXPERIMENT_TRIGGERED:
#       true|false` line), AND
#   (b) an independent Hydra `--cfg job` dry-run confirming the training.epochs=50 override
#       actually resolves to 50 in the composed config (not silently staying at 30) — this
#       dry-run's resolved value is printed BEFORE any epochs-variant sbatch call, so it is
#       visible in this script's own stdout log.
#
# Usage:
#   ssh dsai "bash /scratch/<cluster-user>/cliu238/fomo26/cluster/kfold_cv/dispatch_t4_kfold.sh"
#
# PAPER-TRACK / EVAL-ONLY: v3=89708 submission stem + all 7 shipped .sif UNTOUCHED
# (read-only checkpoint_run_id=89708 load). No fold head is ever submitted to Synapse by
# this script — output is preserved checkpoints + metrics JSON only, for an earlier plan's
# offline screen to consume later.
set -uo pipefail
FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
WRAPPER=$FOMO_ROOT/cluster/slurm/finetune_kfold_multiarm.slurm
READOUT=$FOMO_ROOT/docs/t4_val_curve_audit_readout_20260809.md
JOBMAP=$FOMO_ROOT/cluster/kfold_cv/t4_kfold_jobs.txt
CKPT_DIR=$FOMO_ROOT/cluster/kfold_cv/results_multiarm_ckpts
TASK=SEG010_FOMO26_TrigeminalNeuralgia
KIND=seg
CKPT_SPEC="checkpoint_run_id=89708"
KFOLD=8
cd "$FOMO_ROOT"

echo "=== T4 k-fold dispatch: arm=v3 task=${TASK} kfold=${KFOLD} $(date -u +%FT%TZ) ==="

# ── PRE-FLIGHT: refuse to run if v3 SEG010 preserved checkpoints already exist ──────────
# (an internal record's live 2026-08-09 check found zero SEG010 entries under results_multiarm_ckpts
# -- re-verify here rather than trust a time-sensitive research claim, so this dispatch can
# never be confused with a stale prior sweep's output.)
mkdir -p "$CKPT_DIR"
EXISTING=$(ls ${CKPT_DIR}/v3__${TASK}_fold*_best.ckpt 2>/dev/null | wc -l | tr -d ' ')
echo "PRE-FLIGHT: existing v3__${TASK}_fold*_best.ckpt count under ${CKPT_DIR} = ${EXISTING}"
if [ "$EXISTING" -ne 0 ]; then
    echo "FATAL: ${EXISTING} preserved checkpoint(s) already exist matching v3__${TASK}_fold*_best.ckpt -- refusing to dispatch (would be confusable with a stale prior sweep's output). Inspect/clear manually before re-running this dispatcher." >&2
    exit 1
fi

# ── READ an earlier plan's EPOCHS_EXPERIMENT_TRIGGERED boolean (grep-able exact line) ────────
if [ ! -f "$READOUT" ]; then
    echo "FATAL: readout doc not found at ${READOUT} -- an earlier plan must run (and its readout doc be staged onto this cluster path) before this dispatcher can decide the epochs-variant question." >&2
    exit 1
fi
if grep -q "EPOCHS_EXPERIMENT_TRIGGERED: true" "$READOUT"; then
    TRIGGERED=true
elif grep -q "EPOCHS_EXPERIMENT_TRIGGERED: false" "$READOUT"; then
    TRIGGERED=false
else
    echo "FATAL: could not find an exact 'EPOCHS_EXPERIMENT_TRIGGERED: true' or 'EPOCHS_EXPERIMENT_TRIGGERED: false' line in ${READOUT} -- refusing to guess." >&2
    exit 1
fi
echo "EPOCHS_EXPERIMENT_TRIGGERED (read from 16-01's readout doc) = ${TRIGGERED}"

echo "# t4_kfold_jobs $(date -u +%FT%TZ)" > "$JOBMAP"

# ── Known dead GPU nodes to exclude ──────────────────────────────────────────────────────
# The wrapper's own #SBATCH --exclude line (n02,n03,n06,n07,n08,n09,n14) does not include
# h04, which this dispatcher's own first run (2026-08-09, job_ids 2034201-2034206) found
# dead: torch.cuda.is_available()==False / "CUDA initialization: CUDA unknown error" (same
# failure class as ). sbatch's command-line
# --exclude OVERRIDES (does not add to) the script's #SBATCH --exclude line, so the UNION is
# passed explicitly here rather than silently dropping the wrapper's own exclusions.
EXCLUDE_NODES="n02,n03,n06,n07,n08,n09,n14,h04"

# ── STANDARD ARM: 8 folds, v3 stem, PRESERVE_CKPT=1 mandatory ───────────────────────────
echo "=== dispatching 8 standard v3-arm folds (PRESERVE_CKPT=1, KFOLD=${KFOLD}, --exclude=${EXCLUDE_NODES}) ==="
STD_OK=0
for f in $(seq 0 7); do
    jid=$(ARM=v3 CKPT_SPEC="$CKPT_SPEC" TASK="$TASK" KIND="$KIND" FOLD="$f" KFOLD="$KFOLD" PRESERVE_CKPT=1 \
          sbatch --parsable --exclude="$EXCLUDE_NODES" "$WRAPPER")
    case "${jid:-}" in ''|*[!0-9]*) jid="" ;; esac
    if [ -n "$jid" ]; then
        STD_OK=$((STD_OK + 1))
        echo "arm=v3 fold=${f} job_id=${jid}" >> "$JOBMAP"
        echo "  fold=${f} -> job_id=${jid}"
    else
        echo "arm=v3 fold=${f} job_id=SUBMIT_FAILED" >> "$JOBMAP"
        echo "  fold=${f} -> SUBMIT_FAILED" >&2
    fi
done
echo "Standard v3-arm folds dispatched: ${STD_OK} of 8"

# ── CONDITIONAL EPOCHS-VARIANT ARM ───────────────────────────────────────────────────────
# Only if 16-01's trigger fired AND an independent --cfg job dry-run confirms the override
# actually resolves to 50 -- never dispatch real GPU time on an override that silently did
# not take effect.
if [ "$TRIGGERED" = "true" ]; then
    echo "=== EPOCHS_EXPERIMENT_TRIGGERED=true -- running --cfg job dry-run BEFORE any epochs-variant sbatch call ==="
    module purge
    module load gcc/9.3.0 python/3.11.9
    source "$FOMO_ROOT/fomo_env/bin/activate"
    set -a; source "$FOMO_ROOT/.env"; set +a
    set -f
    DRYRUN_OUT=$(HYDRA_FULL_ERROR=1 asp_finetune_seg task=SEG010_FOMO26_TrigeminalNeuralgia \
        checkpoint_run_id=89708 +model=resenc_unet_b load_checkpoint_name=last.ckpt \
        model.finetune_lr=1e-4 training.epochs=30 training.warmup_epochs=4 \
        training.decoder_warmup_epochs=2 hardware.num_devices=1 hardware.num_workers=8 \
        training.batch_size=8 data.train_split=kfold8_f0_train data.test_split=kfold8_f0_TEST \
        data.fold=0 logger.wandb_logging=false training.epochs=50 --cfg job 2>&1)
    set +f
    echo "$DRYRUN_OUT" > "$FOMO_ROOT/cluster/kfold_cv/t4_epochs50_dryrun.log"
    RESOLVED_EPOCHS=$(printf '%s\n' "$DRYRUN_OUT" | grep -A 60 "^training:" | grep -m1 -E "^\s+epochs:" | grep -oE "[0-9]+" | head -1)
    echo "RESOLVED training.epochs (from --cfg job dry-run, printed BEFORE any epochs-variant sbatch call) = ${RESOLVED_EPOCHS:-UNKNOWN}"
    if [ "${RESOLVED_EPOCHS:-}" = "50" ]; then
        echo "=== dry-run confirmed epochs=50 -- dispatching epochs-variant folds 0,1,2 (ARM=v3ep50) ==="
        EP_OK=0
        for f in 0 1 2; do
            jid=$(ARM=v3ep50 CKPT_SPEC="$CKPT_SPEC" TASK="$TASK" KIND="$KIND" FOLD="$f" KFOLD="$KFOLD" \
                  EXTRA_OVERRIDES="training.epochs=50" PRESERVE_CKPT=1 \
                  sbatch --parsable --exclude="$EXCLUDE_NODES" "$WRAPPER")
            case "${jid:-}" in ''|*[!0-9]*) jid="" ;; esac
            if [ -n "$jid" ]; then
                EP_OK=$((EP_OK + 1))
                echo "arm=v3ep50 fold=${f} job_id=${jid}" >> "$JOBMAP"
                echo "  epochs-variant fold=${f} -> job_id=${jid}"
            else
                echo "arm=v3ep50 fold=${f} job_id=SUBMIT_FAILED" >> "$JOBMAP"
                echo "  epochs-variant fold=${f} -> SUBMIT_FAILED" >&2
            fi
        done
        echo "Epochs-variant folds dispatched: ${EP_OK} of 3"
    else
        echo "MECHANISM LIMITATION: --cfg job dry-run did NOT resolve training.epochs to 50 (got '${RESOLVED_EPOCHS:-UNKNOWN}') -- the override does not take effect the way this CLI shape appends it. NOT dispatching the epochs-variant arm; this is a discovered mechanism limitation, not a silent skip." >&2
        echo "epochs_variant_skipped_reason=dry_run_did_not_resolve_to_50 resolved=${RESOLVED_EPOCHS:-UNKNOWN}" >> "$JOBMAP"
    fi
else
    echo "=== EPOCHS_EXPERIMENT_TRIGGERED=false -- skipping epochs-variant arm entirely (D-06's conditional trigger did not fire) ==="
    echo "epochs_variant_skipped_reason=trigger_false" >> "$JOBMAP"
fi

echo "=== T4_KFOLD_DISPATCH $(date -u +%FT%TZ) ==="
echo "JOBMAP=${JOBMAP}"
cat "$JOBMAP"
