#!/bin/bash
#SBATCH --job-name=fomo26-kfold-multiarm
#SBATCH --partition=nvl,a100,h100
#SBATCH --account=<cluster-user>
#SBATCH --exclude=n02,n03,n06,n07,n08,n09,n14 # n02/n06/n07/n08/n09/n14 dead GPU-init; n03 slow
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=128G                     # seg dataloader (8 workers, full-res) needs it (64G host-OOM'd seg, 2026-07-23)
#SBATCH --time=4:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/kfold-ma-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/kfold-ma-%j.err
# ─────────────────────────────────────────────────────────────────────────────
# MULTI-ARM k-fold CV finetune: the comprehensive
# encoder comparison the v3-lock needs — ALL candidate arms × official
# T1/T2/T4/T5, K-fold CV (every subject held out once, pooled over the FULL
# official set → real signal on the tiny official data; full finetune, NOT a
# probe; K folds give per-fold variance for a Welch test vs v3).
#
# Generalizes finetune_kfold_cv.slurm with ARM + CKPT_SPEC (like the T3 3-arm
# wrapper). Only the checkpoint differs across arms; recipe is the locked
# submission recipe per task.
#
# Requires: ARM, CKPT_SPEC, TASK, KIND (cls|seg), FOLD.  Optional: KFOLD (default 8).
#   ARM=v3   CKPT_SPEC="checkpoint_run_id=89708"  TASK=CLS002_FOMO26_Infarct KIND=cls FOLD=0 sbatch ...
#   ARM=R0   CKPT_SPEC="checkpoint_run_id=517521" TASK=SEG010_FOMO26_TrigeminalNeuralgia KIND=seg FOLD=3 sbatch ...
#   ARM=densev1 CKPT_SPEC="checkpoint_path=/.../cand_densev1.ckpt" TASK=... KIND=... FOLD=... sbatch ...
#
# PAPER-TRACK / EVAL-ONLY: v3=89708 submission stem + 7 .sif UNTOUCHED (read-only
# checkpoint load). NO fold head is ever submitted.
# ─────────────────────────────────────────────────────────────────────────────
KFOLD="${KFOLD:-8}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-}"   # optional passthrough hydra override string, empty by default
KEEP_CKPT="${KEEP_CKPT:-0}"   # opt-in only; default 0 = today's destructive space-saving behavior
                              # UNCHANGED (the guarded `rm -rf` below still runs by default). Set
                              # KEEP_CKPT=1 to skip that deletion and leave the checkpoint in place
                              # under $RUN_DIR/checkpoints when a later measurement will need the
                              # model itself. Do not flip this default -- /scratch is 97-98% full.
PRESERVE_CKPT="${PRESERVE_CKPT:-0}" # opt-in only; default 0 = no extra copy (an earlier task
                              # Task 3a). Set PRESERVE_CKPT=1 to copy best.ckpt to a NEW stable path
                              # ($FOMO_ROOT/cluster/kfold_cv/results_multiarm_ckpts/${ARM}__${TASK}_
                              # fold${FOLD}_best.ckpt) BEFORE the KEEP_CKPT-gated deletion below runs.
                              # Unlike KEEP_CKPT (skip the deletion IN PLACE), PRESERVE_CKPT does not
                              # change whether $RUN_DIR/checkpoints is deleted -- it only saves a
                              # second, stably-named copy first. The two flags are independent and
                              # may be combined; both default to 0, so behavior with neither set is
                              # byte-identical to today.
for v in ARM CKPT_SPEC TASK KIND FOLD; do
    if [ -z "$(eval echo \"\${$v:-}\")" ]; then echo "ERROR: $v is not set."; exit 1; fi
done
case "$ARM" in ""|*[!A-Za-z0-9_]*) echo "ERROR: ARM='$ARM' must be [A-Za-z0-9_]."; exit 1 ;; esac
if [ "$KIND" != "cls" ] && [ "$KIND" != "seg" ]; then echo "ERROR: KIND must be cls|seg."; exit 1; fi

# load_checkpoint_name=last.ckpt ONLY for checkpoint_run_id arms (never checkpoint_path)
LOAD_CKPT_ARG=""
if [[ "$CKPT_SPEC" == checkpoint_run_id=* ]]; then LOAD_CKPT_ARG="load_checkpoint_name=last.ckpt"; fi
echo "ARM=${ARM} TASK=${TASK} KIND=${KIND} FOLD=${FOLD} KFOLD=${KFOLD} CKPT_SPEC=${CKPT_SPEC}"

case "$TASK" in
    CLS002_FOMO26_Infarct)            N_MODALITIES=3; N_CLASSES=2 ;;
    CLS003_FOMO26_Polymicrogyria)     N_MODALITIES=1; N_CLASSES=2 ;;
    SEG009_FOMO26_Meningioma)         FG_CLASSES="1" ;;
    SEG009i_FOMO26_Meningioma_ISO)       FG_CLASSES="1" ;;
    SEG010_FOMO26_TrigeminalNeuralgia) FG_CLASSES="1 2" ;;
    *) echo "ERROR: TASK='${TASK}' not recognized."; exit 1 ;;
esac

module purge
module load gcc/9.3.0 python/3.11.9
FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate
set -a; source $FOMO_ROOT/.env; set +a
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export NUMEXPR_MAX_THREADS=8
mkdir -p $FOMO_ROOT/logs $FOMO_ROOT/cluster/kfold_cv/results_multiarm
cd $FOMO_ROOT

# PRE-FLIGHT: gate on TORCH, not nvidia-smi -- nvidia-smi reports a healthy GPU on the dead
# nodes (n02/n06/n07/n08/n09/n14) while torch correctly raises (memory:
# dsai-dead-gpu-nodes-exclude-gotcha). Mirrors the T1 arm-E preflight pattern. Exit 42 = unusable
# node, distinct from a real training failure.
python3 - <<'PYEOF'
import sys, torch
if not torch.cuda.is_available():
    print("PREFLIGHT: torch.cuda.is_available() is False -- dead GPU node.", file=sys.stderr)
    sys.exit(42)
free, total = torch.cuda.mem_get_info()
print(f"PREFLIGHT: torch sees {torch.cuda.get_device_name(0)}  free={free/2**20:.0f} MiB  total={total/2**20:.0f} MiB")
try:
    x = torch.zeros(int(2e9 // 4), device="cuda")
    del x
    torch.cuda.empty_cache()
except Exception as e:
    print(f"PREFLIGHT: could not allocate ~2GiB on the device: {e}", file=sys.stderr)
    sys.exit(42)
if free / 2**20 < 60000:
    print(f"PREFLIGHT: only {free/2**20:.0f} MiB free, floor is 60000 MiB.", file=sys.stderr)
    sys.exit(42)
print("PREFLIGHT OK")
PYEOF
PREFLIGHT_RC=$?
if [ "$PREFLIGHT_RC" -ne 0 ]; then
    echo "PREFLIGHT FAILED rc=${PREFLIGHT_RC} on $(hostname) for arm=${ARM} task=${TASK} fold=${FOLD} -- exiting without running finetune"
    exit $PREFLIGHT_RC
fi

TR="kfold${KFOLD}_f${FOLD}_train"
TE="kfold${KFOLD}_f${FOLD}_TEST"
echo "=== multi-arm k-fold: arm=${ARM} task=${TASK} kind=${KIND} fold=${FOLD} split=${TR}/${TE} ==="

# ── WHY hydra.run.dir IS OVERRIDDEN (see t1_armF_multistage.slurm:74-107 for the full derivation) ──
# configs/core/base.yaml:34 embeds the ENTIRE CLI override string into ONE path component
# (leaf=${hydra:job.config_name}__clargs=${hydra.job.override_dirname}). The kfold override string
# (data.fold=..., data.train_split=kfold8_f*_train, data.test_split=kfold8_f*_TEST, ...) pushed that
# component well past the 255-byte filesystem limit -> OSError: [Errno 36] File name too long
# (jobs 2018795-2018802). The fix replaces the clargs blob with a short literal leaf
# (t2kfold_${ARM}_fold${FOLD}) while keeping every other Hydra key as a literal ${...} so OmegaConf
# still resolves it; ARM and FOLD are plain bash vars, substituted now, so no two arms/folds collide.
# TWO measured failure modes if the quoting is "simplified": (1) Errno 36 path-too-long if the leaf
# is not shortened; (2) hydra.errors.OverrideParseException: mismatched input '=' expecting <EOF> if
# the value reaches Hydra unquoted (it is full of literal '=' characters). Hence
# "hydra.run.dir='$RUNDIR_TMPL'" -- single quotes inside double quotes: bash strips the outer double
# quotes and expands $RUNDIR_TMPL but leaves the inner single quotes + every ${...} untouched.
RUNDIR_TMPL="\${oc.env:ASPARAGUS_MODELS}/\${task}/\${model.net}__\${model.dimensions}/script=\${hydra:job.name}/root=\${root}__stem=\${stem}/leaf=t2kfold_${ARM}_fold${FOLD}/\${data.train_split}__fold=\${data.fold}/run_id=\${run_id}"

if [ "$KIND" = "cls" ]; then
    set -f
    HYDRA_FULL_ERROR=1 asp_finetune_cls \
        task=${TASK} ${CKPT_SPEC} +model=resenc_unet_b_clsreg ${LOAD_CKPT_ARG} \
        model.finetune_lr=1e-4 training.epochs=30 training.warmup_epochs=4 \
        hardware.num_devices=1 hardware.num_workers=8 training.batch_size=8 \
        data.train_split=${TR} data.test_split=${TE} data.fold=0 logger.wandb_logging=false ${EXTRA_OVERRIDES} \
        "hydra.run.dir='$RUNDIR_TMPL'"
RC=$?
    set +f
else
    set -f
    HYDRA_FULL_ERROR=1 asp_finetune_seg \
        task=${TASK} ${CKPT_SPEC} +model=resenc_unet_b ${LOAD_CKPT_ARG} \
        model.finetune_lr=1e-4 training.epochs=30 training.warmup_epochs=4 \
        training.decoder_warmup_epochs=2 \
        hardware.num_devices=1 hardware.num_workers=8 training.batch_size=8 \
        data.train_split=${TR} data.test_split=${TE} data.fold=0 logger.wandb_logging=false ${EXTRA_OVERRIDES} \
        "hydra.run.dir='$RUNDIR_TMPL'"
RC=$?
    set +f
fi

echo ""
# ── ARM-SPECIFIC locate (CRITICAL FIX) ──────────────────────────────────────
# BUG (found 2026-07-24): `find ... "*${TASK}*${TE}*best.json" | sort | tail -1`
# is ARM-BLIND — when 9 arms run the SAME task+fold, they all resolve to whichever
# run-dir sorts last, so every arm read/copied ANOTHER arm's best.json (seg = 8
# identical Dice) and the subsequent `rm -rf $RUN_DIR/checkpoints` deleted a
# DIFFERENT arm's checkpoints. FIX: locate by THIS job's OWN asparagus run_id
# (printed as ###RUN-ID=<n>### to this job's own stdout log) — globally unique.
FTRUN=$(grep -oE '###RUN-ID=[0-9]+###' $FOMO_ROOT/logs/kfold-ma-${SLURM_JOB_ID}.out 2>/dev/null | grep -oE '[0-9]+' | head -1)
if [ -z "$FTRUN" ]; then
    echo "WARNING: could not read own ###RUN-ID### for arm=${ARM} task=${TASK} fold=${FOLD} — finetune may have failed before printing it."
    if [ "$RC" -eq 0 ]; then RC=1; fi
fi
BEST_JSON=""
if [ -n "$FTRUN" ]; then
    BEST_JSON=$(find $ASPARAGUS_MODELS -path "*${TASK}*run_id=${FTRUN}/*${TE}*best.json" 2>/dev/null | head -1)
    if [ -z "$BEST_JSON" ]; then
        echo "WARNING: no best.json under own run_id=${FTRUN} for arm=${ARM} task=${TASK} fold=${FOLD}."
        if [ "$RC" -eq 0 ]; then RC=1; fi
    fi
fi

if [ -n "$BEST_JSON" ]; then
    RUN_DIR=$(dirname $(dirname "$BEST_JSON"))   # now unambiguously THIS job's own run dir
    echo "BEST_JSON=${BEST_JSON}"
    OUT_PREFIX=$FOMO_ROOT/cluster/kfold_cv/results_multiarm/${ARM}__${TASK}_fold${FOLD}

    if [ "$KIND" = "cls" ]; then
        python3 $FOMO_ROOT/cluster/kfold_cv/cls_offline_auroc_infer.py \
            --checkpoint "${RUN_DIR}/checkpoints/best.ckpt" \
            --test-json "$ASPARAGUS_DATA/${TASK}/${TE}.json" \
            --n-modalities ${N_MODALITIES} --n-classes ${N_CLASSES} \
            --task-name ${TASK} --output "${OUT_PREFIX}_probs.json"
        FINAL_ARTIFACT="${OUT_PREFIX}_probs.json"
    else
        cp "$BEST_JSON" "${OUT_PREFIX}_best.json"
        echo "Copied seg best.json to ${OUT_PREFIX}_best.json"
        FINAL_ARTIFACT="${OUT_PREFIX}_best.json"
    fi

    # WARNING: deleting checkpoints here silently forecloses every later metric that needs the
    # MODEL itself, not just the metrics JSON already copied above -- NSD, surface distance,
    # connected-component census, calibration, and ensembling all require the checkpoint, not
    # best.json. (Verified 2026-08-06: this line's own unconditional default already deleted all
    # 16 arm-B/v3-baseline kfold8 checkpoints for T2, foreclosing exactly this class of follow-up
    # measurement -- see docs/gate_g2_t2_metric_forensics_20260804.md and an earlier task.)
    # Set KEEP_CKPT=1 to opt OUT of this deletion when a future measurement will need the model
    # again. Default stays destructive (KEEP_CKPT unset/0 deletes, matching today's behavior)
    # because /scratch is 97-98% full and most callers (large multi-arm sweeps) cannot afford to
    # keep every fold's checkpoint -- do not flip this default.
    # PRESERVE_CKPT -- copy best.ckpt to a stable, predictable path
    # BEFORE the KEEP_CKPT-gated deletion decision below. Runs regardless of KEEP_CKPT; the
    # preserved copy is a SEPARATE file, so deleting the original run dir's checkpoints afterward
    # (when KEEP_CKPT is unset/0) is still safe and still reclaims the space. A missing source
    # checkpoint is a loud WARNING + RC=1, never a silent no-op (memory:
    # a-gate-that-cannot-fail-is-not-a-gate).
    if [ "$PRESERVE_CKPT" = "1" ]; then
        SRC_CKPT="${RUN_DIR}/checkpoints/best.ckpt"
        if [ -f "$SRC_CKPT" ]; then
            mkdir -p "$FOMO_ROOT/cluster/kfold_cv/results_multiarm_ckpts"
            DEST_CKPT="$FOMO_ROOT/cluster/kfold_cv/results_multiarm_ckpts/${ARM}__${TASK}_fold${FOLD}_best.ckpt"
            cp "$SRC_CKPT" "$DEST_CKPT"
            echo "PRESERVED_CKPT=${DEST_CKPT}"
        else
            echo "WARNING: PRESERVE_CKPT=1 but ${SRC_CKPT} does not exist" >&2
            if [ "$RC" -eq 0 ]; then RC=1; fi
        fi
    fi

    if [ "$KEEP_CKPT" = "1" ]; then
        echo "KEEP_CKPT=1 -- PRESERVING checkpoints in place at ${RUN_DIR}/checkpoints (rm -rf skipped)"
    else
        echo "KEEP_CKPT unset/0 (default) -- DELETING checkpoints at ${RUN_DIR}/checkpoints (space-saving default; see comment above for what this forecloses)"
        rm -rf "$RUN_DIR/checkpoints"
    fi
    echo "DONE arm=${ARM} task=${TASK} kind=${KIND} fold=${FOLD} run_dir=${RUN_DIR}"

    # FINAL ARTIFACT ASSERTION -- rc 0 with nothing on disk is the documented exit-0-masked failure
    # Never let sacct report COMPLETED for that.
    if [ ! -f "$FINAL_ARTIFACT" ]; then
        echo "FAILURE: expected predictions artifact missing on disk: ${FINAL_ARTIFACT}"
        RC=1
    fi
else
    echo "DONE arm=${ARM} task=${TASK} kind=${KIND} fold=${FOLD} run_dir=NOT_FOUND"
fi

exit $RC
