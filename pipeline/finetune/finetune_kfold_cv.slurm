#!/bin/bash
#SBATCH --job-name=fomo26-kfold-cv
#SBATCH --partition=nvl,a100
#SBATCH --account=<cluster-user> # 7/1 quarterly reset refreshed <cluster-user>
                                       # (deliberately NO Quality-of-Service directive — normal scheduling handles GPU under the 18-cap)
#SBATCH --exclude=n02,n03,n06          # n02+n06 bad GPU-init (n02 killed all 20 kfold jobs 2026-07-22: "No CUDA GPUs available", ~20s death, exit 0); n03 slow node
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11             # a100: 11 CPU/GPU x 1 GPU (DefCpuPerGPU=11); nvl has 31 (fine)
#SBATCH --mem=128G                     # 64G host-RAM OOM-killed all 5 T4 SEG010 + 1 T2 SEG009 folds (2026-07-23, SLURM OUT_OF_MEMORY): seg dataloader (8 workers, full-res volumes) exceeds 64G. cls fits fine; 128G covers seg (matches low-shot seg wrapper).
#SBATCH --time=4:00:00                 # covers T4's ~153min worst case (Phase-3 single-split reference) with ample margin
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/kfold-cv-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/kfold-cv-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 — an earlier task: k-fold CV per-task head diagnostic.
#
# ONE generalized wrapper drives ALL 4 tasks x ~5 folds (cls OR seg) with the
# IDENTICAL locked submission recipe for that task — ONLY the train/val/test
# partition (kfold5_f${FOLD}_*) differs. Requires TASK / KIND / FOLD env vars.
#
# PAPER-TRACK / DIAGNOSTIC ONLY: v3=89708 submission stem is loaded READ-ONLY
# (checkpoint_run_id=89708); no fold head is ever written back into any
# submission path. No CV fold head is ever submitted.
#
# USAGE (driven by dispatch_kfold_cv.sh — do NOT hardcode task/kind/fold):
#   TASK=CLS002_FOMO26_Infarct              KIND=cls FOLD=0 sbatch cluster/slurm/finetune_kfold_cv.slurm
#   TASK=SEG009_FOMO26_Meningioma            KIND=seg FOLD=0 sbatch cluster/slurm/finetune_kfold_cv.slurm
#   TASK=SEG010_FOMO26_TrigeminalNeuralgia   KIND=seg FOLD=0 sbatch cluster/slurm/finetune_kfold_cv.slurm
#   TASK=CLS003_FOMO26_Polymicrogyria        KIND=cls FOLD=0 sbatch cluster/slurm/finetune_kfold_cv.slurm
#
# LOCKED RECIPE (identical to the submission heads; only split/fold differs;
# training.seed is intentionally NOT set — the original locked scripts never
# set it either, default ${random:0,1000000}):
#   cls: asp_finetune_cls task=${TASK} checkpoint_run_id=89708 +model=resenc_unet_b_clsreg
#        load_checkpoint_name=last.ckpt model.finetune_lr=1e-4 training.epochs=30
#        training.warmup_epochs=4 hardware.num_devices=1 hardware.num_workers=8
#        training.batch_size=8 logger.wandb_logging=false
#   seg: asp_finetune_seg task=${TASK} checkpoint_run_id=89708 +model=resenc_unet_b
#        load_checkpoint_name=last.ckpt model.finetune_lr=1e-4 training.epochs=30
#        training.warmup_epochs=4 training.decoder_warmup_epochs=2
#        hardware.num_devices=1 hardware.num_workers=8 training.batch_size=8
#        logger.wandb_logging=false
#   both: data.train_split=kfold5_f${FOLD}_train data.test_split=kfold5_f${FOLD}_TEST
#         data.fold=0  (the custom train file has exactly ONE {"train","val"} entry,
#         so data.fold=0 always selects it regardless of which CV fold this is)
#
# SCRATCH IS 97% FULL: after extracting this fold's metric JSON, this wrapper
# deletes <run_dir>/checkpoints (best.ckpt+last.ckpt, ~1-2GB) — keeping only
# the tiny predictions/+hydra/ subdirs.
# ─────────────────────────────────────────────────────────────────────────────

# ─── Require TASK / KIND / FOLD — error out (non-zero exit) if any is unset ──
if [ -z "${TASK:-}" ]; then
    echo "ERROR: TASK is not set (expected e.g. CLS002_FOMO26_Infarct)."
    echo "Dispatch via dispatch_kfold_cv.sh."
    exit 1
fi
if [ -z "${KIND:-}" ]; then
    echo "ERROR: KIND is not set (expected 'cls' or 'seg')."
    exit 1
fi
if [ "$KIND" != "cls" ] && [ "$KIND" != "seg" ]; then
    echo "ERROR: KIND='${KIND}' invalid — must be exactly 'cls' or 'seg'."
    exit 1
fi
if [ -z "${FOLD:-}" ]; then
    echo "ERROR: FOLD is not set (expected an integer fold index)."
    exit 1
fi

echo "TASK=${TASK}  KIND=${KIND}  FOLD=${FOLD}"

# ─── n_modalities / n_classes per TASK (needed by the offline cls script; ────
#     seg fg-class list is informational only, documented here for reference) ─
case "$TASK" in
    CLS002_FOMO26_Infarct)
        N_MODALITIES=3
        N_CLASSES=2
        ;;
    CLS003_FOMO26_Polymicrogyria)
        N_MODALITIES=1
        N_CLASSES=2
        ;;
    SEG009_FOMO26_Meningioma)
        FG_CLASSES="1"
        ;;
    SEG010_FOMO26_TrigeminalNeuralgia)
        FG_CLASSES="1 2"
        ;;
    *)
        echo "ERROR: TASK='${TASK}' not recognized (expected one of CLS002_FOMO26_Infarct, "
        echo "  CLS003_FOMO26_Polymicrogyria, SEG009_FOMO26_Meningioma, SEG010_FOMO26_TrigeminalNeuralgia)."
        exit 1
        ;;
esac

module purge
module load gcc/9.3.0 python/3.11.9   # GPU-node modules OK (the module bug is CPU-partition-only)

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate

# Source .env (asparagus load_dotenv() also does this; explicit for SLURM reliability)
set -a
source $FOMO_ROOT/.env
set +a

# MANDATORY: DSAI compute nodes block outbound HTTP to api.wandb.ai
export WANDB_MODE=offline

# Scheduling / memory hardening
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Workarounds (asparagus/docs/common_issues.md:1-21)
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export NUMEXPR_MAX_THREADS=8

mkdir -p $FOMO_ROOT/logs
cd $FOMO_ROOT

echo "=== k-fold CV finetune: task=${TASK} kind=${KIND} fold=${FOLD} ==="

if [ "$KIND" = "cls" ]; then
    HYDRA_FULL_ERROR=1 asp_finetune_cls \
        task=${TASK} \
        checkpoint_run_id=89708 \
        +model=resenc_unet_b_clsreg \
        load_checkpoint_name=last.ckpt \
        model.finetune_lr=1e-4 \
        training.epochs=30 \
        training.warmup_epochs=4 \
        hardware.num_devices=1 \
        hardware.num_workers=8 \
        training.batch_size=8 \
        data.train_split=kfold5_f${FOLD}_train \
        data.test_split=kfold5_f${FOLD}_TEST \
        data.fold=0 \
        logger.wandb_logging=false
else
    HYDRA_FULL_ERROR=1 asp_finetune_seg \
        task=${TASK} \
        checkpoint_run_id=89708 \
        +model=resenc_unet_b \
        load_checkpoint_name=last.ckpt \
        model.finetune_lr=1e-4 \
        training.epochs=30 \
        training.warmup_epochs=4 \
        training.decoder_warmup_epochs=2 \
        hardware.num_devices=1 \
        hardware.num_workers=8 \
        training.batch_size=8 \
        data.train_split=kfold5_f${FOLD}_train \
        data.test_split=kfold5_f${FOLD}_TEST \
        data.fold=0 \
        logger.wandb_logging=false
fi

echo ""

# ─── Locate this fold's result deterministically (fold# embedded in the test- ──
#     split name -> no cross-fold ambiguity, unlike the 3-arm token problem) ──
BEST_JSON=$(find $ASPARAGUS_MODELS -path "*${TASK}*kfold5_f${FOLD}_TEST*best.json" 2>/dev/null | sort | tail -1)

if [ -z "$BEST_JSON" ]; then
    echo "WARNING: no best.json found for task=${TASK} fold=${FOLD} — finetune may have failed."
    echo "DONE task=${TASK} kind=${KIND} fold=${FOLD} run_dir=NOT_FOUND"
    exit 0
fi

RUN_DIR=$(dirname $(dirname "$BEST_JSON"))
echo "BEST_JSON=${BEST_JSON}"
echo "RUN_DIR=${RUN_DIR}"

mkdir -p $FOMO_ROOT/cluster/kfold_cv/results

if [ "$KIND" = "cls" ]; then
    python3 $FOMO_ROOT/cluster/kfold_cv/cls_offline_auroc_infer.py \
        --checkpoint "${RUN_DIR}/checkpoints/best.ckpt" \
        --test-json "$ASPARAGUS_DATA/${TASK}/kfold5_f${FOLD}_TEST.json" \
        --n-modalities ${N_MODALITIES} \
        --n-classes ${N_CLASSES} \
        --task-name ${TASK} \
        --output "$FOMO_ROOT/cluster/kfold_cv/results/${TASK}_fold${FOLD}_probs.json"
else
    cp "$BEST_JSON" "$FOMO_ROOT/cluster/kfold_cv/results/${TASK}_fold${FOLD}_best.json"
    echo "Copied seg best.json to $FOMO_ROOT/cluster/kfold_cv/results/${TASK}_fold${FOLD}_best.json"
fi

# ─── Scratch cleanup (97%-full pool): drop this fold's checkpoints (~1-2GB) ──
#     Keep only the tiny predictions/+hydra/ subdirs.
rm -rf "$RUN_DIR/checkpoints"
echo "Cleaned up checkpoints at: $RUN_DIR/checkpoints"

echo "DONE task=${TASK} kind=${KIND} fold=${FOLD} run_dir=${RUN_DIR}"
