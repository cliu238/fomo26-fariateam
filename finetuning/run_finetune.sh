#!/bin/bash
# Finetune the pretrained encoder on one FOMO26 task.
#
# One recipe is shared by every task; only the entry point, the dataset, the head type and the
# epoch budget differ. The shared settings are NOT defaults — two of them matter a lot:
#
#   model.finetune_lr=1e-4    The framework default is 1e-3, which destroys the pretrained
#                             encoder: with 1e-3 a pretrained and a randomly initialised
#                             encoder finish in the same place, so any pretraining comparison
#                             run at that learning rate measures nothing.
#   training.epochs=30        The finetuning sets are small (21-494 subjects). At 100 epochs
#                             they overfit; 30 epochs with 4 warm-up epochs was stable across
#                             all five tasks. Task 3 is the exception at 50 epochs.
#
# Usage:
#   ./run_finetune.sh <task> [extra hydra overrides...]
#   task in {t1, t2, t3, t4, t5}
#
#   CKPT_RUN_ID=<pretrain run id> ./run_finetune.sh t3
#   CKPT_PATH=/path/to/pretrained.ckpt ./run_finetune.sh t3
#
# Task 1 is an ensemble of 6 seeds; run it once per seed:
#   for s in 0 1 2 3 4 5; do SEED=$s CKPT_PATH=/path/to/pretrained.ckpt ./run_finetune.sh t1; done
#
# Task 4 ships a 3-member ensemble drawn from an 8-fold cross-validation family; build the
# splits first with data/build_kfold_splits.py, then run one job per fold:
#   for f in 0 1 2 3 4 5 6 7; do FOLD=$f ./run_finetune.sh t4; done
set -euo pipefail

TASK_KEY="${1:?usage: run_finetune.sh {t1|t2|t3|t4|t5} [hydra overrides...]}"
shift || true

# ─── the pretrained encoder ──────────────────────────────────────────────────
# Prefer CKPT_PATH: the framework strips checkpoint_run_id from the generated run-directory
# name, so a run started that way does not record which encoder it came from. A path is kept
# in the run directory and stays auditable afterwards.
if [ -n "${CKPT_PATH:-}" ]; then
    CKPT_SPEC="checkpoint_path=${CKPT_PATH}"
    LOAD_CKPT_ARG=""
elif [ -n "${CKPT_RUN_ID:-}" ]; then
    CKPT_SPEC="checkpoint_run_id=${CKPT_RUN_ID}"
    LOAD_CKPT_ARG="load_checkpoint_name=last.ckpt"
else
    echo "ERROR: set CKPT_PATH=/path/to/pretrained.ckpt or CKPT_RUN_ID=<run id>" >&2
    exit 1
fi

SEED="${SEED:-42}"
FOLD="${FOLD:-}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-8}"          # keep <= allocated CPUs
export WANDB_MODE="${WANDB_MODE:-offline}"
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1

TRAIN_SPLIT="split_80_10_10"
TEST_SPLIT="TEST_80_10_10"
EXTRA=()

case "${TASK_KEY}" in
  t1)  # infarct classification. Two things define this arm:
       #  - the dataset is materialized at 2.0 mm isotropic (data/CLS102_FOMO26_Infarct2mm.py),
       #    so the fixed-voxel centre crop covers a fixed anatomical box for every subject;
       #  - late fusion: each input sequence goes through the SAME single-channel encoder and
       #    the pooled features are fused before the head. The pretrained encoder has a
       #    1-channel stem, so under early fusion the first layer would have to change shape
       #    and could not receive the pretrained weights at all.
       ENTRY=asp_finetune_cls
       DATASET=CLS102_FOMO26_Infarct2mm
       MODEL=resenc_unet_b_clsreg
       EPOCHS=30
       EXTRA+=("+model._cls_net.late_fusion=true" "training.seed=${SEED}")
       ;;
  t2)  # meningioma segmentation, on the 1.0 mm isotropic materialization
       ENTRY=asp_finetune_seg
       DATASET=SEG009i_FOMO26_Meningioma_ISO
       MODEL=resenc_unet_b            # NOT the clsreg variant: that one leaves the
                                      # segmentation head unset and silently trains nothing
       EPOCHS=30
       EXTRA+=("training.decoder_warmup_epochs=2")
       ;;
  t3)  # brain-age regression
       ENTRY=asp_finetune_reg
       DATASET=REGR002_FOMO26_BrainAge
       MODEL=resenc_unet_b_clsreg     # the regression head reuses the clsreg network
       EPOCHS=50
       EXTRA+=("training.seed=${SEED}")
       ;;
  t4)  # trigeminal nerve/vessel segmentation
       ENTRY=asp_finetune_seg
       DATASET=SEG010_FOMO26_TrigeminalNeuralgia
       MODEL=resenc_unet_b
       EPOCHS=30
       EXTRA+=("training.decoder_warmup_epochs=2")
       if [ -n "${FOLD}" ]; then
           # 8-fold cross-validation over all 40 subjects, so every subject trains in 7 of 8
           # folds instead of the 32/40 a single split gives.
           TRAIN_SPLIT="kfold8_f${FOLD}_train"
           TEST_SPLIT="kfold8_f${FOLD}_TEST"
       fi
       ;;
  t5)  # polymicrogyria classification.
       # NOTE: this finetuned head is NOT what we shipped. It reached a near-perfect internal
       # metric and then scored at chance on the hidden validation set, because acquisition
       # geometry recorded in the image header alone predicts this label on the released
       # subjects. The shipped Task-5 model is a frozen-encoder logistic probe on a fixed
       # anatomical box instead - see inference/t5_probe_feed.py and tools/fit_t5_probe_head.py.
       ENTRY=asp_finetune_cls
       DATASET=CLS003_FOMO26_Polymicrogyria
       MODEL=resenc_unet_b_clsreg
       EPOCHS=30
       EXTRA+=("training.seed=${SEED}")
       ;;
  *) echo "ERROR: unknown task '${TASK_KEY}' (expected t1|t2|t3|t4|t5)" >&2; exit 1 ;;
esac

echo "task=${DATASET} entry=${ENTRY} model=${MODEL} epochs=${EPOCHS} split=${TRAIN_SPLIT}"

set -f    # override values contain '=' and '/'; never let the shell glob them
HYDRA_FULL_ERROR=1 "${ENTRY}" \
    task="${DATASET}" \
    ${CKPT_SPEC} \
    +model="${MODEL}" \
    ${LOAD_CKPT_ARG} \
    model.finetune_lr=1e-4 \
    training.epochs="${EPOCHS}" \
    training.warmup_epochs=4 \
    training.batch_size="${BATCH_SIZE}" \
    hardware.num_devices=1 \
    hardware.num_workers="${NUM_WORKERS}" \
    data.train_split="${TRAIN_SPLIT}" \
    data.test_split="${TEST_SPLIT}" \
    data.fold=0 \
    logger.wandb_logging=false \
    "${EXTRA[@]}" \
    "$@"
set +f
