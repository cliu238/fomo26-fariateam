#!/bin/bash
#SBATCH --job-name=fomo26-lejepa-v3
#SBATCH --partition=nvl
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=120
#SBATCH --time=2-23:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-v3-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-v3-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 LeJEPA-v3 pretrain — post-lock paper-track sidecar (2026-05-31).
# Config: configs/projects/lejepa/pretrain/lejepa_resenc_b_v3.yaml
# Module: LeJEPASelfSupervisedModule with v3 flags enabled.
#
# v3 changes vs v1:
#   (1) strong_augment=True     — per-view sub-crop [0.4,0.8] + 3D rotate ±10° +
#                                  gamma + wider intensity. Replaces v1's weak augs
#                                  (50% identity-crop) that saturated inv_loss at 0.0013.
#   (2) freeze_decoder=False    — decoder is trained (no longer random at end-of-pretrain).
#   (3) aux_recon_weight=0.1    — MSE(decoder(view_0), view_0) × 0.1 added to loss.
#
# Cost: ~10-20% slower per step (3D rotation grid_sample + decoder forward).
# Expected wall time: ~85h vs v1's 71h → MAY hit 3-day wall before max_samples.
# That's OK — last.ckpt is saved at each epoch (asparagus-pretrain-no-save-last fix).
#
# RUNS POST-LOCK: this is a sidecar research run. Result becomes a paper-track
# finding regardless of outcome:
#   - If v3 ties or beats R0 on SC5 → "LeJEPA + aux-recon hybrid achieves AMAES-level"
#   - If v3 still loses          → "decoder-freeze is the binding limitation; aux-recon insufficient"
#
# DRY-RUN FIRST:
#   set -a; source $FOMO_ROOT/.env; set +a
#   HYDRA_FULL_ERROR=1 asp_pretrain \
#     --config-name projects/lejepa/pretrain/lejepa_resenc_b_v3 \
#     task=PT902_FOMO300K_HF \
#     hardware.num_devices=4 hardware.num_workers=120 \
#     training.accumulate_grad_batches=8 training.batch_size=4 \
#     logger.wandb_logging=false --cfg job
#   Verify: strong_augment=true, freeze_decoder=false, aux_recon_weight=0.1
#
# RESUME a crashed run: sbatch this script + append run_id=<id> to the asp_pretrain command.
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

cd $FOMO_ROOT

HYDRA_FULL_ERROR=1 asp_pretrain \
  --config-name projects/lejepa/pretrain/lejepa_resenc_b_v3 \
  task=PT902_FOMO300K_HF \
  hardware.num_devices=4 \
  hardware.num_workers=120 \
  training.accumulate_grad_batches=8 \
  training.batch_size=4 \
  logger.wandb_logging=true \
  ${EXTRA_HYDRA_ARGS:-}

# After job completes: sync W&B from login node.
#   ssh dsai "cd $FOMO_ROOT && wandb sync wandb/offline-run-*"
