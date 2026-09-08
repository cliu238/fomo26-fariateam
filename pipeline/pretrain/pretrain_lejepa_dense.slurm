#!/bin/bash
#SBATCH --job-name=fomo26-lejepa-dense
#SBATCH --partition=a100,nvl
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=120
#SBATCH --time=2-23:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-dense-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-dense-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Dense LeJEPA-v1 pretrain — Phase 5 Path D first candidate (2026-06-07).
# Config: configs/projects/lejepa/pretrain/lejepa_resenc_b_dense_v1.yaml
# Module: LeJEPASelfSupervisedModule with dense per-location SIGReg term (D-09).
#
# Purpose (D-02 full fidelity): This is the first full-scale Path-D candidate —
# 6M-sample pretrain at full DDP/batch/aug fidelity. It is both a real re-lock
# contender and a clean gold ρ-anchor for the proxy validity dataset.
#
# Dense v1 changes vs v3:
#   (1) lambda_dense=0.5      — additive weight for dense per-location SIGReg term
#   (2) dense_proj_dim=32     — linear 320→32 projector on encoder feature map [320,5,5,5]
#   All v3 params preserved: lamb=0.05, proj_dim=32, strong_augment=True,
#   freeze_decoder=False, aux_recon_weight=0.1, strategy=ddp_find_unused_parameters_true.
#
# Architecture: Geometry-shared (intensity-only) augmentation view pairs for dense path.
#   No spatial transforms in dense views → exact voxel correspondence (D-07).
#   Dense path: encoder[-1] [B,320,5,5,5] → reshape [B*125,320] → dense_projector
#   → SIGReg([2, B*125, 32]) + inv_loss_dense → lambda_dense × dense_term → total_loss.
#
# PREREQUISITE: smoke_lejepa_dense.slurm must PASS (all 5 criteria) before submitting this.
#   Criteria: NaN-free, last.ckpt written, proj_std > 0.05, dense_proj_std > 0.01,
#   no DDP unused-param errors.
#
# Cost: ~36h wall / 4 GPU (same as v3; 2 extra dense encoder forwards add ~10-20% step cost).
#
# Collapse watch (during first ~500 steps):
#   grep "proj_std\|dense_proj_std" $FOMO_ROOT/logs/pretrain-lejepa-dense-<JOBID>.out | tail -20
#   GLOBAL: proj_std should stay > 0.05 (v3 smoke was ~0.45)
#   DENSE:  dense_proj_std should stay > 0.01 (new metric; < 0.01 = dense path collapsed)
#   If dense_proj_std decays to ~0 while proj_std is healthy → reduce lambda_dense (e.g. 0.2).
#
# DRY-RUN FIRST (before submitting):
#   set -a; source $FOMO_ROOT/.env; set +a
#   HYDRA_FULL_ERROR=1 asp_pretrain \
#     --config-name projects/lejepa/pretrain/lejepa_resenc_b_dense_v1 \
#     task=PT902_FOMO300K_HF \
#     hardware.num_devices=4 hardware.num_workers=120 \
#     training.accumulate_grad_batches=8 training.batch_size=4 \
#     logger.wandb_logging=false --cfg job
#   Verify: lightning._lightning_module.lambda_dense: 0.5
#   Verify: lightning._lightning_module.strong_augment: true
#   Verify: lightning.module: LeJEPASelfSupervisedModule (NOT AMAESelfSupervisedModule)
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
  --config-name projects/lejepa/pretrain/lejepa_resenc_b_dense_v1 \
  task=PT902_FOMO300K_HF \
  hardware.num_devices=4 \
  hardware.num_workers=120 \
  training.accumulate_grad_batches=8 \
  training.batch_size=4 \
  logger.wandb_logging=true \
  ${EXTRA_HYDRA_ARGS:-}

# After job completes: sync W&B from login node.
#   ssh dsai "cd $FOMO_ROOT && wandb sync wandb/offline-run-*"
