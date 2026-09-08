#!/bin/bash
# OPTIONAL BACKGROUND — Run ONLY on spare/backfill compute.
# LeJEPA (pretrain_lejepa.slurm) and R0 evaluations take GPU priority.
# Submit ONLY after confirming: squeue -u cliu238 | grep -c RUNNING shows < 4 running GPU jobs.
# Backfill estimate: sbatch --test-only pretrain_r1.slurm
# See CONVENTIONS.md §"Backfill-friendly submission under depleted fair-share"

#SBATCH --job-name=fomo26-r1-12m
#SBATCH --partition=nvl
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>           # PI account (NO `_gpu` suffix — verified via sacctmgr 2026-05-24; QOS=qos_gpu is what allows the GPU partition)
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=120        # 30 CPU/GPU × 4 GPUs = 120 (nvl partition DefCpuPerGPU=30; sbatch rejects 124 with "Requested node configuration is not available" even though MaxCPUsPerNode=124)
#SBATCH --time=2-23:00:00          # 3-day max; 1h buffer below cap
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/r1-12m-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/r1-12m-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 R1 pretrain: resenc_12m_amaes (AMAES, 12M samples) on FOMO300K (--unzip_only)
#
# PURPOSE: Larger training-budget check (12M vs R0's 6M samples).
# Cheap AMAES-floor insurance on backfill/nvl compute.
# Never competing with LeJEPA/R0. See an internal record §"R2/R1 disposition".
#
# WHY nvl (NOT a100):
#   --unzip_only gzip decompression is CPU-bound per sample.
#   a100 has only 11 CPU/GPU → dataloader starvation → GPU sits idle.
#   h100/nvl has 31 CPU/GPU × 4 = 124 CPUs → sufficient for num_workers=120.
#
# global_batch_size = batch_size(8) × num_devices(4) × accumulate_grad_batches(4) = 128
# This matches the reference config (1node8gpus: 8×8×1×2=128) for reproducible comparison.
#
# "12M" IN CONFIG NAME = 12 million training samples, NOT model parameters.
# Empirical backbone param count ≈ 90M encoder / 102M full model (resenc_unet.py:141-142).
#
# DRY-RUN FIRST: Before submitting this job, run the dry-run interactively:
#   source $FOMO_ROOT/fomo_env/bin/activate
#   set -a; source $FOMO_ROOT/.env; set +a
#   HYDRA_FULL_ERROR=1 asp_pretrain \
#     --config-name projects/datapaper/pretrain/resenc_12m_amaes \
#     --cfg job \
#     task=PT902_FOMO300K_HF \
#     hardware.num_devices=4 hardware.num_workers=120 \
#     training.accumulate_grad_batches=4 training.batch_size=8 \
#     logger.wandb_logging=false
#
# RESUME a crashed run: re-run this exact script + append run_id=<original_id>
#   asp_pretrain ... run_id=<original_id>   (pretrain.py:146 uses ckpt_path="last")
#
# W&B ENTITY NOTE: logger.wandb_entity= CLI flag is silently ignored by asp_pretrain.
# Entity comes from WANDB_ENTITY env var (loaded from .env below).
# ─────────────────────────────────────────────────────────────────────────────

module purge
module load gcc/9.3.0 python/3.11.9   # verified via `module spider python/3.11.9` (needs gcc/9.3.0 prereq)

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate

# Source .env (asparagus load_dotenv() also does this; explicit for SLURM reliability)
set -a
source $FOMO_ROOT/.env
set +a

# MANDATORY: DSAI compute nodes block outbound HTTP to api.wandb.ai
# W&B runs in offline mode; sync from login node after job completes:
#   cd $FOMO_ROOT && wandb sync wandb/offline-run-*
export WANDB_MODE=offline

# Workarounds (asparagus/docs/common_issues.md:1-21)
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export NUMEXPR_MAX_THREADS=16

mkdir -p $FOMO_ROOT/logs

cd $FOMO_ROOT

# ─── GPU util check at hour 1 ─────────────────────────────────────────────────
# After job starts, SSH in and run: watch -n 60 nvidia-smi
# If GPU util < 60% after first epoch, the run is IO-bound.
# Fix: (a) increase num_workers (already near max), (b) stage subset to /tmp NVMe
# Tensor mode (.pt) is NOT a fallback — fp32 inflates to 9-18 TB (quota-infeasible).
# ─────────────────────────────────────────────────────────────────────────────

HYDRA_FULL_ERROR=1 asp_pretrain \
  --config-name projects/datapaper/pretrain/resenc_12m_amaes \
  task=PT902_FOMO300K_HF \
  hardware.num_devices=4 \
  hardware.num_workers=120 \
  training.accumulate_grad_batches=4 \
  training.batch_size=8 \
  logger.wandb_logging=true

# ─── After job completes: sync W&B from login node (compute nodes block HTTP) ─
# ssh dsai "cd $FOMO_ROOT && wandb sync wandb/offline-run-*"
