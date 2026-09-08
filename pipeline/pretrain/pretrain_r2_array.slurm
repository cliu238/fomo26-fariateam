#!/bin/bash
# OPTIONAL BACKGROUND — Run ONLY on spare/backfill compute.
# LeJEPA (pretrain_lejepa.slurm) and R0 evaluations take GPU priority.
# Submit ONLY after confirming: squeue -u cliu238 | grep -c RUNNING shows < 4 running GPU jobs.
# Backfill estimate: sbatch --test-only pretrain_r2_array.slurm
# See CONVENTIONS.md §"Backfill-friendly submission under depleted fair-share"

#SBATCH --job-name=fomo26-r2-mask-sweep
#SBATCH --array=0-2                           # 3 jobs: mask_ratio in {0.4, 0.6, 0.75}
#SBATCH --partition=a100,l40s,nvl             # multi-partition for backfill (CONVENTIONS.md)
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=44                    # l40s/a100 safe: 11 CPU/GPU × 4
#SBATCH --mem=160G                            # conservative; kept small for backfill slot fit (CONVENTIONS.md lesson)
#SBATCH --time=12:00:00                       # short run; max_samples=1_000_000 ~ 1h on l40s
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/r2-mask-%A_%a.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/r2-mask-%A_%a.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 R2 mask-ratio sweep: resenc_6m_amaes on FOMO300K (--unzip_only)
# 3-element SLURM array sweeping mask_ratio in {0.4, 0.6, 0.75}
# max_samples=1_000_000 → short run (~1h per job on l40s)
#
# PURPOSE: Cheap AMAES-floor insurance on backfill compute.
# Never competing with LeJEPA/R0. See an internal record §"R2/R1 disposition".
#
# "6M" IN CONFIG NAME = 6 million training samples, NOT model parameters.
# Empirical backbone param count ≈ 90M encoder / 102M full model (resenc_unet.py:141-142).
#
# DRY-RUN FIRST: Before submitting this array, run the dry-run interactively
# (using SLURM_ARRAY_TASK_ID=0 for the first element):
#   export SLURM_ARRAY_TASK_ID=0
#   source $FOMO_ROOT/fomo_env/bin/activate
#   set -a; source $FOMO_ROOT/.env; set +a
#   MASK_RATIOS=(0.4 0.6 0.75)
#   RATIO=${MASK_RATIOS[$SLURM_ARRAY_TASK_ID]}
#   HYDRA_FULL_ERROR=1 asp_pretrain \
#     --config-name projects/datapaper/pretrain/resenc_6m_amaes \
#     --cfg job \
#     task=PT902_FOMO300K_HF \
#     training.mask_ratio=${RATIO} \
#     training.max_samples=1_000_000 \
#     hardware.num_devices=4 hardware.num_workers=44 \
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

# ─── Array task → mask_ratio mapping ─────────────────────────────────────────
MASK_RATIOS=(0.4 0.6 0.75)
RATIO=${MASK_RATIOS[$SLURM_ARRAY_TASK_ID]}

echo "Array task ${SLURM_ARRAY_TASK_ID}: mask_ratio=${RATIO}"

# ─── GPU util check at hour 1 ─────────────────────────────────────────────────
# After job starts, SSH in and run: watch -n 60 nvidia-smi
# If GPU util < 60% after first epoch, the run is IO-bound.
# Fix: increase num_workers (already near max for a100/l40s 11 CPU/GPU × 4 = 44).
# ─────────────────────────────────────────────────────────────────────────────

HYDRA_FULL_ERROR=1 asp_pretrain \
  --config-name projects/datapaper/pretrain/resenc_6m_amaes \
  task=PT902_FOMO300K_HF \
  training.mask_ratio=${RATIO} \
  training.max_samples=1_000_000 \
  hardware.num_devices=4 \
  hardware.num_workers=44 \
  training.accumulate_grad_batches=4 \
  training.batch_size=8 \
  logger.wandb_logging=true

# ─── After job completes: sync W&B from login node (compute nodes block HTTP) ─
# ssh dsai "cd $FOMO_ROOT && wandb sync wandb/offline-run-*"
