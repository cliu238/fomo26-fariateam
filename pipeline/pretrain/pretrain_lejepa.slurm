#!/bin/bash
#SBATCH --job-name=fomo26-lejepa-pretrain
#SBATCH --partition=nvl
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>           # PI account (NO `_gpu` suffix — verified via sacctmgr 2026-05-24)
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=120        # 30 CPU/GPU × 4 GPUs = 120 (nvl DefCpuPerGPU=30; sbatch rejects 124)
#SBATCH --time=2-23:00:00          # 3-day max; 1h buffer below cap
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Track B: LeJEPA pretrain (faithful multi-view invariance + SIGReg)
# Config: configs/projects/lejepa/pretrain/lejepa_resenc_b.yaml
# Module: LeJEPASelfSupervisedModule (asparagus/modules/lightning_modules/lejepa_module.py)
#
# WHY nvl (NOT a100):
#   --unzip_only gzip decompression is CPU-bound per sample.
#   a100 has only 11 CPU/GPU → dataloader starvation → GPU sits idle.
#   nvl has 31 CPU/GPU × 4 = 124 CPUs → sufficient for num_workers=120.
#
# global_batch_size = batch_size(4) × num_devices(4) × accumulate_grad_batches(8) = 128
# Matches R0 effective batch for comparable LeJEPA vs AMAES run.
# (bs=4/GPU because V=4 multi-view at 160^3 OOMs at bs>=8 on 80GB — see smoke 1490770/777.)
#
# EXTRA_HYDRA_ARGS — attempt 2/3 override injection (DO NOT EDIT SCRIPT):
#   Pass shell variable before sbatch to inject Hydra overrides without editing this file.
#   Example (attempt 2):
#     EXTRA_HYDRA_ARGS="+lightning._lightning_module.lamb=0.01 +lightning._lightning_module.num_views=2" \
#       sbatch cluster/slurm/pretrain_lejepa.slurm
#
# DRY RUN (run interactively before first submit):
#   source $FOMO_ROOT/fomo_env/bin/activate
#   set -a; source $FOMO_ROOT/.env; set +a
#   HYDRA_FULL_ERROR=1 asp_pretrain \
#     --config-name projects/lejepa/pretrain/lejepa_resenc_b \
#     task=PT902_FOMO300K_HF \
#     hardware.num_devices=4 hardware.num_workers=120 \
#     training.accumulate_grad_batches=4 training.batch_size=8 \
#     logger.wandb_logging=false \
#     ${EXTRA_HYDRA_ARGS:-} \
#     --cfg job
#   Verify: transforms.masking: false | training.mask_ratio: 0.0 | num_views: 4 | lamb: 0.02
#
# RESUME a crashed run (pretrain.py:146 uses ckpt_path="last"):
#   sbatch cluster/slurm/pretrain_lejepa.slurm (with same EXTRA_HYDRA_ARGS)
#   + append to the asp_pretrain command below: run_id=<original_id> ${EXTRA_HYDRA_ARGS:-}
#
# W&B ENTITY NOTE: logger.wandb_entity= CLI flag is silently ignored by asp_pretrain.
# Entity comes from WANDB_ENTITY env var (loaded from .env below). Do NOT pass via CLI.
#
# PRE-SPEND GATE: run smoke_test_lejepa.slurm FIRST. Only submit this script after the
# smoke test passes (proj_std > 0.05, no NaN, checkpoint written, resume works).
# ─────────────────────────────────────────────────────────────────────────────

module purge
module load gcc/9.3.0 python/3.11.9   # verified: needs gcc/9.3.0 prereq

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
# If GPU util < 60% after first epoch, check dataloader IO (--unzip_only bottleneck).
# Collapse alarm: if proj_std < 0.01 within 500 steps → abort, increase lamb.
# ─────────────────────────────────────────────────────────────────────────────

HYDRA_FULL_ERROR=1 asp_pretrain \
  --config-name projects/lejepa/pretrain/lejepa_resenc_b \
  task=PT902_FOMO300K_HF \
  hardware.num_devices=4 \
  hardware.num_workers=120 \
  training.accumulate_grad_batches=8 \
  training.batch_size=4 \
  logger.wandb_logging=true \
  ${EXTRA_HYDRA_ARGS:-}
# batch_size=4 (per GPU): bs=8 OOMs at V=4/160^3 on 80GB (smoke 1490770/777). accumulate
# bumped 4->8 to keep global_batch = 4 x 4gpu x 8 = 128 (unchanged optimizer batch).
# proj_dim=32 + lamb=0.05 come from lejepa_resenc_b.yaml (02-05 collapse fix; smoke 1490782
# PASS: proj_std stable ~0.45, dead_dims 0, no NaN).

# ─── After job completes: sync W&B from login node (compute nodes block HTTP) ─
# ssh dsai "cd $FOMO_ROOT && wandb sync wandb/offline-run-*"

# ─── Attempt 2/3 override examples ───────────────────────────────────────────
# Attempt 2: EXTRA_HYDRA_ARGS="+lightning._lightning_module.lamb=0.01 +lightning._lightning_module.num_views=2" sbatch cluster/slurm/pretrain_lejepa.slurm
# Attempt 3: EXTRA_HYDRA_ARGS="+lightning._lightning_module.lamb=0.05 +lightning._lightning_module.num_views=3" sbatch cluster/slurm/pretrain_lejepa.slurm
