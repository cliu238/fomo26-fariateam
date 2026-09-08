#!/bin/bash
#SBATCH --job-name=fomo26-lejepa-c2
#SBATCH --partition=a100,nvl
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=120
#SBATCH --time=2-23:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-c2-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-c2-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Phase-10 Round-1 Candidate C2 pretrain wrapper.
#
# Config: configs/projects/lejepa/pretrain/lejepa_resenc_b_c2_maskedrecon.yaml
# Module: LeJEPASelfSupervisedModule with aux_recon_masked=True (AMAES-style masked recon).
#
# PREREQUISITE: smoke_lejepa_phase10.slurm MUST PASS for C2 before submitting this.
#   Smoke verifies: no DDP unused-params error, no OOM, no NaN, proj_std>0.05,
#   recon_loss decreasing, last.ckpt written.
#
# C2 hypothesis: v3's full-view aux recon (F.mse_loss) is an easy autoencode.
# AMAES uses masked reconstruction (60% voxel mask, predict masked region only) —
# a harder, more transfer-useful decoder objective that gives the seg-strong signal.
# With aux_recon_masked=True + aux_recon_weight=0.25, the decoder is trained on
# the same masked-MSE objective as AMAES while keeping LeJEPA's global invariance.
#
# Barrier thresholds (Phase-10 manifest):
#   frozen_t3 < 7.922, t3_finetune_3seed mean-sd < 4.135,
#   seg_full > 0.8965, seg_fewshot 5-draw mean_delta > +0.01.
#
# Screen 0 health watch (first 500 steps):
#   grep "proj_std\|recon_loss\|aux_recon" logs/pretrain-lejepa-c2-<JOBID>.out | head -20
#   PASS: proj_std > 0.05; recon_loss decreasing; no NaN.
#   WARN: proj_std in [0.01, 0.05) — masked recon may be too aggressive; reduce
#         aux_recon_weight to 0.15 via EXTRA_HYDRA_ARGS and re-pretrain.
#   ABORT: proj_std < 0.01 or NaN — do NOT continue.
#
# Run-id capture:
#   grep "###RUN-ID=" $FOMO_ROOT/logs/pretrain-lejepa-c2-<JOBID>.out | head -1
#   → record into sc5_manifest.json phase10.candidates.c2_maskedrecon.pretrain_run_id
#
# T+12min launch-health check:
#   grep "DDP\|unused\|OOM\|NaN\|enc shape\|LeJEPASelfSupervisedModule\|aux_recon_masked" \
#     $FOMO_ROOT/logs/pretrain-lejepa-c2-<JOBID>.out | head -20
#
# DRY-RUN (cluster login node):
#   set -a; source $FOMO_ROOT/.env; set +a
#   HYDRA_FULL_ERROR=1 asp_pretrain \
#     --config-name projects/lejepa/pretrain/lejepa_resenc_b_c2_maskedrecon \
#     task=PT902_FOMO300K_HF \
#     hardware.num_devices=4 hardware.num_workers=120 \
#     training.accumulate_grad_batches=8 training.batch_size=4 \
#     logger.wandb_logging=false --cfg job
#   Verify: lightning._lightning_module.aux_recon_masked: true
#   Verify: lightning._lightning_module.aux_recon_weight: 0.25
#   Verify: lightning._lightning_module.freeze_decoder: false
#   Verify: lightning._lightning_module.strong_augment: true
#   Verify: lightning.module: LeJEPASelfSupervisedModule
#
# RESUME a crashed run: sbatch this script + append run_id=<id>.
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

echo "Phase-10 C2 pretrain: config=projects/lejepa/pretrain/lejepa_resenc_b_c2_maskedrecon"

HYDRA_FULL_ERROR=1 asp_pretrain \
  --config-name projects/lejepa/pretrain/lejepa_resenc_b_c2_maskedrecon \
  task=PT902_FOMO300K_HF \
  hardware.num_devices=4 \
  hardware.num_workers=120 \
  training.accumulate_grad_batches=8 \
  training.batch_size=4 \
  logger.wandb_logging=true \
  ${EXTRA_HYDRA_ARGS:-}

# After job completes: sync W&B from login node.
#   ssh dsai "cd $FOMO_ROOT && wandb sync wandb/offline-run-*"
#
# Capture run_id:
#   grep "###RUN-ID=" $FOMO_ROOT/logs/pretrain-lejepa-c2-${SLURM_JOB_ID}.out | head -1
