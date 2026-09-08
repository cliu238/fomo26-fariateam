#!/bin/bash
#SBATCH --job-name=fomo26-lejepa-c5
#SBATCH --partition=nvl         # nvl-only: 128 CPU / 4×h100 fits 120 CPU + gpu:4 exactly.
                                # a100 has only 96 CPU/node → 120 CPU = BadConstraints (job 1636761).
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=120
#SBATCH --time=2-23:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-c5-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-c5-%j.err
#SBATCH --exclude=l06,n06       # known-bad GPU-init nodes (n06 failed C5 smoke 1636332; l06 Phase-2 ECC)

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Phase-10 Round-1 Candidate C5 (foreground-aware masked recon) pretrain.
# Source: Neuro-JEPA spike 008 (Route B graft). C5 = C2 (best Screen-1, 7.385) + the
# Neuro-JEPA foreground-aware loss (β=0.1 background down-weight) on the recon aux term.
#
# Config: configs/projects/lejepa/pretrain/lejepa_resenc_b_c5_fgrecon.yaml
# Module: LeJEPASelfSupervisedModule with aux_recon_masked=True +
#         aux_recon_foreground_beta=0.1 (background ×0.1; voxel>0 = foreground).
#
# SMOKE PASSED 2026-06-21 (job 1636333, run_id 506789): 0 NaN, 0 DDP-unused,
#   last.ckpt written, proj_std 0.25–0.29, recon_loss training, fg_fraction 0.33–0.55
#   (foreground detection sane → threshold=0.0 default correct, no retune needed).
#
# Hypothesis: down-weighting easy background forces the encoder to shape anatomy, not
# air — directly attacking the global-vs-dense / seg gap (jepa-arch-discovery-direction).
# Neuro-JEPA added this same weighting for the same reason → convergent evidence.
#
# Barrier thresholds (Phase-10 manifest, same as C2):
#   frozen_t3 < 7.922 (BEAT to survive Screen-1; C2 anchor 7.385),
#   t3_finetune_3seed mean-sd < 4.135, seg_full > 0.8965, seg_fewshot 5-draw > +0.01.
#
# Screen 0 health watch (first 500 steps):
#   grep "proj_std\|recon_loss\|fg_fraction" <run_dir>/train_seg.log | head -20
#   PASS: proj_std > 0.05; fg_fraction ~0.2–0.6; recon_loss training; no NaN.
#   ABORT: proj_std < 0.01 or NaN; or fg_fraction ≈ 1.0 (threshold wrong → retune).
#
# Run-id capture:
#   grep "###RUN-ID=" $FOMO_ROOT/logs/pretrain-lejepa-c5-<JOBID>.out | head -1
#   → record into sc5_manifest.json phase10.candidates.c5_fgrecon.pretrain_run_id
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

echo "Phase-10 C5 pretrain: config=projects/lejepa/pretrain/lejepa_resenc_b_c5_fgrecon"

HYDRA_FULL_ERROR=1 asp_pretrain \
  --config-name projects/lejepa/pretrain/lejepa_resenc_b_c5_fgrecon \
  task=PT902_FOMO300K_HF \
  hardware.num_devices=4 \
  hardware.num_workers=120 \
  training.accumulate_grad_batches=8 \
  training.batch_size=4 \
  logger.wandb_logging=true \
  ${EXTRA_HYDRA_ARGS:-}

# After job completes: sync W&B from login node.
#   ssh dsai "cd $FOMO_ROOT && wandb sync wandb/offline-run-*"
# Capture run_id:
#   grep "###RUN-ID=" $FOMO_ROOT/logs/pretrain-lejepa-c5-${SLURM_JOB_ID}.out | head -1
