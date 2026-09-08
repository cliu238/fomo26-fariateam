#!/bin/bash
#SBATCH --job-name=fomo26-dense-resume
#SBATCH --partition=a100,nvl
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=120
#SBATCH --time=1-20:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-dense-resume-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-dense-resume-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Dense LeJEPA-v1 RESUME — equal-step fair comparison vs v3 (2026-06-11).
#
# PURPOSE: Resume run_id=96558 from epoch~59 / global_step=14,220 and continue
# until ~22,752 optimizer steps — matching the exact step count at which v3
# (run_id=89708) stopped. This gives a CLEAN equal-step comparison to resolve
# the SC5 LOSS/AMBIGUOUS verdict (dense trained only 60ep vs v3's 96ep due to
# 1.6x slower throughput; a loss at 60ep cannot rule out undertraining).
#
# RESUME MECHANIC: asparagus detects run_id=96558's model dir and loads last.ckpt
# automatically (pretrain.py line 147: ckpt_path="last"). This is the standard
# asparagus resume protocol (CLAUDE.md).
#
# STOP MECHANIC: WALLTIME FALLBACK (not training.steps override).
#   Reason: training.steps drives the cosine LR T_max (lr_scheduling.py:93).
#   If we lowered training.steps=22752, the cosine T_max would be recalculated
#   from 22752 — different from v3's T_max (46,875 - warmup). The LR trajectory
#   would no longer match v3's, defeating the equal-condition comparison.
#   Solution: keep max_samples=6_000_000 (training.steps=46,875) UNCHANGED so
#   the cosine schedule stays identical. Cap training via --time=1-20:00:00 (44h).
#
#   Expected steps at timeout:
#     - dense throughput: ~200 optimizer-steps/hour (empirical from run_id=96558)
#     - steps remaining to target: 22,752 - 14,220 = 8,532
#     - time needed: 8,532 / 200 = 42.7h
#     - walltime set to 44h = small overshoot buffer; may reach ~22,800-23,000 steps
#     - slight overshoot is OK; undershoot is also OK; record actual final step
#
# LR at resume (confirmed from original run): last_lr ≈ 7.94e-5 (cosine decay
# continues from here; LR curve is identical to v3's trajectory since same
# T_max, same starting point, same schedule).
#
# VALIDATION CHECKLIST (check log at ~300-500 new steps):
#   [x] global_step continues from ~14,220 (NOT from 0 = restart = FAILURE)
#   [x] epoch continues from ~59 (NOT from 0)
#   [x] Loaded checkpoint: ...run_id=96558/checkpoints/last.ckpt
#   [x] proj_std > 0.05 (healthy; was ~0.2 at end of original run)
#   [x] dense_proj_std > 0.01 (healthy; was ~1.0 throughout)
#   [x] No NaN, no OOM, no DDP error
#   [x] LR continuing downward from ~7.94e-5 (cosine descent)
#   ABORT if: global_step = 0 or epoch = 0 (scancel immediately)
#
# Dense v1 params (lambda_dense=0.2, all v3 params preserved):
#   See lejepa_resenc_b_dense_v1.yaml — lambda_dense was updated 0.5->0.2
#   in the config file; smoke_02 (job 1520415) confirmed PASS at 0.2.
#
# CPU note: --cpus-per-task=120 requires nvl node (124 CPUs/node for 4 GPUs).
#   On a100 (44 CPUs for 4 GPUs), SLURM will skip to nvl. To also allow a100,
#   reduce hardware.num_workers=40 in the command below if job pends too long.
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
  run_id=96558

# After job completes: sync W&B offline runs from login node.
#   ssh dsai "cd $FOMO_ROOT && wandb sync wandb/offline-run-*"
#
# After job completes: record final global_step from log:
#   grep "global_step\|Epoch " $FOMO_ROOT/logs/pretrain-lejepa-dense-resume-<JOBID>.out | tail -10
