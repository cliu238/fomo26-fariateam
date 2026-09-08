#!/bin/bash
#SBATCH --job-name=fomo26-smoke-a1
#SBATCH --partition=a100,nvl    # L40S excluded: 44GB OOM on V=4 multi-view at 160³ (Phase-2 history)
#SBATCH --account=<slurm-account>       # <cluster-user> near-exhausted 2026-06-24; <slurm-account> normal QOS only
                                # NOTE: NO --qos line — <slurm-account> only has normal QOS; gpu-specific qos causes Invalid qos error
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=22      # 11 CPU/GPU × 2 GPUs = 22 (a100 ratio)
#SBATCH --mem=128G
#SBATCH --time=0:45:00          # max_samples calibrated for ~20-30 min; 45 min margin
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/smoke-lejepa-a1-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/smoke-lejepa-a1-%j.err
#SBATCH --exclude=l06,n06       # bad GPU-init nodes (l06 Phase-2 ECC 1489921; n06 failed C5 smoke 1636332)

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Phase-11 A1 2-GPU Smoke Wrapper — PRE-SPEND GATE.
#
# Purpose: 2-GPU DDP shakeout for A1 (pure strong-aug LeJEPA, λ_rec=0) before
# committing the 71h full pretrain slot.  Even though A1 is CONFIG-ONLY (no new
# code vs v3), the 2-GPU smoke is required by the Phase-11 plan to catch:
#   - DDP unused-params error if frozen decoder still leaks to reducer
#   - projector collapse at λ_rec=0 (no recon stabilizer; Pitfall 2)
#   - OOM / NaN at the new batch/accumulate combo
#
# USAGE:
#   sbatch cluster/slurm/smoke_lejepa_a1.slurm
#   # CONFIG_NAME can be overridden for future ablation siblings
#   CONFIG_NAME=projects/lejepa/pretrain/lejepa_resenc_b_a1_strongaug \
#     sbatch smoke_lejepa_a1.slurm
#
# SMOKE CALIBRATION:
#   max_samples=8000, steps_per_epoch=100, batch_size=4, 2 GPUs, accumulate=1
#   → global_batch = 4×2×1 = 8 samples/step → ~1000 steps → ~20-30 min.
#   steps_per_epoch=100: prevents cosine_steps<0 assert at reduced max_samples.
#
# PASS CRITERIA (all must be met before submitting pretrain_lejepa_a.slurm):
#
#   1. No NaN:
#      grep "NaN\|nan\|LeJEPA loss" logs/smoke-lejepa-a1-<JOBID>.out
#      Expected: 0 NaN/nan lines in loss output.
#
#   2. Checkpoint written:
#      find $FOMO_ROOT/models -path "*run_id=<SMOKE_RUN_ID>*" -name "last.ckpt"
#      Expected: 1 file.
#
#   3. proj_std healthy:
#      grep "proj_std" logs/smoke-lejepa-a1-<JOBID>.out
#      PASS:  proj_std > 0.05 (v3 ref: ~0.45)
#      WARN:  proj_std in [0.01, 0.05) — watch; A1 has no recon stabilizer
#      ABORT: proj_std < 0.01 — catastrophic collapse; DO NOT submit 71h pretrain
#
#   4. No DDP unused-params error:
#      grep "parameters that were not used" logs/smoke-lejepa-a1-<JOBID>.out
#      Expected: 0 matches.
#
#   5. Lightning module confirmed:
#      grep "LeJEPASelfSupervisedModule" logs/smoke-lejepa-a1-<JOBID>.out | head -3
#      Expected: present.
#
#   6. The 3 deltas confirmed:
#      grep "aux_recon_weight\|freeze_decoder\|strong_augment" logs/smoke-lejepa-a1-<JOBID>.out | head -5
#      Expected: aux_recon_weight=0.0, freeze_decoder=true, strong_augment=true
#
# PASS → submit: sbatch cluster/slurm/pretrain_lejepa_a.slurm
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

# Default to A1 config; override via CONFIG_NAME env var.
_CFG=${CONFIG_NAME:-projects/lejepa/pretrain/lejepa_resenc_b_a1_strongaug}

echo "Phase-11 A1 smoke: config=${_CFG}"

HYDRA_FULL_ERROR=1 asp_pretrain \
  --config-name "${_CFG}" \
  task=PT902_FOMO300K_HF \
  hardware.num_devices=2 \
  hardware.num_workers=16 \
  training.accumulate_grad_batches=1 \
  training.batch_size=4 \
  training.max_samples=8000 \
  training.steps_per_epoch=100 \
  logger.wandb_logging=false \
  logger.log_every_n_steps=20 \
  ${EXTRA_HYDRA_ARGS:-}

# Post-smoke checks:
#   grep "###RUN-ID=" $FOMO_ROOT/logs/smoke-lejepa-a1-<JOBID>.out | head -1
#   grep "parameters that were not used" $FOMO_ROOT/logs/smoke-lejepa-a1-<JOBID>.out
#   grep "proj_std" $FOMO_ROOT/logs/smoke-lejepa-a1-<JOBID>.out | tail -5
