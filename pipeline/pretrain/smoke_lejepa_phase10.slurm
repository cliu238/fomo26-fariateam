#!/bin/bash
#SBATCH --job-name=fomo26-smoke-phase10
#SBATCH --partition=a100,nvl    # L40S excluded: 44GB OOM on V=4 multi-view at 160³ (Phase-2 history)
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=22      # 11 CPU/GPU × 2 GPUs = 22 (a100 ratio)
#SBATCH --mem=128G
#SBATCH --time=0:45:00          # max_samples calibrated for ~20-30 min; 45 min margin
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/smoke-lejepa-phase10-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/smoke-lejepa-phase10-%j.err
#SBATCH --exclude=l06,n06       # bad GPU-init nodes (l06 Phase-2 ECC 1489921; n06 failed C5 smoke 1636332)

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Phase-10 Round-1 2-GPU Smoke Wrapper — PRE-SPEND GATE.
#
# Purpose: 2-GPU DDP shakeout for NEW-CODE candidates C2 (masked aux-recon) and
# C3 (multi-scale dense) before spending GPU-days on a 71h full pretrain.
# Config-only candidates (C1 recon025/recon05) do NOT require this smoke.
#
# WHY 2 GPUs (not 1): 2-GPU DDP surfaces DDP unused-param errors that 1-GPU
# smoke cannot detect (Phase-2 history: 1-GPU smoke PASSED, 2-GPU DDP CRASHED
# at ~1.5 min with "parameters not used in producing the loss" — an internal record:73-74).
# Both C2 and C3 add new nn.Module paths (aux_recon_masked / lambda_dense_stages
# projectors) that MUST be consumed every batch under DDP.
#
# USAGE:
#   # Smoke C2 (masked aux-recon):
#   CONFIG_NAME=projects/lejepa/pretrain/lejepa_resenc_b_c2_maskedrecon \
#     sbatch smoke_lejepa_phase10.slurm
#
#   # Smoke C3 (multi-scale dense):
#   CONFIG_NAME=projects/lejepa/pretrain/lejepa_resenc_b_c3_multiscale \
#     sbatch smoke_lejepa_phase10.slurm
#
# CONFIG_NAME defaults to C2 if not set (explicit is always better).
#
# SMOKE CALIBRATION (max_samples / steps_per_epoch):
#   max_samples=8000, steps_per_epoch=100, batch_size=4, 2 GPUs, accumulate=1
#   → global_batch = 4×2×1 = 8 samples/step → ~1000 steps → ~20-30 min.
#   steps_per_epoch=100: required to prevent cosine_steps<0 assert at reduced
#   max_samples (cosine scheduler asserts warmup(100) + cosine ≤ max_steps).
# This matches the fixed smoke calibration from Phase-2.
#
# PASS CRITERIA — ALL must be met before submitting the corresponding full pretrain:
#
#   1. Non-NaN loss:
#      grep "NaN\|nan\|LeJEPA loss" logs/smoke-lejepa-phase10-<JOBID>.out
#      Expected: 0 NaN/nan lines in loss output. Any match = ABORT.
#
#   2. Checkpoint written (save_last=True verified in Phase-2):
#      find $ASPARAGUS_MODELS -path "*run_id=<SMOKE_RUN_ID>*" -name "last.ckpt"
#      Expected: 1 file. Missing = asparagus save_last not working.
#
#   3. Global proj_std healthy:
#      grep "proj_std" logs/smoke-lejepa-phase10-<JOBID>.out | grep -v "ms_dense"
#      PASS:    proj_std > 0.05 (v3 smoke ref: ~0.45)
#      WARN:    proj_std in [0.01, 0.05) — investigate; may self-recover (dense_v1 did)
#      ABORT:   proj_std < 0.01 — catastrophic collapse; reduce aux_recon_weight
#               or lambda_dense_stages weights, re-smoke.
#
#   4. No DDP unused-parameter error:
#      grep "parameters that were not used" logs/smoke-lejepa-phase10-<JOBID>.out
#      Expected: 0 matches. If found: verify the new nn.Module path (aux_recon_masked /
#      lambda_dense_stages projectors) is entered every batch — check the if-branch
#      guard in lejepa_module.py training_step.
#
#   5. Lightning module confirmed:
#      grep "LeJEPASelfSupervisedModule" logs/smoke-lejepa-phase10-<JOBID>.out | head -3
#      Expected: present. Wrong module class = config composition error.
#
#   6. For C2: recon_loss present and decreasing:
#      grep "recon_loss\|aux_recon" logs/smoke-lejepa-phase10-<JOBID>.out | tail -5
#      Expected: recon_loss logged; decreasing over steps (decoder training).
#
#   7. For C3: per-stage dense proj_std healthy:
#      grep "ms_dense_stage" logs/smoke-lejepa-phase10-<JOBID>.out | tail -10
#      PASS: ms_dense_stage2_proj_std > 0.01 AND ms_dense_stage3_proj_std > 0.01.
#      ABORT: either stage < 0.01 — reduce that stage's lambda_dense_stages weight.
#      Note: lambda_dense_stages WARN at global proj_std mirrors Phase-5 dense_v1
#      smoke-0.5 (proj_std → 0.022); fix = lower stage weights to 0.1.
#
# FAIL CRITERIA → interventions:
#   NaN loss: check that BatchNorm1d sees >=2 samples/rank (bs=4 per GPU is fine).
#   Global collapse (proj_std < 0.05): lower aux_recon_weight (C2) or
#     lambda_dense_stages weights (C3) by 50%; re-smoke ONCE before escalating.
#   DDP unused-param: verify the if-branch is unconditional (lambda_dense_stages
#     is always non-empty when the config sets it; same for aux_recon_masked=True).
#
# PASS → submit the corresponding full pretrain wrapper:
#   C2 smoke pass → sbatch cluster/slurm/pretrain_lejepa_c2.slurm
#   C3 smoke pass → sbatch cluster/slurm/pretrain_lejepa_c3.slurm
#
# POST-SMOKE run-id capture:
#   grep "###RUN-ID=" logs/smoke-lejepa-phase10-<JOBID>.out | head -1
#   Record smoke_run_id into sc5_manifest.json for provenance.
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

# Default to C2 if CONFIG_NAME not set. Always set explicitly for C3.
_CFG=${CONFIG_NAME:-projects/lejepa/pretrain/lejepa_resenc_b_c2_maskedrecon}

echo "Phase-10 smoke: config=${_CFG}"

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

# NOTE: batch_size=4 + proj_dim=32 + lamb=0.05 (baked in YAML) are the collapse-fix config.
# steps_per_epoch=100: prevents cosine_steps<0 assert at reduced max_samples.
# 2 GPUs: catches DDP unused-parameter errors that 1-GPU smoke cannot detect.
# max_samples=8000: ~1000 steps at global_batch=8 → ~20-30 min on a100/nvl.
#
# Post-smoke: check PASS CRITERIA above, then submit the full pretrain wrapper.
