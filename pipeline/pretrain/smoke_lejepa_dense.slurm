#!/bin/bash
#SBATCH --job-name=fomo26-lejepa-dense-smoke
#SBATCH --partition=a100,nvl   # L40S excluded: 44GB OOM on dense V=4 multi-view (a100/nvl = 80GB+)
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=22         # 11 CPU/GPU × 2 GPUs = 22
#SBATCH --mem=128G
#SBATCH --time=0:45:00             # max_samples=8000 at 2GPU finishes in ~10-15min; 45min margin
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/smoke-lejepa-dense-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/smoke-lejepa-dense-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Dense LeJEPA Smoke Test — PRE-SPEND GATE (run before pretrain_lejepa_dense.slurm)
#
# Purpose: 2-GPU DDP shakeout for the dense v1 config to catch DDP unused-param
# errors, collapse, NaN, shape errors, and checkpoint-resume failures before
# spending GPU-days on the full pretrain.
#
# WHY 2 GPUs: 2-GPU DDP shakeout required — 1-GPU smoke passes even with
# DDP unused-param bugs (Phase 2 history: an internal record:59-60). The dense_projector
# parameters must be consumed every batch under DDP; 2-GPU DDP surfaces errors
# that single-GPU smoke cannot detect.
#
# Config: configs/projects/lejepa/pretrain/lejepa_resenc_b_dense_v1.yaml
# Module: LeJEPASelfSupervisedModule with lambda_dense=0.5, dense_proj_dim=32
#
# max_samples=8000: ~few hundred steps on 2 GPUs — enough to detect:
#   (a) NaN loss
#   (b) Collapse (proj_std < 0.05 = WARNING; < 0.01 = ABORT)
#   (c) Dense collapse (dense_proj_std < 0.01 = ABORT)
#   (d) DDP unused-parameter error (dense_projector must be consumed every batch)
#   (e) Shape errors (enc shape assertion logged at global_step=0)
#   (f) Checkpoint write: last.ckpt must exist after run
#   (g) Resume: re-run same command + run_id=<smoke_run_id>
#
# After this job completes, check POST-SMOKE VERIFICATION below.
# ONLY submit pretrain_lejepa_dense.slurm if all PASS criteria are met.
#
# EXTRA_HYDRA_ARGS support:
# Example: EXTRA_HYDRA_ARGS="+lightning._lightning_module.lambda_dense=0.2" sbatch smoke_lejepa_dense.slurm
# ─────────────────────────────────────────────────────────────────────────────

module purge
module load gcc/9.3.0 python/3.11.9   # verified: needs gcc/9.3.0 prereq

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate

set -a
source $FOMO_ROOT/.env
set +a

# MANDATORY: DSAI compute nodes block outbound HTTP to api.wandb.ai
export WANDB_MODE=offline

# Workarounds (asparagus/docs/common_issues.md:1-21)
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export NUMEXPR_MAX_THREADS=16

mkdir -p $FOMO_ROOT/logs

cd $FOMO_ROOT

HYDRA_FULL_ERROR=1 asp_pretrain \
  --config-name projects/lejepa/pretrain/lejepa_resenc_b_dense_v1 \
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
# NOTE: batch_size=4 + proj_dim=32 + lamb=0.05 (YAML) are the collapse-fix config.
# steps_per_epoch=100: prevents cosine_steps<0 assert at reduced max_samples.
# 2 GPUs: catches DDP unused-parameter errors from dense_projector that 1-GPU
# smoke cannot detect (Phase 2 history: an internal record:59-60, pretrain job 1493008).

# ─── POST-SMOKE VERIFICATION (run after job completes) ───────────────────────
# Extract run_id from the log: grep "###RUN-ID=" logs/smoke-lejepa-dense-${SLURM_JOB_ID}.out
# Or use: asp_getid logs/smoke-lejepa-dense-${SLURM_JOB_ID}.out
#
# PASS CRITERIA — ALL must be met before submitting pretrain_lejepa_dense.slurm:
#
# 1. Non-NaN loss:
#    grep "LeJEPA loss is NaN" logs/smoke-lejepa-dense-<JOBID>.out
#    → Expected: 0 matches. Any match = ABORT, investigate SIGReg/augmentation.
#
# 2. Checkpoint written:
#    find $ASPARAGUS_MODELS -path "*run_id=<SMOKE_RUN_ID>*" -name "last.ckpt"
#    → Expected: 1 file found. Missing = pretrain.py save_last fix not applied.
#
# 3. proj_std healthy (global collapse check):
#    grep "proj_std" logs/smoke-lejepa-dense-<JOBID>.out | tail -5
#    THRESHOLDS:
#      PASS:    proj_std > 0.05 — healthy representation diversity
#      WARNING: proj_std in [0.01, 0.05) — raise lamb or diagnose before full pretrain
#      FAIL/ABORT: proj_std < 0.01 OR NaN within first 1000 steps — do NOT submit
#
# 4. Dense collapse check (NEW — dense path specific):
#    grep "dense_proj_std" logs/smoke-lejepa-dense-<JOBID>.out | tail -5
#    FAIL/ABORT if dense_proj_std < 0.01 (collapsed representation diversity in dense path)
#    OR if inv_loss_dense → ~0.0 at step 1 (trivial solution — views too similar)
#    Healthy range: dense_proj_std > 0.05 (similar threshold to global proj_std)
#    Intervention: reduce lambda_dense (e.g. 0.2) via EXTRA_HYDRA_ARGS on re-smoke.
#
# 5. DDP unused-parameter check (NEW — why we use 2 GPUs):
#    grep "parameters that were not used" logs/smoke-lejepa-dense-<JOBID>.out
#    → Expected: 0 matches. If found: verify dense_projector parameters are
#      consumed every batch (the lambda_dense > 0.0 branch must always be entered;
#      add assert or check that lambda_dense is non-zero in the YAML before resubmit).
# Background: Phase 2 history — DDP unused-param errors only
#    surface under actual DDP, never in 1-GPU smoke.
#
# 6. Resume test:
#    Re-run the same asp_pretrain command + run_id=<SMOKE_RUN_ID> ${EXTRA_HYDRA_ARGS:-}
#    (pretrain.py:146 uses ckpt_path="last" for resume)
#    → Expected: training continues from the last checkpoint without error.
#
# PASS CRITERIA MET → submit: sbatch cluster/slurm/pretrain_lejepa_dense.slurm
# FAIL CRITERIA MET → diagnose:
#   NaN: check batch normalization (BatchNorm1d needs >=2 samples/rank)
#   Global collapse (proj_std low): increase lamb in EXTRA_HYDRA_ARGS
#   Dense collapse (dense_proj_std low): reduce lambda_dense in EXTRA_HYDRA_ARGS
#   DDP unused-param: verify dense_projector is in the computational graph every batch
# ─────────────────────────────────────────────────────────────────────────────
