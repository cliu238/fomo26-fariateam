#!/bin/bash
#SBATCH --job-name=fomo26-lejepa-smoke
#SBATCH --partition=a100,l40s,nvl
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11         # 11 CPU/GPU (a100 DefCpuPerGPU=11; safe for l40s/nvl too)
#SBATCH --mem=64G
#SBATCH --time=1:00:00             # <= 1h target: max_samples=200000 ~ few hundred steps
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/smoke-lejepa-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/smoke-lejepa-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 LeJEPA Smoke Test — PRE-SPEND GATE (run before pretrain_lejepa.slurm)
#
# Purpose: short functional gate to catch collapse, NaN, shape errors, and
# checkpoint-resume failures before spending GPU-days on the full pretrain.
#
# max_samples=200000: ~few hundred steps on 1 GPU — enough to detect:
#   (a) NaN loss (assertion in LeJEPASelfSupervisedModule.training_step)
#   (b) Collapse (proj_std < 0.05 = WARNING; < 0.01 = ABORT full pretrain)
#   (c) Shape errors (enc shape assertion logged at global_step=0)
#   (d) Checkpoint write: last.ckpt must exist after run
#   (e) Resume: re-run same command + run_id=<smoke_run_id>
#
# After this job completes, check POST-SMOKE VERIFICATION below.
# ONLY submit pretrain_lejepa.slurm if all PASS criteria are met.
#
# EXTRA_HYDRA_ARGS support: same mechanism as pretrain_lejepa.slurm.
# Example: EXTRA_HYDRA_ARGS="+lightning._lightning_module.lamb=0.05" sbatch smoke_test_lejepa.slurm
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
  --config-name projects/lejepa/pretrain/lejepa_resenc_b \
  task=PT902_FOMO300K_HF \
  hardware.num_devices=1 \
  hardware.num_workers=8 \
  training.accumulate_grad_batches=1 \
  training.batch_size=4 \
  training.max_samples=8000 \
  training.steps_per_epoch=100 \
  logger.wandb_logging=false \
  logger.log_every_n_steps=20 \
  ${EXTRA_HYDRA_ARGS:-}
# NOTE: batch_size=4 + proj_dim=32 + lamb=0.05 (YAML) are the 02-05 collapse-fix
# config. bs=16 AND bs=8 both OOM on 80GB a100 — V=4 multi-view at 160^3 with no
# detach retains all 4 view graphs for backward (~huge activations); only bs=4 fits.
# The dominant anti-collapse lever here is proj_dim 128->32 (isotropy far more
# estimable at low batch), not batch size. To raise batch later: gradient
# checkpointing, lower SSL crop res (128^3), or fewer views.
# smoke config. proj_dim/lamb live in lejepa_resenc_b.yaml (NOT CLI) to keep the
# asparagus run-dir name under the 255-char filename limit (Errno 36). Pass extra
# overrides sparingly — each one lengthens the clargs run-dir path component.
# steps_per_epoch=100: warmup = warmup_epochs(1) x steps_per_epoch. Default 1890
# exceeds the smoke's total max_steps (12000/16=750) -> cosine_steps<0 assert.
# Shrinking to 100 gives ~100 warmup + ~650 cosine steps (lr_scheduling.py:92-105).

# ─── POST-SMOKE VERIFICATION (run after job completes) ───────────────────────
# Extract run_id from the log: grep "###RUN-ID=" logs/smoke-lejepa-${SLURM_JOB_ID}.out
# Or use: asp_getid logs/smoke-lejepa-${SLURM_JOB_ID}.out
#
# PASS CRITERIA (ALL must be met before submitting pretrain_lejepa.slurm):
#
# 1. Non-NaN loss:
#    grep "LeJEPA loss is NaN" logs/smoke-lejepa-<JOBID>.out
#    → Expected: 0 matches. Any match = ABORT, investigate SIGReg/augmentation.
#
# 2. Checkpoint written:
#    find $ASPARAGUS_MODELS -path "*run_id=<SMOKE_RUN_ID>*" -name "last.ckpt"
#    → Expected: 1 file found. Missing = pretrain.py save_last fix not applied.
#
# 3. proj_std healthy (collapse check):
#    grep "proj_std" logs/smoke-lejepa-<JOBID>.out | tail -5
#    (or check wandb offline JSON: $FOMO_ROOT/wandb/offline-run-*/files/wandb-summary.json)
#    THRESHOLDS (canonical per smoke-test gate):
#      PASS:    proj_std > 0.05 — healthy representation diversity
#      WARNING: proj_std in [0.01, 0.05) — raise lamb or run longer before full pretrain
#      FAIL/ABORT: proj_std < 0.01 OR NaN within first 1000 steps — do NOT submit full pretrain
#
# 4. Resume test:
#    Re-run the same asp_pretrain command + run_id=<SMOKE_RUN_ID> ${EXTRA_HYDRA_ARGS:-}
#    (pretrain.py:146 uses ckpt_path="last" for resume)
#    → Expected: training continues from the last checkpoint without error.
#
# PASS CRITERIA MET → submit: sbatch cluster/slurm/pretrain_lejepa.slurm
# FAIL CRITERIA MET → diagnose: check enc shape in log, proj_std trend, SIGReg values.
#   Intervention for low proj_std: increase lamb in EXTRA_HYDRA_ARGS (+lamb=0.05).
#   Intervention for NaN: check batch normalization (BatchNorm1d needs >=2 samples/rank).
# ─────────────────────────────────────────────────────────────────────────────
