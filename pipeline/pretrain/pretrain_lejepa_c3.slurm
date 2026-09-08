#!/bin/bash
#SBATCH --job-name=fomo26-lejepa-c3
#SBATCH --partition=a100,nvl
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=120
#SBATCH --time=2-23:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-c3-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-c3-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Phase-10 Round-1 Candidate C3 pretrain wrapper.
#
# Config: configs/projects/lejepa/pretrain/lejepa_resenc_b_c3_multiscale.yaml
# Module: LeJEPASelfSupervisedModule with lambda_dense_stages={2:0.2, 3:0.2}.
#
# PREREQUISITE: smoke_lejepa_phase10.slurm MUST PASS for C3 before submitting this.
#   Smoke verifies: no DDP unused-params error, no OOM, no NaN, global proj_std>0.05,
#   ms_dense_stage2_proj_std>0.01 AND ms_dense_stage3_proj_std>0.01, last.ckpt written.
#
# C3 hypothesis: Phase-5 dense LOST because the dense SIGReg sat on the 5³/27-location
# bottleneck — geometrically too coarse for 5–20-voxel lesions. Multi-scale dense at
# higher-resolution stages (40³ = stage2, 20³ = stage3) is where small lesions are
# resolvable. lambda_dense=0.0 (bottleneck OFF); lambda_dense_stages handles stage 2+3.
#
# PERFORMANCE NOTE (~1.6× slower/step vs v3):
#   Two extra encoder() forwards per step (dense views at stages 2+3) + per-stage
#   projector + SIGReg. At 71h walltime this yields ~60 epochs (vs v3's 96).
#   WAVE-4 MUST compare at MATCHED STEPS (v3 step 22752), not matched walltime.
#   If job TIMEOUTs, submit a resume to reach 22752 steps (the comparison gate).
#
# Collapse watch (first 500 steps):
#   grep "proj_std\|ms_dense_stage" logs/pretrain-lejepa-c3-<JOBID>.out | head -30
#   Global: proj_std > 0.05 healthy; if WARN (<0.05), reduce lambda_dense_stages to 0.1
#     via EXTRA_HYDRA_ARGS='+lightning._lightning_module.lambda_dense_stages={2: 0.1, 3: 0.1}'
#   Stage-level: ms_dense_stage2_proj_std > 0.01 AND ms_dense_stage3_proj_std > 0.01.
#   Dense_v1 reference: smoke at lambda_dense=0.5 → global proj_std WARN 0.022;
#     lambda_dense=0.2 re-smoke → global PASS (0.216 final). Same lever applies here.
#
# Run-id capture:
#   grep "###RUN-ID=" $FOMO_ROOT/logs/pretrain-lejepa-c3-<JOBID>.out | head -1
#   → record into sc5_manifest.json phase10.candidates.c3_multiscale.pretrain_run_id
#
# T+12min launch-health check:
#   grep "DDP\|unused\|OOM\|NaN\|enc shape\|LeJEPASelfSupervisedModule\|lambda_dense_stages\|ms_dense" \
#     $FOMO_ROOT/logs/pretrain-lejepa-c3-<JOBID>.out | head -20
#
# DRY-RUN (cluster login node):
#   set -a; source $FOMO_ROOT/.env; set +a
#   HYDRA_FULL_ERROR=1 asp_pretrain \
#     --config-name projects/lejepa/pretrain/lejepa_resenc_b_c3_multiscale \
#     task=PT902_FOMO300K_HF \
#     hardware.num_devices=4 hardware.num_workers=120 \
#     training.accumulate_grad_batches=8 training.batch_size=4 \
#     logger.wandb_logging=false --cfg job
#   Verify: lightning._lightning_module.lambda_dense_stages: {2: 0.2, 3: 0.2}
#   Verify: lightning._lightning_module.lambda_dense: 0.0 (bottleneck OFF)
#   Verify: lightning._lightning_module.freeze_decoder: false
#   Verify: lightning._lightning_module.strong_augment: true
#   Verify: lightning.module: LeJEPASelfSupervisedModule
#
# RESUME a crashed run: sbatch this script + append run_id=<id>.
# Matched-step resume (if TIMEOUT before 22752 steps):
#   EXTRA_HYDRA_ARGS='run_id=<id>' sbatch pretrain_lejepa_c3.slurm
#   Check: global_step resumes from checkpoint step (not 0).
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

echo "Phase-10 C3 pretrain: config=projects/lejepa/pretrain/lejepa_resenc_b_c3_multiscale"

HYDRA_FULL_ERROR=1 asp_pretrain \
  --config-name projects/lejepa/pretrain/lejepa_resenc_b_c3_multiscale \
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
#   grep "###RUN-ID=" $FOMO_ROOT/logs/pretrain-lejepa-c3-${SLURM_JOB_ID}.out | head -1
