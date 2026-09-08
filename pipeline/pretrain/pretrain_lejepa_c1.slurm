#!/bin/bash
#SBATCH --job-name=fomo26-lejepa-c1
#SBATCH --partition=a100,nvl
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=120
#SBATCH --time=2-23:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-c1-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-c1-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Phase-10 Round-1 Candidate C1 pretrain wrapper — parametric on config-name.
#
# Supports BOTH C1 variants by setting CONFIG_NAME before sbatch:
#   CONFIG_NAME=projects/lejepa/pretrain/lejepa_resenc_b_c1_recon025 sbatch pretrain_lejepa_c1.slurm
#   CONFIG_NAME=projects/lejepa/pretrain/lejepa_resenc_b_c1_recon05  sbatch pretrain_lejepa_c1.slurm
#
# Default (no env var): falls back to c1_recon025.
#
# C1 candidates are CONFIG-ONLY deltas from v3 (no new code), so NO smoke required.
# Monitor proj_std and recon_loss health during first 500 steps:
#   grep "proj_std\|recon_loss" $FOMO_ROOT/logs/pretrain-lejepa-c1-<JOBID>.out | head -30
#   PASS: proj_std > 0.05 (healthy); recon_loss decreasing.
#   WARN: proj_std in [0.01, 0.05) — recon term may be overwhelming invariance;
#         reduce aux_recon_weight (e.g. to 0.15) via EXTRA_HYDRA_ARGS and re-pretrain.
#   ABORT: proj_std < 0.01 — recon weight too large; candidate fails Screen 0.
#
# Barrier thresholds (Phase-10 manifest / an internal record §2):
#   frozen_t3 < 7.922 (beat v3), t3_finetune_3seed mean-sd < 4.135,
#   seg_full > 0.8965, seg_fewshot 5-draw mean_delta > +0.01.
#
# Run-id capture after job submission:
#   grep "###RUN-ID=" $FOMO_ROOT/logs/pretrain-lejepa-c1-<JOBID>.out | head -1
#   → record the run_id into cluster/sc5_manifest.json phase10.candidates.c1_recon025.pretrain_run_id
#
# RESUME a crashed run:
#   sbatch pretrain_lejepa_c1.slurm + append run_id=<id> to the asp_pretrain line.
#
# T+12min launch-health check (per dense_v1 pattern):
#   grep "DDP\|unused\|OOM\|NaN\|enc shape\|LeJEPASelfSupervisedModule\|aux_recon_weight" \
#     $FOMO_ROOT/logs/pretrain-lejepa-c1-<JOBID>.out | head -20
#   Expected: no unused-params error, no OOM, no NaN, enc shape [4,320,5,5,5],
#   lightning_module confirmed as LeJEPASelfSupervisedModule.
#
# DRY-RUN (before submitting — run on cluster login node):
#   set -a; source $FOMO_ROOT/.env; set +a
#   HYDRA_FULL_ERROR=1 asp_pretrain \
#     --config-name ${CONFIG_NAME:-projects/lejepa/pretrain/lejepa_resenc_b_c1_recon025} \
#     task=PT902_FOMO300K_HF \
#     hardware.num_devices=4 hardware.num_workers=120 \
#     training.accumulate_grad_batches=8 training.batch_size=4 \
#     logger.wandb_logging=false --cfg job
#   Verify: lightning._lightning_module.aux_recon_weight: 0.25 (or 0.5 for recon05)
#   Verify: lightning._lightning_module.freeze_decoder: false
#   Verify: lightning._lightning_module.strong_augment: true
#   Verify: lightning.module: LeJEPASelfSupervisedModule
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

# Default config: C1 recon025; override via CONFIG_NAME env var for C1 recon05.
_CFG=${CONFIG_NAME:-projects/lejepa/pretrain/lejepa_resenc_b_c1_recon025}

echo "Phase-10 C1 pretrain: config=${_CFG}"

HYDRA_FULL_ERROR=1 asp_pretrain \
  --config-name "${_CFG}" \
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
#   grep "###RUN-ID=" $FOMO_ROOT/logs/pretrain-lejepa-c1-${SLURM_JOB_ID}.out | head -1
