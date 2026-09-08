#!/bin/bash
#SBATCH --job-name=fomo26-lejepa-a
#SBATCH --partition=a100,nvl
#SBATCH --account=<slurm-account> # <cluster-user> near-exhausted 2026-06-24 → <slurm-account>
                                       # NOTE: <slurm-account> has ONLY `normal` QOS; no --qos line (Invalid qos under <slurm-account> → submit fail); default qos schedules GPU fine
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=120
#SBATCH --time=2-23:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-a-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-a-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Phase-11 A1 pretrain wrapper — parametric on CONFIG_NAME.
#
# A1 = pure strong-aug LeJEPA (λ_rec=0): aux_recon_weight=0 + freeze_decoder=True
# + strong_augment=True — the never-run lower endpoint of the λ_rec curve
# (v3=0.1 / C1=0.25 / KILLED=0.5 / A1=0.0).
#
# PRIMARY USAGE (A1 — the Phase-11 mandatory pretrain):
#   sbatch cluster/slurm/pretrain_lejepa_a.slurm
#   # default _CFG → projects/lejepa/pretrain/lejepa_resenc_b_a1_strongaug
#
# PARAMETRIC override for other configs (reuse this wrapper for future ablation
# siblings that share the same asparagus/env setup):
#   CONFIG_NAME=projects/lejepa/pretrain/lejepa_resenc_b_a1_strongaug sbatch pretrain_lejepa_a.slurm
#
# NOTE — A2 (decoder-unfreeze, λ_rec=0) is INTENTIONALLY NOT PROVIDED:
#   At aux_recon_weight=0 the recon branch is gated off (lejepa_module.py:460),
#   so the decoder gets no gradient regardless of freeze_decoder; A2's encoder ≡
#   A1's encoder (proven redundant). Do NOT author an A2 config.
#
# ACCOUNT/QOS CONVENTION (current as of 2026-06-24):
#   --account=<slurm-account> (<cluster-user> near-exhausted)
#   NO --qos line (<slurm-account> has only normal QOS; the gpu-specific qos causes Invalid qos error)
#   Data path unchanged: /scratch/<cluster-user>/cliu238/fomo26/ (billing-independent)
# (See CLAUDE.md memory )
#
# A1 is a CONFIG-ONLY delta from v3 (no new code), so NO smoke required.
# Monitor proj_std health during first 500 steps:
#   grep "proj_std\|dead_dims" $FOMO_ROOT/logs/pretrain-lejepa-a-<JOBID>.out | head -30
#   PASS: proj_std > 0.05 (healthy — A1 is pure SIGReg+invariance, no recon stabiliser)
#   WARN: proj_std in [0.01, 0.05) — watch for collapse (strong augs should prevent)
#   ABORT: proj_std < 0.01 — isotropy collapse; candidate fails Screen 0
#
# Screen-1 (frozen-T3 Ridge probe) after pretrain:
#   CANDIDATE_RUN_ID=<a1_run_id> CANDIDATE_STEM=pretrain_a1_strongaug \
#   CANDIDATE_NAME=a1_strongaug \
#   sbatch cluster/slurm/frozen_probe_t3_candidate.slurm
#   KILL if best_mae_alpha1 > 7.922 (v3 bar). Anchors: v3=7.922 R0=8.629 kaiming=14.407.
#
# 3-seed T3 finetune (arbiter) after Screen-1 survives:
#   for S in 0 1 2; do
#     CANDIDATE_RUN_ID=<a1_run_id> SEED=$S sbatch cluster/slurm/finetune_task3_brainage.slurm
#   done
#   BAR: mean - sd < 4.135 (beat v3 beyond noise)
#
# T+12min launch-health check:
#   grep "DDP\|unused\|OOM\|NaN\|enc shape\|LeJEPASelfSupervisedModule\|aux_recon_weight\|freeze_decoder" \
#     $FOMO_ROOT/logs/pretrain-lejepa-a-<JOBID>.out | head -20
#   Expected: no DDP unused-params error, no OOM, no NaN, enc shape [4,320,5,5,5],
#   lightning_module=LeJEPASelfSupervisedModule, aux_recon_weight=0.0, freeze_decoder=true.
#
# DRY-RUN (before submitting — run on cluster login node):
#   set -a; source $FOMO_ROOT/.env; set +a
#   HYDRA_FULL_ERROR=1 asp_pretrain \
#     --config-name ${CONFIG_NAME:-projects/lejepa/pretrain/lejepa_resenc_b_a1_strongaug} \
#     task=PT902_FOMO300K_HF \
#     hardware.num_devices=4 hardware.num_workers=120 \
#     training.accumulate_grad_batches=8 training.batch_size=4 \
#     logger.wandb_logging=false --cfg job
#   Verify: lightning._lightning_module.aux_recon_weight: 0.0
#   Verify: lightning._lightning_module.freeze_decoder:   true
#   Verify: lightning._lightning_module.strong_augment:   true
#   Verify: lightning.module: LeJEPASelfSupervisedModule
#
# Run-id capture after job completes:
#   grep "###RUN-ID=" $FOMO_ROOT/logs/pretrain-lejepa-a-<JOBID>.out | head -1
#   → record into cluster/sc5_manifest.json phase11.candidates.a1_strongaug.pretrain_run_id
#
# RESUME a crashed run:
#   sbatch pretrain_lejepa_a.slurm + append run_id=<id> to the asp_pretrain line.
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

# Default config: A1 strongaug; override via CONFIG_NAME env var for future ablation siblings.
_CFG=${CONFIG_NAME:-projects/lejepa/pretrain/lejepa_resenc_b_a1_strongaug}

echo "Phase-11 A1 pretrain: config=${_CFG}"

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
#   grep "###RUN-ID=" $FOMO_ROOT/logs/pretrain-lejepa-a-${SLURM_JOB_ID}.out | head -1
