#!/bin/bash
#SBATCH --job-name=lejepa_smoke_cx
#SBATCH --partition=nvl               # nvl-96GB ONLY — faithful 4-GPU pre-flight. Prior 2-GPU smoke under-tested world-size
                                      # memory; job 1686645 OOM'd on 80GB A100 (4-GPU NCCL buffers + cx_xmodal). Pin to nvl to
                                      # match full pretrain environment exactly. L40S also excluded (44GB OOM job 1686641).
#SBATCH --account=<slurm-account>             # <cluster-user> near-exhausted 2026-06-24; <slurm-account> normal QOS only
                                      # NOTE: NO --qos line — <slurm-account> has ONLY normal QOS; --qos=qos_gpu is Invalid qos → submit fail
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=16             # 16 CPU/GPU × 4 GPU = 64 CPUs; nvl has 31 CPU/GPU; matches full pretrain layout
#SBATCH --mem=240G
#SBATCH --time=0-02:00:00             # 2h safety margin for ~30 min smoke (max_samples=12000)
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/smoke-lejepa-cx-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/smoke-lejepa-cx-%j.err
#SBATCH --exclude=l06,n06,n08        # bad GPU-init nodes (l06 ECC; n06 C5 smoke; n08 CUDA-init num_gpus= empty — killed 1687817/1687830 + others in <10s)

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Phase-12 cx_xmodal 4-GPU nvl Faithful Smoke — PRE-FLIGHT GATE.
#
# Purpose: FAITHFUL 4-GPU nvl pre-flight for cross-modal disentanglement config.
# The prior 2-GPU smoke (run 523554) under-tested world-size memory — full pretrain
# job 1686645 OOM'd on 80GB A100 because a100,nvl scheduling let it land off-nvl.
# This smoke exercises the SAME 4-GPU world-size and nvl-only partition as the
# full pretrain so that 4-GPU NCCL buffer + cx_xmodal activation memory is verified
# on the actual 96GB target card before committing 71h walltime.
#
# num_devices=4, nvl-only, same env vars + fail-fast guard as full pretrain.
# max_samples=12000, steps_per_epoch=100, accumulate_grad_batches=2 → short smoke.
# cross_modal + aux_recon STAY ON (lambda_xmodal=0.1, lamb_xmodal_sig=0.1,
# aux_recon_weight=0.1) so the FULL training_step peak is exercised.
#
# COLLAPSE THRESHOLDS:
#   proj_std < 0.05 at step >= 300      → SMOKE_FAIL (staircase collapse)
#   xmodal_proj_std < 0.05 at any step  → SMOKE_FAIL (cross-modal head collapsed)
#   OOM in stderr                        → SMOKE_FAIL
#   DDP unused-params error              → SMOKE_FAIL
#   fail-fast guard fires (<90GB GPU)    → SMOKE_FAIL (not nvl)
#
# PASS → submit pretrain_lejepa_xmodal.slurm (full 71h pretrain).
# FAIL (OOM on nvl) → STOP; report; a100-fallback would need activation-ckpt code edit.
#
# MONITORING (after job starts):
#   grep "lejepa/proj_std\|lejepa/xmodal_proj_std\|lejepa/dead_dims" \
#     /scratch/<cluster-user>/cliu238/fomo26/logs/smoke-lejepa-cx-<JOBID>.out | head -30
#   xmodal_proj_std should be > 0.3 throughout (consistent with A′ re-smoke 0.33-0.72).
#
# ACCOUNT/QOS: <slurm-account>, normal QOS (NO --qos flag — <slurm-account> does not have qos_gpu).
# DATA PATH: /scratch/<cluster-user>/cliu238/fomo26/ unchanged (billing-independent).
# ─────────────────────────────────────────────────────────────────────────────

module purge
module load gcc/9.3.0 python/3.11.9

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate

set -a
source $FOMO_ROOT/.env
set +a

# pairs.json path: FOMO300K-only (firewall T-12-11; no PRIVATE_EVAL)
PAIRS_JSON=/scratch/<cluster-user>/cliu238/fomo26/cluster/pairs.json

export WANDB_MODE=offline
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export NUMEXPR_MAX_THREADS=16
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_BUFFSIZE=2097152

mkdir -p $FOMO_ROOT/logs

# Fail-fast guard: abort if GPU is not 96GB nvl (same guard as full pretrain)
NODE_GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "Granted $(hostname) GPU total=${NODE_GPU_MEM} MiB"
if [ "${NODE_GPU_MEM:-0}" -lt 90000 ]; then
    echo "FATAL: <90GB GPU (got ${NODE_GPU_MEM} MiB) — not nvl; aborting to avoid 80GB OOM."
    exit 1
fi

cd $FOMO_ROOT

echo "Phase-12 cx_xmodal 4-GPU nvl faithful smoke: config=projects/lejepa/pretrain/lejepa_resenc_b_cx_xmodal"
echo "pairs_json=${PAIRS_JSON}"
echo "max_samples=12000 steps_per_epoch=100 batch_size=4 num_devices=4 accumulate_grad_batches=2"

HYDRA_FULL_ERROR=1 asp_pretrain \
  --config-name projects/lejepa/pretrain/lejepa_resenc_b_cx_xmodal \
  task=PT902_FOMO300K_HF \
  hardware.num_devices=4 \
  hardware.num_workers=16 \
  training.batch_size=4 \
  training.accumulate_grad_batches=2 \
  training.max_samples=12000 \
  training.steps_per_epoch=100 \
  "lightning._data_module.pairs_json=${PAIRS_JSON}" \
  logger.wandb_logging=false \
  logger.log_every_n_steps=20 \
  ${EXTRA_HYDRA_ARGS:-}

echo ""
echo "=== Smoke complete. Extracting collapse metrics: ==="

# Post-smoke: extract proj_std / xmodal_proj_std / dead_dims trajectory
LOG_FILE=/scratch/<cluster-user>/cliu238/fomo26/logs/smoke-lejepa-cx-${SLURM_JOB_ID}.out
grep "lejepa/proj_std\|lejepa/xmodal_proj_std\|lejepa/dead_dims" $LOG_FILE 2>/dev/null | tail -30

# RUN-ID capture
SMOKE_RUN_ID=$(grep -oE '###RUN-ID=[0-9]+###' $LOG_FILE 2>/dev/null | grep -oE '[0-9]+' | head -1 || true)
if [ -n "$SMOKE_RUN_ID" ]; then
    echo "smoke_run_id=${SMOKE_RUN_ID}" >> $FOMO_ROOT/cluster/manifest_updates.txt
    echo "Recorded smoke_run_id=${SMOKE_RUN_ID}"
else
    echo "WARNING: could not extract smoke run_id."
fi

# DDP/OOM check
echo "=== DDP/OOM check ==="
grep -i "parameters that were not used\|out of memory\|CUDA error\|NaN\|nan loss" $LOG_FILE 2>/dev/null | head -10 || echo "No DDP/OOM/NaN errors found."
