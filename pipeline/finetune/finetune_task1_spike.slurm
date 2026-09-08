#!/bin/bash
#SBATCH --job-name=fomo26-task1-spike
#SBATCH --partition=a100,l40s,nvl    # multi-partition: SLURM starts on whichever frees first (l40s 48G fits — OOM was host RAM, not GPU). a100-only guaranteed next-day; this broadens backfill surface
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>           # PI account (NO `_gpu` suffix — verified via sacctmgr 2026-05-24; QOS=qos_gpu is what allows the GPU partition)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11          # a100: 11 CPU/GPU × 1 GPU = 11
#SBATCH --mem=96G                    # safe ~3-4x margin over real ~25-40G footprint at num_workers=8 (job 1487660 OOM'd at 117G with 40 workers); kept small so the job backfills (200G blocked backfill → job 1488063 slipped to next-day)
#SBATCH --time=1:30:00               # real run ~1h (50 epochs); short walltime improves backfill fit
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/finetune-task1-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/finetune-task1-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Task-1 finetune spike (PRE-02): validates the R0 checkpoint-load pipeline.
#
# PREREQUISITE: R0 pretrain job must have completed and produced last.ckpt.
# Find the run_id from pretrain job output:
#   grep "Version:" $FOMO_ROOT/logs/pretrain-*.out | tail -1
# Or use checkpoint_path=/abs/path/to/last.ckpt if detect_id resolution fails:
#   checkpoint_path=$ASPARAGUS_MODELS/<nested_path>/checkpoints/last.ckpt
#
# MODEL NOTE: +model=resenc_unet_b_clsreg (NOT resenc_unet_b)
#   asp_finetune_cls instantiates model._cls_net (finetune_cls.py:101).
#   resenc_unet_b has no cls_net field → KeyError at runtime.
#   resenc_unet_b_clsreg sets cls_net=resenc_unet_b_clsreg (configs/model/resenc_unet_b_clsreg.yaml).
#
# SPLIT OVERRIDE (critical): default_finetune_cls.yaml uses split_75_15_10 / TEST_75_15_10.
#   Our asp_split generated split_80_10_10 / TEST_80_10_10 — both must be overridden.
#
# SUCCESS SIGNAL: metrics JSON created at:
#   $ASPARAGUS_MODELS/.../CLS002_FOMO26_Infarct__TEST_80_10_10__best.json
#   (finetune_cls.py:119-123: cfg.test_task + "__" + cfg.data.test_split + "__" + "best.json")
#
# W&B ENTITY NOTE: logger.wandb_entity= is silently ignored by asp_finetune_cls
# for most runs. Entity comes from WANDB_ENTITY env var (loaded from .env).
# ─────────────────────────────────────────────────────────────────────────────

module purge
module load gcc/9.3.0 python/3.11.9   # verified via `module spider python/3.11.9` (needs gcc/9.3.0 prereq)

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate
set -a; source $FOMO_ROOT/.env; set +a

# MANDATORY: DSAI compute nodes block outbound HTTP to api.wandb.ai
export WANDB_MODE=offline

# Workarounds (asparagus/docs/common_issues.md:1-21)
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1

mkdir -p $FOMO_ROOT/logs

cd $FOMO_ROOT

# ─── EDIT: replace with actual R0 run_id from pretrain job output ─────────────
R0_RUN_ID="517521"  # R0 pretrain run_id (SLURM job 1483972; epoch 89 / step 42570 last.ckpt)
# ─── Alternatively, use checkpoint_path for direct path loading: ──────────────
# CKPT_PATH=$(find $ASPARAGUS_MODELS -name "last.ckpt" | grep "PT902_FOMO300K_HF" | sort | tail -1)

HYDRA_FULL_ERROR=1 asp_finetune_cls \
  task=CLS002_FOMO26_Infarct \
  +model=resenc_unet_b_clsreg \
  checkpoint_run_id=$R0_RUN_ID \
  load_checkpoint_name=last.ckpt \
  data.train_split=split_80_10_10 \
  data.test_split=TEST_80_10_10 \
  data.fold=0 \
  training.epochs=50 \
  hardware.num_workers=8 \
  logger.wandb_logging=false

# ─── Verify success: metrics JSON must exist ──────────────────────────────────
echo ""
echo "Checking for metrics JSON..."
METRICS_JSON=$(find $ASPARAGUS_MODELS -name "*CLS002*TEST_80_10_10*best.json" 2>/dev/null | sort | tail -1)
if [ -n "$METRICS_JSON" ]; then
  echo "SUCCESS: metrics JSON found at: $METRICS_JSON"
  python3 -c "import json; d=json.load(open('$METRICS_JSON')); print('Metrics:', json.dumps(d, indent=2))"
else
  echo "WARNING: metrics JSON not found — check SLURM error log for finetune failures"
  # Fallback: look for any CLS002 JSON
  find $ASPARAGUS_MODELS -name "*CLS002*best.json" | sort | tail -3 || true
fi

echo "=== Task-1 spike complete ==="
