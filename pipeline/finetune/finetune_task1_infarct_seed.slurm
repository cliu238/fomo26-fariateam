#!/bin/bash
#SBATCH --job-name=fomo26-ft-t1-seed
#SBATCH --partition=a100,l40s,nvl    # multi-partition backfill (fair-share convention)
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>             # PI account (NO `_gpu` suffix — sacctmgr-verified)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11             # a100: 11 CPU/GPU × 1 GPU (DefCpuPerGPU=11)
#SBATCH --mem=64G                      # actual MaxRSS ~35G at num_workers=8; modest --mem aids backfill
#SBATCH --time=4:00:00                 # epochs=30 ≈ ~40min on few-shot CLS002; headroom for queue/IO
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/ft-t1-seed-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/ft-t1-seed-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Phase 8 prerequisite — Task 1 (CLS002 Infarct) finetune, SEED-PINNED.
#
# WHY: The private-eval harness must LOAD a finetuned T1 cls head. linear_probe
#      runs save NO checkpoint (enable_checkpointing=False, verified 52/52 dirs),
#      and the only pre-existing loadable T1 heads were single-seed v3 (170060,
#      lr=1e-4) and fried R0 (442121/815794, lr=1e-3). This script produces a
#      clean, REPRODUCIBLE 3-seed set per candidate at the locked recipe so the
#      v3-vs-R0 private T1 comparison is fair (same recipe, multi-seed).
#
# This is byte-for-byte the locked finetune_task1_infarct.slurm recipe PLUS an
# explicit training.seed override (the locked script left seed unpinned/random).
# training.seed feeds pl.seed_everything(seed, workers=True) (finetune_cls.py:44).
#
# USAGE (dispatch 6 jobs — v3 seed 0/1/2, R0 seed 0/1/2):
#   CANDIDATE_RUN_ID=89708 SEED=0 sbatch cluster/slurm/finetune_task1_infarct_seed.slurm  # v3
#   CANDIDATE_RUN_ID=89708 SEED=1 sbatch ...
#   CANDIDATE_RUN_ID=89708 SEED=2 sbatch ...
#   CANDIDATE_RUN_ID=517521 SEED=0 sbatch ...                                             # R0
#   CANDIDATE_RUN_ID=517521 SEED=1 sbatch ...
#   CANDIDATE_RUN_ID=517521 SEED=2 sbatch ...
#
# LOCKED RECIPE (Phase-2 post-audit): model.finetune_lr=1e-4 (default 1e-3 fries
# the encoder), training.epochs=30 (few-shot overfits at 100), warmup_epochs=4,
# num_workers=8 (40 OOMs host RAM), batch_size=8, +model=resenc_unet_b_clsreg.
# ─────────────────────────────────────────────────────────────────────────────

if [ -z "${CANDIDATE_RUN_ID:-}" ]; then
    echo "ERROR: CANDIDATE_RUN_ID is not set (89708=v3, 517521=R0)."
    exit 1
fi
if [ -z "${SEED:-}" ]; then
    echo "ERROR: SEED is not set (use 0, 1, or 2)."
    exit 1
fi

module purge
module load gcc/9.3.0 python/3.11.9

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate

# Source .env (asparagus load_dotenv() also does this; explicit for SLURM reliability)
set -a
source $FOMO_ROOT/.env
set +a

export WANDB_MODE=offline
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export NUMEXPR_MAX_THREADS=8

mkdir -p $FOMO_ROOT/logs
cd $FOMO_ROOT

echo "=== Phase 8 prereq: Task-1 CLS002 finetune | CANDIDATE_RUN_ID=${CANDIDATE_RUN_ID} SEED=${SEED} ==="
echo "Recipe: model.finetune_lr=1e-4 training.epochs=30 warmup_epochs=4 training.seed=${SEED} (locked + pinned seed)"
echo ""

HYDRA_FULL_ERROR=1 asp_finetune_cls \
    task=CLS002_FOMO26_Infarct \
    checkpoint_run_id=${CANDIDATE_RUN_ID} \
    +model=resenc_unet_b_clsreg \
    load_checkpoint_name=last.ckpt \
    model.finetune_lr=1e-4 \
    training.epochs=30 \
    training.warmup_epochs=4 \
    training.seed=${SEED} \
    hardware.num_devices=1 \
    hardware.num_workers=8 \
    training.batch_size=8 \
    data.train_split=split_80_10_10 \
    data.test_split=TEST_80_10_10 \
    data.fold=0 \
    logger.wandb_logging=false

echo ""

# ─── Record run_id (with candidate + seed) for the private-eval harness ───────
T1_RUN_ID=$(grep -oE '###RUN-ID=[0-9]+###' $FOMO_ROOT/logs/ft-t1-seed-${SLURM_JOB_ID}.out 2>/dev/null | grep -oE '[0-9]+' | head -1 || true)
if [ -n "$T1_RUN_ID" ]; then
    echo "candidate=${CANDIDATE_RUN_ID} seed=${SEED} task1_run_id=${T1_RUN_ID} job=${SLURM_JOB_ID}" >> $FOMO_ROOT/cluster/private_eval_t1_retrain_runids.txt
    echo "Recorded: candidate=${CANDIDATE_RUN_ID} seed=${SEED} task1_run_id=${T1_RUN_ID}"
else
    echo "WARNING: could not extract run_id — grep '###RUN-ID=' $FOMO_ROOT/logs/ft-t1-seed-${SLURM_JOB_ID}.out"
fi

# ─── Verify metrics JSON produced (finetune_cls auto-runs trainer.test) ───────
echo ""
METRICS_JSON=$(find $ASPARAGUS_MODELS -path "*run_id=${T1_RUN_ID}*" -name "*CLS002*TEST_80_10_10*best.json" 2>/dev/null | head -1)
if [ -n "$METRICS_JSON" ]; then
    echo "SUCCESS metrics: $METRICS_JSON"
    python3 -c "import json; d=json.load(open('$METRICS_JSON')); print(json.dumps(d, indent=2))" || true
else
    echo "WARNING: metrics JSON not found for run_id=${T1_RUN_ID} — check error log"
fi

echo ""
echo "=== Task-1 seed=${SEED} candidate=${CANDIDATE_RUN_ID} complete ==="
