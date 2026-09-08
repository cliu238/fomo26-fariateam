#!/bin/bash
#SBATCH --job-name=fomo26-ft-task5-polymicrogyria
#SBATCH --partition=a100,l40s,nvl    # multi-partition: SLURM starts on whichever frees first (fair-share backfill convention)
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>             # PI account (NO `_gpu` suffix — sacctmgr-verified)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11             # a100: 11 CPU/GPU × 1 GPU = 11 (DefCpuPerGPU=11)
#SBATCH --mem=128G
#SBATCH --time=2:00:00                 # epochs=30 ≈ ~20-30min on CLS003 (small cohort); modest --time aids backfill
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/ft-task5-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/ft-task5-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Phase 3 — Task 5: CLS003 Polymicrogyria finetune (FT-05)
#
# Loads the SINGLE locked checkpoint (Phase 2 lock — single sha256 across all 7
# submission containers per FOMO26 DQ rule R4).
#
# CURRENT LOCKED STEM (2026-06-03 FLIP): LeJEPA-v3 run_id=89708
#   sha256 = 9919fb1e300e3afff17313821b72d14d4a9d41a18aadb32ae25a482ef1c8dab1
# FALLBACK (on disk): R0 run_id=517521
#   sha256 = d9b8780f059ae78b6f73754a4a6916397dfad2c8b9b828753596df3f63a92ae6
#
# USAGE:
#   CANDIDATE_RUN_ID=89708 sbatch cluster/slurm/finetune_task5_polymicrogyria.slurm
#   CANDIDATE_RUN_ID=517521 sbatch cluster/slurm/finetune_task5_polymicrogyria.slurm  # fallback (R0)
#
# Entry point:  asp_finetune_cls  (finetune_cls.py:101 uses model._cls_net)
# Model:        +model=resenc_unet_b_clsreg  (has cls_net field)
#               NOT resenc_unet_b — that variant leaves _cls_net empty (silent wrong head)
#
# Splits:       split_80_10_10 / TEST_80_10_10 (produced in Phase 0 by asp_process)
#               Default finetune_cls.yaml uses split_75_15_10 — MUST override both.
#
# Task notes:   CLS003 n_modalities=1 (t1w), n_classes=2 (binary polymicrogyria classification).
#               Source data was materialized in Phase 0 via Task_5_extract.py (B8) which extracts
#               one T1 image per subject from PPMR source before asp_process. CLS003 cohort is the
#               SMALLEST among finetune tasks — this is the highest val/test gap risk; reviewer
#               must check val vs test AUC carefully.
#
# Success:      Metrics JSON at $ASPARAGUS_MODELS/.../CLS003_FOMO26_Polymicrogyria__TEST_80_10_10__best.json
#               (finetune_cls.py:153 auto-runs trainer.test on best.ckpt at job end)
#
# Phase-2 baseline (R0 probe, run 791275): task5 probe AUROC=1.0 — but this was on tiny test split (~3-5
# subjects) and is NOT a robust signal.
# Treat any finetune AUC result here as noisy; absolute differences below ~0.10 are within seed noise.
#
# ─── LOCKED RECIPE (validated through Phase 2 post-audit) ─────────────────────
#   model.finetune_lr=1e-4              — asparagus default 1e-3 fries the encoder
#   training.epochs=30                  — FOMO26 few-shot sets overfit at 100 epochs
#   training.warmup_epochs=4            — proportional to 30-epoch budget; stabilises lr=1e-4 start
#   hardware.num_workers=8              — 40 workers blew up host RAM to ~117GB MaxRSS (job 1487660 OOM)
#                                          (CONVENTIONS.md: workers ≤ allocated CPUs; 8 keeps ~35GB)
#   hardware.num_devices=1              — single-GPU finetune (cls family is light)
#   training.batch_size=8               — standard; global_batch auto-recomputes
#   data.train_split=split_80_10_10     — Phase-0 split files (override default split_75_15_10)
#   data.test_split=TEST_80_10_10       — auto-produced TEST split (asp_process)
#   logger.wandb_logging=false          — DSAI compute nodes block api.wandb.ai; sync from login node after
#
# Val/test gap: CLS003 is the smallest cohort among Phase-3 tasks — watch val vs test AUC closely.
#               If val >>> test, recipe may need further epoch trimming (overfit signal).
#
# DRY-RUN FIRST (validate config composition on the login node before submit):
#   set -a; source $FOMO_ROOT/.env; set +a
#   HYDRA_FULL_ERROR=1 asp_finetune_cls \
#     task=CLS003_FOMO26_Polymicrogyria \
#     +model=resenc_unet_b_clsreg \
#     checkpoint_run_id=${CANDIDATE_RUN_ID} \
#     model.finetune_lr=1e-4 \
#     training.epochs=30 training.warmup_epochs=4 \
#     hardware.num_devices=1 hardware.num_workers=8 training.batch_size=8 \
#     data.train_split=split_80_10_10 data.test_split=TEST_80_10_10 \
#     --cfg job   # dry-run: print resolved config, no training
# ─────────────────────────────────────────────────────────────────────────────

# Require CANDIDATE_RUN_ID — never hardcode; leaves R0 fallback available via env override
if [ -z "${CANDIDATE_RUN_ID:-}" ]; then
    echo "ERROR: CANDIDATE_RUN_ID is not set."
    echo "Usage: CANDIDATE_RUN_ID=89708 sbatch cluster/slurm/finetune_task5_polymicrogyria.slurm   # LeJEPA-v3 (current lock)"
    echo "       CANDIDATE_RUN_ID=517521 sbatch cluster/slurm/finetune_task5_polymicrogyria.slurm  # R0 fallback"
    exit 1
fi

module purge
module load gcc/9.3.0 python/3.11.9   # verified via `module spider python/3.11.9` (needs gcc/9.3.0 prereq)

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate

# Source .env (asparagus load_dotenv() also does this; explicit for SLURM reliability)
set -a
source $FOMO_ROOT/.env
set +a

# MANDATORY: DSAI compute nodes block outbound HTTP to api.wandb.ai
export WANDB_MODE=offline

# Workarounds (asparagus/docs/common_issues.md:1-21)
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export NUMEXPR_MAX_THREADS=8

mkdir -p $FOMO_ROOT/logs

cd $FOMO_ROOT

echo "Running Phase 3 Task-5 finetune for CANDIDATE_RUN_ID=${CANDIDATE_RUN_ID}"
echo "Task: CLS003_FOMO26_Polymicrogyria (FT-05)"
echo "Recipe: model.finetune_lr=1e-4 training.epochs=30 warmup_epochs=4 (locked Phase-2 post-audit)"
echo ""

# ─── Task 5: CLS003_FOMO26_Polymicrogyria ────────────────────────────────────
echo "=== Finetune: CLS003_FOMO26_Polymicrogyria (task 5) ==="

HYDRA_FULL_ERROR=1 asp_finetune_cls \
    task=CLS003_FOMO26_Polymicrogyria \
    checkpoint_run_id=${CANDIDATE_RUN_ID} \
    +model=resenc_unet_b_clsreg \
    load_checkpoint_name=last.ckpt \
    model.finetune_lr=1e-4 \
    training.epochs=30 \
    training.warmup_epochs=4 \
    hardware.num_devices=1 \
    hardware.num_workers=8 \
    training.batch_size=8 \
    data.train_split=split_80_10_10 \
    data.test_split=TEST_80_10_10 \
    data.fold=0 \
    logger.wandb_logging=false

echo ""

# ─── Record cls task5 run_id from log ────────────────────────────────────────
TASK5_RUN_ID=$(grep -oE '###RUN-ID=[0-9]+###' $FOMO_ROOT/logs/ft-task5-${SLURM_JOB_ID}.out 2>/dev/null | grep -oE '[0-9]+' | head -1 || true)

if [ -n "$TASK5_RUN_ID" ]; then
    echo "task5_run_id=${TASK5_RUN_ID} task=CLS003_FOMO26_Polymicrogyria pretrain=${CANDIDATE_RUN_ID}" >> $FOMO_ROOT/cluster/manifest_updates.txt
    echo "Recorded to manifest_updates.txt: task5_run_id=${TASK5_RUN_ID} (CLS003/Polymicrogyria)"
else
    echo "WARNING: could not extract task5 run_id — update manifest_updates.txt manually."
    echo "  grep '###RUN-ID=' $FOMO_ROOT/logs/ft-task5-${SLURM_JOB_ID}.out | head -1"
fi

# ─── Verify metrics JSON was produced ────────────────────────────────────────
echo ""
echo "Checking for Task-5 metrics JSON..."
METRICS_JSON=$(find $ASPARAGUS_MODELS -name "*CLS003*TEST_80_10_10*best.json" 2>/dev/null | sort | tail -1)
if [ -n "$METRICS_JSON" ]; then
    echo "SUCCESS: metrics JSON found at: $METRICS_JSON"
    python3 -c "import json; d=json.load(open('$METRICS_JSON')); print('Metrics:', json.dumps(d, indent=2))" || true
else
    echo "WARNING: metrics JSON not found — check SLURM error log for finetune failures"
    find $ASPARAGUS_MODELS -name "*CLS003*best.json" 2>/dev/null | sort | tail -3 || true
fi

echo ""
echo "=== Task-5 finetune complete (FT-05) ==="
echo "After job completes: sync W&B from login node:"
echo "  cd $FOMO_ROOT && wandb sync wandb/offline-run-*"
