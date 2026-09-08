#!/bin/bash
#SBATCH --job-name=fomo26-ft-task4-trigeminal
#SBATCH --partition=a100,l40s,nvl    # multi-partition: SLURM starts on whichever frees first (fair-share backfill convention)
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>             # PI account (NO `_gpu` suffix — sacctmgr-verified)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11             # a100: 11 CPU/GPU × 1 GPU = 11 (DefCpuPerGPU=11)
#SBATCH --mem=128G
#SBATCH --time=8:00:00                 # epochs=30 ≈ 2.5-4h on SEG010 (smaller cohort than SEG009) + 120s/case test pass; backfill-friendly
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/ft-task4-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/ft-task4-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Phase 3 — Task 4: SEG010 Trigeminal Neuralgia finetune (FT-04)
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
#   CANDIDATE_RUN_ID=89708 sbatch cluster/slurm/finetune_task4_trigeminal.slurm
#   CANDIDATE_RUN_ID=517521 sbatch cluster/slurm/finetune_task4_trigeminal.slurm  # fallback (R0)
#
# Entry point:  asp_finetune_seg  (finetune_seg.py:107 uses model._seg_net)
# Model:        +model=resenc_unet_b  (plain — has seg_net field)
#               NOT resenc_unet_b_clsreg — that variant leaves _seg_net empty (silent wrong head)
#
# Leaderboard weight: ~25% (seg tasks 2+4 = 50% combined score; verified fomo26.github.io)
# n_modalities=1, n_classes=3 for SEG010 (3-class trigeminal seg, t1w input)
# Per-class: SEG010 fg classes "1" and "2" (background = "0"). Final SC5 seg metric = mean of fg classes.
#
# R5 (seg timing gate): After this job + Task 2 complete, the seg timing profiler
# MUST run before Phase 4. 120s/case on H100 is the
#                       hard exit criterion. Levers: patch size, sliding-window
#                       overlap (set in Phase-4 predict.py wrapper), bf16.
#
# Splits:       split_80_10_10 / TEST_80_10_10 (Phase 0 — asp_process auto-generates both)
#               Default finetune_seg.yaml uses split_75_15_10 — MUST override both.
#
# Success:      Metrics JSON at $ASPARAGUS_MODELS/.../SEG010_FOMO26_TrigeminalNeuralgia__TEST_80_10_10__best.json
#               (finetune_seg.py:153 auto-runs trainer.test on best.ckpt at job end)
#               PASS = mean.<fg-class>.dice > 0.05 for at least one fg class AND val/dice_* does NOT collapse
#               after warmup (per-class JSON nests at d["mean"]["<class>"]["dice"]).
#
# Phase-2 baseline (1e-3 ref, run 314959): class-1 Dice=0.31, class-2=0.26 — SEG010 does NOT exhibit
# the SEG009 catastrophic-forgetting failure at 1e-3.
# For methodological uniformity with SEG009 (must use same LR across R0 & LeJEPA for fair compare),
# we still apply lr=1e-4 here. Watch the resulting Dice — if it drops vs the 1e-3 baseline, that is
# expected on SEG010 (LR sweet spot is task-dependent; uniformity > per-task tuning for SC5 fairness).
#
# ─── LOCKED RECIPE (validated through Phase 2 post-audit) ─────────────────────
#   model.finetune_lr=1e-4              — asparagus default 1e-3 fries the ~90M pretrained
# encoder on SEG009;
#                                          applied uniformly for SC5 fairness even though SEG010 tolerated 1e-3
#   training.epochs=30                  — FOMO26 few-shot sets overfit at 100 epochs
#   training.warmup_epochs=4            — proportional to 30-epoch budget
#   training.decoder_warmup_epochs=2    — seg-specific knob (decoder warms first); 4+2 < 30 budget
#                                          (lr scheduler asserts total_warmup < epochs; cosine after)
#   hardware.num_workers=8              — 40 workers blew up host RAM to ~117GB MaxRSS (job 1487660 OOM)
#                                          (CONVENTIONS.md: workers ≤ allocated CPUs)
#   hardware.num_devices=1              — single-GPU finetune; multi-GPU not needed for 30-epoch budget
#   training.batch_size=8               — standard; global_batch auto-recomputes
#   data.train_split=split_80_10_10     — Phase-0 split files (override default split_75_15_10)
#   data.test_split=TEST_80_10_10       — auto-produced TEST split
#   logger.wandb_logging=false          — DSAI compute nodes block api.wandb.ai; sync from login node after
#
# DRY-RUN FIRST (validate config composition on the login node before submit):
#   set -a; source $FOMO_ROOT/.env; set +a
#   HYDRA_FULL_ERROR=1 asp_finetune_seg \
#     task=SEG010_FOMO26_TrigeminalNeuralgia \
#     checkpoint_run_id=${CANDIDATE_RUN_ID} \
#     +model=resenc_unet_b \
#     model.finetune_lr=1e-4 \
#     training.epochs=30 training.warmup_epochs=4 training.decoder_warmup_epochs=2 \
#     hardware.num_devices=1 hardware.num_workers=8 training.batch_size=8 \
#     data.train_split=split_80_10_10 data.test_split=TEST_80_10_10 \
#     --cfg job   # dry-run: print resolved config, no training
# ─────────────────────────────────────────────────────────────────────────────

# Require CANDIDATE_RUN_ID — never hardcode; leaves R0 fallback available via env override
if [ -z "${CANDIDATE_RUN_ID:-}" ]; then
    echo "ERROR: CANDIDATE_RUN_ID is not set."
    echo "Usage: CANDIDATE_RUN_ID=89708 sbatch cluster/slurm/finetune_task4_trigeminal.slurm   # LeJEPA-v3 (current lock)"
    echo "       CANDIDATE_RUN_ID=517521 sbatch cluster/slurm/finetune_task4_trigeminal.slurm  # R0 fallback"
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

echo "Running Phase 3 Task-4 finetune for CANDIDATE_RUN_ID=${CANDIDATE_RUN_ID}"
echo "Task: SEG010_FOMO26_TrigeminalNeuralgia (FT-04)"
echo "Recipe: model.finetune_lr=1e-4 training.epochs=30 warmup_epochs=4 decoder_warmup_epochs=2 (locked Phase-2 post-audit)"
echo ""

# ─── Task 4: SEG010_FOMO26_TrigeminalNeuralgia ───────────────────────────────
echo "=== Finetune: SEG010_FOMO26_TrigeminalNeuralgia (task 4) ==="

HYDRA_FULL_ERROR=1 asp_finetune_seg \
    task=SEG010_FOMO26_TrigeminalNeuralgia \
    checkpoint_run_id=${CANDIDATE_RUN_ID} \
    +model=resenc_unet_b \
    load_checkpoint_name=last.ckpt \
    model.finetune_lr=1e-4 \
    training.epochs=30 \
    training.warmup_epochs=4 \
    training.decoder_warmup_epochs=2 \
    hardware.num_devices=1 \
    hardware.num_workers=8 \
    training.batch_size=8 \
    data.train_split=split_80_10_10 \
    data.test_split=TEST_80_10_10 \
    data.fold=0 \
    logger.wandb_logging=false

echo ""

# ─── Record seg task4 run_id from log ────────────────────────────────────────
TASK4_RUN_ID=$(grep -oE '###RUN-ID=[0-9]+###' $FOMO_ROOT/logs/ft-task4-${SLURM_JOB_ID}.out 2>/dev/null | grep -oE '[0-9]+' | head -1 || true)

if [ -n "$TASK4_RUN_ID" ]; then
    echo "task4_run_id=${TASK4_RUN_ID} task=SEG010_FOMO26_TrigeminalNeuralgia pretrain=${CANDIDATE_RUN_ID}" >> $FOMO_ROOT/cluster/manifest_updates.txt
    echo "Recorded to manifest_updates.txt: task4_run_id=${TASK4_RUN_ID} (SEG010/Trigeminal)"
else
    echo "WARNING: could not extract task4 run_id — update manifest_updates.txt manually."
    echo "  grep '###RUN-ID=' $FOMO_ROOT/logs/ft-task4-${SLURM_JOB_ID}.out | head -1"
fi

# ─── Verify metrics JSON was produced ────────────────────────────────────────
echo ""
echo "Checking for Task-4 metrics JSON..."
METRICS_JSON=$(find $ASPARAGUS_MODELS -name "*SEG010*TEST_80_10_10*best.json" 2>/dev/null | sort | tail -1)
if [ -n "$METRICS_JSON" ]; then
    echo "SUCCESS: metrics JSON found at: $METRICS_JSON"
    python3 -c "import json; d=json.load(open('$METRICS_JSON')); print('Metrics:', json.dumps(d, indent=2))" || true
else
    echo "WARNING: metrics JSON not found — check SLURM error log for finetune failures"
    find $ASPARAGUS_MODELS -name "*SEG010*best.json" 2>/dev/null | sort | tail -3 || true
fi

echo ""
echo "=== Task-4 finetune complete (FT-04). NEXT: seg timing profiler. ==="
echo "After job completes: sync W&B from login node:"
echo "  cd $FOMO_ROOT && wandb sync wandb/offline-run-*"
