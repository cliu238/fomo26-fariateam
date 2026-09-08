#!/bin/bash
#SBATCH --job-name=fomo26-ft-task3-brainage
#SBATCH --partition=a100,l40s,nvl    # multi-partition: SLURM starts on whichever frees first (fair-share backfill convention)
#SBATCH --account=<slurm-account> # <cluster-user> core-usage near-exhausted 2026-06-24 → <slurm-account>
                                       # NOTE: <slurm-account> has ONLY `normal` QOS — qos_gpu line REMOVED (Invalid qos under <slurm-account>); default qos schedules GPU fine
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11             # a100: 11 CPU/GPU × 1 GPU = 11 (DefCpuPerGPU=11)
#SBATCH --mem=128G
#SBATCH --time=6:00:00                 # epochs=50 on REGR002 (n_train ~395); modest --time aids backfill
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/ft-task3-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/ft-task3-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Phase 3 — Task 3: REGR002 Brain age finetune (FT-03)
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
#   CANDIDATE_RUN_ID=89708 sbatch cluster/slurm/finetune_task3_brainage.slurm
#   CANDIDATE_RUN_ID=517521 sbatch cluster/slurm/finetune_task3_brainage.slurm  # fallback (R0)
#
# Entry point:  asp_finetune_reg  (finetune_reg.py:101 uses model._cls_net)
# Model:        +model=resenc_unet_b_clsreg
#               WHY _clsreg (not "_reg", not plain resenc_unet_b):
#               finetune_reg.py:101 instantiates cfg.model._cls_net — IDENTICAL to
#               finetune_cls. There is NO separate reg net in asparagus.
#               (CLAUDE.md: "reg needs resenc_unet_b_clsreg, not a reg model")
#
# n_modalities=1, n_classes=1 for REGR002 (brain age in years, t1 input)
#
# METRIC GOTCHA: Do NOT use the asparagus reg-test CLI to evaluate this model.
#                That entry point aliases to the cls test pipeline (CLAUDE.md
#                Decision Log) and produces classification metrics, not regression.
# Task-3 metrics are computed in-wrapper/offline.
#
# Flag note:    Task 3 uses --t1 in predict.py (NOT --t1w which is Task 5).
#               Different modality flags — Phase-4 argparse mismatch = silent wrong input.
#
# Splits:       split_80_10_10 / TEST_80_10_10 (Phase 0 — asp_process auto-generates both)
#               Default finetune_reg.yaml uses split_75_15_10 — MUST override both.
#
# Success:      Metrics JSON at $ASPARAGUS_MODELS/.../REGR002_FOMO26_BrainAge__TEST_80_10_10__best.json
#               (finetune_reg.py:153 calls trainer.test, but JSON may contain wrong metric
# labels — see METRIC GOTCHA above; verify with offline MAE/R2 script per an earlier plan)
#
# ─── LOCKED RECIPE (validated through Phase 2 post-audit) ─────────────────────
#   model.finetune_lr=1e-4              — asparagus default 1e-3 washed pretrain signal:
#                                          - At lr=1e-3 (5 seeds): R0=5.70, LeJEPA=6.12, Random=5.65 (frying)
#                                          - At lr=1e-4 (3 seeds): R0=4.97, LeJEPA=4.72, Random=5.84 (Δ≈1 MAE)
# (.md +
#                                                   c-experiment-lr1e4-confirms-frying.md)
#   training.epochs=50                  — REGR002 n_train ~395 (much larger than cls/seg few-shot);
#                                          50 epochs is asparagus reg default and was sane in Phase 2
#                                          (no reg overfit observed at 50; reg has no decoder, simpler loss landscape)
#   training.warmup_epochs=4            — added (default 0) to stabilise lr=1e-4 start
#   hardware.num_workers=8              — 40 workers blew up host RAM to ~117GB MaxRSS
#                                          (CONVENTIONS.md: workers ≤ allocated CPUs)
#   hardware.num_devices=1              — single-GPU; reg is light-family
#   training.batch_size=8               — standard; global_batch auto-recomputes
#   data.train_split=split_80_10_10     — Phase-0 split files (override default split_75_15_10)
#   data.test_split=TEST_80_10_10       — auto-produced TEST split
#   logger.wandb_logging=false          — DSAI compute nodes block api.wandb.ai; sync from login node after
#
# NOTE: decoder_warmup_epochs NOT set — reg has no decoder (uses _cls_net regression head).
# Setting it would error or be ignored; we explicitly omit per CLAUDE.md model-variant note.
#
# DRY-RUN FIRST (validate config composition on the login node before submit):
#   set -a; source $FOMO_ROOT/.env; set +a
#   HYDRA_FULL_ERROR=1 asp_finetune_reg \
#     task=REGR002_FOMO26_BrainAge \
#     checkpoint_run_id=${CANDIDATE_RUN_ID} \
#     +model=resenc_unet_b_clsreg \
#     model.finetune_lr=1e-4 \
#     training.epochs=50 training.warmup_epochs=4 \
#     hardware.num_devices=1 hardware.num_workers=8 training.batch_size=8 \
#     data.train_split=split_80_10_10 data.test_split=TEST_80_10_10 \
#     --cfg job   # dry-run: print resolved config, no training
# ─────────────────────────────────────────────────────────────────────────────

# Require CANDIDATE_RUN_ID — never hardcode; leaves R0 fallback available via env override
if [ -z "${CANDIDATE_RUN_ID:-}" ]; then
    echo "ERROR: CANDIDATE_RUN_ID is not set."
    echo "Usage: CANDIDATE_RUN_ID=89708 sbatch cluster/slurm/finetune_task3_brainage.slurm   # LeJEPA-v3 (current lock)"
    echo "       CANDIDATE_RUN_ID=517521 sbatch cluster/slurm/finetune_task3_brainage.slurm  # R0 fallback"
    exit 1
fi
# Reproducible seed knob (Phase-11 multi-seed T3 protocol):
#   SEED=0 CANDIDATE_RUN_ID=<id> sbatch ... → training.seed=0 (pl.seed_everything)
#   SEED=1 CANDIDATE_RUN_ID=<id> sbatch ... → training.seed=1
#   SEED=2 CANDIDATE_RUN_ID=<id> sbatch ... → training.seed=2
# If SEED is unset, defaults to 42 (still reproducible; prefer explicit SEED=0/1/2).
echo "SEED=${SEED:-42} (training.seed=${SEED:-42} will be passed to pl.seed_everything)"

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

echo "Running Phase 3 Task-3 finetune for CANDIDATE_RUN_ID=${CANDIDATE_RUN_ID}"
echo "Task: REGR002_FOMO26_BrainAge (FT-03)"
echo "Recipe: model.finetune_lr=1e-4 training.epochs=50 warmup_epochs=4 (locked Phase-2 post-audit)"
echo ""

# ─── Task 3: REGR002_FOMO26_BrainAge ─────────────────────────────────────────
echo "=== Finetune: REGR002_FOMO26_BrainAge (task 3) ==="

HYDRA_FULL_ERROR=1 asp_finetune_reg \
    task=REGR002_FOMO26_BrainAge \
    checkpoint_run_id=${CANDIDATE_RUN_ID} \
    +model=resenc_unet_b_clsreg \
    load_checkpoint_name=last.ckpt \
    model.finetune_lr=1e-4 \
    training.epochs=50 \
    training.warmup_epochs=4 \
    training.seed=${SEED:-42} \
    hardware.num_devices=1 \
    hardware.num_workers=8 \
    training.batch_size=8 \
    data.train_split=split_80_10_10 \
    data.test_split=TEST_80_10_10 \
    data.fold=0 \
    logger.wandb_logging=false

echo ""

# ─── Record reg task3 run_id from log ────────────────────────────────────────
TASK3_RUN_ID=$(grep -oE '###RUN-ID=[0-9]+###' $FOMO_ROOT/logs/ft-task3-${SLURM_JOB_ID}.out 2>/dev/null | grep -oE '[0-9]+' | head -1 || true)

if [ -n "$TASK3_RUN_ID" ]; then
    echo "task3_run_id=${TASK3_RUN_ID} task=REGR002_FOMO26_BrainAge pretrain=${CANDIDATE_RUN_ID}" >> $FOMO_ROOT/cluster/manifest_updates.txt
    echo "Recorded to manifest_updates.txt: task3_run_id=${TASK3_RUN_ID} (REGR002/BrainAge)"
else
    echo "WARNING: could not extract task3 run_id — update manifest_updates.txt manually."
    echo "  grep '###RUN-ID=' $FOMO_ROOT/logs/ft-task3-${SLURM_JOB_ID}.out | head -1"
fi

# ─── Verify metrics JSON was produced ────────────────────────────────────────
echo ""
echo "Checking for Task-3 JSON (note: may have cls metric labels — use offline MAE script per an earlier plan)..."
METRICS_JSON=$(find $ASPARAGUS_MODELS -name "*REGR002*TEST_80_10_10*best.json" 2>/dev/null | sort | tail -1)
if [ -n "$METRICS_JSON" ]; then
    echo "SUCCESS: metrics JSON found at: $METRICS_JSON"
    python3 -c "import json; d=json.load(open('$METRICS_JSON')); print('Metrics:', json.dumps(d, indent=2))" || true
else
    echo "WARNING: metrics JSON not found — check SLURM error log for finetune failures"
    find $ASPARAGUS_MODELS -name "*REGR002*best.json" 2>/dev/null | sort | tail -3 || true
fi

echo ""
echo "=== Task-3 finetune complete (FT-03). Run offline MAE/R2 evaluation. ==="
echo "After job completes: sync W&B from login node:"
echo "  cd $FOMO_ROOT && wandb sync wandb/offline-run-*"
