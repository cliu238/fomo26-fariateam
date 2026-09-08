#!/bin/bash
# FOMO26 — One-shot directory layout creation on DSAI scratch.
# Run ONCE on the login node BEFORE any preprocessing or training.
# Idempotent: mkdir -p and conditional mv are safe to re-run.
#
# ORDERING REQUIREMENT (C2/R16/R17):
#   reorg (this script) → .env → splits
#   asp_update_paths deletes split JSON if reorg happens after splits are generated.

set -euo pipefail

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26

# ─── Create FOMO_ROOT directory tree ─────────────────────────────────────────
mkdir -p $FOMO_ROOT/{fomo_env,logs,models,results,raw_labels,processed_data}
mkdir -p $FOMO_ROOT/raw/hf_data/PT902_FOMO300K_HF
mkdir -p $FOMO_ROOT/task_raw/{Task_1/Task_1,Task_2/Task_2,Task_3/Task_3,Task_4,Task_5}
mkdir -p $FOMO_ROOT/fomo50k_isolated

echo "Directory tree created at $FOMO_ROOT"

# ─── FOMO50K isolation (MUST run BEFORE PT902) ───────────────────────────────
# FOMO50K is a subset of FOMO300K (45K ⊂ 50K ⊂ 300K).
# PT902 sweeps all PT*/ds* subdirs under --input_dir; FOMO50K must be outside
# that dir before running PT902 to avoid contaminating paths.json.
#
# PT902:234-256: iterates dirs starting with "PT", sub-dirs starting with "ds".
# Any FOMO50K path inside the PT902 input dir will end up in paths.json and
# contaminate the pretrain split — causing DQ under challenge rule R4.
#
# If FOMO50K is currently inside the FOMO300K download dir, move it now:
# (Adjust source path to wherever the FOMO50K data actually landed after download)
FOMO50K_SRC=$FOMO_ROOT/raw/hf_data/fomo50k   # EDIT if the actual path differs
if [ -d "$FOMO50K_SRC" ]; then
  mv "$FOMO50K_SRC" $FOMO_ROOT/fomo50k_isolated/
  echo "FOMO50K isolated to: $FOMO_ROOT/fomo50k_isolated"
else
  echo "FOMO50K not found at $FOMO50K_SRC — verify it is not inside the FOMO300K input dir"
  echo "If FOMO50K is stored elsewhere, move it manually to: $FOMO_ROOT/fomo50k_isolated/"
fi

# ─── Create symlink: PT902 output → ASPARAGUS_DATA ───────────────────────────
# PT902 --unzip_only writes paths.json INTO --input_dir (PT902:232).
# ASPARAGUS_DATA must be the PARENT of the dataset folder.
# Solution: symlink the PT902 folder into processed_data/ so ASPARAGUS_DATA
# can remain as processed_data/ (clean separation of raw and processed).
SYMLINK_TARGET=$FOMO_ROOT/processed_data/PT902_FOMO300K_HF
SYMLINK_SRC=$FOMO_ROOT/raw/hf_data/PT902_FOMO300K_HF
if [ ! -L "$SYMLINK_TARGET" ]; then
  ln -s "$SYMLINK_SRC" "$SYMLINK_TARGET"
  echo "Symlink created: $SYMLINK_TARGET -> $SYMLINK_SRC"
else
  echo "Symlink already exists: $SYMLINK_TARGET"
fi

echo ""
echo "=== SETUP COMPLETE ==="
echo "Next steps (in order):"
echo "  1. Copy cluster/env_template.env to $FOMO_ROOT/.env; fill in WANDB_API_KEY"
echo "  2. Run cluster/install_runbook.sh to create the venv"
echo "  3. Verify FOMO300K download complete (scan count >= 306,207)"
echo "  4. sbatch cluster/slurm/preprocess.slurm"
echo "  5. (After preprocess completes) sbatch cluster/slurm/pretrain_r0.slurm"
