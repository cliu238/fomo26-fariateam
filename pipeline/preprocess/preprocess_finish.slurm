#!/bin/bash
#SBATCH --job-name=fomo26-preprocess-finish
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/preprocess-finish-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/preprocess-finish-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 preprocessing — recovery script for SEG010 + CLS003 only.
#
# WHY THIS SCRIPT EXISTS:
#   Job 1483693 (preprocess.slurm) hung mid-SEG010 with --num_workers=40 —
#   asp_process worker pool deadlock (PyTorch multiprocessing + shared WEKA fs).
#   Tasks 1-3 (CLS002, SEG009, REGR002) and Steps 1-4 (PT902, splits, B8 gate)
#   all completed successfully before SEG010. This script re-runs just the
#   missing pieces with --num_workers=8 to avoid the deadlock.
#
# PREREQUISITES (all already done by job 1483693):
#   - venv at $FOMO_ROOT/fomo_env exists
#   - .env at $FOMO_ROOT/.env exists (with corrected WANDB_ENTITY)
#   - PT902 paths.json exists (164,513 scans)
#   - split_99_01_00.json exists for FOMO300K
#   - Task_5 preprocessed/t1.nii.gz exists (48 subjects)
# ─────────────────────────────────────────────────────────────────────────────

module purge
module load gcc/9.3.0 python/3.11.9   # verified via `module spider python/3.11.9`

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate
set -a; source $FOMO_ROOT/.env; set +a

export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1

# Abort on any failure (Job 1483693 lacked this — silent gate failures missed).
set -euo pipefail

# ─── Clear partial SEG010 output from the hung run ─────────────────────────
# 50 partial .pt/.pkl files were written before the deadlock; remove them so
# asp_process gets a clean slate.
echo "=== Clearing partial SEG010 output ==="
rm -rf $FOMO_ROOT/processed_data/SEG010_FOMO26_TrigeminalNeuralgia/Task_4
mkdir -p $FOMO_ROOT/processed_data/SEG010_FOMO26_TrigeminalNeuralgia

# ─── Process remaining tasks with reduced worker count ─────────────────────
for ds in SEG010_FOMO26_TrigeminalNeuralgia CLS003_FOMO26_Polymicrogyria; do
  echo ""
  echo "--- Processing $ds (num_workers=8) ---"
  asp_process --dataset "$ds" --save_as_tensor --num_workers 8
  asp_split --dataset "$ds" --vals 80 10 10
  ls $ASPARAGUS_DATA/$ds/split_80_10_10.json || { echo "MISSING split for $ds"; exit 1; }
  ls $ASPARAGUS_DATA/$ds/TEST_80_10_10.json  || { echo "MISSING TEST split for $ds"; exit 1; }
  echo "$ds: OK"
done

echo ""
echo "=== PREPROCESS FINISH COMPLETE ==="
echo "All 5 finetune-task split files now exist."
echo "Next: SKIP_SC4=1 SKIP_SC5=1 bash cluster/verify_phase0.sh"
