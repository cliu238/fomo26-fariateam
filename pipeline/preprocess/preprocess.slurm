#!/bin/bash
#SBATCH --job-name=fomo26-preprocess
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=40
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/preprocess-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/preprocess-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 preprocessing: PT902 --unzip_only + asp_process x5 + asp_split x6
#
# PREREQUISITE: FOMO300K download must be 100% complete before running this job.
# Verify: ls $FOMO_ROOT/raw/hf_data/PT902_FOMO300K_HF/ | wc -l  (300+ sub-datasets)
#
# PREREQUISITE: cluster/setup_directories.sh must have run first (FOMO50K isolated,
# symlink created). See ORDERING below.
#
# DISK PRE-FLIGHT (check BEFORE submitting):
#   ssh dsai "df -h /scratch/<cluster-user>"  (or quotas.py if available)
#   Peak during PT902 --unzip_only: ~2.29 TB (zips) + ~2.3 TB (unzipped .nii.gz) = ~4.6 TB
#   Settled after rm zips: ~2.3 TB + finetune tasks ~0.5 TB = ~2.8 TB
#   Group quota = 10 TB (dsai-cluster skill); 4.6 TB peak fits with ~5 TB headroom.
#   TENSOR MODE (.pt) IS NOT VIABLE: fp32 uncompressed = 9-18 TB (exceeds quota).
#
# ORDERING (locked C2/R16/R17 — DO NOT reverse):
#   1. cluster/setup_directories.sh  (reorg + FOMO50K isolation + symlink)
#   2. fill $FOMO_ROOT/.env          (ASPARAGUS_DATA, ASPARAGUS_SOURCE, etc.)
#   3. THIS SCRIPT                   (splits)
#   asp_update_paths deletes split JSON if reorg runs after splits are generated.
#
# W&B NOTE: Preprocessing does not train; no wandb calls here.
# ─────────────────────────────────────────────────────────────────────────────

module purge
module load gcc/9.3.0 python/3.11.9   # verified via `module spider python/3.11.9` (needs gcc/9.3.0 prereq)

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate
set -a; source $FOMO_ROOT/.env; set +a

export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1

# Abort on any command failure, unset variable, or pipe error.
# Required so that the scan-count gate (Step 2) actually halts the job if it exits 1.
set -euo pipefail

mkdir -p $FOMO_ROOT/logs

# ─── GATE: verify FOMO300K zip count ────────────────────────────────────────
# B4 gate: download must be complete before preprocessing.
echo "Checking FOMO300K zip count..."
ZIP_COUNT=$(find $FOMO_ROOT/raw/hf_data/PT902_FOMO300K_HF -name "*.zip" | wc -l)
echo "Zip files found: $ZIP_COUNT  (expect several hundred sub-datasets)"
if [ "$ZIP_COUNT" -eq 0 ]; then
  echo "ERROR (B4): No .zip files found in FOMO300K dir. Is download complete?"
  echo "Wait for HuggingFace download to finish before submitting this job."
  exit 1
fi

# ─── GATE: verify FOMO50K isolation ──────────────────────────────────────────
# If FOMO50K is still inside the PT902 input dir, abort to prevent contamination.
FOMO50K_IN_INPUT=$(find $FOMO_ROOT/raw/hf_data/PT902_FOMO300K_HF -maxdepth 2 -iname "*fomo50k*" | wc -l)
if [ "$FOMO50K_IN_INPUT" -gt 0 ]; then
  echo "ERROR: FOMO50K detected inside PT902 input dir — contamination risk."
  echo "Run cluster/setup_directories.sh first to isolate FOMO50K."
  exit 1
fi

# ─── Step 1: PT902 --unzip_only ──────────────────────────────────────────────
# PT902 is a STANDALONE script (NOT invokable via asp_process — PT902:206-212).
# --input_dir: the folder name becomes the task= value for asp_split and asp_pretrain.
# --unzip_only: writes paths.json + dataset.json INTO --input_dir (PT902:232,303).
# Does NOT delete .zip files — rm manually after verifying extraction (Step 2).
echo ""
echo "=== Step 1: PT902 --unzip_only ==="
cd $FOMO_ROOT/asparagus_preprocessing
python asparagus_preprocessing/datasets_pretraining/PT902_FOMO300K_HF.py \
  --input_dir $FOMO_ROOT/raw/hf_data/PT902_FOMO300K_HF \
  --num_workers 40 \
  --unzip_only

# Verify paths.json + dataset.json were created
ls $FOMO_ROOT/raw/hf_data/PT902_FOMO300K_HF/paths.json || { echo "MISSING paths.json"; exit 1; }
ls $FOMO_ROOT/raw/hf_data/PT902_FOMO300K_HF/dataset.json || { echo "MISSING dataset.json"; exit 1; }
echo "PT902 complete — paths.json and dataset.json verified"

# ─── Step 2: Verify scan count + FOMO50K contamination, then delete zips ─────
# paths.json must have >= 160,000 entries — threshold from PT902 dataset.json "final_files": 164513
# (post min_slices:15 filter on 1.30 TB download). Old 306,207 was raw HF object count — wrong.
# Any fomo50k path in paths.json = contamination = retrain on wrong data.
python3 -c "
import json, sys
with open('$FOMO_ROOT/raw/hf_data/PT902_FOMO300K_HF/paths.json') as f:
    paths = json.load(f)
print(f'Scan count: {len(paths)}')
if len(paths) < 160000:
    print(f'ERROR: scan count {len(paths)} < 160,000 — stale or incomplete download')
    sys.exit(1)
contaminated = [p for p in paths if 'fomo50k' in p.lower()]
if contaminated:
    print(f'ERROR: FOMO50K contamination detected: {contaminated[:3]}')
    print('Run setup_directories.sh to isolate FOMO50K and re-run PT902.')
    sys.exit(1)
print('Scan count OK (>= 160,000), no FOMO50K contamination — deleting zips')
"
# Delete zips to free ~2.29 TB
find $FOMO_ROOT/raw/hf_data/PT902_FOMO300K_HF -name "*.zip" -delete
echo "Zips deleted — freed ~2.29 TB"

# ─── Step 3: Pretrain split (split_99_01_00) ─────────────────────────────────
# asp_split --vals 99 1 0 produces split_99_01_00.json (zero-padded: split.py:35-38)
# ASPARAGUS_DATA must contain PT902_FOMO300K_HF/ (via symlink from setup_directories.sh)
echo ""
echo "=== Step 3: Pretrain split (99/1/0) ==="
cd $FOMO_ROOT
asp_split --dataset PT902_FOMO300K_HF --vals 99 1 0
ls $ASPARAGUS_DATA/PT902_FOMO300K_HF/split_99_01_00.json || { echo "MISSING pretrain split!"; exit 1; }
echo "Pretrain split OK: split_99_01_00.json"

# ─── Step 4: Task 5 prerequisite check (B8) ──────────────────────────────────
# CLS003 process_sample skips files not named preprocessed/t1.nii.gz (CLS003:23).
# If PPMR source has not been extracted via Task_5_extract.py, asp_process CLS003
# silently processes 0 files — the downstream finetune fails with no error.
echo ""
echo "=== Step 4: Checking Task 5 (CLS003) prerequisite ==="
T5_COUNT=$(find $ASPARAGUS_SOURCE/Task_5 -name "t1.nii.gz" -path "*/preprocessed/*" 2>/dev/null | wc -l)
echo "Task_5 preprocessed/t1.nii.gz count: $T5_COUNT"
if [ "$T5_COUNT" -eq 0 ]; then
  echo "ERROR (B8): Task_5 PPMR source not extracted."
  echo "CLS003 process_sample (line 23) expects preprocessed/t1.nii.gz per subject."
  echo "Prerequisite: run Task_5_extract.py to materialize preprocessed/t1.nii.gz."
  echo "Check FOMO26 dataset README or contact fomo26@di.ku.dk for the extraction script."
  echo "Cannot proceed with CLS003 preprocessing — exiting."
  exit 1
fi
echo "Task_5 prerequisite OK: $T5_COUNT t1.nii.gz files found"

# ─── Step 5: Finetune tasks 1–5 (asp_process + asp_split) ───────────────────
# C2 (locked): run asp_split AFTER asp_process per official Guide §3.3.
# asp_process --save_as_tensor: converts to .pt tensor format (required for ASPARAGUS_DATA).
# asp_split re-generates split_80_10_10.json (may reshuffle asp_process's split — this is
# accepted behavior per C2 decision).
# Both split_80_10_10.json AND TEST_80_10_10.json must exist after asp_split.
echo ""
echo "=== Step 5: Finetune tasks 1–5 ==="
cd $FOMO_ROOT

for ds in CLS002_FOMO26_Infarct SEG009_FOMO26_Meningioma REGR002_FOMO26_BrainAge \
          SEG010_FOMO26_TrigeminalNeuralgia CLS003_FOMO26_Polymicrogyria; do
  echo ""
  echo "--- Processing $ds ---"
  asp_process --dataset "$ds" --save_as_tensor --num_workers 40
  asp_split --dataset "$ds" --vals 80 10 10
  # Verify split files exist
  ls $ASPARAGUS_DATA/$ds/split_80_10_10.json || { echo "MISSING split for $ds"; exit 1; }
  ls $ASPARAGUS_DATA/$ds/TEST_80_10_10.json  || { echo "MISSING TEST split for $ds"; exit 1; }
  echo "$ds: OK"
done

echo ""
echo "=== PREPROCESSING COMPLETE ==="
echo "All split files verified."
echo "Next: sbatch cluster/slurm/pretrain_r0.slurm"
