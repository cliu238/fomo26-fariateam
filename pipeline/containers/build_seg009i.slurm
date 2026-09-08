#!/bin/bash
#SBATCH --job-name=fomo26-seg009i-build
#SBATCH --account=<cluster-user>
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/seg009i-build-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/seg009i-build-%j.err
# ─────────────────────────────────────────────────────────────────────────────
# An earlier task, arm B build step: materialize SEG009i_FOMO26_Meningioma_ISO
# (1.0mm-iso conformed T2 dataset) then mirror its kfold8 fold membership from
# SEG009's own already-built kfold8 files (never independent re-splitting).
#
# CPU-only work never goes to the login node (CONVENTIONS) -- this job is that
# gate. No GPU is requested or used.
#
# HARD GATE for the caller: dispatch_t2_geo_arms.sh (the 16 GPU jobs) must NOT
# be run unless this job's log shows, in order: SEG009i_SUBJECT_COUNT=23,
# SUBJECT_SET_MATCH=PASS n=23, 8x FOLD_MIRROR_VERIFY=PASS, ALL_FOLDS_MIRRORED=
# PASS k=8 n_folds_mirrored=8, and BUILD_SEG009i_DONE rc=0.
# ─────────────────────────────────────────────────────────────────────────────
set -uo pipefail

module purge
module load gcc/9.3.0 python/3.11.9
FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate
set -a; source $FOMO_ROOT/.env; set +a
cd $FOMO_ROOT

echo "=== SEG009i build: preprocessing (SEG009i_FOMO26_Meningioma_ISO.py) ==="
python3 $FOMO_ROOT/asparagus_preprocessing/asparagus_preprocessing/datasets_segmentation/SEG009i_FOMO26_Meningioma_ISO.py \
    --num_workers 12 --save_as_tensor
RC=$?
if [ "$RC" -ne 0 ]; then
    echo "ERROR: SEG009i_FOMO26_Meningioma_ISO.py preprocessing failed rc=${RC}"
    exit $RC
fi

echo "=== SEG009i build: subject count sanity print ==="
python3 -c "
import json
d = json.load(open('$ASPARAGUS_DATA/SEG009i_FOMO26_Meningioma_ISO/paths.json'))
print(f'SEG009i_SUBJECT_COUNT={len(d)}')
"

echo "=== SEG009i build: fold-membership mirror (hard gate) ==="
python3 $FOMO_ROOT/cluster/t2_geo/mirror_seg009i_folds.py \
    --data-root "$ASPARAGUS_DATA" \
    --src-task SEG009_FOMO26_Meningioma \
    --dst-task SEG009i_FOMO26_Meningioma_ISO \
    --k 8
RC=$?
if [ "$RC" -ne 0 ]; then
    echo "ERROR: mirror_seg009i_folds.py failed rc=${RC}"
    exit $RC
fi

echo "BUILD_SEG009i_DONE rc=0"
exit 0
