#!/bin/bash
#SBATCH --job-name=t4-geom-probe
#SBATCH --partition=a100,l40s,nvl
#SBATCH --account=<cluster-user>
#SBATCH --qos=qos_gpu
#SBATCH --exclude=n02,n03,n06,n07,n08,l06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t4probe-%j.out
# =============================================================================
# T4 geometry probe — does task4.sif inherit the T3 fixed-voxel-crop defect?
# EVAL-ONLY: task4.sif is opened read-only; no checkpoint and no .sif is modified.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
hostname; date -u
nvidia-smi -L | head -1 || { echo "FATAL dead GPU" >&2; exit 99; }
module purge; module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
cd $R

SIF=$R/containers/task4.sif
echo "=== task4.sif sha256 BEFORE (must be unchanged at the end) ==="
sha256sum "$SIF" | tee $R/t4probe_sif_before.txt

echo "=== stage 1/3: generate perturbed inputs + ceiling controls ==="
python $R/cluster/t4_geometry_probe.py || { echo "FATAL stage 1" >&2; exit 1; }

echo "=== stage 2/3: predict inside task4.sif (single model load) ==="
apptainer exec --nv \
  --bind $R/t4probe:/probe \
  --bind $R/cluster:/code:ro \
  "$SIF" python /code/t4_probe_predict.py || { echo "FATAL stage 2" >&2; exit 1; }

echo "=== stage 3/3: back-resample predictions and score vs the ORIGINAL GT ==="
python $R/cluster/t4_probe_score.py || { echo "FATAL stage 3" >&2; exit 1; }

echo "=== task4.sif sha256 AFTER ==="
sha256sum "$SIF" | tee $R/t4probe_sif_after.txt
if ! diff -q $R/t4probe_sif_before.txt $R/t4probe_sif_after.txt >/dev/null; then
  echo "FATAL: task4.sif CHANGED during an eval-only probe" >&2; exit 98
fi
echo "INVARIANT OK: task4.sif byte-identical before and after"
date -u
echo "=== done ==="
