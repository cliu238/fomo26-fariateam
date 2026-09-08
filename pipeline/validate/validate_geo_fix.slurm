#!/bin/bash
#SBATCH --job-name=fomo26-geo-validate
#SBATCH --partition=a100,l40s
#SBATCH --account=<cluster-user>
#SBATCH --exclude=n02,n03,n06,n07,n08,l06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=128G
#SBATCH --time=8:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/geo-validate-%j.out
# =============================================================================
# validate_geo_fix.slurm — does the v3 geometry fix actually recover performance?
#
# T3: a WITHIN-MODEL-LOAD A/B (conform off vs on) over the 180 existing probe volumes.
#     Same weights, same volumes, same process, so nothing but the conform can explain
#     a difference. Gate: matched 1mm must be bit-identical (idempotence) AND the
#     thick-slice condition must recover toward the offline-conform target (MAE 5.65).
# T4: re-predict the 5 probe conditions with the conform on, into preds_geofix/, then
#     score against the SAME untouched GT and the SAME ceilings as the shipped run.
#     Timing is a first-class output — conforming UP to 0.5mm multiplies the voxel count
#     and the budget is 120 s/case.
#
# ⚠️ QOS: deliberately NOT --qos=qos_gpu and deliberately NOT partition nvl. The Phase-14
# gate (job 1983889) is queued on nvl UNDER qos_gpu; sharing either would delay it.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
D=$R/geo_build
hostname; date -u
nvidia-smi -L | head -1 || { echo "FATAL dead GPU node" >&2; exit 99; }
module purge; module load gcc/9.3.0 python/3.11.9
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
cd $R

for S in "$D/task3_geo.sif" "$D/task4_geo.sif"; do
  [ -f "$S" ] || { echo "FATAL: missing $S — run build_geo_fix.slurm first" >&2; exit 97; }
done

echo "### shipped .sif invariant guard BEFORE ###"
sha256sum $R/containers/*.sif > "$D/val_sif_before.txt"

echo
echo "############################################################################"
echo "# T3 — geometry-fix A/B inside task3_geo.sif"
echo "############################################################################"
apptainer exec --nv \
  --bind $R/t3probe:/probe \
  --bind $R/cluster:/code:ro \
  "$D/task3_geo.sif" python /code/t3_probe_score_geofix.py

echo
echo "############################################################################"
echo "# T4 — predict all conditions WITH the conform, into preds_geofix/"
echo "############################################################################"
apptainer exec --nv \
  --bind $R/t4probe:/probe \
  --bind $R/cluster:/code:ro \
  "$D/task4_geo.sif" python /code/t4_probe_predict_geofix.py

echo
echo "############################################################################"
echo "# T4 — score geofix predictions vs the SAME untouched GT"
echo "############################################################################"
source $R/fomo_env/bin/activate
T4_PREDS_DIR=$R/t4probe/preds_geofix T4_TAG=geofix python $R/cluster/t4_probe_score.py

echo
echo "### baseline for comparison: the SHIPPED-container T4 numbers ###"
T4_PREDS_DIR=$R/t4probe/preds T4_TAG=shipped python $R/cluster/t4_probe_score.py 2>&1 | sed -n '1,25p'

echo
echo "############################################################################"
echo "# TIMING — end-to-end on REAL released cases, geo builds vs the 120s budget"
echo "############################################################################"
# NOTE ON SCOPE: the released T3 data is 1.0mm and the released T4 data is 0.5mm, i.e.
# both are at their trained spacing, so the conform is a NO-OP here. This run therefore
# proves "no regression on the as-trained path" — it does NOT measure the cost of the
# conform. The mismatched-geometry timing is measured by the T4 probe above, where the
# conform actually fires.
SIF_DIR=$D SIF_SUFFIX=_geo TASKS=3,4 python3 $R/cluster/container_timing_harness.py

echo
echo "### shipped .sif invariant guard AFTER ###"
sha256sum $R/containers/*.sif > "$D/val_sif_after.txt"
if diff -q "$D/val_sif_before.txt" "$D/val_sif_after.txt" >/dev/null; then
  echo "INVARIANT OK: all 7 shipped .sif byte-identical"
else
  echo "FATAL: a shipped .sif CHANGED during validation" >&2
  diff "$D/val_sif_before.txt" "$D/val_sif_after.txt" >&2
  exit 98
fi
date -u
echo "=== done ==="
