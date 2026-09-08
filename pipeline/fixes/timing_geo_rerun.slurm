#!/bin/bash
#SBATCH --job-name=fomo26-timing-geo
#SBATCH --partition=a100,l40s
#SBATCH --account=<cluster-user>
#SBATCH --exclude=n02,n03,n06,n07,n08,l06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/timing-geo-%j.out
# =============================================================================
# Re-run the end-to-end timing harness after fixing its missing --bind.
#
# The first attempt (inside job 1985948) reported task3/task4 FAIL with
# "No such file or no access" on inputs that exist and are readable. That was the harness
# failing to bind /scratch into the container, NOT a container defect — the same images had
# just processed 380 real volumes in the geometry probes (which DO pass --bind) and passed
# the official validator. Same bug class as job 1983671's false 0/7.
#
# Step 0 proves the diagnosis before re-timing, so the claim is measured rather than argued.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
D=$R/geo_build
hostname; date -u
nvidia-smi -L | head -1 || { echo "FATAL dead GPU node" >&2; exit 99; }
module purge; module load gcc/9.3.0 python/3.11.9
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

T1=$R/task_raw/Task_3/Task_3/Task_3/preprocessed/sub-001/ses-01/t1w.nii.gz

echo "### 0. PROVE the diagnosis: same file, same image, only --bind differs ###"
echo "-- WITHOUT --bind (expect: not visible):"
apptainer exec "$D/task3_geo.sif" ls -la "$T1" 2>&1 | head -2
echo "-- WITH --bind (expect: visible):"
apptainer exec --bind $R:$R "$D/task3_geo.sif" ls -la "$T1" 2>&1 | head -2

echo
echo "### 1. re-run the timing harness (now binds FOMO_ROOT) ###"
SIF_DIR=$D SIF_SUFFIX=_geo TASKS=3,4 python3 $R/cluster/container_timing_harness.py
RC=$?

echo
echo "### 2. shipped-image control on the SAME node (is the fix slower?) ###"
SIF_DIR=$R/containers SIF_SUFFIX= TASKS=3,4 python3 $R/cluster/container_timing_harness.py

echo
echo "### invariant guard ###"
sha256sum $R/containers/*.sif > $D/timing_sif_after.txt
diff -q $D/sif_before.txt $D/timing_sif_after.txt >/dev/null \
  && echo "INVARIANT OK: all 7 shipped .sif byte-identical" \
  || { echo "FATAL: a shipped .sif changed" >&2; exit 98; }
date -u
echo "=== done (harness rc=$RC) ==="
