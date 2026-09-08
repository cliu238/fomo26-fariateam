#!/bin/bash
#SBATCH --job-name=t5-geo-smoke
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t5geosmoke-%j.out
# Pre-flight smoke for cluster/slurm/t5_geometry_probe.slurm — shakes out the config on 4
# subjects / 3 geometries and a capped GATE-4 BEFORE the long run (CONVENTIONS: verify cheap
# first). Read-only on every shipped artefact. Nothing is submitted.
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
W=$R/t5geo
hostname; date -u
module purge
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
mkdir -p $W
sha256sum $R/containers/*.sif > /tmp/t5smoke_before.txt

echo "=== GATE-4 (capped) ==="
T5EQ_NCAP=3 apptainer exec --bind $R:$R $R/geo_build/task3_geo.sif python $W/t5_conform_equiv_check.py
echo "rc=$?"

echo "=== PROBE (smoke) ==="
T5GEO_SMOKE=1 T5GEO_NSUBJ=4 T5GEO_GEOMS=G0_native,G0r_rewrite,G3_ax_thick \
  apptainer exec --bind $R:$R $R/containers/task5.sif python $W/t5_geometry_probe.py
echo "rc=$?"

sha256sum $R/containers/*.sif > /tmp/t5smoke_after.txt
diff -q /tmp/t5smoke_before.txt /tmp/t5smoke_after.txt && echo "INVARIANT OK" || { echo "FATAL sif changed" >&2; exit 98; }
rm -rf $W/tmp $W/equivtmp
date -u; echo "=== smoke done ==="
