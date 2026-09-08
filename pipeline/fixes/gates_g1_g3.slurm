#!/bin/bash
#SBATCH --job-name=fomo26-gates-g1g3
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/gates-g1g3-%j.out
# =============================================================================
# Free pre-flight gates G1 + G3 from docs/final_plan_20260803.md.
#
# G1 — paired T4 NSD. Re-scores the 200+200 prediction volumes already on disk (jobs 1985760 /
#      1985948) for NSD at three tolerances, PAIRED per subject and SPLIT by train/held-out.
#      Closes C4: no T4 NSD has ever been measured, yet NSD is half the official T4 statistic.
# G3 — T5 sanity. Runs the SHIPPED task5.sif over all 48 released CLS003 subjects on CPU and asks
#      whether the head is fine / degenerate / sign-inverted. T5 scored 0.4796 — BELOW chance.
#
# CPU ONLY. No GPU, so this cannot delay job 1983889 (the Phase-14 gate on nvl/qos_gpu).
# No rebuild, no new training, nothing submitted. Read-only on every shipped artifact.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
hostname; date -u
module purge
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

echo "### disk (pool sits ~98% — G5 says check first) ###"
df -h /scratch | tail -1

echo
echo "### invariant guard BEFORE ###"
sha256sum $R/containers/*.sif > /tmp/gates_before.txt
cat /tmp/gates_before.txt

echo
echo "############################################################################"
echo "# G1 — paired T4 NSD (CPU, no inference, re-scores existing predictions)"
echo "############################################################################"
module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
python $R/cluster/g1_t4_nsd_paired.py
echo "G1 rc=$?"

echo
echo "############################################################################"
echo "# G3 — T5 sanity through the SHIPPED task5.sif (CPU inference, 48 cases)"
echo "############################################################################"
deactivate 2>/dev/null || true
module purge
python3 $R/cluster/g3_t5_sanity.py
echo "G3 rc=$?"

echo
echo "### invariant guard AFTER ###"
sha256sum $R/containers/*.sif > /tmp/gates_after.txt
if diff -q /tmp/gates_before.txt /tmp/gates_after.txt >/dev/null; then
  echo "INVARIANT OK: all 7 shipped .sif byte-identical"
else
  echo "FATAL: a shipped .sif CHANGED during a read-only gate" >&2
  diff /tmp/gates_before.txt /tmp/gates_after.txt >&2
  exit 98
fi
df -h /scratch | tail -1
date -u
echo "=== done ==="
