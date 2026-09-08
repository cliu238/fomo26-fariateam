#!/bin/bash
#SBATCH --job-name=fomo26-g2-t2-metrics
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/g2-t2-metrics-%j.out
# =============================================================================
# Gate G2 -- T2 metric forensics. Vendors the organizers' EXACT DSC/NSD
# (fomo26/fomo-metrics@e851b6d) and runs the shipped task2.sif over all 23 released
# SEG009 subjects, CPU only, through the real /app/predict.py.
#
# Read-only on every shipped artifact (sha256 guard before/after, mirroring
# cluster/slurm/gates_g1_g3.slurm). GPU passthrough is never requested. Uses an
# isolated throwaway venv built fresh on the login node, entirely separate from
# whatever venv the rest of the project's training jobs source.
#
# "A gate that cannot fail is not a gate" -- the harness's own exit code (RC) is
# propagated as this job's final exit status; never masked through grep for a
# pass/fail string.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
hostname; date -u

echo
echo "### disk headroom (pool sits ~98 percent -- check before writing) ###"
df -h /scratch | tail -1

echo
echo "### queue snapshot BEFORE (full -- report literally, do not filter to a fixed ID list) ###"
squeue -u cliu238

echo
echo "### invariant guard BEFORE: sha256 of all 7 shipped .sif ###"
sha256sum $R/containers/*.sif > /tmp/g2_sha_before.txt
cat /tmp/g2_sha_before.txt

echo
echo "############################################################################"
echo "# G2 -- T2 metric forensics (CPU-only inference + the organizers' exact DSC/NSD)"
echo "############################################################################"
if command -v module >/dev/null 2>&1; then
  module purge
  module load gcc/9.3.0 python/3.11.9
fi
source $R/g2metrics_env/bin/activate

echo
echo "--- in-job selftest (defense in depth: confirms THIS venv, not just the authoring machine's) ---"
python $R/cluster/g2_t2_metric_forensics.py --selftest
SELFTEST_RC=$?
echo "in-job selftest rc=$SELFTEST_RC"
if [ "$SELFTEST_RC" -ne 0 ]; then
  echo "FATAL: in-job selftest failed -- aborting before any inference time is spent" >&2
  exit 97
fi

echo
echo "--- full run (CPU-only inference over 23 subjects + real organizer metrics) ---"
python $R/cluster/g2_t2_metric_forensics.py
RC=$?
echo "G2 rc=$RC"

echo
echo "### invariant guard AFTER: sha256 of all 7 shipped .sif ###"
sha256sum $R/containers/*.sif > /tmp/g2_sha_after.txt
cat /tmp/g2_sha_after.txt
if diff -q /tmp/g2_sha_before.txt /tmp/g2_sha_after.txt >/dev/null; then
  echo "INVARIANT OK: all 7 shipped .sif byte-identical before and after"
else
  echo "FATAL: a shipped .sif CHANGED during this read-only gate" >&2
  diff /tmp/g2_sha_before.txt /tmp/g2_sha_after.txt >&2
  exit 98
fi

echo
echo "### queue snapshot AFTER (full) ###"
squeue -u cliu238

echo
df -h /scratch | tail -1
date -u
echo "=== done: G2 rc=$RC ==="
exit $RC
