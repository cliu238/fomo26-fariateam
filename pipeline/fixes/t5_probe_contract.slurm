#!/bin/bash
#SBATCH --job-name=t5-probe-contract
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t5-probe-contract-%j.out
# =============================================================================
# CONTRACT-PATH GATE for task5_probe.sif — an earlier task.
#
# WHY THIS EXISTS AS ITS OWN JOB. Job 2011346's smoke step printed nothing and produced no
# output file, and the job still said "ALL GATES PASSED" because (a) it invoked
# `/usr/bin/time -v`, which does NOT exist on this cluster, so the container never ran, and
# (b) the step's output was piped through `grep`, which swallowed the error, and (c) nothing
# gated on the result. Three independent harness faults stacking into a false pass. The
# equivalence numbers from that job are still valid (they ran in their own gated step); only
# the smoke step was vacuous.
#
# This job runs the REAL evaluator contract -- `apptainer run --t1 <case> --output <file>` --
# over several cases, and FAILS unless every case writes exactly one finite scalar in [0,1]
# within the 120 s/case budget.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
D=$R/t5probe_build
O=$D/contract
rm -rf "$O"; mkdir -p "$O"
hostname; date -u
module purge
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
echo "### artifact ###"; sha256sum $D/task5_probe.sif
echo "### shipped .sif guard BEFORE ###"; sha256sum $R/containers/*.sif > $D/sif_before_contract.txt

FAIL=0; N=0
for SID in $(ls "$R/task_raw/Task_5/preprocessed" | head -5); do
    T1=$(ls "$R/task_raw/Task_5/preprocessed/$SID"/*/t1.nii.gz 2>/dev/null | head -1)
    [ -n "$T1" ] || continue
    N=$((N+1))
    mkdir -p "$O/$SID"
    echo; echo "======== $SID ========"
    S=$(date +%s)
    apptainer run --bind "$R/task_raw:$R/task_raw:ro" --bind "$O/$SID:/output" \
        "$D/task5_probe.sif" --t1 "$T1" --output /output/pred.txt
    RC=$?
    E=$(( $(date +%s) - S ))
    echo "rc=$RC  wall=${E}s  (budget 120s)"
    if [ "$RC" -ne 0 ]; then echo "  FAIL: non-zero rc"; FAIL=$((FAIL+1)); continue; fi
    if [ ! -f "$O/$SID/pred.txt" ]; then echo "  FAIL: NO OUTPUT FILE at /output/pred.txt"; FAIL=$((FAIL+1)); continue; fi
    echo "  file: $(ls -la "$O/$SID/pred.txt" | awk '{print $5" bytes"}')  content: [$(cat "$O/$SID/pred.txt")]"
    python3 - "$O/$SID/pred.txt" "$E" <<'PY'
import sys, math
p = open(sys.argv[1]).read().strip()
try:
    v = float(p)
except Exception as e:
    print("  FAIL: not a single float: %r (%s)" % (p, e)); sys.exit(1)
if not math.isfinite(v):     print("  FAIL: not finite: %r" % v); sys.exit(1)
if not (0.0 <= v <= 1.0):    print("  FAIL: outside [0,1]: %r" % v); sys.exit(1)
if abs(v - 0.5) < 1e-12:     print("  FAIL: exactly 0.5 = the exception FALLBACK fired"); sys.exit(1)
if int(sys.argv[2]) > 120:   print("  FAIL: over the 120s/case budget"); sys.exit(1)
print("  OK: finite scalar %.6f in [0,1], not the fallback, inside budget" % v)
PY
    [ $? -eq 0 ] || FAIL=$((FAIL+1))
done

echo; echo "### shipped .sif guard AFTER ###"
sha256sum $R/containers/*.sif > $D/sif_after_contract.txt
diff -q $D/sif_before_contract.txt $D/sif_after_contract.txt && echo "INVARIANT OK" || { echo "FATAL: shipped .sif changed"; exit 98; }

echo; echo "=============================================="
echo "cases=$N  failures=$FAIL"
[ "$N" -ge 3 ] || { echo "CONTRACT GATE: FAIL — fewer than 3 cases exercised"; exit 95; }
[ "$FAIL" -eq 0 ] && echo "CONTRACT GATE: PASS" || { echo "CONTRACT GATE: FAIL — DO NOT SUBMIT"; exit 95; }
date -u
