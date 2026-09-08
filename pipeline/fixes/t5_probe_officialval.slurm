#!/bin/bash
#SBATCH --job-name=t5-probe-officialval
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t5-probe-officialval-%j.out
# =============================================================================
# OFFICIAL fomo26/container-validator, --task task5, against the cue-free probe image.
# cpu partition + --no-gpu on purpose: this container is CPU-fp32 by design, and
# nvidia-container-cli (which the official runner's --nvccli path needs) is not available
# on DSAI compute nodes anyway.
#
# ⚠️ SCOPE OF A PASS. The validator's task5 fixture is 32x32x16 synthetic noise at 1 mm.
# Our feed resamples to 0.65 mm (-> ~49x49x25) and wants a 160^3 box, so the zero-pad
# fallback fires on ALL THREE axes. A PASS therefore certifies FORMAT ONLY -- that the
# container runs, never crashes on absurd geometry, and emits one finite scalar. It carries
# ZERO information about whether the feed is right; that is what job 2011346's per-subject
# equivalence check is for. Do not conflate the two.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
V=$R/official_validator
D=$R/t5probe_build
hostname; date -u
module purge; module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
echo "### shipped .sif guard BEFORE ###"; sha256sum $R/containers/*.sif > $D/sif_before_val.txt
echo "### artifact ###"; sha256sum $D/task5_probe.sif
echo "### arch (R15: must be amd64/x86-64) ###"
apptainer inspect --json $D/task5_probe.sif 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin); a=d.get('data',{}).get('attributes',{})
print('arch:', a.get('arch') or d.get('arch') or 'n/a')" 2>/dev/null || true
cd "$V"
echo; echo "################ task5_probe.sif  --task task5  --no-gpu ################"
python3 container_validator/validate.py --task task5 --sif "$D/task5_probe.sif" --no-gpu
RC=$?
echo "validator rc=$RC"
echo; echo "### shipped .sif guard AFTER ###"
sha256sum $R/containers/*.sif > $D/sif_after_val.txt
diff -q $D/sif_before_val.txt $D/sif_after_val.txt && echo "INVARIANT OK" || { echo "FATAL: shipped .sif changed"; exit 98; }
[ "$RC" -eq 0 ] && echo "### OFFICIAL VALIDATOR: PASS (format only) ###" || { echo "### OFFICIAL VALIDATOR: FAIL — DO NOT SUBMIT ###"; exit 95; }
date -u
