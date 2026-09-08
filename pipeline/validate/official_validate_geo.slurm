#!/bin/bash
#SBATCH --job-name=fomo26-official-val-geo
#SBATCH --partition=a100,l40s
#SBATCH --account=<cluster-user>
#SBATCH --exclude=n02,n03,n06,n07,n08,l06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/officialval-geo-%j.out
# =============================================================================
# Run the OFFICIAL fomo26/container-validator against the two geometry-fix images.
#
# This gate checks the argparse/output-format contract, NOT geometry — its fixtures are
# all 32x32x16 synthetic noise at 1mm RAS (docs/t3_collapse_investigation_20260802.md §5).
# It is still required: the conform is new code on the inference path and could plausibly
# break the format contract on a tiny volume (T4's 32x32x16 @1mm conforms UP to 64x64x32
# before padding to the 160 patch). Passing here means "still a valid container", not
# "geometry is fixed" — validate_geo_fix.slurm is what tests the fix.
#
# ⚠️ NOT --qos=qos_gpu and NOT partition nvl — job 1983889 (Phase-14 gate) owns that lane.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
V=$R/official_validator
D=$R/geo_build

echo "=== node ==="; hostname; date -u
if ! nvidia-smi -L 2>&1 | grep -q "^GPU 0:"; then echo "FATAL: dead GPU node" >&2; exit 99; fi
nvidia-smi -L

module purge
module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

for S in "$D/task3_geo.sif" "$D/task4_geo.sif"; do
  [ -f "$S" ] || { echo "FATAL: missing $S — run build_geo_fix.slurm first" >&2; exit 97; }
done

# The official runner uses `apptainer instance start --nvccli`; nvidia-container-cli is not
# installed on DSAI compute nodes, so probe and fall back to --no-gpu (per CLAUDE.md).
echo "=== probing --nvccli support ==="
GPUFLAG=""
if apptainer instance start --nvccli --bind /tmp:/tmp "$D/task3_geo.sif" _nvccli_probe_geo >/dev/null 2>&1; then
    apptainer instance stop _nvccli_probe_geo >/dev/null 2>&1
    echo "nvccli: OK -> running WITH GPU"
else
    GPUFLAG="--no-gpu"
    echo "nvccli: UNAVAILABLE -> falling back to --no-gpu (CPU path)"
    apptainer instance stop _nvccli_probe_geo >/dev/null 2>&1 || true
fi

cd $V
declare -a PAIRS=(
  "task3_geo.sif task3"
  "task4_geo.sif task4"
)
PASS=0; FAIL=0; SUMMARY=""
for p in "${PAIRS[@]}"; do
    set -- $p; s=$1; t=$2
    echo; echo "################ $s  --task $t ################"
    python3 container_validator/validate.py --task "$t" --sif "$D/$s" $GPUFLAG
    rc=$?
    if [ $rc -eq 0 ]; then PASS=$((PASS+1)); SUMMARY="$SUMMARY\nPASS  $s (--task $t)"
    else FAIL=$((FAIL+1)); SUMMARY="$SUMMARY\nFAIL  $s (--task $t)  rc=$rc"; fi
done

echo; echo "================ OFFICIAL VALIDATOR SUMMARY (geometry-fix builds) ================"
echo "mode: ${GPUFLAG:---nvccli GPU}"
echo -e "$SUMMARY"
echo "PASS=$PASS FAIL=$FAIL of 2"
echo
echo "REMINDER: this says nothing about geometry robustness (1mm 32x32x16 fixtures only)."
exit $([ $FAIL -eq 0 ] && echo 0 || echo 1)
