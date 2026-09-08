#!/bin/bash
#SBATCH --job-name=t67-centred-officialval
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t67-centred-officialval-%j.out
# =============================================================================
# OFFICIAL fomo26/container-validator, --task task6_and_7, against task6_centred.sif.
# cpu partition + --no-gpu: nvidia-container-cli (the official runner's --nvccli path
# needs it) is not available on DSAI compute nodes.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
V=$R/official_validator
D=$R/t67cond/build
hostname; date -u
module purge; module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

if [ ! -d "$V" ]; then
    echo "official_validator missing — cloning fresh (per the wfv finding)"
    GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0 git clone https://github.com/fomo26/container-validator "$V" || {
        echo "FATAL: could not clone fomo26/container-validator" >&2; exit 99; }
fi

echo "### shipped .sif guard BEFORE ###"; sha256sum $R/containers/*.sif > $D/sif_before_val.txt
echo "### artifact ###"; sha256sum $R/containers/task6_centred.sif
echo "### arch (must be amd64/x86-64) ###"
apptainer inspect --json $R/containers/task6_centred.sif 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin); a=d.get('data',{}).get('attributes',{})
print('arch:', a.get('arch') or d.get('arch') or 'n/a')" 2>/dev/null || true

cd "$V"
echo; echo "################ task6_centred.sif  --task task6_and_7  --no-gpu ################"
python3 container_validator/validate.py --task task6_and_7 --sif "$R/containers/task6_centred.sif" --no-gpu
RC=$?
echo "validator rc=$RC"

echo; echo "### shipped .sif guard AFTER ###"
sha256sum $R/containers/*.sif > $D/sif_after_val.txt
diff -q $D/sif_before_val.txt $D/sif_after_val.txt && echo "INVARIANT OK" || { echo "FATAL: shipped .sif changed"; exit 98; }

[ "$RC" -eq 0 ] && echo "### OFFICIAL VALIDATOR: PASS ###" || echo "### OFFICIAL VALIDATOR: FAIL — DO NOT SUBMIT ###"
date -u
exit $RC
