#!/bin/bash
#SBATCH --job-name=fomo26-official-val
#SBATCH --partition=a100,l40s,nvl
#SBATCH --account=<cluster-user>
#SBATCH --qos=qos_gpu
#SBATCH --exclude=n02,n03,n06,n07,n08,l06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/officialval-%j.out
set -uo pipefail

R=/scratch/<cluster-user>/cliu238/fomo26
V=$R/official_validator
SIF=$R/containers

echo "=== node ==="; hostname; date -u
if ! nvidia-smi -L 2>&1 | grep -q "^GPU 0:"; then echo "FATAL: dead GPU node" >&2; exit 99; fi
nvidia-smi -L

module purge
module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
export APPTAINER_CACHEDIR=$R/.apptainer_cache
export APPTAINER_TMPDIR=$R/.apptainer_tmp

# --- decide GPU mode: the official runner uses `apptainer instance start --nvccli` ---
echo "=== probing --nvccli support ==="
GPUFLAG=""
if apptainer instance start --nvccli --bind /tmp:/tmp $SIF/task3.sif _nvccli_probe >/dev/null 2>&1; then
    apptainer instance stop _nvccli_probe >/dev/null 2>&1
    echo "nvccli: OK -> running WITH GPU"
else
    GPUFLAG="--no-gpu"
    echo "nvccli: UNAVAILABLE -> falling back to --no-gpu (CPU path)"
    apptainer instance stop _nvccli_probe >/dev/null 2>&1 || true
fi

cd $V
declare -a PAIRS=(
  "task1.sif task1"
  "task2.sif task2"
  "task3.sif task3"
  "task4.sif task4"
  "task5.sif task5"
  "task6.sif task6_and_7"
  "task7.sif task6_and_7"
)
PASS=0; FAIL=0; SUMMARY=""
for p in "${PAIRS[@]}"; do
    set -- $p; s=$1; t=$2
    echo; echo "################ $s  --task $t ################"
    python3 container_validator/validate.py --task "$t" --sif "$SIF/$s" $GPUFLAG
    rc=$?
    if [ $rc -eq 0 ]; then PASS=$((PASS+1)); SUMMARY="$SUMMARY\nPASS  $s (--task $t)"
    else FAIL=$((FAIL+1)); SUMMARY="$SUMMARY\nFAIL  $s (--task $t)  rc=$rc"; fi
done

echo; echo "================ OFFICIAL VALIDATOR SUMMARY ================"
echo "mode: ${GPUFLAG:---nvccli GPU}"
echo -e "$SUMMARY"
echo "PASS=$PASS FAIL=$FAIL of 7"
exit $([ $FAIL -eq 0 ] && echo 0 || echo 1)
