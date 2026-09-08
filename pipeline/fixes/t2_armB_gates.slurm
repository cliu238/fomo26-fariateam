#!/bin/bash
#SBATCH --job-name=t2-armB-gates
#SBATCH --partition=a100,nvl
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=64G
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t2-armB-gates-%j.out
# =============================================================================
# t2_armB_gates.slurm — ONE GPU job running, IN ORDER:
#   (i)  the inter-path (direct vs container) equivalence + timing gate
#   (ii) ONLY if (i) passes, the OFFICIAL validator against task2_armB.sif
#
# An earlier task. Neither RC is piped through tee/grep — both are captured directly
# from $? immediately after the command that produces them, per this project's own "a gate
# that cannot fail is not a gate" lesson (job 2011346's false PASS from exactly that mistake).
#
# Requires ARMB_CKPT (the same verified best.ckpt path build_t2_armB.slurm consumed) — never
# hardcoded or re-derived inside this script.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
D=$R/t2armB_build
SIF=$D/task2_armB.sif
hostname; date -u
if ! nvidia-smi -L 2>&1 | grep -q "^GPU 0:"; then echo "FATAL: dead GPU node" >&2; exit 99; fi
nvidia-smi -L

module purge
module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

if [ -z "${ARMB_CKPT:-}" ]; then
    echo "ERROR: ARMB_CKPT is not set." >&2
    echo "Usage: ARMB_CKPT=<abs path to arm-B best.ckpt> sbatch cluster/slurm/t2_armB_gates.slurm" >&2
    exit 2
fi
[ -f "$ARMB_CKPT" ] || { echo "ERROR: ARMB_CKPT not a readable file: $ARMB_CKPT" >&2; exit 2; }
[ -f "$SIF" ] || { echo "ERROR: built container not found: $SIF" >&2; exit 2; }

echo
echo "################################################################################"
echo "# (i) inter-path equivalence + timing gate"
echo "################################################################################"
python3 "$R/cluster/t2_armB_equivalence.py" \
    --ckpt "$ARMB_CKPT" \
    --sif "$SIF" \
    --out "$R/cluster/t2_armB_equivalence_result.json"
RC1=$?
echo "equivalence gate rc=${RC1}"

RC2=""
if [ "$RC1" -eq 0 ]; then
    echo
    echo "################################################################################"
    echo "# (ii) OFFICIAL validator (--no-gpu: nvidia-container-cli is not available on"
    echo "#      DSAI compute nodes for the validator's own apptainer instance --nvccli runner)"
    echo "################################################################################"
    ( cd "$R/official_validator" && python3 container_validator/validate.py \
          --task task2 --sif "$SIF" --no-gpu ) > "$D/official_validator.log" 2>&1
    RC2=$?
    cat "$D/official_validator.log"
    echo "official validator rc=${RC2}"
else
    echo
    echo "SKIPPING official validator — equivalence gate did not pass (rc=${RC1})."
fi

echo
echo "================ T2 ARM-B GATES SUMMARY ================"
FAILED=""
[ "$RC1" -ne 0 ] && FAILED="${FAILED} equivalence(rc=${RC1})"
if [ -n "$RC2" ] && [ "$RC2" -ne 0 ]; then FAILED="${FAILED} official_validator(rc=${RC2})"; fi
if [ -z "$FAILED" ] && [ "$RC1" -eq 0 ] && [ -n "$RC2" ] && [ "$RC2" -eq 0 ]; then
    echo "ALL GATES PASSED (equivalence + official validator)."
    OVERALL=0
elif [ "$RC1" -eq 0 ] && [ -z "$RC2" ]; then
    echo "INCOMPLETE: equivalence passed but the official validator step did not run (unexpected)."
    OVERALL=1
else
    echo "GATE(S) FAILED:${FAILED}"
    OVERALL=1
fi
date -u
exit $OVERALL
