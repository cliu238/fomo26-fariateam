#!/bin/bash
#SBATCH --job-name=fomo26-validate7
#SBATCH --partition=a100,l40s,nvl
#SBATCH --account=<cluster-user>
#SBATCH --qos=qos_gpu
#SBATCH --exclude=n02,n03,n06,n07,n08,l06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/validate7-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/validate7-%j.err
set -uo pipefail

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
SIF_DIR=$FOMO_ROOT/containers          # NOT containers/build - the .sif live one level up
TEST_DIR=$FOMO_ROOT/validator_inputs

echo "=== node/date ==="; hostname; date -u

# DEAD-GPU-NODE TRIPWIRE ------
# A dead GPU node makes apptainer --nv fall through to CPU or crash; without this
# the wrapper could exit 0 with a false SUCCESS.
if ! nvidia-smi -L 2>&1 | grep -q "^GPU 0:"; then
    echo "FATAL: no usable GPU on $(hostname) - refusing to run (dead-node tripwire)." >&2
    nvidia-smi 2>&1 | head -5 >&2
    exit 99
fi
echo "=== GPU ==="; nvidia-smi -L

module purge
module load gcc/9.3.0 python/3.11.9
source $FOMO_ROOT/fomo_env/bin/activate
set -a; source $FOMO_ROOT/.env 2>/dev/null || true; set +a

export APPTAINER_CACHEDIR=$FOMO_ROOT/.apptainer_cache
export APPTAINER_TMPDIR=$FOMO_ROOT/.apptainer_tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

echo "=== host python deps (validator format-checks run OUTSIDE the container) ==="
python3 -c "import numpy, nibabel; print(\"numpy\", numpy.__version__, \"| nibabel\", nibabel.__version__)" || exit 98
echo "=== apptainer ==="; which apptainer; apptainer --version
echo "=== sif inventory ==="; ls -l $SIF_DIR/task*.sif

# --- R4 provenance: model.ckpt sha256 inside every .sif ----------------------
echo "=== R4 shared-stem provenance (sha256 of /app/model.ckpt in each .sif) ==="
for i in 1 2 3 4 5 6 7; do
    s=$(apptainer exec $SIF_DIR/task${i}.sif sha256sum /app/model.ckpt 2>/dev/null | awk "{print \$1}")
    echo "task${i}.sif  /app/model.ckpt  ${s:-<MISSING>}"
done

LOG=$FOMO_ROOT/validate_$(date +%Y%m%d_%H%M%S).log
echo "=== running validate_containers.sh -> $LOG ==="
bash $FOMO_ROOT/cluster/validate_containers.sh "$SIF_DIR" "$TEST_DIR" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
echo "=== validate_containers.sh exit code: $rc ==="
echo "LOG=$LOG"
exit $rc
