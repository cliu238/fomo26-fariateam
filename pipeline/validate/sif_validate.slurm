#!/bin/bash
#SBATCH --job-name=fomo26-sif-validate
#SBATCH --account=<cluster-user>
#SBATCH --qos=qos_gpu
#SBATCH --partition=a100,l40s,nvl
#SBATCH --exclude=n02,n03,n06,n07,n08,l06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/_validation_ro/validate-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/_validation_ro/validate-%j.err

# READ-ONLY validation of the 7 submission .sif on real full-size cases.
# Reads .sif + task_raw; writes ONLY under _validation_ro/.
set -uo pipefail

echo "HOST=$(hostname) JOB=${SLURM_JOB_ID:-NA} PART=${SLURM_JOB_PARTITION:-NA} DATE=$(date -Is)"

# ── dead-GPU tripwire #1 (before anything else) ──────────────────────────────
echo "--- nvidia-smi -L ---"
if ! nvidia-smi -L; then
  echo "TRIPWIRE_FAIL: nvidia-smi failed on $(hostname) — DEAD GPU NODE"
  exit 3
fi
if ! nvidia-smi -L | grep -q '^GPU '; then
  echo "TRIPWIRE_FAIL: nvidia-smi listed no GPU on $(hostname) — DEAD GPU NODE"
  exit 3
fi
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

module purge
module load gcc/9.3.0 python/3.11.9

ROOT=/scratch/<cluster-user>/cliu238/fomo26
source "$ROOT/fomo_env/bin/activate"

export APPTAINER_BINDPATH="$ROOT"
export APPTAINER_CACHEDIR=$ROOT/.apptainer_cache
export APPTAINER_TMPDIR=$ROOT/.apptainer_tmp
export VAL_OUT=$ROOT/_validation_ro/out_${SLURM_JOB_ID:-manual}
mkdir -p "$VAL_OUT"

which apptainer && apptainer --version

python3 "$ROOT/_validation_ro/sif_validate.py"
rc=$?
echo "PYTHON_EXIT_CODE=$rc"
echo "=== validation job finished at $(date -Is) ==="
exit $rc
