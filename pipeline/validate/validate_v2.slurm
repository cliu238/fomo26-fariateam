#!/bin/bash
#SBATCH --job-name=fomo26-v2-validate
#SBATCH --partition=a100,nvl          # 80GB GPUs; nvl==H100==production
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/v2-validate-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/v2-validate-%j.err

# Validate the v2 (faithful-preprocessing, GPU+bf16) containers: R14 format check
# (64^3 dummies) + the 120s/case timing gate on real task_raw cases.
set -uo pipefail
module purge
module load gcc/9.3.0 python/3.11.9
FR=/scratch/<cluster-user>/cliu238/fomo26
source "$FR/fomo_env/bin/activate"
set -a; source "$FR/.env"; set +a
export APPTAINER_BINDPATH="$FR"
cd "$FR"

echo "############## R14 FORMAT VALIDATOR (64^3 dummies) ##############"
bash run_validator.sh || echo "VALIDATOR_EXIT_NONZERO=$?"
echo ""
echo "############## 120s/case TIMING GATE (real task_raw cases) ##############"
python3 cluster/container_timing_harness.py
echo ""
echo "=== v2 validation complete ==="
