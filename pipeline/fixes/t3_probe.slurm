#!/bin/bash
#SBATCH --job-name=t3-geom-probe
#SBATCH --partition=a100,l40s,nvl
#SBATCH --account=<cluster-user>
#SBATCH --qos=qos_gpu
#SBATCH --exclude=n02,n03,n06,n07,n08,l06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=96G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t3probe-%j.out
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
hostname; date -u
nvidia-smi -L | head -1 || { echo "FATAL dead GPU" >&2; exit 99; }
module purge; module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
cd $R
echo "=== generating perturbed volumes ==="
echo skip-regen
echo "=== scoring inside task3.sif ==="
apptainer exec --nv \
  --bind $R/t3probe:/probe \
  --bind $R/cluster:/code:ro \
  $R/containers/task3.sif python /code/t3_probe_score.py
echo "=== done ==="
