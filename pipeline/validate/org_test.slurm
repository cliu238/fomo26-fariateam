#!/bin/bash
#SBATCH --job-name=fomo26-org-test
#SBATCH --partition=a100,l40s,nvl
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/org-test-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/org-test-%j.err

if command -v module >/dev/null 2>&1; then
    module purge
    module load gcc/9.3.0 python/3.11.9
fi
export FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate
set -a; source $FOMO_ROOT/.env; set +a
export FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
export WANDB_MODE=offline TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 NUMEXPR_MAX_THREADS=8
cd $FOMO_ROOT
python cluster/private_eval_org_test.py
