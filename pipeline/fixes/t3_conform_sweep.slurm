#!/bin/bash
#SBATCH --job-name=fomo26-t3-conform-sweep
#SBATCH --partition=a100,l40s
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t3-conform-sweep-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/t3-conform-sweep-%j.err

module purge
module load gcc/9.3.0 python/3.11.9
FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate
set -a; source $FOMO_ROOT/.env; set +a
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export WANDB_MODE=offline

mkdir -p $FOMO_ROOT/logs
cd $FOMO_ROOT

python cluster/private_eval_t3_conform.py
