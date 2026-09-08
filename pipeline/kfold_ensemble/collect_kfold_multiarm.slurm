#!/bin/bash
#SBATCH --job-name=kfold-ma-collect
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/kfold-ma-collect-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/kfold-ma-collect-%j.err
# afterany collector for the multi-arm k-fold sweep. ZERO module lines (cpu
# module-load bug); Python from the venv only. NO --qos.
set -eo pipefail
FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate
set -a; source $FOMO_ROOT/.env; set +a
cd $FOMO_ROOT
python3 cluster/kfold_cv/aggregate_kfold_multiarm.py
