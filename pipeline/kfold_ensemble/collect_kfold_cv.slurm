#!/bin/bash
#SBATCH --job-name=fomo26-kfold-cv-collect
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/kfold-cv-collect-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/kfold-cv-collect-%j.err

# Aggregates the k-fold CV audit AFTER the ~20 fold
# finetunes finish. Submit with (dispatch_kfold_cv.sh supplies the dependency
# at submit time):
#   sbatch --dependency=afterany:<colon-joined fold-finetune ids> collect_kfold_cv.slurm
# afterany (NOT afterok) so a partial result still writes a readable file.
#
# CRITICAL: ZERO `module`/`module load` lines. `module load ...` on the cpu
# partition dies in 1s with `module: command not found` (killed job 1838205,
# see an earlier task precedent). Python comes PURELY from sourcing the venv.
# NO Lmod anywhere. NO Quality-of-Service directive line.

set -eo pipefail                        # NOT -u: venv activate references unbound vars
FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate
set -a; source $FOMO_ROOT/.env; set +a
cd $FOMO_ROOT
python3 cluster/kfold_cv/aggregate_kfold_cv.py
