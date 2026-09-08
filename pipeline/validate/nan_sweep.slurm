#!/bin/bash
#SBATCH --job-name=fomo26-nan-sweep
#SBATCH --account=<cluster-user>
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/_validation_ro/nansweep-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/_validation_ro/nansweep-%j.err
set -uo pipefail
ROOT=/scratch/<cluster-user>/cliu238/fomo26
source "$ROOT/fomo_env/bin/activate"
python3 -u "$ROOT/_validation_ro/nan_sweep.py"
