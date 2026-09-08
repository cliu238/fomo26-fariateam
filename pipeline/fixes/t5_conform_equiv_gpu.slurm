#!/bin/bash
#SBATCH --job-name=t5-equiv-gpu
#SBATCH --partition=l40s,a100,nvl
#SBATCH --account=<cluster-user>
#SBATCH --qos=qos_gpu
#SBATCH --exclude=n02,n03,n06,n07,n08,n14,l06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=9
#SBATCH --mem=32G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t5equivgpu-%j.out
# =============================================================================
# GATE-4, precision control. The CPU run of t5_conform_equiv_check.py proved the offline and
# in-container conform routes agree to 0.000000 years on all 90 volumes, but it reproduced the
# PUBLISHED aggregates (job 1985948) only to 0.006-0.026 years, tripping a threshold set at
# 0.010. Job 1985948 ran on an NVIDIA L40S, i.e. through the bf16 autocast branch of
# predict_base.clsreg_logits, while a CPU run takes the float32 branch. This job re-runs the
# identical script ON A GPU. If bf16-vs-float32 is the whole story, the published aggregates
# reproduce exactly and GATE-4 is clean.
# Read-only on every shipped artefact. Nothing is rebuilt. Nothing is submitted.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
W=$R/t5geo
hostname; nvidia-smi --query-gpu=name --format=csv,noheader; date -u
module purge 2>/dev/null || true
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
sha256sum $R/containers/*.sif > /tmp/t5eq_before.txt
apptainer exec --nv --bind $R:$R $R/geo_build/task3_geo.sif python $W/t5_conform_equiv_check.py
echo "rc=$?"
sha256sum $R/containers/*.sif > /tmp/t5eq_after.txt
diff -q /tmp/t5eq_before.txt /tmp/t5eq_after.txt && echo "INVARIANT OK" || { echo "FATAL sif changed" >&2; exit 98; }
rm -rf $W/equivtmp
date -u; echo "=== done ==="
