#!/bin/bash
#SBATCH --job-name=fomo26-container-timing
#SBATCH --partition=a100,nvl          # 80GB GPUs only (seg T4 is 360x512x512 — avoid l40s 48GB OOM); nvl==H100==production
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>             # PI account (NO _gpu suffix — sacctmgr-verified)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11             # a100: 11 CPU/GPU (DefCpuPerGPU=11)
#SBATCH --mem=64G
#SBATCH --time=00:30:00                # 7 containers x (cold start + 1 case) << 30min; backfill-friendly
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/container-timing-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/container-timing-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Phase 4 (pre-04-05) — End-to-end 120s/case container timing benchmark.
#
# Confirms each of the 7 submission .sif runs end-to-end (apptainer startup +
# in-container ckpt load + monai import + inference) under the 120s/case H100
# budget, on REAL raw task_raw/ cases (the same data Phase-3's seg_timing_profiler
# used). Phase 3 already cleared the seg INFERENCE path on H100 NVL (SEG009 5.17s,
# SEG010 22.53s); this is the containerized confirmation + first timing of the 5
# non-seg tasks. See cluster/container_timing_harness.py.
#
# NO Synapse, no submission — pure local de-risking.
# ─────────────────────────────────────────────────────────────────────────────
set -uo pipefail

module purge
module load gcc/9.3.0 python/3.11.9   # verified via finetune_task4_trigeminal.slurm

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source "$FOMO_ROOT/fomo_env/bin/activate"   # python3.11 for the harness (stdlib only; numpy/nibabel available too)

# Source .env (kept for parity with other SLURM scripts; harness needs no secrets)
set -a
source "$FOMO_ROOT/.env"
set +a

# Bind the scratch tree so the containers can read task_raw/ inputs + write results/.
export APPTAINER_BINDPATH="$FOMO_ROOT"

mkdir -p "$FOMO_ROOT/logs" "$FOMO_ROOT/results/timing_outputs"
cd "$FOMO_ROOT"

echo "Host: $(hostname)  Job: ${SLURM_JOB_ID:-NA}  Partition: ${SLURM_JOB_PARTITION:-NA}"
echo "Running container timing harness..."
echo ""

python3 cluster/container_timing_harness.py

echo ""
echo "=== container timing benchmark complete ==="
echo "task6 .npy (for submit_env format check) under: $FOMO_ROOT/results/timing_outputs/task6/"
