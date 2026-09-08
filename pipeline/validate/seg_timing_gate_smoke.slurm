#!/bin/bash
#SBATCH --job-name=fomo26-seg-timing-smoke
#SBATCH --partition=l40s,a100,nvl,h100   # Any GPU — smoke test only; "easy-GPU before long queue" convention
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00                   # 1 case × 2 tasks × ≤120s + overhead
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/seg-timing-smoke-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/seg-timing-smoke-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# An earlier plan SMOKE — verify profiler doesn't crash on model load + 1 forward
# on T2 (SEG009) and T4 (SEG010) before requesting H100 time for the real gate.
#
# This run does NOT make the gate decision (NOT H100, NOT representative). If
# this passes (both tasks complete a single forward without traceback), the
# real gate (seg_timing_gate.slurm) is safe to submit on H100.
# ─────────────────────────────────────────────────────────────────────────────

set -e

# Lmod is not always sourced on every partition; guard with command -v.
# venv has Python 3.11 baked in, so the module loads are advisory.
if command -v module >/dev/null 2>&1; then
    module purge
    module load gcc/9.3.0 python/3.11.9
fi

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate

set -a
source $FOMO_ROOT/.env
set +a

export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export NUMEXPR_MAX_THREADS=8

mkdir -p $FOMO_ROOT/logs
cd $FOMO_ROOT

SEG009_CKPT=$(find "$ASPARAGUS_MODELS" -path "*run_id=925769*" -name "best.ckpt" 2>/dev/null | head -1)
SEG010_CKPT=$(find "$ASPARAGUS_MODELS" -path "*run_id=690109*" -name "best.ckpt" 2>/dev/null | head -1)

[ -z "$SEG009_CKPT" ] && { echo "ERROR: SEG009 ckpt missing"; exit 1; }
[ -z "$SEG010_CKPT" ] && { echo "ERROR: SEG010 ckpt missing"; exit 1; }

echo "=== Smoke context ==="
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -2
echo ""

# n_cases=1 — just confirm load + first forward + write don't error
T2_RC=0
echo "=== Smoke T2 (SEG009) n_cases=1 ==="
python3 $FOMO_ROOT/cluster/seg_timing_profiler.py \
    --checkpoint "$SEG009_CKPT" \
    --input_dir  "$ASPARAGUS_DATA/SEG009_FOMO26_Meningioma/Task_2/preprocessed" \
    --task SEG009_FOMO26_Meningioma \
    --input_channels 2 --output_channels 2 \
    --n_cases 1 \
    --patch_size 160 160 160 --overlap 0.5 \
    --use_bf16 true --input_pattern "**/*.pt" || T2_RC=$?

echo ""
T4_RC=0
echo "=== Smoke T4 (SEG010) n_cases=1 ==="
python3 $FOMO_ROOT/cluster/seg_timing_profiler.py \
    --checkpoint "$SEG010_CKPT" \
    --input_dir  "$ASPARAGUS_DATA/SEG010_FOMO26_TrigeminalNeuralgia/Task_4/preprocessed" \
    --task SEG010_FOMO26_TrigeminalNeuralgia \
    --input_channels 1 --output_channels 3 \
    --n_cases 1 \
    --patch_size 160 160 160 --overlap 0.5 \
    --use_bf16 true --input_pattern "**/*.pt" || T4_RC=$?

echo ""
echo "=== Smoke verdict ==="
echo "T2 rc=$T2_RC, T4 rc=$T4_RC"
# Note: smoke t_max likely fails the 120s gate on non-H100 GPUs (l40s is slower).
# Profiler exits 1 on gate FAIL, but smoke considers that OK — only a non-zero
# from a non-gate cause (e.g. model load error, shape mismatch) should block.
# So we DO NOT exit non-zero here; the real gate (seg_timing_gate.slurm) decides.
# Instead, check the log for tracebacks vs the gate FAIL line.
if grep -qE "Traceback|RuntimeError|ImportError" $FOMO_ROOT/logs/seg-timing-smoke-${SLURM_JOB_ID}.err 2>/dev/null; then
    echo "Smoke FAIL: stderr contains traceback — fix before H100 submit"
    exit 1
fi
echo "Smoke OK: no traceback in stderr — H100 gate submit is safe"
exit 0
