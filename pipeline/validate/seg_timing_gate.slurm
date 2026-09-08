#!/bin/bash
#SBATCH --job-name=fomo26-seg-timing-gate
#SBATCH --partition=nvl,h100             # H100 only (gate must reflect H100 inference; nvl preferred — verified more idle)
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>                # PI account (NO `_gpu` suffix — sacctmgr-verified)
#SBATCH --gres=gpu:1                      # 1× H100 80GB SXM5 (production-equivalent)
#SBATCH --cpus-per-task=31                # H100 partition: ~31 CPU/GPU (matches 32 CPU container budget)
#SBATCH --mem=128G                        # NIfTI write + sliding-window buffer; conservative
#SBATCH --time=00:30:00                   # Two tasks × ≤63 cases × ≤120s/case + load = well under 30min
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/seg-timing-gate-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/seg-timing-gate-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 an earlier plan — Seg 120s/case Timing Gate (R5 / Phase-3 EXIT)
#
# Profiles the two seg tasks (T2 SEG009 Meningioma, T4 SEG010 Trigeminal) on
# H100 to determine whether per-case inference completes within the FOMO26
# 120s/case hard limit. If EITHER task busts the gate, Phase 4 is BLOCKED
# until levers (overlap=0.25 / patch / bf16) are applied + re-profiled.
#
# Profiler: cluster/seg_timing_profiler.py
#   - Mirrors Phase-4 container code path: read → z-score → MONAI sliding-window
#     inference (bf16-mixed, gaussian blend) → argmax → affine restore → NIfTI write
#   - Gate decision on WORST-CASE t_max (not mean)
#   - Cold-start case INCLUDED in t_max (matches container first-forward cost)
#   - Exits non-zero on FAIL so the SLURM step status surfaces the gate
#
# CHECKPOINTS (Wave-2 an earlier plan outputs; both off LeJEPA-v3 stem run_id=89708):
#   T2 SEG009: run_id=925769 → models/.../SEG009_FOMO26_Meningioma/.../checkpoints/best.ckpt
#   T4 SEG010: run_id=690109 → models/.../SEG010_FOMO26_TrigeminalNeuralgia/.../checkpoints/best.ckpt
#
# FINETUNE-VERIFIED PARAMS (hydra/config.yaml for each run):
#   training.patch_size = [160, 160, 160]   (NOT the profiler's 128 default)
#   hardware.precision  = bf16-mixed        (use_bf16=True in profiler)
#   hardware.compile_mode = default         (torch.compile JIT; cold-start case absorbs cost)
#
# CHANNEL COUNTS (dataset.json):
#   SEG009: n_modalities=2 → --input_channels 2 ;  n_classes=2 → --output_channels 2
#   SEG010: n_modalities=1 → --input_channels 1 ;  n_classes=3 → --output_channels 3
#
# CASE COUNT:
#   Use ALL available preprocessed volumes (SEG009=23, SEG010=40) for the most
#   honest worst-case picture. Plan calls for "≥10 cases minimum" — we exceed by
#   profiling everything we have. Runtime ≤ N × 120s = well under 30-min walltime.
#
# OUTPUT: per-case timing + [PHASE-3 EXIT GATE] PASS/FAIL line per task.
# ─────────────────────────────────────────────────────────────────────────────

set -e  # Fail-fast — if either task busts, the next won't silently mask it
# (BUT: profiler exits 1 on gate FAIL; we explicitly capture that with `|| T?_RC=$?`
#  so set -e does NOT mask a clean FAIL — only crashes/typos abort early.)

# Lmod not always sourced; venv supplies python3.11 anyway.
if command -v module >/dev/null 2>&1; then
    module purge
    module load gcc/9.3.0 python/3.11.9
fi

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate

# Source .env so $ASPARAGUS_MODELS / $ASPARAGUS_DATA are set
set -a
source $FOMO_ROOT/.env
set +a

# torch.compile + inductor cache fix (asparagus common_issues.md)
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export NUMEXPR_MAX_THREADS=8

mkdir -p $FOMO_ROOT/logs
cd $FOMO_ROOT

# ─── Resolve seg checkpoints from run_ids ────────────────────────────────────
SEG009_CKPT=$(find "$ASPARAGUS_MODELS" -path "*run_id=925769*" -name "best.ckpt" 2>/dev/null | head -1)
SEG010_CKPT=$(find "$ASPARAGUS_MODELS" -path "*run_id=690109*" -name "best.ckpt" 2>/dev/null | head -1)

if [ -z "$SEG009_CKPT" ] || [ ! -f "$SEG009_CKPT" ]; then
    echo "ERROR: SEG009 best.ckpt not found for run_id=925769"
    exit 1
fi
if [ -z "$SEG010_CKPT" ] || [ ! -f "$SEG010_CKPT" ]; then
    echo "ERROR: SEG010 best.ckpt not found for run_id=690109"
    exit 1
fi

# Report GPU + checkpoint sizes for the log
echo "=== Cluster context ==="
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -2
echo "SEG009 ckpt: $SEG009_CKPT ($(du -h "$SEG009_CKPT" | cut -f1))"
echo "SEG010 ckpt: $SEG010_CKPT ($(du -h "$SEG010_CKPT" | cut -f1))"
echo ""

# ─── Task 2: SEG009 Meningioma ──────────────────────────────────────────────
echo "=================================================================="
echo "=== Profiling Task 2: SEG009_FOMO26_Meningioma  (~25% of FOMO26)"
echo "=================================================================="

T2_RC=0
python3 $FOMO_ROOT/cluster/seg_timing_profiler.py \
    --checkpoint "$SEG009_CKPT" \
    --input_dir  "$ASPARAGUS_DATA/SEG009_FOMO26_Meningioma/Task_2/preprocessed" \
    --task SEG009_FOMO26_Meningioma \
    --input_channels 2 \
    --output_channels 2 \
    --n_cases 23 \
    --patch_size 160 160 160 \
    --overlap 0.5 \
    --use_bf16 true \
    --input_pattern "**/*.pt" || T2_RC=$?

echo ""
echo "Task 2 exit code: $T2_RC"
echo ""

# ─── Task 4: SEG010 Trigeminal ──────────────────────────────────────────────
echo "=================================================================="
echo "=== Profiling Task 4: SEG010_FOMO26_TrigeminalNeuralgia  (~25% of FOMO26)"
echo "=================================================================="

T4_RC=0
python3 $FOMO_ROOT/cluster/seg_timing_profiler.py \
    --checkpoint "$SEG010_CKPT" \
    --input_dir  "$ASPARAGUS_DATA/SEG010_FOMO26_TrigeminalNeuralgia/Task_4/preprocessed" \
    --task SEG010_FOMO26_TrigeminalNeuralgia \
    --input_channels 1 \
    --output_channels 3 \
    --n_cases 40 \
    --patch_size 160 160 160 \
    --overlap 0.5 \
    --use_bf16 true \
    --input_pattern "**/*.pt" || T4_RC=$?

echo ""
echo "Task 4 exit code: $T4_RC"

# ─── Final gate verdict ─────────────────────────────────────────────────────
echo ""
echo "=================================================================="
echo "=== PHASE-3 EXIT GATE SUMMARY"
echo "=================================================================="
if [ "$T2_RC" -eq 0 ] && [ "$T4_RC" -eq 0 ]; then
    echo "[PHASE-3 EXIT GATE] BOTH SEG009 + SEG010 PASS — Phase 4 unblocked"
    exit 0
else
    echo "[PHASE-3 EXIT GATE] FAIL — at least one task busted (T2 rc=$T2_RC, T4 rc=$T4_RC)"
    echo "Apply levers (overlap=0.25 / bf16 / patch size) per profiler FAIL output, re-run."
    exit 1
fi
