#!/bin/bash
#SBATCH --job-name=t4-layer0-mirror
#SBATCH --partition=a100,l40s,nvl
#SBATCH --account=<cluster-user>
#SBATCH --exclude=n02,n03,n06,n07,n08,n09,n14,h04,l06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t4layer0mirror-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/t4layer0mirror-%j.err
# =============================================================================
# Phase 17, an earlier plan -- Layer 0 (mirror/flip TTA) real GPU run.
#
# Runs in this ORDER, both inside fomo_env, on the SAME node:
#   (a) cluster/t4_mirror_timing.py --real  -- cheap, ONE subject/ONE checkpoint,
#       surfaces the per-subject mirror-TTA wall-clock cost EARLY, before the
#       bulk 8-fold batch spends the rest of this job's walltime.
#   (b) cluster/t4_kfold_screen.py --mirror -- the full per-fold-own-held-out
#       batch with mirror=True threaded through every checkpoint's inference.
#
# The existing no-mirror baseline (cluster/t4_kfold_screen_result.json, Phase
# 16's own committed output, disk-verified byte-identical Mac<->cluster before
# this job was dispatched) is REUSED unmodified as Layer 0's control arm --
# NOT regenerated here, since the mirror kwarg defaults to False and this
# file's generation is byte-for-byte unaffected by an earlier plan's edits.
#
# --time=16:00:00 (RAISED from the original conservative --time=8:00:00 after
# job 2038593's own stage-(a) real measurement came back: mirror=True costs
# 96.69s vs mirror=False's 20.62s for ONE checkpoint -- a ~4.7x ratio, not the
# up-to-~8x this file originally budgeted for). t4_kfold_screen.py's own
# per-subject inference pass loads EVERY usable fold's checkpoint (now 8, all
# folds fresh) for its spread diagnostic, not just the subject's home fold --
# so worst-case per-subject cost is ~8 * 96.69s =~ 774s, and over 40 subjects
# that is =~ 8.6h, already AT OR OVER an 8h budget with zero margin for job
# startup/preflight/preprocessing overhead. `scontrol update TimeLimit` on the
# already-RUNNING job 2038593 returned "Access/permission denied" (a non-admin
# user cannot raise a running job's walltime on this cluster), so job 2038593
# was cancelled (its stage-(a) output was already safely on disk, and stage
# (b) had not yet written anything) and THIS file's own --time raised before
# resubmission -- never a repeated cancel-and-resubmit loop, a single
# evidence-based correction (this project's own standing rule: fix a mis-sized
# walltime in place when possible, never blindly resubmit).
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
hostname; date -u
nvidia-smi -L | head -1 || { echo "FATAL dead GPU" >&2; exit 99; }

module purge
module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
set -a; source $R/.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export NUMEXPR_MAX_THREADS=8
cd $R

# PRE-FLIGHT: gate on TORCH, not nvidia-smi -- nvidia-smi reports a healthy GPU on the dead
# nodes while torch correctly raises. Mirrors
# finetune_kfold_multiarm.slurm's own preflight. Exit 42 = unusable node, distinct from a real
# inference failure.
python3 - <<'PYEOF'
import sys, torch
if not torch.cuda.is_available():
    print("PREFLIGHT: torch.cuda.is_available() is False -- dead GPU node.", file=sys.stderr)
    sys.exit(42)
free, total = torch.cuda.mem_get_info()
print(f"PREFLIGHT: torch sees {torch.cuda.get_device_name(0)}  free={free/2**20:.0f} MiB  total={total/2**20:.0f} MiB")
try:
    x = torch.zeros(int(2e9 // 4), device="cuda")
    del x
    torch.cuda.empty_cache()
except Exception as e:
    print(f"PREFLIGHT: could not allocate ~2GiB on the device: {e}", file=sys.stderr)
    sys.exit(42)
if free / 2**20 < 40000:
    print(f"PREFLIGHT: only {free/2**20:.0f} MiB free, floor is 40000 MiB.", file=sys.stderr)
    sys.exit(42)
PYEOF
PREFLIGHT_RC=$?
if [ "$PREFLIGHT_RC" -ne 0 ]; then
    echo "FATAL: preflight failed (rc=$PREFLIGHT_RC) -- unusable node, refusing to proceed" >&2
    exit "$PREFLIGHT_RC"
fi

echo "=== stage (a)/2: cluster/t4_mirror_timing.py --real -- direct per-subject mirror cost ==="
python3 $R/cluster/t4_mirror_timing.py --real --out $R/cluster/t4_mirror_timing_result.json \
    || { echo "FATAL stage (a)" >&2; exit 1; }

echo "=== stage (b)/2: cluster/t4_kfold_screen.py --mirror -- full 8-fold own-held-out batch ==="
python3 $R/cluster/t4_kfold_screen.py --mirror \
    --out $R/cluster/t4_kfold_screen_result_mirror.json \
    || { echo "FATAL stage (b)" >&2; exit 1; }

echo "=== disk-verify both outputs (never sacct-verify) ==="
python3 - <<PYEOF
import json
d1 = json.load(open("$R/cluster/t4_mirror_timing_result.json"))
assert d1.get("delta_seconds") is not None, "t4_mirror_timing_result.json missing delta_seconds"
assert d1["seconds_mirror_true"] > d1["seconds_mirror_false"], "mirror did not cost more -- wiring bug"
d2 = json.load(open("$R/cluster/t4_kfold_screen_result_mirror.json"))
assert d2.get("mirror") is True, "t4_kfold_screen_result_mirror.json 'mirror' field is not True"
assert d2.get("primary_cells"), "t4_kfold_screen_result_mirror.json has zero primary_cells"
print(f"VERIFIED: timing delta={d1['delta_seconds']:.2f}s  mirror_result primary_cells={len(d2['primary_cells'])}  usable_folds={d2.get('usable_folds')}")
PYEOF

date -u
echo "=== done ==="
