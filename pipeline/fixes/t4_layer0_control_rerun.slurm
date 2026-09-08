#!/bin/bash
#SBATCH --job-name=t4-layer0-ctrl-rerun
#SBATCH --partition=a100,l40s,nvl
#SBATCH --account=<cluster-user>
#SBATCH --exclude=n03,n06,n07,n09,h04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t4layer0ctrlrerun-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/t4layer0ctrlrerun-%j.err
# =============================================================================
# Phase 17, an earlier plan -- owner-directed CONTROL-ARM REPAIR RERUN
# (docs/t4_layer0_control_rerun_amendment_20260810.md, committed BEFORE this
# job was dispatched, per the owner's mandatory-ordering instruction).
#
# WHY. The originally-executed Layer 0 read reused Phase 16's own already-
# committed no-mirror baseline (cluster/t4_kfold_screen_result.json,
# generated 2026-08-10T00:02:30Z) unmodified, which covered only 5 of 8 folds
# (excluded_folds_reasons: folds 3/6/7 had "metrics json present but NO
# preserved ckpt"). The mirror arm ran ~23h later, once all 8 folds had a
# fresh checkpoint. This job produces a FRESH mirror=False, all-8-fold run on
# TODAY's already-committed code (same commits that produced the mirror arm:
# 66bf40b/3d559f1/7f67791) -- matching the mirror arm in BOTH fold coverage
# AND code revision, restoring the input to the locked evaluation_axis
# ("internal K=8 own-held-out population").
#
# --time=6:00:00: measured mirror=False single-checkpoint cost is 18.60s/97.02s
# (mirror=False/True). t4_kfold_screen.py's per-subject pass loads ALL 8
# usable-fold checkpoints per subject (spread diagnostic) -> ~8*18.60s =~
# 148.8s/subject * 40 subjects =~ 5952s =~ 1.65h. 6h gives >3.5x headroom --
# this plan already had to correct one job's walltime mid-flight; this
# budget is deliberately generous from the start, not corrected reactively.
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
# nodes while torch correctly raises. Exit 42 =
# unusable node, distinct from a real inference failure.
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

echo "=== control-arm rerun: cluster/t4_kfold_screen.py (no --mirror) -- full 8-fold own-held-out batch, TODAY's code ==="
python3 $R/cluster/t4_kfold_screen.py \
    --out $R/cluster/t4_kfold_screen_result_control_rerun.json \
    || { echo "FATAL control-arm rerun" >&2; exit 1; }

echo "=== disk-verify output (never sacct-verify) ==="
python3 - <<PYEOF
import json
d = json.load(open("$R/cluster/t4_kfold_screen_result_control_rerun.json"))
assert d.get("mirror") is False, f"expected mirror=False, got {d.get('mirror')!r}"
assert d.get("usable_folds") == [0,1,2,3,4,5,6,7], f"expected all 8 usable folds, got {d.get('usable_folds')!r}"
assert d.get("subjects_scored") == 40, f"expected 40 subjects_scored, got {d.get('subjects_scored')!r}"
assert len(d.get("primary_cells", [])) == 80, f"expected 80 primary_cells, got {len(d.get('primary_cells', []))}"
print(f"VERIFIED: mirror={d['mirror']} usable_folds={d['usable_folds']} subjects_scored={d['subjects_scored']} primary_cells={len(d['primary_cells'])}")
PYEOF

date -u
echo "=== done ==="
