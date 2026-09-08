#!/bin/bash
#SBATCH --job-name=t4-incontainer-mirror
#SBATCH --partition=nvl
#SBATCH --account=<cluster-user>
#SBATCH --exclude=n02,n03,n06,n07,n08,n09,n14,h04,l06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=96G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t4incontainermirror-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/t4incontainermirror-%j.err
# =============================================================================
# Phase 17, an earlier plan -- M1: mirror TTA's per-case cost measured INSIDE an
# existing container against the hard 120 s/case budget, on the same node/GPU/
# subjects as a same-job re-measurement of the shipped 3-member ensemble.
#
# PARTITION IS PINNED TO A SINGLE GPU CLASS ON PURPOSE -- no fallback list.
# The 120 s/case budget is defined on H100 80 GB. An A100 landing would most
# likely produce FITS_NO_MARGIN or OVER_BUDGET, and therefore a "don't spend
# the attempt" recommendation, for a purely HARDWARE reason while wearing a
# pre-registered label. If this class is unavailable long enough to block the
# plan, that is an owner decision to re-scope, never a licence to silently
# substitute a different GPU class. The locked prereg's own
# hardware_divergence_rule is the second line of defence: a same-job
# re-measurement of task4_kfold3.sif that deviates >15% from its 93.055 s
# precedent sets anchor_comparability=DIVERGENT and makes the ship
# recommendation NOT EVALUABLE.
#
# --time=3:00:00 against a ~25 min expectation (16 timed invocations: 5
# subjects x 3 configs + 1 excluded warm-up; the cluster-path mirror cost was
# 97.02 s and the kfold3 anchor 93.06 s, so ~16 x ~100 s ~= 27 min plus
# apptainer startup and the sha256 passes over three multi-GB images). This
# phase already had to correct one undersized walltime mid-flight; this budget
# is deliberately generous from the start, not corrected reactively.
#
# NO IMAGE IS EVER CREATED HERE. Every container touch is `apptainer exec`,
# and the script brackets all of them with this repo's own G-invariant
# sha256 before/after diff over $R/containers/*.sif.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26

echo "=== node ==="
hostname
date -u
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
echo "SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-}"
nvidia-smi -L | head -1 || { echo "FATAL: dead GPU node" >&2; exit 99; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

module purge
module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
set -a; source $R/.env; set +a
export APPTAINER_CACHEDIR=$R/.apptainer_cache
export APPTAINER_TMPDIR=$R/.apptainer_tmp
export PYTHONDONTWRITEBYTECODE=1
cd $R

echo "=== apptainer ==="
which apptainer || { echo "FATAL: apptainer not on PATH" >&2; exit 98; }
apptainer --version

# PRE-FLIGHT: gate on TORCH, not nvidia-smi -- nvidia-smi reports a healthy GPU on the dead
# nodes while torch correctly raises. Exit 42 =
# unusable node, distinct from a real measurement failure.
python3 - <<'PYEOF'
import sys, torch
if not torch.cuda.is_available():
    print("PREFLIGHT: torch.cuda.is_available() is False -- dead GPU node.", file=sys.stderr)
    sys.exit(42)
free, total = torch.cuda.mem_get_info()
print(f"PREFLIGHT: torch sees {torch.cuda.get_device_name(0)}  free={free/2**20:.0f} MiB  total={total/2**20:.0f} MiB")
if free / 2**20 < 40000:
    print(f"PREFLIGHT: only {free/2**20:.0f} MiB free, floor is 40000 MiB.", file=sys.stderr)
    sys.exit(42)
PYEOF
PREFLIGHT_RC=$?
if [ "$PREFLIGHT_RC" -ne 0 ]; then
    echo "FATAL: preflight failed (rc=$PREFLIGHT_RC) -- unusable node, refusing to proceed" >&2
    exit "$PREFLIGHT_RC"
fi

echo "=== M1: in-container mirror timing (3 configs x 5 subjects, one node, one GPU) ==="
python3 $R/cluster/t4_incontainer_mirror_timing.py \
    --out $R/cluster/t4_incontainer_mirror_timing_result.json \
    --prereg $R/cluster/t4_m2_headtohead_prereg.json \
    --precedent $R/cluster/task4_kfold3_equivalence_result.json \
    --tag "${SLURM_JOB_ID:-local}" \
    || { echo "FATAL: M1 timing run failed" >&2; exit 1; }

echo "=== disk-verify output (never sacct-verify) ==="
python3 - <<PYEOF
import json
d = json.load(open("$R/cluster/t4_incontainer_mirror_timing_result.json"))
assert d["n_replacements"] == 2, d["n_replacements"]
assert d["overlay_derived_from"] == "baked", d["overlay_derived_from"]
assert d["sif_invariant_diff_empty"] is True, d["sif_invariant_diff_empty"]
assert d["stem_canonical_sha256_ok"] is True, d["stem_canonical_sha256_ok"]
assert d["partition"] == "nvl", d["partition"]
assert len(d["rows"]) == 15, len(d["rows"])
assert all(r["returncode"] == 0 for r in d["rows"])
assert all(r["marker_seen"] for r in d["rows"] if r["config"] == "single_mirror8")
assert not any(r["marker_seen"] for r in d["rows"] if r["config"] == "single_nomirror")
print("VERIFIED:", d["verdict_m1"], d["anchor_comparability"], d["worst_timing_sec_by_config"])
PYEOF

date -u
echo "=== done ==="
