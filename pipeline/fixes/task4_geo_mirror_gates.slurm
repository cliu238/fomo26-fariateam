#!/bin/bash
#SBATCH --job-name=t4-geomirror-gates
#SBATCH --partition=nvl,h100
#SBATCH --account=<cluster-user>
#SBATCH --exclude=n02,n03,n06,n07,n08,n09,n14,h04,l06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:30:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t4-geomirror-gates-%j.out
# =============================================================================
# task4_geo_mirror_gates.slurm -- an earlier task. ONE GPU job running, IN ORDER:
#   (i)  cluster/task4_geo_mirror_gates.py gates  -> G-equiv (4-config same-job bit-identity on
#        the NEW image vs the SCORED task4_geo.sif, marker proofs) + G-timing (worst TIMED
#        new_mirror case; STOP threshold 110 s against the 120 s/case budget) + G-invariant
#        (all shipped .sif + canonical_sha256.txt byte-identical before/after)
#   (ii) ONLY if (i) passes: the OFFICIAL validator (--task task4 --no-gpu) against the new image,
#        preceded by an LFS-pointer fixture guard.
#
# PARTITION IS PINNED TO THE H100 CLASS (nvl, h100) ON PURPOSE -- never a100. The 120 s/case
# budget is defined on H100 80 GB and M1's 96.19 s worst (job 2044695) was measured on H100 NVL;
# an a100 landing would produce a non-comparable timing and could yield a false STOP (or a false
# PASS). If the class is unavailable long enough to block the plan, the plan checkpoints to the
# SUMMARY (status incomplete) rather than re-partitioning.
#
# Both RCs are captured DIRECTLY from $? -- never through tee/grep (a gate that cannot fail is
# not a gate; job 2011346's false PASS came from exactly that mistake).
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
D=$R/t4geomirror_build
SIF=$D/task4_geo_mirror.sif
GEO_SIF=$R/geo_build/task4_geo.sif
hostname; date -u
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}  SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-}"

module purge
module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
export PYTHONDONTWRITEBYTECODE=1
set -a; source $R/.env; set +a
cd $R

echo "### PREFLIGHT -- torch-based GPU check (real allocation + free-memory floor) ###"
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
if free / 2**20 < 60000:
    print(f"PREFLIGHT: only {free/2**20:.0f} MiB free, floor is 60000 MiB.", file=sys.stderr)
    sys.exit(42)
print("PREFLIGHT OK")
PYEOF
PREFLIGHT_RC=$?
if [ "$PREFLIGHT_RC" -ne 0 ]; then
    echo "PREFLIGHT FAILED rc=${PREFLIGHT_RC} on $(hostname) -- exiting without running gates" >&2
    exit $PREFLIGHT_RC
fi

[ -f "$SIF" ] || { echo "ERROR: built container not found: $SIF" >&2; exit 2; }
[ -f "$GEO_SIF" ] || { echo "ERROR: geo image not found: $GEO_SIF" >&2; exit 2; }
[ -f "$R/cluster/task4_geo_mirror_gates.py" ] || { echo "ERROR: gates script missing" >&2; exit 2; }
[ -f "$R/cluster/t4_incontainer_mirror_timing_result.json" ] || { echo "ERROR: M1 JSON missing" >&2; exit 2; }
[ -f "$R/cluster/task4_kfold3_equivalence_result.json" ] || { echo "ERROR: precedent JSON missing" >&2; exit 2; }

echo
echo "################################################################################"
echo "# (i) G-equiv + G-timing + G-invariant  (cluster/task4_geo_mirror_gates.py gates)"
echo "################################################################################"
python3 "$R/cluster/task4_geo_mirror_gates.py" gates \
    --sif "$SIF" \
    --geo-sif "$GEO_SIF" \
    --m1-json "$R/cluster/t4_incontainer_mirror_timing_result.json" \
    --precedent "$R/cluster/task4_kfold3_equivalence_result.json" \
    --out "$R/cluster/task4_geo_mirror_gates_result.json" \
    --tag "${SLURM_JOB_ID:-local}" \
    --budget-sec 120 --stop-sec 110
RC1=$?
echo "gates rc=${RC1}"

RC2=""
if [ "$RC1" -eq 0 ]; then
    echo
    echo "################################################################################"
    echo "# (ii) OFFICIAL validator (--task task4 --no-gpu) with LFS-pointer fixture guard"
    echo "################################################################################"
    if [ ! -f "$R/official_validator/container_validator/validate.py" ]; then
        echo "ERROR: official validator missing at $R/official_validator/container_validator/validate.py" >&2
        exit 3
    fi
    N_FIX=$(find "$R/official_validator" -name '*.nii.gz' | wc -l)
    N_PTR=$(find "$R/official_validator" -name '*.nii.gz' -size -1k | wc -l)
    echo "fixtures: ${N_FIX} .nii.gz, ${N_PTR} under 1k (LFS pointers)"
    if [ "$N_FIX" -lt 1 ] || [ "$N_PTR" -ne 0 ]; then
        echo "ERROR: validator fixtures are missing or are git-lfs pointers. REMEDY: on the Mac run" >&2
        echo "  git lfs clone https://github.com/fomo26/container-validator  then rsync the fixtures to $R/official_validator" >&2
        exit 3
    fi
    ( cd "$R/official_validator" && python3 container_validator/validate.py \
          --task task4 --sif "$SIF" --no-gpu ) > "$D/official_validator.log" 2>&1
    RC2=$?
    cat "$D/official_validator.log"
    echo "official validator rc=${RC2}"
else
    echo
    echo "SKIPPING official validator -- gates did not pass (rc=${RC1})."
fi

echo
echo "================ T4 GEO+MIRROR GATES SUMMARY ================"
if [ "$RC1" -eq 0 ] && [ -n "$RC2" ] && [ "$RC2" -eq 0 ]; then
    OVERALL=0
    echo "ALL GATES PASSED (G-equiv + G-timing + G-invariant + official validator)."
else
    OVERALL=1
    echo "GATE(S) FAILED: gates_rc=${RC1} validator_rc=${RC2:-not_run}"
fi
python3 - "$D/gates_status.json" "$RC1" "${RC2:-}" "$OVERALL" "${SLURM_JOB_ID:-}" "$(hostname)" <<'PYEOF'
import json, sys
_, out, rc1, rc2, overall, job, host = sys.argv
json.dump({"rc_gates": int(rc1), "rc_validator": (int(rc2) if rc2 != "" else None),
           "overall": int(overall), "job_id": job, "hostname": host}, open(out, "w"), indent=2)
print(open(out).read())
PYEOF
date -u
exit $OVERALL
