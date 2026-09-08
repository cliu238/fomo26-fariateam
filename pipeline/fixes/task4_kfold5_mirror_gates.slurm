#!/bin/bash
#SBATCH --job-name=t4-kfold5mirror-gates
#SBATCH --partition=nvl,h100
#SBATCH --account=<cluster-user>
#SBATCH --exclude=n06,n07,n08,n09,n14
#SBATCH --gres=gpu:1
# EXCLUDE NOTE (2026-08-15T12:45Z, an earlier task): the plan's exclude list was
# n02,n03,n06,n07,n08,n09,n14,h04, but sbatch now REJECTS the whole job with "Invalid node name
# specified" because n02, n03 and h04 are no longer in the Slurm config (`scontrol show node n02`
# -> "Node n02 not found"; nvl = n[06-16], h100 = h[06-16] as of this timestamp). Excluding a
# node that no longer exists is vacuous -- it can never be allocated -- so the surviving members
# of the known-bad list are kept and the three vanished names are dropped. Never pass a CLI
# exclude here: it would REPLACE this list.
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:30:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t4-kfold5mirror-gates-%j.out
# =============================================================================
# task4_kfold5_mirror_gates.slurm -- an earlier task. ONE H100-class GPU job running, IN ORDER:
#   (i)  cluster/task4_kfold5_mirror_gates.py gates : G-equiv (4-config same-job bit-identity with
#        the fold-5 head: NEW+bind(geo baked module) == GEO+bind(fold-5 ckpt); NEW as-is ==
#        GEO+bind(fold-5 ckpt)+bind(M1 overlay); NEW as-is != NEW+bind(geo baked); MIRROR_PROBE_ACTIVE
#        marker on exactly the two mirror rows), G-timing (worst timed new_mirror <= 110 s STOP
#        threshold vs the 120 s/case budget), G-invariant (all shipped .sif byte-identical),
#        triple ckpt identity + structural shas.
#   (ii) ONLY if (i) passes: the OFFICIAL validator (--task task4 --no-gpu) with an LFS-pointer
#        fixture guard.
# Both RCs are captured DIRECTLY from $? (never through tee/grep) -- "a gate that cannot fail is
# not a gate". Verdicts live in JSON artifacts, never in grep'd stdout.
#
# PARTITION IS PINNED TO THE H100 CLASS (nvl,h100). The 120 s budget is defined on H100 and M1's
# 96.19 s was measured on H100 NVL (job 2044695) -- an a100 landing would produce a false STOP or
# a false PASS for a purely hardware reason. Never fall back to a100 for a timing-bearing gate.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
D=$R/t4kfold5mirror_build
SIF=$D/task4_kfold5_mirror.sif
CKPT=$R/cluster/kfold_cv/results_multiarm_ckpts/v3__SEG010_FOMO26_TrigeminalNeuralgia_fold5_best.ckpt
hostname; date -u
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}  SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

module purge
module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
set -a; source $R/.env; set +a
export APPTAINER_CACHEDIR=$R/.apptainer_cache
export APPTAINER_TMPDIR=$R/.apptainer_tmp
export PYTHONDONTWRITEBYTECODE=1
cd $R

echo "### PREFLIGHT -- torch-based GPU check (real allocation + 60000 MiB free floor) ###"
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
[ -f "$CKPT" ] || { echo "ERROR: preserved fold-5 ckpt not found: $CKPT" >&2; exit 2; }
[ -f "$R/cluster/task4_kfold5_mirror_gates.py" ] || { echo "ERROR: gates script missing" >&2; exit 2; }
[ -f "$R/cluster/t4_incontainer_mirror_timing.py" ] || { echo "ERROR: M1 helper module missing" >&2; exit 2; }

echo
echo "################################################################################"
echo "# (i) G-equiv (4-config) + G-timing (STOP 110 s) + G-invariant + triple ckpt identity"
echo "################################################################################"
python3 "$R/cluster/task4_kfold5_mirror_gates.py" gates \
    --sif "$SIF" \
    --geo-sif "$R/geo_build/task4_geo.sif" \
    --kfold3-sif "$R/t4kfold3_build/task4_kfold3.sif" \
    --ckpt "$CKPT" \
    --m1-json "$R/cluster/t4_incontainer_mirror_timing_result.json" \
    --precedent "$R/cluster/task4_kfold3_equivalence_result.json" \
    --out "$R/cluster/task4_kfold5_mirror_gates_result.json" \
    --tag "${SLURM_JOB_ID:-local}" \
    --budget-sec 120 --stop-sec 110
RC1=$?
echo "gates rc=${RC1}"

RC2=""
if [ "$RC1" -eq 0 ]; then
    echo
    echo "################################################################################"
    echo "# (ii) OFFICIAL validator (--task task4 --no-gpu) -- fixture guard first"
    echo "################################################################################"
    [ -f "$R/official_validator/container_validator/validate.py" ] || { echo "ERROR: official validator missing at $R/official_validator" >&2; exit 3; }
    N_FIX=$(find "$R/official_validator" -name '*.nii.gz' | wc -l)
    N_PTR=$(find "$R/official_validator" -name '*.nii.gz' -size -1k | wc -l)
    echo "fixtures: ${N_FIX} .nii.gz, ${N_PTR} LFS-pointer-sized"
    if [ "$N_FIX" -lt 1 ] || [ "$N_PTR" -ne 0 ]; then
        echo "ERROR: validator fixtures are missing or are git-lfs pointers. Remedy: on the Mac 'git lfs clone https://github.com/fomo26/container-validator' then rsync the fixtures to $R/official_validator" >&2
        exit 3
    fi
    ( cd "$R/official_validator" && python3 container_validator/validate.py \
          --task task4 --sif "$SIF" --no-gpu ) > "$D/official_validator.log" 2>&1
    RC2=$?
    tail -25 "$D/official_validator.log"
    echo "official validator rc=${RC2}"
else
    echo
    echo "SKIPPING official validator -- gates did not pass (rc=${RC1})."
fi

echo
echo "================ task4_kfold5_mirror GATES SUMMARY ================"
if [ "$RC1" -eq 0 ] && [ -n "$RC2" ] && [ "$RC2" -eq 0 ]; then
    OVERALL=0
    echo "ALL GATES PASSED (G-equiv + G-timing + G-invariant + official validator)."
else
    OVERALL=1
    echo "GATE(S) FAILED: rc_gates=${RC1} rc_validator=${RC2:-not-run}"
fi
python3 - <<PYEOF
import json
json.dump({"quick_task": "260815-bc6", "rc_gates": int("$RC1"),
           "rc_validator": (int("$RC2") if "$RC2" != "" else None),
           "overall": int("$OVERALL"), "job_id": "${SLURM_JOB_ID:-}", "hostname": "$(hostname)",
           "partition": "${SLURM_JOB_PARTITION:-}"},
          open("$D/gates_status.json", "w"), indent=1)
PYEOF
cat "$D/gates_status.json"
date -u
exit $OVERALL
