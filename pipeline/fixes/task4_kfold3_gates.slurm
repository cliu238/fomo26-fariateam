#!/bin/bash
#SBATCH --job-name=t4-kfold3-gates
#SBATCH --partition=a100,nvl
#SBATCH --account=<cluster-user>
#SBATCH --exclude=n02,n03,n06,n07,n08,n09,n14,l06,h04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t4-kfold3-gates-%j.out
# =============================================================================
# task4_kfold3_gates.slurm — ONE GPU job running, IN ORDER:
#   (i)  the inter-path (container vs independent reference) equivalence + timing gate (G-equiv,
#        G-timing) — REUSES (does not fork) cluster/task4_ens5_equivalence.py, pointed at the
#        kfold3 sif/ref-script/output paths via its existing generic --sif/--ref-script/--out
#        CLI (the equivalence math is membership-agnostic -- logit-mean + argmax-once is the
#        same identity regardless of whether the members are archived seeds or k-fold folds)
#   (ii) ONLY if (i) passes, the OFFICIAL validator against task4_kfold3.sif (--task task4)
#
# An earlier plan's held-out screen selected the k-fold candidate's 3-member membership (folds
# 5, 2, 0, ranked by own-held-out DSC) capped at MAX_ENSEMBLE_MEMBERS=3 -- the SAME measured
# timing cap that forced the archived-seed candidate down from 5 members (task4_ens5.sif,
# 136.91s G-timing FAIL) to 3 (task4_ens3.sif, 89.43s PASS). This candidate is projected at a
# similar ~89s (23.74s/member + 18.2s fixed overhead, same wrapper shape) -- G-timing below is
# the real, measured arbiter, never an assumption carried over from the archived candidate.
#
# Neither RC is piped through tee/grep — both are captured directly from $? immediately after
# the command that produces them, per this project's own "a gate that cannot fail is not a
# gate" lesson (job 2011346's false PASS from exactly that mistake).
#
# Unlike t2_armB_gates.slurm, no external checkpoint env var is required here: the 3 selected
# k-fold checkpoints are baked into task4_kfold3.sif itself (as /app/model_fold{0,1,2}.ckpt) by
# build_task4_kfold3.slurm, and both the container path and the independent reference path
# (task4_kfold3_reference_predict.py, bind-mounted in, never baked) read them from inside the
# image — following task4_ens3_gates.slurm's / task4_ens5_gates.slurm's no-external-env-var
# shape.
#
# REPRODUCIBILITY BASELINE (an earlier plan's own precedent, restated here for an earlier plan to
# actually dispatch, mirroring an earlier plan's Task 2 exactly): once this gate PASSES, an earlier plan
# is responsible for a same-code double-run reproducibility check -- run task4_kfold3.sif's own
# /app/predict.py TWICE on the SAME subject (identical code, identical input) and compute
# max_abs_logit_delta (imported from this reused cluster/task4_ens5_equivalence.py, never
# reimplemented) between the two runs' own .mean_logits.npy side-cars, so LOGIT_TOL=0.05 is
# empirically grounded for THIS candidate rather than assumed from the archived candidate's own
# 0.0-exactly baseline. This is not a separate script — it is the same equivalence-gate
# machinery, invoked twice against the SAME code path instead of container-vs-reference.
# an earlier plan's own reproducibility measurement was likewise an ad-hoc double-invocation, not a
# distinct committed file; there is nothing else to add here beyond this note.
#
# PREFLIGHT is torch-based, not a bare `nvidia-smi -L` grep: nvidia-smi reports a healthy GPU
# on several DSAI nodes that torch correctly refuses (dsai-dead-gpu-nodes-exclude-gotcha; the
# 2026-08-09 dead-node h04 incident on this same phase's task4_ens5 gates dispatch was caught
# by exactly this kind of live check, not a static exclude list alone — an internal record). The
# exclude line above (the full known-bad-node union as of an earlier plan's gap closure: n02, n03
# slow, n06, n07, n08, n09, n14, l06 ECC, h04) is a first line of defense only, never the sole
# guard.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
D=$R/t4kfold3_build
SIF=$D/task4_kfold3.sif
hostname; date -u

module purge
module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

echo "### PREFLIGHT — torch-based GPU check (real allocation + free-memory floor, not just nvidia-smi -L) ###"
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
    echo "PREFLIGHT FAILED rc=${PREFLIGHT_RC} on $(hostname) — exiting without running gates" >&2
    exit $PREFLIGHT_RC
fi

[ -f "$SIF" ] || { echo "ERROR: built container not found: $SIF" >&2; exit 2; }
[ -f "$R/cluster/task4_kfold3_reference_predict.py" ] || { echo "ERROR: reference script not found: $R/cluster/task4_kfold3_reference_predict.py" >&2; exit 2; }
[ -f "$R/cluster/task4_ens5_equivalence.py" ] || { echo "ERROR: reused equivalence gate script not found: $R/cluster/task4_ens5_equivalence.py (this job intentionally REUSES it, unforked)" >&2; exit 2; }

echo
echo "################################################################################"
echo "# (i) inter-path (container vs independent reference) equivalence + timing gate"
echo "#     — REUSED (unforked) cluster/task4_ens5_equivalence.py, pointed at kfold3 paths"
echo "################################################################################"
python3 "$R/cluster/task4_ens5_equivalence.py" \
    --sif "$SIF" \
    --ref-script "$R/cluster/task4_kfold3_reference_predict.py" \
    --out "$R/cluster/task4_kfold3_equivalence_result.json"
RC1=$?
echo "equivalence gate rc=${RC1}"

RC2=""
if [ "$RC1" -eq 0 ]; then
    echo
    echo "################################################################################"
    echo "# (ii) OFFICIAL validator (--no-gpu: nvidia-container-cli is not available on"
    echo "#      DSAI compute nodes for the validator's own apptainer instance --nvccli runner)"
    echo "################################################################################"
    ( cd "$R/official_validator" && python3 container_validator/validate.py \
          --task task4 --sif "$SIF" --no-gpu ) > "$D/official_validator.log" 2>&1
    RC2=$?
    cat "$D/official_validator.log"
    echo "official validator rc=${RC2}"
else
    echo
    echo "SKIPPING official validator — equivalence gate did not pass (rc=${RC1})."
fi

echo
echo "================ T4 K-FOLD 3-MEMBER ENSEMBLE GATES SUMMARY ================"
FAILED=""
[ "$RC1" -ne 0 ] && FAILED="${FAILED} equivalence(rc=${RC1})"
if [ -n "$RC2" ] && [ "$RC2" -ne 0 ]; then FAILED="${FAILED} official_validator(rc=${RC2})"; fi
if [ -z "$FAILED" ] && [ "$RC1" -eq 0 ] && [ -n "$RC2" ] && [ "$RC2" -eq 0 ]; then
    echo "ALL GATES PASSED (equivalence + official validator). Reproducibility-baseline "
    echo "double-run is a SEPARATE step an earlier plan dispatches next (see header note) --"
    echo "this job's own PASS does not itself include it."
    OVERALL=0
elif [ "$RC1" -eq 0 ] && [ -z "$RC2" ]; then
    echo "INCOMPLETE: equivalence passed but the official validator step did not run (unexpected)."
    OVERALL=1
else
    echo "GATE(S) FAILED:${FAILED}"
    OVERALL=1
fi
date -u
exit $OVERALL
