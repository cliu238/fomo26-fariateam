#!/bin/bash
#SBATCH --job-name=t4-ens5-build
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/build-t4ens5-%j.out
# =============================================================================
# build_task4_ens5.slurm -- build the T4 5-seed logit-mean ensemble candidate
# (task4_ens5.sif), gating it inline with G-prov + G-load x5 before any other gate runs.
#
# An earlier plan (Phase 16 T4 improvement, D-08's mandatory fallback candidate). CPU partition on
# purpose: the build itself needs no GPU, and every inline gate here (checkpoint resolution,
# G-prov sha256 compare, G-load's g4_silent_load_audit.py) is forward-free -- it only inspects
# state_dict keys/shapes.
#
# WHAT THIS SHIPS
#   /app/model_seed{0..4}.ckpt = the 5 archived v3-stem T4 heads (D-11: run_ids 555613, 65239,
#                                 690109, 740683, 972105 -- 690109 is the currently-shipped
#                                 head), resolved PROGRAMMATICALLY via asparagus's own
#                                 detect_id -- never hand-transcribed as a checkpoint PATH here
#                                 (the run_ids themselves are a fixed, complete D-11 literal;
#                                 no ledger-file parsing loop is needed, unlike T1 arm-D's
#                                 in-flight seeds).
#   /app/predict.py             = containers/task4_ens5_predict.py (the 5-checkpoint
#                                 logit-mean ensemble wrapper)
#   /app/predict_base.py        = the UNMODIFIED shared preprocessing/inference module
#                                 (this plan makes zero edits to this file)
#
# BUILT FROM the same digest-pinned base that task1_ensD/task2_armB/task3_geo/task4_geo/
# task5_probe were built from and that the organizers successfully scored -- a base already
# proven on their hardware, and it skips a ~20 min rebuild.
#
# SAFETY
#   * writes ONLY under $R/t4ens5_build/. NEVER touches containers/*.sif (D-20).
#   * asserts all 7 shipped .sif AND canonical_sha256.txt byte-identical before AND after
#     (exit 98) -- the locked pretrained-stem provenance record is included, not just the .sif.
#   * asserts the pinned base sha256 == canonical fomo26_base_pinned.sif hash (exit 97).
#   * checkpoint resolution can FAIL LOUDLY: detect_id() raising/finding no run dir (exit 91),
#     no best.ckpt under the resolved run dir -- NO last.ckpt fallback (exit 90). Per this
#     project's own "a gate that cannot fail is not a gate" rule, neither degrades to a warning.
#   * HARD GATE -- G-prov: baked /app/model_seed{0..4}.ckpt sha256 vs the pre-stage hash taken
#     BEFORE the build, all 5, any mismatch aborts (exit 96).
#   * HARD GATE -- G-load x5: g4_silent_load_audit.py (--task t4, already registered --
#     TASK_SPEC["t4"] = ("seg", 1, 3, "full"), no code change needed there) run INLINE against
#     each of the 5 baked checkpoints, DIRECT (unpiped) exit-code capture per this project's own
#     "a gate that cannot fail is not a gate" lesson, CLEAN required on every one (exit 95).
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
D=$R/t4ens5_build
B=$D/ctx
BASE=$R/geo_build/fomo26_base_pinned.sif
BASE_SHA=6942dabf7854ce3ce5da0351b78b70410807c37132b0c74f91ed85fa9c010afa
RUN_IDS=(555613 65239 690109 740683 972105)   # D-11 -- fixed, complete, v3-stem
mkdir -p "$D" "$B"
hostname; date -u
module purge
module load python/3.11.9
source $R/fomo_env/bin/activate
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

echo "### (i) invariant guard — shipped .sif + canonical_sha256.txt sha256 BEFORE ###"
sha256sum $R/containers/*.sif $R/containers/canonical_sha256.txt | tee "$D/sif_before.txt"
df -h /scratch | tail -1

echo
echo "### (ii) base image provenance ###"
[ -f "$BASE" ] || { echo "FATAL: pinned base missing: $BASE" >&2; exit 97; }
GOT_BASE=$(sha256sum "$BASE" | awk '{print $1}')
echo "base sha256 = $GOT_BASE"
[ "$GOT_BASE" = "$BASE_SHA" ] || { echo "FATAL: base sha256 != $BASE_SHA" >&2; exit 97; }
echo "BASE OK — this is the image task1_ensD/task2_armB/task3_geo/task4_geo/task5_probe were built from."

echo
echo "### (iii) resolve the 5 D-11 seed checkpoints via detect_id (never hand-transcribed) ###"
declare -A PRESTAGE_SHA
for S in 0 1 2 3 4; do
    RID="${RUN_IDS[$S]}"
    RUNDIR=$(python3 -c "from asparagus.functional.versioning import detect_id; print(detect_id(int('$RID')))")
    RC=$?
    if [ "$RC" -ne 0 ] || [ -z "$RUNDIR" ]; then
        echo "FATAL: detect_id($RID) failed for seed=$S (rc=$RC)" >&2
        exit 91
    fi
    CKPT="$RUNDIR/checkpoints/best.ckpt"
    if [ ! -f "$CKPT" ]; then
        echo "FATAL: seed=$S run_id=$RID has no checkpoints/best.ckpt under $RUNDIR (no last.ckpt fallback — D-11's 5 heads all ship best.ckpt)" >&2
        exit 90
    fi
    SHA=$(sha256sum "$CKPT" | awk '{print $1}')
    SIZE=$(stat -c%s "$CKPT")
    echo "  seed=$S run_id=$RID ckpt=$CKPT size=${SIZE} sha256=${SHA}"
    cp "$CKPT" "$B/model_seed${S}.ckpt" || { echo "FATAL: could not stage seed=$S ckpt" >&2; exit 89; }
    PRESTAGE_SHA[$S]="$SHA"
done

echo
echo "### (iv) stage predict_base.py (UNMODIFIED) + task4_ens5_predict.py ###"
for f in predict_base.py task4_ens5_predict.py; do
    cp "$R/containers/$f" "$B/$f" || { echo "FATAL: missing $f in containers/" >&2; exit 97; }
    echo "  staged $f  ($(sha256sum "$B/$f" | awk '{print $1}' | cut -c1-16)…)"
done

echo
echo "### (v) write the per-task .def ###"
cat > "$B/task4_ens5.def" <<EOF
Bootstrap: localimage
From: $BASE

%files
    model_seed0.ckpt        /app/model_seed0.ckpt
    model_seed1.ckpt        /app/model_seed1.ckpt
    model_seed2.ckpt        /app/model_seed2.ckpt
    model_seed3.ckpt        /app/model_seed3.ckpt
    model_seed4.ckpt        /app/model_seed4.ckpt
    predict_base.py         /app/predict_base.py
    task4_ens5_predict.py   /app/predict.py

%runscript
    exec python /app/predict.py "\$@"

%labels
    Task 4-5seed-logit-mean-ensemble
    Plan 16-02
EOF

echo
echo "### (vi) build ###"
( cd "$B" && apptainer build --fakeroot --arch amd64 "$D/task4_ens5.sif" "$B/task4_ens5.def" ) \
    2>&1 | tail -40
[ -f "$D/task4_ens5.sif" ] || { echo "FATAL: build produced no image" >&2; exit 97; }
echo "built: $(sha256sum "$D/task4_ens5.sif")"

echo
echo "### (vii) HARD GATE — G-prov recheck: baked checkpoint sha256 vs pre-stage hashes ###"
PROV_FAIL=0
for S in 0 1 2 3 4; do
    BAKED_SHA=$(apptainer exec "$D/task4_ens5.sif" sha256sum /app/model_seed${S}.ckpt | awk '{print $1}')
    EXPECT="${PRESTAGE_SHA[$S]}"
    echo "  seed=$S baked=${BAKED_SHA} prestage=${EXPECT}"
    if [ "$BAKED_SHA" != "$EXPECT" ]; then
        echo "FATAL: seed=$S baked checkpoint sha256 MISMATCH" >&2
        PROV_FAIL=1
    fi
done
[ "$PROV_FAIL" -eq 0 ] || { echo "FATAL: G-prov recheck FAILED — BUILD REJECTED." >&2; exit 96; }
echo "G-prov OK — all 5 baked checkpoints match their pre-stage hashes."

echo
echo "### (viii) HARD GATE — G-load x5 (g4_silent_load_audit.py, --task t4) ###"
[ -f "$R/cluster/g4_silent_load_audit.py" ] || { echo "FATAL: missing $R/cluster/g4_silent_load_audit.py" >&2; exit 97; }
GLOAD_FAIL=0
for S in 0 1 2 3 4; do
    apptainer exec --bind "$R/cluster:/audit" "$D/task4_ens5.sif" \
        python3 /audit/g4_silent_load_audit.py --task t4 --ckpt /app/model_seed${S}.ckpt \
        > "$D/g4_result_seed${S}.log" 2>&1
    RC_G4=$?
    tail -3 "$D/g4_result_seed${S}.log"
    echo "  seed=$S G4 rc=${RC_G4}"
    if [ "$RC_G4" -ne 0 ]; then
        echo "FATAL: G-load FAILED for seed=$S — see $D/g4_result_seed${S}.log" >&2
        GLOAD_FAIL=1
        continue
    fi
    grep -q "CLEAN" "$D/g4_result_seed${S}.log" || { echo "FATAL: seed=$S G4 log does not contain CLEAN verdict" >&2; GLOAD_FAIL=1; }
done
[ "$GLOAD_FAIL" -eq 0 ] || { echo "FATAL: G-load gate FAILED on >=1 seed — task4_ens5.sif has a silent checkpoint-load defect. BUILD REJECTED." >&2; exit 95; }
echo "G-load PASSED — all 5 seeds CLEAN (full tensor set loaded, 0 params left random)."

echo
echo "### (ix) --arch amd64 confirmation (informational — the build's own --arch flag is the real enforcement) ###"
apptainer inspect --json "$D/task4_ens5.sif" 2>/dev/null | head -5 || true

echo
echo "### (x) invariant guard — shipped .sif + canonical_sha256.txt sha256 AFTER ###"
sha256sum $R/containers/*.sif $R/containers/canonical_sha256.txt > "$D/sif_after.txt"
if diff -q "$D/sif_before.txt" "$D/sif_after.txt" >/dev/null; then
    echo "INVARIANT OK: all 7 shipped .sif + canonical_sha256.txt byte-identical."
else
    echo "FATAL: a shipped .sif or canonical_sha256.txt CHANGED." >&2; diff "$D/sif_before.txt" "$D/sif_after.txt" >&2; exit 98
fi

echo
echo "### (xi) FINAL task4_ens5.sif sha256 ###"
echo "TASK4_ENS5_SIF_SHA256=$(sha256sum "$D/task4_ens5.sif" | awk '{print $1}')"

date -u
echo "### BUILD + G-prov + G-load x5 + invariants PASSED. ###"
echo "### NOT submittable yet: the equivalence gate + official validator + timing are separate (task4_ens5_gates.slurm). ###"
