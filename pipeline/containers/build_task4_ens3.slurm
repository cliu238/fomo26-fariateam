#!/bin/bash
#SBATCH --job-name=t4-ens3-build
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/build-t4ens3-%j.out
# =============================================================================
# build_task4_ens3.slurm -- build the T4 3-seed logit-mean ensemble candidate
# (task4_ens3.sif), gating it inline with G-prov + G-load x3 before any other gate runs.
#
# GAP CLOSURE (Phase 16, an earlier task): task4_ens5.sif (the 5-seed variant,
# an earlier plan) FAILED its G-timing gate at 136.91s worst-case vs the 120s/case budget --
# numerical gates were perfect (Dice 1.0/1.0, agreement 1.0, per-voxel logit delta
# 4.58e-05 vs LOGIT_TOL 0.05), the sole failure was wall time. Measured cost is linear at
# ~27.4s/seed with ~zero fixed overhead (136.9s / 5 seeds), so 3 seeds ~= 82.4s (69% of
# budget) is the projected safe size -- D-21's own "3 seeds ... the safe archetype".
#
# WHAT THIS SHIPS
#   /app/model_seed{0..2}.ckpt = 3 OF THE 5 archived v3-stem T4 heads (D-11 lists all 5:
#                                 run_ids 555613, 65239, 690109, 740683, 972105) -- run_ids
#                                 555613, 690109, 972105, CORRECTED mid-execution (16-06b)
# once an earlier plan's offline screen (job 2034799, COMPLETED,
#                                 560/560 cells disk-verified) measured all 5 seeds' REAL
#                                 held-out (n=8) DSC/NSD with the official scorer and
#                                 OVERTURNED an earlier val-curve-only pick of 740683:
#                                   555613  DSC 0.4720 (rank 3)  NSD@1mm 0.7634 (rank 2)
#                                   65239   DSC 0.4749 (rank 2)  NSD@1mm 0.7569 (rank 3)
#                                   690109  DSC 0.4755 (rank 1)  NSD@1mm 0.7487 (rank 5) *shipped*
#                                   740683  DSC 0.4693 (rank 5)  NSD@1mm 0.7557 (rank 4)  EXCLUDED
#                                   972105  DSC 0.4713 (rank 4)  NSD@1mm 0.7637 (rank 1)
#                                 690109 (DSC champion, shipped incumbent) + 972105 (NSD
#                                 champion) are complementary (T4 rank = mean(DSC,NSD)
#                                 rank); 555613 is third, consistently near the top on both
#                                 the val-curve AND held-out signals. 740683 is the worst
#                                 seed on held-out DSC -- excluded on REAL held-out
#                                 evidence, not the weaker val-curve proxy that originally
#                                 selected it. HONESTY CAVEAT: all 5 seeds' pairwise
#                                 differences are << 1 SE_proxy=0.0385 (DSC range 0.0062 ~
#                                 0.16 SE, NSD@1mm range 0.0150 ~ 0.39 SE) -- individual
#                                 seeds are statistically indistinguishable at this n=8, so
#                                 this membership is weak-evidence-driven, not "the 3 best
#                                 seeds". The strong finding is that ensemble5 (all 5) beats
#                                 every individual seed's own best number on every
#                                 metric/tolerance/aggregation convention -- ensembling
#                                 averages out noise, it does not crown a champion; 3-of-5
#                                 is a timing-budget compromise (D-21), not a superiority
#                                 claim. Connected-component filtering was screened and is
#                                 VETOED by the same data (ensemble5_ccfilter NSD@1mm
#                                 mean-then-average 0.5662 vs ensemble5's 0.7715) -- not
#                                 used here. Resolved PROGRAMMATICALLY via asparagus's own
#                                 detect_id -- never hand-transcribed as a checkpoint PATH.
#   /app/predict.py             = containers/task4_ens3_predict.py (the 3-checkpoint
#                                 logit-mean ensemble wrapper)
#   /app/predict_base.py        = the UNMODIFIED shared preprocessing/inference module
#                                 (this plan makes zero edits to this file)
#
# BUILT FROM the same digest-pinned base that task1_ensD/task2_armB/task3_geo/task4_geo/
# task4_ens5/task5_probe were built from and that the organizers successfully scored (for
# the non-ens5 members) -- a base already proven on their hardware, and it skips a ~20 min
# rebuild.
#
# SAFETY
#   * writes ONLY under $R/t4ens3_build/. NEVER touches containers/*.sif (D-20).
#   * asserts all 7 shipped .sif AND canonical_sha256.txt byte-identical before AND after
#     (exit 98) -- the locked pretrained-stem provenance record is included, not just the .sif.
#   * asserts the pinned base sha256 == canonical fomo26_base_pinned.sif hash (exit 97).
#   * checkpoint resolution can FAIL LOUDLY: detect_id() raising/finding no run dir (exit 91),
#     no best.ckpt under the resolved run dir -- NO last.ckpt fallback (exit 90). Per this
#     project's own "a gate that cannot fail is not a gate" rule, neither degrades to a warning.
#   * HARD GATE -- G-prov: baked /app/model_seed{0..2}.ckpt sha256 vs the pre-stage hash taken
#     BEFORE the build, all 3, any mismatch aborts (exit 96).
#   * HARD GATE -- G-load x3: g4_silent_load_audit.py (--task t4, already registered --
#     TASK_SPEC["t4"] = ("seg", 1, 3, "full"), no code change needed there) run INLINE against
#     each of the 3 baked checkpoints, DIRECT (unpiped) exit-code capture per this project's own
#     "a gate that cannot fail is not a gate" lesson, CLEAN required on every one (exit 95).
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
D=$R/t4ens3_build
B=$D/ctx
BASE=$R/geo_build/fomo26_base_pinned.sif
BASE_SHA=6942dabf7854ce3ce5da0351b78b70410807c37132b0c74f91ed85fa9c010afa
RUN_IDS=(555613 690109 972105)   # DSC/NSD-complementary subset of D-11's 5 v3-stem seeds
                                  # (16-04 held-out screen, job 2034799 -- see header)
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
echo "BASE OK — this is the image task1_ensD/task2_armB/task3_geo/task4_geo/task4_ens5/task5_probe were built from."

echo
echo "### (iii) resolve the 3 top-ranked D-11 seed checkpoints via detect_id (never hand-transcribed) ###"
declare -A PRESTAGE_SHA
for S in 0 1 2; do
    RID="${RUN_IDS[$S]}"
    RUNDIR=$(python3 -c "from asparagus.functional.versioning import detect_id; print(detect_id(int('$RID')))")
    RC=$?
    if [ "$RC" -ne 0 ] || [ -z "$RUNDIR" ]; then
        echo "FATAL: detect_id($RID) failed for seed=$S (rc=$RC)" >&2
        exit 91
    fi
    CKPT="$RUNDIR/checkpoints/best.ckpt"
    if [ ! -f "$CKPT" ]; then
        echo "FATAL: seed=$S run_id=$RID has no checkpoints/best.ckpt under $RUNDIR (no last.ckpt fallback — D-11's archived heads all ship best.ckpt)" >&2
        exit 90
    fi
    SHA=$(sha256sum "$CKPT" | awk '{print $1}')
    SIZE=$(stat -c%s "$CKPT")
    echo "  seed=$S run_id=$RID ckpt=$CKPT size=${SIZE} sha256=${SHA}"
    cp "$CKPT" "$B/model_seed${S}.ckpt" || { echo "FATAL: could not stage seed=$S ckpt" >&2; exit 89; }
    PRESTAGE_SHA[$S]="$SHA"
done

echo
echo "### (iv) stage predict_base.py (UNMODIFIED) + task4_ens3_predict.py ###"
for f in predict_base.py task4_ens3_predict.py; do
    cp "$R/containers/$f" "$B/$f" || { echo "FATAL: missing $f in containers/" >&2; exit 97; }
    echo "  staged $f  ($(sha256sum "$B/$f" | awk '{print $1}' | cut -c1-16)…)"
done

echo
echo "### (v) write the per-task .def ###"
cat > "$B/task4_ens3.def" <<EOF
Bootstrap: localimage
From: $BASE

%files
    model_seed0.ckpt        /app/model_seed0.ckpt
    model_seed1.ckpt        /app/model_seed1.ckpt
    model_seed2.ckpt        /app/model_seed2.ckpt
    predict_base.py         /app/predict_base.py
    task4_ens3_predict.py   /app/predict.py

%runscript
    exec python /app/predict.py "\$@"

%labels
    Task 4-3seed-logit-mean-ensemble
    Phase 16 gap closure 16-06b
EOF

echo
echo "### (vi) build ###"
( cd "$B" && apptainer build --fakeroot --arch amd64 "$D/task4_ens3.sif" "$B/task4_ens3.def" ) \
    2>&1 | tail -40
[ -f "$D/task4_ens3.sif" ] || { echo "FATAL: build produced no image" >&2; exit 97; }
echo "built: $(sha256sum "$D/task4_ens3.sif")"

echo
echo "### (vii) HARD GATE — G-prov recheck: baked checkpoint sha256 vs pre-stage hashes ###"
PROV_FAIL=0
for S in 0 1 2; do
    BAKED_SHA=$(apptainer exec "$D/task4_ens3.sif" sha256sum /app/model_seed${S}.ckpt | awk '{print $1}')
    EXPECT="${PRESTAGE_SHA[$S]}"
    echo "  seed=$S baked=${BAKED_SHA} prestage=${EXPECT}"
    if [ "$BAKED_SHA" != "$EXPECT" ]; then
        echo "FATAL: seed=$S baked checkpoint sha256 MISMATCH" >&2
        PROV_FAIL=1
    fi
done
[ "$PROV_FAIL" -eq 0 ] || { echo "FATAL: G-prov recheck FAILED — BUILD REJECTED." >&2; exit 96; }
echo "G-prov OK — all 3 baked checkpoints match their pre-stage hashes."

echo
echo "### (viii) HARD GATE — G-load x3 (g4_silent_load_audit.py, --task t4) ###"
[ -f "$R/cluster/g4_silent_load_audit.py" ] || { echo "FATAL: missing $R/cluster/g4_silent_load_audit.py" >&2; exit 97; }
GLOAD_FAIL=0
for S in 0 1 2; do
    apptainer exec --bind "$R/cluster:/audit" "$D/task4_ens3.sif" \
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
[ "$GLOAD_FAIL" -eq 0 ] || { echo "FATAL: G-load gate FAILED on >=1 seed — task4_ens3.sif has a silent checkpoint-load defect. BUILD REJECTED." >&2; exit 95; }
echo "G-load PASSED — all 3 seeds CLEAN (full tensor set loaded, 0 params left random)."

echo
echo "### (ix) --arch amd64 confirmation (informational — the build's own --arch flag is the real enforcement) ###"
apptainer inspect --json "$D/task4_ens3.sif" 2>/dev/null | head -5 || true

echo
echo "### (x) invariant guard — shipped .sif + canonical_sha256.txt sha256 AFTER ###"
sha256sum $R/containers/*.sif $R/containers/canonical_sha256.txt > "$D/sif_after.txt"
if diff -q "$D/sif_before.txt" "$D/sif_after.txt" >/dev/null; then
    echo "INVARIANT OK: all 7 shipped .sif + canonical_sha256.txt byte-identical."
else
    echo "FATAL: a shipped .sif or canonical_sha256.txt CHANGED." >&2; diff "$D/sif_before.txt" "$D/sif_after.txt" >&2; exit 98
fi

echo
echo "### (xi) FINAL task4_ens3.sif sha256 ###"
echo "TASK4_ENS3_SIF_SHA256=$(sha256sum "$D/task4_ens3.sif" | awk '{print $1}')"

date -u
echo "### BUILD + G-prov + G-load x3 + invariants PASSED. ###"
echo "### NOT submittable yet: the equivalence gate + official validator + timing are separate (task4_ens3_gates.slurm). ###"
