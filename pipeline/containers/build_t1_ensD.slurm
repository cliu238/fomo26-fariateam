#!/bin/bash
#SBATCH --job-name=t1-ensD-build
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/build-t1ensD-%j.out
# =============================================================================
# build_t1_ensD.slurm -- build a T1 arm-D k-seed late-fusion ensemble container,
# gating it inline with G-prov + G-load (one per member) before any other gate runs.
#
# An earlier task (original v3 build). CPU partition on purpose: the build itself needs
# no GPU, and every inline gate here (checkpoint resolution, G-prov sha256 compare, G-load's
# extended g4_silent_load_audit.py) is forward-free -- it only inspects state_dict keys/shapes.
#
# PARAMETERIZED 2026-08-16 so an OPEN-TRACK container can be built from a
# DIFFERENT pretrained stem WITHOUT touching the shipped Methods artifact. Every default below is
# byte-identical to the pre-19-08 hardcoded literal it replaces, so a bare invocation composes the
# exact same v3 build it always did -- and then REFUSES it, because that output path IS a shipped,
# already-uploaded Methods TEST artifact (see SAFETY).
#
#   LEDGER        seed->run_id ledger to resolve members from
#                 (default $R/cluster/t1_armD_runids.txt -- the v3 ledger)
#   MEMBER_SEEDS  space-separated seed list to bake (default "0 1 2 3 4 5")
#   OUT_DIR       build/output directory      (default $R/t1ensD_build)
#   SIF_NAME      output image filename        (default task1_ensD.sif)
#   PREDICT_PY    wrapper staged as /app/predict.py, resolved under $R/containers/
#                 (default task1_ensD_predict.py)
#   OPEN_ARM      when NON-EMPTY, this is an Open-track build: og_verify_stem +
#                 og_refuse_v3_digest run, and EVERY parsed ledger line must carry
#                 arm=<OPEN_ARM> (exit 88). Default empty = the historical v3 behaviour.
#   DRY_PROLOGUE  when set to 1, print the resolved configuration and the GENERATED %files block
#                 and exit 0 immediately. Creates nothing, hashes nothing, builds nothing, and
#                 runs BEFORE every guard -- it is an inspection mode, never a bypass.
#
# WHAT THIS SHIPS
#   /app/model_seed<S>.ckpt     = for each S in MEMBER_SEEDS, the arm-D (late_fusion=True,
#                                 2.0mm-iso conform, CLS102_FOMO26_Infarct2mm) finetune's
#                                 best.ckpt, resolved PROGRAMMATICALLY from $LEDGER via
#                                 asparagus's own detect_id -- never hand-transcribed here.
#   /app/predict.py             = containers/$PREDICT_PY (the logit-mean ensemble wrapper)
#   /app/predict_base.py        = the UNMODIFIED shared preprocessing/inference module
#
# BUILT FROM the digest-pinned base that task3_geo/task4_geo/task5_probe/task2_armB were built
# from and that the organizers successfully scored -- a base already proven on their hardware,
# and it skips a ~20 min rebuild.
#
# SAFETY
#   * writes ONLY under $OUT_DIR. NEVER touches containers/*.sif.
#   * sources cluster/open_track/open_build_guard.sh and calls, on EVERY invocation:
#       og_load_pins, og_refuse_collision "$OUT_DIR" "$SIF_NAME"  (exit 78),
#       og_assert_methods_intact before / after                   (exit 79).
#     $R/t1ensD_build/task1_ensD.sif -- this script's own historical default output path -- IS
#     one of the six pinned, already-uploaded Methods TEST artifacts. Those queues are TOTAL/1
#     with every attempt consumed, so an overwrite is UNRECOVERABLE. A bare re-run of this file
#     therefore REFUSES at exit 78 by design; that is not a regression, it is the whole point.
#   * when OPEN_ARM is non-empty, additionally: og_verify_stem (exit 77), og_refuse_v3_digest on
#     every staged member (exit 76), and the arm= ledger consistency check (exit 88). Pointing
#     this build at the v3 ledger with OPEN_ARM set fails LOUDLY instead of silently baking a
#     cross-stem ensemble -- the v3 ledger's lines carry no arm= field at all.
#   * asserts all shipped .sif AND canonical_sha256.txt byte-identical before AND after
#     (exit 98) -- the locked pretrained-stem provenance record is included, not just the .sif.
#   * asserts the pinned base sha256 == canonical fomo26_base_pinned.sif hash (exit 97).
#   * seed->run_id ledger resolution can FAIL LOUDLY: duplicate seed (exit 93), a seed in
#     MEMBER_SEEDS missing from the ledger (exit 92), detect_id() raising/finding no run dir
#     (exit 91), no best.ckpt under the resolved run dir -- NO last.ckpt fallback (exit 90),
#     a ledger line whose arm= does not match OPEN_ARM (exit 88). Per this project's own "a gate
#     that cannot fail is not a gate" rule, none of these degrade to a warning. The
#     no-last.ckpt-fallback rule is NEVER relaxed at any member count: the selector stays
#     matched, because an unmatched best-vs-last selector once produced a +0.0553 confound
#     LARGER than the effect under test.
#   * HARD GATE -- G-prov: baked /app/model_seed<S>.ckpt sha256 vs the pre-stage hash taken
#     BEFORE the build, for every member, any mismatch aborts (exit 96).
#   * HARD GATE -- G-load: the extended g4_silent_load_audit.py (--task t1_armd) run INLINE
#     against each baked checkpoint, DIRECT (unpiped) exit-code capture per this project's own
#     "a gate that cannot fail is not a gate" lesson, CLEAN required on every one (exit 95).
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26

# ── PARAMETERIZATION ──────────────────────────────────────
# Every default is the exact literal it replaced. An unset-env run composes the identical v3
# build it always did; og_refuse_collision then refuses it because that path is shipped.
LEDGER="${LEDGER:-$R/cluster/t1_armD_runids.txt}"
MEMBER_SEEDS="${MEMBER_SEEDS:-0 1 2 3 4 5}"
OUT_DIR="${OUT_DIR:-$R/t1ensD_build}"
SIF_NAME="${SIF_NAME:-task1_ensD.sif}"
PREDICT_PY="${PREDICT_PY:-task1_ensD_predict.py}"
OPEN_ARM="${OPEN_ARM:-}"
DRY_PROLOGUE="${DRY_PROLOGUE:-0}"

D=$OUT_DIR
B=$D/ctx
SIF=$D/$SIF_NAME
DEF=$B/${SIF_NAME%.sif}.def
BASE=$R/geo_build/fomo26_base_pinned.sif
BASE_SHA=6942dabf7854ce3ce5da0351b78b70410807c37132b0c74f91ed85fa9c010afa
GUARD=$R/cluster/open_track/open_build_guard.sh

# The %files block is GENERATED from MEMBER_SEEDS. It used to be six hardcoded
# model_seed{0..5}.ckpt literals, which made any member count other than exactly six a DEAD END:
# `apptainer build` fails outright when %files names a source that was never staged.
N_MEMBERS=0
FILES_BLOCK=""
for S in $MEMBER_SEEDS; do
    FILES_BLOCK="${FILES_BLOCK}    model_seed${S}.ckpt        /app/model_seed${S}.ckpt"$'\n'
    N_MEMBERS=$((N_MEMBERS + 1))
done
FILES_BLOCK="${FILES_BLOCK}    predict_base.py         /app/predict_base.py"$'\n'
FILES_BLOCK="${FILES_BLOCK}    ${PREDICT_PY}   /app/predict.py"

echo "### (0) resolved configuration ###"
echo "  LEDGER       = $LEDGER"
echo "  MEMBER_SEEDS = $MEMBER_SEEDS   (n=$N_MEMBERS)"
echo "  OUT_DIR      = $OUT_DIR"
echo "  SIF_NAME     = $SIF_NAME"
echo "  SIF          = $SIF"
echo "  PREDICT_PY   = $PREDICT_PY"
echo "  OPEN_ARM     = ${OPEN_ARM:-<empty: v3/Methods shape>}"
echo "  generated %files block:"
printf '%s\n' "$FILES_BLOCK"

if [ "$DRY_PROLOGUE" = "1" ]; then
    echo "DRY_PROLOGUE=1 — configuration printed; nothing created, hashed or built. Exiting 0."
    exit 0
fi

mkdir -p "$D" "$B"
hostname; date -u
module purge
module load python/3.11.9
source $R/fomo_env/bin/activate
# asparagus resolves ASPARAGUS_MODELS through python-dotenv, which reads .env from the CWD. A job
# submitted from anywhere other than $R therefore has no ASPARAGUS_MODELS and detect_id() dies at
# exit 91 (observed: job 2064548). Load it EXPLICITLY and cd into $R, exactly as
# cluster/slurm/t1_armD_2mm.slurm:20-23 does, so this script no longer depends on the invisible
# state of the submitting shell's working directory.
cd $R
set -a; source $R/.env; set +a
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

echo
echo "### (0b) Open build guard — load pins, refuse a collision with a shipped artifact ###"
# Sourcing a MISSING file under `set -uo pipefail` (no -e) only warns, and the og_* calls would
# then fail with rc 127 instead of a loud refusal. Assert first.
[ -f "$GUARD" ] || { echo "FATAL: build guard missing: $GUARD" >&2; exit 97; }
# shellcheck source=/dev/null
source "$GUARD"
og_load_pins
og_refuse_collision "$OUT_DIR" "$SIF_NAME"
if [ -n "$OPEN_ARM" ]; then
    og_verify_stem
fi
og_assert_methods_intact before

echo
echo "### (i) invariant guard — shipped .sif + canonical_sha256.txt sha256 BEFORE ###"
sha256sum $R/containers/*.sif $R/containers/canonical_sha256.txt | tee "$D/sif_before.txt"
df -h /scratch | tail -1

echo
echo "### (ii) base image provenance ###"
[ -f "$BASE" ] || { echo "FATAL: pinned base missing: $BASE" >&2; exit 97; }
GOT_BASE=$(sha256sum "$BASE" | awk '{print $1}')
echo "base sha256 = $GOT_BASE"
[ "$GOT_BASE" = "$BASE_SHA" ] || { echo "FATAL: base sha256 != $BASE_SHA" >&2; exit 97; }
echo "BASE OK — this is the image task3_geo/task4_geo/task5_probe/task2_armB were built from."

echo
echo "### (iii) resolve the arm-D member checkpoints (MEMBER_SEEDS='$MEMBER_SEEDS') from the ledger ###"
[ -f "$LEDGER" ] || { echo "FATAL: ledger missing: $LEDGER" >&2; exit 94; }
# Ledger lines: "armD seed=<S> run_id=<R> job=<J> [arm=<A>]", appended in COMPLETION order
# (never seed order — see cluster/t1_arms/README.md) — filter to MEMBER_SEEDS ONLY. Seeds outside
# that list (e.g. the v3 ledger's seeds 6-11) append MORE lines to the SAME file and must NEVER
# leak into this build. Index by the PARSED seed, never by line position.
declare -A WANT_SEED
for S in $MEMBER_SEEDS; do WANT_SEED[$S]=1; done
declare -A SEED_RUNID
declare -A SEED_JOB
while IFS= read -r line; do
    if [[ "$line" =~ armD[[:space:]]+seed=([0-9]+)[[:space:]]+run_id=([0-9]+) ]]; then
        S="${BASH_REMATCH[1]}"; RID="${BASH_REMATCH[2]}"
        JOB=""
        if [[ "$line" =~ job=([0-9]+) ]]; then JOB="${BASH_REMATCH[1]}"; fi
        ARM_FIELD=""
        if [[ "$line" =~ arm=([^[:space:]]+) ]]; then ARM_FIELD="${BASH_REMATCH[1]}"; fi
        # Open-track arm consistency: EVERY parsed armD line in this ledger must carry
        # arm=<OPEN_ARM>. The v3 ledger's lines carry no arm= field at all, so pointing an Open
        # build at it fails here rather than silently baking a cross-stem ensemble.
        if [ -n "$OPEN_ARM" ] && [ "$ARM_FIELD" != "$OPEN_ARM" ]; then
            echo "FATAL: OPEN_ARM=$OPEN_ARM but ledger line carries arm='${ARM_FIELD:-<absent>}': $line" >&2
            echo "       Refusing to build a mixed-stem ensemble. Check LEDGER=$LEDGER." >&2
            exit 88
        fi
        if [ -n "${WANT_SEED[$S]:-}" ]; then
            if [ -n "${SEED_RUNID[$S]:-}" ]; then
                echo "FATAL: seed $S appears more than once in $LEDGER (run_ids ${SEED_RUNID[$S]} and $RID)" >&2
                exit 93
            fi
            SEED_RUNID[$S]="$RID"
            SEED_JOB[$S]="$JOB"
        fi
    fi
done < "$LEDGER"
for S in $MEMBER_SEEDS; do
    if [ -z "${SEED_RUNID[$S]:-}" ]; then
        echo "FATAL: seed $S missing from $LEDGER (only resolved so far: ${!SEED_RUNID[@]:-none})" >&2
        exit 92
    fi
done
echo "resolved seed->run_id: $(for S in $MEMBER_SEEDS; do echo -n "[$S]=${SEED_RUNID[$S]} "; done)"

declare -A PRESTAGE_SHA
for S in $MEMBER_SEEDS; do
    RID="${SEED_RUNID[$S]}"
    RUNDIR=$(python3 -c "from asparagus.functional.versioning import detect_id; print(detect_id(int('$RID')))")
    RC=$?
    if [ "$RC" -ne 0 ] || [ -z "$RUNDIR" ]; then
        echo "FATAL: detect_id($RID) failed for seed=$S (rc=$RC)" >&2
        exit 91
    fi
    CKPT="$RUNDIR/checkpoints/best.ckpt"
    if [ ! -f "$CKPT" ]; then
        echo "FATAL: seed=$S run_id=$RID has no checkpoints/best.ckpt under $RUNDIR (no last.ckpt fallback — every member ships best.ckpt, selector-matched)" >&2
        exit 90
    fi
    SHA=$(sha256sum "$CKPT" | awk '{print $1}')
    SIZE=$(stat -c%s "$CKPT")
    echo "  seed=$S run_id=$RID ckpt=$CKPT size=${SIZE} sha256=${SHA}"
    cp "$CKPT" "$B/model_seed${S}.ckpt" || { echo "FATAL: could not stage seed=$S ckpt" >&2; exit 89; }
    PRESTAGE_SHA[$S]="$SHA"
done

if [ -n "$OPEN_ARM" ]; then
    echo
    echo "### (iii-b) Open build guard — no staged member may BE the v3 stem ###"
    for S in $MEMBER_SEEDS; do
        og_refuse_v3_digest "$B/model_seed${S}.ckpt"
    done
fi

echo
echo "### (iv) stage predict_base.py (UNMODIFIED) + $PREDICT_PY ###"
for f in predict_base.py "$PREDICT_PY"; do
    cp "$R/containers/$f" "$B/$f" || { echo "FATAL: missing $f in containers/" >&2; exit 97; }
    echo "  staged $f  ($(sha256sum "$B/$f" | awk '{print $1}' | cut -c1-16)…)"
done

echo
echo "### (v) write the per-task .def ###"
cat > "$DEF" <<EOF
Bootstrap: localimage
From: $BASE

%files
${FILES_BLOCK}

%runscript
    exec python /app/predict.py "\$@"

%labels
    Task 1-armD-2mm-${N_MEMBERS}seed-ensemble
    QuickTask 260808-kjo
    OpenArm ${OPEN_ARM:-none}
    MemberSeeds ${MEMBER_SEEDS}
EOF
echo "--- $DEF ---"
cat "$DEF"

echo
echo "### (vi) build ###"
( cd "$B" && apptainer build --fakeroot --arch amd64 "$SIF" "$DEF" ) 2>&1 | tail -40
[ -f "$SIF" ] || { echo "FATAL: build produced no image" >&2; exit 97; }
echo "built: $(sha256sum "$SIF")"

echo
echo "### (vii) HARD GATE — G-prov recheck: baked checkpoint sha256 vs pre-stage hashes ###"
PROV_FAIL=0
for S in $MEMBER_SEEDS; do
    BAKED_SHA=$(apptainer exec "$SIF" sha256sum /app/model_seed${S}.ckpt | awk '{print $1}')
    EXPECT="${PRESTAGE_SHA[$S]}"
    echo "  seed=$S baked=${BAKED_SHA} prestage=${EXPECT}"
    # An UNREADABLE digest must never pass by comparing "not equal" to nothing: apptainer is not
    # on the login node's PATH, and an empty string silently satisfies any inequality test.
    if ! printf '%s' "$BAKED_SHA" | grep -Eq '^[0-9a-f]{64}$'; then
        echo "FATAL: seed=$S baked checkpoint digest is not a well-formed sha256: '${BAKED_SHA}'" >&2
        PROV_FAIL=1
        continue
    fi
    if [ "$BAKED_SHA" != "$EXPECT" ]; then
        echo "FATAL: seed=$S baked checkpoint sha256 MISMATCH" >&2
        PROV_FAIL=1
    fi
done
[ "$PROV_FAIL" -eq 0 ] || { echo "FATAL: G-prov recheck FAILED — BUILD REJECTED." >&2; exit 96; }
echo "G-prov OK — all $N_MEMBERS baked checkpoints match their pre-stage hashes."

echo
echo "### (viii) HARD GATE — G-load x${N_MEMBERS} (extended g4_silent_load_audit.py, --task t1_armd) ###"
[ -f "$R/cluster/g4_silent_load_audit.py" ] || { echo "FATAL: missing $R/cluster/g4_silent_load_audit.py" >&2; exit 97; }
GLOAD_FAIL=0
for S in $MEMBER_SEEDS; do
    apptainer exec --bind "$R/cluster:/audit" "$SIF" \
        python3 /audit/g4_silent_load_audit.py --task t1_armd --ckpt /app/model_seed${S}.ckpt \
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
[ "$GLOAD_FAIL" -eq 0 ] || { echo "FATAL: G-load gate FAILED on >=1 seed — $SIF_NAME has a silent checkpoint-load defect. BUILD REJECTED." >&2; exit 95; }
echo "G-load PASSED — all $N_MEMBERS seeds CLEAN (expect 450/450 tensors, 0 params left random)."

echo
echo "### (ix) --arch amd64 confirmation (informational — the build's own --arch flag is the real enforcement) ###"
apptainer inspect --json "$SIF" 2>/dev/null | head -5 || true

echo
echo "### (x) invariant guard — shipped .sif + canonical_sha256.txt sha256 AFTER ###"
sha256sum $R/containers/*.sif $R/containers/canonical_sha256.txt > "$D/sif_after.txt"
if diff -q "$D/sif_before.txt" "$D/sif_after.txt" >/dev/null; then
    echo "INVARIANT OK: all shipped .sif + canonical_sha256.txt byte-identical."
else
    echo "FATAL: a shipped .sif or canonical_sha256.txt CHANGED." >&2; diff "$D/sif_before.txt" "$D/sif_after.txt" >&2; exit 98
fi

echo
echo "### (xa) Open build guard — Methods TEST lineup intact AFTER ###"
og_assert_methods_intact after

echo
echo "### (xi) FINAL $SIF_NAME sha256 ###"
echo "T1_ENSD_SIF_PATH=$SIF"
echo "T1_ENSD_SIF_SHA256=$(sha256sum "$SIF" | awk '{print $1}')"
echo "T1_ENSD_SIF_SIZE=$(stat -c%s "$SIF")"
echo "T1_ENSD_MEMBER_SEEDS=$MEMBER_SEEDS"
for S in $MEMBER_SEEDS; do
    echo "T1_ENSD_MEMBER seed=$S run_id=${SEED_RUNID[$S]} job=${SEED_JOB[$S]:-unknown} sha256=${PRESTAGE_SHA[$S]}"
done

date -u
echo "### BUILD + G-prov + G-load x${N_MEMBERS} + invariants PASSED. ###"
echo "### NOT submittable yet: the equivalence gate + official validator + timing are separate. ###"
