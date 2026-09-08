#!/bin/bash
#SBATCH --job-name=t4-kfold3-build
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/build-t4kfold3-%j.out
# =============================================================================
# build_task4_kfold3.slurm -- build a T4 k-fold N-member logit-mean ensemble container,
# gating it inline with G-prov + G-load xN before any other gate runs.
#
# ⚠️ THE DEFAULT OUTPUT PATH IS A SHIPPED, ALREADY-UPLOADED METHODS TEST ARTIFACT.
#   $R/t4kfold3_build/task4_kfold3.sif
#     = 83c4b0d1fe3d03412d058462d7343b385f970c863208108c0e23f6e5db208bc1
#   Its TEST queue is TOTAL/1 and already consumed, so an overwrite is UNRECOVERABLE. After the
#   organizers' 2026-08-14 re-score (the old T4 scores had been computed against the WRONG
#   dataset) this artifact reads DSC 0.403189 / NSD 0.627227 -- our BEST T4 number anywhere,
#   rank 1 on both metrics. `og_refuse_collision` (exit 78) makes an unset-env run of this
#   script FAIL CLOSED on exactly that path rather than silently rebuild over it.
#
# PARAMETERIZED 2026-08-16 (Phase 19, an earlier plan) so the Open-track cxxmodal build can reuse
# every gate in this file without touching the Methods artifact. EVERY default below is
# byte-identical to the literal it replaced, so a cleared-environment run resolves to exactly
# today's configuration -- and is then REFUSED by the collision guard, which is the point.
#
#   ARM         (default v3)                         preserved-checkpoint arm prefix
#   FOLDS       (default "5 2 0")                    space-separated, RANKED order
#   OUT_DIR     (default $R/t4kfold3_build)          where the .sif is written
#   SIF_NAME    (default task4_kfold3.sif)           the image filename
#   PREDICT_PY  (default task4_kfold3_predict.py)    the wrapper baked as /app/predict.py
#   OPEN_ARM    (default empty)                      non-empty => Open-track mode: additionally
#                                                    og_verify_stem, og_refuse_v3_digest per
#                                                    staged member, og_refuse_forbidden_digest
#                                                    on the built image
#   DRY_PROLOGUE(default 0)                          1 => print the resolved configuration and
#                                                    the GENERATED %files block, then exit 0
#                                                    BEFORE every guard. Creates nothing,
#                                                    hashes nothing, builds nothing -- an
#                                                    inspection mode, never a bypass.
#
# 🚨 THREE MEMBERS IS A **TIMING** CAP, NOT A QUALITY CHOICE. Two real timing points exist for
# this exact T4 seg wrapper shape: task4_ens5.sif (5 members) measured 136.914s worst-case
# container wall time -- a G-timing FAIL against the hard 120s/case budget
# (cluster/task4_ens5_equivalence_result.json) -- and task4_ens3.sif (3 members) measured
# 89.43s, a clean PASS. Solving the two points: 23.74s/member + 18.2s fixed overhead =>
#   1 =~ 42s (35%)   2 =~ 66s (55%)   3 =~ 89s (75%, the cap; v3's task4_kfold3.sif gated 93.06s)
#   4 =~ 113s (94% -- REJECTED, no margin on unknown organizer hardware)
#   5 =~ 137s (114% -- MEASURED FAIL at 136.914s)
# A FOLDS list longer than 3 exits 94 with that arithmetic in the message. An EMPTY FOLDS list
# exits 93: a zero-member container cannot predict, and rung 0 of an earlier plan's downgrade ladder
# is handled by NOT RUNNING THIS SCRIPT AT ALL, never by building an empty image.
#
# THE CAP IS A CEILING, NEVER A FLOOR. 1 and 2 members are legitimate configurations
# an earlier plan's ladder rung 2, which is why the .def's %files block is GENERATED from FOLDS rather
# than emitting three hardcoded literals -- `apptainer build` fails outright when %files names a
# source that was never staged, so a hardcoded 3-line block would make every reduced-member rung
# a dead end. The Open wrapper containers/task4_kfoldn_cxxmodal_predict.py DISCOVERS its members
# from /app/model_fold*.ckpt for the same reason.
#
# WHAT THIS SHIPS
#   /app/model_fold{0..N-1}.ckpt = the top-N screened k-fold checkpoints in RANKED order
#                                 (position 0 = rank-1 fold). Resolved by DIRECT PRESERVED PATH
#                                 -- NEVER detect_id (these are not run_id=<N> asparagus run
#                                 directories; PRESERVE_CKPT=1 copied them OUT of that
#                                 convention specifically to survive the harness's own cleanup).
#   /app/predict.py             = containers/$PREDICT_PY
#   /app/predict_base.py        = the UNMODIFIED shared preprocessing/inference module
#
#   HONESTY CAVEAT (carried from the v3 screen and equally true of the cxxmodal re-screen): each
#   fold's own held-out read is n=5 subjects with per-fold SE 0.03-0.10 -- every ADJACENT
#   pairwise gap in the ranking is smaller than at least one of the two folds' own SE, so the
#   ranking is directionally informative, NOT statistically decisive. The N-of-8 pick is a real,
#   timing-budget-driven choice, never a superiority claim over the excluded folds.
#   ⚠️ The v3 ranking {5, 2, 0} was derived on the v3 stem and is NOT evidence about any other
#   stem. A non-v3 ARM must be re-screened on its OWN folds (cluster/t4_kfold_screen.py --arm).
#
# BUILT FROM the same digest-pinned base that task1_ensD/task2_armB/task3_geo/task4_geo/
# task4_ens3/task5_probe were built from and that the organizers successfully scored.
#
# SAFETY
#   * writes ONLY under $OUT_DIR/. NEVER touches containers/*.sif (D-20).
#   * og_refuse_collision (exit 78) refuses an output path that IS a pinned Methods artifact.
#   * og_assert_methods_intact before AND after (exit 79) -- all six shipped Methods TEST
#     artifacts, not just the seven containers/*.sif the legacy guard below covers.
#   * asserts all shipped .sif AND canonical_sha256.txt byte-identical before AND after (exit 98)
#   * asserts the pinned base sha256 == canonical fomo26_base_pinned.sif hash (exit 97).
#   * checkpoint resolution FAILS LOUDLY: missing preserved ckpt (exit 90), zero/implausible
#     size (exit 90) -- NO detect_id call anywhere in this script.
#   * member-count guards: >3 folds exit 94, empty exit 93, non-numeric fold exit 92,
#     duplicate fold exit 91.
#   * HARD GATE -- G-prov: baked /app/model_fold*.ckpt sha256 vs the pre-stage hash taken BEFORE
#     the build, all N, any mismatch aborts (exit 96).
#   * HARD GATE -- G-load xN: g4_silent_load_audit.py (--task t4) run INLINE against each baked
#     checkpoint, DIRECT (unpiped) exit-code capture, CLEAN required on every one (exit 95).
#   * Open-track mode only: og_verify_stem (77), og_refuse_v3_digest per staged member (76),
#     og_refuse_forbidden_digest on the built image (75 -- keys on the BYTES of task4_ens5.sif,
#     never on its filename, which differs from the shippable task4_ens3.sif by ONE character).
#
# ⚠️ DELIBERATELY NOT `source $R/.env`. python-dotenv loads .env in-process from the CWD, so
# `cd $R` alone suffices; `set -a; source .env` would export SYNAPSE_AUTH_TOKEN/WANDB_API_KEY
# into the job shell, and `apptainer exec` inherits the host environment (19-08's threat flag).
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26

# ── (0) resolve the parameterized configuration; every default is today's literal ────────────
ARM="${ARM:-v3}"
# ⚠️ `${FOLDS-...}` WITHOUT the colon, deliberately. With `${FOLDS:-...}` an EXPLICITLY EMPTY
# FOLDS="" falls back to the v3 default "5 2 0" -- i.e. a caller asking for zero members would
# silently get the shipped Methods membership instead of the exit-93 refusal below. Empty is
# only ever reachable by an explicit FOLDS="", and that must FAIL, never default. (Every other
# variable keeps the `:-` form: for those, empty -> default falls back onto the PINNED Methods
# path, which the collision guard then refuses -- the safe direction.)
FOLDS="${FOLDS-5 2 0}"
OUT_DIR="${OUT_DIR:-$R/t4kfold3_build}"
SIF_NAME="${SIF_NAME:-task4_kfold3.sif}"
PREDICT_PY="${PREDICT_PY:-task4_kfold3_predict.py}"
OPEN_ARM="${OPEN_ARM:-}"
DRY_PROLOGUE="${DRY_PROLOGUE:-0}"

D="$OUT_DIR"
B=$D/ctx
SIF="$D/$SIF_NAME"
DEF="$B/${SIF_NAME%.sif}.def"
BASE=$R/geo_build/fomo26_base_pinned.sif
BASE_SHA=6942dabf7854ce3ce5da0351b78b70410807c37132b0c74f91ed85fa9c010afa
CKPT_DIR=$R/cluster/kfold_cv/results_multiarm_ckpts
TASK_LABEL=SEG010_FOMO26_TrigeminalNeuralgia

# MAX_MEMBERS mirrors cluster/t4_kfold_screen.py's MAX_ENSEMBLE_MEMBERS and
# containers/task4_kfoldn_cxxmodal_predict.py's MAX_MEMBERS. All three enforce the SAME measured
# 120s/case budget from three different places; none of them is advisory.
MAX_MEMBERS=3
COST_PER_MEMBER=23.74
COST_FIXED=18.2
BUDGET_SEC=120

read -r -a FOLD_ARR <<< "$FOLDS"
N_MEMBERS=${#FOLD_ARR[@]}

if [ "$N_MEMBERS" -eq 0 ]; then
    echo "FATAL(93): FOLDS is empty -- a zero-member container cannot produce a prediction." >&2
    echo " Rung 0 of an earlier plan's downgrade ladder is handled by NOT RUNNING this" >&2
    echo "           script, never by building an empty image." >&2
    exit 93
fi
for F in "${FOLD_ARR[@]}"; do
    case "$F" in
        ''|*[!0-9]*) echo "FATAL(92): FOLDS entry '$F' is not a non-negative integer (FOLDS='$FOLDS')." >&2; exit 92 ;;
    esac
done
DUPES=$(printf '%s\n' "${FOLD_ARR[@]}" | sort | uniq -d)
if [ -n "$DUPES" ]; then
    echo "FATAL(91): FOLDS contains duplicate fold(s): $(echo $DUPES) (FOLDS='$FOLDS')." >&2
    echo "           Two positions resolving to the same checkpoint is a silently degraded" >&2
    echo "           ensemble, not an ensemble." >&2
    exit 91
fi
if [ "$N_MEMBERS" -gt "$MAX_MEMBERS" ]; then
    EST=$(awk -v n="$N_MEMBERS" -v c="$COST_PER_MEMBER" -v f="$COST_FIXED" 'BEGIN{printf "%.0f", n*c+f}')
    PCT=$(awk -v e="$EST" -v b="$BUDGET_SEC" 'BEGIN{printf "%.0f", 100*e/b}')
    echo "FATAL(94): FOLDS names $N_MEMBERS members ('$FOLDS'); the ceiling is $MAX_MEMBERS." >&2
    echo "           This is a TIMING cap, not a quality choice. Measured cost model:" >&2
    echo "           ${COST_PER_MEMBER}s/member + ${COST_FIXED}s fixed  =>  $N_MEMBERS members ~= ${EST}s" >&2
    echo "           against a hard ${BUDGET_SEC}s/case budget (= ${PCT}% of budget)." >&2
    echo "           Reference points: 3 =~ 89s (75%, v3's task4_kfold3.sif gated 93.06s);" >&2
    echo "           4 =~ 113s (94%) was REJECTED as having no margin on unknown organizer" >&2
    echo "           hardware; 5 MEASURED 136.914s and FAILED (task4_ens5.sif, permanently" >&2
    echo "           forbidden by digest a6ed4e01…f108b73)." >&2
    exit 94
fi

# ── (0b) GENERATE the .def %files block from FOLDS ───────────────────────────────────────────
# NOT three hardcoded literals: `apptainer build` fails outright when %files names a source that
# was never staged, so a fixed 3-line block would make every reduced-member rung a dead end.
FILES_BLOCK=""
S=0
while [ "$S" -lt "$N_MEMBERS" ]; do
    FILES_BLOCK="${FILES_BLOCK}    model_fold${S}.ckpt        /app/model_fold${S}.ckpt"$'\n'
    S=$((S + 1))
done
FILES_BLOCK="${FILES_BLOCK}    predict_base.py         /app/predict_base.py"$'\n'
FILES_BLOCK="${FILES_BLOCK}    ${PREDICT_PY}         /app/predict.py"

echo "### (0) resolved configuration ###"
echo "  ARM         = $ARM"
echo "  FOLDS       = $FOLDS   (n_members=$N_MEMBERS, ranked order, position 0 = rank 1)"
echo "  OUT_DIR     = $OUT_DIR"
echo "  SIF_NAME    = $SIF_NAME"
echo "  SIF         = $SIF"
echo "  PREDICT_PY  = $PREDICT_PY"
echo "  OPEN_ARM    = ${OPEN_ARM:-<empty>}"
echo "  CKPT_DIR    = $CKPT_DIR"
echo "  TASK_LABEL  = $TASK_LABEL"
echo "  generated %files block:"
printf '%s\n' "$FILES_BLOCK" | sed 's/^/    | /'

if [ "$DRY_PROLOGUE" = "1" ]; then
    echo "DRY_PROLOGUE=1 -- inspection mode: nothing created, nothing hashed, nothing built."
    exit 0
fi

module purge
module load python/3.11.9
source $R/fomo_env/bin/activate
cd $R   # python-dotenv reads .env from the CWD IN-PROCESS; never `source` it (19-08 threat flag)

# ── (0c) Open-track / Methods-lineup guards, BEFORE anything is created ──────────────────────
source "$R/cluster/open_track/open_build_guard.sh"
og_load_pins
og_refuse_collision "$D" "$SIF_NAME"
og_assert_methods_intact before
if [ -n "$OPEN_ARM" ]; then
    echo "OPEN_ARM='$OPEN_ARM' -- Open-track mode: verifying the pinned cxxmodal stem."
    og_verify_stem
fi

mkdir -p "$D" "$B"
hostname; date -u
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
echo "BASE OK — this is the image task1_ensD/task2_armB/task3_geo/task4_geo/task4_ens3/task5_probe were built from."

echo
echo "### (iii) resolve the $N_MEMBERS top-ranked k-fold checkpoints by DIRECT PRESERVED PATH (never detect_id) ###"
declare -A PRESTAGE_SHA
S=0
while [ "$S" -lt "$N_MEMBERS" ]; do
    FOLD="${FOLD_ARR[$S]}"
    CKPT="$CKPT_DIR/${ARM}__${TASK_LABEL}_fold${FOLD}_best.ckpt"
    if [ ! -f "$CKPT" ]; then
        echo "FATAL: position=$S fold=$FOLD has no preserved ckpt at $CKPT (never detect_id — see header)" >&2
        exit 90
    fi
    SIZE=$(stat -c%s "$CKPT")
    if [ "$SIZE" -lt 1000000000 ]; then
        echo "FATAL: position=$S fold=$FOLD ckpt at $CKPT is implausibly small (${SIZE} bytes, expected ~1.2GB)" >&2
        exit 90
    fi
    SHA=$(sha256sum "$CKPT" | awk '{print $1}')
    echo "  position=$S fold=$FOLD ckpt=$CKPT size=${SIZE} sha256=${SHA}"
    if [ -n "$OPEN_ARM" ]; then
        og_refuse_v3_digest "$CKPT"
    fi
    cp "$CKPT" "$B/model_fold${S}.ckpt" || { echo "FATAL: could not stage position=$S fold=$FOLD ckpt" >&2; exit 89; }
    PRESTAGE_SHA[$S]="$SHA"
    S=$((S + 1))
done

# Pairwise-distinct members: two positions holding the same bytes would be a silently degraded
# ensemble that still passes every per-member gate below.
DISTINCT=$(printf '%s\n' "${PRESTAGE_SHA[@]}" | sort -u | wc -l)
if [ "$DISTINCT" -ne "$N_MEMBERS" ]; then
    echo "FATAL: staged members are NOT pairwise distinct ($DISTINCT unique digests for $N_MEMBERS members)." >&2
    exit 96
fi
echo "members pairwise distinct: $DISTINCT/$N_MEMBERS unique digests."

echo
echo "### (iv) stage predict_base.py (UNMODIFIED) + $PREDICT_PY ###"
for f in predict_base.py "$PREDICT_PY"; do
    cp "$R/containers/$f" "$B/$f" || { echo "FATAL: missing $f in containers/" >&2; exit 97; }
    echo "  staged $f  ($(sha256sum "$B/$f" | awk '{print $1}' | cut -c1-16)…)"
done

echo
echo "### (v) write the per-task .def (%files GENERATED from FOLDS) ###"
cat > "$DEF" <<EOF
Bootstrap: localimage
From: $BASE

%files
$FILES_BLOCK

%runscript
    exec python /app/predict.py "\$@"

%labels
    Task 4-kfold${N_MEMBERS}-logit-mean-ensemble arm=${ARM} folds=${FOLDS}
    Phase 16 Plan 16-07/16-08 ; parameterized Phase 19 Plan 19-09
EOF

# Anti-vacuity: the generated block must name exactly N_MEMBERS checkpoints AND every named
# source must already be staged. apptainer would fail on a missing source anyway, but ~20 min
# into the build and with a far less legible message.
DEF_MEMBERS=$(grep -cE '^\s+model_fold[0-9]+\.ckpt\s' "$DEF")
if [ "$DEF_MEMBERS" -ne "$N_MEMBERS" ]; then
    echo "FATAL: generated %files names $DEF_MEMBERS checkpoints, expected $N_MEMBERS." >&2
    exit 94
fi
# ⚠️ Scan ONLY the %files section. A whole-file scan for indented tokens also matches `exec`
# (from %runscript) and `Task`/`Phase` (from %labels), and would abort a perfectly good build at
# exit 89. Caught by generating the .def and inspecting it before spending build time on it.
DEF_SOURCES=$(awk '/^%files$/{f=1;next} /^%/{f=0} f && NF {print $1}' "$DEF")
[ -n "$DEF_SOURCES" ] || { echo "FATAL: %files section parsed as EMPTY — refusing to build an image whose staged set is unknown" >&2; exit 89; }
for SRC in $DEF_SOURCES; do
    [ -f "$B/$SRC" ] || { echo "FATAL: %files names '$SRC' which is not staged in $B" >&2; exit 89; }
done
N_DEF_SOURCES=$(printf '%s\n' "$DEF_SOURCES" | wc -l | tr -d ' ')
if [ "$N_DEF_SOURCES" -ne "$((N_MEMBERS + 2))" ]; then
    echo "FATAL: %files names $N_DEF_SOURCES sources, expected $((N_MEMBERS + 2)) ($N_MEMBERS members + predict_base.py + $PREDICT_PY)" >&2
    exit 89
fi
echo "  .def OK: $DEF_MEMBERS staged member(s) + predict_base.py + $PREDICT_PY, all present in $B"
cat "$DEF"

echo
echo "### (vi) build ###"
( cd "$B" && apptainer build --fakeroot --arch amd64 "$SIF" "$DEF" ) 2>&1 | tail -40
[ -f "$SIF" ] || { echo "FATAL: build produced no image" >&2; exit 97; }
echo "built: $(sha256sum "$SIF")"

if [ -n "$OPEN_ARM" ]; then
    echo
    echo "### (vi-b) Open-track: refuse a permanently-forbidden image digest ###"
    og_refuse_forbidden_digest "$SIF"
fi

echo
echo "### (vii) HARD GATE — G-prov recheck: baked checkpoint sha256 vs pre-stage hashes ###"
PROV_FAIL=0
S=0
while [ "$S" -lt "$N_MEMBERS" ]; do
    BAKED_SHA=$(apptainer exec "$SIF" sha256sum /app/model_fold${S}.ckpt | awk '{print $1}')
    EXPECT="${PRESTAGE_SHA[$S]}"
    # An UNREADABLE digest must never satisfy an inequality test by being empty (19-07: apptainer
    # is not on the login node's PATH and there this returns "", which "passes" every compare).
    case "$BAKED_SHA" in
        [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]*) : ;;
        *) echo "FATAL: position=$S baked digest is not well-formed hex: '${BAKED_SHA}'" >&2; PROV_FAIL=1; S=$((S + 1)); continue ;;
    esac
    if [ ${#BAKED_SHA} -ne 64 ]; then
        echo "FATAL: position=$S baked digest has length ${#BAKED_SHA}, expected 64" >&2
        PROV_FAIL=1; S=$((S + 1)); continue
    fi
    echo "  position=$S fold=${FOLD_ARR[$S]} baked=${BAKED_SHA} prestage=${EXPECT}"
    if [ "$BAKED_SHA" != "$EXPECT" ]; then
        echo "FATAL: position=$S baked checkpoint sha256 MISMATCH" >&2
        PROV_FAIL=1
    fi
    S=$((S + 1))
done
[ "$PROV_FAIL" -eq 0 ] || { echo "FATAL: G-prov recheck FAILED — BUILD REJECTED." >&2; exit 96; }
echo "G-prov OK — all $N_MEMBERS baked checkpoints match their pre-stage hashes."

echo
echo "### (viii) HARD GATE — G-load x$N_MEMBERS (g4_silent_load_audit.py, --task t4) ###"
[ -f "$R/cluster/g4_silent_load_audit.py" ] || { echo "FATAL: missing $R/cluster/g4_silent_load_audit.py" >&2; exit 97; }
GLOAD_FAIL=0
S=0
while [ "$S" -lt "$N_MEMBERS" ]; do
    apptainer exec --bind "$R/cluster:/audit" "$SIF" \
        python3 /audit/g4_silent_load_audit.py --task t4 --ckpt /app/model_fold${S}.ckpt \
        > "$D/g4_result_fold${S}.log" 2>&1
    RC_G4=$?
    tail -3 "$D/g4_result_fold${S}.log"
    echo "  position=$S G4 rc=${RC_G4}"
    if [ "$RC_G4" -ne 0 ]; then
        echo "FATAL: G-load FAILED for position=$S — see $D/g4_result_fold${S}.log" >&2
        GLOAD_FAIL=1
        S=$((S + 1)); continue
    fi
    grep -q "CLEAN" "$D/g4_result_fold${S}.log" || { echo "FATAL: position=$S G4 log does not contain CLEAN verdict" >&2; GLOAD_FAIL=1; }
    S=$((S + 1))
done
[ "$GLOAD_FAIL" -eq 0 ] || { echo "FATAL: G-load gate FAILED on >=1 checkpoint — $SIF_NAME has a silent checkpoint-load defect. BUILD REJECTED." >&2; exit 95; }
echo "G-load PASSED — all $N_MEMBERS checkpoints CLEAN (full tensor set loaded, 0 params left random)."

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
og_assert_methods_intact after

echo
echo "### (xi) FINAL $SIF_NAME sha256 ###"
echo "T4_KFOLD_SIF_NAME=$SIF_NAME"
echo "T4_KFOLD_SIF_PATH=$SIF"
echo "T4_KFOLD_SIF_SHA256=$(sha256sum "$SIF" | awk '{print $1}')"
echo "T4_KFOLD_SIF_BYTES=$(stat -c%s "$SIF")"
echo "T4_KFOLD_ARM=$ARM"
echo "T4_KFOLD_FOLDS=$FOLDS"
echo "T4_KFOLD_N_MEMBERS=$N_MEMBERS"
S=0
while [ "$S" -lt "$N_MEMBERS" ]; do
    echo "T4_KFOLD_MEMBER position=$S fold=${FOLD_ARR[$S]} sha256=${PRESTAGE_SHA[$S]} src=$CKPT_DIR/${ARM}__${TASK_LABEL}_fold${FOLD_ARR[$S]}_best.ckpt"
    S=$((S + 1))
done

date -u
echo "### BUILD + G-prov + G-load x$N_MEMBERS + invariants PASSED. ###"
echo "### NOT submittable yet: the equivalence gate + official validator + timing are separate. ###"
