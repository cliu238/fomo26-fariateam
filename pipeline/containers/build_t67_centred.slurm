#!/bin/bash
#SBATCH --job-name=t67-centred-build
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t67-centred-build-%j.out
# =============================================================================
# build_t67_centred.slurm — bake an earlier task centring constant into a new shared
# T6/T7 container. An earlier task.
#
# WHAT THIS SHIPS
#   /app/model.ckpt          = the v3 PRETRAINED STEM, extracted from the CURRENTLY SHIPPED
#                              task6.sif (byte-identical, R4 single-stem provenance)
#   /app/predict.py          = task67_centred_predict.py (task67_predict.py + one line:
#                              subtract the baked mean before write_npy)
#   /app/t67_centring_mean.json = the frozen 320-d constant + provenance
#   /app/predict_base.py     = CURRENT git HEAD copy (T6/T7 target_spacing=None is an exact
# no-op per an earlier task's own AST finding — unchanged behavior)
#
# BUILT FROM the same digest-pinned base as t3_geo/t4_geo/t5_probe — already proven on the
# organizers' hardware, skips a ~20 min rebuild.
#
# SAFETY
#   * writes ONLY under $OUT_DIR (default $R/t67cond/build/). NEVER touches containers/*.sif
#     except to ADD the new task6_centred.sif — containers/task6.sif stays byte-identical.
#   * asserts all 7 shipped .sif byte-identical before AND after (exit 98).
#   * asserts the extracted stem sha256 == $STEM_SHA (exit 97).
#   * asserts the pinned base sha256 == canonical 6942dabf…10af (exit 97).
#   * sources cluster/open_track/open_build_guard.sh and asserts the six shipped Methods
#     TEST artifacts are intact before AND after (exit 79), and that the output path does
#     not collide with any of them (exit 78).
#
# 🚨 DELIBERATE BEHAVIOUR CHANGE 2026-08-16 — THIS SCRIPT'S UNSET-ENV
# v3 PATH IS NOW FAIL-CLOSED, and the "byte-identical to before" promise does NOT cover it.
#   Section 5 copies the result to $R/containers/task6_centred.sif. That file is a SHIPPED
#   Methods TEST artifact: pinned b86bb4bd…fe77c in cluster/test_stage/test_lineup_manifest_
#   20260815.json and already uploaded to TEST queue 9620044, which is TOTAL/1 and consumed.
#   The destination now goes through og_refuse_collision, so a run with no env set exits 78
#   HERE instead of destroying it. That is correct: the Methods lineup is frozen and
#   immutable, so a v3 rebuild that would clobber it should refuse, loudly.
#   The alternative — exempting the pinned destination when OPEN_ARM is empty — would
#   preserve a "byte-identical" rebuild path whose ONLY possible effect is to destroy a
#   shipped artifact. It was rejected for that reason.
#   Note what the old code did: the overwrite happened at the copy, and only the NEXT
#   section noticed, reporting a confusing exit 98 AFTER the damage was already done. The
#   guard refuses BEFORE any write.
#   Every Open-track build sets COPY_TO_CONTAINERS=0 and never reaches this path.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26

# ── OPEN-TRACK PARAMETERIZATION ────────────────────────────
# Every variable defaults to EXACTLY the v3 constant it replaces, so an invocation with
# none of them set resolves identically to the pre-2026-08-16 script (the pattern quick
# An earlier task used and verified across five training wrappers).
#   OPEN_ARM           empty = the v3/Methods build. Non-empty (e.g. cxxmodal) is a tag used
#                      only in log lines and receipt filenames, and it switches ON the two
#                      extra stem gates (og_verify_stem, og_refuse_v3_digest).
#   STEM_SRC           where /app/model.ckpt comes from. A path ending in .sif is EXTRACTED
#                      with `apptainer exec … cat /app/model.ckpt`; any other path is a plain
#                      checkpoint file and is COPIED. Same failure path, same exit 97.
#   STEM_SHA           expected digest of the staged stem. Source and expected digest are now
#                      set together or not at all.
#   OUT_DIR/SIF_NAME   build directory and output image name.
#   T67_CENTRING_JSON  the centring constant staged out of cluster_staging/. It is
#                      STEM-DEPENDENT — a 320-d elementwise mean of ENCODER OUTPUTS — so a
#                      non-v3 arm MUST pass its own refit here. Subtracting the v3 mean from
#                      429236 embeddings centres them on an arbitrary point, which is
#                      strictly worse than not centring at all.
#   COPY_TO_CONTAINERS 1 = also copy the result into $R/containers/ (see the header warning).
OPEN_ARM="${OPEN_ARM:-}"
STEM_SRC="${STEM_SRC:-$R/containers/task6.sif}"
STEM_SHA="${STEM_SHA:-9919fb1e300e3afff17313821b72d14d4a9d41a18aadb32ae25a482ef1c8dab1}"
OUT_DIR="${OUT_DIR:-$R/t67cond/build}"
SIF_NAME="${SIF_NAME:-task6_centred.sif}"
T67_CENTRING_JSON="${T67_CENTRING_JSON:-t67_centring_mean.json}"
COPY_TO_CONTAINERS="${COPY_TO_CONTAINERS:-1}"

D=$OUT_DIR
B=$D/ctx
DEF=$B/${SIF_NAME%.sif}.def
BASE=$R/geo_build/fomo26_base_pinned.sif
BASE_SHA=6942dabf7854ce3ce5da0351b78b70410807c37132b0c74f91ed85fa9c010afa
mkdir -p "$D" "$B"
hostname; date -u
echo "OPEN_ARM=${OPEN_ARM:-<v3/methods>}  STEM_SRC=$STEM_SRC  OUT=$D/$SIF_NAME  COPY_TO_CONTAINERS=$COPY_TO_CONTAINERS"
module purge
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

echo
echo "### 0a. Open build guard — Methods-lineup protection ###"
GUARD=$R/cluster/open_track/open_build_guard.sh
# Sourcing a MISSING file under `set -uo pipefail` (no -e) only warns; the og_* calls would
# then fail with rc 127, which is not a loud refusal. Assert its presence first.
[ -f "$GUARD" ] || { echo "FATAL: missing $GUARD — refusing to build unguarded" >&2; exit 79; }
# shellcheck source=/dev/null
source "$GUARD"
og_load_pins
# The stem re-verify only applies to a non-v3 arm: the v3 path's stem comes out of a shipped
# .sif, not out of the mutable cand_cxxmodal.ckpt symlink.
if [ -n "$OPEN_ARM" ]; then og_verify_stem; fi
og_refuse_collision "$OUT_DIR" "$SIF_NAME"
og_assert_methods_intact before

echo "### 0. invariant guard — shipped .sif sha256 BEFORE ###"
sha256sum $R/containers/*.sif | tee "$D/sif_before_build.txt"
# Section 6 compares an EXPLICIT seven-name list. It must be diffed against an explicit
# seven-name BASELINE, not against the glob above: containers/ now also holds
# task6_centred.sif (and any other later artifact), so the glob has MORE lines than the
# explicit list and `diff` reports a spurious "a shipped .sif CHANGED" (exit 98) on every
# run after the first. Capturing the matching baseline here makes section 6 able to fire on
# what it was actually written to catch.
sha256sum $R/containers/task1.sif $R/containers/task2.sif $R/containers/task3.sif $R/containers/task4.sif \
    $R/containers/task5.sif $R/containers/task6.sif $R/containers/task7.sif > "$D/sif7_before.txt"
df -h /scratch | tail -1

echo
echo "### 0b. base image provenance ###"
[ -f "$BASE" ] || { echo "FATAL: pinned base missing: $BASE" >&2; exit 97; }
GOT_BASE=$(sha256sum "$BASE" | awk '{print $1}')
echo "base sha256 = $GOT_BASE"
[ "$GOT_BASE" = "$BASE_SHA" ] || { echo "FATAL: base sha256 != $BASE_SHA" >&2; exit 97; }
echo "BASE OK — this is the image t3_geo/t4_geo/t5_probe were built from."

echo
echo "### 1. stage the stem from STEM_SRC ($STEM_SRC) ###"
# Default STEM_SRC is the CURRENTLY SHIPPED containers/task6.sif, so the unset-env path is
# the original "extract the v3 stem from the shipped task6.sif" behaviour verbatim.
case "$STEM_SRC" in
    *.sif)
        [ -f "$STEM_SRC" ] || { echo "FATAL: STEM_SRC image not found: $STEM_SRC" >&2; exit 97; }
        apptainer exec "$STEM_SRC" cat /app/model.ckpt > "$B/model_t67centred.ckpt" || {
            echo "FATAL: could not extract /app/model.ckpt from $STEM_SRC" >&2; exit 97; }
        ;;
    *)
        # A plain checkpoint file (e.g. the cand_cxxmodal.ckpt symlink); cp follows symlinks.
        [ -f "$STEM_SRC" ] || { echo "FATAL: STEM_SRC checkpoint not found: $STEM_SRC" >&2; exit 97; }
        cp "$STEM_SRC" "$B/model_t67centred.ckpt" || {
            echo "FATAL: could not copy STEM_SRC $STEM_SRC" >&2; exit 97; }
        ;;
esac
GOT_STEM=$(sha256sum "$B/model_t67centred.ckpt" | awk '{print $1}')
echo "staged stem sha256 = $GOT_STEM  ($(stat -c%s "$B/model_t67centred.ckpt") bytes)"
[ "$GOT_STEM" = "$STEM_SHA" ] || { echo "FATAL: stem sha256 != canonical $STEM_SHA" >&2; exit 97; }
echo "PROVENANCE OK — staged stem matches its expected digest."
# Positive refusal, complementing the compare above: a mis-set STEM_SRC that still points at
# v3 is then caught from BOTH directions, not only by STEM_SHA happening to be right.
if [ -n "$OPEN_ARM" ]; then og_refuse_v3_digest "$B/model_t67centred.ckpt"; fi

echo
echo "### 2. stage the build context ###"
for f in predict_base.py task67_centred_predict.py; do
    cp "$R/cluster_staging/$f" "$B/$f" || { echo "FATAL: missing $f in cluster_staging" >&2; exit 97; }
    echo "  staged $f  ($(sha256sum "$B/$f" | awk '{print $1}' | cut -c1-16)…)"
done
# The centring constant is staged from whatever name T67_CENTRING_JSON gives, but ALWAYS
# lands in the image at the fixed /app/t67_centring_mean.json that
# task67_centred_predict.py loads at import.
cp "$R/cluster_staging/$T67_CENTRING_JSON" "$B/t67_centring_mean.json" || {
    echo "FATAL: missing $T67_CENTRING_JSON in cluster_staging" >&2; exit 97; }
echo "  staged $T67_CENTRING_JSON -> t67_centring_mean.json  ($(sha256sum "$B/t67_centring_mean.json" | awk '{print $1}' | cut -c1-16)…)"

cat > "$DEF" <<EOF
Bootstrap: localimage
From: $BASE

%files
    task67_centred_predict.py /app/predict.py
    t67_centring_mean.json    /app/t67_centring_mean.json
    predict_base.py           /app/predict_base.py
    model_t67centred.ckpt     /app/model.ckpt

%runscript
    exec python /app/predict.py "\$@"

%labels
    Task 6-7-centred-embedding
    QuickTask 260807-ewv
EOF

echo
echo "### 3. build ###"
( cd "$B" && apptainer build --fakeroot --arch amd64 "$D/$SIF_NAME" "$DEF" ) \
    2>&1 | tail -20
[ -f "$D/$SIF_NAME" ] || { echo "FATAL: build produced no image" >&2; exit 97; }
echo "built: $(sha256sum "$D/$SIF_NAME")"
echo "arch check:"; apptainer inspect --json "$D/$SIF_NAME" 2>/dev/null | head -5 || true

echo
echo "### 4. invariant guard — shipped .sif sha256 AFTER (before copy-in) ###"
sha256sum $R/containers/*.sif > "$D/sif_after_build.txt"
if diff -q "$D/sif_before_build.txt" "$D/sif_after_build.txt" >/dev/null; then
    echo "INVARIANT OK: all 7 shipped .sif byte-identical."
else
    echo "FATAL: a shipped .sif CHANGED." >&2; diff "$D/sif_before_build.txt" "$D/sif_after_build.txt" >&2; exit 98
fi

echo
echo "### 5. copy the NEW artifact into containers/ (task6.sif untouched) ###"
if [ "$COPY_TO_CONTAINERS" = "1" ]; then
    # 🚨 FAIL-CLOSED BY DESIGN — see the header. $R/containers/task6_centred.sif is a SHIPPED
    # Methods TEST artifact (pinned b86bb4bd…fe77c, uploaded to TOTAL/1 queue 9620044). The
    # guard refuses this destination, so an unset-env v3 rebuild exits 78 HERE rather than
    # destroying it. Open builds pass COPY_TO_CONTAINERS=0 and skip this branch entirely.
    og_refuse_collision "$R/containers" "$SIF_NAME"
    cp "$D/$SIF_NAME" "$R/containers/$SIF_NAME"
    NEW_SHA=$(sha256sum "$R/containers/$SIF_NAME" | awk '{print $1}')
    echo "containers/$SIF_NAME sha256 = $NEW_SHA"
else
    NEW_SHA=$(sha256sum "$D/$SIF_NAME" | awk '{print $1}')
    echo "COPY_TO_CONTAINERS=0 — artifact left in $D only, containers/ untouched."
    echo "$D/$SIF_NAME sha256 = $NEW_SHA"
fi
echo "$NEW_SHA" > "$D/$SIF_NAME.sha256"

echo
echo "### 6. re-verify shipped .sif AFTER copy-in — task6.sif specifically must be unchanged ###"
sha256sum $R/containers/task1.sif $R/containers/task2.sif $R/containers/task3.sif $R/containers/task4.sif \
    $R/containers/task5.sif $R/containers/task6.sif $R/containers/task7.sif > "$D/sif_after_copyin.txt"
# Diffed against the explicit SEVEN-name baseline from section 0, not against the glob: the
# glob also lists containers/task6_centred.sif, so comparing the two shapes reported a
# spurious CHANGED on every run after the first.
if diff -q "$D/sif7_before.txt" "$D/sif_after_copyin.txt" >/dev/null; then
    echo "INVARIANT OK: all 7 originally-shipped .sif byte-identical after copy-in."
else
    echo "FATAL: a shipped .sif CHANGED after copy-in." >&2
    diff "$D/sif7_before.txt" "$D/sif_after_copyin.txt" >&2
    exit 98
fi

echo
echo "### 6b. Open build guard — Methods TEST lineup intact AFTER the build + copy ###"
og_assert_methods_intact after

date -u
echo "### BUILD + invariants PASSED. $SIF_NAME sha256=$NEW_SHA ###"
echo "### NOT submittable yet: the equivalence gate and the official validator are separate jobs. ###"
