#!/bin/bash
#SBATCH --job-name=t5-probe-build
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t5-probe-build-%j.out
# =============================================================================
# build_t5_probe.slurm — build the T5 CUE-FREE FROZEN-PROBE candidate, then gate it
# on an end-to-end equivalence check against the fitted probe.
#
# An earlier task. CPU partition on purpose: the container runs the encoder in
# CPU fp32 (the probe never touched cuda/autocast, and bf16 does not survive a
# standardized 320-d linear model), so no GPU is needed to build OR to verify.
#
# WHAT THIS SHIPS
#   /app/model.ckpt          = the v3 PRETRAINED STEM, extracted from the SHIPPED task6.sif
#                              (byte-identical to what tasks 6/7 deployed; better provenance
#                               than a fresh find, same argument build_geo_fix.slurm made)
#   /app/predict.py          = task5_probe_predict.py
#   /app/t5_probe_feed.py    = the feed, ported verbatim from t5_cuefree_probe.py
#   /app/t5_probe_head.json  = StandardScaler + L2-logistic C=1.0 fitted on all 48
#   /app/predict_base.py     = UNCHANGED (only write_txt is used)
#
# BUILT FROM the digest-pinned base that task3_geo/task4_geo were built from and that the
# organizers successfully scored (task4_geo returned DSC 0.593330) — a base already proven
# on their hardware, and it skips a ~20 min rebuild.
#
# SAFETY
#   * writes ONLY under $OUT_DIR (default $R/t5probe_build/). NEVER touches containers/*.sif.
#   * asserts all 7 shipped .sif byte-identical before AND after (exit 98).
#   * asserts the extracted stem sha256 == $STEM_SHA (exit 97).
#   * asserts scipy is importable INSIDE the image — its absence silently changes the head
#     mask, hence the centroid, hence the crop (exit 96).
#   * HARD GATE: per-subject equivalence over all 48 released subjects (exit 95).
#   * sources cluster/open_track/open_build_guard.sh and asserts the six shipped Methods
#     TEST artifacts are intact before AND after (exit 79), and that the output path does
#     not collide with any of them (exit 78).
#
# 🚨 DELIBERATE BEHAVIOUR CHANGE 2026-08-16 — THIS SCRIPT'S UNSET-ENV
# v3 PATH IS NOW FAIL-CLOSED, and the "byte-identical to before" promise does NOT cover it.
#   Unlike build_t67_centred.slurm, which reaches its shipped artifact only via a copy, THIS
#   script's DEFAULT OUTPUT PATH *is* a shipped Methods TEST artifact:
#   $R/t5probe_build/task5_probe.sif, pinned d6ad8403…0c59 and already uploaded to TEST
#   queue 9620042 (TOTAL/1, consumed). A bare re-run would overwrite it in place at the
#   `apptainer build` step. og_refuse_collision therefore exits 78 at the top of the script.
#   That is correct, for the same reason it is correct in the T6+7 build: the Methods lineup
#   is frozen and immutable, and exempting the pinned destination would preserve a rebuild
#   path whose only possible effect is to destroy a shipped artifact.
#   To rebuild this container for any purpose, pass an OUT_DIR that is not the pinned one.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26

# ── OPEN-TRACK PARAMETERIZATION ────────────────────────────
# Every variable defaults to EXACTLY the v3 constant it replaces, so an invocation with none
# of them set resolves identically to the pre-2026-08-16 script.
#   OPEN_ARM         empty = the v3/Methods build. Non-empty (e.g. cxxmodal) is a tag used
#                    only in log lines and receipt filenames, and it switches ON the two
#                    extra stem gates (og_verify_stem, og_refuse_v3_digest).
#   STEM_SRC         where /app/model.ckpt comes from. A path ending in .sif is EXTRACTED
#                    with `apptainer exec … cat /app/model.ckpt`; any other path is a plain
#                    checkpoint file and is COPIED. Same failure path, same exit 97.
#   STEM_SHA         expected digest of the staged stem, set together with STEM_SRC or not
#                    at all.
#   OUT_DIR/SIF_NAME build directory and output image name.
#   T5_HEAD_JSON     the fitted probe head staged out of cluster_staging/, always landing at
#                    /app/t5_probe_head.json.
#   T5_FEATURES_NPZ  the equivalence REFERENCE features (step 6's hard gate).
OPEN_ARM="${OPEN_ARM:-}"
STEM_SRC="${STEM_SRC:-$R/containers/task6.sif}"
STEM_SHA="${STEM_SHA:-9919fb1e300e3afff17313821b72d14d4a9d41a18aadb32ae25a482ef1c8dab1}"
OUT_DIR="${OUT_DIR:-$R/t5probe_build}"
SIF_NAME="${SIF_NAME:-task5_probe.sif}"
T5_HEAD_JSON="${T5_HEAD_JSON:-t5_probe_head.json}"
# ⚠️ For a NON-v3 arm this MUST point at that arm's OWN features.npz (e.g.
# $R/t5cuefree_cxxmodal/features.npz): the step-6 hard gate compares the container's feed
# against these reference features, so leaving the v3 file here would compare a cxxmodal
# container against v3 features and the gate would be meaningless.
T5_FEATURES_NPZ="${T5_FEATURES_NPZ:-$R/t5cuefree/features.npz}"

D=$OUT_DIR
B=$D/ctx
DEF=$B/${SIF_NAME%.sif}.def
BASE=$R/geo_build/fomo26_base_pinned.sif
BASE_SHA=6942dabf7854ce3ce5da0351b78b70410807c37132b0c74f91ed85fa9c010afa
mkdir -p "$D" "$B"
hostname; date -u
echo "OPEN_ARM=${OPEN_ARM:-<v3/methods>}  STEM_SRC=$STEM_SRC  OUT=$D/$SIF_NAME  FEATURES=$T5_FEATURES_NPZ"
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
sha256sum $R/containers/*.sif | tee "$D/sif_before.txt"
df -h /scratch | tail -1

echo
echo "### 0b. base image provenance ###"
[ -f "$BASE" ] || { echo "FATAL: pinned base missing: $BASE" >&2; exit 97; }
GOT_BASE=$(sha256sum "$BASE" | awk '{print $1}')
echo "base sha256 = $GOT_BASE"
[ "$GOT_BASE" = "$BASE_SHA" ] || { echo "FATAL: base sha256 != $BASE_SHA" >&2; exit 97; }
echo "BASE OK — this is the image task3_geo/task4_geo were built from."

echo
echo "### 1. stage the stem from STEM_SRC ($STEM_SRC) ###"
# Default STEM_SRC is the SHIPPED containers/task6.sif, so the unset-env path is the
# original "extract the v3 stem from the shipped task6.sif" behaviour verbatim.
case "$STEM_SRC" in
    *.sif)
        [ -f "$STEM_SRC" ] || { echo "FATAL: STEM_SRC image not found: $STEM_SRC" >&2; exit 97; }
        apptainer exec "$STEM_SRC" cat /app/model.ckpt > "$B/model_t5probe.ckpt" || {
            echo "FATAL: could not extract /app/model.ckpt from $STEM_SRC" >&2; exit 97; }
        ;;
    *)
        # A plain checkpoint file (e.g. the cand_cxxmodal.ckpt symlink); cp follows symlinks.
        [ -f "$STEM_SRC" ] || { echo "FATAL: STEM_SRC checkpoint not found: $STEM_SRC" >&2; exit 97; }
        cp "$STEM_SRC" "$B/model_t5probe.ckpt" || {
            echo "FATAL: could not copy STEM_SRC $STEM_SRC" >&2; exit 97; }
        ;;
esac
GOT_STEM=$(sha256sum "$B/model_t5probe.ckpt" | awk '{print $1}')
echo "staged stem sha256 = $GOT_STEM  ($(stat -c%s "$B/model_t5probe.ckpt") bytes)"
[ "$GOT_STEM" = "$STEM_SHA" ] || { echo "FATAL: stem sha256 != canonical $STEM_SHA" >&2; exit 97; }
echo "PROVENANCE OK — staged stem matches its expected digest."
# Positive refusal, complementing the compare above: a mis-set STEM_SRC that still points at
# v3 is then caught from BOTH directions, not only by STEM_SHA happening to be right.
if [ -n "$OPEN_ARM" ]; then og_refuse_v3_digest "$B/model_t5probe.ckpt"; fi

echo
echo "### 2. stage the build context ###"
for f in predict_base.py t5_probe_feed.py task5_probe_predict.py; do
    cp "$R/cluster_staging/$f" "$B/$f" || { echo "FATAL: missing $f in cluster_staging" >&2; exit 97; }
    echo "  staged $f  ($(sha256sum "$B/$f" | awk '{print $1}' | cut -c1-16)…)"
done
# The fitted head is staged from whatever name T5_HEAD_JSON gives, but ALWAYS lands in the
# image at the fixed /app/t5_probe_head.json.
cp "$R/cluster_staging/$T5_HEAD_JSON" "$B/t5_probe_head.json" || {
    echo "FATAL: missing $T5_HEAD_JSON in cluster_staging" >&2; exit 97; }
echo "  staged $T5_HEAD_JSON -> t5_probe_head.json  ($(sha256sum "$B/t5_probe_head.json" | awk '{print $1}' | cut -c1-16)…)"
# features.npz is the equivalence REFERENCE only — bind-mounted for the gate, deliberately NOT
# baked into the image (the container has no business carrying training-set features).
# ⚠️ For a non-v3 arm T5_FEATURES_NPZ MUST be that arm's own features.npz — see the header.
cp "$T5_FEATURES_NPZ" "$B/features.npz" || {
    echo "FATAL: missing $T5_FEATURES_NPZ — the sensitive half of the gate needs it" >&2
    exit 97; }
echo "  staged features.npz from $T5_FEATURES_NPZ (reference, NOT shipped)"

cat > "$DEF" <<EOF
Bootstrap: localimage
From: $BASE

%files
    task5_probe_predict.py /app/predict.py
    t5_probe_feed.py       /app/t5_probe_feed.py
    t5_probe_head.json     /app/t5_probe_head.json
    predict_base.py        /app/predict_base.py
    model_t5probe.ckpt     /app/model.ckpt

%runscript
    exec python /app/predict.py "\$@"

%labels
    Task 5-cuefree-probe
    QuickTask 260804-h2w
EOF

echo
echo "### 3. build ###"
( cd "$B" && apptainer build --fakeroot --arch amd64 "$D/$SIF_NAME" "$DEF" ) \
    2>&1 | tail -20
[ -f "$D/$SIF_NAME" ] || { echo "FATAL: build produced no image" >&2; exit 97; }
echo "built: $(sha256sum "$D/$SIF_NAME")"
echo "arch check:"; apptainer inspect --json "$D/$SIF_NAME" 2>/dev/null | head -5 || true

echo
echo "### 4. invariant guard — shipped .sif sha256 AFTER ###"
sha256sum $R/containers/*.sif > "$D/sif_after.txt"
if diff -q "$D/sif_before.txt" "$D/sif_after.txt" >/dev/null; then
    echo "INVARIANT OK: all 7 shipped .sif byte-identical."
else
    echo "FATAL: a shipped .sif CHANGED." >&2; diff "$D/sif_before.txt" "$D/sif_after.txt" >&2; exit 98
fi

echo
echo "### 5. scipy assert INSIDE the image ###"
# The 48 census rows all read threshold+opening+largestCC, so the features were computed WITH
# scipy. Without it the mask -> centroid -> crop all shift and the fitted head is meaningless.
apptainer exec "$D/$SIF_NAME" python -c "
import scipy, scipy.ndimage as n; print('scipy', scipy.__version__, 'ndimage OK')" || {
    echo "FATAL: scipy not importable inside the image — the head mask branch would differ" >&2
    exit 96; }

echo
echo "### 6. HARD GATE — per-subject equivalence over all 48 released subjects ###"
export APPTAINERENV_ASPARAGUS_DATA=$R/data APPTAINERENV_ASPARAGUS_MODELS=$R/models
export APPTAINERENV_ASPARAGUS_SOURCE=$R/source APPTAINERENV_ASPARAGUS_RESULTS=$D/_asp
mkdir -p "$D/_asp" "$D/eq"
# The checker must live under a BOUND path. $R/cluster_staging is NOT bound inside the container
# (job 2011339 failed here with Errno 2 — the gate correctly refused rather than assuming a pass),
# so stage it into $B, which sits under the bound $D.
cp "$R/cluster_staging/t5_probe_equivalence.py" "$B/t5_probe_equivalence.py"
apptainer exec \
  --bind "$R/task_raw:$R/task_raw:ro" \
  --bind "$D:$D" \
  "$D/$SIF_NAME" python "$B/t5_probe_equivalence.py" \
      --sif-mode inside \
      --raw "$R/task_raw/Task_5/preprocessed" \
      --head /app/t5_probe_head.json \
      --ckpt /app/model.ckpt \
      --reference-features "$B/features.npz" \
      --out "$D/eq/equivalence.json"
RC=$?
echo "equivalence rc=$RC"
[ "$RC" -eq 0 ] || { echo "FATAL: equivalence gate FAILED — the container feed does not reproduce
the fitted probe. DO NOT SUBMIT." >&2; exit 95; }

echo
echo "### 7. contract path — delegated to cluster/slurm/t5_probe_contract.slurm ###"
# This step USED to run a smoke test inline and it produced a FALSE PASS in job 2011346:
#   1. it invoked `/usr/bin/time -v`, which does NOT exist on this cluster, so the container
#      never ran at all;
#   2. its output was piped through `grep`, which swallowed the resulting error;
#   3. nothing gated on the result, so the job still printed "ALL GATES PASSED".
# Three harness faults stacking into a green light on the one path the evaluator actually
# uses. Never re-inline it: run the dedicated gate, which checks rc, checks that the output
# file EXISTS, parses it as a single finite scalar in [0,1], rejects an exact 0.5 (that value
# means the wrapper's exception fallback fired), and enforces the 120 s/case budget.
echo "  Run: sbatch cluster_staging/t5_probe_contract.slurm"
echo "  Then: sbatch cluster_staging/t5_probe_officialval.slurm"

echo
echo "### 8. Open build guard — Methods TEST lineup intact AFTER the build + all gates ###"
og_assert_methods_intact after

date -u
echo "### BUILD + equivalence + invariants + scipy PASSED. ###"
echo "### NOT submittable yet: the contract gate and the official validator are separate jobs. ###"
