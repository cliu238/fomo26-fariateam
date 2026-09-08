#!/bin/bash
#SBATCH --job-name=t2-armB-build
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/build-t2armB-%j.out
# =============================================================================
# build_t2_armB.slurm — build the T2 arm-B FULL-SPLIT candidate (task2_armB.sif), then
# gate it inline with G4 (silent-partial-load audit) before any other gate runs.
#
# An earlier task. CPU partition on purpose: the build itself needs no GPU, and the
# G4 gate runs the encoder forward-free (it only inspects state_dict keys/shapes).
#
# WHAT THIS SHIPS
#   /app/model.ckpt          = the arm-B full-80/10/10-split retrain (v3/Methods: run_id=874065,
# SEG009i_FOMO26_Meningioma_ISO, an earlier task;
#                               Open/cxxmodal: run_id=126129, the 429236-stemmed sibling),
#                               staged via the REQUIRED env var ARMB_CKPT -- never
#                               hardcoded or re-derived inside this script.
#   /app/predict.py           = task2_armB_predict.py (target_spacing=(1.0,1.0,1.0) opt-in)
#   /app/predict_base.py      = the Task-1-synced copy (T-hn6-01 guard + conform machinery)
#
# BUILT FROM the digest-pinned base that task3_geo/task4_geo/task5_probe were built from
# and that the organizers successfully scored -- a base already proven on their hardware,
# and it skips a ~20 min rebuild.
#
# SAFETY
#   * writes ONLY under $OUT_DIR (default $R/t2armB_build/). NEVER touches containers/*.sif.
#   * asserts all 7 shipped .sif byte-identical before AND after (exit 98).
#   * asserts the pinned base sha256 == canonical fomo26_base_pinned.sif hash (exit 97).
#   * HARD GATE: G4 silent-partial-load audit against the container's own /app/model.ckpt,
#     run INLINE (never a separate job, never piped through tee/grep) (exit 95).
#   * sources cluster/open_track/open_build_guard.sh and asserts the six shipped Methods
#     TEST artifacts are intact before AND after (exit 79), and that the output path does
#     not collide with any of them (exit 78).
#
# 🚨 DELIBERATE BEHAVIOUR CHANGE 2026-08-16 — THIS SCRIPT'S UNSET-ENV
# v3 PATH IS NOW FAIL-CLOSED, and the "byte-identical to before" promise does NOT cover it.
#   This script's DEFAULT OUTPUT PATH *is* a shipped Methods TEST artifact:
#   $R/t2armB_build/task2_armB.sif, pinned b81f188a…945695 and already uploaded to the
#   Methods T2 TEST queue (TOTAL/1, consumed). A bare re-run would overwrite it in place at
#   the `apptainer build` step. og_refuse_collision therefore exits 78 at the top of the
#   script — the same fail-closed shape 19-01 gave build_t5_probe.slurm, for the same reason:
#   the Methods lineup is frozen and immutable, and exempting the pinned destination would
#   preserve a rebuild path whose only possible effect is to destroy a shipped artifact.
#   To rebuild this container for any purpose, pass an OUT_DIR that is not the pinned one.
#   The DEFAULTS themselves are unchanged (OUT_DIR=$R/t2armB_build, SIF_NAME=task2_armB.sif);
#   only the guard in front of them is new.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26

# ── OPEN-TRACK PARAMETERIZATION ──────
# Every variable defaults to EXACTLY the constant it replaces, so an invocation with none of
# them set resolves identically to the pre-2026-08-16 script (and is then refused by
# og_refuse_collision rather than silently overwriting the shipped artifact).
#   OPEN_ARM         empty = the v3/Methods build. Non-empty (e.g. cxxmodal) is a tag used
#                    in log lines and receipt filenames, and it switches ON the two extra
#                    stem gates (og_verify_stem, og_refuse_v3_digest).
#   OUT_DIR/SIF_NAME build directory and output image name.
# ARMB_CKPT is NOT given a default on purpose: it is the head, it has always been required,
# and a defaulted head is exactly how the wrong weights get shipped. Its required-env check
# (exit 94) is untouched below.
OPEN_ARM="${OPEN_ARM:-}"
OUT_DIR="${OUT_DIR:-$R/t2armB_build}"
SIF_NAME="${SIF_NAME:-task2_armB.sif}"

D=$OUT_DIR
B=$D/ctx
DEF=$B/${SIF_NAME%.sif}.def
BASE=$R/geo_build/fomo26_base_pinned.sif
BASE_SHA=6942dabf7854ce3ce5da0351b78b70410807c37132b0c74f91ed85fa9c010afa
mkdir -p "$D" "$B"
hostname; date -u
echo "OPEN_ARM=${OPEN_ARM:-<v3/methods>}  OUT=$D/$SIF_NAME  ARMB_CKPT=${ARMB_CKPT:-<unset>}"
module purge
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

echo
echo "### (0) Open build guard — Methods-lineup protection ###"
GUARD=$R/cluster/open_track/open_build_guard.sh
# Sourcing a MISSING file under `set -uo pipefail` (no -e) only warns; the og_* calls would
# then fail with rc 127, which is not a loud refusal. Assert its presence first.
[ -f "$GUARD" ] || { echo "FATAL: missing $GUARD — refusing to build unguarded" >&2; exit 79; }
# shellcheck source=/dev/null
source "$GUARD"
og_load_pins
# The stem re-verify only applies to a non-v3 arm: the v3 path's head descends from a stem
# that is baked into shipped .sif files, not from the mutable cand_cxxmodal.ckpt symlink.
if [ -n "$OPEN_ARM" ]; then og_verify_stem; fi
og_refuse_collision "$OUT_DIR" "$SIF_NAME"
og_assert_methods_intact before

echo "### (i) invariant guard — shipped .sif sha256 BEFORE ###"
sha256sum $R/containers/*.sif | tee "$D/sif_before.txt"
df -h /scratch | tail -1

echo
echo "### (ii) base image provenance ###"
[ -f "$BASE" ] || { echo "FATAL: pinned base missing: $BASE" >&2; exit 97; }
GOT_BASE=$(sha256sum "$BASE" | awk '{print $1}')
echo "base sha256 = $GOT_BASE"
[ "$GOT_BASE" = "$BASE_SHA" ] || { echo "FATAL: base sha256 != $BASE_SHA" >&2; exit 97; }
echo "BASE OK — this is the image task3_geo/task4_geo/task5_probe were built from."

echo
echo "### (iii) stage the build context ###"
if [ -z "${ARMB_CKPT:-}" ]; then
    echo "FATAL: ARMB_CKPT is not set." >&2
    echo "Usage: ARMB_CKPT=<abs path to arm-B best.ckpt> sbatch cluster/slurm/build_t2_armB.slurm" >&2
    exit 94
fi
[ -f "$ARMB_CKPT" ] || { echo "FATAL: ARMB_CKPT not a readable file: $ARMB_CKPT" >&2; exit 94; }
cp "$ARMB_CKPT" "$B/model_task2armB.ckpt" || { echo "FATAL: could not stage ARMB_CKPT" >&2; exit 94; }
echo "  staged model_task2armB.ckpt from $ARMB_CKPT ($(stat -c%s "$B/model_task2armB.ckpt") bytes)"
echo "  sha256: $(sha256sum "$B/model_task2armB.ckpt" | awk '{print $1}')"

# Positive refusal for a non-v3 arm: the staged file is a FINETUNED HEAD, so it can never
# legitimately hash to the v3 pretrained stem. If it does, ARMB_CKPT was mis-set to the stem
# itself and the container would carry the forbidden v3 weights onto the Open track.
if [ -n "$OPEN_ARM" ]; then og_refuse_v3_digest "$B/model_task2armB.ckpt"; fi

for f in predict_base.py task2_armB_predict.py; do
    cp "$R/containers/$f" "$B/$f" || { echo "FATAL: missing $f in containers/" >&2; exit 97; }
    echo "  staged $f  ($(sha256sum "$B/$f" | awk '{print $1}' | cut -c1-16)…)"
done

echo
echo "### (iv) write the per-task .def ###"
cat > "$DEF" <<EOF
Bootstrap: localimage
From: $BASE

%files
    task2_armB_predict.py /app/predict.py
    predict_base.py       /app/predict_base.py
    model_task2armB.ckpt  /app/model.ckpt

%runscript
    exec python /app/predict.py "\$@"

%labels
    Task 2-armB-full-split-1mm-iso
    Arm ${OPEN_ARM:-v3}
    QuickTask 260807-uti
EOF

echo
echo "### (v) build ###"
( cd "$B" && apptainer build --fakeroot --arch amd64 "$D/$SIF_NAME" "$DEF" ) \
    2>&1 | tail -30
[ -f "$D/$SIF_NAME" ] || { echo "FATAL: build produced no image" >&2; exit 97; }
echo "built: $(sha256sum "$D/$SIF_NAME")"

echo
echo "### (vi) HARD GATE — G4 silent-partial-load audit (INLINE, direct redirect, no pipe) ###"
[ -f "$R/cluster/g4_silent_load_audit.py" ] || { echo "FATAL: missing $R/cluster/g4_silent_load_audit.py" >&2; exit 97; }
apptainer exec --bind "$R/cluster:/audit" "$D/$SIF_NAME" \
    python3 /audit/g4_silent_load_audit.py --task t2 --ckpt /app/model.ckpt \
    > "$D/g4_result.log" 2>&1
RC_G4=$?
cat "$D/g4_result.log"
echo "G4 rc=${RC_G4}"
if [ "$RC_G4" -ne 0 ]; then
    echo "FATAL: G4 gate FAILED — $SIF_NAME has a silent checkpoint-load defect. BUILD REJECTED." >&2
    exit 95
fi
grep -q "CLEAN" "$D/g4_result.log" || { echo "FATAL: G4 log does not contain CLEAN verdict" >&2; exit 95; }
echo "G4 gate PASSED (CLEAN)"

echo
echo "### (vii) --arch amd64 confirmation (informational — the build's own --arch flag is the real enforcement) ###"
apptainer inspect --json "$D/$SIF_NAME" 2>/dev/null | head -5 || true

echo
echo "### (viii) invariant guard — shipped .sif sha256 AFTER ###"
sha256sum $R/containers/*.sif > "$D/sif_after.txt"
if diff -q "$D/sif_before.txt" "$D/sif_after.txt" >/dev/null; then
    echo "INVARIANT OK: all 7 shipped .sif byte-identical."
else
    echo "FATAL: a shipped .sif CHANGED." >&2; diff "$D/sif_before.txt" "$D/sif_after.txt" >&2; exit 98
fi

echo
echo "### (viii-b) Open build guard — Methods TEST lineup intact AFTER ###"
og_assert_methods_intact after

echo
echo "### (ix) FINAL $SIF_NAME sha256 ###"
echo "TASK2_ARMB_SIF_SHA256=$(sha256sum "$D/$SIF_NAME" | awk '{print $1}')"

date -u
echo "### BUILD + G4 + invariants PASSED. ###"
echo "### NOT submittable yet: the equivalence gate + official validator + timing are separate ###"
echo "### (v3/Methods: t2_armB_gates.slurm; Open/cxxmodal: t2_armB_cxxmodal_gates.slurm).       ###"
