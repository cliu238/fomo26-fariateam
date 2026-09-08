#!/bin/bash
#SBATCH --job-name=t3-geo-cxxmodal-build
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --exclude=n06,n07,n08,n09,n13,n14,l06
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/build-t3geo-cxxmodal-%j.out
# =============================================================================
# build_t3_geo_cxxmodal.slurm — build the T3 OPEN-TRACK candidate
# (task3_geo_cxxmodal.sif), then gate it inline with G-prov + G-load + a live
# conform assertion before anything else runs. An earlier plan, Task 2.
#
# WHAT THIS SHIPS
#   /app/model.ckpt      = ONE cxxmodal T3 head, chosen by the PRE-REGISTERED
#                          MEAN_PROXIMITY rule and read AT RUN TIME out of
#                          cluster/open_track/t3_head_selection_20260816.json.
#                          Never hand-transcribed here: a build script that
#                          hardcodes the winner can silently disagree with the
#                          record that justified it.
#   /app/predict.py      = containers/task3_predict.py, UNMODIFIED
#   /app/predict_base.py = containers/predict_base.py, UNMODIFIED
#                          (T3_TRAINED_SPACING = 1.0 mm iso is already correct;
#                           this container is a stem swap, not a code change)
#
# SHAPE: a SINGLE head + the 1.0 mm conform — the same shape as the shipped
# Methods task3_geo.sif. Not an ensemble.
#
# BUILT FROM the digest-pinned base geo_build/fomo26_base_pinned.sif, READ ONLY.
# build_geo_fix.slurm is deliberately NOT reused: that script REBUILDS the base
# (whose digest every other build asserts) and emits two artifacts.
#
# SAFETY — why every one of these exists
#   * writes ONLY under $R/t3geo_cxxmodal_build/. The six shipped Methods TEST
#     .sif each sit at exactly the default output path of their own build script
#     and the TEST queues are TOTAL/1 with every attempt consumed, so an
#     overwrite is UNRECOVERABLE. og_refuse_collision (78) +
#     og_assert_methods_intact before/after (79) close that.
#   * og_verify_stem (77): asparagus pretrain writes filename="last" and
#     overwrites in place, so a resumed run_id=429236 would void the stem pin at
#     any moment. Re-verified at EVERY build, not once at phase start.
#   * og_refuse_v3_digest (76): the v3 stem must appear NOWHERE in an Open
#     container — the organizers forbid the same foundation model on both TEST
#     tracks and the whole Methods lineup is that one stem.
#   * HARD GATE G-prov (96): the BAKED /app/model.ckpt digest equals the
#     pre-stage hash, and equals the digest in the selection record.
#   * HARD GATE G-load (95): g4_silent_load_audit.py --task t3, run INLINE with
#     $? captured directly. Never piped through tee/grep — a pipeline's exit
#     status is the LAST command's, which silently swallows a refusal.
#   * HARD GATE conform (93): the container's own predict_base reports the
#     1.0 mm conform and EXITS NON-ZERO if it does not. An echo is not a gate.
#
# NOTE ON COST: og_assert_methods_intact hashes ~54 GB (six ~9 GB images) per
# call, twice here. That is most of this job's wall time and is the price of the
# only check that can catch an overwrite.
#
# USAGE (defaults are correct; every var is overridable)
#     sbatch cluster/slurm/build_t3_geo_cxxmodal.slurm
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26

OPEN_ARM="${OPEN_ARM:-cxxmodal}"
OUT_DIR="${OUT_DIR:-$R/t3geo_cxxmodal_build}"
SIF_NAME="${SIF_NAME:-task3_geo_cxxmodal.sif}"
SELECTION_JSON="${SELECTION_JSON:-$R/cluster/open_track/t3_head_selection_20260816.json}"
GUARD="${GUARD:-$R/cluster/open_track/open_build_guard.sh}"
BASE="${BASE:-$R/geo_build/fomo26_base_pinned.sif}"
BASE_SHA="${BASE_SHA:-6942dabf7854ce3ce5da0351b78b70410807c37132b0c74f91ed85fa9c010afa}"

D="$OUT_DIR"
B="$D/ctx"
SIF="$D/$SIF_NAME"
mkdir -p "$D" "$B" || { echo "FATAL: cannot create $D / $B" >&2; exit 94; }
hostname; date -u
echo "OPEN_ARM=$OPEN_ARM  OUT_DIR=$OUT_DIR  SIF_NAME=$SIF_NAME"
module purge
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

echo
echo "### (0) source the Open build guard ###"
# Sourcing a MISSING file under `set -uo pipefail` (no -e) only warns, and the og_* calls
# would then fail with rc 127 rather than refusing loudly. Assert first.
[ -f "$GUARD" ] || { echo "FATAL: open build guard not found: $GUARD" >&2; exit 94; }
# shellcheck disable=SC1090
source "$GUARD"
og_load_pins

echo
echo "### (i) og_verify_stem — the cxxmodal 429236 pin still holds ###"
og_verify_stem

echo
echo "### (ii) og_refuse_collision — the output path is not a shipped Methods artifact ###"
og_refuse_collision "$OUT_DIR" "$SIF_NAME"

echo
echo "### (iii) og_assert_methods_intact BEFORE (hashes ~54 GB) ###"
og_assert_methods_intact before

echo
echo "### (iv) invariant guard — containers/*.sif sha256 BEFORE ###"
sha256sum $R/containers/*.sif > "$D/sif_before.txt" || { echo "FATAL: cannot hash containers/*.sif" >&2; exit 94; }
cat "$D/sif_before.txt"
df -h /scratch | tail -1

echo
echo "### (v) base image provenance (READ ONLY — this script never rebuilds the base) ###"
[ -f "$BASE" ] || { echo "FATAL: pinned base missing: $BASE" >&2; exit 97; }
GOT_BASE=$(sha256sum "$BASE" | awk '{print $1}')
echo "base sha256 = $GOT_BASE"
[ "$GOT_BASE" = "$BASE_SHA" ] || { echo "FATAL: base sha256 != $BASE_SHA" >&2; exit 97; }
echo "BASE OK — the image task3_geo/task4_geo/task5_probe/task2_armB were built from."

echo
echo "### (vi) resolve the selected head FROM THE SELECTION RECORD (never hardcoded) ###"
[ -f "$SELECTION_JSON" ] || { echo "FATAL: selection record missing: $SELECTION_JSON" >&2; exit 94; }
SEL=$(python3 - "$SELECTION_JSON" <<'PYEOF'
import json, shlex, sys
with open(sys.argv[1]) as fh:
    d = json.load(fh)
# Fail CLOSED on a record that did not itself pass. A record whose mapping was never verified,
# or that was written under a different rule, cannot justify what gets baked into the image.
if d.get("schema") != "t3_head_selection/1":
    sys.stderr.write("selection record schema is %r\n" % (d.get("schema"),)); sys.exit(1)
if d.get("rule") != "MEAN_PROXIMITY":
    sys.stderr.write("selection record rule is %r, expected MEAN_PROXIMITY\n" % (d.get("rule"),)); sys.exit(1)
if d.get("mapping_verification") != "PASS":
    sys.stderr.write("selection record mapping_verification is %r, expected PASS\n"
                     % (d.get("mapping_verification"),)); sys.exit(1)
s = d["selected"]
for k in ("best_ckpt", "sha256", "seed", "ft_run_id", "size_bytes"):
    if s.get(k) in (None, ""):
        sys.stderr.write("selection record selected.%s is missing\n" % k); sys.exit(1)
if not s.get("stem_path_token_present"):
    sys.stderr.write("selected head's path lacks the cxxmodal stem token\n"); sys.exit(1)
# shlex.quote so an `eval` of these lines cannot be reinterpreted by the shell. The run-dir
# path is a Hydra override_dirname carrying '=' and ',' and could in principle carry worse.
print("SEL_CKPT=%s" % shlex.quote(str(s["best_ckpt"])))
print("SEL_SHA=%s" % shlex.quote(str(s["sha256"])))
print("SEL_SEED=%s" % shlex.quote(str(s["seed"])))
print("SEL_RUN=%s" % shlex.quote(str(s["ft_run_id"])))
print("SEL_SIZE=%s" % shlex.quote(str(s["size_bytes"])))
PYEOF
)
RC_SEL=$?
[ "$RC_SEL" -eq 0 ] || { echo "FATAL: selection record rejected (rc=$RC_SEL)" >&2; exit 94; }
eval "$SEL"
echo "  selected seed=$SEL_SEED  ft_run_id=$SEL_RUN  size=$SEL_SIZE"
echo "  best_ckpt=$SEL_CKPT"
echo "  record sha256=$SEL_SHA"
[ -f "$SEL_CKPT" ] || { echo "FATAL: selected best.ckpt not readable: $SEL_CKPT" >&2; exit 94; }

echo
echo "### (vii) stage the build context ###"
cp "$SEL_CKPT" "$B/model_t3_cxxmodal.ckpt" || { echo "FATAL: could not stage the selected head" >&2; exit 94; }
STAGED_SHA=$(sha256sum "$B/model_t3_cxxmodal.ckpt" | awk '{print $1}')
STAGED_SIZE=$(stat -c%s "$B/model_t3_cxxmodal.ckpt")
echo "  staged model_t3_cxxmodal.ckpt  size=$STAGED_SIZE  sha256=$STAGED_SHA"
[ "$STAGED_SHA" = "$SEL_SHA" ] || {
    echo "FATAL: staged checkpoint sha256 $STAGED_SHA != selection record $SEL_SHA" >&2
    echo "       The head on disk is not the head the pre-registered rule chose." >&2
    exit 96; }
[ "$STAGED_SIZE" = "$SEL_SIZE" ] || { echo "FATAL: staged size $STAGED_SIZE != $SEL_SIZE" >&2; exit 96; }

echo
echo "### (viii) og_refuse_v3_digest + og_refuse_forbidden_digest on the staged head ###"
og_refuse_v3_digest "$B/model_t3_cxxmodal.ckpt"
og_refuse_forbidden_digest "$B/model_t3_cxxmodal.ckpt"

echo
echo "### (ix) stage the wrapper UNMODIFIED ###"
for f in predict_base.py task3_predict.py; do
    cp "$R/containers/$f" "$B/$f" || { echo "FATAL: missing $f in containers/" >&2; exit 97; }
    echo "  staged $f  sha256=$(sha256sum "$B/$f" | awk '{print $1}')"
done
PB_SHA=$(sha256sum "$B/predict_base.py" | awk '{print $1}')
PY_SHA=$(sha256sum "$B/task3_predict.py" | awk '{print $1}')

echo
echo "### (x) write the per-task .def ###"
cat > "$B/task3_geo_cxxmodal.def" <<EOF
Bootstrap: localimage
From: $BASE

%files
    task3_predict.py       /app/predict.py
    predict_base.py        /app/predict_base.py
    model_t3_cxxmodal.ckpt /app/model.ckpt

%runscript
    exec python /app/predict.py "\$@"

%labels
    Task 3-open-cxxmodal-single-head-1mm-conform
    Track Open
    Arm $OPEN_ARM
    StemRunId 429236
    HeadSeed $SEL_SEED
    HeadRunId $SEL_RUN
    Phase 19-04
EOF
cat "$B/task3_geo_cxxmodal.def"

echo
echo "### (xi) build ###"
rm -f "$SIF"
( cd "$B" && apptainer build --fakeroot --arch amd64 "$SIF" "$B/task3_geo_cxxmodal.def" ) \
    > "$D/build.log" 2>&1
RC_BUILD=$?
tail -30 "$D/build.log"
echo "apptainer build rc=$RC_BUILD"
[ "$RC_BUILD" -eq 0 ] || { echo "FATAL: apptainer build failed" >&2; exit 97; }
[ -f "$SIF" ] || { echo "FATAL: build produced no image at $SIF" >&2; exit 97; }
echo "built: $(sha256sum "$SIF")  ($(stat -c%s "$SIF") bytes)"

echo
echo "### (xii) HARD GATE G-prov — the BAKED /app files are the ones we staged ###"
BAKED_CKPT=$(apptainer exec "$SIF" sha256sum /app/model.ckpt | awk '{print $1}')
BAKED_PB=$(apptainer exec "$SIF" sha256sum /app/predict_base.py | awk '{print $1}')
BAKED_PY=$(apptainer exec "$SIF" sha256sum /app/predict.py | awk '{print $1}')
echo "  /app/model.ckpt      $BAKED_CKPT"
echo "  /app/predict_base.py $BAKED_PB"
echo "  /app/predict.py      $BAKED_PY"
GPROV_BAD=0
[ "$BAKED_CKPT" = "$STAGED_SHA" ] || { echo "FATAL(G-prov): baked model.ckpt != staged $STAGED_SHA" >&2; GPROV_BAD=1; }
[ "$BAKED_PB" = "$PB_SHA" ] || { echo "FATAL(G-prov): baked predict_base.py != staged $PB_SHA" >&2; GPROV_BAD=1; }
[ "$BAKED_PY" = "$PY_SHA" ] || { echo "FATAL(G-prov): baked predict.py != staged $PY_SHA" >&2; GPROV_BAD=1; }
[ "$GPROV_BAD" -eq 0 ] || exit 96
echo "G-prov PASSED — the image carries exactly the staged bytes."

echo
echo "### (xiii) HARD GATE G-load — g4 silent-partial-load audit (INLINE, direct \$?, no pipe) ###"
# --task t3 is an EXISTING registered TASK_SPEC row ("cls_reg", 1, 1, "full") — the REGR002
# resenc_unet_b_clsreg SCALAR head, output_channels=1, exactly what task3_predict.py builds.
# No new token had to be added.
[ -f "$R/cluster/g4_silent_load_audit.py" ] || { echo "FATAL: missing g4_silent_load_audit.py" >&2; exit 97; }
apptainer exec --bind "$R/cluster:/audit" "$SIF" \
    python3 /audit/g4_silent_load_audit.py --task t3 --ckpt /app/model.ckpt \
    > "$D/g4_result.log" 2>&1
RC_G4=$?
cat "$D/g4_result.log"
echo "G-load rc=${RC_G4}"
[ "$RC_G4" -eq 0 ] || { echo "FATAL: G-load FAILED — silent checkpoint-load defect. BUILD REJECTED." >&2; exit 95; }
grep -q "CLEAN" "$D/g4_result.log" || { echo "FATAL: G-load log carries no CLEAN verdict" >&2; exit 95; }
echo "G-load PASSED (CLEAN, rc 0)."

echo
echo "### (xiv) HARD GATE conform — the 1.0 mm conform is LIVE inside the image ###"
# The in-container python asserts and EXITS NON-ZERO itself, so the rc below is the gate.
# Printing the value and eyeballing it is not a gate.
apptainer exec "$SIF" python -c "
import sys
sys.path.insert(0, '/app')
import predict_base as p
s = tuple(float(x) for x in p.T3_TRAINED_SPACING)
print('T3_TRAINED_SPACING=%r' % (s,))
print('T4_TRAINED_SPACING=%r' % (tuple(float(x) for x in p.T4_TRAINED_SPACING),))
sys.exit(0 if s == (1.0, 1.0, 1.0) else 93)
" > "$D/conform.log" 2>&1
RC_CONFORM=$?
cat "$D/conform.log"
echo "conform gate rc=${RC_CONFORM}"
[ "$RC_CONFORM" -eq 0 ] || { echo "FATAL: the 1.0 mm T3 conform is NOT live in the image." >&2; exit 93; }
echo "conform gate PASSED (T3 -> 1.0 mm iso)."

echo
echo "### (xv) arch confirmation (informational — --arch amd64 on the build is the enforcement) ###"
echo "  uname -m inside: $(apptainer exec "$SIF" uname -m)"
echo "  --help line 1  : $(apptainer run "$SIF" --help 2>&1 | head -1)"

echo
echo "### (xvi) invariant guard — containers/*.sif sha256 AFTER ###"
sha256sum $R/containers/*.sif > "$D/sif_after.txt"
if diff -q "$D/sif_before.txt" "$D/sif_after.txt" >/dev/null; then
    echo "INVARIANT OK: every containers/*.sif byte-identical."
else
    echo "FATAL: a containers/*.sif CHANGED." >&2; diff "$D/sif_before.txt" "$D/sif_after.txt" >&2; exit 98
fi

echo
echo "### (xvii) og_assert_methods_intact AFTER (hashes ~54 GB) ###"
og_assert_methods_intact after

echo
echo "### (xviii) FINAL ###"
echo "T3_GEO_CXXMODAL_HEAD_SEED=$SEL_SEED"
echo "T3_GEO_CXXMODAL_HEAD_RUNID=$SEL_RUN"
echo "T3_GEO_CXXMODAL_CKPT_SHA256=$BAKED_CKPT"
echo "T3_GEO_CXXMODAL_SIF_BYTES=$(stat -c%s "$SIF")"
echo "T3_GEO_CXXMODAL_SIF_SHA256=$(sha256sum "$SIF" | awk '{print $1}')"
date -u
echo "### BUILD + G-prov + G-load + conform + both intactness receipts PASSED. ###"
echo "### NOT submittable yet: G-equiv, G-timing/contract and the official validator are"
echo "### a separate job (cluster/slurm/t3_geo_cxxmodal_gates.slurm). ###"
