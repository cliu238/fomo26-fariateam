#!/bin/bash
#SBATCH --job-name=t4-kfold5mirror-build
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t4-kfold5mirror-build-%j.out
# =============================================================================
# build_task4_kfold5_mirror.slurm -- an earlier task
#
# Builds task4_kfold5_mirror.sif = ONE k-fold checkpoint (fold 5 best.ckpt, the RANK-1 lead
# member of the SCORED task4_kfold3.sif, baked there as /app/model_fold0.ckpt) + the SCORED
# task4_geo.sif's OWN /app/predict.py (single-model wrapper, 0.5 mm conform) + /app/predict_base.py
# byte-identical to an earlier plan's M1 mirror overlay (sha cd8a1389...) derived from task4_geo.sif's
# OWN baked module (sha 6e0340b8...) -- NEVER from repo HEAD -- from the digest-pinned base
# 6942dabf... that every scored candidate since 08-02 was built from.
#
# WHAT IS PROVEN INLINE (each with its own exit code):
#   * fold-5 ckpt resolved by DIRECT PRESERVED PATH (never detect_id) and its identity as the
#     kfold3 image's lead member: sha256(preserved file) == sha256(kfold3 /app/model_fold0.ckpt)
#     (exit 96 on mismatch, 90 if missing/implausible)
#   * overlay derivation sha-locked to M1 (task4_kfold5_mirror_gates.py derive: baked sha ==
#     M1's, derived sha == M1's; exit 92) AND cmp'd byte-for-byte against the on-disk M1 overlay
#     (exit 91)
#   * G-prov: baked /app/model.ckpt, /app/predict.py, /app/predict_base.py sha256 vs their
#     pre-stage hashes / M1's recorded mirror sha (exit 96)
#   * G-load: g4_silent_load_audit.py --task t4 against /app/model.ckpt INSIDE the image, rc
#     captured DIRECTLY, VERDICT parsed from the JSON (exit 95 unless CLEAN)
#   * G-invariant: all shipped $R/containers/*.sif + canonical_sha256.txt byte-identical before
#     and after (exit 98). Writes ONLY under $R/t4kfold5mirror_build/.
# NOT submittable from here: G-equiv / G-timing / official validator are the separate GPU job
# (task4_kfold5_mirror_gates.slurm).
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
D=$R/t4kfold5mirror_build
B=$D/ctx
BASE=$R/geo_build/fomo26_base_pinned.sif
BASE_SHA=6942dabf7854ce3ce5da0351b78b70410807c37132b0c74f91ed85fa9c010afa
GEO_SIF=$R/geo_build/task4_geo.sif
GEO_SHA=8a6986f75dc171e94842e33c9bdca7688bff3f5dd88b54b6d5826d69555f1c36
KFOLD3_SIF=$R/t4kfold3_build/task4_kfold3.sif
KFOLD3_SHA=83c4b0d1fe3d03412d058462d7343b385f970c863208108c0e23f6e5db208bc1
CKPT=$R/cluster/kfold_cv/results_multiarm_ckpts/v3__SEG010_FOMO26_TrigeminalNeuralgia_fold5_best.ckpt
M1_JSON=$R/cluster/t4_incontainer_mirror_timing_result.json
M1_OVERLAY=$R/t4_mirror_probe/predict_base_mirror.py
GATES_PY=$R/cluster/task4_kfold5_mirror_gates.py
OUT_SIF=$D/task4_kfold5_mirror.sif
mkdir -p "$D" "$B"
hostname; date -u
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
module purge
module load python/3.11.9
source $R/fomo_env/bin/activate
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
export PYTHONDONTWRITEBYTECODE=1

echo "### (i) invariant guard -- shipped .sif + canonical_sha256.txt sha256 BEFORE ###"
sha256sum $R/containers/*.sif $R/containers/canonical_sha256.txt | tee "$D/sif_before.txt"
df -h /scratch | tail -1

echo
echo "### (ii) base image provenance ###"
[ -f "$BASE" ] || { echo "FATAL: pinned base missing: $BASE" >&2; exit 97; }
GOT_BASE=$(sha256sum "$BASE" | awk '{print $1}')
echo "base sha256 = $GOT_BASE"
[ "$GOT_BASE" = "$BASE_SHA" ] || { echo "FATAL: base sha256 != $BASE_SHA" >&2; exit 97; }
echo "BASE OK"

echo
echo "### (iii) task4_geo.sif (the SCORED 9774628 artifact) identity ###"
[ -f "$GEO_SIF" ] || { echo "FATAL: geo image missing: $GEO_SIF" >&2; exit 93; }
GOT_GEO=$(sha256sum "$GEO_SIF" | awk '{print $1}')
echo "geo sha256 = $GOT_GEO"
[ "$GOT_GEO" = "$GEO_SHA" ] || { echo "FATAL: task4_geo.sif sha256 != $GEO_SHA" >&2; exit 93; }
echo "GEO OK"

echo
echo "### (iv) task4_kfold3.sif (the SCORED 9775071 artifact) identity ###"
[ -f "$KFOLD3_SIF" ] || { echo "FATAL: kfold3 image missing: $KFOLD3_SIF" >&2; exit 93; }
GOT_KF3=$(sha256sum "$KFOLD3_SIF" | awk '{print $1}')
echo "kfold3 sha256 = $GOT_KF3"
[ "$GOT_KF3" = "$KFOLD3_SHA" ] || { echo "FATAL: task4_kfold3.sif sha256 != $KFOLD3_SHA" >&2; exit 93; }
echo "KFOLD3 OK"

echo
echo "### (v) fold-5 checkpoint by DIRECT PRESERVED PATH (never detect_id) + lead-member identity ###"
[ -f "$CKPT" ] || { echo "FATAL: preserved fold-5 ckpt missing: $CKPT" >&2; exit 90; }
CKPT_SIZE=$(stat -c%s "$CKPT")
[ "$CKPT_SIZE" -gt 1000000000 ] || { echo "FATAL: fold-5 ckpt implausibly small (${CKPT_SIZE} B)" >&2; exit 90; }
CKPT_SHA=$(sha256sum "$CKPT" | awk '{print $1}')
echo "fold5 ckpt size=${CKPT_SIZE} sha256=${CKPT_SHA}"
LEAD_SHA=$(apptainer exec "$KFOLD3_SIF" sha256sum /app/model_fold0.ckpt | awk '{print $1}')
echo "kfold3 /app/model_fold0.ckpt sha256=${LEAD_SHA}"
[ -n "$LEAD_SHA" ] && [ "$LEAD_SHA" = "$CKPT_SHA" ] || { echo "FATAL: the fold-5 file is not the lead member of the shipped kfold3 image" >&2; exit 96; }
cp "$CKPT" "$B/model.ckpt" || { echo "FATAL: could not stage the fold-5 ckpt" >&2; exit 89; }
STAGED_CKPT_SHA=$(sha256sum "$B/model.ckpt" | awk '{print $1}')
[ "$STAGED_CKPT_SHA" = "$CKPT_SHA" ] || { echo "FATAL: staged ckpt sha256 != source" >&2; exit 89; }
echo "fold-5 ckpt staged; identity vs kfold3 lead member OK"

echo
echo "### (vi) extract /app/predict.py + baked /app/predict_base.py from task4_geo.sif ###"
apptainer exec "$GEO_SIF" cat /app/predict.py > "$B/task4_predict.py" || { echo "FATAL: could not extract /app/predict.py" >&2; exit 94; }
grep -q -- "--t2" "$B/task4_predict.py" || { echo "FATAL: extracted predict.py lacks the --t2 flag" >&2; exit 94; }
apptainer exec "$GEO_SIF" cat /app/predict_base.py > "$B/predict_base_baked_geo.py" || { echo "FATAL: could not extract baked predict_base.py" >&2; exit 94; }
PRED_SHA=$(sha256sum "$B/task4_predict.py" | awk '{print $1}')
BAKED_SHA=$(sha256sum "$B/predict_base_baked_geo.py" | awk '{print $1}')
echo "predict.py sha256=${PRED_SHA}"
echo "baked predict_base.py sha256=${BAKED_SHA}"

echo
echo "### (vii) sha-locked overlay derivation (from the BAKED geo text, never HEAD) + cmp vs the M1 file ###"
[ -f "$GATES_PY" ] || { echo "FATAL: missing $GATES_PY" >&2; exit 92; }
[ -f "$M1_JSON" ] || { echo "FATAL: missing $M1_JSON" >&2; exit 92; }
[ -f "$M1_OVERLAY" ] || { echo "FATAL: missing M1 overlay $M1_OVERLAY" >&2; exit 91; }
python3 "$GATES_PY" derive --baked-text "$B/predict_base_baked_geo.py" --out "$B/predict_base.py" --m1-json "$M1_JSON"
RC_DERIVE=$?
[ "$RC_DERIVE" -eq 0 ] || { echo "FATAL: derive rc=${RC_DERIVE}" >&2; exit 92; }
cmp -s "$B/predict_base.py" "$M1_OVERLAY" || { echo "FATAL: derived overlay is NOT byte-identical to the M1 overlay $M1_OVERLAY" >&2; exit 91; }
PB_SHA=$(sha256sum "$B/predict_base.py" | awk '{print $1}')
M1_MIRROR_SHA=$(python3 -c "import json;print(json.load(open('$M1_JSON'))['predict_base_mirror_sha256'])")
[ "$PB_SHA" = "$M1_MIRROR_SHA" ] || { echo "FATAL: staged predict_base.py sha ${PB_SHA} != M1 mirror sha ${M1_MIRROR_SHA}" >&2; exit 91; }
echo "overlay OK: staged predict_base.py == M1 overlay (sha256 ${PB_SHA})"

echo
echo "### (viii) write the .def ###"
cat > "$B/task4_kfold5_mirror.def" <<EOF
Bootstrap: localimage
From: $BASE

%files
    model.ckpt        /app/model.ckpt
    predict_base.py   /app/predict_base.py
    task4_predict.py  /app/predict.py

%runscript
    exec python /app/predict.py "\$@"

%labels
    Task 4-kfold5-single-mirror8
    Head kfold-fold5-best (lead member of task4_kfold3.sif 9775071)
    Wrapper task4_geo.sif-9774628
    Quick 260815-bc6
EOF
cat "$B/task4_kfold5_mirror.def"

echo
echo "### (ix) build ###"
rm -f "$OUT_SIF"
( cd "$B" && apptainer build --fakeroot --arch amd64 "$OUT_SIF" "$B/task4_kfold5_mirror.def" ) 2>&1 | tail -40
[ -f "$OUT_SIF" ] || { echo "FATAL: build produced no image" >&2; exit 97; }
SIF_SHA=$(sha256sum "$OUT_SIF" | awk '{print $1}')
SIF_BYTES=$(stat -c%s "$OUT_SIF")
echo "built: ${SIF_SHA}  ${SIF_BYTES} bytes"

echo
echo "### (x) HARD GATE -- G-prov ###"
PROV_FAIL=0
B_MODEL=$(apptainer exec "$OUT_SIF" sha256sum /app/model.ckpt | awk '{print $1}')
B_PRED=$(apptainer exec "$OUT_SIF" sha256sum /app/predict.py | awk '{print $1}')
B_PB=$(apptainer exec "$OUT_SIF" sha256sum /app/predict_base.py | awk '{print $1}')
echo "  baked /app/model.ckpt        ${B_MODEL}  (expect ${CKPT_SHA})"
echo "  baked /app/predict.py        ${B_PRED}  (expect ${PRED_SHA})"
echo "  baked /app/predict_base.py   ${B_PB}  (expect ${M1_MIRROR_SHA})"
[ "$B_MODEL" = "$CKPT_SHA" ] || { echo "FATAL: baked model.ckpt sha MISMATCH" >&2; PROV_FAIL=1; }
[ "$B_PRED" = "$PRED_SHA" ] || { echo "FATAL: baked predict.py sha MISMATCH" >&2; PROV_FAIL=1; }
[ "$B_PB" = "$M1_MIRROR_SHA" ] || { echo "FATAL: baked predict_base.py sha MISMATCH vs M1 mirror sha" >&2; PROV_FAIL=1; }
[ "$PROV_FAIL" -eq 0 ] || { echo "FATAL: G-prov FAILED -- BUILD REJECTED" >&2; exit 96; }
echo "G-prov OK"

echo
echo "### (xi) HARD GATE -- G-load (g4_silent_load_audit.py --task t4 INSIDE the image) ###"
[ -f "$R/cluster/g4_silent_load_audit.py" ] || { echo "FATAL: missing g4_silent_load_audit.py" >&2; exit 95; }
apptainer exec --bind "$R/cluster:/audit" "$OUT_SIF" \
    python3 /audit/g4_silent_load_audit.py --task t4 --ckpt /app/model.ckpt > "$D/g4_result.json" 2> "$D/g4_stderr.log"
RC_G4=$?
echo "  G4 rc=${RC_G4}"
tail -3 "$D/g4_result.json"
[ "$RC_G4" -eq 0 ] || { echo "FATAL: G-load rc=${RC_G4} -- see $D/g4_stderr.log" >&2; exit 95; }
G4_VERDICT=$(python3 - "$D/g4_result.json" <<'PYEOF'
import json, sys
t = open(sys.argv[1]).read()
s, e = t.index("{"), t.rindex("}")
print(json.loads(t[s:e + 1])["VERDICT"])
PYEOF
)
echo "  G4 VERDICT=${G4_VERDICT}"
[ "$G4_VERDICT" = "CLEAN" ] || { echo "FATAL: G-load VERDICT ${G4_VERDICT} != CLEAN -- BUILD REJECTED" >&2; exit 95; }
echo "G-load OK (CLEAN)"

echo
echo "### (xii) invariant guard -- shipped .sif + canonical_sha256.txt sha256 AFTER ###"
sha256sum $R/containers/*.sif $R/containers/canonical_sha256.txt > "$D/sif_after.txt"
if diff -q "$D/sif_before.txt" "$D/sif_after.txt" >/dev/null; then
    echo "INVARIANT OK: all shipped .sif + canonical_sha256.txt byte-identical."
else
    echo "FATAL: a shipped .sif or canonical_sha256.txt CHANGED." >&2; diff "$D/sif_before.txt" "$D/sif_after.txt" >&2; exit 98
fi

echo
echo "### (xiii) build_status.json ###"
python3 - <<PYEOF
import json
json.dump({
    "quick_task": "260815-bc6",
    "sif_path": "$OUT_SIF", "sif_sha256": "$SIF_SHA", "sif_bytes": int("$SIF_BYTES"),
    "model_sha256": "$CKPT_SHA", "kfold3_lead_member_sha256": "$LEAD_SHA",
    "fold5_ckpt_path": "$CKPT", "fold5_ckpt_bytes": int("$CKPT_SIZE"),
    "predict_sha256": "$PRED_SHA", "predict_base_sha256": "$PB_SHA",
    "predict_base_baked_geo_sha256": "$BAKED_SHA",
    "base_sha256": "$GOT_BASE", "geo_sha256": "$GOT_GEO", "kfold3_sha256": "$GOT_KF3",
    "g4_verdict": "$G4_VERDICT", "invariant_ok": True, "job_id": "${SLURM_JOB_ID:-}",
}, open("$D/build_status.json", "w"), indent=1)
PYEOF
cat "$D/build_status.json"
echo "TASK4_KFOLD5_MIRROR_SIF_SHA256=${SIF_SHA}"
date -u
echo "### BUILD + G-prov (triple ckpt identity) + G-load + G-invariant + overlay identity PASSED. ###"
echo "### NOT submittable yet: G-equiv / G-timing / official validator run in task4_kfold5_mirror_gates.slurm. ###"
