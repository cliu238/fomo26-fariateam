#!/bin/bash
#SBATCH --job-name=t4-geomirror-build
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t4-geomirror-build-%j.out
# =============================================================================
# build_task4_geo_mirror.slurm -- an earlier task (owner-directed 2026-08-15).
#
# Build task4_geo_mirror.sif = the SCORED task4_geo.sif (submission 9774628, Methods-T4 VAL
# attempt 2, sha 8a6986f7...1c36 -- 0.3889/0.6185 on the corrected board, our best Methods
# result) with ONE change: /app/predict_base.py becomes an earlier plan's M1 mirror-TTA overlay
# (sha cd8a1389...), which was derived from the geo container's OWN BAKED module (sha
# 6e0340b8...) -- NEVER from repo HEAD (commit fce124e drifted HEAD after the Aug-2 build).
#
# WHAT THIS SHIPS
#   /app/model.ckpt        = EXTRACTED from task4_geo.sif (run_id 690109 head, v3=89708 stem)
#   /app/predict.py        = EXTRACTED from task4_geo.sif (task4_predict.py, 0.5 mm conform opt-in)
#   /app/predict_base.py   = derived HERE from the extracted baked module by
#                            cluster/task4_geo_mirror_gates.py derive, which REFUSES unless
#                            sha(baked) == M1.predict_base_baked_sha256 and
#                            sha(derived) == M1.predict_base_mirror_sha256, and is then `cmp`'d
#                            byte-for-byte against the on-disk M1 overlay
#                            ($R/t4_mirror_probe/predict_base_mirror.py) that job 2044695 timed
#                            (96.19 s worst on H100 NVL) and that the marker proofs validated.
#
# BUILT FROM the same digest-pinned base (6942dabf...) task3_geo/task4_geo/task5_probe/
# task2_armB/task1_ensD/task4_ens3/task4_kfold3/task6_centred were built from and that the
# organizers scored successfully.
#
# SAFETY
#   * writes ONLY under $R/t4geomirror_build/. NEVER touches $R/containers/*.sif.
#   * G-invariant: all 8 images under $R/containers/*.sif + canonical_sha256.txt byte-identical
#     before AND after (exit 98).
#   * base sha256 == pinned (97); geo image sha256 == the scored 9774628 artifact (93).
#   * overlay derive rc != 0 -> 92; cmp against the M1 file fails -> 91.
#   * G-prov (baked ckpt / predict.py / predict_base.py sha256 inside the new image) -> 96.
#   * G-load (g4_silent_load_audit.py --task t4, DIRECT rc capture + JSON VERDICT parse) -> 95.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
D=$R/t4geomirror_build
B=$D/ctx
BASE=$R/geo_build/fomo26_base_pinned.sif
BASE_SHA=6942dabf7854ce3ce5da0351b78b70410807c37132b0c74f91ed85fa9c010afa
GEO_SIF=$R/geo_build/task4_geo.sif
GEO_SHA=8a6986f75dc171e94842e33c9bdca7688bff3f5dd88b54b6d5826d69555f1c36
M1_JSON=$R/cluster/t4_incontainer_mirror_timing_result.json
M1_OVERLAY=$R/t4_mirror_probe/predict_base_mirror.py
GATES_PY=$R/cluster/task4_geo_mirror_gates.py
mkdir -p "$D" "$B" "$R/logs"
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
echo "### (iii) geo image provenance -- must be the SCORED 9774628 artifact ###"
[ -f "$GEO_SIF" ] || { echo "FATAL: geo image missing: $GEO_SIF" >&2; exit 93; }
GOT_GEO=$(sha256sum "$GEO_SIF" | awk '{print $1}')
echo "geo sha256 = $GOT_GEO"
[ "$GOT_GEO" = "$GEO_SHA" ] || { echo "FATAL: geo sha256 != $GEO_SHA (not the scored artifact)" >&2; exit 93; }
echo "GEO OK"
[ -f "$M1_JSON" ] || { echo "FATAL: M1 JSON missing: $M1_JSON" >&2; exit 97; }
[ -f "$M1_OVERLAY" ] || { echo "FATAL: M1 overlay missing: $M1_OVERLAY" >&2; exit 97; }
[ -f "$GATES_PY" ] || { echo "FATAL: gates script missing: $GATES_PY" >&2; exit 97; }

echo
echo "### (iv) extract /app/model.ckpt, /app/predict.py, /app/predict_base.py FROM task4_geo.sif ###"
rm -f "$B/model.ckpt" "$B/task4_predict.py" "$B/predict_base_baked_geo.py" "$B/predict_base.py"
apptainer exec "$GEO_SIF" cat /app/model.ckpt > "$B/model.ckpt" || { echo "FATAL: could not extract /app/model.ckpt" >&2; exit 94; }
CKPT_SIZE=$(stat -c%s "$B/model.ckpt")
[ "$CKPT_SIZE" -gt 1000000000 ] || { echo "FATAL: extracted model.ckpt implausibly small (${CKPT_SIZE} bytes)" >&2; exit 94; }
MODEL_SHA=$(sha256sum "$B/model.ckpt" | awk '{print $1}')
echo "  model.ckpt      size=${CKPT_SIZE} sha256=${MODEL_SHA}"
apptainer exec "$GEO_SIF" cat /app/predict.py > "$B/task4_predict.py" || { echo "FATAL: could not extract /app/predict.py" >&2; exit 94; }
PREDICT_SHA=$(sha256sum "$B/task4_predict.py" | awk '{print $1}')
echo "  predict.py      size=$(stat -c%s "$B/task4_predict.py") sha256=${PREDICT_SHA}"
apptainer exec "$GEO_SIF" cat /app/predict_base.py > "$B/predict_base_baked_geo.py" || { echo "FATAL: could not extract /app/predict_base.py" >&2; exit 94; }
BAKED_SHA=$(sha256sum "$B/predict_base_baked_geo.py" | awk '{print $1}')
echo "  predict_base.py (baked geo) size=$(stat -c%s "$B/predict_base_baked_geo.py") sha256=${BAKED_SHA}"

echo
echo "### (v) derive the mirror overlay FROM THE BAKED MODULE, sha-locked to M1 ###"
python3 "$GATES_PY" derive --baked-text "$B/predict_base_baked_geo.py" --out "$B/predict_base.py" --m1-json "$M1_JSON"
RC_DERIVE=$?
echo "derive rc=${RC_DERIVE}"
[ "$RC_DERIVE" -eq 0 ] || { echo "FATAL: overlay derivation refused/failed (rc=${RC_DERIVE})" >&2; exit 92; }
[ -f "$B/predict_base.py" ] || { echo "FATAL: derive rc=0 but no $B/predict_base.py" >&2; exit 92; }
if cmp -s "$B/predict_base.py" "$M1_OVERLAY"; then
    echo "OVERLAY IDENTITY OK: staged predict_base.py is byte-identical to the M1 overlay $M1_OVERLAY"
else
    echo "FATAL: staged predict_base.py differs from the M1 overlay $M1_OVERLAY" >&2
    cmp "$B/predict_base.py" "$M1_OVERLAY" >&2 || true
    exit 91
fi
STAGED_PB_SHA=$(sha256sum "$B/predict_base.py" | awk '{print $1}')
EXPECT_PB_SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['predict_base_mirror_sha256'])" "$M1_JSON")
echo "  staged predict_base.py sha256=${STAGED_PB_SHA}  (M1 predict_base_mirror_sha256=${EXPECT_PB_SHA})"
[ "$STAGED_PB_SHA" = "$EXPECT_PB_SHA" ] || { echo "FATAL: staged overlay sha != M1 predict_base_mirror_sha256" >&2; exit 91; }

echo
echo "### (vi) write the .def ###"
cat > "$B/task4_geo_mirror.def" <<EOF
Bootstrap: localimage
From: $BASE

%files
    model.ckpt        /app/model.ckpt
    predict_base.py   /app/predict_base.py
    task4_predict.py  /app/predict.py

%runscript
    exec python /app/predict.py "\$@"

%labels
    Task 4-geo-mirror8
    Base task4_geo.sif-9774628
    Quick 260815-anu
EOF
cat "$B/task4_geo_mirror.def"

echo
echo "### (vii) build ###"
rm -f "$D/task4_geo_mirror.sif"
( cd "$B" && apptainer build --fakeroot --arch amd64 "$D/task4_geo_mirror.sif" "$B/task4_geo_mirror.def" ) 2>&1 | tail -40
[ -f "$D/task4_geo_mirror.sif" ] || { echo "FATAL: build produced no image" >&2; exit 97; }
SIF_SHA=$(sha256sum "$D/task4_geo_mirror.sif" | awk '{print $1}')
SIF_BYTES=$(stat -c%s "$D/task4_geo_mirror.sif")
echo "built: sha256=${SIF_SHA} bytes=${SIF_BYTES}"

echo
echo "### (viii) HARD GATE -- G-prov: baked file sha256 inside the NEW image vs staged ###"
PROV_FAIL=0
BAKED_MODEL=$(apptainer exec "$D/task4_geo_mirror.sif" sha256sum /app/model.ckpt | awk '{print $1}')
BAKED_PREDICT=$(apptainer exec "$D/task4_geo_mirror.sif" sha256sum /app/predict.py | awk '{print $1}')
BAKED_PB=$(apptainer exec "$D/task4_geo_mirror.sif" sha256sum /app/predict_base.py | awk '{print $1}')
echo "  /app/model.ckpt      baked=${BAKED_MODEL}   staged=${MODEL_SHA}"
echo "  /app/predict.py      baked=${BAKED_PREDICT} staged=${PREDICT_SHA}"
echo "  /app/predict_base.py baked=${BAKED_PB}      M1=${EXPECT_PB_SHA}"
[ "$BAKED_MODEL" = "$MODEL_SHA" ] || { echo "FATAL: /app/model.ckpt sha MISMATCH" >&2; PROV_FAIL=1; }
[ "$BAKED_PREDICT" = "$PREDICT_SHA" ] || { echo "FATAL: /app/predict.py sha MISMATCH" >&2; PROV_FAIL=1; }
[ "$BAKED_PB" = "$EXPECT_PB_SHA" ] || { echo "FATAL: /app/predict_base.py sha MISMATCH vs M1 overlay" >&2; PROV_FAIL=1; }
[ "$PROV_FAIL" -eq 0 ] || { echo "FATAL: G-prov FAILED -- BUILD REJECTED." >&2; exit 96; }
echo "G-prov OK"

echo
echo "### (ix) HARD GATE -- G-load (g4_silent_load_audit.py --task t4), DIRECT rc + JSON VERDICT ###"
[ -f "$R/cluster/g4_silent_load_audit.py" ] || { echo "FATAL: missing g4_silent_load_audit.py" >&2; exit 97; }
apptainer exec --bind "$R/cluster:/audit" "$D/task4_geo_mirror.sif" \
    python3 /audit/g4_silent_load_audit.py --task t4 --ckpt /app/model.ckpt \
    > "$D/g4_result.json" 2> "$D/g4_stderr.log"
RC_G4=$?
echo "  G4 rc=${RC_G4}"
tail -2 "$D/g4_result.json"
[ "$RC_G4" -eq 0 ] || { echo "FATAL: G-load rc=${RC_G4} -- see $D/g4_stderr.log" >&2; exit 95; }
G4_VERDICT=$(python3 - "$D/g4_result.json" <<'PYEOF'
import json, sys
txt = open(sys.argv[1]).read()
start = txt.find("{")
obj, _ = json.JSONDecoder().raw_decode(txt[start:])
print(obj.get("VERDICT"))
PYEOF
)
echo "  G4 VERDICT=${G4_VERDICT}"
[ "$G4_VERDICT" = "CLEAN" ] || { echo "FATAL: G-load VERDICT ${G4_VERDICT} != CLEAN" >&2; exit 95; }
echo "G-load OK"

echo
echo "### (x) invariant guard -- shipped .sif + canonical_sha256.txt sha256 AFTER ###"
sha256sum $R/containers/*.sif $R/containers/canonical_sha256.txt > "$D/sif_after.txt"
if diff -q "$D/sif_before.txt" "$D/sif_after.txt" >/dev/null; then
    echo "INVARIANT OK: all shipped .sif + canonical_sha256.txt byte-identical."
else
    echo "FATAL: a shipped .sif or canonical_sha256.txt CHANGED." >&2; diff "$D/sif_before.txt" "$D/sif_after.txt" >&2; exit 98
fi

echo
echo "### (xi) build_status.json ###"
python3 - "$D/build_status.json" "$D/task4_geo_mirror.sif" "$SIF_SHA" "$SIF_BYTES" "$MODEL_SHA" "$PREDICT_SHA" "$BAKED_PB" "$GOT_BASE" "$GOT_GEO" "$G4_VERDICT" "${SLURM_JOB_ID:-}" "$BAKED_SHA" <<'PYEOF'
import json, sys
(_, out, sif, sha, nbytes, model, predict, pb, base, geo, g4, job, baked) = sys.argv
json.dump({
    "sif_path": sif, "sif_sha256": sha, "sif_bytes": int(nbytes),
    "model_sha256": model, "predict_sha256": predict, "predict_base_sha256": pb,
    "predict_base_baked_geo_sha256": baked,
    "base_sha256": base, "geo_sha256": geo, "g4_verdict": g4,
    "invariant_ok": True, "job_id": job, "quick_task": "260815-anu",
}, open(out, "w"), indent=2)
print(open(out).read())
PYEOF
echo "TASK4_GEO_MIRROR_SIF_SHA256=${SIF_SHA}"
date -u
echo "### BUILD + G-prov + G-load + invariants PASSED. NOT submittable yet: G-equiv/G-timing/validator run in task4_geo_mirror_gates.slurm. ###"
