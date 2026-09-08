#!/usr/bin/env bash
#
# validate_containers.sh — LOCAL pseudo-validator for the 7 FOMO26 .sif (R14 gate).
#
# WHAT THIS IS:
#   A pseudo-validator: it invokes each of the 7 .sif via `apptainer exec --nv`,
#   runs /app/predict.py with the AUTHORITATIVE FOMO26 flags (Synapse wiki 640840,
#   verified 2026-06-07) on dummy 64^3 zero NIfTIs, then asserts the OUTPUT FORMAT
#   for each task. It does NOT score predictions — it confirms the container's
#   interface (flags + output type/shape/range) is correct before any upload.
#
# WHY A PSEUDO-VALIDATOR:
#   The official fomo26/container-validator is not public yet (expect it with the
#   6/15 submission pipeline). Use fomo25/container-validator at
#   <container-validator-checkout> as a STRUCTURAL proxy for tasks 1/2/3
#   meanwhile; swap to the fomo26 tool when it ships. These apptainer-exec format
#   checks work today regardless of which official tool ultimately ships.
#
# R14 (HARD PRECONDITION): a local pass here is MANDATORY before any Synapse upload.
#   Burning one of the >=3 scored attempts on a container-format bug is the single
#   most preventable failure of Phase 4. If ANY task FAILs below, DO NOT upload.
#
# WHERE THIS RUNS:
#   On the cluster, on a COMPUTE node (a100/l40s/h100), never the login node — the
#   checks use `apptainer exec --nv` (GPU). Author + `bash -n` on the Mac; run via
#   srun on the cluster (see docs/local_validator_runbook.md).
#
# AUTHORITATIVE per-task flags + outputs (the source of truth; wrong flags would
# produce FALSE failures, which is worse than no validator):
#   task1.sif  --flair --adc --dwi --t2s --swi --output   .txt softmax prob in [0,1]
#   task2.sif  --flair --dwi --t2s --swi --output         .nii.gz BINARY mask (<=2 labels)
#   task3.sif  --t1 --output                              .txt scalar years (any float)
#   task4.sif  --t2 --output                              .nii.gz MULTICLASS mask (<=3 labels {0,1,2})
#   task5.sif  --t1 --output                              .txt softmax prob in [0,1]
#   task6.sif  --input --output                           .npy 1D embedding
#   task7.sif  --input --output                           .npy 1D embedding
#
# NOTE: 7 .sif but only 6 DISTINCT predict.py — task6.sif and task7.sif BOTH come
# from task67_predict.py and BOTH take --input (a file OR a directory), not a
# modality flag. The 6/7 contract is KNOWN (--input); there is nothing tentative here.
#
set -euo pipefail

usage() {
  cat >&2 <<USAGE
Usage: $0 <SIF_DIR> <TEST_INPUT_DIR>

  SIF_DIR         directory containing task1.sif .. task7.sif (build_all.sh output)
  TEST_INPUT_DIR  directory containing the 7 dummy NIfTIs:
                  test_flair.nii.gz test_adc.nii.gz test_dwi.nii.gz
                  test_t2s.nii.gz test_swi.nii.gz test_t1.nii.gz test_t2.nii.gz

  (create the dummy NIfTIs per docs/local_validator_runbook.md)
USAGE
  exit 2
}

[ "$#" -eq 2 ] || usage
SIF_DIR="$1"
TEST_INPUT_DIR="$2"
[ -d "$SIF_DIR" ]        || { echo "ERROR: SIF_DIR '$SIF_DIR' is not a directory" >&2; usage; }
[ -d "$TEST_INPUT_DIR" ] || { echo "ERROR: TEST_INPUT_DIR '$TEST_INPUT_DIR' is not a directory" >&2; usage; }

# ---- modality inputs (must exist) -------------------------------------------
FLAIR="$TEST_INPUT_DIR/test_flair.nii.gz"
ADC="$TEST_INPUT_DIR/test_adc.nii.gz"
DWI="$TEST_INPUT_DIR/test_dwi.nii.gz"
T2S="$TEST_INPUT_DIR/test_t2s.nii.gz"
SWI="$TEST_INPUT_DIR/test_swi.nii.gz"
T1="$TEST_INPUT_DIR/test_t1.nii.gz"
T2="$TEST_INPUT_DIR/test_t2.nii.gz"
for f in "$FLAIR" "$ADC" "$DWI" "$T2S" "$SWI" "$T1" "$T2"; do
  [ -f "$f" ] || { echo "ERROR: missing dummy NIfTI '$f' (see docs/local_validator_runbook.md)" >&2; exit 2; }
done

# ---- CONTAINER-INTERNAL input paths -----------------------------------------
# The host paths above are only used for the existence check. Everything handed to
# predict.py must be addressed through the /input bind (see run_task), because
# apptainer does not auto-bind /scratch and the /scratch -> /weka/scratch symlink
# does not exist inside the image. An earlier task.
C_FLAIR=/input/test_flair.nii.gz
C_ADC=/input/test_adc.nii.gz
C_DWI=/input/test_dwi.nii.gz
C_T2S=/input/test_t2s.nii.gz
C_SWI=/input/test_swi.nii.gz
C_T1=/input/test_t1.nii.gz
C_T2=/input/test_t2.nii.gz

# ---- temp output area + cleanup ---------------------------------------------
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

PASS=0
FAIL=0
log_pass() { PASS=$((PASS + 1)); echo "PASS: $1"; }
log_fail() { FAIL=$((FAIL + 1)); echo "FAIL: $1" >&2; }

# ---- format-check helpers (python3 inside the helper, not the container) -----

# check_txt_float <file> <low> <high>  — exists, parses as float, in [low,high].
# Used for Task 1 + Task 5 (softmax probability in [0.0, 1.0]).
check_txt_float() {
  local file="$1" low="$2" high="$3"
  python3 - "$file" "$low" "$high" <<'PY'
import sys
p, low, high = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
import os
if not os.path.isfile(p): sys.exit("no .txt output at %s" % p)
with open(p) as fh: txt = fh.read().strip()
v = float(txt)  # raises if not a float
if not (low <= v <= high): sys.exit("value %r not in [%s,%s]" % (v, low, high))
PY
}

# check_txt_any_float <file>  — exists, parses as any float (Task 3 scalar years).
check_txt_any_float() {
  local file="$1"
  python3 - "$file" <<'PY'
import sys, os, math
p = sys.argv[1]
if not os.path.isfile(p): sys.exit("no .txt output at %s" % p)
with open(p) as fh: txt = fh.read().strip()
v = float(txt)  # raises if not a float
# T3 was the ONLY output path here that accepted NaN/Inf: T1/T5 are incidentally covered by their
# [0,1] range test, T6/T7 by np.isfinite, T2/T4 by the uint8 cast. The official FOMO26 validator
# runs check_output_text_is_finite on T3 unconditionally, and T3 is our only statistically powered
# task — so close the gap here too. (added 2026-08-01, an earlier task)
if not math.isfinite(v): sys.exit("value %r is not finite (nan/inf) — corruptions.txt failure mode" % v)
PY
}

# check_nii_gz <file> <max_labels>  — exists, nibabel 3D, unique-label count <= max.
# Call with 2 for Task 2 (BINARY) and 3 for Task 4 (MULTICLASS, labels {0,1,2}).
# The FOMO25 binary unique==[0,1] rule applies to Task 2 ONLY; Task 4 must accept
# up to 3 labels.
check_nii_gz() {
  local file="$1" max_labels="$2"
  python3 - "$file" "$max_labels" <<'PY'
import sys, os
p, maxl = sys.argv[1], int(sys.argv[2])
if not os.path.isfile(p): sys.exit("no .nii.gz output at %s" % p)
import numpy as np, nibabel as nib
arr = np.asarray(nib.load(p).dataobj)
if arr.ndim != 3: sys.exit("mask ndim=%d (expected 3)" % arr.ndim)
n = len(np.unique(arr))
if n > maxl: sys.exit("mask has %d distinct labels (max allowed %d)" % (n, maxl))
PY
}

# check_npy_1d <file>  — exists, np.load, ndim == 1, length > 0 (Tasks 6 & 7).
check_npy_1d() {
  local file="$1"
  python3 - "$file" <<'PY'
import sys, os
p = sys.argv[1]
if not os.path.isfile(p): sys.exit("no .npy output at %s" % p)
import numpy as np
a = np.load(p)
if a.ndim != 1: sys.exit("embedding ndim=%d (expected 1)" % a.ndim)
if a.shape[0] <= 0: sys.exit("embedding length %d (expected > 0)" % a.shape[0])
if not np.all(np.isfinite(a)): sys.exit("embedding has nan/inf (corruptions.txt T6/T7 failure mode)")
PY
}

# pick the single produced output of a given extension from a task's output dir
first_out() {
  local dir="$1" ext="$2"
  find "$dir" -maxdepth 1 -type f -name "*${ext}" | head -n1
}

run_task() { # run_task <sif> <host_out_dir> <out_basename> -- <predict.py args...>
  # --output is the exact OUTPUT FILE PATH (verified vs fomo26/container_templates 2026-06-15:
  # the evaluator passes /output/<subject>.<ext>, ONE invocation per case — NOT a directory).
  #
  # BIND MOUNTS (added 2026-08-01, an earlier task — this was the bug that made the
  # first-ever real run of this script report 0/7):
  #   apptainer does NOT auto-bind /scratch on DSAI. /scratch is a SYMLINK to
  #   /weka/scratch/, and neither path exists inside the image, so every container
  #   died with FileNotFoundError inside nib.load() on its INPUT nifti — before any
  #   model code ran. Proven on job 1983669 (task3.sif, one node, four variants):
  #     V0 no bind        + /scratch path  -> FAIL
  #     V1 --bind /weka   + /scratch path  -> FAIL  (bind alone is NOT enough; the
  #                                                  /scratch symlink is absent inside)
  #     V2 --bind /weka   + /weka path     -> PASS
  #     V3 :/input :/output + /input path  -> PASS   <-- adopted
  #   V3 is chosen over V2 deliberately: the real FOMO26 evaluator mounts /input and
  #   /output into the container, so binding them here makes this gate exercise the
  #   ACTUAL deployment shape. V2 would test a /weka path form that never occurs in
  #   production. Callers therefore pass /input/... paths and an /output/... outfile.
  # ARGS: <sif> <host output dir> <basename> -- <predict.py args, using /input/... paths>
  # The container writes /output/<basename>; the host sees "$hostdir/<basename>".
  local sif="$1" hostdir="$2" base="$3"; shift 4   # drop sif, hostdir, base, and '--'
  mkdir -p "$hostdir"
  apptainer exec --nv \
    --bind "$TEST_INPUT_DIR":/input:ro \
    --bind "$hostdir":/output \
    "$sif" python /app/predict.py "$@" --output "/output/$base"
}

# =============================================================================
# Task 1 (task1.sif) — Infarct cls. ALL FIVE modality flags (multi-modality
# wrapper SystemExits if any of the five is undefined). Output: softmax prob .txt.
# =============================================================================
T="$WORK/task1"; SIF="$SIF_DIR/task1.sif"
if [ -f "$SIF" ] && run_task "$SIF" "$T" case.txt -- \
      --flair "$C_FLAIR" --adc "$C_ADC" --dwi "$C_DWI" --t2s "$C_T2S" --swi "$C_SWI"; then
  out="$T/case.txt"
  if [ -n "$out" ] && check_txt_float "$out" 0.0 1.0; then log_pass "task1.sif (.txt softmax prob in [0,1])"; else log_fail "task1.sif output format"; fi
else log_fail "task1.sif invocation (missing .sif or predict.py error)"; fi

# =============================================================================
# Task 2 (task2.sif) — Meningioma seg. Four modality flags. Output: BINARY mask
# (<=2 labels).
# =============================================================================
T="$WORK/task2"; SIF="$SIF_DIR/task2.sif"
if [ -f "$SIF" ] && run_task "$SIF" "$T" case.nii.gz -- \
      --flair "$C_FLAIR" --dwi "$C_DWI" --t2s "$C_T2S" --swi "$C_SWI"; then
  out="$T/case.nii.gz"
  if [ -n "$out" ] && check_nii_gz "$out" 2; then log_pass "task2.sif (.nii.gz binary mask, <=2 labels)"; else log_fail "task2.sif output format"; fi
else log_fail "task2.sif invocation"; fi

# =============================================================================
# Task 3 (task3.sif) — Brain age reg. Single --t1 . Output: scalar years .txt.
# =============================================================================
T="$WORK/task3"; SIF="$SIF_DIR/task3.sif"
if [ -f "$SIF" ] && run_task "$SIF" "$T" case.txt -- --t1 "$C_T1"; then
  out="$T/case.txt"
  if [ -n "$out" ] && check_txt_any_float "$out"; then log_pass "task3.sif (.txt scalar years)"; else log_fail "task3.sif output format"; fi
else log_fail "task3.sif invocation"; fi

# =============================================================================
# Task 4 (task4.sif) — Trigeminal seg, MULTICLASS. Single --t2 . Output:
# .nii.gz mask with up to 3 labels {0,1,2} (nerve + vessel + background). This is
# NOT the binary rule — the check accepts up to 3 distinct labels.
# =============================================================================
T="$WORK/task4"; SIF="$SIF_DIR/task4.sif"
if [ -f "$SIF" ] && run_task "$SIF" "$T" case.nii.gz -- --t2 "$C_T2"; then
  out="$T/case.nii.gz"
  if [ -n "$out" ] && check_nii_gz "$out" 3; then log_pass "task4.sif (.nii.gz multiclass mask, <=3 labels)"; else log_fail "task4.sif output format"; fi
else log_fail "task4.sif invocation"; fi

# =============================================================================
# Task 5 (task5.sif) — Polymicrogyria cls. Single --t1 . Output: softmax prob .txt.
# =============================================================================
T="$WORK/task5"; SIF="$SIF_DIR/task5.sif"
if [ -f "$SIF" ] && run_task "$SIF" "$T" case.txt -- --t1 "$C_T1"; then
  out="$T/case.txt"
  if [ -n "$out" ] && check_txt_float "$out" 0.0 1.0; then log_pass "task5.sif (.txt softmax prob in [0,1])"; else log_fail "task5.sif output format"; fi
else log_fail "task5.sif invocation"; fi

# =============================================================================
# Task 6 (task6.sif) — embedding. --input (file or dir). Output: 1D .npy .
# task6.sif and task7.sif are the SAME task67_predict.py and BOTH take --input;
# there are no per-modality flags on the embedding queue.
# =============================================================================
T="$WORK/task6"; SIF="$SIF_DIR/task6.sif"
if [ -f "$SIF" ] && run_task "$SIF" "$T" case.npy -- --input "$C_T1"; then
  out="$T/case.npy"
  if [ -n "$out" ] && check_npy_1d "$out"; then log_pass "task6.sif (.npy 1D embedding)"; else log_fail "task6.sif output format"; fi
else log_fail "task6.sif invocation"; fi

# =============================================================================
# Task 7 (task7.sif) — embedding (fairness). SAME task67_predict.py as task6.sif.
# --input (file or dir). Output: 1D .npy .
# =============================================================================
T="$WORK/task7"; SIF="$SIF_DIR/task7.sif"
if [ -f "$SIF" ] && run_task "$SIF" "$T" case.npy -- --input "$C_T1"; then
  out="$T/case.npy"
  if [ -n "$out" ] && check_npy_1d "$out"; then log_pass "task7.sif (.npy 1D embedding)"; else log_fail "task7.sif output format"; fi
else log_fail "task7.sif invocation"; fi

# ---- summary ----------------------------------------------------------------
echo
echo "================ validate_containers.sh summary ================"
echo "PASS: $PASS / 7"
echo "FAIL: $FAIL / 7"
if [ "$FAIL" -gt 0 ]; then
  echo "R14: local validation FAILED — DO NOT upload to Synapse. Fix the wrapper, rebuild, re-run this validator. A local pass is a mandatory precondition for every upload." >&2
  exit 1
fi
echo "All 7 containers PASS the local format validator (R14 precondition met)."
echo
echo "⚠️  THERE IS NO FREE SANITY LANE. Verified at source 2026-06-22: the challenge has"
echo "    12 queues (6 tasks x 2 tracks) and NO sanity queue; each Methods queue has a"
echo "    TOTAL cap of 3 submissions, so the FIRST upload to any queue is real attempt 1/3."
echo "    (An earlier version of this message said otherwise — it was wrong.)"
echo "Next: review docs/submission_runbook.md §2, then spend attempts only on finalists."
