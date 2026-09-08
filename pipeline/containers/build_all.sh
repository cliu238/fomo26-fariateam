#!/usr/bin/env bash
# =============================================================================
# build_all.sh — build all 7 FOMO26 task .sif from 6 distinct predict.py.
#
#   *** RUN ON THE DSAI CLUSTER ONLY. DO NOT run on the Mac. ***
#   Apptainer builds use --arch amd64; Mac/arm64 builds FAIL (CLAUDE.md / R15).
#
# 6 distinct predict.py → 7 .sif: tasks 6 AND 7 both use task67_predict.py.
#
# -----------------------------------------------------------------------------
# CORRECTED ARCHITECTURE (post-B7 organizer answer, 2026-06-08 — docs/b7_resolution.md):
#
#   "Shared model.ckpt" = every task finetunes from the SAME PRETRAINED STEM.
#   Per-task finetuned heads ARE allowed. It is NOT a byte-identical full model
#   file across all 7 containers. (Organizer: "different finetuning strategies
#   (including different heads)" are fine; what is forbidden is using two
#   different PRETRAINED models for different tasks.)
#
#   ⇒ each container ships its OWN /app/model.ckpt:
#       Task 1 (Infarct cls)        → run_id 170060 → finetuned best.ckpt  (CLS002_FOMO26_Infarct)
#       Task 2 (Meningioma seg)     → run_id 925769 → finetuned best.ckpt  (SEG009_FOMO26_Meningioma)
#       Task 3 (Brain age reg)      → run_id 156953 → finetuned best.ckpt  (REGR002_FOMO26_BrainAge)
#       Task 4 (Trigeminal seg)     → run_id 690109 → finetuned best.ckpt  (SEG010_FOMO26_TrigeminalNeuralgia)
#       Task 5 (Polymicrogyria cls) → run_id 595320 → finetuned best.ckpt  (CLS003_FOMO26_Polymicrogyria)
#       Task 6 (Embedding)          → run_id 89708  → v3 pretrained stem last.ckpt
#       Task 7 (Fairness embedding) → run_id 89708  → v3 pretrained stem last.ckpt  (SAME file as Task 6)
#
#   The v3 STEM (run_id 89708, sha256 in canonical_sha256.txt) is the PROVENANCE
#   anchor: all 5 finetuned heads were trained FROM it (verified in
#   cluster/v3_phase3_manifest.json → verifications.all_5_loaded_same_checkpoint).
#
# PROVENANCE assert (NOT per-container deployed-file equality):
#   This script asserts the v3 STEM ckpt (the file staged for tasks 6/7, i.e. the
#   finetune source-of-record) sha256 == canonical_sha256.txt. That documents
#   "same pretrained model" per the R4 reinterpretation. It does NOT — and MUST
#   NOT — assert that all 7 deployed /app/model.ckpt are byte-identical: the 5
#   finetuned ckpts legitimately differ (false-by-design otherwise). The old
#   "identical sha256 across all 7" assert loop has been REMOVED.
#
# Task-4 label note (docs/b7_resolution.md Q-b):
#   SEG010 does NO class remapping → task4.sif output labels are
#   0 = Background, 1 = TN Nerve, 2 = Vessels (i.e. labels ⊆ {0,1,2}).
#   task4_predict.py already does output_channels=3 + argmax (04-02 wrappers).
#   Wave 2 should confirm task4.sif output labels ⊆ {0,1,2} after a smoke run.
#
# -----------------------------------------------------------------------------
# Usage:
#   ./build_all.sh <path/to/asparagus_clone>
#
#   $1 = an asparagus source clone (staged into the build context for %files)
#
#   The 6 distinct per-task ckpt paths are supplied via the CKPT associative
#   array below (or via the CKPT_T1..CKPT_T7 env vars, CKPT_T6==CKPT_T7). Wave 2
#   resolves the real cluster paths per run_id and fills these in, e.g.:
#       find "$ASPARAGUS_MODELS" -path "*run_id=170060*" -name best.ckpt   # T1
#       find "$ASPARAGUS_MODELS" -path "*run_id=89708*"  -name last.ckpt   # T6==T7 stem
#   (mirrors asparagus detect_id single-match behavior; exactly one match per RID.)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <path/to/asparagus_clone>" >&2
    echo "  Per-task ckpt paths come from the CKPT[] map below (or CKPT_T1..CKPT_T7 env)." >&2
    exit 2
fi
ASPARAGUS_DIR="$1"
[ -d "$ASPARAGUS_DIR" ] || { echo "ERROR: asparagus dir not found: $ASPARAGUS_DIR" >&2; exit 2; }

# --- Per-task /app/model.ckpt staging map -----------------------------------
# Tasks 1–5: that task's Phase-3 finetuned best.ckpt (run_id in comment).
# Tasks 6,7: the v3 pretrained stem last.ckpt (run_id 89708) — SAME file.
# Wave 2 fills in the real cluster paths (or exports CKPT_T1..CKPT_T7).
declare -A CKPT=(
    [1]="${CKPT_T1:-}"   # run_id 170060  CLS002_FOMO26_Infarct           finetuned best.ckpt
    [2]="${CKPT_T2:-}"   # run_id 925769  SEG009_FOMO26_Meningioma        finetuned best.ckpt
    [3]="${CKPT_T3:-}"   # run_id 156953  REGR002_FOMO26_BrainAge         finetuned best.ckpt
    [4]="${CKPT_T4:-}"   # run_id 690109  SEG010_FOMO26_TrigeminalNeuralgia finetuned best.ckpt
    [5]="${CKPT_T5:-}"   # run_id 595320  CLS003_FOMO26_Polymicrogyria    finetuned best.ckpt
    [6]="${CKPT_T6:-}"   # run_id 89708   LeJEPA-v3 PRETRAINED STEM       last.ckpt
    [7]="${CKPT_T7:-}"   # run_id 89708   LeJEPA-v3 PRETRAINED STEM       last.ckpt (== T6)
)

# The v3 STEM path is the finetune source-of-record (tasks 6/7 deploy it directly).
# Provenance is asserted against THIS file, not the finetuned heads.
STEM_CKPT="${CKPT[6]}"

# Validate every entry is a readable file BEFORE building (exit 2 on any missing).
MISSING=0
for T in 1 2 3 4 5 6 7; do
    P="${CKPT[$T]}"
    if [ -z "$P" ]; then
        echo "ERROR: CKPT[$T] is empty — fill in the per-task ckpt path (see map above)." >&2
        MISSING=$((MISSING + 1))
    elif [ ! -f "$P" ]; then
        echo "ERROR: CKPT[$T] not a readable file: $P" >&2
        MISSING=$((MISSING + 1))
    fi
done
if [ "$MISSING" -ne 0 ]; then
    echo "ERROR: $MISSING per-task ckpt path(s) missing/unreadable. Resolve via:" >&2
    echo "  find \"\$ASPARAGUS_MODELS\" -path '*run_id=<RID>*' -name best.ckpt   (tasks 1-5)" >&2
    echo "  find \"\$ASPARAGUS_MODELS\" -path '*run_id=89708*' -name last.ckpt   (tasks 6-7 stem)" >&2
    exit 2
fi
# T6 and T7 MUST deploy the same v3 stem file.
if [ "${CKPT[6]}" != "${CKPT[7]}" ]; then
    echo "ERROR: CKPT[6] (${CKPT[6]}) != CKPT[7] (${CKPT[7]}); both must be the v3 stem." >&2
    exit 2
fi

# --- Load the v3 provenance sha256 (canonical_sha256.txt) -------------------
CANON_FILE="$SCRIPT_DIR/canonical_sha256.txt"
[ -f "$CANON_FILE" ] || { echo "ERROR: missing $CANON_FILE" >&2; exit 2; }
CANONICAL="$(grep -vE '^\s*#' "$CANON_FILE" | tr -d '[:space:]')"
if [ -z "$CANONICAL" ] || [ "$CANONICAL" = "PLACEHOLDER_REPLACE_WITH_PHASE2_SHA256" ]; then
    echo "ERROR: canonical_sha256.txt still holds the placeholder." >&2
    echo "Populate it: sha256sum <locked v3 stem last.ckpt> | awk '{print \$1}' > $CANON_FILE" >&2
    exit 2
fi
echo "CANONICAL (v3 stem provenance) sha256 = $CANONICAL"

# --- PROVENANCE assert: the v3 stem (finetune source-of-record) == CANONICAL -
# Documents "same pretrained model" per B7 R4 reinterpretation. Does NOT assert
# anything about the 5 finetuned ckpts' hashes (they legitimately differ).
STEM_SHA="$(sha256sum "$STEM_CKPT" | awk '{print $1}')"
if [ "$STEM_SHA" != "$CANONICAL" ]; then
    echo "ERROR: v3 stem sha256 ($STEM_SHA) != CANONICAL ($CANONICAL)" >&2
    echo "  Stem file: $STEM_CKPT" >&2
    echo "  The finetune source-of-record must match canonical_sha256.txt (provenance)." >&2
    exit 1
fi
echo "PROVENANCE OK: v3 stem matches CANONICAL — all heads derive from one pretrained model."

# --- Stage the build context ------------------------------------------------
BUILD_DIR="$(mktemp -d)"
trap 'rm -rf "$BUILD_DIR"' EXIT
echo "Build context: $BUILD_DIR"
cp -r "$ASPARAGUS_DIR" "$BUILD_DIR/asparagus"   # for Apptainer.def %files
cp "$SCRIPT_DIR/predict_base.py" "$BUILD_DIR/predict_base.py"

# Stage each task's ckpt under a per-task filename in the build context.
for T in 1 2 3 4 5 6 7; do
    cp "${CKPT[$T]}" "$BUILD_DIR/model_task${T}.ckpt"
done

# Copy the 6 distinct wrappers into the build context.
for W in task1_predict.py task2_predict.py task3_predict.py task4_predict.py task5_predict.py task67_predict.py; do
    cp "$SCRIPT_DIR/$W" "$BUILD_DIR/$W"
done

# --- Build the shared base (relative %files path resolves from BUILD_DIR) ----
echo "Building shared base fomo26_base.sif ..."
( cd "$BUILD_DIR" && apptainer build --fakeroot --arch amd64 fomo26_base.sif "$SCRIPT_DIR/Apptainer.def" )

# --- Wrapper map: 7 task queues, 6 distinct predict.py (6 and 7 reuse task67) -
declare -A WRAPPER=(
    [1]=task1_predict.py
    [2]=task2_predict.py
    [3]=task3_predict.py
    [4]=task4_predict.py
    [5]=task5_predict.py
    [6]=task67_predict.py
    [7]=task67_predict.py
)

# --- Build each per-task .sif from the shared base --------------------------
# Each task stages its OWN per-task ckpt as /app/model.ckpt (model_task${T}.ckpt).
for T in 1 2 3 4 5 6 7; do
    WRAP="${WRAPPER[$T]}"
    DEF="$BUILD_DIR/task${T}.def"
    cat > "$DEF" <<EOF
Bootstrap: localimage
From: $BUILD_DIR/fomo26_base.sif

%files
    $WRAP /app/predict.py
    predict_base.py /app/predict_base.py
    model_task${T}.ckpt /app/model.ckpt

%runscript
    exec python /app/predict.py "\$@"

%labels
    Task $T
EOF
    echo "Building task${T}.sif from $WRAP (ckpt: ${CKPT[$T]}) ..."
    ( cd "$BUILD_DIR" && apptainer build --fakeroot --arch amd64 "task${T}.sif" "$DEF" )
    cp "$BUILD_DIR/task${T}.sif" "$SCRIPT_DIR/task${T}.sif"
done

# --- Post-build sanity: per-task ckpt hashes (NOT an identical-hash assert) --
# Per the B7 reinterpretation, /app/model.ckpt is per-task and NOT byte-identical
# across all 7. The correctness check is: task1..task5 carry FIVE DISTINCT
# finetuned-head hashes, and task6 == task7 == the v3 stem hash (CANONICAL).
echo "Per-task /app/model.ckpt hashes (expect 5 distinct + task6==task7==CANONICAL):"
for T in 1 2 3 4 5 6 7; do
    H="$(apptainer exec "$SCRIPT_DIR/task${T}.sif" sha256sum /app/model.ckpt | awk '{print $1}')"
    echo "  task${T}.sif: $H"
done

# --- G4 hard gate: fail the build on any silent partial checkpoint load ------
# docs/final_plan_20260803.md gate G4. Runs cluster/g4_silent_load_audit.py INSIDE each
# freshly built .sif against that container's own /app/model.ckpt — the exact artifact this
# build just produced, not a local reconstruction of it. t1-t5 are checked whole-model (zero
# missing, zero unexpected across the entire state_dict); t6/t7 are checked ENCODER-SCOPED
# (zero missing AND zero unexpected among encoder.* keys only), because task67_predict.py
# calls only model._encode(x) and the real checkpoint's decoder (from asp_pretrain's plain
# resenc_unet_b) is a genuinely different, disjoint-name decoder class from the audited
# model's (resenc_unet_b_clsreg) — that remainder is reported by the audit script but is not
# a defect. ANY SILENT_PARTIAL_LOAD / SHAPE_MISMATCH / LOAD_WAS_NOOP verdict on any of the 7
# fails the build. Job `2011320` (t1-t5, CLEAN) is the standard every future build must keep
# meeting; this gate is what enforces that automatically instead of relying on someone
# remembering to re-run the standalone script by hand.
AUDIT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)/cluster"
[ -f "$AUDIT_DIR/g4_silent_load_audit.py" ] || { echo "ERROR: missing $AUDIT_DIR/g4_silent_load_audit.py" >&2; exit 1; }

echo
echo "Running G4 silent-partial-load gate (t1-t5 whole-model, t6/t7 encoder-scoped) ..."
G4_FAIL=0
for T in 1 2 3 4 5 6 7; do
    if ! apptainer exec --bind "$AUDIT_DIR:/audit" "$SCRIPT_DIR/task${T}.sif" \
            python3 /audit/g4_silent_load_audit.py --task "t${T}" --ckpt /app/model.ckpt; then
        G4_FAIL=1
    fi
done

if [ "$G4_FAIL" -ne 0 ]; then
    echo "ERROR: G4 gate failed — at least one container has a silent checkpoint-load defect. BUILD REJECTED." >&2
    exit 1
fi
echo "G4 gate PASSED"

echo "ALL 7 .sif built (--arch amd64): per-task finetuned heads (T1-5) + v3 stem (T6,T7)."
echo "Provenance: v3 stem == canonical_sha256.txt. Task-4 labels must be ⊆ {0,1,2} (SEG010, no remap)."
