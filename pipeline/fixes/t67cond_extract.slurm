#!/bin/bash
#SBATCH --job-name=t67cond-extract
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t67cond-extract-%j.out
# =============================================================================
# t67cond_extract.slurm — an earlier task, Task 1 step 1.
#
# Extract the LITERAL shipped T6/T7 inference code out of containers/task6.sif so the
# embedding sweep imports the module that actually shipped, not a Mac copy and not a
# reimplementation.
#
# WHY A JOB AND NOT THE LOGIN NODE: `command -v apptainer` returns rc 1 on dsailogin
# (verified 2026-08-06). apptainer is only available inside a job; the `cpu` partition
# is where it is most exercised in this repo, and this step needs no GPU.
#
# READ-ONLY: the only apptainer verb used is `exec ... cat`. No .sif is built, modified
# or written. The 7 shipped containers are sha256'd before and after and any change
# aborts the job.
#
# EXIT CODES (all distinct, none swallowed, no `|| true` on any gate):
#   90  apptainer not on PATH in this job
#   91  an extracted file is missing or empty
#   92  /scratch has less than 100 G available
#   98  a shipped .sif sha256 changed during the job
# =============================================================================
set -uo pipefail

R=/scratch/<cluster-user>/cliu238/fomo26
OUT=$R/t67cond/shipped
SIF=$R/containers/task6.sif

echo "=== t67cond extract  node=$(hostname)  job=${SLURM_JOB_ID:-none}  $(date -u +%FT%TZ) ==="

# --- disk gate -----------------------------------------------------------------
df -h /scratch
AVAIL_G=$(df -BG --output=avail /scratch | tail -1 | tr -dc '0-9')
echo "scratch avail = ${AVAIL_G} G"
if [ -z "$AVAIL_G" ] || [ "$AVAIL_G" -lt 100 ]; then
    echo "FATAL: /scratch below 100 G available (${AVAIL_G} G)" >&2
    exit 92
fi

# --- apptainer gate ------------------------------------------------------------
if ! command -v apptainer >/dev/null 2>&1; then
    echo "FATAL: apptainer not on PATH on $(hostname)" >&2
    exit 90
fi
apptainer --version

# --- shipped .sif sha256 BEFORE -------------------------------------------------
echo "=== shipped .sif sha256 BEFORE ==="
sha256sum $R/containers/task*.sif | tee $R/t67cond/sif_sha256_extract_before.txt

mkdir -p "$OUT"

# --- the extraction (read-only apptainer exec cat) ------------------------------
apptainer exec "$SIF" cat /app/predict_base.py > "$OUT/predict_base.py"
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL: apptainer exec cat /app/predict_base.py rc=$rc" >&2; exit 91; fi

apptainer exec "$SIF" cat /app/predict.py > "$OUT/task67_predict.py"
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL: apptainer exec cat /app/predict.py rc=$rc" >&2; exit 91; fi

# --- artifact gate: exist AND non-empty (a rc-0 cat of nothing is still a failure)
for f in "$OUT/predict_base.py" "$OUT/task67_predict.py"; do
    if [ ! -s "$f" ]; then echo "FATAL: $f missing or empty" >&2; exit 91; fi
    echo "wrote $f  ($(wc -c < "$f") bytes, $(wc -l < "$f") lines)"
done

# --- provenance: record md5s. Expected predict_base.py md5 e93164ee... (commit cb61c74,
#     the 2026-06-15 PRE-geometry-conform build). A different md5 is a FINDING about which
#     build shipped, not an abort — the AST gate in embed_shipped_path.py adjudicates.
echo "=== md5 of extracted vs cluster working copies ==="
md5sum "$OUT/predict_base.py" "$OUT/task67_predict.py" \
       $R/containers/predict_base.py $R/containers/task67_predict.py \
    | tee $R/t67cond/extract_md5.txt

# --- shipped .sif sha256 AFTER ---------------------------------------------------
echo "=== shipped .sif sha256 AFTER ==="
sha256sum $R/containers/task*.sif > $R/t67cond/sif_sha256_extract_after.txt
if ! diff -q $R/t67cond/sif_sha256_extract_before.txt $R/t67cond/sif_sha256_extract_after.txt; then
    echo "FATAL: a shipped .sif changed during the extract job" >&2
    diff $R/t67cond/sif_sha256_extract_before.txt $R/t67cond/sif_sha256_extract_after.txt >&2
    exit 98
fi
echo "all 7 shipped .sif byte-identical"

echo "=== EXTRACT OK $(date -u +%FT%TZ) ==="
