#!/bin/bash
#SBATCH --job-name=t67cond-embed
#SBATCH --partition=l40s,a100
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1:30:00
#SBATCH --exclude=n02,n03,n06,n07,n08,n14
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t67cond-embed-%j.out
# =============================================================================
# t67cond_embed.slurm — an earlier task, Task 1 steps 2+3.
#
# Produce 494+48 embeddings under bf16 AND float32 via the module extracted from the shipped
# task6.sif, then compute the conditioning statistics.
#
# PARTITION CHOICE: `l40s,a100`, NOT a bare `a100`. The earlier a100 pin was justified by
# apptainer availability and that rationale is void — the extract step moved to
# `--partition=cpu`, so this job needs no apptainer at all. Pinning a100 would queue us
# head-to-head against OUR OWN T2 k-fold folds, which sit on nvl,a100; adding l40s gives the
# scheduler somewhere else to put us. `--exclude` names only nvl nodes and is inert here —
# retained as a no-op guard in case the partition list is ever widened.
#
# NO `--qos` LINE — `normal` QOS schedules GPU fine under the 18-GPU cap.
#
# SIZING (revised at dispatch, 2026-08-07). The plan specified 12 CPU / 64 G / 3 h. That was
# oversized for the actual work — 542 single-modality forwards at 160^3, whose host-RAM
# footprint is a few GB — and CONVENTIONS records that an oversized `--mem` blocks backfill
# (a 200 G request once slipped a job a full day vs 96 G). Under depleted fair-share this job
# can only start via backfill, so the ask was cut to 4 CPU / 24 G / 1:30 (still ~3x the
# measured need). Job 2027638 was shrunk in place with `scontrol update` rather than
# cancelled and resubmitted, so its queue position and SubmitTime are preserved.
#
# EXIT CODES (distinct; no `|| true`, no grep-piped gate, no fallback default):
#   87  the extract job's artifacts are missing/empty
#   92  /scratch below 100 G available
#   98  a shipped .sif sha256 changed during the job
#   +   embed_shipped_path.py: 89 kwargs / 91 CUDA / 93 artifact / 94 counts / 95 equivalence
#       / 96 AST / 97 stem sha256;  conditioning_stats.py: 88 bf16 vacuity
# =============================================================================
set -uo pipefail

R=/scratch/<cluster-user>/cliu238/fomo26

# ── STEM / OUTPUT PASSTHROUGH ─────────────────────────────────
# Every var defaults to the v3 constant baked into the two python scripts, so a bare
# `sbatch cluster/slurm/t67cond_embed.slurm` with no environment is byte-identical to the
# 2026-08-07 v3 run (job 2027638). Set them to run a different pretrain stem WITHOUT
# touching the v3 evidence that documents the shipped Methods T6+7 container:
#   T67_STEM         absolute path (or symlink) to the pretrain checkpoint
#   T67_STEM_SHA     its sha256; embed_shipped_path.py die(97)s before AND after on mismatch
#   T67_STEM_RUN_ID  recorded into the manifest so the output self-identifies its stem
#   T67_OUT_DIR      embedding output dir      (v3: $R/t67cond/emb)
#   T67_MANIFEST     embedding manifest        (v3: $R/t67cond/embed_manifest.json)
#   T67_COND_JSON /  conditioning stats output (v3: $R/t67cond/conditioning_stats.{json,txt})
#   T67_COND_TXT
# NOTE the GPU requirement is real and is NOT the CONVENTIONS "CPU-only forwards -> cpu
# partition" case: embed_shipped_path.py die(91)s without CUDA, because the shipped embed()
# silently falls back to CPU float32 and would make the bf16 arm secretly float32.
export T67_OUT_DIR="${T67_OUT_DIR:-$R/t67cond/emb}"
export T67_MANIFEST="${T67_MANIFEST:-$R/t67cond/embed_manifest.json}"
export T67_COND_JSON="${T67_COND_JSON:-$R/t67cond/conditioning_stats.json}"
export T67_COND_TXT="${T67_COND_TXT:-$R/t67cond/conditioning_stats.txt}"
export T67_STEM_RUN_ID="${T67_STEM_RUN_ID:-89708}"
# T67_STEM / T67_STEM_SHA are deliberately NOT defaulted here — embed_shipped_path.py owns
# the v3 literals, so leaving them unset is what preserves today's behaviour exactly.
if [ -n "${T67_STEM:-}" ]; then export T67_STEM; fi
if [ -n "${T67_STEM_SHA:-}" ]; then export T67_STEM_SHA; fi
mkdir -p "$T67_OUT_DIR"

echo "=== t67cond embed  node=$(hostname)  job=${SLURM_JOB_ID:-none}  $(date -u +%FT%TZ) ==="
echo "T67_STEM=${T67_STEM:-<default v3 89708>}"
echo "T67_STEM_SHA=${T67_STEM_SHA:-<default v3 9919fb1e…dab1>}  T67_STEM_RUN_ID=${T67_STEM_RUN_ID}"
echo "T67_OUT_DIR=${T67_OUT_DIR}"
echo "T67_MANIFEST=${T67_MANIFEST}"
echo "T67_COND_JSON=${T67_COND_JSON}"
nvidia-smi || true   # informational banner ONLY; the real CUDA gate is in the driver (exit 91)

# --- disk gate ------------------------------------------------------------------
df -h /scratch
AVAIL_G=$(df -BG --output=avail /scratch | tail -1 | tr -dc '0-9')
echo "scratch avail = ${AVAIL_G} G"
if [ -z "$AVAIL_G" ] || [ "$AVAIL_G" -lt 100 ]; then
    echo "FATAL: /scratch below 100 G available (${AVAIL_G} G)" >&2
    exit 92
fi

# --- the extract job must have produced the shipped sources ----------------------
for f in $R/t67cond/shipped/predict_base.py $R/t67cond/shipped/task67_predict.py; do
    if [ ! -s "$f" ]; then
        echo "FATAL: $f missing or empty — run cluster/slurm/t67cond_extract.slurm first" >&2
        exit 87
    fi
done

# --- shipped .sif sha256 BEFORE ---------------------------------------------------
echo "=== shipped .sif sha256 BEFORE ==="
sha256sum $R/containers/task*.sif | tee $R/t67cond/sif_sha256_embed_before.txt

# NO `module load python/3.11.9` — that module no longer exists on this cluster (verified on
# cpu026, job 2027643). $R/fomo_env/bin/python is an absolute pin; no module is needed.
source $R/fomo_env/bin/activate

# --- work item A: the embeddings --------------------------------------------------
echo "=== embed_shipped_path.py ==="
$R/fomo_env/bin/python $R/cluster/t67cond/embed_shipped_path.py
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL: embed_shipped_path.py rc=$rc" >&2; exit $rc; fi

# --- work items B + C: the conditioning statistics --------------------------------
echo "=== conditioning_stats.py ==="
$R/fomo_env/bin/python $R/cluster/t67cond/conditioning_stats.py
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL: conditioning_stats.py rc=$rc" >&2; exit $rc; fi

# --- shipped .sif sha256 AFTER -----------------------------------------------------
echo "=== shipped .sif sha256 AFTER ==="
sha256sum $R/containers/task*.sif > $R/t67cond/sif_sha256_embed_after.txt
if ! diff -q $R/t67cond/sif_sha256_embed_before.txt $R/t67cond/sif_sha256_embed_after.txt; then
    echo "FATAL: a shipped .sif changed during the embed job" >&2
    diff $R/t67cond/sif_sha256_embed_before.txt $R/t67cond/sif_sha256_embed_after.txt >&2
    exit 98
fi
echo "all 7 shipped .sif byte-identical"

echo "=== EMBED JOB OK $(date -u +%FT%TZ) ==="
