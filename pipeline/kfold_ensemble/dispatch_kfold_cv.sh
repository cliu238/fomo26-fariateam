#!/bin/bash
# dispatch_kfold_cv.sh — SINGLE-ssh-session dispatch of the k-fold CV audit
# builds real disjoint k-fold splits for the 4
# official finetune tasks, then submits ~20 fold finetunes (4 tasks x
# K_USED folds each) + 1 afterany collector, all from ONE bash loop.
#
# WHY one session: issuing ~20 separate ssh/sbatch calls trips the >30-rapid-
# SSH throttle (bit an earlier task). Run this whole file in ONE ssh:
#   ssh dsai "bash /scratch/<cluster-user>/cliu238/fomo26/cluster/kfold_cv/dispatch_kfold_cv.sh"
#
# NOTE: this script does NOT dry-run (the plan runs cls+seg --cfg job dry-runs
# separately, on the login node, BEFORE invoking this script).
#
# Prints a machine-readable JOBMAP block so the caller captures all IDs from
# one stdout. PAPER-TRACK / DIAGNOSTIC ONLY: v3=89708 submission stem UNTOUCHED.

set -uo pipefail    # NOT -e: a single sbatch/build hiccup should not abort the whole sweep

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
WRAPPER=$FOMO_ROOT/cluster/slurm/finetune_kfold_cv.slurm
COLLECTOR_SLURM=$FOMO_ROOT/cluster/slurm/collect_kfold_cv.slurm
SPLIT_GEN=$FOMO_ROOT/cluster/kfold_cv/build_kfold_splits.py
cd $FOMO_ROOT

set -a
source $FOMO_ROOT/.env
set +a

# task -> kind  (per <interfaces> — the 4 official finetune datasets)
declare -A TASK_KIND
TASK_KIND[CLS002_FOMO26_Infarct]="cls"
TASK_KIND[SEG009_FOMO26_Meningioma]="seg"
TASK_KIND[SEG010_FOMO26_TrigeminalNeuralgia]="seg"
TASK_KIND[CLS003_FOMO26_Polymicrogyria]="cls"

ALLIDS=()
MAP=()

echo "=== BUILDING REAL K-FOLD SPLITS ==="
declare -A K_USED_FOR_TASK
for task in "${!TASK_KIND[@]}"; do
    kind="${TASK_KIND[$task]}"
    echo "--- ${task} (kind=${kind}) ---"
    OUT=$(python3 "$SPLIT_GEN" --task "$task" --kind "$kind" --k 5 --seed 42 --data-root "$ASPARAGUS_DATA")
    rc=$?
    echo "$OUT"
    if [ $rc -ne 0 ]; then
        echo "ERROR: split generation FAILED for ${task} (exit ${rc}) — skipping its fold dispatch."
        continue
    fi
    k_used=$(echo "$OUT" | grep -oE 'K_USED=[0-9]+' | head -1 | cut -d= -f2)
    if [ -z "$k_used" ]; then
        echo "ERROR: could not parse K_USED for ${task} — skipping its fold dispatch."
        continue
    fi
    K_USED_FOR_TASK[$task]=$k_used
done

echo ""
echo "=== SUBMITTING FOLD FINETUNES ==="
for task in "${!TASK_KIND[@]}"; do
    kind="${TASK_KIND[$task]}"
    k_used="${K_USED_FOR_TASK[$task]:-}"
    if [ -z "$k_used" ]; then
        echo "SKIP: ${task} — no K_USED (split generation failed above)"
        continue
    fi
    for fold in $(seq 0 $((k_used - 1))); do
        jid=$(TASK="$task" KIND="$kind" FOLD="$fold" sbatch --parsable "$WRAPPER")
        rc=$?
        if [ $rc -ne 0 ] || [ -z "$jid" ]; then
            MAP+=("task=$task kind=$kind fold=$fold job_id=SUBMIT_FAILED")
        else
            ALLIDS+=("$jid")
            MAP+=("task=$task kind=$kind fold=$fold job_id=$jid")
        fi
        echo "JOB task=$task fold=$fold id=${jid:-SUBMIT_FAILED}"
    done
done

# afterany dependency on all successfully-submitted finetunes (colon-joined)
JOINED=$(IFS=:; echo "${ALLIDS[*]}")
if [ -n "$JOINED" ]; then
    COLL_ID=$(sbatch --parsable --dependency=afterany:${JOINED} "$COLLECTOR_SLURM")
else
    COLL_ID="NO_FINETUNES_SUBMITTED"
fi

echo ""
echo "=== DISPATCH_KFOLD_CV JOBMAP BEGIN ==="
for line in "${MAP[@]}"; do
    echo "$line"
done
echo "COLLECTOR=$COLL_ID"
echo "TOTAL_FINETUNES=${#ALLIDS[@]}"
for task in "${!K_USED_FOR_TASK[@]}"; do
    echo "K_USED task=${task} k=${K_USED_FOR_TASK[$task]}"
done
echo "=== DISPATCH_KFOLD_CV JOBMAP END ==="
