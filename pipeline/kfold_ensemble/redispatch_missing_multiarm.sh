#!/bin/bash
# redispatch_missing_multiarm.sh — after salvage, re-train ONLY the (arm,task,fold)
# combos that could not be salvaged: seg T4 folds not yet run + cls folds whose
# best.ckpt was lost. Uses the FIXED finetune_kfold_multiarm.slurm (own-run_id
# attribution). Skips anything already covered in results_multiarm/ AND anything in
# the cls salvage worklist (those are handled by cls_salvage_infer.slurm).
#
#   ssh dsai "bash /scratch/.../cluster/kfold_cv/redispatch_missing_multiarm.sh"
#
# EVAL-ONLY: v3=89708 stem + 7 .sif untouched; no fold head submitted.
set -uo pipefail
FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
WRAPPER=$FOMO_ROOT/cluster/slurm/finetune_kfold_multiarm.slurm
RES=$FOMO_ROOT/cluster/kfold_cv/results_multiarm
LINKDIR=$FOMO_ROOT/cluster/v3full_curve
JOBMAP=$FOMO_ROOT/cluster/kfold_cv/missing_multiarm_jobs.txt
K=8
cd $FOMO_ROOT
set -a; source $FOMO_ROOT/.env; set +a

declare -A KIND
KIND[CLS002_FOMO26_Infarct]=cls; KIND[CLS003_FOMO26_Polymicrogyria]=cls
KIND[SEG009_FOMO26_Meningioma]=seg; KIND[SEG010_FOMO26_TrigeminalNeuralgia]=seg
TASKS=(CLS002_FOMO26_Infarct CLS003_FOMO26_Polymicrogyria SEG009_FOMO26_Meningioma SEG010_FOMO26_TrigeminalNeuralgia)

declare -A SPEC
SPEC[v3]="checkpoint_run_id=89708"
SPEC[snap78]="checkpoint_path=$LINKDIR/v3full_step36972.ckpt"
SPEC[R0]="checkpoint_run_id=517521"
for a in c1recon025 v1lejepa recon005 recon003 cxxmodal densev1; do SPEC[$a]="checkpoint_path=$LINKDIR/cand_${a}.ckpt"; done
ARMS=(v3 snap78 R0 c1recon025 v1lejepa recon005 recon003 cxxmodal densev1)

# combos already handled by the cls offline-infer salvage (skip — do NOT retrain)
declare -A SALVAGED_CLS
while IFS=$'\t' read -r a t f ck; do [ -n "$a" ] && SALVAGED_CLS["${a}__${t}__${f}"]=1; done < cluster/kfold_cv/cls_salvage_worklist.txt

# combos ALREADY submitted in a prior (possibly-interrupted) run of this script —
# skip so re-running never double-submits. Append to the jobmap, do NOT truncate.
declare -A ALREADY
if [ -f "$JOBMAP" ]; then
    while read -r line; do
        case "$line" in
            arm=*\ job_id=[0-9]*) k=$(echo "$line" | sed -E "s/arm=([^ ]+) task=([^ ]+) fold=([0-9]+).*/\1__\2__\3/"); ALREADY["$k"]=1 ;;
        esac
    done < "$JOBMAP"
fi
echo "# missing_multiarm_jobs (resumed) $(date -u +%FT%TZ)  already_submitted=${#ALREADY[@]}" >> "$JOBMAP"
ALLIDS=()
for task in "${TASKS[@]}"; do
    kind="${KIND[$task]}"
    suffix=$([ "$kind" = cls ] && echo probs || echo best)
    mem=$([ "$kind" = cls ] && echo 64G || echo 128G)
    for arm in "${ARMS[@]}"; do
        for f in $(seq 0 $((K-1))); do
            # already have a result file?  -> skip
            [ -f "$RES/${arm}__${task}_fold${f}_${suffix}.json" ] && continue
            # cls combo already covered by the offline-infer salvage? -> skip (infer job handles it)
            if [ "$kind" = cls ] && [ -n "${SALVAGED_CLS[${arm}__${task}__${f}]:-}" ]; then continue; fi
            # already submitted in a prior run of this script? -> skip (no double-submit)
            [ -n "${ALREADY[${arm}__${task}__${f}]:-}" ] && continue
            jid=$(ARM="$arm" CKPT_SPEC="${SPEC[$arm]}" TASK="$task" KIND="$kind" FOLD="$f" KFOLD="$K" sbatch --parsable --mem=$mem "$WRAPPER")
            if [ -n "${jid:-}" ]; then ALLIDS+=("$jid"); echo "arm=$arm task=$task fold=$f job_id=$jid" >> "$JOBMAP"
            else echo "arm=$arm task=$task fold=$f job_id=SUBMIT_FAILED" >> "$JOBMAP"; fi
        done
    done
done
echo "=== REDISPATCH_MISSING $(date -u +%FT%TZ) ==="
echo "MISSING_RETRAIN=${#ALLIDS[@]}  JOBMAP=$JOBMAP"
echo "first=${ALLIDS[0]:-NA} last=${ALLIDS[${#ALLIDS[@]}-1]:-NA}"
