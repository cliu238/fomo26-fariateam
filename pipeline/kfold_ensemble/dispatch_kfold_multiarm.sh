#!/bin/bash
# dispatch_kfold_multiarm.sh — an earlier task cont. Comprehensive multi-arm
# k-fold CV encoder comparison: 9 arms × official T1/T2/T4/T5 × K=8 folds
# (~288 finetunes) + afterany collector. snap100 added later (gated on 890708).
#
#   ssh dsai "bash   /scratch/<cluster-user>/cliu238/fomo26/cluster/kfold_cv/dispatch_kfold_multiarm.sh"
#   ssh dsai "DRYRUN=1 bash /scratch/.../dispatch_kfold_multiarm.sh"   # build splits + compose 1, no submit
#
# PAPER-TRACK / EVAL-ONLY: v3=89708 stem + 7 .sif UNTOUCHED; no fold head submitted.
set -uo pipefail
FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
WRAPPER=$FOMO_ROOT/cluster/slurm/finetune_kfold_multiarm.slurm
COLLECTOR=$FOMO_ROOT/cluster/slurm/collect_kfold_multiarm.slurm
SPLIT_GEN=$FOMO_ROOT/cluster/kfold_cv/build_kfold_splits.py
LINKDIR=$FOMO_ROOT/cluster/v3full_curve
JOBMAP=$FOMO_ROOT/cluster/kfold_cv/kfold_multiarm_jobs.txt
K=8
cd $FOMO_ROOT
set -a; source $FOMO_ROOT/.env; set +a

declare -A KIND
KIND[CLS002_FOMO26_Infarct]=cls
KIND[CLS003_FOMO26_Polymicrogyria]=cls
KIND[SEG009_FOMO26_Meningioma]=seg
KIND[SEG010_FOMO26_TrigeminalNeuralgia]=seg
TASK_ORDER=(CLS002_FOMO26_Infarct CLS003_FOMO26_Polymicrogyria SEG009_FOMO26_Meningioma SEG010_FOMO26_TrigeminalNeuralgia)

# candidate symlinks (idempotent, comma-free path so Hydra composes)
declare -A RUNID
RUNID[c1recon025]=990524; RUNID[v1lejepa]=980284; RUNID[recon005]=683335
RUNID[recon003]=541080;   RUNID[cxxmodal]=429236; RUNID[densev1]=96558
for a in "${!RUNID[@]}"; do
    real=$(find models -path "*run_id=${RUNID[$a]}/checkpoints/last.ckpt" 2>/dev/null | head -1)
    [ -z "$real" ] && { echo "FATAL: no last.ckpt for $a run_id=${RUNID[$a]}"; exit 1; }
    ln -sf "$FOMO_ROOT/$real" "$LINKDIR/cand_${a}.ckpt"
done

declare -A SPEC
SPEC[v3]="checkpoint_run_id=89708"
SPEC[snap78]="checkpoint_path=$LINKDIR/v3full_step36972.ckpt"
SPEC[R0]="checkpoint_run_id=517521"
SPEC[c1recon025]="checkpoint_path=$LINKDIR/cand_c1recon025.ckpt"
SPEC[v1lejepa]="checkpoint_path=$LINKDIR/cand_v1lejepa.ckpt"
SPEC[recon005]="checkpoint_path=$LINKDIR/cand_recon005.ckpt"
SPEC[recon003]="checkpoint_path=$LINKDIR/cand_recon003.ckpt"
SPEC[cxxmodal]="checkpoint_path=$LINKDIR/cand_cxxmodal.ckpt"
SPEC[densev1]="checkpoint_path=$LINKDIR/cand_densev1.ckpt"
ARMS=(v3 snap78 R0 c1recon025 v1lejepa recon005 recon003 cxxmodal densev1)

echo "=== BUILD kfold${K} SPLITS (all 4 tasks) ==="
declare -A KUSED
for task in "${TASK_ORDER[@]}"; do
    OUT=$(python3 "$SPLIT_GEN" --task "$task" --kind "${KIND[$task]}" --k $K --seed 42 --data-root "$ASPARAGUS_DATA" 2>&1)
    echo "$OUT" | grep -E "K_USED|DISJOINT_CHECK"
    ku=$(echo "$OUT" | grep -oE "K_USED=[0-9]+" | head -1 | cut -d= -f2)
    KUSED[$task]=${ku:-0}
done

if [ "${DRYRUN:-0}" = "1" ]; then
    echo "=== DRYRUN compose: arm=v3 task=CLS002 fold=0 ==="
    ARM=v3 CKPT_SPEC="${SPEC[v3]}" TASK=CLS002_FOMO26_Infarct KIND=cls FOLD=0 KFOLD="${KUSED[CLS002_FOMO26_Infarct]}" \
      bash -c '
        source $0/fomo_env/bin/activate; set -a; source $0/.env; set +a
        HYDRA_FULL_ERROR=1 asp_finetune_cls task=$TASK $CKPT_SPEC +model=resenc_unet_b_clsreg \
          load_checkpoint_name=last.ckpt model.finetune_lr=1e-4 training.epochs=30 training.warmup_epochs=4 \
          hardware.num_devices=1 hardware.num_workers=8 training.batch_size=8 \
          data.train_split=kfold${KFOLD}_f0_train data.test_split=kfold${KFOLD}_f0_TEST data.fold=0 \
          logger.wandb_logging=false --cfg job 2>&1 | grep -E "train_split|checkpoint_run_id|cls_net|test_split" | head' "$FOMO_ROOT"
    echo "would submit ~$(( ${#ARMS[@]} * ${#TASK_ORDER[@]} * K )) jobs (9 arms x 4 tasks x ${K} folds)"
    exit 0
fi

echo "# kfold_multiarm_jobs $(date -u +%FT%TZ)" > "$JOBMAP"
ALLIDS=()
for task in "${TASK_ORDER[@]}"; do
    ku=${KUSED[$task]:-0}
    [ "$ku" -lt 1 ] && { echo "SKIP $task (no splits)"; continue; }
    # cls needs only ~40G host RAM; seg dataloader needs 128G. Command-line --mem
    # overrides the wrapper's #SBATCH --mem=128G -> lighter cls jobs backfill faster.
    MEM=$([ "${KIND[$task]}" = cls ] && echo 64G || echo 128G)
    for arm in "${ARMS[@]}"; do
        for f in $(seq 0 $((ku - 1))); do
            jid=$(ARM="$arm" CKPT_SPEC="${SPEC[$arm]}" TASK="$task" KIND="${KIND[$task]}" FOLD="$f" KFOLD="$ku" sbatch --parsable --mem=$MEM "$WRAPPER")
            if [ -n "${jid:-}" ]; then ALLIDS+=("$jid"); echo "arm=$arm task=$task fold=$f job_id=$jid" >> "$JOBMAP"
            else echo "arm=$arm task=$task fold=$f job_id=SUBMIT_FAILED" >> "$JOBMAP"; fi
        done
    done
done
JOINED=$(IFS=:; echo "${ALLIDS[*]}")
if [ -n "$JOINED" ]; then COLL=$(sbatch --parsable --dependency=afterany:${JOINED} "$COLLECTOR"); else COLL="NO_JOBS"; fi
echo "=== KFOLD_MULTIARM $(date -u +%FT%TZ) ==="
echo "TOTAL=${#ALLIDS[@]}  COLLECTOR=$COLL  JOBMAP=$JOBMAP"
echo "first=${ALLIDS[0]:-NA} last=${ALLIDS[${#ALLIDS[@]}-1]:-NA}"
