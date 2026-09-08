#!/bin/bash
# dispatch_t4_ep600.sh — an earlier task: OWNER-APPROVED T4 training-length probe.
#
# Dispatches 3 k-fold folds ({5,2,0} — exactly the shipped task4_kfold3.sif membership)
# retrained at training.epochs=600 vs the locked 30, single-variable (plus a recorded fixed
# training.seed=0), ARM=v3ep600, through cluster/slurm/finetune_kfold_multiarm.slurm.
#
# OWNER SANCTION (2026-08-12, verbatim "跑 pre-flight + 3 折探针"): ~183 GPU-h approved for
# exactly this probe, explicitly reopening Phase 17's layer2_recommended=False. STILL
# FORBIDDEN: Synapse writes, .sif builds, attempt-budget spend, edits to the locked preregs
# (t4_layer_gates_prereg.json / t4_m2_headtohead_prereg.json).
#
# PRECONDITION (asserted below): the locked probe prereg
# cluster/t4_epochs_probe_prereg_20260812.json exists on this cluster — committed to git on
# the Mac BEFORE this script is ever run (git history proves prereg < dispatch ordering).
#
# WALLTIME DERIVATION: 600 ep x ~6.5 min/ep worst-node ≈ 65 h vs --time=2-23:00:00 = 71 h
# (~8% margin); nominal nvl rate ≈ 61 h/fold ≈ the owner-approved 183 GPU-h over 3 folds.
# The wrapper's own baked #SBATCH --time=4:00:00 MUST be CLI-overridden or every job
# TIMEOUTs at 4 h.
#
# EXCLUDE UNION: a CLI --exclude REPLACES (does not add to) the wrapper's baked list
# (n02,n03,n06,n07,n08,n09,n14 — missing h04, found dead 2026-08-09), so the full union
# n02,n03,n06,n07,n08,n09,n14,h04 is passed explicitly on every sbatch.
#
# Every assertion FATALs loudly (exit 1 with a named reason) — RAISE, never fail-closed-silent.
#
# Usage (Mac orchestrates): ssh dsai "bash -l /scratch/<cluster-user>/cliu238/fomo26/cluster/kfold_cv/dispatch_t4_ep600.sh"
set -uo pipefail

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
WRAPPER=$FOMO_ROOT/cluster/slurm/finetune_kfold_multiarm.slurm
PREREG=$FOMO_ROOT/cluster/t4_epochs_probe_prereg_20260812.json
JOBMAP=$FOMO_ROOT/cluster/kfold_cv/t4_ep600_jobs.txt
DRYLOG=$FOMO_ROOT/cluster/kfold_cv/t4_ep600_dryrun.log
RESULTS_DIR=$FOMO_ROOT/cluster/kfold_cv/results_multiarm
CKPT_DIR=$FOMO_ROOT/cluster/kfold_cv/results_multiarm_ckpts
TASK=SEG010_FOMO26_TrigeminalNeuralgia
KIND=seg
ARM=v3ep600
CKPT_SPEC="checkpoint_run_id=89708"
FOLDS="5 2 0"
KFOLD=8
EXCLUDE_NODES=n02,n03,n06,n07,n08,n09,n14,h04
WALLTIME=2-23:00:00
cd "$FOMO_ROOT"

echo "=== T4 epochs-600 probe dispatch: arm=${ARM} task=${TASK} folds={${FOLDS// /,}} $(date -u +%FT%TZ) ==="

# ── STAGE 2: ENVIRONMENT GUARD ───────────────────────────────────────────────────────────
# Distinguishes "env not loaded on this host" from "override didn't resolve" so a broken
# login-node env can never be misread as a Hydra mechanism limitation.
if ! type module >/dev/null 2>&1; then
    source /etc/profile 2>/dev/null || true
fi
if type module >/dev/null 2>&1; then
    module purge 2>/dev/null || true
    module load gcc/9.3.0 python/3.11.9 || echo "WARN: module load gcc/9.3.0 python/3.11.9 failed -- continuing to venv activation" >&2
else
    echo "WARN: 'module' unavailable on this host even after sourcing /etc/profile -- continuing; the venv may still work" >&2
fi
source "$FOMO_ROOT/fomo_env/bin/activate"
set -a; source "$FOMO_ROOT/.env"; set +a
if ! command -v asp_finetune_seg >/dev/null 2>&1; then
    echo "FATAL[env-guard]: asp_finetune_seg is not on PATH after module load + fomo_env activation on $(hostname) -- the asparagus env is not loaded on this host. This is an ENVIRONMENT failure, NOT a Hydra override mechanism limitation. Fallback (pre-authorized): submit this script as a 15-min cpu-partition job (sbatch --partition=cpu --account=<cluster-user> --time=00:15:00 --wrap \"bash -l $FOMO_ROOT/cluster/kfold_cv/dispatch_t4_ep600.sh\")." >&2
    exit 1
fi
echo "ENV GUARD OK: asp_finetune_seg=$(command -v asp_finetune_seg) on $(hostname)"

# ── STAGE 3: PRE-FLIGHT A — locked prereg is the dispatch precondition ───────────────────
if [ ! -f "$PREREG" ]; then
    echo "FATAL[preflight-A]: locked probe prereg not found at ${PREREG} -- the prereg must be committed to git AND staged onto this cluster path BEFORE any dispatch. Refusing." >&2
    exit 1
fi
if ! grep -q '"locked": true' "$PREREG"; then
    echo "FATAL[preflight-A]: ${PREREG} exists but does not contain '\"locked\": true' -- refusing to dispatch against an unlocked pre-registration." >&2
    exit 1
fi
echo "PRE-FLIGHT A OK: locked prereg present at ${PREREG}"

# ── STAGE 4: PRE-FLIGHT B — baseline 30ep anchors must exist for ALL of folds 5,2,0 ──────
# Fold 5 was never sighted before this script -- this is the hard assert, not an assumption.
for f in $FOLDS; do
    BJSON=$RESULTS_DIR/v3__${TASK}_fold${f}_best.json
    BCKPT=$CKPT_DIR/v3__${TASK}_fold${f}_best.ckpt
    if [ ! -s "$BJSON" ]; then
        echo "FATAL[preflight-B]: baseline 30ep anchor MISSING or EMPTY: ${BJSON} -- the paired 600-vs-30 comparison has no fold-${f} control. Refusing to dispatch." >&2
        exit 1
    fi
    if [ ! -s "$BCKPT" ]; then
        echo "FATAL[preflight-B]: baseline 30ep preserved checkpoint MISSING or EMPTY: ${BCKPT} -- the fold-${f} control cannot be scored by the follow-up screen. Refusing to dispatch." >&2
        exit 1
    fi
    echo "PRE-FLIGHT B OK fold=${f}: $(ls -la "$BJSON" | awk '{print $5}') B json + $(ls -la "$BCKPT" | awk '{print $5}') B ckpt"
done

# ── STAGE 5: PRE-FLIGHT C — refuse stale v3ep600 artifacts (stale-confusion refuse) ──────
STALE=$(ls ${RESULTS_DIR}/${ARM}__SEG010* ${CKPT_DIR}/${ARM}__SEG010* 2>/dev/null | wc -l | tr -d ' ')
if [ "$STALE" -ne 0 ]; then
    echo "FATAL[preflight-C]: ${STALE} pre-existing ${ARM}__SEG010* artifact(s) found under results_multiarm/ or results_multiarm_ckpts/ -- this dispatch would be confusable with a stale prior run's output. Inspect/clear manually before re-running:" >&2
    ls ${RESULTS_DIR}/${ARM}__SEG010* ${CKPT_DIR}/${ARM}__SEG010* 2>/dev/null >&2
    exit 1
fi
echo "PRE-FLIGHT C OK: zero pre-existing ${ARM}__SEG010* artifacts"

# ── STAGE 6: PRE-FLIGHT D — pool headroom (the 2026-07-03 Errno-28 full-pool incident
# killed a 68 h pretrain; a 65 h train must not start into a filling pool) ────────────────
df -Pk /scratch
AVAIL_KB=$(df -Pk /scratch | awk 'NR==2 {print $4}')
FLOOR_KB=1073741824   # 1 TiB in KB
if [ -z "${AVAIL_KB:-}" ] || ! echo "$AVAIL_KB" | grep -qE '^[0-9]+$'; then
    echo "FATAL[preflight-D]: could not parse available KB from 'df -Pk /scratch' (got '${AVAIL_KB:-}') -- refusing to guess pool headroom." >&2
    exit 1
fi
if [ "$AVAIL_KB" -lt "$FLOOR_KB" ]; then
    echo "FATAL[preflight-D]: /scratch available ${AVAIL_KB} KB < floor ${FLOOR_KB} KB (1 TiB) -- a ~65 h training must not start into a filling pool (2026-07-03 Errno-28 precedent). Refusing." >&2
    exit 1
fi
echo "PRE-FLIGHT D OK: /scratch avail ${AVAIL_KB} KB >= 1 TiB floor"

# ── STAGE 7: DRY-RUN GATE (BEFORE any sbatch) ─────────────────────────────────────────────
# Mirrors dispatch_t4_kfold.sh:104-119's exact command shape (omits hydra.run.dir -- harmless
# for value resolution). This is the first-ever live proof of the duplicate-key
# EXTRA_OVERRIDES path: 16-03's epochs=50 dry-run never executed (its trigger read false).
echo "=== DRY-RUN GATE: --cfg job with duplicate training.epochs override, BEFORE any sbatch ==="
set -f
DRYRUN_OUT=$(HYDRA_FULL_ERROR=1 asp_finetune_seg task=SEG010_FOMO26_TrigeminalNeuralgia \
    checkpoint_run_id=89708 +model=resenc_unet_b load_checkpoint_name=last.ckpt \
    model.finetune_lr=1e-4 training.epochs=30 training.warmup_epochs=4 \
    training.decoder_warmup_epochs=2 hardware.num_devices=1 hardware.num_workers=8 \
    training.batch_size=8 data.train_split=kfold8_f5_train data.test_split=kfold8_f5_TEST \
    data.fold=0 logger.wandb_logging=false training.epochs=600 training.seed=0 --cfg job 2>&1)
DRYRUN_RC=$?
set +f
printf '%s\n' "$DRYRUN_OUT" > "$DRYLOG"
echo "dry-run rc=${DRYRUN_RC}; full output tee'd to ${DRYLOG}"
if [ "$DRYRUN_RC" -ne 0 ]; then
    echo "FATAL[dry-run]: --cfg job exited rc=${DRYRUN_RC} -- config composition itself failed (see ${DRYLOG}). Never sbatch an unverified config." >&2
    exit 1
fi
# 16-03's own grep pattern, hardened: parse the whole value token (awk $2), never the first
# integer in the line -- 'seed: ${random:0,1000000}' would false-positive a naive [0-9]+ grep.
EPOCHS_LINE=$(printf '%s\n' "$DRYRUN_OUT" | grep -A 80 "^training:" | grep -m1 -E "^[[:space:]]+epochs:")
SEED_LINE=$(printf '%s\n' "$DRYRUN_OUT" | grep -A 80 "^training:" | grep -m1 -E "^[[:space:]]+seed:")
RESOLVED_EPOCHS=$(printf '%s\n' "$EPOCHS_LINE" | awk '{print $2}')
RESOLVED_SEED=$(printf '%s\n' "$SEED_LINE" | awk '{print $2}')
echo "RESOLVED training.epochs (from --cfg job dry-run, printed BEFORE any sbatch call) = ${RESOLVED_EPOCHS:-UNKNOWN}"
echo "RESOLVED training.seed   (from --cfg job dry-run, printed BEFORE any sbatch call) = ${RESOLVED_SEED:-UNKNOWN}"
if [ "${RESOLVED_EPOCHS:-}" != "600" ] || [ "${RESOLVED_SEED:-}" != "0" ]; then
    echo "MECHANISM LIMITATION: --cfg job dry-run did NOT resolve training.epochs to 600 AND training.seed to 0 (got epochs='${RESOLVED_EPOCHS:-UNKNOWN}' seed='${RESOLVED_SEED:-UNKNOWN}') -- the duplicate-key override does not take effect the way this CLI shape appends it. NOT dispatching; this is a discovered mechanism limitation, not a silent skip. Pre-authorized fallback: copy the wrapper to cluster/slurm/finetune_kfold_ep600.slurm changing ONLY the seg branch's training.epochs=30 to 600, re-run this dry-run against that shape, and point WRAPPER at the copy." >&2
    exit 1
fi
echo "DRY-RUN GATE OK: resolved epochs=600 seed=0 -- clearing to dispatch"

# ── STAGE 8: DISPATCH — 3 folds, ARM=v3ep600, PRESERVE_CKPT=1 + KEEP_CKPT=1 ──────────────
{
    echo "# t4_ep600_jobs dispatched $(date -u +%FT%TZ)"
    echo "# arm=${ARM} task=${TASK} kfold=${KFOLD} folds={${FOLDS// /,}} seed=0 epochs=600"
    echo "# wrapper_path_used=${WRAPPER} (EXTRA_OVERRIDES duplicate-key path, dry-run-proven resolved epochs=600 seed=0; fallback wrapper copy NOT needed)"
    echo "# sbatch CLI: --parsable --exclude=${EXCLUDE_NODES} --time=${WALLTIME} --job-name=t4ep600-fN (account=<cluster-user> inherited from wrapper #SBATCH; NO --qos)"
    echo "# env per job: PRESERVE_CKPT=1 KEEP_CKPT=1 EXTRA_OVERRIDES='training.epochs=600 training.seed=0'"
} > "$JOBMAP"
DISPATCHED=0
JID_LIST=""
for f in $FOLDS; do
    jid=$(ARM="$ARM" CKPT_SPEC="$CKPT_SPEC" TASK="$TASK" KIND="$KIND" FOLD="$f" KFOLD="$KFOLD" \
          PRESERVE_CKPT=1 KEEP_CKPT=1 \
          EXTRA_OVERRIDES="training.epochs=600 training.seed=0" \
          sbatch --parsable --exclude="$EXCLUDE_NODES" --time="$WALLTIME" \
            --job-name=t4ep600-f${f} "$WRAPPER")
    case "${jid:-}" in ''|*[!0-9]*) jid="" ;; esac
    if [ -n "$jid" ]; then
        DISPATCHED=$((DISPATCHED + 1))
        JID_LIST="${JID_LIST:+${JID_LIST},}${jid}"
        echo "arm=${ARM} fold=${f} job_id=${jid}" >> "$JOBMAP"
        echo "  fold=${f} -> job_id=${jid}"
    else
        echo "arm=${ARM} fold=${f} job_id=SUBMIT_FAILED" >> "$JOBMAP"
        echo "  fold=${f} -> SUBMIT_FAILED" >&2
    fi
done
echo "Dispatched: ${DISPATCHED} of 3"
if [ "$DISPATCHED" -ne 3 ]; then
    echo "FATAL[dispatch]: only ${DISPATCHED} of 3 folds submitted -- inspect the SUBMIT_FAILED lines in ${JOBMAP} before any retry (jobs already submitted are LIVE; do not blindly re-run this script)." >&2
    exit 1
fi

# ── STAGE 9: SNAPSHOT — live queue state appended to the jobmap as comment lines ─────────
{
    echo "#"
    echo "# squeue snapshot $(date -u +%FT%TZ) (RUNNING, or PENDING with reason -- both acceptable terminal states for the dispatch task):"
    squeue -j "$JID_LIST" -o "%i %T %R %S" 2>&1 | sed 's/^/# /'
    echo "#"
    echo "# RESUME (follow-up task, ~2026-08-14 or when all 3 folds land): see docs/t4_epochs_probe_dispatch_20260812.md"
    echo "# -- disk-verify results_multiarm/${ARM}__${TASK}_fold{5,2,0}_best.json + results_multiarm_ckpts/${ARM}__${TASK}_fold{5,2,0}_best.ckpt,"
    echo "# -- then score BOTH arms in ONE GPU job (t4_kfold_screen.py --arm v3ep600 / --arm v3, folds 5 2 0),"
    echo "# -- then gate on Mac/fomo_env via t4_arm_pair_gate.py --gate-name m2_headtohead --prereg cluster/t4_epochs_probe_prereg_20260812.json."
} >> "$JOBMAP"

echo "=== T4_EP600_DISPATCH COMPLETE $(date -u +%FT%TZ) ==="
echo "JOBMAP=${JOBMAP}"
cat "$JOBMAP"
