#!/bin/bash
#SBATCH --job-name=fomo26-ft-t3-3arm16seed
#SBATCH --partition=nvl,a100 # DROP l40s — its 44GB caused the prior seed2 CUDA-OOM
#SBATCH --account=<cluster-user> # 7/1 quarterly reset refreshed <cluster-user>
                                       # (deliberately NO Quality-of-Service directive — normal scheduling handles GPU under the 18-cap)
#SBATCH --exclude=n06,n07,n09          # see the exclude ledger immediately below — do NOT shorten this list
# ─── NODE-EXCLUDE LEDGER (last edited 2026-08-17, an earlier task) ──────
#   n06  bad GPU-init ("No CUDA GPUs available"); killed 2026-07-22 jobs.
#   n07  SILENT KILLER, added 2026-07-31: killed 18 jobs in ~17 s each, exit 0:0,
#        no best.json written, and sacct still reported COMPLETED.
#   n09  SILENT KILLER, ADDED 2026-08-17. A live `sbatch --test-only` carrying the
#        OLD list placed a job on n09 — i.e. the old list let the job through to a
#        node of exactly n07's failure class (dies in ~20 s, writes no best.json,
#        sacct says COMPLETED). It also killed job 1983889.
#   REMOVED 2026-08-17: n02 and n03. Neither node exists on this cluster any more
#        (live `sinfo`). sbatch still ACCEPTS a name for a non-existent node, so
#        they were inert rather than harmful — but they made the list look current
#        when it was not, which is how n09 stayed off it.
#   ⚠️  A command-line exclude flag REPLACES this header list; it does NOT union
# with it. Dispatch scripts must
#        therefore pass NO exclude flag at all and rely on this header. Fixing it
#        here is deliberate and durable: five dispatch scripts plus the auto-firing
#        xmodal sentinel share this wrapper. Precedent: commits caada68, 399cd4e.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11             # a100: 11 CPU/GPU × 1 GPU (DefCpuPerGPU=11); nvl has 31 (fine)
#SBATCH --mem=64G                      # modest aids backfill of 48 jobs; ~36GB RSS observed at workers=8
#SBATCH --time=6:00:00                 # epochs=50 on REGR002 (n_train ~395); full 6h (NOT 3h — prior trim → TIMEOUT)
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/ft-t3-3arm-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/ft-t3-3arm-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 — v3-undertraining probe: 3-arm / 16-seed T3
# brain-age reg-finetune. ONE generalized wrapper drives all 3 arms × 16 seeds
# with an IDENTICAL locked recipe — only the checkpoint spec (CKPT_SPEC) differs.
#
# PAPER-TRACK / EVAL-ONLY: the v3=89708 submission stem is UNTOUCHED (read-only
# checkpoint load). No finetuned head from this probe is ever submitted.
#
# THE THREE ARMS (only the checkpoint spec differs — everything else identical):
#   v3   → CKPT_SPEC="checkpoint_run_id=89708"    (+ load_checkpoint_name=last.ckpt)
#   snap → CKPT_SPEC="checkpoint_path=/scratch/<cluster-user>/cliu238/fomo26/cluster/v3full_curve/v3full_step36972.ckpt"
#   r0   → CKPT_SPEC="checkpoint_run_id=517521"   (+ load_checkpoint_name=last.ckpt)
#   (checkpoint_run_id and checkpoint_path are MUTUALLY EXCLUSIVE — never both;
#    load_checkpoint_name is added ONLY for the checkpoint_run_id arms.)
#
# USAGE (driven by dispatch_16seed.sh — do NOT hardcode arm/seed):
#   ARM=v3   SEED=0 CKPT_SPEC="checkpoint_run_id=89708"  sbatch cluster/slurm/finetune_task3_3arm_16seed.slurm
#   ARM=snap SEED=0 CKPT_SPEC="checkpoint_path=/.../v3full_step36972.ckpt" sbatch ...
#   ARM=r0   SEED=0 CKPT_SPEC="checkpoint_run_id=517521" sbatch ...
#
# LOCKED RECIPE (identical across all 3 arms — the 4.135 anchor recipe from
# finetune_task3_brainage.slurm; validated through Phase 2 post-audit):
#   asp_finetune_reg  task=REGR002_FOMO26_BrainAge  +model=resenc_unet_b_clsreg
#   model.finetune_lr=1e-4  training.epochs=50  training.warmup_epochs=4
#   training.batch_size=8   hardware.num_devices=1  hardware.num_workers=8
#   data.train_split=split_80_10_10  data.test_split=TEST_80_10_10  data.fold=0
#   training.seed=${SEED}   logger.wandb_logging=false
#   (decoder_warmup NOT set — reg has no decoder; uses _cls_net regression head)
#
# METRIC GOTCHA: do NOT trust asp reg-test metrics (aliases to cls). Canonical
# MAE = offline recompute from per-subject {prediction,label} in best.json
# (collect_16seed_3arm.py / task3_offline_metrics.py). The nested metrics.MAE is
# cls-aliased/unreliable — printed only as a cross-check.
# ─────────────────────────────────────────────────────────────────────────────

# ─── Require ARM / SEED / CKPT_SPEC — default nothing, error out if unset ─────
if [ -z "${ARM:-}" ]; then
    echo "ERROR: ARM is not set (expected a token like v3|snap|snap100|r0|c1recon025|densev1)."
    echo "Dispatch via dispatch_16seed.sh / dispatch_snap100.sh / dispatch_candidates.sh."
    exit 1
fi
# ARM is a free-form attribution tag ([A-Za-z0-9_]+); the collectors attribute by
# the checkpoint PATH token, not by this tag. Charset-validated (not an enum) so
# new candidate arms (c1recon025, v1lejepa, recon005, recon003, cxxmodal, densev1, …)
# work with no wrapper edit. snap100 = the 890708 ~100% duration point.
case "$ARM" in
    ""|*[!A-Za-z0-9_]*) echo "ERROR: ARM='$ARM' invalid — must be non-empty [A-Za-z0-9_]."; exit 1 ;;
    *) : ;;
esac
if [ -z "${SEED:-}" ]; then
    echo "ERROR: SEED is not set (expected an integer 0..15)."
    exit 1
fi
if [ -z "${CKPT_SPEC:-}" ]; then
    echo "ERROR: CKPT_SPEC is not set (expected checkpoint_run_id=<id> or checkpoint_path=<abs>)."
    exit 1
fi

# load_checkpoint_name=last.ckpt ONLY for the checkpoint_run_id arms (never for checkpoint_path)
LOAD_CKPT_ARG=""
if [[ "$CKPT_SPEC" == checkpoint_run_id=* ]]; then
    LOAD_CKPT_ARG="load_checkpoint_name=last.ckpt"
fi

echo "ARM=${ARM}  SEED=${SEED}  CKPT_SPEC=${CKPT_SPEC}  LOAD_CKPT_ARG='${LOAD_CKPT_ARG}'"

module purge
module load gcc/9.3.0 python/3.11.9   # GPU-node modules OK (the module bug is CPU-partition-only)

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate

# Source .env (asparagus load_dotenv() also does this; explicit for SLURM reliability)
set -a
source $FOMO_ROOT/.env
set +a

# MANDATORY: DSAI compute nodes block outbound HTTP to api.wandb.ai
export WANDB_MODE=offline

# Scheduling / memory hardening (fixes prior seed2 CUDA-OOM fragmentation)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Workarounds (asparagus/docs/common_issues.md:1-21)
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export NUMEXPR_MAX_THREADS=8

mkdir -p $FOMO_ROOT/logs
cd $FOMO_ROOT

echo "=== Finetune: REGR002_FOMO26_BrainAge (task 3) — arm=${ARM} seed=${SEED} ==="

HYDRA_FULL_ERROR=1 asp_finetune_reg \
    task=REGR002_FOMO26_BrainAge \
    ${CKPT_SPEC} \
    +model=resenc_unet_b_clsreg \
    ${LOAD_CKPT_ARG} \
    model.finetune_lr=1e-4 \
    training.epochs=50 \
    training.warmup_epochs=4 \
    training.seed=${SEED} \
    hardware.num_devices=1 \
    hardware.num_workers=8 \
    training.batch_size=8 \
    data.train_split=split_80_10_10 \
    data.test_split=TEST_80_10_10 \
    data.fold=0 \
    logger.wandb_logging=false

echo ""

# ─── Recovery-aid attribution line (collector attributes by PATH, not this line) ──
RUN_ID=$(grep -oE '###RUN-ID=[0-9]+###' $FOMO_ROOT/logs/ft-t3-3arm-${SLURM_JOB_ID}.out 2>/dev/null | grep -oE '[0-9]+' | head -1 || true)
echo "ATTRIB arm=${ARM} seed=${SEED} run_id=${RUN_ID} job=${SLURM_JOB_ID}"
if [ -n "$RUN_ID" ]; then
    echo "attrib arm=${ARM} seed=${SEED} run_id=${RUN_ID} job=${SLURM_JOB_ID}" >> $FOMO_ROOT/cluster/v3full_curve/attrib_16seed.txt
fi

# ─── Verify metrics JSON was produced (offline MAE is the canonical eval — see collector) ──
echo ""
# BUG FIX 2026-07-31: this was a GLOBAL `find ... | sort | tail -1`, i.e. ARM-BLIND.
# When this job produced nothing (all 16 snap35 jobs died in ~17s on the dead node
# n07 while still exiting 0), it happily grabbed the newest best.json in the whole
# tree — which belonged to a DIFFERENT arm and seed — and printed "SUCCESS". Observed:
# arm=snap35 seed=0 reported success against v3full_step46215_98pct seed=9.
# The collector already distrusts this line (it attributes via job_id -> own log ->
# ###RUN-ID###), so no result was corrupted, but a false SUCCESS is exactly how an
# operator gets misled about a silent failure. Scope it to THIS job's own run_id.
if [ -n "$RUN_ID" ]; then
    METRICS_JSON=$(find $ASPARAGUS_MODELS -path "*run_id=${RUN_ID}/*" -name "*REGR002*TEST_80_10_10*best.json" 2>/dev/null | head -1)
else
    METRICS_JSON=""
fi
if [ -n "$METRICS_JSON" ]; then
    echo "SUCCESS: own metrics JSON (run_id=${RUN_ID}): $METRICS_JSON"
else
    echo "FAILURE: arm=${ARM} seed=${SEED} produced NO best.json under its own run_id=${RUN_ID:-<none>}."
    echo "  This job did NOT train. Check Elapsed (~20s + exit 0:0 = dead GPU node) and the .err log."
    echo "  Do NOT treat a COMPLETED state as success for this job."
fi

echo "=== arm=${ARM} seed=${SEED} finetune complete. Canonical MAE via offline recompute (collector). ==="
