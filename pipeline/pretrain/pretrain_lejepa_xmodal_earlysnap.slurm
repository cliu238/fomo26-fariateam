#!/bin/bash
#SBATCH --job-name=lejepa_cx_xmodal_earlysnap
#SBATCH --partition=nvl                  # nvl-96GB ONLY — deliberate pin, same as pretrain_lejepa_xmodal.slurm.
                                         # cx_xmodal at 4-GPU needs 96GB; a100 (80GB) OOM'd (job 1686645), l40s (44GB) OOM'd
                                         # (job 1686641). nvl is the ONLY supported card for this config.
#SBATCH --exclude=l06,n02,n03,n06,n07,n08,n09,n13,n14  # known bad nodes: l06 ECC, n06/n08 CUDA-init, n02/n03/n14
                                         # project-wide defaults (CONVENTIONS.md), n07 exit-0-masked-death (commit
                                         # 399cd4e: silently killed 18 T3 finetune jobs in ~17s each, ExitCode 0:0).
                                         # n09 ADDED 2026-08-05: this is the exact
                                         # node that killed the sigma_p job's first attempt (1983889 -> died on n09,
                                         # torch.cuda.DeferredCudaCallError, same fault as n08). n09 is intermittent,
                                         # not confirmed permanently dead (other users' multi-day jobs complete on
                                         # it), but excluding it here costs nothing given 8 other nvl nodes remain.
                                         # n13 ADDED 2026-08-05: live `scontrol show node n13` at dispatch time reads
                                         # State=DOWN+DRAIN+NOT_RESPONDING, Reason="GPU not seen, needs reboot -
                                         # Kyle" (as of 2026-08-05T11:45:21) -- SLURM will not schedule onto it
                                         # anyway, but excluding explicitly documents why and survives a future
                                         # undrain.
#SBATCH --account=<cluster-user>               # 7/1 quarterly reset refreshed <cluster-user> (standing account rule, CLAUDE.md);
                                         # <slurm-account> is now the stale/exhausted one
#SBATCH --qos=qos_gpu                    # <cluster-user>-only uncapped GPU lane — isolates this 4-GPU multi-day job from the
                                         # shared 18-GPU-per-user normal QOS pool concurrent finetune sweeps depend on
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=16                # 16 CPU/GPU × 4 GPU = 64 CPUs total; pairs with num_workers=16
#SBATCH --mem=240G
#SBATCH --time=2-23:00:00               # 3-day max walltime
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-cx-xmodal-earlysnap-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-cx-xmodal-earlysnap-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Phase-14 cx_xmodal EARLY-SNAPSHOT pretrain — PRIMARY dispatch path
#
# Candidate: cx_xmodal (arm a — VICReg disentanglement, no GRL)
# Config:    projects/lejepa/pretrain/lejepa_resenc_b_cx_xmodal
#
# MATCHED-STEPS vs v3 (run_id=89708):
#   bs=4 × accumulate_grad_batches=8 × 4 GPU = global_batch=128 (same as v3)
#   max_samples=6_000_000 → 46875 steps (matches v3 exactly, shared horizon)
#   DO NOT change accumulate_grad_batches or max_samples — matched-steps invariant.
#
# Clone of cluster/pretrain_lejepa_xmodal.slurm — the asp_pretrain recipe below is
# IDENTICAL (same config-name, task, hardware/training overrides; no horizon-shortening
# override of any kind), so the cosine LR schedule matches the plain wrapper's trajectory
# exactly. The only difference is this file's background+watcher harness, which copies
# out snapshots at 15/25/35/48.5/62% of the 46,875-step horizon (steps
# 7029/11715/16401/22752/29062) — the five locked Phase-14 duration-curve thresholds —
# that asparagus's pretrain ModelCheckpoint (filename="last", overwrites in place) would
# otherwise permanently destroy.
#
# THIS is the wrapper both segment 1 and segment 2 of the fresh cxxmodal pretrain are
# dispatched through. cluster/pretrain_lejepa_xmodal.slurm remains the
# documented resume-fallback path only — see its RESUME section if this job times out
# at 71h walltime before capturing all 5 thresholds (re-submit the plain wrapper with
# EXTRA_HYDRA_ARGS="run_id=<captured_run_id>").
#
# This wrapper deliberately omits the watcher self-cancellation flags (the ones the v3
# earlysnap harness passes to cancel its own SLURM job once every snapshot is captured):
# the main cxxmodal pretrain must never self-cancel — it has to keep training past every
# captured threshold toward 62%, unlike the v3 earlysnap harness, which self-stops after
# its last snapshot.
# ─────────────────────────────────────────────────────────────────────────────

module purge
module load gcc/9.3.0 python/3.11.9

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate

set -a
source $FOMO_ROOT/.env
set +a

# pairs.json path: FOMO300K-only (firewall T-12-17; no PRIVATE_EVAL contamination)
PAIRS_JSON=/scratch/<cluster-user>/cliu238/fomo26/cluster/pairs.json

export WANDB_MODE=offline
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export NUMEXPR_MAX_THREADS=16
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_BUFFSIZE=2097152

mkdir -p $FOMO_ROOT/logs
SNAPSHOT_DIR=$FOMO_ROOT/cluster/xmodal_curve/snapshots_xmodal
mkdir -p "$SNAPSHOT_DIR"

# Fail-fast guard: abort if GPU is not 96GB nvl (catches accidental a100/80GB scheduling).
# Runs BEFORE backgrounding — unaffected by the background+watcher harness change.
NODE_GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "Granted $(hostname) GPU total=${NODE_GPU_MEM} MiB"
if [ "${NODE_GPU_MEM:-0}" -lt 90000 ]; then
    echo "FATAL: <90GB GPU (got ${NODE_GPU_MEM} MiB) — not nvl; aborting to avoid 80GB OOM."
    exit 1
fi

cd $FOMO_ROOT

TRAIN_LOG=$FOMO_ROOT/logs/pretrain-lejepa-cx-xmodal-earlysnap-train-${SLURM_JOB_ID}.log
echo "=== launching asp_pretrain in the background; log=$TRAIN_LOG ==="
echo "config=projects/lejepa/pretrain/lejepa_resenc_b_cx_xmodal pairs_json=${PAIRS_JSON}"
echo "global_batch=128 (bs=4 × accumulate=8 × 4GPU) max_samples=6_000_000 → 46875 steps [matched to v3 run_id=89708]"

HYDRA_FULL_ERROR=1 asp_pretrain \
  --config-name projects/lejepa/pretrain/lejepa_resenc_b_cx_xmodal \
  task=PT902_FOMO300K_HF \
  hardware.num_devices=4 \
  hardware.num_workers=16 \
  training.batch_size=4 \
  training.accumulate_grad_batches=8 \
  training.max_samples=6_000_000 \
  "lightning._data_module.pairs_json=${PAIRS_JSON}" \
  logger.wandb_logging=false \
  ${EXTRA_HYDRA_ARGS:-} \
  > "$TRAIN_LOG" 2>&1 &
TRAIN_PID=$!
echo "TRAIN_PID=$TRAIN_PID"

# ─── Discover RUN_ID from the training log (bounded: 60 attempts x 10s = ~10min) ──
RUN_ID=""
for _attempt in $(seq 1 60); do
    RUN_ID=$(grep -oE '###RUN-ID=[0-9]+###' "$TRAIN_LOG" 2>/dev/null | grep -oE '[0-9]+' | head -1 || true)
    if [ -n "$RUN_ID" ]; then
        break
    fi
    sleep 10
done

if [ -z "$RUN_ID" ]; then
    echo "ERROR: never found ###RUN-ID=<digits>### in $TRAIN_LOG after ~10min. Waiting on the training process, then exiting 1." >&2
    wait $TRAIN_PID
    exit 1
fi

echo "=== discovered RUN_ID=$RUN_ID — starting the snapshot watcher in the foreground ==="

# DENSIFIED 2026-08-05.
# The 5 locked duration-curve thresholds (7029/11715/16401/22752/29062 = 15/25/35/48.5/62%)
# are UNCHANGED and MUST NOT be reordered or removed -- sentinel_xmodal_curve.slurm and
# dispatch_xmodal_snapshot.sh key off exactly these 5 values for the finetune-arm dispatch.
# The 7 NEW intermediate points below are pure insurance snapshots (never trigger a
# finetune dispatch -- the sentinel does not recognize them) against a repeat of job
# 1690554's 2026-07-03 100%-full /weka/scratch kill at 68h: measured this session,
# /weka/scratch is at 98% used / 27T free (worse than the 96%/51T recorded 2026-07-30).
# Full 12-point list = ~5/10/15/20/25/30/35/42/48.5/55/62/69% of the 46,875-step horizon:
#   2344,4688,7029,9375,11715,14063,16401,19688,22752,25781,29062,32344
# Feasibility measured before dispatch (not assumed): one real snapshot ckpt is 1,184,197,848
# bytes (~1.10 GiB, sampled from step17064.ckpt); 12 x ~1.10 GiB = ~13.2 GiB total, against
# 27 TB free (~0.05%) -- fits with enormous margin, no point needed to be dropped. Practical
# reach at the measured 228 steps/h: segment 1 (71h cap) reaches ~16,188 steps (~34.5%);
# segment 2 (142h cumulative) reaches ~32,376 (~69.1%) -- so 32344 (~69.0%) is the highest
# point that is actually reachable, and nothing above it was added.
python3 $FOMO_ROOT/cluster/slurm/pretrain_snapshot_watcher.py \
  --run-id "$RUN_ID" \
  --snapshot-steps 2344,4688,7029,9375,11715,14063,16401,19688,22752,25781,29062,32344 \
  --snapshot-dir "$SNAPSHOT_DIR" \
  --poll-interval 300 \
  --max-wait-hours 70
WATCHER_EXIT=$?
echo "=== watcher exited with code $WATCHER_EXIT ==="

# Final safety net (unconditional): the watcher never self-cancels this job (its
# self-cancellation flags are intentionally omitted above), so this wait is what makes
# the SLURM job actually block until training finishes/walltime-exits, instead of
# exiting the moment the watcher's foreground loop returns (e.g. after --max-wait-hours).
wait $TRAIN_PID 2>/dev/null || true

echo "=== training complete — running post-run health check ==="

# Post-run: capture run_id and log health metrics. Re-derive LOG_FILE here (after `wait`,
# never before) — backgrounding means the log is near-empty at the point the watcher
# first launches, so this must read the log only once training has actually finished.
LOG_FILE=$FOMO_ROOT/logs/pretrain-lejepa-cx-xmodal-earlysnap-train-${SLURM_JOB_ID}.log
PRETRAIN_RUN_ID=$(grep -oE '###RUN-ID=[0-9]+###' $LOG_FILE 2>/dev/null | grep -oE '[0-9]+' | head -1 || true)
if [ -n "$PRETRAIN_RUN_ID" ]; then
    echo "pretrain_run_id=${PRETRAIN_RUN_ID}" >> $FOMO_ROOT/cluster/manifest_updates.txt
    echo "Recorded pretrain_run_id=${PRETRAIN_RUN_ID}"
else
    echo "WARNING: could not extract pretrain run_id."
fi

echo ""
echo "=== Final proj_std / xmodal_proj_std trajectory (last 30 lines): ==="
grep "lejepa/proj_std\|lejepa/xmodal_proj_std\|lejepa/dead_dims" $LOG_FILE 2>/dev/null | tail -30 || echo "No metrics lines found."

echo ""
echo "=== DDP/OOM/NaN check: ==="
grep -i "parameters that were not used\|out of memory\|CUDA error\|nan loss\|NaN" $LOG_FILE 2>/dev/null | head -10 || echo "No DDP/OOM/NaN errors found."

echo ""
echo "=== pretrain_lejepa_xmodal_earlysnap.slurm complete ==="

# After the job completes: sync W&B from the login node.
#   ssh dsai "cd $FOMO_ROOT && wandb sync wandb/offline-run-*"
