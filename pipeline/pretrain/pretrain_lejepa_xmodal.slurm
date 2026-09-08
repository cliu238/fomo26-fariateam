#!/bin/bash
#SBATCH --job-name=lejepa_cx_xmodal
#SBATCH --partition=nvl                  # nvl-96GB ONLY — deliberate pin. Root cause: job 1686645 OOM'd on c006 (A100 80GB)
                                         # when scheduled by a100,nvl; cx_xmodal at 4-GPU needs 96GB (v3 ran on nvl, run_id=89708).
                                         # a100 (80GB) is 16GB smaller; 4-GPU NCCL buffers tipped it over. l40s EXCLUDED: 44GB OOM
                                         # confirmed job 1686641. Use nvl ONLY for this config.
#SBATCH --exclude=l06,n02,n03,n06,n07,n08,n14  # known bad nodes: l06 ECC (Phase-2), n06 CUDA-init (C5 smoke), n08 CUDA-init num_gpus= empty
                                         # (killed 1687817/1687830 + others in <10s, 2026-06-29); n02,n03 project-wide default
                                         # (CONVENTIONS.md); n14 prior <1min-death history; n07 added 2026-07-31 (commit 399cd4e:
                                         # silently killed 18 T3 finetune jobs in ~17s each, ExitCode 0:0)
#SBATCH --account=<cluster-user>               # 7/1 quarterly reset refreshed <cluster-user> (100k core-hr cap, ~0.1% used) — the standing
                                         # account rule per CLAUDE.md; <slurm-account> is now the exhausted one (~17% of its 50k cap)
#SBATCH --qos=qos_gpu                    # <cluster-user>-only uncapped GPU lane — isolates this 4-GPU multi-day job from the
                                         # shared 18-GPU-per-user `normal` QOS pool that concurrent finetune sweeps depend on
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=16                # 16 CPU/GPU × 4 GPU = 64 CPUs total; nvl has 31 CPU/GPU — pairs with num_workers=16
                                         # to kill the cross_modal 2× paired-IO bottleneck (throughput improvement)
#SBATCH --mem=240G
#SBATCH --time=2-23:00:00               # 3-day max walltime; see RESUME section below if job times out
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-cx-xmodal-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-cx-xmodal-%j.err

# ─────────────────────────────────────────────────────────────────────────────
# FOMO26 Phase-12 cx_xmodal FULL PRETRAIN
#
# Candidate: cx_xmodal (arm a — VICReg disentanglement, no GRL)
# Config:    projects/lejepa/pretrain/lejepa_resenc_b_cx_xmodal
# asparagus commit: 1c20759 (A′ fix: BN-MLP content_projector + lamb_xmodal_sig=0.1)
#
# MATCHED-STEPS vs v3 (run_id=89708):
#   bs=4 × accumulate_grad_batches=8 × 4 GPU = global_batch=128 (same as v3)
#   max_samples=6_000_000 → 46875 steps (matches v3 exactly)
#   Comparison is MEANINGLESS without matched steps (dense-v3-epoch-confound memory).
#   DO NOT change accumulate_grad_batches or max_samples without re-authorising the plan.
#
# SMOKE STATUS: SMOKE_PASS (12-04 Task 2 re-smoke, asparagus commit 1c20759)
#   proj_std 0.11-0.45, xmodal_proj_std 0.33-0.72, dead_dims=0, no OOM, no DDP errors.
#
# GRL arm (cx_xmodal_grl): SKIP per manifest phase12.candidates.cx_xmodal_grl.smoke_check.verdict.
#   No GRL config exists; no GRL SLURM authored.
#
# NOTE — L40S AND A100 EXCLUDED (OOM confirmed on both):
#   L40S has 44GB VRAM; OOM confirmed job 1686641 (l40s) before first step.
#   A100 has 80GB VRAM; OOM confirmed job 1686645 (c006, A100) at ~97s. Cross-modal adds
#   2 extra encoder forwards per step; 4-GPU NCCL buffers on 80GB tip it over.
#   nvl (96GB) is the ONLY supported card for this config. Fail-fast guard enforces this.
#
# ACCOUNT/QOS CONVENTION (updated 2026-08-02, Phase 14 pre-dispatch fix):
#   --account=<cluster-user> (7/1 quarterly reset refreshed this account; <slurm-account> was only the
#     6/24-6/30 stopgap and is now the near-exhausted one)
#   --qos=qos_gpu (<cluster-user>-only uncapped GPU lane; isolates this 4-GPU multi-day job from
#     the shared 18-GPU-per-user normal QOS pool that concurrent finetune sweeps depend on)
#   Data path unchanged: /scratch/<cluster-user>/cliu238/fomo26/ (billing-independent)
#
# LAUNCH HEALTH CHECK (T+10 min after RUNNING):
#   grep "lejepa/proj_std\|lejepa/xmodal_proj_std\|lejepa/dead_dims" \
#     /scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-cx-xmodal-<JOBID>.out | head -30
#   PASS: proj_std > 0.1, xmodal_proj_std > 0.3 (consistent with smoke)
#   ABORT: proj_std < 0.01 OR xmodal_proj_std < 0.05 at steps >= 100
#
# RUN-ID CAPTURE (after job starts):
#   grep "###RUN-ID=" /scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-cx-xmodal-<JOBID>.out | head -1
#   → record into cluster/sc5_manifest.json phase12.candidates.cx_xmodal.pretrain_run_id
#
# RESUME (if job times out at 71h walltime — asparagus resumes from last.ckpt):
#   WALLTIME REALITY: cx_xmodal is heavier than v3 → expect ~2 windows (~110-120h for 46875 steps).
#   On walltime-exit ONLY (NOT on OOM/CUDA-error, which have no valid checkpoint):
#   Re-submit this SAME slurm with EXTRA_HYDRA_ARGS set to the captured run_id:
#     EXTRA_HYDRA_ARGS="run_id=<captured_run_id>" sbatch cluster/pretrain_lejepa_xmodal.slurm
#   asparagus detects the existing model dir (run_id=<id>) and resumes from last.ckpt.
#   (README.md:76-78; save_last=True patched in Phase 02-01, asparagus commit 5c928e9)
#   Do NOT resume an OOM-crashed job (no valid checkpoint produced). Start fresh.
#   Genuine 3-day auto-resume is out of scope for this run — do it manually next session.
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

# Fail-fast guard: abort if GPU is not 96GB nvl (catches accidental a100/80GB scheduling)
NODE_GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "Granted $(hostname) GPU total=${NODE_GPU_MEM} MiB"
if [ "${NODE_GPU_MEM:-0}" -lt 90000 ]; then
    echo "FATAL: <90GB GPU (got ${NODE_GPU_MEM} MiB) — not nvl; aborting to avoid 80GB OOM."
    exit 1
fi

cd $FOMO_ROOT

echo "Phase-12 cx_xmodal full pretrain: config=projects/lejepa/pretrain/lejepa_resenc_b_cx_xmodal"
echo "pairs_json=${PAIRS_JSON}"
echo "global_batch=128 (bs=4 × accumulate=8 × 4GPU) max_samples=6_000_000 → 46875 steps [matched to v3 run_id=89708]"
echo "asparagus commit: $(cd /scratch/<cluster-user>/cliu238/fomo26/asparagus && git rev-parse --short HEAD 2>/dev/null || echo unknown)"

# DRY-RUN VERIFICATION (uncomment before first submit to confirm config resolves correctly):
# HYDRA_FULL_ERROR=1 asp_pretrain \
#   --config-name projects/lejepa/pretrain/lejepa_resenc_b_cx_xmodal \
#   task=PT902_FOMO300K_HF \
#   hardware.num_devices=4 hardware.num_workers=16 \
#   training.batch_size=4 training.accumulate_grad_batches=8 \
#   training.max_samples=6_000_000 \
#   "lightning._data_module.pairs_json=${PAIRS_JSON}" \
#   logger.wandb_logging=false \
#   --cfg job
# Verify: lamb_xmodal_sig: 0.1, lambda_xmodal: 0.1, aux_recon_weight: 0.1, cross_modal: true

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
  ${EXTRA_HYDRA_ARGS:-}

# Post-run: capture run_id and log health metrics
LOG_FILE=/scratch/<cluster-user>/cliu238/fomo26/logs/pretrain-lejepa-cx-xmodal-${SLURM_JOB_ID}.out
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
