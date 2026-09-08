#!/bin/bash
# FOMO26 Phase 0 verification gates.
# Run on the DSAI LOGIN NODE after all cluster tasks complete.
# Usage: bash cluster/verify_phase0.sh
#
# Each SC[N] gate corresponds to one ROADMAP Phase 0 Success Criterion:
#   SC1: FOMO300K verified post-2026-04-03 (scan count >= 160,000); no FOMO50K paths
#   SC2: Both repos import cleanly in one venv; numpy pinned; .env configured with correct WANDB_ENTITY
#   SC3: Splits exist (split_99_01_00 pretrain; split_80_10_10 + TEST_80_10_10 for all 5 tasks)
#   SC4: R0 produces loadable last.ckpt; backbone param count recorded; hour-1 GPU-util > 60%
#   SC5: Task-1 finetune loads checkpoint and produces metrics JSON; embedding spike writes 1D .npy
#
# PASS = criterion met. FAIL = criterion not met (investigate before proceeding to Phase 2).
#
# Skip gates whose prerequisites are not done yet with SKIP_SCN=1:
#   SKIP_SC4=1 SKIP_SC5=1 bash cluster/verify_phase0.sh
#
# SC4 requires R0 to be complete. Provide the run ID:
#   R0_RUN_ID=<id> bash cluster/verify_phase0.sh
#
# SC4 GPU-util gate requires recording DURING the job (hour 1):
#   GPU_UTIL_PCT=<value> bash cluster/verify_phase0.sh

set -uo pipefail

FOMO_ROOT=${FOMO_ROOT:-/scratch/<cluster-user>/cliu238/fomo26}
PASS=0
FAIL=0

log_pass() { echo "[PASS] $1 PASS"; PASS=$((PASS+1)); }
log_fail() { echo "[FAIL] $1 FAIL: $2"; FAIL=$((FAIL+1)); }

# Source .env for WANDB_ENTITY check.
# SECURITY: only WANDB_ENTITY is printed to stdout; WANDB_API_KEY is never echoed.
if [ -f "$FOMO_ROOT/.env" ]; then
  set -a
  # shellcheck source=/dev/null
  source "$FOMO_ROOT/.env"
  set +a
fi

# ─── SC1: FOMO300K integrity — scan count >= 160,000; no FOMO50K contamination ──
if [ -z "${SKIP_SC1:-}" ]; then
  echo ""
  echo "--- SC1: FOMO300K integrity ---"
  PATHS_JSON=$FOMO_ROOT/raw/hf_data/PT902_FOMO300K_HF/paths.json

  if [ ! -f "$PATHS_JSON" ]; then
    log_fail SC1 "paths.json not found at $PATHS_JSON — PT902 --unzip_only not complete"
  else
    export FOMO_ROOT
    python3 - <<'PYEOF'
import json, sys, os

fomo_root = os.environ["FOMO_ROOT"]
paths_file = os.path.join(fomo_root, "raw", "hf_data", "PT902_FOMO300K_HF", "paths.json")

with open(paths_file) as f:
    paths = json.load(f)

print(f"  Scan count: {len(paths):,}")

# 160,000 floor = conservative bound derived from PT902 dataset.json "final_files": 164513
# (post min_slices:15 filter, 1.30 TB / 30 PT*** source datasets, 0 incomplete downloads).
# The old 306,207 threshold was the raw HuggingFace object count — do not restore it.
if len(paths) < 160000:
    print(f"  ERROR: scan count {len(paths):,} < 160,000 — post-filter count from PT902 dataset.json")
    sys.exit(1)

# Check for FOMO50K contamination (PT902 should only scan dirs starting with PT/ ds)
contaminated = [p for p in paths if 'fomo50k' in p.lower() or 'FOMO50K' in p]
if contaminated:
    print(f"  ERROR: FOMO50K contamination: {len(contaminated)} paths found")
    for c in contaminated[:3]:
        print(f"    {c}")
    sys.exit(1)

print(f"  Scan count OK (>= 160,000)")
print(f"  No FOMO50K contamination detected")
PYEOF
    SC1_PY_EXIT=$?
    if [ $SC1_PY_EXIT -eq 0 ]; then
      log_pass SC1
    else
      log_fail SC1 "see python output above"
    fi
  fi
fi

# ─── SC2: Install + .env — both repos import; numpy pinned; WANDB_ENTITY correct ─
if [ -z "${SKIP_SC2:-}" ]; then
  echo ""
  echo "--- SC2: Install + .env ---"

  if [ ! -f "$FOMO_ROOT/fomo_env/bin/activate" ]; then
    log_fail SC2 "venv not found at $FOMO_ROOT/fomo_env — run cluster/install_runbook.sh first"
  else
    source "$FOMO_ROOT/fomo_env/bin/activate" 2>/dev/null

    python3 - <<'PYEOF'
import sys

# numpy version check — must be >= 2.2.5 (base asparagus install, no --group dcai numpy<2 cap)
# install_runbook.sh strategy (commit 9692255): base pip install -e . (no --group dcai), then
# asparagus_preprocessing pulls numpy>=2.2.5; the dcai group's numpy<2.0.0 cap is NOT applied.
# The old 1.26.4 pin (--no-deps strategy) was dropped because it left runtime transitive deps uninstalled.
import numpy
np_ver = numpy.__version__
np_tuple = tuple(int(x) for x in np_ver.split(".")[:2])
print(f"  numpy: {np_ver}")
if np_tuple < (2, 2):
    print(f"  ERROR: numpy {np_ver} < 2.2.x — asparagus_preprocessing requires >=2.2.5")
    sys.exit(1)

# Both repos must import cleanly
import asparagus
import asparagus_preprocessing
import lightning
import nibabel

print(f"  asparagus: OK")
print(f"  asparagus_preprocessing: OK")
print(f"  lightning: {lightning.__version__}")
print(f"  nibabel: OK")

# Entry points
import shutil
missing = []
for ep in ["asp_pretrain", "asp_process", "asp_split", "asp_finetune_cls",
           "asp_finetune_seg", "asp_finetune_reg", "asp_update_paths"]:
    if shutil.which(ep) is None:
        missing.append(ep)

if missing:
    print(f"  ERROR: Missing entry points: {missing}")
    sys.exit(1)

print("  All required entry points found")
PYEOF
    SC2_PY_EXIT=$?
    if [ $SC2_PY_EXIT -ne 0 ]; then
      log_fail SC2 "import/entry-point check failed — see output above"
    else
      # W&B entity check — must be cliu238 (CLI flag silently ignored by asp_pretrain/asp_finetune_cls/seg)
      # logging.py:59 — entity sourced from WANDB_ENTITY env var only for those commands
      if [ -z "${WANDB_ENTITY:-}" ]; then
        log_fail SC2 "WANDB_ENTITY is unset in .env — must be 'cliu238' (the CLI flag logger.wandb_entity= is silently ignored by asp_pretrain)"
      elif [ "${WANDB_ENTITY}" = "team-asparagus" ]; then
        log_fail SC2 "WANDB_ENTITY='team-asparagus' — this is the default if unset; must be 'cliu238' in .env"
      else
        echo "  WANDB_ENTITY=${WANDB_ENTITY} (OK)"
        log_pass SC2
      fi
    fi
  fi
fi

# ─── SC3: Splits exist — pretrain split_99_01_00 + all 5 finetune splits ─────────
if [ -z "${SKIP_SC3:-}" ]; then
  echo ""
  echo "--- SC3: Preprocessing splits ---"
  SC3_OK=true

  ASPARAGUS_DATA=${ASPARAGUS_DATA:-$FOMO_ROOT/processed_data}

  # Pretrain split (asp_split --dataset PT902_FOMO300K_HF --vals 99 1 0)
  PRETRAIN_SPLIT="$ASPARAGUS_DATA/PT902_FOMO300K_HF/split_99_01_00.json"
  if [ ! -f "$PRETRAIN_SPLIT" ]; then
    echo "  MISSING: $PRETRAIN_SPLIT"
    echo "  Fix: asp_split --dataset PT902_FOMO300K_HF --vals 99 1 0"
    SC3_OK=false
  else
    echo "  split_99_01_00.json: OK"
  fi

  # Finetune splits (asp_process + asp_split --vals 80 10 10 per task)
  # split_80_10_10.json AND TEST_80_10_10.json must both exist (splitting.py:137)
  for ds in \
      CLS002_FOMO26_Infarct \
      SEG009_FOMO26_Meningioma \
      REGR002_FOMO26_BrainAge \
      SEG010_FOMO26_TrigeminalNeuralgia \
      CLS003_FOMO26_Polymicrogyria; do
    SPLIT_F="$ASPARAGUS_DATA/$ds/split_80_10_10.json"
    TEST_F="$ASPARAGUS_DATA/$ds/TEST_80_10_10.json"
    DS_OK=true
    if [ ! -f "$SPLIT_F" ]; then
      echo "  MISSING: split_80_10_10.json for $ds"
      DS_OK=false
    fi
    if [ ! -f "$TEST_F" ]; then
      echo "  MISSING: TEST_80_10_10.json for $ds"
      DS_OK=false
    fi
    if $DS_OK; then
      echo "  $ds: split_80_10_10 + TEST_80_10_10 OK"
    else
      SC3_OK=false
    fi
  done

  # Disk headroom check (group quota = 10 TB per dsai-cluster skill)
  echo ""
  echo "  Disk quota check (PT902 --unzip_only settled ~1.4 TB; peak ~2.7 TB during unzip):"
  df -h /scratch 2>/dev/null || echo "  (df /scratch not available on login node — run: ssh dsai df -h /scratch)"

  if $SC3_OK; then
    log_pass SC3
  else
    log_fail SC3 "one or more split files missing (see above)"
  fi
fi

# ─── SC4: R0 last.ckpt loadable; backbone param count; W&B entity; GPU-util ─────
# Prerequisites: R0 pretrain job complete.
# Set R0_RUN_ID to the run ID printed by asp_pretrain on job start ("Version: <id>")
# Set GPU_UTIL_PCT to the GPU utilization recorded DURING hour 1 of the pretrain job
if [ -z "${SKIP_SC4:-}" ]; then
  echo ""
  echo "--- SC4: R0 checkpoint + param count + GPU-util ---"
  R0_RUN_ID=${R0_RUN_ID:-""}

  if [ -z "$R0_RUN_ID" ]; then
    log_fail SC4 "R0_RUN_ID not set — run as: R0_RUN_ID=<id> bash cluster/verify_phase0.sh"
  else
    export FOMO_ROOT R0_RUN_ID ASPARAGUS_MODELS
    python3 - <<PYEOF
import os, sys, torch

fomo_root = os.environ.get("FOMO_ROOT", "/scratch/<cluster-user>/cliu238/fomo26")
run_id = os.environ["R0_RUN_ID"]
models_dir = os.environ.get("ASPARAGUS_MODELS", os.path.join(fomo_root, "models"))

# Resolve checkpoint via detect_id (versioning.py:60-74)
try:
    from asparagus.functional.versioning import detect_id
    run_dir = detect_id(run_id)
    ckpt_path = os.path.join(run_dir, "checkpoints", "last.ckpt")
except Exception as e:
    print(f"  ERROR: detect_id({run_id!r}) failed: {e}")
    print(f"  Fallback: set CKPT_PATH=/abs/path/to/last.ckpt and re-run")
    sys.exit(1)

if not os.path.exists(ckpt_path):
    print(f"  ERROR: checkpoint not found: {ckpt_path}")
    print(f"  Run: find \$ASPARAGUS_MODELS -name 'last.ckpt' -path '*run_id={run_id}*'")
    sys.exit(1)

# Load checkpoint (checkpoint.py:10 — weights_only=False for Lightning ckpts)
c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
if "state_dict" not in c:
    print(f"  ERROR: No state_dict in checkpoint. Keys: {list(c.keys())}")
    sys.exit(1)

print(f"  Checkpoint: {ckpt_path}")
print(f"  global_step: {c.get('global_step', 'N/A')}")
print(f"  Checkpoint loadable: OK")

# Empirical backbone parameter count
# resenc_unet.py:141-142: "Encoder 90M parameters / Full model 102M parameters"
# NOTE: "6M" in config name = 6M training SAMPLES (default_pretrain.yaml:30), NOT params
from asparagus.modules.networks.resenc_unet import resenc_unet_b
model = resenc_unet_b(dimensions="3D", input_channels=1, output_channels=1)
enc_params = sum(p.numel() for p in model.encoder.parameters())
total_params = sum(p.numel() for p in model.parameters())

print(f"  Encoder params:    {enc_params:>15,}")
print(f"  Full model params: {total_params:>15,}")
print(f"  NOTE: '6M' in resenc_6m_amaes = 6,000,000 training samples, not parameters")

enc_ok = 80_000_000 <= enc_params <= 110_000_000
total_ok = 90_000_000 <= total_params <= 120_000_000

if not enc_ok:
    print(f"  WARNING: Encoder param count {enc_params:,} outside expected 80M-110M range")
if not total_ok:
    print(f"  WARNING: Full model param count {total_params:,} outside expected 90M-120M range")

if enc_ok and total_ok:
    print(f"  Param count: within expected range (OK)")
else:
    print(f"  Param count: outside expected range (verify model config)")
    sys.exit(1)
PYEOF
    SC4_PY_EXIT=$?

    if [ $SC4_PY_EXIT -ne 0 ]; then
      log_fail SC4 "checkpoint load or param count failed — see python output above"
    else
      # GPU-util evidence gate: must have been recorded DURING the pretrain job (hour 1)
      # GPU-util is transient — cannot be checked after the job completes
      if [ -z "${GPU_UTIL_PCT:-}" ]; then
        log_fail SC4 "GPU_UTIL_PCT not set. Record GPU utilization during hour 1 of the pretrain job (watch nvidia-smi on the compute node). Then close SC4: GPU_UTIL_PCT=<value> R0_RUN_ID=$R0_RUN_ID bash cluster/verify_phase0.sh"
        echo "  NOTE: GPU-util < 60% = IO-bound dataloader (--unzip_only gzip decompress starving GPU)"
        echo "  NOTE: R0 must run on h100/nvl (31 CPU/GPU), not a100 (11 CPU/GPU)"
      elif [ "${GPU_UTIL_PCT}" -lt 60 ]; then
        log_fail SC4 "GPU_UTIL_PCT=${GPU_UTIL_PCT}% < 60% threshold — IO-bound dataloader. Investigate before the 3-day run. Levers: increase num_workers (set <= allocated CPUs), or stage NII.GZ to local NVMe /tmp"
        echo "  NOTE: Tensor mode is now borderline-feasible (~5-10 TB fp32 .pt); see R12"
      else
        echo "  GPU_UTIL_PCT=${GPU_UTIL_PCT}% (>= 60%: IO not bottlenecked)"
        log_pass SC4
      fi
    fi
  fi
fi

# ─── SC5: Task-1 finetune metrics JSON; embedding spike 1D .npy ──────────────────
# Prerequisites: SC4 complete AND finetune_task1_spike.slurm job AND embedding_spike.py run
if [ -z "${SKIP_SC5:-}" ]; then
  echo ""
  echo "--- SC5: Pipeline validation ---"
  SC5_OK=true

  ASPARAGUS_MODELS=${ASPARAGUS_MODELS:-$FOMO_ROOT/models}

  # Task-1 metrics JSON (finetune_cls.py:119-123 writes <run_dir>/predictions/CLS002__TEST_80_10_10__best.json)
  METRICS=$(find "${ASPARAGUS_MODELS}" -name "*CLS002*best.json" 2>/dev/null | sort | tail -1)
  if [ -z "$METRICS" ]; then
    echo "  MISSING: CLS002 finetune metrics JSON"
    echo "  Fix: submit cluster/slurm/finetune_task1_spike.slurm — then re-run this gate"
    SC5_OK=false
  else
    echo "  Task-1 metrics JSON: $METRICS"
    python3 - <<PYEOF2
import json, sys
metrics_path = "$METRICS"
try:
    with open(metrics_path) as f:
        m = json.load(f)
    keys = list(m.keys())
    print(f"  Metrics keys (first 5): {keys[:5]}")
    print(f"  Metrics JSON: OK")
except Exception as e:
    print(f"  ERROR: cannot parse metrics JSON: {e}")
    sys.exit(1)
PYEOF2
    if [ $? -ne 0 ]; then
      SC5_OK=false
    fi
  fi

  # Embedding spike 1D .npy (PRE-03: asparagus emits only metrics JSON; .npy is net-new code)
  EMBEDDING_DIR="${FOMO_ROOT}/embedding_test"
  NPY_FILE=$(find "${EMBEDDING_DIR}" -name "*.npy" 2>/dev/null | head -1)
  if [ -z "$NPY_FILE" ]; then
    echo "  MISSING: embedding .npy in $EMBEDDING_DIR/"
    echo "  Fix: python cluster/embedding_spike.py --t1w <nifti> --checkpoint <last.ckpt> --output_dir $EMBEDDING_DIR"
    SC5_OK=false
  else
    python3 - <<PYEOF3
import numpy as np, sys
npy_path = "$NPY_FILE"
try:
    e = np.load(npy_path)
    # Tasks 6/7 contract requires ndim == 1 (1D float array per case)
    if e.ndim != 1:
        print(f"  ERROR: embedding must be 1D; got shape {e.shape} (ndim={e.ndim})")
        sys.exit(1)
    print(f"  Embedding .npy: {npy_path}")
    print(f"  shape={e.shape}, dtype={e.dtype}  (Tasks 6/7 contract: 1D float array)")
    print(f"  Embedding spike: OK")
except Exception as ex:
    print(f"  ERROR loading .npy: {ex}")
    sys.exit(1)
PYEOF3
    if [ $? -ne 0 ]; then
      SC5_OK=false
    fi
  fi

  if $SC5_OK; then
    log_pass SC5
  else
    log_fail SC5 "one or more pipeline checks failed (see above)"
  fi
fi

# ─── Summary ─────────────────────────────────────────────────────────────────────
echo ""
echo "========================================="
echo " FOMO26 Phase 0 Verification Summary"
echo "========================================="
echo "  PASS: $PASS"
echo "  FAIL: $FAIL"
echo ""

if [ "$FAIL" -gt 0 ]; then
  echo "Phase 0 is NOT complete — resolve FAIL items before proceeding to Phase 2."
  echo ""
  echo "Tip: use SKIP_SCN=1 to skip gates whose prerequisites are not yet met."
  echo "Example: SKIP_SC4=1 SKIP_SC5=1 bash cluster/verify_phase0.sh"
  exit 1
else
  echo "All checked gates PASSED — Phase 0 complete. Proceed to Phase 2 planning."
  exit 0
fi
