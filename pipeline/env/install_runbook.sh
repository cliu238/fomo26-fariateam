#!/bin/bash
# FOMO26 — DSAI install runbook
# Run on the DSAI LOGIN NODE (not a compute node).
# Usage: set FOMO_ROOT below, then: bash cluster/install_runbook.sh
# On the cluster you may need: chmod +x install_runbook.sh
# Idempotent: re-running after partial failure is safe.

set -euo pipefail

FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
ASPARAGUS_DIR=$FOMO_ROOT/asparagus
PREPROC_DIR=$FOMO_ROOT/asparagus_preprocessing
VENV_DIR=$FOMO_ROOT/fomo_env

# ─── Step 1: Python 3.11.x via Lmod modules + venv ───────────────────────────
# DSAI provides Python 3.11.9 via Lmod; it requires gcc/9.3.0 as a prerequisite.
# Verified with: module spider python/3.11.9
# (The legacy `Python/3.11.3` module referenced in early docs does not exist on DSAI;
#  `Python/3.11.5-GCCcore-13.2.0` would also work but needs GCC/13.2.0 first.)
module purge
module load gcc/9.3.0 python/3.11.9

python -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
python --version   # must show 3.11.x

# ─── Step 1b: pip >= 25.1 required for PEP-735 --group ────────────────────────
# `pip install . --group dcai` is a PEP-735 dependency-group install.
# pip < 25.1 silently treats --group as an unknown flag and installs nothing from it.
# Run AFTER venv activation so we upgrade the venv's pip, not system pip.
pip install --upgrade pip
pip --version   # must show >= 25.1

# ─── Step 2: Install torch first (cu124 wheels; pulls numpy 2.x compatible) ──
# torch==2.6.0 and torchvision==0.21.0 are hard-pinned (asparagus/pyproject.toml:27,29).
# cu124 wheels bundle their own CUDA runtime. Pulls numpy as a transitive dep.
# Smoke-test torch.cuda.is_available() in an interactive GPU session before R0.
pip install torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124

# ─── Step 3: asparagus base install (NO --group dcai, NO --no-deps) ──────────
# Per CLAUDE.md "Version Compatibility" the dcai group's numpy<2.0.0 cap conflicts
# with asparagus_preprocessing's numpy>=2.2.5 minimum. The earlier strategy of
# `--no-deps` everywhere with numpy==1.26.4 left transitive runtime deps (omegaconf,
# hydra-core, lightning-utilities, gardening_tools, huggingface-hub, fsspec, …)
# uninstalled — `asp_pretrain` would not actually run. Use the base install
# (numpy floor >=1.23.1, no upper cap) so a single numpy version (whatever
# preprocessing requires, currently >=2.2.5) satisfies both repos.
cd "$ASPARAGUS_DIR"
git checkout a074e1f
pip install -e .   # pulls lightning 2.4.0, hydra-core, omegaconf, wandb, nibabel, gardening_tools, huggingface-hub, einops, fsspec, …

# ─── Step 4: asparagus_preprocessing ─────────────────────────────────────────
# Confirms numpy>=2.2.5 (may upgrade torch's numpy; that is intended).
cd "$PREPROC_DIR"
git checkout b9a0311
pip install -e .

# ─── Step 5: dcai-group extras that base install doesn't pull in ─────────────
# Manually install the packages the dcai group adds (without inheriting its
# numpy<2 cap). Skips: pytorch-lightning (lightning 2.4.0 from base is enough),
# the test/ruff dev extras, and pandas (preprocessing already pulls it).
# timm MUST be <=1.0.14: asparagus pyproject.toml and gardening_tools both pin timm<=1.0.14;
# the Primus/EVA backbone (gardening_tools eva.py) passes PatchDropout(..., return_indices=True),
# which timm 1.0.15+ removed. Unpinned `timm` here installed 1.0.27 and broke Primus
# instantiation (Phase 6, 2026-06-14). Keep the pin to match the declared constraint.
pip install monai==1.5.2 "timm==1.0.14" wandb==0.26.1 scikit-learn

# ─── Step 6: Smoke imports ───────────────────────────────────────────────────
cd "$FOMO_ROOT"
python -c "
import numpy
assert tuple(int(x) for x in numpy.__version__.split('.')[:2]) >= (2, 2), f'numpy too old for asparagus_preprocessing: {numpy.__version__}'
print('numpy:', numpy.__version__)
import torch; print('torch:', torch.__version__, '  CUDA available:', torch.cuda.is_available())
import lightning; print('lightning:', lightning.__version__)
import hydra, omegaconf; print('hydra:', hydra.__version__, '  omegaconf OK')
import wandb; print('wandb:', wandb.__version__)
import monai; print('monai:', monai.__version__)
import asparagus; print('asparagus: OK')
import asparagus_preprocessing; print('asparagus_preprocessing: OK')
import nibabel; print('nibabel: OK')
print('ALL IMPORTS OK')
"

# ─── Step 7: Verify entry points ─────────────────────────────────────────────
asp_pretrain --help 2>&1 | head -3
asp_process --help 2>&1 | head -3
asp_split --help 2>&1 | head -3

echo ""
echo "=== INSTALL COMPLETE ==="
echo "Next: copy cluster/env_template.env to $FOMO_ROOT/.env and fill in WANDB_API_KEY"
