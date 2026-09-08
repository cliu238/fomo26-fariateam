#!/bin/bash
#SBATCH --job-name=fomo26-t3-skull-strip
#SBATCH --partition=a100,l40s
#SBATCH --qos=qos_gpu
#SBATCH --account=<cluster-user>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t3-skull-strip-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/t3-skull-strip-%j.err

# PRE-SUBMIT CHECKLIST (run all steps on login node before sbatch):
#
#   1. On login node: check for dep conflicts (DO NOT install yet):
#      source /scratch/<cluster-user>/cliu238/fomo26/fomo_env/bin/activate
#      pip install hd-bet nnunetv2 SimpleITK scikit-image --dry-run 2>&1 | \
#        grep -E "Would install|Attempting uninstall|torch|lightning|ERROR"
#      PASS: no "Attempting uninstall torch==2.6.0" or lightning==2.4.0 downgrade
#      FAIL: -> use TWO-VENV FALLBACK below instead
#
#   2. If PASS (no conflict): install hd-bet into fomo_env:
#      pip install hd-bet nnunetv2 SimpleITK scikit-image
#
#   3. If FAIL (dep conflict with torch/lightning): create separate bet_env:
#      python3.11 -m venv /scratch/<cluster-user>/cliu238/fomo26/bet_env
#      source /scratch/<cluster-user>/cliu238/fomo26/bet_env/bin/activate
#      pip install hd-bet nnunetv2 SimpleITK scikit-image nibabel scipy
#      Then uncomment the TWO-VENV FALLBACK block below (lines marked UNCOMMENT)
#      Note: t3_skull_strip_eval.slurm will need updating to use bet_env for the
#            skull-strip step and fomo_env for the asparagus inference step.
#
#   4. Pre-download HD-BET model on login node (requires internet ~300MB):
#      source /scratch/<cluster-user>/cliu238/fomo26/fomo_env/bin/activate
#      python -c "from HD_BET.checkpoint_download import maybe_download_parameters; maybe_download_parameters()"
#      Expected: downloads to ~/hd-bet_params/release_2.0.0/ or "already present"
#      Verify: ls ~/hd-bet_params/
#
#   5. Rsync scripts to cluster:
#      rsync -av /path/to/fomo2026/cluster/private_eval_t3_skull_strip.py \
#                /path/to/fomo2026/cluster/slurm/t3_skull_strip_eval.slurm \
#                dsai:/scratch/<cluster-user>/cliu238/fomo26/cluster/
#      (ensure cluster/slurm/ subdir exists on cluster)
#
#   6. Create logs dir if needed:
#      ssh dsai "mkdir -p /scratch/<cluster-user>/cliu238/fomo26/logs/"
#
#   7. Verify imports + firewall (no GPU, no HD-BET run):
#      ssh dsai "cd /scratch/<cluster-user>/cliu238/fomo26 && source fomo_env/bin/activate && \
#        set -a && source .env && set +a && \
#        python cluster/private_eval_t3_skull_strip.py --dry-run-imports 2>&1"
#      PASS: prints "DRY-RUN-IMPORTS OK" and "MOCK-FIREWALL-BREACH TEST: passed"

# ---

if command -v module >/dev/null 2>&1; then
    module purge
    module load gcc/9.3.0 python/3.11.9
fi

export FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
source $FOMO_ROOT/fomo_env/bin/activate
set -a; source $FOMO_ROOT/.env; set +a
export FOMO_ROOT=/scratch/<cluster-user>/cliu238/fomo26
export WANDB_MODE=offline TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 NUMEXPR_MAX_THREADS=8
cd $FOMO_ROOT

# HD-BET MODEL PRE-DOWNLOAD GUARD
# Fails fast if model was not pre-downloaded on login node (compute nodes block HTTP).
if [ ! -d "$HOME/hd-bet_params" ]; then
    echo "ERROR: HD-BET model not pre-downloaded. Run on login node:" >&2
    echo "  python -c 'from HD_BET.checkpoint_download import maybe_download_parameters; maybe_download_parameters()'" >&2
    echo "Then re-submit this job." >&2
    exit 1
fi

# TWO-VENV FALLBACK: uncomment if pip --dry-run (PRE-SUBMIT step 1) shows torch/lightning conflict
# If hd-bet conflicts with fomo_env, uncomment these lines and comment out the FULL RUN line below.
# This two-pass approach uses bet_env for skull-stripping, fomo_env for asparagus inference.
# The skull_strip_and_center() idempotency (skips already-processed bet_paths) makes a re-run safe.
#
# --- UNCOMMENT BELOW IF USING bet_env (dep conflict path) ---
# deactivate
# source $FOMO_ROOT/bet_env/bin/activate
# # Skull-strip only (bet_env has hd-bet + nibabel but NOT asparagus):
# python -c "
# import sys, pathlib
# ROOT = pathlib.Path('$FOMO_ROOT')
# sys.path.insert(0, str(ROOT))
# from cluster.private_eval_t3_skull_strip import run_hdbet_batch, subjects, BET_DIR
# import os; os.makedirs(BET_DIR, exist_ok=True)
# subs = subjects('$FOMO_ROOT/../<slurm-account>/FOMO/data_external/task3_brain_age_external_org', 9999)
# t1s = [t for _,t,_ in subs]
# bets = [os.path.join(BET_DIR, s, 't1w_bet.nii.gz') for s,_,_ in subs]
# new_t = [t for t,b in zip(t1s,bets) if not os.path.exists(b)]
# new_b = [b for t,b in zip(t1s,bets) if not os.path.exists(b)]
# [os.makedirs(os.path.dirname(b), exist_ok=True) for b in new_b]
# if new_t: run_hdbet_batch(new_t, new_b, device='cuda')
# print('Skull-strip pass complete.')
# "
# deactivate
# source $FOMO_ROOT/fomo_env/bin/activate
# # Inference + eval only (reads existing BET_DIR NIfTIs, runs asparagus inference):
# # The main script is idempotent: since all bet_paths exist, HD-BET step is skipped.
# # python cluster/private_eval_t3_skull_strip.py  <-- use this line after bet_env pass
# --- END TWO-VENV FALLBACK ---
#
# Notes for bet_env creation if needed:
#   python3.11 -m venv /scratch/<cluster-user>/cliu238/fomo26/bet_env
#   source $FOMO_ROOT/bet_env/bin/activate
#   pip install hd-bet nnunetv2 SimpleITK scikit-image nibabel scipy

# ---

# SMOKE TEST: run first to verify imports + pipeline on 5 subjects (optional but recommended)
# ssh dsai "cd $FOMO_ROOT && source fomo_env/bin/activate && set -a && source .env && set +a && \
#   python cluster/private_eval_t3_skull_strip.py --smoke 2>&1 | tail -40"
# PASS: prints "Firewall OK", "n_subjects=5", official control MAE in [1.5,6.0], verdict string

# Import pre-flight (no GPU, no HD-BET, verifies firewall + constants):
# python cluster/private_eval_t3_skull_strip.py --dry-run-imports

# FULL RUN (single-venv path, primary):
python cluster/private_eval_t3_skull_strip.py
