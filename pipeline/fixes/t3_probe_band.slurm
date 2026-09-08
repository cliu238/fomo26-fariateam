#!/bin/bash
#SBATCH --job-name=t3-band-probe
#SBATCH --partition=a100,l40s,nvl
#SBATCH --account=<cluster-user>
#SBATCH --qos=qos_gpu
#SBATCH --exclude=n02,n03,n06,n07,n08,n14,l06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=9
#SBATCH --mem=32G
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t3band-%j.out
# =============================================================================
# PROBE 2 of 3 — the near-1 mm band. OFFLINE ONLY. NOTHING IS SUBMITTED.
#
# Question: containers/predict_base.py:_resample_to_spacing is an EXACT identity only at
# exactly 1.000 mm (it returns the same tensor object when the computed output shape equals
# the input shape). Just off 1.000 mm it acts, but the shipped container was already nearly
# right there, so the conform buys almost no field-of-view correction while paying the full
# interpolation cost. That is the one regime where the fix could be net-NEGATIVE and it is
# completely unprobed (nearest measured points: 0.7 mm and 1.5 mm). 0.9375 mm -- a 240 mm
# FOV on a 256 matrix -- is one of the commonest MPRAGE prescriptions and therefore the most
# likely spacing for a brain-age cohort.
#
# INVARIANTS ENFORCED BY THIS SCRIPT:
#   * no Synapse submission of any kind
#   * NO container is rebuilt -- it uses the EXISTING geo_build/task3_geo.sif (conform ON)
#     and the EXISTING containers/task3.sif (conform OFF, the shipped artefact)
#   * the 7 shipped .sif AND the locked v3 stem (run_id=89708) are sha256'd before and
#     after; ANY change exits non-zero
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
P=$R/t3probe
STEM="$R/models/PT902_FOMO300K_HF/resenc_unet_b__3D/script=pretrain/root=lejepa__stem=pretrain_v3/leaf=projects/lejepa/pretrain/lejepa_resenc_b_v3__clargs=logger.wandb_logging=true,training.accumulate_grad_batches=8,training.batch_size=4/split_99_01_00__fold=0/run_id=89708/checkpoints/last.ckpt"
STEM_SHA_EXPECTED=9919fb1e300e3afff17313821b72d14d4a9d41a18aadb32ae25a482ef1c8dab1

echo "########################################################################################"
echo "# PRE-REGISTERED DECISION RULE — recorded HERE, at job start, BEFORE any number exists."
echo "# This block is emitted before a single model is loaded; the log timestamp is the proof."
echo "########################################################################################"
date -u
echo "#"
echo "# Band under test = every condition with nominal spacing in [0.9, 1.1] mm:"
echo "#     A_asis_1mm (1.000)  G (0.9375)  H (0.94)  I (0.98)  J (1.02)  K (1.06)"
echo "#     L_interp_ctrl_1mm (1.000, interpolation-only control)"
echo "# Deltas are ON minus OFF:  d_corr = corr_on - corr_off ;  d_mae = mae_on - mae_off"
echo "#"
echo "#   NO-GO      if ANY band condition has  d_corr < -0.010  OR  d_mae > +0.50"
echo "#   GO         if NO-GO does not trigger AND EVERY band condition is neutral-or-better"
echo "#              at the tight tolerance:  d_corr >= -0.002  AND  d_mae <= +0.10"
echo "#   EQUIVOCAL  otherwise (no NO-GO trigger, but at least one band condition shows a real"
echo "#              but sub-threshold cost)."
echo "#"
echo "# PRE-COMMITTED ACTION ON EQUIVOCAL: do NOT spend attempt 2 on the strength of this"
echo "# probe alone. An EQUIVOCAL reading means the conform is not free in the most likely"
echo "# spacing regime. The decision then requires probe 3 AND the T4/T5 hidden scores, and we"
echo "# ship the conform only if the prior-weighted expected MAE change over a plausible hidden"
echo "# spacing mixture is at least -1.0 yr once the measured band cost is charged against the"
echo "# mismatch-regime gain (D: 18.24 -> 5.87). If no defensible spacing prior can be stated,"
echo "# the default is DO NOT RESUBMIT T3 -- 14.48 is banked and an attempt is irreversible."
echo "#"
echo "# VALIDITY GATES (failure VOIDS the reading, it does not become a NO-GO):"
echo "#   V1 IDEMPOTENCE  A_asis_1mm and L_interp_ctrl_1mm must be EXACTLY equal OFF vs ON."
echo "#   V2 REGRESSION   the re-scored A-F rows must reproduce the 8/02 summary to"
echo "#                   |dMAE|<=0.02 and |dCORR|<=0.002 (not bit-exact: the 8/02 run was on"
echo "#                   an L40S and bf16 is not bit-identical across GPU architectures)."
echo "#   V3 OFF-PARITY   the geo container's OFF arm must match the SHIPPED task3.sif to"
echo "#                   |dMAE|<=0.25 and |dCORR|<=0.01 on every condition."
echo "########################################################################################"
echo

hostname; date -u
nvidia-smi -L | head -1 || { echo "FATAL dead GPU node" >&2; exit 99; }
echo "--- scratch headroom (pool was 98% full) ---"
df -h /weka/scratch | tail -1

# `module` was NOT on PATH on l01 during the 8/02 geofix job (harmless there, fatal here:
# STEP 1 needs a host python with numpy+nibabel+scipy). Resolve an interpreter explicitly
# and PROVE it can import what the generator needs, before anything expensive runs.
module purge 2>/dev/null; module load gcc/9.3.0 python/3.11.9 2>/dev/null || \
  echo "NOTE: module command unavailable on $(hostname) -- falling back to the venv/system python"
source $R/fomo_env/bin/activate 2>/dev/null || true
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
cd $R

PYBIN=""
for cand in "$R/fomo_env/bin/python" "$(command -v python3 || true)" /usr/bin/python3; do
  [ -n "$cand" ] && [ -x "$cand" ] || continue
  if "$cand" -c "import numpy, nibabel, scipy" >/dev/null 2>&1; then PYBIN="$cand"; break; fi
done
if [ -z "$PYBIN" ]; then
  echo "FATAL: no host python with numpy+nibabel+scipy on $(hostname)" >&2; exit 94
fi
echo "host python: $PYBIN"
"$PYBIN" -c "import numpy,nibabel,scipy;print('  numpy',numpy.__version__,'nibabel',nibabel.__version__,'scipy',scipy.__version__)"

GEO=$R/geo_build/task3_geo.sif
SHIP=$R/containers/task3.sif
for S in "$GEO" "$SHIP"; do
  [ -f "$S" ] || { echo "FATAL: missing $S -- and rebuilding is FORBIDDEN for this probe" >&2; exit 97; }
done

echo
echo "### PROVENANCE: exact images and code this job will run ###"
sha256sum "$GEO" "$SHIP"
sha256sum $R/cluster/t3_geometry_probe_band.py $R/cluster/t3_probe_score_band.py \
          $R/cluster/t3_probe_score_shipped_band.py $R/cluster/t3_band_verdict.py

echo
echo "### INVARIANT GUARD — BEFORE ###"
sha256sum $R/containers/*.sif | tee $P/band_sif_before.txt
sha256sum "$STEM" | tee $P/band_stem_before.txt
STEM_SHA_NOW=$(awk '{print $1}' $P/band_stem_before.txt)
if [ "$STEM_SHA_NOW" != "$STEM_SHA_EXPECTED" ]; then
  echo "FATAL: locked v3 stem sha256 is $STEM_SHA_NOW, expected $STEM_SHA_EXPECTED" >&2
  exit 96
fi
echo "locked v3 stem (run_id=89708) matches the R4 canonical sha256"

RC=0

echo
echo "############################################################################"
echo "# STEP 1 — generate the new near-1mm conditions (existing A-F are NOT touched)"
echo "############################################################################"
NPROC=8 "$PYBIN" $R/cluster/t3_geometry_probe_band.py || { echo "STEP 1 FAILED" >&2; RC=11; }

if [ $RC -eq 0 ]; then
  echo
  echo "############################################################################"
  echo "# STEP 2 — A/B (conform OFF vs ON) inside geo_build/task3_geo.sif, one model load"
  echo "############################################################################"
  apptainer exec --nv \
    --bind $P:/probe \
    --bind $R/cluster:/code:ro \
    "$GEO" python /code/t3_probe_score_band.py || { echo "STEP 2 FAILED" >&2; RC=12; }
fi

if [ $RC -eq 0 ]; then
  echo
  echo "############################################################################"
  echo "# STEP 3 — the SHIPPED task3.sif on the SAME volumes (validity gate V3)"
  echo "############################################################################"
  apptainer exec --nv \
    --bind $P:/probe \
    --bind $R/cluster:/code:ro \
    "$SHIP" python /code/t3_probe_score_shipped_band.py || { echo "STEP 3 FAILED" >&2; RC=13; }
fi

if [ $RC -eq 0 ]; then
  echo
  echo "############################################################################"
  echo "# STEP 4 — V3 OFF-PARITY + FINAL pre-registered verdict"
  echo "############################################################################"
  R=$R "$PYBIN" $R/cluster/t3_band_verdict.py || { echo "STEP 4 FAILED" >&2; RC=14; }
fi

echo
echo "### INVARIANT GUARD — AFTER ###"
sha256sum $R/containers/*.sif > $P/band_sif_after.txt
sha256sum "$STEM" > $P/band_stem_after.txt
GUARD=0
if diff -q $P/band_sif_before.txt $P/band_sif_after.txt >/dev/null; then
  echo "INVARIANT OK: all 7 shipped .sif byte-identical"
else
  echo "FATAL: a shipped .sif CHANGED during the probe" >&2
  diff $P/band_sif_before.txt $P/band_sif_after.txt >&2
  GUARD=98
fi
if diff -q $P/band_stem_before.txt $P/band_stem_after.txt >/dev/null; then
  echo "INVARIANT OK: locked v3 stem byte-identical ($STEM_SHA_EXPECTED)"
else
  echo "FATAL: the locked v3 stem CHANGED during the probe" >&2
  diff $P/band_stem_before.txt $P/band_stem_after.txt >&2
  GUARD=95
fi

echo
df -h /weka/scratch | tail -1
date -u
if [ $GUARD -ne 0 ]; then echo "=== EXIT $GUARD (invariant violation) ==="; exit $GUARD; fi
if [ $RC -ne 0 ];   then echo "=== EXIT $RC (probe step failed) ===";      exit $RC; fi
echo "=== done: outputs in $P/t3_band_summary.json, $P/t3_band_shipped_off.json, $P/t3_band_verdict.json ==="
