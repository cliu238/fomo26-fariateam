#!/bin/bash
#SBATCH --job-name=t5-cuefree
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --qos=qos_gpu
#SBATCH --exclude=n02,n03,n06,n07,n08,n14,l06
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t5cuefree-%j.out
# =============================================================================================
# T5 CUE-FREE FROZEN PROBE.  OFFLINE ONLY.
#   * NOTHING is submitted to Synapse. NO container is built or modified. NO git write.
#   * FROZEN probe: torch.no_grad() throughout, no optimizer, no backward pass, no ckpt write.
#   * It EXECUTES one existing image read-only: $R/containers/task5.sif (the SHIPPED artefact).
#   * All 7 shipped .sif AND the locked v3 stem (run_id=89708) are sha256'd before AND after;
#     any change exits non-zero.
#   * CPU partition only, so no GPU job is delayed.
# =============================================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
W=$R/t5cuefree          # SCRIPT dir — t5_cuefree_probe.py is exec'd from here. Never repoint.
# ── STEM / OUTPUT PARAMETERIZATION ────────────────────────────────────
# All three default to EXACTLY the v3 constants, so a bare `sbatch` with no environment is
# byte-identical to the 2026-08-04 v3 run that produced the shipped task5_probe.sif evidence.
#   T5CF_STEM_OVERRIDE  absolute path (or symlink) to a different pretrain stem
#   T5CF_STEM_SHA       its sha256 — guards BOTH this wrapper's before/after check and the
#                       probe's own in-python assertion
#   T5CF_OUT            OUTPUT dir. MUST be redirected for a non-v3 stem: $W/choices.json,
#                       census.json, scalars.json and features.npz are the v3 probe's
#                       artifacts and the shipped Methods task5_probe.sif was fitted from them.
STEM="${T5CF_STEM_OVERRIDE:-$R/models/PT902_FOMO300K_HF/resenc_unet_b__3D/script=pretrain/root=lejepa__stem=pretrain_v3/leaf=projects/lejepa/pretrain/lejepa_resenc_b_v3__clargs=logger.wandb_logging=true,training.accumulate_grad_batches=8,training.batch_size=4/split_99_01_00__fold=0/run_id=89708/checkpoints/last.ckpt}"
STEM_SHA_EXPECTED="${T5CF_STEM_SHA:-9919fb1e300e3afff17313821b72d14d4a9d41a18aadb32ae25a482ef1c8dab1}"
export T5CF_STEM="$STEM"
export T5CF_STEM_SHA="$STEM_SHA_EXPECTED"
export T5CF_OUT="${T5CF_OUT:-$W}"
mkdir -p "$T5CF_OUT"
echo "T5CF_STEM=$T5CF_STEM"
echo "T5CF_STEM_SHA=$T5CF_STEM_SHA"
echo "T5CF_OUT=$T5CF_OUT"

echo "########################################################################################"
echo "# PRE-REGISTERED DECISION RULE — recorded HERE, at job start, BEFORE ANY NUMBER EXISTS."
echo "# The log timestamp is the proof. No threshold below is changed after the fact."
echo "########################################################################################"
echo "#"
echo "# THE ONE QUESTION: is there ANY cue-free signal in the released T5 data at all?"
echo "#"
echo "# WHY IT IS OPEN. The released T5 set (n=48, 24 case / 24 control) carries a severe"
echo "# preprocessing shortcut: the shipped container crops to a fixed 128-VOXEL box, so any"
echo "# subject with fewer than 128 voxels on RAS axis 1 gets a zero PAD BAND, and 14 of the 15"
echo "# padded subjects are CONTROLS. The fed axis-1 voxel count alone predicts the label at"
echo "# AUROC 0.8420 (native) / 0.9245 (0.65 mm conform). The shipped head scores held-out AUROC"
echo "# 1.0000 internally and 0.4796 (chance) on the hidden validation set. The only condition"
echo "# measured so far that removes the cue (G6_ax1crop111: cue AUROC exactly 0.5000) gave"
echo "# held-out AUROC 0.5000 — but on 6 pos / 4 neg = 24 pairs, whose exact null central-95%"
echo "# interval is [0.125, 0.875] (p = 0.543). That cell cannot exclude a true AUROC of 0.875."
echo "# So cue-free signal is neither proven absent nor proven present."
echo "#"
echo "# DESIGN. A FROZEN-ENCODER probe, NOT a finetune. No training of the network."
echo "#   FEED (primary, CUEFREE): every subject resampled to 0.65 mm ISOTROPIC (PMG is a"
echo "#     mm-scale gyral abnormality and 1.0 mm was already shown to make the head degenerate),"
echo "#     then cropped to a FIXED-MILLIMETRE box CENTRED ON THE HEAD CENTROID, the box size"
echo "#     chosen BY MEASUREMENT so every subject's imaged head fully covers it. Result:"
echo "#     byte-shape-identical tensors, ZERO padding for anybody, identical fed spacing,"
echo "#     identical fed mm extent. Intensity z-score is computed INSIDE the fed box (NOT the"
echo "#     container's whole-volume Torch_Normalize, whose statistics depend on how much"
echo "#     neck/background is in the FOV and would re-import a FOV cue)."
echo "#   FEED (secondary, CUEFREE_HARM): identical, but each subject is first blurred to the"
echo "#     cohort's COARSEST native spacing per axis, so interpolation blur — which tracks"
echo "#     native spacing and is invisible to every voxel-count scalar — cannot carry the label."
echo "#   FEED (contrast, NATIVE): the SHIPPED container feed byte-for-byte, via the image's own"
echo "#     /app/predict_base._clsreg_input(128^3). This quantifies how much of the apparent"
echo "#     internal performance was the cue."
echo "#   ENCODER: the frozen v3 pretrained stem, run_id=89708, sha256 9919fb1e...dab1 — the same"
echo "#     stem all 7 shipped containers are built on — global-avg-pooled final encoder stage"
echo "#     = 320-d (feature_dim=320 for resenc_unet_b_clsreg). Deliberately the STEM and not the"
echo "#     finetuned /app/model.ckpt: the finetuned encoder was trained on these 48 labels"
echo "#     through the cue, so cross-validating its features would be leakage. A random-init"
echo "#     (Kaiming) encoder of identical architecture is run as a reference arm."
echo "#   CLASSIFIER: L2 logistic regression, NESTED cross-validation — inner 4-fold picks C from"
echo "#     {1e-4,1e-3,1e-2,1e-1,1,10}, outer loop estimates performance; repeated 5x5"
echo "#     stratified. Scaling, C selection and fitting never see the outer-test subject."
echo "#     Point estimate = mean over the 5 repeats of the per-repeat pooled-OOF AUROC."
echo "#     95% CI = stratified subject bootstrap (10k) of the repeat-averaged OOF scores."
echo "#     Plus a label-permutation test that re-runs the WHOLE nested pipeline on permuted"
echo "#     labels, and the exact Mann-Whitney p."
echo "#"
echo "# SELECTION RULES, fixed now, decided by MEASUREMENT and never by the outcome AUROC:"
echo "#   BOX     = the LARGEST candidate side length in {160,128,96,64} voxels (all multiples of"
echo "#             32, which resenc_unet_b requires) such that EVERY subject's head-mask bbox"
echo "#             covers the box around its centre. If none is feasible => VOID-PREPROC."
echo "#   CENTRING= two candidates are measured (A: head-mask centroid; B: vertex-anchored on RAS"
echo "#             axis 2). The one whose CROP-CENTRE control scalars deviate least from AUROC"
echo "#             0.5 is used. Rationale: the confounded axis is exactly the axis on which the"
echo "#             FOV truncates the head, so a mask-derived centre could smuggle the cue back."
echo "#   PRIMARY ARM = CUEFREE_v3, UNLESS the native-spacing control leaks (|AUROC-0.5| > 0.05"
echo "#             on any axis), in which case CUEFREE_HARM_v3 becomes primary because"
echo "#             interpolation blur would then be a live cue channel."
echo "#"
echo "# THE NEGATIVE CONTROL IS THE MOST IMPORTANT OUTPUT — it is the validity gate."
echo "#   On the FED tensors, the AUROC of every geometry scalar as a label predictor:"
echo "#   FORMAL GATE SET: per-axis fed voxel count, per-axis pad width, per-axis fed mm extent,"
echo "#   per-axis fed spacing, per-axis head-bbox mm, and the count of exactly-zero voxels"
echo "#   (both in the raw crop and in the fed tensor). EVERY member must satisfy"
echo "#   |AUROC - 0.5| <= 0.05. If any exceeds that, the geometry is NOT cue-free and the whole"
echo "#   result is VOID — the read-out must say so loudly instead of reporting a number."
echo "#   Also REPORTED but NON-VOIDING (they are not contents of the fed tensor): crop origin,"
echo "#   crop centre, crop-centre-minus-array-centre, native shape/mm/spacing, upsample factor,"
echo "#   fed mean/sd. Native extent doubles as the POSITIVE control that the upstream shortcut"
echo "#   really exists. The NATIVE contrast arm is EXPECTED to leak; it never gates."
echo "#"
echo "# VERDICT (applies to the PRIMARY arm):"
echo "#   PASS  = outer-loop AUROC >= 0.70 AND the lower bound of its 95% CI > 0.50 AND every"
echo "#           negative-control scalar within +/-0.05 of 0.5."
echo "#           => cue-free signal exists; a retrained head is justified."
echo "#   FAIL  = outer-loop AUROC <= 0.60, OR the CI lower bound <= 0.50, with the negative"
echo "#           control clean.  => write T5 off at chance; no further T5 engineering."
echo "#   VOID  = any FORMAL negative-control scalar outside +/-0.05 — the geometry leaked and"
echo "#           the number means nothing. Sub-classified for actionability:"
echo "#             VOID-PREPROC = a preprocessing-controlled fed-geometry scalar leaked (my"
echo "#                            pipeline is at fault; the feed must be rebuilt), or"
echo "#             VOID-ANATOMY = ONLY the head-size scalar leaked (the fed tensors are"
echo "#                            shape-identical and unpadded by construction, but the cohort"
echo "#                            confounds head size with the label, so any AUROC is a"
echo "#                            confounded upper bound, not evidence of gyral signal)."
echo "#   WEAK  = 0.60 < outer AUROC < 0.70 (with a clean control). STATED IN ADVANCE, this is"
echo "#           NOT sufficient to justify a retrain: at n=48 the 95% CI around 0.65 spans"
echo "#           roughly +/-0.14, so it cannot separate 'real weak signal' from 'noise'. The"
echo "#           pre-committed action is NO retrain and NO T5 submission justified by this"
echo "#           probe; the finding is recorded, and any future T5 attempt must be argued from"
echo "#           something else (e.g. that the incumbent already scores chance and the queue"
echo "#           has spare attempts), never from a WEAK number dressed up as a PASS."
echo "#"
echo "# SCOPE LIMIT, acknowledged in advance: n=48 (24/24) gives an AUROC standard error near"
echo "# 0.05-0.08. This probe measures whether cue-free discriminative information is LINEARLY"
echo "# DECODABLE from the frozen v3 stem's 320-d global-pooled features inside a fixed"
echo "# millimetre box. It is NOT an estimate of hidden-set AUROC, and a FAIL does not prove"
echo "# 'no information anywhere' — only 'none that this probe can see'. It also cannot rule out"
echo "# anatomical mis-registration of the box across subjects: without a registration step no"
echo "# scalar can certify that the same anatomy is sampled in every subject."
echo "########################################################################################"
echo
hostname; date -u
module purge
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
echo "### disk ###"; df -h /scratch | tail -1
mkdir -p $W $R/logs

echo
echo "### invariant guard BEFORE ###"
sha256sum $R/containers/*.sif > /tmp/t5cf_sif_before.txt
sha256sum "$STEM"             > /tmp/t5cf_stem_before.txt
cat /tmp/t5cf_sif_before.txt /tmp/t5cf_stem_before.txt
if ! grep -q "$STEM_SHA_EXPECTED" /tmp/t5cf_stem_before.txt; then
  echo "FATAL: stem sha256 does not match the expected value ($STEM_SHA_EXPECTED)" >&2; exit 97
fi

echo
echo "############################################################################"
echo "# THE PROBE — read-only exec of the SHIPPED task5.sif, explicit --bind of \$R"
echo "############################################################################"
# FIX 2026-08-03: asparagus.paths.get_environment_variable() does os.makedirs() at IMPORT
# time; inside the container /app/models is read-only, so the import died with Errno 30.
# Point the asparagus paths at writable scratch (dirs already exist) before exec.
export APPTAINERENV_ASPARAGUS_MODELS=$R/models
export APPTAINERENV_ASPARAGUS_DATA=$R/processed_data
export APPTAINERENV_ASPARAGUS_RESULTS=$R/t5cuefree/_asp_results
mkdir -p $R/t5cuefree/_asp_results
apptainer exec --bind $R:$R $R/containers/task5.sif \
  python $W/t5_cuefree_probe.py
RC=$?
echo "PROBE rc=$RC"

echo
echo "### invariant guard AFTER ###"
sha256sum $R/containers/*.sif > /tmp/t5cf_sif_after.txt
sha256sum "$STEM"             > /tmp/t5cf_stem_after.txt
cp /tmp/t5cf_sif_before.txt "$T5CF_OUT/sif_before.txt"
cp /tmp/t5cf_sif_after.txt  "$T5CF_OUT/sif_after.txt"
cp /tmp/t5cf_stem_before.txt "$T5CF_OUT/stem_before.txt"
cp /tmp/t5cf_stem_after.txt  "$T5CF_OUT/stem_after.txt"
if diff -q /tmp/t5cf_sif_before.txt /tmp/t5cf_sif_after.txt >/dev/null \
   && diff -q /tmp/t5cf_stem_before.txt /tmp/t5cf_stem_after.txt >/dev/null; then
  echo "INVARIANT OK: all 7 shipped .sif and the probed stem are byte-identical"
else
  echo "FATAL: a shipped artefact CHANGED during a read-only probe" >&2
  diff /tmp/t5cf_sif_before.txt /tmp/t5cf_sif_after.txt >&2
  diff /tmp/t5cf_stem_before.txt /tmp/t5cf_stem_after.txt >&2
  exit 98
fi
df -h /scratch | tail -1
date -u
echo "=== done (probe rc=$RC) ==="
exit $RC
