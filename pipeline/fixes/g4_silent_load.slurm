#!/bin/bash
#SBATCH --job-name=fomo26-g4-silentload
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/g4-silentload-%j.out
# =============================================================================
# G4 — silent partial-load audit (docs/final_plan_20260803.md, required pre-flight gate).
#
# Gates G1 and G3 were run as job 1988089; G4 never was until job 2011320, which covered
# t1-t5 whole-model and passed CLEAN. This dispatch EXTENDS 2011320 (does not re-derive it):
# the loop now covers all 7 shipped containers. t1-t5 stay whole-model (zero missing, zero
# unexpected across the entire state_dict). t6/t7 are checked ENCODER-SCOPED (zero missing
# AND zero unexpected among encoder.* keys only) because task67_predict.py's model is built
# as resenc_unet_b_clsreg while the real checkpoint's decoder was produced by a plain
# resenc_unet_b (asp_pretrain) — two genuinely disjoint decoder classes on an identical
# encoder config; that remainder is reported (never dropped) and is harmless because
# predict_base.embed calls only model._encode(x). Symmetric on missing AND unexpected.
#
# It closes the failure class where `load_state_dict(..., strict=False)` leaves model
# parameters at random init without any error — the class that already bit T1 (2,592 params
# never pretrained) and that the official validator provably cannot see (its fixtures are
# 32x32x16 synthetic noise).
#
# Runs INSIDE each shipped .sif against that container's own /app/model.ckpt, so it audits the
# exact artifact that was submitted, not a local reconstruction of it.
#
# CPU ONLY — cannot delay any GPU job. Read-only: no rebuild, no training, no submission, and
# the shipped .sif are sha256-verified before and after.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
hostname; date -u
module purge
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

echo "### disk (G5: pool sits ~98%) ###"
df -h /scratch | tail -1

echo
echo "### invariant guard BEFORE ###"
sha256sum $R/containers/*.sif | tee /tmp/g4_before.txt

RC_ALL=0
for T in t1 t2 t3 t4 t5 t6 t7; do
  N="${T#t}"
  SIF="$R/containers/task${N}.sif"
  echo
  echo "############################################################################"
  echo "# G4 ${T} — ${SIF}"
  echo "############################################################################"
  apptainer exec --bind "$R/cluster:/audit" "$SIF" \
      python3 /audit/g4_silent_load_audit.py --task "$T" --ckpt /app/model.ckpt
  RC=$?
  echo "G4 ${T} rc=${RC}"
  [ "$RC" -ne 0 ] && RC_ALL=1
done

echo
echo "### invariant guard AFTER ###"
sha256sum $R/containers/*.sif > /tmp/g4_after.txt
if diff -q /tmp/g4_before.txt /tmp/g4_after.txt >/dev/null; then
  echo "OK: all 7 shipped .sif byte-identical before and after"
else
  echo "FATAL: a shipped .sif changed"; diff /tmp/g4_before.txt /tmp/g4_after.txt; RC_ALL=2
fi

date -u
echo "### G4 OVERALL rc=${RC_ALL} (0=every head fully loaded, 1=silent partial load found) ###"
exit $RC_ALL
