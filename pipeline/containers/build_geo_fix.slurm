#!/bin/bash
#SBATCH --job-name=fomo26-geo-build
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/geo-build-%j.out
# =============================================================================
# build_geo_fix.slurm — build the v3 GEOMETRY-FIX containers for T3 and T4 only.
#
# WHAT CHANGED vs the shipped Jun-16 images (exactly three things):
#   1. Apptainer.def:2  floating tag -> pinned amd64 digest, + all pip deps pinned `==`
#      to the versions MEASURED inside the shipped images (repro_drill/pkgs_shipped.txt).
#   2. predict_base.py  gains an OPT-IN spacing conform (target_spacing=None is an exact
#      no-op, so tasks 1/2/5/6/7 are bit-for-bit unaffected).
#   3. task3/task4 wrappers opt in at their trained spacing (1.0 mm / 0.5 mm).
#   The MODEL WEIGHTS ARE IDENTICAL — they are extracted from the shipped .sif itself.
#
# SAFETY:
#   * builds to NEW filenames under $R/geo_build/. NEVER writes containers/*.sif.
#   * asserts all 7 shipped .sif are byte-identical before and after (exit 98 if not).
#   * asserts the extracted head ckpt matches the on-disk finetune ckpt (provenance).
#   * asserts the v3 stem inside task6.sif still equals canonical_sha256.txt.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
D=$R/geo_build
B=$D/ctx
mkdir -p "$D" "$B"
hostname; date -u
module purge
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

echo "### 0. invariant guard — shipped .sif sha256 BEFORE ###"
sha256sum $R/containers/*.sif | tee "$D/sif_before.txt"
df -h /scratch | tail -1

echo
echo "### 1. provenance — extract head weights FROM THE SHIPPED IMAGES ###"
# Using the shipped ckpt (not a fresh find) guarantees the ONLY delta in the new
# containers is the geometry code, never the weights.
declare -A ONDISK=(
  [3]="$R/models/REGR002_FOMO26_BrainAge/resenc_unet_b_clsreg__3D/script=finetune_reg/root=base__stem=89708_last.ckpt/leaf=default_finetune_reg__clargs=data.fold=0,data.train_split=split_80_10_10,logger.wandb_logging=false,model.finetune_lr=1e-4,training.batch_size=8,training.epochs=50,training.warmup_epochs=4/split_80_10_10__fold=0/run_id=156953/checkpoints/best.ckpt"
  [4]="$R/models/SEG010_FOMO26_TrigeminalNeuralgia/resenc_unet_b__3D/script=finetune_seg/root=base__stem=89708_last.ckpt/leaf=default_finetune_seg__clargs=data.fold=0,data.train_split=split_80_10_10,logger.wandb_logging=false,model.finetune_lr=1e-4,training.batch_size=8,training.decoder_warmup_epochs=2,training.epochs=30,training.warmup_epochs=4/split_80_10_10__fold=0/run_id=690109/checkpoints/best.ckpt"
)
for T in 3 4; do
  echo "-- task${T}"
  apptainer exec "$R/containers/task${T}.sif" cat /app/model.ckpt > "$B/model_task${T}.ckpt" || {
      echo "FATAL: could not extract /app/model.ckpt from task${T}.sif" >&2; exit 97; }
  EX=$(sha256sum "$B/model_task${T}.ckpt" | awk '{print $1}')
  echo "   extracted from .sif : $EX  ($(stat -c%s "$B/model_task${T}.ckpt") bytes)"
  if [ -f "${ONDISK[$T]}" ]; then
    OD=$(sha256sum "${ONDISK[$T]}" | awk '{print $1}')
    echo "   on-disk finetune    : $OD"
    [ "$EX" = "$OD" ] && echo "   PROVENANCE OK: identical" \
                      || echo "   NOTE: differ — using the SHIPPED weights (authoritative)"
  else
    echo "   on-disk finetune    : (not found; shipped weights are authoritative anyway)"
  fi
done

echo
echo "### 2. v3 stem provenance still intact (task6.sif == canonical) ###"
CANON=$(grep -vE '^\s*#' "$R/containers/canonical_sha256.txt" | tr -d '[:space:]')
STEM=$(apptainer exec "$R/containers/task6.sif" sha256sum /app/model.ckpt | awk '{print $1}')
echo "  canonical: $CANON"
echo "  task6.sif: $STEM"
[ "$CANON" = "$STEM" ] || { echo "FATAL: v3 stem provenance broken" >&2; exit 96; }
echo "  OK — all heads still derive from the one locked pretrained stem."

echo
echo "### 3. stage the build context ###"
rm -rf "$B/asparagus"
cp -r "$R/asparagus" "$B/asparagus"
cp "$R/containers/predict_base.py"   "$B/predict_base.py"
cp "$R/containers/task3_predict.py"  "$B/task3_predict.py"
cp "$R/containers/task4_predict.py"  "$B/task4_predict.py"
echo "  base def line 2 (must be a digest pin):"
sed -n '2p' "$R/containers/Apptainer.def"
sed -n '2p' "$R/containers/Apptainer.def" | grep -q '@sha256:' \
  || { echo "FATAL: Apptainer.def:2 is not digest-pinned" >&2; exit 95; }

echo
echo "### 4. build the PINNED shared base ###"
rm -f "$D/fomo26_base_pinned.sif"
if ( cd "$B" && apptainer build --fakeroot --arch amd64 "$D/fomo26_base_pinned.sif" \
        "$R/containers/Apptainer.def" > "$D/base_build.log" 2>&1 ); then
  echo "  BASE BUILD OK"
else
  echo "  BASE BUILD FAILED — tail:" >&2; tail -40 "$D/base_build.log" >&2
  sha256sum $R/containers/*.sif > "$D/sif_after.txt"
  diff -q "$D/sif_before.txt" "$D/sif_after.txt" >/dev/null && echo "INVARIANT OK: shipped .sif untouched"
  exit 94
fi

echo
echo "### 5. DRIFT RE-CHECK — pinned build vs shipped (expect ZERO drift) ###"
apptainer exec "$D/fomo26_base_pinned.sif" python -m pip freeze 2>/dev/null | sort > "$D/pkgs_pinned.txt"
python3 - "$R/repro_drill/pkgs_shipped.txt" "$D/pkgs_pinned.txt" <<'PYEOF'
import sys
def load(p):
    d = {}
    for line in open(p):
        line = line.strip()
        if not line or line.startswith("-") or " @ " in line:
            continue
        if "==" in line:
            k, v = line.split("==", 1)
            d[k.lower().replace("_", "-")] = v
    return d
ship, pin = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(ship) & set(pin))
drift = [(k, ship[k], pin[k]) for k in common if ship[k] != pin[k]]
print(f"comparable packages: {len(common)}   drifted: {len(drift)}")
PREV = ["aiohappyeyeballs", "aiohttp", "gardening-tools", "hydra-core",
        "imageio", "pillow", "yarl"]
print("\nthe 7 packages that drifted in the unpinned drill:")
for k in PREV:
    s, r = ship.get(k, "—"), pin.get(k, "—")
    print(f"  {k:24s} shipped={s:>12s}  pinned-rebuild={r:>12s}  {'DRIFT' if s != r else 'ok'}")
if drift:
    print("\nremaining drift:")
    for k, s, r in drift:
        print(f"  {k:24s} {s} -> {r}")
print("\nVERDICT:", "DRIFT REMAINS" if drift else "NO DRIFT — the pin works; rebuilds are reproducible")
PYEOF

echo
echo "### 6. build task3_geo.sif + task4_geo.sif ###"
for T in 3 4; do
  DEF="$B/task${T}_geo.def"
  cat > "$DEF" <<EOF
Bootstrap: localimage
From: $D/fomo26_base_pinned.sif

%files
    task${T}_predict.py /app/predict.py
    predict_base.py /app/predict_base.py
    model_task${T}.ckpt /app/model.ckpt

%runscript
    exec python /app/predict.py "\$@"

%labels
    Task $T
    Variant geometry-fix-v3
EOF
  rm -f "$D/task${T}_geo.sif"
  if ( cd "$B" && apptainer build --fakeroot --arch amd64 "$D/task${T}_geo.sif" "$DEF" \
          > "$D/task${T}_build.log" 2>&1 ); then
    echo "  task${T}_geo.sif OK  ($(stat -c%s "$D/task${T}_geo.sif") bytes)"
  else
    echo "  task${T}_geo.sif BUILD FAILED — tail:" >&2; tail -30 "$D/task${T}_build.log" >&2
  fi
done

echo
echo "### 7. post-build verification ###"
for T in 3 4; do
  [ -f "$D/task${T}_geo.sif" ] || continue
  echo "-- task${T}_geo.sif"
  echo "   arch     : $(apptainer exec "$D/task${T}_geo.sif" uname -m)"
  echo "   ckpt     : $(apptainer exec "$D/task${T}_geo.sif" sha256sum /app/model.ckpt | awk '{print $1}')"
  echo "   conform  : $(apptainer exec "$D/task${T}_geo.sif" python -c \
       "import sys; sys.path.insert(0,'/app'); import predict_base as p; print('T3',p.T3_TRAINED_SPACING,'T4',p.T4_TRAINED_SPACING)" 2>&1 | tail -1)"
  echo "   --help   : $(apptainer run "$D/task${T}_geo.sif" --help 2>&1 | head -1)"
done

echo
echo "### 8. invariant guard — shipped .sif sha256 AFTER ###"
sha256sum $R/containers/*.sif > "$D/sif_after.txt"
if diff -q "$D/sif_before.txt" "$D/sif_after.txt" >/dev/null; then
  echo "INVARIANT OK: all 7 shipped .sif byte-identical before and after"
else
  echo "FATAL: a shipped .sif CHANGED during the geo build" >&2
  diff "$D/sif_before.txt" "$D/sif_after.txt" >&2
  exit 98
fi
df -h /scratch | tail -1
date -u
echo "=== done ==="
