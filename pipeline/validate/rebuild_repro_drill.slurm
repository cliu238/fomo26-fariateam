#!/bin/bash
#SBATCH --job-name=rebuild-repro-drill
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/rebuild-drill-%j.out
# =============================================================================
# Rebuild reproducibility drill — CAN we still rebuild the containers?
#
# containers/Apptainer.def pins the base by a FLOATING TAG and carries 5 floating pip
# lower bounds, so a rebuild is not guaranteed to reproduce the 2026-06-16 build. Every
# candidate fix (T3 conform / T4 resample) must pass through a rebuild. Finding out it
# drifted with 2 days left would be fatal; finding out now costs one CPU job.
#
# EVAL-ONLY: builds to a NEW filename under $R/repro_drill/. Never writes containers/*.sif.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
D=$R/repro_drill
mkdir -p "$D"
hostname; date -u
module purge
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
cd $R

echo "### shipped .sif sha256 BEFORE (invariant guard) ###"
sha256sum $R/containers/*.sif | tee "$D/sif_before.txt"

echo
echo "### 1. what does the floating base tag resolve to TODAY? ###"
apptainer exec docker://pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime true 2>&1 | tail -5 || true
grep -rhoE 'sha256:[0-9a-f]{64}' "$APPTAINER_CACHEDIR" 2>/dev/null | sort -u | head -5 \
  | tee "$D/base_digest_candidates.txt" || true

echo
echo "### 2. pip freeze inside the SHIPPED task4.sif (= what June resolved to) ###"
apptainer exec $R/containers/task4.sif python -m pip freeze 2>/dev/null \
  | sort > "$D/pkgs_shipped.txt"
wc -l "$D/pkgs_shipped.txt"

echo
echo "### 3. build the repro probe image from the same base + same pip lines ###"
rm -f "$D/repro_probe.sif"
if apptainer build --fakeroot --arch amd64 "$D/repro_probe.sif" \
      $R/containers/Apptainer.repro_probe.def > "$D/build.log" 2>&1; then
  echo "BUILD OK"
else
  echo "BUILD FAILED — this is itself the answer. Tail of build.log:"
  tail -40 "$D/build.log"
  echo
  echo "VERDICT: REBUILD IS BROKEN TODAY. Any fix path is blocked until this is resolved."
  sha256sum $R/containers/*.sif > "$D/sif_after.txt"
  diff -q "$D/sif_before.txt" "$D/sif_after.txt" && echo "INVARIANT OK: shipped .sif untouched"
  exit 0
fi

echo
echo "### 4. pip freeze inside the REBUILT probe ###"
apptainer exec "$D/repro_probe.sif" python -m pip freeze 2>/dev/null \
  | sort > "$D/pkgs_repro.txt"
wc -l "$D/pkgs_repro.txt"

echo
echo "### 5. DRIFT REPORT — packages the drill can compare ###"
python3 - "$D/pkgs_shipped.txt" "$D/pkgs_repro.txt" <<'PYEOF'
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
ship, repro = load(sys.argv[1]), load(sys.argv[2])
# Only compare packages the probe actually installs; the shipped image also has asparagus'
# transitive closure, whose absence here is by design and is NOT drift.
common = sorted(set(ship) & set(repro))
drift = [(k, ship[k], repro[k]) for k in common if ship[k] != repro[k]]
WATCH = ["torch", "torchvision", "lightning", "monai", "nibabel", "numpy",
         "einops", "hydra-core", "omegaconf", "gardening-tools", "pytorch-lightning"]
print(f"comparable packages: {len(common)}   drifted: {len(drift)}")
print()
print(f"{'package':28s} {'shipped (Jun 16)':>22s} {'rebuilt today':>22s}")
print("-" * 76)
for k in WATCH:
    s, r = ship.get(k, "—"), repro.get(k, "—")
    flag = "  <-- DRIFT" if (s != "—" and r != "—" and s != r) else ""
    print(f"{k:28s} {s:>22s} {r:>22s}{flag}")
if drift:
    print()
    print("ALL drifted packages:")
    for k, s, r in drift:
        print(f"  {k:28s} {s} -> {r}")
print()
print("VERDICT:", "DRIFT DETECTED — pin before rebuilding" if drift
      else "NO DRIFT in the comparable closure — a rebuild reproduces the shipped deps")
PYEOF

echo
echo "### 6. recommended PINNED base line (adopt regardless of the verdict) ###"
echo "Replace containers/Apptainer.def:2 with a digest pin so future rebuilds are"
echo "reproducible. Digest candidates observed in the cache this run:"
cat "$D/base_digest_candidates.txt" 2>/dev/null || echo "  (none captured — resolve via a registry query)"

echo
echo "### shipped .sif sha256 AFTER (invariant guard) ###"
sha256sum $R/containers/*.sif > "$D/sif_after.txt"
if diff -q "$D/sif_before.txt" "$D/sif_after.txt" >/dev/null; then
  echo "INVARIANT OK: all 7 shipped .sif byte-identical before and after"
else
  echo "FATAL: a shipped .sif CHANGED during an eval-only drill" >&2
  diff "$D/sif_before.txt" "$D/sif_after.txt" >&2
  exit 98
fi
date -u
echo "=== done ==="
