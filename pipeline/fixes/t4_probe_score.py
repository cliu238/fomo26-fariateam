"""T4 geometry probe — stage 3 of 3 (HOST side, runs in fomo_env).

Resamples every predicted mask back to the ORIGINAL 0.5mm grid (nearest neighbour) and
scores Dice against the ORIGINAL, UNMODIFIED ground truth — so the label is identical in
every condition and the only thing that varies is the inference path.

Reports, per condition and per class: model Dice, the resampling CEILING, and the ratio.
The ceiling is what makes the read-out interpretable: a Dice drop that merely tracks the
ceiling is a resampling artifact, while a drop far BELOW the ceiling is the model failing.
Reporting the former as the latter is exactly the attribution error
 exists to prevent.
"""
import json
import math
import os

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

R = "/scratch/<cluster-user>/cliu238/fomo26"
SRC = f"{R}/task_raw/Task_4/Task_4"
OUT = f"{R}/t4probe"

# Which prediction set to score. Default = the shipped-container run (preds/); set
# T4_PREDS_DIR=<dir> to score the geometry-fix run (preds_geofix/) against the SAME
# untouched ground truth and the SAME ceilings, so the two are directly comparable.
PREDS = os.environ.get("T4_PREDS_DIR", f"{OUT}/preds")
TAG = os.environ.get("T4_TAG", os.path.basename(PREDS.rstrip("/")))

CONDS = ["A_asis_0.5mm", "B_iso0.8mm", "C_iso1.0mm", "D_iso1.5mm", "E_aniso_0.5x0.5x3mm"]
DESC = {
    "A_asis_0.5mm":        "unchanged  -> must reproduce the internal result",
    "B_iso0.8mm":          "0.8mm iso  -> mild coarsening",
    "C_iso1.0mm":          "1.0mm iso  -> *** the realistic clinical case ***",
    "D_iso1.5mm":          "1.5mm iso  -> coarse",
    "E_aniso_0.5x0.5x3mm": "thick-slice 3mm -> clinical T2 pattern",
}


def dice(a, b, cls):
    a_c = a == cls
    b_c = b == cls
    denom = a_c.sum() + b_c.sum()
    if denom == 0:
        return float("nan")
    return float(2.0 * np.logical_and(a_c, b_c).sum() / denom)


def mean(v):
    v = [x for x in v if x == x]
    return sum(v) / len(v) if v else float("nan")


def sd(v):
    v = [x for x in v if x == x]
    if len(v) < 2:
        return float("nan")
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


man = json.load(open(f"{OUT}/manifest.json"))
ceiling = json.load(open(f"{OUT}/ceiling.json"))

gt_cache = {}
res = {}
missing = 0

for m in man:
    sid, cond = m["sid"], m["cond"]
    p_pred = f"{PREDS}/{os.path.basename(m['path'])}"
    if not os.path.isfile(p_pred):
        missing += 1
        continue
    if sid not in gt_cache:
        gt_cache[sid] = np.asarray(
            nib.load(f"{SRC}/labels/{sid}/ses-01/seg.nii.gz").dataobj
        ).astype(np.uint8)
    gt = gt_cache[sid]
    pred = np.asarray(nib.load(p_pred).dataobj).astype(np.uint8)

    if pred.shape != gt.shape:
        # back-resample the PREDICTION onto the original grid; GT never moves.
        factors = [g / p for g, p in zip(gt.shape, pred.shape)]
        pred_rt = zoom(pred, factors, order=0)
        fixed = np.zeros_like(gt)
        sl = tuple(slice(0, min(x, y)) for x, y in zip(gt.shape, pred_rt.shape))
        fixed[sl] = pred_rt[sl]
        pred = fixed

    res.setdefault(cond, []).append({"1": dice(pred, gt, 1), "2": dice(pred, gt, 2)})

print("=" * 104)
print(f"T4 GEOMETRY PROBE [{TAG}] — Dice vs the ORIGINAL unmodified GT (prediction resampled back)")
if missing:
    print(f"⚠️  {missing} predictions MISSING — treat the affected rows as incomplete")
print("=" * 104)
print("{:22s} {:>16s} {:>16s} {:>10s}  {}".format(
    "condition", "nerve(1) D/ceil", "vessel(2) D/ceil", "mean fg", "what changed"))
print("-" * 104)

summary = {}
for c in CONDS:
    if c not in res:
        print(f"{c:22s}  NO RESULTS")
        continue
    rows = res[c]
    cells = []
    per_cls = {}
    for cls in ("1", "2"):
        d = mean([r[cls] for r in rows])
        ceil = mean([r[cls] for r in ceiling.get(c, [])])
        per_cls[cls] = {"dice": d, "ceiling": ceil,
                        "ratio": (d / ceil) if (ceil == ceil and ceil > 0) else float("nan"),
                        "sd": sd([r[cls] for r in rows])}
        cells.append(f"{d:.3f}/{ceil:.3f}")
    mfg = mean([per_cls["1"]["dice"], per_cls["2"]["dice"]])
    summary[c] = {"n": len(rows), "per_class": per_cls, "mean_fg": mfg}
    print("{:22s} {:>16s} {:>16s} {:>10.3f}  {}".format(c, cells[0], cells[1], mfg, DESC[c]))

print("=" * 104)
print("READ-OUT: Dice tracking its ceiling => geometry-ROBUST (prediction falsified).")
print("          Dice far BELOW ceiling at C_iso1.0mm => T4 carries the T3 defect.")
if "A_asis_0.5mm" in summary and "C_iso1.0mm" in summary:
    a = summary["A_asis_0.5mm"]["mean_fg"]
    c = summary["C_iso1.0mm"]["mean_fg"]
    ca = mean([mean([r[k] for r in ceiling.get("C_iso1.0mm", [])]) for k in ("1", "2")])
    print(f"\n  A (0.5mm, as trained) mean fg Dice : {a:.4f}")
    print(f"  C (1.0mm, clinical)   mean fg Dice : {c:.4f}   ceiling {ca:.4f}")
    if a == a and c == c:
        print(f"  retained fraction of A            : {c / a:.3f}" if a > 0 else "")
out_json = f"{OUT}/t4_probe_summary_{TAG}.json" if TAG != "preds" else f"{OUT}/t4_probe_summary.json"
json.dump(summary, open(out_json, "w"), indent=2)
print(f"\nwrote {out_json}")
