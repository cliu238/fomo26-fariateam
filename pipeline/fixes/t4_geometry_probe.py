"""Controlled T4 geometry probe — stage 1 of 3 (HOST side, runs in fomo_env).

Same subjects, same UNMODIFIED ground truth, ONLY the input voxel geometry changes.

Tests whether task4.sif inherits the T3 defect: predict_base does NO resampling, so a
network finetuned on 40/40 subjects at a single 0.5mm spacing sees a different anatomical
scale the moment the input spacing changes. T4 is 25% of the unified rank and unscored.

Design note (the segmentation-specific trap this deliberately avoids):
    We do NOT resample the ground truth onto the coarse grid and score there — nearest-
    neighbour decimation of a ~2-3mm structure destroys the LABEL, and we would be measuring
    label damage rather than model failure. Instead the GT is held constant (exactly as the
    T3 probe held `age` constant): only the input is perturbed, and stage 3 resamples the
    PREDICTION back to the original grid before scoring.

This stage also precomputes the CEILING control for every condition: the GT round-tripped
through that condition's grid and back. That is the best Dice physically achievable at that
spacing from resampling alone, and without it a Dice drop cannot be attributed to the model.
"""
import json
import os

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

R = "/scratch/<cluster-user>/cliu238/fomo26"
SRC = f"{R}/task_raw/Task_4/Task_4"
OUT = f"{R}/t4probe"
IMG_DIR = f"{OUT}/inputs"
os.makedirs(IMG_DIR, exist_ok=True)

N = int(os.environ.get("NSUBJ", "40"))

# (name, target spacing or None for as-is)
CONDS = [
    ("A_asis_0.5mm", None),
    ("B_iso0.8mm", (0.8, 0.8, 0.8)),
    ("C_iso1.0mm", (1.0, 1.0, 1.0)),
    ("D_iso1.5mm", (1.5, 1.5, 1.5)),
    ("E_aniso_0.5x0.5x3mm", (0.5, 0.5, 3.0)),
]


def save(arr, zooms, path, order_dtype=np.float32):
    """Write with a synthetic centred diagonal affine (same convention as the T3 probe)."""
    aff = np.diag(list(zooms) + [1.0])
    aff[:3, 3] = -np.array(arr.shape[:3]) * np.array(zooms) / 2.0
    nib.save(nib.Nifti1Image(arr.astype(order_dtype), aff), path)


def resample_to_spacing(arr, src_zooms, dst_zooms, order):
    factors = [s / d for s, d in zip(src_zooms, dst_zooms)]
    return zoom(arr, factors, order=order)


def dice(a, b, cls):
    a_c = a == cls
    b_c = b == cls
    denom = a_c.sum() + b_c.sum()
    if denom == 0:
        return float("nan")
    return float(2.0 * np.logical_and(a_c, b_c).sum() / denom)


subs = sorted(
    d for d in os.listdir(f"{SRC}/preprocessed")
    if os.path.isfile(f"{SRC}/preprocessed/{d}/ses-01/t2w.nii.gz")
    and os.path.isfile(f"{SRC}/labels/{d}/ses-01/seg.nii.gz")
)[:N]
print(f"subjects with image+label: {len(subs)}", flush=True)

manifest = []
ceiling = {}

for si, sid in enumerate(subs):
    im = nib.load(f"{SRC}/preprocessed/{sid}/ses-01/t2w.nii.gz")
    gt = np.asarray(nib.load(f"{SRC}/labels/{sid}/ses-01/seg.nii.gz").dataobj).astype(np.uint8)
    a = np.asarray(im.dataobj, dtype=np.float32)
    z = [float(x) for x in im.header.get_zooms()[:3]]

    for cname, dst in CONDS:
        f = f"{IMG_DIR}/{sid}__{cname}.nii.gz"
        if dst is None:
            if not os.path.isfile(f):
                save(a, z, f)
            ceil_d = {"1": 1.0, "2": 1.0}
        else:
            if not os.path.isfile(f):
                save(resample_to_spacing(a, z, dst, order=1), dst, f)
            # CEILING: GT -> this grid -> back, nearest neighbour both ways.
            gt_down = resample_to_spacing(gt, z, dst, order=0)
            back = [d / s for d, s in zip(gt_down.shape, gt.shape)]
            gt_rt = zoom(gt_down, [1.0 / b for b in back], order=0)
            # zoom can be off by a voxel; pad/crop to the original shape.
            fix = np.zeros_like(gt)
            sl = tuple(slice(0, min(x, y)) for x, y in zip(gt.shape, gt_rt.shape))
            fix[sl] = gt_rt[sl]
            ceil_d = {"1": dice(fix, gt, 1), "2": dice(fix, gt, 2)}

        ceiling.setdefault(cname, []).append(ceil_d)
        manifest.append({
            "sid": sid,
            "cond": cname,
            "path": f,
            "orig_shape": [int(v) for v in gt.shape],
            "orig_zooms": z,
        })
    if si % 10 == 0:
        print(f"  ...{si}/{len(subs)} subjects staged", flush=True)

json.dump(manifest, open(f"{OUT}/manifest.json", "w"))
json.dump(ceiling, open(f"{OUT}/ceiling.json", "w"))
print(f"generated {len(manifest)} volumes across {len(CONDS)} conditions", flush=True)
print("ceiling (resampling-only Dice, mean over subjects):", flush=True)
for cname, _ in CONDS:
    rows = ceiling[cname]
    for cls in ("1", "2"):
        vals = [r[cls] for r in rows if r[cls] == r[cls]]
        m = sum(vals) / len(vals) if vals else float("nan")
        print(f"  {cname:22s} class {cls}: {m:.4f}", flush=True)
