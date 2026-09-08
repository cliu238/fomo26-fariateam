#!/usr/bin/env python3
"""
G1 — paired T4 NSD (and re-derived DSC) for the shipped vs geometry-fix containers.

WHY. `docs/final_plan_20260803.md` C4: **no T4 NSD has ever been measured.** Every NSD figure
quoted for a T4 candidate was an assumed DSC→NSD ratio. NSD is half the official T4 statistic
(the per-task rank is the mean of the DSC rank and the NSD rank), so half of a 25%-weight
valuation currently rests on an unsourced number.

WHAT. Re-scores the 200 + 200 prediction volumes ALREADY on disk from jobs 1985760 (shipped) and
1985948 (geofix) — 40 subjects × 5 spacing conditions × 2 arms. No rebuild, no new inference,
CPU only.

METHOD, and the three things it does differently from the earlier probe read-out:
  1. **NSD is computed, not assumed.** At SEVERAL tolerances, because the organizers' tolerance is
     unpublished (C4/G2). Reporting the tolerance sweep is the honest treatment: if the sign of the
     shipped-vs-geofix difference flips with tolerance, no single number should be quoted.
  2. **PAIRED per subject.** The earlier read-out compared condition means. A paired test is
     strictly more powerful and is what a 40-subject probe supports.
  3. **SPLIT by train/held-out membership.** C3 showed the headline +0.234 DSC was mostly
     training-set Dice: `split_80_10_10.json` fold 0 is train n=32 / val n=4, plus TEST n=4, and
     the probe scored all 40. Held-out n=8 is the only honest number.

Both-empty convention: the organizers' `fomo-metrics/segmentation.py` returns DSC 1.0 but NSD 0.0
for a both-empty case. That asymmetry is preserved here AND counted separately, because with a
~2-3 mm target a both-empty case is common and the convention materially moves the mean.
"""
import json
import os
import sys

import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt, binary_erosion, generate_binary_structure, zoom

R = "/scratch/<cluster-user>/cliu238/fomo26"
PROBE = f"{R}/t4probe"
GT_DIR = f"{R}/task_raw/Task_4/Task_4/labels"
SPLIT = f"{R}/processed_data/SEG010_FOMO26_TrigeminalNeuralgia"
OUT = f"{PROBE}/g1_nsd_paired.json"

CONDS = ["A_asis_0.5mm", "B_iso0.8mm", "C_iso1.0mm", "D_iso1.5mm", "E_aniso_0.5x0.5x3mm"]
CLASSES = {"1": "nerve", "2": "vessel"}
TOLS = [1.0, 2.0, 3.0]          # mm; the organizers' tolerance is UNPUBLISHED (G2)
ARMS = {"shipped": f"{PROBE}/preds", "geofix": f"{PROBE}/preds_geofix"}


def held_out_subjects():
    """Subjects NOT in fold-0 train. Returns (heldout:set, train:set) of subject ids."""
    def sids(paths):
        out = set()
        for p in paths:
            # .../Task_4/preprocessed/<sid>/ses-01/... or .../<sid>/ses-01/t2w
            parts = str(p).split("/preprocessed/")
            if len(parts) > 1:
                out.add(parts[-1].split("/")[0])
        return out
    tr = va = te = set()
    f = f"{SPLIT}/split_80_10_10.json"
    if os.path.isfile(f):
        d = json.load(open(f))
        tr, va = sids(d[0].get("train", [])), sids(d[0].get("val", []))
    f2 = f"{SPLIT}/TEST_80_10_10.json"
    if os.path.isfile(f2):
        te = sids(json.load(open(f2)))
    return (va | te), tr


def surface(mask):
    """Boundary voxels: foreground with at least one background 6-neighbour."""
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    st = generate_binary_structure(3, 1)          # 6-connectivity
    return mask & ~binary_erosion(mask, structure=st, border_value=0)


def nsd(pred, gt, spacing, tol):
    """Normalized Surface Dice at tolerance `tol` (mm).

    NSD = (|S_p within tol of S_g| + |S_g within tol of S_p|) / (|S_p| + |S_g|)
    Returns (value, both_empty_flag). Follows the organizers' convention of 0.0 when both are
    empty (unlike DSC, which they return as 1.0) — flagged so it can be excluded if needed.
    """
    sp, sg = surface(pred), surface(gt)
    np_, ng = int(sp.sum()), int(sg.sum())
    if np_ == 0 and ng == 0:
        return 0.0, True
    if np_ == 0 or ng == 0:
        return 0.0, False
    # distance to the OTHER surface: EDT of the complement of that surface
    d_to_g = distance_transform_edt(~sg, sampling=spacing)
    d_to_p = distance_transform_edt(~sp, sampling=spacing)
    hit = int((d_to_g[sp] <= tol).sum()) + int((d_to_p[sg] <= tol).sum())
    return hit / (np_ + ng), False


def dice(pred, gt):
    a, b = pred.astype(bool), gt.astype(bool)
    den = int(a.sum()) + int(b.sum())
    if den == 0:
        return 1.0, True            # organizers return DSC 1.0 for both-empty
    return 2.0 * int(np.logical_and(a, b).sum()) / den, False


def crop_box(masks, spacing, pad_mm):
    """Union bounding box of several masks, padded by pad_mm. Keeps EDT cheap: the nerve is
    ~2-3 mm, so the box is tiny relative to the 360x512x512 volume."""
    any_fg = np.zeros(masks[0].shape, dtype=bool)
    for m in masks:
        any_fg |= m.astype(bool)
    if not any_fg.any():
        return tuple(slice(0, 1) for _ in range(3))
    idx = np.array(np.nonzero(any_fg))
    sl = []
    for ax in range(3):
        pad = int(np.ceil(pad_mm / max(spacing[ax], 1e-6))) + 2
        lo = max(0, int(idx[ax].min()) - pad)
        hi = min(masks[0].shape[ax], int(idx[ax].max()) + 1 + pad)
        sl.append(slice(lo, hi))
    return tuple(sl)


def back_resample(pred, target_shape):
    """Nearest-neighbour back onto the GT grid — same convention as the original scorer, so these
    numbers stay comparable to the DSC already on record."""
    if pred.shape == target_shape:
        return pred
    factors = [t / p for t, p in zip(target_shape, pred.shape)]
    rt = zoom(pred, factors, order=0)
    out = np.zeros(target_shape, dtype=pred.dtype)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(target_shape, rt.shape))
    out[sl] = rt[sl]
    return out


def main():
    man = json.load(open(f"{PROBE}/manifest.json"))
    heldout, train = held_out_subjects()
    subs = sorted({m["sid"] for m in man})
    print(f"subjects={len(subs)}  train={len(train)}  held_out={len(heldout)}", flush=True)
    print(f"held-out ids: {sorted(heldout)}", flush=True)
    if not heldout:
        print("FATAL: could not resolve held-out membership", file=sys.stderr)
        return 2

    rows = []
    for n, sid in enumerate(subs, 1):
        gt_p = f"{GT_DIR}/{sid}/ses-01/seg.nii.gz"
        if not os.path.isfile(gt_p):
            print(f"  skip {sid}: no GT", flush=True)
            continue
        gt_im = nib.load(gt_p)
        gt = np.asarray(gt_im.dataobj).astype(np.uint8)
        spacing = tuple(float(z) for z in gt_im.header.get_zooms()[:3])
        for cond in CONDS:
            base = f"{sid}__{cond}.nii.gz"
            arm_masks = {}
            for arm, d in ARMS.items():
                p = f"{d}/{base}"
                if not os.path.isfile(p):
                    continue
                arm_masks[arm] = back_resample(
                    np.asarray(nib.load(p).dataobj).astype(np.uint8), gt.shape)
            if len(arm_masks) != 2:
                continue
            for cls, cname in CLASSES.items():
                c = int(cls)
                gtc = (gt == c)
                pcs = {a: (m == c) for a, m in arm_masks.items()}
                box = crop_box([gtc] + list(pcs.values()), spacing, max(TOLS))
                gtb = gtc[box]
                rec = {"sid": sid, "cond": cond, "cls": cls, "cname": cname,
                       "membership": "held_out" if sid in heldout else "train"}
                for arm in ARMS:
                    pb = pcs[arm][box]
                    d, d_empty = dice(pb, gtb)
                    rec[f"dsc_{arm}"] = d
                    rec[f"dsc_{arm}_bothempty"] = d_empty
                    for t in TOLS:
                        v, e = nsd(pb, gtb, spacing, t)
                        rec[f"nsd{t}_{arm}"] = v
                        rec[f"nsd{t}_{arm}_bothempty"] = e
                rows.append(rec)
        print(f"  [{n}/{len(subs)}] {sid} done", flush=True)

    json.dump(rows, open(OUT, "w"))
    print(f"\nwrote {OUT}  ({len(rows)} rows)\n", flush=True)
    report(rows)
    return 0


def mean(v):
    v = [x for x in v if x is not None and x == x]
    return sum(v) / len(v) if v else float("nan")


def paired_t(deltas):
    d = [x for x in deltas if x == x]
    n = len(d)
    if n < 2:
        return float("nan"), float("nan"), n
    m = sum(d) / n
    var = sum((x - m) ** 2 for x in d) / (n - 1)
    se = (var / n) ** 0.5
    return m, (m / se if se > 0 else float("inf")), n


def report(rows):
    print("=" * 108)
    print("G1 — PAIRED T4 NSD, geofix vs shipped. NSD tolerance is UNPUBLISHED, so a sweep is shown.")
    print("=" * 108)
    for memb in ("held_out", "train", "ALL"):
        sel0 = [r for r in rows if memb == "ALL" or r["membership"] == memb]
        if not sel0:
            continue
        nsub = len({r["sid"] for r in sel0})
        print(f"\n### membership = {memb}   (n={nsub} subjects)")
        hdr = f"{'condition':22s} {'cls':7s} {'DSC ship→geo':>22s}"
        for t in TOLS:
            hdr += f" {'NSD@'+str(t)+'mm ship→geo':>24s}"
        print(hdr)
        print("-" * len(hdr))
        for cond in CONDS:
            for cls, cname in CLASSES.items():
                sel = [r for r in sel0 if r["cond"] == cond and r["cls"] == cls]
                if not sel:
                    continue
                ds, dg = mean([r["dsc_shipped"] for r in sel]), mean([r["dsc_geofix"] for r in sel])
                line = f"{cond:22s} {cname:7s} {ds:7.3f}→{dg:7.3f} ({dg-ds:+.3f})"
                for t in TOLS:
                    a = mean([r[f"nsd{t}_shipped"] for r in sel])
                    b = mean([r[f"nsd{t}_geofix"] for r in sel])
                    line += f"  {a:7.3f}→{b:7.3f} ({b-a:+.3f})"
                print(line)

    print("\n" + "=" * 108)
    print("PAIRED TEST at the clinically realistic condition C_iso1.0mm — HELD-OUT ONLY (the honest n)")
    print("=" * 108)
    sel = [r for r in rows if r["cond"] == "C_iso1.0mm" and r["membership"] == "held_out"]
    for metric in ["dsc"] + [f"nsd{t}" for t in TOLS]:
        for cls, cname in CLASSES.items():
            s = [r for r in sel if r["cls"] == cls]
            m, t, n = paired_t([r[f"{metric}_geofix"] - r[f"{metric}_shipped"] for r in s])
            print(f"  {metric:8s} {cname:7s} mean Δ = {m:+.4f}  t = {t:+.2f}  n = {n}")
    print("\nmean-fg (nerve+vessel averaged per subject), held-out, C_iso1.0mm:")
    for metric in ["dsc"] + [f"nsd{t}" for t in TOLS]:
        per = {}
        for r in sel:
            per.setdefault(r["sid"], []).append(r[f"{metric}_geofix"] - r[f"{metric}_shipped"])
        m, t, n = paired_t([mean(v) for v in per.values()])
        print(f"  {metric:8s} mean Δ = {m:+.4f}  t = {t:+.2f}  n = {n} subjects")

    be = sum(1 for r in rows if r.get("dsc_shipped_bothempty") or r.get("dsc_geofix_bothempty"))
    print(f"\nboth-empty cells: {be} of {len(rows)} "
          f"(DSC scores those 1.0, NSD scores them 0.0 — organizers' own asymmetry)")


if __name__ == "__main__":
    sys.exit(main())
