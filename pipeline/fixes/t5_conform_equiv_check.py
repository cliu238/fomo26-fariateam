#!/usr/bin/env python3
"""
GATE-4 — is an OFFLINE conform behaviourally equivalent to the IN-CONTAINER v3 conform?

The T5 probe cannot rebuild a validated image, so its ON arm resamples the input to the target
spacing OUTSIDE the shipped container, writes a temp NIfTI, and feeds that to the unmodified
shipped `clsreg_logits`. That is only a valid stand-in for a real T5 rebuild if the two routes
are numerically the same. This script MEASURES that, on T3, where an in-container conform
actually exists and where the in-container numbers are already published.

Runs INSIDE `$R/geo_build/task3_geo.sif` (the validated T3 geometry-fix candidate — read-only,
never rebuilt, never submitted). For every probe volume:

  armA  IN-CONTAINER : clsreg_logits(model, [f], target_spacing=T3_TRAINED_SPACING)
  armB  OFFLINE      : resample f → 1.0 mm iso with the SAME `_resample_to_spacing`, write a
                       temp NIfTI with the same writer the probes use, then
                       clsreg_logits(model, [tmp], target_spacing=None)

armA is exactly what job 1985948 measured. Its published aggregates are the reference:

    A_asis_1mm        MAE 3.7667  CORR 0.9628   (conform is an exact no-op at 1.0 mm)
    C_iso1.5mm        MAE 3.7542  CORR 0.9668
    D_aniso_1x1x5mm   MAE 5.8667  CORR 0.9391   ← the leaderboard failure mode, recovered

If armB reproduces those, the offline route is validated and the T5 ON arm can be trusted.
"""
import hashlib
import inspect
import json
import math
import os
import sys
import time

sys.path.insert(0, "/app")
import numpy as np
import nibabel as nib
import torch

from predict_base import (load_model, clsreg_logits, CLSREG_TARGET, DEFAULT_CKPT,
                          T3_TRAINED_SPACING, _load_ras, _spacing_of, _resample_to_spacing)

R = "/scratch/<cluster-user>/cliu238/fomo26"
P = R + "/t3probe"
WORK = R + "/t5geo"
TMP = WORK + "/equivtmp"
OUT = WORK + "/t5_conform_equiv_check.json"

PUBLISHED = {                      # job 1985948, cluster/geofix/t3_geofix_summary.json, arm "on"
    "A_asis_1mm":      (3.7666666666666666, 0.9628069768747969),
    "C_iso1.5mm":      (3.754166666666667,  0.9668309990221013),
    "D_aniso_1x1x5mm": (5.866666666666666,  0.9390789628011044),
}
CONDS = list(PUBLISHED)


def save_vol(arr, zooms, path):
    """Identical writer to cluster/t3_geometry_probe.py:save() and t5_geometry_probe.py:save_vol()."""
    arr = np.asarray(arr, dtype=np.float32)
    aff = np.diag(list(zooms) + [1.0])
    aff[:3, 3] = -np.array(arr.shape[:3]) * np.array(zooms) / 2.0
    nib.save(nib.Nifti1Image(arr, aff), path)


def corr(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx > 0 and sy > 0 else float("nan")


def agg(pairs):
    pairs = [(a, p) for a, p in pairs if p == p]
    A = [a for a, _ in pairs]
    Pr = [p for _, p in pairs]
    return (sum(abs(a - p) for a, p in pairs) / len(pairs), corr(A, Pr), len(pairs))


def main():
    os.makedirs(TMP, exist_ok=True)
    src = inspect.getsource(_resample_to_spacing)
    print("in-container _resample_to_spacing sha256[:16] = %s"
          % hashlib.sha256(src.encode()).hexdigest()[:16])
    v3 = WORK + "/predict_base_v3.py"
    if os.path.isfile(v3):
        import importlib.util
        spec = importlib.util.spec_from_file_location("pb3", v3)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        s2 = inspect.getsource(m._resample_to_spacing)
        same = hashlib.sha256(s2.encode()).hexdigest()[:16]
        print("mounted repo v3 _resample_to_spacing sha256[:16] = %s   -> %s"
              % (same, "IDENTICAL to the container's" if s2 == src else "DIFFERENT (investigate)"))
    print("T3_TRAINED_SPACING = %s\n" % (T3_TRAINED_SPACING,), flush=True)

    man = [m for m in json.load(open(P + "/manifest.json")) if m["cond"] in CONDS]
    ncap = int(os.environ.get("T5EQ_NCAP", "0"))       # smoke-run cap, per condition
    if ncap:
        man = [m for m in man if [x["sid"] for x in man if x["cond"] == m["cond"]].index(m["sid"]) < ncap]
        print("SMOKE: capped to %d volumes per condition (published-aggregate check will NOT match)\n"
              % ncap)
    model = load_model(DEFAULT_CKPT, model_type="cls_reg", input_channels=1, output_channels=1)
    print("model loaded; %d volumes x 2 routes\n" % len(man), flush=True)

    rows = []
    for i, m in enumerate(man, 1):
        f = m["path"]
        if not os.path.isfile(f):
            continue
        # armA — the real in-container conform
        a = float(clsreg_logits(model, [f], target_size=CLSREG_TARGET,
                                target_spacing=T3_TRAINED_SPACING)[0, 0].item())
        # armB — offline conform, then the container with conform disabled
        d, ras, _ = _load_ras(f)
        t = torch.from_numpy(np.ascontiguousarray(d)).float()
        out = _resample_to_spacing(t, _spacing_of(ras), T3_TRAINED_SPACING, mode="trilinear")
        tmp = "%s/%s__%s.nii.gz" % (TMP, m["sid"], m["cond"])
        save_vol(out.numpy(), T3_TRAINED_SPACING, tmp)
        b = float(clsreg_logits(model, [tmp], target_size=CLSREG_TARGET,
                                target_spacing=None)[0, 0].item())
        os.remove(tmp)
        rows.append(dict(sid=m["sid"], cond=m["cond"], age=m["age"], inA=a, offB=b, d=abs(a - b)))
        if i % 20 == 0:
            print("  ...%d/%d" % (i, len(man)), flush=True)

    json.dump(rows, open(OUT, "w"), indent=1)
    print("\n" + "=" * 104)
    print("GATE-4 — OFFLINE conform vs IN-CONTAINER conform (T3, years)")
    print("=" * 104)
    print("%-18s %5s %26s %26s %18s" % ("condition", "n", "IN-CONTAINER  MAE/CORR",
                                        "OFFLINE       MAE/CORR", "max|dA-dB| per case"))
    print("-" * 104)
    worst = 0.0
    ok = True
    for c in CONDS:
        rs = [r for r in rows if r["cond"] == c]
        if not rs:
            continue
        ma, ca, n = agg([(r["age"], r["inA"]) for r in rs])
        mb, cb, _ = agg([(r["age"], r["offB"]) for r in rs])
        w = max(r["d"] for r in rs)
        worst = max(worst, w)
        print("%-18s %5d %13.4f / %.4f %13.4f / %.4f %18.6f" % (c, n, ma, ca, mb, cb, w))
        pm, pc = PUBLISHED[c]
        dpub = abs(ma - pm)
        tag = "PASS" if dpub < 0.01 else "FAIL"
        if tag == "FAIL":
            ok = False
        print("     [%s] reproduces the published in-container number MAE %.4f / CORR %.4f"
              "  (|dMAE| = %.4f)" % (tag, pm, pc, dpub))
        dab = abs(ma - mb)
        tag2 = "PASS" if dab < 0.05 else "FAIL"
        if tag2 == "FAIL":
            ok = False
        print("     [%s] offline route agrees with the in-container route: |dMAE| = %.4f years"
              " (threshold 0.05)" % (tag2, dab))
    print("-" * 104)
    print("worst single-case disagreement across all conditions: %.6f years" % worst)
    print("GATE-4 %s — the offline-conform stand-in used by the T5 probe is %s"
          % ("PASS" if ok and worst < 0.25 else "FAIL",
             "VALID" if ok and worst < 0.25 else "NOT validated; treat the T5 ON arm with caution"))
    print("wrote %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
