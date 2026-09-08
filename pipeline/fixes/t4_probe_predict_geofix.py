"""T4 geometry-fix predictor — runs INSIDE task4_geo.sif.

Same contract as t4_probe_predict.py (loads the seg model once, writes one mask per
perturbed volume) but with the v3 spacing conform ENABLED, writing to /probe/preds_geofix/
so the shipped-container predictions in /probe/preds/ are preserved for a direct A/B.

⚠️ TIMING IS A FIRST-CLASS OUTPUT HERE, not a nicety. Conforming a coarse clinical volume
UP to the trained 0.5 mm multiplies the voxel count (8x from 1.0 mm) and the sliding window
cost scales with it. The submission budget is 120 s/case. Every case is timed and the worst
case is reported against that budget; a fix that wins on Dice but blows the cap is not
shippable.
"""
import json
import os
import sys
import time

import nibabel as nib
import numpy as np

sys.path.insert(0, "/app")
from predict_base import load_model, seg_predict_mask, SEG_PATCH, T4_TRAINED_SPACING, DEFAULT_CKPT

PROBE = "/probe"
PRED_DIR = os.path.join(PROBE, "preds_geofix")
os.makedirs(PRED_DIR, exist_ok=True)

man = json.load(open(os.path.join(PROBE, "manifest.json")))
model = load_model(DEFAULT_CKPT, model_type="seg", input_channels=1, output_channels=3)
print("model loaded; {} volumes; conform target = {}".format(len(man), T4_TRAINED_SPACING), flush=True)

BUDGET_S = 120.0
n_ok = n_err = 0
timings = {}

for i, m in enumerate(man):
    p_in = os.path.join(PROBE, "inputs", os.path.basename(m["path"]))
    p_out = os.path.join(PRED_DIR, os.path.basename(m["path"]))
    if os.path.isfile(p_out):
        n_ok += 1
        continue
    t0 = time.time()
    try:
        mask, ref = seg_predict_mask(
            model, [p_in], patch_size=SEG_PATCH, target_spacing=T4_TRAINED_SPACING
        )
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), ref.affine), p_out)
        dt = time.time() - t0
        timings.setdefault(m["cond"], []).append(dt)
        n_ok += 1
        if dt > BUDGET_S:
            print("  ⚠️ OVER BUDGET {:.1f}s  {} {}".format(dt, m["sid"], m["cond"]), flush=True)
    except Exception as exc:
        n_err += 1
        print("  ERR {} {}: {}".format(m["sid"], m["cond"], str(exc)[:110]), flush=True)
    if i % 10 == 0:
        print("  ...{}/{}  ok={} err={}".format(i, len(man), n_ok, n_err), flush=True)

print("\nDONE predicted ok={} err={} of {}".format(n_ok, n_err, len(man)), flush=True)

if timings:
    print("\n" + "=" * 78)
    print("PER-CASE WALL TIME WITH CONFORM ON  (budget {:.0f}s/case)".format(BUDGET_S))
    print("=" * 78)
    print("{:24s} {:>8s} {:>10s} {:>10s} {:>12s}".format("condition", "n", "mean s", "max s", "vs budget"))
    worst = 0.0
    for c in sorted(timings):
        v = timings[c]
        mx = max(v)
        worst = max(worst, mx)
        print("{:24s} {:>8d} {:>10.1f} {:>10.1f} {:>11.0f}%".format(
            c, len(v), sum(v) / len(v), mx, 100.0 * mx / BUDGET_S))
    print("-" * 78)
    print("WORST CASE {:.1f}s = {:.0f}% of the {:.0f}s budget -> {}".format(
        worst, 100.0 * worst / BUDGET_S, BUDGET_S,
        "PASS" if worst <= BUDGET_S else "*** FAIL: EXCEEDS THE SUBMISSION CAP ***"))
    json.dump({c: {"n": len(v), "mean_s": sum(v) / len(v), "max_s": max(v)}
               for c, v in timings.items()},
              open(os.path.join(PROBE, "t4_geofix_timing.json"), "w"), indent=2)
    print("wrote /probe/t4_geofix_timing.json")
