"""Runs INSIDE task3.sif: load the model once, predict every perturbed volume,
report per-condition MAE / CORR / prediction spread.

NOTE: the manifest stores HOST paths; inside the container the probe dir is bound at
/probe, so every path is remapped by basename. (Same host-vs-container path class of
bug as the validator bind issue — caught here before it cost anything.)
"""
import json
import math
import os
import sys

sys.path.insert(0, "/app")
from predict_base import load_model, clsreg_logits, CLSREG_TARGET, DEFAULT_CKPT

man = json.load(open("/probe/manifest.json"))
model = load_model(DEFAULT_CKPT, model_type="cls_reg", input_channels=1, output_channels=1)

res = {}
for i, m in enumerate(man):
    p_in = os.path.join("/probe", os.path.basename(m["path"]))
    try:
        pred = float(clsreg_logits(model, [p_in], target_size=CLSREG_TARGET)[0, 0].item())
    except Exception as exc:
        pred = float("nan")
        print("  ERR {} {}: {}".format(m["sid"], m["cond"], str(exc)[:90]), flush=True)
    res.setdefault(m["cond"], []).append((m["age"], pred))
    if i % 25 == 0:
        print("  ...{}/{}".format(i, len(man)), flush=True)


def corr(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx > 0 and sy > 0 else float("nan")


ORDER = ["A_asis_1mm", "B_iso0.7mm", "C_iso1.5mm", "D_aniso_1x1x5mm", "E_shift40vox", "F_D_then_conform1mm"]
DESC = {
    "A_asis_1mm":      "unchanged (reproduces the internal split)",
    "B_iso0.7mm":      "0.7mm iso  -> 128vox crop sees only 90mm of anatomy",
    "C_iso1.5mm":      "1.5mm iso  -> 128vox crop sees 192mm (mostly padding)",
    "D_aniso_1x1x5mm": "thick-slice 5mm, like the T1/T2/T4/T5 released data",
    "E_shift40vox":    "1mm but brain shifted 40 voxels off-centre",
    "F_D_then_conform1mm": "*** THE PROPOSED FIX: condition D, conformed back to 1mm iso ***",
}

print("\n" + "=" * 96)
print("{:18s} {:>7s} {:>7s} {:>8s} {:>9s}  {}".format("condition", "MAE", "CORR", "pred_sd", "pred_mean", "what changed"))
print("=" * 96)
allA = None
for c in ORDER:
    if c not in res:
        continue
    pairs = [(a, p) for a, p in res[c] if p == p]
    if not pairs:
        print("{:18s}  ALL FAILED".format(c))
        continue
    A = [a for a, _ in pairs]
    P = [p for _, p in pairs]
    allA = A
    mae = sum(abs(a - p) for a, p in pairs) / len(pairs)
    pm = sum(P) / len(P)
    sd = math.sqrt(sum((p - pm) ** 2 for p in P) / max(1, len(P) - 1))
    print("{:18s} {:7.2f} {:7.3f} {:8.2f} {:9.2f}  {}".format(c, mae, corr(A, P), sd, pm, DESC[c]))
print("=" * 96)
if allA:
    am = sum(allA) / len(allA)
    asd = math.sqrt(sum((a - am) ** 2 for a in allA) / max(1, len(allA) - 1))
    print("true ages in this subset: mean {:.1f}  sd {:.2f}  (chance MAE ~= {:.2f})".format(am, asd, 0.798 * asd))
print("hidden-set leaderboard result for comparison: MAE 14.48, CORR 0.239")
