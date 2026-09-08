"""T3 geometry-fix A/B — runs INSIDE task3_geo.sif.

Loads the model ONCE and predicts every perturbed volume TWICE:
  OFF = clsreg_logits(..., target_spacing=None)               -> the shipped v2 behaviour
  ON  = clsreg_logits(..., target_spacing=T3_TRAINED_SPACING) -> the v3 geometry fix

Same model, same weights, same volumes, same process — the ONLY difference is the conform.
That makes this a controlled within-run A/B rather than a comparison across two containers,
so nothing else (build drift, package versions, GPU) can explain a difference.

Read-out: condition D (1x1x5mm thick-slice) collapsed to MAE 18.24 / CORR 0.507 in the
shipped container, and the offline condition F (D manually conformed back to 1mm) recovered
to 5.65 / 0.936. If the fix works, D-with-conform-ON must land near F.
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, "/app")
from predict_base import load_model, clsreg_logits, CLSREG_TARGET, T3_TRAINED_SPACING, DEFAULT_CKPT

man = json.load(open("/probe/manifest.json"))
model = load_model(DEFAULT_CKPT, model_type="cls_reg", input_channels=1, output_channels=1)
print("model loaded; {} volumes x 2 arms".format(len(man)), flush=True)

ARMS = [("OFF", None), ("ON", T3_TRAINED_SPACING)]
res = {"OFF": {}, "ON": {}}
tim = {"OFF": {}, "ON": {}}

for i, m in enumerate(man):
    p_in = os.path.join("/probe", os.path.basename(m["path"]))
    for arm, spacing in ARMS:
        t0 = time.time()
        try:
            pred = float(clsreg_logits(
                model, [p_in], target_size=CLSREG_TARGET, target_spacing=spacing
            )[0, 0].item())
        except Exception as exc:
            pred = float("nan")
            print("  ERR {} {} {}: {}".format(arm, m["sid"], m["cond"], str(exc)[:90]), flush=True)
        dt = time.time() - t0
        res[arm].setdefault(m["cond"], []).append((m["age"], pred))
        tim[arm].setdefault(m["cond"], []).append(dt)
    if i % 25 == 0:
        print("  ...{}/{}".format(i, len(man)), flush=True)


def corr(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx > 0 and sy > 0 else float("nan")


def stats(pairs):
    pairs = [(a, p) for a, p in pairs if p == p]
    if not pairs:
        return None
    A = [a for a, _ in pairs]
    P = [p for _, p in pairs]
    mae = sum(abs(a - p) for a, p in pairs) / len(pairs)
    pm = sum(P) / len(P)
    sd = math.sqrt(sum((p - pm) ** 2 for p in P) / max(1, len(P) - 1))
    return {"n": len(pairs), "mae": mae, "corr": corr(A, P), "pred_sd": sd, "pred_mean": pm}


ORDER = ["A_asis_1mm", "B_iso0.7mm", "C_iso1.5mm", "D_aniso_1x1x5mm", "E_shift40vox", "F_D_then_conform1mm"]
DESC = {
    "A_asis_1mm":          "unchanged 1mm -- MUST be identical in both arms (conform is a no-op)",
    "B_iso0.7mm":          "0.7mm iso",
    "C_iso1.5mm":          "1.5mm iso",
    "D_aniso_1x1x5mm":     "*** THE LEADERBOARD FAILURE MODE: thick-slice 5mm ***",
    "E_shift40vox":        "1mm, brain shifted 40 vox off-centre (NOT a spacing defect)",
    "F_D_then_conform1mm": "D pre-conformed offline -- the target the fix should reach",
}

print("\n" + "=" * 112)
print("T3 GEOMETRY FIX — A/B WITHIN ONE MODEL LOAD   (MAE lower better, CORR higher better)")
print("=" * 112)
print("{:22s} {:>17s} {:>17s} {:>17s}  {}".format(
    "condition", "MAE  off -> on", "CORR off -> on", "pred_sd off->on", "what it is"))
print("-" * 112)

summary = {}
for c in ORDER:
    so, sn = stats(res["OFF"].get(c, [])), stats(res["ON"].get(c, []))
    if not so or not sn:
        continue
    summary[c] = {"off": so, "on": sn,
                  "sec_per_case_off": sum(tim["OFF"][c]) / len(tim["OFF"][c]),
                  "sec_per_case_on": sum(tim["ON"][c]) / len(tim["ON"][c])}
    print("{:22s} {:>7.2f} ->{:>7.2f} {:>7.3f} ->{:>7.3f} {:>7.2f} ->{:>7.2f}  {}".format(
        c, so["mae"], sn["mae"], so["corr"], sn["corr"], so["pred_sd"], sn["pred_sd"], DESC[c]))

print("=" * 112)
print("\nPER-CASE WALL TIME (the 120s/case budget — conform enlarges the volume):")
print("{:22s} {:>14s} {:>14s}".format("condition", "off (s)", "on (s)"))
for c in ORDER:
    if c in summary:
        print("{:22s} {:>14.2f} {:>14.2f}".format(
            c, summary[c]["sec_per_case_off"], summary[c]["sec_per_case_on"]))

print("\n" + "-" * 112)
print("GATES:")
a = summary.get("A_asis_1mm")
if a:
    same = abs(a["off"]["mae"] - a["on"]["mae"]) < 1e-6
    print("  [{}] IDEMPOTENCE: matched 1mm input unchanged by the conform  (off {:.4f} vs on {:.4f})".format(
        "PASS" if same else "FAIL", a["off"]["mae"], a["on"]["mae"]))
d, f = summary.get("D_aniso_1x1x5mm"), summary.get("F_D_then_conform1mm")
if d:
    improved = d["on"]["mae"] < d["off"]["mae"]
    print("  [{}] RECOVERY: thick-slice MAE {:.2f} -> {:.2f}   CORR {:.3f} -> {:.3f}".format(
        "PASS" if improved else "FAIL", d["off"]["mae"], d["on"]["mae"], d["off"]["corr"], d["on"]["corr"]))
    if f:
        gap = abs(d["on"]["mae"] - f["off"]["mae"])
        print("       reaches the offline-conform target? D_on {:.2f} vs F {:.2f}  (gap {:.2f})".format(
            d["on"]["mae"], f["off"]["mae"], gap))
    print("       degenerate-predictor check: pred_sd {:.2f} -> {:.2f}  (2.48 was the collapse signature)".format(
        d["off"]["pred_sd"], d["on"]["pred_sd"]))
print("-" * 112)
print("hidden-set attempt-1 result for reference: MAE 14.48, CORR 0.239 (rank 11/15)")

json.dump(summary, open("/probe/t3_geofix_summary.json", "w"), indent=2)
print("\nwrote /probe/t3_geofix_summary.json")
