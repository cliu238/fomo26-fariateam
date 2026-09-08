"""PROBE 2 of 3 — shipped-container OFF reference. Runs INSIDE containers/task3.sif.

The band A/B (t3_probe_score_band.py) is a within-container contrast inside task3_geo.sif:
its OFF arm is the geo build running with target_spacing=None. That is the right controlled
design, but it assumes the geo build's OFF path is behaviourally the same as the artefact we
actually shipped. The geo build carries a second-tier package pin (commit df85f10) that the
June shipped build does not, so that assumption deserves a measurement rather than a claim.

This script loads the SHIPPED task3.sif once and predicts every volume with its own v2 code
path (which has no target_spacing argument at all -- it cannot conform, by construction).
The result is the true shipped-container baseline. cluster/t3_band_verdict.py compares it
against the geo container's OFF arm as pre-registered validity gate V3.

It writes /probe/t3_band_shipped_off.json. It changes nothing and reads only /probe.
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, "/app")
import predict_base
from predict_base import load_model, clsreg_logits, DEFAULT_CKPT

CLSREG_TARGET = getattr(predict_base, "CLSREG_TARGET", (128, 128, 128))
HAS_SPACING_ARG = "target_spacing" in getattr(clsreg_logits, "__code__").co_varnames
print("shipped container: CLSREG_TARGET={} clsreg_logits has target_spacing arg: {}".format(
    CLSREG_TARGET, HAS_SPACING_ARG), flush=True)
if HAS_SPACING_ARG:
    # Not fatal -- we simply never pass it -- but it means this .sif is not the pre-fix v2
    # build we think it is, which is worth shouting about.
    print("  WARNING: the SHIPPED task3.sif exposes target_spacing; expected the v2 build "
          "without it. Continuing with the default (no conform).", flush=True)

man = json.load(open("/probe/manifest_band.json"))
model = load_model(DEFAULT_CKPT, model_type="cls_reg", input_channels=1, output_channels=1)
print("model loaded; {} volumes, single OFF arm".format(len(man)), flush=True)

res = {}
tim = {}
t_start = time.time()
for i, m in enumerate(man):
    p_in = os.path.join("/probe", os.path.basename(m["path"]))
    t0 = time.time()
    try:
        pred = float(clsreg_logits(model, [p_in], target_size=CLSREG_TARGET)[0, 0].item())
    except Exception as exc:
        pred = float("nan")
        print("  ERR {} {}: {}".format(m["sid"], m["cond"], str(exc)[:90]), flush=True)
    res.setdefault(m["cond"], []).append((m["sid"], m["age"], pred))
    tim.setdefault(m["cond"], []).append(time.time() - t0)
    if i % 30 == 0:
        print("  ...{}/{}  ({:.0f}s elapsed)".format(i, len(man), time.time() - t_start), flush=True)


def corr(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx > 0 and sy > 0 else float("nan")


summary = {}
print("\n" + "=" * 96)
print("SHIPPED task3.sif — OFF ONLY (this is the artefact currently on the leaderboard)")
print("=" * 96)
print("{:20s} {:>8s} {:>8s} {:>10s} {:>10s} {:>10s}".format(
    "condition", "MAE", "CORR", "pred_sd", "pred_mean", "sec/case"))
for c in sorted(res):
    triples = [(s, a, p) for s, a, p in res[c] if p == p]
    if not triples:
        print("{:20s}  ALL FAILED".format(c))
        continue
    A = [a for _, a, _ in triples]
    P = [p for _, _, p in triples]
    mae = sum(abs(a - p) for a, p in zip(A, P)) / len(A)
    pm = sum(P) / len(P)
    sd = math.sqrt(sum((p - pm) ** 2 for p in P) / max(1, len(P) - 1))
    summary[c] = {"n": len(A), "mae": mae, "corr": corr(A, P), "pred_sd": sd, "pred_mean": pm,
                  "sec_per_case": sum(tim[c]) / len(tim[c])}
    print("{:20s} {:>8.2f} {:>8.3f} {:>10.2f} {:>10.2f} {:>10.2f}".format(
        c, mae, summary[c]["corr"], sd, pm, summary[c]["sec_per_case"]))
print("=" * 96)

json.dump({"conditions": summary,
           "per_case_predictions": {c: [[s, a, p] for s, a, p in v] for c, v in res.items()}},
          open("/probe/t3_band_shipped_off.json", "w"), indent=2)
print("\nwrote /probe/t3_band_shipped_off.json")
