"""PROBE 2 of 3 — near-1 mm band A/B. Runs INSIDE geo_build/task3_geo.sif.

Loads the model ONCE and predicts every volume TWICE:
  OFF = clsreg_logits(..., target_spacing=None)               -> shipped v2 behaviour
  ON  = clsreg_logits(..., target_spacing=T3_TRAINED_SPACING) -> the v3 geometry fix
Same weights, same volumes, same process, same GPU: the ONLY difference is the conform.

Covers the 6 original conditions (A-F, re-scored as a regression check) plus the 6 new
near-1 mm conditions (G/H/I/J/K band + L interpolation-only control).

=======================================================================================
PRE-REGISTERED DECISION RULE  — written into this file BEFORE any number was observed.
The file is rsynced and sha256-recorded before dispatch and echoed in the job log header,
so the timestamps prove the rule preceded the data. DO NOT EDIT AFTER THE JOB RUNS.
=======================================================================================
Band under test = every condition whose nominal spacing lies in [0.9, 1.1] mm:
    A_asis_1mm (1.000), G (0.9375), H (0.94), I (0.98), J (1.02), K (1.06),
    L_interp_ctrl_1mm (1.000).
Deltas are ON minus OFF:  d_corr = corr_on - corr_off ;  d_mae = mae_on - mae_off.

 NO-GO      if ANY band condition has d_corr < -0.010  OR  d_mae > +0.50
 GO         if NO-GO does not trigger AND EVERY band condition is neutral-or-better at the
            tight neutrality tolerance:  d_corr >= -0.002  AND  d_mae <= +0.10
 EQUIVOCAL  otherwise, i.e. no NO-GO trigger but at least one band condition shows a real
            but sub-threshold cost (d_corr in [-0.010, -0.002) or d_mae in (+0.10, +0.50]).

WHAT WE DO WITH AN EQUIVOCAL READING — pre-committed now, so it cannot be rationalised
after the fact: EQUIVOCAL means the conform is NOT free in the most likely spacing regime.
In that case we DO NOT spend attempt 2 on the strength of this probe. The decision then
requires (a) probe 3 and (b) the T4/T5 hidden scores, and we ship the conform only if the
prior-weighted expected MAE change over the plausible hidden-set spacing mixture is at
least -1.0 yr (i.e. a full year of expected improvement) once the measured band cost is
charged against the large mismatch-regime gain (D: 18.24 -> 5.87). If no defensible
spacing prior can be stated, the default is DO NOT RESUBMIT T3: 14.48 is already banked
and an attempt is irreversible.

VALIDITY GATES (independent of GO/NO-GO). If any fails, the probe is VOID and no
GO/NO-GO reading may be taken from it:
 V1 IDEMPOTENCE   A_asis_1mm and L_interp_ctrl_1mm must be EXACTLY equal OFF vs ON
                  (both are at 1.000 mm, where the conform must return the input object).
                  This one is exact: same process, same GPU, same weights, same file.
 V2 REGRESSION    the re-scored A-F rows must reproduce cluster/geofix/t3_geofix_summary.json
                  to |dMAE| <= 0.02 and |dCORR| <= 0.002. Same container, same volumes.
                  NOT bit-exact on purpose: the 8/02 run landed on an L40S and this job may
                  land on an A100 or an H100/NVL, and bf16 autocast is not bit-identical
                  across GPU architectures. 0.02 yr on a 30-subject mean is far tighter than
                  any effect we care about while being immune to that. The exact max
                  deviation and the GPU name are printed so a bit-exact match is visible
                  when it does happen.
 V3 OFF-PARITY    the OFF arm here must agree with the SHIPPED task3.sif run of the same
                  volumes (t3_band_shipped_off.json, produced by the companion script) to
                  |dMAE| <= 0.25 and |dCORR| <= 0.01 on every condition. The geo build
                  carries a second-tier package pin the June shipped build does not, so a
                  small numerical difference is expected; a large one would mean the two
                  containers do not share a common OFF baseline and this within-container
                  A/B would not transfer to the shipped artefact. V3 is evaluated by
                  cluster/t3_band_verdict.py after both containers have run.
=======================================================================================
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, "/app")
from predict_base import load_model, clsreg_logits, CLSREG_TARGET, T3_TRAINED_SPACING, DEFAULT_CKPT

# ---- pre-registered constants (see docstring) ----
BAND_CONDS = ["A_asis_1mm", "G_iso0.9375mm", "H_iso0.94mm", "I_iso0.98mm",
              "J_iso1.02mm", "K_iso1.06mm", "L_interp_ctrl_1mm"]
NOGO_DCORR, NOGO_DMAE = -0.010, 0.50
NEUTRAL_DCORR, NEUTRAL_DMAE = -0.002, 0.10
IDEMPOTENT_CONDS = ["A_asis_1mm", "L_interp_ctrl_1mm"]
V2_DMAE, V2_DCORR = 0.02, 0.002   # cross-GPU-architecture tolerance, see docstring

try:
    import torch
    GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
except Exception:
    GPU = "unknown"
print("device: {}".format(GPU), flush=True)

man = json.load(open("/probe/manifest_band.json"))
model = load_model(DEFAULT_CKPT, model_type="cls_reg", input_channels=1, output_channels=1)
print("model loaded; {} volumes x 2 arms".format(len(man)), flush=True)

ARMS = [("OFF", None), ("ON", T3_TRAINED_SPACING)]
res = {"OFF": {}, "ON": {}}
tim = {"OFF": {}, "ON": {}}

t_start = time.time()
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
        res[arm].setdefault(m["cond"], []).append((m["sid"], m["age"], pred))
        tim[arm].setdefault(m["cond"], []).append(dt)
    if i % 30 == 0:
        print("  ...{}/{}  ({:.0f}s elapsed)".format(i, len(man), time.time() - t_start), flush=True)


def corr(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx > 0 and sy > 0 else float("nan")


def stats(triples):
    triples = [(s, a, p) for s, a, p in triples if p == p]
    if not triples:
        return None
    A = [a for _, a, _ in triples]
    P = [p for _, _, p in triples]
    mae = sum(abs(a - p) for a, p in zip(A, P)) / len(A)
    pm = sum(P) / len(P)
    sd = math.sqrt(sum((p - pm) ** 2 for p in P) / max(1, len(P) - 1))
    return {"n": len(A), "mae": mae, "corr": corr(A, P), "pred_sd": sd, "pred_mean": pm}


ORDER = ["A_asis_1mm", "B_iso0.7mm", "C_iso1.5mm", "D_aniso_1x1x5mm", "E_shift40vox",
         "F_D_then_conform1mm",
         "G_iso0.9375mm", "H_iso0.94mm", "I_iso0.98mm", "J_iso1.02mm", "K_iso1.06mm",
         "L_interp_ctrl_1mm"]
DESC = {
    "A_asis_1mm":          "1.000mm -- EXACT no-op by construction",
    "B_iso0.7mm":          "0.7mm iso (previously measured)",
    "C_iso1.5mm":          "1.5mm iso (previously measured)",
    "D_aniso_1x1x5mm":     "thick-slice 5mm -- the leaderboard failure mode",
    "E_shift40vox":        "framing, not spacing -- conform does NOT fix it",
    "F_D_then_conform1mm": "offline positive control for D",
    "G_iso0.9375mm":       "*** 240mm FOV on 256 matrix -- MOST LIKELY real spacing ***",
    "H_iso0.94mm":         "band: conform acts, FOV error only ~6%",
    "I_iso0.98mm":         "band: conform acts, FOV error only ~2%",
    "J_iso1.02mm":         "band: conform acts, FOV error only ~2%",
    "K_iso1.06mm":         "band: conform acts, FOV error only ~6%",
    "L_interp_ctrl_1mm":   "1->0.9375->1 offline round trip: PURE interpolation cost",
}

summary = {}
for c in ORDER:
    so, sn = stats(res["OFF"].get(c, [])), stats(res["ON"].get(c, []))
    if not so or not sn:
        continue
    summary[c] = {
        "off": so, "on": sn,
        "d_mae": sn["mae"] - so["mae"],
        "d_corr": sn["corr"] - so["corr"],
        "sec_per_case_off": sum(tim["OFF"][c]) / len(tim["OFF"][c]),
        "sec_per_case_on": sum(tim["ON"][c]) / len(tim["ON"][c]),
        "in_band": c in BAND_CONDS,
    }

print("\n" + "=" * 126)
print("T3 NEAR-1mm BAND — A/B WITHIN ONE MODEL LOAD   (MAE lower better, CORR higher better; d = ON - OFF)")
print("=" * 126)
print("{:20s} {:>16s} {:>8s} {:>16s} {:>8s}  {}".format(
    "condition", "MAE  off -> on", "dMAE", "CORR off -> on", "dCORR", "what it is"))
print("-" * 126)
for c in ORDER:
    if c not in summary:
        continue
    s = summary[c]
    mark = " *" if s["in_band"] else "  "
    print("{:20s} {:>6.2f} ->{:>6.2f} {:>+8.2f} {:>7.3f} ->{:>6.3f} {:>+8.3f}{} {}".format(
        c, s["off"]["mae"], s["on"]["mae"], s["d_mae"],
        s["off"]["corr"], s["on"]["corr"], s["d_corr"], mark, DESC[c]))
print("=" * 126)
print("  * = inside the pre-registered [0.9, 1.1] mm decision band")

print("\nPREDICTION SPREAD (a collapse to the cohort mean shows up here first):")
print("{:20s} {:>12s} {:>12s} {:>12s} {:>12s}".format(
    "condition", "sd off", "sd on", "mean off", "mean on"))
for c in ORDER:
    if c in summary:
        s = summary[c]
        print("{:20s} {:>12.2f} {:>12.2f} {:>12.2f} {:>12.2f}".format(
            c, s["off"]["pred_sd"], s["on"]["pred_sd"], s["off"]["pred_mean"], s["on"]["pred_mean"]))

print("\nPER-CASE WALL TIME vs the 120 s/case budget:")
print("{:20s} {:>12s} {:>12s}".format("condition", "off (s)", "on (s)"))
for c in ORDER:
    if c in summary:
        print("{:20s} {:>12.2f} {:>12.2f}".format(
            c, summary[c]["sec_per_case_off"], summary[c]["sec_per_case_on"]))

# ================= VALIDITY GATES =================
print("\n" + "-" * 126)
print("VALIDITY GATES (a failure VOIDS the GO/NO-GO reading):")
validity = {}

v1_fail = []
for c in IDEMPOTENT_CONDS:
    s = summary.get(c)
    if not s:
        v1_fail.append((c, "missing"))
        continue
    if abs(s["d_mae"]) > 1e-9 or abs(s["d_corr"]) > 1e-9:
        v1_fail.append((c, "dMAE {:.3e} dCORR {:.3e}".format(s["d_mae"], s["d_corr"])))
validity["V1_idempotence"] = not v1_fail
print("  [{}] V1 IDEMPOTENCE at 1.000mm ({}): {}".format(
    "PASS" if not v1_fail else "FAIL", ", ".join(IDEMPOTENT_CONDS),
    "conform is an exact identity in both" if not v1_fail else v1_fail))

prev_path = "/probe/t3_geofix_summary_prev.json"
if os.path.isfile(prev_path):
    prev = json.load(open(prev_path))
    v2_fail, worst_dm, worst_dc = [], 0.0, 0.0
    for c, pv in prev.items():
        s = summary.get(c)
        if not s:
            v2_fail.append((c, "missing in rerun"))
            continue
        for arm in ("off", "on"):
            dm = abs(s[arm]["mae"] - pv[arm]["mae"])
            dc = abs(s[arm]["corr"] - pv[arm]["corr"])
            worst_dm, worst_dc = max(worst_dm, dm), max(worst_dc, dc)
            if dm > V2_DMAE or dc > V2_DCORR:
                v2_fail.append((c + "/" + arm, "dMAE {:.3e} dCORR {:.3e}".format(dm, dc)))
    validity["V2_regression"] = not v2_fail
    print("  [{}] V2 REGRESSION vs the 8/02 A-F run (tol {} / {}): max |dMAE| {:.3e}, "
          "max |dCORR| {:.3e} over {} prior rows on {}{}".format(
              "PASS" if not v2_fail else "FAIL", V2_DMAE, V2_DCORR,
              worst_dm, worst_dc, len(prev), GPU,
              "" if not v2_fail else "  -> " + str(v2_fail)))
    if not v2_fail and worst_dm == 0.0 and worst_dc == 0.0:
        print("        (bit-exact reproduction of the 8/02 run)")
else:
    validity["V2_regression"] = None
    print("  [SKIP] V2 REGRESSION: {} not present".format(prev_path))

print("  [ -- ] V3 OFF-PARITY vs the shipped task3.sif: evaluated by t3_band_verdict.py")

# ================= PRE-REGISTERED VERDICT =================
print("\n" + "=" * 126)
print("PRE-REGISTERED DECISION RULE (fixed before any number was seen):")
print("  NO-GO      if ANY condition in [0.9,1.1]mm has dCORR < {:+.3f} OR dMAE > {:+.2f}".format(
    NOGO_DCORR, NOGO_DMAE))
print("  GO         if not NO-GO AND every band condition has dCORR >= {:+.3f} AND dMAE <= {:+.2f}".format(
    NEUTRAL_DCORR, NEUTRAL_DMAE))
print("  EQUIVOCAL  otherwise -> pre-committed action: DO NOT spend attempt 2 on this probe alone.")
print("=" * 126)

nogo, equiv, missing = [], [], []
for c in BAND_CONDS:
    s = summary.get(c)
    if not s:
        missing.append(c)
        continue
    if s["d_corr"] < NOGO_DCORR or s["d_mae"] > NOGO_DMAE:
        nogo.append((c, s["d_mae"], s["d_corr"]))
    elif s["d_corr"] < NEUTRAL_DCORR or s["d_mae"] > NEUTRAL_DMAE:
        equiv.append((c, s["d_mae"], s["d_corr"]))

if missing:
    verdict = "VOID"
    reason = "band conditions missing from the results: {}".format(missing)
elif nogo:
    verdict = "NO-GO"
    reason = "; ".join("{} dMAE {:+.2f} dCORR {:+.3f}".format(*t) for t in nogo)
elif equiv:
    verdict = "EQUIVOCAL"
    reason = "; ".join("{} dMAE {:+.2f} dCORR {:+.3f}".format(*t) for t in equiv)
else:
    verdict = "GO"
    worst_mae = max(summary[c]["d_mae"] for c in BAND_CONDS)
    worst_corr = min(summary[c]["d_corr"] for c in BAND_CONDS)
    reason = "conform neutral-or-better across the whole band (worst dMAE {:+.3f}, worst dCORR {:+.4f})".format(
        worst_mae, worst_corr)

if validity["V1_idempotence"] is False or validity.get("V2_regression") is False:
    print("VERDICT: VOID -- a validity gate failed; the band reading cannot be trusted.")
    verdict, reason = "VOID", "validity gate failure: " + json.dumps(validity)
else:
    print("VERDICT: {}".format(verdict))
print("  reason: {}".format(reason))
print("  NOTE: V3 OFF-PARITY is still outstanding at this point; the final verdict is the")
print("        one printed by t3_band_verdict.py after the shipped-container run.")
print("=" * 126)

out = {
    "preregistered_rule": {
        "band_conditions": BAND_CONDS,
        "nogo_d_corr": NOGO_DCORR, "nogo_d_mae": NOGO_DMAE,
        "neutral_d_corr": NEUTRAL_DCORR, "neutral_d_mae": NEUTRAL_DMAE,
        "equivocal_action": ("do not spend attempt 2 on this probe alone; require probe 3 + "
                             "T4/T5 hidden scores and a prior-weighted expected MAE gain of "
                             "at least -1.0 yr; default is do not resubmit"),
    },
    "gpu": GPU,
    "validity": validity,
    "verdict_before_off_parity": verdict,
    "verdict_reason": reason,
    "conditions": summary,
    "per_case_predictions": {
        arm: {c: [[s, a, p] for s, a, p in v] for c, v in res[arm].items()} for arm in ("OFF", "ON")
    },
}
json.dump(out, open("/probe/t3_band_summary.json", "w"), indent=2)
print("\nwrote /probe/t3_band_summary.json")
print("hidden-set attempt-1 reference: MAE 14.48, CORR 0.239 (rank 11/15)")
