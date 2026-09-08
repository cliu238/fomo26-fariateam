"""PROBE 2 of 3 — final verdict. Runs on the HOST venv after both containers have run.

Evaluates the last outstanding pre-registered validity gate (V3 OFF-PARITY: the geo
container's OFF arm vs the SHIPPED task3.sif), then re-applies the pre-registered decision
rule and prints the FINAL reading.

The thresholds are NOT re-hardcoded here: they are read back out of the
`preregistered_rule` block that t3_probe_score_band.py wrote, so the rule this script
applies is provably the same object that was fixed before the numbers existed.

Reads  $R/t3probe/t3_band_summary.json  and  $R/t3probe/t3_band_shipped_off.json
Writes $R/t3probe/t3_band_verdict.json
"""
import json
import os
import sys

R = os.environ.get("R", "/scratch/<cluster-user>/cliu238/fomo26")
P = f"{R}/t3probe"

# V3 tolerances -- also pre-registered in t3_probe_score_band.py's docstring.
V3_DMAE, V3_DCORR = 0.25, 0.01

band = json.load(open(f"{P}/t3_band_summary.json"))
rule = band["preregistered_rule"]
conds = band["conditions"]

shipped_path = f"{P}/t3_band_shipped_off.json"
if not os.path.isfile(shipped_path):
    print(f"FATAL: {shipped_path} missing -- the shipped-container arm did not run", file=sys.stderr)
    sys.exit(6)
shipped = json.load(open(shipped_path))["conditions"]

print("=" * 118)
print("V3 OFF-PARITY — geo-container OFF arm vs the SHIPPED task3.sif on identical volumes")
print("  (the geo build carries the df85f10 second-tier package pin the June build does not,")
print("   so a small numerical difference is expected; a large one voids the transfer)")
print("=" * 118)
print("{:20s} {:>12s} {:>12s} {:>9s} {:>12s} {:>12s} {:>9s}".format(
    "condition", "MAE geoOFF", "MAE shipped", "dMAE", "CORR geoOFF", "CORR shipped", "dCORR"))
v3_fail = []
for c in sorted(conds):
    if c not in shipped:
        v3_fail.append((c, "missing from the shipped run"))
        continue
    g, s = conds[c]["off"], shipped[c]
    dm, dc = g["mae"] - s["mae"], g["corr"] - s["corr"]
    flag = ""
    if abs(dm) > V3_DMAE or abs(dc) > V3_DCORR:
        v3_fail.append((c, "dMAE {:+.3f} dCORR {:+.4f}".format(dm, dc)))
        flag = "  <-- OUT OF TOLERANCE"
    print("{:20s} {:>12.3f} {:>12.3f} {:>+9.3f} {:>12.4f} {:>12.4f} {:>+9.4f}{}".format(
        c, g["mae"], s["mae"], dm, g["corr"], s["corr"], dc, flag))
v3_pass = not v3_fail
print("-" * 118)
print("  [{}] V3 OFF-PARITY (tol |dMAE|<={} , |dCORR|<={}){}".format(
    "PASS" if v3_pass else "FAIL", V3_DMAE, V3_DCORR,
    "" if v3_pass else ": " + str(v3_fail)))

validity = dict(band.get("validity") or {})
validity["V3_off_parity"] = v3_pass
hard_fail = [k for k, v in validity.items() if v is False]

# ---- re-apply the pre-registered rule (thresholds read from the file, not retyped) ----
BAND = rule["band_conditions"]
nogo, equiv, missing = [], [], []
for c in BAND:
    s = conds.get(c)
    if not s:
        missing.append(c)
        continue
    if s["d_corr"] < rule["nogo_d_corr"] or s["d_mae"] > rule["nogo_d_mae"]:
        nogo.append((c, s["d_mae"], s["d_corr"]))
    elif s["d_corr"] < rule["neutral_d_corr"] or s["d_mae"] > rule["neutral_d_mae"]:
        equiv.append((c, s["d_mae"], s["d_corr"]))

if hard_fail or missing:
    verdict = "VOID"
    reason = "validity gates failed {} ; missing band conditions {}".format(hard_fail, missing)
elif nogo:
    verdict = "NO-GO"
    reason = "; ".join("{} dMAE {:+.2f} dCORR {:+.3f}".format(*t) for t in nogo)
elif equiv:
    verdict = "EQUIVOCAL"
    reason = "; ".join("{} dMAE {:+.2f} dCORR {:+.3f}".format(*t) for t in equiv)
else:
    verdict = "GO"
    reason = "conform neutral-or-better across [0.9,1.1]mm (worst dMAE {:+.3f}, worst dCORR {:+.4f})".format(
        max(conds[c]["d_mae"] for c in BAND), min(conds[c]["d_corr"] for c in BAND))

print("\n" + "=" * 118)
print("PRE-REGISTERED RULE, AS FIXED BEFORE THE DATA EXISTED:")
print("  NO-GO      if ANY condition in [0.9,1.1]mm has dCORR < {:+.3f} OR dMAE > {:+.2f}".format(
    rule["nogo_d_corr"], rule["nogo_d_mae"]))
print("  GO         if not NO-GO AND every band condition has dCORR >= {:+.3f} AND dMAE <= {:+.2f}".format(
    rule["neutral_d_corr"], rule["neutral_d_mae"]))
print("  EQUIVOCAL  otherwise -> {}".format(rule["equivocal_action"]))
print("-" * 118)
print("VALIDITY: " + "  ".join("{}={}".format(k, v) for k, v in sorted(validity.items())))
print("FINAL VERDICT: {}".format(verdict))
print("  reason: {}".format(reason))

# Context that a reader needs to avoid over-reading a GO.
print("-" * 118)
print("SCOPE — what this probe does and does not license:")
print("  * It is a within-condition OFF-vs-ON contrast on 30 released subjects with ages held")
print("    fixed and ONLY the geometry varied. n=30 -- treat differences under ~0.3 yr as noise.")
print("  * The band volumes are SYNTHETIC resamples of 1.0mm data, so the ON arm is interpolated")
print("    TWICE (offline to the band spacing, then in-container back to 1.0mm) where a real")
print("    native acquisition at that spacing would be interpolated ONCE. That biases the ON arm")
print("    DOWNWARD, so a GO here is conservative and a marginal NO-GO could be an artifact of")
print("    the double resample. L_interp_ctrl_1mm quantifies exactly that penalty in isolation.")
print("  * It says NOTHING about off-centre framing (E_shift40vox: 7.26 -> 7.26, unfixed) or")
print("    about whether the hidden T3 set is actually off 1.0mm at all.")
print("=" * 118)

json.dump({"verdict": verdict, "reason": reason, "validity": validity,
           "preregistered_rule": rule,
           "v3_detail": v3_fail,
           "band_deltas": {c: {"d_mae": conds[c]["d_mae"], "d_corr": conds[c]["d_corr"]}
                           for c in BAND if c in conds}},
          open(f"{P}/t3_band_verdict.json", "w"), indent=2)
print("wrote {}/t3_band_verdict.json".format(P))
