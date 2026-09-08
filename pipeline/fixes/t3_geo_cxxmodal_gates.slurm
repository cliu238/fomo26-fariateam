#!/bin/bash
#SBATCH --job-name=t3-geo-cxxmodal-gates
#SBATCH --partition=a100,l40s,nvl,h100
#SBATCH --account=<cluster-user>
#SBATCH --exclude=n06,n07,n08,n09,n13,n14,l06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t3-geo-cxxmodal-gates-%j.out
# =============================================================================
# t3_geo_cxxmodal_gates.slurm — ONE GPU job, three gates IN ORDER, stopping at the
# first failure. An earlier plan, Task 2.
#
#   1. G-equiv   the container's prediction vs an INDEPENDENT offline reference
#                that loads the SAME best.ckpt from its original run directory
#                (never /app/model.ckpt) through predict_base imported from
#                $R/containers (never /app), calling the API directly instead of
#                going through the argparse wrapper.
#   2. G-timing / contract  the REAL evaluator contract `apptainer run --t1 <file>
#                --output <file>`: rc 0, the output FILE exists, it parses as a
#                single finite scalar in a plausible age range, the five values are
#                not all identical (a collapsed/constant predictor and a silent
#                fallback look the same from one case), and worst wall < 120 s.
#   3. Official validator — ONLY if 1 and 2 both passed.
#
# WHY THE RUNTIME IS DELIBERATELY SHARED (the reference runs INSIDE the image).
#   The T3 head's forward runs under torch.autocast(bfloat16). bf16 carries ~3
#   decimal digits, so at an age near 40 one ULP is ~0.25 years. Running the
#   reference under a DIFFERENT torch build would inject exactly that magnitude of
#   difference from kernel selection alone and would make the gate report a wiring
#   failure that is not there — the documented "compare like software stacks"
#   lesson (a bf16 ULP gap faked three failures once already). What G-equiv must
#   isolate is the WIRING: that the container's argparse wrapper, its baked weights
#   and its conform reproduce a direct in-python call on the original weights. The
#   BYTES of /app/model.ckpt are already pinned by G-prov in the build job, which
#   is a strictly stronger check than any numeric comparison could be.
#
# HARNESS RULES THIS OBEYS (all three learned the hard way here)
#   * every rc captured DIRECTLY from $? on the line after the command. Never
#     through a pipe: a pipeline's status is the LAST command's, which silently
#     swallowed job 2011346's failure into an "ALL GATES PASSED".
#   * never `/usr/bin/time -v` — it does not exist on this cluster, and invoking it
#     means the container never runs while the log still looks green.
#   * the gate asserts the output FILE exists and parses; a rc of 0 is not evidence
#     that anything was produced.
#   * the result JSON is written by python from measured values, never scraped from
#     this log.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26

OUT_DIR="${OUT_DIR:-$R/t3geo_cxxmodal_build}"
SIF_NAME="${SIF_NAME:-task3_geo_cxxmodal.sif}"
SELECTION_JSON="${SELECTION_JSON:-$R/cluster/open_track/t3_head_selection_20260816.json}"
T3_RAW="${T3_RAW:-$R/task_raw/Task_3/Task_3/Task_3/preprocessed}"
EQUIV_TOL_YEARS="${EQUIV_TOL_YEARS:-0.05}"
BUDGET_SEC="${BUDGET_SEC:-120.0}"
N_CASES="${N_CASES:-5}"

D="$OUT_DIR"
SIF="$D/$SIF_NAME"
G="$D/gates"
rm -rf "$G"; mkdir -p "$G"
hostname; date -u

# Dead-GPU node check FIRST. A dead node crashes ~20 s in with no artifact while sacct still
# says COMPLETED — never trust sacct alone here.
if ! nvidia-smi -L 2>&1 | grep -q "^GPU 0:"; then echo "FATAL: dead GPU node" >&2; exit 99; fi
nvidia-smi -L

module purge
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

[ -f "$SIF" ] || { echo "FATAL: container not found: $SIF (run build_t3_geo_cxxmodal.slurm first)" >&2; exit 2; }
[ -f "$SELECTION_JSON" ] || { echo "FATAL: selection record not found: $SELECTION_JSON" >&2; exit 2; }
[ -d "$T3_RAW" ] || { echo "FATAL: released Task_3 tree not found: $T3_RAW" >&2; exit 2; }
echo "### artifact ###"; sha256sum "$SIF"

# ---- the selected head's ORIGINAL on-disk path (the reference's weight source) -------------
SEL_CKPT=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
assert d['mapping_verification'] == 'PASS', d['mapping_verification']
print(d['selected']['best_ckpt'])
" "$SELECTION_JSON")
RC=$?
[ "$RC" -eq 0 ] && [ -n "$SEL_CKPT" ] || { echo "FATAL: could not resolve selected.best_ckpt" >&2; exit 2; }
[ -f "$SEL_CKPT" ] || { echo "FATAL: selected best.ckpt not readable: $SEL_CKPT" >&2; exit 2; }
echo "reference weight source (OUTSIDE the image): $SEL_CKPT"

# ---- the independent reference: predict_base from $R/containers, NOT /app -------------------
cat > "$G/t3_ref_predict.py" <<'PYEOF'
#!/usr/bin/env python3
"""Independent T3 reference. Imports predict_base from /hostcode (the repo copy bind-mounted
in), NOT from /app, and loads the checkpoint from its ORIGINAL run directory, NOT from
/app/model.ckpt. Calls the clsreg API directly rather than going through the argparse wrapper,
so a wiring defect in the wrapper (wrong output_channels, a dropped conform, the wrong logit
index) shows up as a numeric divergence."""
import argparse
import sys

sys.path.insert(0, "/hostcode")
from predict_base import (  # noqa: E402
    load_model, clsreg_logits, CLSREG_TARGET, T3_TRAINED_SPACING,
)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--t1", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

assert tuple(float(x) for x in T3_TRAINED_SPACING) == (1.0, 1.0, 1.0), T3_TRAINED_SPACING
model = load_model(a.ckpt, model_type="cls_reg", input_channels=1, output_channels=1)
logits = clsreg_logits(model, [a.t1], target_size=CLSREG_TARGET,
                       target_spacing=T3_TRAINED_SPACING)
age = float(logits[0, 0].item())
with open(a.out, "w") as fh:
    fh.write(repr(age))
print("REF_AGE=%.10f" % age)
PYEOF

# ---- case selection: N-1 spread across the cohort + the LARGEST-VOLUME case -----------------
# Headers are read inside the container (it certainly has nibabel); no host venv dependency.
echo
echo "### case selection (includes the largest-volume released case) ###"
apptainer exec --bind "$R:$R" "$SIF" python -c "
import glob, os, sys
import nibabel as nib
root = sys.argv[1]
n = int(sys.argv[2])
paths = sorted(glob.glob(os.path.join(root, 'sub-*', 'ses-*', 't1w.nii.gz')))
if len(paths) < n:
    sys.stderr.write('only %d cases found\n' % len(paths)); sys.exit(1)
vox = []
for p in paths:
    sh = nib.load(p).shape[:3]
    vox.append((int(sh[0]) * int(sh[1]) * int(sh[2]), p, tuple(int(x) for x in sh)))
vox.sort()
biggest = vox[-1]
# n-1 evenly spaced by subject id, then the largest appended (deduped)
step = max(1, len(paths) // (n - 1))
chosen = [paths[i * step] for i in range(n - 1)]
if biggest[1] not in chosen:
    chosen.append(biggest[1])
else:
    chosen.append(vox[-2][1])
for p in chosen:
    print(p)
sys.stderr.write('largest: %s voxels=%d shape=%s\n' % (biggest[1], biggest[0], biggest[2]))
" "$T3_RAW" "$N_CASES" > "$G/cases.txt" 2> "$G/cases.err"
RC_CASES=$?
cat "$G/cases.err"
cat "$G/cases.txt"
[ "$RC_CASES" -eq 0 ] || { echo "FATAL: case selection failed (rc=$RC_CASES)" >&2; exit 2; }
NCASE=$(wc -l < "$G/cases.txt")
[ "$NCASE" -ge 5 ] || { echo "FATAL: only $NCASE cases selected, need >= 5" >&2; exit 2; }
BIGGEST=$(sed -n 's/^largest: \([^ ]*\) .*/\1/p' "$G/cases.err")
echo "n cases = $NCASE ; largest-volume case = $BIGGEST"

# ---- measurement loop ----------------------------------------------------------------------
# ONE container invocation per case serves BOTH gates: the `apptainer run` call IS the real
# evaluator contract path, so its rc / output file / wall time are the timing-gate evidence,
# and the same prediction is what G-equiv compares against the reference. Running the container
# twice per case would measure the same thing twice and double the GPU time; the two VERDICTS
# below are still computed and reported independently, and are evaluated in order.
echo
echo "################################################################################"
echo "# measurement loop — real contract path + independent reference, per case"
echo "################################################################################"
: > "$G/rows.tsv"
i=0
while IFS= read -r T1; do
    [ -n "$T1" ] || continue
    i=$((i + 1))
    SID=$(basename "$(dirname "$(dirname "$T1")")")
    CO="$G/case_${i}_${SID}"
    mkdir -p "$CO"
    echo
    echo "======== [$i/$NCASE] $SID ========"
    echo "  t1: $T1"

    # (a) REAL CONTRACT PATH — apptainer run, exactly as the evaluator invokes it.
    S=$(date +%s.%N)
    apptainer run --nv --bind "$R:$R" --bind "$CO:/output" "$SIF" \
        --t1 "$T1" --output /output/pred.txt > "$CO/container.log" 2>&1
    RC_C=$?
    E=$(python3 -c "import sys;print('%.3f' % (float(sys.argv[2]) - float(sys.argv[1])))" "$S" "$(date +%s.%N)")
    tail -3 "$CO/container.log"
    echo "  container rc=$RC_C  wall=${E}s  (budget ${BUDGET_SEC}s)"

    # (b) INDEPENDENT REFERENCE — original weights, repo predict_base, direct API call.
    apptainer exec --nv --bind "$R:$R" --bind "$R/containers:/hostcode:ro" "$SIF" \
        python "$G/t3_ref_predict.py" --ckpt "$SEL_CKPT" --t1 "$T1" --out "$CO/ref.txt" \
        > "$CO/ref.log" 2>&1
    RC_R=$?
    tail -3 "$CO/ref.log"
    echo "  reference rc=$RC_R"

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$SID" "$T1" "$RC_C" "$E" "$RC_R" "$CO/pred.txt" "$CO/ref.txt" >> "$G/rows.tsv"
done < "$G/cases.txt"

# ---- verdicts + result JSON (computed from measured values, never scraped from this log) ----
echo
echo "################################################################################"
echo "# verdicts"
echo "################################################################################"
python3 - "$G/rows.tsv" "$G/t3_gates_result.json" "$EQUIV_TOL_YEARS" "$BUDGET_SEC" "$SIF" "$SEL_CKPT" "$BIGGEST" "${SLURM_JOB_ID:-local}" <<'PYEOF'
import json
import math
import os
import sys

rows_tsv, out_json, tol_s, budget_s, sif, ckpt, biggest, jid = sys.argv[1:9]
tol = float(tol_s)
budget = float(budget_s)

AGE_LO, AGE_HI = 0.0, 120.0   # deliberately permissive: this catches nan/inf/garbage, not a
                              # merely surprising prediction.

rows = []
with open(rows_tsv) as fh:
    for line in fh:
        line = line.rstrip("\n")
        if not line:
            continue
        sid, t1, rc_c, wall, rc_r, predf, reff = line.split("\t")
        r = {
            "sid": sid, "t1": t1,
            "container_rc": int(rc_c), "wall_sec": float(wall),
            "reference_rc": int(rc_r),
            "is_largest_volume_case": (t1 == biggest),
            "container_age": None, "reference_age": None, "abs_delta_years": None,
            "problems": [],
        }
        if r["container_rc"] != 0:
            r["problems"].append("container rc %d" % r["container_rc"])
        if not os.path.isfile(predf):
            r["problems"].append("NO OUTPUT FILE at %s (rc 0 is not evidence of output)" % predf)
        else:
            raw = open(predf).read().strip()
            try:
                v = float(raw)
            except ValueError:
                r["problems"].append("output is not a single float: %r" % raw)
            else:
                r["container_age"] = v
                if not math.isfinite(v):
                    r["problems"].append("output not finite: %r" % v)
                elif not (AGE_LO <= v <= AGE_HI):
                    r["problems"].append("output %r outside the plausible age range [%s, %s]"
                                         % (v, AGE_LO, AGE_HI))
        if r["reference_rc"] != 0:
            r["problems"].append("reference rc %d" % r["reference_rc"])
        elif not os.path.isfile(reff):
            r["problems"].append("reference produced no file at %s" % reff)
        else:
            try:
                r["reference_age"] = float(open(reff).read().strip())
            except ValueError as exc:
                r["problems"].append("reference output unparseable: %s" % exc)
        if r["container_age"] is not None and r["reference_age"] is not None:
            r["abs_delta_years"] = abs(r["container_age"] - r["reference_age"])
        rows.append(r)

n = len(rows)

# ---- G-equiv -------------------------------------------------------------------------------
equiv_problems = []
deltas = [r["abs_delta_years"] for r in rows if r["abs_delta_years"] is not None]
if n == 0:
    equiv_problems.append("no cases measured")
if len(deltas) != n:
    equiv_problems.append("only %d of %d cases produced BOTH a container and a reference value"
                          % (len(deltas), n))
worst_delta = max(deltas) if deltas else None
if worst_delta is None or worst_delta > tol:
    equiv_problems.append("worst |container - reference| = %s years vs tolerance %s"
                          % (worst_delta, tol))
g_equiv_rc = 0 if not equiv_problems else 1

# ---- G-timing / contract -------------------------------------------------------------------
timing_problems = []
if n < 5:
    timing_problems.append("only %d cases exercised, need >= 5" % n)
if not any(r["is_largest_volume_case"] for r in rows):
    timing_problems.append("the largest-volume released case was not exercised")
for r in rows:
    for p in r["problems"]:
        if p.startswith("reference"):
            continue      # a reference failure is G-equiv's business, not the contract's
        timing_problems.append("%s: %s" % (r["sid"], p))
walls = [r["wall_sec"] for r in rows]
worst_wall = max(walls) if walls else None
if worst_wall is None or not (worst_wall < budget):
    timing_problems.append("worst wall %s s is not under the %s s/case budget"
                           % (worst_wall, budget))
# A constant predictor and a silent exception fallback are indistinguishable from one case.
# task3_predict.py has no try/except and therefore no sentinel value to reject -- a crash
# gives a non-zero rc and no output file, which is already caught above -- so the degeneracy
# check takes that role: five identical outputs would mean the head is not reading the input.
ages = [r["container_age"] for r in rows if r["container_age"] is not None]
distinct = len(set(ages))
if ages and distinct < 2:
    timing_problems.append("all %d container outputs are identical (%r) -- a collapsed or "
                           "constant predictor, or a silent fallback" % (len(ages), ages[0]))
g_timing_rc = 0 if not timing_problems else 1

verdict = {
    "schema": "t3_open_gates_result/1",
    "task": "t3",
    "arm": "cxxmodal",
    "sif": sif,
    "sif_sha256": None,             # filled by the shell below (hashing 4.5 GB in python is slower)
    "reference_ckpt": ckpt,
    "gates_job_id": jid,
    "n_cases": n,
    "n_timing_cases": n,
    "largest_volume_case": biggest,
    "g_equiv_rc": g_equiv_rc,
    "g_equiv_tolerance_years": tol,
    "g_equiv_worst_abs_delta_years": worst_delta,
    "g_equiv_problems": equiv_problems,
    "g_equiv_design_note": "The reference loads the head from its ORIGINAL run directory (not "
                           "/app/model.ckpt) and imports predict_base from /hostcode (the repo "
                           "copy, not /app), calling the clsreg API directly instead of going "
                           "through the argparse wrapper. The torch runtime is SHARED on "
                           "purpose: the forward runs under bf16 autocast, where one ULP near "
                           "age 40 is ~0.25 years, so a cross-stack reference would inject "
                           "kernel-selection noise larger than this tolerance and report a "
                           "wiring failure that is not there. The BYTES of /app/model.ckpt are "
                           "separately pinned by G-prov in the build job.",
    "g_timing_rc": g_timing_rc,
    "timing_budget_sec": budget,
    "timing_worst_sec": worst_wall,
    "timing_problems": timing_problems,
    "n_distinct_container_ages": distinct,
    "validator_rc": None,           # filled by the shell below, only if both gates passed
    "validator_gpu_mode": "--no-gpu",
    "rows": rows,
}
with open(out_json, "w") as fh:
    json.dump(verdict, fh, indent=2)

print("G-equiv  rc=%d  worst|delta|=%s years (tol %s)" % (g_equiv_rc, worst_delta, tol))
for p in equiv_problems:
    print("   equiv problem: %s" % p)
print("G-timing rc=%d  worst wall=%s s (budget %s)  cases=%d  distinct ages=%d"
      % (g_timing_rc, worst_wall, budget, n, distinct))
for p in timing_problems:
    print("   timing problem: %s" % p)
for r in rows:
    print("  %-9s rc=%d wall=%7.2fs container=%s reference=%s |d|=%s%s"
          % (r["sid"], r["container_rc"], r["wall_sec"], r["container_age"],
             r["reference_age"], r["abs_delta_years"],
             "  <-- largest volume" if r["is_largest_volume_case"] else ""))
sys.exit(0 if (g_equiv_rc == 0 and g_timing_rc == 0) else 1)
PYEOF
RC_VERDICT=$?
echo "measurement verdict rc=$RC_VERDICT"

RES="$G/t3_gates_result.json"
[ -f "$RES" ] || { echo "FATAL: no result JSON at $RES" >&2; exit 95; }

# ---- gate 3: the official validator, ONLY if 1 and 2 passed ---------------------------------
RC_VAL=""
if [ "$RC_VERDICT" -eq 0 ]; then
    echo
    echo "################################################################################"
    echo "# (3) OFFICIAL validator --task task3 (--no-gpu: nvidia-container-cli is not"
    echo "#     available on DSAI compute nodes for the validator's own --nvccli runner)"
    echo "################################################################################"
    ( cd "$R/official_validator" && python3 container_validator/validate.py \
          --task task3 --sif "$SIF" --no-gpu ) > "$D/official_validator.log" 2>&1
    RC_VAL=$?
    cat "$D/official_validator.log"
    echo "official validator rc=${RC_VAL}"
else
    echo
    echo "SKIPPING the official validator — G-equiv and/or G-timing did not pass."
fi

# ---- finalise the result JSON ----------------------------------------------------------------
SIF_SHA=$(sha256sum "$SIF" | awk '{print $1}')
python3 - "$RES" "$SIF_SHA" "${RC_VAL:-}" "$D/official_validator.log" <<'PYEOF'
import json, os, re, sys
res, sif_sha, rc_val, vlog = sys.argv[1:5]
with open(res) as fh:
    d = json.load(fh)
d["sif_sha256"] = sif_sha
d["validator_rc"] = int(rc_val) if rc_val != "" else None
# The official validator's summary line is "ALL <n> TESTS PASSED", NOT "<n>/<n>". An earlier
# draft looked only for an "n/m" pair and left this field null on a run where every test
# passed -- i.e. it reported a stub as if it were a measurement. Both shapes are matched now,
# and the per-line [PASS] tally is a second, independent count.
tests = None
if os.path.isfile(vlog):
    txt = open(vlog, errors="ignore").read()
    n_pass = len(re.findall(r"\[PASS\]", txt))
    m_all = re.search(r"ALL\s+(\d+)\s+TESTS\s+PASSED", txt)
    m_frac = re.findall(r"(\d+)\s*/\s*(\d+)\s+tests", txt, re.I)
    if m_all:
        tests = "%s/%s" % (m_all.group(1), m_all.group(1))
    elif m_frac:
        tests = "%s/%s" % m_frac[-1]
    elif n_pass:
        tests = "%d PASS lines" % n_pass
    d["validator_pass_lines"] = n_pass
d["validator_tests"] = tests
d["all_gates_passed"] = bool(
    d["g_equiv_rc"] == 0 and d["g_timing_rc"] == 0 and d["validator_rc"] == 0
    and d["timing_worst_sec"] is not None and d["timing_worst_sec"] < d["timing_budget_sec"]
)
with open(res, "w") as fh:
    json.dump(d, fh, indent=2)
print("wrote %s" % res)
print("all_gates_passed=%s" % d["all_gates_passed"])
sys.exit(0 if d["all_gates_passed"] else 1)
PYEOF
RC_FINAL=$?

echo
echo "================ T3 OPEN (cxxmodal) GATES SUMMARY ================"
echo "result JSON: $RES"
cat "$RES" | python3 -c "
import json,sys
d=json.load(sys.stdin)
for k in ('g_equiv_rc','g_equiv_worst_abs_delta_years','g_equiv_tolerance_years',
          'g_timing_rc','timing_worst_sec','n_timing_cases','validator_rc',
          'validator_tests','all_gates_passed','sif_sha256'):
    print('  %-30s %s' % (k, d.get(k)))
"
date -u
if [ "$RC_FINAL" -eq 0 ]; then
    echo "ALL GATES PASSED (G-equiv + G-timing/contract + official validator)."
    exit 0
fi
echo "GATE(S) FAILED — DO NOT SUBMIT." >&2
exit 1
