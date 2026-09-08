#!/bin/bash
#SBATCH --job-name=t1-ensD-cxx-gates
#SBATCH --partition=a100,nvl
#SBATCH --account=<cluster-user>
#SBATCH --exclude=n06,n07,n08,n09,n13,n14,l06
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t1-ensD-cxx-gates-%j.out
# =============================================================================
# t1_ensD_cxxmodal_gates.slurm — an earlier plan. ONE GPU job running, IN ORDER, stopping at
# the first failure:
#
#   1. G-equiv + G-timing  cluster/t1_ensD_equivalence.py — the built .sif's own /app/predict.py
#                          vs cluster/t1_ensD_reference_predict.py (bind-mounted in, NEVER baked),
#                          both executed INSIDE the same image so the comparison never crosses
#                          software stacks. Covers BOTH one-of cases (flair+adc+dwi+t2s and
#                          flair+adc+dwi+swi) — the shape the in-house validator never exercises
#                          and the official one does.
#   2. G-stem              every baked /app/model_seed<S>.ckpt equals the digest of the ledger-
#                          resolved best.ckpt it came from (RE-RESOLVED here from the ledger via
#                          detect_id, not read back out of the build log); all k are distinct;
#                          the image contains EXACTLY k such files; and NO file under /app carries
#                          the v3 stem digest.
#   3. G-flags             the six-flag contract, checked two ways: the --help text, AND a
#                          FUNCTIONAL argparse probe with a POSITIVE CONTROL.
#   4. Official validator  --task task1 --sif <path> --no-gpu, only if 1-3 passed.
#
# EVERY rc is captured directly from $? on the line after the command that produces it. NONE is
# piped through tee/grep — a pipeline's exit status is the LAST command's, which silently
# swallows a failure (job 2011346's false PASS came from exactly that mistake). The final verdict
# is assembled by READING the per-gate JSON files, never by grepping this job's stdout.
#
# ENV (all optional; defaults are this plan's Open-track paths)
#   OUT_DIR       default /scratch/<cluster-user>/cliu238/fomo26/t1ensD_cxxmodal_build
#   SIF_NAME      default task1_ensD_cxxmodal.sif
#   LEDGER        default $R/cluster/t1_armD_cxxmodal_runids.txt
#   MEMBER_SEEDS  default "0 1 2 3 4 5"
#   N_SUBJECTS    default 6   (>= 5 required by the plan's acceptance criteria)
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
OUT_DIR="${OUT_DIR:-$R/t1ensD_cxxmodal_build}"
SIF_NAME="${SIF_NAME:-task1_ensD_cxxmodal.sif}"
LEDGER="${LEDGER:-$R/cluster/t1_armD_cxxmodal_runids.txt}"
MEMBER_SEEDS="${MEMBER_SEEDS:-0 1 2 3 4 5}"
N_SUBJECTS="${N_SUBJECTS:-6}"
D=$OUT_DIR
SIF=$D/$SIF_NAME
PINS=$R/cluster/open_track/methods_artifact_pins.json
RESULT=$D/t1_gates_result.json

hostname; date -u
echo "SIF=$SIF  LEDGER=$LEDGER  MEMBER_SEEDS=$MEMBER_SEEDS  N_SUBJECTS=$N_SUBJECTS"

# Dead-GPU node check FIRST. On n07/n09 nvidia-smi reported a healthy H100 while torch raised
# "No CUDA GPUs are available"; gate on nvidia-smi here for the cheap case and on torch below.
if ! nvidia-smi -L 2>&1 | grep -q "^GPU 0:"; then echo "FATAL: dead GPU node" >&2; exit 99; fi
nvidia-smi -L

module purge
module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
# G-stem re-resolves every member through asparagus's detect_id, which needs ASPARAGUS_MODELS.
# python-dotenv reads .env from the CWD, so a job submitted from anywhere but $R would not have
# it (observed as exit 91 in build job 2064548). Load it explicitly, as t1_armD_2mm.slurm does.
cd $R
set -a; source $R/.env; set +a
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

python3 -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 42)"
RC_TORCH=$?
if [ "$RC_TORCH" -ne 0 ]; then echo "FATAL: torch sees no CUDA device — dead GPU node (rc=$RC_TORCH)" >&2; exit 99; fi

[ -f "$SIF" ] || { echo "FATAL: built container not found: $SIF" >&2; exit 2; }
[ -f "$R/cluster/t1_ensD_reference_predict.py" ] || { echo "FATAL: reference script not found" >&2; exit 2; }
[ -f "$PINS" ] || { echo "FATAL: pins not found: $PINS" >&2; exit 2; }

# ---------------------------------------------------------------------------------------------
echo
echo "################################################################################"
echo "# (1) G-equiv + G-timing — container vs independent reference, both one-of cases"
echo "################################################################################"
python3 "$R/cluster/t1_ensD_equivalence.py" \
    --sif "$SIF" \
    --ref-script "$R/cluster/t1_ensD_reference_predict.py" \
    --n-subjects "$N_SUBJECTS" \
    --out "$D/t1_equiv_result.json"
RC_EQUIV=$?
echo "G-equiv rc=${RC_EQUIV}"

# ---------------------------------------------------------------------------------------------
echo
echo "################################################################################"
echo "# (2) G-stem — baked digests vs the ledger-resolved sources; no v3 digest under /app"
echo "################################################################################"
RC_STEM=1
if [ "$RC_EQUIV" -eq 0 ]; then
    SIF="$SIF" LEDGER="$LEDGER" MEMBER_SEEDS="$MEMBER_SEEDS" PINS="$PINS" \
    OUT_JSON="$D/t1_stem_gate.json" python3 - <<'PYSTEM'
import hashlib, json, os, re, subprocess, sys

SIF = os.environ["SIF"]
LEDGER = os.environ["LEDGER"]
SEEDS = [int(s) for s in os.environ["MEMBER_SEEDS"].split()]
PINS = os.environ["PINS"]
OUT = os.environ["OUT_JSON"]

HEX64 = re.compile(r"^[0-9a-f]{64}$")
LINE = re.compile(r"armD\s+seed=(\d+)\s+run_id=(\d+)")

out = {"gate": "G-stem", "member_seeds": SEEDS, "members": [], "errors": []}

with open(PINS) as fh:
    pins = json.load(fh)
v3 = pins["v3_stem_sha256"]
cx = pins["cxxmodal_stem"]["sha256"]
out["v3_stem_sha256"] = v3
out["cxxmodal_stem_sha256"] = cx


def host_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def in_container(args):
    """Run a command inside the image, returning (rc, stdout). NEVER piped."""
    p = subprocess.run(["apptainer", "exec", SIF] + args, capture_output=True, text=True)
    return p.returncode, p.stdout


# ---- re-resolve every member from the LEDGER (not from the build log) ------------------------
from asparagus.functional.versioning import detect_id  # noqa: E402

seed_runid = {}
with open(LEDGER) as fh:
    for line in fh:
        m = LINE.search(line)
        if m:
            seed_runid[int(m.group(1))] = m.group(2)

for s in SEEDS:
    row = {"seed": s}
    rid = seed_runid.get(s)
    row["run_id"] = rid
    if rid is None:
        out["errors"].append("seed %d absent from the ledger" % s)
        out["members"].append(row)
        continue
    rundir = detect_id(int(rid))
    src = os.path.join(rundir, "checkpoints", "best.ckpt")
    row["source_best_ckpt"] = src
    if not os.path.isfile(src):
        out["errors"].append("seed %d: source best.ckpt missing (%s)" % (s, src))
        out["members"].append(row)
        continue
    row["source_sha256"] = host_sha(src)
    rc, sout = in_container(["sha256sum", "/app/model_seed%d.ckpt" % s])
    baked = sout.split()[0] if sout.split() else ""
    row["baked_sha256"] = baked
    row["baked_read_rc"] = rc
    if rc != 0 or not HEX64.match(baked):
        # An UNREADABLE digest must never pass by "not equalling" a forbidden constant: apptainer
        # is not on the DSAI login node's PATH, and there an empty string satisfies every
        # inequality test and prints PASS. This is the vacuity hole, closed.
        out["errors"].append(
            "seed %d: baked digest is not a well-formed sha256 (rc=%d, value=%r)" % (s, rc, baked))
        out["members"].append(row)
        continue
    row["matches_source"] = (baked == row["source_sha256"])
    if not row["matches_source"]:
        out["errors"].append("seed %d: baked != ledger-resolved source" % s)
    out["members"].append(row)

digests = [r.get("baked_sha256") for r in out["members"] if r.get("baked_sha256")]
out["n_members_read"] = len(digests)
out["digests_pairwise_distinct"] = (len(set(digests)) == len(digests) == len(SEEDS))
if not out["digests_pairwise_distinct"]:
    out["errors"].append("baked member digests are not pairwise distinct, or not all were read")

# ---- exactly k model_seed*.ckpt in the image, no stragglers ----------------------------------
rc, sout = in_container(["sh", "-c", "ls -1 /app/model_seed*.ckpt"])
listed = [l.strip() for l in sout.splitlines() if l.strip()]
out["app_model_seed_files"] = listed
out["n_model_seed_files"] = len(listed)
if rc != 0:
    out["errors"].append("could not list /app/model_seed*.ckpt (rc=%d)" % rc)
elif len(listed) != len(SEEDS):
    out["errors"].append("image contains %d model_seed*.ckpt, expected %d (stragglers from an "
                         "earlier build?)" % (len(listed), len(SEEDS)))

# ---- v3 absence, with a COMPLETE-READ guard (19-07's vacuity fix) -----------------------------
rc, sout = in_container(["sh", "-c", "find /app -maxdepth 1 -type f | sort"])
app_files = [l.strip() for l in sout.splitlines() if l.strip()]
out["app_files"] = app_files
if rc != 0 or not app_files:
    out["errors"].append("could not enumerate /app (rc=%d, n=%d)" % (rc, len(app_files)))
app_digests = {}
complete = bool(app_files) and rc == 0
for f in app_files:
    rc2, sout2 = in_container(["sha256sum", f])
    dig = sout2.split()[0] if sout2.split() else ""
    if rc2 != 0 or not HEX64.match(dig):
        complete = False
        out["errors"].append("could not hash %s inside the image (rc=%d, value=%r)" % (f, rc2, dig))
        continue
    app_digests[f] = dig
out["app_file_digests"] = app_digests
out["n_app_files_hashed"] = len(app_digests)
out["v3_absence_read_complete"] = complete and len(app_digests) == len(app_files)
hits = [f for f, d in app_digests.items() if d == v3]
out["v3_digest_hits"] = hits
# "No file hashed to v3" is trivially true when no file was hashed. Absence is only asserted on a
# COMPLETE read.
out["v3_digest_absent"] = bool(out["v3_absence_read_complete"]) and not hits
if hits:
    out["errors"].append("the v3 stem digest is present under /app: %r" % hits)
if not out["v3_absence_read_complete"]:
    out["errors"].append("refusing to assert v3 absence — the /app read was incomplete")

# A finetuned head must NOT equal the stem digest (provenance_shape=finetuned_head).
out["no_member_equals_cxxmodal_stem"] = all(d != cx for d in digests) and len(digests) == len(SEEDS)
if not out["no_member_equals_cxxmodal_stem"]:
    out["errors"].append("a baked member equals the raw stem digest, or not all were read — T1 "
                         "ships finetuned heads, never the bare stem")

out["verdict"] = "PASS" if not out["errors"] else "FAIL"
with open(OUT, "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps({k: out[k] for k in
                  ("verdict", "n_members_read", "digests_pairwise_distinct", "n_model_seed_files",
                   "n_app_files_hashed", "v3_absence_read_complete", "v3_digest_absent",
                   "errors")}, indent=1))
sys.exit(0 if out["verdict"] == "PASS" else 1)
PYSTEM
    RC_STEM=$?
    echo "G-stem rc=${RC_STEM}"
else
    echo "SKIPPING G-stem — G-equiv did not pass (rc=${RC_EQUIV})."
fi

# ---------------------------------------------------------------------------------------------
echo
echo "################################################################################"
echo "# (3) G-flags — the six-flag contract, by --help AND by a functional argparse probe"
echo "################################################################################"
RC_FLAGS=1
if [ "$RC_EQUIV" -eq 0 ] && [ "$RC_STEM" -eq 0 ]; then
    SIF="$SIF" OUT_JSON="$D/t1_flags_gate.json" python3 - <<'PYFLAGS'
import json, os, re, subprocess, sys

SIF = os.environ["SIF"]
OUT = os.environ["OUT_JSON"]
out = {"gate": "G-flags", "errors": []}

p = subprocess.run(["apptainer", "run", SIF, "--help"], capture_output=True, text=True)
out["help_rc"] = p.returncode
help_text = p.stdout or ""
out["help_text"] = help_text
if p.returncode != 0 or not help_text.strip():
    out["errors"].append("--help failed (rc=%d) or produced nothing" % p.returncode)

REQUIRED_FLAGS = ["--flair", "--adc", "--dwi", "--t2s", "--swi", "--output"]
present = {f: (f in help_text) for f in REQUIRED_FLAGS}
out["flags_present"] = present
for f, ok in present.items():
    if not ok:
        out["errors"].append("flag %s absent from --help" % f)

# --dwi_b1000 is FOMO25's flag. Its presence would mean the wrong contract shipped.
out["dwi_b1000_absent"] = "--dwi_b1000" not in help_text
if not out["dwi_b1000_absent"]:
    out["errors"].append("--dwi_b1000 appears in --help; T1's DWI flag is --dwi")

# argparse brackets an OPTIONAL argument in the usage line and leaves a required one bare.
usage = " ".join(help_text.split())
out["usage_normalised"] = usage
out["t2s_optional_in_usage"] = "[--t2s T2S]" in usage
out["swi_optional_in_usage"] = "[--swi SWI]" in usage
if not out["t2s_optional_in_usage"]:
    out["errors"].append("--t2s is not bracketed in the usage line: it may be required=True")
if not out["swi_optional_in_usage"]:
    out["errors"].append("--swi is not bracketed in the usage line: it may be required=True")

# ---- FUNCTIONAL probe, with a POSITIVE CONTROL --------------------------------------------
# argparse rejects a missing required argument BEFORE any work happens, so this costs no
# inference. The probe paths deliberately do not exist: we are reading argparse's verdict, not
# the model's.
NEEDLE = "the following arguments are " + "required"


def probe(args):
    q = subprocess.run(["apptainer", "run", SIF] + args, capture_output=True, text=True)
    return q.returncode, (q.stderr or "")


rc_no_oneof, err_no_oneof = probe(
    ["--flair", "/nonexistent_a.nii.gz", "--adc", "/nonexistent_b.nii.gz",
     "--dwi", "/nonexistent_c.nii.gz", "--output", "/tmp/_t1_flags_probe.txt"])
out["probe_without_t2s_swi_rc"] = rc_no_oneof
out["probe_without_t2s_swi_stderr_tail"] = "\n".join(err_no_oneof.strip().splitlines()[-6:])
out["neither_t2s_nor_swi_is_required"] = NEEDLE not in err_no_oneof
if not out["neither_t2s_nor_swi_is_required"]:
    out["errors"].append("omitting --t2s/--swi triggered argparse's missing-required-argument "
                         "error: the evaluator's one-of contract would fail")

# POSITIVE CONTROL: the same probe with a genuinely required flag omitted MUST produce that
# message. Without this, a probe that can never see the message would pass vacuously.
rc_ctrl, err_ctrl = probe(
    ["--adc", "/nonexistent_b.nii.gz", "--dwi", "/nonexistent_c.nii.gz",
     "--output", "/tmp/_t1_flags_probe.txt"])
out["positive_control_rc"] = rc_ctrl
out["positive_control_stderr_tail"] = "\n".join(err_ctrl.strip().splitlines()[-6:])
out["positive_control_detects_a_required_flag"] = NEEDLE in err_ctrl
if not out["positive_control_detects_a_required_flag"]:
    out["errors"].append("positive control failed: omitting --flair did NOT produce argparse's "
                         "missing-required-argument message, so this probe cannot detect a "
                         "required flag at all and its verdict is vacuous")

out["verdict"] = "PASS" if not out["errors"] else "FAIL"
with open(OUT, "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps({k: out[k] for k in
                  ("verdict", "help_rc", "flags_present", "dwi_b1000_absent",
                   "t2s_optional_in_usage", "swi_optional_in_usage",
                   "neither_t2s_nor_swi_is_required",
                   "positive_control_detects_a_required_flag", "errors")}, indent=1))
sys.exit(0 if out["verdict"] == "PASS" else 1)
PYFLAGS
    RC_FLAGS=$?
    echo "G-flags rc=${RC_FLAGS}"
else
    echo "SKIPPING G-flags — an earlier gate did not pass."
fi

# ---------------------------------------------------------------------------------------------
echo
echo "################################################################################"
echo "# (4) OFFICIAL validator (--no-gpu: nvidia-container-cli is not available on DSAI"
echo "#     compute nodes for the validator's own apptainer instance --nvccli runner)"
echo "################################################################################"
RC_VALIDATOR=1
if [ "$RC_EQUIV" -eq 0 ] && [ "$RC_STEM" -eq 0 ] && [ "$RC_FLAGS" -eq 0 ]; then
    ( cd "$R/official_validator" && python3 container_validator/validate.py \
          --task task1 --sif "$SIF" --no-gpu ) > "$D/official_validator.log" 2>&1
    RC_VALIDATOR=$?
    cat "$D/official_validator.log"
    echo "official validator rc=${RC_VALIDATOR}"
else
    echo "SKIPPING official validator — an earlier gate did not pass."
fi

# ---------------------------------------------------------------------------------------------
echo
echo "################################################################################"
echo "# (5) assemble $RESULT — verdict READ FROM THE PER-GATE JSON FILES, never from stdout"
echo "################################################################################"
D="$D" SIF="$SIF" SIF_NAME="$SIF_NAME" RESULT="$RESULT" \
RC_EQUIV="$RC_EQUIV" RC_STEM="$RC_STEM" RC_FLAGS="$RC_FLAGS" RC_VALIDATOR="$RC_VALIDATOR" \
MEMBER_SEEDS="$MEMBER_SEEDS" python3 - <<'PYSUM'
import datetime, hashlib, json, os, sys

D = os.environ["D"]
SIF = os.environ["SIF"]
RESULT = os.environ["RESULT"]
SEEDS = [int(s) for s in os.environ["MEMBER_SEEDS"].split()]

def rc(name):
    return int(os.environ[name])

doc = {
    "schema": "open_gates_result/1",
    "plan": "19-08",
    "task_key": "t1",
    "sif_name": os.environ["SIF_NAME"],
    "sif_path": SIF,
    "assembled_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.environ.get("SLURMD_NODENAME"),
    "member_seeds": SEEDS,
    "k": len(SEEDS),
    "g_equiv_rc": rc("RC_EQUIV"),
    "g_stem_rc": rc("RC_STEM"),
    "g_flags_rc": rc("RC_FLAGS"),
    "validator_rc": rc("RC_VALIDATOR"),
    "verdict_source": "the per-gate JSON files listed below, plus each gate's own $? — never a "
                      "grep of this job's stdout",
    "errors": [],
}

if os.path.isfile(SIF):
    h = hashlib.sha256()
    with open(SIF, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    doc["sif_sha256"] = h.hexdigest()
    doc["sif_size_bytes"] = os.path.getsize(SIF)
else:
    doc["errors"].append("the .sif is missing at assembly time")

# ---- G-equiv / G-timing, read from the equivalence gate's own JSON ---------------------------
eq_path = os.path.join(D, "t1_equiv_result.json")
doc["g_equiv_json"] = eq_path
if os.path.isfile(eq_path):
    eq = json.load(open(eq_path))
    doc["equiv_verdict"] = eq.get("verdict")
    doc["equiv_logit_tol"] = eq.get("logit_tol")
    doc["equiv_budget_sec"] = eq.get("budget_sec")
    doc["equiv_coverage"] = eq.get("coverage")
    rows = [r for r in eq.get("rows", []) if r.get("ok")]
    doc["n_timing_cases"] = len(rows)
    doc["n_subjects_selected"] = eq.get("n_subjects_selected")
    doc["n_resolved"] = eq.get("n_resolved")
    doc["timing_worst_sec"] = eq.get("worst_timing_sec")
    doc["margin_delta_worst"] = max((r.get("margin_delta", 0.0) for r in rows), default=None)
    doc["n_saturated_passes"] = sum(1 for r in rows if r.get("saturated_pass"))
    flags = sorted({r.get("one_of_flag") for r in rows if r.get("one_of_flag")})
    doc["one_of_flags_exercised"] = flags
    doc["n_one_of_cases"] = len(flags)
    doc["equiv_rows"] = [
        {k: r.get(k) for k in ("sid", "one_of_flag", "prob_container", "prob_reference",
                               "margin_container", "margin_reference", "margin_delta",
                               "t_container", "t_reference", "row_pass", "saturated_pass")}
        for r in rows
    ]
    # Vacuity guards on the numbers we are about to assert.
    if doc["timing_worst_sec"] is None:
        doc["errors"].append("timing_worst_sec is null — no case was actually timed")
    if doc["n_timing_cases"] < 5:
        doc["errors"].append("only %d timed cases (< 5)" % doc["n_timing_cases"])
    if doc["n_one_of_cases"] != 2:
        doc["errors"].append("only %d distinct one-of case(s) exercised; both t2s and swi are "
                             "required" % doc["n_one_of_cases"])
else:
    doc["errors"].append("equivalence result JSON missing: %s" % eq_path)
    doc["timing_worst_sec"] = None
    doc["n_one_of_cases"] = 0
    doc["n_timing_cases"] = 0

# ---- G-stem ---------------------------------------------------------------------------------
st_path = os.path.join(D, "t1_stem_gate.json")
doc["g_stem_json"] = st_path
if os.path.isfile(st_path):
    st = json.load(open(st_path))
    for k in ("verdict", "digests_pairwise_distinct", "n_model_seed_files", "n_app_files_hashed",
              "v3_absence_read_complete", "v3_digest_absent", "no_member_equals_cxxmodal_stem",
              "app_file_digests", "v3_stem_sha256", "cxxmodal_stem_sha256"):
        doc["stem_" + k] = st.get(k)
    doc["stem_members"] = st.get("members")
    doc["v3_digest_absent"] = st.get("v3_digest_absent")
else:
    doc["errors"].append("stem gate JSON missing: %s" % st_path)
    doc["v3_digest_absent"] = False

# ---- G-flags --------------------------------------------------------------------------------
fl_path = os.path.join(D, "t1_flags_gate.json")
doc["g_flags_json"] = fl_path
if os.path.isfile(fl_path):
    fl = json.load(open(fl_path))
    for k in ("verdict", "flags_present", "dwi_b1000_absent", "t2s_optional_in_usage",
              "swi_optional_in_usage", "neither_t2s_nor_swi_is_required",
              "positive_control_detects_a_required_flag"):
        doc["flags_" + k] = fl.get(k)
else:
    doc["errors"].append("flags gate JSON missing: %s" % fl_path)

# ---- validator ------------------------------------------------------------------------------
val_log = os.path.join(D, "official_validator.log")
doc["validator_log"] = val_log
if os.path.isfile(val_log):
    txt = open(val_log, errors="replace").read()
    doc["validator_log_tail"] = "\n".join(txt.strip().splitlines()[-12:])
else:
    doc["errors"].append("official validator log missing")

all_rcs_zero = all(doc[k] == 0 for k in
                   ("g_equiv_rc", "g_stem_rc", "g_flags_rc", "validator_rc"))
doc["all_rcs_zero"] = all_rcs_zero
doc["timing_within_budget"] = (doc.get("timing_worst_sec") is not None
                               and doc["timing_worst_sec"] < 120.0)
doc["verdict"] = "PASS" if (all_rcs_zero and doc["timing_within_budget"]
                            and not doc["errors"]) else "FAIL"

with open(RESULT, "w") as fh:
    json.dump(doc, fh, indent=1)
print(json.dumps({k: doc.get(k) for k in
                  ("verdict", "g_equiv_rc", "g_stem_rc", "g_flags_rc", "validator_rc",
                   "timing_worst_sec", "n_timing_cases", "n_one_of_cases",
                   "margin_delta_worst", "v3_digest_absent", "sif_sha256", "errors")}, indent=1))
print("wrote " + RESULT)
sys.exit(0 if doc["verdict"] == "PASS" else 1)
PYSUM
RC_SUMMARY=$?

echo
echo "================ T1 ARM-D CXXMODAL GATE SUMMARY ================"
echo "G-equiv=${RC_EQUIV}  G-stem=${RC_STEM}  G-flags=${RC_FLAGS}  validator=${RC_VALIDATOR}  assembled=${RC_SUMMARY}"
date -u
exit $RC_SUMMARY
