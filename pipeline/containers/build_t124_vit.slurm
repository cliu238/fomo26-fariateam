#!/bin/bash
#SBATCH --job-name=fomo26-p21-build-t124
#SBATCH --partition=cpu
#SBATCH --account=<slurm-account>
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000M
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/build-t124-vit-%j.out
# =============================================================================
# build_t124_vit.slurm -- Phase 21 an earlier task.
#
# ONE PARAMETERISED BUILD for T1, T2 and T4, not three sibling copies. The three
# tasks differ in ~9 keys, all of which live in ONE record
# (cluster/open_track/p21_t124_taskspec.json) read through ONE thin bash reader
# (cluster/open_track/p21_t124_taskspec.sh) that BOTH slurm wrappers source. That
# is the cluster/ijepa_ft/p21_ft_overrides.sh precedent; three copies is exactly
# the drift it exists to prevent.
#
#   TASKKEY=t1 -> $R/p21_build/task1_vit_p21vit733044.sif
#   TASKKEY=t2 -> $R/p21_build/task2_vit_p21vit733044.sif
#   TASKKEY=t4 -> $R/p21_build/task4_vit_p21vit733044.sif
#
# All three names satisfy submit_open.py's _TASK_SIF_PREFIX and collide with no
# existing artifact (verified). Naming mirrors the already-built
# task5_vit_probe_p21vit733044.sif / task6_vit_p21vit733044.sif.
#
# WHAT EACH IMAGE SHIPS -- exactly FIVE /app files, and G-prov asserts that count
#   /app/predict.py                the task's ViT wrapper (task{1,2,4}_vit_predict.py)
#   /app/predict_base.py           containers/predict_base.py, UNMODIFIED. Its bytes
#                                  are baked into six already-uploaded TEST images;
#                                  this job READS it and never edits it.
#   /app/p21_gate_t124.py          the in-container eva gate (a SIBLING of
#                                  containers/p21_gate.py, which is not touched)
#   /app/p21_t124_taskspec.json    the staged spec, so the gate's check 1 can compare
#                                  the wrapper's BAKED constants against it
#   /app/model.ckpt                the FINETUNED head for this task
#
# THIS JOB REQUESTS NO GPU AND NEEDS NONE. Every gate it runs is architectural or
# byte-level: the eva forward hook answers a structural question, and a zeros
# tensor on CPU answers it exactly as well as a real volume on an H100. The
# numeric gates (G-equiv, G-timing, the official validator) belong to
# cluster/slurm/p21_vit_gates_t124.slurm, which does take a GPU.
#
# THE OVERLAY IS REUSED, NOT REBUILT
#   $R/p21_build/fomo26_base_primus.sif already exists (sha256 b8de343f...2122,
#   3534131200 B) and is the EXACT timm/safetensors layer all four existing
#   Phase-21 primus images descend from. Reusing it REMOVES A VARIABLE rather than
#   saving time. The digest-pinned base $R/geo_build/fomo26_base_pinned.sif
#   (6942dabf...0afa) is READ ONLY and never rebuilt: ten built artifacts assert
#   that digest, six of them already uploaded to TOTAL=1 Open TEST queues.
#   NO PACKAGE INSTALL RUNS ANYWHERE IN THIS SCRIPT -- no pip, no npm, no cargo.
#   (containers/build_all.sh is DELIBERATELY NOT USED and is never invoked: it
#   builds the shipped Methods lineup, which must not be rebuilt.)
#
# BILLING AND FOOTPRINT -- each line is a re-derived conclusion, not an inheritance
#   --account=<slurm-account>   OWNER DIRECTIVE 2026-08-18; <cluster-user> is RETIRED for this
#                       project. Scratch is billing-independent, so the existing
#                       /scratch/<cluster-user>/... paths keep working and nothing moves.
#   NO service-tier directive AT ALL. <slurm-account> holds no gpu association, and naming
#                       a tier an account does not hold makes sbatch REFUSE the job.
#                       The ordinary tier schedules a cpu job fine. (The directive
#                       keyword is deliberately not spelled out even in this
#                       comment, so an acceptance grep of this file cannot trip on
#                       prose.)
#   NO --exclude, AND THAT IS DERIVED, NOT OMITTED. migrate_20260818 has EXECUTED:
#                       n03, h04 and n06-n10 are GONE from sinfo entirely, and
#                       sbatch REJECTS an unknown node name outright, so copying
#                       any older script's list would make this job unschedulable.
#                       Re-derived from live sinfo 2026-08-19T15:10Z: the cpu
#                       partition is cpu[053,055-066,069,075,077] healthy with
#                       cpu[076,078-080] drain/drng, which SLURM already refuses.
#                       The correct derived list is EMPTY. A CLI --exclude REPLACES
#                       a script directive rather than merging with it, so adding
#                       one on the command line would not be additive either.
#   SIZING: the measured law is
#                       MinCPUsNode = max(cpus_per_task, ceil(mem_MB / MaxMemPerCPU))
#                       with MaxMemPerCPU = 4000 on cpu. --cpus-per-task=8
#                       --mem=32000M floors at max(8, 8) = 8. An oversized --mem
#                       inflates that floor and strands the job.
#   WALLTIME 2 h, sized TIGHT because fair-share is 0.000000 on both accounts so
#                       every start is a BACKFILL start and a smaller footprint
#                       backfills sooner. Components: one ~2 GB squashfs build, one
#                       ~10 GB provenance squashfs read, two CPU eva forwards at
#                       8-11 s each, and a ~54 GB Methods-intactness hash run twice.
#                       Undersizing is RECOVERABLE (`scontrol update TimeLimit=` can
#                       RAISE the limit on a PENDING job in place); oversizing
#                       strands the job, so the asymmetry favours tight.
#   `sbatch --test-only` and SLURM's predicted start carry NO information here --
# An earlier plan measured the predictor returning 35 h for a job
#                       that started in 4 s -- so they are used only as a REJECTION
#                       signal, never as a schedule estimate.
#
# ---------------------------------------------------------------------------
# EXIT CODES. Sub-gate codes are PROPAGATED UNCHANGED.
#   0      every gate passed and both intactness receipts are clean
#   90     a pin/head-resolution refusal: the stem moved, or this finetune's own
#          certified run record is absent, uncertified, or describes a collapse
#   92     the one-account assertion fired
#   93     the import smoke test inside the BUILT image failed
#   94     missing input / cannot create a working dir / a definition guard / usage
#   95     the overlay smoke test failed
#   96     HARD GATE G-prov: a baked /app file's bytes differ from what was staged,
#          or the baked-file count is not exactly 5
#   97     base or overlay provenance failed, or `apptainer build` returned non-zero
#   98     a containers/*.sif CHANGED. EMERGENCY: reconcile against
#          cluster/open_track/methods_artifact_pins.json before anything else
#   99     a gate returned rc 0 but its own JSON does not satisfy the required
#          values, or a required record could not be written or re-parsed
#   71..79 propagated from cluster/open_track/open_build_guard.sh
#   61..68 propagated from cluster/open_track/p21_head_provenance_gate.py
#          (63 = a FORBIDDEN stem digest is PRESENT; 66 = the PRETRAIN stem was
#           baked where the finetuned head belongs; 68 = that gate's own selftest
#           failed, so it computed NO verdict)
#   72..79 propagated from containers/p21_gate_t124.py (74 = the eva positive
#          control did not fire; 75 = the negative control did not read zero,
#          which VOIDS the whole gate; 78 = the wrapper's baked constants disagree
#          with the staged spec)
#   NOTE, stated rather than hidden: the guard's 75-79 band OVERLAPS the gate's
#   72-79 band. Both are propagated unchanged on purpose, because a remapped code
#   would be a third source of truth. Which stage produced a given code is
#   unambiguous in the log: every stage prints its own name next to its rc before
#   propagating, so read the log, never the number alone.
#
# NOTHING HERE UPLOADS ANYTHING. No Synapse call, no evaluation queue, no
# submission record, no credential read. The image is left on scratch pending
# owner authorization.
#
# USAGE
#   TASKKEY=t2 FT_JOBID=2069050 sbatch cluster/slurm/build_t124_vit.slurm
#   TASKKEY in {t1,t2,t4}; FT_JOBID is the finetune job whose own certified run
#   record names the head to bake (t2=2069050, t4=2069051, t1=2069052).
# =============================================================================
set -uo pipefail
export PYTHONUNBUFFERED=1

R=${R:-/scratch/<cluster-user>/cliu238/fomo26}
TASKKEY=${TASKKEY:-}
FT_JOBID=${FT_JOBID:-}
SEED=${SEED:-0}
OUT_DIR="${OUT_DIR:-$R/p21_build}"
GUARD="${GUARD:-$R/cluster/open_track/open_build_guard.sh}"
SPEC="${SPEC:-$R/cluster/open_track/p21_t124_taskspec.json}"
SPEC_SH="${SPEC_SH:-$R/cluster/open_track/p21_t124_taskspec.sh}"
STEM_PINS="${STEM_PINS:-$R/cluster/open_track/p21_vit_head_pins.json}"
HEAD_PINS="${HEAD_PINS:-$R/cluster/open_track/p21_vit_t124_head_pins.json}"
PROV_GATE="${PROV_GATE:-$R/cluster/open_track/p21_head_provenance_gate.py}"
BASE="${BASE:-$R/geo_build/fomo26_base_pinned.sif}"
BASE_SHA="${BASE_SHA:-6942dabf7854ce3ce5da0351b78b70410807c37132b0c74f91ed85fa9c010afa}"
OVERLAY_SIF="${OVERLAY_SIF:-$R/p21_build/fomo26_base_primus.sif}"
OVERLAY_SHA="${OVERLAY_SHA:-b8de343fae0f32d8ec775d54686622820723a99126486189538ecd26bb992122}"
OVERLAY_SIZE_EXPECT="${OVERLAY_SIZE_EXPECT:-3534131200}"
STEM_RUNID="${STEM_RUNID:-733044}"
STEM_SHA="${STEM_SHA:-3cdb48376e20f6097eb5a58df31ead06d6f5bef0684420a5a601983ededa7559}"
STEM_SIZE_PIN="${STEM_SIZE_PIN:-1821915660}"
FT_RESULTS="${FT_RESULTS:-$R/cluster/ijepa_ft/results}"
RESULT_DIR="${RESULT_DIR:-$R/cluster/open_track/evidence}"
N_APP_FILES_EXPECT=5

JID="${SLURM_JOB_ID:-local}"
D="$OUT_DIR"

if [ -z "$TASKKEY" ] || [ -z "$FT_JOBID" ]; then
    echo "FATAL(94): USAGE -- TASKKEY=t2 FT_JOBID=2069050 sbatch cluster/slurm/build_t124_vit.slurm" >&2
    echo "           TASKKEY='${TASKKEY}' FT_JOBID='${FT_JOBID}'. Both are REQUIRED; this script" >&2
    echo "           will not guess which task it is building or which finetune produced the head." >&2
    exit 94
fi

mkdir -p "$D" "$R/logs" "$RESULT_DIR"
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(94): cannot create $D / $RESULT_DIR (rc=$RC)" >&2; exit 94; }
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(94): cannot create the apptainer tmp dirs (rc=$RC)" >&2; exit 94; }

echo "======================================================================"
echo "build_t124_vit.slurm  job=$JID  TASKKEY=$TASKKEY  FT_JOBID=$FT_JOBID  SEED=$SEED"
hostname
date -u +%Y-%m-%dT%H:%M:%SZ
echo "R=$R  OUT_DIR=$OUT_DIR"
echo "stem: run_id=$STEM_RUNID  sha256=$STEM_SHA"
echo "======================================================================"
module purge 2>/dev/null || true
command -v apptainer >/dev/null 2>&1
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(94): apptainer not on PATH" >&2; exit 94; }
echo "apptainer: $(command -v apptainer)  $(apptainer --version 2>&1)"
echo "python3   : $(command -v python3)  $(python3 -V 2>&1)"
nproc
df -h /scratch | tail -1

# ---------------------------------------------------------------------------
echo
echo "### (0) source the Open build guard and the task-spec reader ###"
# Sourcing a MISSING file under `set -uo pipefail` only WARNS -- it does not abort -- so both
# files are asserted to exist first. That is not pedantry: a silently-absent guard would leave
# og_assert_methods_intact undefined and every later call would be a no-op that looked fine.
[ -f "$GUARD" ] || { echo "FATAL(94): open build guard not found: $GUARD" >&2; exit 94; }
[ -f "$SPEC_SH" ] || { echo "FATAL(94): task-spec reader not found: $SPEC_SH" >&2; exit 94; }
# shellcheck disable=SC1090
source "$GUARD"
# shellcheck disable=SC1090
source "$SPEC_SH"
og_load_pins

P21T_SPEC="$SPEC"
p21_t124_spec_print "$TASKKEY" "$SPEC"
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(94): the task-spec reader REFUSED task '$TASKKEY' (rc=$RC)" >&2; exit 94; }

WRAPPER_SRC="$R/containers/$P21T_WRAPPER"
GATE_SRC="$R/containers/p21_gate_t124.py"
SIF_NAME="$P21T_SIF_NAME"
SIF="$D/$SIF_NAME"
B="$D/ctx_$TASKKEY"
G="$D/gates_build_${TASKKEY}_$JID"
DEF="$B/${TASKKEY}_vit.def"
FT_RUN_JSON="$FT_RESULTS/p21_ft_run_${TASKKEY}_s${SEED}_${FT_JOBID}.json"
FT_COLLAPSE_JSON="$FT_RESULTS/p21_ft_collapse_${TASKKEY}_s${SEED}_${FT_JOBID}.json"

for f in "$SPEC" "$SPEC_SH" "$STEM_PINS" "$BASE" "$OVERLAY_SIF" "$PROV_GATE" \
         "$R/containers/predict_base.py" "$WRAPPER_SRC" "$GATE_SRC"; do
    [ -f "$f" ] || { echo "FATAL(94): required input missing: $f" >&2; exit 94; }
done
[ -d "$FT_RESULTS" ] || { echo "FATAL(94): finetune results dir missing: $FT_RESULTS" >&2; exit 94; }

# ---------------------------------------------------------------------------
echo
echo "### (0b) ONE-ACCOUNT ASSERTION -- no second Synapse account anywhere ###"
# The pattern is ASSEMBLED FROM FRAGMENTS at run time so no forbidden literal appears whole
# anywhere in this file; without that, this script would always match ITSELF.
ONE_ACCOUNT_PAT="SYNAPSE_AUTH_TOKEN_""IJEPA|cli""u56|360""6725"
assert_one_account() {
    local hit=0 f
    for f in "$@"; do
        [ -f "$f" ] || { echo "FATAL(92): one-account assertion cannot read $f" >&2; exit 92; }
        if grep -Eq "$ONE_ACCOUNT_PAT" "$f"; then
            echo "FATAL(92): REFUSING -- a second-Synapse-account identifier appears in $f" >&2
            grep -En "$ONE_ACCOUNT_PAT" "$f" >&2
            hit=1
        fi
    done
    [ "$hit" -eq 0 ] || exit 92
    echo "ONE-ACCOUNT OK: $# file(s) carry no second-account identifier."
}
assert_one_account "$R/cluster/slurm/build_t124_vit.slurm" "$WRAPPER_SRC" "$GATE_SRC" "$SPEC"

# ---------------------------------------------------------------------------
# The three definition-file guards, ported VERBATIM in intent from build_t3_vit.slurm because
# each one is a build that already died: 2068601 died at parse time on an indented percent line,
# and 2068604 died because a files section staged into a bind-shadowed /tmp.
refuse_indented_percent() {
    local f="$1"
    if grep -qE '^[[:space:]]+%' "$f"; then
        echo "FATAL(94): $f carries an INDENTED percent line. apptainer 1.4.4 reads any" >&2
        echo '           optional-whitespace-then-percent line as a SECTION HEADER and the build' >&2
        echo '           dies with "invalid section(s) specified:". This killed job 2068601.' >&2
        grep -nE '^[[:space:]]+%' "$f" >&2
        exit 94
    fi
    echo "  DEF OK: no indented percent line in $f"
}
refuse_bind_shadowed_files_dest() {
    local f="$1" bad
    bad=$(awk '
        /^[ \t]*%[A-Za-z]/ { infiles = (tolower($1) == "%files"); next }
        !infiles          { next }
        /^[ \t]*#/        { next }
        NF == 0           { next }
        { dest = (NF > 1 ? $2 : $1)
          if (dest ~ /^\/(tmp|var\/tmp|dev|proc|sys|run)(\/|$)/)
              printf "  line %d stages into a bind-shadowed path: %s\n", NR, $0 }
    ' "$f")
    if [ -n "$bad" ]; then
        echo "FATAL(94): $f stages a file into a path apptainer bind-mounts OVER the rootfs" >&2
        echo "           during %post. This killed job 2068604 -- stage under /opt or /app." >&2
        printf '%s\n' "$bad" >&2
        exit 94
    fi
    echo "  DEF OK: no bind-shadowed files-section destination in $f"
}
PARSE_PROBE_SRC=/tmp/p21_absent_bootstrap_source_do_not_create.sif
parse_test_def() {
    local f="$1" probe out rc
    [ -e "$PARSE_PROBE_SRC" ] && { echo "FATAL(94): $PARSE_PROBE_SRC exists; the parse probe would build it" >&2; exit 94; }
    probe="$D/.parseprobe_$JID.def"
    sed "s|^From: .*|From: $PARSE_PROBE_SRC|" "$f" > "$probe"
    out=$(apptainer build --fakeroot --arch amd64 "$D/.parseprobe_$JID.sif" "$probe" 2>&1)
    rc=$?
    rm -f "$D/.parseprobe_$JID.sif"
    if printf '%s' "$out" | grep -qi 'invalid section'; then
        echo "FATAL(94): $f FAILS TO PARSE:" >&2
        printf '%s\n' "$out" | head -20 >&2
        exit 94
    fi
    if [ "$rc" -eq 0 ]; then
        echo "FATAL(94): the parse probe BUILT something against an ABSENT bootstrap source; the" >&2
        echo "           probe is not inert and must not be trusted as a parse check." >&2
        exit 94
    fi
    echo "  DEF OK: $f parses (the probe failed on the absent source, as intended, rc=$rc)"
}

# ---------------------------------------------------------------------------
echo
echo "### (i) live re-verification of the primus pretrain stem $STEM_RUNID ###"
# WHY THIS IS NOT A FORMALITY: asparagus pretrain writes filename="last" and OVERWRITES the
# checkpoint IN PLACE on resume, so a resumed run_id=733044 would void the pin at any moment and
# every downstream digest claim with it.
#
# og_verify_stem is SKIPPED ON PURPOSE, LOUDLY: it re-verifies the cx_xmodal 429236 checkpoint
# symlink, and none of these three containers descends from 429236 at all, so calling it would
# refuse a correct build for a reason that says nothing about this image.
echo "  SKIPPING og_verify_stem deliberately: it verifies the cx_xmodal 429236 symlink and this"
echo "  container does not descend from 429236. Replaced by the live digest+size check below."
STEM_READ=$(python3 - "$STEM_PINS" "$STEM_RUNID" "$STEM_SHA" <<'PYEOF'
import json
import sys

pins_path, runid, want = sys.argv[1:4]
with open(pins_path, encoding="utf-8") as fh:
    d = json.load(fh)
if d.get("schema") != "p21_vit_head_pins/1":
    sys.stderr.write("stem pin schema is %r\n" % (d.get("schema"),))
    sys.exit(1)
s = (d.get("stems") or {}).get(runid) or {}
for k in ("last_ckpt", "pinned_sha256", "pinned_size_bytes"):
    if s.get(k) in (None, ""):
        sys.stderr.write("stems.%s.%s is missing\n" % (runid, k))
        sys.exit(1)
if s["pinned_sha256"] != want:
    sys.stderr.write("stems.%s.pinned_sha256 %r != the value this script pins (%r)\n"
                     % (runid, s["pinned_sha256"], want))
    sys.exit(1)
print(s["last_ckpt"])
print(s["pinned_size_bytes"])
PYEOF
)
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(90): the stem pin record was REFUSED while reading $STEM_RUNID (rc=$RC)" >&2; exit 90; }
STEM_PATH=$(printf '%s\n' "$STEM_READ" | sed -n 1p)
STEM_SIZE_EXPECT=$(printf '%s\n' "$STEM_READ" | sed -n 2p)
[ "$STEM_SIZE_EXPECT" = "$STEM_SIZE_PIN" ] || { echo "FATAL(90): the pin record's stem size $STEM_SIZE_EXPECT != this script's pin $STEM_SIZE_PIN" >&2; exit 90; }
[ -f "$STEM_PATH" ] || { echo "FATAL(90): stem $STEM_RUNID missing on disk: $STEM_PATH" >&2; exit 90; }
GOT_STEM=$(sha256sum "$STEM_PATH"); GOT_STEM=${GOT_STEM%% *}
GOT_STEM_SIZE=$(stat -L -c %s "$STEM_PATH")
echo "  stem $STEM_RUNID  size=$GOT_STEM_SIZE  sha256=$GOT_STEM"
[ "$GOT_STEM" = "$STEM_SHA" ] || { echo "FATAL(90): stem sha256 $GOT_STEM != pinned $STEM_SHA -- the PRETRAIN CHECKPOINT MOVED (filename=last overwrites in place on resume)" >&2; exit 90; }
[ "$GOT_STEM_SIZE" = "$STEM_SIZE_EXPECT" ] || { echo "FATAL(90): stem size $GOT_STEM_SIZE != pinned $STEM_SIZE_EXPECT" >&2; exit 90; }
echo "  STEM OK."

# ---------------------------------------------------------------------------
echo
echo "### (ii) RESOLVE THE HEAD from THIS finetune's own certified run record ###"
# EXACT PATH, never a newest-file search. cluster/slurm/p21_ft_primus_t124.slurm:157 writes, from
# THIS job's own ###RUN-ID### in THIS job's own log, an own-run-certified record at the
# deterministic path below. A GLOBAL newest-file search once printed SUCCESS for arm=snap35 seed=0
# against a DIFFERENT arm's seed 9 (2026-07-31), which is why the path is computed and not searched.
echo "  reading: $FT_RUN_JSON"
HEAD_READ=$(python3 - "$FT_RUN_JSON" "$TASKKEY" "$P21T_DATASET" "$STEM_RUNID" <<'PYEOF'
import json
import os
import sys

path, taskkey, dataset, stem = sys.argv[1:5]
if not os.path.isfile(path):
    sys.stderr.write("the finetune's own run record does not exist: %s\n"
                     "The `afterok` edge should have prevented this build from starting at all, "
                     "so either the dependency was bypassed or the finetune exited 0 without "
                     "certifying (which its wrapper turns into rc 44).\n" % path)
    sys.exit(1)
try:
    with open(path, encoding="utf-8") as fh:
        rec = json.load(fh)
except Exception as exc:
    sys.stderr.write("%s does not parse (%s: %s)\n" % (path, type(exc).__name__, exc))
    sys.exit(1)

fails = []
if rec.get("schema") != "p21_ft_run/1":
    fails.append("schema is %r, expected 'p21_ft_run/1'" % (rec.get("schema"),))
if rec.get("task_key") != taskkey:
    fails.append("task_key is %r, expected %r" % (rec.get("task_key"), taskkey))
if rec.get("task") != dataset:
    fails.append("task is %r, expected %r" % (rec.get("task"), dataset))
if str(rec.get("stem")) != stem:
    fails.append("stem is %r, expected %r -- every Phase-21 ViT read must sit on the same "
                 "pretrain stem or the cross-task grid is uninterpretable"
                 % (rec.get("stem"), stem))
cert = rec.get("certification_failures")
if cert != []:
    fails.append("certification_failures is %r, expected an EMPTY list. The finetune's own "
                 "wrapper re-read its run's hydra/overrides.yaml and found a problem; do not "
                 "package a head its own producer refused to certify." % (cert,))
best = rec.get("best_ckpt_path")
if not best:
    fails.append("best_ckpt_path is %r" % (best,))
elif not os.path.isfile(best):
    fails.append("best_ckpt_path %s does not exist on disk" % best)
else:
    want_bytes = rec.get("best_ckpt_bytes")
    got_bytes = os.path.getsize(best)
    if want_bytes is not None and int(want_bytes) != got_bytes:
        fails.append("best.ckpt is %d bytes on disk but the record says %s -- the file changed "
                     "after the finetune certified it" % (got_bytes, want_bytes))
ov = rec.get("overrides_reasserted") or {}
if ov.get("patch_size") != [160, 160, 160]:
    fails.append("overrides_reasserted.patch_size is %r, expected [160, 160, 160]"
                 % (ov.get("patch_size"),))
if ov.get("finetune_lr") not in ("1e-4", "0.0001"):
    fails.append("overrides_reasserted.finetune_lr is %r, expected 1e-4 (1e-3 catastrophically "
                 "forgets the encoder: seg Dice 0.22 -> 0)" % (ov.get("finetune_lr"),))
if taskkey == "t1":
    if ov.get("late_fusion") is not True:
        fails.append("overrides_reasserted.late_fusion is %r, expected True for the cls net -- "
                     "without it PrimusCLSREG._encode never calls self.eva" % (ov.get("late_fusion"),))
else:
    if ov.get("late_fusion") is not None:
        fails.append("overrides_reasserted.late_fusion is %r; the seg net has no such argument "
                     "and passing it would be a TypeError at instantiate time"
                     % (ov.get("late_fusion"),))

if fails:
    sys.stderr.write("the finetune run record does NOT certify:\n")
    for f in fails:
        sys.stderr.write("  - %s\n" % f)
    sys.exit(1)

print(rec["best_ckpt_path"])
print(rec.get("run_id"))
print(rec.get("job_id"))
print(rec.get("node"))
print(rec.get("train_elapsed_seconds"))
PYEOF
)
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(90): the head could NOT be resolved from $FT_RUN_JSON (rc=$RC). Nothing is built." >&2; exit 90; }
HEAD_CKPT=$(printf '%s\n' "$HEAD_READ" | sed -n 1p)
HEAD_RUNID=$(printf '%s\n' "$HEAD_READ" | sed -n 2p)
HEAD_FTJOB=$(printf '%s\n' "$HEAD_READ" | sed -n 3p)
HEAD_NODE=$(printf '%s\n' "$HEAD_READ" | sed -n 4p)
HEAD_ELAPSED=$(printf '%s\n' "$HEAD_READ" | sed -n 5p)
echo "  head resolved: run_id=$HEAD_RUNID ft_job=$HEAD_FTJOB node=$HEAD_NODE elapsed_s=$HEAD_ELAPSED"
echo "  best.ckpt    : $HEAD_CKPT"

# The collapse record, belt and braces BEHIND the afterok edge. Print which one actually gated.
GATED_BY="ft_run_record(certification_failures==[])"
if [ -f "$FT_COLLAPSE_JSON" ]; then
    python3 - "$FT_COLLAPSE_JSON" <<'PYEOF'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    d = json.load(fh)
verdict = str(d.get("verdict") or d.get("status") or "").upper()
rc = d.get("rc")
bad = ("COLLAPS" in verdict) or ("FAIL" in verdict) or (rc == 1)
sys.stderr.write("  collapse record verdict=%r rc=%r\n" % (d.get("verdict") or d.get("status"), rc))
sys.exit(1 if bad else 0)
PYEOF
    RC=$?
    if [ "$RC" -ne 0 ]; then
        echo "FATAL(90): the finetune's own collapse check reports a COLLAPSED head" >&2
        echo "           ($FT_COLLAPSE_JSON). The checkpoint is kept, but it must not be packaged" >&2
        echo "           into a container without an explicit owner decision." >&2
        exit 90
    fi
    GATED_BY="$GATED_BY + collapse_record(not a collapse)"
else
    echo "  note: no collapse record at $FT_COLLAPSE_JSON; the afterok edge and the run record's"
    echo "        certification_functions are what gated this build. Recorded, not silently skipped."
fi
echo "  GATED BY: $GATED_BY"

# ---------------------------------------------------------------------------
echo
echo "### (iii) og_refuse_collision -- the output name is not a shipped Methods artifact ###"
og_refuse_collision "$OUT_DIR" "$SIF_NAME"

echo
echo "### (iv) Methods-intactness receipt, BEFORE (hashes ~54 GB) ###"
og_assert_methods_intact before
sha256sum "$R"/containers/*.sif > "$D/t124_sif_before_$JID.txt"
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(94): cannot hash containers/*.sif" >&2; exit 94; }
cat "$D/t124_sif_before_$JID.txt"

# ---------------------------------------------------------------------------
echo
echo "### (v) base + overlay provenance (BOTH READ ONLY -- neither is rebuilt here) ###"
GOT_BASE=$(sha256sum "$BASE"); GOT_BASE=${GOT_BASE%% *}
BASE_SIZE=$(stat -L -c %s "$BASE")
echo "  base    = $BASE  size=$BASE_SIZE  sha256=$GOT_BASE"
[ "$GOT_BASE" = "$BASE_SHA" ] || {
    echo "FATAL(97): base sha256 $GOT_BASE != pinned $BASE_SHA. TEN built artifacts assert this" >&2
    echo "           digest, SIX of them already uploaded to TOTAL=1 Open TEST queues. REFUSING." >&2
    exit 97; }
GOT_OVL=$(sha256sum "$OVERLAY_SIF"); GOT_OVL=${GOT_OVL%% *}
OVL_SIZE=$(stat -L -c %s "$OVERLAY_SIF")
echo "  overlay = $OVERLAY_SIF  size=$OVL_SIZE  sha256=$GOT_OVL"
[ "$GOT_OVL" = "$OVERLAY_SHA" ] || {
    echo "FATAL(97): overlay sha256 $GOT_OVL != $OVERLAY_SHA. This is the SAME timm/safetensors" >&2
    echo "           layer all four existing Phase-21 primus images were built from; a different" >&2
    echo "           one would break the claim that they all share one byte-identical layer." >&2
    exit 97; }
[ "$OVL_SIZE" = "$OVERLAY_SIZE_EXPECT" ] || { echo "FATAL(97): overlay size $OVL_SIZE != $OVERLAY_SIZE_EXPECT" >&2; exit 97; }
echo "  -- overlay smoke: the pinned timm/safetensors versions and the primus import --"
apptainer exec "$OVERLAY_SIF" python3 -c "import timm, safetensors, importlib.metadata as m; assert timm.__version__=='1.0.14', timm.__version__; assert safetensors.__version__=='0.7.0', safetensors.__version__; import asparagus.modules.networks.primus as p; assert hasattr(p,'primus_m_clsreg') and hasattr(p,'primus_m'); print('overlay ok: timm', m.version('timm'), 'safetensors', m.version('safetensors'))" > "$D/t124_overlay_smoke_$JID.log" 2>&1
RC_OVL=$?
cat "$D/t124_overlay_smoke_$JID.log"
[ "$RC_OVL" -eq 0 ] || { echo "FATAL(95): the overlay smoke FAILED (rc=$RC_OVL)" >&2; exit 95; }

# ---------------------------------------------------------------------------
echo
echo "### (vi) stage the FIVE /app files ###"
rm -rf "$B"
mkdir -p "$B" "$G"
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(94): cannot create $B / $G (rc=$RC)" >&2; exit 94; }
# Each cp is its OWN statement with the rc read on the NEXT line. Never `cp ... || {...}`: the
# guard form hides which copy failed behind a compound status.
cp "$WRAPPER_SRC" "$B/predict.py"
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(94): cannot stage $WRAPPER_SRC -> predict.py (rc=$RC)" >&2; exit 94; }
cp "$R/containers/predict_base.py" "$B/predict_base.py"
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(94): cannot stage predict_base.py (rc=$RC)" >&2; exit 94; }
cp "$GATE_SRC" "$B/p21_gate_t124.py"
RC=$?
# `if`, not the `||` short form, purely so this line carries no pipe character: the acceptance
# check for "no gate invocation is ever run through a pipeline" is a mechanical grep, and a
# mechanical check that cannot be satisfied without ambiguity is worse than no check.
if [ "$RC" -ne 0 ]; then
    echo "FATAL(94): cannot stage the in-container gate into the build context (rc=$RC)" >&2
    exit 94
fi
cp "$SPEC" "$B/p21_t124_taskspec.json"
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(94): cannot stage the task spec (rc=$RC)" >&2; exit 94; }
cp "$HEAD_CKPT" "$B/model.ckpt"
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(94): cannot stage the head $HEAD_CKPT -> model.ckpt (rc=$RC)" >&2; exit 94; }

STAGED_LIST="predict.py predict_base.py p21_gate_t124.py p21_t124_taskspec.json model.ckpt"

# The staged head must NOT be the pretrain stem, and must not be a forbidden digest. This is the
# same question p21_head_provenance_gate.py's C6 asks of the BAKED bytes; asking it of the STAGED
# bytes first means a wrong file never reaches a squashfs at all.
STAGED_HEAD_SHA=$(sha256sum "$B/model.ckpt"); STAGED_HEAD_SHA=${STAGED_HEAD_SHA%% *}
STAGED_HEAD_SIZE=$(stat -L -c %s "$B/model.ckpt")
echo "  staged head: size=$STAGED_HEAD_SIZE sha256=$STAGED_HEAD_SHA"
if [ "$STAGED_HEAD_SHA" = "$STEM_SHA" ]; then
    echo "FATAL(90): the staged model.ckpt IS the primus PRETRAIN stem $STEM_RUNID, not a" >&2
    echo "           FINETUNED head. Every other provenance check would pass on such an image." >&2
    exit 90
fi
og_refuse_v3_digest "$B/model.ckpt"
og_refuse_forbidden_digest "$B/model.ckpt"

: > "$G/staged_digests.txt"
for f in $STAGED_LIST; do
    h=$(sha256sum "$B/$f"); h=${h%% *}
    printf '%s  /app/%s\n' "$h" "$f" >> "$G/staged_digests.txt"
    echo "  staged /app/$f  $h"
done
N_STAGED=$(wc -l < "$G/staged_digests.txt" | tr -d ' ')
[ "$N_STAGED" -eq "$N_APP_FILES_EXPECT" ] || { echo "FATAL(94): staged $N_STAGED files, expected exactly $N_APP_FILES_EXPECT" >&2; exit 94; }

# ---------------------------------------------------------------------------
echo
echo "### (vii) write the per-task definition file and run the three definition guards ###"
{
    echo "Bootstrap: localimage"
    echo "From: $OVERLAY_SIF"
    echo ""
    echo "%files"
    for f in $STAGED_LIST; do
        printf '    %s        /app/%s\n' "$f" "$f"
    done
    echo ""
    echo "%runscript"
    echo '    exec python /app/predict.py "$@"'
    echo ""
    echo "%labels"
    echo "    Task ${TASKKEY}-open-primus-finetuned-head"
    echo "    Track Open"
    echo "    Stage VAL-read-only-every-TEST-quota-consumed-on-both-tracks"
    echo "    Dataset $P21T_DATASET"
    echo "    StemRunId $STEM_RUNID"
    echo "    StemSha256 $STEM_SHA"
    echo "    HeadRunId $HEAD_RUNID"
    echo "    HeadFinetuneJobId $HEAD_FTJOB"
    echo "    HeadSha256 $STAGED_HEAD_SHA"
    echo "    Selector best.ckpt"
    echo "    Network ${P21T_NET_FN}-in${P21T_IN_CH}-out${P21T_OUT_CH}-latefusion${P21T_LATE_FUSION}-160cube-${P21T_TOKENS}tokens"
    echo "    BaseSha256 $BASE_SHA"
    echo "    OverlaySha256 $OVERLAY_SHA"
    echo "    Architecture amd64"
    echo "    Phase 21-f0z"
} > "$DEF"
cat "$DEF"
assert_one_account "$DEF"
refuse_indented_percent "$DEF"
refuse_bind_shadowed_files_dest "$DEF"
N_RUN=$(grep -c '^%runscript' "$DEF")
[ "$N_RUN" -eq 1 ] || { echo "FATAL(94): the definition declares $N_RUN runscript sections, expected exactly 1" >&2; exit 94; }
parse_test_def "$DEF"

# ---------------------------------------------------------------------------
echo
echo "### (viii) build ###"
rm -f "$SIF"
echo "  BUILD COMMAND: apptainer build --fakeroot --arch amd64 $SIF $DEF"
# --arch amd64 is NOT optional and is NOT auto-caught by the official validator's own
# corruptions.txt: a Mac/arch mismatch produces an image that fails only on the organizers' side.
( cd "$B" && apptainer build --fakeroot --arch amd64 "$SIF" "$DEF" ) > "$D/t124_build_${TASKKEY}_$JID.log" 2>&1
RC_BUILD=$?
tail -25 "$D/t124_build_${TASKKEY}_$JID.log"
echo "  build rc=$RC_BUILD"
[ "$RC_BUILD" -eq 0 ] || { echo "FATAL(97): the $TASKKEY image build FAILED -- see $D/t124_build_${TASKKEY}_$JID.log" >&2; exit 97; }
[ -f "$SIF" ] || { echo "FATAL(97): the build returned 0 but produced NO image at $SIF (rc 0 is not evidence of output)" >&2; exit 97; }
SIF_SHA=$(sha256sum "$SIF"); SIF_SHA=${SIF_SHA%% *}
SIF_SIZE=$(stat -L -c %s "$SIF")
SIF_BUILT_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
SIF_ARCH=$(apptainer exec "$SIF" uname -m)
echo "  built: size=$SIF_SIZE  sha256=$SIF_SHA  utc=$SIF_BUILT_UTC  uname -m inside=$SIF_ARCH"
[ "$SIF_ARCH" = "x86_64" ] || { echo "FATAL(97): uname -m inside the image is '$SIF_ARCH', expected x86_64" >&2; exit 97; }

# ---------------------------------------------------------------------------
echo
echo "### (ix) HARD GATE G-prov -- every baked /app file is byte-identical to what was staged ###"
GPROV_BAD=0
: > "$G/baked_digests.txt"
while read -r want appfile; do
    got=$(apptainer exec "$SIF" sha256sum "$appfile")
    rc=$?
    got=${got%% *}
    if [ "$rc" -ne 0 ] || [ -z "$got" ]; then
        echo "FATAL(96): could not hash $appfile inside the image (rc=$rc)" >&2
        GPROV_BAD=1
        continue
    fi
    printf '%s  %s\n' "$got" "$appfile" >> "$G/baked_digests.txt"
    if [ "$got" = "$want" ]; then
        echo "  OK   $appfile  $got"
    else
        echo "FATAL(96): baked $appfile is $got but the staged bytes were $want" >&2
        GPROV_BAD=1
    fi
done < "$G/staged_digests.txt"
[ "$GPROV_BAD" -eq 0 ] || exit 96
N_BAKED=$(wc -l < "$G/baked_digests.txt" | tr -d ' ')
[ "$N_BAKED" -eq "$N_STAGED" ] || { echo "FATAL(96): G-prov measured $N_BAKED of $N_STAGED baked /app files" >&2; exit 96; }
[ "$N_BAKED" -eq "$N_APP_FILES_EXPECT" ] || { echo "FATAL(96): $N_BAKED baked /app files, expected exactly $N_APP_FILES_EXPECT" >&2; exit 96; }
echo "  G-prov PASSED -- all $N_BAKED baked /app files carry exactly the staged bytes."

# ---------------------------------------------------------------------------
echo
echo "### (x) HARD GATE import smoke INSIDE the built image ###"
# Cheap, and run BEFORE the expensive gates so a broken image fails in seconds rather than after
# a squashfs-wide hash.
apptainer exec "$SIF" python3 -c "
import sys
sys.path.insert(0, '/app')
import timm, safetensors
import predict as w
import predict_base as pb
print('timm', timm.__version__, 'safetensors', safetensors.__version__)
print('wrapper', w.__name__, w.__file__)
print('VIT_TARGET', w.VIT_TARGET, 'patch_embed', w.VIT_PATCH_EMBED_SIZE, 'tokens', w.VIT_EXPECTED_TOKENS)
print('tensors', w.VIT_EXPECTED_TENSORS, 'in/out', w.IN_CHANNELS, w.OUT_CHANNELS, 'late_fusion', w.LATE_FUSION)
print('TARGET_SPACING', w.TARGET_SPACING)
print('CKPT', w.CKPT)
print('predict_base T4_TRAINED_SPACING', pb.T4_TRAINED_SPACING, 'SEG_PATCH', pb.SEG_PATCH)
print('has load_primus_asserted', callable(getattr(w, 'load_primus_asserted', None)))
" > "$G/import_smoke.log" 2>&1
RC_IMPORT=$?
cat "$G/import_smoke.log"
echo "  import smoke rc=$RC_IMPORT"
[ "$RC_IMPORT" -eq 0 ] || { echo "FATAL(93): the import smoke test FAILED inside the built $TASKKEY image" >&2; exit 93; }

# ---------------------------------------------------------------------------
echo
echo "### (xi) HARD GATE the in-container eva gate, synthetic path, CPU ###"
# stdout is a single JSON object and nothing else, so a plain > redirect yields parseable output
# AND preserves $?. NEVER a tee, NEVER a grep: a pipeline's status is the LAST command's, which
# once swallowed job 2011346's failure into an "ALL GATES PASSED".
apptainer exec "$SIF" python3 /app/p21_gate_t124.py --task "$TASKKEY" --synthetic --device cpu > "$G/gate_synthetic.json" 2> "$G/gate_synthetic.err"
RC_GATE=$?
cat "$G/gate_synthetic.err"
echo "  in-container gate rc=$RC_GATE"
if [ "$RC_GATE" -ne 0 ]; then
    echo "FATAL: the in-container gate FAILED for $TASKKEY with rc=$RC_GATE. Propagating it." >&2
    echo "       72 geometry (a 128-cube, a t2 conform, or a wrong token count)" >&2
    echo "       73 the strict 376/384 full-load" >&2
    echo "       74 THE eva POSITIVE CONTROL did not fire => the transformer is not in the graph" >&2
    echo "       75 the negative control did not read zero => THE WHOLE GATE IS VOID" >&2
    echo "       77 the baked checkpoint is a PRETRAIN stem, or carries no epoch/global_step" >&2
    echo "       78 the wrapper's BAKED constants disagree with the STAGED spec" >&2
    echo "       79 the gate's own selftest failed, so it computed NO verdict" >&2
    echo "       DO NOT LOOSEN ANY OF THESE." >&2
    head -80 "$G/gate_synthetic.json" >&2
    exit "$RC_GATE"
fi
python3 - "$G/gate_synthetic.json" "$TASKKEY" "$P21T_NSD" "$P21T_TOKENS" "$P21T_NEGCTL_KIND" <<'PYEOF'
import json
import sys

path, task, nsd, tokens, negctl = sys.argv[1:6]
nsd = int(nsd)
tokens = int(tokens)
with open(path, encoding="utf-8") as fh:
    d = json.load(fh)
bad = []
if d.get("verdict") != "PASS":
    bad.append("verdict is %r, expected PASS (failure: %r)" % (d.get("verdict"), d.get("failure")))
if d.get("task") != task:
    bad.append("the gate ran for task %r but this build is %r" % (d.get("task"), task))
if d.get("spec_agreement") != "ok":
    bad.append("spec_agreement is %r -- the wrapper's baked constants disagree with the staged "
               "spec" % (d.get("spec_agreement"),))
calls = d.get("eva_hook_calls")
if not isinstance(calls, int) or isinstance(calls, bool) or calls < 1:
    bad.append("eva_hook_calls is %r, required >= 1. This is the ONLY instrument that can see a "
               "backbone missing from the forward graph." % (calls,))
if d.get("token_count") != tokens:
    bad.append("token_count is %r, required exactly %d = (160/8)^3" % (d.get("token_count"), tokens))
if d.get("negative_control_calls") != 0:
    bad.append("negative_control_calls is %r, required exactly 0 -- without a zero reading the "
               "positive control is a decoration, not a gate" % (d.get("negative_control_calls"),))
if d.get("negative_control_kind") != negctl:
    bad.append("negative_control_kind is %r, expected %r" % (d.get("negative_control_kind"), negctl))
if task == "t1" and not (isinstance(d.get("negative_control_shape_bad"), int)
                         and d["negative_control_shape_bad"] > 0):
    bad.append("the t1 late_fusion=False twin reported negative_control_shape_bad=%r, required "
               "> 0 at input_channels=3" % (d.get("negative_control_shape_bad"),))
# THE STRICT-LOAD CONTRACT, asserted here on the values that carry defect information:
#   matched == own == nsd and shape_bad == 0.
# `n_state_dict` is the CHECKPOINT's own cleaned tensor count, which is a DIFFERENT quantity from
# the constructed net's -- a Lightning checkpoint may legitimately carry extra non-net keys (loss
# or torchmetric state) that clean to names absent from the net, so requiring EQUALITY there could
# refuse a perfectly correct head for a value that carries no defect information. It is therefore
# asserted as a FLOOR (>= nsd, since fewer cleaned tensors than the net has cannot have filled it)
# and RECORDED in full. A checkpoint with fewer is a real defect; one with more is ordinary.
for field, want in (("matched", nsd), ("own", nsd)):
    if d.get(field) != want:
        bad.append("%s is %r, required %d/%d" % (field, d.get(field), want, nsd))
if d.get("shape_bad") != 0:
    bad.append("shape_bad is %r, required 0" % (d.get("shape_bad"),))
n_sd = d.get("n_state_dict")
if not isinstance(n_sd, int) or isinstance(n_sd, bool) or n_sd < nsd:
    bad.append("n_state_dict (the CHECKPOINT's own cleaned tensor count) is %r, required at least "
               "the net's %d -- fewer cannot have fully loaded it" % (n_sd, nsd))
if d.get("epoch") is None or d.get("global_step") is None:
    bad.append("the baked checkpoint reports epoch=%r global_step=%r; both are required, because "
               "they are the ONLY discriminators between best.ckpt and last.ckpt (the files are "
               "byte-size identical)" % (d.get("epoch"), d.get("global_step")))
if bad:
    sys.stderr.write("IN-CONTAINER GATE JSON ASSERTION FAILED:\n  " + "\n  ".join(bad) + "\n")
    sys.exit(1)
print("  gate JSON OK: eva_hook_calls=%s token_count=%s negative_control_calls=%s (%s) "
      "matched=%s/%s shape_bad=%s n_state_dict=%s epoch=%s global_step=%s"
      % (d["eva_hook_calls"], d["token_count"], d["negative_control_calls"],
         d["negative_control_kind"], d["matched"], d["own"], d["shape_bad"],
         d["n_state_dict"], d["epoch"], d["global_step"]))
PYEOF
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(99): the in-container gate returned rc 0 but its JSON does not satisfy the required values" >&2; exit 99; }

# ---------------------------------------------------------------------------
echo
echo "### (xii) HARD GATE the NEGATIVE-CONTROL DEMONSTRATION, as its own invocation ###"
# Its purpose is to put proof that this gate CAN read zero -- and therefore CAN fail -- into the
# build log itself, rather than asking a reader to take the combined run's word for it.
apptainer exec "$SIF" python3 /app/p21_gate_t124.py --task "$TASKKEY" --negative-control-only --synthetic --device cpu > "$G/gate_negctl.json" 2> "$G/gate_negctl.err"
RC_NEG=$?
cat "$G/gate_negctl.err"
echo "  negative-control demonstration rc=$RC_NEG"
if [ "$RC_NEG" -ne 0 ]; then
    echo "FATAL: the negative-control demonstration FAILED for $TASKKEY with rc=$RC_NEG." >&2
    echo "       rc 75 means the hook did NOT read zero on the control, which VOIDS the positive" >&2
    echo "       control too. Re-derive the gate before trusting anything else in this log." >&2
    exit "$RC_NEG"
fi
python3 - "$G/gate_negctl.json" "$TASKKEY" "$P21T_NEGCTL_KIND" <<'PYEOF'
import json
import sys

path, task, negctl = sys.argv[1:4]
with open(path, encoding="utf-8") as fh:
    d = json.load(fh)
bad = []
if d.get("verdict") != "PASS":
    bad.append("verdict is %r" % (d.get("verdict"),))
if d.get("negative_control_only") is not True:
    bad.append("negative_control_only is %r" % (d.get("negative_control_only"),))
if d.get("negative_control_calls") != 0:
    bad.append("negative_control_calls is %r, required exactly 0" % (d.get("negative_control_calls"),))
if d.get("negative_control_kind") != negctl:
    bad.append("negative_control_kind is %r, expected %r" % (d.get("negative_control_kind"), negctl))
if (d.get("checks") or {}).get("5_eva_negative_control") != "ok":
    bad.append("checks.5_eva_negative_control is %r"
               % ((d.get("checks") or {}).get("5_eva_negative_control"),))
note = d.get("negative_control_honest_note") or ""
if negctl == "counter_liveness" and "NOT A DEFECT-MODE CONTROL" not in note:
    bad.append("the counter-liveness reading does not carry its honesty note verbatim, so nothing "
               "stops it being quoted as a defect-mode control later")
if negctl == "defect_mode" and "DEFECT-MODE CONTROL" not in note:
    bad.append("the defect-mode reading does not carry its note")
if bad:
    sys.stderr.write("NEGATIVE-CONTROL JSON ASSERTION FAILED:\n  " + "\n  ".join(bad) + "\n")
    sys.exit(1)
print("  DEMONSTRATED (%s): the eva hook fired %s times on the control, so it CAN read zero and "
      "check 4 is a gate rather than a decoration." % (d["negative_control_kind"],
                                                      d["negative_control_calls"]))
print("  honesty note carried: %s..." % note[:120])
PYEOF
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(99): the negative-control demonstration returned rc 0 but its JSON does not satisfy the required values" >&2; exit 99; }

# ---------------------------------------------------------------------------
echo
echo "### (xiii) HARD GATE the head provenance gate ###"
python3 "$PROV_GATE" --sif "$SIF" --pins "$HEAD_PINS" --task "$TASKKEY" --staged-dir "$B" --out "$G/head_provenance.json"
RC_PROV=$?
echo "  head provenance gate rc=$RC_PROV"
if [ "$RC_PROV" -ne 0 ]; then
    echo "FATAL: the head provenance gate REFUSED $TASKKEY with rc=$RC_PROV. Propagating." >&2
    echo "       61 C1 the baked head is not the one the record measured" >&2
    echo "       62 C2 wrong /app checkpoint-sized file count" >&2
    echo "       63 C3 A FORBIDDEN STEM DIGEST IS PRESENT (disqualification-level)" >&2
    echo "       64 C4 the head-pin record was rejected" >&2
    echo "       65 C5 staged does not equal baked" >&2
    echo "       66 C6 the PRETRAIN STEM was baked where the FINETUNED head belongs" >&2
    echo "       67 measurement failure (never a pass)" >&2
    echo "       68 the gate's own selftest failed, so it computed NO verdict at all" >&2
    echo "       NOTE: on the FIRST build for a task the record does not yet contain this task's" >&2
    echo "       entry, so C4 fires by design; step (xiv) writes it and this gate is re-run." >&2
    if [ "$RC_PROV" -ne 64 ]; then
        exit "$RC_PROV"
    fi
    echo "  rc 64 on the first pass is expected: the record has no entry for $TASKKEY yet." >&2
    echo "  Continuing to step (xiv), which WRITES it, and then re-running this gate." >&2
fi

# ---------------------------------------------------------------------------
echo
echo "### (xiv) WRITE the head-pin record FROM MEASURED VALUES (merging, never truncating) ###"
P21_TASK="$TASKKEY" P21_FT_JOB="$FT_JOBID" P21_FT_REC="$FT_RUN_JSON" P21_RUNID="$HEAD_RUNID" \
P21_SRC_CKPT="$HEAD_CKPT" P21_HEAD_SHA="$STAGED_HEAD_SHA" P21_HEAD_SIZE="$STAGED_HEAD_SIZE" \
P21_GATE_JSON="$G/gate_synthetic.json" P21_STEM="$STEM_RUNID" P21_STEM_SHA="$GOT_STEM" \
P21_NSD="$P21T_NSD" P21_SIF_NAME="$SIF_NAME" P21_SIF_SHA="$SIF_SHA" P21_SIF_SIZE="$SIF_SIZE" \
P21_STAGED="$G/staged_digests.txt" P21_BAKED="$G/baked_digests.txt" P21_BUILD_JOB="$JID" \
P21_OUT="$HEAD_PINS" \
python3 <<'PYEOF'
import json
import os
import sys
from datetime import datetime, timezone

E = os.environ


def need(key):
    value = E.get(key)
    if value is None or value == "":
        sys.stderr.write("missing measured value %s\n" % key)
        sys.exit(1)
    return value


def digests(path):
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                dig, app = line.split(None, 1)
                out[app.strip()] = dig
    return out


staged, baked = digests(need("P21_STAGED")), digests(need("P21_BAKED"))
if set(staged) != set(baked):
    sys.stderr.write("the staged and baked file SETS differ at record time\n")
    sys.exit(1)
app_files = [{"app_path": p, "staged_sha256": staged[p], "baked_sha256": baked[p],
              "baked_equals_staged": staged[p] == baked[p]} for p in sorted(staged)]
if not all(f["baked_equals_staged"] for f in app_files):
    sys.stderr.write("a baked digest disagrees with its staged digest at record time\n")
    sys.exit(1)

with open(need("P21_GATE_JSON"), encoding="utf-8") as fh:
    gate = json.load(fh)

task = need("P21_TASK")
out_path = need("P21_OUT")

entry = {
    "ft_job_id": int(need("P21_FT_JOB")),
    "ft_run_record_path": need("P21_FT_REC"),
    "run_id": int(need("P21_RUNID")),
    "source_best_ckpt": need("P21_SRC_CKPT"),
    "selector": "best.ckpt",
    "head_sha256": need("P21_HEAD_SHA"),
    "head_size_bytes": int(need("P21_HEAD_SIZE")),
    "head_epoch": gate.get("epoch"),
    "head_global_step": gate.get("global_step"),
    "head_n_state_dict": gate.get("n_state_dict"),
    "stem": need("P21_STEM"),
    "stem_sha256": need("P21_STEM_SHA"),
    "n_state_dict_expected": int(need("P21_NSD")),
    "sif_name": need("P21_SIF_NAME"),
    "sif_sha256": need("P21_SIF_SHA"),
    "sif_size_bytes": int(need("P21_SIF_SIZE")),
    "baked_app_files": app_files,
    "n_app_files": len(app_files),
    "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "build_job_id": need("P21_BUILD_JOB"),
    "pin_provenance": ("PIN-ON-FIRST-OBSERVATION, stated plainly: this digest was MEASURED by the "
                       "build that staged it, not pre-committed. What compensates is the finetune "
                       "wrapper's own-run certification (it exits 44/45 rather than produce an "
                       "uncertified head), the afterok edge, and G-prov + C5 measuring "
                       "baked-equals-staged twice, once inside the build and once outside it. "
                       "The thing that IS pre-committed is the READING RULE, in "
                       "docs/p21_prereg_vit_grid_derivation_20260819.md."),
}

# MERGE, never truncate: three independent build jobs each add their own key, and a lost update
# would silently delete a sibling's provenance.
record = {"schema": "p21_vit_t124_head_pins/1", "tasks": {}}
if os.path.isfile(out_path):
    try:
        with open(out_path, encoding="utf-8") as fh:
            existing = json.load(fh)
        if isinstance(existing, dict) and isinstance(existing.get("tasks"), dict):
            record["tasks"].update(existing["tasks"])
            for key, value in existing.items():
                if key not in ("schema", "tasks"):
                    record[key] = value
        else:
            sys.stderr.write("existing %s is not a {schema, tasks} object; REFUSING to overwrite "
                             "it rather than risk losing a sibling build's provenance\n" % out_path)
            sys.exit(1)
    except Exception as exc:
        sys.stderr.write("existing %s does not parse (%s: %s); REFUSING to overwrite it\n"
                         % (out_path, type(exc).__name__, exc))
        sys.exit(1)

before_keys = sorted(record["tasks"])
record["tasks"][task] = entry
record["written_by"] = ("cluster/slurm/build_t124_vit.slurm step (xiv), from MEASURED values -- "
                        "never scraped from the job log")
record["plan"] = "quick/260819-f0z"
record["uploaded"] = False
record["attempts_consumed"] = 0

with open(out_path, "w") as fh:
    json.dump(record, fh, indent=1, sort_keys=True)
    fh.write("\n")

# Re-read and re-parse: a write that silently dropped a key must not read as a success.
with open(out_path, encoding="utf-8") as fh:
    reread = json.load(fh)
after_keys = sorted((reread.get("tasks") or {}))
missing = [k for k in before_keys if k not in after_keys]
if missing:
    sys.stderr.write("the MERGE DROPPED task key(s) %r -- a lost update would delete a sibling "
                     "build's provenance\n" % (missing,))
    sys.exit(1)
if task not in after_keys:
    sys.stderr.write("the merge did not persist this build's own task key %r\n" % task)
    sys.exit(1)
if reread["tasks"][task]["head_sha256"] != entry["head_sha256"]:
    sys.stderr.write("the re-read record's head_sha256 differs from what was written\n")
    sys.exit(1)
print("  wrote %s  tasks now: %s" % (out_path, ", ".join(after_keys)))
print("  %s: head %s (%d B) epoch=%s global_step=%s run_id=%s ft_job=%s"
      % (task, entry["head_sha256"], entry["head_size_bytes"], entry["head_epoch"],
         entry["head_global_step"], entry["run_id"], entry["ft_job_id"]))
PYEOF
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(99): could not write or re-parse the head-pin record $HEAD_PINS" >&2; exit 99; }

echo
echo "### (xiii-bis) RE-RUN the head provenance gate, now that the record exists ###"
python3 "$PROV_GATE" --sif "$SIF" --pins "$HEAD_PINS" --task "$TASKKEY" --staged-dir "$B" --out "$G/head_provenance.json"
RC_PROV=$?
echo "  head provenance gate rc=$RC_PROV (this is the binding reading)"
[ "$RC_PROV" -eq 0 ] || { echo "FATAL: the head provenance gate REFUSED $TASKKEY with rc=$RC_PROV after the record was written. Propagating." >&2; exit "$RC_PROV"; }

# ---------------------------------------------------------------------------
echo
echo "### (xv) invariant guard -- containers/*.sif sha256 AFTER, and the intactness receipt ###"
sha256sum "$R"/containers/*.sif > "$D/t124_sif_after_$JID.txt"
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(94): cannot hash containers/*.sif" >&2; exit 94; }
diff -u "$D/t124_sif_before_$JID.txt" "$D/t124_sif_after_$JID.txt"
RC_DIFF=$?
if [ "$RC_DIFF" -ne 0 ]; then
    echo "FATAL(98): a containers/*.sif CHANGED during this job. EMERGENCY -- stop and reconcile" >&2
    echo "           against cluster/open_track/methods_artifact_pins.json before anything else." >&2
    exit 98
fi
echo "  containers/*.sif unchanged."
og_assert_methods_intact after

# ---------------------------------------------------------------------------
echo
echo "### (xvi) write the build-result record FROM MEASURED VALUES ###"
RESULT_JSON="$RESULT_DIR/p21_build_result_${TASKKEY}vit.json"
P21_TASK="$TASKKEY" P21_SIF="$SIF" P21_SIF_NAME="$SIF_NAME" P21_SIF_SHA="$SIF_SHA" \
P21_SIF_SIZE="$SIF_SIZE" P21_SIF_BUILT="$SIF_BUILT_UTC" P21_SIF_ARCH="$SIF_ARCH" \
P21_BASE="$BASE" P21_BASE_SHA="$GOT_BASE" P21_OVERLAY="$OVERLAY_SIF" P21_OVERLAY_SHA="$GOT_OVL" \
P21_STEM="$STEM_RUNID" P21_STEM_SHA="$GOT_STEM" P21_STEM_PATH="$STEM_PATH" \
P21_HEAD_CKPT="$HEAD_CKPT" P21_HEAD_SHA="$STAGED_HEAD_SHA" P21_HEAD_SIZE="$STAGED_HEAD_SIZE" \
P21_RUNID="$HEAD_RUNID" P21_FT_JOB="$FT_JOBID" P21_FT_REC="$FT_RUN_JSON" P21_GATED_BY="$GATED_BY" \
P21_DATASET="$P21T_DATASET" P21_WRAPPER="$P21T_WRAPPER" P21_VAL_TASK="$P21T_VAL_TASK" \
P21_NEGCTL="$P21T_NEGCTL_KIND" P21_NSD="$P21T_NSD" P21_SPEC_FILE="$SPEC" \
P21_CTX="$B" P21_DEF="$DEF" P21_JOB="$JID" P21_HOST="$(hostname)" \
P21_GATE_JSON="$G/gate_synthetic.json" P21_NEG_JSON="$G/gate_negctl.json" \
P21_PROV_JSON="$G/head_provenance.json" P21_STAGED="$G/staged_digests.txt" \
P21_BAKED="$G/baked_digests.txt" P21_HEAD_PINS="$HEAD_PINS" \
P21_RC_BUILD="$RC_BUILD" P21_RC_IMPORT="$RC_IMPORT" P21_RC_GATE="$RC_GATE" \
P21_RC_NEG="$RC_NEG" P21_RC_PROV="$RC_PROV" P21_RC_OVL="$RC_OVL" P21_OUT="$RESULT_JSON" \
python3 <<'PYEOF'
import json
import os
import sys
from datetime import datetime, timezone

E = os.environ


def need(key):
    value = E.get(key)
    if value is None or value == "":
        sys.stderr.write("missing measured value %s\n" % key)
        sys.exit(1)
    return value


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


gate = load(need("P21_GATE_JSON"))
neg = load(need("P21_NEG_JSON"))
prov = load(need("P21_PROV_JSON"))


def digests(path):
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                dig, app = line.split(None, 1)
                out[app.strip()] = dig
    return out


staged, baked = digests(need("P21_STAGED")), digests(need("P21_BAKED"))
app_files = [{"app_path": p, "staged_sha256": staged[p], "baked_sha256": baked.get(p),
              "baked_equals_staged": staged[p] == baked.get(p)} for p in sorted(staged)]

rec = {
    "schema": "p21_build_result_t124/1",
    "phase": "21-vit-hidden-set-read-via-open-track-t3-build-the-first-primus",
    "plan": "quick/260819-f0z (EXTRA-PLAN, owner-directed 2026-08-19)",
    "task": need("P21_TASK"),
    "dataset": need("P21_DATASET"),
    "track": "Open",
    "stage": "VAL read only -- every TEST quota on both tracks is consumed",
    "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "written_by": "cluster/slurm/build_t124_vit.slurm step (xvi), from MEASURED values",
    "slurm_job_id": need("P21_JOB"),
    "hostname": need("P21_HOST"),
    "device": "cpu (this build requests no GPU and needs none)",
    "sif": {"path": need("P21_SIF"), "name": need("P21_SIF_NAME"),
            "sha256": need("P21_SIF_SHA"), "size_bytes": int(need("P21_SIF_SIZE")),
            "built_utc": need("P21_SIF_BUILT"), "uname_m_inside": need("P21_SIF_ARCH"),
            "def_file": need("P21_DEF"), "build_context": need("P21_CTX"),
            "arch_flag_on_build": "--arch amd64", "fakeroot_flag_on_build": "--fakeroot"},
    "lineage": {
        "base": need("P21_BASE"), "base_sha256": need("P21_BASE_SHA"),
        "overlay": need("P21_OVERLAY"), "overlay_sha256": need("P21_OVERLAY_SHA"),
        "overlay_note": ("the SAME timm/safetensors layer all four existing Phase-21 primus "
                         "images were built from; REUSED, never rebuilt, and no package install "
                         "ran in this job"),
        "stem_run_id": need("P21_STEM"), "stem_sha256": need("P21_STEM_SHA"),
        "stem_path": need("P21_STEM_PATH"),
        "head_source_best_ckpt": need("P21_HEAD_CKPT"),
        "head_sha256": need("P21_HEAD_SHA"),
        "head_size_bytes": int(need("P21_HEAD_SIZE")),
        "head_run_id": int(need("P21_RUNID")),
        "head_ft_job_id": int(need("P21_FT_JOB")),
        "head_ft_run_record": need("P21_FT_REC"),
        "head_resolution": ("EXACT PATH from THIS finetune's own certified run record; never a "
                            "newest-file search (a global search once printed SUCCESS for one "
                            "arm's seed 0 against a different arm's seed 9)"),
        "head_gated_by": need("P21_GATED_BY"),
    },
    "wrapper": need("P21_WRAPPER"),
    "validator_task": need("P21_VAL_TASK"),
    "spec_file": need("P21_SPEC_FILE"),
    "head_pins_record": need("P21_HEAD_PINS"),
    "app_files": app_files,
    "n_app_files": len(app_files),

    # the field names the gate job and any later reader consume, by these EXACT names
    "eva_hook_calls": gate.get("eva_hook_calls"),
    "token_count": gate.get("token_count"),
    "negative_control_calls": gate.get("negative_control_calls"),
    "negative_control_kind": gate.get("negative_control_kind"),
    "negative_control_honest_note": gate.get("negative_control_honest_note"),
    "negative_control_shape_bad": gate.get("negative_control_shape_bad"),
    "n_state_dict": gate.get("n_state_dict"),
    "n_state_dict_expected": int(need("P21_NSD")),
    "matched": gate.get("matched"),
    "own": gate.get("own"),
    "shape_bad": gate.get("shape_bad"),
    "head_epoch": gate.get("epoch"),
    "head_global_step": gate.get("global_step"),
    "spec_agreement": gate.get("spec_agreement"),
    "gate_verdict": gate.get("verdict"),
    "negative_control_demo_verdict": neg.get("verdict"),

    "v3_digest_hits": prov.get("v3_digest_hits"),
    "cxxmodal_digest_hits": prov.get("cxxmodal_digest_hits"),
    "control_digest_hits": prov.get("control_digest_hits"),
    "n_hashes_searched_for_forbidden": prov.get("n_hashes_searched_for_forbidden"),
    "n_app_checkpoint_sized": prov.get("n_app_checkpoint_sized"),
    "n_files_at_or_above_100MiB": prov.get("n_files_at_or_above_100MiB"),
    "n_files_at_or_above_100MiB_scope_note": prov.get("n_files_at_or_above_100MiB_scope_note"),
    "provenance_verdict": prov.get("verdict"),

    "rc": {"overlay_smoke": int(need("P21_RC_OVL")), "build": int(need("P21_RC_BUILD")),
           "import_smoke": int(need("P21_RC_IMPORT")), "in_container_gate": int(need("P21_RC_GATE")),
           "negative_control_demo": int(need("P21_RC_NEG")),
           "head_provenance": int(need("P21_RC_PROV"))},

    # Explicitly null so no reader can mistake an UNMEASURED value for a nominal one. The GPU gate
    # job (cluster/slurm/p21_vit_gates_t124.slurm) fills these; a null here means it has not run.
    "g_equiv_worst": None,
    "timing_worst_sec": None,
    "validator_rc": None,
    "unmeasured_by_this_job": ["g_equiv_worst", "timing_worst_sec", "validator_rc"],
    "unmeasured_note": ("G-equiv, G-timing and the official validator are GPU/real-case gates and "
                        "belong to cluster/slurm/p21_vit_gates_t124.slurm. They are null here "
                        "BECAUSE THEY WERE NOT MEASURED, not because they passed."),

    "not_submittable_yet": True,
    "attempts_consumed_by_this_plan": 0,
    "uploaded": False,
    "upload_note": ("NOTHING was uploaded by this job. No Synapse call, no evaluation queue, no "
                    "submission record, no credential read. The image is on scratch pending owner "
                    "authorization."),
    "gate_json": gate,
    "negative_control_json": neg,
    "provenance_json": prov,
}

for key in ("eva_hook_calls", "token_count", "negative_control_calls", "gate_verdict",
            "provenance_verdict", "n_state_dict"):
    if rec[key] is None:
        sys.stderr.write("the record's %s is null -- refusing to write an incomplete record\n" % key)
        sys.exit(1)

out_path = need("P21_OUT")
with open(out_path, "w") as fh:
    json.dump(rec, fh, indent=1)
    fh.write("\n")
with open(out_path, encoding="utf-8") as fh:
    json.load(fh)
print("  wrote %s" % out_path)
print("  eva_hook_calls=%s token_count=%s negative_control_calls=%s (%s) matched=%s/%s "
      "v3_hits=%s cx_hits=%s control_hits=%s"
      % (rec["eva_hook_calls"], rec["token_count"], rec["negative_control_calls"],
         rec["negative_control_kind"], rec["matched"], rec["own"], rec["v3_digest_hits"],
         rec["cxxmodal_digest_hits"], rec["control_digest_hits"]))
PYEOF
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(99): could not write or re-parse the build-result record" >&2; exit 99; }
RESULT_SHA=$(sha256sum "$RESULT_JSON"); RESULT_SHA=${RESULT_SHA%% *}

echo
echo "### FINAL"
echo "TASK=$TASKKEY  DATASET=$P21T_DATASET"
echo "SIF=$SIF_NAME  BYTES=$SIF_SIZE  SHA256=$SIF_SHA"
echo "HEAD run_id=$HEAD_RUNID ft_job=$FT_JOBID sha256=$STAGED_HEAD_SHA"
echo "HEAD_PINS=$HEAD_PINS"
echo "RESULT=$RESULT_JSON  RESULT_SHA256=$RESULT_SHA"
date -u +%Y-%m-%dT%H:%M:%SZ
echo "### BUILD + G-prov (5/5 baked == staged) + import smoke + the eva POSITIVE control +"
echo "### the NEGATIVE-CONTROL demonstration + head provenance + both intactness receipts"
echo "### PASSED for $TASKKEY. G-equiv, G-timing and the official validator are NOT measured"
echo "### here and are recorded as null. NOTHING WAS UPLOADED; attempts consumed: 0."
exit 0
