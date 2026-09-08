#!/bin/bash
#SBATCH --job-name=fomo26-p21-build-stem
#SBATCH --partition=cpu
#SBATCH --account=<slurm-account>
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000M
#SBATCH --time=8:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/build-t5-t67-vit-%j.out
# =============================================================================
# build_t5_t67_vit.slurm -- an earlier plan (EXTRA-PLAN, owner-directed).
#
# Build BOTH stem-only primus (ViT) containers in ONE job and run the full gate
# chain on each, END TO END, ON CPU:
#
#   t5   -> $R/p21_build/task5_vit_probe_p21vit733044.sif
#   t67  -> $R/p21_build/task6_vit_p21vit733044.sif
#
# Both names satisfy submit_open.py's _TASK_SIF_PREFIX (:365-368): "task5" for
# t5 and "task6" for t67. Neither collides with an existing artifact name.
#
# WHAT EACH IMAGE SHIPS
#   /app/predict.py             the task wrapper (task5_vit_probe_predict.py or
#                               task67_vit_predict.py)
#   /app/predict_base.py        containers/predict_base.py, UNMODIFIED
#   /app/p21_primus_stem.py     the frozen-stem loader
#   /app/task3_vit_predict.py   the GATED T3 wrapper, UNMODIFIED -- imported by
#                               p21_primus_stem for its four geometry constants,
#                               so the reuse is auditable from G-prov's digests
#   /app/p21_stem_gate.py       the in-container eva positive control
#   /app/model.ckpt             the primus PRETRAIN stem, run_id 733044
#   t5 only:  /app/t5_probe_feed.py  and  /app/t5_probe_head.json
#   t67 only: /app/t67_centring_mean.json
#
# THIS JOB REQUESTS NO GPU AND NEEDS NONE. That is the whole point: T5 and T6+T7
# are the two Phase-21 VAL reads that are pure CPU work, so they land even if the
# GPU queue never frees. Measured: one 160^3 primus forward is 8.20-10.52 s at 8
# CPU threads (542 forwards, jobs 2069066_[0-5]), against a 120 s/case budget.
#
# THE OVERLAY IS REUSED, NOT REBUILT
#   $R/p21_build/fomo26_base_primus.sif already exists (sha256 b8de343f...2122,
#   3534131200 B) and is the EXACT layer the two T3 primus images were built
#   from -- p21_build_result_recon.json records that digest. Reusing it removes
#   a variable rather than saving time: all four Phase-21 primus images then
#   descend from one byte-identical timm/safetensors layer over the digest-pinned
#   base. The base $R/geo_build/fomo26_base_pinned.sif is READ ONLY and is never
#   rebuilt: ten built artifacts assert its digest, six of them already uploaded
#   to TOTAL=1 Open TEST queues.
#
# BILLING
#   --account=<slurm-account>   OWNER DIRECTIVE 2026-08-18; <cluster-user> is RETIRED for this
#                       project. Scratch is billing-independent so the existing
#                       /scratch/<cluster-user>/... paths keep working.
#   NO quality-of-service directive AT ALL: <slurm-account> holds no gpu association and
#                       `normal` schedules a cpu job fine. Naming a service tier
#                       <slurm-account> does not hold makes sbatch reject the job. (The
#                       directive keyword is not spelled out even in this comment.)
#   NO --exclude, and that is DERIVED. Re-derived from live sinfo at
#                       2026-08-19T11:26Z: every schedulable cpu node is healthy
#                       (cpu[053,055-061,063-066,075,077,079] mix/alloc; 062,069,
#                       076,078,080 drain/drng, which SLURM already refuses).
#                       migrate_20260818 has EXECUTED -- n03, h04 and n[06-10] are
#                       gone from sinfo entirely, so naming one makes sbatch
#                       REJECT the job, and a CLI --exclude REPLACES a script
#                       directive rather than merging with it.
#   SIZING: the cpu partition's MaxMemPerCPU is 4000, so the derived floor is
#                       max(cpus_per_task, ceil(mem_MB/4000)) = max(8, 8) = 8. An
#                       oversized --mem inflates that floor and strands the job.
#
# WALLTIME 8 h. Components: 2 squashfs builds (~2 GB each), 2 x ~10 GB provenance
# squashfs reads, T5 equivalence over ALL 48 released subjects at ~12 s each
# (~10 min), T67 equivalence over 8 cases, 5 timing cases per image, two official
# validator runs, and two ~54 GB Methods-intactness hashes. Estimated 1.5-3 h.
#
# ---------------------------------------------------------------------------
# EXIT CODES. In-container and sub-gate codes are PROPAGATED unchanged.
#   0      every gate passed on both tasks and both intactness receipts are clean
#   90     a pin/digest refusal: the staged stem is not the pinned primus stem
#   92     the one-account assertion fired
#   93     the import smoke test inside a BUILT image failed
#   94     missing input / cannot create a working directory / a definition guard
#   96     HARD GATE G-prov: a baked /app file's bytes differ from what we staged
#   97     base or overlay provenance failed, or `apptainer build` returned non-zero
#   98     a containers/*.sif CHANGED. EMERGENCY: reconcile against
#          cluster/open_track/methods_artifact_pins.json before anything else
#   99     a gate returned rc 0 but its own JSON does not satisfy the required
#          values (eva_hook_calls / token_count / negative_control_calls / the
#          equivalence pass flag / timing_worst_sec / validator_rc)
#   89     the OFFICIAL VALIDATOR returned non-zero
#   88     a timing measurement exceeded the 120 s/case budget
#   79..75 propagated from cluster/open_track/open_build_guard.sh
#   61..67, 2 propagated from containers/p21_stem_gate.py (63 = the eva positive
#          control did not fire; 64 = the negative control did not read zero,
#          which VOIDS the whole gate; 66 = a T5 conform leaked in)
#   51..58 propagated from cluster/open_track/p21_stem_provenance_gate.py
#          (53 = a FORBIDDEN stem digest is present; 58 = that gate's own
#          selftest failed, so it computed NO verdict)
#
# NOTHING HERE UPLOADS ANYTHING. No Synapse call, no evaluation queue, no
# submission record. The images are left on scratch pending authorization.
#
# USAGE (defaults are correct; every var is overridable)
#     sbatch cluster/slurm/build_t5_t67_vit.slurm
# =============================================================================
set -uo pipefail
export PYTHONUNBUFFERED=1

R=${R:-/scratch/<cluster-user>/cliu238/fomo26}
OUT_DIR="${OUT_DIR:-$R/p21_build}"
GUARD="${GUARD:-$R/cluster/open_track/open_build_guard.sh}"
PINS="${PINS:-$R/cluster/open_track/p21_vit_head_pins.json}"
BASE="${BASE:-$R/geo_build/fomo26_base_pinned.sif}"
BASE_SHA="${BASE_SHA:-6942dabf7854ce3ce5da0351b78b70410807c37132b0c74f91ed85fa9c010afa}"
OVERLAY_SIF="${OVERLAY_SIF:-$R/p21_build/fomo26_base_primus.sif}"
OVERLAY_SHA="${OVERLAY_SHA:-b8de343fae0f32d8ec775d54686622820723a99126486189538ecd26bb992122}"
OVERLAY_SIZE_EXPECT="${OVERLAY_SIZE_EXPECT:-3534131200}"
PROV_GATE="${PROV_GATE:-$R/cluster/open_track/p21_stem_provenance_gate.py}"
EQUIV="${EQUIV:-$R/cluster/open_track/p21_stem_equiv_compare.py}"
RESULT_DIR="${RESULT_DIR:-$R/cluster/open_track/evidence}"
VDIR="${VDIR:-$R/official_validator}"
STEM_RUNID="${STEM_RUNID:-733044}"
STEM_SHA="${STEM_SHA:-3cdb48376e20f6097eb5a58df31ead06d6f5bef0684420a5a601983ededa7559}"
BUDGET_SEC="${BUDGET_SEC:-120}"
EQUIV_TOL="${EQUIV_TOL:-1e-3}"
N_TIMING="${N_TIMING:-5}"
N_T67_EQUIV="${N_T67_EQUIV:-8}"
T5_RAW="${T5_RAW:-$R/task_raw/Task_5/preprocessed}"
T3_RAW="${T3_RAW:-$R/task_raw/Task_3/Task_3/Task_3/preprocessed}"
EMB_DIR="${EMB_DIR:-$R/p21_t67vit/emb_fp32}"

SIF_T5="task5_vit_probe_p21vit733044.sif"
SIF_T67="task6_vit_p21vit733044.sif"

D="$OUT_DIR"
JID="${SLURM_JOB_ID:-local}"
mkdir -p "$D" "$R/logs" "$RESULT_DIR" || { echo "FATAL(94): cannot create $D" >&2; exit 94; }
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" || { echo "FATAL(94): cannot create apptainer tmp dirs" >&2; exit 94; }

echo "======================================================================"
echo "build_t5_t67_vit.slurm  job=$JID"
hostname
date -u +%Y-%m-%dT%H:%M:%SZ
echo "R=$R  OUT_DIR=$OUT_DIR"
echo "sif names: $SIF_T5  and  $SIF_T67"
echo "stem: run_id=$STEM_RUNID  sha256=$STEM_SHA"
echo "======================================================================"
module purge 2>/dev/null || true
command -v apptainer >/dev/null 2>&1 || { echo "FATAL(94): apptainer not on PATH" >&2; exit 94; }
echo "apptainer: $(command -v apptainer)  $(apptainer --version 2>&1)"
echo "python3   : $(command -v python3)  $(python3 -V 2>&1)"
nproc
df -h /scratch | tail -1

# ---------------------------------------------------------------------------
echo
echo "### (0) source the Open build guard ###"
[ -f "$GUARD" ] || { echo "FATAL(94): open build guard not found: $GUARD" >&2; exit 94; }
# shellcheck disable=SC1090
source "$GUARD"
og_load_pins

for f in "$PINS" "$BASE" "$OVERLAY_SIF" "$PROV_GATE" "$EQUIV" \
         "$R/containers/predict_base.py" "$R/containers/task3_vit_predict.py" \
         "$R/containers/p21_primus_stem.py" "$R/containers/p21_stem_gate.py" \
         "$R/containers/task5_vit_probe_predict.py" "$R/containers/task67_vit_predict.py" \
         "$R/containers/t5_probe_feed.py" \
         "$R/containers/t5_probe_head_p21vit733044.json" \
         "$R/containers/t67_centring_mean_p21vit733044.json"; do
    [ -f "$f" ] || { echo "FATAL(94): required input missing: $f" >&2; exit 94; }
done
for dd in "$VDIR" "$EMB_DIR" "$T5_RAW" "$T3_RAW"; do
    [ -d "$dd" ] || { echo "FATAL(94): required directory missing: $dd" >&2; exit 94; }
done

# ---------------------------------------------------------------------------
echo
echo "### (0b) ONE-ACCOUNT ASSERTION -- no second Synapse account anywhere ###"
# The pattern is ASSEMBLED FROM FRAGMENTS at run time so no forbidden literal appears
# whole anywhere in this file; without that, this script would always match ITSELF.
ONE_ACCOUNT_PAT="SYNAPSE_AUTH_TOKEN_""IJEPA|cli""u56|360""6725"
ONE_ACCOUNT_FILES="$R/cluster/slurm/build_t5_t67_vit.slurm $R/containers/task5_vit_probe_predict.py $R/containers/task67_vit_predict.py $R/containers/p21_primus_stem.py $R/containers/p21_stem_gate.py"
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
# shellcheck disable=SC2086
assert_one_account $ONE_ACCOUNT_FILES

# ---------------------------------------------------------------------------
# The two definition-file guards, both inherited verbatim in intent from
# build_t3_vit.slurm, because the FIRST build that ever ran the overlay died at
# parse time on an indented percent line and the SECOND died because a files
# section staged into a bind-shadowed /tmp.
refuse_indented_percent() {
    local f="$1"
    if grep -qE '^[[:space:]]+%' "$f"; then
        echo "FATAL(94): $f carries an INDENTED percent line. apptainer 1.4.4 reads that as a" >&2
        echo '           section header and the build dies with "invalid section(s) specified:".' >&2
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
        echo "FATAL(94): $f stages a file into a path apptainer bind-mounts over the rootfs:" >&2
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
        echo "FATAL(94): the parse probe BUILT something against an absent bootstrap source; the" >&2
        echo "           probe is not inert and must not be trusted." >&2
        exit 94
    fi
    echo "  DEF OK: $f parses (probe failed on the absent source, as intended, rc=$rc)"
}

# ---------------------------------------------------------------------------
echo
echo "### (i) live re-verification of the primus pretrain stem ###"
# og_verify_stem is SKIPPED ON PURPOSE, LOUDLY: it re-verifies the cx_xmodal 429236
# checkpoint symlink and this container does not descend from 429236 at all, so calling
# it would refuse a correct build. Replaced by a live digest+size check of stem 733044
# against the pin record -- not a formality, because asparagus pretrain writes
# filename="last" and OVERWRITES in place on resume.
STEM_CK=$(python3 - "$PINS" "$STEM_RUNID" "$STEM_SHA" <<'PYEOF'
import json, sys
pins_path, runid, want = sys.argv[1:4]
with open(pins_path) as fh:
    d = json.load(fh)
if d.get("schema") != "p21_vit_head_pins/1":
    sys.stderr.write("pin schema is %r\n" % (d.get("schema"),)); sys.exit(1)
s = (d.get("stems") or {}).get(runid) or {}
for k in ("last_ckpt", "pinned_sha256", "pinned_size_bytes", "arm"):
    if s.get(k) in (None, ""):
        sys.stderr.write("stems.%s.%s is missing\n" % (runid, k)); sys.exit(1)
if s["pinned_sha256"] != want:
    sys.stderr.write("stems.%s.pinned_sha256 %r != the value this script pins (%r)\n"
                     % (runid, s["pinned_sha256"], want)); sys.exit(1)
if s.get("arm") != "recon":
    sys.stderr.write("stems.%s.arm is %r, expected 'recon'\n" % (runid, s.get("arm"))); sys.exit(1)
print(s["last_ckpt"])
print(s["pinned_size_bytes"])
PYEOF
)
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(90): the pin record was REFUSED while reading stem $STEM_RUNID (rc=$RC)" >&2; exit 90; }
STEM_PATH=$(printf '%s\n' "$STEM_CK" | sed -n 1p)
STEM_SIZE_EXPECT=$(printf '%s\n' "$STEM_CK" | sed -n 2p)
[ -f "$STEM_PATH" ] || { echo "FATAL(90): stem $STEM_RUNID missing on disk: $STEM_PATH" >&2; exit 90; }
GOT_STEM=$(sha256sum "$STEM_PATH"); GOT_STEM=${GOT_STEM%% *}
GOT_STEM_SIZE=$(stat -L -c %s "$STEM_PATH")
echo "  stem $STEM_RUNID  size=$GOT_STEM_SIZE  sha256=$GOT_STEM"
[ "$GOT_STEM" = "$STEM_SHA" ] || { echo "FATAL(90): stem sha256 $GOT_STEM != pinned $STEM_SHA -- the pretrain checkpoint MOVED" >&2; exit 90; }
[ "$GOT_STEM_SIZE" = "$STEM_SIZE_EXPECT" ] || { echo "FATAL(90): stem size $GOT_STEM_SIZE != pinned $STEM_SIZE_EXPECT" >&2; exit 90; }
echo "  STEM OK."

# ---------------------------------------------------------------------------
echo
echo "### (ii) og_refuse_collision on BOTH output names ###"
og_refuse_collision "$OUT_DIR" "$SIF_T5"
og_refuse_collision "$OUT_DIR" "$SIF_T67"

echo
echo "### (iii) Methods-intactness receipt, BEFORE (hashes ~54 GB) ###"
og_assert_methods_intact before

echo
echo "### (iv) invariant guard -- containers/*.sif sha256 BEFORE ###"
sha256sum "$R"/containers/*.sif > "$D/stem_sif_before_$JID.txt" || { echo "FATAL(94): cannot hash containers/*.sif" >&2; exit 94; }
cat "$D/stem_sif_before_$JID.txt"

# ---------------------------------------------------------------------------
echo
echo "### (v) base + overlay provenance (BOTH READ ONLY -- neither is rebuilt here) ###"
GOT_BASE=$(sha256sum "$BASE"); GOT_BASE=${GOT_BASE%% *}
BASE_SIZE=$(stat -L -c %s "$BASE")
echo "  base    = $BASE  size=$BASE_SIZE  sha256=$GOT_BASE"
[ "$GOT_BASE" = "$BASE_SHA" ] || {
    echo "FATAL(97): base sha256 $GOT_BASE != pinned $BASE_SHA. Ten built artifacts assert this" >&2
    echo "           digest, six of them already uploaded to TOTAL=1 Open TEST queues. REFUSING." >&2
    exit 97; }
GOT_OVL=$(sha256sum "$OVERLAY_SIF"); GOT_OVL=${GOT_OVL%% *}
OVL_SIZE=$(stat -L -c %s "$OVERLAY_SIF")
echo "  overlay = $OVERLAY_SIF  size=$OVL_SIZE  sha256=$GOT_OVL"
[ "$GOT_OVL" = "$OVERLAY_SHA" ] || {
    echo "FATAL(97): overlay sha256 $GOT_OVL != $OVERLAY_SHA. This is the SAME timm/safetensors" >&2
    echo "           layer the two T3 primus images were built from; a different one would break" >&2
    echo "           the claim that all four Phase-21 primus images share one layer." >&2
    exit 97; }
[ "$OVL_SIZE" = "$OVERLAY_SIZE_EXPECT" ] || { echo "FATAL(97): overlay size $OVL_SIZE != $OVERLAY_SIZE_EXPECT" >&2; exit 97; }
echo "  -- overlay smoke: timm/safetensors versions and the primus import --"
apptainer exec "$OVERLAY_SIF" python3 -c "import timm, safetensors, importlib.metadata as m; assert timm.__version__=='1.0.14', timm.__version__; assert safetensors.__version__=='0.7.0', safetensors.__version__; import asparagus.modules.networks.primus as p; assert hasattr(p,'primus_m_clsreg'); print('overlay ok: timm', m.version('timm'), 'safetensors', m.version('safetensors'))" > "$D/stem_overlay_smoke_$JID.log" 2>&1
RC_OVL=$?
cat "$D/stem_overlay_smoke_$JID.log"
[ "$RC_OVL" -eq 0 ] || { echo "FATAL(97): the overlay smoke FAILED" >&2; exit 97; }

# ---------------------------------------------------------------------------
echo
echo "### (vi) probe the validator's nvccli support ONCE ###"
# The official validator's runner uses `apptainer instance start --nvccli`, and
# nvidia-container-cli is not installed on DSAI compute nodes; this job has no GPU
# anyway. Probe rather than assume, and record which mode was used.
GPUFLAG=""
apptainer instance start --nvccli --bind /tmp:/tmp "$OVERLAY_SIF" _p21stem_nvccli_probe >/dev/null 2>&1
RC_PROBE=$?
if [ "$RC_PROBE" -eq 0 ]; then
    apptainer instance stop _p21stem_nvccli_probe >/dev/null 2>&1
    echo "  nvccli: OK -> the validator would run WITH GPU"
else
    GPUFLAG="--no-gpu"
    apptainer instance stop _p21stem_nvccli_probe >/dev/null 2>&1 || true
    echo "  nvccli: UNAVAILABLE (rc=$RC_PROBE) -> the validator uses the CPU flag"
fi
VAL_MODE="${GPUFLAG:---nvccli GPU}"
echo "  validator gpu mode = $VAL_MODE"
VPY="$R/fomo_env/bin/python"
[ -x "$VPY" ] || VPY=python3
echo "  VPY = $VPY $($VPY -V 2>&1)"

# ---------------------------------------------------------------------------
# PER-TASK LOOP.
# ---------------------------------------------------------------------------
FINAL_LINES=""
for TASK in t5 t67; do
    case "$TASK" in
        t5)  SIF_NAME="$SIF_T5";  WRAPPER="task5_vit_probe_predict.py"; VAL_TASK="task5" ;;
        t67) SIF_NAME="$SIF_T67"; WRAPPER="task67_vit_predict.py";      VAL_TASK="task6_and_7" ;;
        *) echo "FATAL(94): unknown task $TASK" >&2; exit 94 ;;
    esac
    B="$D/ctx_stem_$TASK"
    SIF="$D/$SIF_NAME"
    DEF="$B/${TASK}_vit.def"
    G="$D/gates_stem_${TASK}_$JID"
    echo
    echo "######################################################################"
    echo "### TASK=$TASK  SIF=$SIF_NAME  WRAPPER=$WRAPPER  VALIDATOR=$VAL_TASK"
    echo "######################################################################"
    rm -rf "$B"
    mkdir -p "$B" "$G" || { echo "FATAL(94): cannot create $B" >&2; exit 94; }

    # -----------------------------------------------------------------------
    echo
    echo "### ($TASK vii) stage the code, the record and the stem ###"
    stage_one() {
        cp "$1" "$2"
        local rc=$?
        [ "$rc" -eq 0 ] || { echo "FATAL(94): cannot stage $1 (rc=$rc)" >&2; exit 94; }
    }
    stage_one "$R/containers/$WRAPPER"                "$B/predict.py"
    stage_one "$R/containers/predict_base.py"         "$B/predict_base.py"
    stage_one "$R/containers/p21_primus_stem.py"      "$B/p21_primus_stem.py"
    stage_one "$R/containers/task3_vit_predict.py"    "$B/task3_vit_predict.py"
    stage_one "$R/containers/p21_stem_gate.py"        "$B/p21_stem_gate.py"
    stage_one "$STEM_PATH"                            "$B/model.ckpt"
    STAGED_LIST="predict.py predict_base.py p21_primus_stem.py task3_vit_predict.py p21_stem_gate.py model.ckpt"
    if [ "$TASK" = "t5" ]; then
        stage_one "$R/containers/t5_probe_feed.py"                    "$B/t5_probe_feed.py"
        stage_one "$R/containers/t5_probe_head_p21vit733044.json"     "$B/t5_probe_head.json"
        STAGED_LIST="$STAGED_LIST t5_probe_feed.py t5_probe_head.json"
    else
        stage_one "$R/containers/t67_centring_mean_p21vit733044.json" "$B/t67_centring_mean.json"
        STAGED_LIST="$STAGED_LIST t67_centring_mean.json"
    fi

    # The staged stem must be the pinned one AND must not be a forbidden stem.
    GOT_ST=$(sha256sum "$B/model.ckpt"); GOT_ST=${GOT_ST%% *}
    [ "$GOT_ST" = "$STEM_SHA" ] || { echo "FATAL(90): the staged model.ckpt is $GOT_ST, not the pinned $STEM_SHA" >&2; exit 90; }
    og_refuse_v3_digest "$B/model.ckpt"
    og_refuse_forbidden_digest "$B/model.ckpt"

    : > "$G/staged_digests.txt"
    for f in $STAGED_LIST; do
        h=$(sha256sum "$B/$f"); h=${h%% *}
        printf '%s  /app/%s\n' "$h" "$f" >> "$G/staged_digests.txt"
        echo "  staged /app/$f  $h"
    done
    N_STAGED=$(wc -l < "$G/staged_digests.txt" | tr -d ' ')

    # -----------------------------------------------------------------------
    echo
    echo "### ($TASK viii) write the per-task .def ###"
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
        echo "    Task ${TASK}-open-primus-stem"
        echo "    Track Open"
        echo "    Stage VAL-read-only-all-TEST-quotas-consumed"
        echo "    StemRunId $STEM_RUNID"
        echo "    StemSha256 $STEM_SHA"
        echo "    Network primus_m_clsreg-late_fusion-PRETRAIN-STEM-frozen-160cube-8000tokens"
        echo "    Readout $([ "$TASK" = t5 ] && echo 'L2-logistic-probe-864d-C-pinned-by-inheritance' || echo 'global-avg-pool-864d-centred')"
        echo "    BaseSha256 $BASE_SHA"
        echo "    OverlaySha256 $OVERLAY_SHA"
        echo "    Architecture amd64"
        echo "    Phase 21-13"
    } > "$DEF"
    cat "$DEF"
    assert_one_account "$DEF"
    refuse_indented_percent "$DEF"
    refuse_bind_shadowed_files_dest "$DEF"
    N_RUN=$(grep -c '^%runscript' "$DEF")
    [ "$N_RUN" -eq 1 ] || { echo "FATAL(94): the $TASK definition declares $N_RUN runscript sections, expected exactly 1" >&2; exit 94; }
    parse_test_def "$DEF"

    # -----------------------------------------------------------------------
    echo
    echo "### ($TASK ix) build ###"
    rm -f "$SIF"
    echo "  BUILD COMMAND: apptainer build --fakeroot --arch amd64 $SIF $DEF"
    ( cd "$B" && apptainer build --fakeroot --arch amd64 "$SIF" "$DEF" ) > "$D/build_stem_${TASK}_$JID.log" 2>&1
    RC_BUILD=$?
    tail -25 "$D/build_stem_${TASK}_$JID.log"
    echo "  build rc=$RC_BUILD"
    [ "$RC_BUILD" -eq 0 ] || { echo "FATAL(97): the $TASK image build FAILED -- see $D/build_stem_${TASK}_$JID.log" >&2; exit 97; }
    [ -f "$SIF" ] || { echo "FATAL(97): the build produced no image at $SIF" >&2; exit 97; }
    SIF_SHA=$(sha256sum "$SIF"); SIF_SHA=${SIF_SHA%% *}
    SIF_SIZE=$(stat -L -c %s "$SIF")
    SIF_BUILT_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    echo "  built: size=$SIF_SIZE  sha256=$SIF_SHA  utc=$SIF_BUILT_UTC"
    echo "  uname -m inside: $(apptainer exec "$SIF" uname -m)"

    # -----------------------------------------------------------------------
    echo
    echo "### ($TASK x) HARD GATE G-prov -- every baked /app file is the one we staged ###"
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
    echo "  G-prov PASSED -- all $N_BAKED baked /app files carry exactly the staged bytes."

    # -----------------------------------------------------------------------
    echo
    echo "### ($TASK xi) HARD GATE import smoke INSIDE the built image ###"
    apptainer exec "$SIF" python3 -c "
import sys
sys.path.insert(0, '/app')
import timm, safetensors
import predict as w
import predict_base as pb
import p21_primus_stem as ps
print('timm', timm.__version__, 'safetensors', safetensors.__version__)
print('VIT_TARGET', ps.VIT_TARGET, 'tokens', ps.VIT_EXPECTED_TOKENS, 'FEATURE_DIM', ps.FEATURE_DIM)
print('EMB_TARGET', tuple(int(v) for v in pb.EMB_TARGET))
print('stem contract', ps.STEM_EXPECTED_TENSORS, 'of', ps.VIT_EXPECTED_TENSORS)
print('wrapper', w.__name__, w.__file__)
" > "$G/import_smoke.log" 2>&1
    RC_IMPORT=$?
    cat "$G/import_smoke.log"
    echo "  import smoke rc=$RC_IMPORT"
    [ "$RC_IMPORT" -eq 0 ] || { echo "FATAL(93): the import smoke test FAILED inside the built $TASK image" >&2; exit 93; }

    # -----------------------------------------------------------------------
    echo
    echo "### ($TASK xii) HARD GATE the stem gate -- eva POSITIVE control ###"
    # stdout is a single JSON object and nothing else, so a plain > redirect yields
    # parseable output AND preserves $?. NEVER a tee, NEVER a grep.
    apptainer exec "$SIF" python3 /app/p21_stem_gate.py --task "$TASK" > "$G/stem_gate.json" 2> "$G/stem_gate.err"
    RC_GATE=$?
    cat "$G/stem_gate.err"
    echo "  stem gate rc=$RC_GATE"
    if [ "$RC_GATE" -ne 0 ]; then
        echo "FATAL: the stem gate FAILED for $TASK with rc=$RC_GATE. Propagating that code." >&2
        echo "       61 geometry · 62 the stem load contract · 63 THE eva POSITIVE CONTROL ·" >&2
        echo "       64 the negative control did not read zero => THE WHOLE GATE IS VOID ·" >&2
        echo "       65 the baked head/constant does not belong here · 66 a T5 conform leaked in ·" >&2
        echo "       67 a baked digest could not be read. DO NOT LOOSEN ANY OF THESE." >&2
        head -60 "$G/stem_gate.json" >&2
        exit "$RC_GATE"
    fi
    python3 - "$G/stem_gate.json" "$TASK" <<'PYEOF'
import json, sys
path, task = sys.argv[1], sys.argv[2]
with open(path) as fh:
    d = json.load(fh)
bad = []
if d.get("verdict") != "PASS":
    bad.append("verdict is %r, expected PASS" % (d.get("verdict"),))
calls = d.get("eva_hook_calls")
if not isinstance(calls, int) or isinstance(calls, bool) or calls < 1:
    bad.append("eva_hook_calls is %r, required >= 1 (a headless late_fusion=False stem net is "
               "SHAPE-INVISIBLE -- its _encode output is the SAME (1,864,20,20,20) -- and this "
               "hook is the only instrument that can see it)" % (calls,))
if d.get("token_count") != 8000:
    bad.append("token_count is %r, required exactly 8000 = (160/8)^3" % (d.get("token_count"),))
neg = d.get("negative_control_calls")
if neg != 0:
    bad.append("negative_control_calls is %r, required exactly 0 -- without a zero reading the "
               "positive control is a decoration, not a gate" % (neg,))
if d.get("negative_control_matched") != 374:
    bad.append("the headless twin loaded %r of the 374 stem tensors" % (d.get("negative_control_matched"),))
a = d.get("stem_load_audit") or {}
if a.get("stem_matched") != 374:
    bad.append("stem_matched is %r, expected 374" % (a.get("stem_matched"),))
if a.get("net_n_tensors") != 376:
    bad.append("net_n_tensors is %r, expected 376" % (a.get("net_n_tensors"),))
if sorted(a.get("unfilled_net_keys") or []) != ["decoder.fc.bias", "decoder.fc.weight"]:
    bad.append("unfilled_net_keys is %r, expected exactly the two clsreg-head tensors"
               % (a.get("unfilled_net_keys"),))
if a.get("finetune_marker_keys_present"):
    bad.append("the baked checkpoint carries %r -- a FINETUNED head, not a pretrain stem"
               % (a.get("finetune_marker_keys_present"),))
if a.get("late_fusion") is not True:
    bad.append("late_fusion is %r" % (a.get("late_fusion"),))
if d.get("feature_dim") != 864:
    bad.append("feature_dim is %r, expected 864" % (d.get("feature_dim"),))
if d.get("task") != task:
    bad.append("the gate ran for task %r but this build is %r" % (d.get("task"), task))
art = d.get("artifact") or {}
if task == "t5":
    head = art.get("head") or {}
    if head.get("C_pinned") is not True:
        bad.append("the baked head reports C_pinned=%r; for a NEW encoder arm the regularisation "
                   "strength must be PINNED by inheritance" % (head.get("C_pinned"),))
    if head.get("n_coef") != 864:
        bad.append("the baked head has %r coefficients, expected 864" % (head.get("n_coef"),))
    if art.get("t5_forbidden_identifier_hits") != []:
        bad.append("the T5 wrapper names %r -- a conform leaked in"
                   % (art.get("t5_forbidden_identifier_hits"),))
    if art.get("t5_absence_check_positive_control_hits") != 2:
        bad.append("the T5 absence check's own positive control found %r of 2 identifiers, so its "
                   "zero reading proves nothing"
                   % (art.get("t5_absence_check_positive_control_hits"),))
else:
    cm = art.get("centring_mean") or {}
    if cm.get("dim") != 864 or cm.get("n_mean_values") != 864:
        bad.append("the baked centring constant is dim=%r with %r values, expected 864"
                   % (cm.get("dim"), cm.get("n_mean_values")))
    if cm.get("n") != 494:
        bad.append("the constant reports n=%r, expected the 494-subject Task_3 cohort" % (cm.get("n"),))
if bad:
    sys.stderr.write("STEM GATE JSON ASSERTION FAILED:\n  " + "\n  ".join(bad) + "\n")
    sys.exit(1)
print("  stem gate JSON OK: eva_hook_calls=%s token_count=%s negative_control_calls=%s "
      "stem_matched=%s feature_dim=%s"
      % (d["eva_hook_calls"], d["token_count"], d["negative_control_calls"],
         (d.get("stem_load_audit") or {}).get("stem_matched"), d["feature_dim"]))
PYEOF
    RC=$?
    [ "$RC" -eq 0 ] || { echo "FATAL(99): the stem gate returned rc 0 but its JSON does not satisfy the required values" >&2; exit 99; }

    # -----------------------------------------------------------------------
    echo
    echo "### ($TASK xiii) HARD GATE the NEGATIVE-CONTROL DEMONSTRATION ###"
    # Its purpose is to put a demonstration that this gate CAN read zero -- and therefore CAN
    # fail -- into the build log itself.
    apptainer exec "$SIF" python3 /app/p21_stem_gate.py --task "$TASK" --negative-control-only > "$G/stem_gate_negctl.json" 2> "$G/stem_gate_negctl.err"
    RC_NEG=$?
    cat "$G/stem_gate_negctl.err"
    echo "  negative-control demonstration rc=$RC_NEG"
    if [ "$RC_NEG" -ne 0 ]; then
        echo "FATAL: the negative-control demonstration FAILED for $TASK with rc=$RC_NEG." >&2
        echo "       rc 64 means the hook did NOT read zero on a headless net, which VOIDS the" >&2
        echo "       positive control too. Re-derive the gate before trusting anything." >&2
        exit "$RC_NEG"
    fi
    python3 - "$G/stem_gate_negctl.json" <<'PYEOF'
import json, sys
with open(sys.argv[1]) as fh:
    d = json.load(fh)
bad = []
if d.get("verdict") != "PASS":
    bad.append("verdict is %r" % (d.get("verdict"),))
if d.get("negative_control_only") is not True:
    bad.append("negative_control_only is %r" % (d.get("negative_control_only"),))
if d.get("negative_control_calls") != 0:
    bad.append("negative_control_calls is %r, required exactly 0" % (d.get("negative_control_calls"),))
if d.get("negative_control_matched") != 374 or d.get("negative_control_own") != 374:
    bad.append("the headless twin loaded %r of %r stem tensors, expected 374 of 374 -- if it "
               "cannot load cleanly then late_fusion is NOT shape-interchangeable at "
               "input_channels=1 and the whole gate needs re-deriving"
               % (d.get("negative_control_matched"), d.get("negative_control_own")))
if (d.get("checks") or {}).get("4_eva_negative_control") != "ok":
    bad.append("checks.4_eva_negative_control is %r" % ((d.get("checks") or {}).get("4_eva_negative_control"),))
if bad:
    sys.stderr.write("NEGATIVE-CONTROL JSON ASSERTION FAILED:\n  " + "\n  ".join(bad) + "\n")
    sys.exit(1)
print("  DEMONSTRATED: a late_fusion=False twin loaded %s/%s stem tensors from the SAME "
      "checkpoint, its _encode returned %s -- THE SAME SHAPE as the real net -- and its eva "
      "hook fired %s times. Shape cannot see this defect; the hook can."
      % (d["negative_control_matched"], d["negative_control_own"],
         d.get("negative_control_encode_shape"), d["negative_control_calls"]))
PYEOF
    RC=$?
    [ "$RC" -eq 0 ] || { echo "FATAL(99): the negative-control demonstration returned rc 0 but its JSON does not satisfy the required values" >&2; exit 99; }

    # -----------------------------------------------------------------------
    echo
    echo "### ($TASK xiv) HARD GATE the stem provenance gate ###"
    python3 "$PROV_GATE" --sif "$SIF" --pins "$PINS" --arm recon --staged-dir "$B" --out "$G/provenance.json"
    RC_PROV=$?
    echo "  provenance gate rc=$RC_PROV"
    if [ "$RC_PROV" -ne 0 ]; then
        echo "FATAL: the stem provenance gate REFUSED $TASK with rc=$RC_PROV. Propagating." >&2
        echo "       51 B1 the baked stem is not the pinned one · 52 B2 wrong /app checkpoint count ·" >&2
        echo "       53 B3 A FORBIDDEN STEM DIGEST IS PRESENT (disqualification-level) ·" >&2
        echo "       54 B4 the pin record was rejected · 55 B5 staged != baked ·" >&2
        echo "       57 measurement failure · 58 the gate's own selftest failed, so it computed" >&2
        echo "       NO verdict at all." >&2
        exit "$RC_PROV"
    fi

    # -----------------------------------------------------------------------
    echo
    echo "### ($TASK xv) HARD GATE per-case EQUIVALENCE through the apptainer runscript ###"
    CO="$G/cases"
    rm -rf "$CO"
    mkdir -p "$CO" || { echo "FATAL(94): cannot create $CO" >&2; exit 94; }
    TIMES_FILE="$G/timing_seconds.txt"
    : > "$TIMES_FILE"
    if [ "$TASK" = "t5" ]; then
        # ALL 48 released subjects. The reference is the head's own in_sample_probs, which span
        # ~0.006 to ~0.99, so a constant output or a 0.5 fallback cannot satisfy this.
        CASES=$(ls -d "$T5_RAW"/*/ 2>/dev/null | sed 's#/$##' | xargs -n1 basename | sort)
        for sid in $CASES; do
            T1=$(ls "$T5_RAW/$sid"/*/t1.nii.gz 2>/dev/null | head -1)
            [ -n "$T1" ] || { echo "FATAL(94): no t1.nii.gz for $sid" >&2; exit 94; }
            mkdir -p "$CO/$sid"
            S0=$(date +%s.%N)
            apptainer run --bind "$R:$R" --bind "$CO/$sid:/output" "$SIF" --t1 "$T1" --output /output/pred.txt > "$CO/$sid/container.log" 2>&1
            RC_CASE=$?
            S1=$(date +%s.%N)
            SECS=$(python3 -c "print('%.3f' % ($S1 - $S0))")
            printf '%s %s\n' "$sid" "$SECS" >> "$TIMES_FILE"
            if [ "$RC_CASE" -ne 0 ]; then
                echo "FATAL(99): the container exited $RC_CASE on $sid" >&2
                tail -25 "$CO/$sid/container.log" >&2
                exit 99
            fi
            echo "  $sid  ${SECS}s"
        done
        apptainer exec --bind "$R:$R" "$SIF" python3 "$EQUIV" --task t5 --out-root "$CO" \
            --head /app/t5_probe_head.json --tol "$EQUIV_TOL" --out "$G/equivalence.json" > "$G/equivalence.log" 2>&1
        RC_EQ=$?
    else
        # The FIRST N_T67_EQUIV Task_3 subjects, whose cached fp32 embeddings the derivation job
        # wrote. The reference is `cached - baked constant`, so this measures the centring's sign
        # and magnitude as well as the embed() path.
        CASES=$(ls -d "$T3_RAW"/*/ 2>/dev/null | sed 's#/$##' | xargs -n1 basename | sort | head -"$N_T67_EQUIV")
        for sid in $CASES; do
            IN="$T3_RAW/$sid/ses-01/t1w.nii.gz"
            [ -f "$IN" ] || { echo "FATAL(94): no t1w.nii.gz for $sid" >&2; exit 94; }
            NAME="t3_$sid"
            mkdir -p "$CO/$NAME"
            S0=$(date +%s.%N)
            apptainer run --bind "$R:$R" --bind "$CO/$NAME:/output" "$SIF" --input "$IN" --output "/output/$NAME.npy" > "$CO/$NAME/container.log" 2>&1
            RC_CASE=$?
            S1=$(date +%s.%N)
            SECS=$(python3 -c "print('%.3f' % ($S1 - $S0))")
            printf '%s %s\n' "$NAME" "$SECS" >> "$TIMES_FILE"
            if [ "$RC_CASE" -ne 0 ]; then
                echo "FATAL(99): the container exited $RC_CASE on $NAME" >&2
                tail -25 "$CO/$NAME/container.log" >&2
                exit 99
            fi
            echo "  $NAME  ${SECS}s"
        done
        apptainer exec --bind "$R:$R" "$SIF" python3 "$EQUIV" --task t67 --out-root "$CO" \
            --emb-dir "$EMB_DIR" --mean /app/t67_centring_mean.json --tol "$EQUIV_TOL" \
            --out "$G/equivalence.json" > "$G/equivalence.log" 2>&1
        RC_EQ=$?
    fi
    cat "$G/equivalence.log"
    echo "  equivalence rc=$RC_EQ"
    [ "$RC_EQ" -eq 0 ] || { echo "FATAL: the per-case equivalence gate FAILED for $TASK with rc=$RC_EQ" >&2; exit "$RC_EQ"; }
    python3 - "$G/equivalence.json" "$TASK" <<'PYEOF'
import json, sys
with open(sys.argv[1]) as fh:
    d = json.load(fh)
task = sys.argv[2]
bad = []
if d.get("pass") is not True:
    bad.append("pass is %r" % (d.get("pass"),))
w = d.get("worst_abs_delta")
if not isinstance(w, (int, float)) or w > float(d.get("tol", 0)):
    bad.append("worst_abs_delta %r against tol %r" % (w, d.get("tol")))
n = d.get("n_cases") or 0
need = 48 if task == "t5" else 4
if n < need:
    bad.append("only %d case(s) were compared, required at least %d -- a gate over too few "
               "cases is not the gate that was specified" % (n, need))
if task == "t5":
    if d.get("container_output_is_constant") is not False:
        bad.append("container_output_is_constant is %r" % (d.get("container_output_is_constant"),))
    if d.get("n_at_exactly_half"):
        bad.append("%r case(s) returned exactly 0.5, the failure fallback" % (d.get("n_at_exactly_half"),))
    if (d.get("reference_spread") or 0) < 0.1:
        bad.append("the reference spans only %r, so matching it is not discriminating"
                   % (d.get("reference_spread"),))
else:
    u = d.get("uncentred_would_have_worst_delta") or 0
    if u <= float(d.get("tol", 0)):
        bad.append("an UN-centred container would differ by only %r, at or below the tolerance -- "
                   "this gate cannot tell centred from un-centred and is therefore not a gate" % (u,))
if bad:
    sys.stderr.write("EQUIVALENCE JSON ASSERTION FAILED:\n  " + "\n  ".join(bad) + "\n")
    sys.exit(1)
print("  equivalence JSON OK: n_cases=%s worst_abs_delta=%.3g tol=%s"
      % (d["n_cases"], d["worst_abs_delta"], d["tol"]))
PYEOF
    RC=$?
    [ "$RC" -eq 0 ] || { echo "FATAL(99): the equivalence gate returned rc 0 but its JSON does not satisfy the required values" >&2; exit 99; }

    # -----------------------------------------------------------------------
    echo
    echo "### ($TASK xvi) HARD GATE TIMING against the ${BUDGET_SEC}s/case budget ###"
    # The wall clock was taken from OUTSIDE the container around each `apptainer run` in the
    # step above -- the real evaluator contract -- so no separate timing pass is needed and no
    # second code path can disagree with the first.
    TIMING_JSON="$G/timing.json"
    python3 - "$TIMES_FILE" "$BUDGET_SEC" "$N_TIMING" "$TIMING_JSON" <<'PYEOF'
import json, sys
path, budget, n_min, out = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rows = []
with open(path) as fh:
    for line in fh:
        parts = line.split()
        if len(parts) == 2:
            rows.append({"case": parts[0], "seconds": float(parts[1])})
if len(rows) < n_min:
    sys.stderr.write("FATAL: %d timed case(s), required at least %d\n" % (len(rows), n_min))
    sys.exit(1)
secs = [r["seconds"] for r in rows]
worst = max(secs)
rec = {"schema": "p21_stem_timing/1", "plan": "21-13",
       "budget_sec": budget, "n_cases": len(rows),
       "timing_worst_sec": worst, "timing_mean_sec": sum(secs) / len(secs),
       "timing_min_sec": min(secs),
       "timing_margin_pct": 100.0 * (budget - worst) / budget,
       "timing_path": "wall clock taken from OUTSIDE the container around each `apptainer run`, "
                      "which IS the evaluator contract",
       "device": "cpu", "rows": rows}
# TWO-SIDED, deliberately. An upper bound alone would pass on a container that produced nothing
# in 0.01 s; this repo has already been bitten by a latency check bounded only > 0.
if worst > budget:
    sys.stderr.write("FATAL: worst case %.3f s exceeds the %.1f s budget\n" % (worst, budget))
    json.dump(rec, open(out, "w"), indent=1)
    sys.exit(2)
if min(secs) < 1.0:
    sys.stderr.write("FATAL: a case completed in %.3f s. One 160^3 primus forward alone measures "
                     "8.20-10.52 s on CPU, so anything under a second means no forward ran.\n"
                     % min(secs))
    json.dump(rec, open(out, "w"), indent=1)
    sys.exit(2)
json.dump(rec, open(out, "w"), indent=1)
print("  timing OK: worst %.3f s of a %.1f s budget (%.1f%% margin), mean %.3f s over %d cases"
      % (worst, budget, rec["timing_margin_pct"], rec["timing_mean_sec"], len(rows)))
PYEOF
    RC_TIME=$?
    [ "$RC_TIME" -eq 0 ] || { echo "FATAL(88): the timing gate FAILED for $TASK (rc=$RC_TIME)" >&2; exit 88; }

    # -----------------------------------------------------------------------
    echo
    echo "### ($TASK xvii) HARD GATE the OFFICIAL fomo26/container-validator --task $VAL_TASK ###"
    ( cd "$VDIR" && "$VPY" container_validator/validate.py --task "$VAL_TASK" --sif "$SIF" ${GPUFLAG:-} ) > "$G/official_validator.log" 2>&1
    RC_VAL=$?
    tail -25 "$G/official_validator.log"
    echo "  validator rc=$RC_VAL (mode $VAL_MODE)"
    echo "$VAL_MODE" > "$G/validator_mode.txt"
    [ "$RC_VAL" -eq 0 ] || { echo "FATAL(89): the OFFICIAL validator returned $RC_VAL for $TASK -- a PASS certifies FORMAT, and this is not one" >&2; exit 89; }

    # -----------------------------------------------------------------------
    echo
    echo "### ($TASK xviii) write the gates-result record FROM MEASURED VALUES ###"
    RESULT_JSON="$RESULT_DIR/p21_stem_${TASK}_gates_result.json"
    P21_TASK="$TASK" P21_SIF="$SIF" P21_SIF_NAME="$SIF_NAME" P21_SIF_SHA="$SIF_SHA" \
    P21_SIF_SIZE="$SIF_SIZE" P21_SIF_BUILT="$SIF_BUILT_UTC" \
    P21_BASE="$BASE" P21_BASE_SHA="$GOT_BASE" P21_OVERLAY="$OVERLAY_SIF" P21_OVERLAY_SHA="$GOT_OVL" \
    P21_STEM_RUNID="$STEM_RUNID" P21_STEM_SHA="$GOT_STEM" P21_STEM_PATH="$STEM_PATH" \
    P21_PINS="$PINS" P21_CTX="$B" P21_DEF="$DEF" P21_JOB="$JID" P21_HOST="$(hostname)" \
    P21_GATE_JSON="$G/stem_gate.json" P21_NEG_JSON="$G/stem_gate_negctl.json" \
    P21_PROV_JSON="$G/provenance.json" P21_EQUIV_JSON="$G/equivalence.json" \
    P21_TIMING_JSON="$G/timing.json" P21_STAGED="$G/staged_digests.txt" \
    P21_BAKED="$G/baked_digests.txt" P21_VAL_RC="$RC_VAL" P21_VAL_MODE="$VAL_MODE" \
    P21_RC_IMPORT="$RC_IMPORT" P21_RC_GATE="$RC_GATE" P21_RC_NEG="$RC_NEG" \
    P21_RC_PROV="$RC_PROV" P21_RC_EQ="$RC_EQ" P21_RC_BUILD="$RC_BUILD" \
    P21_WRAPPER="$WRAPPER" P21_VAL_TASK="$VAL_TASK" P21_OUT="$RESULT_JSON" \
    python3 <<'PYEOF'
import json, os, sys
from datetime import datetime, timezone
E = os.environ
def need(k):
    v = E.get(k)
    if v is None or v == "":
        sys.stderr.write("missing measured value %s\n" % k); sys.exit(1)
    return v
def load(p):
    with open(p) as fh:
        return json.load(fh)
gate = load(need("P21_GATE_JSON"))
neg = load(need("P21_NEG_JSON"))
prov = load(need("P21_PROV_JSON"))
equiv = load(need("P21_EQUIV_JSON"))
timing = load(need("P21_TIMING_JSON"))

def digests(path):
    out = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                d, p = line.split(None, 1)
                out[p.strip()] = d
    return out
staged, baked = digests(need("P21_STAGED")), digests(need("P21_BAKED"))
if set(staged) != set(baked):
    sys.stderr.write("staged and baked file sets differ at record time\n"); sys.exit(1)
app_files = [{"app_path": p, "staged_sha256": staged[p], "baked_sha256": baked[p],
              "baked_equals_staged": staged[p] == baked[p]} for p in sorted(staged)]
if not all(f["baked_equals_staged"] for f in app_files):
    sys.stderr.write("a baked digest disagrees with its staged digest at record time\n"); sys.exit(1)

rec = {
    "schema": "p21_stem_gates_result/1",
    "phase": "21-vit-hidden-set-read-via-open-track-t3-build-the-first-primus",
    "plan": "13",
    "plan_status": "EXTRA-PLAN, owner-directed 2026-08-19; not one of the phase's 11 planned plans",
    "task": need("P21_TASK"),
    "track": "Open",
    "stage": "VAL read only -- every TEST quota on both tracks is consumed",
    "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "written_by": "cluster/slurm/build_t5_t67_vit.slurm step (xviii), from MEASURED values",
    "slurm_job_id": need("P21_JOB"),
    "hostname": need("P21_HOST"),
    "device": "cpu",
    "sif": {"path": need("P21_SIF"), "name": need("P21_SIF_NAME"),
            "sha256": need("P21_SIF_SHA"), "size_bytes": int(need("P21_SIF_SIZE")),
            "built_utc": need("P21_SIF_BUILT"), "def_file": need("P21_DEF"),
            "build_context": need("P21_CTX"),
            "arch_flag_on_build": "--arch amd64", "fakeroot_flag_on_build": "--fakeroot"},
    "lineage": {"base": need("P21_BASE"), "base_sha256": need("P21_BASE_SHA"),
                "overlay": need("P21_OVERLAY"), "overlay_sha256": need("P21_OVERLAY_SHA"),
                "overlay_note": "the SAME timm/safetensors layer the two Phase-21 T3 primus "
                                "images were built from; reused, never rebuilt",
                "stem_run_id": need("P21_STEM_RUNID"), "stem_sha256": need("P21_STEM_SHA"),
                "stem_path": need("P21_STEM_PATH"), "pins": need("P21_PINS")},
    "wrapper": need("P21_WRAPPER"),
    "app_files": app_files,
    "n_app_files": len(app_files),

    # --- the five field names four upstream plans read, by these EXACT names ---
    "eva_hook_calls": gate.get("eva_hook_calls"),
    "token_count": gate.get("token_count"),
    "negative_control_calls": gate.get("negative_control_calls"),
    "timing_worst_sec": timing.get("timing_worst_sec"),
    "validator_rc": int(need("P21_VAL_RC")),

    "timing_mean_sec": timing.get("timing_mean_sec"),
    "timing_min_sec": timing.get("timing_min_sec"),
    "timing_budget_sec": timing.get("budget_sec"),
    "timing_margin_pct": timing.get("timing_margin_pct"),
    "timing_n_cases": timing.get("n_cases"),
    "validator_mode": need("P21_VAL_MODE"),
    "validator_task": need("P21_VAL_TASK"),

    "equiv_pass": equiv.get("pass"),
    "equiv_n_cases": equiv.get("n_cases"),
    "equiv_worst_abs_delta": equiv.get("worst_abs_delta"),
    "equiv_tol": equiv.get("tol"),
    "equiv_reference": equiv.get("reference"),

    "stem_matched": (gate.get("stem_load_audit") or {}).get("stem_matched"),
    "stem_unfilled_net_keys": (gate.get("stem_load_audit") or {}).get("unfilled_net_keys"),
    "feature_dim": gate.get("feature_dim"),
    "negative_control_matched": neg.get("negative_control_matched"),
    "negative_control_encode_shape": neg.get("negative_control_encode_shape"),
    "encode_out_shape": gate.get("encode_out_shape"),

    "v3_digest_hits": prov.get("v3_digest_hits"),
    "cxxmodal_digest_hits": prov.get("cxxmodal_digest_hits"),
    "control_digest_hits": prov.get("control_digest_hits"),
    "n_hashes_searched_for_forbidden": prov.get("n_hashes_searched_for_forbidden"),
    "n_app_checkpoint_sized": prov.get("n_app_checkpoint_sized"),
    "provenance_verdict": prov.get("verdict"),

    "rc": {"build": int(need("P21_RC_BUILD")), "import_smoke": int(need("P21_RC_IMPORT")),
           "stem_gate": int(need("P21_RC_GATE")), "negative_control": int(need("P21_RC_NEG")),
           "provenance": int(need("P21_RC_PROV")), "equivalence": int(need("P21_RC_EQ")),
           "validator": int(need("P21_VAL_RC"))},
    "gate_json": gate, "negative_control_json": neg, "provenance_json": prov,
    "equivalence_json": equiv, "timing_json": timing,
    "uploaded": False,
    "upload_note": "NOTHING was uploaded by this job. No Synapse call, no evaluation queue, no "
                   "submission record. The image is on scratch pending authorization.",
}
for k in ("eva_hook_calls", "token_count", "negative_control_calls", "timing_worst_sec",
          "validator_rc"):
    if rec[k] is None:
        sys.stderr.write("the record's %s is null -- refusing to write an incomplete record\n" % k)
        sys.exit(1)
with open(need("P21_OUT"), "w") as fh:
    json.dump(rec, fh, indent=1)
    fh.write("\n")
print("  wrote %s" % need("P21_OUT"))
print("  eva_hook_calls=%s token_count=%s negative_control_calls=%s timing_worst_sec=%s "
      "validator_rc=%s" % (rec["eva_hook_calls"], rec["token_count"],
                           rec["negative_control_calls"], rec["timing_worst_sec"],
                           rec["validator_rc"]))
PYEOF
    RC=$?
    [ "$RC" -eq 0 ] || { echo "FATAL(99): could not write the $TASK gates-result record" >&2; exit 99; }
    RESULT_SHA=$(sha256sum "$RESULT_JSON"); RESULT_SHA=${RESULT_SHA%% *}
    FINAL_LINES="$FINAL_LINES
TASK=$TASK  SIF=$SIF_NAME  BYTES=$SIF_SIZE  SHA256=$SIF_SHA  RESULT_SHA256=$RESULT_SHA"
done

# ---------------------------------------------------------------------------
echo
echo "### (xix) invariant guard -- containers/*.sif sha256 AFTER ###"
sha256sum "$R"/containers/*.sif > "$D/stem_sif_after_$JID.txt" || { echo "FATAL(94): cannot hash containers/*.sif" >&2; exit 94; }
if ! diff -u "$D/stem_sif_before_$JID.txt" "$D/stem_sif_after_$JID.txt"; then
    echo "FATAL(98): a containers/*.sif CHANGED during this job. EMERGENCY -- stop and reconcile" >&2
    echo "           against cluster/open_track/methods_artifact_pins.json before anything else." >&2
    exit 98
fi
echo "  containers/*.sif unchanged."

echo
echo "### (xix-bis) Methods-intactness receipt, AFTER (hashes ~54 GB) ###"
og_assert_methods_intact after

echo
echo "### (xx) FINAL"
printf '%s\n' "$FINAL_LINES"
date -u +%Y-%m-%dT%H:%M:%SZ
echo "### BUILD + G-prov + import smoke + eva positive control + negative-control"
echo "### demonstration + stem provenance + per-case equivalence + timing + the OFFICIAL"
echo "### validator PASSED for BOTH stem-only tasks. NOTHING WAS UPLOADED."
exit 0
