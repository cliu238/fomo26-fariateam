#!/bin/bash
#SBATCH --job-name=fomo26-p21-build-vit
#SBATCH --partition=cpu
#SBATCH --account=<slurm-account>
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=5:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/build-t3-vit-%j.out
# =============================================================================
# build_t3_vit.slurm -- an earlier plan/2.
#
# Build BOTH primus (ViT) T3 Open-track containers in ONE job and run the full
# build-time gate chain on each:
#
#   recon -> $R/p21_build/task3_vit_recon733044.sif   (reconstructive / AMAES stem 733044)
#   pred  -> $R/p21_build/task3_vit_pred715576.sif    (predictive / I-JEPA   stem 715576)
#
# WHAT EACH IMAGE SHIPS (the established multi-checkpoint naming:
# containers/task1_ensD_predict.py:77, containers/task4_ens3_predict.py:133)
#   /app/predict.py             = containers/task3_vit_predict.py, UNMODIFIED
#   /app/predict_base.py        = containers/predict_base.py,      UNMODIFIED
#   /app/p21_gate.py            = containers/p21_gate.py
#   /app/p21_vit_head_pins.json = cluster/open_track/p21_vit_head_pins.json
#   /app/model_seed{0,1,2}.ckpt = the arm's three RAW best.ckpt, in SEED order
#
# WHY TWO ARMS IN ONE JOB
#   The two ~54 GB Methods-intactness hashes are paid ONCE instead of twice.
#   The predictive image is SPECULATIVE schedule insurance: it makes
#   an earlier plan's pre-registered DL_B fallback (upload #2 without waiting for #1's
#   score) executable in minutes. An image on scratch consumes NO submission
#   attempt. If attempt #1 lands in band D with an anomalous correctness value,
#   the predictive image is discarded without ceremony.
#
# OUTPUT NAMES ARE DELIBERATELY DIFFERENT PER ARM. submit_open.py builds the
# Synapse entity name as "{key}_{sif_name}" (:2523-2524); an identical name
# under one parent would create a NEW VERSION of one entity instead of a new
# entity, breaking this project's one-entity-per-attempt revert convention
# Both names start with "task3", which artifact_guard
# requires (_TASK_SIF_PREFIX["t3"] == "task3", :281-284).
#
# BUILT FROM the digest-pinned base $R/geo_build/fomo26_base_pinned.sif
# (sha256 6942dabf7854ce3ce5da0351b78b70410807c37132b0c74f91ed85fa9c010afa),
# READ ONLY, through the thin timm/safetensors overlay
# containers/Apptainer_primus_timm.def. The base is NEVER rebuilt: ten already
# built artifacts assert that digest in their own provenance records, six of
# them uploaded to TOTAL=1 Open TEST queues with every attempt consumed.
#
# ---------------------------------------------------------------------------
# BILLING
#   --account=<slurm-account>   OWNER DIRECTIVE 2026-08-18. `<cluster-user>` is RETIRED for
#                       this project. Scratch is billing-independent, so the
#                       existing /scratch/<cluster-user>/... paths keep working.
#   NO quality-of-service directive AT ALL, deliberately: <slurm-account> holds no gpu
#                       association, this is a cpu-partition job, and `normal`
#                       schedules it fine. Naming a service tier <slurm-account> does
#                       not hold makes sbatch reject the job outright. (The
#                       directive keyword is not written out even in this
#                       comment -- the plan's acceptance check greps this whole
#                       file for it, and a prose mention would fail a gate that
#                       is otherwise satisfied.)
#
# NO --exclude DIRECTIVE, AND THAT IS A DERIVED CONCLUSION, NOT AN OMISSION.
#   Re-derived from live `sinfo -h -o "%P %a %D %t %N"` at 2026-08-19T01:33Z:
#     l40s l[06-08] · a100 c007 · nvl n[11-16] · h100 h[11-16]
#     cpu  cpu[053,055-061,063-066,075-077,079]  mix / mix- / alloc
#     cpu  cpu[062,069] drain · cpu[078,080] drain*
#   `migrate_20260818` HAS ALREADY EXECUTED: n03, h04 and n[06-10] no longer
#   appear in sinfo at all, so naming any of them makes sbatch REJECT the job,
#   and a CLI --exclude REPLACES a script directive rather than merging with it
# The four unhealthy cpu nodes are
#   drain/drng, which SLURM already refuses to allocate. Every schedulable cpu
#   node is healthy => the correct exclude list is EMPTY.
#   The one reservation still standing is `migrate_20260825` (2026-08-25T08:00,
#   365 days, 38 nodes = every node this project uses). A 5 h job dispatched now
#   sits far inside it. GPU is deliberately NOT requested: every gate here is
#   CPU-capable via `--synthetic`, and holding a GPU buys nothing.
#
# WALLTIME 5 h. Measured components: 2 x ~54 GB intactness hash (~2-4 min each
#   at the ~450-950 MB/s this pool sustains), 3 squashfs builds (~3.6 GB overlay
#   + 2 x ~9 GB arm images), 2 x ~10-15 GB provenance-gate squashfs reads, and
#   3 CPU ViT forward passes per arm at ~5.4 TFLOP each. Estimated 1-2 h; the
#   remainder is headroom against a 99%-full contended weka pool.
#
# ---------------------------------------------------------------------------
# DELIBERATELY NOT USED -- each named here, in a comment, and nowhere else:
#
#   containers/build_all.sh
#       It rebuilds ALL SEVEN Methods .sif and copies them over
#       containers/task1..7.sif (:170-191). Catastrophic here: containers/ holds
#       the shipped task6_centred.sif, which is one of the six pinned,
#       already-uploaded, unrecoverable TEST artifacts.
#
#   cluster/g4_silent_load_audit.py --task t3
#       Its TASK_SPEC row (:91-94) builds a RESENC resenc_unet_b_clsreg -- the
#       WRONG architecture for a primus container -- and would report a
#       catastrophic mismatch on a perfectly good image (RESEARCH blocker B6).
#       Replaced by the in-container 376/376 strict assert inside
#       load_primus_asserted plus containers/p21_gate.py checks 3-7.
#
#   og_verify_stem   (build-guard function, exit 77)
#       It re-verifies the cx_xmodal 429236 stem SYMLINK -- realpath, sha256,
#       size and mtime -- and this container does not descend from 429236 at
#       all, so calling it would refuse a correct build. It is SKIPPED, LOUDLY,
#       in step (i), and REPLACED there by a live sha256-plus-size
#       re-verification of BOTH primus pretrain stems (733044 and 715576)
#       against cluster/open_track/p21_vit_head_pins.json. That replacement is
#       not a formality: asparagus pretrain writes filename="last" and
# OVERWRITES in place on resume.
#
# ---------------------------------------------------------------------------
# EXIT CODES. Chosen so a code is unambiguously attributable. In-container and
# sub-gate codes are PROPAGATED unchanged rather than re-mapped.
#
#   0     every gate passed on both arms and both intactness receipts are clean
#   90    the pin record was REFUSED, or a staged checkpoint digest/size does
#         not match what the record permits (see the two-digest form below)
#   92    the one-account assertion fired: a second-Synapse-account identifier
#         appears in a file whose bytes reach a submission artifact
#   93    the import smoke test inside a BUILT ARM IMAGE failed
#   94    missing input / cannot create a working directory
#   95    an overlay smoke assert failed (timm or safetensors version, or
#         `import asparagus.modules.networks.primus`) inside the overlay image
#   96    HARD GATE G-prov: a baked /app file's bytes differ from the bytes we
#         staged. The only auditable link between chosen head and shipped head.
#   97    base-image provenance failed, or an `apptainer build` returned non-zero
#   98    a containers/*.sif CHANGED. EMERGENCY: stop and reconcile against
#         cluster/open_track/methods_artifact_pins.json before anything else.
#   99    a gate returned rc 0 but its own JSON does not satisfy the required
#         values (eva_hook_calls / token_count / negative_control_calls /
#         n_state_dict), or a build-result record could not be written
#   79..75 propagated from cluster/open_track/open_build_guard.sh
#   71..77, 2 propagated from containers/p21_gate.py  (74 = THE HEADLESS-MODEL
#         DEFECT; 75 = the negative control did not read zero, which VOIDS the
#         whole gate; 77 = a last.ckpt was staged instead of a best.ckpt)
#   41..48 propagated from cluster/open_track/p21_primus_provenance_gate.py
#         (44 = a forbidden stem digest is present; 48 = that gate's own
#         selftest failed, so it computed NO verdict)
#
# ---------------------------------------------------------------------------
# THE TWO-DIGEST STAGED-CHECKPOINT FORM, pre-specified in an earlier plan so
# the G-timing strip remedy can never be used to LOOSEN this gate under
# deadline pressure. A staged digest is accepted if it equals EITHER
#   (a) the pin record's best_sha256                       -- and then its size
#       must also equal best_size_bytes; or
#   (b) strip_remedy.stripped_sha256, and ONLY when that field is non-null AND
#       state_dict_equivalence_verified is exactly true AND
#       state_dict_equivalence_evidence is present with rc == 0 and
#       n_tensors_matched == 376 and n_tensors_mismatched == 0.
# Anything else REFUSES with exit 90.
#
# STATED HONESTLY, because the honest statement is what makes the design safe:
# form (b) is a REAL widening -- it admits a second, DERIVED digest that a bare
# "staged == best_sha256" assertion would refuse. What compensates is
# measurement, not assertion: the accepted digest must be derived from the
# recorded best.ckpt by a committed, digest-recorded command; the equivalence
# arrives as a recorded rc plus a per-tensor match COUNT rather than a bare
# boolean; and three checks a stripped checkpoint cannot fake still stand --
# G-prov in step (xii) proving baked == staged, p21_gate check 6's three
# pairwise-distinct digests, and check 7's epoch/global_step read from INSIDE
# the image, which a strip leaves untouched and which is therefore the
# discriminator that actually catches a wrong checkpoint.
# As of 2026-08-19 all six stripped_sha256 fields are null, so branch (b) is
# inert and every accepted digest is recorded as accepted_as="best".
#
# USAGE (defaults are correct; every var is overridable)
#     sbatch cluster/slurm/build_t3_vit.slurm
# =============================================================================
set -uo pipefail
export PYTHONUNBUFFERED=1   # 21-05's lesson: block-buffered progress made a slow
                            # step indistinguishable from a hang and cost the
                            # entire diagnosis window.

R=${R:-/scratch/<cluster-user>/cliu238/fomo26}
OUT_DIR="${OUT_DIR:-$R/p21_build}"
GUARD="${GUARD:-$R/cluster/open_track/open_build_guard.sh}"
PINS="${PINS:-$R/cluster/open_track/p21_vit_head_pins.json}"
BASE="${BASE:-$R/geo_build/fomo26_base_pinned.sif}"
BASE_SHA="${BASE_SHA:-6942dabf7854ce3ce5da0351b78b70410807c37132b0c74f91ed85fa9c010afa}"
OVERLAY_DEF="${OVERLAY_DEF:-$R/containers/Apptainer_primus_timm.def}"
WHEELS_DIR="${WHEELS_DIR:-$R/p21_build/wheels}"
PROV_GATE="${PROV_GATE:-$R/cluster/open_track/p21_primus_provenance_gate.py}"
RESULT_DIR="${RESULT_DIR:-$R/cluster/open_track}"

SIF_RECON="task3_vit_recon733044.sif"
SIF_PRED="task3_vit_pred715576.sif"

D="$OUT_DIR"
JID="${SLURM_JOB_ID:-local}"
mkdir -p "$D" "$R/logs" || { echo "FATAL(94): cannot create $D" >&2; exit 94; }
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" || { echo "FATAL(94): cannot create apptainer tmp dirs" >&2; exit 94; }

echo "======================================================================"
echo "build_t3_vit.slurm  job=$JID"
hostname
date -u
echo "R=$R  OUT_DIR=$OUT_DIR"
echo "sif names: $SIF_RECON  and  $SIF_PRED"
echo "======================================================================"
module purge 2>/dev/null || true
command -v apptainer >/dev/null 2>&1 || { echo "FATAL(94): apptainer not on PATH" >&2; exit 94; }
echo "apptainer: $(command -v apptainer)  $(apptainer --version 2>&1)"
echo "python3   : $(command -v python3)  $(python3 -V 2>&1)"
df -h /scratch | tail -1

# ---------------------------------------------------------------------------
echo
echo "### (0) source the Open build guard ###"
# Sourcing a MISSING file under `set -uo pipefail` (no -e) only warns, and the
# guard calls would then fail with rc 127 rather than refusing loudly. Assert first.
[ -f "$GUARD" ] || { echo "FATAL(94): open build guard not found: $GUARD" >&2; exit 94; }
# shellcheck disable=SC1090
source "$GUARD"
og_load_pins

for f in "$PINS" "$BASE" "$OVERLAY_DEF" "$PROV_GATE" \
         "$R/containers/predict_base.py" "$R/containers/task3_vit_predict.py" \
         "$R/containers/p21_gate.py"; do
    [ -f "$f" ] || { echo "FATAL(94): required input missing: $f" >&2; exit 94; }
done
[ -d "$WHEELS_DIR" ] || { echo "FATAL(94): wheels dir missing: $WHEELS_DIR" >&2; exit 94; }
[ -d "$RESULT_DIR" ] || { echo "FATAL(94): result dir missing: $RESULT_DIR" >&2; exit 94; }

# ---------------------------------------------------------------------------
echo
echo "### (0b) ONE-ACCOUNT ASSERTION -- no second Synapse account anywhere ###"
# EVERY submission in this project is SYNAPSE_AUTH_TOKEN as FariaTeam (3591694).
# The forbidden identifiers are the second account's token env-var name, its
# username and its numeric id.
#
# THE PATTERN IS ASSEMBLED FROM FRAGMENTS AT RUN TIME so that no forbidden
# literal appears whole anywhere in this file. Without that, this script would
# always match ITSELF -- the assertion line would carry all three literals --
# and the gate would have to be scoped to exclude the one file most likely to
# be edited, or would fire unconditionally. With the fragments, this script is
# safe to include in its own file list, and it is.
ONE_ACCOUNT_PAT="SYNAPSE_AUTH_TOKEN_""IJEPA|cli""u56|360""6725"
ONE_ACCOUNT_FILES="$R/cluster/slurm/build_t3_vit.slurm $R/containers/task3_vit_predict.py $R/containers/p21_gate.py $R/containers/Apptainer_primus_timm.def"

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
# TWO DEFINITION-FILE GUARDS, both added because the FIRST build that ever ran
# containers/Apptainer_primus_timm.def died at parse time (job 2068601 on
# cpu076, 2026-08-19T01:55Z, exit 97) after 1 m 20 s of intactness hashing.
#
# ROOT CAUSE, isolated by a six-variant bisect on cpu060, not guessed: apptainer
# 1.4.4's definition parser treats ANY line matching optional-whitespace-then-
# percent as a SECTION HEADER. That overlay's own help text wrapped so that an
# indented prose mention of the runscript keyword landed at the start of a line,
# the parser read it as a section whose name carried a trailing period, and the
# build failed with "invalid section(s) specified:" before copying a byte. The
# bisect proved it precisely: dropping the help section parsed, rewording that
# ONE line parsed, and stripping the header comment block did NOT parse -- so
# the header comments were innocent and that single line was the whole cause.
#
# Both guards are mechanical so the defect cannot recur silently in ANY
# definition this script writes, including the per-arm ones.
refuse_indented_percent() {
    local f="$1"
    if grep -qE '^[[:space:]]+%' "$f"; then
        echo "FATAL(94): $f carries an INDENTED percent line. apptainer 1.4.4 reads that" >&2
        echo "           as a section header and the build dies at parse time with" >&2
        echo '           "invalid section(s) specified:". Offending line(s):' >&2
        grep -nE '^[[:space:]]+%' "$f" >&2
        exit 94
    fi
    echo "  DEF OK: no indented percent line in $f"
}

# Refuse a definition whose files section stages anything into a path apptainer
# BIND-MOUNTS over the build rootfs during the post section. MEASURED on cpu060
# 2026-08-19 by a single three-target diagnostic build (job 2068615):
#   /tmp      ->  259:4 /tmp /tmp ... - xfs /dev/nvme0n1p4   ABSENT in post
#   /var/tmp  ->  259:4 /var/tmp  ... - xfs /dev/nvme0n1p4   ABSENT in post
#   /opt      ->  no mountinfo line                          PRESENT, 2 entries
# apptainer logs "Copying wheels to /tmp/..." and the copy really does happen --
# into the rootfs -- and is then hidden by the node-local bind mount, so the post
# section reads an empty directory. That is exactly how job 2068604 died (exit 70)
# with a definition that had just parsed cleanly. The same diagnostic also proved
# a comment line inside a files section is harmless, so comments are NOT to blame.
# Implemented in awk rather than a nested python heredoc: a heredoc inside a
# command substitution inside a function is where this kind of guard breaks.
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
        echo "           The copy WILL happen and WILL then be invisible to the post section." >&2
        echo "           Stage under /opt instead. See the comment above this function." >&2
        exit 94
    fi
    echo "  DEF OK: no bind-shadowed files-section destination in $f"
}

# Parse-probe a definition against a deliberately ABSENT bootstrap source. A
# parse error surfaces in about a second; a successful parse fails immediately
# afterwards on the missing source, so NOTHING is ever built by this probe. This
# turns a 1 m 20 s (overlay) or ~20 min (per-arm, after 5.44 GB of staging)
# failure into a two-second one.
PARSE_PROBE_SRC=/tmp/p21_absent_bootstrap_source_do_not_create.sif
parse_test_def() {
    local f="$1" probe out rc
    [ -e "$PARSE_PROBE_SRC" ] && { echo "FATAL(94): $PARSE_PROBE_SRC exists; the parse probe would build it" >&2; exit 94; }
    probe="$D/.parseprobe_$JID.def"
    sed "s|^From: .*|From: $PARSE_PROBE_SRC|" "$f" > "$probe"
    out=$(apptainer build --fakeroot --arch amd64 "$D/.parseprobe_$JID.sif" "$probe" 2>&1)
    rc=$?
    rm -f "$probe" "$D/.parseprobe_$JID.sif"
    if printf '%s' "$out" | grep -q 'while parsing definition'; then
        echo "FATAL(94): $f does NOT parse as an apptainer definition file:" >&2
        printf '%s\n' "$out" | grep -m3 'FATAL' >&2
        exit 94
    fi
    echo "  DEF PARSE OK: $f (probed against an absent bootstrap source, so nothing was built;"
    echo "                the probe's own rc=$rc is expected non-zero and is not the gate)"
}

# ---------------------------------------------------------------------------
echo
echo "### (i) the build guard's cx_xmodal stem verifier is SKIPPED -- LOUDLY ###"
echo "  SKIPPED ON PURPOSE, not by omission. The build guard's stem verifier"
echo "  (exit 77) re-verifies the cx_xmodal 429236 checkpoint SYMLINK -- its"
echo "  realpath, sha256, size and mtime. THIS CONTAINER DOES NOT DESCEND FROM"
echo "  429236, so calling it would refuse a perfectly correct build. The"
echo "  function is named, with this reasoning, in the comment block at the top"
echo "  of this script. Its REPLACEMENT runs immediately below and is a live"
echo "  measurement, not a formality: asparagus pretrain writes filename=last"
echo "  and OVERWRITES the checkpoint in place on resume, so a resumed pretrain"
echo "  could void either primus stem pin at any moment."
echo
echo "### (i-bis) live re-verification of BOTH primus pretrain stems ###"
STEM_LIST=$(python3 - "$PINS" <<'PYEOF'
import json, shlex, sys
with open(sys.argv[1]) as fh:
    d = json.load(fh)
if d.get("schema") != "p21_vit_head_pins/1":
    sys.stderr.write("pin record schema is %r, expected p21_vit_head_pins/1\n" % (d.get("schema"),))
    sys.exit(1)
stems = d.get("stems")
if not isinstance(stems, dict) or sorted(stems) != ["715576", "733044"]:
    sys.stderr.write("pin record .stems is %r, expected exactly 733044 and 715576\n" % (sorted(stems) if isinstance(stems, dict) else stems,))
    sys.exit(1)
for runid in ("733044", "715576"):
    s = stems[runid]
    for k in ("last_ckpt", "pinned_sha256", "pinned_size_bytes", "arm"):
        if s.get(k) in (None, ""):
            sys.stderr.write("stems.%s.%s is missing\n" % (runid, k)); sys.exit(1)
    print("STEM_%s_PATH=%s" % (runid, shlex.quote(str(s["last_ckpt"]))))
    print("STEM_%s_SHA=%s" % (runid, shlex.quote(str(s["pinned_sha256"]))))
    print("STEM_%s_SIZE=%s" % (runid, shlex.quote(str(s["pinned_size_bytes"]))))
    print("STEM_%s_ARM=%s" % (runid, shlex.quote(str(s["arm"]))))
PYEOF
)
RC=$?
[ "$RC" -eq 0 ] || { echo "FATAL(90): pin record rejected while reading .stems (rc=$RC)" >&2; exit 90; }
eval "$STEM_LIST"
for runid in 733044 715576; do
    eval "p=\$STEM_${runid}_PATH; w=\$STEM_${runid}_SHA; z=\$STEM_${runid}_SIZE; a=\$STEM_${runid}_ARM"
    [ -f "$p" ] || { echo "FATAL(90): primus stem $runid missing on disk: $p" >&2; exit 90; }
    got_sha=$(sha256sum "$p")
    got_sha=${got_sha%% *}
    got_size=$(stat -L -c %s "$p")
    echo "  stem $runid (arm $a)  size=$got_size  sha256=$got_sha"
    [ "$got_sha" = "$w" ] || { echo "FATAL(90): stem $runid sha256 $got_sha != pinned $w -- the pretrain checkpoint MOVED." >&2; exit 90; }
    [ "$got_size" = "$z" ] || { echo "FATAL(90): stem $runid size $got_size != pinned $z" >&2; exit 90; }
    echo "  STEM $runid OK (matches p21_vit_head_pins.json)"
done

# ---------------------------------------------------------------------------
echo
echo "### (ii) og_refuse_collision on BOTH output names ###"
og_refuse_collision "$OUT_DIR" "$SIF_RECON"
og_refuse_collision "$OUT_DIR" "$SIF_PRED"

# ---------------------------------------------------------------------------
echo
echo "### (iii) Methods-intactness receipt, BEFORE (hashes ~54 GB) ###"
# The only check that can catch an overwrite of six unrecoverable TEST
# artifacts. All six sit at exactly the default output path of their own build
# script and all twelve TEST quotas are consumed, so an overwrite cannot be
# undone. Paid once for both arms.
og_assert_methods_intact before

# ---------------------------------------------------------------------------
echo
echo "### (iv) invariant guard -- containers/*.sif sha256 BEFORE ###"
sha256sum "$R"/containers/*.sif > "$D/sif_before_$JID.txt" || { echo "FATAL(94): cannot hash containers/*.sif" >&2; exit 94; }
cat "$D/sif_before_$JID.txt"

# ---------------------------------------------------------------------------
echo
echo "### (v) base image provenance (READ ONLY -- never rebuilt here) ###"
GOT_BASE=$(sha256sum "$BASE")
GOT_BASE=${GOT_BASE%% *}
BASE_SIZE=$(stat -L -c %s "$BASE")
echo "  base = $BASE"
echo "  size = $BASE_SIZE"
echo "  sha256 = $GOT_BASE"
[ "$GOT_BASE" = "$BASE_SHA" ] || {
    echo "FATAL(97): base sha256 $GOT_BASE != pinned $BASE_SHA" >&2
    echo "           Ten built artifacts assert this digest, six of them already" >&2
    echo "           uploaded to TOTAL=1 Open TEST queues. REFUSING." >&2
    exit 97; }
echo "  BASE OK -- the image task3_geo / task4_geo / task5_probe / task2_armB and the"
echo "  six Open TEST containers were all built from."

# ---------------------------------------------------------------------------
echo
echo "### (vi) build the timm/safetensors OVERLAY once, then smoke it ###"
CTXO="$D/ctx_overlay"
rm -rf "$CTXO"
mkdir -p "$CTXO" || { echo "FATAL(94): cannot create $CTXO" >&2; exit 94; }
cp -r "$WHEELS_DIR" "$CTXO/wheels" || { echo "FATAL(94): cannot stage wheels into the build context" >&2; exit 94; }
echo "  staged wheels:"
sha256sum "$CTXO"/wheels/*.whl
N_WHL=0
for w in "$CTXO"/wheels/*.whl; do N_WHL=$((N_WHL + 1)); done
[ "$N_WHL" -eq 2 ] || { echo "FATAL(94): expected exactly 2 wheels in the build context, found $N_WHL" >&2; exit 94; }

# {{BASE}} substitution. An UNSUBSTITUTED placeholder is fail-closed (apptainer
# cannot open a file literally named with the placeholder), but assert anyway.
sed "s|{{BASE}}|$BASE|g" "$OVERLAY_DEF" > "$CTXO/overlay.def" || { echo "FATAL(94): sed substitution failed" >&2; exit 94; }
if grep -q '{{BASE}}' "$CTXO/overlay.def"; then
    echo "FATAL(94): the base placeholder was not substituted in overlay.def" >&2; exit 94
fi
grep -n '^From:' "$CTXO/overlay.def"
# This layer must NOT be runnable: it is not a submission artifact. A runscript
# section here would make it look like one.
if grep -q '^%runscript' "$CTXO/overlay.def"; then
    echo "FATAL(94): the overlay definition declares a runscript section; this layer must not be runnable" >&2; exit 94
fi
refuse_indented_percent "$CTXO/overlay.def"
refuse_bind_shadowed_files_dest "$CTXO/overlay.def"
parse_test_def "$CTXO/overlay.def"
OVERLAY_DEF_SHA=$(sha256sum "$CTXO/overlay.def"); OVERLAY_DEF_SHA=${OVERLAY_DEF_SHA%% *}
OVERLAY_SRC_SHA=$(sha256sum "$OVERLAY_DEF"); OVERLAY_SRC_SHA=${OVERLAY_SRC_SHA%% *}
echo "  overlay .def source sha256 = $OVERLAY_SRC_SHA"
echo "  overlay .def staged sha256 = $OVERLAY_DEF_SHA"

OVERLAY_SIF="$D/fomo26_base_primus.sif"
rm -f "$OVERLAY_SIF"
echo "  BUILD COMMAND: apptainer build --fakeroot --arch amd64 $OVERLAY_SIF $CTXO/overlay.def"
( cd "$CTXO" && apptainer build --fakeroot --arch amd64 "$OVERLAY_SIF" "$CTXO/overlay.def" ) \
    > "$D/build_overlay_$JID.log" 2>&1
RC_OVERLAY_BUILD=$?
tail -40 "$D/build_overlay_$JID.log"
echo "  overlay build rc=$RC_OVERLAY_BUILD"
[ "$RC_OVERLAY_BUILD" -eq 0 ] || { echo "FATAL(97): the overlay build FAILED -- see $D/build_overlay_$JID.log" >&2; exit 97; }
[ -f "$OVERLAY_SIF" ] || { echo "FATAL(97): the overlay build produced no image at $OVERLAY_SIF" >&2; exit 97; }
OVERLAY_SHA=$(sha256sum "$OVERLAY_SIF"); OVERLAY_SHA=${OVERLAY_SHA%% *}
OVERLAY_SIZE=$(stat -L -c %s "$OVERLAY_SIF")
echo "  overlay image: size=$OVERLAY_SIZE  sha256=$OVERLAY_SHA"

# Two smoke asserts with the rc captured DIRECTLY on the next line, never
# through a pipe. This closes pitfall P2: `apptainer build` succeeds even when
# the model class cannot import, because NOTHING imports primus during a build.
echo "  -- overlay smoke 1: timm and safetensors versions --"
apptainer exec "$OVERLAY_SIF" python3 -c "import timm, safetensors, importlib.metadata as m; print('timm', m.version('timm'), timm.__version__); print('safetensors', m.version('safetensors'), safetensors.__version__); assert timm.__version__ == '1.0.14', timm.__version__; assert safetensors.__version__ == '0.7.0', safetensors.__version__" > "$D/overlay_smoke_versions_$JID.log" 2>&1
RC_OVERLAY_VER=$?
cat "$D/overlay_smoke_versions_$JID.log"
echo "  rc=$RC_OVERLAY_VER"
[ "$RC_OVERLAY_VER" -eq 0 ] || { echo "FATAL(95): timm/safetensors version smoke FAILED in the overlay image" >&2; exit 95; }

echo "  -- overlay smoke 2: import asparagus.modules.networks.primus --"
apptainer exec "$OVERLAY_SIF" python3 -c "import asparagus.modules.networks.primus as p; assert hasattr(p, 'primus_m_clsreg'), sorted(n for n in dir(p) if 'primus' in n); print('primus import OK; primus_m_clsreg present')" > "$D/overlay_smoke_primus_$JID.log" 2>&1
RC_OVERLAY_PRIMUS=$?
cat "$D/overlay_smoke_primus_$JID.log"
echo "  rc=$RC_OVERLAY_PRIMUS"
[ "$RC_OVERLAY_PRIMUS" -eq 0 ] || { echo "FATAL(95): the primus import FAILED in the overlay image -- pitfall P2 caught at build time, exactly where it belongs" >&2; exit 95; }
echo "  OVERLAY OK."

# ---------------------------------------------------------------------------
# PER-ARM LOOP. Everything from here to (xviii) runs once per SSL objective family.
# ---------------------------------------------------------------------------
FINAL_LINES=""
for ARM in recon pred; do
    case "$ARM" in
        recon) STEM_RUNID=733044; LEAF_TOKEN=p20_b1_wiringfix; SIF_NAME="$SIF_RECON"; RUNS_JSON=b1_runs.json ;;
        pred)  STEM_RUNID=715576; LEAF_TOKEN=p20_b3_ijepa;    SIF_NAME="$SIF_PRED";  RUNS_JSON=b3_arm_runs.json ;;
        *) echo "FATAL(94): unknown arm $ARM" >&2; exit 94 ;;
    esac
    B="$D/ctx_$ARM"
    SIF="$D/$SIF_NAME"
    DEF="$B/task3_vit_$ARM.def"
    echo
    echo "######################################################################"
    echo "### ARM=$ARM  STEM_RUNID=$STEM_RUNID  LEAF_TOKEN=$LEAF_TOKEN"
    echo "### SIF_NAME=$SIF_NAME  RUNS_JSON=$RUNS_JSON"
    echo "######################################################################"
    rm -rf "$B"
    mkdir -p "$B" || { echo "FATAL(94): cannot create $B" >&2; exit 94; }

    # -----------------------------------------------------------------------
    echo
    echo "### ($ARM vii) resolve the three best.ckpt FROM the pin record ###"
    # Never hand-transcribed, mirroring build_t3_geo_cxxmodal.slurm:118-152.
    # Fails CLOSED on schema, on a per-head arm/stem literal, on a missing seed,
    # and on any of A3's four path tokens. Also emits the two-digest accept set.
    HEADS=$(python3 - "$PINS" "$ARM" "$STEM_RUNID" "$LEAF_TOKEN" "$RUNS_JSON" <<'PYEOF'
import json, shlex, sys

pins_path, arm, stem, leaf, runs_json = sys.argv[1:6]
with open(pins_path) as fh:
    d = json.load(fh)

def die(msg):
    sys.stderr.write(msg.rstrip() + "\n")
    sys.exit(1)

if d.get("schema") != "p21_vit_head_pins/1":
    die("pin record schema is %r, expected the literal 'p21_vit_head_pins/1'" % (d.get("schema"),))
top_arm = d.get("arm")
if top_arm is not None and top_arm != arm:
    die("pin record top-level arm is %r but this build is arm %r" % (top_arm, arm))
if d.get("selector") != "best.ckpt":
    die("pin record selector is %r, expected 'best.ckpt'" % (d.get("selector"),))
if d.get("n_state_dict_expected") != 376:
    die("pin record n_state_dict_expected is %r, expected 376" % (d.get("n_state_dict_expected"),))
src = (d.get("source_records") or {}).get(arm) or {}
if not str(src.get("path", "")).endswith(runs_json):
    die("pin record source_records.%s.path is %r, which does not end in %r"
        % (arm, src.get("path"), runs_json))
if str(src.get("stem")) != stem:
    die("pin record source_records.%s.stem is %r, expected %r" % (arm, src.get("stem"), stem))

heads = d.get("heads")
if not isinstance(heads, list) or not heads:
    die("pin record carries no non-empty `heads` array")

chosen = {}
for i, h in enumerate(heads):
    if not isinstance(h, dict):
        die("heads[%d] is not an object" % i)
    if h.get("arm") != arm:
        continue
    seed = h.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed not in (0, 1, 2):
        die("heads[%d] seed is %r, expected an int in 0..2" % (i, seed))
    if seed in chosen:
        die("arm %s pins seed %d twice" % (arm, seed))
    if str(h.get("stem")) != stem:
        die("heads[%d] (seed %d) stem is %r, expected %r" % (i, seed, h.get("stem"), stem))
    if h.get("n_state_dict") != 376:
        die("heads[%d] (seed %d) n_state_dict is %r, expected 376" % (i, seed, h.get("n_state_dict")))
    ck = str(h.get("best_ckpt") or "")
    rid = h.get("run_id")
    for token in ("root=p20__stem=%s" % stem, "leaf=%s_s%d" % (leaf, seed),
                  "run_id=%s" % rid, "/checkpoints/best.ckpt"):
        if token not in ck:
            die("heads[%d] (seed %d) best_ckpt lacks the required path token %r:\n  %s"
                % (i, seed, token, ck))
    best_sha = str(h.get("best_sha256") or "")
    if len(best_sha) != 64:
        die("heads[%d] (seed %d) best_sha256 is not a 64-hex digest: %r" % (i, seed, h.get("best_sha256")))
    size = h.get("best_size_bytes")
    if not isinstance(size, int) or size <= 0:
        die("heads[%d] (seed %d) best_size_bytes is %r" % (i, seed, size))
    for k in ("best_epoch", "best_global_step"):
        if not isinstance(h.get(k), int) or isinstance(h.get(k), bool):
            die("heads[%d] (seed %d) %s is %r -- epoch and global_step are the ONLY "
                "discriminators between best.ckpt and last.ckpt, whose sizes are identical"
                % (i, seed, k, h.get(k)))

    # ---- the TWO-DIGEST form. See the header block. A non-null stripped digest
    # ---- is admitted ONLY against a re-checked evidence OBJECT, never a boolean.
    alt = ""
    sr = h.get("strip_remedy")
    if isinstance(sr, dict) and sr.get("stripped_sha256") is not None:
        stripped = sr.get("stripped_sha256")
        if not isinstance(stripped, str) or len(stripped) != 64:
            die("heads[%d] (seed %d) strip_remedy.stripped_sha256 is %r, not a 64-hex digest"
                % (i, seed, stripped))
        if sr.get("state_dict_equivalence_verified") is not True:
            die("heads[%d] (seed %d) strip_remedy.stripped_sha256 is non-null but "
                "state_dict_equivalence_verified is %r, not exactly true. REFUSING."
                % (i, seed, sr.get("state_dict_equivalence_verified")))
        ev = sr.get("state_dict_equivalence_evidence")
        if not isinstance(ev, dict):
            die("heads[%d] (seed %d) strip_remedy evidence object is %r, not an object. "
                "A bare boolean flag is a self-certifying claim and is not admissible."
                % (i, seed, ev))
        rc_val = ev.get("rc")
        if isinstance(rc_val, bool) or not isinstance(rc_val, int) or rc_val != 0:
            die("heads[%d] (seed %d) strip_remedy evidence rc is %r, expected the INTEGER 0 "
                "(the boolean False and the string \"0\" both REFUSE)" % (i, seed, rc_val))
        if ev.get("n_tensors_matched") != 376 or ev.get("n_tensors_mismatched") != 0:
            die("heads[%d] (seed %d) strip_remedy evidence reports matched=%r mismatched=%r, "
                "expected 376 and 0" % (i, seed, ev.get("n_tensors_matched"), ev.get("n_tensors_mismatched")))
        if not str(ev.get("command") or "").strip():
            die("heads[%d] (seed %d) strip_remedy evidence carries no command" % (i, seed))
        if str(sr.get("source_sha256")) != best_sha:
            die("heads[%d] (seed %d) strip_remedy.source_sha256 %r is not this head's best_sha256"
                % (i, seed, sr.get("source_sha256")))
        alt = stripped

    chosen[seed] = (ck, best_sha, size, alt, rid, h.get("best_epoch"), h.get("best_global_step"))

if sorted(chosen) != [0, 1, 2]:
    die("arm %s resolves seeds %r, expected exactly 0, 1 and 2" % (arm, sorted(chosen)))
shas = [chosen[s][1] for s in (0, 1, 2)]
if len(set(shas)) != 3:
    die("arm %s pins non-distinct best digests %r -- that is one head baked three times" % (arm, shas))
rids = [chosen[s][4] for s in (0, 1, 2)]
if len(set(rids)) != 3:
    die("arm %s pins non-distinct run_ids %r" % (arm, rids))

for s in (0, 1, 2):
    ck, sha, size, alt, rid, ep, gs = chosen[s]
    print("H%d_CKPT=%s" % (s, shlex.quote(ck)))
    print("H%d_WANT=%s" % (s, shlex.quote(sha)))
    print("H%d_SIZE=%s" % (s, shlex.quote(str(size))))
    print("H%d_ALT=%s" % (s, shlex.quote(alt)))
    print("H%d_RUNID=%s" % (s, shlex.quote(str(rid))))
    print("H%d_EPOCH=%s" % (s, shlex.quote(str(ep))))
    print("H%d_STEP=%s" % (s, shlex.quote(str(gs))))
print("HEAD_RUNIDS=%s" % shlex.quote(",".join(str(chosen[s][4]) for s in (0, 1, 2))))
PYEOF
)
    RC=$?
    [ "$RC" -eq 0 ] || { echo "FATAL(90): pin record REFUSED for arm $ARM (rc=$RC)" >&2; exit 90; }
    eval "$HEADS"
    echo "  head run_ids in seed order: $HEAD_RUNIDS"

    STAGED_SHAS=""
    ACCEPTED_AS=""
    for s in 0 1 2; do
        eval "ck=\$H${s}_CKPT; want=\$H${s}_WANT; size=\$H${s}_SIZE; alt=\$H${s}_ALT; rid=\$H${s}_RUNID; ep=\$H${s}_EPOCH; gs=\$H${s}_STEP"
        echo "  seed $s  run_id=$rid  epoch=$ep  global_step=$gs"
        echo "    src = $ck"
        [ -f "$ck" ] || { echo "FATAL(90): seed $s best.ckpt not readable: $ck" >&2; exit 90; }
        cp "$ck" "$B/model_seed$s.ckpt" || { echo "FATAL(94): could not stage seed $s" >&2; exit 94; }
        got=$(sha256sum "$B/model_seed$s.ckpt"); got=${got%% *}
        gsize=$(stat -L -c %s "$B/model_seed$s.ckpt")
        echo "    staged model_seed$s.ckpt  size=$gsize  sha256=$got"
        if [ "$got" = "$want" ]; then
            [ "$gsize" = "$size" ] || { echo "FATAL(90): seed $s staged size $gsize != pinned $size" >&2; exit 90; }
            echo "    ACCEPTED as the recorded best.ckpt (digest AND size match the pin)."
            ACCEPTED_AS="$ACCEPTED_AS best"
        elif [ -n "$alt" ] && [ "$got" = "$alt" ]; then
            # Branch (b) of the two-digest form. Every gating condition on the
            # evidence object was already re-checked by the resolver above; a
            # non-admissible strip_remedy never reaches here because it dies there.
            [ "$gsize" -ge 104857600 ] || { echo "FATAL(90): seed $s stripped file is $gsize bytes, below the 100 MiB floor -- 376 tensors of primus_m_clsreg cannot serialise that small" >&2; exit 90; }
            echo "    ACCEPTED as the DERIVED stripped checkpoint (evidence object re-checked: rc 0, 376 matched, 0 mismatched)."
            ACCEPTED_AS="$ACCEPTED_AS stripped"
        else
            echo "FATAL(90): seed $s staged sha256 $got matches NEITHER the pinned best_sha256" >&2
            echo "           ($want) nor an admissible strip_remedy.stripped_sha256." >&2
            echo "           The file on disk is not the head the pin record names." >&2
            exit 90
        fi
        STAGED_SHAS="$STAGED_SHAS $got"
        eval "H${s}_STAGED=\$got; H${s}_STAGED_SIZE=\$gsize"
    done
    # Pairwise distinctness of what actually got staged (not merely of the pins).
    N_DISTINCT=$(printf '%s\n' $STAGED_SHAS | sort -u | wc -l | tr -d ' ')
    [ "$N_DISTINCT" -eq 3 ] || { echo "FATAL(90): the three STAGED digests are not pairwise distinct ($N_DISTINCT distinct) -- one checkpoint was staged more than once" >&2; exit 90; }
    echo "  three staged digests are pairwise distinct."

    # -----------------------------------------------------------------------
    echo
    echo "### ($ARM viii) og_refuse_v3_digest + og_refuse_forbidden_digest per head ###"
    for s in 0 1 2; do
        og_refuse_v3_digest "$B/model_seed$s.ckpt"
        og_refuse_forbidden_digest "$B/model_seed$s.ckpt"
    done

    # -----------------------------------------------------------------------
    echo
    echo "### ($ARM ix) stage the four code/record files ###"
    # Each stage is its own statement with the rc read on the next line -- deliberately
    # NOT `cp ... || { ... }`. An acceptance check on this script forbids any pipe
    # character on a line naming the gate, precisely so that no gate invocation can ever
    # be written as a pipeline whose exit status belongs to the last command.
    stage_one() {
        cp "$1" "$2"
        local rc=$?
        [ "$rc" -eq 0 ] || { echo "FATAL(94): cannot stage $1 into the build context (rc=$rc)" >&2; exit 94; }
    }
    stage_one "$R/containers/predict_base.py"      "$B/predict_base.py"
    stage_one "$R/containers/task3_vit_predict.py" "$B/task3_vit_predict.py"
    stage_one "$R/containers/p21_gate.py"          "$B/p21_gate.py"
    stage_one "$PINS"                              "$B/p21_vit_head_pins.json"
    PB_SHA=$(sha256sum "$B/predict_base.py");        PB_SHA=${PB_SHA%% *}
    PY_SHA=$(sha256sum "$B/task3_vit_predict.py");   PY_SHA=${PY_SHA%% *}
    GT_SHA=$(sha256sum "$B/p21_gate.py");            GT_SHA=${GT_SHA%% *}
    PN_SHA=$(sha256sum "$B/p21_vit_head_pins.json"); PN_SHA=${PN_SHA%% *}
    echo "  predict_base.py        $PB_SHA"
    echo "  task3_vit_predict.py   $PY_SHA"
    echo "  the primus gate        $GT_SHA"
    echo "  p21_vit_head_pins.json $PN_SHA"

    # -----------------------------------------------------------------------
    echo
    echo "### ($ARM x) write the per-arm .def ###"
    cat > "$DEF" <<EOF
Bootstrap: localimage
From: $OVERLAY_SIF

%files
    task3_vit_predict.py    /app/predict.py
    predict_base.py         /app/predict_base.py
    p21_gate.py             /app/p21_gate.py
    p21_vit_head_pins.json  /app/p21_vit_head_pins.json
    model_seed0.ckpt        /app/model_seed0.ckpt
    model_seed1.ckpt        /app/model_seed1.ckpt
    model_seed2.ckpt        /app/model_seed2.ckpt

%runscript
    exec python /app/predict.py "\$@"

%labels
    Task 3-open-primus-$ARM
    Track Open
    StemRunId $STEM_RUNID
    HeadRunIds $HEAD_RUNIDS
    HeadSeeds 0,1,2
    Selector best.ckpt
    Network primus_m_clsreg-late_fusion-160cube-1mm-conform
    Ensemble 3-seed-prediction-mean-scalar-years
    BaseSha256 $BASE_SHA
    OverlaySha256 $OVERLAY_SHA
    Architecture amd64
    Phase 21-06
EOF
    cat "$DEF"
    # The generated .def is a file whose bytes reach a submission artifact, so it
    # joins the one-account file list the moment it exists.
    assert_one_account "$DEF"
    refuse_indented_percent "$DEF"
    refuse_bind_shadowed_files_dest "$DEF"
    # The per-arm image, unlike the overlay, MUST be runnable: the organizers
    # invoke it through its runscript. Exactly one declaration, never zero.
    N_RUN=$(grep -c '^%runscript' "$DEF")
    [ "$N_RUN" -eq 1 ] || { echo "FATAL(94): the $ARM definition declares $N_RUN runscript sections, expected exactly 1" >&2; exit 94; }
    parse_test_def "$DEF"

    # -----------------------------------------------------------------------
    echo
    echo "### ($ARM xi) build ###"
    rm -f "$SIF"
    echo "  BUILD COMMAND: apptainer build --fakeroot --arch amd64 $SIF $DEF"
    ( cd "$B" && apptainer build --fakeroot --arch amd64 "$SIF" "$DEF" ) \
        > "$D/build_${ARM}_$JID.log" 2>&1
    RC_BUILD=$?
    tail -30 "$D/build_${ARM}_$JID.log"
    echo "  arm image build rc=$RC_BUILD"
    [ "$RC_BUILD" -eq 0 ] || { echo "FATAL(97): the arm image build FAILED for arm $ARM -- see $D/build_${ARM}_$JID.log" >&2; exit 97; }
    [ -f "$SIF" ] || { echo "FATAL(97): the build produced no image at $SIF" >&2; exit 97; }
    SIF_SHA=$(sha256sum "$SIF"); SIF_SHA=${SIF_SHA%% *}
    SIF_SIZE=$(stat -L -c %s "$SIF")
    SIF_BUILT_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    echo "  built: size=$SIF_SIZE  sha256=$SIF_SHA  utc=$SIF_BUILT_UTC"
    echo "  uname -m inside: $(apptainer exec "$SIF" uname -m)"

    # -----------------------------------------------------------------------
    echo
    echo "### ($ARM xii) HARD GATE G-prov -- the SEVEN baked /app files are the ones we staged ###"
    GPROV_BAD=0
    BAKED_LIST="$D/baked_${ARM}_$JID.txt"
    : > "$BAKED_LIST"
    gprov_one() {
        local appfile="$1" want="$2" got
        got=$(apptainer exec "$SIF" sha256sum "$appfile")
        local rc=$?
        got=${got%% *}
        if [ "$rc" -ne 0 ] || [ -z "$got" ]; then
            echo "FATAL(96): could not hash $appfile inside the image (rc=$rc)" >&2
            GPROV_BAD=1
            return
        fi
        printf '%s  %s\n' "$got" "$appfile" >> "$BAKED_LIST"
        if [ "$got" = "$want" ]; then
            echo "  OK   $appfile  $got"
        else
            echo "FATAL(96): baked $appfile is $got but the staged bytes were $want" >&2
            GPROV_BAD=1
        fi
    }
    gprov_one /app/predict.py             "$PY_SHA"
    gprov_one /app/predict_base.py        "$PB_SHA"
    gprov_one /app/p21_gate.py            "$GT_SHA"
    gprov_one /app/p21_vit_head_pins.json "$PN_SHA"
    for s in 0 1 2; do
        eval "st=\$H${s}_STAGED"
        gprov_one "/app/model_seed$s.ckpt" "$st"
    done
    [ "$GPROV_BAD" -eq 0 ] || exit 96
    N_BAKED=$(wc -l < "$BAKED_LIST" | tr -d ' ')
    [ "$N_BAKED" -eq 7 ] || { echo "FATAL(96): G-prov measured $N_BAKED of 7 baked /app files" >&2; exit 96; }
    echo "  G-prov PASSED -- all 7 baked /app files carry exactly the staged bytes."

    # -----------------------------------------------------------------------
    echo
    echo "### ($ARM xiii) HARD GATE import smoke INSIDE the built image ###"
    # Cheap, and run BEFORE the expensive gates so a broken image fails in seconds.
    apptainer exec "$SIF" python3 -c "
import sys
sys.path.insert(0, '/app')
import timm, safetensors
import predict as w
import predict_base as pb
from asparagus.modules.networks.primus import primus_m_clsreg
print('timm', timm.__version__, 'safetensors', safetensors.__version__)
print('VIT_TARGET', w.VIT_TARGET, 'tokens', w.VIT_EXPECTED_TOKENS, 'tensors', w.VIT_EXPECTED_TENSORS)
print('T3_TRAINED_SPACING', tuple(float(x) for x in pb.T3_TRAINED_SPACING))
print('SEED_CKPTS', w.SEED_CKPTS)
assert callable(primus_m_clsreg)
" > "$D/import_smoke_${ARM}_$JID.log" 2>&1
    RC_IMPORT=$?
    cat "$D/import_smoke_${ARM}_$JID.log"
    echo "  import smoke rc=$RC_IMPORT"
    [ "$RC_IMPORT" -eq 0 ] || { echo "FATAL(93): the import smoke test FAILED inside the built $ARM image" >&2; exit 93; }

    # -----------------------------------------------------------------------
    echo
    echo "### ($ARM xiv) HARD GATE the primus gate -- eva POSITIVE control ###"
    # stdout is a single JSON object and nothing else, so a plain > redirect
    # yields parseable output AND preserves $?. NEVER a tee, NEVER a grep: a
    # pipeline's exit status is the LAST command's, which has already turned a
    # real failure into "ALL GATES PASSED" once in this repo.
    # Cost expectation: three heavy ViT forwards on CPU (8000 tokens x 16 blocks
    # x dim 864, ~5.4 TFLOP each) plus one early-fusion forward. MINUTES.
    GATE_JSON="$D/gate_${ARM}_$JID.json"
    apptainer exec "$SIF" python3 /app/p21_gate.py --synthetic --device cpu > "$GATE_JSON" 2> "$D/gate_${ARM}_$JID.err"
    RC_GATE=$?
    cat "$D/gate_${ARM}_$JID.err"
    echo "  gate rc=$RC_GATE"
    if [ "$RC_GATE" -ne 0 ]; then
        echo "FATAL: the primus gate FAILED for arm $ARM with rc=$RC_GATE. Propagating that code." >&2
        echo "       71 conform spacing · 72 geometry · 73 strict 376/376 load ·" >&2
        echo "       74 THE HEADLESS-MODEL DEFECT (eva hook never fired) ·" >&2
        echo "       75 the negative control did not read zero => THE WHOLE GATE IS VOID ·" >&2
        echo "       76 two heads are the same file · 77 a last.ckpt was staged, or a pins problem ·" >&2
        echo "       2 usage/device disagreement. DO NOT LOOSEN ANY OF THESE." >&2
        head -60 "$GATE_JSON" >&2
        exit "$RC_GATE"
    fi
    python3 - "$GATE_JSON" "$ARM" <<'PYEOF'
import json, sys
path, arm = sys.argv[1], sys.argv[2]
with open(path) as fh:
    d = json.load(fh)
bad = []
if d.get("verdict") != "PASS":
    bad.append("verdict is %r, expected PASS" % (d.get("verdict"),))
calls = d.get("eva_hook_calls")
if not isinstance(calls, int) or isinstance(calls, bool) or calls < 1:
    bad.append("eva_hook_calls is %r, required >= 1 (a headless late_fusion=False "
               "container is SHAPE-INVISIBLE and this hook is the only instrument "
               "that can see it)" % (calls,))
tokens = d.get("token_count")
if tokens != 8000:
    bad.append("token_count is %r, required exactly 8000 = (160/8)^3" % (tokens,))
neg = d.get("negative_control_calls")
if neg != 0:
    bad.append("negative_control_calls is %r, required exactly 0 -- without a zero "
               "reading the positive control is a decoration, not a gate" % (neg,))
heads = d.get("heads") or []
if len(heads) != 3:
    bad.append("the gate reports %d heads, expected 3" % len(heads))
for h in heads:
    if h.get("n_state_dict") != 376:
        bad.append("seed %r reports n_state_dict %r, expected 376" % (h.get("seed"), h.get("n_state_dict")))
    if h.get("late_fusion") is not True:
        bad.append("seed %r reports late_fusion %r, expected True" % (h.get("seed"), h.get("late_fusion")))
if d.get("arm") != arm:
    bad.append("the gate resolved the baked digests to arm %r but this build is arm %r "
               "-- the wrong arm's heads were staged" % (d.get("arm"), arm))
if d.get("digests_distinct") is not True:
    bad.append("digests_distinct is %r" % (d.get("digests_distinct"),))
if bad:
    sys.stderr.write("GATE JSON ASSERTION FAILED:\n  " + "\n  ".join(bad) + "\n")
    sys.exit(1)
print("  gate JSON OK: eva_hook_calls=%s  token_count=%s  negative_control_calls=%s  "
      "n_state_dict=%s  arm=%s" % (d["eva_hook_calls"], d["token_count"],
      d["negative_control_calls"], [h.get("n_state_dict") for h in heads], d.get("arm")))
PYEOF
    RC=$?
    [ "$RC" -eq 0 ] || { echo "FATAL(99): the primus gate returned rc 0 but its JSON does not satisfy the required values" >&2; exit 99; }

    # -----------------------------------------------------------------------
    echo
    echo "### ($ARM xv) HARD GATE the NEGATIVE-CONTROL DEMONSTRATION ###"
    # Its purpose is to put a demonstration that this gate CAN read zero -- and
    # therefore CAN fail -- into the build log itself. A late_fusion=False twin is
    # built from the SAME checkpoint, must load 376/376 just as cleanly (proving
    # strict loading is blind here), and its eva hook must observe EXACTLY 0 calls.
    NEG_JSON="$D/gate_negctl_${ARM}_$JID.json"
    apptainer exec "$SIF" python3 /app/p21_gate.py --negative-control-only --synthetic --device cpu > "$NEG_JSON" 2> "$D/gate_negctl_${ARM}_$JID.err"
    RC_NEG=$?
    cat "$D/gate_negctl_${ARM}_$JID.err"
    echo "  negative-control demonstration rc=$RC_NEG"
    cat "$NEG_JSON"
    if [ "$RC_NEG" -ne 0 ]; then
        echo "FATAL: the negative-control demonstration FAILED for arm $ARM with rc=$RC_NEG." >&2
        echo "       rc 75 means the hook did NOT read zero on a headless net, which VOIDS" >&2
        echo "       the positive control too. Re-derive the gate before trusting anything." >&2
        exit "$RC_NEG"
    fi
    python3 - "$NEG_JSON" <<'PYEOF'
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
if d.get("negative_control_matched") != 376 or d.get("negative_control_own") != 376:
    bad.append("the headless twin loaded %r of %r tensors, expected 376 of 376 -- if it "
               "cannot load cleanly, late_fusion is NOT shape-interchangeable at "
               "input_channels=1 and the whole gate needs re-deriving"
               % (d.get("negative_control_matched"), d.get("negative_control_own")))
if (d.get("checks") or {}).get("5_eva_negative_control") != "ok":
    bad.append("checks.5_eva_negative_control is %r" % ((d.get("checks") or {}).get("5_eva_negative_control"),))
if bad:
    sys.stderr.write("NEGATIVE-CONTROL JSON ASSERTION FAILED:\n  " + "\n  ".join(bad) + "\n")
    sys.exit(1)
print("  DEMONSTRATED: a late_fusion=False twin loaded %s/%s tensors from the SAME "
      "checkpoint and its eva hook fired %s times. The hook CAN read zero, so the "
      "positive control in step (xiv) is a gate and not a decoration."
      % (d["negative_control_matched"], d["negative_control_own"], d["negative_control_calls"]))
PYEOF
    RC=$?
    [ "$RC" -eq 0 ] || { echo "FATAL(99): the negative-control demonstration returned rc 0 but its JSON does not satisfy the required values" >&2; exit 99; }

    # -----------------------------------------------------------------------
    echo
    echo "### ($ARM xvi) HARD GATE the primus provenance gate ###"
    # Reads the BAKED bytes from inside the image, enumerates every /app digest and
    # every file at or above 100 MiB, and positively REFUSES the v3 and cx_xmodal
    # stem digests. Complements the guard's per-file digest refusals rather than
    # replacing them. Reads ~10-15 GB of squashfs: minutes, not a hang.
    PROV_JSON="$D/prov_${ARM}_$JID.json"
    python3 "$PROV_GATE" --sif "$SIF" --pins "$PINS" --arm "$ARM" --staged-dir "$B" --out "$PROV_JSON"
    RC_PROV=$?
    echo "  provenance gate rc=$RC_PROV"
    if [ "$RC_PROV" -ne 0 ]; then
        echo "FATAL: the primus provenance gate REFUSED arm $ARM with rc=$RC_PROV. Propagating." >&2
        echo "       41 A1 digest unpinned · 42 A2 not pairwise distinct · 43 A3 path token ·" >&2
        echo "       44 A4 A FORBIDDEN STEM IS PRESENT (disqualification-level) ·" >&2
        echo "       45 A5 wrong /app checkpoint count or size · 46 A6 record rejected ·" >&2
        echo "       47 measurement failure · 48 the gate's own selftest failed, so it" >&2
        echo "       computed NO verdict at all." >&2
        exit "$RC_PROV"
    fi

    # -----------------------------------------------------------------------
    echo
    echo "### ($ARM xvii) write the build-result record FROM MEASURED VALUES ###"
    RESULT_JSON="$RESULT_DIR/p21_build_result_$ARM.json"
    P21_ARM="$ARM" P21_SIF="$SIF" P21_SIF_NAME="$SIF_NAME" P21_SIF_SHA="$SIF_SHA" \
    P21_SIF_SIZE="$SIF_SIZE" P21_SIF_BUILT="$SIF_BUILT_UTC" \
    P21_OVERLAY="$OVERLAY_SIF" P21_OVERLAY_SHA="$OVERLAY_SHA" P21_OVERLAY_SIZE="$OVERLAY_SIZE" \
    P21_OVERLAY_DEF_SRC_SHA="$OVERLAY_SRC_SHA" P21_OVERLAY_DEF_STAGED_SHA="$OVERLAY_DEF_SHA" \
    P21_BASE="$BASE" P21_BASE_SHA="$GOT_BASE" P21_BASE_PINNED_SHA="$BASE_SHA" P21_BASE_SIZE="$BASE_SIZE" \
    P21_STEM_RUNID="$STEM_RUNID" P21_LEAF_TOKEN="$LEAF_TOKEN" P21_RUNS_JSON="$RUNS_JSON" \
    P21_PINS="$PINS" P21_PINS_SHA="$PN_SHA" P21_CTX="$B" P21_DEF="$DEF" \
    P21_JOB="$JID" P21_HOST="$(hostname)" \
    P21_GATE_JSON="$GATE_JSON" P21_NEG_JSON="$NEG_JSON" P21_PROV_JSON="$PROV_JSON" \
    P21_BAKED_LIST="$BAKED_LIST" \
    P21_PB_SHA="$PB_SHA" P21_PY_SHA="$PY_SHA" P21_GT_SHA="$GT_SHA" \
    P21_ACCEPTED_AS="$ACCEPTED_AS" \
    P21_RC_OVERLAY_BUILD="$RC_OVERLAY_BUILD" P21_RC_OVERLAY_VER="$RC_OVERLAY_VER" \
    P21_RC_OVERLAY_PRIMUS="$RC_OVERLAY_PRIMUS" P21_RC_BUILD="$RC_BUILD" \
    P21_RC_IMPORT="$RC_IMPORT" P21_RC_GATE="$RC_GATE" P21_RC_NEG="$RC_NEG" P21_RC_PROV="$RC_PROV" \
    P21_H0_STAGED="$H0_STAGED" P21_H1_STAGED="$H1_STAGED" P21_H2_STAGED="$H2_STAGED" \
    P21_H0_SIZE="$H0_STAGED_SIZE" P21_H1_SIZE="$H1_STAGED_SIZE" P21_H2_SIZE="$H2_STAGED_SIZE" \
    P21_H0_SRC="$H0_CKPT" P21_H1_SRC="$H1_CKPT" P21_H2_SRC="$H2_CKPT" \
    P21_OUT="$RESULT_JSON" \
    python3 <<'PYEOF'
import hashlib, json, os, sys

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

baked = {}
with open(need("P21_BAKED_LIST")) as fh:
    for line in fh:
        line = line.strip()
        if not line:
            continue
        digest, path = line.split(None, 1)
        baked[path.strip()] = digest
if len(baked) != 7:
    sys.stderr.write("baked digest list has %d entries, expected 7\n" % len(baked)); sys.exit(1)

staged = {
    "/app/predict.py": need("P21_PY_SHA"),
    "/app/predict_base.py": need("P21_PB_SHA"),
    "/app/p21_gate.py": need("P21_GT_SHA"),
    "/app/p21_vit_head_pins.json": need("P21_PINS_SHA"),
    "/app/model_seed0.ckpt": need("P21_H0_STAGED"),
    "/app/model_seed1.ckpt": need("P21_H1_STAGED"),
    "/app/model_seed2.ckpt": need("P21_H2_STAGED"),
}
app_files = []
for p in sorted(staged):
    app_files.append({
        "app_path": p,
        "staged_sha256": staged[p],
        "baked_sha256": baked.get(p),
        "baked_equals_staged": baked.get(p) == staged[p],
    })
if not all(f["baked_equals_staged"] for f in app_files):
    sys.stderr.write("a baked digest disagrees with its staged digest at record time\n"); sys.exit(1)

accepted = [a for a in need("P21_ACCEPTED_AS").split() if a]
if len(accepted) != 3:
    sys.stderr.write("accepted_as list has %d entries, expected 3\n" % len(accepted)); sys.exit(1)

gate_heads = {h.get("seed"): h for h in (gate.get("heads") or [])}
heads = []
for s in (0, 1, 2):
    gh = gate_heads.get(s) or {}
    heads.append({
        "seed": s,
        "run_id": gh.get("run_id"),
        "arm": gh.get("arm"),
        "stem": need("P21_STEM_RUNID"),
        "source_best_ckpt": need("P21_H%d_SRC" % s),
        "staged_sha256": need("P21_H%d_STAGED" % s),
        "baked_sha256": baked["/app/model_seed%d.ckpt" % s],
        "size_bytes": int(need("P21_H%d_SIZE" % s)),
        "digest_accepted_as": accepted[s],
        "digest_matched_field": gh.get("digest_matched_field"),
        "epoch": gh.get("epoch"),
        "global_step": gh.get("global_step"),
        "n_state_dict": gh.get("n_state_dict"),
        "matched": gh.get("matched"),
        "own": gh.get("own"),
        "shape_bad": gh.get("shape_bad"),
        "late_fusion": gh.get("late_fusion"),
        "eva_hook_calls": gh.get("eva_hook_calls"),
        "token_count": gh.get("token_count"),
    })

rec = {
    "schema": "p21_build_result/1",
    "phase": "21-vit-hidden-set-read-via-open-track-t3-build-the-first-primus",
    "plan": "06",
    "task": "Task 2 -- build both arms and run the full build-time gate chain",
    "arm": need("P21_ARM"),
    "arm_meaning": {"recon": "reconstructive / AMAES-family stem 733044",
                    "pred": "predictive / I-JEPA-family stem 715576"}[need("P21_ARM")],
    "written_utc": __import__("datetime").datetime.now(
        __import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "written_by": "cluster/slurm/build_t3_vit.slurm step (xvii), from MEASURED values -- never scraped from the log",
    "slurm_job_id": need("P21_JOB"),
    "hostname": need("P21_HOST"),

    "sif": {
        "path": need("P21_SIF"),
        "name": need("P21_SIF_NAME"),
        "sha256": need("P21_SIF_SHA"),
        "size_bytes": int(need("P21_SIF_SIZE")),
        "built_utc": need("P21_SIF_BUILT"),
        "def_file": need("P21_DEF"),
        "build_context": need("P21_CTX"),
        "arch_flag_on_build": "--arch amd64",
        "fakeroot_flag_on_build": "--fakeroot",
    },
    "overlay": {
        "path": need("P21_OVERLAY"),
        "sha256": need("P21_OVERLAY_SHA"),
        "size_bytes": int(need("P21_OVERLAY_SIZE")),
        "def_source_sha256": need("P21_OVERLAY_DEF_SRC_SHA"),
        "def_substituted_sha256": need("P21_OVERLAY_DEF_STAGED_SHA"),
        "built_once_for_both_arms": True,
    },
    "base": {
        "path": need("P21_BASE"),
        "sha256": need("P21_BASE_SHA"),
        "pinned_sha256": need("P21_BASE_PINNED_SHA"),
        "matches_pin": need("P21_BASE_SHA") == need("P21_BASE_PINNED_SHA"),
        "size_bytes": int(need("P21_BASE_SIZE")),
        "rebuilt": False,
    },
    "pins_record": {
        "path": need("P21_PINS"),
        "sha256": need("P21_PINS_SHA"),
        "schema": "p21_vit_head_pins/1",
        "stem_run_id": need("P21_STEM_RUNID"),
        "leaf_token": need("P21_LEAF_TOKEN"),
        "source_record": need("P21_RUNS_JSON"),
    },
    "baked_app_files": app_files,
    "heads": heads,

    # THE THREE BAND-D FIELD NAMES, VERBATIM. An earlier plan's committed
    # --- pre-registration reads these three names and no others.
    "eva_hook_calls": gate.get("eva_hook_calls"),
    "token_count": gate.get("token_count"),
    "negative_control_calls": gate.get("negative_control_calls"),

    "negative_control_demonstration": {
        "invocation": "--negative-control-only --synthetic --device cpu",
        "rc": int(need("P21_RC_NEG")),
        "negative_control_calls": neg.get("negative_control_calls"),
        "negative_control_matched": neg.get("negative_control_matched"),
        "negative_control_own": neg.get("negative_control_own"),
        "verdict": neg.get("verdict"),
        "why": "a late_fusion=False twin loaded from the SAME checkpoint must load 376/376 "
               "just as cleanly AND observe exactly 0 eva calls. Without that zero reading "
               "the positive control above is a decoration, not a gate.",
    },
    "gate_record": {
        "path": need("P21_GATE_JSON"),
        "verdict": gate.get("verdict"),
        "mode": gate.get("mode"),
        "device_effective": gate.get("device_effective"),
        "checks": gate.get("checks"),
        "digests_distinct": gate.get("digests_distinct"),
        "arm_resolved_from_baked_digests": gate.get("arm"),
        "elapsed_s": gate.get("elapsed_s"),
    },
    "provenance_gate": {
        "path": need("P21_PROV_JSON"),
        "rc": int(need("P21_RC_PROV")),
        "verdict": prov.get("verdict"),
        "fired": prov.get("fired"),
        "staged_dir_comparison": prov.get("staged_dir_comparison"),
    },
    "gate_rcs": {
        "overlay_build": int(need("P21_RC_OVERLAY_BUILD")),
        "overlay_smoke_versions": int(need("P21_RC_OVERLAY_VER")),
        "overlay_smoke_primus_import": int(need("P21_RC_OVERLAY_PRIMUS")),
        "arm_build": int(need("P21_RC_BUILD")),
        "g_prov_baked_equals_staged": 0,
        "import_smoke_in_built_image": int(need("P21_RC_IMPORT")),
        "p21_gate_synthetic": int(need("P21_RC_GATE")),
        "p21_gate_negative_control_only": int(need("P21_RC_NEG")),
        "p21_primus_provenance_gate": int(need("P21_RC_PROV")),
    },

    # --- The two remaining band-D correctness fields are 21-07's to MEASURE, on a
    # --- GPU, against real T3 volumes. They are named here with their exact
    # --- pre-registered spellings and left null so that a reader of this record
    # --- cannot mistake an unmeasured value for a nominal one.
    "deferred_to_plan_21_07": {
        "g_equiv_worst_delta_years": None,
        "five_per_case_outputs_all_identical": None,
        "owner": "plan 21-07 (G-equiv, G-timing and the official validator, on a GPU)",
        "note": "This build alone is NOT submittable. Both fields must be filled by 21-07 "
                "before plan 21-04's band-D decision rule can be evaluated.",
    },
    "not_submittable_yet": True,
    "attempts_consumed_by_this_plan": 0,
    "speculative": (need("P21_ARM") == "pred"),
    "speculative_note": "The predictive image is built as schedule insurance for plan 21-04's "
                        "pre-registered DL_B fallback (upload #2 without waiting for #1's score). "
                        "Building it consumed NO submission attempt, and it will be discarded "
                        "without ceremony if attempt #1 lands in band D with an anomalous "
                        "container-correctness value.",
}

out = need("P21_OUT")
with open(out, "w") as fh:
    json.dump(rec, fh, indent=1, sort_keys=True)
    fh.write("\n")
with open(out, "rb") as fh:
    digest = hashlib.sha256(fh.read()).hexdigest()
# Re-read it: a record that cannot be parsed back is not a record.
with open(out) as fh:
    json.load(fh)
print("  wrote %s" % out)
print("  RESULT_SHA256_%s=%s" % (need("P21_ARM"), digest))
print("  eva_hook_calls=%r token_count=%r negative_control_calls=%r"
      % (rec["eva_hook_calls"], rec["token_count"], rec["negative_control_calls"]))
PYEOF
    RC=$?
    [ "$RC" -eq 0 ] || { echo "FATAL(99): could not write the build-result record for arm $ARM" >&2; exit 99; }
    [ -s "$RESULT_JSON" ] || { echo "FATAL(99): $RESULT_JSON is missing or empty" >&2; exit 99; }
    RESULT_SHA=$(sha256sum "$RESULT_JSON"); RESULT_SHA=${RESULT_SHA%% *}
    echo "  $RESULT_JSON  sha256=$RESULT_SHA"

    FINAL_LINES="$FINAL_LINES
ARM=$ARM  SIF=$SIF_NAME  BYTES=$SIF_SIZE  SHA256=$SIF_SHA  RESULT_SHA256=$RESULT_SHA"
    echo
    echo "### ARM $ARM COMPLETE -- every build-time gate passed. ###"
    df -h /scratch | tail -1
done

# ---------------------------------------------------------------------------
echo
echo "### (xviii) invariant guard -- containers/*.sif sha256 AFTER ###"
sha256sum "$R"/containers/*.sif > "$D/sif_after_$JID.txt" || { echo "FATAL(94): cannot hash containers/*.sif" >&2; exit 94; }
if diff -q "$D/sif_before_$JID.txt" "$D/sif_after_$JID.txt" >/dev/null; then
    echo "INVARIANT OK: every containers/*.sif byte-identical before and after."
else
    echo "FATAL(98): a containers/*.sif CHANGED. This is an emergency." >&2
    diff "$D/sif_before_$JID.txt" "$D/sif_after_$JID.txt" >&2
    echo "           Stop everything and reconcile against" >&2
    echo "           cluster/open_track/methods_artifact_pins.json before any further action." >&2
    exit 98
fi

echo
echo "### (xviii-bis) Methods-intactness receipt, AFTER (hashes ~54 GB) ###"
og_assert_methods_intact after

# ---------------------------------------------------------------------------
echo
echo "======================================================================"
echo "### (xix) FINAL"
echo "$FINAL_LINES"
echo
echo "OVERLAY: $OVERLAY_SIF  BYTES=$OVERLAY_SIZE  SHA256=$OVERLAY_SHA"
echo "BASE   : $BASE  SHA256=$GOT_BASE  (pinned, READ ONLY, never rebuilt)"
echo
echo "NOT SUBMITTABLE YET. The GPU gates -- G-equiv, G-timing and the official"
echo "container validator -- are a SEPARATE job. This build alone"
echo "does not authorise any upload, and this job consumed ZERO submission"
echo "attempts."
date -u
echo "### BUILD + G-prov + import smoke + eva positive control + negative-control"
echo "### demonstration + provenance gate + both intactness receipts PASSED, BOTH ARMS."
echo "======================================================================"
