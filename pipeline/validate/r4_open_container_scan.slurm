#!/bin/bash
#SBATCH --job-name=r4-open-scan
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/r4-open-scan-%j.out
# =============================================================================
# r4_open_container_scan.slurm — an earlier plan, Task 1.
#
# The MEASUREMENT half of cluster/open_track/r4_open_provenance_gate.py. It exists as a
# batch job for one reason: `apptainer` is NOT on the DSAI login node's PATH (recorded in
# An internal record), so the only way to look INSIDE a.sif is from a
# compute node. No GPU is needed — every step here is a hash.
#
# WHAT IT MEASURES, for each of the six OPEN cxxmodal containers:
#   1. the .sif's own sha256 and size, so the scan is BOUND to the exact bytes it describes
#      (a scan whose SIF digest disagrees with the manifest row is refused by the gate);
#   2. a RECURSIVE `find /app -name '*.ckpt'` enumeration — not a top-level glob, so a
#      checkpoint hidden one directory down cannot escape the v3-absence search;
#   3. sha256 of EVERY enumerated checkpoint, read with `apptainer exec … sha256sum`;
#   4. a `find /app -maxdepth 2` listing (names + sizes, no hashes) so the record shows what
#      was actually in the image, not only what matched the pattern.
# Plus, once:
#   5. the live re-resolution of cluster/v3full_curve/cand_cxxmodal.ckpt — readlink -f then
#      sha256sum — which is the independent half of the finetuned-head provenance claim.
#
# FAILURE MODEL. Every apptainer/sha256sum invocation has its rc checked and emits an
# ERROR| line on failure; the Mac-side parser RAISES on any ERROR| line and on a missing
# SCAN_COMPLETE| marker, so a truncated or partially-failed scan can never be read as a pass.
# An UNREADABLE digest must never pass by comparing "not equal" to nothing — the same trap
# cluster/slurm/build_t1_ensD.slurm:284 guards against.
#
# LINE PROTOCOL (stdout of this job IS the artifact; the parser is strict):
#   SCAN_BEGIN|<utc>|<node>|<jobid>
#   SIF|<key>|<path>|<sha256>|<size_bytes>
#   APPLS|<key>|<mode>|<size>|<path_inside_image>
#   APPCKPT|<key>|<path_inside_image>|<sha256>
#   APPCKPT_NONE|<key>
#   STEM|<symlink>|<resolved_path>|<sha256>|<size_bytes>
#   ERROR|<context>|<message>
#   SCAN_COMPLETE|<utc>|<n_sifs>|<n_ckpts>|<n_errors>
#
# READ-ONLY. This job writes nothing except its own log. It never builds, never copies over
# an artifact, never touches the six shipped Methods containers, and never runs git.
# =============================================================================
set -uo pipefail

R=/scratch/<cluster-user>/cliu238/fomo26
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

STEM_LINK="$R/cluster/v3full_curve/cand_cxxmodal.ckpt"

# key|path — the six OPEN cxxmodal containers, exactly as pinned in the manifest rows.
SIFS="
t1|$R/t1ensD_cxxmodal_build/task1_ensD_cxxmodal.sif
t2|$R/t2armB_cxxmodal_build/task2_armB_cxxmodal.sif
t3|$R/t3geo_cxxmodal_build/task3_geo_cxxmodal.sif
t4|$R/t4kfold3_cxxmodal_build/task4_kfold3_cxxmodal.sif
t5|$R/t5probe_cxxmodal_build/task5_probe_cxxmodal.sif
t67|$R/t67cond_cxxmodal/build/task6_centred_cxxmodal.sif
"

N_ERR=0
N_SIF=0
N_CKPT=0

emit_error() { echo "ERROR|$1|$2"; N_ERR=$((N_ERR + 1)); }

echo "SCAN_BEGIN|$(date -u +%Y-%m-%dT%H:%M:%SZ)|$(hostname)|${SLURM_JOB_ID:-none}"

command -v apptainer >/dev/null 2>&1 || emit_error "apptainer" "apptainer is not on PATH on $(hostname)"

# ---------------------------------------------------------------- the stem, re-resolved live
if [ -e "$STEM_LINK" ]; then
    RESOLVED=$(readlink -f "$STEM_LINK")
    if [ -z "$RESOLVED" ] || [ ! -f "$RESOLVED" ]; then
        emit_error "stem" "readlink -f $STEM_LINK did not resolve to a regular file (got '${RESOLVED}')"
    else
        SSHA=$(sha256sum "$RESOLVED" | awk '{print $1}')
        rc=$?
        SSIZE=$(stat -c %s "$RESOLVED" 2>/dev/null)
        if [ $rc -ne 0 ] || [ -z "$SSHA" ]; then
            emit_error "stem" "sha256sum failed (rc=$rc) on $RESOLVED"
        else
            echo "STEM|$STEM_LINK|$RESOLVED|$SSHA|${SSIZE:-0}"
        fi
    fi
else
    emit_error "stem" "$STEM_LINK does not exist"
fi

# ---------------------------------------------------------------- the six OPEN containers
for ENTRY in $SIFS; do
    KEY="${ENTRY%%|*}"
    SIF="${ENTRY#*|}"
    if [ ! -f "$SIF" ]; then
        emit_error "$KEY" "container does not exist: $SIF"
        continue
    fi
    SHA=$(sha256sum "$SIF" | awk '{print $1}')
    rc=$?
    SZ=$(stat -c %s "$SIF" 2>/dev/null)
    if [ $rc -ne 0 ] || [ -z "$SHA" ]; then
        emit_error "$KEY" "sha256sum failed (rc=$rc) on $SIF"
        continue
    fi
    echo "SIF|$KEY|$SIF|$SHA|${SZ:-0}"
    N_SIF=$((N_SIF + 1))

    # /app inventory (names + sizes only). Two levels deep so a nested payload is visible.
    LS_OUT=$(apptainer exec "$SIF" find /app -maxdepth 2 -printf '%y|%s|%p\n' 2>/dev/null)
    rc=$?
    if [ $rc -ne 0 ] || [ -z "$LS_OUT" ]; then
        emit_error "$KEY" "apptainer exec find /app -maxdepth 2 failed (rc=$rc) on $SIF"
        continue
    fi
    while IFS= read -r L; do
        [ -n "$L" ] && echo "APPLS|$KEY|$L"
    done <<< "$LS_OUT"

    # RECURSIVE checkpoint enumeration -- a glob would miss /app/sub/x.ckpt.
    CKPTS=$(apptainer exec "$SIF" find /app -type f -name '*.ckpt' 2>/dev/null | sort)
    rc=$?
    if [ $rc -ne 0 ]; then
        emit_error "$KEY" "apptainer exec find /app -name '*.ckpt' failed (rc=$rc) on $SIF"
        continue
    fi
    if [ -z "$CKPTS" ]; then
        echo "APPCKPT_NONE|$KEY"
        continue
    fi
    while IFS= read -r C; do
        [ -z "$C" ] && continue
        D=$(apptainer exec "$SIF" sha256sum "$C" 2>/dev/null | awk '{print $1}')
        rc=$?
        # An UNREADABLE digest must never pass by comparing "not equal" to nothing.
        if [ $rc -ne 0 ] || [ -z "$D" ]; then
            emit_error "$KEY" "apptainer exec sha256sum $C failed (rc=$rc) on $SIF"
            continue
        fi
        echo "APPCKPT|$KEY|$C|$D"
        N_CKPT=$((N_CKPT + 1))
    done <<< "$CKPTS"
done

echo "SCAN_COMPLETE|$(date -u +%Y-%m-%dT%H:%M:%SZ)|$N_SIF|$N_CKPT|$N_ERR"
if [ "$N_ERR" -ne 0 ]; then
    echo "SCAN FAILED: $N_ERR error line(s). The gate will RAISE rather than pass." >&2
    exit 1
fi
exit 0
