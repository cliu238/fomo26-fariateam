#!/bin/bash
#SBATCH --job-name=test-lineup-revalidate
#SBATCH --partition=cpu
#SBATCH --account=<cluster-user>
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/test-lineup-revalidate-%j.out
#SBATCH --error=/scratch/<cluster-user>/cliu238/fomo26/logs/test-lineup-revalidate-%j.err
# =============================================================================
# Phase 18 / an earlier plan, Task 2 -- OFFICIAL fomo26/container-validator re-run over the ELEVEN
# TEST-stage lineup + T4-candidate artifacts (5 decided rows + the 6-member T4 allowed set),
# plus a digest-only inventory of task4_ens5.sif and ONE in-container stem read.
#
# WHY THIS JOB EXISTS. The organizers explicitly ask for it (wiki 642958 / email 2026-08-12:
# "Please make sure to run the container validator on your containers before submission"),
# and the phase's premise is that the artifact uploaded is PROVABLY the artifact validated.
# Every artifact therefore gets: sha256 + size, architecture, validator rc, the printed test
# count vs the expected count, a per-artifact log, and the job id / node / UTC stamps.
#
# SCOPE OF A PASS -- FORMAT ONLY. The fixtures are small synthetic volumes; a PASS certifies
# that the container runs, never crashes on absurd geometry and writes a well-formed output.
# It carries ZERO information about whether the inference feed is right: the official validator
# passed task3.sif, which then scored MAE 14.48 on the hidden set from an inference-geometry
# defect. Do not overclaim.
#
# TIMING IS A SEPARATE FACT. validate.py's --timeout defaults to 900 s, so it does NOT enforce
# the challenge's 120 s/case budget. Timing figures live in the evidence JSON, transcribed from
# the prior GPU gate jobs -- this job uses ZERO GPU (cpu partition, --no-gpu).
#
# WHY SIX T4 ARTIFACTS. The T4 lineup row is owner-deferred (rule R2 closes it once the two
# mirror reads score). Whichever name closes it must have a validation record INSIDE this
# phase's evidence, so the full allowed set is validated here rather than one guessed pick.
#
# HARNESS INTEGRITY. The validator clone at $V is the HYDRATED clone (git-lfs is NOT available
# on DSAI, so a fresh clone leaves ~130-byte LFS pointer files whose nib.load failures
# masquerade as container defects). This job REFUSES to run if the clone is absent (exit 99),
# not at the pinned commit (exit 97) or not hydrated (exit 96). It never re-creates the clone.
#
# SHELL MODE. set -uo pipefail and deliberately NOT set -e: the job must reach the shipped-.sif
# invariance bracket, the ens5 digest, the stem read and the JSON summary even when one
# artifact fails. Every per-artifact outcome is classified and the loop continues.
#
# NODE SELECTION. cpu partition; no node constraints of any kind are requested here.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
V=$R/official_validator
PINNED_VALIDATOR_COMMIT=d442af2e9bdade58be20c2ee0cbabf8d0439e32b
CANONICAL_STEM_SHA256=9919fb1e300e3afff17313821b72d14d4a9d41a18aadb32ae25a482ef1c8dab1
OUT_JSON=$R/cluster/test_stage/revalidate_result_20260815.json
JOB=${SLURM_JOB_ID:-nojob}
WORK=$R/logs/test-lineup-revalidate-${JOB}.work
mkdir -p "$R/logs" "$R/cluster/test_stage" "$WORK"
RESULTS=$WORK/results.tsv
: > "$RESULTS"

STARTED_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "### test-lineup-revalidate job=$JOB host=$(hostname) partition=${SLURM_JOB_PARTITION:-?} started_utc=$STARTED_UTC ###"

module purge; module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
echo "python: $(python3 --version 2>&1)  apptainer: $(apptainer --version 2>&1)"

# ----------------------------------------------------------------------------- pre-flight
# (c) the hydrated clone must exist -- NEVER re-created here (DSAI has no git-lfs)
if [ ! -d "$V" ]; then
    echo "FATAL(99): validator clone absent at $V -- expected the HYDRATED clone; refusing to create one on DSAI (no git-lfs)" >&2
    exit 99
fi
# (a) the harness must be the pinned commit
REV=$(git -C "$V" rev-parse HEAD 2>/dev/null || echo "unreadable")
if [ "$REV" != "$PINNED_VALIDATOR_COMMIT" ]; then
    echo "FATAL(97): validator at commit '$REV', expected $PINNED_VALIDATOR_COMMIT" >&2
    exit 97
fi
# (b) fixture hydration positive control: 19 NIfTIs, none pointer-sized
N_FIX=$(find "$V/container_validator/data/inputs" -name '*.nii.gz' | wc -l | tr -d ' ')
N_PTR=$(find "$V/container_validator/data/inputs" -name '*.nii.gz' -size -1000c | wc -l | tr -d ' ')
if [ "$N_FIX" -ne 19 ] || [ "$N_PTR" -ne 0 ]; then
    echo "FATAL(96): fixture hydration control failed: $N_FIX .nii.gz fixtures (expected 19), $N_PTR pointer-sized (<1000 B, expected 0). DSAI has no git-lfs -- the clone must NOT be re-created here; restore the hydrated clone." >&2
    exit 96
fi
echo "validator harness OK: rev=$REV fixtures=$N_FIX pointerlike=$N_PTR"

# ----------------------------------------------------------------------------- the artifact table
# ONE entry per line, parallel arrays, comment-annotated. Order is the CONTEXT order: five decided
# rows, then the six-member T4 allowed set (presumptive default, two R2 candidates, three fallbacks).
SIFS=(
  "$R/t1ensD_build/task1_ensD.sif"                     # T1  lineup, decided (hidden AUROC 0.739, Open read)
  "$R/t2armB_build/task2_armB.sif"                     # T2  lineup, decided (hidden DSC 0.194 / NSD 0.182)
  "$R/geo_build/task3_geo.sif"                         # T3  lineup, decided (brain age; hidden MAE 9.676)
  "$R/t5probe_build/task5_probe.sif"                   # T5  lineup, decided (frozen v3 stem + L2 probe)
  "$R/containers/task6_centred.sif"                    # T6+7 lineup, decided (bare v3 stem, centred embedding)
  "$R/t4kfold3_build/task4_kfold3.sif"                 # T4  presumptive default (corrected board 0.403189/0.627227)
  "$R/t4geomirror_build/task4_geo_mirror.sif"          # T4  candidate pending R2 (Open 9775956, VALIDATED 8/15)
  "$R/t4kfold5mirror_build/task4_kfold5_mirror.sif"    # T4  candidate pending R2 (Methods 9775957, VALIDATED 8/15)
  "$R/geo_build/task4_geo.sif"                         # T4  eligible fallback (0.388877/0.618467; lives in geo_build/)
  "$R/t4ens3_build/task4_ens3.sif"                     # T4  eligible fallback (0.384234/0.614475)
  "$R/containers/task4.sif"                            # T4  eligible fallback, WEAKEST (0.363024/0.582692)
)
TASKS=(
  task1          # task1_ensD.sif
  task2          # task2_armB.sif
  task3          # task3_geo.sif
  task5          # task5_probe.sif
  task6_and_7    # task6_centred.sif
  task4          # task4_kfold3.sif
  task4          # task4_geo_mirror.sif
  task4          # task4_kfold5_mirror.sif
  task4          # task4_geo.sif
  task4          # task4_ens3.sif
  task4          # task4.sif
)
EXPECTED=(
  19   # task1: classification_scalar_probability, 2 subjects
  23   # task2: binary_segmentation_nifti, 2 subjects
  11   # task3: scalar brain-age suite, 1 subject (MEDIUM confidence -- baseline the observed value, never edit this)
  12   # task5: classification_scalar_probability, 1 subject
  20   # task6_and_7: linear_probing_embeddings, 2 subjects
  14   # task4 kfold3
  14   # task4 geo_mirror
  14   # task4 kfold5_mirror
  14   # task4 geo
  14   # task4 ens3
  14   # task4 task4.sif
)
ROLES=(
  lineup_decided             # task1_ensD.sif
  lineup_decided             # task2_armB.sif
  lineup_decided             # task3_geo.sif
  lineup_decided             # task5_probe.sif
  lineup_decided             # task6_centred.sif
  t4_presumptive_default     # task4_kfold3.sif
  t4_candidate_pending_r2    # task4_geo_mirror.sif
  t4_candidate_pending_r2    # task4_kfold5_mirror.sif
  t4_eligible_fallback       # task4_geo.sif
  t4_eligible_fallback       # task4_ens3.sif
  t4_eligible_fallback       # task4.sif
)
ENS5=$R/t4ens5_build/task4_ens5.sif   # digest + stat ONLY -- never validated, never submitted (G-timing FAIL 136.91 s)

N=${#SIFS[@]}
if [ "$N" -ne 11 ] || [ "${#TASKS[@]}" -ne 11 ] || [ "${#EXPECTED[@]}" -ne 11 ] || [ "${#ROLES[@]}" -ne 11 ]; then
    echo "FATAL(3): parallel-array table is not 11/11/11/11 (${N}/${#TASKS[@]}/${#EXPECTED[@]}/${#ROLES[@]})" >&2
    exit 3
fi
# (d) every input must exist before anything runs
for f in "${SIFS[@]}" "$ENS5"; do
    if [ ! -f "$f" ]; then
        echo "FATAL(2): expected artifact missing: $f" >&2
        exit 2
    fi
done
echo "all 11 validation inputs + ens5 present"

# ----------------------------------------------------------------------------- invariance bracket (before)
echo "### shipped .sif invariance baseline (before any container runs) ###"
sha256sum $R/containers/*.sif > "$WORK/sif_before.txt"
cat "$WORK/sif_before.txt"

# ----------------------------------------------------------------------------- the loop
PASS_N=0; MISMATCH_N=0; FAIL_N=0; INCOMPLETE_N=0
for i in $(seq 0 $((N-1))); do
    SIF=${SIFS[$i]}; TASK=${TASKS[$i]}; EXP=${EXPECTED[$i]}; ROLE=${ROLES[$i]}
    NAME=$(basename "$SIF")
    RUN_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    LOG=$R/logs/test-lineup-revalidate-${JOB}-${NAME%.sif}.log
    echo; echo "################ [$((i+1))/$N] $NAME  --task $TASK  expected=$EXP  role=$ROLE  ($RUN_UTC) ################"
    SHA=$(sha256sum "$SIF" | awk '{print $1}')
    SIZE=$(stat -c '%s' "$SIF")
    echo "sha256=$SHA size_bytes=$SIZE path=$SIF"
    # architecture: the validator explicitly does NOT check this (corruptions.txt: NOT auto-caught)
    ARCH=$(apptainer sif header "$SIF" 2>/dev/null | awk -F': *' '/Primary Architecture/{print $2}' | tr -d ' ')
    if [ -z "${ARCH:-}" ]; then
        ARCH=$(apptainer inspect --json "$SIF" 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin); a=d.get('data',{}).get('attributes',{}); L=a.get('labels',{}) or {}
print(L.get('org.label-schema.build-arch') or L.get('Architecture') or a.get('arch') or d.get('arch') or 'n/a')" 2>/dev/null || echo "n/a")
    fi
    echo "arch=$ARCH"

    cd "$V" || { echo "FATAL: cannot cd $V" >&2; exit 99; }
    # rc is the PRIMARY gate. It is taken from PIPESTATUS[0] because the validator is piped through tee
    # to keep the per-artifact log -- with a pipe, the plain '$?' idiom would be tee's status (always 0),
    # i.e. a gate that cannot fail. The two in-repo analogs (t5_probe_officialval.slurm,
    # t67_centred_officialval.slurm) capture '$?' correctly ONLY because they do not pipe.
    python3 container_validator/validate.py --task "$TASK" --sif "$SIF" --no-gpu 2>&1 | tee "$LOG"
    RC=${PIPESTATUS[0]}
    echo "validator rc=$RC ($NAME)"
    # ADDITIONAL independent assertion (never a substitute for rc): the printed test count, ANSI-stripped.
    COUNT=$(sed 's/\x1b\[[0-9;]*m//g' "$LOG" | grep -oE 'ALL [0-9]+ TESTS PASSED' | grep -oE '[0-9]+' | head -1 || true)
    if [ "$RC" -ne 0 ]; then
        VERDICT=FAIL; FAIL_N=$((FAIL_N+1))
    elif [ -z "${COUNT:-}" ]; then
        VERDICT=INCOMPLETE; INCOMPLETE_N=$((INCOMPLETE_N+1))     # rc==0 but no readable count: refuse to call it a proof
    elif [ "$COUNT" -ne "$EXP" ]; then
        VERDICT=COUNT_MISMATCH; MISMATCH_N=$((MISMATCH_N+1))     # do NOT rewrite the expectation; record and continue
    else
        VERDICT=PASS; PASS_N=$((PASS_N+1))
    fi
    printf 'sif_name=%s\tpath=%s\trole=%s\ttask_arg=%s\trc=%s\ttests_total=%s\ttests_expected=%s\tverdict=%s\tsha256=%s\tsize_bytes=%s\tarch=%s\tlog_path=%s\trun_utc=%s\n' \
        "$NAME" "$SIF" "$ROLE" "$TASK" "$RC" "${COUNT:-}" "$EXP" "$VERDICT" "$SHA" "$SIZE" "$ARCH" "$LOG" "$RUN_UTC" >> "$RESULTS"
    echo ">>> $NAME : $VERDICT (rc=$RC tests=${COUNT:-none}/$EXP)"
    cd "$R"
done

# ----------------------------------------------------------------------------- ens5 digest-only (second independent measurement)
echo; echo "### task4_ens5.sif digest-only (BANNED artifact, never validated, never submitted) ###"
ENS5_SHA=$(sha256sum "$ENS5" | awk '{print $1}')
ENS5_STAT=$(stat -c '%s %y' "$ENS5")
ENS5_SIZE=${ENS5_STAT%% *}
ENS5_MTIME=${ENS5_STAT#* }
echo "ens5 sha256=$ENS5_SHA size_bytes=$ENS5_SIZE mtime='$ENS5_MTIME'"

# ----------------------------------------------------------------------------- in-container stem read (T6+7 ships the BARE v3 stem)
echo; echo "### in-container read: task6_centred.sif /app/model.ckpt sha256 (must equal canonical $CANONICAL_STEM_SHA256) ###"
IC_LINE=$(apptainer exec "$R/containers/task6_centred.sif" sha256sum /app/model.ckpt 2>/dev/null)
IC_STATUS=$?
IC_SHA=$(printf '%s' "$IC_LINE" | awk '{print $1}')
if [ "$IC_STATUS" -eq 0 ] && [ "$IC_SHA" = "$CANONICAL_STEM_SHA256" ]; then IC_MATCH=true; else IC_MATCH=false; fi
echo "in-container /app/model.ckpt sha256=$IC_SHA status=$IC_STATUS matches_canonical=$IC_MATCH"
# no exit on mismatch here by design: the JSON records what was observed; Task 3 / an earlier plan F17 refuse on it.

# ----------------------------------------------------------------------------- invariance bracket (after)
echo; echo "### shipped .sif invariance check (after) ###"
sha256sum $R/containers/*.sif > "$WORK/sif_after.txt"
if diff -q "$WORK/sif_before.txt" "$WORK/sif_after.txt" >/dev/null; then
    INVARIANT=OK; echo "INVARIANT OK"
else
    INVARIANT=CHANGED; echo "FATAL: a shipped .sif changed during validation"; diff "$WORK/sif_before.txt" "$WORK/sif_after.txt" || true
fi

# ----------------------------------------------------------------------------- JSON, written ONCE, LAST
FINISHED_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
export JOB STARTED_UTC FINISHED_UTC REV N_FIX N_PTR INVARIANT RESULTS OUT_JSON ENS5 ENS5_SHA ENS5_SIZE ENS5_MTIME \
       IC_SHA IC_STATUS IC_MATCH CANONICAL_STEM_SHA256 PASS_N MISMATCH_N FAIL_N INCOMPLETE_N N
export JOB_PARTITION=${SLURM_JOB_PARTITION:-unknown} JOB_HOST=$(hostname)
python3 - <<'PYEOF'
import json, os
arts = []
for line in open(os.environ["RESULTS"]):
    line = line.rstrip("\n")
    if not line: continue
    row = {}
    for tok in line.split("\t"):
        k, _, v = tok.partition("=")
        row[k] = v
    for k in ("rc", "tests_expected", "size_bytes"):
        row[k] = int(row[k]) if row.get(k, "") != "" else None
    row["tests_total"] = int(row["tests_total"]) if row.get("tests_total", "") != "" else None
    arts.append(row)
E = os.environ
doc = {
    "schema": "fomo26-test-stage-revalidate/1",
    "plan": "18-02", "task": 2,
    "slurm_job_id": E["JOB"], "hostname": E["JOB_HOST"], "partition": E["JOB_PARTITION"],
    "started_utc": E["STARTED_UTC"], "finished_utc": E["FINISHED_UTC"],
    "validator_path": "/scratch/<cluster-user>/cliu238/fomo26/official_validator",
    "validator_commit": E["REV"],
    "validator_fixtures_total": int(E["N_FIX"]), "validator_fixtures_pointerlike": int(E["N_PTR"]),
    "gpu_mode": "--no-gpu",
    "shipped_sif_invariant": E["INVARIANT"],
    "artifacts": arts,
    "digest_only": [{
        "sif_name": "task4_ens5.sif", "path": E["ENS5"], "sha256": E["ENS5_SHA"],
        "size_bytes": int(E["ENS5_SIZE"]), "mtime": E["ENS5_MTIME"],
        "note": "digest + stat only; never validated, never submitted (G-timing FAIL 136.91 s vs 120 s)"}],
    "in_container_model_ckpt": {
        "sif_name": "task6_centred.sif", "path_in_image": "/app/model.ckpt",
        "sha256": E["IC_SHA"] or None, "rc": int(E["IC_STATUS"]),
        "expected_canonical": E["CANONICAL_STEM_SHA256"],
        "matches_canonical": E["IC_MATCH"] == "true"},
    "summary": {"pass": int(E["PASS_N"]), "count_mismatch": int(E["MISMATCH_N"]), "fail": int(E["FAIL_N"]),
                "incomplete": int(E["INCOMPLETE_N"]), "total": int(E["N"])},
}
tmp = E["OUT_JSON"] + ".tmp"
with open(tmp, "w") as f:
    json.dump(doc, f, indent=1)
    f.write("\n")
os.replace(tmp, E["OUT_JSON"])
print("wrote", E["OUT_JSON"])
PYEOF
JSON_STATUS=$?
echo "json write status=$JSON_STATUS"

echo; echo "PASS=$PASS_N COUNT_MISMATCH=$MISMATCH_N FAIL=$FAIL_N INCOMPLETE=$INCOMPLETE_N of $N   invariant=$INVARIANT   in_container_stem_matches=$IC_MATCH"
date -u
if [ "$PASS_N" -eq 11 ] && [ "$INVARIANT" = "OK" ] && [ "$JSON_STATUS" -eq 0 ]; then
    exit 0
fi
exit 1
