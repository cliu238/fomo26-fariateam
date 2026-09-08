#!/usr/bin/env bash
# gather_observed.sh -- collect, FRESH and in ONE command, every observed-side input that
# cluster/test_stage/freeze_manifest.py compares the TEST-lineup manifest against.
#
# Phase 18 / an earlier plan, Task 1. Output: one JSON (--out <path>) with the shape the freeze gate
# consumes:
#   gathered_utc            stamp of this run (date -u, ...Z)
#   cluster_sha256          {sif_name -> sha256}      TWELVE files: the eleven TEST_ARTIFACTS + task4_ens5.sif
#   cluster_stat            {sif_name -> {path, size_bytes, mtime}}   (mtime as printed by the cluster: EDT)
#   drivers                 {test|val -> {path, repo_sha256, cluster_sha256, in_sync}}   both submit drivers, both tiers
#   validator               {commit, path, fixtures_total, fixtures_pointerlike}          the hydrated official-validator clone
#   driver_tables           the seven TEST-driver tables + the VAL driver's EXPECTED_SHA256, read with ast.literal_eval
# on the assigned nodes (NEVER by running or loading the drivers -- an earlier plan g16 guarantees the
#                           tables are call-free literals; if this step ever fails, the fix is in the driver's declaration)
# validation_evidence cluster/test_stage/validation_evidence_20260815.json embedded VERBATIM
#   queue_snapshot          a FRESH run of cluster/test_stage/probe_test_queues.py (incl. mirror_reads).
#                           probe rc 0 = clean; rc 2 = per-QUEUE delta / window not ALL_OPEN -> exit 61 (a
#                           STOP); rc 3 = GLOBAL delta only (evaluation count, organizer wiki modifiedOn) ->
#                           recorded in queue_snapshot_probe_rc and global_deltas, printed loudly, and the
#                           gather CONTINUES (WR-08: a benign wiki edit must not stop the launch path).
#
# WHY FRESH: F4 (bytes on the cluster), F12 (both drivers on both tiers), F9 (harness), F14/F15 (live queues) must be
# computed at gather time, never read from a prior job's log -- a stale observation would let the gate compare a
# manifest against a world that no longer exists.
#
# TOKEN: SYNAPSE_AUTH_TOKEN reaches the probe step through the ENVIRONMENT ONLY -- this script sources the repo-root
# .env with `set -a; . .env; set +a` immediately before invoking the probe. The token is never placed on argv, never
# echoed, and the probe asserts it is absent from its own output before writing; step 7 re-asserts token-absence
# over the whole assembled JSON before it is written.
#
# FAILURE MODEL: `set -uo pipefail` deliberately WITHOUT the errexit flag -- every gathering step is checked
# explicitly and exits with its OWN distinct code (see the STEP markers), so a failure names the step that failed
# instead of dying silently mid-pipeline. The observed JSON is assembled in a temp dir and moved into place with
# `mv` ONLY on full success: a partial observed file must never be consumed by the gate. On failure the temp dir is
# left in place (its path is printed) for inspection.
#
# Exit codes: 0 ok | 64 usage | 65 cannot cd to repo root | 66 required input file missing
#             10 driver-table parse failed | 20 driver hashing failed | 30 cluster artifact hashing failed
#             40 validator harness read failed | 50 18-02 evidence embed failed | 60 probe crashed / wrote nothing
#             61 probe wrote a snapshot but reported STOP-AND-RECONCILE (deltas / window not ALL_OPEN)
#             70 final assembly / token-absence assertion failed
#
# Cluster time is EDT; project records are UTC. The cluster's bare
# python3 is 3.8 and has no scipy -- nothing here needs it; the parse/assemble steps run on the invoking host.
#
# Usage:  bash cluster/test_stage/gather_observed.sh --out cluster/test_stage/observed_20260815.json
set -uo pipefail

OUT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT="${2:-}"; shift 2 ;;
        -h|--help) sed -n '2,45p' "$0"; exit 0 ;;
        *) echo "gather_observed.sh: unknown argument '$1' (usage: --out <path>)" >&2; exit 64 ;;
    esac
done
[ -n "$OUT" ] || { echo "gather_observed.sh: --out <path> is required" >&2; exit 64; }

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)" || exit 65
cd "$REPO_ROOT" || exit 65

R=/scratch/<cluster-user>/cliu238/fomo26
TEST_DRIVER=cluster/submit_test_stage.py
VAL_DRIVER=cluster/submit_to_synapse.py
EVIDENCE=cluster/test_stage/validation_evidence_20260815.json
PROBE=cluster/test_stage/probe_test_queues.py
VALIDATOR_DIR="$R/official_validator"
ENS5_REL="t4ens5_build/task4_ens5.sif"
SSH="ssh -o ConnectTimeout=15 -o BatchMode=yes dsai"

for f in "$TEST_DRIVER" "$VAL_DRIVER" "$EVIDENCE" "$PROBE"; do
    [ -s "$f" ] || { echo "FATAL(66): required input file missing or empty: $f" >&2; exit 66; }
done

WORK="$(mktemp -d "${TMPDIR:-/tmp}/gather_observed.XXXXXX")" || exit 65
T0=$(date +%s)
GATHERED_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "gather_observed: start $GATHERED_UTC  work=$WORK  out=$OUT"

# ---------------------------------------------------------------------------------------------- STEP 1 (exit 10)
# Parse the seven TEST-driver tables + the VAL driver's EXPECTED_SHA256 with ast.literal_eval on the assigned
# nodes. TEST_ARTIFACTS tuples -> {dir, sha256}; TEST_QUEUES tuples -> 4-element lists; sets -> sorted lists.
echo "STEP 1: parse driver tables (ast.literal_eval, never run/load) ..."
python3 - "$TEST_DRIVER" "$VAL_DRIVER" "$WORK/driver_tables.json" <<'PY'
import ast, json, sys
test_path, val_path, out_path = sys.argv[1:4]

def top_level_literal(path, name):
    tree = ast.parse(open(path).read(), filename=path)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name:
            return ast.literal_eval(node.value)      # raises on any non-literal (call, name, f-string)
    raise SystemExit("table %s not found as a top-level assignment in %s" % (name, path))

tq = top_level_literal(test_path, "TEST_QUEUES")
pin = top_level_literal(test_path, "TEST_QUEUE_NAME_PIN")
open_ids = top_level_literal(test_path, "TEST_OPEN_IDS")
val_ids = top_level_literal(test_path, "VAL_STAGE_EVAL_IDS")
arts = top_level_literal(test_path, "TEST_ARTIFACTS")
t4_allowed = top_level_literal(test_path, "T4_ALLOWED")
forbidden = top_level_literal(test_path, "FORBIDDEN_SHA256")
val_expected = top_level_literal(val_path, "EXPECTED_SHA256")

rows = []
for r in tq:
    if not (isinstance(r, tuple) and len(r) == 4):
        raise SystemExit("TEST_QUEUES row is not a 4-tuple: %r" % (r,))
    rows.append([r[0], r[1], r[2], r[3]])
artifacts = {}
for name, v in arts.items():
    if not (isinstance(v, tuple) and len(v) == 2):
        raise SystemExit("TEST_ARTIFACTS[%s] is not a (dir, sha256) tuple: %r" % (name, v))
    artifacts[name] = {"dir": v[0], "sha256": v[1]}
doc = {
    "source": {"test_driver": test_path, "val_driver": val_path,
               "method": "ast.literal_eval on the top-level assigned nodes; the drivers are never run or loaded"},
    "test_queues": rows,
    "test_queue_name_pin": dict(pin),
    "test_open_ids": sorted(open_ids),
    "val_stage_eval_ids": sorted(val_ids),
    "test_artifacts": artifacts,
    "t4_allowed": list(t4_allowed),
    "forbidden_sha256": dict(forbidden),
    "val_expected_sha256": dict(val_expected),
}
json.dump(doc, open(out_path, "w"), indent=1)
print("  parsed: %d TEST_QUEUES rows, %d pins, %d open ids, %d VAL ids, %d TEST_ARTIFACTS, T4_ALLOWED %d, FORBIDDEN %d, EXPECTED_SHA256 %d"
      % (len(rows), len(pin), len(open_ids), len(val_ids), len(artifacts), len(t4_allowed), len(forbidden), len(val_expected)))
PY
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL(10): driver-table parse failed (rc=$rc). Fix the DRIVER'S table declaration (must be a call-free literal) -- never run or load the driver here. work=$WORK" >&2; exit 10; fi

# ---------------------------------------------------------------------------------------------- STEP 2 (exit 20)
# Both drivers hashed locally (shasum) and on the cluster (sha256sum) in ONE ssh round trip; in_sync per driver.
echo "STEP 2: hash both drivers on both tiers ..."
TEST_REPO_SHA=$(shasum -a 256 "$TEST_DRIVER" | awk '{print $1}')
VAL_REPO_SHA=$(shasum -a 256 "$VAL_DRIVER" | awk '{print $1}')
if [ ${#TEST_REPO_SHA} -ne 64 ] || [ ${#VAL_REPO_SHA} -ne 64 ]; then echo "FATAL(20): local shasum failed" >&2; exit 20; fi
$SSH "sha256sum $R/$TEST_DRIVER $R/$VAL_DRIVER" > "$WORK/drivers_cluster.txt"
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL(20): cluster driver hashing failed (ssh rc=$rc). work=$WORK" >&2; exit 20; fi
python3 - "$WORK/drivers_cluster.txt" "$TEST_DRIVER" "$VAL_DRIVER" "$TEST_REPO_SHA" "$VAL_REPO_SHA" "$R" "$WORK/drivers.json" <<'PY'
import json, sys
txt, test_rel, val_rel, test_repo, val_repo, R, out = sys.argv[1:8]
cluster = {}
for line in open(txt):
    parts = line.split()
    if len(parts) >= 2 and len(parts[0]) == 64:
        cluster[parts[-1]] = parts[0]
tc = cluster.get(R + "/" + test_rel)
vc = cluster.get(R + "/" + val_rel)
if not tc or not vc:
    raise SystemExit("cluster sha256sum output missing a driver: %r" % (cluster,))
doc = {
    "test": {"path": test_rel, "cluster_path": R + "/" + test_rel, "repo_sha256": test_repo,
             "cluster_sha256": tc, "in_sync": (test_repo == tc)},
    "val": {"path": val_rel, "cluster_path": R + "/" + val_rel, "repo_sha256": val_repo,
            "cluster_sha256": vc, "in_sync": (val_repo == vc)},
}
json.dump(doc, open(out, "w"), indent=1)
for k in ("test", "val"):
    print("  %s driver: repo %s.. cluster %s.. in_sync=%s" % (k, doc[k]["repo_sha256"][:12], doc[k]["cluster_sha256"][:12], doc[k]["in_sync"]))
PY
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL(20): driver parity assembly failed (rc=$rc). work=$WORK" >&2; exit 20; fi

# ---------------------------------------------------------------------------------------------- STEP 3 (exit 30)
# sha256sum + stat of the TWELVE artifacts (eleven TEST_ARTIFACTS + task4_ens5.sif) in ONE ssh round trip.
# ~70 GB on the login node: expect minutes unless Weka has the files cached. Progress streams line by line.
echo "STEP 3: sha256 + stat of the twelve cluster artifacts (one ssh round trip; ~70 GB, expect minutes) ..."
python3 - "$WORK/driver_tables.json" "$R/$ENS5_REL" "$WORK/remote_hash.sh" <<'PY'
import json, sys
dt = json.load(open(sys.argv[1]))
ens5 = sys.argv[2]
paths = [v["dir"] + "/" + name for name, v in dt["test_artifacts"].items()] + [ens5]
if len(paths) != 12 or len(set(paths)) != 12:
    raise SystemExit("expected exactly 12 distinct artifact paths, got %d: %r" % (len(paths), paths))
# The remote script is a FLAT statement sequence, not a shell loop, so `continue` is a syntax error there
# ("continue: only meaningful in a `for', `while', or `until' loop") and execution FALLS THROUGH: the missing
# file was then hashed anyway, emitting a `SHA <path> ` line with an EMPTY digest plus stderr noise that reads
# like a script bug rather than "artifact missing". It failed closed only by accident (rc_all=1 propagates and
# the parser rejects a non-64-hex digest). An explicit if/else skips the file for real.
lines = ["set -u", "rc_all=0"]
for p in paths:
    lines.append("f=%r" % p)
    lines.append('if [ ! -f "$f" ]; then')
    lines.append('  echo "MISSING $f"; rc_all=1')
    lines.append('else')
    lines.append('  echo "BEGIN $f $(date -u +%H:%M:%SZ)"')
    lines.append('  d=$(sha256sum "$f" | cut -d" " -f1); s=$(stat -c "%s" "$f"); m=$(stat -c "%y" "$f")')
    lines.append('  echo "SHA $f $d"; echo "STAT $f $s $m"')
    lines.append('  echo "END $f $(date -u +%H:%M:%SZ)"')
    lines.append('fi')
lines.append("exit $rc_all")
open(sys.argv[3], "w").write("\n".join(lines) + "\n")
print("  remote script prepared for %d files" % len(paths))
PY
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL(30): could not prepare the remote hashing script (rc=$rc). work=$WORK" >&2; exit 30; fi
$SSH bash -s < "$WORK/remote_hash.sh" | tee "$WORK/cluster_files.txt"
rc=${PIPESTATUS[0]}
if [ $rc -ne 0 ]; then echo "FATAL(30): cluster artifact hashing failed (remote rc=$rc; a MISSING line above names any absent file). work=$WORK" >&2; exit 30; fi
python3 - "$WORK/cluster_files.txt" "$WORK/cluster_files.json" <<'PY'
import json, os, sys
sha, stat = {}, {}
for line in open(sys.argv[1]):
    parts = line.rstrip("\n").split(" ", 2)
    if parts[0] == "SHA" and len(parts) == 3:
        path, digest = parts[1], parts[2].strip()
        sha[os.path.basename(path)] = {"path": path, "sha256": digest}
    elif parts[0] == "STAT" and len(parts) == 3:
        path, rest = parts[1], parts[2]
        size, mtime = rest.split(" ", 1)
        stat[os.path.basename(path)] = {"path": path, "size_bytes": int(size), "mtime": mtime.strip()}
if len(sha) != 12 or set(sha) != set(stat) or any(len(v["sha256"]) != 64 for v in sha.values()):
    raise SystemExit("expected 12 SHA + 12 STAT records with 64-hex digests; got %d SHA / %d STAT" % (len(sha), len(stat)))
json.dump({"cluster_sha256": {k: v["sha256"] for k, v in sha.items()}, "cluster_stat": stat}, open(sys.argv[2], "w"), indent=1)
print("  parsed 12 digests + 12 stat records")
PY
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL(30): could not parse the cluster hashing output (rc=$rc). work=$WORK" >&2; exit 30; fi

# ---------------------------------------------------------------------------------------------- STEP 4 (exit 40)
# Validator harness state: pinned commit + fixture hydration positive control (19 NIfTIs, 0 pointer-sized) --
# the same two find expressions an earlier plan's revalidate_test_lineup.slurm uses. ONE ssh round trip.
echo "STEP 4: official-validator clone state (commit + fixture hydration) ..."
$SSH "cd $VALIDATOR_DIR && echo COMMIT \$(git rev-parse HEAD) && echo FIXTURES \$(find container_validator/data/inputs -name '*.nii.gz' | wc -l | tr -d ' ') && echo POINTERLIKE \$(find container_validator/data/inputs -name '*.nii.gz' -size -1000c | wc -l | tr -d ' ')" > "$WORK/validator.txt"
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL(40): validator harness read failed (ssh rc=$rc). work=$WORK" >&2; exit 40; fi
python3 - "$WORK/validator.txt" "$VALIDATOR_DIR" "$WORK/validator.json" <<'PY'
import json, sys
kv = {}
for line in open(sys.argv[1]):
    parts = line.split()
    if len(parts) == 2:
        kv[parts[0]] = parts[1]
if len(kv.get("COMMIT", "")) != 40 or not kv.get("FIXTURES", "").isdigit() or not kv.get("POINTERLIKE", "").isdigit():
    raise SystemExit("validator read incomplete: %r" % (kv,))
doc = {"commit": kv["COMMIT"], "path": sys.argv[2], "fixtures_total": int(kv["FIXTURES"]),
       "fixtures_pointerlike": int(kv["POINTERLIKE"]),
       "how": "git rev-parse HEAD; find data/inputs -name '*.nii.gz' | wc -l; same with -size -1000c (LFS pointer control)"}
json.dump(doc, open(sys.argv[3], "w"), indent=1)
print("  validator commit %s fixtures=%d pointerlike=%d" % (doc["commit"], doc["fixtures_total"], doc["fixtures_pointerlike"]))
PY
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL(40): validator harness parse failed (rc=$rc). work=$WORK" >&2; exit 40; fi

# ---------------------------------------------------------------------------------------------- STEP 5 (exit 50)
# An earlier plan's evidence JSON, embedded VERBATIM (F19's independent ens5 digest; F17's per-row provenance evidence
# lives there). An absent/invalid file is a hard failure: an empty embed would make F19 unable to fire.
echo "STEP 5: embed 18-02 validation evidence verbatim ..."
python3 - "$EVIDENCE" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
if not isinstance(d.get("artifacts"), list) or not isinstance(d.get("digest_only"), list) or not d["artifacts"]:
    raise SystemExit("validation evidence lacks artifacts[] / digest_only[] lists")
print("  evidence: %d artifacts, %d digest_only records, generated %s" % (len(d["artifacts"]), len(d["digest_only"]), d.get("generated_utc")))
PY
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL(50): 18-02 evidence file $EVIDENCE is absent or malformed (rc=$rc); F19 could not fire and F17's evidence half could not be verified. work=$WORK" >&2; exit 50; fi

# ---------------------------------------------------------------------------------------------- STEP 6 (exit 60/61)
# FRESH live queue snapshot. The token reaches the probe via the ENVIRONMENT ONLY: source .env right here.
echo "STEP 6: fresh live queue snapshot (probe_test_queues.py) ..."
if [ ! -f .env ]; then echo "FATAL(60): repo-root .env not found -- SYNAPSE_AUTH_TOKEN must reach the probe via the environment. work=$WORK" >&2; exit 60; fi
set -a
. .env
set +a
python3 "$PROBE" --out "$WORK/queue_snapshot.json"
PROBE_RC=$?
if [ ! -s "$WORK/queue_snapshot.json" ]; then echo "FATAL(60): the probe wrote no snapshot (probe rc=$PROBE_RC). work=$WORK" >&2; exit 60; fi
if [ $PROBE_RC -eq 2 ]; then
    echo "FATAL(61): the probe reported STOP-AND-RECONCILE (PER-QUEUE deltas present or window not ALL_OPEN, rc=2). This is a FINDING, not a value to edit: reconcile the server-side change before gathering again. Snapshot left at $WORK/queue_snapshot.json" >&2
    exit 61
fi
if [ $PROBE_RC -eq 3 ]; then
    # rc 3 = a GLOBAL delta only (evaluation count / organizer wiki modifiedOn) with every target queue
    # still clean. Loud but NON-BLOCKING (WR-08): neither fact can make an upload wrong, and the
    # organizers change both silently and often -- one benign wiki touch two days before the cutoff used
    # to stop this whole path. The delta is recorded in the snapshot's `global_deltas` and surfaced by the
    # freeze gate under `notes`; it is never silently dropped.
    echo "NOTE(non-blocking): the probe reported GLOBAL deltas only (rc=3) -- every target queue is still OPEN with no per-queue delta. The deltas are recorded in the snapshot's global_deltas and will appear in the freeze gate's notes. READ them, then continue." >&2
elif [ $PROBE_RC -ne 0 ]; then
    echo "FATAL(60): the probe failed (rc=$PROBE_RC). work=$WORK" >&2; exit 60
fi

# ---------------------------------------------------------------------------------------------- STEP 7 (exit 70)
# Assemble, assert token-absence over the WHOLE document, write to the temp dir, then mv into place.
echo "STEP 7: assemble observed JSON ..."
T1=$(date +%s)
REPO_COMMIT=$(git rev-parse HEAD 2>/dev/null || echo "unknown")
python3 - "$WORK" "$EVIDENCE" "$GATHERED_UTC" "$REPO_COMMIT" "$0" "$((T1 - T0))" "$PROBE_RC" "$R" <<'PY'
import hashlib, json, os, sys
work, evidence_path, gathered_utc, repo_commit, me, wall_s, probe_rc, R = sys.argv[1:9]
files = json.load(open(os.path.join(work, "cluster_files.json")))
doc = {
    "schema": "fomo26-test-stage-observed/1",
    "plan": "18-04",
    "gathered_utc": gathered_utc,
    "gather_wall_seconds": int(wall_s),
    "gathered_from": os.uname().nodename,
    "gather_script": os.path.relpath(me),
    "gather_script_sha256": hashlib.sha256(open(me, "rb").read()).hexdigest(),
    "repo_commit": repo_commit,
    "cluster_root": R,
    "cluster_sha256": files["cluster_sha256"],
    "cluster_stat": files["cluster_stat"],
    "drivers": json.load(open(os.path.join(work, "drivers.json"))),
    "validator": json.load(open(os.path.join(work, "validator.json"))),
    "driver_tables": json.load(open(os.path.join(work, "driver_tables.json"))),
    "validation_evidence_path": evidence_path,
    "validation_evidence": json.load(open(evidence_path)),
    "queue_snapshot_probe_rc": int(probe_rc),
    "queue_snapshot": json.load(open(os.path.join(work, "queue_snapshot.json"))),
    "notes": [
        "every value here was gathered FRESH at gathered_utc; nothing is read from a prior job's log",
        "cluster_stat.mtime is the cluster's local clock (EDT); project records are UTC",
        "driver_tables were read with ast.literal_eval on the assigned nodes; the drivers were never run or loaded",
        "validation_evidence is Plan 18-02's file embedded verbatim (its digest_only is a LIST keyed by sif_name)",
        "read-only: no upload, nothing written to Synapse, no VAL attempt spent, zero GPU",
    ],
}
serialized = json.dumps(doc, indent=1, ensure_ascii=False)
tok = os.environ.get("SYNAPSE_AUTH_TOKEN", "")
if tok and tok in serialized:
    raise SystemExit("REFUSING TO WRITE: the token would leak into the observed JSON")
if "Authorization" in serialized:
    raise SystemExit("REFUSING TO WRITE: an Authorization header would leak into the observed JSON")
with open(os.path.join(work, "observed.json"), "w") as f:
    f.write(serialized + "\n")
print("  assembled: %d digests, drivers in_sync test=%s val=%s, validator fixtures %d/%d, window %s, wall %ss"
      % (len(doc["cluster_sha256"]), doc["drivers"]["test"]["in_sync"], doc["drivers"]["val"]["in_sync"],
         doc["validator"]["fixtures_total"], doc["validator"]["fixtures_pointerlike"],
         doc["queue_snapshot"].get("window_verdict"), wall_s))
PY
rc=$?
if [ $rc -ne 0 ]; then echo "FATAL(70): assembly / token-absence assertion failed (rc=$rc). work=$WORK" >&2; exit 70; fi
mkdir -p "$(dirname "$OUT")" || exit 70
mv "$WORK/observed.json" "$OUT" || { echo "FATAL(70): mv into place failed. work=$WORK" >&2; exit 70; }
rm -rf "$WORK"
echo "gather_observed: OK -> $OUT ($(( $(date +%s) - T0 )) s wall)"
exit 0
