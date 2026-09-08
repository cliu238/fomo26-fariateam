#!/usr/bin/env python3
"""Prove the rescued copies of the twelve shipped FOMO26 containers are the SUBMITTED bytes.

The rescue scripts verify source->destination fidelity, which only proves the copy matches
whatever sat on DSAI's disk.  This checks the stronger claim: that each rescued copy matches
the sha256 the submission ledgers recorded at upload time --

  * Methods TEST (6): cluster/synapse_submissions.json, rows with stage == "TEST"
  * Open TEST (6):    cluster/open_track/open_test_upload_record_20260828.json, `artifact_sha256`

For every artifact it reports the recorded hash against (a) the Hub's LFS OID and (b) the
sha256 of the Skipjack copy, computed over ssh.  An artifact with no rescued copy anywhere is
a FAIL, not a skip -- the point of the gate is to catch exactly that.

Usage:  verify_shipped_containers_rescue.py [--no-skipjack] [--no-hf]
Exit:   0 only when every shipped container has at least one verified off-DSAI copy AND no
        copy anywhere disagrees with the recorded hash.
"""
import json
import os
import subprocess
import sys
import urllib.request

REPO = "cliu56/fomo26-checkpoints"
SKIPJACK_ROOT = "/scratch/jhu/<cluster-user>/cliu238/fomo26"

# name -> (path in the HF repo, path under SKIPJACK_ROOT or None when deliberately not pulled)
PLACEMENT = {
    "task1_ensD.sif":              ("containers_test/task1_ensD.sif",              "containers_rescue_20260825/test/task1_ensD.sif"),
    "task4_kfold3.sif":            ("containers_test/task4_kfold3.sif",            "containers_rescue_20260825/test/task4_kfold3.sif"),
    "task1_ensD_cxxmodal.sif":     ("containers_test/task1_ensD_cxxmodal.sif",     "containers_rescue_20260825/test/task1_ensD_cxxmodal.sif"),
    "task2_armB_cxxmodal.sif":     ("containers_test/task2_armB_cxxmodal.sif",     "containers_rescue_20260825/test/task2_armB_cxxmodal.sif"),
    "task3_geo_cxxmodal.sif":      ("containers_test/task3_geo_cxxmodal.sif",      "containers_rescue_20260825/test/task3_geo_cxxmodal.sif"),
    "task4_kfold3_cxxmodal.sif":   ("containers_test/task4_kfold3_cxxmodal.sif",   "containers_rescue_20260825/test/task4_kfold3_cxxmodal.sif"),
    "task5_probe_cxxmodal.sif":    ("containers_test/task5_probe_cxxmodal.sif",    "containers_rescue_20260825/test/task5_probe_cxxmodal.sif"),
    "task6_centred_cxxmodal.sif":  ("containers_test/task6_centred_cxxmodal.sif",  "containers_rescue_20260825/test/task6_centred_cxxmodal.sif"),
    # already had off-cluster copies before the rescue; geo gained its HF copy on 2026-08-25
    "task3_geo.sif":               ("containers_geo/task3_geo.sif",                "containers_rescue_20260825/geo/task3_geo.sif"),
    "task2_armB.sif":              ("containers_val2/task2_armB.sif",              None),
    "task5_probe.sif":             ("containers_val2/task5_probe.sif",             None),
    "task6_centred.sif":           ("containers_val2/task6_centred.sif",           None),
}


def token() -> str:
    for p in (os.path.expanduser("~/.cache/huggingface/token"),
              os.path.expanduser("~/.huggingface/token")):
        if os.path.exists(p):
            t = open(p).read().strip()
            if t:
                return t
    t = os.environ.get("HF_TOKEN", "").strip()
    if t:
        return t
    sys.exit("FATAL: no HF token found (cached login or HF_TOKEN)")


def recorded_hashes(repo_root: str) -> dict[str, str]:
    out: dict[str, str] = {}
    methods = json.load(open(os.path.join(repo_root, "cluster/synapse_submissions.json")))
    for e in methods:
        if e.get("stage") == "TEST" and e.get("sif") and e.get("sha256"):
            out[e["sif"]] = e["sha256"]
    op = json.load(open(os.path.join(
        repo_root, "cluster/open_track/open_test_upload_record_20260828.json")))

    def walk(o):
        if isinstance(o, dict):
            if o.get("artifact") and o.get("artifact_sha256"):
                out.setdefault(o["artifact"], o["artifact_sha256"])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for i in o:
                walk(i)
    walk(op)
    return out


def hub_oids(paths: list[str]) -> dict[str, str]:
    req = urllib.request.Request(
        f"https://huggingface.co/api/models/{REPO}/paths-info/main",
        data=json.dumps({"paths": paths}).encode(),
        headers={"Authorization": f"Bearer {token()}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return {e["path"]: (e.get("lfs") or {}).get("oid") for e in json.load(resp)}


def skipjack_hashes(rel_paths: list[str]) -> dict[str, str]:
    if not rel_paths:
        return {}
    cmd = "; ".join(f"sha256sum '{SKIPJACK_ROOT}/{p}' 2>/dev/null || echo \"- {SKIPJACK_ROOT}/{p}\""
                    for p in rel_paths)
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=30", "skipjack", cmd],
                       capture_output=True, text=True)
    got = {}
    for line in r.stdout.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            got[parts[1].strip().replace(SKIPJACK_ROOT + "/", "")] = parts[0]
    return got


def main(argv: list[str]) -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rec = recorded_hashes(repo_root)
    missing_record = [n for n in PLACEMENT if n not in rec]
    if missing_record:
        print("FATAL: no recorded sha256 for " + ", ".join(missing_record))
        return 1
    if len(rec) < 12:
        print(f"FATAL: expected 12 shipped containers in the ledgers, found {len(rec)}")
        return 1

    hub = {} if "--no-hf" in argv else hub_oids([v[0] for v in PLACEMENT.values()])
    sj = {} if "--no-skipjack" in argv else skipjack_hashes(
        [v[1] for v in PLACEMENT.values() if v[1]])

    bad = orphan = 0
    print(f"{'artifact':<30} {'HF':<10} {'Skipjack':<12}")
    for name, (hf_path, sj_path) in sorted(PLACEMENT.items()):
        want = rec[name]
        h = hub.get(hf_path)
        hf_state = "—" if "--no-hf" in argv else ("MATCH" if h == want else ("ABSENT" if not h else "MISMATCH"))
        if sj_path is None:
            sj_state = "not-pulled"
        elif "--no-skipjack" in argv:
            sj_state = "—"
        else:
            s = sj.get(sj_path)
            if s in (None, "", "-"):          # "-" is the ssh fallback for a file that is not there
                sj_state = "ABSENT"
            else:
                sj_state = "MATCH" if s == want else "MISMATCH"
        if "MISMATCH" in (hf_state, sj_state):
            bad += 1
        if hf_state != "MATCH" and sj_state != "MATCH":
            orphan += 1
        print(f"{name:<30} {hf_state:<10} {sj_state:<12}")

    print(f"\nMISMATCH={bad}  NO_VERIFIED_COPY={orphan}  (of {len(PLACEMENT)} shipped containers)")
    return 0 if (bad == 0 and orphan == 0) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
