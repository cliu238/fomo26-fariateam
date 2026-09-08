#!/usr/bin/env python3
"""
an earlier task -- derive + gate `task4_kfold5_mirror.sif`, the T4 candidate that differs
from the SCORED `task4_geo.sif` (Methods-T4 VAL attempt 2, submission 9774628, sha 8a6986f7...)
by EXACTLY TWO things, each proven independently in the same GPU job:

  (1) THE HEAD.   /app/model.ckpt is the k-fold FOLD-5 `best.ckpt` (K=8 CV, trained on 35 of 40
                  subjects) -- the RANK-1 lead member of the SCORED `task4_kfold3.sif` (Open-T4
                  submission 9775071, sha 83c4b0d1..., where it is baked as /app/model_fold0.ckpt).
                  Its identity is proven three ways (preserved fold-5 file == kfold3's
                  /app/model_fold0.ckpt == the new image's /app/model.ckpt), and the new image's
                  NON-mirror path is shown bit-identical to the scored geo path with only the
                  head swapped: NEW+bind(geo baked module) == GEO+bind(fold-5 ckpt).
  (2) THE MIRROR. /app/predict_base.py is an earlier plan's M1 mirror overlay (sha cd8a1389...),
                  derived from task4_geo.sif's OWN baked module (sha 6e0340b8...) -- never from
                  repo HEAD -- via the M1 derivation imported (not re-implemented) from
                  cluster/t4_incontainer_mirror_timing.py, and sha-locked to M1's recorded
                  hashes. The shipped mirror path is shown bit-identical to the M1-validated path
                  with the fold-5 head: NEW as-is == GEO+bind(fold-5 ckpt)+bind(M1 overlay).

The wrapper /app/predict.py is task4_geo.sif's own single-model wrapper (byte-equal, asserted).
Everything else (base image 6942dabf..., 0.5 mm conform, v3=89708 stem inside the head) is the
scored geo lineage. So the gate suite reads: "same base + same wrapper + proven head + proven
overlay", with the mirror shown to actually change the mask (NEW as-is != NEW+bind(geo baked)) and
the MIRROR_PROBE_ACTIVE stdout marker present on exactly the two mirror rows per subject.

WHY THIS IS NOT THE SIBLING'S SCRIPT. An earlier task gates `task4_geo_mirror.sif` (geo's
OWN 690109 head + the same overlay) and hard-asserts /app/model.ckpt identity between NEW and
GEO -- which is FALSE here by design. This script is a parallel copy of that pattern
parameterised for a swapped head; it imports nothing from the sibling.

Three CLI modes:
  --selftest   pure, Mac-runnable, no cluster/GPU/apptainer/torch: (i) runs the M1 derivation's
               own --selftest as a subprocess; (ii) exercises verdict_from_rows() on synthetic
               rows (all-green PASS, each marker/identity/rc/timing failure class); (iii) checks
               the local M1 JSON carries every key this script depends on.
  derive       --baked-text FILE --out FILE --m1-json FILE : sha-locked overlay derivation for
               the build job (refuses any baked module other than M1's; refuses any derived
               text other than M1's).
  gates        --sif NEW --geo-sif GEO --kfold3-sif KFOLD3 --ckpt FOLD5_CKPT --m1-json FILE
               --precedent FILE --out RESULT --tag TAG [--budget-sec 120 --stop-sec 110] :
               the H100 gate job (G-equiv 4-config bit-identity + marker proofs, G-timing with
               a hard STOP threshold, G-invariant, triple ckpt identity, structural shas).

Verdicts come from row dicts and file hashes -- NEVER from grepping stdout. Exit 0 only on PASS.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

# REUSE the M1 machinery -- the derivation, the diff-shape assertion, the container helpers.
from t4_incontainer_mirror_timing import (  # noqa: E402
    MARKER_TOKEN, FOMO_ROOT,
    sha256_text, sha256_file, sha256_mask_array,
    derive_mirror_overlay, assert_overlay_diff,
    sif_hash_snapshot, stem_canonical_ok, apptainer_exec,
    extract_baked_module, probe_mirror_kwarg, t2_path_for,
)
import container_timing_harness as cth  # noqa: E402

QUICK_TASK = "260815-bc6"
M1_JSON_DEFAULT = os.path.join(_HERE, "t4_incontainer_mirror_timing_result.json")
PRECEDENT_DEFAULT = os.path.join(_HERE, "task4_kfold3_equivalence_result.json")

# The four same-job configurations, per subject. Only `new_mirror` is TIMED (it is the shipped
# path); the other three are identity controls.
CFG_NEW_MIRROR = "new_mirror"          # NEW as-is                                    (mirror, TIMED)
CFG_NEW_BIND_GEO = "new_bind_geo"      # NEW + bind geo's baked predict_base.py        (no mirror)
CFG_GEO_BIND_F5 = "geo_bind_f5"        # GEO + bind fold-5 ckpt as /app/model.ckpt     (no mirror)
CFG_GEO_BIND_F5_M1 = "geo_bind_f5_m1"  # GEO + bind fold-5 ckpt + bind M1 overlay      (mirror)
CONFIGS = (CFG_NEW_MIRROR, CFG_NEW_BIND_GEO, CFG_GEO_BIND_F5, CFG_GEO_BIND_F5_M1)
MIRROR_CONFIGS = frozenset({CFG_NEW_MIRROR, CFG_GEO_BIND_F5_M1})
NONMIRROR_CONFIGS = frozenset({CFG_NEW_BIND_GEO, CFG_GEO_BIND_F5})
TIMED_CONFIGS = frozenset({CFG_NEW_MIRROR})

M1_REQUIRED_KEYS = ("predict_base_baked_sha256", "predict_base_mirror_sha256",
                    "predict_base_mirror_path", "sif_sha256", "sif_paths", "subjects")
M1_REQUIRED_SIF_PATH_KEYS = ("single_nomirror", "kfold3_anchor")

RC_NO_OUTPUT = 97
RC_TIMEOUT = 124


# =============================================================================================
# PURE -- exercised by --selftest
# =============================================================================================

def verdict_from_rows(rows, subjects, budget_sec=120.0, stop_sec=110.0):
    """Derive the gate verdict from the per-row dicts alone.

    Row schema: {sid, config, seconds, returncode, output_sha256, output_mask_sha256,
                 marker_seen, timed}.
    Returns (verdict, fail_reasons, per_subject, worst_timed_sec, mean_timed_sec) with
    verdict in {"PASS", "FAIL", "FAIL_TIMING_STOP"}. FAIL_TIMING_STOP is emitted only when the
    timing STOP threshold is the sole failure class; any other failure yields FAIL (with every
    reason, timing included, listed in fail_reasons)."""
    reasons = []
    timing_reasons = []
    by = {}
    for r in rows:
        by[(r["config"], r["sid"])] = r

    per_subject = {}
    for sid in subjects:
        rel = {}
        missing = [c for c in CONFIGS if (c, sid) not in by]
        if missing:
            reasons.append(f"{sid}: missing rows for configs {missing}")
            per_subject[sid] = {"missing_configs": missing}
            continue
        r = {c: by[(c, sid)] for c in CONFIGS}
        # every row rc 0
        for c in CONFIGS:
            if r[c]["returncode"] != 0:
                reasons.append(f"{sid}/{c}: returncode {r[c]['returncode']} != 0")
        # marker proofs
        for c in MIRROR_CONFIGS:
            if not r[c]["marker_seen"]:
                reasons.append(f"{sid}/{c}: {MARKER_TOKEN} ABSENT on a mirror row -- the overlay did not execute")
        for c in NONMIRROR_CONFIGS:
            if r[c]["marker_seen"]:
                reasons.append(f"{sid}/{c}: {MARKER_TOKEN} PRESENT on a non-mirror row -- the control is not a control")
        # bit-identity relations on the DECOMPRESSED voxel arrays
        h = {c: r[c].get("output_mask_sha256") for c in CONFIGS}
        rel["headswap_identity_new_bind_geo_eq_geo_bind_f5"] = (
            h[CFG_NEW_BIND_GEO] is not None and h[CFG_NEW_BIND_GEO] == h[CFG_GEO_BIND_F5])
        rel["mirror_identity_new_mirror_eq_geo_bind_f5_m1"] = (
            h[CFG_NEW_MIRROR] is not None and h[CFG_NEW_MIRROR] == h[CFG_GEO_BIND_F5_M1])
        rel["mirror_changes_mask_new_mirror_ne_new_bind_geo"] = (
            h[CFG_NEW_MIRROR] is not None and h[CFG_NEW_BIND_GEO] is not None
            and h[CFG_NEW_MIRROR] != h[CFG_NEW_BIND_GEO])
        if not rel["headswap_identity_new_bind_geo_eq_geo_bind_f5"]:
            reasons.append(f"{sid}: mask sha256 {CFG_NEW_BIND_GEO} != {CFG_GEO_BIND_F5} -- the new image's "
                           f"non-mirror path is NOT the scored geo path with only the head swapped")
        if not rel["mirror_identity_new_mirror_eq_geo_bind_f5_m1"]:
            reasons.append(f"{sid}: mask sha256 {CFG_NEW_MIRROR} != {CFG_GEO_BIND_F5_M1} -- the shipped mirror "
                           f"path is NOT the M1-validated path with the fold-5 head")
        if not rel["mirror_changes_mask_new_mirror_ne_new_bind_geo"]:
            reasons.append(f"{sid}: mask sha256 {CFG_NEW_MIRROR} == {CFG_NEW_BIND_GEO} -- an 8-way flip average "
                           f"that changes nothing means the mirror path did not take effect")
        rel["marker_ok"] = (all(r[c]["marker_seen"] for c in MIRROR_CONFIGS)
                            and not any(r[c]["marker_seen"] for c in NONMIRROR_CONFIGS))
        rel["rc_ok"] = all(r[c]["returncode"] == 0 for c in CONFIGS)
        rel["timed_sec"] = {c: r[c]["seconds"] for c in CONFIGS}
        per_subject[sid] = rel

    timed_rows = [r for r in rows if r.get("timed") and r["config"] in TIMED_CONFIGS
                  and r["sid"] in set(subjects)]
    worst = max((r["seconds"] for r in timed_rows), default=None)
    mean = (sum(r["seconds"] for r in timed_rows) / len(timed_rows)) if timed_rows else None
    if not timed_rows:
        reasons.append("no timed rows present")
    for r in timed_rows:
        if r["seconds"] >= budget_sec:
            reasons.append(f"{r['sid']}/{r['config']}: {r['seconds']:.2f}s >= budget {budget_sec}s")
    if worst is not None and worst > stop_sec:
        timing_reasons.append(f"worst timed {CFG_NEW_MIRROR} {worst:.2f}s > STOP threshold {stop_sec}s "
                              f"(budget {budget_sec}s) -- NO-SHIP")

    if not reasons and not timing_reasons:
        verdict = "PASS"
    elif not reasons and timing_reasons:
        verdict = "FAIL_TIMING_STOP"
    else:
        verdict = "FAIL"
    return verdict, reasons + timing_reasons, per_subject, worst, mean


def m1_json_ok(m1):
    """The keys this script depends on. Returns (ok, missing_list)."""
    missing = [k for k in M1_REQUIRED_KEYS if k not in m1]
    if "sif_paths" in m1:
        missing += [f"sif_paths.{k}" for k in M1_REQUIRED_SIF_PATH_KEYS if k not in m1["sif_paths"]]
    return (not missing), missing


def parse_sha256sum_stdout(text):
    """First 64-hex token on the first non-empty line of `sha256sum` output."""
    for ln in (text or "").splitlines():
        m = re.match(r"^([0-9a-f]{64})\b", ln.strip())
        if m:
            return m.group(1)
    return None


# =============================================================================================
# --selftest
# =============================================================================================

def _synthetic_rows(subjects, worst=95.0, mask_hashes=None):
    rows = []
    for i, sid in enumerate(subjects):
        hm = f"mirror-{sid}"      # new_mirror == geo_bind_f5_m1
        hn = f"nomirror-{sid}"    # new_bind_geo == geo_bind_f5
        if mask_hashes:
            hm, hn = mask_hashes.get(sid, (hm, hn))
        secs = worst if i == 0 else worst - 1.0
        rows += [
            {"sid": sid, "config": CFG_NEW_MIRROR, "seconds": secs, "returncode": 0,
             "output_sha256": "f" + hm, "output_mask_sha256": hm, "marker_seen": True, "timed": True},
            {"sid": sid, "config": CFG_NEW_BIND_GEO, "seconds": 38.0, "returncode": 0,
             "output_sha256": "f" + hn, "output_mask_sha256": hn, "marker_seen": False, "timed": False},
            {"sid": sid, "config": CFG_GEO_BIND_F5, "seconds": 38.0, "returncode": 0,
             "output_sha256": "g" + hn, "output_mask_sha256": hn, "marker_seen": False, "timed": False},
            {"sid": sid, "config": CFG_GEO_BIND_F5_M1, "seconds": 96.0, "returncode": 0,
             "output_sha256": "g" + hm, "output_mask_sha256": hm, "marker_seen": True, "timed": False},
        ]
    return rows


def run_selftest():
    results = []

    def check(name, cond):
        results.append((name, bool(cond)))
        print(f"[selftest] {name}: {'PASS' if cond else 'FAIL'}")

    # (i) the M1 derivation's own selftest, as a subprocess
    m1_script = os.path.join(_HERE, "t4_incontainer_mirror_timing.py")
    proc = subprocess.run([sys.executable, m1_script, "--selftest"], capture_output=True, text=True)
    check(f"i M1 derivation selftest (t4_incontainer_mirror_timing.py --selftest) rc == 0 (got {proc.returncode})",
          proc.returncode == 0)

    # (ii) verdict_from_rows on synthetic rows
    subs = ["sub-01", "sub-02", "sub-03"]
    v, reasons, per, worst, mean = verdict_from_rows(_synthetic_rows(subs), subs, 120.0, 110.0)
    check(f"ii all-green -> PASS (got {v}, worst={worst})", v == "PASS" and not reasons and worst == 95.0)

    rows = _synthetic_rows(subs)
    for r in rows:
        if r["config"] == CFG_NEW_MIRROR and r["sid"] == "sub-02":
            r["marker_seen"] = False
    v, reasons, *_ = verdict_from_rows(rows, subs)
    check(f"ii marker missing on a mirror row -> FAIL (got {v})", v == "FAIL" and any("ABSENT" in x for x in reasons))

    rows = _synthetic_rows(subs)
    for r in rows:
        if r["config"] == CFG_GEO_BIND_F5 and r["sid"] == "sub-01":
            r["marker_seen"] = True
    v, reasons, *_ = verdict_from_rows(rows, subs)
    check(f"ii marker present on a non-mirror row -> FAIL (got {v})", v == "FAIL" and any("PRESENT" in x for x in reasons))

    rows = _synthetic_rows(subs)
    for r in rows:
        if r["config"] == CFG_NEW_BIND_GEO and r["sid"] == "sub-03":
            r["output_mask_sha256"] = "different"
    v, reasons, *_ = verdict_from_rows(rows, subs)
    check(f"ii mask new_bind_geo != geo_bind_f5 -> FAIL (got {v})",
          v == "FAIL" and any("only the head swapped" in x for x in reasons))

    rows = _synthetic_rows(subs)
    for r in rows:
        if r["config"] == CFG_GEO_BIND_F5_M1 and r["sid"] == "sub-01":
            r["output_mask_sha256"] = "different"
    v, reasons, *_ = verdict_from_rows(rows, subs)
    check(f"ii mask new_mirror != geo_bind_f5_m1 -> FAIL (got {v})",
          v == "FAIL" and any("M1-validated path" in x for x in reasons))

    rows = _synthetic_rows(subs, mask_hashes={"sub-02": ("same", "same")})
    v, reasons, *_ = verdict_from_rows(rows, subs)
    check(f"ii mask new_mirror == new_bind_geo -> FAIL (got {v})",
          v == "FAIL" and any("did not take effect" in x for x in reasons))

    rows = _synthetic_rows(subs)
    for r in rows:
        if r["config"] == CFG_GEO_BIND_F5 and r["sid"] == "sub-02":
            r["returncode"] = 1
    v, reasons, *_ = verdict_from_rows(rows, subs)
    check(f"ii a row rc != 0 -> FAIL (got {v})", v == "FAIL" and any("returncode 1" in x for x in reasons))

    v, reasons, per, worst, mean = verdict_from_rows(_synthetic_rows(subs, worst=110.01), subs, 120.0, 110.0)
    check(f"ii worst timed 110.01 s -> FAIL_TIMING_STOP (got {v}, worst={worst})",
          v == "FAIL_TIMING_STOP" and worst == 110.01 and any("STOP" in x for x in reasons))

    v, reasons, per, worst, mean = verdict_from_rows(_synthetic_rows(subs, worst=109.9), subs, 120.0, 110.0)
    check(f"ii worst timed 109.9 s -> PASS (got {v}, worst={worst})", v == "PASS" and worst == 109.9)

    v, reasons, *_ = verdict_from_rows(_synthetic_rows(subs, worst=120.5), subs, 120.0, 110.0)
    check(f"ii worst timed 120.5 s (over budget AND over stop) -> FAIL, both reasons listed (got {v})",
          v == "FAIL" and any(">= budget" in x for x in reasons) and any("STOP" in x for x in reasons))

    rows = [r for r in _synthetic_rows(subs) if not (r["sid"] == "sub-03" and r["config"] == CFG_GEO_BIND_F5_M1)]
    v, reasons, *_ = verdict_from_rows(rows, subs)
    check(f"ii a missing row -> FAIL (got {v})", v == "FAIL" and any("missing rows" in x for x in reasons))

    check("ii parse_sha256sum_stdout extracts the 64-hex digest",
          parse_sha256sum_stdout("ab" * 32 + "  /app/model.ckpt\n") == "ab" * 32
          and parse_sha256sum_stdout("garbage\n") is None)

    # (iii) the local M1 JSON
    try:
        m1 = json.load(open(M1_JSON_DEFAULT))
        ok, missing = m1_json_ok(m1)
        check(f"iii local M1 JSON {os.path.basename(M1_JSON_DEFAULT)} has every required key (missing={missing})", ok)
        check("iii local M1 JSON's baked/mirror shas are 64-hex and differ",
              re.fullmatch(r"[0-9a-f]{64}", m1["predict_base_baked_sha256"]) is not None
              and re.fullmatch(r"[0-9a-f]{64}", m1["predict_base_mirror_sha256"]) is not None
              and m1["predict_base_baked_sha256"] != m1["predict_base_mirror_sha256"])
    except Exception as exc:  # noqa: BLE001
        check(f"iii local M1 JSON loads ({exc})", False)
    ok, missing = m1_json_ok({"sif_paths": {}})
    check(f"iii m1_json_ok reports missing keys on a bad dict (missing={len(missing)})", not ok and len(missing) >= 6)

    n_ok = sum(1 for _, p in results if p)
    n = len(results)
    ok_all = n_ok == n
    print(f"SELFTEST OK {n_ok}/{n}" if ok_all else f"SELFTEST FAILED {n_ok}/{n}")
    return ok_all


# =============================================================================================
# derive -- the build job's sha-locked overlay derivation
# =============================================================================================

def run_derive(args):
    m1 = json.load(open(args.m1_json))
    ok, missing = m1_json_ok(m1)
    if not ok:
        print(f"derive: M1 JSON {args.m1_json} is missing keys {missing}", file=sys.stderr)
        return 1
    text = open(args.baked_text).read()
    baked_sha = sha256_text(text)
    if baked_sha != m1["predict_base_baked_sha256"]:
        print(f"derive: REFUSING -- baked text sha256 {baked_sha} != M1's predict_base_baked_sha256 "
              f"{m1['predict_base_baked_sha256']} (this is not the module M1 derived from)", file=sys.stderr)
        return 1
    try:
        derived, n = derive_mirror_overlay(text)
        summary = assert_overlay_diff(text, derived)
    except RuntimeError as exc:
        print(f"derive: {exc}", file=sys.stderr)
        return 1
    if n != 2:
        print(f"derive: REFUSING -- n_replacements {n} != 2", file=sys.stderr)
        return 1
    derived_sha = sha256_text(derived)
    if derived_sha != m1["predict_base_mirror_sha256"]:
        print(f"derive: REFUSING -- derived sha256 {derived_sha} != M1's predict_base_mirror_sha256 "
              f"{m1['predict_base_mirror_sha256']}", file=sys.stderr)
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(derived)
    written_sha = sha256_file(args.out)
    if written_sha != derived_sha:
        print(f"derive: written file sha256 {written_sha} != derived {derived_sha}", file=sys.stderr)
        return 1
    print(json.dumps({"baked_sha256": baked_sha, "derived_sha256": derived_sha, "n_replacements": n,
                      "diff_summary": summary, "out": os.path.abspath(args.out)}))
    return 0


# =============================================================================================
# gates -- the H100 job
# =============================================================================================

def _cat_in_image(sif, path):
    cmd, proc = apptainer_exec(sif, ["cat", path], [f"{FOMO_ROOT}:{FOMO_ROOT}"], timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"cat {path} inside {sif}: rc={proc.returncode}\n{(proc.stderr or '')[-800:]}")
    return proc.stdout


def _sha_in_image(sif, path):
    cmd, proc = apptainer_exec(sif, ["sha256sum", path], [f"{FOMO_ROOT}:{FOMO_ROOT}"], timeout=1800)
    if proc.returncode != 0:
        raise RuntimeError(f"sha256sum {path} inside {sif}: rc={proc.returncode}\n{(proc.stderr or '')[-800:]}")
    h = parse_sha256sum_stdout(proc.stdout)
    if not h:
        raise RuntimeError(f"sha256sum {path} inside {sif}: unparseable stdout {proc.stdout!r}")
    return h


def _load_mask(path):
    import nibabel as nib
    import numpy as np
    return np.asarray(nib.load(path).dataobj).astype("uint8")


def _gpu_name():
    p = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                       capture_output=True, text=True, timeout=120)
    if p.returncode == 0 and p.stdout.strip():
        return p.stdout.strip().splitlines()[0].strip()
    return None


def run_gates(args):
    t0 = time.time()
    tag = args.tag
    new_sif = os.path.abspath(args.sif)
    geo_sif = os.path.abspath(args.geo_sif)
    kfold3_sif = os.path.abspath(args.kfold3_sif)
    ckpt = os.path.abspath(args.ckpt)
    budget = float(args.budget_sec)
    stop = float(args.stop_sec)
    out_path = os.path.abspath(args.out)
    new_dir = os.path.dirname(new_sif)
    logs_dir = os.path.join(FOMO_ROOT, "logs")

    doc = {
        "quick_task": QUICK_TASK,
        "generated_utc": None,
        "verdict": None, "fail_reasons": [],
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "hostname": os.uname().nodename,
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
        "gpu_name": None,
        "budget_sec": budget, "stop_sec": stop,
        "new_sif_path": new_sif, "geo_sif_path": geo_sif, "kfold3_sif_path": kfold3_sif,
        "fold5_ckpt_path": ckpt,
        "m1_json": os.path.abspath(args.m1_json), "precedent": os.path.abspath(args.precedent),
    }
    structural = []  # hard failures found before/without running subjects

    def finish(verdict, reasons, rc):
        doc["verdict"] = verdict
        doc["fail_reasons"] = list(reasons)
        doc["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        doc["elapsed_sec"] = time.time() - t0
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(doc, f, indent=1)
        print(f"\nwrote {out_path}\nverdict={verdict}", flush=True)
        for r in reasons:
            print(f"  FAIL: {r}", flush=True)
        return rc

    try:
        doc["gpu_name"] = _gpu_name()
    except Exception:  # noqa: BLE001
        pass

    # ---- inputs -----------------------------------------------------------------------------
    m1 = json.load(open(args.m1_json))
    ok, missing = m1_json_ok(m1)
    if not ok:
        return finish("FAIL", [f"M1 JSON missing keys {missing}"], 1)
    precedent = json.load(open(args.precedent))
    subjects = list(precedent["subjects"])
    doc["subjects"] = subjects
    if subjects != list(m1["subjects"]):
        structural.append(f"precedent subjects {subjects} != M1 subjects {m1['subjects']}")
    for p, what in ((new_sif, "NEW"), (geo_sif, "GEO"), (kfold3_sif, "KFOLD3"), (ckpt, "FOLD5_CKPT")):
        if not os.path.isfile(p):
            structural.append(f"{what} missing: {p}")
    if structural:
        return finish("FAIL", structural, 1)

    # ---- (1) invariant BEFORE + stem provenance ---------------------------------------------
    sif_before = sif_hash_snapshot(os.path.join(logs_dir, f"sif_before_kfold5mirror_{tag}.txt"))
    doc["sif_before_path"] = sif_before
    stem_ok, stem_seen = stem_canonical_ok()
    doc["stem_canonical_sha256_ok"] = bool(stem_ok)
    doc["stem_canonical_sha256_seen"] = stem_seen
    if not stem_ok:
        structural.append(f"containers/canonical_sha256.txt hash {stem_seen} != locked v3 stem")
    print(f"invariant BEFORE -> {sif_before}; stem_ok={stem_ok}", flush=True)

    # ---- (2) image identities ---------------------------------------------------------------
    print("hashing images ...", flush=True)
    doc["geo_sif_sha256"] = sha256_file(geo_sif)
    doc["kfold3_sif_sha256"] = sha256_file(kfold3_sif)
    doc["new_sif_sha256"] = sha256_file(new_sif)
    doc["new_sif_bytes"] = os.path.getsize(new_sif)
    exp_geo = m1["sif_sha256"][m1["sif_paths"]["single_nomirror"]]
    exp_kf3 = m1["sif_sha256"][m1["sif_paths"]["kfold3_anchor"]]
    doc["geo_sif_sha256_matches_m1"] = doc["geo_sif_sha256"] == exp_geo
    doc["kfold3_sif_sha256_matches_m1"] = doc["kfold3_sif_sha256"] == exp_kf3
    if not doc["geo_sif_sha256_matches_m1"]:
        structural.append(f"GEO sha256 {doc['geo_sif_sha256']} != M1's single_nomirror {exp_geo}")
    if not doc["kfold3_sif_sha256_matches_m1"]:
        structural.append(f"KFOLD3 sha256 {doc['kfold3_sif_sha256']} != M1's kfold3_anchor {exp_kf3}")
    print(f"  NEW    {doc['new_sif_sha256']}\n  GEO    {doc['geo_sif_sha256']} (m1 match={doc['geo_sif_sha256_matches_m1']})"
          f"\n  KFOLD3 {doc['kfold3_sif_sha256']} (m1 match={doc['kfold3_sif_sha256_matches_m1']})", flush=True)

    # ---- (3) structural ---------------------------------------------------------------------
    try:
        new_pb_text = _cat_in_image(new_sif, "/app/predict_base.py")   # plain cat: its literal is mirrored
        doc["predict_base_new_sha256"] = sha256_text(new_pb_text)
        doc["predict_base_new_matches_m1_mirror"] = doc["predict_base_new_sha256"] == m1["predict_base_mirror_sha256"]
        if not doc["predict_base_new_matches_m1_mirror"]:
            structural.append(f"NEW /app/predict_base.py sha256 {doc['predict_base_new_sha256']} != M1 mirror "
                              f"{m1['predict_base_mirror_sha256']}")

        geo_baked_text = extract_baked_module(geo_sif)
        doc["predict_base_geo_baked_sha256"] = sha256_text(geo_baked_text)
        doc["predict_base_geo_baked_matches_m1"] = doc["predict_base_geo_baked_sha256"] == m1["predict_base_baked_sha256"]
        if not doc["predict_base_geo_baked_matches_m1"]:
            structural.append(f"GEO baked /app/predict_base.py sha256 {doc['predict_base_geo_baked_sha256']} != M1 baked "
                              f"{m1['predict_base_baked_sha256']}")
        geo_baked_path = os.path.join(new_dir, "predict_base_baked_geo.py")
        with open(geo_baked_path, "w") as f:
            f.write(geo_baked_text)
        doc["predict_base_baked_geo_path"] = geo_baked_path
        doc["predict_base_baked_geo_file_sha256"] = sha256_file(geo_baked_path)
        if doc["predict_base_baked_geo_file_sha256"] != doc["predict_base_geo_baked_sha256"]:
            structural.append("re-hash of the written predict_base_baked_geo.py differs from the extracted text")

        # re-derive from the geo baked text -> must reproduce NEW's module byte-for-byte
        rederived, n_rep = derive_mirror_overlay(geo_baked_text)
        assert_overlay_diff(geo_baked_text, rederived)
        doc["rederive_n_replacements"] = n_rep
        doc["rederive_matches_new_module"] = (n_rep == 2 and rederived == new_pb_text)
        if not doc["rederive_matches_new_module"]:
            structural.append(f"re-deriving the overlay from GEO's baked module (n={n_rep}) does NOT reproduce NEW's "
                              f"/app/predict_base.py byte-for-byte")

        # ckpt triple identity
        doc["fold5_ckpt_sha256"] = sha256_file(ckpt)
        doc["fold5_ckpt_bytes"] = os.path.getsize(ckpt)
        doc["new_model_ckpt_sha256"] = _sha_in_image(new_sif, "/app/model.ckpt")
        doc["kfold3_lead_member_sha256"] = _sha_in_image(kfold3_sif, "/app/model_fold0.ckpt")
        doc["ckpt_triple_identity_ok"] = (doc["fold5_ckpt_sha256"] == doc["new_model_ckpt_sha256"]
                                          == doc["kfold3_lead_member_sha256"])
        if not doc["ckpt_triple_identity_ok"]:
            structural.append(f"ckpt triple identity FAILED: fold5 file {doc['fold5_ckpt_sha256']} / NEW model.ckpt "
                              f"{doc['new_model_ckpt_sha256']} / KFOLD3 model_fold0.ckpt {doc['kfold3_lead_member_sha256']}")
        print(f"  ckpt triple identity ok={doc['ckpt_triple_identity_ok']} ({doc['fold5_ckpt_sha256'][:16]}...)", flush=True)

        # /app/predict.py byte-equal NEW vs GEO
        new_pred = _cat_in_image(new_sif, "/app/predict.py")
        geo_pred = _cat_in_image(geo_sif, "/app/predict.py")
        doc["predict_py_sha256"] = sha256_text(new_pred)
        doc["predict_py_geo_sha256"] = sha256_text(geo_pred)
        doc["predict_py_identical"] = new_pred == geo_pred
        if not doc["predict_py_identical"]:
            structural.append(f"/app/predict.py differs between NEW ({doc['predict_py_sha256']}) and GEO ({doc['predict_py_geo_sha256']})")

        # (4) mirror kwarg present in NEW's own gardening_tools
        doc["sliding_window_predict_signatures"] = probe_mirror_kwarg(new_sif)

        # (5) the M1 overlay on disk
        m1_overlay = m1["predict_base_mirror_path"]
        doc["m1_overlay_path"] = m1_overlay
        doc["m1_overlay_exists"] = os.path.isfile(m1_overlay)
        doc["m1_overlay_sha256"] = sha256_file(m1_overlay) if doc["m1_overlay_exists"] else None
        doc["m1_overlay_ok"] = doc["m1_overlay_exists"] and doc["m1_overlay_sha256"] == m1["predict_base_mirror_sha256"]
        if not doc["m1_overlay_ok"]:
            structural.append(f"M1 overlay {m1_overlay} missing or sha256 {doc['m1_overlay_sha256']} != {m1['predict_base_mirror_sha256']}")
    except Exception as exc:  # noqa: BLE001
        structural.append(f"structural step raised: {type(exc).__name__}: {exc}")

    if structural:
        return finish("FAIL", structural, 1)
    print("structural checks OK", flush=True)

    # ---- (6) the runs -----------------------------------------------------------------------
    out_root = os.path.join(FOMO_ROOT, "t4kfold5mirror_build", f"gates_outputs_{tag}")
    os.makedirs(out_root, exist_ok=True)
    doc["outputs_root"] = out_root
    geo_baked_path = doc["predict_base_baked_geo_path"]
    m1_overlay = doc["m1_overlay_path"]

    def invoke(cfg, sid, timed):
        t2 = t2_path_for(sid)
        ses_dir = os.path.dirname(t2)
        out_dir = os.path.join(out_root, cfg, sid)
        os.makedirs(out_dir, exist_ok=True)
        out_name = f"{sid}{cth.EXT[4]}"
        binds = [f"{FOMO_ROOT}:{FOMO_ROOT}", f"{ses_dir}:/input:ro", f"{out_dir}:/output"]
        if cfg == CFG_NEW_MIRROR:
            sif = new_sif
        elif cfg == CFG_NEW_BIND_GEO:
            sif = new_sif
            binds.append(f"{geo_baked_path}:/app/predict_base.py:ro")
        elif cfg == CFG_GEO_BIND_F5:
            sif = geo_sif
            binds.append(f"{ckpt}:/app/model.ckpt:ro")
        elif cfg == CFG_GEO_BIND_F5_M1:
            sif = geo_sif
            binds.append(f"{ckpt}:/app/model.ckpt:ro")
            binds.append(f"{m1_overlay}:/app/predict_base.py:ro")
        else:
            raise ValueError(cfg)
        argv = ["python", "/app/predict.py", "--t2", f"/input/{os.path.basename(t2)}",
                "--output", f"/output/{out_name}"]
        t_start = time.perf_counter()
        try:
            cmd, proc = apptainer_exec(sif, argv, binds, timeout=900)
            seconds = time.perf_counter() - t_start
            rc = proc.returncode
            stdout, stderr = proc.stdout or "", proc.stderr or ""
        except subprocess.TimeoutExpired:
            seconds = time.perf_counter() - t_start
            rc, stdout, stderr = RC_TIMEOUT, "", "TIMEOUT"
        out_file = os.path.join(out_dir, out_name)
        if rc == 0 and not os.path.isfile(out_file):
            rc = RC_NO_OUTPUT
        row = {"sid": sid, "config": cfg, "sif": os.path.basename(sif), "seconds": seconds,
               "returncode": rc, "timed": bool(timed),
               "marker_seen": (MARKER_TOKEN in stdout) or (MARKER_TOKEN in stderr),
               "output_path": out_file if os.path.isfile(out_file) else None,
               "output_sha256": sha256_file(out_file) if os.path.isfile(out_file) else None,
               "output_mask_sha256": None,
               "stderr_tail": "\n".join(stderr.strip().splitlines()[-6:]) if rc != 0 else ""}
        if os.path.isfile(out_file):
            try:
                row["output_mask_sha256"] = sha256_mask_array(out_file)
            except Exception as exc:  # noqa: BLE001
                row["stderr_tail"] += f"\nmask hash failed: {exc}"
        print(f"[{cfg}/{sid}] {seconds:.2f}s rc={rc} marker={row['marker_seen']} "
              f"mask={(row['output_mask_sha256'] or 'None')[:16]}", flush=True)
        return row

    warm = invoke(CFG_NEW_MIRROR, subjects[0], timed=False)
    doc["warmup_row_excluded"] = warm
    doc["warmup_sec"] = warm["seconds"]
    print(f"warm-up (EXCLUDED): {warm['seconds']:.2f}s rc={warm['returncode']}", flush=True)

    rows = []
    for sid in subjects:
        for cfg in CONFIGS:
            rows.append(invoke(cfg, sid, timed=(cfg in TIMED_CONFIGS)))
    doc["rows"] = rows

    # ---- (7) invariant AFTER ----------------------------------------------------------------
    sif_after = sif_hash_snapshot(os.path.join(logs_dir, f"sif_after_kfold5mirror_{tag}.txt"))
    doc["sif_after_path"] = sif_after
    diff = subprocess.run(["diff", sif_before, sif_after], capture_output=True, text=True, timeout=120)
    doc["sif_invariant_diff_empty"] = (diff.returncode == 0 and not diff.stdout.strip())
    doc["sif_invariant_diff"] = diff.stdout if not doc["sif_invariant_diff_empty"] else ""

    # ---- (8) verdict from rows --------------------------------------------------------------
    verdict, reasons, per_subject, worst, mean = verdict_from_rows(rows, subjects, budget, stop)
    if not doc["sif_invariant_diff_empty"]:
        reasons = list(reasons) + ["G-invariant FAILED: shipped .sif / canonical_sha256.txt changed"]
        verdict = "FAIL"
    doc["per_subject"] = per_subject
    doc["worst_timed_sec"] = worst
    doc["mean_timed_sec"] = mean
    doc["margin_frac"] = ((budget - worst) / budget) if worst is not None else None

    # ---- (9) INFO (never gating) ------------------------------------------------------------
    info = {}
    try:
        from task4_ens5_equivalence import dice_per_class, agreement_fraction  # numpy/nibabel
        by = {(r["config"], r["sid"]): r for r in rows}
        m1_arch = os.path.join(os.path.dirname(m1_overlay), "outputs_2044695")
        for sid in subjects:
            e = {}
            a = by.get((CFG_NEW_MIRROR, sid), {}).get("output_path")
            b = by.get((CFG_NEW_BIND_GEO, sid), {}).get("output_path")
            if a and b:
                ma, mb = _load_mask(a), _load_mask(b)
                e["mirror_vs_nomirror"] = {
                    "dice_nerve": dice_per_class(ma, mb, 1), "dice_vessel": dice_per_class(ma, mb, 2),
                    "agreement_fraction": agreement_fraction(ma, mb),
                    "fg_voxels_mirror": int((ma > 0).sum()), "fg_voxels_nomirror": int((mb > 0).sum()),
                    "nerve_voxels_mirror": int((ma == 1).sum()), "nerve_voxels_nomirror": int((mb == 1).sum()),
                    "vessel_voxels_mirror": int((ma == 2).sum()), "vessel_voxels_nomirror": int((mb == 2).sum()),
                }
                for arch_cfg, label in (("kfold3_anchor", "vs_m1_kfold3_anchor"),
                                        ("single_mirror8", "vs_m1_single_mirror8"),
                                        ("single_nomirror", "vs_m1_single_nomirror")):
                    p = os.path.join(m1_arch, arch_cfg, sid, f"{sid}{cth.EXT[4]}")
                    if os.path.isfile(p):
                        mp = _load_mask(p)
                        if mp.shape == ma.shape:
                            e[label] = {"dice_nerve": dice_per_class(ma, mp, 1),
                                        "dice_vessel": dice_per_class(ma, mp, 2),
                                        "agreement_fraction": agreement_fraction(ma, mp),
                                        "identical_mask": bool((ma == mp).all()),
                                        "archive_mask_sha256": sha256_mask_array(p)}
                        else:
                            e[label] = {"shape_mismatch": [list(ma.shape), list(mp.shape)]}
            info[sid] = e
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    doc["info"] = info

    return finish(verdict, reasons, 0 if verdict == "PASS" else 1)


def build_argparser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("derive")
    d.add_argument("--baked-text", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--m1-json", default=M1_JSON_DEFAULT)
    g = sub.add_parser("gates")
    g.add_argument("--sif", required=True)
    g.add_argument("--geo-sif", required=True)
    g.add_argument("--kfold3-sif", required=True)
    g.add_argument("--ckpt", required=True)
    g.add_argument("--m1-json", default=M1_JSON_DEFAULT)
    g.add_argument("--precedent", default=PRECEDENT_DEFAULT)
    g.add_argument("--out", required=True)
    g.add_argument("--tag", default=os.environ.get("SLURM_JOB_ID", "local"))
    g.add_argument("--budget-sec", type=float, default=120.0)
    g.add_argument("--stop-sec", type=float, default=110.0)
    return ap


def main():
    ap = build_argparser()
    args = ap.parse_args()
    if args.selftest:
        return 0 if run_selftest() else 1
    if args.cmd == "derive":
        return run_derive(args)
    if args.cmd == "gates":
        return run_gates(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
