#!/usr/bin/env python3
"""
an earlier task -- derive + gate `task4_geo_mirror.sif`, the T4 Methods-track VAL
attempt-3 candidate: the SCORED `task4_geo.sif` (submission 9774628, sha 8a6986f7...1c36)
inference path -- 0.5 mm conform, run_id 690109 head, v3=89708 stem -- with 8-way mirror TTA.

WHAT THIS PROVES (and why every prior T4 candidate passed the same six-gate suite):

  * The ONLY delta between the new image and the scored geo image is `/app/predict_base.py`,
    and that file is byte-identical to an earlier plan's M1 overlay (sha cd8a1389...), which was
    itself derived from the geo container's OWN BAKED module (sha 6e0340b8..., NOT repo HEAD --
    commit fce124e drifted HEAD after the Aug-2 build) and timed at 96.19 s worst on H100 NVL
    (job 2044695). `/app/model.ckpt` and `/app/predict.py` are extracted from task4_geo.sif and
    re-hashed inside the new image (G-prov, done by build_task4_geo_mirror.slurm; re-checked
    here from OUTSIDE the build job).

  * G-equiv is a 4-configuration SAME-JOB bit-identity proof on ONE image pair, per subject:
        new_mirror   = NEW image as-is                              (TIMED; the shipped path)
        geo_nomirror = GEO image as-is                              (the scored 9774628 path)
        new_bind_geo = NEW image + geo's baked module bind-mounted  (mirror removed)
        geo_bind_m1  = GEO image + M1 overlay bind-mounted          (the M1-validated path)
    Required: mask(new_bind_geo) == mask(geo_nomirror)  -- the ONLY change is the overlay;
              mask(new_mirror)   == mask(geo_bind_m1)   -- the shipped mirror path IS M1's;
              mask(new_mirror)   != mask(geo_nomirror)  -- mirror actually changes the mask;
              MIRROR_PROBE_ACTIVE present on new_mirror + geo_bind_m1, ABSENT on the other two.
    Mask identity is on the DECOMPRESSED uint8 voxel array (sha256_mask_array), not the .nii.gz
    file bytes -- a gzip container can differ for reasons unrelated to the voxels.

  * G-timing: worst TIMED new_mirror case against the 120 s/case budget with a STOP threshold
    of 110 s (verdict FAIL_TIMING_STOP above it). Must run on the H100 class (nvl/h100) --
    the budget is defined on H100 and M1's 96.19 s was measured there; a100 numbers are not
    comparable and could produce a false STOP or a false PASS.

  * G-invariant: sha256 of every image under $FOMO_ROOT/containers/*.sif plus
    canonical_sha256.txt before and after every container invocation; diff must be empty.

REUSE, NOT RE-IMPLEMENTATION (D-fidelity): the derivation (derive_mirror_overlay,
assert_overlay_diff), the baked-module extraction, the mirror-kwarg preflight, the T2 path
resolver, the mask hash, the invariance snapshot and the stem assertion are all imported from
cluster/t4_incontainer_mirror_timing.py -- the module that produced the M1 numbers. The
equivalence metrics (dice_per_class, agreement_fraction) come from
cluster/task4_ens5_equivalence.py. Nothing statistical is decided by grepping stdout: verdicts
come from row dicts and file hashes (memory: "a gate that cannot fail is not a gate").

⚠️ One deliberate local helper: `cat_in_image()`. The reused `extract_baked_module()` RAISES
unless the bare anchor literal is present, and the NEW image's module carries the MIRRORED
literal (`..., overlap=0.5, mirror=True)`), which does not contain the bare anchor as a
substring. So the NEW image's module is read with a plain `apptainer exec cat`, and
`extract_baked_module()` is used only on the GEO image, where the anchor check is meaningful.

USAGE
  --selftest    pure Mac/cluster check, ZERO apptainer/GPU: (i) runs the M1 module's own
                --selftest as a subprocess (rc 0 required); (ii) exercises verdict_from_rows()
                on synthetic rows for every failure mode; (iii) asserts the local M1 JSON has
                the keys this script depends on. Prints "SELFTEST OK n/n", exit 0/1.
  derive        --baked-text FILE --out FILE --m1-json FILE
                Refuses unless sha256_text(FILE) == m1.predict_base_baked_sha256; derives;
                asserts diff shape, n == 2, and sha256_text(derived) == m1.predict_base_mirror_
                sha256 (byte-identical to the overlay M1 timed and validated); writes --out.
  gates         --sif NEW --geo-sif GEO --m1-json FILE --precedent FILE --out RESULT --tag TAG
                [--budget-sec 120 --stop-sec 110]  -- GPU node, OUTSIDE any container.
"""
import argparse
import json
import os
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import t4_incontainer_mirror_timing as m1mod  # noqa: E402
from t4_incontainer_mirror_timing import (  # noqa: E402
    MARKER_TOKEN,
    ANCHOR,
    apptainer_exec,
    assert_overlay_diff,
    derive_mirror_overlay,
    extract_baked_module,
    probe_mirror_kwarg,
    sha256_file,
    sha256_mask_array,
    sha256_text,
    sif_hash_snapshot,
    stem_canonical_ok,
    t2_path_for,
)
import container_timing_harness as cth  # noqa: E402

FOMO_ROOT = m1mod.FOMO_ROOT

CONFIG_NEW_MIRROR = "new_mirror"
CONFIG_GEO_NOMIRROR = "geo_nomirror"
CONFIG_NEW_BIND_GEO = "new_bind_geo"
CONFIG_GEO_BIND_M1 = "geo_bind_m1"
CONFIGS = (CONFIG_NEW_MIRROR, CONFIG_GEO_NOMIRROR, CONFIG_NEW_BIND_GEO, CONFIG_GEO_BIND_M1)
MIRROR_CONFIGS = {CONFIG_NEW_MIRROR, CONFIG_GEO_BIND_M1}
NONMIRROR_CONFIGS = {CONFIG_GEO_NOMIRROR, CONFIG_NEW_BIND_GEO}
TIMED_CONFIGS = {CONFIG_NEW_MIRROR}

M1_REQUIRED_KEYS = ("predict_base_baked_sha256", "predict_base_mirror_sha256", "sif_sha256",
                    "sif_paths", "subjects", "predict_base_mirror_path")

DEFAULT_BUDGET_SEC = 120.0
DEFAULT_STOP_SEC = 110.0

VERDICT_PASS = "PASS"
VERDICT_FAIL = "FAIL"
VERDICT_FAIL_TIMING_STOP = "FAIL_TIMING_STOP"


# =============================================================================================
# PURE -- exercised by --selftest
# =============================================================================================

def verdict_from_rows(rows, subjects, budget_sec=DEFAULT_BUDGET_SEC, stop_sec=DEFAULT_STOP_SEC):
    """rows: list of dicts {sid, config, seconds, returncode, output_sha256,
    output_mask_sha256, marker_seen, timed}. Returns a dict with verdict, fail_reasons,
    worst_timed_sec, mean_timed_sec, per-subject relation booleans.

    Structural failures (missing rows, rc != 0, marker proofs, mask identities, a timed row at
    or over budget) -> "FAIL". Worst TIMED new_mirror above stop_sec with no structural
    failure -> "FAIL_TIMING_STOP". Otherwise "PASS". Never decides anything from stdout text."""
    fail = []
    by = {}
    for r in rows:
        by[(r["config"], r["sid"])] = r
    per_subject = {}
    for sid in subjects:
        rel = {}
        missing = [c for c in CONFIGS if (c, sid) not in by]
        if missing:
            fail.append(f"{sid}: missing config row(s) {missing}")
            per_subject[sid] = {"missing": missing}
            continue
        for c in CONFIGS:
            r = by[(c, sid)]
            if int(r.get("returncode", 1)) != 0:
                fail.append(f"{sid}/{c}: returncode {r.get('returncode')!r} != 0")
            if c in MIRROR_CONFIGS and not r.get("marker_seen"):
                fail.append(f"{sid}/{c}: {MARKER_TOKEN} marker ABSENT on a mirror config")
            if c in NONMIRROR_CONFIGS and r.get("marker_seen"):
                fail.append(f"{sid}/{c}: {MARKER_TOKEN} marker PRESENT on a non-mirror config")
        nm = by[(CONFIG_NEW_MIRROR, sid)]["output_mask_sha256"]
        gn = by[(CONFIG_GEO_NOMIRROR, sid)]["output_mask_sha256"]
        nbg = by[(CONFIG_NEW_BIND_GEO, sid)]["output_mask_sha256"]
        gbm = by[(CONFIG_GEO_BIND_M1, sid)]["output_mask_sha256"]
        rel["new_bind_geo_eq_geo_nomirror"] = (nbg == gn)
        rel["new_mirror_eq_geo_bind_m1"] = (nm == gbm)
        rel["new_mirror_ne_geo_nomirror"] = (nm != gn)
        if not rel["new_bind_geo_eq_geo_nomirror"]:
            fail.append(f"{sid}: mask(new_bind_geo) != mask(geo_nomirror) -- the new image "
                        f"differs from the scored geo image by more than the overlay")
        if not rel["new_mirror_eq_geo_bind_m1"]:
            fail.append(f"{sid}: mask(new_mirror) != mask(geo_bind_m1) -- the shipped mirror "
                        f"path is not the M1-validated path")
        if not rel["new_mirror_ne_geo_nomirror"]:
            fail.append(f"{sid}: mask(new_mirror) == mask(geo_nomirror) -- mirror TTA changed "
                        f"nothing; the overlay did not take effect")
        per_subject[sid] = rel

    timed = [r for r in rows if r.get("timed") and r["config"] in TIMED_CONFIGS
             and r["sid"] in set(subjects)]
    if len(timed) != len(subjects):
        fail.append(f"expected {len(subjects)} timed {CONFIG_NEW_MIRROR} rows, got {len(timed)}")
    worst = max((float(r["seconds"]) for r in timed), default=None)
    mean = (sum(float(r["seconds"]) for r in timed) / len(timed)) if timed else None
    for r in timed:
        if float(r["seconds"]) >= budget_sec:
            fail.append(f"{r['sid']}/{r['config']}: {float(r['seconds']):.2f}s >= budget "
                        f"{budget_sec}s")
    timing_stop = (worst is not None and worst > stop_sec)

    if fail:
        verdict = VERDICT_FAIL
        if timing_stop:
            fail.append(f"worst timed {worst:.2f}s > stop {stop_sec}s")
    elif timing_stop:
        verdict = VERDICT_FAIL_TIMING_STOP
        fail.append(f"worst timed {CONFIG_NEW_MIRROR} {worst:.2f}s > stop threshold "
                    f"{stop_sec}s (budget {budget_sec}s) -- STOP before any Synapse call")
    else:
        verdict = VERDICT_PASS
    return {
        "verdict": verdict,
        "fail_reasons": fail,
        "worst_timed_sec": worst,
        "mean_timed_sec": mean,
        "margin_frac": (None if worst is None else (budget_sec - worst) / budget_sec),
        "per_subject": per_subject,
    }


def load_m1(path):
    with open(path) as f:
        m1 = json.load(f)
    missing = [k for k in M1_REQUIRED_KEYS if k not in m1]
    if missing:
        raise RuntimeError(f"M1 JSON {path} is missing required key(s): {missing}")
    return m1


# =============================================================================================
# --selftest
# =============================================================================================

def _synthetic_rows(subjects=("sub-01", "sub-02"), worst=95.0):
    rows = []
    for i, sid in enumerate(subjects):
        base = f"{sid}-base-mask"
        mirr = f"{sid}-mirror-mask"
        secs = worst if i == 0 else worst - 1.0
        rows.append({"sid": sid, "config": CONFIG_NEW_MIRROR, "seconds": secs, "returncode": 0,
                     "output_sha256": mirr + "-file-a", "output_mask_sha256": mirr,
                     "marker_seen": True, "timed": True})
        rows.append({"sid": sid, "config": CONFIG_GEO_NOMIRROR, "seconds": 38.0, "returncode": 0,
                     "output_sha256": base + "-file-b", "output_mask_sha256": base,
                     "marker_seen": False, "timed": False})
        rows.append({"sid": sid, "config": CONFIG_NEW_BIND_GEO, "seconds": 38.5, "returncode": 0,
                     "output_sha256": base + "-file-c", "output_mask_sha256": base,
                     "marker_seen": False, "timed": False})
        rows.append({"sid": sid, "config": CONFIG_GEO_BIND_M1, "seconds": 96.0, "returncode": 0,
                     "output_sha256": mirr + "-file-d", "output_mask_sha256": mirr,
                     "marker_seen": True, "timed": False})
    return rows


def run_selftest():
    results = []

    def check(name, cond):
        results.append((name, bool(cond)))
        print(f"[selftest] {name}: {'PASS' if cond else 'FAIL'}")

    # (i) the derivation's OWN selftest, as a subprocess (rc 0 required)
    m1_script = os.path.join(_HERE, "t4_incontainer_mirror_timing.py")
    proc = subprocess.run([sys.executable, m1_script, "--selftest"], capture_output=True,
                          text=True, timeout=600)
    last = (proc.stdout or "").strip().splitlines()[-1:] or [""]
    check(f"i t4_incontainer_mirror_timing.py --selftest rc == 0 (rc={proc.returncode}, "
          f"last line {last[0]!r})", proc.returncode == 0 and last[0] == "SELFTEST OK")

    # (ii) verdict_from_rows on synthetic rows
    subjects = ["sub-01", "sub-02"]
    v = verdict_from_rows(_synthetic_rows(subjects), subjects)
    check(f"ii all-green synthetic rows -> PASS (got {v['verdict']}, reasons={v['fail_reasons']})",
          v["verdict"] == VERDICT_PASS and not v["fail_reasons"])

    rows = _synthetic_rows(subjects)
    for r in rows:
        if r["sid"] == "sub-02" and r["config"] == CONFIG_NEW_MIRROR:
            r["marker_seen"] = False
    v = verdict_from_rows(rows, subjects)
    check(f"ii marker missing on a mirror row -> FAIL (got {v['verdict']})",
          v["verdict"] == VERDICT_FAIL and any("ABSENT" in x for x in v["fail_reasons"]))

    rows = _synthetic_rows(subjects)
    for r in rows:
        if r["sid"] == "sub-01" and r["config"] == CONFIG_NEW_BIND_GEO:
            r["marker_seen"] = True
    v = verdict_from_rows(rows, subjects)
    check(f"ii marker present on a non-mirror row -> FAIL (got {v['verdict']})",
          v["verdict"] == VERDICT_FAIL and any("PRESENT" in x for x in v["fail_reasons"]))

    rows = _synthetic_rows(subjects)
    for r in rows:
        if r["sid"] == "sub-01" and r["config"] == CONFIG_NEW_BIND_GEO:
            r["output_mask_sha256"] = "DIFFERENT"
    v = verdict_from_rows(rows, subjects)
    check(f"ii mask(new_bind_geo) != mask(geo_nomirror) -> FAIL (got {v['verdict']})",
          v["verdict"] == VERDICT_FAIL
          and any("mask(new_bind_geo) != mask(geo_nomirror)" in x for x in v["fail_reasons"]))

    rows = _synthetic_rows(subjects)
    for r in rows:
        if r["sid"] == "sub-02" and r["config"] == CONFIG_GEO_BIND_M1:
            r["output_mask_sha256"] = "DIFFERENT"
    v = verdict_from_rows(rows, subjects)
    check(f"ii mask(new_mirror) != mask(geo_bind_m1) -> FAIL (got {v['verdict']})",
          v["verdict"] == VERDICT_FAIL
          and any("mask(new_mirror) != mask(geo_bind_m1)" in x for x in v["fail_reasons"]))

    rows = _synthetic_rows(subjects)
    for r in rows:
        if r["sid"] == "sub-01" and r["config"] in (CONFIG_NEW_MIRROR, CONFIG_GEO_BIND_M1):
            r["output_mask_sha256"] = "sub-01-base-mask"   # mirror == nomirror
    v = verdict_from_rows(rows, subjects)
    check(f"ii mask(new_mirror) == mask(geo_nomirror) -> FAIL (got {v['verdict']})",
          v["verdict"] == VERDICT_FAIL
          and any("mask(new_mirror) == mask(geo_nomirror)" in x for x in v["fail_reasons"]))

    v = verdict_from_rows(_synthetic_rows(subjects, worst=110.01), subjects)
    check(f"ii worst timed 110.01 s -> FAIL_TIMING_STOP (got {v['verdict']}, "
          f"worst={v['worst_timed_sec']})", v["verdict"] == VERDICT_FAIL_TIMING_STOP)

    v = verdict_from_rows(_synthetic_rows(subjects, worst=109.9), subjects)
    check(f"ii worst timed 109.9 s -> PASS (got {v['verdict']}, worst={v['worst_timed_sec']})",
          v["verdict"] == VERDICT_PASS)

    v = verdict_from_rows(_synthetic_rows(subjects, worst=120.5), subjects)
    check(f"ii worst timed 120.5 s (>= budget) -> FAIL, never a bare timing-stop "
          f"(got {v['verdict']})", v["verdict"] == VERDICT_FAIL)

    rows = [r for r in _synthetic_rows(subjects) if not (r["sid"] == "sub-02"
                                                         and r["config"] == CONFIG_GEO_BIND_M1)]
    v = verdict_from_rows(rows, subjects)
    check(f"ii a missing config row -> FAIL (got {v['verdict']})",
          v["verdict"] == VERDICT_FAIL and any("missing config" in x for x in v["fail_reasons"]))

    rows = _synthetic_rows(subjects)
    for r in rows:
        if r["sid"] == "sub-01" and r["config"] == CONFIG_GEO_NOMIRROR:
            r["returncode"] = 1
    v = verdict_from_rows(rows, subjects)
    check(f"ii a non-zero returncode on any row -> FAIL (got {v['verdict']})",
          v["verdict"] == VERDICT_FAIL and any("returncode" in x for x in v["fail_reasons"]))

    # (iii) the local M1 JSON has the keys this script depends on
    m1_path = os.path.join(_HERE, "t4_incontainer_mirror_timing_result.json")
    try:
        m1 = load_m1(m1_path)
        ok = (len(m1["predict_base_baked_sha256"]) == 64
              and len(m1["predict_base_mirror_sha256"]) == 64
              and m1["sif_paths"]["single_nomirror"] in m1["sif_sha256"]
              and list(m1["subjects"]) == ["sub-01", "sub-02", "sub-03", "sub-04", "sub-05"])
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"[selftest] M1 JSON load failed: {exc}", file=sys.stderr)
    check(f"iii local M1 JSON {os.path.basename(m1_path)} loads with keys {M1_REQUIRED_KEYS}", ok)

    n_ok = sum(1 for _, p in results if p)
    n = len(results)
    ok_all = n_ok == n
    print(f"SELFTEST {'OK' if ok_all else 'FAILED'} {n_ok}/{n}")
    return ok_all


# =============================================================================================
# derive
# =============================================================================================

def run_derive(args):
    m1 = load_m1(args.m1_json)
    with open(args.baked_text) as f:
        text = f.read()
    baked_sha = sha256_text(text)
    if baked_sha != m1["predict_base_baked_sha256"]:
        print(json.dumps({"error": "baked module sha256 mismatch -- refusing to derive from any "
                                   "module other than the one M1 derived from",
                          "baked_sha256": baked_sha,
                          "expected_baked_sha256": m1["predict_base_baked_sha256"]}))
        return 1
    if ANCHOR not in text:
        print(json.dumps({"error": "baked module lacks the anchor literal", "anchor": ANCHOR}))
        return 1
    try:
        derived, n = derive_mirror_overlay(text)
        summary = assert_overlay_diff(text, derived)
    except RuntimeError as exc:
        print(json.dumps({"error": f"derivation failed: {exc}"}))
        return 1
    derived_sha = sha256_text(derived)
    if n != 2:
        print(json.dumps({"error": f"n_replacements {n} != 2", "n_replacements": n}))
        return 1
    if derived_sha != m1["predict_base_mirror_sha256"]:
        print(json.dumps({"error": "derived overlay sha256 != M1's predict_base_mirror_sha256 -- "
                                   "the staged module would NOT be the overlay M1 timed/validated",
                          "derived_sha256": derived_sha,
                          "expected_mirror_sha256": m1["predict_base_mirror_sha256"]}))
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(derived)
    written_sha = sha256_file(args.out)
    if written_sha != derived_sha:
        print(json.dumps({"error": "written file sha256 != derived text sha256 (newline "
                                   "translation?)", "written_sha256": written_sha,
                          "derived_sha256": derived_sha}))
        return 1
    print(json.dumps({"baked_sha256": baked_sha, "derived_sha256": derived_sha,
                      "n_replacements": n, "diff_summary": summary, "out": args.out}))
    return 0


# =============================================================================================
# gates -- GPU node, OUTSIDE any container
# =============================================================================================

def cat_in_image(sif, path):
    """Plain `apptainer exec <sif> cat <path>` -> text. Used for the NEW image's module (whose
    mirrored literal does not contain the bare anchor, so extract_baked_module would raise) and
    for /app/predict.py on both images."""
    cmd, proc = apptainer_exec(sif, ["cat", path], [f"{FOMO_ROOT}:{FOMO_ROOT}"], timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"cat_in_image({sif}, {path}): exit={proc.returncode}\n"
                           f"{(proc.stderr or '')[-2000:]}")
    return proc.stdout


def sha256_in_image(sif, path):
    cmd, proc = apptainer_exec(sif, ["sha256sum", path], [f"{FOMO_ROOT}:{FOMO_ROOT}"],
                               timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"sha256_in_image({sif}, {path}): exit={proc.returncode}\n"
                           f"{(proc.stderr or '')[-2000:]}")
    return proc.stdout.split()[0]


def _gpu_name():
    try:
        import torch  # noqa: WPS433
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    proc = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                          capture_output=True, text=True, timeout=120)
    return (proc.stdout or "").strip().splitlines()[0] if proc.returncode == 0 and proc.stdout.strip() else None


def run_gates(args):
    t0 = time.time()
    m1 = load_m1(args.m1_json)
    budget_sec = float(args.budget_sec)
    stop_sec = float(args.stop_sec)
    new_sif = os.path.abspath(args.sif)
    geo_sif = os.path.abspath(args.geo_sif)
    tag = args.tag
    for p in (new_sif, geo_sif):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"image missing: {p}")

    with open(args.precedent) as f:
        precedent = json.load(f)
    subjects = list(precedent["subjects"])
    if subjects != list(m1["subjects"]):
        raise RuntimeError(f"precedent subjects {subjects} != M1 subjects {m1['subjects']}")
    print(f"subjects: {subjects}", flush=True)

    # (1) invariance BEFORE + stem assertion
    logs_dir = os.path.join(FOMO_ROOT, "logs")
    sif_before = sif_hash_snapshot(os.path.join(logs_dir, f"sif_before_geomirror_{tag}.txt"))
    stem_ok, stem_seen = stem_canonical_ok()
    if not stem_ok:
        raise RuntimeError(f"canonical_sha256.txt hash {stem_seen} != locked v3 stem")
    print(f"stem-provenance OK ({stem_seen}); invariance BEFORE -> {sif_before}", flush=True)

    # (2) image identities
    geo_expected = m1["sif_sha256"][m1["sif_paths"]["single_nomirror"]]
    geo_sha = sha256_file(geo_sif)
    if geo_sha != geo_expected:
        raise RuntimeError(f"GEO image sha256 {geo_sha} != M1's scored geo image {geo_expected}")
    new_sha = sha256_file(new_sif)
    print(f"geo image sha256 = {geo_sha} (== M1's scored 9774628 artifact)", flush=True)
    print(f"new image sha256 = {new_sha}", flush=True)

    # (3) structural: baked modules, ckpt, predict.py
    new_pb_text = cat_in_image(new_sif, "/app/predict_base.py")
    new_pb_sha = sha256_text(new_pb_text)
    if new_pb_sha != m1["predict_base_mirror_sha256"]:
        raise RuntimeError(f"NEW /app/predict_base.py sha256 {new_pb_sha} != M1 overlay "
                           f"{m1['predict_base_mirror_sha256']}")
    geo_pb_text = extract_baked_module(geo_sif)
    geo_pb_sha = sha256_text(geo_pb_text)
    if geo_pb_sha != m1["predict_base_baked_sha256"]:
        raise RuntimeError(f"GEO /app/predict_base.py sha256 {geo_pb_sha} != M1 baked "
                           f"{m1['predict_base_baked_sha256']}")
    baked_geo_path = os.path.join(os.path.dirname(new_sif), "predict_base_baked_geo.py")
    with open(baked_geo_path, "w") as f:
        f.write(geo_pb_text)
    if sha256_file(baked_geo_path) != geo_pb_sha:
        raise RuntimeError("written predict_base_baked_geo.py sha256 != extracted text sha256")
    # sanity: the derivation from the geo baked text reproduces the NEW baked module exactly
    rederived, n_rep = derive_mirror_overlay(geo_pb_text)
    if sha256_text(rederived) != new_pb_sha or n_rep != 2:
        raise RuntimeError("re-deriving the overlay from the GEO baked text does not reproduce "
                           "the NEW image's baked module byte-for-byte")
    print(f"NEW /app/predict_base.py sha256 = {new_pb_sha} (== M1 overlay)", flush=True)
    print(f"GEO /app/predict_base.py sha256 = {geo_pb_sha} (== M1 baked) -> {baked_geo_path}",
          flush=True)

    new_ckpt_sha = sha256_in_image(new_sif, "/app/model.ckpt")
    geo_ckpt_sha = sha256_in_image(geo_sif, "/app/model.ckpt")
    if new_ckpt_sha != geo_ckpt_sha:
        raise RuntimeError(f"/app/model.ckpt differs: NEW {new_ckpt_sha} vs GEO {geo_ckpt_sha}")
    new_predict = cat_in_image(new_sif, "/app/predict.py")
    geo_predict = cat_in_image(geo_sif, "/app/predict.py")
    if new_predict != geo_predict:
        raise RuntimeError("/app/predict.py differs between NEW and GEO images")
    predict_sha = sha256_text(new_predict)
    print(f"/app/model.ckpt sha256 = {new_ckpt_sha} (identical in both images)", flush=True)
    print(f"/app/predict.py sha256 = {predict_sha} (identical in both images)", flush=True)

    # (4) mirror kwarg preflight inside the NEW image
    swp_sigs = probe_mirror_kwarg(new_sif)
    print(f"mirror kwarg preflight OK -- {swp_sigs[:200]}...", flush=True)

    # (5) M1 overlay file identity
    overlay_path = m1["predict_base_mirror_path"]
    if not os.path.isfile(overlay_path):
        raise FileNotFoundError(f"M1 overlay missing: {overlay_path}")
    overlay_sha = sha256_file(overlay_path)
    if overlay_sha != m1["predict_base_mirror_sha256"]:
        raise RuntimeError(f"M1 overlay on disk {overlay_sha} != recorded "
                           f"{m1['predict_base_mirror_sha256']}")
    print(f"M1 overlay {overlay_path} sha256 = {overlay_sha} (== recorded)", flush=True)

    # (6) the four configurations per subject
    out_root = os.path.join(FOMO_ROOT, "t4geomirror_build", f"gates_outputs_{tag}")
    os.makedirs(out_root, exist_ok=True)
    sif_for = {CONFIG_NEW_MIRROR: new_sif, CONFIG_GEO_NOMIRROR: geo_sif,
               CONFIG_NEW_BIND_GEO: new_sif, CONFIG_GEO_BIND_M1: geo_sif}
    extra_bind = {CONFIG_NEW_MIRROR: None, CONFIG_GEO_NOMIRROR: None,
                  CONFIG_NEW_BIND_GEO: f"{baked_geo_path}:/app/predict_base.py:ro",
                  CONFIG_GEO_BIND_M1: f"{overlay_path}:/app/predict_base.py:ro"}

    def invoke(cfg, sid, timed):
        t2 = t2_path_for(sid)
        ses_dir = os.path.dirname(t2)
        out_dir = os.path.join(out_root, cfg, sid)
        os.makedirs(out_dir, exist_ok=True)
        out_name = f"{sid}{cth.EXT[4]}"
        out_file = os.path.join(out_dir, out_name)
        if os.path.exists(out_file):
            os.remove(out_file)
        binds = [f"{FOMO_ROOT}:{FOMO_ROOT}", f"{ses_dir}:/input:ro", f"{out_dir}:/output"]
        if extra_bind[cfg]:
            binds.append(extra_bind[cfg])
        argv = ["python", "/app/predict.py", "--t2", f"/input/{os.path.basename(t2)}",
                "--output", f"/output/{out_name}"]
        env = dict(os.environ)
        env["APPTAINERENV_PYTHONDONTWRITEBYTECODE"] = "1"
        env["SINGULARITYENV_PYTHONDONTWRITEBYTECODE"] = "1"
        cmd = ["apptainer", "exec", "--nv"]
        for b in binds:
            cmd += ["--bind", b]
        cmd += [sif_for[cfg]] + argv
        print(f"[{cfg}/{sid}] $ {' '.join(cmd)}", flush=True)
        t_start = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
        seconds = time.perf_counter() - t_start
        marker_seen = (MARKER_TOKEN in (proc.stdout or "")) or (MARKER_TOKEN in (proc.stderr or ""))
        row = {"sid": sid, "config": cfg, "seconds": seconds, "returncode": proc.returncode,
               "output_path": out_file, "output_sha256": None, "output_mask_sha256": None,
               "marker_seen": bool(marker_seen), "timed": bool(timed)}
        if proc.returncode != 0 or not os.path.isfile(out_file):
            tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-15:])
            row["error_tail"] = tail
            print(f"[{cfg}/{sid}] rc={proc.returncode} output_exists={os.path.isfile(out_file)}"
                  f"\n{tail}", flush=True)
            if proc.returncode == 0:
                row["returncode"] = 97  # rc 0 but no output is a failure
            return row
        row["output_sha256"] = sha256_file(out_file)
        row["output_mask_sha256"] = sha256_mask_array(out_file)
        print(f"[{cfg}/{sid}] {seconds:.2f}s marker_seen={marker_seen} "
              f"mask_sha256={row['output_mask_sha256'][:16]}...", flush=True)
        return row

    warmup = invoke(CONFIG_NEW_MIRROR, subjects[0], timed=False)
    print(f"warm-up (EXCLUDED from timing): {warmup['seconds']:.2f}s rc={warmup['returncode']}",
          flush=True)

    rows = []
    for sid in subjects:
        for cfg in CONFIGS:
            rows.append(invoke(cfg, sid, timed=(cfg in TIMED_CONFIGS)))

    # (7) invariance AFTER
    sif_after = sif_hash_snapshot(os.path.join(logs_dir, f"sif_after_geomirror_{tag}.txt"))
    diff_proc = subprocess.run(["diff", sif_before, sif_after], capture_output=True, text=True,
                               timeout=120)
    sif_invariant_diff_empty = (diff_proc.returncode == 0 and not diff_proc.stdout.strip())
    print(f"invariance diff empty: {sif_invariant_diff_empty}", flush=True)

    # (8) verdict from the row dicts
    v = verdict_from_rows(rows, subjects, budget_sec=budget_sec, stop_sec=stop_sec)
    fail_reasons = list(v["fail_reasons"])
    verdict = v["verdict"]
    if not sif_invariant_diff_empty:
        fail_reasons.append("G-invariant: shipped .sif / canonical_sha256.txt CHANGED:\n"
                            + diff_proc.stdout)
        verdict = VERDICT_FAIL

    # (9) INFO (never gating)
    info = {"vs_m1_archive": {}, "mirror_vs_nomirror": {}, "vs_m1_rows": {}}
    try:
        import numpy as np  # noqa: WPS433
        import nibabel as nib  # noqa: WPS433
        from task4_ens5_equivalence import agreement_fraction, dice_per_class  # noqa: WPS433
        by = {(r["config"], r["sid"]): r for r in rows}
        m1_rows = {(r["config"], r["sid"]): r for r in m1.get("rows", [])}
        archive_root = os.path.join(os.path.dirname(overlay_path), "outputs_2044695",
                                    "single_mirror8")
        for sid in subjects:
            nm = by.get((CONFIG_NEW_MIRROR, sid))
            gn = by.get((CONFIG_GEO_NOMIRROR, sid))
            if nm and gn and nm.get("output_mask_sha256") and gn.get("output_mask_sha256"):
                a = np.asarray(nib.load(nm["output_path"]).dataobj).astype("uint8")
                b = np.asarray(nib.load(gn["output_path"]).dataobj).astype("uint8")
                info["mirror_vs_nomirror"][sid] = {
                    "agreement_fraction": agreement_fraction(a, b),
                    "dice_class1": dice_per_class(a, b, 1),
                    "dice_class2": dice_per_class(a, b, 2),
                    "fg_voxels_mirror": int((a > 0).sum()),
                    "fg_voxels_nomirror": int((b > 0).sum()),
                }
                arch = os.path.join(archive_root, sid, f"{sid}.nii.gz")
                if os.path.isfile(arch):
                    c = np.asarray(nib.load(arch).dataobj).astype("uint8")
                    info["vs_m1_archive"][sid] = {
                        "archive_path": arch,
                        "identical": bool(a.shape == c.shape and np.array_equal(a, c)),
                        "agreement_fraction": (agreement_fraction(a, c) if a.shape == c.shape else None),
                        "dice_class1": (dice_per_class(a, c, 1) if a.shape == c.shape else None),
                        "dice_class2": (dice_per_class(a, c, 2) if a.shape == c.shape else None),
                    }
                m1r = m1_rows.get(("single_mirror8", sid))
                if m1r:
                    info["vs_m1_rows"][sid] = {
                        "m1_single_mirror8_mask_sha256": m1r.get("output_mask_sha256"),
                        "matches_new_mirror_mask_sha256":
                            m1r.get("output_mask_sha256") == nm.get("output_mask_sha256"),
                        "m1_single_mirror8_seconds": m1r.get("seconds"),
                    }
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"INFO block failed (non-gating): {exc!r}"

    doc = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "quick_task": "260815-anu",
        "verdict": verdict,
        "fail_reasons": fail_reasons,
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "hostname": os.uname().nodename,
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
        "gpu_name": _gpu_name(),
        "budget_sec": budget_sec,
        "stop_sec": stop_sec,
        "worst_timed_sec": v["worst_timed_sec"],
        "mean_timed_sec": v["mean_timed_sec"],
        "margin_frac": v["margin_frac"],
        "warmup_sec": warmup["seconds"],
        "warmup_row_excluded": warmup,
        "timed_config": CONFIG_NEW_MIRROR,
        "new_sif": new_sif, "new_sif_sha256": new_sha,
        "geo_sif": geo_sif, "geo_sif_sha256": geo_sha,
        "new_predict_base_sha256": new_pb_sha,
        "geo_predict_base_sha256": geo_pb_sha,
        "geo_baked_module_written_to": baked_geo_path,
        "m1_overlay_path": overlay_path, "m1_overlay_sha256": overlay_sha,
        "model_ckpt_sha256_both_images": new_ckpt_sha,
        "predict_py_sha256_both_images": predict_sha,
        "sliding_window_predict_signatures": swp_sigs,
        "sif_invariant_diff_empty": sif_invariant_diff_empty,
        "sif_before_path": sif_before, "sif_after_path": sif_after,
        "stem_canonical_sha256_ok": stem_ok,
        "subjects": subjects,
        "per_subject": v["per_subject"],
        "rows": rows,
        "info": info,
        "elapsed_sec": time.time() - t0,
    }
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"\nwrote {out_path}", flush=True)
    print(f"verdict={verdict} worst_timed={v['worst_timed_sec']} mean_timed={v['mean_timed_sec']} "
          f"margin_frac={v['margin_frac']} invariant_empty={sif_invariant_diff_empty}", flush=True)
    for reason in fail_reasons:
        print(f"  FAIL_REASON: {reason}", flush=True)
    return 0 if verdict == VERDICT_PASS else 1


# =============================================================================================
# CLI
# =============================================================================================

def build_argparser():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--selftest", action="store_true", help="pure local checks; no cluster")
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("derive")
    d.add_argument("--baked-text", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--m1-json", required=True)
    g = sub.add_parser("gates")
    g.add_argument("--sif", required=True)
    g.add_argument("--geo-sif", required=True)
    g.add_argument("--m1-json", required=True)
    g.add_argument("--precedent", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--tag", default=os.environ.get("SLURM_JOB_ID", "local"))
    g.add_argument("--budget-sec", type=float, default=DEFAULT_BUDGET_SEC)
    g.add_argument("--stop-sec", type=float, default=DEFAULT_STOP_SEC)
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
