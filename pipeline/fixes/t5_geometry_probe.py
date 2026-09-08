#!/usr/bin/env python3
"""
T5 GEOMETRY PROBE — the T5 analogue of cluster/t3_geometry_probe.py + t3_probe_score_geofix.py.

Runs INSIDE the SHIPPED `task5.sif`. Nothing is rebuilt, nothing is submitted.

WHY. T5 scored AUROC 0.4796 on the hidden validation set while the shipped head scores 1.0000
on all 48 released CLS003 subjects (job 1988089). That is the same qualitative shape as the T3
collapse, which was root-caused to inference geometry (fixed 128-VOXEL CenterCrop, no resample →
the anatomical field of view in mm scales with input spacing) and fixed by an opt-in spacing
conform, taking the hidden score from MAE 14.48/CORR 0.239 to 9.676/0.666. T5 was deliberately
NOT conformed on the argument "its finetune set spans 6 native spacings, so there is no single
trained spacing to conform to." This probe re-decides that from measurement.

TWO ARMS, ONE CONTAINER. The shipped `task5.sif` carries predict_base **v2**, which has no
conform at all — `clsreg_logits` does not even accept `target_spacing`. So:
  OFF  = feed the volume straight to the shipped `clsreg_logits`  → the shipped behaviour, exactly.
  ON_T = resample the volume to T mm isotropic with the *v3* `_resample_to_spacing` operator
         (imported from the repo file, mounted read-only), write it to a temp NIfTI, and feed
         THAT to the same shipped `clsreg_logits`.
Because the v3 in-container conform happens BEFORE the transform and is a pure resample of the
RAS array, ON_T is behaviourally equivalent to the in-container conform for the cls path. That
equivalence is not assumed — it is measured separately by
`cluster/t5_conform_equiv_check.py`, which reproduces the published in-container T3 numbers
through this exact offline route (GATE-4).

WHAT VARIES. Only geometry. Labels are read once and held fixed. Every simulated test geometry
is produced by resampling the subject's own volume, so the anatomy and the millimetre extent are
preserved and only the voxel grid changes — i.e. "the same head on a different scanner protocol".

GEOMETRIES (RAS axis order; the released set is 48/48 already RAS, so no axis permutation):
  G0_native      the untouched original file. OFF must reproduce job 1988089 exactly (GATE-1).
  G0r_rewrite    re-saved at its OWN spacing through this script's writer. `_resample_to_spacing`
                 returns the identical object when the computed shape equals the input shape, so
                 this isolates the writer/disk round-trip (GATE-2). OFF arm only.
  G1_iso1.0      1.0 mm isotropic — the single most likely hidden-test geometry (3D T1 MPRAGE,
                 the standard epilepsy-protocol prescription).
  G2_modal       (0.7692, 1.2, 0.7188) — the MODAL released finetune geometry, 21/48 subjects.
                 The "matched" reference: if the head is scale-sensitive this is its best case.
  G3_ax_thick    (0.45, 0.45, 5.0) — 2D axial clinical T1, thick slices.
  G4_ax_mod      (1.0, 1.0, 3.0)  — 2D axial clinical T1, moderate slices.
  G5_cor_thick   (0.45, 5.0, 0.45) — 2D coronal clinical T1: thick on RAS axis 1, which is the
                 axis carrying the coverage confound in the released set.

CONFORM TARGETS. Isotropic, as in the shipped v3 fix (an anisotropic target is unsafe because
`as_closest_canonical` may permute axes). The released set's per-subject geometric-mean spacing
is min 0.541 / median 0.648 / max 0.872 mm, and a 128-voxel crop spans 128*T mm, so:
  ON_0.65  → 83.2 mm box, the median trained scale.
  ON_1.00  → 128.0 mm box, the whole brain width; also the target that guarantees NO subject
             needs padding (minimum RAS extent in the released set is 133.2 mm), which matters
             for the shortcut question below.

THE T5-SPECIFIC TWIST (this is why T5 is not simply T3). Gate G3
(docs/gates_g1_g3_readout_20260803.md) found the released T5 labels are readable from the NIfTI
header alone: anatomical coverage along RAS axis 1 gives AUROC 0.9253 as a standalone classifier.
The mechanism that leaks it into the network is the same fixed-voxel crop — subjects with fewer
than 128 slices get zero-padded by the transform's min-pad-up, and low coverage is the control
signature. Conforming to T ≤ 1.04 mm makes every crop a fully-filled fixed-millimetre box and
therefore DESTROYS that cue. So on the released (confounded) set a conform is expected to LOWER
AUROC even if it is the right thing to do on the hidden set. The probe measures both effects
separately and records, per cell, whether the padding cue was still available.
"""
import inspect
import json
import math
import os
import shutil
import sys
import time

sys.path.insert(0, "/app")                      # SHIPPED predict_base (v2) — wins the import
import numpy as np
import nibabel as nib
import torch

import predict_base as PB                        # /app/predict_base.py  (v2, shipped)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import predict_base_v3 as PB3                    # repo containers/predict_base.py (v3 operator)

R = "/scratch/<cluster-user>/cliu238/fomo26"
RAW = R + "/task_raw/Task_5/preprocessed"
LABELS = R + "/raw_labels/CLS003_FOMO26_Polymicrogyria/labels.csv"
SPLIT = R + "/processed_data/CLS003_FOMO26_Polymicrogyria"
WORK = R + "/t5geo"
TMP = WORK + "/tmp"
OUT_ROWS = WORK + "/t5_geo_probe_rows.json"
OUT_SUM = WORK + "/t5_geo_probe_summary.json"
G3_REF = R + "/g3_t5/g3_t5_sanity.json"          # job 1988089, produced through /app/predict.py

CROP = 128                                        # CLSREG_TARGET is (128,128,128)

GEOMS = [
    ("G0_native",    None,                     "untouched original file (GATE-1 identity control)"),
    ("G0r_rewrite",  "own",                    "re-saved at its OWN spacing (GATE-2 writer no-op)"),
    ("G1_iso1.0",    (1.0, 1.0, 1.0),          "1.0 mm iso — most likely hidden clinical 3D T1"),
    ("G2_modal",     (0.7692, 1.2, 0.7188),    "MODAL released finetune geometry (21/48)"),
    ("G3_ax_thick",  (0.45, 0.45, 5.0),        "2D axial clinical T1, 5 mm slices"),
    ("G4_ax_mod",    (1.0, 1.0, 3.0),          "2D axial clinical T1, 3 mm slices"),
    ("G5_cor_thick", (0.45, 5.0, 0.45),        "2D coronal, thick on the CONFOUNDED RAS axis 1"),
    ("G6_ax1crop111", "crop_ax1_111",          "CUE ABLATION, NO RESAMPLE: axis1 cropped to 111"),
]
ARMS = [("OFF", None), ("ON_0.65", 0.65), ("ON_1.00", 1.00)]
ARMS_G0R = [("OFF", None)]                        # writer gate only
ARMS_G6 = [("OFF", None)]                         # cue-ablation control, no conform needed

# SMOKE knobs — used only by the pre-flight smoke job to shake out the config on 2 subjects
# before the long run (CONVENTIONS.md: verify cheaply first). Unset in the real run.
_NS = int(os.environ.get("T5GEO_NSUBJ", "0"))
_ONLY = [g for g in os.environ.get("T5GEO_GEOMS", "").split(",") if g]
if _ONLY:
    GEOMS = [g for g in GEOMS if g[0] in _ONLY]
if os.environ.get("T5GEO_SMOKE"):
    OUT_ROWS = WORK + "/smoke_rows.json"
    OUT_SUM = WORK + "/smoke_summary.json"


# ─── labels / membership (same parsing as cluster/g3_t5_sanity.py) ──────────────────────

def load_labels():
    import csv
    lab = {}
    with open(LABELS) as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            if "/preprocessed/" in row[0]:
                sid = row[0].split("/preprocessed/")[-1].split("/")[0]
                try:
                    lab[sid] = int(float(row[1].strip()))
                except ValueError:
                    pass
    return lab


def membership():
    def sids(paths):
        out = set()
        for p in paths:
            if "/preprocessed/" in str(p):
                out.add(str(p).split("/preprocessed/")[-1].split("/")[0])
        return out
    tr, va, te = set(), set(), set()
    f = SPLIT + "/split_80_10_10.json"
    if os.path.isfile(f):
        d = json.load(open(f))
        tr, va = sids(d[0].get("train", [])), sids(d[0].get("val", []))
    f2 = SPLIT + "/TEST_80_10_10.json"
    if os.path.isfile(f2):
        te = sids(json.load(open(f2)))
    return tr, va, te


# ─── metrics ────────────────────────────────────────────────────────────────────────────

def auroc(pairs):
    """Mann-Whitney AUROC with midrank tie handling."""
    pos = [p for y, p in pairs if y == 1]
    neg = [p for y, p in pairs if y == 0]
    if not pos or not neg:
        return float("nan"), len(pos), len(neg)
    ordered = sorted(pos + neg)
    rank = {}
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1] == ordered[i]:
            j += 1
        rank[ordered[i]] = (i + j) / 2.0 + 1.0
        i = j + 1
    rsum = sum(rank[p] for p in pos)
    n1, n0 = len(pos), len(neg)
    return (rsum - n1 * (n1 + 1) / 2.0) / (n1 * n0), n1, n0


def sd(v):
    if len(v) < 2:
        return float("nan")
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


# ─── geometry manipulation ──────────────────────────────────────────────────────────────

def save_vol(arr, zooms, path):
    """Write a float32 NIfTI on a diagonal RAS affine with the brain kept centred.
    Byte-for-byte the same writer as cluster/t3_geometry_probe.py:save()."""
    arr = np.asarray(arr, dtype=np.float32)
    aff = np.diag(list(zooms) + [1.0])
    aff[:3, 3] = -np.array(arr.shape[:3]) * np.array(zooms) / 2.0
    nib.save(nib.Nifti1Image(arr, aff), path)


def resample_file(src_path, target, out_path):
    """Load src through the SHIPPED loader (RAS), resample to `target` with the v3 operator,
    write to out_path. `target='own'` → the source spacing, i.e. an exact identity resample
    (new_shape == src_shape → `_resample_to_spacing` returns the same object) followed by a
    disk round-trip. Returns (out_shape, out_spacing)."""
    d, ras, _ = PB._load_ras(src_path)
    src = PB3._spacing_of(ras)
    if isinstance(target, str) and target.startswith("crop_ax1_"):
        # CUE ABLATION — no interpolation at all. Crop RAS axis 1 to a fixed VOXEL count for
        # every subject, so the transform's min-pad-up pads all 48 by the identical amount and
        # the coverage/padding cue is removed while spacing and in-plane scale are untouched.
        n = int(target.rsplit("_", 1)[1])
        lo = max(0, (d.shape[1] - n) // 2)
        out = np.ascontiguousarray(d[:, lo:lo + n, :])
        save_vol(out, src, out_path)
        return tuple(int(s) for s in out.shape), src
    tgt = tuple(float(x) for x in (src if target == "own" else target))
    t = torch.from_numpy(np.ascontiguousarray(d)).float()
    out = PB3._resample_to_spacing(t, src, tgt, mode="trilinear")
    save_vol(out.numpy(), tgt, out_path)
    return tuple(int(s) for s in out.shape), tgt


def forward_shipped(model, path):
    """The SHIPPED task5 predict path: clsreg_logits(128^3) → softmax → P(class 1)."""
    logits = PB.clsreg_logits(model, [path], target_size=PB.CLSREG_TARGET)   # (1, 2)
    return float(torch.softmax(logits, dim=-1)[0, 1].item())


# ─── main ───────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(TMP, exist_ok=True)

    # ---- provenance guards -------------------------------------------------------------
    sig_shipped = inspect.signature(PB.clsreg_logits).parameters
    sig_v3 = inspect.signature(PB3.clsreg_logits).parameters
    print("GUARD shipped /app/predict_base.clsreg_logits params : %s" % list(sig_shipped))
    print("GUARD repo v3  predict_base_v3.clsreg_logits params  : %s" % list(sig_v3))
    assert "target_spacing" not in sig_shipped, \
        "FATAL: /app/predict_base is NOT the shipped v2 — it already accepts target_spacing"
    assert "target_spacing" in sig_v3, "FATAL: mounted predict_base_v3 is not the v3 file"
    assert not hasattr(PB, "_resample_to_spacing"), \
        "FATAL: the shipped container can conform; the OFF arm would not be the shipped behaviour"
    print("GUARD OK: the OFF arm cannot conform; every conform is done offline by the v3 operator.")
    print("v3 conform operator source hash: %s"
          % __import__("hashlib").sha256(
              inspect.getsource(PB3._resample_to_spacing).encode()).hexdigest()[:16])

    lab = load_labels()
    train, val, test = membership()
    heldout = val | test
    subs = []
    for sid in sorted(os.listdir(RAW)):
        import glob as _g
        f = _g.glob(RAW + "/" + sid + "/*/t1.nii.gz")
        if f and sid in lab:
            subs.append((sid, f[0]))
    if _NS:
        subs = subs[:_NS // 2] + subs[-(_NS - _NS // 2):]     # keep both classes in a smoke run
    print("\nsubjects=%d  pos=%d neg=%d | fold0 train=%d val=%d TEST=%d"
          % (len(subs), sum(lab[s] for s, _ in subs), len(subs) - sum(lab[s] for s, _ in subs),
             len(train), len(val), len(test)))
    print("held-out (val|TEST) = %s" % sorted(heldout))
    print("TEST-only (never seen, not even for ckpt selection) = %s" % sorted(test))

    # obliquity check — the writer emits a diagonal affine, so an oblique input would be
    # silently de-obliqued and every simulated geometry would carry that extra change.
    worst = 0.0
    for sid, p in subs:
        a = nib.as_closest_canonical(nib.load(p)).affine[:3, :3]
        off = np.abs(a - np.diag(np.diag(a))).max()
        worst = max(worst, float(off))
    print("max |off-diagonal| of any RAS affine = %.6g  (0 → the diagonal writer is faithful)" % worst)

    model = PB.load_model(PB.DEFAULT_CKPT, model_type="cls_reg", input_channels=1, output_channels=2)
    print("model loaded from %s\n" % PB.DEFAULT_CKPT, flush=True)

    rows = []
    t_start = time.time()
    for gname, gtarget, gdesc in GEOMS:
        arms = (ARMS_G0R if gname == "G0r_rewrite"
                else ARMS_G6 if gname == "G6_ax1crop111" else ARMS)
        print("=" * 100)
        print("GEOMETRY %-14s %s   | arms: %s" % (gname, gdesc, [a for a, _ in arms]))
        print("=" * 100, flush=True)
        for k, (sid, native) in enumerate(subs, 1):
            # build the simulated test volume once, reuse across arms
            if gtarget is None:
                gpath, gshape, gspace = native, None, None
                d, ras, _ = PB._load_ras(native)
                gshape = tuple(int(s) for s in d.shape)
                gspace = PB3._spacing_of(ras)
                del d
            else:
                gpath = "%s/%s__%s.nii.gz" % (TMP, sid, gname)
                gshape, gspace = resample_file(native, gtarget, gpath)

            for aname, T in arms:
                if T is None:
                    fpath, fshape, fspace = gpath, gshape, gspace
                    tmp2 = None
                else:
                    tmp2 = "%s/%s__%s__%s.nii.gz" % (TMP, sid, gname, aname)
                    fshape, fspace = resample_file(gpath, (T, T, T), tmp2)
                    fpath = tmp2
                t0 = time.time()
                try:
                    p = forward_shipped(model, fpath)
                    err = None
                except Exception as exc:                                  # noqa: BLE001
                    p, err = float("nan"), str(exc)[:150]
                    print("   ERR %s %s %s: %s" % (sid, gname, aname, err), flush=True)
                dt = time.time() - t0
                rows.append(dict(
                    sid=sid, y=lab[sid], geom=gname, arm=aname, p=p,
                    membership=("train" if sid in train else ("val" if sid in val else "TEST")),
                    fed_shape=list(fshape), fed_spacing=[round(x, 4) for x in fspace],
                    pad_axes=[int(s < CROP) for s in fshape],
                    crop_fov_mm=[round(CROP * s, 1) for s in fspace],
                    sec=round(dt, 2), err=err))
                if tmp2 and os.path.isfile(tmp2):
                    os.remove(tmp2)
            if gtarget is not None and os.path.isfile(gpath):
                os.remove(gpath)
            if k % 8 == 0 or k == len(subs):
                el = time.time() - t_start
                print("   [%2d/%d] %s  fed_shape=%s pad=%s  (%.0f s elapsed)"
                      % (k, len(subs), sid, list(fshape), [int(s < CROP) for s in fshape], el),
                      flush=True)
        json.dump(rows, open(OUT_ROWS, "w"), indent=1)   # incremental: partial runs stay usable
        print("   ...wrote %d rows to %s" % (len(rows), OUT_ROWS), flush=True)

    shutil.rmtree(TMP, ignore_errors=True)
    report(rows, lab, train, val, test)
    return 0


# ─── read-out ───────────────────────────────────────────────────────────────────────────

def cell_stats(rs):
    rs = [r for r in rs if r["p"] == r["p"]]
    if not rs:
        return None
    ps = [r["p"] for r in rs]
    pairs = [(r["y"], r["p"]) for r in rs]
    a_all, n1, n0 = auroc(pairs)
    ho = [r for r in rs if r["membership"] in ("val", "TEST")]
    te = [r for r in rs if r["membership"] == "TEST"]
    a_ho = auroc([(r["y"], r["p"]) for r in ho])[0] if ho else float("nan")
    a_te = auroc([(r["y"], r["p"]) for r in te])[0] if te else float("nan")
    pos = [r["p"] for r in rs if r["y"] == 1]
    neg = [r["p"] for r in rs if r["y"] == 0]
    # header-cue availability: AUROC of the fed voxel count along RAS axis 1
    cue = auroc([(r["y"], float(r["fed_shape"][1])) for r in rs])[0]
    npad = sum(1 for r in rs if any(r["pad_axes"]))
    return dict(
        n=len(rs), n_pos=n1, n_neg=n0,
        auroc_all=a_all, auroc_heldout=a_ho, auroc_TEST=a_te,
        pred_mean=sum(ps) / len(ps), pred_sd=sd(ps), pred_min=min(ps), pred_max=max(ps),
        mean_p_pos=(sum(pos) / len(pos) if pos else float("nan")),
        mean_p_neg=(sum(neg) / len(neg) if neg else float("nan")),
        separation=((sum(pos) / len(pos)) - (sum(neg) / len(neg))) if pos and neg else float("nan"),
        frac_mid=sum(1 for p in ps if 0.4 <= p <= 0.6) / len(ps),
        n_subjects_padded=npad,
        header_cue_auroc=cue,
        fed_spacing=rs[0]["fed_spacing"], crop_fov_mm=rs[0]["crop_fov_mm"],
        sec_per_case=sum(r["sec"] for r in rs) / len(rs))


def report(rows, lab, train, val, test):
    summary = {}
    print("\n\n" + "#" * 118)
    print("# T5 GEOMETRY PROBE — READ-OUT   (shipped task5.sif, one model load, CPU/float32)")
    print("#" * 118)

    # ---------- GATES -------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("GATES (any FAIL voids the read-out)")
    print("=" * 118)
    g0 = {r["sid"]: r["p"] for r in rows if r["geom"] == "G0_native" and r["arm"] == "OFF"}
    ok1 = "SKIP"
    if os.path.isfile(G3_REF):
        ref = {r["sid"]: r["p"] for r in json.load(open(G3_REF))}
        common = sorted(set(ref) & set(g0))
        dmax = max(abs(ref[s] - g0[s]) for s in common) if common else float("nan")
        ok1 = "PASS" if dmax < 1e-6 else "FAIL"
        print("  [%s] GATE-1 IDENTITY / harness fidelity: G0_native OFF vs job 1988089"
              " (which went through /app/predict.py): n=%d  max|dp| = %.3g" % (ok1, len(common), dmax))
    else:
        print("  [SKIP] GATE-1: %s not found" % G3_REF)
    g0r = {r["sid"]: r["p"] for r in rows if r["geom"] == "G0r_rewrite" and r["arm"] == "OFF"}
    ok2 = "SKIP"
    if g0r and g0:
        common = sorted(set(g0r) & set(g0))
        dmax = max(abs(g0r[s] - g0[s]) for s in common)
        ok2 = "PASS" if dmax < 1e-3 else "FAIL"
        print("  [%s] GATE-2 WRITER NEUTRALITY: identity-resample + disk round-trip"
              "  n=%d  max|dp| = %.3g" % (ok2, len(common), dmax))
    print("  [see t5_conform_equiv_check] GATE-4 CONFORM EQUIVALENCE — offline conform vs the"
          " in-container v3 conform, measured on T3 in task3_geo.sif")

    def cells(g, a):
        return {r["sid"]: r["p"] for r in rows if r["geom"] == g and r["arm"] == a}

    # GATE-5 IDEMPOTENCE: conforming an already-1.0 mm volume to 1.0 mm computes the identical
    # output shape, so `_resample_to_spacing` returns the same object and NO interpolation runs.
    # The two cells must therefore be bit-identical. This is the as-is no-op control.
    x, y = cells("G1_iso1.0", "OFF"), cells("G1_iso1.0", "ON_1.00")
    if x and y:
        common = sorted(set(x) & set(y))
        dmax = max(abs(x[s] - y[s]) for s in common)
        print("  [%s] GATE-5 IDEMPOTENCE: conform of already-1.0mm input is an EXACT no-op"
              "  n=%d  max|dp| = %.3g" % ("PASS" if dmax == 0.0 else "FAIL", len(common), dmax))
    # GATE-6 ROUTE CONSISTENCY: "generate at 1.0 mm, conform off" and "generate native, conform
    # to 1.0 mm" are the same single resample from the same source, so they must agree exactly.
    x, y = cells("G1_iso1.0", "OFF"), cells("G0_native", "ON_1.00")
    if x and y:
        common = sorted(set(x) & set(y))
        dmax = max(abs(x[s] - y[s]) for s in common)
        print("  [%s] GATE-6 ROUTE CONSISTENCY: G1_iso1.0/OFF == G0_native/ON_1.00"
              "  n=%d  max|dp| = %.3g" % ("PASS" if dmax < 1e-9 else "FAIL", len(common), dmax))

    # ---------- the table ---------------------------------------------------------------
    hdr = ("%-14s %-8s %-22s %-20s %6s %7s %7s %7s %8s %7s %6s %6s"
           % ("geometry", "arm", "fed spacing (mm)", "128-vox FOV (mm)", "AUROC", "AU-ho",
              "AU-TST", "pred_sd", "sep", "cue", "npad", "s/case"))
    print("\n" + "=" * len(hdr))
    print("PER-CELL RESULTS   (AUROC on all 48; AU-ho = the 10 fold-0 val|TEST; AU-TST = the 5 TEST)")
    print("  sep  = mean P(y=1) - mean P(y=0)      pred_sd near 0 = the T3 degeneracy signature")
    print("  cue  = AUROC of the FED voxel count along RAS axis 1 alone (the G3 coverage shortcut)")
    print("  npad = subjects whose fed volume needed zero-padding on >=1 axis (cue carrier)")
    print("=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for gname, _, _ in GEOMS:
        arms = (ARMS_G0R if gname == "G0r_rewrite"
                else ARMS_G6 if gname == "G6_ax1crop111" else ARMS)
        for aname, _ in arms:
            rs = [r for r in rows if r["geom"] == gname and r["arm"] == aname]
            st = cell_stats(rs)
            if not st:
                continue
            summary["%s|%s" % (gname, aname)] = st
            print("%-14s %-8s %-22s %-20s %6.4f %7.4f %7.4f %7.4f %8.4f %7.4f %6d %6.1f"
                  % (gname, aname, str(st["fed_spacing"]), str(st["crop_fov_mm"]),
                     st["auroc_all"], st["auroc_heldout"], st["auroc_TEST"], st["pred_sd"],
                     st["separation"], st["header_cue_auroc"], st["n_subjects_padded"],
                     st["sec_per_case"]))
        print("-" * len(hdr))

    print("\nprobability spread per cell (min .. max | mean p|y=1 vs p|y=0 | frac in [0.4,0.6]):")
    for k, st in summary.items():
        print("  %-24s %.6f .. %.6f | %.4f vs %.4f | %.2f"
              % (k, st["pred_min"], st["pred_max"], st["mean_p_pos"], st["mean_p_neg"],
                 st["frac_mid"]))

    # ---------- pre-registered endpoints ------------------------------------------------
    def S(g, a):
        return summary.get("%s|%s" % (g, a))

    print("\n" + "=" * 118)
    print("PRE-REGISTERED ENDPOINTS (thresholds fixed in the SLURM log before any number existed)")
    print("=" * 118)
    base = S("G0_native", "OFF")
    ceil_ = base["auroc_all"] if base else float("nan")
    print("  reference ceiling: G0_native OFF AUROC = %.4f   (hidden validation read: 0.4796)" % ceil_)

    p1 = S("G1_iso1.0", "OFF")
    if p1:
        v = p1["auroc_all"]
        verdict = "FRAGILE" if v < 0.80 else ("ROBUST" if v >= 0.95 else "INTERMEDIATE")
        print("\n  P1 geometry fragility @1.0mm iso, conform OFF: AUROC %.4f  → %s" % (v, verdict))
        print("      <0.80 = 1.0mm input alone breaks the shipped head (conform is a candidate remedy)")
        print("      >=0.95 = geometry alone does NOT explain the hidden collapse")

    print("\n  P2 recovery — best ON arm vs OFF, on every non-native geometry:")
    print("      HELP if the best ON recovers >=50%% of the OFF→ceiling gap on >=2 coarse geometries")
    for g in ("G1_iso1.0", "G2_modal", "G3_ax_thick", "G4_ax_mod", "G5_cor_thick"):
        off = S(g, "OFF")
        if not off:
            continue
        best_a, best_v = None, -1.0
        for aname, _ in ARMS[1:]:
            st = S(g, aname)
            if st and st["auroc_all"] > best_v:
                best_a, best_v = aname, st["auroc_all"]
        gap = ceil_ - off["auroc_all"]
        need = off["auroc_all"] + 0.5 * gap
        tag = "HELP" if (gap > 0.05 and best_v >= need) else (
              "HURT" if best_v < off["auroc_all"] - 0.05 else "NOTHING")
        print("      %-14s OFF %.4f → best %s %.4f   (gap %.4f, 50%%-recovery needs %.4f)  → %s"
              % (g, off["auroc_all"], best_a, best_v, gap, need, tag))

    print("\n  P3 shortcut dependence — conform applied to the NATIVE geometry:")
    print("      a conform to T<=1.04mm removes the coverage/padding cue entirely")
    print("      >=0.85 → real FOV-independent signal survives; conform is safe")
    print("      <=0.65 → the head's power IS the coverage shortcut; a conform removes its only feature")
    for aname, T in ARMS[1:]:
        st = S("G0_native", aname)
        if st:
            tag = ("SIGNAL SURVIVES" if st["auroc_all"] >= 0.85
                   else "SHORTCUT-DEPENDENT" if st["auroc_all"] <= 0.65 else "PARTIAL")
            print("      G0_native %-8s AUROC %.4f (held-out %.4f, TEST %.4f) cue %.4f npad %d → %s"
                  % (aname, st["auroc_all"], st["auroc_heldout"], st["auroc_TEST"],
                     st["header_cue_auroc"], st["n_subjects_padded"], tag))

    print("\n  P5 cue-free residual (the CLEAN shortcut test — no interpolation anywhere):")
    print("      G6_ax1crop111 crops RAS axis 1 to 111 voxels for every subject, so the transform")
    print("      pads all 48 identically and the coverage cue is gone, while spacing and in-plane")
    print("      scale are exactly as trained. >=0.85 = real signal survives; <=0.65 = the head's")
    print("      power IS the coverage cue.")
    st = S("G6_ax1crop111", "OFF")
    if st:
        tag = ("SIGNAL SURVIVES" if st["auroc_all"] >= 0.85
               else "SHORTCUT-DEPENDENT" if st["auroc_all"] <= 0.65 else "PARTIAL")
        print("      G6_ax1crop111 OFF  AUROC %.4f (held-out %.4f, TEST %.4f)  cue %.4f  sep %.4f → %s"
              % (st["auroc_all"], st["auroc_heldout"], st["auroc_TEST"],
                 st["header_cue_auroc"], st["separation"], tag))

    print("\n  P4 degeneracy watch (pred_sd < 0.02 or separation < 0.05 = T3 collapse signature):")
    for k, st in summary.items():
        if st["pred_sd"] < 0.02 or abs(st["separation"]) < 0.05:
            print("      *** %s: pred_sd %.4f separation %.4f" % (k, st["pred_sd"], st["separation"]))
    print("      (nothing listed above = no cell is degenerate)")

    json.dump({"summary": summary, "gate1": ok1, "gate2": ok2}, open(OUT_SUM, "w"), indent=2)
    print("\nwrote %s" % OUT_SUM)
    print("wrote %s" % OUT_ROWS)
    print("\n⚠️ SCOPE: every AUROC here is on the RELEASED 48, whose labels are 92%% readable from")
    print("   the header alone (G3). This probe measures GEOMETRY SENSITIVITY and SHORTCUT")
    print("   DEPENDENCE. It cannot measure hidden-set performance, and n=48 (24/24) gives an")
    print("   AUROC SE of roughly 0.05, so only differences >~0.10 are interpretable.")


if __name__ == "__main__":
    sys.exit(main())
