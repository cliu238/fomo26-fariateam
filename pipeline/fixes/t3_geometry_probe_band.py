"""PROBE 2 of 3 — the NEAR-1 mm BAND. Generates the new perturbed volumes only.

WHY THIS BAND. containers/predict_base.py:_resample_to_spacing returns the SAME tensor
object (no interpolation call at all) when the computed output shape equals the input
shape. That makes the conform an exact identity at EXACTLY 1.000 mm — which is the only
point condition A ever tested. Just off 1.000 mm the conform ACTS: on a 256-voxel axis
0.94 mm -> 241 vox, 0.98 -> 251, 1.02 -> 261. In that band the shipped container was
ALREADY nearly right (the field-of-view error is a few percent), so the conform buys
almost no FOV correction while paying the full interpolation cost. It is the one regime
where the fix could be net-NEGATIVE, it is completely unprobed (nearest measured points
are 0.7 mm and 1.5 mm), and 0.9375 mm (= a 240 mm FOV on a 256 matrix) is one of the
commonest MPRAGE prescriptions, i.e. the MOST LIKELY spacing for a brain-age cohort.

CONDITIONS ADDED (30 subjects each, the SAME 30 subjects, ages held fixed):
  G_iso0.9375mm  H_iso0.94mm  I_iso0.98mm  J_iso1.02mm  K_iso1.06mm
  L_interp_ctrl_1mm  -- 1.0 -> 0.9375 -> 1.0 offline round trip, header stays 1.0 mm.
                        Both arms are an exact no-op on it, so it isolates the PURE
                        INTERPOLATION BLUR of a band-sized resample with ZERO FOV
                        change and ZERO in-container conform. It is to the band what
                        F_D_then_conform1mm is to the thick-slice condition: the offline
                        positive control that says how much of any ON-arm loss is
                        interpolation rather than the fix being wrong.

The existing A/B/C/D/E/F volumes are NOT regenerated (every write is guarded by
os.path.isfile), so the old numbers stay directly comparable and the re-scored A-F rows
double as a regression check on the whole harness.

===========================================================================
AFFINE AUDIT — asked for explicitly, answered from the REAL released data
===========================================================================
The audit flagged that save() below hardcodes `aff[:3,3] = -shape*zooms/2` with a
"keep brain centred" comment and writes `np.diag(zooms)`, i.e. every synthetic condition
is perfectly centred and perfectly axis-aligned -- properties no real hidden case has.
KEPT AS-IS, deliberately, and here is the measured justification (all 30 probe subjects,
read on the cluster 2026-08-02):

  raw t1w zooms    : (1.0, 1.0, 1.0) for 30/30
  raw t1w shape    : (176, 256, 256) for 30/30
  raw t1w axcodes  : RAS for 30/30
  raw t1w affine   : diag(1,1,1) + translation (-86.83, -120.93, -135.77)
  synthetic affine : diag(1,1,1) + translation (-88, -128, -128)
  A_asis_1mm voxel data vs raw voxel data: BIT-IDENTICAL (np.allclose + same shape)

So for T3 specifically:
 1. "zero obliquity" is NOT an artifact this script introduces -- the released T3 data is
    itself exactly diagonal RAS. The synthetic affine differs from the real one ONLY in
    the translation column, by < 8 mm.
 2. The translation is NEVER READ on the path under test. predict_base's cls/reg path
    touches the affine exactly twice: nib.as_closest_canonical (orientation only -- a
    positive diagonal affine is already RAS, so it is a no-op) and header.get_zooms()
    (spacing only). The origin term reaches no computation. (The seg path does use the
    original affine to restore the mask grid -- irrelevant here, T3 is regression.)
 3. "perfectly centred brain" is a misreading of the comment: save() moves the WORLD
    ORIGIN to the array centre, it does not move voxels. Where the brain sits inside the
    array is inherited unchanged from the released data -- proven by A being bit-identical
    to raw.
 4. Even if any of the above were false, this probe is a WITHIN-condition OFF-vs-ON
    contrast: both arms read the identical file, so any affine artifact cancels exactly.

WHAT THIS DOES NOT COVER (the honest standing limitation): off-centre framing and real
obliquity in hidden cases. E_shift40vox is the framing condition and the conform does NOT
fix it (7.263 -> 7.263, unchanged) -- that failure mode is real, measured, and out of
scope for a spacing conform.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

R = "/scratch/<cluster-user>/cliu238/fomo26"
OUT = f"{R}/t3probe"
RAW_TMPL = R + "/task_raw/Task_3/Task_3/Task_3/preprocessed/{sid}/ses-01/t1w.nii.gz"
NPROC = int(os.environ.get("NPROC", "8"))

# spacing (mm, isotropic) for each new band condition
BAND = {
    "G_iso0.9375mm": 0.9375,   # 240 mm FOV on a 256 matrix -- the commonest MPRAGE
    "H_iso0.94mm": 0.94,
    "I_iso0.98mm": 0.98,
    "J_iso1.02mm": 1.02,
    "K_iso1.06mm": 1.06,
}
CTRL = "L_interp_ctrl_1mm"     # 1.0 -> 0.9375 -> 1.0 round trip, header stays 1.0 mm
CTRL_VIA = 0.9375


def save(arr, zooms, path):
    """IDENTICAL to cluster/t3_geometry_probe.py:save -- kept byte-for-byte so the new
    conditions are constructed exactly like A-F and are directly comparable. See the
    AFFINE AUDIT block in this module's docstring for why that is correct here."""
    aff = np.diag(list(zooms) + [1.0])
    aff[:3, 3] = -np.array(arr.shape[:3]) * np.array(zooms) / 2.0   # keep brain centred
    nib.save(nib.Nifti1Image(arr.astype(np.float32), aff), path)


# NIfTI pixdim is stored as float32, so a "1.0 mm" released volume reads back as e.g.
# 0.999994 or 1.000007. An exact-equality guard on that is a false alarm (it fired on
# 18/30 subjects in job 1987154). Two changes: (a) the resample factor is derived from the
# MEASURED spacing rather than assuming exactly 1.0, so the output is at `t` by
# construction regardless of the header noise; (b) the guard becomes a tolerance whose job
# is only to catch a genuinely non-1mm source, which would make every band label a lie.
SRC_SPACING_TOL = 0.01   # 1% -- six orders of magnitude above float32 noise, and far below
                         # the smallest band step under test (1.0 -> 0.98 is 2%)


def _reusable(path, want_shape):
    """True if `path` already holds a complete volume of the expected shape. A bare
    os.path.isfile() would happily reuse a file truncated by an earlier killed job."""
    if not os.path.isfile(path):
        return False
    try:
        im = nib.load(path)
        if tuple(int(s) for s in im.shape[:3]) != tuple(want_shape):
            return False
        np.asarray(im.dataobj, dtype=np.float32)   # forces a full read; truncation raises
        return True
    except Exception:
        return False


def gen_one(sid):
    """Generate every new condition for one subject. Returns (sid, note, shapes)."""
    raw = RAW_TMPL.format(sid=sid)
    if not os.path.isfile(raw):
        return sid, f"FATAL missing raw {raw}", {}
    im = nib.load(raw)
    z = tuple(float(x) for x in im.header.get_zooms()[:3])
    ax = "".join(nib.aff2axcodes(im.affine))
    if any(abs(zi - 1.0) > SRC_SPACING_TOL for zi in z):
        return sid, f"FATAL source spacing {z} is not ~1.0mm (tol {SRC_SPACING_TOL})", {}
    a = np.asarray(im.dataobj, dtype=np.float32)
    shapes = {"raw": tuple(int(s) for s in a.shape), "axcodes": ax,
              "src_zooms": tuple(round(zi, 6) for zi in z)}

    for cond, t in BAND.items():
        f = f"{OUT}/{sid}__{cond}.nii.gz"
        fac = [zi / t for zi in z]                      # measured -> target, per axis
        want = tuple(int(round(n * g)) for n, g in zip(a.shape, fac))
        if _reusable(f, want):
            shapes[cond] = want
            continue
        b = zoom(a, fac, order=1)
        save(b, [t] * 3, f)
        shapes[cond] = tuple(int(s) for s in b.shape)

    f = f"{OUT}/{sid}__{CTRL}.nii.gz"
    if _reusable(f, tuple(int(s) for s in a.shape)):
        shapes[CTRL] = tuple(int(s) for s in a.shape)
    else:
        up = zoom(a, [zi / CTRL_VIA for zi in z], order=1)
        # exact inverse factors so the round trip lands on the ORIGINAL shape
        back = [o / n for o, n in zip(a.shape, up.shape)]
        dn = zoom(up, back, order=1)
        if tuple(dn.shape) != tuple(a.shape):
            return sid, f"FATAL round-trip shape {dn.shape} != {a.shape}", {}
        save(dn, list(z), f)          # header keeps the source's own ~1.0mm spacing
        shapes[CTRL] = tuple(int(s) for s in dn.shape)

    return sid, f"ok axcodes={ax} src_zooms={tuple(round(zi, 6) for zi in z)}", shapes


def main():
    prev_manifest = f"{OUT}/manifest.json"
    if not os.path.isfile(prev_manifest):
        print(f"FATAL: {prev_manifest} missing -- the A-F probe must exist first", file=sys.stderr)
        return 2
    man_old = json.load(open(prev_manifest))

    # subject order + ages come from the EXISTING manifest, so the band uses exactly the
    # same 30 subjects with exactly the same held-fixed ages. No re-derivation, no drift.
    ages, order = {}, []
    for m in man_old:
        if m["sid"] not in ages:
            ages[m["sid"]] = m["age"]
            order.append(m["sid"])
    print(f"subjects carried over from the A-F probe: {len(order)}", flush=True)
    print(f"existing manifest entries: {len(man_old)} "
          f"({len(set(m['cond'] for m in man_old))} conditions)", flush=True)

    with ProcessPoolExecutor(max_workers=NPROC) as ex:
        results = list(ex.map(gen_one, order))

    bad = [(s, n) for s, n, _ in results if n.startswith("FATAL")]
    if bad:
        for s, n in bad:
            print(f"  {s}: {n}", file=sys.stderr)
        print(f"FATAL: {len(bad)} subject(s) failed generation", file=sys.stderr)
        return 3

    # --- prove the conform actually FIRES for every band condition -------------------
    # predict_base._resample_to_spacing returns the input UNCHANGED when
    #   round(n * src_spacing / 1.0) == n  for every axis.
    # If that held for a band condition, the ON arm would be a silent no-op and the
    # probe would be measuring nothing. Assert it does not.
    print("\nconform-fires check (src shape -> shape the ON arm will resample to):")
    s0 = dict(results[0][2])
    conds_all = list(BAND.items()) + [(CTRL, 1.0)]
    noop = []
    for cond, t in conds_all:
        src = s0[cond]
        tgt = tuple(max(1, int(round(n * t / 1.0))) for n in src)
        fires = tgt != src
        if not fires:
            noop.append(cond)
        print(f"  {cond:18s} spacing {t:<7} {str(src):18s} -> {str(tgt):18s}  "
              f"conform {'FIRES' if fires else 'NO-OP (exact identity)'}")
    if set(noop) != {CTRL}:
        print(f"FATAL: expected exactly [{CTRL}] to be a conform no-op, got {noop}", file=sys.stderr)
        return 4
    print(f"  -> all 5 band conditions exercise the resample; {CTRL} is the "
          f"interpolation-only control (both arms identical by construction).")

    # --- merged manifest: old conditions untouched, new appended --------------------
    man = list(man_old)
    new_conds = list(BAND.keys()) + [CTRL]
    for sid in order:
        for cond in new_conds:
            f = f"{OUT}/{sid}__{cond}.nii.gz"
            if not os.path.isfile(f):
                print(f"FATAL: {f} was not created", file=sys.stderr)
                return 5
            man.append({"sid": sid, "cond": cond, "age": ages[sid], "path": f})

    out_manifest = f"{OUT}/manifest_band.json"
    json.dump(man, open(out_manifest, "w"))
    n_conds = len(set(m["cond"] for m in man))
    print(f"\nwrote {out_manifest}: {len(man)} volumes across {n_conds} conditions "
          f"({len(man_old)} carried over + {len(man) - len(man_old)} new)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
