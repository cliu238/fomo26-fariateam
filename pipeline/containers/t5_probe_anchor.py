#!/usr/bin/env python3
"""
T5 crop RE-ANCHORING — the single-source axis-1 anchor `C_peakarea` and its degeneracy
diagnostics. An earlier task.

⚠️ THIS MODULE IS OPT-IN AND OFF BY DEFAULT. `anchor_centre(..., anchor="A_centroid")` returns
the input centroid ELEMENTWISE UNCHANGED, which is exactly today's shipped behaviour. Nothing in
`containers/task5_probe_predict.py`, in the shipped `task5_probe.sif`, or in
`containers/t5_probe_head.json` is affected unless a caller explicitly asks for `C_peakarea`.

PURE NUMPY. No torch, no scipy, no asparagus, nothing at import time beyond numpy — so this
module is importable BOTH on the Mac (for the unit test) AND inside the shipped task5.sif (whose
python has torch/scipy/nibabel/asparagus but is not otherwise guaranteed).

WHY IT EXISTS. T5's axis-1 leak is an ACQUISITION-COVERAGE leak: `mask_mm_ax1` (AUROC 0.9245) is
numerically identical to the axis-1 acquisition field of view, and the head mask spans the whole
axis-1 acquisition in 47 of 48 subjects, so it carries zero anatomical content. `A_centroid` puts
the crop centre at the FIRST MOMENT of that mask along axis 1, so every added or removed coronal
slice moves the box. The question under test — pre-registered in
`cluster/t5cuefree/reanchor/PREREG_20260817.json` BEFORE any number computed from this module
existed — is whether an anchor that does NOT depend on how much A-P coverage was acquired can
change what anatomy enters the fed tensor.

THE ANCHOR, `C_peakarea` (axes 0 and 2 keep `A_centroid` behaviour; only axis 1 changes):
  1. the head mask exactly as today (MASK_REL_THR = 0.15, binary_opening x2, largestCC) —
     computed by the CALLER and handed in; this module never re-thresholds anything;
  2. restrict to the cranial vault so an included neck/shoulder cannot dominate the profile:
     keep only voxels with axis-2 index >= vertex_idx - ANCHOR_SUP_MM / iso_mm;
  3. axis-1 area profile a[j] = count of restricted mask voxels in coronal slice j;
  4. smooth a with a CENTRED moving average of width ANCHOR_SMOOTH_VOX = 9 (~5.85 mm), edge
     values REPLICATED;
  5. j_star = the lower-median index of the smoothed argmax set (deterministic tie-break).

TRUNCATION-ROBUSTNESS IS A CLAIM, NOT AN ASSERTION. Truncating axis 1 removes slices at the ENDS
of the profile; j_star is an interior anatomical maximum and is unmoved by removing distal
slices, whereas the centroid is a first moment over the whole truncated profile. A width-9
replicate-padded moving average perturbs only values within 4 voxels of an edge, so in the regime
where j_star stays at least ANCHOR_SMOOTH_VOX//2 + 1 = 5 voxels from both edges and the smoothed
maximum is unique, the invariance is EXACT (0 voxels, not "within 1"). That regime is exactly what
`anchor_at_profile_edge` tests per subject, and `anchor_jitter_vox` measures the claim directly by
re-running the anchor on truncated copies of each subject's own profile. Both are FATAL when they
trip; see PREREG_20260817.json -> anchor_degeneracy_diagnostics.
"""

import numpy as np

ANCHOR_DEFAULT = "A_centroid"     # today's shipped behaviour; the ONLY value the container uses
ANCHOR_NAMES = ("A_centroid", "C_peakarea")
ANCHOR_SUP_MM = 120.0             # cranial-vault band measured inferiorly from the vertex
ANCHOR_SMOOTH_VOX = 9             # centred moving-average width, replicate-padded (~5.85 mm)
ISO_MM = 0.65                     # the probe's isotropic grid; containers/t5_probe_feed.py:ISO

# j_star must sit at least this far from either end of the profile's support for the
# replicate-padded width-9 smoother to be unable to have moved it. 9 // 2 + 1 = 5.
EDGE_GUARD_VOX = ANCHOR_SMOOTH_VOX // 2 + 1

JITTER_FATAL_VOX = 3              # > 3 voxels (1.95 mm) => FAIL-ANCHOR-DEGENERATE
JITTER_TRUNC_FRACTION = 0.10      # each jitter probe removes floor(0.10 * L) slices
RIVAL_REL = 0.98                  # a "rival" peak is any smoothed value >= 0.98 * smax


def _moving_average_replicate(a, width):
    """Centred moving average of width `width`, edges REPLICATED (not zero-padded).

    Replicate padding is the choice that makes the truncation claim testable: it perturbs only
    values within `width // 2` voxels of an edge, so an interior maximum is provably untouched.
    Zero padding would depress every edge value and could move an interior argmax.
    """
    a = np.asarray(a, dtype=np.float64)
    if width <= 1 or a.size == 0:
        return a.copy()
    rad = int(width) // 2
    padded = np.pad(a, (rad, rad), mode="edge")
    kern = np.ones(int(width), dtype=np.float64) / float(width)
    return np.convolve(padded, kern, mode="valid")


def axis1_area_profile(mask, vertex_idx, iso_mm=ISO_MM):
    """The vault-restricted axis-1 area profile `a[j]` and the restriction actually applied.

    `mask`     3-D boolean array on the isotropic grid.
    `vertex_idx` the SUPERIOR end of the head-mask bbox on axis 2 (the driver's `vertex_vox`).
    """
    m = np.asarray(mask)
    if m.ndim != 3:
        raise ValueError("mask must be 3-D, got shape %s" % (m.shape,))
    band_vox = ANCHOR_SUP_MM / float(iso_mm)
    z_lo = int(np.floor(float(vertex_idx) - band_vox))
    z_lo_clipped = max(0, min(z_lo, m.shape[2] - 1))
    restricted = m[:, :, z_lo_clipped:]
    a = restricted.sum(axis=(0, 2)).astype(np.float64)
    return a, {"vault_z_lo_vox": int(z_lo_clipped),
               "vault_z_lo_unclipped_vox": int(z_lo),
               "vault_band_vox": float(band_vox),
               "vault_restricted_n_vox": int(restricted.sum()),
               "mask_n_vox": int(m.sum())}


def _argmax_lower_median(smoothed):
    """The lower-median index of the argmax set. Deterministic, and — unlike np.argmax — it does
    not silently hide a plateau: `anchor_rival_gap_vox` reports the plateau's width separately."""
    smax = float(smoothed.max())
    js = np.flatnonzero(smoothed == smax)
    return float(js[len(js) // 2]), smax, js


def _j_star_of_profile(a):
    """j_star for a raw (unsmoothed) profile, in that profile's OWN index frame."""
    sm = _moving_average_replicate(a, ANCHOR_SMOOTH_VOX)
    j_star, smax, js = _argmax_lower_median(sm)
    return j_star, sm, smax, js


def axis1_peak_area_index(mask, vertex_idx, iso_mm=ISO_MM):
    """Return (j_star, diag) for the `C_peakarea` anchor on axis 1.

    `j_star` is a float index into axis 1 of `mask`. `diag` carries every non-fatal and fatal
    degeneracy diagnostic the pre-registration names, EXCEPT the three that need information this
    function does not have (`mask_in_box_empty`, `vertex_touches_boundary`,
    `mask_bbox_half_extent_vox` all need the box origin / array shape / bbox and are computed by
    the caller, in the census loop, alongside these).
    """
    a, vault = axis1_area_profile(mask, vertex_idx, iso_mm=iso_mm)
    L = int(a.size)
    diag = dict(vault)
    diag["profile_len"] = L
    diag["profile_total_area"] = float(a.sum())

    if L == 0 or float(a.max()) <= 0.0:
        # No vault voxels at all: there is no peak to anchor on. Reported as a maximally
        # degenerate row rather than raising, so the census still writes evidence for every
        # subject and the GATE (not an exception) decides.
        diag.update(anchor_profile_empty=True, anchor_at_profile_edge=True,
                    anchor_jitter_vox=float("inf"), anchor_peak_prominence=0.0,
                    anchor_rival_gap_vox=float(max(0, L - 1)),
                    anchor_smoothed_max=0.0, anchor_support_lo=None, anchor_support_hi=None,
                    anchor_argmax_set_size=int(L))
        return float(max(0, (L - 1) // 2)), diag
    diag["anchor_profile_empty"] = False

    j_star, sm, smax, js = _j_star_of_profile(a)
    diag["anchor_smoothed_max"] = float(smax)
    diag["anchor_argmax_set_size"] = int(js.size)

    # ---- support of the RAW restricted profile (where any head is present at all) ----------
    nz = np.flatnonzero(a > 0)
    lo, hi = int(nz[0]), int(nz[-1])
    diag["anchor_support_lo"] = lo
    diag["anchor_support_hi"] = hi

    # ---- FATAL: j_star sits within the smoother's edge-influence zone of the support --------
    diag["anchor_edge_guard_vox"] = int(EDGE_GUARD_VOX)
    diag["anchor_dist_to_support_lo_vox"] = float(j_star - lo)
    diag["anchor_dist_to_support_hi_vox"] = float(hi - j_star)
    diag["anchor_at_profile_edge"] = bool(
        (j_star - lo) < EDGE_GUARD_VOX or (hi - j_star) < EDGE_GUARD_VOX)

    # ---- RECORDED: how peaked the profile is over its own support --------------------------
    smed = float(np.median(sm[lo:hi + 1])) if hi >= lo else float(smax)
    diag["anchor_peak_prominence"] = float((smax - smed) / smax) if smax > 0 else 0.0

    # ---- RECORDED: the plateau / bimodality an EXACT-float tie-break cannot see -------------
    rivals = np.flatnonzero(sm >= RIVAL_REL * smax)
    diag["anchor_rival_rel"] = float(RIVAL_REL)
    diag["anchor_rival_n"] = int(rivals.size)
    diag["anchor_rival_gap_vox"] = float(np.max(np.abs(rivals - j_star))) if rivals.size else 0.0

    # ---- FATAL: does the anchor actually survive truncation of THIS subject's profile? ------
    k = int(np.floor(JITTER_TRUNC_FRACTION * L))
    diag["anchor_jitter_trunc_vox"] = int(k)
    probes = {}
    if k >= 1 and L - 2 * k >= ANCHOR_SMOOTH_VOX:
        # (a) head-truncated, (b) tail-truncated, (c) both — each mapped BACK into the
        # full-profile frame by adding the number of slices removed from the head.
        for name, sl, off in (("head", slice(k, L), k),
                              ("tail", slice(0, L - k), 0),
                              ("both", slice(k, L - k), k)):
            sub = a[sl]
            if sub.size == 0 or float(sub.max()) <= 0.0:
                probes[name] = None
                continue
            js_sub, _, _, _ = _j_star_of_profile(sub)
            probes[name] = float(js_sub + off)
        vals = [v for v in probes.values() if v is not None]
        diag["anchor_jitter_vox"] = (float(max(abs(v - j_star) for v in vals))
                                     if vals else float("inf"))
    else:
        # Too short to truncate meaningfully. Treated as INFINITE jitter (i.e. FATAL) rather
        # than as 0: a profile this short has not been shown robust, and a gate that silently
        # passes the case it cannot test is not a gate.
        diag["anchor_jitter_vox"] = float("inf")
    diag["anchor_jitter_probes_vox"] = probes
    diag["anchor_jitter_fatal_vox"] = int(JITTER_FATAL_VOX)

    return float(j_star), diag


def anchor_centre(mask, centroid, vertex_idx, iso_mm=ISO_MM, anchor=ANCHOR_DEFAULT):
    """Return (centre, diag) for the requested anchor.

    `anchor == ANCHOR_DEFAULT` ("A_centroid") returns `list(centroid)` ELEMENTWISE UNCHANGED with
    `diag == {"anchor": "A_centroid"}` — no profile is built, no mask is scanned, nothing about
    the shipped path changes. `anchor == "C_peakarea"` replaces ONLY element 1.
    """
    if anchor == ANCHOR_DEFAULT:
        return [float(c) for c in centroid], {"anchor": ANCHOR_DEFAULT}
    if anchor != "C_peakarea":
        raise ValueError("unknown anchor %r; known anchors are %s" % (anchor, list(ANCHOR_NAMES)))
    j_star, diag = axis1_peak_area_index(mask, vertex_idx, iso_mm=iso_mm)
    centre = [float(c) for c in centroid]
    diag = dict(diag)
    diag["anchor"] = "C_peakarea"
    diag["anchor_centroid_vox_ax1"] = float(centre[1])
    diag["anchor_j_star_vox"] = float(j_star)
    diag["anchor_shift_mm_ax1"] = float((j_star - centre[1]) * float(iso_mm))
    centre[1] = float(j_star)
    return centre, diag
