#!/usr/bin/env python3
"""
Unit test for `containers/t5_probe_anchor.py` — an earlier task, Task 2a(c).

Mac only, pytest, system python3. Pure numpy synthetic masks; no cluster, no NIfTI, no encoder.

WHAT IS ACTUALLY BEING TESTED. The anchor's whole justification is a PROPERTY:
"truncating the axis-1 acquisition does not move the box". This file tests that property in the
regime the property is claimed for, and — just as important — tests that the DEGENERACY
DETECTORS FIRE outside that regime. A test that only showed the happy path would be exactly the
"gate that cannot fail" this repo has already shipped once.

The two fail-demo tests (`test_edge_detector_fires_when_truncation_reaches_the_peak` and
`test_jitter_detector_fires_on_a_bimodal_profile`) are the `G-anchor-unit-faildemo` receipt.
"""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t5_probe_anchor as A                                                # noqa: E402


# ─── synthetic mask construction ─────────────────────────────────────────────────────────
#
# The anchor reads exactly one thing off the mask: the vault-restricted axis-1 AREA PROFILE
# a[j] = (number of True voxels in coronal slice j). So the honest way to build a fixture is to
# specify that profile directly and materialise a mask that has it, rather than to sculpt a
# pseudo-anatomy and hope the profile comes out as intended.

S0 = 40          # axis-0 extent
BAND = 30        # axis-2 extent of the "vault" band; all mask voxels live inside it
Z0 = 12          # axis-2 offset of the band, so the array has room below it
PLANE = S0 * BAND


def mask_from_profile(profile):
    """A 3-D bool mask whose vault-restricted axis-1 area profile is EXACTLY `profile`.

    Returns (mask, vertex_idx). Every True voxel sits inside the axis-2 band
    [Z0, Z0 + BAND), so the anchor's 120 mm vault restriction is inert here and the profile the
    anchor sees is the profile asked for.
    """
    profile = np.asarray(profile, dtype=int)
    if profile.max() > PLANE:
        raise ValueError("profile max %d exceeds one plane's capacity %d"
                         % (profile.max(), PLANE))
    L = int(profile.size)
    m = np.zeros((S0, L, Z0 + BAND + 5), dtype=bool)
    for j, cnt in enumerate(profile):
        if cnt <= 0:
            continue
        flat = np.zeros(PLANE, dtype=bool)
        flat[:int(cnt)] = True
        m[:, j, Z0:Z0 + BAND] = flat.reshape(S0, BAND)
    vertex_idx = Z0 + BAND - 1
    return m, vertex_idx


def centroid_of(mask):
    """The head-mask centroid in voxels — exactly what `A_centroid` uses."""
    coords = np.array(np.nonzero(mask), dtype=np.float64)
    return tuple(float(c) for c in coords.mean(axis=1))


def bump_profile(L=200, mu=80, sigma=35.0, baseline=800, amp=400):
    """A head-like profile: a broad unimodal bump on a substantial uniform baseline.

    The baseline matters. Real T5 head masks span essentially the WHOLE axis-1 acquisition
    (median mask/FOV ratio 1.000, >= 0.98 in 47 of 48), so a profile that fell to zero away from
    the peak would not be the situation the anchor was designed for — and the centroid's
    truncation sensitivity, which is the contrast under test, comes precisely from that broad
    mass.
    """
    j = np.arange(L)
    return (baseline + np.round(amp * np.exp(-0.5 * ((j - mu) / sigma) ** 2))).astype(int)


# ─── 1. THE PROPERTY: exact truncation invariance in the stated regime ────────────────────

@pytest.mark.parametrize("k_head,k_tail", [(0, 20), (20, 0), (20, 20), (0, 45), (45, 0)])
def test_anchor_is_exactly_truncation_invariant_in_regime(k_head, k_tail):
    """EXACT equality, 0 voxels — not 'within 1'.

    A width-9 replicate-padded moving average perturbs only values within 4 voxels of an edge.
    In these truncations j_star stays >= 5 voxels from both new edges (asserted below) and the
    smoothed maximum is unique (asserted below), so exact equality is the correct claim and a
    1-voxel tolerance would be hiding a real defect.
    """
    prof = bump_profile()
    L = prof.size
    m_full, vtx = mask_from_profile(prof)
    j_full, d_full = A.axis1_peak_area_index(m_full, vtx)

    # preconditions of the claimed regime, on the FULL profile
    assert d_full["anchor_argmax_set_size"] == 1, "the smoothed maximum must be unique"
    assert not d_full["anchor_at_profile_edge"]

    m_tr, _ = mask_from_profile(prof[k_head:L - k_tail] if k_tail else prof[k_head:])
    j_tr, d_tr = A.axis1_peak_area_index(m_tr, vtx)

    # preconditions of the claimed regime, on the TRUNCATED profile
    assert d_tr["anchor_argmax_set_size"] == 1
    assert d_tr["anchor_dist_to_support_lo_vox"] >= A.EDGE_GUARD_VOX
    assert d_tr["anchor_dist_to_support_hi_vox"] >= A.EDGE_GUARD_VOX
    assert not d_tr["anchor_at_profile_edge"]

    # THE CLAIM: mapped back into the full-array frame, the anchor has not moved AT ALL.
    assert j_tr + k_head == j_full, ("anchor moved under truncation: %s + %s != %s"
                                     % (j_tr, k_head, j_full))


def _centroid_and_anchor_shift(prof, k_head, k_tail):
    L = prof.size
    m_full, vtx = mask_from_profile(prof)
    m_tr, _ = mask_from_profile(prof[k_head:L - k_tail] if k_tail else prof[k_head:])
    c_full = centroid_of(m_full)[1]
    c_tr = centroid_of(m_tr)[1] + k_head          # mapped back into the full-array frame
    j_full, _ = A.axis1_peak_area_index(m_full, vtx)
    j_tr, _ = A.axis1_peak_area_index(m_tr, vtx)
    return abs(c_tr - c_full), abs((j_tr + k_head) - j_full)


@pytest.mark.parametrize("k_head,k_tail", [(0, 20), (20, 0), (0, 45), (45, 0)])
def test_centroid_is_truncation_sensitive_where_the_anchor_is_not(k_head, k_tail):
    """The contrast the anchor exists to remove — under ONE-SIDED truncation.

    One-sided is the relevant regime: subjects differ in how much A-P coverage was acquired, and
    that difference is not symmetric about the head. For a UNIFORM profile the centroid shift
    under a k-slice one-sided truncation is exactly k/2; for a realistic bumped profile it is
    smaller but still whole voxels. The load-bearing assertion is the QUALITATIVE contrast — the
    anchor moves 0.0 voxels and the centroid moves >= 1 voxel — with the measured value printed
    rather than a fabricated tolerance.
    """
    k = k_head + k_tail
    shift, anchor_shift = _centroid_and_anchor_shift(bump_profile(), k_head, k_tail)
    print("\n  one-sided k=%d  centroid shift %.3f vox   anchor shift %.3f vox"
          % (k, shift, anchor_shift))
    assert anchor_shift == 0.0
    assert shift >= 1.0, "the centroid must be demonstrably truncation-sensitive here"
    assert shift <= k, "sanity: a k-slice truncation cannot move the centroid by more than k"


def test_symmetric_truncation_barely_moves_the_centroid_either():
    """RECORDED, not a defect — and deliberately not hidden.

    Removing EQUAL numbers of slices from both ends of a profile that is roughly symmetric about
    its own array leaves the first moment almost unchanged (measured: ~0.12 voxels at k=40). So a
    symmetric truncation is NOT a case where `A_centroid` is demonstrably worse, and asserting
    otherwise would be asserting something false. This test exists so that fact is on the record
    next to the one-sided test above rather than discovered later as a surprise.
    """
    shift, anchor_shift = _centroid_and_anchor_shift(bump_profile(), 20, 20)
    print("\n  symmetric k=40  centroid shift %.3f vox   anchor shift %.3f vox"
          % (shift, anchor_shift))
    assert anchor_shift == 0.0
    assert shift < 1.0, ("if a symmetric truncation ever DID move the centroid by a whole voxel, "
                         "the fixture is no longer symmetric and this test's premise is void")


# ─── 2. FAIL DEMOS: the degeneracy detectors must be shown able to fire ───────────────────

def test_edge_detector_fires_when_truncation_reaches_the_peak():
    """G-anchor-unit-faildemo (1 of 2).

    Cut the head of the profile to within 2 voxels of j_star. That VIOLATES the regime, the
    anchor is ALLOWED to move — and the point of the test is that `anchor_at_profile_edge`
    fires, so the census gate can refuse the result instead of quietly inheriting the very
    truncation dependence the anchor exists to remove.
    """
    prof = bump_profile()
    m_full, vtx = mask_from_profile(prof)
    j_full, d_full = A.axis1_peak_area_index(m_full, vtx)
    assert not d_full["anchor_at_profile_edge"], "control: the untruncated case must NOT fire"

    cut = int(j_full) - 2                       # j_star lands 2 voxels from the new head edge
    m_tr, _ = mask_from_profile(prof[cut:])
    j_tr, d_tr = A.axis1_peak_area_index(m_tr, vtx)

    assert d_tr["anchor_at_profile_edge"] is True, d_tr
    assert min(d_tr["anchor_dist_to_support_lo_vox"],
               d_tr["anchor_dist_to_support_hi_vox"]) < A.EDGE_GUARD_VOX


def bimodal_profile(L=200, j_a=8, j_b=38, amp_a=1000, amp_b=999, sigma=3.0, baseline=10):
    """Two peaks 30 voxels apart with a 0.999 amplitude ratio.

    Both peaks have IDENTICAL shape, so the width-9 smoother scales them by the same factor and
    the 0.999 ordering survives smoothing. Peak A sits 8 voxels in, so the 10 % head truncation
    (20 slices at L=200) removes it entirely and peak B wins — a 30-voxel jump from a 0.1 %
    amplitude difference. That is precisely the failure mode an exact-float argmax tie-break
    cannot see, and why `anchor_peak_prominence` alone would not be enough.
    """
    j = np.arange(L)
    a = np.full(L, baseline, dtype=float)
    a += amp_a * np.exp(-0.5 * ((j - j_a) / sigma) ** 2)
    a += amp_b * np.exp(-0.5 * ((j - j_b) / sigma) ** 2)
    return np.round(a).astype(int)


def test_jitter_is_zero_on_a_clean_unimodal_profile():
    prof = bump_profile()
    m, vtx = mask_from_profile(prof)
    _, d = A.axis1_peak_area_index(m, vtx)
    assert d["anchor_jitter_trunc_vox"] == 20
    assert d["anchor_jitter_vox"] == 0.0, d["anchor_jitter_probes_vox"]
    assert d["anchor_jitter_vox"] <= A.JITTER_FATAL_VOX


def test_jitter_detector_fires_on_a_bimodal_profile():
    """G-anchor-unit-faildemo (2 of 2)."""
    prof = bimodal_profile()
    m, vtx = mask_from_profile(prof)
    j_star, d = A.axis1_peak_area_index(m, vtx)
    print("\n  bimodal j_star=%.1f  jitter=%.1f  probes=%s  rival_gap=%.1f"
          % (j_star, d["anchor_jitter_vox"], d["anchor_jitter_probes_vox"],
             d["anchor_rival_gap_vox"]))
    assert d["anchor_jitter_vox"] > A.JITTER_FATAL_VOX, d
    assert math.isclose(d["anchor_jitter_vox"], 30.0, abs_tol=2.0), d["anchor_jitter_probes_vox"]
    # the rival-gap diagnostic sees the second peak even though the tie-break did not
    assert d["anchor_rival_gap_vox"] >= 25.0


# ─── 3. THE DEFAULT PATH IS INERT, AND UNKNOWN ANCHORS RAISE ─────────────────────────────

def test_a_centroid_is_elementwise_identical_to_the_input_centroid():
    prof = bump_profile()
    m, vtx = mask_from_profile(prof)
    cen = centroid_of(m)
    out, diag = A.anchor_centre(m, cen, vtx, anchor=A.ANCHOR_DEFAULT)
    assert diag == {"anchor": "A_centroid"}
    assert len(out) == len(cen) == 3
    for a, b in zip(out, cen):
        assert a == b, "A_centroid must be elementwise EXACT, got %r vs %r" % (a, b)


def test_c_peakarea_replaces_only_axis_1():
    prof = bump_profile()
    m, vtx = mask_from_profile(prof)
    cen = centroid_of(m)
    out, diag = A.anchor_centre(m, cen, vtx, anchor="C_peakarea")
    assert out[0] == cen[0] and out[2] == cen[2], "axes 0 and 2 must be untouched"
    assert out[1] != cen[1], "the whole point is that axis 1 moves"
    assert diag["anchor"] == "C_peakarea"
    assert diag["anchor_shift_mm_ax1"] == pytest.approx((out[1] - cen[1]) * A.ISO_MM)


@pytest.mark.parametrize("bad", ["B_vertex", "c_peakarea", "", None, "A_Centroid"])
def test_unknown_anchor_raises(bad):
    prof = bump_profile()
    m, vtx = mask_from_profile(prof)
    cen = centroid_of(m)
    with pytest.raises(ValueError):
        A.anchor_centre(m, cen, vtx, anchor=bad)


def test_module_imports_without_torch_scipy_or_asparagus():
    """The module must be importable inside task5.sif AND on a bare Mac python."""
    src = open(os.path.join(os.path.dirname(os.path.abspath(A.__file__)),
                            "t5_probe_anchor.py")).read()
    for forbidden in ("import torch", "import scipy", "from scipy", "import asparagus",
                      "from asparagus", "import nibabel", "import sklearn"):
        assert forbidden not in src, forbidden


def test_constants_are_the_pre_registered_ones():
    assert A.ANCHOR_DEFAULT == "A_centroid"
    assert A.ANCHOR_SUP_MM == 120.0
    assert A.ANCHOR_SMOOTH_VOX == 9
    assert A.ISO_MM == 0.65
    assert A.EDGE_GUARD_VOX == 5
    assert A.JITTER_FATAL_VOX == 3
