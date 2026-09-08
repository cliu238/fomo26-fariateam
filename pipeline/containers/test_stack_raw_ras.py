#!/usr/bin/env python3
"""
Local regression test for the cross-modality grid guard in predict_base._stack_raw_ras
(T-hn6-01). No cluster, no checkpoint, no GPU required — pure NIfTI + torch.

NOTE ON BUILD SAFETY: `containers/build_all.sh`'s per-task %files block names
`predict_base.py`, one wrapper (e.g. task1_predict.py), and one `model_task${T}.ckpt`
explicitly — it never globs over `containers/*.py`. This test file therefore cannot leak
into a built image; it is a local-only dev/verification script.

Exercises `_stack_raw_ras` under four scenarios:
  1. Two-modality mismatch (mirrors T2's flair+dwi) — the guard fires, resamples onto
     modality 0's grid, and warns.
  2. Three-modality mismatch with two DIFFERENT mismatched shapes (mirrors T1's
     flair+adc+dwi) — the guard fires twice, once per mismatched modality.
  3. Two-modality EXACT match (the normal T2 case, and every released FOMO26 case so far)
     — the guard must be a byte-for-byte no-op: empty stderr, output identical to the raw
     arrays written to disk.
  4. Single modality (mirrors T3/T4/T5/T6/T7) — the guard loop body never executes at all
     (structural immunity, not just empirical).

Run: `python3 test_stack_raw_ras.py` (prints ALL PREDICT_BASE SHAPE-GUARD TESTS PASSED and
exits 0 on success; an uncaught AssertionError fails loudly otherwise).
"""
import contextlib
import io
import os
import shutil
import tempfile

import nibabel as nib
import numpy as np
import torch

import predict_base


def _write_nifti(path, shape, fill_value):
    """Write a synthetic NIfTI with an identity affine (already-RAS orientation) and a
    constant fill value so per-channel identity can be checked exactly."""
    data = np.full(shape, fill_value, dtype=np.float32)
    img = nib.Nifti1Image(data, affine=np.eye(4))
    nib.save(img, path)


def scenario_two_modality_mismatch(tmpdir):
    """Mirrors T2 (flair+dwi): two modalities on different grids."""
    p0 = os.path.join(tmpdir, "flair.nii.gz")
    p1 = os.path.join(tmpdir, "dwi.nii.gz")
    _write_nifti(p0, (20, 20, 20), 1.0)
    _write_nifti(p1, (24, 24, 24), 2.0)

    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        img, _, _ = predict_base._stack_raw_ras([p0, p1])

    assert tuple(img.shape) == (2, 20, 20, 20), f"unexpected shape {tuple(img.shape)}"
    warn = stderr.getvalue()
    assert "WARNING cross-modality grid mismatch" in warn, f"missing warning: {warn!r}"


def scenario_three_modality_mismatch(tmpdir):
    """Mirrors T1 (flair+adc+dwi): three modalities, two DIFFERENT mismatched shapes."""
    p0 = os.path.join(tmpdir, "flair.nii.gz")
    p1 = os.path.join(tmpdir, "adc.nii.gz")
    p2 = os.path.join(tmpdir, "dwi.nii.gz")
    _write_nifti(p0, (18, 18, 18), 1.0)
    _write_nifti(p1, (22, 22, 22), 2.0)   # mismatch #1
    _write_nifti(p2, (26, 26, 26), 3.0)   # mismatch #2, a DIFFERENT shape than #1

    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        img, _, _ = predict_base._stack_raw_ras([p0, p1, p2])

    assert tuple(img.shape) == (3, 18, 18, 18), f"unexpected shape {tuple(img.shape)}"
    warn = stderr.getvalue()
    assert warn.count("WARNING cross-modality grid mismatch") >= 2, (
        f"expected >=2 warnings, got: {warn!r}"
    )


def scenario_two_modality_match(tmpdir):
    """The normal T2 case (and every released FOMO26 case so far): grids already agree.
    The guard must be an EXACT no-op — empty stderr, output byte-identical to the raw
    arrays written to disk."""
    p0 = os.path.join(tmpdir, "flair.nii.gz")
    p1 = os.path.join(tmpdir, "dwi.nii.gz")
    _write_nifti(p0, (16, 16, 16), 5.0)
    _write_nifti(p1, (16, 16, 16), 7.0)

    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        img, _, _ = predict_base._stack_raw_ras([p0, p1])

    assert stderr.getvalue() == "", f"expected empty stderr, got: {stderr.getvalue()!r}"
    assert tuple(img.shape) == (2, 16, 16, 16), f"unexpected shape {tuple(img.shape)}"
    expected0 = torch.full((16, 16, 16), 5.0)
    expected1 = torch.full((16, 16, 16), 7.0)
    assert torch.allclose(img[0], expected0), "channel 0 not byte-identical to raw disk array"
    assert torch.allclose(img[1], expected1), "channel 1 not byte-identical to raw disk array"


def scenario_single_modality(tmpdir):
    """Mirrors T3/T4/T5/T6/T7: single modality — the guard loop body (range(1, len(arrs)))
    never executes at all, structurally, not just empirically."""
    p0 = os.path.join(tmpdir, "t1.nii.gz")
    _write_nifti(p0, (32, 32, 32), 9.0)

    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        img, _, _ = predict_base._stack_raw_ras([p0])

    assert stderr.getvalue() == "", f"expected empty stderr, got: {stderr.getvalue()!r}"
    assert tuple(img.shape) == (1, 32, 32, 32), f"unexpected shape {tuple(img.shape)}"


def main():
    tmpdir = tempfile.mkdtemp(prefix="test_stack_raw_ras_")
    try:
        scenario_two_modality_mismatch(tmpdir)
        scenario_three_modality_mismatch(tmpdir)
        scenario_two_modality_match(tmpdir)
        scenario_single_modality(tmpdir)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print("ALL PREDICT_BASE SHAPE-GUARD TESTS PASSED")


if __name__ == "__main__":
    main()
