#!/usr/bin/env python3
"""
edge_cases.py — READ-ONLY crash-risk probe for the 7 FOMO26 .sif.

Derives EDGE-CASE inputs from REAL cases (written to a scratch temp dir; the .sif and
task_raw are never modified) and runs the containers on them. Every local task_raw case
is already RAS / 3D / no-NaN / one-file-per-modality, so none of these paths is exercised
by the real data — but the held-out FOMO26 test set may hit them.

Cases probed:
  E1  non-RAS orientation (LAS)                 -> task3 (clsreg) + task4 (seg reorient-back)
  E2  strongly non-RAS (PIL-ish axis permute)   -> task4 (seg reorient-back)
  E3  NaN voxels in the input                   -> task3, task4
  E4  4-D input (X,Y,Z,1)                       -> task3, task4
  E5  modalities with DIFFERENT shapes          -> task2 (multi-modality stack)
  E6  modalities with DIFFERENT orientations    -> task2
  E7  int16 + scl_slope/scl_inter set           -> task4 (does output stay label-valued?)
  E8  tiny volume (smaller than the 160 patch)  -> task4
"""
import os
import subprocess
import sys
import time

import numpy as np
import nibabel as nib

ROOT = "/scratch/<cluster-user>/cliu238/fomo26"
SIF = os.path.join(ROOT, "containers")
RAW = os.path.join(ROOT, "task_raw")
TMP = os.environ.get("EDGE_TMP", os.path.join(ROOT, "_validation_ro", "edge"))
os.makedirs(TMP, exist_ok=True)

T3 = os.path.join(RAW, "Task_3/Task_3/Task_3/preprocessed/sub-001/ses-01/t1w.nii.gz")
T4 = os.path.join(RAW, "Task_4/Task_4/preprocessed/sub-01/ses-01/t2w.nii.gz")
T2F = os.path.join(RAW, "Task_2/Task_2/Task_2/preprocessed/sub-03/ses-01/flair.nii.gz")
T2D = os.path.join(RAW, "Task_2/Task_2/Task_2/preprocessed/sub-03/ses-01/dwi_b1000.nii.gz")


def reorient(src, dst, axcodes):
    from nibabel.orientations import axcodes2ornt, ornt_transform, io_orientation
    img = nib.load(src)
    start = io_orientation(img.affine)
    end = axcodes2ornt(axcodes)
    tr = ornt_transform(start, end)
    out = img.as_reoriented(tr)
    nib.save(out, dst)
    return dst


def make_all():
    made = {}
    made["E1_t3_LAS"] = reorient(T3, os.path.join(TMP, "e1_t3_las.nii.gz"), ("L", "A", "S"))
    made["E1_t4_LAS"] = reorient(T4, os.path.join(TMP, "e1_t4_las.nii.gz"), ("L", "A", "S"))
    made["E2_t4_PIL"] = reorient(T4, os.path.join(TMP, "e2_t4_pil.nii.gz"), ("P", "I", "L"))

    # E3 NaN
    im = nib.load(T3)
    d = im.get_fdata(dtype=np.float32).copy()
    d[0:5, 0:5, 0:5] = np.nan
    nib.save(nib.Nifti1Image(d, im.affine, im.header), os.path.join(TMP, "e3_t3_nan.nii.gz"))
    made["E3_t3_NaN"] = os.path.join(TMP, "e3_t3_nan.nii.gz")
    im4 = nib.load(T4)
    d4 = np.asanyarray(im4.dataobj).astype(np.float32).copy()
    d4[0:5, 0:5, 0:5] = np.nan
    h4 = im4.header.copy(); h4.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(d4, im4.affine, h4), os.path.join(TMP, "e3_t4_nan.nii.gz"))
    made["E3_t4_NaN"] = os.path.join(TMP, "e3_t4_nan.nii.gz")

    # E4 4-D (X,Y,Z,1)
    d = nib.load(T3).get_fdata(dtype=np.float32)[..., None]
    nib.save(nib.Nifti1Image(d, nib.load(T3).affine), os.path.join(TMP, "e4_t3_4d.nii.gz"))
    made["E4_t3_4D"] = os.path.join(TMP, "e4_t3_4d.nii.gz")
    d4 = np.asanyarray(nib.load(T4).dataobj)[..., None]
    nib.save(nib.Nifti1Image(d4, nib.load(T4).affine), os.path.join(TMP, "e4_t4_4d.nii.gz"))
    made["E4_t4_4D"] = os.path.join(TMP, "e4_t4_4d.nii.gz")

    # E5 modality shape mismatch: crop the dwi by 4 slices
    dw = nib.load(T2D)
    a = dw.get_fdata(dtype=np.float32)[:, :, :-4]
    nib.save(nib.Nifti1Image(a, dw.affine), os.path.join(TMP, "e5_dwi_short.nii.gz"))
    made["E5_dwi_shortz"] = os.path.join(TMP, "e5_dwi_short.nii.gz")

    # E6 modality orientation mismatch: dwi reoriented to LAS, flair left RAS
    made["E6_dwi_LAS"] = reorient(T2D, os.path.join(TMP, "e6_dwi_las.nii.gz"), ("L", "A", "S"))

    # E7 int16 with scaling
    im4 = nib.load(T4)
    raw = np.asanyarray(im4.dataobj).astype(np.int16)
    h = im4.header.copy()
    h.set_data_dtype(np.int16)
    img = nib.Nifti1Image(raw, im4.affine, h)
    img.header["scl_slope"] = 2.0
    img.header["scl_inter"] = -10.0
    img.to_filename(os.path.join(TMP, "e7_t4_scaled.nii.gz"))
    made["E7_t4_scl"] = os.path.join(TMP, "e7_t4_scaled.nii.gz")

    # E8 tiny volume (48x48x24) < patch 160
    im = nib.load(T4)
    small = np.asanyarray(im.dataobj)[150:198, 200:248, 200:224].astype(np.int16)
    nib.save(nib.Nifti1Image(small, im.affine), os.path.join(TMP, "e8_t4_tiny.nii.gz"))
    made["E8_t4_tiny"] = os.path.join(TMP, "e8_t4_tiny.nii.gz")
    return made


PROBES = [
    ("E1_orientation_LAS", 3, lambda m: ["--t1", m["E1_t3_LAS"]]),
    ("E1_orientation_LAS", 4, lambda m: ["--t2", m["E1_t4_LAS"]]),
    ("E2_orientation_PIL", 4, lambda m: ["--t2", m["E2_t4_PIL"]]),
    ("E3_NaN_input", 3, lambda m: ["--t1", m["E3_t3_NaN"]]),
    ("E3_NaN_input", 4, lambda m: ["--t2", m["E3_t4_NaN"]]),
    ("E4_4D_input", 3, lambda m: ["--t1", m["E4_t3_4D"]]),
    ("E4_4D_input", 4, lambda m: ["--t2", m["E4_t4_4D"]]),
    ("E5_modality_shape_mismatch", 2, lambda m: ["--flair", T2F, "--dwi", m["E5_dwi_shortz"]]),
    ("E6_modality_orient_mismatch", 2, lambda m: ["--flair", T2F, "--dwi", m["E6_dwi_LAS"]]),
    ("E7_int16_with_scl_slope", 4, lambda m: ["--t2", m["E7_t4_scl"]]),
    ("E8_tiny_volume", 4, lambda m: ["--t2", m["E8_t4_tiny"]]),
    ("BASELINE_ras_control", 4, lambda m: ["--t2", T4]),
]
EXT = {2: ".nii.gz", 3: ".txt", 4: ".nii.gz"}


def main():
    r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or not [l for l in r.stdout.splitlines() if l.startswith("GPU ")]:
        print("TRIPWIRE_FAIL: no GPU — ABORT")
        sys.exit(3)
    print("GPU:", r.stdout.strip())

    made = make_all()
    print("\nDerived edge inputs:")
    for k, v in made.items():
        im = nib.load(v)
        from nibabel.orientations import aff2axcodes
        print(f"  {k:22s} shape={im.shape} ax={''.join(aff2axcodes(im.affine))} "
              f"dtype={im.header.get_data_dtype()} scl={im.header['scl_slope']},{im.header['scl_inter']}")

    print("\n" + "=" * 78)
    for name, task, fn in PROBES:
        args = fn(made)
        od = os.path.join(TMP, "out", f"{name}_task{task}")
        os.makedirs(od, exist_ok=True)
        outp = os.path.join(od, "out" + EXT[task])
        cmd = ["apptainer", "exec", "--nv", os.path.join(SIF, f"task{task}.sif"),
               "python", "/app/predict.py"] + args + ["--output", outp]
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            el = time.perf_counter() - t0
            rc = p.returncode
            tail = (p.stdout.strip().splitlines() or [""])[-1]
            err = "\n".join(p.stderr.strip().splitlines()[-6:])
        except subprocess.TimeoutExpired:
            el, rc, tail, err = time.perf_counter() - t0, "TIMEOUT", "", ""
        verdict = "OK" if rc == 0 else "CRASH"
        print(f"\n[{name}] task{task}  {verdict}  rc={rc}  {el:.1f}s")
        if rc == 0:
            print(f"    stdout: {tail}")
            try:
                if task in (2, 4):
                    oi = nib.load(outp)
                    od_ = np.asanyarray(oi.dataobj)
                    ii = nib.load(args[1])
                    print(f"    out shape={oi.shape} dtype={od_.dtype} labels={np.unique(od_)[:6]} "
                          f"fg={int((od_>0).sum())} dims_match={tuple(ii.shape[:3])==tuple(oi.shape[:3])} "
                          f"affine_match={bool(np.allclose(ii.affine, oi.affine, atol=1e-4))}")
                else:
                    v = float(open(outp).read())
                    print(f"    value={v} finite={np.isfinite(v)}")
            except Exception as e:
                print(f"    OUTPUT_INSPECT_ERROR {e!r}")
        else:
            print("    STDERR tail:")
            for l in err.splitlines():
                print("      " + l)
    print("\nEDGE PROBE COMPLETE")


if __name__ == "__main__":
    main()
