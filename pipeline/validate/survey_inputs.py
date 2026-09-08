#!/usr/bin/env python3
"""READ-ONLY survey of real FOMO26 finetune-task inputs: header geometry, dtype,
orientation, scaling, ndim. No writes except the JSON report to the given path."""
import glob, json, os, sys
import numpy as np
import nibabel as nib
from nibabel.orientations import aff2axcodes

R = "/scratch/<cluster-user>/cliu238/fomo26/task_raw"

SPEC = {
    1: (os.path.join(R, "Task_1/Task_1/Task_1/preprocessed"),
        ["flair.nii.gz", "adc.nii.gz", "dwi_b1000.nii.gz", "t2s.nii.gz", "swi.nii.gz"]),
    2: (os.path.join(R, "Task_2/Task_2/Task_2/preprocessed"),
        ["flair.nii.gz", "dwi_b1000.nii.gz", "t2s.nii.gz", "swi.nii.gz"]),
    3: (os.path.join(R, "Task_3/Task_3/Task_3/preprocessed"), ["t1w.nii.gz"]),
    4: (os.path.join(R, "Task_4/Task_4/preprocessed"), ["t2w.nii.gz"]),
    5: (os.path.join(R, "Task_5/preprocessed"), ["t1.nii.gz"]),
}


def main():
    out = {}
    for task, (base, fnames) in SPEC.items():
        sess = sorted(glob.glob(os.path.join(base, "*", "ses*")))
        rows = []
        for s in sess:
            present = {}
            for fn in fnames:
                p = os.path.join(s, fn)
                if not os.path.isfile(p):
                    continue
                img = nib.load(p)
                h = img.header
                present[fn] = {
                    "shape": [int(x) for x in img.shape],
                    "ndim": int(len(img.shape)),
                    "zooms": [round(float(z), 4) for z in h.get_zooms()[:3]],
                    "dtype": str(h.get_data_dtype()),
                    "axcodes": "".join(aff2axcodes(img.affine)),
                    "scl_slope": (None if h["scl_slope"] is None or np.isnan(h["scl_slope"])
                                  else float(h["scl_slope"])),
                    "scl_inter": (None if h["scl_inter"] is None or np.isnan(h["scl_inter"])
                                  else float(h["scl_inter"])),
                    "nvox": int(np.prod(img.shape)),
                }
            # count extra nifti files not in the expected list (multiple files per modality?)
            allnii = sorted(os.path.basename(x) for x in glob.glob(os.path.join(s, "*.nii*")))
            rows.append({"ses": s, "files": present, "all_nii": allnii,
                         "missing": [f for f in fnames if f not in present]})
        out[str(task)] = rows
        print(f"task{task}: {len(rows)} sessions", flush=True)
    with open(sys.argv[1], "w") as f:
        json.dump(out, f)
    print("wrote", sys.argv[1])


if __name__ == "__main__":
    main()
