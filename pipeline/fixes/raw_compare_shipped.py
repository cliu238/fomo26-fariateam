#!/usr/bin/env python3
"""Diagnostic (not part of the plan's shipped artifacts): does the UNMODIFIED shipped
task6.sif's own apptainer-exec runtime reproduce the cached raw bf16 reference within
tolerance? Isolates whether an earlier task equivalence-gate mismatch is caused by the
centring change, or is a pre-existing container-runtime-vs-cache-generation difference
unrelated to centring."""
import subprocess
import tempfile
import os
import sys
import numpy as np

R = "/scratch/<cluster-user>/cliu238/fomo26"
subjects = ["sub-001", "sub-002", "sub-003"]

for subj in subjects:
    nifti = f"{R}/task_raw/Task_3/Task_3/Task_3/preprocessed/{subj}/ses-01/t1w.nii.gz"
    cached = np.load(f"{R}/t67cond/emb/bf16/t3_{subj}.npy").astype(np.float32)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/tmp")) as td:
        out_npy = os.path.join(td, f"{subj}.npy")
        cmd = ["apptainer", "exec", "--nv",
               "--bind", f"{R}/task_raw:{R}/task_raw:ro",
               "--bind", f"{td}:{td}",
               f"{R}/containers/task6.sif",
               "python", "/app/predict.py", "--input", nifti, "--output", out_npy]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(subj, "FAILED", proc.stderr[-1500:])
            continue
        new = np.load(out_npy).astype(np.float32)
    delta = float(np.max(np.abs(new - cached)))
    print(subj, "max_abs_delta_vs_cached_raw=", delta)
