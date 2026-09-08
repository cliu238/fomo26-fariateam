#!/usr/bin/env python3
"""
container_timing_harness.py — end-to-end 120s/case timing of the 7 FOMO26 .sif.

Runs INSIDE the SLURM job (compute node), NOT inside a container. For each task it
shells out to `apptainer exec --nv taskN.sif python /app/predict.py ...` against a
REAL raw case from task_raw/ (the same data Phase-3's seg_timing_profiler used) and
measures TOTAL wall-clock per invocation — apptainer startup + in-container
checkpoint load + monai import + inference. This is the production code path the
FOMO26 evaluator runs (one container invocation per case).

Context: Phase 3 already proved the seg INFERENCE path on H100 NVL (SEG009 5.17s,
SEG010 22.53s, both << 120s). This harness confirms the CONTAINERIZED end-to-end on
the actual .sif and is the FIRST timing of the 5 non-seg tasks (single forward pass,
expected fast). Budget: 120s/case on an 80GB H100 + 32 CPU.

Stdlib only (subprocess/time/glob/os/sys). Falls back to the 64^3 validator_inputs
dummies if a real case is not found (FALLBACK is flagged loudly in the output, since a
64^3 volume would under-report the sliding-window seg tasks).
"""
import glob
import os
import subprocess
import sys
import time

FOMO_ROOT = "/scratch/<cluster-user>/cliu238/fomo26"
# Which images to time. Defaults to the shipped set; override to time a candidate build:
#   SIF_DIR=$R/geo_build SIF_SUFFIX=_geo TASKS=3,4 python container_timing_harness.py
SIF_DIR = os.environ.get("SIF_DIR", os.path.join(FOMO_ROOT, "containers"))
SIF_SUFFIX = os.environ.get("SIF_SUFFIX", "")
TASK_RAW = os.path.join(FOMO_ROOT, "task_raw")
DUMMY_DIR = os.path.join(FOMO_ROOT, "validator_inputs")
OUT_BASE = os.path.join(FOMO_ROOT, "results", "timing_outputs")
BUDGET_SEC = 120.0

# Output file extension per task (the evaluator passes --output as the exact FILE path).
EXT = {1: ".txt", 2: ".nii.gz", 3: ".txt", 4: ".nii.gz", 5: ".txt", 6: ".npy", 7: ".npy"}

# Per-task descriptions for the summary table.
DESC = {
    1: "Infarct cls (.txt prob)",
    2: "Meningioma seg (.nii.gz binary)",
    3: "Brain age reg (.txt years)",
    4: "Trigeminal seg (.nii.gz 3-class)",
    5: "Polymicrogyria cls (.txt prob)",
    6: "Embedding linear-probe (.npy)",
    7: "Embedding fairness (.npy)",
}


def _first_ses_with(base, required, optional=()):
    """Find the first <base>/*/ses* dir holding every `required` filename.

    Returns (ses_dir, {logical_name: abspath}) or (None, None). `required` and
    `optional` are lists of (flag, filename) — optional files are attached when present.
    """
    for ses in sorted(glob.glob(os.path.join(base, "*", "ses*"))):
        files = {}
        ok = True
        for flag, fn in required:
            p = os.path.join(ses, fn)
            if os.path.isfile(p):
                files[flag] = p
            else:
                ok = False
                break
        if not ok:
            continue
        for flag, fn in optional:
            p = os.path.join(ses, fn)
            if os.path.isfile(p):
                files[flag] = p
        return ses, files
    return None, None


def resolve_inputs(task):
    """Return (predict_args:list[str], source:str). predict_args are the modality
    flags + paths (NOT including --output). source is 'real' or 'dummy-64'."""
    if task == 1:  # CLS002 Infarct: stacks [flair, adc, dwi]; t2s/swi accepted-ignored
        base = os.path.join(TASK_RAW, "Task_1", "Task_1", "Task_1", "preprocessed")
        _, f = _first_ses_with(
            base,
            required=[("--flair", "flair.nii.gz"), ("--adc", "adc.nii.gz"), ("--dwi", "dwi_b1000.nii.gz")],
            optional=[("--t2s", "t2s.nii.gz"), ("--swi", "swi.nii.gz")],
        )
        if f:
            args = []
            for k in ("--flair", "--adc", "--dwi", "--t2s", "--swi"):
                if k in f:
                    args += [k, f[k]]
            return args, "real"
    elif task == 2:  # SEG009 Meningioma: stacks [flair, dwi]; t2s/swi accepted-ignored
        base = os.path.join(TASK_RAW, "Task_2", "Task_2", "Task_2", "preprocessed")
        _, f = _first_ses_with(
            base,
            required=[("--flair", "flair.nii.gz"), ("--dwi", "dwi_b1000.nii.gz")],
            optional=[("--t2s", "t2s.nii.gz"), ("--swi", "swi.nii.gz")],
        )
        if f:
            args = []
            for k in ("--flair", "--dwi", "--t2s", "--swi"):
                if k in f:
                    args += [k, f[k]]
            return args, "real"
    elif task == 3:  # REGR002 Brain age: --t1 (t1w)
        base = os.path.join(TASK_RAW, "Task_3", "Task_3", "Task_3", "preprocessed")
        _, f = _first_ses_with(base, required=[("--t1", "t1w.nii.gz")])
        if f:
            return ["--t1", f["--t1"]], "real"
    elif task == 4:  # SEG010 Trigeminal: --t2 (t2w) — the 360x512x512 high-res case
        base = os.path.join(TASK_RAW, "Task_4", "Task_4", "preprocessed")
        _, f = _first_ses_with(base, required=[("--t2", "t2w.nii.gz")])
        if f:
            return ["--t2", f["--t2"]], "real"
    elif task == 5:  # CLS003 Polymicrogyria: --t1 (t1, ses_01 underscore)
        base = os.path.join(TASK_RAW, "Task_5", "preprocessed")
        _, f = _first_ses_with(base, required=[("--t1", "t1.nii.gz")])
        if f:
            return ["--t1", f["--t1"]], "real"
    elif task in (6, 7):  # shared embedding: --input <a t1 file>; reuse a Task_3 t1w
        base = os.path.join(TASK_RAW, "Task_3", "Task_3", "Task_3", "preprocessed")
        _, f = _first_ses_with(base, required=[("--t1", "t1w.nii.gz")])
        if f:
            return ["--input", f["--t1"]], "real"

    # ---- fallback: 64^3 dummies (flagged; under-reports seg) --------------------
    d = lambda n: os.path.join(DUMMY_DIR, n)
    fallback = {
        1: ["--flair", d("test_flair.nii.gz"), "--adc", d("test_adc.nii.gz"), "--dwi", d("test_dwi.nii.gz"),
            "--t2s", d("test_t2s.nii.gz"), "--swi", d("test_swi.nii.gz")],
        2: ["--flair", d("test_flair.nii.gz"), "--dwi", d("test_dwi.nii.gz"),
            "--t2s", d("test_t2s.nii.gz"), "--swi", d("test_swi.nii.gz")],
        3: ["--t1", d("test_t1.nii.gz")],
        4: ["--t2", d("test_t2.nii.gz")],
        5: ["--t1", d("test_t1.nii.gz")],
        6: ["--input", d("test_t1.nii.gz")],
        7: ["--input", d("test_t1.nii.gz")],
    }
    return fallback[task], "dummy-64"


def gpu_name():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        )
        return out.stdout.strip().splitlines()[0].strip() if out.stdout.strip() else "unknown"
    except Exception as e:
        return f"unknown ({e})"


def time_task(task, gpu):
    sif = os.path.join(SIF_DIR, f"task{task}{SIF_SUFFIX}.sif")
    out_dir = os.path.join(OUT_BASE, f"task{task}")
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.isfile(sif):
        print(f"TIMING task={task} elapsed_sec=NA pass=no source=NA note=missing_sif", flush=True)
        return {"task": task, "elapsed": None, "pass": False, "source": "NA", "note": "missing .sif"}

    args, source = resolve_inputs(task)
    outfile = os.path.join(out_dir, f"case{EXT[task]}")  # --output = exact FILE path (matches evaluator)
    # --bind is REQUIRED, not optional. Apptainer auto-mounts $HOME and the CWD, but NOT
    # /scratch on every DSAI node, so without this the container cannot see the input and
    # nibabel raises "No such file or no access" — which reads as a container failure but is
    # a harness bug. This project has already been bitten by exactly this once: the official
    # validator's own missing --bind made it false-report 0/7 on images that were fine
    # (job 1983671). Inputs and outputs both live under FOMO_ROOT, so one bind covers both.
    cmd = ["apptainer", "exec", "--nv", "--bind", f"{FOMO_ROOT}:{FOMO_ROOT}",
           sif, "python", "/app/predict.py"] + args + ["--output", outfile]
    print(f"\n=== task{task} ({DESC[task]}) source={source} ===", flush=True)
    print("  $ " + " ".join(cmd), flush=True)

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=BUDGET_SEC * 3)
        elapsed = time.perf_counter() - t0
        ok = proc.returncode == 0
        tail = (proc.stdout.strip().splitlines() or [""])[-1]
        if not ok:
            err_tail = "\n".join((proc.stderr or "").strip().splitlines()[-8:])
            print(f"  STDERR tail:\n{err_tail}", flush=True)
        else:
            print(f"  -> {tail}", flush=True)
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        ok = False
        tail = "TIMEOUT (>3x budget)"
        print(f"  {tail}", flush=True)

    passed = ok and elapsed < BUDGET_SEC
    note = "ok" if passed else ("ran_but_over_120s" if ok else "predict_error")
    print(f"TIMING task={task} elapsed_sec={elapsed:.2f} pass={'yes' if passed else 'no'} "
          f"source={source} note={note}", flush=True)
    return {"task": task, "elapsed": elapsed, "pass": passed, "source": source, "note": note}


def main():
    gpu = gpu_name()
    os.makedirs(OUT_BASE, exist_ok=True)
    print("=" * 70)
    print("FOMO26 container end-to-end timing benchmark (120s/case gate)")
    print(f"GPU            : {gpu}")
    print(f"SIF dir        : {SIF_DIR}")
    print(f"Budget         : {BUDGET_SEC:.0f}s/case (H100 80GB / 32 CPU production env)")
    print("Note           : a100/nvl are <= the H100 production GPU; a PASS here is a")
    print("                 conservative lower bound. nvl == H100 (true production timing).")
    print("=" * 70)

    tasks = [int(x) for x in os.environ["TASKS"].split(",")] if os.environ.get("TASKS") \
            else list(range(1, 8))
    results = [time_task(t, gpu) for t in tasks]

    print("\n" + "=" * 70)
    print("SUMMARY")
    print(f"GPU: {gpu}")
    print(f"{'task':<5}{'description':<34}{'elapsed_s':<11}{'headroom':<11}{'source':<10}{'pass'}")
    print("-" * 78)
    all_pass = True
    for r in results:
        t = r["task"]
        e = r["elapsed"]
        if e is None:
            es, hr = "NA", "NA"
        else:
            es = f"{e:.2f}"
            hr = f"{100 * (BUDGET_SEC - e) / BUDGET_SEC:.0f}%"
        all_pass = all_pass and r["pass"]
        print(f"{t:<5}{DESC[t]:<34}{es:<11}{hr:<11}{r['source']:<10}{'PASS' if r['pass'] else 'FAIL'}")
    print("-" * 78)
    print(f"VERDICT: {'ALL PASS (< 120s/case)' if all_pass else 'FAIL — see flagged tasks above'}")
    print("=" * 70)
    # Do not non-zero exit on a single over-budget task — we want the full table recorded.


if __name__ == "__main__":
    main()
