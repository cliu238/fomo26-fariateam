#!/usr/bin/env python3
"""
task4_ens5_equivalence.py -- HARD GATE (G-equiv + G-timing) for an earlier plan: does the BUILT
task4_ens5.sif reproduce an INDEPENDENTLY-CODED reference computation of the same pre-registered
5-seed logit-mean ensemble (D-09), on real subjects, inside the SAME software stack, and does
every case stay under the 120s/case budget?

WHY. This is the T4 analogue of the check that would have caught the T3 leaderboard collapse and
the exact failure class the ensemble math could silently introduce: averaging probabilities
instead of logits, dropping a seed, a wrong pad-crop axis, a wrong checkpoint order. The
comparison is between two code paths, BOTH run via `apptainer exec` INSIDE the SAME built image
(never the Mac / a different software stack -- an earlier task lesson: comparing across stacks
manufactures a spurious constant offset): (a) containers/task4_ens5_predict.py, the real
/app/predict.py this container ships, and (b) cluster/task4_ens5_reference_predict.py,
bind-mounted in (never baked into the image), which independently re-implements the loader and
reverse-conforms each seed's logits individually before summing -- the LITERAL opposite
accumulation order from (a)'s sum-then-reverse-conform-once. Both implement the SAME
pre-registered rule (see either file's module docstring for the linearity-identity proof); a real
disagreement between the two signals a bug, never a legitimate alternate convention.

TWO GATING LAYERS. A
mask-level Dice of 1.0 alone is never treated as sufficient -- it can hide a logit-level bug near
class boundaries the tiny nerve/vessel structures make especially easy to miss:
  1. COARSE layer -- per-class Dice (dice_per_class, ported from t2_armB_equivalence.py:61-75's
     dice(), applied per class) + whole-volume argmax-agreement-fraction (agreement_fraction)
     between the container's own output mask and the reference script's output mask.
  2. PRIMARY/SENSITIVE layer -- max_abs_logit_delta, the TRUE PER-VOXEL, per-class maximum
     absolute delta between the two scripts' full pre-argmax .mean_logits.npy tensors (float32,
     shape [3, D, H, W]) -- never a whole-volume-mean summary statistic, which would be dominated
     by background and blind to a boundary-localized bug in structures this small. The paired
     .logit_stats.json side-cars are read too and logged for human review, but NEVER gate on.

DISK-COST TRADEOFF. Each .mean_logits.npy is ~1.1 GB at float32 for a ~360x512x512x3-class
working grid -- retaining all selected subjects' pairs simultaneously would risk /scratch's
already-tight quota. This gate therefore deletes each subject's pair of .mean_logits.npy files
immediately after that subject's per-voxel delta is computed (os.remove, never deferred to the
end of the run), bounding peak /scratch usage to roughly one subject's pair (~2.2 GB) at a time.

CLI:
    --selftest    exercise dice_per_class(), agreement_fraction(), the resample-order linearity
                  identity on a synthetic linear operator, max_abs_logit_delta() (identical /
                  within-tolerance / a single over-tolerance voxel), and row_pass()'s four
                  independent bars -- no cluster, no GPU, no apptainer, no checkpoint, no
                  filesystem beyond stdout. Pure Python + numpy only.
    (main path)   --sif --ref-script --out [--dice-min --agreement-min --logit-tol --budget-sec
                  --n-subjects] -- the real gate; needs the cluster env, GPU, apptainer, and real
                  task_raw/ data.

Exit 0 = PASS (safe to proceed to the official validator / submission decision), 1 = FAIL.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import nibabel as nib

FOMO_ROOT = "/scratch/<cluster-user>/cliu238/fomo26"
SUBJECTS_ROOT = f"{FOMO_ROOT}/task_raw/Task_4/Task_4/preprocessed"
GT_DIR = f"{FOMO_ROOT}/task_raw/Task_4/Task_4/labels"
CLASSES = {1: "nerve", 2: "vessel"}

# Primary/sensitive-layer tolerance on the TRUE PER-VOXEL per-class max-absolute logit delta --
# NOT an averaged statistic over the whole volume, which would be dominated by background and
# blind to a boundary-localized bug in the tiny nerve/vessel structures (an internal record's
# Recommended Synthesis / an internal record Open Question 2). Because a per-voxel max is a much less
# forgiving statistic than a whole-volume mean, an earlier plan measures a same-code double-run
# reproducibility baseline against this exact tolerance before trusting it as a hard gate -- if
# that measured baseline ever comes uncomfortably close to LOGIT_TOL, an earlier plan records that
# explicitly rather than silently trusting the number. This script's own job is only to compute
# the delta correctly, never to soften the threshold on its own.
LOGIT_TOL = 0.05


# ---------------------------------------------------------------- scoring primitives (--selftest)

def dice_per_class(mask_a, mask_b, cls):
    """Pairwise Dice 2*|A n B| / (|A|+|B|) on `mask_a == cls` / `mask_b == cls` boolean arrays.

    Both-empty is 1.0 (two masks that agree there is nothing of this class here are identical,
    not undefined) -- ported from t2_armB_equivalence.py:61-75's dice(), applied per class. This
    is an EQUIVALENCE metric between two code paths on one case, never a leaderboard-style
    aggregate score.
    """
    a = (np.asarray(mask_a) == cls)
    b = (np.asarray(mask_b) == cls)
    a_sum = int(a.sum())
    b_sum = int(b.sum())
    if a_sum == 0 and b_sum == 0:
        return 1.0
    inter = int(np.logical_and(a, b).sum())
    return 2.0 * inter / (a_sum + b_sum)


def agreement_fraction(mask_a, mask_b):
    """Fraction of voxels where the two masks agree, over the WHOLE volume (not just
    foreground) -- a global sanity check per-class Dice alone can miss (e.g. two masks could
    agree on every foreground voxel yet disagree wildly on background labeling under a
    multiclass scheme -- T4 has 3 classes, so this is not vacuous the way it would be for a
    strictly binary mask)."""
    a = np.asarray(mask_a)
    b = np.asarray(mask_b)
    return float((a == b).mean())


def max_abs_logit_delta(logits_a, logits_b):
    """The PRIMARY/SENSITIVE layer (an internal record's Recommended Synthesis / an internal record Open
    Question 2): read two .mean_logits.npy-shaped numpy arrays (float32, shape [3, D, H, W]),
    assert identical shape (a shape mismatch is a row failure, never silently broadcast or
    cropped), and return the maximum absolute per-voxel, per-class delta -- computed over the
    FULL array, never reduced to a per-class mean/std first. "A mask-level Dice of 1.0 can hide
    a logit-level bug near class boundaries the same way T1's probability-only comparison could
    hide a margin-level bug near saturation," and a whole-volume-mean delta is itself too blunt
    to catch a boundary-localized bug in structures this small.
    """
    a = np.asarray(logits_a, dtype=np.float32)
    b = np.asarray(logits_b, dtype=np.float32)
    assert a.shape == b.shape, f"logit array shape mismatch: {a.shape} != {b.shape}"
    return float(np.abs(a - b).max())


def row_pass(dice_by_class, agreement, logit_delta, t_container,
             tol=LOGIT_TOL, dice_min=0.999, agreement_min=0.9999, budget=120.0):
    """Per-subject pass/fail. PASS requires FOUR independent bars, all met simultaneously:
    every present class's Dice >= dice_min, agreement_fraction >= agreement_min, the PER-VOXEL
    max_abs_logit_delta <= tol, and t_container < budget -- mirroring
    t2_armB_equivalence.py's `--dice-min 0.999` bar exactly, plus the stricter global-agreement
    check T4's 3-class output warrants, plus the new per-voxel logit-level bar (closing
    an internal record's Open Question 2 and an internal record's Recommended Synthesis rather than shipping
    the coarse mask-level layer alone). Returns (passed, reasons)."""
    reasons = []
    for cls, d in dice_by_class.items():
        if d < dice_min:
            reasons.append(f"class {cls} dice {d:.6f} < dice_min {dice_min}")
    if agreement < agreement_min:
        reasons.append(f"agreement_fraction {agreement:.6f} < agreement_min {agreement_min}")
    if logit_delta > tol:
        reasons.append(f"max_abs_logit_delta {logit_delta:.6f} > LOGIT_TOL {tol}")
    if not (t_container < budget):
        reasons.append(f"container wall time {t_container:.2f}s >= budget {budget:.0f}s")
    return (len(reasons) == 0), reasons


def run_selftest():
    """No cluster, no GPU, no apptainer, no checkpoint, no filesystem beyond stdout. Proves:
    (1) dice_per_class() on identical/both-empty/partial-overlap/empty-vs-nonempty synthetic
        masks, per class (mirrors t2_armB_equivalence.py's 4 hand-computable cases);
    (2) agreement_fraction() on a hand-computable synthetic pair;
    (3) the resample-then-average == average-then-resample LINEARITY IDENTITY on a small
        synthetic linear operator (pure Python/numpy, no torch/F.interpolate);
    (4) max_abs_logit_delta() on hand-computable synthetic per-class, PER-VOXEL numpy arrays:
        identical (delta 0.0) PASS, within-LOGIT_TOL-everywhere PASS, a SINGLE over-tolerance
        voxel FAIL (even though the array-wide mean stays comfortably within tolerance) --
        proving the function keys on the max over voxels, not a volume-wide aggregate a single
        bad voxel could not move -- plus the shape-mismatch hard failure;
    (5) row_pass()'s four independent bars (dice, agreement, logit delta, timing), each capable
        of failing the row on its own.
    """
    results = []

    def check(name, cond):
        results.append((name, bool(cond)))
        print(f"[selftest] {name}: {'PASS' if cond else 'FAIL'}")

    # --- (1) dice_per_class(): identical / both-empty / partial-overlap / empty-vs-nonempty ---
    identical = np.zeros((4, 4, 4), dtype=np.uint8)
    identical[0, 0, 0] = 1
    identical[1, 1, 1] = 2
    check("1a identical masks -> dice_per_class(cls=1) == 1.0", dice_per_class(identical, identical, 1) == 1.0)
    check("1b identical masks -> dice_per_class(cls=2) == 1.0", dice_per_class(identical, identical, 2) == 1.0)

    empty_a = np.zeros((4, 4, 4), dtype=np.uint8)
    empty_b = np.zeros((4, 4, 4), dtype=np.uint8)
    check("1c both masks have zero class-1 voxels -> dice_per_class(cls=1) == 1.0",
          dice_per_class(empty_a, empty_b, 1) == 1.0)

    a8 = np.zeros(12, dtype=np.uint8)
    a8[:8] = 1  # 8-voxel class-1 mask
    b4 = np.zeros(12, dtype=np.uint8)
    b4[:4] = 1  # 4-voxel class-1 mask, fully contained in a8 -> intersection = 4
    check("1d 8-voxel vs 4-voxel (4 shared), cls=1 -> dice exactly 8/12", dice_per_class(a8, b4, 1) == 8.0 / 12.0)

    only_a = np.zeros((4, 4, 4), dtype=np.uint8)
    only_a[0, 0, 0] = 1
    check("1e empty-vs-non-empty, cls=1 -> dice_per_class exactly 0.0", dice_per_class(empty_a, only_a, 1) == 0.0)

    # --- (2) agreement_fraction(): hand-computable synthetic pair ------------------------------
    a_vec = np.array([0, 1, 2, 1, 0, 0, 2, 1])
    b_vec = np.array([0, 1, 1, 1, 0, 2, 2, 1])  # differs at index 2 and 5 -> 6/8 agree
    check("2 agreement_fraction hand-computed 6/8", agreement_fraction(a_vec, b_vec) == 6.0 / 8.0)

    # --- (3) resample-then-average == average-then-resample linearity identity ----------------
    # A tiny fixed-weight 1D linear-interpolation "resample" stands in for F.interpolate's
    # trilinear conform -- both trilinear interpolation and the arithmetic mean are LINEAR
    # operators, so resample(mean(seeds)) == mean(resample(seeds)) exactly. No torch import.
    def linear_resample(vec, out_len):
        vec = np.asarray(vec, dtype=np.float64)
        in_len = len(vec)
        xs_out = np.linspace(0, in_len - 1, out_len)
        return np.interp(xs_out, np.arange(in_len), vec)

    synthetic_seeds = [
        np.array([0.0, 1.0, 2.0, 3.0]),
        np.array([1.0, 1.0, 0.0, 2.0]),
        np.array([2.0, -1.0, 3.0, 0.5]),
    ]
    average_then_resample = linear_resample(sum(synthetic_seeds) / len(synthetic_seeds), 6)
    resample_then_average = sum(linear_resample(s, 6) for s in synthetic_seeds) / len(synthetic_seeds)
    identity_delta = float(np.abs(average_then_resample - resample_then_average).max())
    check("3 resample-then-average == average-then-resample linearity identity (<1e-9)",
          identity_delta < 1e-9)

    # --- (4) max_abs_logit_delta(): identical / within-tol / single-voxel-over-tol / shape-mismatch
    base = np.linspace(-5.0, 5.0, 3 * 4 * 4 * 4, dtype=np.float32).reshape(3, 4, 4, 4)
    identical_pair = base.copy()
    check("4a identical per-voxel arrays -> max_abs_logit_delta == 0.0",
          max_abs_logit_delta(base, identical_pair) == 0.0)

    within_tol = base + np.float32(LOGIT_TOL * 0.5)  # uniform offset, well within tolerance everywhere
    delta_within = max_abs_logit_delta(base, within_tol)
    check("4b uniform offset < LOGIT_TOL everywhere -> PASSES the tolerance", delta_within < LOGIT_TOL)

    single_voxel_bad = base.copy()
    single_voxel_bad[0, 0, 0, 0] += np.float32(LOGIT_TOL * 10)  # one voxel far over tolerance
    delta_single = max_abs_logit_delta(base, single_voxel_bad)
    mean_delta_single = float(np.abs(base.astype(np.float64) - single_voxel_bad.astype(np.float64)).mean())
    check("4c a SINGLE voxel over LOGIT_TOL -> max delta FAILS even though the array-wide MEAN "
          "stays comfortably within tolerance (proves the function keys on the max, not a mean "
          "a single bad voxel could not move)",
          delta_single > LOGIT_TOL and mean_delta_single < LOGIT_TOL)

    shape_mismatch_raised = False
    try:
        max_abs_logit_delta(base, base[:, :2, :, :])
    except AssertionError:
        shape_mismatch_raised = True
    check("4d shape mismatch raises AssertionError (never silently broadcast or cropped)",
          shape_mismatch_raised)

    # --- (5) row_pass(): four independent gating bars ------------------------------------------
    good_dice = {1: 1.0, 2: 1.0}
    ok, reasons = row_pass(good_dice, 1.0, 0.0, 10.0)
    check("5a all four bars comfortably met -> PASS, no reasons", ok and not reasons)

    bad_dice = {1: 0.9, 2: 1.0}
    ok, reasons = row_pass(bad_dice, 1.0, 0.0, 10.0)
    check("5b one class's dice below dice_min -> FAIL, reason names the class",
          (not ok) and any("dice" in r for r in reasons))

    ok, reasons = row_pass(good_dice, 0.99, 0.0, 10.0)
    check("5c agreement_fraction below agreement_min -> FAIL",
          (not ok) and any("agreement_fraction" in r for r in reasons))

    ok, reasons = row_pass(good_dice, 1.0, LOGIT_TOL * 2, 10.0)
    check("5d max_abs_logit_delta above LOGIT_TOL -> FAIL",
          (not ok) and any("max_abs_logit_delta" in r for r in reasons))

    ok, reasons = row_pass(good_dice, 1.0, 0.0, 130.0)
    check("5e over the timing budget -> FAIL", (not ok) and any("wall time" in r for r in reasons))

    ok = all(passed for _, passed in results)
    print("SELFTEST OK" if ok else "SELFTEST FAILED")
    return ok


# --------------------------------------------------------------- subject discovery (main path)

def _side_car_paths(output_path):
    """Derive the two side-car paths from an --output NIfTI path: same directory, the .nii.gz
    suffix replaced. Duplicated (not imported) from containers/task4_ens5_predict.py /
    cluster/task4_ens5_reference_predict.py -- all three must independently agree on this
    trivial string derivation without this (torch-free) gate script importing either."""
    out = str(output_path)
    if out.endswith(".nii.gz"):
        stem = out[: -len(".nii.gz")]
    else:
        stem = os.path.splitext(out)[0]
    return stem + ".logit_stats.json", stem + ".mean_logits.npy"


def discover_subjects():
    """Subdirs under SUBJECTS_ROOT with ses-01/t2w.nii.gz present. Sorted, deterministic."""
    subs = []
    if not os.path.isdir(SUBJECTS_ROOT):
        return subs
    for sid in sorted(os.listdir(SUBJECTS_ROOT)):
        if os.path.isfile(os.path.join(SUBJECTS_ROOT, sid, "ses-01", "t2w.nii.gz")):
            subs.append(sid)
    return subs


def _gt_foreground_counts(sid):
    """{cls: nonzero-voxel-count} from this subject's GT mask. {} if the GT file is absent
    (never fabricated)."""
    gt_path = os.path.join(GT_DIR, sid, "ses-01", "seg.nii.gz")
    if not os.path.isfile(gt_path):
        return {}
    gt = np.asarray(nib.load(gt_path).dataobj)
    return {cls: int((gt == cls).sum()) for cls in CLASSES}


def select_subjects(n_subjects=5):
    """Deterministic (sorted-order) selection of up to n_subjects with real GT foreground in
    BOTH class 1 (nerve) and class 2 (vessel) -- every selected subject is therefore
    `recoverable` by construction (t2_armB_equivalence.py's `recoverable` convention: a subject
    known to have real foreground must still have nonzero foreground on both paths, or the row
    is a hard failure, never a silent skip)."""
    selected = []
    for sid in discover_subjects():
        counts = _gt_foreground_counts(sid)
        if counts and all(counts.get(cls, 0) > 0 for cls in CLASSES):
            selected.append(sid)
        if len(selected) >= n_subjects:
            break
    return selected


def main():
    ap = argparse.ArgumentParser(
        description="T4 5-seed-ensemble inter-path (container vs independent reference) "
                    "equivalence + timing gate -- coarse (Dice/agreement) + primary/sensitive "
                    "(per-voxel max_abs_logit_delta) layers"
    )
    ap.add_argument("--sif", help="built task4_ens5.sif (required unless --selftest)")
    ap.add_argument("--ref-script", help="deployed path to task4_ens5_reference_predict.py "
                                         "(required unless --selftest)")
    ap.add_argument("--out", help="output JSON path (required unless --selftest)")
    ap.add_argument("--dice-min", type=float, default=0.999,
                    help="per-class Dice floor (never looser than the T2 arm-B precedent)")
    ap.add_argument("--agreement-min", type=float, default=0.9999,
                    help="whole-volume argmax-agreement floor")
    ap.add_argument("--logit-tol", type=float, default=LOGIT_TOL,
                    help="max PER-VOXEL |logit_container - logit_reference|")
    ap.add_argument("--budget-sec", type=float, default=120.0)
    ap.add_argument("--n-subjects", type=int, default=5)
    ap.add_argument("--selftest", action="store_true",
                    help="Run local self-checks (no checkpoint/GPU/cluster/apptainer) and exit.")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if run_selftest() else 1)

    missing_required = [n for n, v in (("--sif", args.sif), ("--ref-script", args.ref_script),
                                        ("--out", args.out)) if not v]
    if missing_required:
        ap.error(f"the following arguments are required unless --selftest: {', '.join(missing_required)}")

    selected = select_subjects(args.n_subjects)
    if not selected:
        sys.exit(f"FATAL: no usable subjects with real GT foreground in BOTH classes found under "
                 f"{SUBJECTS_ROOT} (GT: {GT_DIR})")
    print(f"subjects selected (recoverable, both classes present in GT): {selected}")

    ref_script_abs = os.path.abspath(args.ref_script)
    ref_script_dir = os.path.dirname(ref_script_abs)

    tmpdir = tempfile.mkdtemp(prefix="t4_ens5_equiv_")
    rows = []

    for sid in selected:
        t2_path = os.path.join(SUBJECTS_ROOT, sid, "ses-01", "t2w.nii.gz")
        gt_counts = _gt_foreground_counts(sid)

        container_out = os.path.join(tmpdir, f"{sid}_container.nii.gz")
        ref_out = os.path.join(tmpdir, f"{sid}_reference.nii.gz")

        # --bind is NOT optional -- apptainer does not auto-mount /scratch on every DSAI node
        # (job 1983671's false-FAIL precedent, cited in both t1_ensD_equivalence.py and
        # t2_armB_equivalence.py).
        cmd_container = [
            "apptainer", "exec", "--nv", "--bind", f"{FOMO_ROOT}:{FOMO_ROOT}",
            args.sif, "python", "/app/predict.py",
            "--t2", t2_path, "--output", container_out,
        ]
        print(f"[{sid}]  $ {' '.join(cmd_container)}", flush=True)
        t_c0 = time.time()
        try:
            proc_c = subprocess.run(cmd_container, capture_output=True, text=True,
                                    timeout=args.budget_sec * 3)
        except subprocess.TimeoutExpired:
            t_container = time.time() - t_c0
            msg = f"container TIMEOUT (>{args.budget_sec * 3:.0f}s)"
            print(f"[{sid}] FATAL: {msg}", flush=True)
            rows.append(dict(sid=sid, ok=False, recoverable=True, error=msg, t_container=t_container))
            continue
        t_container = time.time() - t_c0
        if proc_c.returncode != 0:
            err_tail = "\n".join((proc_c.stderr or "").strip().splitlines()[-8:])
            msg = f"container exit={proc_c.returncode}: {err_tail}"
            print(f"[{sid}] FATAL: {msg}", flush=True)
            rows.append(dict(sid=sid, ok=False, recoverable=True, error=msg, t_container=t_container))
            continue
        if not os.path.isfile(container_out):
            msg = "container reported success but produced no output file"
            print(f"[{sid}] FATAL: {msg}", flush=True)
            rows.append(dict(sid=sid, ok=False, recoverable=True, error=msg, t_container=t_container))
            continue

        cmd_ref = [
            "apptainer", "exec", "--nv",
            "--bind", f"{ref_script_dir}:{ref_script_dir}",
            "--bind", f"{FOMO_ROOT}:{FOMO_ROOT}",
            args.sif, "python", ref_script_abs,
            "--t2", t2_path, "--output", ref_out,
        ]
        print(f"[{sid}]  $ {' '.join(cmd_ref)}", flush=True)
        t_r0 = time.time()
        try:
            proc_r = subprocess.run(cmd_ref, capture_output=True, text=True,
                                    timeout=args.budget_sec * 3)
        except subprocess.TimeoutExpired:
            t_reference = time.time() - t_r0
            msg = f"reference TIMEOUT (>{args.budget_sec * 3:.0f}s)"
            print(f"[{sid}] FATAL: {msg}", flush=True)
            rows.append(dict(sid=sid, ok=False, recoverable=True, error=msg,
                             t_container=t_container, t_reference=t_reference))
            continue
        t_reference = time.time() - t_r0
        if proc_r.returncode != 0 or not os.path.isfile(ref_out):
            err_tail = "\n".join((proc_r.stderr or "").strip().splitlines()[-8:])
            msg = f"reference exit={proc_r.returncode}, out_exists={os.path.isfile(ref_out)}: {err_tail}"
            print(f"[{sid}] FATAL: {msg}", flush=True)
            rows.append(dict(sid=sid, ok=False, recoverable=True, error=msg,
                             t_container=t_container, t_reference=t_reference))
            continue

        # -------- coarse layer: per-class Dice + whole-volume agreement on the two masks -------
        mask_container = np.asarray(nib.load(container_out).dataobj).astype(np.uint8)
        mask_reference = np.asarray(nib.load(ref_out).dataobj).astype(np.uint8)
        if mask_container.shape != mask_reference.shape:
            msg = f"mask shape mismatch container={mask_container.shape} reference={mask_reference.shape}"
            print(f"[{sid}] FATAL: {msg}", flush=True)
            rows.append(dict(sid=sid, ok=False, recoverable=True, error=msg,
                             t_container=t_container, t_reference=t_reference))
            continue

        dice_by_class = {cls: dice_per_class(mask_container, mask_reference, cls) for cls in CLASSES}
        agreement = agreement_fraction(mask_container, mask_reference)

        # -------- primary/sensitive layer: per-voxel max_abs_logit_delta on the .mean_logits.npy
        # side-cars (never the whole-volume-mean .logit_stats.json summary) --------------------
        container_stats_path, container_npy_path = _side_car_paths(container_out)
        ref_stats_path, ref_npy_path = _side_car_paths(ref_out)
        side_car_missing = [p for p in (container_npy_path, ref_npy_path) if not os.path.isfile(p)]
        if side_car_missing:
            msg = f"missing .mean_logits.npy side-car(s): {side_car_missing}"
            print(f"[{sid}] FATAL: {msg}", flush=True)
            rows.append(dict(sid=sid, ok=False, recoverable=True, error=msg,
                             t_container=t_container, t_reference=t_reference))
            continue

        logits_container = np.load(container_npy_path)
        logits_reference = np.load(ref_npy_path)
        try:
            logit_delta = max_abs_logit_delta(logits_container, logits_reference)
        except AssertionError as exc:
            msg = f"logit array shape mismatch: {exc}"
            print(f"[{sid}] FATAL: {msg}", flush=True)
            rows.append(dict(sid=sid, ok=False, recoverable=True, error=msg,
                             t_container=t_container, t_reference=t_reference))
            for p in (container_npy_path, ref_npy_path):
                if os.path.isfile(p):
                    os.remove(p)
            continue

        # cheap human-readable cross-check only -- read and logged, NEVER gated on.
        container_logit_stats = json.load(open(container_stats_path)) if os.path.isfile(container_stats_path) else None
        reference_logit_stats = json.load(open(ref_stats_path)) if os.path.isfile(ref_stats_path) else None

        # Bound peak /scratch usage to one subject's pair (~2.2 GB) at a time -- delete
        # IMMEDIATELY after this subject's delta is computed, never deferred to the end of the run.
        for p in (container_npy_path, ref_npy_path):
            if os.path.isfile(p):
                os.remove(p)

        recoverable_fail = []
        for cls in CLASSES:
            fg_container = int((mask_container == cls).sum())
            fg_reference = int((mask_reference == cls).sum())
            if gt_counts.get(cls, 0) > 0 and (fg_container == 0 or fg_reference == 0):
                recoverable_fail.append(
                    f"class {cls} ({CLASSES[cls]}) has real GT foreground but zero fg on "
                    f"container={fg_container} reference={fg_reference}"
                )

        passed, reasons = row_pass(
            dice_by_class, agreement, logit_delta, t_container,
            tol=args.logit_tol, dice_min=args.dice_min, agreement_min=args.agreement_min,
            budget=args.budget_sec,
        )
        reasons = reasons + recoverable_fail
        passed = passed and not recoverable_fail

        rows.append(dict(
            sid=sid, ok=True, recoverable=True, gt_foreground_counts=gt_counts,
            dice_per_class=dice_by_class, agreement_fraction=agreement,
            max_abs_logit_delta=logit_delta, logit_tol=args.logit_tol,
            logit_delta_margin=args.logit_tol - logit_delta,
            container_logit_stats=container_logit_stats, reference_logit_stats=reference_logit_stats,
            t_container=t_container, t_reference=t_reference,
            row_pass=passed, row_fail_reasons=reasons,
        ))
        print(f"[{sid}] dice={dice_by_class} agreement={agreement:.6f} "
              f"max_abs_logit_delta={logit_delta:.6f} (tol={args.logit_tol}) "
              f"t_container={t_container:.2f}s "
              f"row={'PASS' if passed else 'FAIL: ' + '; '.join(reasons)}", flush=True)

    n_ok = sum(1 for r in rows if r.get("ok"))
    all_resolved = (n_ok == len(selected))
    no_row_failures = all(r.get("row_pass", False) for r in rows if r.get("ok"))

    worst_dice_per_class = {}
    for cls in CLASSES:
        vals = [r["dice_per_class"][cls] for r in rows if r.get("ok") and cls in r.get("dice_per_class", {})]
        worst_dice_per_class[cls] = min(vals) if vals else None
    agreements = [r["agreement_fraction"] for r in rows if r.get("ok")]
    worst_agreement_fraction = min(agreements) if agreements else None
    logit_deltas = [r["max_abs_logit_delta"] for r in rows if r.get("ok")]
    worst_max_abs_logit_delta = max(logit_deltas) if logit_deltas else None
    timings = [r["t_container"] for r in rows if r.get("ok")]
    worst_timing_sec = max(timings) if timings else None

    verdict = "PASS" if (all_resolved and no_row_failures and bool(rows)) else "FAIL"

    print("\n" + "=" * 90, flush=True)
    print(f"subjects selected: {len(selected)}   resolved cleanly: {n_ok}", flush=True)
    print(f"worst dice per class: {worst_dice_per_class}   (gate >= {args.dice_min})", flush=True)
    print(f"worst agreement_fraction: {worst_agreement_fraction}   (gate >= {args.agreement_min})", flush=True)
    print(f"worst max_abs_logit_delta: {worst_max_abs_logit_delta}   (gate <= {args.logit_tol})", flush=True)
    print(f"worst container wall time: {worst_timing_sec}   (gate < {args.budget_sec:.0f}s)", flush=True)
    print(f"VERDICT: {verdict}", flush=True)
    print("=" * 90, flush=True)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(dict(
            verdict=verdict, dice_min=args.dice_min, agreement_min=args.agreement_min,
            logit_tol=args.logit_tol, budget_sec=args.budget_sec,
            subjects=selected, n_resolved=n_ok,
            worst_dice_per_class=worst_dice_per_class,
            worst_agreement_fraction=worst_agreement_fraction,
            worst_max_abs_logit_delta=worst_max_abs_logit_delta,
            worst_timing_sec=worst_timing_sec,
            rows=rows,
        ), fh, indent=2)
    print(f"wrote {args.out}", flush=True)

    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
