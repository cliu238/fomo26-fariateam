#!/usr/bin/env python3
"""probe_sweep.py — an earlier task, Task 2 (work item D): the deciding experiment.

THE SHAPE OF THIS EXPERIMENT, AND WHY. The organizers' probe (`fomo-lp pipeline/lp_fomo.py`)
runs on PRECOMPUTED `.npy` embeddings: `IdentityEncoder` reshapes a flat (B, D) vector to
(B, D, 1, 1, 1) so the LP module's AdaptiveAvgPool3d is a no-op, and `embedding_dataset.py`
states "No image transforms are applied — embeddings are already final features." There is no
encoder forward and no augmentation inside the probe. Consequence, and it is the single most
important design fact here: **an arm is implemented by writing a DIFFERENT embedding
directory**, which is exactly how a container-side affine transform would manifest in
deployment. We are not hacking the probe; we are changing the container's output and
re-running their code, unmodified, 40 times.

WHAT IS AND IS NOT TOUCHED. `lp_fomo.py` is byte-identical before and after (sha256 recorded
by the SLURM wrapper). The ONLY file written inside the clone is `pipeline/config.py` — the
file the organizers shipped with three `# PLEASE SPECIFY` comments and empty values. Filling
that in is using the tool as intended; editing `lp_fomo.py` would not be.

NO L2 ARM. There is deliberately no l2 code path anywhere in this driver: `buckeye-fomo26`
shipped an arm literally named `full/992/l2` and scored their best AUROC 0.605 at macro-F1
exactly 0.167 — the pinned-argmax signature this investigation is about.

THE RULE IS APPLIED BY MACHINE, AND THE MACHINE IS MUTATION-TESTED. `--apply-rule` runs the
pre-registered decision rule programmatically and emits `verdict_labels.yaml`; the verdict
document must embed that file byte-for-byte, so the completion gate cannot be satisfied by
prose that merely quotes the rule. `--selftest` proves the rule implementation itself on eight
synthetic cases covering every branch, and then runs six deliberately-broken variants of the
SAME pure function (as cfg flags, not edited copies) and fails unless every one is caught.

`from scipy import stats` is at module top level with NO try/except, deliberately. The
cluster's bare `python3` has no scipy; a statistical helper that failed closed on a missing
scipy once made an analyzer return `p=None` and recommend abandoning T2 — on the one
intervention it had just confirmed. Run with $R/fomo_env/bin/python or crash on import.

Modes:
    --selftest     transforms + 8 rule cases + 6 mutants   (must run first; writes selftest_result.json)
    (default)      build the surrogate cohort, write 40 arm dirs, run 40 lp_fomo cells
    --apply-rule   read the results + conditioning stats, emit verdict_labels.yaml
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from scipy import stats   # module top level, NO try/except — see the docstring.

R = os.environ.get("FOMO_ROOT", "/scratch/<cluster-user>/cliu238/fomo26")
T67 = os.path.join(R, "t67cond")
LP_ROOT = os.path.join(T67, "fomo-lp")
METRICS_ROOT = os.path.join(T67, "fomo-metrics")
PY = os.path.join(R, "fomo_env", "bin", "python")

# ── WHY A SEPARATE asparagus FOR THE PROBE (discovered at contact with the cluster) ──────
# `lp_fomo.py`'s LinearProbeModuleWithScores.test_step calls `self.get_features(x)`, but the
# asparagus editable-installed into $R/fomo_env is our fork at 3a3aef05, which still has the
# PRIVATE `_get_features`. Upstream renamed it in `e538fd8` (2026-05-29, "remove silly
# 'hidden' methods"); fomo-lp was published 2026-06-12, i.e. against the renamed API. Run
# against our fork, all 40 cells die in trainer.test with
#     AttributeError: 'LinearProbeModuleWithScores' object has no attribute 'get_features'
#
# The fix is NOT to edit lp_fomo.py (forbidden, and it is the artifact under test) but to give
# the probe the asparagus it was written against: upstream at 8807249, which is upstream main
# as of fomo-lp's own HEAD date. `git diff e538fd8 8807249 -- linear_probe_module.py` is EMPTY,
# so this is exactly the module fomo-lp targets. That commit is a pure API-exposure refactor:
# `nn.Linear` + `normal_(std=0.01)` + zero bias, SGD(momentum=0.9, weight_decay=0),
# CosineAnnealingLR, the 13-LR sweep and best-head-by-val-macro-AUROC are all byte-identical
# to our fork's. The recipe the plan verified is preserved.
#
# It is applied via PYTHONPATH precedence ONLY. The editable install registers `_EditableFinder`
# by APPENDING to sys.meta_path, i.e. after PathFinder, so a PYTHONPATH entry wins — verified
# on cpu partition (job 2027801): asparagus.__file__ resolves under asparagus_lp. $R/fomo_env
# is therefore NOT modified and concurrently running T2 jobs still import our fork. Zero blast
# radius, and no `pip install` into a shared venv.
#
# CONFOUND NOTE, for the verdict: this asparagus is identical across ALL 40 cells, so it cannot
# confound the transform comparison — the arms still differ in exactly one variable. It can only
# move the absolute operating point, which the pre-registration already bars from transferring.
ASPARAGUS_LP = os.path.join(T67, "asparagus_lp")
ASPARAGUS_LP_COMMIT = "88072493e24506f7be1a8a12db803b1bd3fa54f6"

# ── PER-ARM OUTPUT ROOT ───────────────────────────────────────
# This driver performs SIX destructive, t67cond-rooted writes, and every one of them
# targets a recorded output of the pre-registered an earlier task experiment that produced
# the centring transform SHIPPED in the Methods T6+7 container:
#     ARM_DIRS       shutil.rmtree at run_cell(), then rewritten          (40 dirs)
#     LP_RUNS        40 lp_fomo output cells
#     CSV_PATH       mode "w" in build_surrogate()
#     RESULTS        mode "w" at the end of sweep()
#     LABELS         mode "w" in apply_rule() — the ONLY writer, and the SLURM wrapper
#                    always invokes --apply-rule, so this write is guaranteed
#     SELFTEST_JSON  mode "w" in selftest()
# Running a NON-v3 arm with these left at their v3 paths overwrites all six in place
# while every other check still reports PASS. T67_SWEEP_ROOT redirects exactly those
# six and nothing else.
#
# READ-ONLY, PINNED TO THE v3 TREE — deliberately NOT re-rooted:
#     LP_ROOT (fomo-lp) · METRICS_ROOT (fomo-metrics) · ASPARAGUS_LP (asparagus_lp)
# They are shared tooling clones that exist only under t67cond; re-rooting them makes
# the wrapper's input-existence gate fail with exit 86.
#
# READ-ONLY, SEPARATELY OVERRIDABLE:
#     T67_EMB          the embedding directory (default $T67_SWEEP_ROOT/emb), so a
#                      re-rooted arm can point at its own embeddings.
#     T67_COND_STATS   conditioning_stats.json. Its default is the LITERAL v3 path,
#                      NOT $T67_SWEEP_ROOT/conditioning_stats.json: apply_rule() die()s
#                      when this file is missing and reads ["bf16_cost"] from it, so a
#                      re-rooted-but-unstaged default would kill every re-rooted run
#                      after the 40-cell sweep had already been paid for. Each arm
#                      should still set it explicitly to its OWN stats file — using the
#                      v3 bf16 cost for a non-v3 verdict is a silent arm mismatch.
#
# Every default below is EXACTLY the constant it replaces, so an invocation with none
# of the three variables set resolves byte-identically to the pre-2026-08-16 script.
SWEEP_ROOT = os.environ.get("T67_SWEEP_ROOT", T67)

EMB = os.environ.get("T67_EMB", os.path.join(SWEEP_ROOT, "emb"))
ARM_DIRS = os.path.join(SWEEP_ROOT, "emb_arms")
LP_RUNS = os.path.join(SWEEP_ROOT, "lp_runs")
CSV_PATH = os.path.join(SWEEP_ROOT, "surrogate_subjects.csv")
RESULTS = os.path.join(SWEEP_ROOT, "probe_sweep_results.json")
LABELS = os.path.join(SWEEP_ROOT, "verdict_labels.yaml")
SELFTEST_JSON = os.path.join(SWEEP_ROOT, "selftest_result.json")
COND_STATS = os.environ.get("T67_COND_STATS", os.path.join(T67, "conditioning_stats.json"))

T3_LABELS = os.path.join(R, "task_raw/Task_3/Task_3/Task_3/labels")

TRANSFORMS = ("raw", "centred", "centred_std", "whiten_shrunk")
DTYPES = ("bf16", "fp32")
SEEDS = (42, 43, 44, 45, 46)          # 42 is the organizers' own default
N_TRAIN, N_VAL, N_TEST = 40, 10, 50
SHRINK_ALPHA = 0.1                    # structural, not a tuning knob: D=320 > n_train~314

# T6's hidden operating point, for the regime check.
T6_MACRO_F1, T6_AUROC = 0.358, 0.627

# Pre-registered thresholds. Named constants so the mutants below flip behaviour rather than
# text, and so the criterion the bf16 clause consumes is unambiguous.
AUROC_VETO = -0.005
DF1_MIN = 0.02
BF16_COST_BAR = 0.10


def die(msg: str, code: int = 1):
    print(f"FATAL: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


# ════════════════════════════ the pre-registered rule ════════════════════════════
# Factored into PURE functions so the mutation test provably exercises the shipping code
# path: a mutant is a cfg flag on this same function, never an edited copy.

DEFAULT_CFG = {
    "require_all_seeds_positive": True,   # criterion (i)
    "auroc_veto": True,                   # criterion (ii) + HARM's first disjunct
    "df1_deadband": True,                 # criterion (iii)
    "harm_all_negative": True,            # HARM's second disjunct
    "bf16_conjunction": True,             # bf16: AND (not OR)
    "bf16_use_perdim_ratio": False,       # bf16: read bf16_cost_fraction, NOT perdim_ratio
}


def classify(paired: dict, cfg: dict = None) -> str:
    """WIN / NULL / HARM for one transform x dtype cell, per the PRE-REGISTERED rule:

      WIN  iff (i) dF1 > 0 in ALL 5 seeds AND (ii) mean dAUROC >= -0.005 AND (iii) mean dF1 >= +0.02
      HARM iff mean dAUROC < -0.005 OR dF1 < 0 in ALL 5 seeds
      NULL otherwise
    """
    cfg = DEFAULT_CFG if cfg is None else cfg
    mean_df1 = float(paired["mean_dF1"])
    mean_dauroc = float(paired["mean_dAUROC"])
    all_pos = bool(paired["all_seeds_positive"])
    all_neg = bool(paired["all_seeds_negative"])

    harm = (mean_dauroc < AUROC_VETO) if cfg["auroc_veto"] else False
    if cfg["harm_all_negative"]:
        harm = harm or all_neg
    if harm:
        return "HARM"

    cond_i = all_pos if cfg["require_all_seeds_positive"] else (mean_df1 > 0)
    cond_ii = (mean_dauroc >= AUROC_VETO) if cfg["auroc_veto"] else True
    cond_iii = (mean_df1 >= DF1_MIN) if cfg["df1_deadband"] else True
    return "WIN" if (cond_i and cond_ii and cond_iii) else "NULL"


def classify_bf16(bf16_block: dict, cost: dict, cfg: dict = None) -> bool:
    """bf16 is a defect iff fp32-raw beats bf16-raw on macro-F1 in ALL 5 seeds
    AND bf16_cost_fraction >= 0.10. BOTH halves required.

    The statistic is `bf16_cost_fraction` and ONLY that. `perdim_ratio` is a different
    scale; pre-registering the name is the point."""
    cfg = DEFAULT_CFG if cfg is None else cfg
    first = bool(bf16_block["fp32_beats_bf16_all_seeds"])
    stat = float(cost["perdim_ratio"] if cfg["bf16_use_perdim_ratio"] else cost["bf16_cost_fraction"])
    second = stat >= BF16_COST_BAR
    return bool(first and second) if cfg["bf16_conjunction"] else bool(first or second)


# ════════════════════════════════ the transforms ═════════════════════════════════

def fit_transform(name: str, X_train: np.ndarray):
    """Fit affine constants on the TRAIN SPLIT ONLY. Returns an apply(X)->X callable.

    FIREWALL: these constants are a deployment-faithful stand-in for "disjoint from the
    scored subjects". They are NOT shippable — anything baked into a container must be
    re-derived label-free from a sanctioned cohort first."""
    if name == "raw":
        return lambda X: X
    mu = X_train.mean(axis=0)
    if name == "centred":
        return lambda X: X - mu
    if name == "centred_std":
        sd = np.maximum(X_train.std(axis=0, ddof=1), 1e-8)
        return lambda X: (X - mu) / sd
    if name == "whiten_shrunk":
        C = np.cov(X_train - mu, rowvar=False)
        d = C.shape[0]
        Cs = (1.0 - SHRINK_ALPHA) * C + SHRINK_ALPHA * (np.trace(C) / d) * np.eye(d)
        w, V = np.linalg.eigh(Cs)
        if not (w > 0).all():
            die(f"whiten_shrunk: shrunk covariance has non-positive eigenvalues (min={w.min():.6g})")
        W = V @ np.diag(w ** -0.5) @ V.T
        return lambda X: (X - mu) @ W
    die(f"unknown transform {name!r}")


def assert_asparagus_lp():
    """Gate (able to fail): the probe MUST resolve asparagus to the pinned upstream clone with
    the public `get_features`, not to $R/fomo_env's editable fork. If PYTHONPATH precedence ever
    stops winning over the editable meta-path finder, every cell would die inside trainer.test
    with an AttributeError — this turns that into one loud failure before any cell runs."""
    import asparagus   # noqa: PLC0415
    from asparagus.modules.lightning_modules.linear_probe_module import LinearProbeModule  # noqa: PLC0415,E501
    if not os.path.realpath(asparagus.__file__).startswith(os.path.realpath(ASPARAGUS_LP)):
        die(f"asparagus resolved to {asparagus.__file__}, expected a path under {ASPARAGUS_LP}. "
            "PYTHONPATH precedence over the editable install has stopped working.")
    if not hasattr(LinearProbeModule, "get_features"):
        die("LinearProbeModule has no public get_features — wrong asparagus for fomo-lp")


def offset_ratio(X: np.ndarray) -> float:
    mu = X.mean(axis=0)
    r = float(np.linalg.norm(X - mu, axis=1).mean())
    return float(np.linalg.norm(mu) / r) if r > 0 else float("inf")


# ═══════════════════════════════ surrogate cohort ════════════════════════════════

def build_surrogate() -> dict:
    """494 Task_3 subjects -> balanced age tertiles age_lo / age_mid / age_hi."""
    ages = {}
    for d in sorted(os.listdir(T3_LABELS)):
        p = os.path.join(T3_LABELS, d, "ses-01", "labels.txt")
        if not os.path.isfile(p):
            continue
        raw = open(p).read().strip()
        try:
            ages["t3_" + d] = float(raw)
        except ValueError:
            die(f"age label for {d} does not parse as a float: {raw!r}")
    if len(ages) != 494:
        die(f"expected 494 Task_3 ages, parsed {len(ages)}")

    for ptid in ages:
        for dt in DTYPES:
            f = os.path.join(EMB, dt, ptid + ".npy")
            if not os.path.isfile(f):
                die(f"no {dt} embedding for {ptid} ({f})")

    ordered = sorted(ages.items(), key=lambda kv: (kv[1], kv[0]))
    sizes = [165, 165, 164]
    assert sum(sizes) == len(ordered)
    names = ["age_lo", "age_mid", "age_hi"]
    cohort = {}
    idx = 0
    cuts = []
    for name, n in zip(names, sizes):
        chunk = ordered[idx:idx + n]
        for ptid, _ in chunk:
            cohort[ptid] = name
        if idx + n < len(ordered):
            cuts.append((float(chunk[-1][1]), float(ordered[idx + n][1])))
        idx += n

    with open(CSV_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ptid", "selected_cohort", "feature1", "feature2"])
        for ptid, age in ordered:
            w.writerow([ptid, cohort[ptid], f"{age:g}", ""])

    info = {
        "n": len(ordered),
        "csv": CSV_PATH,
        "cohort_sizes": {n: sum(1 for v in cohort.values() if v == n) for n in names},
        "tertile_cut_points": [{"below": a, "above": b} for a, b in cuts],
        "age_min": float(ordered[0][1]),
        "age_max": float(ordered[-1][1]),
    }
    print(f"[surrogate] {json.dumps(info, indent=2)}")
    return info


def reproduce_split(seed: int) -> dict:
    """Reproduce lp_fomo's split EXACTLY as run_lp_fomo does, so the affine constants can be
    fitted on the train split only. Verified against predictions.json after every run.

    All three paths are inserted HERE rather than inherited from the SLURM wrapper's
    environment: `pipeline.lp_fomo` imports `pipeline.fairness_report` (-> fomo_challenge_metrics)
    and `asparagus...LinearProbeModule` at module top level, so the driver process needs all of
    them on sys.path — not just the subprocesses it spawns. Depending on the wrapper's
    `export PYTHONPATH` would make this script silently unrunnable on its own."""
    for p in (ASPARAGUS_LP, METRICS_ROOT, LP_ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)
    assert_asparagus_lp()
    from pipeline.lp_fomo import _stratified_split   # noqa: PLC0415

    with open(CSV_PATH) as f:
        rows = list(csv.DictReader(f))
    ptids = [r["ptid"] for r in rows]
    cohorts = [r["selected_cohort"] for r in rows]
    feature1 = {r["ptid"]: r.get("feature1", "") for r in rows}

    class_to_idx = {c: i for i, c in enumerate(sorted(set(cohorts)))}
    by_cohort = collections.defaultdict(list)
    for ptid, c in zip(ptids, cohorts):
        by_cohort[c].append({"ptid": ptid, "feature1": feature1[ptid]})

    tr, va, te = [], [], []
    for c in sorted(class_to_idx):
        a, b, d = _stratified_split(by_cohort[c], N_TRAIN, N_VAL, N_TEST, seed)
        tr += [r["ptid"] for r in a]
        va += [r["ptid"] for r in b]
        te += [r["ptid"] for r in d]
    return {"train": tr, "val": va, "test": te}


# ═══════════════════════════════════ the sweep ═══════════════════════════════════

def load_matrix(dtype: str, ptids: list) -> np.ndarray:
    return np.stack([np.load(os.path.join(EMB, dtype, p + ".npy")).astype(np.float64) for p in ptids])


def run_cell(transform: str, dtype: str, seed: int, ptids: list, X: np.ndarray,
             split: dict) -> dict:
    cell = f"{dtype}__{transform}__seed{seed}"
    arm_dir = os.path.join(ARM_DIRS, cell)
    out_dir = os.path.join(LP_RUNS, cell)
    if os.path.isdir(arm_dir):
        shutil.rmtree(arm_dir)
    os.makedirs(arm_dir, exist_ok=True)

    index = {p: i for i, p in enumerate(ptids)}
    apply_fn = fit_transform(transform, X[[index[p] for p in split["train"]]])
    Z = apply_fn(X)
    if not np.isfinite(Z).all():
        die(f"{cell}: transformed embeddings contain non-finite values")
    for p, z in zip(ptids, Z):
        np.save(os.path.join(arm_dir, p + ".npy"), z.astype(np.float32))

    env = dict(os.environ)
    # asparagus_lp FIRST so it shadows $R/fomo_env's editable fork (see the module header).
    env["PYTHONPATH"] = os.pathsep.join([ASPARAGUS_LP, METRICS_ROOT])
    cmd = [PY, "-m", "pipeline.lp_fomo",
           "--embeddings-dir", arm_dir, "--csv", CSV_PATH, "--output-dir", out_dir,
           "--n-train", str(N_TRAIN), "--n-val", str(N_VAL), "--n-test", str(N_TEST),
           "--seed", str(seed)]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=LP_ROOT, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-4000:], file=sys.stderr)
        print(proc.stderr[-4000:], file=sys.stderr)
        die(f"{cell}: lp_fomo returncode={proc.returncode}")

    rep_p = os.path.join(out_dir, "eval_report.json")
    pred_p = os.path.join(out_dir, "predictions.json")
    for f in (rep_p, pred_p):
        if not os.path.isfile(f) or os.path.getsize(f) == 0:
            die(f"{cell}: {f} missing or empty despite returncode 0")

    rep = json.load(open(rep_p))
    preds = json.load(open(pred_p))
    # on_test_epoch_end writes these three to disk even though run_lp_fomo pops them from
    # its in-memory copy; they are not subjects.
    for k in ("metrics", "best_head", "best_head_lr"):
        preds.pop(k, None)

    if set(preds) != set(split["test"]):
        die(f"{cell}: split reproduction MISMATCH — predictions.json holds "
            f"{len(preds)} keys, our predicted test set holds {len(split['test'])}; "
            f"symmetric difference {len(set(preds) ^ set(split['test']))}. The affine "
            f"constants would have leaked; refusing to record this run.")

    overall = rep.get("overall", {})
    for name in ("ovr_f1", "ovr_auroc"):
        v = overall.get(name)
        if not isinstance(v, float):
            die(f"{cell}: overall.{name} is {v!r} (type {type(v).__name__}), not a float. "
                f"build_fairness_report stores 'unavailable: ...' as a STRING on a metric "
                f"exception — that is a FAILURE, not a recorded value.")

    hist = collections.Counter(int(v["prediction"]) for v in preds.values())
    row = {
        "transform": transform, "dtype": dtype, "seed": seed,
        "ovr_f1": float(overall["ovr_f1"]),
        "ovr_auroc": float(overall["ovr_auroc"]),
        "n_classes_predicted": int(len({int(v["prediction"]) for v in preds.values()})),
        "pred_histogram": {str(k): int(hist[k]) for k in sorted(hist)},
        "best_lr": (float(rep["best_lr"]) if rep.get("best_lr") is not None else None),
        "n_train": int(rep["n_train"]), "n_val": int(rep["n_val"]), "n_test": int(rep["n_test"]),
        "offset_ratio": offset_ratio(Z),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  {cell:<34} F1={row['ovr_f1']:.4f} AUROC={row['ovr_auroc']:.4f} "
          f"cls={row['n_classes_predicted']} lr={row['best_lr']} "
          f"ratio={row['offset_ratio']:.3f} ({row['elapsed_s']:.0f}s)", flush=True)
    return row


def sweep():
    if not os.path.isfile(SELFTEST_JSON):
        die("selftest_result.json missing — run --selftest before the sweep")
    st = json.load(open(SELFTEST_JSON))
    if st.get("mutants_killed") != "6/6" or st.get("cases_passed") != 8:
        die(f"selftest did not pass: {st}")

    surrogate = build_surrogate()
    with open(CSV_PATH) as f:
        ptids = [r["ptid"] for r in csv.DictReader(f)]

    mats = {dt: load_matrix(dt, ptids) for dt in DTYPES}
    splits = {s: reproduce_split(s) for s in SEEDS}
    for s, sp in splits.items():
        print(f"[split seed={s}] train={len(sp['train'])} val={len(sp['val'])} test={len(sp['test'])}")

    os.makedirs(LP_RUNS, exist_ok=True)
    cells = []
    for dt in DTYPES:
        for tf in TRANSFORMS:
            for s in SEEDS:
                cells.append(run_cell(tf, dt, s, ptids, mats[dt], splits[s]))

    by = {(c["transform"], c["dtype"], c["seed"]): c for c in cells}

    paired = {}
    for tf in TRANSFORMS:
        if tf == "raw":
            continue
        for dt in DTYPES:
            df1 = [by[(tf, dt, s)]["ovr_f1"] - by[("raw", dt, s)]["ovr_f1"] for s in SEEDS]
            dau = [by[(tf, dt, s)]["ovr_auroc"] - by[("raw", dt, s)]["ovr_auroc"] for s in SEEDS]
            t = stats.ttest_rel([by[(tf, dt, s)]["ovr_f1"] for s in SEEDS],
                                [by[("raw", dt, s)]["ovr_f1"] for s in SEEDS])
            paired[f"{tf}__{dt}"] = {
                "dF1_per_seed": [float(x) for x in df1],
                "mean_dF1": float(np.mean(df1)), "sd_dF1": float(np.std(df1, ddof=1)),
                "min_dF1": float(np.min(df1)), "max_dF1": float(np.max(df1)),
                "all_seeds_positive": bool(all(x > 0 for x in df1)),
                "all_seeds_negative": bool(all(x < 0 for x in df1)),
                "dAUROC_per_seed": [float(x) for x in dau],
                "mean_dAUROC": float(np.mean(dau)), "sd_dAUROC": float(np.std(dau, ddof=1)),
                "ttest_p": float(t.pvalue),
            }

    bf16_vs_fp32 = {}
    for tf in TRANSFORMS:
        d = [by[(tf, "fp32", s)]["ovr_f1"] - by[(tf, "bf16", s)]["ovr_f1"] for s in SEEDS]
        bf16_vs_fp32[tf] = {
            "dF1_per_seed": [float(x) for x in d],
            "mean_dF1": float(np.mean(d)),
            "fp32_beats_bf16_all_seeds": bool(all(x > 0 for x in d)),
        }

    def modal(vals):
        c = collections.Counter(vals)
        top = max(c.values())
        return int(max(v for v in c if c[v] == top))

    raw_op = {}
    for dt in DTYPES:
        f1 = [by[("raw", dt, s)]["ovr_f1"] for s in SEEDS]
        au = [by[("raw", dt, s)]["ovr_auroc"] for s in SEEDS]
        nc = [by[("raw", dt, s)]["n_classes_predicted"] for s in SEEDS]
        raw_op[dt] = {
            "macro_f1": float(np.mean(f1)), "macro_f1_per_seed": [float(x) for x in f1],
            "macro_f1_sd": float(np.std(f1, ddof=1)),
            "ovr_auroc": float(np.mean(au)), "ovr_auroc_per_seed": [float(x) for x in au],
            "ovr_auroc_sd": float(np.std(au, ddof=1)),
            "n_classes_predicted": modal(nc), "n_classes_predicted_per_seed": nc,
        }

    out = {
        "schema": "t67cond/probe_sweep/v1",
        "quick_id": "260806-wfv",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "surrogate": surrogate,
        "lp_fomo_sha256": hashlib.sha256(
            open(os.path.join(LP_ROOT, "pipeline", "lp_fomo.py"), "rb").read()).hexdigest(),
        "asparagus_for_probe": {
            "path": ASPARAGUS_LP, "commit": ASPARAGUS_LP_COMMIT,
            "why": "lp_fomo.py calls the PUBLIC LinearProbeModule.get_features, renamed upstream "
                   "in e538fd8 (2026-05-29); $R/fomo_env's editable fork (3a3aef05) still has the "
                   "private _get_features, so all 40 cells would die in trainer.test. 8807249 is "
                   "upstream main at fomo-lp's own HEAD date and its linear_probe_module.py is "
                   "byte-identical to e538fd8's. Applied via PYTHONPATH precedence only — "
                   "$R/fomo_env is unmodified.",
            "confound_note": "identical across all 40 cells, so it cannot confound the transform "
                             "comparison; it can only move the absolute operating point, which "
                             "the pre-registration already bars from transferring to T6.",
        },
        "mutants_killed": st["mutants_killed"],
        "selftest": st,
        "split_sizes": {str(s): {k: len(v) for k, v in splits[s].items()} for s in SEEDS},
        "cells": cells,
        "paired": paired,
        "bf16_vs_fp32": bf16_vs_fp32,
        "raw_operating_point": raw_op,
    }
    with open(RESULTS, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"\n=== SWEEP OK: {len(cells)} cells -> {RESULTS} ===")


# ══════════════════════════════════ --apply-rule ═════════════════════════════════

def _y(s: str) -> str:
    return '"' + str(s).replace('"', '\\"') + '"'


def apply_rule(prereg_void: bool):
    if not os.path.isfile(RESULTS):
        die(f"{RESULTS} missing — run the sweep first")
    if not os.path.isfile(COND_STATS):
        die(f"{COND_STATS} missing — run conditioning_stats.py first")
    raw_bytes = open(RESULTS, "rb").read()
    d = json.loads(raw_bytes)
    cost = json.load(open(COND_STATS))["bf16_cost"]

    cells = []
    for tf in ("centred", "centred_std", "whiten_shrunk"):
        for dt in DTYPES:
            blk = d["paired"][f"{tf}__{dt}"]
            cells.append({
                "transform": tf, "dtype": dt, "label": classify(blk),
                "mean_dF1": blk["mean_dF1"], "mean_dAUROC": blk["mean_dAUROC"],
                "all_seeds_positive": blk["all_seeds_positive"],
                "tier": "primary" if (tf == "centred" and dt == "bf16") else "secondary",
            })
    primary = next(c for c in cells if c["tier"] == "primary")
    defect = classify_bf16(d["bf16_vs_fp32"]["raw"], cost)

    op = d["raw_operating_point"]
    f1s = op["bf16"]["macro_f1_per_seed"] + op["fp32"]["macro_f1_per_seed"]
    aus = op["bf16"]["ovr_auroc_per_seed"] + op["fp32"]["ovr_auroc_per_seed"]
    brackets = bool(min(f1s) <= T6_MACRO_F1 <= max(f1s) and min(aus) <= T6_AUROC <= max(aus))

    L = []
    L.append("verdict:")
    L.append("  primary: {transform: %s, dtype: %s, label: %s}"
             % (_y(primary["transform"]), _y(primary["dtype"]), _y(primary["label"])))
    L.append("  cells:")
    for c in cells:
        L.append("    - {transform: %s, dtype: %s, label: %s, mean_dF1: %.6f, "
                 "mean_dAUROC: %.6f, all_seeds_positive: %s, tier: %s}"
                 % (_y(c["transform"]), _y(c["dtype"]), _y(c["label"]), c["mean_dF1"],
                    c["mean_dAUROC"], "true" if c["all_seeds_positive"] else "false",
                    _y(c["tier"])))
    L.append("  bf16_defect: %s" % ("true" if defect else "false"))
    L.append("  bf16_cost_fraction: %.6f" % cost["bf16_cost_fraction"])
    L.append("  bf16_perdim_ratio_not_a_criterion: %.6f" % cost["perdim_ratio"])
    L.append("  raw_operating_point:")
    for dt in DTYPES:
        L.append("    - {dtype: %s, macro_f1: %.6f, ovr_auroc: %.6f, n_classes_predicted: %d}"
                 % (_y(dt), op[dt]["macro_f1"], op[dt]["ovr_auroc"], op[dt]["n_classes_predicted"]))
    L.append("  brackets_t6_operating_point: %s" % ("true" if brackets else "false"))
    L.append("  brackets_definition: %s" % _y(
        "true iff T6's hidden point (macro-F1 %.3f / OvR AUROC %.3f) lies inside the range "
        "spanned by the raw arm's per-seed values pooled over both dtypes, on BOTH metrics"
        % (T6_MACRO_F1, T6_AUROC)))
    L.append("  prereg_void: %s" % ("true" if prereg_void else "false"))
    L.append("  source_sha256: %s" % _y(hashlib.sha256(raw_bytes).hexdigest()))
    text = "\n".join(L) + "\n"
    with open(LABELS, "w") as f:
        f.write(text)

    import yaml   # noqa: PLC0415 — read-back verification only
    y = yaml.safe_load(text)["verdict"]
    for c in y["cells"] + [y["primary"]]:
        if not isinstance(c["label"], str):
            die(f"label {c['label']!r} did not round-trip as a str — bare NULL is YAML null")
    for k in ("bf16_defect", "brackets_t6_operating_point", "prereg_void"):
        if not isinstance(y[k], bool):
            die(f"{k} did not round-trip as a bool")
    print(text)
    print(f"=== APPLY-RULE OK -> {LABELS} ===")


# ═══════════════════════════════════ --selftest ══════════════════════════════════

def _blk(df1, dau):
    return {"dF1_per_seed": df1, "mean_dF1": float(np.mean(df1)),
            "mean_dAUROC": float(np.mean(dau)),
            "all_seeds_positive": all(x > 0 for x in df1),
            "all_seeds_negative": all(x < 0 for x in df1)}


# Eight cases. EVERY branch of the rule is exercised by at least one: a case set that leaves
# a branch untested cannot detect an implementation missing that branch.
RULE_CASES = [
    (1, "all 5 positive, mean +0.05, dAUROC 0.0", "label",
     _blk([0.04, 0.05, 0.05, 0.06, 0.05], [0.0] * 5), None, "WIN"),
    (2, "all 5 positive, mean +0.05, dAUROC -0.02", "label",
     _blk([0.04, 0.05, 0.05, 0.06, 0.05], [-0.02] * 5), None, "HARM"),
    # mean dF1 is deliberately >= 0.02 here, so mutant 6 (all-seeds -> mean>0) is detectable.
    (3, "signs mixed, mean +0.022, dAUROC 0.0", "label",
     _blk([0.05, -0.04, 0.06, -0.03, 0.07], [0.0] * 5), None, "NULL"),
    (4, "all 5 positive, mean +0.012 (dead band), dAUROC 0.0", "label",
     _blk([0.010, 0.011, 0.012, 0.013, 0.014], [0.0] * 5), None, "NULL"),
    (5, "all 5 negative, dAUROC 0.0", "label",
     _blk([-0.04, -0.05, -0.05, -0.06, -0.05], [0.0] * 5), None, "HARM"),
    (6, "fp32 beats bf16 in 5/5, cost_fraction 0.30 (perdim 0.03)", "bf16",
     {"fp32_beats_bf16_all_seeds": True},
     {"bf16_cost_fraction": 0.30, "perdim_ratio": 0.03}, True),
    (7, "fp32 beats bf16 in 4/5, cost_fraction 0.30 (perdim 0.03)", "bf16",
     {"fp32_beats_bf16_all_seeds": False},
     {"bf16_cost_fraction": 0.30, "perdim_ratio": 0.03}, False),
    (8, "fp32 beats bf16 in 5/5, cost_fraction 0.03 (perdim 0.30)", "bf16",
     {"fp32_beats_bf16_all_seeds": True},
     {"bf16_cost_fraction": 0.03, "perdim_ratio": 0.30}, False),
]

MUTANTS = [
    ("m1 criterion (iii) removed", {"df1_deadband": False}),
    ("m2 HARM's second disjunct removed", {"harm_all_negative": False}),
    ("m3 criterion (ii) removed", {"auroc_veto": False}),
    ("m4 bf16 AND replaced by OR", {"bf16_conjunction": False}),
    ("m5 bf16 reads perdim_ratio, not bf16_cost_fraction", {"bf16_use_perdim_ratio": True}),
    ("m6 all-5-seeds test replaced by mean dF1 > 0", {"require_all_seeds_positive": False}),
]


def evaluate_cases(cfg):
    """Return the list of case numbers whose expected result is violated under cfg."""
    bad = []
    for num, _desc, kind, a, b, expected in RULE_CASES:
        got = classify(a, cfg) if kind == "label" else classify_bf16(a, b, cfg)
        if got != expected:
            bad.append(num)
    return bad


def selftest():
    print("=== selftest (a): transforms ===")
    rng = np.random.default_rng(0)
    n, D = 50, 320                                  # D > n on purpose: rank-deficient cov
    X = rng.normal(0, 0.05, size=(n, D)) + 3.09     # planted constant offset
    r0 = offset_ratio(X)
    Xc = fit_transform("centred", X)(X)
    r1 = offset_ratio(Xc)
    print(f"  planted-offset ratio {r0:.2f} -> centred {r1:.3e}")
    if not (r0 > 10):
        die(f"selftest: the planted offset is not large ({r0})")
    if not (r1 < 1e-8):
        die(f"selftest: centred did not drive offset_ratio to ~0 ({r1})")
    Xw = fit_transform("whiten_shrunk", X)(X)
    if not np.isfinite(Xw).all():
        die("selftest: whiten_shrunk produced non-finite values at D > n")
    Xs = fit_transform("centred_std", X)(X)
    if not np.isfinite(Xs).all():
        die("selftest: centred_std produced non-finite values")
    print(f"  whiten_shrunk finite at D={D} > n={n}: OK")

    print("=== selftest (b): the rule on 8 known cases ===")
    bad = evaluate_cases(DEFAULT_CFG)
    for num, desc, kind, a, b, expected in RULE_CASES:
        got = classify(a, DEFAULT_CFG) if kind == "label" else classify_bf16(a, b, DEFAULT_CFG)
        print(f"  case {num}: {desc:<58} expected={str(expected):<5} got={str(got):<5} "
              f"{'OK' if num not in bad else 'FAIL'}")
    if bad:
        die(f"selftest: the rule implementation FAILS cases {bad}")

    print("=== selftest (c): mutation test — 6 deliberately-broken variants ===")
    killed = 0
    for name, patch in MUTANTS:
        cfg = dict(DEFAULT_CFG)
        cfg.update(patch)
        caught = evaluate_cases(cfg)
        if caught:
            killed += 1
            print(f"  KILLED   {name:<52} caught by case(s) {caught}")
        else:
            print(f"  SURVIVED {name:<52} !!! no case detects this")
    print(f"  {killed}/{len(MUTANTS)} mutants killed")
    if killed != len(MUTANTS):
        die("selftest: a mutant SURVIVED — the case set cannot detect that break")

    res = {"cases_passed": len(RULE_CASES), "mutants_killed": f"{killed}/{len(MUTANTS)}",
           "mutant_names": [m[0] for m in MUTANTS],
           "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(SELFTEST_JSON, "w") as f:
        json.dump(res, f, indent=2, sort_keys=True)
    print(f"\n=== SELFTEST OK -> {SELFTEST_JSON} ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--apply-rule", action="store_true")
    ap.add_argument("--prereg-void", choices=("true", "false"), default="false")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.apply_rule:
        apply_rule(a.prereg_void == "true")
    else:
        sweep()


if __name__ == "__main__":
    main()
