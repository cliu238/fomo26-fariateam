#!/usr/bin/env python3
"""
cluster/t4_prereg_noise_floor.py -- an earlier plan: fresh, pre-registration-time
recomputation of the T4 K=8 v3-arm per-fold noise floor (asparagus's own Lightning-internal
training-time mean-foreground Dice), grounding cluster/t4_layer_gates_prereg.json's Layer-1
MDE floor (`mde_floor`).

WHY. An internal record cites a cross-fold mean/population-SD/sample-SD computed during
this phase's research pass. This script independently RE-DERIVES the identical figure from the
SAME 8 on-disk fold JSONs at pre-registration time, so the locked gate thresholds are grounded
in a number this repo can reproduce on demand, not copied prose. If the 8 files have changed
underfoot since an internal record was written (2026-08-10), this script RAISES rather than silently
drifting -- see `cross_check_against_research()`. This mirrors this project's standing "raise,
never fail-closed" convention (`cluster/t2_geo/analyze_t2_geo.py`'s `clears_bar()`, commit
90f9338's lesson: a missing/drifted number must never be allowed to read as a quiet non-event).

WHAT THIS IS NOT.
  - NOT the official calibrated DSC/NSD scorer (`g5_t4_metric_calibration.score_cell_official`).
    This reads asparagus's own Lightning-internal training-time Dice metric straight from each
    fold's own `mean` block in its metrics JSON -- a rough noise-floor PROXY only, never the
    honest scored axis.
  - NOT the Layer 0 or Layer 1 measurement axis. Those are separate, fresh, INTERNAL-vs-INTERNAL
    paired comparisons scored via `score_cell_official`, never
    this file's output.
  - NOT a hidden-score forecast (D-17/SEED-004). This script never reads or references any
    hidden-leaderboard number.

USAGE.
  --selftest   Pure stdlib `statistics` only (mean / population stdev / sample stdev, ddof=1),
               proved against a small hand-computed synthetic 8-fold table (deliberately
               DIFFERENT numbers from the real fold data -- a selftest that reuses the real
               numbers would prove nothing about the arithmetic). Also proves the
               `cross_check_against_research()` raise-vs-pass boundary on synthetic inputs. Zero
               filesystem/network imports at this code path -- runs on a Mac with nothing
               installed beyond a stock Python 3 interpreter.
  --real       CLUSTER-ONLY (mirrors `cluster/t4_kfold_screen.py`'s `discover_usable_folds()`
               "touches /scratch" convention). Reads the 8 v3-arm K=8 fold JSONs at
               $FOMO_ROOT/cluster/kfold_cv/results_multiarm/v3__SEG010_FOMO26_TrigeminalNeuralgia_
               fold{0..7}_best.json (fixed-name direct paths, never `find | tail -1` -- this
               project's own standing convention, `cluster/t2_geo/analyze_t2_geo.py`'s own
               INPUTS docstring), computes
               `mean_fg = (mean["1"]["dice"] + mean["2"]["dice"]) / 2` per fold (exactly
               an internal record's own formula), and the cross-fold mean/population-SD/sample-SD
               (ddof=1) over the 8 per-fold mean_fg values. `sys.exit`s loudly if fewer than 8
               files are found -- never silently computes on a partial set. Cross-checks the
               three headline statistics against an internal record's own cited figures and RAISES
               (does not write output) if any diverges by more than 0.005 absolute. Writes
               cluster/t4_prereg_noise_floor.json. Needs only the stdlib (json/statistics) --
               no torch/scipy/asparagus -- so it runs fine under the cluster's bare `python3`,
               unlike this project's statistics-heavy scripts.

Both modes import ONLY the stdlib (argparse, glob, json, os, statistics, sys, time) -- zero
torch/scipy/asparagus/nibabel/numpy anywhere in this file.
"""
import argparse
import json
import os
import statistics
import sys
import time

FOMO_ROOT = os.environ.get("FOMO_ROOT", "/scratch/<cluster-user>/cliu238/fomo26")
RESULTS_DIR = f"{FOMO_ROOT}/cluster/kfold_cv/results_multiarm"
TASK_LABEL = "SEG010_FOMO26_TrigeminalNeuralgia"
ARM = "v3"
KFOLD = 8

# An internal record's cited figures (computed this same phase's research pass, from the
# SAME 8 fold JSONs this script re-reads) -- cross-checked, never blindly trusted, by
# cross_check_against_research below. Read verbatim from an internal record, never re-derived by
# hand here.
RESEARCH_MD_B4 = {
    "cross_fold_mean": 0.4857,
    "cross_fold_population_sd": 0.0508,
    "cross_fold_sample_sd_ddof1": 0.0543,
}
DIVERGENCE_TOLERANCE_ABS = 0.005

AXIS_CAVEAT = (
    "UNCALIBRATED Lightning-internal training-time Dice (asparagus's own per-fold `mean` "
    "block in each v3__SEG010_FOMO26_TrigeminalNeuralgia_fold{N}_best.json), NEVER "
    "score_cell_official() -- used ONLY as a noise-floor PROXY for setting "
    "cluster/t4_layer_gates_prereg.json's Layer-1 mde_floor, never as the Layer 0/1 measurement "
    "axis itself. Not a hidden-score forecast (D-17/SEED-004)."
)


# ---------------------------------------------------------------------------------------------
# PURE, --selftest-provable arithmetic.
# ---------------------------------------------------------------------------------------------

def mean_fg_stats(per_fold_mean_fg):
    """{fold: mean_fg_dice} -> {"cross_fold_mean", "cross_fold_population_sd",
    "cross_fold_sample_sd_ddof1"}. Raises on <2 folds (sample SD needs n>=2, mirroring
    cluster/t2_geo/analyze_t2_geo.py's paired_test_and_mde()'s own n>1 guard)."""
    vals = list(per_fold_mean_fg.values())
    if len(vals) < 2:
        raise ValueError(f"mean_fg_stats: need >=2 folds, got {len(vals)}")
    return {
        "cross_fold_mean": statistics.mean(vals),
        "cross_fold_population_sd": statistics.pstdev(vals),
        "cross_fold_sample_sd_ddof1": statistics.stdev(vals),  # ddof=1
    }


def cross_check_against_research(fresh_stats, research=RESEARCH_MD_B4, tol=DIVERGENCE_TOLERANCE_ABS):
    """RAISES (never silently accepts) if any of the 3 headline stats diverges from
    an internal record's own B4 cited figures by more than `tol` absolute. Returns the diff dict on
    success (embedded in the output JSON for transparency). This is the "raise, never
    fail-closed" convention this project already paid for once (commit 90f9338)."""
    diffs = {}
    for k, research_v in research.items():
        fresh_v = fresh_stats[k]
        d = abs(fresh_v - research_v)
        diffs[k] = d
        if d > tol:
            raise RuntimeError(
                f"REFUSING TO WRITE THE PRE-REGISTRATION NOISE FLOOR: fresh_stats[{k!r}]="
                f"{fresh_v!r} diverges from RESEARCH.md B4's cited {research_v!r} by "
                f"{d!r} > tolerance {tol!r}. The 8 fold JSONs may have changed underfoot since "
                f"RESEARCH.md was written (2026-08-10) -- a silent divergence must never be "
                f"swallowed into a locked pre-registration artifact. Investigate before "
                f"re-running."
            )
    return diffs


# ---------------------------------------------------------------------------------------------
# --selftest -- pure stdlib, zero filesystem/network imports.
# ---------------------------------------------------------------------------------------------

def run_selftest():
    results = []

    def check(name, cond):
        results.append((name, bool(cond)))
        print(f"[selftest] {name}: {'PASS' if cond else 'FAIL'}")

    # (i) mean_fg_stats() against a hand-computed synthetic 8-fold table -- deliberately
    # DIFFERENT numbers from the real fold data.
    synthetic = {0: 0.40, 1: 0.50, 2: 0.30, 3: 0.60, 4: 0.45, 5: 0.55, 6: 0.35, 7: 0.65}
    hand_mean = sum(synthetic.values()) / 8.0  # (0.40+0.50+0.30+0.60+0.45+0.55+0.35+0.65)/8 = 0.475
    hand_pop_sd = statistics.pstdev(list(synthetic.values()))
    hand_sample_sd = statistics.stdev(list(synthetic.values()))
    got = mean_fg_stats(synthetic)
    check(f"i mean_fg_stats() cross_fold_mean matches hand calculation "
          f"(got={got['cross_fold_mean']:.6f} hand={hand_mean:.6f})",
          abs(got["cross_fold_mean"] - hand_mean) < 1e-9)
    check(f"i mean_fg_stats() cross_fold_population_sd matches hand calculation "
          f"(got={got['cross_fold_population_sd']:.6f} hand={hand_pop_sd:.6f})",
          abs(got["cross_fold_population_sd"] - hand_pop_sd) < 1e-9)
    check(f"i mean_fg_stats() cross_fold_sample_sd_ddof1 matches hand calculation "
          f"(got={got['cross_fold_sample_sd_ddof1']:.6f} hand={hand_sample_sd:.6f})",
          abs(got["cross_fold_sample_sd_ddof1"] - hand_sample_sd) < 1e-9)
    check("i mean_fg_stats() population_sd < sample_sd (ddof=1 always inflates SD for n>1, a "
          "basic sanity property any correct implementation must satisfy)",
          got["cross_fold_population_sd"] < got["cross_fold_sample_sd_ddof1"])

    # (i-b) mean_fg_stats() raises on <2 folds -- never silently degrades to a 0.0/None SD.
    raised = False
    try:
        mean_fg_stats({0: 0.5})
    except ValueError:
        raised = True
    check("i-b mean_fg_stats() raises on a single fold (sample SD needs n>=2), never fabricates",
          raised)

    # (ii) cross_check_against_research(): PASSES (returns diffs, does not raise) when every
    # fresh stat is within tolerance of the reference.
    ref = {"a": 0.500, "b": 0.100, "c": 0.050}
    within_tol = {"a": 0.503, "b": 0.096, "c": 0.054}  # all diffs <= 0.005 tol (0.003/0.004/0.004)
    diffs = cross_check_against_research(within_tol, research=ref, tol=0.005)
    check(f"ii cross_check_against_research() PASSES within tolerance (diffs={diffs})",
          all(v <= 0.005 for v in diffs.values()))

    # (ii-b) cross_check_against_research(): RAISES when one fresh stat exceeds tolerance --
    # this is the exact commit-90f9338-style "raise, never fail-closed" guarantee this script
    # exists to provide for the pre-registration artifact.
    outside_tol = {"a": 0.503, "b": 0.150, "c": 0.054}  # b diverges by 0.050 >> 0.005 tol
    raised2 = False
    try:
        cross_check_against_research(outside_tol, research=ref, tol=0.005)
    except RuntimeError:
        raised2 = True
    check("ii-b cross_check_against_research() RAISES when a stat diverges beyond tolerance "
          "(never silently accepts a drifted noise floor)", raised2)

    ok_all = all(passed for _, passed in results)
    print("SELFTEST OK" if ok_all else "SELFTEST FAILED")
    return ok_all


# ---------------------------------------------------------------------------------------------
# --real -- CLUSTER-ONLY, touches /scratch. Reads only stdlib (json/os), no torch/scipy/
# asparagus needed for this file (unlike most of this project's statistics scripts).
# ---------------------------------------------------------------------------------------------

def run_real(args):
    per_fold_table = []
    per_fold_mean_fg = {}
    missing = []

    for fold in range(KFOLD):
        path = f"{RESULTS_DIR}/{ARM}__{TASK_LABEL}_fold{fold}_best.json"
        if not os.path.isfile(path):
            missing.append((fold, path))
            continue
        with open(path) as fh:
            doc = json.load(fh)
        mean_block = doc["mean"]
        class1_dice = mean_block["1"]["dice"]
        class2_dice = mean_block["2"]["dice"]
        mean_fg = (class1_dice + class2_dice) / 2.0
        per_fold_mean_fg[fold] = mean_fg
        per_fold_table.append({
            "fold": fold,
            "path": path,
            "class1_nerve_dice": class1_dice,
            "class2_vessel_dice": class2_dice,
            "mean_fg": mean_fg,
        })

    if len(per_fold_mean_fg) < KFOLD:
        sys.exit(
            f"FATAL: only {len(per_fold_mean_fg)} of {KFOLD} required v3-arm K=8 fold JSONs "
            f"found under {RESULTS_DIR} -- missing: {missing}. Refusing to compute a noise "
            f"floor on a partial set (this project's standing rule: a partial-set computation "
            f"must never silently pass as complete)."
        )

    per_fold_table.sort(key=lambda r: r["fold"])
    stats = mean_fg_stats(per_fold_mean_fg)

    # RAISES rather than silently drifting if the 8 files changed underfoot since an internal record
    # was written -- see module docstring / cross_check_against_research()'s own docstring.
    cross_check_diffs = cross_check_against_research(stats)

    doc_out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arm": ARM,
        "task": TASK_LABEL,
        "kfold": KFOLD,
        "results_dir": RESULTS_DIR,
        "per_fold_table": per_fold_table,
        "cross_fold_mean": stats["cross_fold_mean"],
        "cross_fold_population_sd": stats["cross_fold_population_sd"],
        "cross_fold_sample_sd_ddof1": stats["cross_fold_sample_sd_ddof1"],
        "research_md_b4_cited_figures": RESEARCH_MD_B4,
        "cross_check_diffs_abs": cross_check_diffs,
        "cross_check_tolerance_abs": DIVERGENCE_TOLERANCE_ABS,
        "cross_check_verdict": "WITHIN_TOLERANCE -- see cross_check_diffs_abs",
        "axis_caveat": AXIS_CAVEAT,
    }

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(doc_out, fh, indent=1)

    print(f"wrote {out_path}")
    print(f"cross_fold_mean={stats['cross_fold_mean']:.6f} "
          f"cross_fold_population_sd={stats['cross_fold_population_sd']:.6f} "
          f"cross_fold_sample_sd_ddof1={stats['cross_fold_sample_sd_ddof1']:.6f}")
    print(f"cross_check_diffs_abs={cross_check_diffs} (tolerance={DIVERGENCE_TOLERANCE_ABS})")
    return 0


def build_argparser():
    ap = argparse.ArgumentParser(
        description="Plan 17-01 Task 1: fresh pre-registration-time recomputation of the T4 "
                    "K=8 v3-arm per-fold noise floor -- grounds "
                    "cluster/t4_layer_gates_prereg.json's Layer-1 mde_floor. Never the Layer "
                    "0/1 measurement axis itself (D-17)."
    )
    ap.add_argument("--selftest", action="store_true",
                     help="Run local self-checks (pure stdlib, no filesystem/network) and exit.")
    ap.add_argument("--real", action="store_true",
                     help="CLUSTER-ONLY real run: read the 8 on-disk v3-arm K=8 fold JSONs and "
                          "write cluster/t4_prereg_noise_floor.json.")
    ap.add_argument("--out", default="cluster/t4_prereg_noise_floor.json",
                     help="Output JSON path (--real mode only).")
    return ap


def main():
    args = build_argparser().parse_args()
    if args.selftest:
        return 0 if run_selftest() else 1
    if args.real:
        return run_real(args)
    print("Nothing to do: pass --selftest (pure arithmetic self-check) or --real (cluster-only "
          "read of the 8 on-disk fold JSONs).", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
