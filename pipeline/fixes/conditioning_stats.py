#!/usr/bin/env python3
"""conditioning_stats.py — an earlier task, Task 1 (work items B and C).

B. Conditioning statistics for FOUR arms — {t3_494, pooled_542} x {bf16, fp32}.
C. The bf16 quantisation cost, expressed as a fraction of usable across-subject signal.

WHY FOUR ARMS AND NOT ONE POOLED NUMBER. The leading hypothesis rests on an n=5 measurement
(`offset_ratio = 73.6x`) taken on Task_3 T1 scans. Two different objections could explain it
away and they need different controls:
  * "n was too small"          -> `t3_494` is the SAME-SOURCE scale-up: same cohort, same
                                  modality, n 5 -> 494. If the ratio survives here, small-n
                                  is not the explanation.
  * "the source was too homogeneous" -> `pooled_542` adds the 48 Task_5 subjects, a different
                                  cohort and acquisition. If the ratio drops only here, the
                                  offset is partly a within-cohort artefact.
They answer different questions and are reported separately. NEVER conflate them.

WHY `bf16_cost_fraction` IS NAMED. The pre-registered rule's bf16 clause consumes EXACTLY
    bf16_cost_fraction = mean_i ||bf16_i - fp32_i||_2 / mean_radius(fp32)
and nothing else. A second, superficially similar statistic is also reported —
`perdim_ratio = mean|delta| / mean per-dim across-subject sd` — because it is the intuitive
one to reach for and it lives on a DIFFERENT SCALE. Naming the criterion in advance is the
whole point of pre-registering it; `perdim_ratio` is explicitly NOT a criterion.

NON-VACUITY (exit 88). If bf16 and fp32 came out identical, the entire bf16 half of the
question would be empty while every other gate still passed. `mean_d > 0` and
`bf16_cost_fraction > 0` are asserted so that cannot happen silently.

Imports are at module top level with NO try/except, deliberately: the cluster's bare
`python3` has no numpy and no scipy, and a statistical helper that degrades quietly on a
missing dependency once made an analyzer return a null verdict recommending that T2 be
abandoned. Run this with $R/fomo_env/bin/python or it must crash on import.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

R = os.environ.get("FOMO_ROOT", "/scratch/<cluster-user>/cliu238/fomo26")
# ── STEM-TAGGED I/O ──────────────────────────────────────────
# All three default to EXACTLY the v3 constants, so an unset-env run is byte-identical
# to today. They MUST be redirected whenever the embeddings being summarised came from a
# non-v3 stem: $R/t67cond/emb/ and $R/t67cond/conditioning_stats.{json,txt} are evidence
# for the ALREADY-SUBMITTED v3 Methods T6+7 container. Reading the v3 emb dir while
# summarising a different stem would also silently report the wrong arm's numbers.
EMB = os.environ.get("T67_OUT_DIR", os.path.join(R, "t67cond", "emb"))
OUT_JSON = os.environ.get("T67_COND_JSON", os.path.join(R, "t67cond", "conditioning_stats.json"))
OUT_TXT = os.environ.get("T67_COND_TXT", os.path.join(R, "t67cond", "conditioning_stats.txt"))

ARM_LABELS = {
    "t3_494": "same-source scale-up control: isolates 'n was too small' "
              "(the n=5 measurement was Task_3 T1, same cohort and modality)",
    "pooled_542": "heterogeneity probe: Task_3 (494) + Task_5 (48), a different cohort and "
                  "acquisition — separately probes 'the source was too homogeneous'",
}


def die(code: int, msg: str):
    print(f"FATAL[{code}]: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def load_arm(dtype: str) -> tuple:
    d = os.path.join(EMB, dtype)
    if not os.path.isdir(d):
        die(88, f"missing embedding dir {d}")
    ptids = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".npy"))
    X = np.stack([np.load(os.path.join(d, p + ".npy")).astype(np.float64) for p in ptids])
    return ptids, X


def quantiles(v: np.ndarray) -> dict:
    return {
        "min": float(np.min(v)),
        "p25": float(np.percentile(v, 25)),
        "median": float(np.median(v)),
        "p75": float(np.percentile(v, 75)),
        "max": float(np.max(v)),
    }


def conditioning(X: np.ndarray) -> dict:
    """X: (n, D) float64. All statistics are across-subject."""
    n, D = X.shape
    mu = X.mean(axis=0)
    centred = X - mu
    radii = np.linalg.norm(centred, axis=1)
    mean_radius = float(radii.mean())
    norm_mu = float(np.linalg.norm(mu))

    # Across-subject variance spectrum of the CENTRED matrix.
    sv = np.linalg.svd(centred, compute_uv=False)
    var = sv ** 2
    tot = float(var.sum())

    def share(k):
        return float(var[:k].sum() / tot) if tot > 0 else float("nan")

    return {
        "n": int(n),
        "dim": int(D),
        "norm_mean_vector": norm_mu,
        "mean_radius": mean_radius,
        "offset_ratio": (norm_mu / mean_radius) if mean_radius > 0 else float("inf"),
        "per_dim_mean": quantiles(mu),
        "per_dim_sd_across_subjects": quantiles(X.std(axis=0, ddof=1)),
        "frac_entries_nonneg": float((X >= 0).mean()),
        "variance_spectrum": {
            "top1_share": share(1),
            "top10_share": share(10),
            "top32_share": share(32),
        },
    }


def main():
    t0 = time.time()
    ptids_bf, Xbf = load_arm("bf16")
    ptids_fp, Xfp = load_arm("fp32")
    if ptids_bf != ptids_fp:
        die(88, "bf16 and fp32 arms hold different ptid sets")
    ptids = ptids_bf
    if len(ptids) != 542:
        die(88, f"expected 542 subjects, found {len(ptids)}")

    t3_mask = np.array([p.startswith("t3_") for p in ptids])
    if int(t3_mask.sum()) != 494:
        die(88, f"expected 494 Task_3 subjects, found {int(t3_mask.sum())}")

    out = {
        "schema": "t67cond/conditioning_stats/v1",
        "quick_id": "260806-wfv",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arm_labels": ARM_LABELS,
        "note": "t3_494 and pooled_542 answer DIFFERENT questions (small-n vs homogeneity) "
                "and must never be conflated.",
    }

    for cohort, mask in (("t3_494", t3_mask), ("pooled_542", np.ones(len(ptids), bool))):
        for dtype, X in (("bf16", Xbf), ("fp32", Xfp)):
            out[f"{cohort}__{dtype}"] = conditioning(X[mask])
            out[f"{cohort}__{dtype}"]["cohort_role"] = ARM_LABELS[cohort]

    # ── C: bf16 quantisation cost ───────────────────────────────────────────────
    delta = Xbf - Xfp
    d_i = np.linalg.norm(delta, axis=1)
    mean_radius_fp32 = out["pooled_542__fp32"]["mean_radius"]
    perdim_sd_fp32 = float(Xfp.std(axis=0, ddof=1).mean())
    cost = {
        "definition": "d_i = ||bf16_i - fp32_i||_2 over all 542 subjects; "
                      "bf16_cost_fraction = mean_d / mean_radius(fp32, pooled_542)",
        "n": int(len(d_i)),
        "mean_d": float(d_i.mean()),
        "median_d": float(np.median(d_i)),
        "max_d": float(d_i.max()),
        "mean_radius_fp32_pooled_542": mean_radius_fp32,
        "bf16_cost_fraction": float(d_i.mean() / mean_radius_fp32),
        "perdim_ratio": float(np.abs(delta).mean() / perdim_sd_fp32),
        "perdim_ratio_note": "REPORTED BUT NOT A CRITERION. The pre-registered bf16 clause "
                             "consumes bf16_cost_fraction ONLY. perdim_ratio lives on a "
                             "different scale and naming the criterion in advance is the "
                             "whole point of pre-registering it.",
        "mean_abs_delta": float(np.abs(delta).mean()),
        "mean_perdim_sd_fp32": perdim_sd_fp32,
    }
    out["bf16_cost"] = cost

    # non-vacuity: the bf16 half of the question must not be empty
    if not (cost["mean_d"] > 0):
        die(88, "mean_d == 0 — bf16 and fp32 produced identical embeddings, so the bf16 half "
                "of the question is vacuous and every other gate would still have passed")
    if not (cost["bf16_cost_fraction"] > 0):
        die(88, f"bf16_cost_fraction = {cost['bf16_cost_fraction']} is not > 0")

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)

    lines = [
        "conditioning_stats — quick task 260806-wfv",
        f"generated {out['generated_utc']}   n_subjects=542 (494 Task_3 + 48 Task_5)",
        "",
        f"{'arm':<20}{'n':>5}{'||mean||':>12}{'radius':>12}{'ratio':>10}"
        f"{'nonneg':>9}{'top1':>8}{'top10':>8}{'top32':>8}",
    ]
    for cohort in ("t3_494", "pooled_542"):
        for dtype in ("bf16", "fp32"):
            s = out[f"{cohort}__{dtype}"]
            lines.append(
                f"{cohort + '__' + dtype:<20}{s['n']:>5}{s['norm_mean_vector']:>12.4f}"
                f"{s['mean_radius']:>12.4f}{s['offset_ratio']:>10.2f}"
                f"{s['frac_entries_nonneg']:>9.4f}"
                f"{s['variance_spectrum']['top1_share']:>8.4f}"
                f"{s['variance_spectrum']['top10_share']:>8.4f}"
                f"{s['variance_spectrum']['top32_share']:>8.4f}"
            )
    lines += [
        "",
        "role of each cohort (they are NOT interchangeable):",
        f"  t3_494     — {ARM_LABELS['t3_494']}",
        f"  pooled_542 — {ARM_LABELS['pooled_542']}",
        "",
        "bf16 quantisation cost (C):",
        f"  mean_d               = {cost['mean_d']:.6f}",
        f"  median_d             = {cost['median_d']:.6f}",
        f"  max_d                = {cost['max_d']:.6f}",
        f"  mean_radius(fp32)    = {cost['mean_radius_fp32_pooled_542']:.6f}",
        f"  bf16_cost_fraction   = {cost['bf16_cost_fraction']:.6f}   <-- the ONLY statistic the "
        "pre-registered bf16 clause consumes (bar: >= 0.10)",
        f"  perdim_ratio         = {cost['perdim_ratio']:.6f}   <-- reported, NOT a criterion",
    ]
    with open(OUT_TXT, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\n=== CONDITIONING OK in {time.time()-t0:.1f}s -> {OUT_JSON} ===")


if __name__ == "__main__":
    main()
