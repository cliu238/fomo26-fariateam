#!/usr/bin/env python3
"""
aggregate_kfold_multiarm.py — comprehensive multi-arm k-fold CV encoder
comparison. For EACH official task (T1/T2/T4/T5) and
EACH candidate arm, pools the K-fold outputs → per-arm pooled AUROC (cls) /
pooled fg-Dice (seg) over the FULL official set, plus per-fold metrics for a
Welch test vs v3. Emits one leaderboard per task (arms sorted best→worst).

INPUTS (globbed):  cluster/kfold_cv/results_multiarm/<ARM>__<TASK>_fold<F>_{probs,best}.json
OUTPUT:            cluster/kfold_cv/kfold_multiarm_results.txt

EVAL-ONLY: v3=89708 stem + 7 .sif untouched; no fold head submitted.
"""
import glob
import json
import math
import os
import re
import statistics

FOMO_ROOT = "/scratch/<cluster-user>/cliu238/fomo26"
RESULTS_DIR = os.path.join(FOMO_ROOT, "cluster/kfold_cv/results_multiarm")
OUT = os.path.join(FOMO_ROOT, "cluster/kfold_cv/kfold_multiarm_results.txt")
REFERENCE = "v3"

CLS_TASKS = ["CLS002_FOMO26_Infarct", "CLS003_FOMO26_Polymicrogyria"]
SEG_TASKS = {"SEG009_FOMO26_Meningioma": ["1"],
             "SEG010_FOMO26_TrigeminalNeuralgia": ["1", "2"]}
TASK_LABEL = {"CLS002_FOMO26_Infarct": "T1 infarct (cls)",
              "CLS003_FOMO26_Polymicrogyria": "T5 polymicrogyria (cls)",
              "SEG009_FOMO26_Meningioma": "T2 meningioma (seg)",
              "SEG010_FOMO26_TrigeminalNeuralgia": "T4 trigeminal (seg)"}


def roc_auc(y_true, y_score):
    try:
        from sklearn.metrics import roc_auc_score
        if len(set(y_true)) < 2:
            return None
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return None


def mean_sd(vals):
    vals = [v for v in vals if v is not None]
    n = len(vals)
    if n == 0:
        return None, None, 0
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    return m, sd, n


def welch(m1, s1, n1, m2, s2, n2):
    if None in (m1, m2) or n1 < 2 or n2 < 2:
        return None, None
    se = math.sqrt((s1 * s1) / n1 + (s2 * s2) / n2)
    if se == 0:
        return float("nan"), None
    t = (m1 - m2) / se
    num = ((s1 * s1) / n1 + (s2 * s2) / n2) ** 2
    den = (s1 * s1 / n1) ** 2 / (n1 - 1) + (s2 * s2 / n2) ** 2 / (n2 - 1)
    dof = num / den if den > 0 else float("nan")
    p = None
    try:
        from scipy import stats
        p = float(2.0 * stats.t.sf(abs(t), dof))
    except Exception:
        p = None
    return t, p


def parse_name(path):
    """<ARM>__<TASK>_fold<F>_{probs,best}.json -> (arm, task, fold)."""
    base = os.path.basename(path)
    m = re.match(r"^([A-Za-z0-9]+)__(.+)_fold(\d+)_(probs|best)\.json$", base)
    if not m:
        return None
    return m.group(1), m.group(2), int(m.group(3))


def collect_cls(task):
    """arm -> {pooled_auroc, fold_aurocs[], n, n_pos, n_neg}."""
    per_arm = {}
    for p in glob.glob(os.path.join(RESULTS_DIR, f"*__{task}_fold*_probs.json")):
        parsed = parse_name(p)
        if not parsed:
            continue
        arm, _t, fold = parsed
        try:
            data = json.load(open(p))
        except Exception:
            continue
        subs = data.get("per_subject", [])
        yt = [int(e["label"]) for e in subs if "label" in e and "prob_class1" in e]
        ys = [float(e["prob_class1"]) for e in subs if "label" in e and "prob_class1" in e]
        d = per_arm.setdefault(arm, {"yt": [], "ys": [], "fold_aurocs": [], "folds": set()})
        d["yt"] += yt
        d["ys"] += ys
        d["folds"].add(fold)
        fa = roc_auc(yt, ys)
        if fa is not None:
            d["fold_aurocs"].append(fa)
    out = {}
    for arm, d in per_arm.items():
        pooled = roc_auc(d["yt"], d["ys"])
        m, sd, n = mean_sd(d["fold_aurocs"])
        out[arm] = {"pooled": pooled, "fold_mean": m, "fold_sd": sd, "n_folds": n,
                    "n": len(d["yt"]), "n_folds_seen": len(d["folds"])}
    return out


def collect_seg(task, fg):
    """arm -> {pooled_dice, fold_dices[], n_subjects}."""
    per_arm = {}
    for p in glob.glob(os.path.join(RESULTS_DIR, f"*__{task}_fold*_best.json")):
        parsed = parse_name(p)
        if not parsed:
            continue
        arm, _t, fold = parsed
        try:
            data = json.load(open(p))
        except Exception:
            continue
        fold_vals = []
        for key, val in data.items():
            if key == "mean" or not isinstance(val, dict):
                continue
            for c in fg:
                if c in val and isinstance(val[c], dict) and "dice" in val[c]:
                    fold_vals.append(float(val[c]["dice"]))
        d = per_arm.setdefault(arm, {"all": [], "fold_means": [], "folds": set()})
        d["all"] += fold_vals
        d["folds"].add(fold)
        if fold_vals:
            d["fold_means"].append(statistics.mean(fold_vals))
    out = {}
    for arm, d in per_arm.items():
        pooled = statistics.mean(d["all"]) if d["all"] else None
        m, sd, n = mean_sd(d["fold_means"])
        out[arm] = {"pooled": pooled, "fold_mean": m, "fold_sd": sd, "n_folds": n,
                    "n": len(d["all"]), "n_folds_seen": len(d["folds"])}
    return out


def emit_task(task, kind, stats, lines):
    lines.append("-" * 92)
    metric = "AUROC" if kind == "cls" else "fg-Dice"
    lines.append(f"TASK {TASK_LABEL.get(task, task)}  [{task}] — pooled {metric}, arms sorted best→worst")
    lines.append("-" * 92)
    if not stats:
        lines.append("  NO DATA (no arm produced fold outputs yet)")
        lines.append("")
        return
    ref = stats.get(REFERENCE)
    # higher is better for both AUROC and Dice
    order = sorted(stats.keys(), key=lambda a: (stats[a]["pooled"] is None,
                   -(stats[a]["pooled"] if stats[a]["pooled"] is not None else -1)))
    hdr = f"  {'arm':<12} {'pooled':>8} {'foldμ':>7} {'foldσ':>7} {'#fold':>5} {'poolN':>6} {'Δvs_v3':>8} {'Welch_t':>8} {'p':>8}"
    lines.append(hdr)
    for arm in order:
        s = stats[arm]
        pooled = "--" if s["pooled"] is None else f"{s['pooled']:.4f}"
        fm = "--" if s["fold_mean"] is None else f"{s['fold_mean']:.3f}"
        fs = "--" if s["fold_sd"] is None else f"{s['fold_sd']:.3f}"
        dvs = t_s = p_s = "ref" if arm == REFERENCE else "--"
        if arm != REFERENCE and ref and ref["pooled"] is not None and s["pooled"] is not None:
            dvs = f"{s['pooled'] - ref['pooled']:+.4f}"
            t, p = welch(s["fold_mean"], s["fold_sd"], s["n_folds"],
                         ref["fold_mean"], ref["fold_sd"], ref["n_folds"])
            t_s = "--" if t is None else f"{t:+.3f}"
            p_s = "--" if p is None else f"{p:.3g}"
        lines.append(f"  {arm:<12} {pooled:>8} {fm:>7} {fs:>7} {s['n_folds_seen']:>5} {s['n']:>6} {dvs:>8} {t_s:>8} {p_s:>8}")
    lines.append("")


def main():
    lines = []
    lines.append("=" * 92)
    lines.append("FOMO26 — MULTI-ARM k-fold CV encoder comparison (all candidates × official T1/T2/T4/T5)")
    lines.append("=" * 92)
    lines.append("Full finetune (NOT a probe); K-fold CV pools over the FULL official set (no tiny val).")
    lines.append(f"Reference = {REFERENCE}. Higher pooled AUROC/Dice = better. Welch on per-fold metrics.")
    lines.append("EVAL-ONLY: v3=89708 stem + 7 .sif untouched; no fold head submitted.")
    lines.append("NOTE: official seg (T2/T4) + T5 are known small/saturated — ties there are expected,")
    lines.append("      not evidence; T1 + T3(separate reg leaderboard) carry most discrimination.")
    lines.append("")
    any_data = False
    for task in CLS_TASKS:
        st = collect_cls(task)
        any_data = any_data or bool(st)
        emit_task(task, "cls", st, lines)
    for task, fg in SEG_TASKS.items():
        st = collect_seg(task, fg)
        any_data = any_data or bool(st)
        emit_task(task, "seg", st, lines)
    lines.append("=" * 92)
    lines.append("READ: an arm whose pooled metric beats v3 across MULTIPLE tasks (p<0.05) is a")
    lines.append("      re-lock CANDIDATE (gated). Any re-lock still needs a finetune-confirmed win;")
    lines.append("      v3=89708 stays the submission stem otherwise. Combine with the T3 reg leaderboard.")
    lines.append("=" * 92)
    text = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(text)
    print(text)
    print(f"[written] {OUT}")


if __name__ == "__main__":
    main()
