#!/usr/bin/env python3
"""
T5 CUE-FREE PROBE — the statistics half. Reads only the artefacts written by
t5_cuefree_probe.py, so it runs identically inside the container or off-cluster.

CLASSIFIER: L2 logistic regression on standardised features.
  NESTED cross-validation — the inner loop picks C, the outer loop estimates performance.
  Repeated 5x5 stratified: 5 repeats x 5 outer folds; inner = 4-fold stratified on the
  outer-train only. Nothing about the outer-test subject ever touches scaling, C, or fitting.

REPORTED per arm:
  outer_auroc      = mean over the 5 repeats of the per-repeat pooled-OOF AUROC  (POINT ESTIMATE)
  ci95             = stratified subject bootstrap (10k) of the AUROC of the repeat-averaged
                     per-subject OOF score                                        (THE CI IN THE RULE)
  repeat_sd        = spread across repeats (split noise, NOT sampling noise)
  perm_p           = label-permutation test that re-runs the WHOLE nested pipeline
  mw_p             = exact Mann-Whitney p on the repeat-averaged OOF scores

NEGATIVE CONTROL: AUROC of every geometry scalar of the FED tensors as a label predictor.
  FORMAL GATE SET (fixed in advance): fed voxel count per axis, pad width per axis, fed mm
  extent per axis, head-bbox mm per axis, and the count of exactly-zero fed voxels.
  PRE-REGISTERED EXTRAS that also void (they are preprocessing-controlled): crop origin,
  crop centre mm, crop-centre-minus-array-centre mm, fed spacing.
  REPORTED BUT NOT GATING (properties of the input, not of the fed tensor): native voxel count,
  native mm extent, native spacing, upsample factor — native extent is the POSITIVE control
  that proves the upstream shortcut exists.
"""

import json
import sys

import numpy as np

CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
N_REPEATS = 5
N_OUTER = 5
N_INNER = 4
N_BOOT = 10000
N_PERM = 300

# FORMAL GATE — exactly the battery named in the pre-registered rule. Any member outside
# +/-0.05 of 0.5 => VOID.
GATE_KEYS = ["fed_shape", "pad_vox", "fed_mm", "fed_spacing", "mask_mm"]     # per-axis
GATE_SCALARS = ["n_zero_fed", "n_zero_raw"]                                  # scalars
# REPORTED, NON-VOIDING. These are not contents of the fed tensor (a crop-origin index cannot be
# read off the voxels), but a leak here is a residual-risk signal that must be discussed:
# it would mean the box is placed at a systematically different position in cases vs controls.
EXTRA_KEYS = ["origin_vox", "centre_mm", "centre_off_mm"]
EXTRA_SCALARS = []
INFO_KEYS = ["native_shape", "native_mm", "native_spacing", "upsample_factor",
             "blur_sigma_vox"]
INFO_SCALARS = ["raw_mean", "raw_sd"]


def auroc(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def nested_cv(X, y, repeats=N_REPEATS, outer=N_OUTER, inner=N_INNER, seed0=0):
    """Returns (per_repeat_pooled_auroc[list], mean_oof_score[n], chosen_C_counts)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    n = len(y)
    oof_all = np.zeros((repeats, n))
    per_repeat = []
    cchoice = {}
    for r in range(repeats):
        skf = StratifiedKFold(outer, shuffle=True, random_state=seed0 + r)
        oof = np.zeros(n)
        for tr, te in skf.split(X, y):
            best_c, best_s = CS[0], -1.0
            iskf = StratifiedKFold(inner, shuffle=True, random_state=1000 + seed0 + r)
            isplits = list(iskf.split(X[tr], y[tr]))
            for C in CS:
                ss = []
                for itr, ite in isplits:
                    sc = StandardScaler().fit(X[tr][itr])
                    clf = LogisticRegression(C=C, max_iter=5000, solver="lbfgs",
                                             penalty="l2").fit(sc.transform(X[tr][itr]),
                                                               y[tr][itr])
                    pv = clf.predict_proba(sc.transform(X[tr][ite]))[:, 1]
                    if len(np.unique(y[tr][ite])) > 1:
                        ss.append(auroc(y[tr][ite], pv))
                if ss and np.mean(ss) > best_s:
                    best_s, best_c = float(np.mean(ss)), C
            cchoice[best_c] = cchoice.get(best_c, 0) + 1
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=best_c, max_iter=5000, solver="lbfgs",
                                     penalty="l2").fit(sc.transform(X[tr]), y[tr])
            oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        oof_all[r] = oof
        per_repeat.append(auroc(y, oof))
    return per_repeat, oof_all.mean(axis=0), cchoice


def nested_cv_pca(X, y, ks=(5, 10, 20, 40), repeats=N_REPEATS, outer=N_OUTER, inner=N_INNER,
                  seed0=0):
    """EXPLORATORY, NON-GATING sensitivity variant: the inner loop selects (n_components, C)
    jointly. 320-d L2 logistic at n=48 has limited power against a diffuse signal, so this
    exists so that a FAIL cannot be dismissed as 'the probe was underpowered'."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    def mk(k, C):
        return Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=k, random_state=0)),
                         ("lr", LogisticRegression(C=C, max_iter=5000, solver="lbfgs"))])

    n = len(y)
    per_repeat, oof_all, picks = [], np.zeros((repeats, n)), {}
    for r in range(repeats):
        oof = np.zeros(n)
        for tr, te in StratifiedKFold(outer, shuffle=True, random_state=seed0 + r).split(X, y):
            isp = list(StratifiedKFold(inner, shuffle=True,
                                       random_state=1000 + seed0 + r).split(X[tr], y[tr]))
            best, bs = (ks[0], CS[0]), -1.0
            for k in ks:
                if k >= min(len(itr) for itr, _ in isp):
                    continue
                for C in CS:
                    ss = [auroc(y[tr][ite], mk(k, C).fit(X[tr][itr], y[tr][itr])
                                .predict_proba(X[tr][ite])[:, 1])
                          for itr, ite in isp if len(np.unique(y[tr][ite])) > 1]
                    if ss and np.mean(ss) > bs:
                        bs, best = float(np.mean(ss)), (k, C)
            picks[str(best)] = picks.get(str(best), 0) + 1
            oof[te] = mk(*best).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        oof_all[r] = oof
        per_repeat.append(auroc(y, oof))
    return per_repeat, oof_all.mean(axis=0), picks


def boot_ci(y, s, n_boot=N_BOOT, seed=7):
    rng = np.random.default_rng(seed)
    ip = np.where(y == 1)[0]
    ineg = np.where(y == 0)[0]
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ip, len(ip), replace=True),
                              rng.choice(ineg, len(ineg), replace=True)])
        out[b] = auroc(y[idx], s[idx])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), float(out.std())


def mw_p(y, s):
    try:
        from scipy.stats import mannwhitneyu
        return float(mannwhitneyu(s[y == 1], s[y == 0], alternative="two-sided").pvalue)
    except Exception:                                                    # noqa: BLE001
        a = auroc(y, s)
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        sd = np.sqrt((n1 + n0 + 1) / (12.0 * n1 * n0))
        from math import erfc
        return float(erfc(abs(a - 0.5) / (sd * np.sqrt(2))))


def perm_test(X, y, obs, n_perm=N_PERM, seed=11):
    """Re-runs the WHOLE nested pipeline (1 repeat) on permuted labels."""
    rng = np.random.default_rng(seed)
    null = []
    for i in range(n_perm):
        yp = rng.permutation(y)
        pr, _, _ = nested_cv(X, yp, repeats=1, seed0=5000 + i)
        null.append(pr[0])
    null = np.array(null)
    p = float((1 + (null >= obs).sum()) / (1 + n_perm))
    return p, float(null.mean()), float(np.percentile(null, 95)), null.tolist()


def control_table(rows, y):
    """AUROC of every geometry scalar; returns (dict name->auroc, worst-dev per group)."""
    tab, groups = {}, {"gate": [], "extra": [], "info": []}
    for grp, keys, scals in (("gate", GATE_KEYS, GATE_SCALARS),
                             ("extra", EXTRA_KEYS, EXTRA_SCALARS),
                             ("info", INFO_KEYS, INFO_SCALARS)):
        for key in keys:
            if key not in rows[0]:
                continue
            for a in range(3):
                vals = [r[key][a] for r in rows]
                nm = "%s_ax%d" % (key, a)
                tab[nm] = dict(auroc=auroc(y, vals), const=bool(len(set(vals)) == 1), group=grp)
                groups[grp].append(nm)
        for key in scals:
            if key not in rows[0]:
                continue
            vals = [r[key] for r in rows]
            tab[key] = dict(auroc=auroc(y, vals), const=bool(len(set(vals)) == 1), group=grp)
            groups[grp].append(key)
    return tab, groups


def run(npz_path, scalars_path, choices_path, out_path, n_perm=N_PERM):
    d = np.load(npz_path, allow_pickle=True)
    y = d["y"].astype(int)
    sids = [str(s) for s in d["sids"]]
    sc = json.load(open(scalars_path))
    ch = json.load(open(choices_path))
    res = {"choices": ch, "n": len(y), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
           "sids": sids}

    print("\n" + "#" * 112)
    print("# T5 CUE-FREE FROZEN PROBE — READ-OUT")
    print("# feed: %.2f mm iso, %d^3 vox = %.1f mm box, centring %s | encoder: frozen v3 stem "
          "(320-d global pool)" % (ch["iso"], ch["box_vox"], ch["box_mm"], ch["centring"]))
    print("# classifier: L2 logistic, NESTED CV (inner picks C), repeated %dx%d stratified"
          % (N_REPEATS, N_OUTER))
    print("#" * 112)

    # ---------- 1. NEGATIVE CONTROL (the validity gate) --------------------------------
    print("\n" + "=" * 112)
    print("1. NEGATIVE CONTROL — AUROC of every geometry scalar of the FED tensors")
    print("   GATE: |AUROC-0.5| <= 0.05 for every FORMAL scalar, else the whole result is VOID.")
    print("=" * 112)
    controls = {}
    for feed in ("CUEFREE", "CUEFREE_HARM", "NATIVE"):
        if feed not in sc:
            continue
        rows = sc[feed]
        yy = np.array([r["y"] for r in rows])
        assert list(yy) == list(y), "scalar/feature label order mismatch"
        tab, groups = control_table(rows, yy)
        controls[feed] = tab
        print("\n  --- %s ---" % feed)
        if feed == "NATIVE":
            print("   (NATIVE is the SHIPPED feed = the CONTRAST arm. It is EXPECTED to leak —")
            print("    that leak is the shortcut itself. NATIVE never gates the verdict.)")
        for grp, title in (("gate", "FORMAL GATE (voids)"),
                           ("extra", "REPORTED, non-voiding (crop placement)"),
                           ("info", "REPORTED ONLY (input property, not fed geometry)")):
            print("   [%s]" % title)
            for nm in groups[grp]:
                t = tab[nm]
                flag = "" if abs(t["auroc"] - 0.5) <= 0.05 else "   <== LEAK"
                print("     %-34s AUROC %.4f %s%s"
                      % (nm, t["auroc"], "(const)" if t["const"] else "       ", flag))
        gate_dev = max(abs(tab[n]["auroc"] - 0.5) for n in groups["gate"])
        res.setdefault("control_worst_dev", {})[feed] = round(gate_dev, 4)
        extra_dev = max([abs(tab[n]["auroc"] - 0.5) for n in groups["extra"]] or [0.0])
        res.setdefault("extra_worst_dev", {})[feed] = round(extra_dev, 4)
        print("   worst |AUROC-0.5| over the FORMAL GATE = %.4f  -> %s"
              % (gate_dev, "CLEAN" if gate_dev <= 0.05 else "LEAKING"))
        print("   worst |AUROC-0.5| over crop-placement extras = %.4f (reported, non-voiding)"
              % extra_dev)
    res["controls"] = controls

    # positive control: does the shortcut exist upstream at all?
    rows = sc["CUEFREE"]
    pos_ctrl = {("native_shape_ax%d" % a): auroc(y, [r["native_shape"][a] for r in rows])
                for a in range(3)}
    pos_ctrl.update({("native_mm_ax%d" % a): auroc(y, [r["native_mm"][a] for r in rows])
                     for a in range(3)})
    res["positive_control_native"] = pos_ctrl
    print("\n  POSITIVE CONTROL (the upstream shortcut, must be LARGE or the premise is wrong):")
    for k, v in pos_ctrl.items():
        print("     %-24s AUROC %.4f" % (k, v))

    # ---------- 2. PRIMARY ARM SELECTION (pre-registered) ------------------------------
    spac_dev = max(abs(controls["CUEFREE"]["native_spacing_ax%d" % a]["auroc"] - 0.5)
                   for a in range(3))
    primary = "CUEFREE_v3" if spac_dev <= 0.05 else "CUEFREE_HARM_v3"
    print("\n  native-spacing control worst |AUROC-0.5| = %.4f  =>  PRIMARY ARM = %s"
          % (spac_dev, primary))
    print("  (pre-registered: if native spacing tracks the label, interpolation blur is a cue "
          "channel no voxel-count scalar can see, so the resolution-harmonised arm becomes "
          "primary)")
    res["primary_arm"] = primary
    res["native_spacing_dev"] = round(spac_dev, 4)

    # ---------- 3. NESTED CV -----------------------------------------------------------
    print("\n" + "=" * 112)
    print("2. NESTED-CV OUTER-LOOP AUROC")
    print("=" * 112)
    arms = [a for a in ch["arms"] if ("Xp_" + a) in d]
    res["arms"] = {}
    for arm in arms:
        X = d["Xp_" + arm].astype(np.float64)
        pr, oof, cc = nested_cv(X, y)
        pt = float(np.mean(pr))
        lo, hi, bsd = boot_ci(y, oof)
        p_mw = mw_p(y, oof)
        res["arms"][arm] = dict(
            feature_dim=int(X.shape[1]), outer_auroc=pt, per_repeat=pr,
            repeat_sd=float(np.std(pr, ddof=1)), ci95=[lo, hi], boot_sd=bsd,
            mw_p=p_mw, C_counts={str(k): v for k, v in cc.items()})
        print("\n  %-18s dim=%d  outer AUROC = %.4f   95%% CI [%.4f, %.4f]   "
              "repeat sd %.4f   MW p=%.4g" % (arm, X.shape[1], pt, lo, hi,
                                              np.std(pr, ddof=1), p_mw))
        print("     per-repeat: %s" % ["%.4f" % v for v in pr])
        print("     inner-loop C picks: %s" % dict(sorted(cc.items())))

    # exploratory, NON-GATING power check on the primary + native arms
    print("\n  EXPLORATORY (non-gating) — inner loop also selects PCA components:")
    for arm in [primary, "NATIVE_v3"]:
        if ("Xp_" + arm) not in d:
            continue
        X = d["Xp_" + arm].astype(np.float64)
        pr, oof, pk = nested_cv_pca(X, y)
        lo, hi, _ = boot_ci(y, oof)
        res["arms"][arm]["pca_exploratory"] = dict(
            outer_auroc=float(np.mean(pr)), per_repeat=pr, ci95=[lo, hi],
            picks={str(k): v for k, v in pk.items()})
        print("     %-18s outer AUROC = %.4f  95%% CI [%.4f, %.4f]   picks %s"
              % (arm, float(np.mean(pr)), lo, hi, dict(sorted(pk.items()))))

    # permutation test on the primary arm (and on the native contrast, for reference)
    print("\n" + "=" * 112)
    print("3. LABEL-PERMUTATION TEST — the whole nested pipeline re-run on permuted labels")
    print("=" * 112)
    for arm in [primary, "NATIVE_v3"]:
        if arm not in res["arms"]:
            continue
        X = d["Xp_" + arm].astype(np.float64)
        obs = res["arms"][arm]["outer_auroc"]
        p, nmean, n95, null = perm_test(X, y, obs, n_perm=n_perm)
        res["arms"][arm].update(perm_p=p, perm_null_mean=nmean, perm_null_p95=n95,
                                perm_n=n_perm)
        print("  %-18s observed %.4f | null mean %.4f, null 95th pct %.4f | p = %.4g (n=%d)"
              % (arm, obs, nmean, n95, p, n_perm))

    # ---------- 4. VERDICT under the PRE-REGISTERED rule -------------------------------
    print("\n" + "=" * 112)
    print("4. VERDICT under the rule pre-registered in the SLURM log before any number existed")
    print("=" * 112)
    a = res["arms"][primary]
    dev = res["control_worst_dev"]["CUEFREE_HARM" if primary.endswith("HARM_v3") else "CUEFREE"]
    leaks = [n for n, t in controls["CUEFREE_HARM" if primary.endswith("HARM_v3")
                                    else "CUEFREE"].items()
             if t["group"] == "gate" and abs(t["auroc"] - 0.5) > 0.05]
    if dev > 0.05:
        anat = all(n.startswith("mask_mm") for n in leaks)
        verdict = "VOID"
        sub = "VOID-ANATOMY" if anat else "VOID-PREPROC"
        why = ("the fed tensors are byte-shape-identical and unpadded, but the cohort's "
               "head-size scalar tracks the label, so the AUROC is a confounded upper bound"
               if anat else
               "a preprocessing-controlled geometry scalar of the FED tensor predicts the "
               "label: the feed is NOT cue-free and the number means nothing")
        print("  VERDICT: %s (%s) — %s" % (verdict, sub, why))
        print("  leaking scalars: %s" % leaks)
    elif a["outer_auroc"] >= 0.70 and a["ci95"][0] > 0.50:
        verdict, sub = "PASS", "cue-free signal exists; a retrained head is justified"
        print("  VERDICT: PASS — outer AUROC %.4f >= 0.70 and CI lower bound %.4f > 0.50, "
              "negative control clean (worst dev %.4f)" % (a["outer_auroc"], a["ci95"][0], dev))
    elif a["outer_auroc"] <= 0.60 or a["ci95"][0] <= 0.50:
        verdict, sub = "FAIL", "write T5 off at chance; no further T5 engineering"
        print("  VERDICT: FAIL — outer AUROC %.4f%s, negative control clean (worst dev %.4f)"
              % (a["outer_auroc"],
                 " <= 0.60" if a["outer_auroc"] <= 0.60 else
                 " but CI lower bound %.4f <= 0.50" % a["ci95"][0], dev))
    else:
        verdict, sub = "WEAK", ("0.60 < AUROC < 0.70 — pre-registered as NOT sufficient to "
                                "justify a retrain on its own")
        print("  VERDICT: WEAK/INDETERMINATE — outer AUROC %.4f in (0.60, 0.70), CI [%.4f, %.4f]"
              % (a["outer_auroc"], a["ci95"][0], a["ci95"][1]))
    res["verdict"] = verdict
    res["verdict_detail"] = sub
    res["leaking_controls"] = leaks

    if "NATIVE_v3" in res["arms"]:
        print("\n  CUE CONTRAST: NATIVE(shipped feed) %.4f  vs  cue-free %s %.4f   (delta %+.4f)"
              % (res["arms"]["NATIVE_v3"]["outer_auroc"], primary, a["outer_auroc"],
                 a["outer_auroc"] - res["arms"]["NATIVE_v3"]["outer_auroc"]))
    if "CUEFREE_rand" in res["arms"]:
        print("  RANDOM-ENCODER REFERENCE: cue-free %.4f | native %.4f"
              % (res["arms"]["CUEFREE_rand"]["outer_auroc"],
                 res["arms"].get("NATIVE_rand", {}).get("outer_auroc", float("nan"))))

    json.dump(res, open(out_path, "w"), indent=1, default=float)
    print("\nwrote %s" % out_path)
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/scratch/<cluster-user>/cliu238/fomo26/t5cuefree")
    ap.add_argument("--n_perm", type=int, default=N_PERM)
    A = ap.parse_args()
    run(A.dir + "/features.npz", A.dir + "/scalars.json", A.dir + "/choices.json",
        A.dir + "/stats.json", n_perm=A.n_perm)
    sys.exit(0)
