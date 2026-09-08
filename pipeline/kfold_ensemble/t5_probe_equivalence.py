#!/usr/bin/env python3
"""
HARD GATE for an earlier task: does the built T5-probe container reproduce the feed the
probe head was fitted on?

This exists because the T3 leaderboard collapse was a train/inference feed mismatch that every
other gate we had was blind to — the official validator's fixtures are 32x32x16 synthetic noise
at 1 mm, so a PASS there carries zero information about geometry. The check here is the one that
would have caught T3: recompute the features INSIDE the shipped image and compare them, per
subject, against the arrays the head was actually fitted on.

Three comparisons, sharpest first:
  1. FEATURES — cosine + max relative error of the 320-d vector vs features.npz:Xp_CUEFREE_v3.
     A feed mismatch (wrong spacing, wrong crop, wrong centring, wrong normalisation, a scipy
     fallback shifting the centroid) moves these grossly. Small drift is expected and tolerated:
     the reference features were computed inside the OLD task5.sif, this runs inside the
     digest-pinned base, so conv kernels and thread counts differ.
  2. LOGITS — the decision function, which is what the linear head actually consumes.
  3. RANKING — in-sample AUROC must come back at the fitted value. Probabilities are saturated
     (a 320-d linear model separates 48 points perfectly), so they are the LEAST sensitive
     comparison and are reported, never gated on.

Exit 0 = PASS, 1 = FAIL (caller must not submit), 2 = could not run.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/app")


def auroc(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = np.argsort(np.argsort(s)) + 1.0
    # average ranks for ties
    order = np.argsort(s)
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = np.mean(r[order[i:j + 1]])
        i = j + 1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="Task_5/preprocessed root")
    ap.add_argument("--head", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference-features", default="/app/features.npz",
                    help="features.npz holding Xp_CUEFREE_v3 / y / sids (optional)")
    ap.add_argument("--sif-mode", default="inside")
    ap.add_argument("--cos-min", type=float, default=0.999,
                    help="minimum per-subject cosine similarity of the 320-d feature")
    ap.add_argument("--logit-tol", type=float, default=0.50,
                    help="max tolerated |delta logit| per subject")
    args = ap.parse_args()

    try:
        import t5_probe_feed as PF
    except Exception as exc:                                            # noqa: BLE001
        print("CANNOT RUN: t5_probe_feed not importable inside the image: %s" % exc)
        return 2

    print("scipy available inside image: %s" % PF.scipy_ok())
    if not PF.scipy_ok():
        print("FAIL: scipy missing — the head-mask branch differs from the one the features "
              "were computed with (census: threshold+opening+largestCC x48).")
        return 1

    head = json.load(open(args.head))
    ref_probs = head["in_sample_probs"]

    subs = []
    for sid in sorted(os.listdir(args.raw)):
        f = glob.glob(os.path.join(args.raw, sid, "*", "t1.nii.gz"))
        if f and sid in ref_probs:
            subs.append((sid, f[0]))
    print("subjects resolved: %d (head carries %d)" % (len(subs), len(ref_probs)))
    if len(subs) != len(ref_probs):
        print("FAIL: subject set mismatch — cannot run a per-subject equivalence check.")
        return 1

    ref_feat, ref_y, ref_sids = None, None, None
    if os.path.exists(args.reference_features):
        d = np.load(args.reference_features)
        if "Xp_CUEFREE_v3" in d.files:
            ref_feat = d["Xp_CUEFREE_v3"].astype(np.float64)
            ref_sids = [str(s) for s in d["sids"]]
            ref_y = d["y"].astype(int)
            print("reference features loaded: %s" % (ref_feat.shape,))
    if ref_feat is None:
        print("NOTE: no reference features staged — falling back to logit/AUROC comparison only. "
              "This is a WEAKER gate; the feature comparison is the sensitive one.")

    model, n_enc = PF.load_stem_encoder(args.ckpt)
    print("stem encoder loaded exactly: %d keys" % n_enc)

    rows, cos_worst, dlogit_worst = [], 1.0, 0.0
    got_p, got_logit = [], []
    for k, (sid, path) in enumerate(subs):
        feat = PF.feature_320d(model, path, verbose=(k < 3))
        p, logit = PF.probe_probability(feat, head)
        got_p.append(p)
        got_logit.append(logit)

        cos = float("nan")
        relmax = float("nan")
        if ref_feat is not None and sid in ref_sids:
            r = ref_feat[ref_sids.index(sid)]
            cos = float(np.dot(feat, r) / (np.linalg.norm(feat) * np.linalg.norm(r) + 1e-30))
            denom = np.maximum(np.abs(r), 1e-6)
            relmax = float(np.max(np.abs(feat - r) / denom))
            cos_worst = min(cos_worst, cos)

        pref = ref_probs[sid]
        # reference logit reconstructed from the reference probability
        pc = min(max(pref, 1e-12), 1 - 1e-12)
        lref = float(np.log(pc / (1 - pc)))
        dl = abs(logit - lref)
        dlogit_worst = max(dlogit_worst, dl)
        rows.append(dict(sid=sid, prob=p, prob_ref=pref, logit=logit, logit_ref=lref,
                         d_logit=dl, cosine=cos, rel_err_max=relmax))
        if k < 5 or dl > args.logit_tol:
            print("  %-16s prob %.6f (ref %.6f)  logit %+.4f (ref %+.4f)  dlogit %.4f  cos %.6f"
                  % (sid, p, pref, logit, lref, dl, cos))

    y = np.array([ref_y[ref_sids.index(s)] for s, _ in subs]) if ref_y is not None else None
    auc_now = auroc(y, np.array(got_p)) if y is not None else float("nan")

    print("\n%s" % ("=" * 90))
    print("worst per-subject cosine of the 320-d feature : %.6f  (gate >= %.4f)"
          % (cos_worst, args.cos_min))
    print("worst per-subject |delta logit|               : %.4f    (gate <= %.3f)"
          % (dlogit_worst, args.logit_tol))
    print("in-sample AUROC recomputed in-container       : %.6f  (fitted %.6f — a 320-d-on-48"
          " FIT ARTIFACT, not a score)" % (auc_now, head["in_sample_auroc"]))
    print("%s" % ("=" * 90))

    ok_cos = (ref_feat is None) or (cos_worst >= args.cos_min)
    ok_log = dlogit_worst <= args.logit_tol
    ok_auc = (y is None) or (auc_now >= 0.99)
    verdict = "PASS" if (ok_cos and ok_log and ok_auc) else "FAIL"
    print("cosine %s | logit %s | ranking %s  ==>  %s"
          % ("ok" if ok_cos else "FAIL", "ok" if ok_log else "FAIL",
             "ok" if ok_auc else "FAIL", verdict))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(dict(verdict=verdict, worst_cosine=cos_worst, worst_d_logit=dlogit_worst,
                   in_sample_auroc_recomputed=auc_now,
                   in_sample_auroc_fitted=head["in_sample_auroc"],
                   gate=dict(cos_min=args.cos_min, logit_tol=args.logit_tol),
                   scipy=PF.scipy_ok(), n=len(rows), rows=rows),
              open(args.out, "w"), indent=1)
    print("wrote %s" % args.out)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
