#!/usr/bin/env python3
"""
Refit the Task-5 frozen-probe head from a `features.npz`, with a POSITIVE CONTROL that
reproduces the shipped head from the shipped features.

WHAT YOU NEED TO RUN THIS
-------------------------
`features.npz` holds the pooled 320-d encoder features of the Task-5 finetuning subjects
(plus their labels and subject ids), and `choices.json` records the feed geometry and which
encoder produced them. The small driver that loops the encoder over the subjects to produce
those two files is not part of this release, but everything it does is: the feed is
`inference/t5_probe_feed.py` (0.65 mm resample, fixed 104 mm box on the head-mask centroid,
z-score inside the box, mean-pool of the deepest encoder stage), and the encoder is the
frozen pretrained checkpoint. Re-creating the driver is a short loop over that feed.

WHY THIS FILE EXISTS
--------------------
The original fit that produced the shipped `t5_probe_head.json` was not preserved:
everything upstream of the fit survived, the fit itself did not. Swapping the pretrained
stem makes that gap load-bearing: `/app/t5_probe_head.json` is a StandardScaler +
L2-logistic head whose coefficients were fitted on the v3 stem's 320-d feature
distribution, so shipping it on top of a different stem is a silent, non-crashing
wrongness -- the container runs, writes a probability, and the number means nothing.

This script closes the gap. It is written to the recipe recorded in `t5_probe_head.json`
itself (`C_selection`, `C_curve`, `feature`), and the `--positive-control` mode proves the
recipe is the right one by re-deriving the shipped head from the shipped features.

THE POSITIVE CONTROL IS THE POINT, AND IT RUNS FIRST
----------------------------------------------------
A refitter that cannot reproduce the shipped head is not a reimplementation of the
shipped procedure -- it is a different method wearing the same name, and any head it
produced for a new arm would be uninterpretable. So `--positive-control` runs BEFORE the
real fit and HALTs (exit 3) on failure. Its result is embedded in the output head under
`positive_control` so the claim travels with the artifact instead of living in a log.

The control is deliberately stronger than "the coefficients come out close":

  1. `scaler_mean` and `scaler_scale`   (320 each)
  2. `coef` and `intercept`             (320 + 1)
  3. `in_sample_probs`                  (48)
  4. the ENTIRE `C_curve`               (6 x (C, mean OOF AUROC, sd))
  5. the selected `C`

(4) is what pins the *selection* procedure rather than just the final refit. Two
different CV schemes both land on C = 1.0 here, so matching the selected C alone would
not have distinguished them; matching all twelve curve numbers to 1e-12 does.

RECIPE, as recovered and then CONFIRMED bit-exact against the shipped head
-------------------------------------------------------------------------
  feature   : Xp = deepest encoder stage mean-pool, cast to float64. The WIDTH follows the
              encoder: 320 for resenc_unet_b_clsreg's deepest stage, 864 for primus_m's
              embed_dim, and the head records whichever it was fitted on.
  C grid    : {1e-4, 1e-3, 1e-2, 1e-1, 1, 10}
  selection : for each C, for r in 0..9:
                  StratifiedKFold(n_splits=5, shuffle=True, random_state=r)
                  pipeline = StandardScaler -> LogisticRegression(C=C)
                  POOL the out-of-fold probabilities across the 5 folds, then take ONE
                  roc_auc_score over all 48 -> that repeat's OOF AUROC
              mean over the 10 repeats = the curve's mean; sd is the POPULATION sd
              (ddof=0); argmax of the mean picks C.
  final fit : StandardScaler on all 48, LogisticRegression(C=selected) on all 48.

`max_iter` is not a free parameter in practice: lbfgs converges in ~18 iterations on
these 48x320 rows, and the control reproduces the shipped head bit-exactly at
max_iter = 100, 1000 and 10000 alike. It is exposed only so the value used is recorded.

⚠️ THE ARRAY-NAME TRAP
----------------------
The feature-extraction driver hard-codes its arm tags, so a run against ANY stem writes its
cue-free matrix under the key `Xp_CUEFREE_v3`. In a non-v3 `features.npz` that name is a
stale label, not a provenance claim -- the stem actually used is recorded in the sibling
`choices.json` (`stem`, `stem_sha256`), and that is the only place to check it. Hence
`--feature-key` defaults to `Xp_CUEFREE_v3` for every arm, and `--assert-stem-sha256`
exists so the caller can bind the fit to the stem digest it believes it is fitting.

⛔ HONESTY CONSTRAINTS BAKED INTO THE OUTPUT
--------------------------------------------
Every head this script writes carries `pre_registered_verdict` and `caveat`. The v3
probe's own pre-registered gate returned VOID (VOID-PREPROC) on `mask_mm` / `n_zero`
leakage; that confound lives in the FEED (the fixed-mm box on the head-mask centroid),
not in the encoder, so it applies unchanged to every arm refitted here. NO number this
script produces may be described as cue-free. `in_sample_auroc` is a fit artifact of a
320-d linear model on 48 points and is kept ONLY as the per-subject equivalence target.

Exit codes: 0 ok | 2 usage/data | 3 POSITIVE CONTROL FAILED (halt) | 4 stem assert failed
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np

# The C-selection curve is a statistic, and sklearn is required to compute it exactly as the
# shipped head was computed. Fail loudly, never silently degrade into a different (unrecorded)
# procedure.
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:                                              # pragma: no cover
    sys.stderr.write(
        "FATAL: scikit-learn is not importable (%s).\n"
        "This script fits the shipped head's recipe and must not be approximated.\n"
        "Bare HPC python installs often carry neither sklearn nor scipy -- run this inside a\n"
        "virtualenv that has them.\n" % exc)
    sys.exit(2)

DEFAULT_FEATURE_KEY = "Xp_CUEFREE_v3"           # see THE ARRAY-NAME TRAP above
DEFAULT_C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
C_SELECTION = "repeated 5-fold OOF AUROC, 10 repeats, argmax"
# The WIDTH is filled in from the feature matrix actually fitted, never hard-coded: a head that
# said "320-d" while carrying 864 coefficients would misreport its own feature. At 320 the
# rendered string is byte-identical to the shipped head's, which is why the positive control
# still reproduces it exactly.
FEATURE_DESC_TEMPLATE = "Xp = deepest encoder stage mean-pool, %d-d"
N_REPEATS = 10
N_SPLITS = 5

# Geometry of the feed. These are NOT free parameters: the features were computed with
# them, so a head fitted here is only valid for a container using the same box. They are
# cross-checked against the run's own choices.json.
FEED_GEOMETRY = {"iso_mm": 0.65, "box_vox": 160, "box_mm": 104.0, "centring": "A_centroid"}
# The head and choices.json disagree on ONE spelling: the head calls it `iso_mm`, the
# probe driver writes `iso`. Mapped explicitly rather than by coincidence of naming.
CHOICES_KEY = {"iso_mm": "iso", "box_vox": "box_vox", "box_mm": "box_mm",
               "centring": "centring"}

VOID_VERDICT_TEMPLATE = ("VOID (VOID-PREPROC) — leaking: mask_mm_ax0/1/2, n_zero_fed, "
                         "n_zero_raw")


# --------------------------------------------------------------------------------------
# the recipe
# --------------------------------------------------------------------------------------
def c_curve(X, y, grid, max_iter, n_repeats=N_REPEATS, n_splits=N_SPLITS):
    """(C, mean OOF AUROC over `n_repeats` repeats, population sd) for each C in `grid`.

    One repeat = one StratifiedKFold shuffle; the 5 folds' out-of-fold probabilities are
    POOLED and scored with a single roc_auc_score over all n subjects. Scaling and fitting
    never see the held-out fold.
    """
    rows = []
    worst_n_iter = 0
    for C in grid:
        aucs = []
        for r in range(n_repeats):
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=r)
            oof = np.zeros(len(y), dtype=np.float64)
            for tr, te in skf.split(X, y):
                pipe = make_pipeline(StandardScaler(),
                                     LogisticRegression(C=C, max_iter=max_iter))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pipe.fit(X[tr], y[tr])
                worst_n_iter = max(worst_n_iter, int(pipe[-1].n_iter_[0]))
                oof[te] = pipe.predict_proba(X[te])[:, 1]
            aucs.append(float(roc_auc_score(y, oof)))
        rows.append([float(C), float(np.mean(aucs)), float(np.std(aucs))])
    return rows, worst_n_iter


def fit_head(X, y, sids, grid, max_iter, pin_C=None):
    """Select C on the curve, then refit scaler+logistic on all rows. Returns a dict.

    `pin_C` PINS the regularisation strength to an INHERITED value instead of taking the
    curve's argmax. `pin_C=None` is the historical behaviour, bit for bit -- the positive
    control below always runs on that path, so the proof that this is the shipped procedure is
    untouched.

    WHY A PIN IS THE CORRECT DEFAULT FOR A NEW ENCODER, not a shortcut. The curve is an
    INTERNAL T5 metric, and T5 is the task where internal AUROC 1.0000 sat against a hidden
    0.4796, where header-only coverage predicts the label at 0.925, and where two orthogonal
    probe fits scored bit-identically on the hidden set. Selecting C on this cohort is exactly
    the operation that failure mode punishes. It is also razor-thin: on the shipped v3 features
    C=1 wins C=0.1 by 0.000174 mean OOF AUROC, so on a different feature distribution that
    ordering can flip on noise and the "same procedure" would silently pick a different
    hyperparameter. Pinning removes the selection while keeping every other step identical.

    The curve is STILL COMPUTED and still written to the head, as a diagnostic. `C_curve_argmax`
    records what the internal metric WOULD have chosen, so the reader can see the pin's cost
    instead of having to trust that it was small.
    """
    curve, worst_n_iter = c_curve(X, y, grid, max_iter)
    best = max(curve, key=lambda row: row[1])
    argmax_C = best[0]
    if pin_C is None:
        C = argmax_C
        selection = C_SELECTION
    else:
        C = float(pin_C)
        if not any(float(row[0]) == C for row in curve):
            raise SystemExit("--pin-C %r is not in the C grid %s; the pinned value must be a "
                             "grid point so its own curve row is reported" % (pin_C, grid))
        best = [row for row in curve if float(row[0]) == C][0]
        selection = ("PINNED by inheritance at C=%g -- NOT selected on this arm's features. "
                     "The curve below is diagnostic only." % C)

    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = LogisticRegression(C=C, max_iter=max_iter).fit(Z, y)
    worst_n_iter = max(worst_n_iter, int(lr.n_iter_[0]))
    probs = lr.predict_proba(Z)[:, 1]

    return {
        "C": float(C),
        "C_selection": selection,
        "C_pinned": pin_C is not None,
        "C_curve": curve,
        "C_curve_argmax": float(argmax_C),
        "C_curve_argmax_equals_pinned": (pin_C is None) or (float(argmax_C) == float(C)),
        "feature": FEATURE_DESC_TEMPLATE % int(X.shape[1]),
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_scale": [float(v) for v in scaler.scale_],
        "coef": [float(v) for v in lr.coef_[0]],
        "intercept": float(lr.intercept_[0]),
        "in_sample_auroc": float(roc_auc_score(y, probs)),
        "in_sample_probs": {str(s): float(p) for s, p in zip(sids, probs)},
        "_oof_auroc_at_selected_C": float(best[1]),
        "_oof_sd_at_selected_C": float(best[2]),
        "_worst_lbfgs_n_iter": worst_n_iter,
    }


# --------------------------------------------------------------------------------------
# the positive control
# --------------------------------------------------------------------------------------
def _worst(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    return float(np.abs(a - b).max())


def positive_control(ref_head_path, ref_features, feature_key, grid, max_iter, tol,
                     pin_C=None):
    """Refit from `ref_features` and compare against the head at `ref_head_path`.

    Returns the control record. `pass` is True only if EVERY compared quantity -- the
    scaler, the coefficients, the intercept, all 48 in-sample probabilities, the whole
    C_curve and the selected C -- agrees within `tol`.
    """
    ref = json.load(open(ref_head_path))
    X, y, sids = load_features(ref_features, feature_key)
    got = fit_head(X, y, sids, grid, max_iter, pin_C=pin_C)
    ref_feature_key = feature_key

    dev = {
        "scaler_mean": _worst(got["scaler_mean"], ref["scaler_mean"]),
        "scaler_scale": _worst(got["scaler_scale"], ref["scaler_scale"]),
        "coef": _worst(got["coef"], ref["coef"]),
        "intercept": abs(got["intercept"] - float(ref["intercept"])),
    }
    if "in_sample_probs" in ref:
        common = [s for s in sids if s in ref["in_sample_probs"]]
        dev["in_sample_probs"] = _worst(
            [got["in_sample_probs"][s] for s in common],
            [ref["in_sample_probs"][s] for s in common]) if len(common) == len(sids) \
            else float("inf")
    if "C_curve" in ref:
        dev["C_curve"] = _worst(got["C_curve"], ref["C_curve"])

    same_C = float(got["C"]) == float(ref["C"])
    worst = max(dev.values())
    ok = bool(worst <= tol and same_C)

    return {
        "pass": ok,
        "pin_C": None if pin_C is None else float(pin_C),
        "reference_head": os.path.relpath(ref_head_path),
        "reference_features": os.path.relpath(ref_features) if not os.path.isabs(ref_features)
                              else ref_features,
        "reference_feature_key": ref_feature_key,
        "reference_arm": ref.get("arm"),
        "tolerance": tol,
        "worst_abs_deviation": worst,
        "worst_abs_deviation_by_field": {k: float(v) for k, v in dev.items()},
        "selected_C": float(got["C"]),
        "reference_C": float(ref["C"]),
        "selected_C_matches": same_C,
        "c_curve_reproduced": "C_curve" in dev and dev["C_curve"] <= tol,
        "what_this_proves": (
            "The refitter re-derives the SHIPPED v3 head from the SHIPPED v3 features -- "
            "scaler, all 320 coefficients, the intercept, all 48 in-sample probabilities "
            "AND the entire 6-point C-selection curve. It is therefore the shipped "
            "procedure, not a different method with the same name."),
        "what_this_does_NOT_prove": (
            "Nothing about whether the probe measures polymicrogyria rather than the "
            "geometry confound, and nothing about any hidden-set score. Reproducing a "
            "fit is a software claim, not a scientific one."),
    }


# --------------------------------------------------------------------------------------
# io
# --------------------------------------------------------------------------------------
def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_features(path, feature_key):
    if not os.path.isfile(path):
        sys.stderr.write("FATAL: features not found: %s\n" % path)
        sys.exit(2)
    d = np.load(path, allow_pickle=True)
    for need in (feature_key, "y", "sids"):
        if need not in d.files:
            sys.stderr.write("FATAL: %s has no array %r (has: %s)\n"
                             % (path, need, ", ".join(sorted(d.files))))
            sys.exit(2)
    X = d[feature_key].astype(np.float64)
    y = np.asarray(d["y"])
    sids = [str(s) for s in d["sids"]]
    if X.ndim != 2 or X.shape[0] != len(y) or len(sids) != len(y):
        sys.stderr.write("FATAL: shape mismatch: X %s y %s sids %d\n"
                         % (X.shape, y.shape, len(sids)))
        sys.exit(2)
    return X, y, sids


def check_choices(features_path, expect_stem_sha, choices_path=None, expect_centring=None):
    """Read the run's choices.json: geometry + the stem this feature set really used.

    `expect_centring` defaults to FEED_GEOMETRY's "A_centroid", i.e. exactly the shipped
    behaviour. It exists because FEED_GEOMETRY hard-codes the centring in TWO places — this
    check AND the written head — so a head refitted on a re-anchored feed would have been
    rejected here and, worse, would have LIED about its own feed if the check were simply
    relaxed. One flag drives both.

    The array NAME cannot carry provenance (see the trap in the module docstring); this
    file can, and it is the only thing that can.

    ⚠️ A MISSING choices.json is FATAL when --assert-stem-sha256 was passed. Returning a
    "stem unverified" note there would turn an explicit provenance assertion into a no-op
    -- a guard that cannot fire. Some runs keep the choices object embedded in stats.json
    rather than as a standalone file, so this is a live path, not a hypothetical one: use
    --choices to point at the run's own copy.
    """
    cj = choices_path or os.path.join(os.path.dirname(os.path.abspath(features_path)),
                                      "choices.json")
    if not os.path.isfile(cj):
        if expect_stem_sha:
            sys.stderr.write(
                "FATAL: --assert-stem-sha256 was given but no choices.json exists at %s.\n"
                "The stem digest cannot be checked, and silently skipping the check would "
                "make the assertion a no-op. Pass --choices <path>.\n" % cj)
            sys.exit(4)
        return {"choices_json": None, "note": "no choices.json -- stem NOT verified",
                "stem_sha256": None}
    ch = json.load(open(cj))
    rec = {"choices_json": cj,
           "stem": ch.get("stem"),
           "stem_sha256": ch.get("stem_sha256")}
    expected = dict(FEED_GEOMETRY)
    if expect_centring:
        expected["centring"] = expect_centring
    rec["expected_geometry"] = expected
    for k, v in expected.items():
        got = ch.get(CHOICES_KEY[k])
        rec["geometry_" + k] = got
        if got != v:
            sys.stderr.write("FATAL: choices.json %s = %r, expected %r -- the head would "
                             "be fitted for a different feed than the container uses.\n"
                             % (CHOICES_KEY[k], got, v))
            sys.exit(2)
    if expect_stem_sha:
        if rec["stem_sha256"] != expect_stem_sha:
            sys.stderr.write("FATAL: choices.json stem_sha256 = %r, expected %r.\n"
                             "The array name Xp_CUEFREE_v3 is a stale literal and proves "
                             "nothing; this file is the provenance.\n"
                             % (rec["stem_sha256"], expect_stem_sha))
            sys.exit(4)
        rec["stem_sha256_asserted"] = True
    return rec


# Field order is the shipped head's, so a diff between the two heads lines up.
FIELD_ORDER = ["C", "C_selection", "C_pinned", "C_curve", "C_curve_argmax",
               "C_curve_argmax_equals_pinned", "feature", "arm", "iso_mm", "box_vox",
               "box_mm", "centring", "scaler_mean", "scaler_scale", "coef", "intercept",
               "nested_cv_auroc", "nested_cv_ci", "perm_p", "rand_encoder_control",
               "blur_matched_arm", "native_contrast", "pre_registered_verdict",
               "in_sample_auroc", "in_sample_probs",
               # appended by this script, after the shipped schema
               "oof_auroc_at_selected_C", "oof_sd_at_selected_C",
               "controls_not_measured_for_this_arm", "inheritance", "fit_provenance",
               "caveat", "positive_control"]


def main():
    ap = argparse.ArgumentParser(
        description="Refit the T5 frozen-probe head, with a v3 positive control.")
    ap.add_argument("--features", required=True, help="features.npz to fit on")
    ap.add_argument("--arm", required=True, help="arm tag written to the head's `arm` field")
    ap.add_argument("--out", required=True, help="output head JSON")
    ap.add_argument("--positive-control", default=None,
                    help="reference head JSON that this refitter must reproduce; runs "
                         "FIRST and HALTs on failure")
    ap.add_argument("--positive-control-features", default=None,
                    help="features the reference head was fitted on (default: --features)")
    ap.add_argument("--positive-control-feature-key", dest="positive_control_feature_key",
                    default=None,
                    help="array name inside --positive-control-features (default: --feature-key). "
                         "Needed whenever the reference features and this arm's features use "
                         "DIFFERENT array names, which is the case for any arm that does not "
                         "inherit the Xp_CUEFREE_v3 literal. Without it the control could only "
                         "run in a separate invocation and would not travel inside the artifact.")
    ap.add_argument("--feature-key", default=DEFAULT_FEATURE_KEY,
                    help="array name; DEFAULTS TO Xp_CUEFREE_v3 FOR EVERY ARM because "
                         "t5_cuefree_probe.py hard-codes its arm tags (default: %(default)s)")
    ap.add_argument("--tol", type=float, default=1e-9,
                    help="positive-control tolerance (default: %(default)s)")
    ap.add_argument("--max-iter", type=int, default=1000,
                    help="lbfgs max_iter; the control reproduces at 100/1000/10000 alike")
    ap.add_argument("--assert-stem-sha256", default=None,
                    help="require choices.json to record this stem digest; FATAL if no "
                         "choices.json is reachable (an unfirable guard is not a guard)")
    ap.add_argument("--choices", default=None,
                    help="explicit choices.json (default: sibling of --features)")
    ap.add_argument("--expect-centring", default=FEED_GEOMETRY["centring"],
                    help="the centring this feature set was built with. Checked against "
                         "choices.json AND written into the head, so the artifact can never "
                         "misreport its own feed (default: %(default)s)")
    ap.add_argument("--features-canonical", default=None,
                    help="the canonical path --features was copied from; "
                         "recorded for the reader, never used to open anything")
    ap.add_argument("--stats-json", default=None,
                    help="stats.json from t5_cuefree_stats.py for this SAME features.npz; "
                         "supplies the diagnostic nested-CV fields the container prints")
    ap.add_argument("--pin-C", dest="pin_C", type=float, default=None,
                    help="PIN the regularisation strength to this INHERITED grid value instead "
                         "of taking the internal OOF curve's argmax. The curve is still computed "
                         "and written, with C_curve_argmax recording what it would have chosen. "
                         "Use this for any new encoder arm: selecting C on T5's 48 released "
                         "subjects is the operation that produced internal 1.0000 against a "
                         "hidden 0.4796.")
    ap.add_argument("--diagnostics-json", dest="diagnostics_json", default=None,
                    help="ALTERNATIVE to --stats-json for an arm whose sibling control feeds "
                         "(CUEFREE_rand / CUEFREE_HARM / NATIVE) were never computed. Must be a "
                         "t5_diagnostics/1 object carrying nested_cv_auroc, nested_cv_ci and "
                         "perm_p measured ON THIS ARM'S OWN FEATURES. The three unmeasured "
                         "control fields are written as null -- NEVER back-filled from another "
                         "arm, because a v3 control value on a primus head would be a fabricated "
                         "measurement.")
    ap.add_argument("--inheritance-from", dest="inheritance_from", default=None,
                    help="a reference head JSON (e.g. inference/t5_probe_head.json). Writes an "
                         "`inheritance` block that compares THIS head's procedural fields to "
                         "that head's, ONE FIELD AT A TIME, and marks each INHERITED / "
                         "FORCED-BY-ENCODER / DEVIATION. The point is that 'we inherited the "
                         "procedure' becomes a table a reader can check rather than a claim.")
    ap.add_argument("--caveat", default=None, help="extra caveat text (appended)")
    ap.add_argument("--sweep-note", default=None,
                    help="prior-evidence note recorded verbatim in `caveat.sweep_prediction`")
    A = ap.parse_args()

    grid = list(DEFAULT_C_GRID)

    # ---- 1. POSITIVE CONTROL, FIRST -------------------------------------------------
    control = None
    if A.positive_control:
        ref_feats = A.positive_control_features or A.features
        print("=" * 78)
        print("POSITIVE CONTROL — reproduce %s from %s" % (A.positive_control, ref_feats))
        print("=" * 78)
        # The control ALWAYS runs on the UNPINNED path, whatever --pin-C says: its job is to
        # prove this script is the shipped procedure, and the shipped procedure selects C. A
        # pinned control would be a different claim.
        ref_key = A.positive_control_feature_key or A.feature_key
        control = positive_control(A.positive_control, ref_feats, ref_key,
                                   grid, A.max_iter, A.tol, pin_C=None)
        for k in ("worst_abs_deviation", "worst_abs_deviation_by_field", "selected_C",
                  "reference_C", "c_curve_reproduced"):
            print("  %-32s %s" % (k, control[k]))
        if not control["pass"]:
            sys.stderr.write(
                "\nFATAL: POSITIVE CONTROL FAILED (worst deviation %.6g > tol %.6g, "
                "selected C %s vs reference %s).\n"
                "A refitter that cannot reproduce the shipped head from the shipped "
                "features is NOT a reimplementation of the shipped procedure -- any head "
                "it produced for another arm would be a different method wearing the same "
                "name. HALTING before the real fit, by design.\n"
                % (control["worst_abs_deviation"], A.tol,
                   control["selected_C"], control["reference_C"]))
            sys.exit(3)
        print("  CONTROL PASSED — worst deviation %.3g over scaler+coef+intercept+probs"
              "+C_curve\n" % control["worst_abs_deviation"])

    # ---- 2. the real fit --------------------------------------------------------------
    prov = check_choices(A.features, A.assert_stem_sha256, A.choices,
                         expect_centring=A.expect_centring)
    X, y, sids = load_features(A.features, A.feature_key)
    print("=" * 78)
    print("FIT — arm=%s  features=%s  key=%s  X=%s  n_pos=%d n_neg=%d"
          % (A.arm, A.features, A.feature_key, X.shape, int((y == 1).sum()),
             int((y == 0).sum())))
    print("      stem from choices.json: %s" % prov.get("stem_sha256"))
    print("=" * 78)
    if A.pin_C is not None:
        print("      C is PINNED at %g by inheritance; the curve below is DIAGNOSTIC ONLY and "
              "selects nothing." % A.pin_C)
    head = fit_head(X, y, sids, grid, A.max_iter, pin_C=A.pin_C)
    for row in head["C_curve"]:
        tag = ""
        if row[0] == head["C"]:
            tag = "   <== PINNED" if head["C_pinned"] else "   <== selected"
        elif head["C_pinned"] and row[0] == head["C_curve_argmax"]:
            tag = "   (curve argmax -- NOT used)"
        print("  C=%-8g mean OOF AUROC %.6f  sd %.6f%s" % (row[0], row[1], row[2], tag))
    if head["C_pinned"] and not head["C_curve_argmax_equals_pinned"]:
        print("      NOTE: the internal curve would have picked C=%g. The pin overrides it on "
              "purpose; the cost is visible in the two rows above."
              % head["C_curve_argmax"])

    out = dict(head)
    out["arm"] = A.arm
    # This used to update `out` from FEED_GEOMETRY unmodified, which hard-codes
    # centring="A_centroid" into EVERY head it writes — so a head refitted on a re-anchored feed
    # would have recorded a centring it was not fitted for. That was observed live on a head
    # refitted for a second encoder arm, which carried "centring": "A_centroid" regardless.
    out.update({**FEED_GEOMETRY, "centring": A.expect_centring})
    out["oof_auroc_at_selected_C"] = out.pop("_oof_auroc_at_selected_C")
    out["oof_sd_at_selected_C"] = out.pop("_oof_sd_at_selected_C")
    worst_n_iter = out.pop("_worst_lbfgs_n_iter")

    # ---- 3. diagnostic fields the CONTAINER READS ------------------------------------
    # task5_probe_predict.py prints head["nested_cv_auroc"] and head["nested_cv_ci"]; a
    # missing key raises inside its try/except and the wrapper falls back to a 0.5
    # probability -- which the contract gate then rejects. These are NOT decorative.
    if A.stats_json and A.diagnostics_json:
        sys.stderr.write("FATAL: --stats-json and --diagnostics-json are mutually exclusive; "
                         "two sources for the same fields is how a fabricated value gets in.\n")
        sys.exit(2)
    st = {}
    if A.diagnostics_json:
        dg = json.load(open(A.diagnostics_json))
        if dg.get("schema") != "t5_diagnostics/1":
            sys.stderr.write("FATAL: --diagnostics-json schema is %r, expected the literal "
                             "'t5_diagnostics/1'\n" % (dg.get("schema"),))
            sys.exit(2)
        for k in ("nested_cv_auroc", "nested_cv_ci", "perm_p", "features_sha256"):
            if dg.get(k) is None:
                sys.stderr.write("FATAL: --diagnostics-json is missing %s\n" % k)
                sys.exit(2)
        got_feat_sha = _sha256(A.features)
        if dg["features_sha256"] != got_feat_sha:
            sys.stderr.write(
                "FATAL: --diagnostics-json was measured on features_sha256 %s but --features "
                "hashes to %s. A diagnostic from a DIFFERENT feature matrix would be a "
                "fabricated measurement.\n" % (dg["features_sha256"], got_feat_sha))
            sys.exit(2)
        out["nested_cv_auroc"] = round(float(dg["nested_cv_auroc"]), 4)
        out["nested_cv_ci"] = [round(float(v), 4) for v in dg["nested_cv_ci"]]
        out["perm_p"] = round(float(dg["perm_p"]), 6)
        # NULL, never another arm's number. The container does not print these three.
        out["rand_encoder_control"] = None
        out["blur_matched_arm"] = None
        out["native_contrast"] = None
        out["controls_not_measured_for_this_arm"] = (
            "rand_encoder_control, blur_matched_arm and native_contrast require the "
            "CUEFREE_rand / CUEFREE_HARM / NATIVE sibling FEEDS, which were not computed for "
            "this arm. They are null rather than inherited: a v3 or cx_xmodal control value "
            "written onto this head would be a measurement that was never made.")
        out["pre_registered_verdict"] = dg.get("pre_registered_verdict") or VOID_VERDICT_TEMPLATE
        stats_src = A.diagnostics_json
        st = {"primary_arm": dg.get("arm"), "_source": "diagnostics-json"}
    elif A.stats_json:
        st = json.load(open(A.stats_json))
        arms = st.get("arms", {})
        primary = st.get("primary_arm", "CUEFREE_v3")
        a = arms.get(primary, {})
        out["nested_cv_auroc"] = round(float(a["outer_auroc"]), 4)
        out["nested_cv_ci"] = [round(float(v), 4) for v in a["ci95"]]
        out["perm_p"] = round(float(a["perm_p"]), 6)
        out["rand_encoder_control"] = round(float(arms["CUEFREE_rand"]["outer_auroc"]), 4)
        out["blur_matched_arm"] = round(float(arms["CUEFREE_HARM_v3"]["outer_auroc"]), 4)
        out["native_contrast"] = round(float(arms["NATIVE_v3"]["outer_auroc"]), 4)
        out["pre_registered_verdict"] = "%s (%s) — leaking: %s" % (
            st.get("verdict"), st.get("verdict_detail"),
            ", ".join(st.get("leaking_controls", []))) \
            if st.get("verdict") else VOID_VERDICT_TEMPLATE
        stats_src = A.stats_json
    else:
        sys.stderr.write("FATAL: one of --stats-json / --diagnostics-json is required. The "
                         "container reads nested_cv_auroc / nested_cv_ci and a KeyError there "
                         "silently degrades every case to the 0.5 fallback.\n")
        sys.exit(2)

    out["fit_provenance"] = {
        "fitted_by": "tools/fit_t5_probe_head.py",
        "features": A.features,
        # The path may be a local copy of the canonical file; the DIGEST is what makes the
        # claim checkable later, so it is recorded alongside and never instead.
        "features_sha256": _sha256(A.features),
        "features_canonical": A.features_canonical,
        "feature_key": A.feature_key,
        "feature_key_note": (
            "t5_cuefree_probe.py hard-codes its arm tags, so EVERY run writes its cue-free "
            "matrix under Xp_CUEFREE_v3 regardless of stem. The name is a stale literal; "
            "provenance is choices.json's stem_sha256, recorded here."),
        "n": int(len(y)), "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
        "C_grid": grid,
        "max_iter": A.max_iter,
        "worst_lbfgs_n_iter": worst_n_iter,
        "sklearn": __import__("sklearn").__version__,
        "numpy": np.__version__,
        "stats_json": stats_src,
        "stats_arm": st.get("primary_arm"),
        "choices": prov,
    }

    # ---- 3b. the field-by-field inheritance table ------------------------------------
    # Every procedural knob is listed with its value here, its value in the reference head, and
    # a verdict. A field whose values differ and which is NOT explicitly forced by the encoder
    # is marked DEVIATION -- so an accidental change cannot hide inside a paragraph of prose.
    if A.inheritance_from:
        ref = json.load(open(A.inheritance_from))
        FORCED = {
            "feature": "primus_m embed_dim is 864 where resenc_unet_b_clsreg's deepest stage is "
                       "320; the width is a property of the encoder under test",
        }
        rows = []
        for field in ("C", "C_selection", "C_curve", "feature", "iso_mm", "box_vox", "box_mm",
                      "centring", "pre_registered_verdict"):
            mine, theirs = out.get(field), ref.get(field)
            if field == "C_selection":
                verdict = ("PIN OF THE INHERITED VALUE" if out.get("C_pinned")
                           else "INHERITED")
            elif field == "C_curve":
                verdict = ("SAME PROCEDURE, DIFFERENT DATA -- both curves are 6 grid points from "
                           "the identical repeated-5-fold pooled-OOF recipe; the NUMBERS differ "
                           "because the features differ, which is the comparison")
                mine, theirs = "6 grid points", "6 grid points"
            elif mine == theirs:
                verdict = "INHERITED (identical value)"
            elif field in FORCED:
                verdict = "FORCED BY ENCODER: " + FORCED[field]
            else:
                verdict = "DEVIATION -- justify or fix"
            rows.append({"field": field, "this_arm": mine, "reference": theirs,
                         "verdict": verdict})
        deviations = [r["field"] for r in rows if r["verdict"].startswith("DEVIATION")]
        out["inheritance"] = {
            "reference_head": os.path.relpath(A.inheritance_from)
                              if not os.path.isabs(A.inheritance_from) else A.inheritance_from,
            "reference_head_sha256": _sha256(A.inheritance_from),
            "reference_arm": ref.get("arm"),
            "fitted_by_the_same_script": "tools/fit_t5_probe_head.py, whose "
                                         "--positive-control re-derives the SHIPPED v3 head from "
                                         "the SHIPPED v3 features; see `positive_control`",
            "fields": rows,
            "n_deviations": len(deviations),
            "deviation_fields": deviations,
            "what_this_does_NOT_claim": (
                "Nothing about hidden-set performance, and nothing about whether the probe reads "
                "anatomy rather than the geometry confound. Inheriting a procedure is a software "
                "claim."),
        }
        print("\n  INHERITANCE TABLE vs %s" % A.inheritance_from)
        for r in rows:
            print("    %-24s %s" % (r["field"], r["verdict"]))
        print("    deviations: %d %s" % (len(deviations), deviations))

    caveat = {
        "confound_is_in_the_feed_not_the_encoder": (
            "The v3 probe's PRE-REGISTERED gate returned VOID (VOID-PREPROC) on "
            "mask_mm_ax0/1/2, n_zero_fed and n_zero_raw. Those scalars are properties of "
            "the fixed-mm box on the head-mask centroid — the FEED — not of the encoder, "
            "so swapping the stem cannot remove them and this arm inherits the verdict "
            "unchanged."),
        "geometry_scalars_alone_beat_the_probe": (
            "The five flagged geometry scalars alone, with NO image features at all, "
            "score 0.876–0.906. Any image-feature AUROC at or below that is not evidence "
            "of anatomy being read."),
        "never_call_this_cue_free": (
            "No number in this file, and no hidden-set score obtained with it, may be "
            "described as cue-free."),
        "in_sample_auroc_is_a_fit_artifact": (
            "1.0 is what a 320-d linear model does to 48 points. It is kept ONLY as the "
            "per-subject equivalence target for the container gate, never as a score."),
        "oof_is_diagnostic_only": (
            "oof_auroc_at_selected_C and nested_cv_auroc are internal, n=48, and inherit "
            "the VOID verdict above. They do not forecast a hidden-set score."),
    }
    if A.sweep_note:
        caveat["sweep_prediction"] = A.sweep_note
    if A.caveat:
        caveat["extra"] = A.caveat
    out["caveat"] = caveat
    if control is not None:
        # A refit that silently produced the reference head's own coefficients would mean
        # the wrong feature matrix was read (the array-name trap above is exactly how that
        # happens). Record the distance so "this is a different head" is a measurement.
        ref_coef = np.asarray(json.load(open(A.positive_control))["coef"], dtype=np.float64)
        got_coef = np.asarray(out["coef"], dtype=np.float64)
        control["reference_coef_len"] = int(ref_coef.shape[0])
        control["this_coef_len"] = int(got_coef.shape[0])
        if got_coef.shape == ref_coef.shape:
            control["coef_l2_distance_from_reference"] = float(np.linalg.norm(got_coef - ref_coef))
            control["coef_elementwise_equal_to_reference"] = bool(
                np.array_equal(got_coef, ref_coef))
        else:
            # A width mismatch is the STRONGEST available statement that this is not the
            # reference head -- the two vectors cannot even be subtracted. Recording it as a
            # measured incompatibility beats crashing on a broadcast error.
            control["coef_l2_distance_from_reference"] = None
            control["coef_elementwise_equal_to_reference"] = False
            control["coef_width_differs_from_reference"] = True
        out["positive_control"] = control

    ordered = {k: out[k] for k in FIELD_ORDER if k in out}
    ordered.update({k: v for k, v in out.items() if k not in ordered})
    with open(A.out, "w") as fh:
        json.dump(ordered, fh, indent=1)
        fh.write("\n")
    print("\nwrote %s" % A.out)
    print("  arm=%s  C=%s  OOF@C=%.4f  in_sample_auroc=%.4f  nested_cv_auroc=%.4f"
          % (ordered["arm"], ordered["C"], ordered["oof_auroc_at_selected_C"],
             ordered["in_sample_auroc"], ordered["nested_cv_auroc"]))
    print("  pre_registered_verdict: %s" % ordered["pre_registered_verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
