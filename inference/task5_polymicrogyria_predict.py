#!/usr/bin/env python3
"""
Task 5 — CLS003 Polymicrogyria, CUE-FREE FROZEN-PROBE variant.

CONTRACT (as specified by the FOMO26 organizers):
    flags : --t1 --output       (--output is the exact per-case OUTPUT FILE path)
    output: .txt scalar probability of the positive class

WHAT DIFFERS FROM THE FINETUNED TASK-5 VARIANT
----------------------------------------------
The finetuned variant runs a finetuned classification head on the container's whole-volume
z-score + fixed 128-VOXEL CenterCrop. That head learned a shortcut rather than the
pathology: on the released subjects the acquisition geometry alone is highly predictive (a
zero-padding band whose presence is strongly imbalanced between the two classes; header-derived
coverage reaches AUROC 0.925 with no image content at all), and the head scored 0.4796 - below
chance - on the hidden validation set.

Here: /app/model.ckpt is the PRETRAINED STEM (byte-identical to the file tasks 6 and 7 ship, so
the single-encoder provenance requirement is satisfied trivially), frozen, feeding a
fixed-MILLIMETRE 104 mm box on the head-mask centroid, read out by a linear probe whose
coefficients are baked into /app/t5_probe_head.json.

EVIDENCE, and the verdict against it — both belong next to the claim:
  nested-CV outer AUROC 0.7625 [0.6372, 0.9149], label-permutation p = 0.0100,
  random-weight-encoder control 0.5062, blur-matched arm 0.7701, cue-carrying native feed 0.8500.
  ⚠️ The PRE-REGISTERED gate returned VOID (VOID-PREPROC): mask_mm and n_zero still track the
  label. What bounds that residual route is the random-encoder control — a random encoder reads
  this feed at 0.5062 versus 0.5722 on the cue-carrying feed, so the residual can account for
  ~0.01-0.05, not the 0.26 above chance. This container is an instrument, not a proven fix.
  `in_sample_auroc` in the head JSON is 1.000 because a 320-d linear model separates 48 points
  perfectly; it is a FIT ARTIFACT kept only as the per-subject equivalence target, never a score.

NEVER exits non-zero on a per-case failure: no output file forfeits the attempt, so any unexpected
condition still writes a probability (0.5) and prints a loud diagnostic.
"""
import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from predict_base import write_txt, DEFAULT_OUTPUT
import t5_probe_feed as PF

DEFAULT_HEAD = "/app/t5_probe_head.json"
DEFAULT_CKPT = "/app/model.ckpt"


def main():
    parser = argparse.ArgumentParser(
        description="Task 5 CLS003 Polymicrogyria — cue-free frozen probe")
    parser.add_argument("--t1", required=True, help="T1 NIfTI input")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Exact output .txt file path")
    parser.add_argument("--model_ckpt", default=DEFAULT_CKPT,
                        help="v3 pretrained stem (default /app/model.ckpt)")
    parser.add_argument("--head", default=DEFAULT_HEAD, help="Fitted probe head JSON")
    parser.add_argument("--dump_feature", default=None,
                        help="Debug/equivalence only: write the 320-d feature to this .npy")
    args = parser.parse_args()

    # Deliberately CPU fp32 — the probe's features were computed that way and a standardized
    # 320-d linear model does not survive bf16. ~2.2 s/forward at 160^3, budget is 120 s.
    torch.set_grad_enabled(False)

    prob = 0.5
    try:
        head = json.load(open(args.head))
        print("[task5probe] head: C=%s feature=%s box=%s vox @ %s mm iso | nested-CV %.4f "
              "%s | PRE-REGISTERED VERDICT: %s"
              % (head["C"], head["feature"], head["box_vox"], head["iso_mm"],
                 head["nested_cv_auroc"], head["nested_cv_ci"], head["pre_registered_verdict"]))
        if not PF.scipy_ok():
            print("[task5probe] ⚠️  WARNING: scipy is NOT importable. The head mask falls back to a "
                  "bare threshold, which shifts the centroid and therefore the crop. The features "
                  "were fitted WITH the largest-connected-component cleanup. Results are NOT "
                  "equivalent to the measured probe.")
        model, n_enc = PF.load_stem_encoder(args.model_ckpt)
        print("[task5probe] v3 stem encoder loaded exactly: %d encoder keys, 0 missing, "
              "0 unexpected" % n_enc)

        feat = PF.feature_320d(model, args.t1)
        prob, logit = PF.probe_probability(feat, head)
        print("[task5probe] logit=%.6f prob=%.6f" % (logit, prob))

        if args.dump_feature:
            import numpy as np
            np.save(args.dump_feature, feat)
            print("[task5probe] feature -> %s" % args.dump_feature)

    except Exception:                                                   # noqa: BLE001
        print("[task5probe] ⚠️  FAILED — writing the 0.5 fallback so a file still exists. "
              "A missing output forfeits the case.", file=sys.stderr)
        traceback.print_exc()

    out_path = write_txt(args.output, prob)
    print("[task5probe] prob=%.6f -> %s" % (prob, out_path))


if __name__ == "__main__":
    main()
