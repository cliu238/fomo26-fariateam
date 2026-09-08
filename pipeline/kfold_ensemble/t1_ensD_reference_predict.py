#!/usr/bin/env python3
"""
t1_ensD_reference_predict.py -- INDEPENDENT reference computation for G-equiv (an earlier task
an earlier task). This is an internal debugging tool, NOT the evaluator contract: it is bind-mounted
into a running task1_ensD.sif at gate time (never baked into the image) and invoked by
cluster/t1_ensD_equivalence.py, never by the FOMO26 evaluator. It must NEVER be confused with a
real predict.py -- its CLI omits --t2s/--swi and its output is JSON, never a bare .txt scalar.

WHY THIS FILE EXISTS. cluster/t1_ensD_equivalence.py's whole purpose is to prove that
containers/task1_ensD_predict.py's live output matches an INDEPENDENTLY-CODED computation of the
same pre-registered ensemble rule -- not merely a second call into the same function. This file
therefore re-implements the late-fusion checkpoint loader from scratch (does NOT import
load_late_fusion_asserted from task1_ensD_predict.py) and computes the ensemble the LITERAL way
docs/t1_geometry_delta_ens_20260807.md / cluster/t1_arms/analyze_t1_delta_ens.py's
ensemble_logit_mean() defines it: mean of the 6 per-seed scalar MARGINS, then ONE sigmoid --
rather than task1_ensD_predict.py's mean-of-raw-(1,2)-logits-then-softmax-once. Both are the SAME
pre-registered "logit mean, never probability mean" rule:

    softmax(mean_over_seeds(raw_2vector_logits))[1] == sigmoid(mean_over_seeds(logit_pos - logit_neg))

exactly, because the mean is linear and softmax(a, b)[1] = sigmoid(b - a) identically -- see
containers/task1_ensD_predict.py's module docstring for the full identity statement and
cluster/t1_ensD_equivalence.py's --selftest for a numeric proof on synthetic data. A disagreement
between this file's output and the container's own signals a REAL bug (wrong checkpoint order, a
dropped seed, a wrong axis, a missing no_grad()/eval()), never a legitimate alternate convention.

Runs via `apptainer exec --bind <this file's dir>:<this file's dir> --bind $FOMO_ROOT:$FOMO_ROOT
<task1_ensD.sif> python <this file's dir>/t1_ensD_reference_predict.py <flags>` -- i.e. INSIDE
the exact same image containers/task1_ensD_predict.py runs in, so that a disagreement can only be
a logic bug, never a software-stack difference (an earlier task lesson: comparing a container's
output against a DIFFERENT stack, e.g. the Mac or a different GPU architecture, manufactures a
spurious constant offset -- docs/t67_centred_val_ship_decision_20260807.md).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, "/app")

import torch

from predict_base import clsreg_logits, CLSREG_TARGET  # noqa: E402
from asparagus.modules.networks.resenc_unet import resenc_unet_b_clsreg  # noqa: E402

ARM_D_TARGET_SPACING = (2.0, 2.0, 2.0)
SEED_CKPTS = [f"/app/model_seed{i}.ckpt" for i in range(6)]


def _load_late_fusion_independent(ckpt_path):
    """Independently re-implemented late-fusion loader -- deliberately NOT imported from
    containers/task1_ensD_predict.py's load_late_fusion_asserted, so this file tests against an
    independent computation rather than the artifact calling itself. The key-cleaning step
    (strip a leading "model.", strip any "_orig_mod." substring) is the same MECHANICAL
    normalization every wrapper in this project applies to a Lightning checkpoint -- there is no
    alternate convention to diverge on there, so re-deriving it here (rather than importing a
    shared helper) is what "independent" means: an independently-written function that happens
    to apply the same necessary normalization, not a disguised call to the same code path.
    """
    net = resenc_unet_b_clsreg(
        input_channels=3, output_channels=2, dimensions="3D", late_fusion=True
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    cleaned = {}
    for k, v in raw.items():
        nk = k[len("model."):] if k.startswith("model.") else k
        nk = nk.replace("_orig_mod.", "")
        cleaned[nk] = v

    own = net.state_dict()
    matched = {k: v for k, v in cleaned.items() if k in own and own[k].shape == v.shape}
    shape_bad = [k for k, v in cleaned.items() if k in own and own[k].shape != v.shape]

    # THE LOAD ASSERTION IS THE POINT (cluster/t1_arms/t1_arms_private_eval.py's own words). A
    # reference computation that silently misloads is worse than no reference at all -- it could
    # make G-equiv PASS by comparing two independently-wrong numbers.
    if shape_bad or len(matched) != len(own) or len(own) != 450:
        print(f"FATAL reference-loader strict-load-assert failed for {ckpt_path}: "
              f"model tensors={len(own)} (expected 450) matched={len(matched)} "
              f"shape_bad={len(shape_bad)}", file=sys.stderr)
        raise SystemExit(
            f"t1_ensD_reference_predict: {ckpt_path} did not strictly full-load "
            f"(matched={len(matched)}/{len(own)}, shape_bad={len(shape_bad)}, required 450/450)"
        )

    net.load_state_dict(matched, strict=False)
    net.eval()
    return net


def main():
    ap = argparse.ArgumentParser(
        description="INTERNAL G-equiv reference for task1_ensD.sif -- NOT the evaluator "
                    "contract (no --t2s/--swi, JSON output, never a bare .txt scalar)."
    )
    ap.add_argument("--flair", required=True)
    ap.add_argument("--adc", required=True)
    ap.add_argument("--dwi", required=True)
    ap.add_argument("--output", required=True, help="JSON output path (NOT a submission .txt)")
    args = ap.parse_args()

    per_seed_margins = []
    for i, ckpt_path in enumerate(SEED_CKPTS):
        model = _load_late_fusion_independent(ckpt_path)
        logits = clsreg_logits(
            model, [args.flair, args.adc, args.dwi],
            target_size=CLSREG_TARGET, target_spacing=ARM_D_TARGET_SPACING,
        )  # (1, 2) float32 CPU
        margin_i = (logits[0, 1] - logits[0, 0]).item()
        per_seed_margins.append(margin_i)
        print(f"[reference] seed{i} ckpt={ckpt_path} margin={margin_i:.6f}")
        del model

    ensemble_margin = sum(per_seed_margins) / len(per_seed_margins)
    prob = torch.sigmoid(torch.tensor(ensemble_margin)).item()

    print(f"[reference] ensemble_margin={ensemble_margin:.6f} prob={prob:.6f}")

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w") as fh:
        json.dump(
            {"prob": prob, "margin": ensemble_margin, "per_seed_margins": per_seed_margins},
            fh, indent=2,
        )
    print(f"[reference] wrote {args.output}")


if __name__ == "__main__":
    main()
