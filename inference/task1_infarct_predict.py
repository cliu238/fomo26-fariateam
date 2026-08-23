#!/usr/bin/env python3
"""
Task 1 -- CLS002 Infarct, 6-SEED LATE-FUSION ENSEMBLE.

CLI contract (as specified by the FOMO26 organizers): flags --flair --adc --dwi --t2s --swi
--output; the evaluator ALWAYS supplies flair+adc+dwi plus EXACTLY ONE of t2s/swi.
--t2s/--swi are accepted-but-never-required-not-stacked (the head has no 4th/5th channel;
defining them prevents an argparse SystemExit against the evaluator). Output is a single .txt
softmax probability of the positive class (NEVER argmax -- the metric is AUROC). Modality
stacking order is [flair, adc, dwi].

WHAT THIS SHIPS. Six fixed internal checkpoints, /app/model_seed{0..5}.ckpt -- NO --model_ckpt
flag (there is no single checkpoint to override). Each is a late-fusion (late_fusion=True,
2.0 mm-iso conform) finetune of ONE of the six pre-registered seeds 0-5, resolved
PROGRAMMATICALLY at build time from the seed->run mapping via asparagus's own detect_id --
never hand-transcribed into this file.

THE ENSEMBLE MATH IDENTITY (stated explicitly so a future reader does not "simplify" this into
something else): for 2-class logits [logit_neg, logit_pos],
    softmax(mean_over_seeds(raw_2vector_logits))[1] == sigmoid(mean_over_seeds(logit_pos - logit_neg))
exactly, because the mean is linear and softmax(a, b)[1] = sigmoid(b - a) identically. This
wrapper therefore averages the raw (1, 2) logits tensors across the 6 checkpoints and softmaxes
ONCE at the end -- the simplest code, matching every other wrapper's style. An independently
coded reference implementation instead averages the 6 per-seed SCALAR MARGINS and applies
sigmoid once. Both implement the SAME pre-registered "logit mean, never probability mean" rule
(measured superiority on leakage-clean data: AUROC 0.7596 vs 0.7019 for probability averaging);
a disagreement between the two implementations signals a real bug (wrong checkpoint order, a
dropped seed, a wrong axis, a missing no_grad()/eval()) -- not a legitimate alternate
convention.

NEVER imports predict_base.load_model -- that builds the EARLY-fusion default, which would
load silently and wrongly for a late-fusion head. Loading is done here by
load_late_fusion_asserted(), a STRICT (exactly 450/450 tensors, no fuzz factor) late-fusion
loader: a submission artifact must not tolerate a partial load.

From predict_base.py (imported UNCHANGED): clsreg_logits() runs the full RAS-reorient ->
optional spacing conform -> CPU_clsreg_val_test_transforms_crop -> GPU+bf16 forward pipeline on
an ALREADY-CONSTRUCTED model and returns float32 (1, 2) logits on CPU; it does not care how the
model was built or loaded, so passing this file's late-fusion net through it is safe and
already inherits the cross-modality grid guard (needed here because T1 stacks 3 modalities).
"""
import argparse
import os
import sys

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from predict_base import clsreg_logits, write_txt, CLSREG_TARGET, DEFAULT_OUTPUT
from asparagus.modules.networks.resenc_unet import resenc_unet_b_clsreg

# This head's own trained-and-inferred spacing (its finetune set was materialized at 2.0 mm
# iso). Defined LOCALLY, exactly like task2_meningioma_predict.py's own ARM_B_TARGET_SPACING --
# deliberately NOT added to predict_base.py's shared T3_TRAINED_SPACING/T4_TRAINED_SPACING block,
# which carries only the two conform opt-ins that predict_base itself documents.
ARM_D_TARGET_SPACING = (2.0, 2.0, 2.0)

# Six fixed internal checkpoint paths -- replaces --model_ckpt entirely. Populated at build time
# from the seed-matched best.ckpt of each of the 6 pre-registered seeds (0-5), never
# hand-transcribed.
SEED_CKPTS = [f"/app/model_seed{i}.ckpt" for i in range(6)]


def load_late_fusion_asserted(ckpt_path):
    """Build the late-fusion net and load ckpt_path with a STRICT full-load assert.

    Requires EXACTLY 450/450 tensors matched with zero shape mismatches -- no tolerance factor,
    because this is a submission artifact feeding the hidden set, not a research comparison.
    Key-cleaning below is byte-identical to predict_base.load_model's own loop (strip a leading
    "model.", strip any "_orig_mod." substring) -- copied verbatim, never reinvented, so this
    loader's notion of a "matching" key can never silently diverge from what the other wrappers
    consider a match.
    """
    net = resenc_unet_b_clsreg(
        input_channels=3, output_channels=2, dimensions="3D", late_fusion=True
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    cleaned = {}
    for k, v in state_dict.items():
        nk = k
        if nk.startswith("model."):
            nk = nk[len("model."):]
        nk = nk.replace("_orig_mod.", "")
        cleaned[nk] = v

    own = net.state_dict()
    matched = [k for k, v in cleaned.items() if k in own and own[k].shape == v.shape]
    shape_bad = [k for k, v in cleaned.items() if k in own and own[k].shape != v.shape]

    if len(shape_bad) != 0 or len(matched) != len(own) or len(own) != 450:
        print(f"FATAL strict-load-assert failed for {ckpt_path}: "
              f"model tensors={len(own)} (expected 450) matched={len(matched)} "
              f"shape_bad={len(shape_bad)}", file=sys.stderr)
        raise SystemExit(
            f"task1_ensD_predict: {ckpt_path} did not strictly full-load "
            f"(matched={len(matched)}/{len(own)}, shape_bad={len(shape_bad)}, required 450/450)"
        )

    net.load_state_dict(
        {k: v for k, v in cleaned.items() if k in own and own[k].shape == v.shape},
        strict=False,
    )
    net.eval()
    return net


def main():
    parser = argparse.ArgumentParser(
        description="Task 1 CLS002 Infarct -- 6-seed late-fusion ensemble"
    )
    parser.add_argument("--flair", required=True, help="FLAIR NIfTI (stacked, channel 0)")
    parser.add_argument("--adc", required=True, help="ADC NIfTI (stacked, channel 1)")
    parser.add_argument("--dwi", required=True, help="DWI NIfTI (stacked, channel 2)")
    parser.add_argument("--t2s", required=False, default=None, help="T2* NIfTI (accepted, NOT stacked)")
    parser.add_argument("--swi", required=False, default=None, help="SWI NIfTI (accepted, NOT stacked)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output dir (default /output)")
    args = parser.parse_args()

    logit_sum = None
    per_seed_probs = []
    for i, ckpt_path in enumerate(SEED_CKPTS):
        model = load_late_fusion_asserted(ckpt_path)
        # Stack ONLY the 3 trained modalities IN TRAINED ORDER [flair, adc, dwi].
        logits = clsreg_logits(
            model, [args.flair, args.adc, args.dwi],
            target_size=CLSREG_TARGET, target_spacing=ARM_D_TARGET_SPACING,
        )  # (1, 2) float32 CPU
        per_seed_probs.append(torch.softmax(logits, dim=-1)[0, 1].item())
        logit_sum = logits if logit_sum is None else logit_sum + logits
        del model

    mean_logits = logit_sum / len(SEED_CKPTS)
    prob = torch.softmax(mean_logits, dim=-1)[0, 1].item()  # P(positive) -- NEVER argmax (AUROC metric)

    out_path = write_txt(args.output, prob)  # --output is the exact .txt file path

    per_seed_str = " ".join(f"seed{i}={p:.6f}" for i, p in enumerate(per_seed_probs))
    print(f"[task1_ensD] per-seed probs: {per_seed_str}")
    print(f"[task1_ensD] ensemble prob={prob:.6f} -> {out_path}")


if __name__ == "__main__":
    main()
