#!/usr/bin/env python3
"""
Task 3 — REGR002 Brain age (scalar regression), single-modality (T1).

Contract (as specified by the FOMO26 organizers):
    flags : --t1 --output
    output: .txt scalar (years), written from the regression logit directly
    model : cls_reg, input_channels=1, output_channels=1   (SCALAR head — NEVER 2)

Preprocessing matches the asparagus finetune val/test path (RAS + z-norm + CenterCrop(128³),
GPU + bf16) via predict_base.

*** THIS WRAPPER OPTS IN TO THE INFERENCE-TIME SPACING CONFORM (T3_TRAINED_SPACING). ***
This wrapper and task4_trigeminal_predict.py are the two that needed the conform at inference
ALONE: their finetuning sets already sat at a single spacing, so no retraining was required.
(task1 and task2 also conform here, but their finetuning data was re-materialized at the same
fixed spacing, so for them train and test were already made to agree the other way round.)
The conform is the single most consequential engineering result in this release.

Why: the input is conformed to the trained 1.0 mm isotropic spacing BEFORE the CenterCrop.
REGR002 was finetuned on 494/494 subjects at exactly 1.0 mm, so the head never saw a second
geometry; without the conform the fixed 128-VOXEL crop captures a different anatomical extent
at every other spacing. The organizers confirmed that T3 test data is delivered at native
acquisition spacing with no resample, and the first, unconformed attempt scored at the chance
floor (MAE 14.48, CORR 0.239). Controlled probe: 1x1x5 mm input gives MAE 18.24 / CORR 0.507
with a near-constant predictor, and conforming it back recovers MAE 5.65 / CORR 0.936.
The conform is an exact no-op on already-1 mm input, so the matched case is unchanged.
"""
import argparse
import os
import sys

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predict_base import (
    load_model, clsreg_logits, write_txt, get_case_id,
    CLSREG_TARGET, T3_TRAINED_SPACING, DEFAULT_CKPT, DEFAULT_OUTPUT,
)


def main():
    parser = argparse.ArgumentParser(description="Task 3 REGR002 Brain age — scalar regression")
    parser.add_argument("--t1", required=True, help="T1 NIfTI input")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output dir (default /output)")
    parser.add_argument("--model_ckpt", default=DEFAULT_CKPT, help="Checkpoint (default /app/model.ckpt)")
    args = parser.parse_args()

    # SCALAR reg head: output_channels=1 (NEVER 2).
    model = load_model(args.model_ckpt, model_type="cls_reg", input_channels=1, output_channels=1)
    logits = clsreg_logits(
        model, [args.t1],
        target_size=CLSREG_TARGET,
        target_spacing=T3_TRAINED_SPACING,   # conform to the trained 1.0 mm before cropping
    )  # (1, 1)
    age = float(logits[0, 0].item())  # scalar years, directly from the reg logit

    out_path = write_txt(args.output, age)  # --output is the exact .txt file path
    print(f"[task3] age={age:.4f} -> {out_path}")


if __name__ == "__main__":
    main()
