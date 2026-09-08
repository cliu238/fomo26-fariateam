#!/usr/bin/env python3
"""
Task 1 — CLS002 Infarct (binary classification), MULTI-MODALITY (3 channels).

AUTHORITATIVE contract (FOMO26 Synapse wiki 640840):
    flags : --flair --adc --dwi --t2s --swi --output   (evaluator ALWAYS passes all 5)
    output: .txt softmax probability of the positive class (NOT a discrete label)
    model : cls_reg, input_channels=3, output_channels=2

Stacks ONLY [flair, adc, dwi] (the 3 trained modalities, in order); --t2s/--swi are
accepted-but-ignored (the head has no 4th/5th channel; defining them prevents an argparse
SystemExit against the evaluator). --dwi is the FOMO26 flag (maps to the b1000 modality).

v2: preprocessing now matches asparagus finetune val/test (RAS + z-norm + CenterCrop(128³),
GPU + bf16) via predict_base — see predict_base.py header / docs/submission_runbook.md §6b.
"""
import argparse
import os
import sys

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from predict_base import load_model, clsreg_logits, write_txt, get_case_id, CLSREG_TARGET, DEFAULT_CKPT, DEFAULT_OUTPUT


def main():
    parser = argparse.ArgumentParser(description="Task 1 CLS002 Infarct — binary cls (3-modality)")
    parser.add_argument("--flair", required=True, help="FLAIR NIfTI (stacked, channel 0)")
    parser.add_argument("--adc", required=True, help="ADC NIfTI (stacked, channel 1)")
    parser.add_argument("--dwi", required=True, help="DWI NIfTI (stacked, channel 2)")
    parser.add_argument("--t2s", required=False, default=None, help="T2* NIfTI (accepted, NOT stacked)")
    parser.add_argument("--swi", required=False, default=None, help="SWI NIfTI (accepted, NOT stacked)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output dir (default /output)")
    parser.add_argument("--model_ckpt", default=DEFAULT_CKPT, help="Checkpoint (default /app/model.ckpt)")
    args = parser.parse_args()

    model = load_model(args.model_ckpt, model_type="cls_reg", input_channels=3, output_channels=2)

    # Stack ONLY the 3 trained modalities IN TRAINED ORDER [flair, adc, dwi].
    logits = clsreg_logits(model, [args.flair, args.adc, args.dwi], target_size=CLSREG_TARGET)  # (1, 2)
    prob = torch.softmax(logits, dim=-1)[0, 1].item()  # P(positive) — NEVER argmax (AUROC metric)

    out_path = write_txt(args.output, prob)  # --output is the exact .txt file path
    print(f"[task1] prob={prob:.6f} -> {out_path}")


if __name__ == "__main__":
    main()
