#!/usr/bin/env python3
"""
Task 5 — CLS003 Polymicrogyria (binary classification), single-modality (T1).

AUTHORITATIVE contract (FOMO26 Synapse wiki 640840):
    flags : --t1 --output   (the single-T1 flag, same as Task 3)
    output: .txt softmax probability of the positive class (NOT a discrete label)
    model : cls_reg, input_channels=1, output_channels=2

v2: preprocessing matches asparagus finetune val/test (RAS + z-norm + CenterCrop(128³),
GPU + bf16) via predict_base — see docs/submission_runbook.md §6b.
"""
import argparse
import os
import sys

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from predict_base import load_model, clsreg_logits, write_txt, get_case_id, CLSREG_TARGET, DEFAULT_CKPT, DEFAULT_OUTPUT


def main():
    parser = argparse.ArgumentParser(description="Task 5 CLS003 Polymicrogyria — binary cls")
    parser.add_argument("--t1", required=True, help="T1 NIfTI input")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output dir (default /output)")
    parser.add_argument("--model_ckpt", default=DEFAULT_CKPT, help="Checkpoint (default /app/model.ckpt)")
    args = parser.parse_args()

    model = load_model(args.model_ckpt, model_type="cls_reg", input_channels=1, output_channels=2)
    logits = clsreg_logits(model, [args.t1], target_size=CLSREG_TARGET)  # (1, 2)
    prob = torch.softmax(logits, dim=-1)[0, 1].item()  # P(positive) — NEVER argmax (AUROC metric)

    out_path = write_txt(args.output, prob)  # --output is the exact .txt file path
    print(f"[task5] prob={prob:.6f} -> {out_path}")


if __name__ == "__main__":
    main()
