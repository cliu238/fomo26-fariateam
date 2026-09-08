#!/usr/bin/env python3
"""
Tasks 6 + 7 — SHARED embedding wrapper (linear-probe + fairness).

AUTHORITATIVE contract (FOMO26 Synapse wiki 640840):
    flags : --input --output      (Tasks 6 AND 7 consume the SAME encoder representation)
    output: 1D .npy embedding per case (feature_dim=320 for resenc_unet_b_clsreg).

ONE wrapper serves BOTH task queues — the build copies this same file to /app/predict.py in
the task-6 .sif AND the task-7 .sif (6 distinct predict.py → 7 .sif).

v2: matches the official fomo-lp embedding example — RAS + z-norm + CenterCrop(160³) (NOT the
v1 full-volume / zero-pad-to-64), encode → global-avg-pool → 1D, on GPU under bf16. The 160³
crop is what the FOMO26 linear probe expects. See predict_base.py / docs/submission_runbook.md §6b.
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predict_base import load_model, embed, write_npy, get_case_id, EMB_TARGET, DEFAULT_CKPT, DEFAULT_OUTPUT


def _resolve_cases(input_path):
    """--input may be a single NIfTI file OR a directory of cases. Yield (case_id, path)."""
    if os.path.isdir(input_path):
        paths = sorted(glob.glob(os.path.join(input_path, "*.nii.gz")))
        paths += sorted(glob.glob(os.path.join(input_path, "*.nii")))
        for p in paths:
            yield get_case_id(p), p
    else:
        yield get_case_id(input_path), input_path


def main():
    parser = argparse.ArgumentParser(description="Tasks 6+7 shared embedding — 1D .npy per case")
    parser.add_argument("--input", required=True, help="NIfTI file OR a directory of cases")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output dir (default /output)")
    parser.add_argument("--model_ckpt", default=DEFAULT_CKPT, help="Checkpoint (default /app/model.ckpt)")
    args = parser.parse_args()

    # Encoder only via _encode; output_channels is irrelevant to the embedding.
    model = load_model(args.model_ckpt, model_type="cls_reg", input_channels=1, output_channels=2)

    # The evaluator passes ONE --input file + ONE --output .npy path → write to args.output.
    # If --input is a directory (multi-case fallback), write each to <output parent>/<case>.npy.
    cases = list(_resolve_cases(args.input))
    multi = len(cases) > 1
    out_dir = os.path.dirname(str(args.output)) or "."
    for case_id, path in cases:
        emb = embed(model, [path], target_size=EMB_TARGET)   # 1D, dim=320
        dest = os.path.join(out_dir, f"{case_id}.npy") if multi else args.output
        out_path = write_npy(dest, emb)                       # asserts ndim==1
        print(f"[task67] case={case_id} dim={emb.shape[0]} -> {out_path}")


if __name__ == "__main__":
    main()
