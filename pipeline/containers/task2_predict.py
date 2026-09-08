#!/usr/bin/env python3
"""
Task 2 — SEG009 Meningioma (binary segmentation), MULTI-MODALITY (2 channels).

AUTHORITATIVE contract (FOMO26 Synapse wiki 640840):
    flags : --flair --dwi --t2s --swi --output   (evaluator passes all 4 modality flags)
    output: .nii.gz BINARY mask {0,1}, SAME dims+affine as the input.
    model : seg, input_channels=2, output_channels=2 (binary → argmax).

Stacks ONLY [flair, dwi] (the 2 trained modalities, in order); --t2s/--swi are
accepted-but-ignored (defining them prevents an argparse SystemExit). --dwi is the FOMO26
flag (maps to the b1000 modality).

v2: seg inference now matches asparagus trainer.test (RAS + z-norm + min-pad-up, then
`model.sliding_window_predict(patch=160, overlap=0.5)` under GPU bf16, then unpad + reorient
the mask back to the input grid/affine) via predict_base — fixes the v1 CPU/float32/no-crop
path. See predict_base.py header / docs/submission_runbook.md §6b.
"""
import argparse
import os
import sys

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predict_base import load_model, seg_predict_mask, write_seg_nii, get_case_id, SEG_PATCH, DEFAULT_CKPT, DEFAULT_OUTPUT


def main():
    parser = argparse.ArgumentParser(description="Task 2 SEG009 Meningioma — binary seg (2-modality)")
    parser.add_argument("--flair", required=True, help="FLAIR NIfTI (stacked, channel 0)")
    parser.add_argument("--dwi", required=True, help="DWI NIfTI (stacked, channel 1)")
    parser.add_argument("--t2s", required=False, default=None, help="T2* NIfTI (accepted, NOT stacked)")
    parser.add_argument("--swi", required=False, default=None, help="SWI NIfTI (accepted, NOT stacked)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output dir (default /output)")
    parser.add_argument("--model_ckpt", default=DEFAULT_CKPT, help="Checkpoint (default /app/model.ckpt)")
    args = parser.parse_args()

    model = load_model(args.model_ckpt, model_type="seg", input_channels=2, output_channels=2)

    # Stack ONLY the 2 trained modalities IN TRAINED ORDER [flair, dwi]; reverse → input grid.
    mask, reference_nii = seg_predict_mask(model, [args.flair, args.dwi], patch_size=SEG_PATCH)

    out_path = write_seg_nii(args.output, mask, reference_nii)  # --output is the exact .nii.gz file path
    print(f"[task2] fg_voxels={int((mask > 0).sum())} -> {out_path}")


if __name__ == "__main__":
    main()
