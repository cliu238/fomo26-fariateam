#!/usr/bin/env python3
"""
Task 2 — SEG009i Meningioma (binary segmentation), MULTI-MODALITY (2 channels).

The head this wrapper ships was finetuned on a 1.0 mm-isotropic-conformed materialization of
the Task 2 finetune set. A fold-model NSD read showed that recipe beating the unconformed one
on BOTH DSC and NSD, at every tolerance, under both aggregation conventions. That comparison
used 8 per-arm cross-validation heads; this wrapper ships the single head trained on the full
80/10/10 split, because a submission container needs one head, not eight fold heads.

Contract (as specified by the FOMO26 organizers):
    flags : --flair --dwi --t2s --swi --output   (evaluator passes all 4 modality flags)
    output: .nii.gz BINARY mask {0,1}, SAME dims+affine as the input.
    model : seg, input_channels=2, output_channels=2 (binary -> argmax).

Stacks ONLY [flair, dwi] (the 2 trained modalities, in order); --t2s/--swi are
accepted-but-ignored (defining them prevents an argparse SystemExit). --dwi is the FOMO26
flag (maps to the b1000 modality).

THE SPACING CONFORM: this wrapper opts into the 1.0 mm-iso conform (ARM_B_TARGET_SPACING below)
instead of predict_base's default no-op (target_spacing omitted -> None). The finetune set is
materialized at exactly target_spacing=[1.0, 1.0, 1.0], so this wrapper's head was finetuned
entirely on 1.0 mm-iso data -- inference must conform to the same geometry to match what the
model was trained on (the same "one-geometry-finetune-set" mechanism documented for T3/T4 in
predict_base.py's GEOMETRY FIX header, applied here to Task 2).
"""
import argparse
import os
import sys

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predict_base import load_model, seg_predict_mask, write_seg_nii, get_case_id, SEG_PATCH, DEFAULT_CKPT, DEFAULT_OUTPUT

# The finetune set's own materialized spacing -- the head this wrapper ships was finetuned
# entirely on it (full 80/10/10 split).
ARM_B_TARGET_SPACING = (1.0, 1.0, 1.0)


def main():
    parser = argparse.ArgumentParser(description="Task 2 arm-B SEG009i Meningioma — binary seg (2-modality, 1mm-iso conform)")
    parser.add_argument("--flair", required=True, help="FLAIR NIfTI (stacked, channel 0)")
    parser.add_argument("--dwi", required=True, help="DWI NIfTI (stacked, channel 1)")
    parser.add_argument("--t2s", required=False, default=None, help="T2* NIfTI (accepted, NOT stacked)")
    parser.add_argument("--swi", required=False, default=None, help="SWI NIfTI (accepted, NOT stacked)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output dir (default /output)")
    parser.add_argument("--model_ckpt", default=DEFAULT_CKPT, help="Checkpoint (default /app/model.ckpt)")
    args = parser.parse_args()

    model = load_model(args.model_ckpt, model_type="seg", input_channels=2, output_channels=2)

    # Stack ONLY the 2 trained modalities IN TRAINED ORDER [flair, dwi]; reverse -> input grid.
    # target_spacing=ARM_B_TARGET_SPACING conforms the working grid to the 1.0mm-iso geometry
    # this head was finetuned on; the logits round-trip back to the native RAS grid before
    # argmax inside seg_predict_mask, so the written mask still matches the input's own
    # dims+affine (same contract every other task honors).
    mask, reference_nii = seg_predict_mask(
        model, [args.flair, args.dwi], patch_size=SEG_PATCH, target_spacing=ARM_B_TARGET_SPACING
    )

    out_path = write_seg_nii(args.output, mask, reference_nii)  # --output is the exact .nii.gz file path
    print(f"[task2_armB] fg_voxels={int((mask > 0).sum())} -> {out_path}")


if __name__ == "__main__":
    main()
