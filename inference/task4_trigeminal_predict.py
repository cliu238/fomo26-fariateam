#!/usr/bin/env python3
"""
Task 4 -- SEG010 Trigeminal, K-FOLD 3-MEMBER LOGIT-MEAN ENSEMBLE.

K-FOLD SCREEN. A K=8 cross-validation retrain of the T4 seg head from the pretrained stem
preserved every fold's `best.ckpt`. An offline screen scored 5 of the 8 folds -- three were
excluded as stale leftovers with no matching preserved checkpoint, never silently assumed
present -- each on ONLY its own held-out subjects (never a fixed 8-subject set from a different
split), pooled to an honest n=25 read, and ranked every usable fold by its own held-out mean-fg
DSC.

BINDING CONSTRAINT -- 3 MEMBERS. The member count is capped by the organizers' 120 s/case time
budget, not by accuracy. Two measured timing points exist for this exact T4 seg wrapper shape:
a 5-member build measured 136.91 s worst-case container wall time (a FAIL against the 120 s
budget), and its 3-member replacement measured 89.43 s, a clean PASS with 25.5% margin.
Solving the two points gives ~23.74 s per ensemble member plus ~18.2 s fixed overhead, so a
6-member T4 ensemble would land near 160 s -- a near-certain timeout. This k-fold candidate is
capped at 3 members for the identical reason, enforced by a hard ceiling in the screening
script that selects the membership.

MEMBERSHIP (top 3 of the 5 screened folds, ranked by own-held-out mean-fg DSC):

    fold   held-out mean_fg DSC (n=5)   held-out mean_fg NSD@1mm (n=5)   rank
    5      0.5683                        0.8274                          1 (selected)
    2      0.5028                        0.7521                          2 (selected)
    0      0.4662                        0.7668                          3 (selected)
    1      0.4481                        0.7337                          4 (excluded -- timing cap)
    4      0.4255                        0.7060                          5 (excluded -- timing cap)

HONESTY CAVEAT (do not drop this if this file is ever revised again): each fold's own held-out
read is n=5 subjects, with per-fold standard errors of 0.03-0.10. Every ADJACENT pairwise gap in
the ranking above (fold 5 vs 2: 0.0655; fold 2 vs 0: 0.0366; fold 0 vs 1: 0.0181) is smaller
than at least one of the two folds' own per-fold SE -- this ranking is directionally
informative, NOT statistically decisive at n=5/fold. The 3-of-5 membership above is a real,
honest, timing-budget-driven choice, never a claim these 3 folds are provably superior to folds
1 and 4. Separately, the screen's PRIMARY finding (k-fold retraining ALONE, before any
ensembling, pooled across all 5 usable folds' own held-out cells, n=25) is a modest,
directionally positive delta over the single-split recipe (mean_fg DSC 0.4822 vs 0.4657, ~0.53x
pooled SE) -- real but not decisive.

Checkpoint provenance: these are the PRESERVED k-fold checkpoints, resolved by DIRECT PATH
(never asparagus's `detect_id`, since they are not `run_id=<N>` run directories; they were
copied out of that convention specifically to survive the training harness's own cleanup).
Baked into `/app/model_fold{0,1,2}.ckpt` with the positional index in RANKED order, i.e.
`model_fold0.ckpt` = fold 5 (rank 1), `model_fold1.ckpt` = fold 2 (rank 2), `model_fold2.ckpt`
= fold 0 (rank 3). The naming pattern is deliberately distinct from the single-split
candidate's, so the two sets of checkpoints can never be confused even if both are ever staged
in the same working directory.

2-flag CLI contract (as specified by the FOMO26 organizers): `--t2 --output`. `--model_ckpt` is
DROPPED entirely (fixed internal FOLD_CKPTS instead). Output is a single `.nii.gz` MULTICLASS
mask {0=bg, 1=nerve, 2=vessel}, SAME dims+affine as the input.

*** THIS WRAPPER OPTS IN TO THE INFERENCE-TIME SPACING CONFORM (T4_TRAINED_SPACING). ***
This wrapper and task3_brainage_predict.py are the two that needed the conform at inference
ALONE, their finetuning sets having already sat at a single spacing (task1 and task2 conform
here too, but their finetuning data was re-materialized to match). SEG010 was
finetuned on 40/40 subjects at ~0.5 mm, so the head never saw a second geometry, and a fixed
160-voxel sliding window spans 160 mm at 1.0 mm input but only 80 mm at 0.5 mm. The conform is
applied to the working grid; the averaged LOGITS are resampled back to the native RAS grid
before argmax (see below), so the written mask still matches the input's own dims and affine.
It is an exact no-op on already-0.5 mm input.

THE ENSEMBLE MATH IDENTITY (stated explicitly so a future reader does not "simplify" this into
something else): logit mean, never probability mean, never mask majority-vote. Average the raw
per-class logits across the N checkpoints (N=3 here) and argmax ONCE at the end.

WHY THE SEG PATH IS REIMPLEMENTED LOCALLY. `predict_base.seg_predict_mask()` has no seam to
intercept pre-argmax logits, so this wrapper reimplements the seg inference path here: the
checkpoint-independent stages (RAS stack + spacing conform, the seg test transform, the pad-box
arithmetic) run ONCE; the model-dependent stages (the sliding-window forward pass + the
pad-crop reversal) run PER CHECKPOINT, accumulating a `logit_sum` on the WORKING grid; then the
reverse-spacing-conform and the argmax run ONCE on the averaged logits, and the final
RAS->original reorient runs ONCE. `reverse_conform(mean(logits)) == mean(reverse_conform(
logits))` exactly, by linearity of trilinear interpolation and of the arithmetic mean -- an
independently coded reference implementation computes the SAME ensemble in the OPPOSITE order
(reverse-conform per checkpoint, THEN sum) specifically to exercise that identity. Every stage
copied from `predict_base.py` below carries a citing comment; this file never modifies
`predict_base.py` itself.

Strict full-load assert per checkpoint (`load_seg_asserted`): computed DYNAMICALLY from the
freshly-built `resenc_unet_b`'s own `state_dict()` -- never a hardcoded expected tensor count.

Two pre-argmax side-cars are written per case (never altering the primary `--output` contract):
(1) `<output-stem>.logit_stats.json`, a small per-class {mean,std,min,max} summary;
(2) `<output-stem>.mean_logits.npy`, the FULL pre-argmax mean-logit tensor (float32, shape
[3, D, H, W]) -- this is what the ensemble-equivalence check compares, voxel by voxel. Both are
diagnostic additions only, never read by the organizers' harness.

Sequential load -> infer -> `del model`, never simultaneous residency.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F
from nibabel.orientations import io_orientation, ornt_transform, apply_orientation

from predict_base import (  # noqa: E402
    _stack_raw_ras, T4_TRAINED_SPACING, SEG_PATCH, DEFAULT_OUTPUT, write_seg_nii,
)
from asparagus.modules.transforms.presets.train import CPU_seg_test_transforms  # noqa: E402
from asparagus.modules.networks.resenc_unet import resenc_unet_b  # noqa: E402

# Top 3 of the 5 screened k-fold folds (held-out ranking above), positional index =
# RANKED ORDER (0 = rank-1 fold 5, 1 = rank-2 fold 2, 2 = rank-3 fold 0) -- baked into
# /app/model_fold{0,1,2}.ckpt at build time, resolved there via each fold's preserved,
# PREDICTABLE path (never detect_id -- see module docstring).
FOLD_CKPTS = [f"/app/model_fold{i}.ckpt" for i in range(3)]


def load_seg_asserted(ckpt_path):
    """Build the T4 seg net (resenc_unet_b, input_channels=1, output_channels=3) and load
    ckpt_path with a STRICT full-load assert. Key-cleaning is byte-identical to
    predict_base.load_model's own loop (strip a leading "model.", strip any "_orig_mod."
    substring) -- copied verbatim, never reinvented -- but tightened to a hard assert.

    The assert is computed DYNAMICALLY from `net.state_dict()` -- no hardcoded expected tensor
    count anywhere.
    """
    net = resenc_unet_b(dimensions="3D", input_channels=1, output_channels=3)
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

    if len(shape_bad) != 0 or len(matched) != len(own):
        print(f"FATAL strict-load-assert failed for {ckpt_path}: "
              f"model tensors={len(own)} matched={len(matched)} shape_bad={len(shape_bad)}",
              file=sys.stderr)
        raise SystemExit(
            f"task4_kfold3_predict: {ckpt_path} did not strictly full-load "
            f"(matched={len(matched)}/{len(own)}, shape_bad={len(shape_bad)}, "
            f"required {len(own)}/{len(own)})"
        )

    net.load_state_dict(
        {k: v for k, v in cleaned.items() if k in own and own[k].shape == v.shape},
        strict=False,
    )
    net.eval()
    return net


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _side_car_paths(output_path):
    """Derive the two diagnostic side-car paths from --output: same directory, the .nii.gz
    suffix replaced by .logit_stats.json / .mean_logits.npy. Never alters the primary --output
    contract. The reference implementation and the equivalence check duplicate this derivation
    rather than importing it -- all three must independently agree on it."""
    out = str(output_path)
    if out.endswith(".nii.gz"):
        stem = out[: -len(".nii.gz")]
    else:
        stem = os.path.splitext(out)[0]
    return stem + ".logit_stats.json", stem + ".mean_logits.npy"


def main():
    parser = argparse.ArgumentParser(
        description="Task 4 SEG010 Trigeminal -- k-fold 3-member logit-mean ensemble "
                    "(membership screened on per-fold-own-held-out DSC/NSD)"
    )
    parser.add_argument("--t2", required=True, help="T2 NIfTI (single input modality)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output dir (default /output)")
    parser.add_argument("--dump-logits", action="store_true",
                        help="Also write the full pre-argmax mean-logit tensor beside the mask. "
                             "This can reach ~1 GB per case at 0.5 mm. The build we submitted "
                             "wrote it unconditionally; it is opt-in here so it cannot flood an "
                             "evaluator output directory.")
    args = parser.parse_args()

    # ---- ONE-TIME stages: checkpoint-independent, run once regardless of member count -------
    # predict_base._stack_raw_ras -- IMPORTED directly, identical for every member, never touches a model.
    img, ras, orig = _stack_raw_ras([args.t2], target_spacing=T4_TRAINED_SPACING)
    # working grid (post-conform) vs native grid (pre-conform) bookkeeping, as in predict_base.
    ras_spatial = tuple(int(s) for s in img.shape[1:])
    native_ras_spatial = tuple(int(s) for s in ras.shape[:3])
    # the asparagus seg test transform (z-norm + min-pad-up, no crop), as in predict_base.
    tf = CPU_seg_test_transforms(patch_size=tuple(SEG_PATCH), normalize=True)
    padded = tf({"image": img})["image"]

    # pad_box (leading, trailing) per spatial dim -- copied verbatim from predict_base.
    pad_box = []
    for o, n in zip(ras_spatial, padded.shape[1:]):
        tot = int(n) - int(o)
        lead = tot // 2
        pad_box += [lead, tot - lead]

    x = padded.unsqueeze(0).contiguous().float()  # (1, C, X', Y', Z')
    dev = _device()
    x = x.to(dev)

    # ---- PER-MEMBER stages: the actual ensemble point ---------------------------------------
    logit_sum = None
    per_member_fg_voxels = []
    for i, ckpt_path in enumerate(FOLD_CKPTS):
        model = load_seg_asserted(ckpt_path)
        model = model.to(dev)
        with torch.no_grad():
            if dev == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # the forward pass, PER MEMBER.
                    logits = model.sliding_window_predict(data=x, patch_size=list(SEG_PATCH), overlap=0.5)
            else:
                logits = model.sliding_window_predict(data=x, patch_size=list(SEG_PATCH), overlap=0.5)
        logits = logits.float().cpu()  # (1, n_cls, X', Y', Z')

        # reverse Torch_Pad, PER MEMBER -- copied verbatim from predict_base.
        s = logits.shape
        logits = logits[
            :, :,
            pad_box[0]: s[2] - pad_box[1],
            pad_box[2]: s[3] - pad_box[3],
            pad_box[4]: s[4] - pad_box[5],
        ]

        member_mask = torch.argmax(logits, dim=1).squeeze(0).numpy().astype(np.uint8)
        per_member_fg_voxels.append(int((member_mask > 0).sum()))
        print(f"[task4_kfold3] member{i} ckpt={ckpt_path} fg_voxels={per_member_fg_voxels[-1]}")

        logit_sum = logits if logit_sum is None else logit_sum + logits
        del model  # sequential load -> infer -> del, never simultaneous residency

    mean_logits = logit_sum / len(FOLD_CKPTS)

    # ---- ONCE, on the AVERAGED logits: reverse the spacing conform (as in predict_base) -----
    # Exact no-op when no conform was applied (grids already equal). Mathematically identical to
    # the reference script's per-member reverse-then-sum order (both are linear operators).
    if ras_spatial != native_ras_spatial:
        mean_logits = F.interpolate(
            mean_logits, size=native_ras_spatial, mode="trilinear", align_corners=False
        )

    # Two side-cars, written BEFORE argmax while mean_logits is still the final native-grid,
    # pre-argmax tensor -- see module docstring. Never alters the primary --output contract.
    stats_path, npy_path = _side_car_paths(args.output)
    per_class_stats = {}
    for c in (0, 1, 2):
        chan = mean_logits[0, c]
        per_class_stats[str(c)] = {
            "mean": float(chan.mean()),
            "std": float(chan.std()),
            "min": float(chan.min()),
            "max": float(chan.max()),
        }
    per_class_stats["per_member_fg_voxels"] = per_member_fg_voxels
    with open(stats_path, "w") as fh:
        json.dump(per_class_stats, fh, indent=2)

    if args.dump_logits:
        mean_logits_np = mean_logits[0].numpy().astype(np.float32)  # (3, D, H, W)
        np.save(npy_path, mean_logits_np)

    # ---- ONCE: argmax (THE step that must stay OUT of the per-checkpoint path) --------------
    mask_ras = torch.argmax(mean_logits, dim=1).squeeze(0).numpy().astype(np.uint8)

    # ---- ONCE: reorient RAS -> original -- copied verbatim from predict_base ----------------
    back = ornt_transform(io_orientation(ras.affine), io_orientation(orig.affine))
    mask_orig = apply_orientation(mask_ras, back).astype(np.uint8)

    out_path = write_seg_nii(args.output, mask_orig, orig)  # --output is the exact .nii.gz file path
    print(f"[task4_kfold3] ensemble fg_voxels={int((mask_orig > 0).sum())} "
          f"labels={sorted(set(int(v) for v in mask_orig.flatten()))} -> {out_path}")
    print(f"[task4_kfold3] wrote side-cars: {stats_path} {npy_path}")


if __name__ == "__main__":
    main()
