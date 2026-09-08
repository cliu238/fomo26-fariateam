#!/usr/bin/env python3
"""
task4_ens3_reference_predict.py -- INDEPENDENT reference computation for G-equiv (Phase 16 gap
closure 16-06b, replacing the 5-seed task4_ens5 variant that FAILED its G-timing gate). This is
an internal debugging tool, NOT the evaluator contract: it is bind-mounted into a running
task4_ens3.sif at gate time (never baked into the image) and invoked by the REUSED (unforked)
cluster/task4_ens5_equivalence.py, never by the FOMO26 evaluator. It must NEVER be confused with
a real predict.py -- it is not, and never will be, /app/predict.py.

WHY THIS FILE EXISTS. The equivalence gate's whole purpose is to prove that
containers/task4_ens3_predict.py's live output matches an INDEPENDENTLY-CODED computation of the
SAME pre-registered ensemble rule (D-09: logit mean, never probability mean, argmax once) -- not
merely a second call into the same function. This file therefore re-implements the seg
checkpoint loader from scratch (does NOT import load_seg_asserted from
containers/task4_ens3_predict.py) and computes the ensemble in a DIFFERENT ORDER: reverse-conform
EACH seed's logits to the native grid INDIVIDUALLY, then sum, then argmax once -- vs. the
wrapper's sum-then-reverse-conform-once. Both are the SAME rule because trilinear interpolation
and the arithmetic mean are both linear operators:

    reverse_conform(mean_over_seeds(logits)) == mean_over_seeds(reverse_conform(logits))

exactly (an internal record's derivation; cluster/task4_ens5_equivalence.py's --selftest proves the
identity numerically on synthetic data -- reused unforked, the identity does not depend on
ensemble size). A real disagreement between this file's output and the container's own signals a
bug (wrong checkpoint order, a dropped seed, a wrong pad-crop axis, a missing no_grad()/eval()),
never a legitimate alternate convention.

MEMBERSHIP: the SAME 3 run_ids as containers/task4_ens3_predict.py (555613, 690109, 972105 --
selected on an earlier plan's held-out DSC/NSD complementarity finding, which OVERTURNED an
earlier val-curve-only pick of 740683; see that file's module docstring for the full table,
provenance, and the honesty caveat that individual-seed differences are all << 1 SE_proxy).

Runs via `apptainer exec --bind <this file's dir>:<this file's dir> --bind $FOMO_ROOT:$FOMO_ROOT
<task4_ens3.sif> python <this file's dir>/task4_ens3_reference_predict.py --t2 ... --output ...`
-- i.e. INSIDE the exact same image containers/task4_ens3_predict.py runs in, so a disagreement
can only be a logic bug, never a software-stack difference (an earlier task lesson: comparing a
container's output against a DIFFERENT stack, e.g. the Mac or a different GPU architecture,
manufactures a spurious constant offset).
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

from predict_base import _stack_raw_ras, T4_TRAINED_SPACING, SEG_PATCH, write_seg_nii  # noqa: E402
from asparagus.modules.transforms.presets.train import CPU_seg_test_transforms  # noqa: E402
from asparagus.modules.networks.resenc_unet import resenc_unet_b  # noqa: E402

# 3 of the 5 archived v3-stem seeds (D-11) -- same fixed baked paths as
# containers/task4_ens3_predict.py, same run_id order (555613, 690109, 972105).
SEED_CKPTS = [f"/app/model_seed{i}.ckpt" for i in range(3)]


def _side_car_paths(output_path):
    """Derive the two side-car paths from an --output NIfTI path: same directory, the .nii.gz
    suffix replaced. Duplicated (not imported) from containers/task4_ens3_predict.py -- both
    files must independently agree on this trivial string derivation."""
    out = str(output_path)
    if out.endswith(".nii.gz"):
        stem = out[: -len(".nii.gz")]
    else:
        stem = os.path.splitext(out)[0]
    return stem + ".logit_stats.json", stem + ".mean_logits.npy"


def _load_seg_independent(ckpt_path):
    """Independently re-implemented seg loader -- deliberately NOT imported from
    containers/task4_ens3_predict.py's load_seg_asserted, so this file tests against an
    independent computation rather than the artifact calling itself. The key-cleaning step
    (strip a leading "model.", strip any "_orig_mod." substring) is the same MECHANICAL
    normalization every wrapper in this project applies to a Lightning checkpoint -- there is no
    alternate convention to diverge on there, so re-deriving it here is what "independent" means:
    an independently-written function that happens to apply the same necessary normalization,
    not a disguised call to the same code path.

    STRICT full-load assert, computed dynamically from the freshly-built net's own state_dict()
    -- NO hardcoded tensor count (T4's resenc_unet_b(input_channels=1, output_channels=3) has a
    different tensor count than T1's late-fusion net; do not carry T1's magic number over).
    """
    net = resenc_unet_b(dimensions="3D", input_channels=1, output_channels=3)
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

    # THE LOAD ASSERTION IS THE POINT -- a reference computation that silently misloads is
    # worse than no reference at all, since it could make G-equiv PASS by comparing two
    # independently-wrong numbers.
    if shape_bad or len(matched) != len(own):
        print(f"FATAL reference-loader strict-load-assert failed for {ckpt_path}: "
              f"model tensors={len(own)} matched={len(matched)} shape_bad={len(shape_bad)}",
              file=sys.stderr)
        raise SystemExit(
            f"task4_ens3_reference_predict: {ckpt_path} did not strictly full-load "
            f"(matched={len(matched)}/{len(own)}, shape_bad={len(shape_bad)}, "
            f"required {len(own)}/{len(own)})"
        )

    net.load_state_dict(matched, strict=False)
    net.eval()
    return net


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser(
        description="INTERNAL G-equiv reference for task4_ens3.sif -- NOT the evaluator "
                    "contract. Reverse-conforms EACH seed's logits individually before "
                    "accumulating (vs. the wrapper's sum-then-reverse-conform-once)."
    )
    ap.add_argument("--t2", required=True, help="T2 NIfTI (single input modality)")
    ap.add_argument("--output", required=True, help="output .nii.gz path (internal gate use only)")
    args = ap.parse_args()

    # ---- ONE-TIME stages: checkpoint-independent utilities, REUSED verbatim (same as the
    # wrapper) -- re-deriving RAS reorientation independently would be pointless duplication,
    # not genuine independence. The ensemble-specific accumulation order below is the thing
    # actually under test. ------------------------------------------------------------------
    img, ras, orig = _stack_raw_ras([args.t2], target_spacing=T4_TRAINED_SPACING)  # predict_base.py:304
    ras_spatial = tuple(int(s) for s in img.shape[1:])                              # predict_base.py:306
    native_ras_spatial = tuple(int(s) for s in ras.shape[:3])                       # predict_base.py:307
    tf = CPU_seg_test_transforms(patch_size=tuple(SEG_PATCH), normalize=True)       # predict_base.py:308
    padded = tf({"image": img})["image"]                                            # predict_base.py:309

    # pad_box (leading, trailing) per spatial dim -- copied verbatim from predict_base.py:311-318,
    # same as the wrapper's own copy (a checkpoint-independent utility, not the ensemble math
    # under test).
    pad_box = []
    for o, n in zip(ras_spatial, padded.shape[1:]):
        tot = int(n) - int(o)
        lead = tot // 2
        pad_box += [lead, tot - lead]

    x = padded.unsqueeze(0).contiguous().float()  # (1, C, X', Y', Z')
    dev = _device()
    x = x.to(dev)

    # ---- THE ENSEMBLE MATH UNDER TEST, IN A DIFFERENT ORDER FROM THE WRAPPER: reverse the pad
    # crop AND the spacing conform for EACH SEED INDIVIDUALLY, then accumulate on the NATIVE
    # grid (sum_native). ------------------------------------------------------------------------
    sum_native = None
    per_seed_fg_voxels = []
    for i, ckpt_path in enumerate(SEED_CKPTS):
        model = _load_seg_independent(ckpt_path)
        model = model.to(dev)
        with torch.no_grad():
            if dev == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model.sliding_window_predict(data=x, patch_size=list(SEG_PATCH), overlap=0.5)
            else:
                logits = model.sliding_window_predict(data=x, patch_size=list(SEG_PATCH), overlap=0.5)
        logits = logits.float().cpu()  # (1, n_cls, X', Y', Z')

        # reverse Torch_Pad -- copied verbatim from predict_base.py:330-337.
        s = logits.shape
        logits = logits[
            :, :,
            pad_box[0]: s[2] - pad_box[1],
            pad_box[2]: s[3] - pad_box[3],
            pad_box[4]: s[4] - pad_box[5],
        ]

        # THIS SEED ALONE: reverse the spacing conform to the native grid IMMEDIATELY, before
        # accumulating -- the wrapper instead sums first and reverses ONCE on the mean. Both
        # orders are mathematically identical (linearity of trilinear interpolation + mean).
        if ras_spatial != native_ras_spatial:
            logits_native = F.interpolate(
                logits, size=native_ras_spatial, mode="trilinear", align_corners=False
            )
        else:
            logits_native = logits

        seed_mask_native = torch.argmax(logits_native, dim=1).squeeze(0).numpy().astype(np.uint8)
        fg = int((seed_mask_native > 0).sum())
        per_seed_fg_voxels.append(fg)
        print(f"[reference] seed{i} ckpt={ckpt_path} fg_voxels_native={fg}")

        sum_native = logits_native if sum_native is None else sum_native + logits_native
        del model  # sequential load -> infer -> del, never simultaneous residency

    mean_logits_native = sum_native / len(SEED_CKPTS)

    # Two side-cars, written BEFORE argmax -- identical JSON shape/naming to the wrapper's own,
    # computed from THIS SCRIPT'S OWN mean_logits_native (the two .mean_logits.npy pairs are
    # what makes a true per-voxel pre-argmax comparison possible at all).
    stats_path, npy_path = _side_car_paths(args.output)
    per_class_stats = {}
    for c in (0, 1, 2):
        chan = mean_logits_native[0, c]
        per_class_stats[str(c)] = {
            "mean": float(chan.mean()),
            "std": float(chan.std()),
            "min": float(chan.min()),
            "max": float(chan.max()),
        }
    per_class_stats["per_seed_fg_voxels"] = per_seed_fg_voxels
    with open(stats_path, "w") as fh:
        json.dump(per_class_stats, fh, indent=2)

    mean_logits_np = mean_logits_native[0].numpy().astype(np.float32)  # (3, D, H, W)
    np.save(npy_path, mean_logits_np)

    # ONCE: argmax, then reorient RAS -> original (copied verbatim from predict_base.py:347-351).
    mask_ras = torch.argmax(mean_logits_native, dim=1).squeeze(0).numpy().astype(np.uint8)
    back = ornt_transform(io_orientation(ras.affine), io_orientation(orig.affine))
    mask_orig = apply_orientation(mask_ras, back).astype(np.uint8)

    out_path = write_seg_nii(args.output, mask_orig, orig)
    print(f"[reference] ensemble fg_voxels={int((mask_orig > 0).sum())} -> {out_path}")
    print(f"[reference] wrote side-cars: {stats_path} {npy_path}")


if __name__ == "__main__":
    main()
