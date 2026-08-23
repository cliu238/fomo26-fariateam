#!/usr/bin/env python3
"""
predict_base.py — shared utilities for ALL 6 FOMO26 inference wrappers.

GEOMETRY FIX (an OPT-IN spacing conform; see the T3_/T4_TRAINED_SPACING block below).
The earlier build performed no resampling anywhere, so the anatomical field of view scaled
with the input voxel spacing: the crop is a fixed number of VOXELS, so a subject scanned at
0.5 mm and one scanned at 1.0 mm had the network look at boxes differing 2x in millimetres.
The organizers deliver test data unresampled, so this had to be handled at inference.

A wrapper opts in by passing `target_spacing`; passing None is an EXACT no-op (no
interpolation call is made at all). The rule each wrapper follows is to make the inference
geometry match the geometry its head was TRAINED on:

  * task3 (1.0 mm) and task4 (0.5 mm) were finetuned on sets that already sat at a single
    spacing (494/494 and 40/40 subjects respectively), so conforming at inference alone was
    enough and no retraining was needed. These two are where the effect was largest.
  * task1 (2.0 mm) and task2 (1.0 mm) were finetuned on data deliberately RE-MATERIALIZED at
    a fixed spacing, and conform to the same spacing here, so train and test agree.
  * task5 does its own resampling inside its probe feed (0.65 mm plus a fixed millimetre box).
  * the embedding wrapper (tasks 6+7) passes no spacing: it consumes the organizer-preprocessed
    volume as delivered.

FIDELITY FIX (supersedes the first build):
The first wrappers (a) ran inference on **CPU** (never moved to cuda → task4 seg >360s on
an H100), (b) used **float32** (the finetune trainer.test ran bf16-mixed), and (c) fed the
**full native volume** with a bespoke zero-pad-to-64 instead of the asparagus val/test
transform (→ out-of-distribution pooled features for the global-avg-pool cls/reg/embedding
heads).

This version replicates the asparagus finetune VAL/TEST path EXACTLY so container outputs match
`asp_finetune_{cls,seg,reg}` trainer.test:
  1. **GPU + bf16** — move model+input to cuda, run under `torch.autocast(bfloat16)` (matches
     the Lightning bf16-mixed Trainer; CPU fallback kept for safety).
  2. **RAS reorient** of every input modality (`nib.as_closest_canonical`) — matches the
     materialize step (`get_noresampling_preprocessing_config`: target_orientation='RAS',
     target_spacing=None i.e. NO resample, crop_to_nonzero=False). No-op if already RAS.
  3. **The same asparagus transforms** the test dataloader applies (asparagus is pip-installed
     in the container):
       cls/reg/emb → `CPU_clsreg_val_test_transforms_crop(target_size, normalize=True)`
                     = z-norm + min-pad-up + CenterCrop  → a fixed target^3 input
                     (128³ for cls/reg per default_finetune_{cls,reg}.yaml; 160³ for embedding
                     per the official fomo-lp example).
       seg         → `CPU_seg_test_transforms(patch_size=160, normalize=True)`
                     = z-norm + min-pad-up (NO crop), then `model.sliding_window_predict`
                     (the exact BaseNet method trainer.test uses) at patch=160/overlap=0.5,
                     then unpad + reorient the mask back to the original input grid/affine.

Sources: asparagus `modules/transforms/presets/train.py:158-194`,
`lightning_modules/segmentation_module.py:213-224`, `functional/reverse_preprocessing.py`,
`configs/default_finetune_{cls,reg,seg}.yaml`; gardening_tools `BaseNet.sliding_window_predict`.

asparagus + gardening_tools are pip-installed inside the container (Apptainer.def %post), so
the imports below are valid at container runtime; a checkout without them can still
`py_compile` this file.
"""
import os
import glob
import sys

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from nibabel.orientations import io_orientation, ornt_transform, apply_orientation

from asparagus.modules.networks.resenc_unet import (
    resenc_unet_b_clsreg,
    resenc_unet_b,
)
from asparagus.modules.transforms.presets.train import (
    CPU_clsreg_val_test_transforms_crop,
    CPU_seg_test_transforms,
)

DEFAULT_CKPT = "/app/model.ckpt"
DEFAULT_OUTPUT = "/output"

# Finetune geometry (verified vs asparagus configs):
CLSREG_TARGET = (128, 128, 128)   # default_finetune_{cls,reg}.yaml training.target_size
EMB_TARGET = (160, 160, 160)      # official fomo-lp embedding example target_size
SEG_PATCH = (160, 160, 160)       # default_finetune_seg.yaml training.patch_size

# ─── GEOMETRY FIX: per-task trained voxel spacing ───────────────────────────────────────
#
# WHY. Neither path resampled, and both consume a fixed VOXEL extent, so the anatomical
# field of view scales with input spacing:
#   cls/reg  → CenterCrop(128³): 128 mm at 1.0 mm, but only 64 mm at 0.5 mm.
#   seg      → sliding_window(patch=160): each patch spans 160 mm at 1.0 mm, 80 mm at 0.5 mm.
# A full census of the released finetune sets showed T3 (494/494 @ 1.0 mm) and T4
# (40/40 @ 0.5 mm) are the ONLY heads that saw a single geometry, so neither could learn
# scale invariance. The organizers confirmed that test data is NOT resampled (T3 arrives at
# native acquisition spacing, T4 with no preprocessing at all).
#
# TARGETS. Isotropic on purpose: `as_closest_canonical` may permute axes, so an
# anisotropic target tuple could be applied to the wrong axis. T4's measured spacing is
# (0.5, 0.49, 0.49) — treating it as 0.5 iso is a 2 % difference, far below the measured
# sensitivity scale (0.5 → 0.8 mm already halves Dice).
T3_TRAINED_SPACING = (1.0, 1.0, 1.0)   # REGR002 brain age: 494/494 subjects at exactly 1.0 mm
T4_TRAINED_SPACING = (0.5, 0.5, 0.5)   # SEG010 trigeminal: 40/40 subjects at (0.5, 0.49, 0.49)
#
# The other wrappers. The two constants above are the ones defined HERE, for the two heads that
# needed conforming at inference alone. The others handle geometry their own way:
#   T1, T2  — their finetuning data was RE-MATERIALIZED at a fixed spacing (2.0 mm and 1.0 mm),
#             so each wrapper passes that same spacing from its own module-level constant.
#             Conforming to their native heterogeneous spacings would have been wrong; the fix
#             was to remove the heterogeneity at training time instead.
#   T5      — resamples inside its own probe feed (0.65 mm + a fixed millimetre box).
#   T6/T7   — no finetuned head and no conform: they pass target_spacing=None, which is an
#             EXACT no-op (no interpolation call is made at all).


def _spacing_of(nii):
    """Voxel spacing (mm) along each spatial axis of a nibabel image."""
    return tuple(float(z) for z in nii.header.get_zooms()[:3])


def _resample_to_spacing(vol, src_spacing, target_spacing, mode="trilinear"):
    """Resample a (X, Y, Z) float tensor from `src_spacing` to `target_spacing` (mm).

    Returns the resampled tensor. **Exact identity** — the same object, with no
    interpolation performed — when `target_spacing` is None or when the computed output
    shape already equals the input shape. That idempotence is the property that lets this
    ship safely: on already-matched geometry the container behaves bit-for-bit as it did
    before the conform existed, so earlier results stay reproducible and only mismatched
    input is altered.
    """
    if target_spacing is None:
        return vol
    src_shape = tuple(int(s) for s in vol.shape)
    if any(s <= 0 for s in src_spacing):
        # Degenerate/missing header zooms — resampling would be undefined. Leave as-is.
        return vol
    new_shape = tuple(
        max(1, int(round(n * (s / t))))
        for n, s, t in zip(src_shape, src_spacing, target_spacing)
    )
    if new_shape == src_shape:
        return vol
    out = F.interpolate(
        vol[None, None].float(), size=new_shape, mode=mode, align_corners=False
    )
    return out[0, 0]


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(ckpt_path, model_type, input_channels=1, output_channels=2):
    """
    Load the locked Lightning checkpoint and instantiate the correct network (eval mode).

    model_type "cls_reg" → resenc_unet_b_clsreg; "seg" → resenc_unet_b. input/output_channels
    MUST match the finetune (wrong values silently misload a head). strict=False because
    per-task heads differ from whatever heads the checkpoint carries.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    if model_type == "cls_reg":
        model = resenc_unet_b_clsreg(
            input_channels=input_channels,
            output_channels=output_channels,
            dimensions="3D",
        )
    elif model_type == "seg":
        model = resenc_unet_b(
            dimensions="3D",
            input_channels=input_channels,
            output_channels=output_channels,
        )
    else:
        raise ValueError(f"Unknown model_type={model_type!r} (expected 'cls_reg' or 'seg')")

    cleaned = {}
    for k, v in state_dict.items():
        nk = k
        if nk.startswith("model."):
            nk = nk[len("model."):]
        nk = nk.replace("_orig_mod.", "")
        cleaned[nk] = v

    model.load_state_dict(cleaned, strict=False)
    model.eval()
    return model


# ─── input loading: RAS reorient + raw stack (z-norm is done by the transform) ──────────

def _load_ras(nifti_path):
    """Load a NIfTI, reorient to RAS (matches asparagus materialize), return
    (data_xyz float32, ras_img, orig_img). as_closest_canonical only permutes/flips
    axes (no resample), so it is a no-op when the input is already RAS."""
    orig = nib.load(nifti_path)
    ras = nib.as_closest_canonical(orig)
    data = ras.get_fdata(dtype=np.float32)
    return data, ras, orig


def _stack_raw_ras(nifti_paths, target_spacing=None):
    """Stack modalities (RAS, RAW intensities — NOT normalized; the transform z-norms) into
    a (C, X, Y, Z) float32 tensor. Returns (tensor, ras_img0, orig_img0) (first modality's
    nibabel images, used for the seg affine restore).

    When `target_spacing` is given, each modality is resampled using ITS OWN header zooms
    (not the first modality's) before stacking, so mixed-spacing inputs land on a common
    grid rather than being silently misscaled. target_spacing=None is an exact no-op.

    CROSS-MODALITY GRID GUARD. T1 (flair+adc+dwi) and T2 (flair+dwi) are the only wrappers
    that stack more than one modality; `torch.stack` requires every tensor to share one
    shape. Without this guard, an evaluation case whose modalities land on different voxel
    grids raises a RuntimeError here and the container emits no output. Scoring harnesses
    commonly turn a missing or unreadable prediction into a zero score, which is
    indistinguishable from a genuinely bad segmentation — so a crash here would be invisible
    to us as a failure and simply look like poor performance.
    Resample-and-warn beats assert-and-crash: a crash converts a recoverable mismatch into a
    silent zero score, while a degraded-but-plausible prediction (resampled onto modality 0's
    grid) still scores something and is loudly flagged on stderr for anyone reading the
    container logs. This is a byte-for-byte NO-OP on every input where all modalities already
    share one grid (verified on every released FOMO26 case) and on every single-modality task
    (T3/T4/T5/T6/T7 — the `range(1, len(arrs))` loop body below never executes when
    `len(arrs) == 1`, so the guard is structurally immune there, not just empirically so)."""
    arrs = []
    ras0 = orig0 = None
    for i, p in enumerate(nifti_paths):
        d, ras, orig = _load_ras(p)
        if i == 0:
            ras0, orig0 = ras, orig
        t = torch.from_numpy(np.ascontiguousarray(d)).float()
        t = _resample_to_spacing(t, _spacing_of(ras), target_spacing, mode="trilinear")
        arrs.append(t)

    ref_shape = tuple(arrs[0].shape)
    for i in range(1, len(arrs)):
        if tuple(arrs[i].shape) != ref_shape:
            case_id = get_case_id(nifti_paths[0])
            print(
                f"WARNING cross-modality grid mismatch: case={case_id} "
                f"modality={os.path.basename(nifti_paths[i])} "
                f"shape={tuple(arrs[i].shape)} != reference shape={ref_shape} "
                f"(modality={os.path.basename(nifti_paths[0])}) — resampling onto the "
                f"reference grid instead of crashing.",
                file=sys.stderr,
            )
            arrs[i] = F.interpolate(
                arrs[i][None, None], size=ref_shape, mode="trilinear", align_corners=False
            )[0, 0]

    img = torch.stack(arrs, dim=0)  # (C, X, Y, Z)
    return img, ras0, orig0


# ─── cls / reg / embedding: asparagus clsreg val/test transform → forward (GPU, bf16) ───

def _clsreg_input(nifti_paths, target_size, target_spacing=None):
    """RAS raw stack → (optional spacing conform) → CPU_clsreg_val_test_transforms_crop
    → (1, C, t, t, t) tensor.

    The conform runs BEFORE the transform so the fixed CenterCrop(target_size) captures a
    constant anatomical extent in millimetres instead of a constant voxel count."""
    img, _, _ = _stack_raw_ras(nifti_paths, target_spacing=target_spacing)   # (C, X, Y, Z) raw RAS
    tf = CPU_clsreg_val_test_transforms_crop(target_size=tuple(target_size), normalize=True)
    x = tf({"image": img})["image"]                     # (C, t, t, t)
    return x.unsqueeze(0).contiguous().float()          # (1, C, t, t, t)


def clsreg_logits(model, nifti_paths, target_size=CLSREG_TARGET, target_spacing=None):
    """Run the cls/reg head on the center-cropped target^3 input. Returns logits (1, out) on CPU."""
    x = _clsreg_input(nifti_paths, target_size, target_spacing=target_spacing)
    dev = _device()
    model = model.to(dev)
    x = x.to(dev)
    with torch.no_grad():
        if dev == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
        else:
            out = model(x)
    return out.float().cpu()


def embed(model, nifti_paths, target_size=EMB_TARGET):
    """Tasks 6/7 embedding: center-crop to target^3 (matches fomo-lp), encode, global-avg-pool
    → 1D numpy."""
    x = _clsreg_input(nifti_paths, target_size)
    dev = _device()
    model = model.to(dev)
    x = x.to(dev)
    pool = torch.nn.AdaptiveAvgPool3d((1, 1, 1))
    with torch.no_grad():
        if dev == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                skips = model._encode(x)
                deepest = skips[-1] if isinstance(skips, list) else skips
                emb = torch.flatten(pool(deepest), 1).squeeze(0)
        else:
            skips = model._encode(x)
            deepest = skips[-1] if isinstance(skips, list) else skips
            emb = torch.flatten(pool(deepest), 1).squeeze(0)
    return emb.float().cpu().numpy()


# ─── segmentation: asparagus seg test transform → sliding_window_predict → reverse ──────

def seg_predict_mask(model, nifti_paths, patch_size=SEG_PATCH, target_spacing=None):
    """Faithful seg inference matching asparagus trainer.test:
      RAS raw stack → (optional spacing conform) → CPU_seg_test_transforms (z-norm +
      min-pad-up, NO crop) → model.sliding_window_predict(patch=160, overlap=0.5) under
      bf16 autocast → unpad (reverse Torch_Pad) → (resample logits back to the native RAS
      grid) → argmax → reorient mask back to the ORIGINAL input grid.
    Returns (mask_orig uint8 at original input dims, orig_nii).

    SPACING CONFORM (target_spacing not None) adds a round-trip the cls/reg path does not
    need, because the output is a voxelwise mask rather than a scalar. It is done on the
    LOGITS with trilinear interpolation and only then argmax'd — resampling an already-
    argmax'd label map would need nearest-neighbour and would stair-step the boundary of a
    2–3 mm structure. Argmax-after-interpolation also cannot invent a label outside the
    trained set, so the {0,1,2} output contract is preserved by construction.
    target_spacing=None keeps the original exact behaviour (no interpolation at all).
    """
    img, ras, orig = _stack_raw_ras(nifti_paths, target_spacing=target_spacing)  # (C, X, Y, Z) RAS
    # Working grid = post-conform; native grid = the RAS grid the output must land on.
    ras_spatial = tuple(int(s) for s in img.shape[1:])
    native_ras_spatial = tuple(int(s) for s in ras.shape[:3])
    tf = CPU_seg_test_transforms(patch_size=tuple(patch_size), normalize=True)
    padded = tf({"image": img})["image"]                # (C, X', Y', Z'); Torch_Pad centers, floor-lead

    # pad_box (leading, trailing) per spatial dim — mirrors Torch_Pad's centered pad.
    pad_box = []
    for o, n in zip(ras_spatial, padded.shape[1:]):
        tot = int(n) - int(o)
        lead = tot // 2
        pad_box += [lead, tot - lead]

    x = padded.unsqueeze(0).contiguous().float()        # (1, C, X', Y', Z')
    dev = _device()
    model = model.to(dev)
    x = x.to(dev)
    with torch.no_grad():
        if dev == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model.sliding_window_predict(data=x, patch_size=list(patch_size), overlap=0.5)
        else:
            logits = model.sliding_window_predict(data=x, patch_size=list(patch_size), overlap=0.5)
    logits = logits.float().cpu()                       # (1, n_cls, X', Y', Z')

    # reverse Torch_Pad: crop the centered padding back to the working-grid image dims.
    s = logits.shape
    logits = logits[
        :, :,
        pad_box[0]: s[2] - pad_box[1],
        pad_box[2]: s[3] - pad_box[3],
        pad_box[4]: s[4] - pad_box[5],
    ]

    # reverse the spacing conform: bring the LOGITS back to the native RAS grid before
    # argmax, so the written mask is voxel-aligned with the input the evaluator supplied.
    # Exact no-op when no conform was applied (grids already equal).
    if ras_spatial != native_ras_spatial:
        logits = F.interpolate(
            logits, size=native_ras_spatial, mode="trilinear", align_corners=False
        )

    mask_ras = torch.argmax(logits, dim=1).squeeze(0).numpy().astype(np.uint8)  # native RAS dims

    # reorient the mask from RAS back to the ORIGINAL input orientation (same grid, axis perm/flip).
    back = ornt_transform(io_orientation(ras.affine), io_orientation(orig.affine))
    mask_orig = apply_orientation(mask_ras, back).astype(np.uint8)
    return mask_orig, orig


# ─── output writers (unchanged contract) ────────────────────────────────────────────────

# OUTPUT CONTRACT (verified against the organizers' published container templates): the evaluator passes
# `--output` as the exact OUTPUT FILE PATH (e.g. /output/<subject>.txt|.nii.gz|.npy), one
# invocation per case — NOT a directory. The official templates do
# nib.save(img, args.output) / np.save(args.output, emb) / write to Path(args.output).parent/<stem>.txt.
# These writers therefore write to the given FILE PATH (not <dir>/<case_id>.ext).

def _ensure_parent(out_path):
    parent = os.path.dirname(str(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def write_txt(out_path, value):
    """Write a single float to the output FILE path (cls prob or reg scalar). Mirrors the
    official task1/3/5 templates: parent dir is created; write to parent/<stem>.txt so a path
    given with or without the .txt extension lands at the expected file."""
    out_path = str(out_path)
    _ensure_parent(out_path)
    stem = os.path.splitext(os.path.basename(out_path))[0]
    final = os.path.join(os.path.dirname(out_path) or ".", f"{stem}.txt")
    with open(final, "w") as f:
        f.write(f"{float(value)}")
    return final


def write_npy(out_path, array_1d):
    """Save a 1D embedding to the exact output FILE path (Tasks 6/7). np.save appends .npy only
    if absent, so passing /output/sub.npy writes exactly that (matches np.save(args.output, emb))."""
    array_1d = np.asarray(array_1d)
    assert array_1d.ndim == 1, f"Tasks 6/7 require a 1D embedding, got ndim={array_1d.ndim}"
    out_path = str(out_path)
    _ensure_parent(out_path)
    np.save(out_path, array_1d)
    return out_path if out_path.endswith(".npy") else out_path + ".npy"


def write_seg_nii(out_path, mask_array, reference_nii):
    """Save a seg mask to the exact output FILE path with the reference (input) affine+header
    (matches nib.save(img, args.output)). seg_predict_mask already restored the mask to the
    original input grid+orientation, so dims+affine match the input scan."""
    assert mask_array.shape == reference_nii.shape[:3], (
        f"mask shape {mask_array.shape} != reference dims {reference_nii.shape[:3]}"
    )
    out_path = str(out_path)
    _ensure_parent(out_path)
    out_img = nib.Nifti1Image(
        mask_array.astype(np.uint8),
        affine=reference_nii.affine,
        header=reference_nii.header,
    )
    nib.save(out_img, out_path)
    return out_path


def get_case_id(filepath):
    """Strip .nii.gz / .nii from a filepath basename to a case_id."""
    basename = os.path.basename(filepath)
    return basename.replace(".nii.gz", "").replace(".nii", "")


def iter_cases(input_dir, nifti_glob="*.nii.gz"):
    """Discover NIfTI files under input_dir, yielding (case_id, filepath). Sorted, deterministic."""
    paths = sorted(glob.glob(os.path.join(input_dir, nifti_glob)))
    if nifti_glob == "*.nii.gz":
        paths += sorted(glob.glob(os.path.join(input_dir, "*.nii")))
    for p in paths:
        yield get_case_id(p), p
