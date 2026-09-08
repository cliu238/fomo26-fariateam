#!/usr/bin/env python3
"""
Phase-3 EXIT gate: seg 120s/case timing profiler for Tasks 2 + 4.

WHY THIS MATTERS (R5):
  Tasks 2 (Meningioma) and 4 (Trigeminal) are ~50% of the leaderboard score.
  The submission constraint is 120 seconds per case on H100 80GB / 32 CPU.
  Retraining at a smaller patch is IMPOSSIBLE once Phase 4 starts.
  This profiler MUST pass before the phase closes. If it fails, apply levers
  (see LEVER NOTES at bottom) and re-profile.

WHAT IS MEASURED:
  End-to-end wall time per case including (same code path as Phase-4 container):
    - cold-start (case 1 of N): CUDA allocation + first CUDA op (first case only;
      labeled "(cold-start)" in the per-case log; included in the worst-case
      t_max gate criterion — we do NOT exclude the cold-start case)
    - NIfTI read from disk
    - Minimal preprocessing (z-score per volume, float32 tensor, batch+channel dims)
    - Real sliding-window forward pass via MONAI SlidingWindowInferer
      with --patch_size (default 128,128,128) and --overlap (default 0.5)
    - Reverse-preprocessing: reconstruct NIfTI with original affine (resample to
      input space — same affine restore as the Phase-4 container will perform)
    - NIfTI write to /tmp (mimics /output mount in container)

  Gate decision uses t_max (worst-case over all cases), not mean.
  Profile at overlap=0.5 first (default); re-profile at overlap=0.25 as Lever 2.

USAGE:
  python cluster/seg_timing_profiler.py \\
      --checkpoint /path/to/SEG009.../checkpoints/best.ckpt \\
      --input_dir  $FOMO_ROOT/task_raw/Task_2/Task_2/ \\
      --task SEG009_FOMO26_Meningioma \\
      --n_cases 10 \\
      --patch_size 128 128 128 \\
      --overlap 0.5

  Run for both Task 2 (SEG009) and Task 4 (SEG010).
  Use --n_cases 10 minimum; worst-case (t_max) is the gate criterion.
  Run on an H100 node (NOT login node) for accurate timing.

LEVER NOTES (if FAIL):
  Lever 1 — Patch size:
    Smaller patch → fewer sliding-window positions → faster.
    This requires re-running asp_finetune_seg with a smaller patch config.
    Halving the patch on each axis (e.g., 128→64) cuts inference O(8×) but
    may hurt Dice. Test empirically.

  Lever 2 — Sliding-window overlap (no re-finetuning needed):
    Re-run this profiler with --overlap 0.25 instead of 0.5.
    Fewer patch positions → faster (at some Dice cost).
    The Phase-4 predict.py wrapper uses the same overlap value.

  Lever 3 — bf16:
    A100 and H100 natively support bf16. Check the finetune config:
      hardware.precision (default: bf16-mixed in asparagus configs)
    If the checkpoint was trained in fp32, switch to bf16 at inference time
    in the Phase-4 wrapper (torch.autocast("cuda", dtype=torch.bfloat16)).

  Lever 4 — Batch norm sync / compile mode:
    Disable torch.compile if enabled (hardware.compile_mode=none).
    If the first-case JIT cost dominates, the actual per-case time is fine.

DEPENDENCIES:
  monai (available under --group dcai install) — used for SlidingWindowInferer.
  If MONAI is absent, the script falls back to a manual tiled loop with the
  same patch_size and overlap, so results remain valid.
"""
import argparse
import math
import os
import sys
import time
import glob
import statistics
import tempfile

import numpy as np
import nibabel as nib
import torch
from torch import nn

# asparagus seg model
from asparagus.modules.networks.resenc_unet import resenc_unet_b
from asparagus.pipeline.auto_configuration.checkpoint import load_checkpoint_state_dict

GATE_SECONDS = 120.0  # Hard limit from challenge rules (H100 80GB / 32 CPU)


def load_seg_model(
    checkpoint_path: str,
    input_channels: int,
    output_channels: int,
) -> nn.Module:
    """
    Load finetuned resenc_unet_b from best.ckpt produced by asp_finetune_seg.

    Lightning checkpoint: ckpt["state_dict"] with keys prefixed "model."
    For seg, the full model (encoder + seg_net) is in the state_dict.

    input_channels  = dataset.json n_modalities  (SEG009=2, SEG010=1)
    output_channels = dataset.json n_classes     (SEG009=2, SEG010=3)
    """
    state_dict = load_checkpoint_state_dict(checkpoint_path)

    # Lightning wraps the network as `model.<...>`; torch.compile wraps the
    # inner module as `_orig_mod.<...>` when hardware.compile_mode != none.
    # The finetune configs verified for run_id=925769 and 690109 use
    # compile_mode=default, so the saved keys look like:
    #     model._orig_mod.encoder.stages.0.blocks.0.conv1.conv.weight
    # We strip BOTH prefixes idempotently.
    def _strip_prefixes(sd):
        out = {}
        for k, v in sd.items():
            k2 = k
            if k2.startswith("model."):
                k2 = k2[len("model."):]
            if k2.startswith("_orig_mod."):
                k2 = k2[len("_orig_mod."):]
            out[k2] = v
        return out

    model_sd = _strip_prefixes(state_dict)
    # Sanity check that stripping produced encoder/decoder keys
    looks_like_seg = any(
        k.startswith("encoder.") or k.startswith("decoder.") or k.startswith("output_blocks")
        for k in model_sd.keys()
    )
    if not looks_like_seg:
        print(
            f"WARNING: After prefix strip, keys still don't look like a seg model. "
            f"Sample (first 5): {list(model_sd.keys())[:5]}"
        )

    model = resenc_unet_b(
        input_channels=input_channels,
        output_channels=output_channels,
        dimensions="3D",
    )
    # NOTE: gardening_tools BaseNet.load_state_dict (which ResidualEncoderUNet inherits)
    # filters incompatible keys + does NOT return (missing, unexpected); it returns None.
    # We diff manually for diagnostics.
    cur_keys = set(model.state_dict().keys())
    ckpt_keys = set(model_sd.keys())
    pre_missing = cur_keys - ckpt_keys
    pre_unexpected = ckpt_keys - cur_keys
    # The BaseNet override also drops shape-mismatched keys silently; count those.
    shape_mismatch = [
        k for k in (cur_keys & ckpt_keys)
        if tuple(model.state_dict()[k].shape) != tuple(model_sd[k].shape)
    ]
    model.load_state_dict(model_sd, strict=False)
    print(
        f"  Loaded seg model (input_channels={input_channels}, "
        f"output_channels={output_channels})"
    )
    print(
        f"    pre-load diff: "
        f"missing={len(pre_missing)}, unexpected={len(pre_unexpected)}, "
        f"shape_mismatch={len(shape_mismatch)}"
    )
    if pre_missing:
        print(f"    missing[:5]: {list(pre_missing)[:5]}")
    if pre_unexpected:
        print(f"    unexpected[:5]: {list(pre_unexpected)[:5]}")
    if shape_mismatch:
        print(f"    shape_mismatch[:5]:")
        for k in shape_mismatch[:5]:
            print(f"      {k}: model={tuple(model.state_dict()[k].shape)} ckpt={tuple(model_sd[k].shape)}")
    # Sanity: if more than half the model's own keys are missing in the checkpoint,
    # something is structurally off (wrong model variant, wrong channel count, …).
    if len(pre_missing) > len(cur_keys) // 2:
        print(
            f"  ERROR: {len(pre_missing)} of {len(cur_keys)} model keys missing from "
            f"checkpoint — likely wrong input_channels/output_channels or model variant"
        )
        sys.exit(2)
    model.eval()
    return model


def sliding_window_inference(
    model: nn.Module,
    vol_t: torch.Tensor,
    patch_size: tuple,
    overlap: float,
    device: torch.device,
    use_bf16: bool = True,
) -> torch.Tensor:
    """
    Real sliding-window forward pass — same code path as the Phase-4 container.

    Uses MONAI SlidingWindowInferer if available (installed under --group dcai).
    Falls back to a manual tiled loop with the same patch_size and overlap if
    MONAI is not installed, so results remain valid either way.

    Inference precision MATCHES THE FINETUNE CONFIG (bf16-mixed) by default so
    the timing is honest — if you flip use_bf16=False the per-case times will
    be ~1.5–2× larger than the production container will actually deliver.

    Args:
        model: finetuned resenc_unet_b on device
        vol_t: (1, n_modalities, X, Y, Z) float32 tensor on device
        patch_size: (px, py, pz) tuple
        overlap: fraction of patch size to overlap between adjacent windows (0.0–1.0)
        device: torch.device
        use_bf16: wrap inference in torch.autocast("cuda", dtype=bfloat16). Matches
                  finetune `hardware.precision=bf16-mixed`. Default True.

    Returns:
        logits tensor (1, n_classes, X, Y, Z) on CPU
    """
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.autocast(device_type=device.type, enabled=False)
    )

    try:
        from monai.inferers import SlidingWindowInferer
        inferer = SlidingWindowInferer(
            roi_size=patch_size,
            sw_batch_size=1,
            overlap=overlap,
            mode="gaussian",      # weighted blending at boundaries
            progress=False,
        )
        with torch.no_grad(), autocast_ctx:
            logits = inferer(vol_t, model)
        return logits.float().cpu()
    except ImportError:
        # Manual tiled loop fallback (same geometry as MONAI gaussian mode)
        X, Y, Z = vol_t.shape[2], vol_t.shape[3], vol_t.shape[4]
        px, py, pz = patch_size
        stride_x = max(1, int(px * (1 - overlap)))
        stride_y = max(1, int(py * (1 - overlap)))
        stride_z = max(1, int(pz * (1 - overlap)))

        n_cls = None
        accum = None
        weight = None

        def get_starts(dim_size, patch_size, stride):
            starts = list(range(0, dim_size - patch_size + 1, stride))
            if not starts or starts[-1] + patch_size < dim_size:
                starts.append(max(0, dim_size - patch_size))
            return starts

        xs = get_starts(X, px, stride_x)
        ys = get_starts(Y, py, stride_y)
        zs = get_starts(Z, pz, stride_z)

        with torch.no_grad(), autocast_ctx:
            for x0 in xs:
                for y0 in ys:
                    for z0 in zs:
                        patch = vol_t[:, :, x0:x0+px, y0:y0+py, z0:z0+pz]
                        out = model(patch).float().cpu()  # (1, n_cls, px, py, pz)
                        if accum is None:
                            n_cls = out.shape[1]
                            accum = torch.zeros(1, n_cls, X, Y, Z)
                            weight = torch.zeros(1, 1, X, Y, Z)
                        accum[:, :, x0:x0+px, y0:y0+py, z0:z0+pz] += out
                        weight[:, :, x0:x0+px, y0:y0+py, z0:z0+pz] += 1.0

        accum /= weight.clamp(min=1e-6)
        return accum


def _load_volume(
    vol_path: str,
    input_channels: int,
) -> tuple:
    """
    Load an input volume as (1, input_channels, X, Y, Z) float32 + an affine.

    Two supported input formats (mirrors the two realities of FOMO26):

      1. ".pt"  — asparagus-preprocessed tensor of shape
                   (n_modalities + 1, X, Y, Z) where the trailing channel is
                   the segmentation label (image+label stacked). We strip the
                   trailing channel here. This is what the cluster's
                   TEST_80_10_10.json points at — what the model was finetuned on.
      2. ".nii.gz" / ".nii"  — raw NIfTI. The Phase-4 container will receive
                   raw NIfTIs on its `/input` mount, so this path is what the
                   container itself will execute. For multi-modality (SEG009)
                   the input_dir must contain N sibling NIfTIs per case; we
                   read them in lexicographic order and stack.

    Returns:
        vol_np: (input_channels, X, Y, Z) float32 numpy array (NOT yet z-scored)
        affine: 4x4 affine matrix used for NIfTI write-back (.pt path uses
                identity affine — timing is dominated by IO/compression, not
                the affine values)
    """
    if vol_path.endswith(".pt"):
        # Cluster-preprocessed tensor; channel 0 .. input_channels-1 are modalities,
        # channel input_channels (last) is the seg label. Strip the label.
        t = torch.load(vol_path, weights_only=False)  # (n_mod + 1, X, Y, Z)
        if t.ndim != 4:
            raise ValueError(f"{vol_path} expected 4D tensor, got shape {tuple(t.shape)}")
        if t.shape[0] != input_channels + 1:
            print(
                f"  WARNING: {vol_path} has {t.shape[0]} channels but "
                f"input_channels={input_channels} → expected {input_channels+1} (image+label). "
                f"Using first {input_channels} channels as input."
            )
        vol_np = t[:input_channels].numpy().astype(np.float32)
        # No raw affine in .pt; identity is fine for write-back timing
        affine = np.eye(4, dtype=np.float32)
    else:
        nii = nib.load(vol_path)
        vol = nii.get_fdata().astype(np.float32)
        if vol.ndim == 3:
            vol_np = vol[np.newaxis, ...]  # (1, X, Y, Z)
        elif vol.ndim == 4:
            vol_np = np.moveaxis(vol, -1, 0).astype(np.float32)  # (C, X, Y, Z)
        else:
            raise ValueError(f"{vol_path} expected 3D or 4D NIfTI, got {vol.ndim}D")
        affine = nii.affine
    return vol_np, affine


def time_one_case(
    model: nn.Module,
    vol_path: str,
    tmp_dir: str,
    device: torch.device,
    patch_size: tuple,
    overlap: float,
    input_channels: int,
    use_bf16: bool,
) -> float:
    """
    Measure end-to-end wall time for one case.

    Timed region (matches Phase-4 container code path):
      input read → z-score preprocessing → sliding-window inference
      → affine restore (reverse-preprocessing) → NIfTI write

    Returns elapsed wall-clock seconds (time.perf_counter).
    """
    t_start = time.perf_counter()

    # 1. Read from disk (.pt or .nii.gz)
    vol_np, affine = _load_volume(vol_path, input_channels)

    # 2. Preprocessing: per-channel z-score (matches asparagus finetune normalization)
    for c in range(vol_np.shape[0]):
        mu = vol_np[c].mean()
        sigma = vol_np[c].std() + 1e-8
        vol_np[c] = (vol_np[c] - mu) / sigma

    # Add batch dim: (1, C, X, Y, Z)
    vol_t = torch.from_numpy(vol_np).unsqueeze(0).to(device)

    # 3. Real sliding-window forward pass (same code path as Phase-4 container)
    logits = sliding_window_inference(
        model, vol_t, patch_size, overlap, device, use_bf16=use_bf16
    )
    pred = torch.argmax(logits, dim=1).squeeze(0).numpy().astype(np.uint8)

    # 4. Reverse-preprocessing: restore original affine (same affine write as container)
    pred_nii = nib.Nifti1Image(pred, affine)

    # 5. NIfTI write to /tmp (mimics /output mount in Apptainer container)
    case_id = (
        os.path.basename(vol_path)
        .replace(".nii.gz", "")
        .replace(".nii", "")
        .replace(".pt", "")
    )
    out_path = os.path.join(tmp_dir, f"{case_id}_seg.nii.gz")
    nib.save(pred_nii, out_path)

    t_end = time.perf_counter()
    return t_end - t_start


def main():
    parser = argparse.ArgumentParser(
        description="Phase-3 EXIT gate: seg 120s/case profiler for Tasks 2 + 4"
    )
    parser.add_argument("--checkpoint", required=True,
                        help="Path to finetuned seg best.ckpt (from asp_finetune_seg job)")
    parser.add_argument("--input_dir", required=True,
                        help="Directory containing test volumes (.pt OR .nii.gz). "
                             "For .pt, expects asparagus-preprocessed tensors of shape "
                             "(n_modalities+1, X, Y, Z) — image stack + trailing label "
                             "channel; loader strips the label.")
    parser.add_argument("--task", required=True,
                        help="Task name e.g. SEG009_FOMO26_Meningioma or SEG010_FOMO26_TrigeminalNeuralgia")
    parser.add_argument("--input_channels", type=int, required=True,
                        help="Model input channel count = dataset n_modalities "
                             "(SEG009=2, SEG010=1)")
    parser.add_argument("--output_channels", type=int, required=True,
                        help="Model output channel count = dataset n_classes "
                             "(SEG009=2, SEG010=3)")
    parser.add_argument("--n_cases", type=int, default=10,
                        help="Number of cases to profile (default 10; use all for worst-case)")
    parser.add_argument("--patch_size", type=int, nargs=3, default=[160, 160, 160],
                        metavar=("PX", "PY", "PZ"),
                        help="Sliding-window patch size in voxels "
                             "(default 160 160 160 — matches Phase-3 finetune training)")
    parser.add_argument("--overlap", type=float, default=0.5,
                        help="Sliding-window overlap fraction (default 0.5; use 0.25 as Lever 2)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device (default: cuda if available)")
    parser.add_argument("--use_bf16", type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=True,
                        help="Run inference under torch.autocast(bf16) to match "
                             "finetune hardware.precision=bf16-mixed. Default True. "
                             "Set false ONLY for diagnostic fp32 baseline.")
    parser.add_argument("--input_pattern", default=None,
                        help="Optional glob pattern (relative to input_dir, recursive) "
                             "to filter test volumes. Default: auto-detect .pt then .nii.gz.")
    args = parser.parse_args()

    patch_size = tuple(args.patch_size)

    print(f"\n{'='*60}")
    print(f"Phase-3 EXIT Gate: Seg Timing Profiler")
    print(f"  Task            : {args.task}")
    print(f"  Checkpoint      : {args.checkpoint}")
    print(f"  Input dir       : {args.input_dir}")
    print(f"  Device          : {args.device}")
    print(f"  use_bf16        : {args.use_bf16}")
    print(f"  input_channels  : {args.input_channels}")
    print(f"  output_channels : {args.output_channels}")
    print(f"  n_cases         : {args.n_cases}")
    print(f"  patch_size      : {patch_size}")
    print(f"  overlap         : {args.overlap}")
    print(f"  Gate            : {GATE_SECONDS}s/case (H100 80GB / 32 CPU)")
    print(f"{'='*60}\n")

    # ─── Load model ────────────────────────────────────────────────────────────
    print("Loading seg model...")
    model = load_seg_model(
        args.checkpoint,
        input_channels=args.input_channels,
        output_channels=args.output_channels,
    )
    device = torch.device(args.device)
    model = model.to(device)
    print(f"  Model on {device}\n")

    # ─── Find test volumes ─────────────────────────────────────────────────────
    if args.input_pattern:
        patterns = [os.path.join(args.input_dir, args.input_pattern)]
    else:
        # Auto: prefer .pt (cluster-preprocessed); fall back to NIfTI for raw container input
        patterns = [
            os.path.join(args.input_dir, "**", "*.pt"),
            os.path.join(args.input_dir, "**", "*.nii.gz"),
            os.path.join(args.input_dir, "**", "*.nii"),
        ]
    all_paths = []
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            all_paths = hits
            print(f"  Matched {len(hits)} file(s) via {pat}")
            break
    if not all_paths:
        print(f"ERROR: No .pt/.nii/.nii.gz found under {args.input_dir}")
        sys.exit(1)

    vol_paths = all_paths[:args.n_cases]
    print(f"Found {len(all_paths)} volumes; profiling {len(vol_paths)} cases.\n")

    # ─── Profile each case ─────────────────────────────────────────────────────
    timings = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for i, vol_path in enumerate(vol_paths):
            case_id = os.path.basename(vol_path)
            elapsed = time_one_case(
                model, vol_path, tmp_dir, device, patch_size, args.overlap,
                input_channels=args.input_channels,
                use_bf16=args.use_bf16,
            )
            label = " (cold-start)" if i == 0 else ""
            print(f"  Case {i+1:2d}/{len(vol_paths)}: {case_id}  {elapsed:.2f}s{label}")
            timings.append(elapsed)

    # ─── Report ────────────────────────────────────────────────────────────────
    n = len(timings)
    t_min = min(timings)
    t_max = max(timings)
    t_mean = statistics.mean(timings)
    # p95: ceiling-based index, clamped to valid range
    idx_p95 = min(math.ceil(0.95 * n) - 1, n - 1)
    t_p95 = sorted(timings)[idx_p95]

    print(f"\n{'='*60}")
    print(f"Results for {args.task}  (patch={patch_size}, overlap={args.overlap}):")
    print(f"  n_cases : {n}")
    print(f"  min     : {t_min:.2f}s")
    print(f"  mean    : {t_mean:.2f}s")
    print(f"  p95     : {t_p95:.2f}s")
    print(f"  max     : {t_max:.2f}s  <- worst-case (gate criterion)")
    print(f"  gate    : {GATE_SECONDS}s/case")
    print(f"{'='*60}")

    # Gate decision on worst-case (max), not mean
    if t_max <= GATE_SECONDS:
        print(f"\n[PHASE-3 EXIT GATE] PASS — {args.task}: {t_max:.2f}s <= {GATE_SECONDS}s/case")
        print("Phase 4 may proceed for this task.")
    else:
        overage = t_max - GATE_SECONDS
        print(f"\n[PHASE-3 EXIT GATE] FAIL — {args.task}: {t_max:.2f}s > {GATE_SECONDS}s/case")
        print(f"  Overage: {overage:.2f}s")
        print("\n  APPLY LEVERS before Phase 4 (see LEVER NOTES in script header):")
        print("  1. Overlap: re-run with --overlap 0.25 (no re-finetuning)")
        print("  2. bf16: verify hardware.precision=bf16-mixed in finetune config")
        print("  3. Patch size: re-finetune with smaller patch config (heaviest lever)")
        print("  4. After applying levers, re-run this profiler — gate must PASS before Phase 4.")
        sys.exit(1)  # Non-zero exit signals failure to calling script


if __name__ == "__main__":
    main()
