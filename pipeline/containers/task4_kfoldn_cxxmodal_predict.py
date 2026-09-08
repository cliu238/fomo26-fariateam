#!/usr/bin/env python3
"""
Task 4 -- SEG010 Trigeminal, K-FOLD **N-MEMBER** LOGIT-MEAN ENSEMBLE, OPEN TRACK
(task4_kfold3_cxxmodal.sif), on the cx_xmodal `run_id=429236` stem.

RELATIONSHIP TO THE METHODS WRAPPER. This file is a copy of
`containers/task4_kfold3_predict.py` with EXACTLY ONE functional change: `FOLD_CKPTS` is
DISCOVERED from the staged `/app/model_fold*.ckpt` files (natural-numeric sort on the trailing
index) instead of being the hardcoded `[f"/app/model_fold{i}.ckpt" for i in range(3)]` at that
file's line 129. Everything else -- the strict full-load assert, the one-time/per-member stage
split, the per-member fg-voxel accounting, the logit-mean-then-argmax-once identity, the
0.5 mm iso conform opt-in, the two pre-argmax side-cars, the sequential load->infer->del --
is copied VERBATIM.

⚠️ `containers/task4_kfold3_predict.py` IS NOT EDITED AND MUST NOT BE. Its bytes are baked into
the shipped, already-uploaded Methods TEST artifact `t4kfold3_build/task4_kfold3.sif`
(sha256 `83c4b0d1fe3d03412d058462d7343b385f970c863208108c0e23f6e5db208bc1`), whose TEST queue is
TOTAL/1 and already consumed. A separate file is the only safe way to change the member
resolution.

WHY DISCOVERY RATHER THAN A HARDCODED COUNT. An earlier plan's pre-registered downgrade ladder
(R3 / §5.3) admits rungs at n = 1 and n = 2 members when fewer than three folds land, and this
task's own timing remedy is verbatim "drop to two members, rebuild, and re-gate". With a
hardcoded `range(3)` BOTH of those are dead ends: the wrapper would demand three baked
checkpoints that a reduced-member build never staged, and would die at import inside the
organizers' harness rather than in our own gate. Discovery makes a k<3 rung a working container.

THE THREE-MEMBER CEILING IS A **TIMING** CAP, NOT A QUALITY CHOICE, and it is enforced HERE in
code as well as in `cluster/slurm/build_task4_kfold3.slurm`. Two real timing points exist for
this exact T4 seg wrapper shape: `task4_ens5.sif` (5 members) measured **136.914 s** worst-case
container wall time -- a G-timing FAIL against the hard **120 s/case** budget
(`cluster/task4_ens5_equivalence_result.json`) -- and `task4_ens3.sif` (3 members) measured
89.43 s, a clean PASS. Solving those two points gives **23.74 s/member + 18.2 s fixed**:

    n=1  ~=  42 s   ( 35 % of budget)
    n=2  ~=  66 s   ( 55 % of budget)
    n=3  ~=  89 s   ( 75 % of budget)   <- the cap; the v3 task4_kfold3.sif gated at 93.06 s
    n=4  ~= 113 s   ( 94 % of budget)   <- REJECTED: no margin against unknown organizer hardware
    n=5  ~= 137 s   (114 % of budget)   <- MEASURED FAIL (136.914 s)

`MAX_MEMBERS = 3` below is a HARD CEILING. A build that stages four or more `model_fold*.ckpt`
files fails at import, loudly, in our own gate chain -- never silently on the evaluator.

MEMBERSHIP PROVENANCE. The members are the top-ranked folds of a K=8 CV re-screen run on
**cxxmodal's own eight folds** (`cluster/open_track/t4_fold_screen_cxxmodal_20260816.json`),
never inherited from the v3 `{5, 2, 0}` ranking -- that ranking was derived on a DIFFERENT stem
and is not evidence about this one. Each fold's own held-out read is n=5 subjects with per-fold
SE 0.03-0.10, so adjacent gaps are smaller than at least one fold's own SE: the ranking is
directionally informative, NOT statistically decisive, and the 3-of-8 pick is a
timing-budget-driven choice, never a superiority claim over the excluded folds.

⚠️ HONEST LIMIT, stated here so it is not lost: **T4's bottleneck is vessel RECALL, not
calibration** (vessel DSC 0.398 vs nerve 0.657, recall 0.364 -- 64 % of vessel voxels are never
found). Logit-mean ensembling reduces VARIANCE, not systematic bias, and it measured ~0.003 on
the hidden set for the v3 k-fold family. A different stem does not change that mechanism. This
wrapper is not a fix for T4's deficit and must never be presented as one.

Same 2-flag CLI contract as the shipped `containers/task4_predict.py` (AUTHORITATIVE FOMO26
wiki 640840): `--t2` (NOT `--t2w`) `--output`. Output is a single `.nii.gz` MULTICLASS mask
{0=bg, 1=nerve, 2=vessel}, SAME dims+affine as the input.
"""
import argparse
import glob
import json
import os
import re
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

# THE HARD CEILING -- see module docstring for the measured cost model this comes from.
MAX_MEMBERS = 3

CKPT_GLOB = "/app/model_fold*.ckpt"
_CKPT_RE = re.compile(r"^model_fold(\d+)\.ckpt$")


def discover_fold_ckpts(pattern=CKPT_GLOB, max_members=MAX_MEMBERS):
    """Discover the staged ensemble members from `pattern`, ordered by the trailing NUMERIC
    index (natural sort -- `model_fold10.ckpt` must never sort between `fold1` and `fold2`).

    Fails LOUDLY, never silently, on all four degenerate cases, because each of them would
    otherwise reach the organizers' evaluator as a wrong answer rather than as an error:
      * zero members          -> there is no ensemble at all (a rung-0 build must never exist)
      * more than max_members -> the 120 s/case budget is breached (task4_ens5.sif's measured
                                 136.914 s FAIL is exactly this case)
      * a name the regex cannot parse -> the member ORDER would be undefined
      * a duplicate index     -> two files claiming the same rank

    Position in the returned list IS ranked order: index 0 is the rank-1 fold. The logit mean is
    order-independent, so this matters for provenance/auditing rather than for arithmetic.
    """
    paths = glob.glob(pattern)
    parsed = []
    for p in paths:
        m = _CKPT_RE.match(os.path.basename(p))
        if m is None:
            raise SystemExit(
                f"task4_kfoldn_cxxmodal_predict: unparseable member filename {p!r} matched "
                f"{pattern!r} -- refusing to guess the ensemble ORDER."
            )
        parsed.append((int(m.group(1)), p))

    indices = [i for i, _ in parsed]
    if len(set(indices)) != len(indices):
        raise SystemExit(
            f"task4_kfoldn_cxxmodal_predict: duplicate member index in {sorted(indices)} "
            f"(from {pattern!r})."
        )
    if not parsed:
        raise SystemExit(
            f"task4_kfoldn_cxxmodal_predict: ZERO ensemble members found at {pattern!r}. "
            f"A container with no members cannot produce a prediction; the build staged nothing."
        )
    if len(parsed) > max_members:
        raise SystemExit(
            f"task4_kfoldn_cxxmodal_predict: {len(parsed)} members found at {pattern!r}, ceiling "
            f"is {max_members}. Measured cost 23.74 s/member + 18.2 s fixed => "
            f"{len(parsed)} members ~= {23.74 * len(parsed) + 18.2:.0f} s against a hard 120 s/case "
            f"budget (task4_ens5.sif measured 136.914 s at 5 members and is permanently "
            f"forbidden). Refusing to run."
        )

    parsed.sort(key=lambda t: t[0])
    return [p for _, p in parsed]


# Discovered at IMPORT so a malformed build dies in our own gate chain, not on the evaluator.
FOLD_CKPTS = discover_fold_ckpts()
print(f"[task4_kfoldn_cxxmodal] discovered {len(FOLD_CKPTS)} ensemble member(s) "
      f"(ceiling {MAX_MEMBERS}): {FOLD_CKPTS}")


def load_seg_asserted(ckpt_path):
    """Build the T4 seg net (resenc_unet_b, input_channels=1, output_channels=3) and load
    ckpt_path with a STRICT full-load assert. Key-cleaning is byte-identical to
    predict_base.load_model's own loop (strip a leading "model.", strip any "_orig_mod."
    substring -- predict_base.py:158-166) -- copied verbatim from
    containers/task4_kfold3_predict.py, never reinvented.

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
            f"task4_kfoldn_cxxmodal_predict: {ckpt_path} did not strictly full-load "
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
    contract. Copied verbatim from containers/task4_kfold3_predict.py so the reused
    cluster/task4_ens5_equivalence.py and cluster/task4_kfold3_reference_predict.py still agree
    on this derivation."""
    out = str(output_path)
    if out.endswith(".nii.gz"):
        stem = out[: -len(".nii.gz")]
    else:
        stem = os.path.splitext(out)[0]
    return stem + ".logit_stats.json", stem + ".mean_logits.npy"


def main():
    parser = argparse.ArgumentParser(
        description="Task 4 SEG010 Trigeminal -- k-fold N-member logit-mean ensemble, OPEN TRACK "
                    "(cx_xmodal run_id=429236 stem; membership screened on cxxmodal's OWN "
                    "per-fold-own-held-out DSC, capped at 3 by the 120 s/case timing budget)"
    )
    parser.add_argument("--t2", required=True, help="T2 NIfTI (single input modality)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output dir (default /output)")
    args = parser.parse_args()

    # ---- ONE-TIME stages: checkpoint-independent, run once regardless of member count -------
    # predict_base.py:304 -- IMPORTED directly, identical for every member, never touches a model.
    img, ras, orig = _stack_raw_ras([args.t2], target_spacing=T4_TRAINED_SPACING)
    # predict_base.py:306-307 -- working grid (post-conform) vs native grid (pre-conform) bookkeeping.
    ras_spatial = tuple(int(s) for s in img.shape[1:])
    native_ras_spatial = tuple(int(s) for s in ras.shape[:3])
    # predict_base.py:308-309 -- the asparagus seg test transform (z-norm + min-pad-up, no crop).
    tf = CPU_seg_test_transforms(patch_size=tuple(SEG_PATCH), normalize=True)
    padded = tf({"image": img})["image"]

    # pad_box (leading, trailing) per spatial dim -- copied verbatim from predict_base.py:311-318.
    pad_box = []
    for o, n in zip(ras_spatial, padded.shape[1:]):
        tot = int(n) - int(o)
        lead = tot // 2
        pad_box += [lead, tot - lead]

    x = padded.unsqueeze(0).contiguous().float()  # (1, C, X', Y', Z')
    dev = _device()
    x = x.to(dev)

    # ---- PER-MEMBER stages: the actual ensemble point (predict_base.py:319-337) -------------
    logit_sum = None
    per_member_fg_voxels = []
    for i, ckpt_path in enumerate(FOLD_CKPTS):
        model = load_seg_asserted(ckpt_path)
        model = model.to(dev)
        with torch.no_grad():
            if dev == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # predict_base.py:325 -- the forward pass, PER MEMBER.
                    logits = model.sliding_window_predict(data=x, patch_size=list(SEG_PATCH), overlap=0.5)
            else:
                logits = model.sliding_window_predict(data=x, patch_size=list(SEG_PATCH), overlap=0.5)
        logits = logits.float().cpu()  # predict_base.py:328 -- (1, n_cls, X', Y', Z')

        # reverse Torch_Pad, PER MEMBER -- copied verbatim from predict_base.py:330-337.
        s = logits.shape
        logits = logits[
            :, :,
            pad_box[0]: s[2] - pad_box[1],
            pad_box[2]: s[3] - pad_box[3],
            pad_box[4]: s[4] - pad_box[5],
        ]

        member_mask = torch.argmax(logits, dim=1).squeeze(0).numpy().astype(np.uint8)
        per_member_fg_voxels.append(int((member_mask > 0).sum()))
        print(f"[task4_kfoldn_cxxmodal] member{i} ckpt={ckpt_path} fg_voxels={per_member_fg_voxels[-1]}")

        logit_sum = logits if logit_sum is None else logit_sum + logits
        del model  # sequential load -> infer -> del, never simultaneous residency

    mean_logits = logit_sum / len(FOLD_CKPTS)

    # ---- ONCE, on the AVERAGED logits: reverse the spacing conform -- predict_base.py:339-345.
    # Exact no-op when no conform was applied (grids already equal). Mathematically identical to
    # the reference script's per-member reverse-then-sum order (both are linear operators).
    if ras_spatial != native_ras_spatial:
        mean_logits = F.interpolate(
            mean_logits, size=native_ras_spatial, mode="trilinear", align_corners=False
        )

    # Two side-cars, written BEFORE argmax while mean_logits is still the final native-grid,
    # pre-argmax tensor -- see containers/task4_kfold3_predict.py's own docstring. Never alters
    # the primary --output contract.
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
    per_class_stats["n_members"] = len(FOLD_CKPTS)
    with open(stats_path, "w") as fh:
        json.dump(per_class_stats, fh, indent=2)

    mean_logits_np = mean_logits[0].numpy().astype(np.float32)  # (3, D, H, W)
    np.save(npy_path, mean_logits_np)

    # ---- ONCE: argmax -- predict_base.py:347 (THE line D-13 says must move out of the
    # per-checkpoint path) ---------------------------------------------------------------------
    mask_ras = torch.argmax(mean_logits, dim=1).squeeze(0).numpy().astype(np.uint8)

    # ---- ONCE: reorient RAS -> original -- copied verbatim from predict_base.py:349-351 -----
    back = ornt_transform(io_orientation(ras.affine), io_orientation(orig.affine))
    mask_orig = apply_orientation(mask_ras, back).astype(np.uint8)

    out_path = write_seg_nii(args.output, mask_orig, orig)  # --output is the exact .nii.gz file path
    print(f"[task4_kfoldn_cxxmodal] ensemble n_members={len(FOLD_CKPTS)} "
          f"fg_voxels={int((mask_orig > 0).sum())} "
          f"labels={sorted(set(int(v) for v in mask_orig.flatten()))} -> {out_path}")
    print(f"[task4_kfoldn_cxxmodal] wrote side-cars: {stats_path} {npy_path}")


if __name__ == "__main__":
    main()
