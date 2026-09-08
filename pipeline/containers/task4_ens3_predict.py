#!/usr/bin/env python3
"""
Task 4 -- SEG010 Trigeminal, 3-SEED LOGIT-MEAN ENSEMBLE (task4_ens3.sif).

GAP CLOSURE (Phase 16, an earlier task) after `task4_ens5.sif` (an earlier plan, the
5-seed variant) FAILED its G-timing gate: job 2034369's disk-verified
`cluster/task4_ens5_equivalence_result.json` recorded numerically-perfect gates (Dice
{1:1.0, 2:1.0}, agreement 1.0, worst per-voxel `max_abs_logit_delta` 4.58e-05 vs
LOGIT_TOL=0.05, 99.91% headroom) but a worst container wall time of **136.91s vs the
120s/case budget**, 5 of 5 subjects over. Against the single-model T4 baseline (~27.1s,
`docs/geometry_fix_design_20260802.md`), 136.9/5 = ~27.4s/seed with ~zero fixed overhead
=> cost is LINEAR in member count. 3 seeds ~= 82.4s (69% of budget) is the projected safe
size, matching D-21's own "3 seeds ... the safe archetype" (`an internal record`).

MEMBERSHIP (3 of the 5 D-11 archived v3-stem T4 heads, run_ids 555613, 690109, 972105) --
CORRECTED mid-execution (16-06b) once an earlier plan's offline screen (job 2034799, COMPLETED,
560/560 cells disk-verified) landed: the FIRST authored version of this file used the TOP-3
BY `mean_fg_dice_at_min_val_loss` from an earlier plan's val-curve screen (555613, 690109,
740683) -- a WEAKER, internal-training-metric-only signal. The 16-04 screen measured the
SAME 5 seeds with the OFFICIAL DSC/NSD scorer on n=8 REAL HELD-OUT subjects (never seen in
training) and OVERTURNED that ranking on 740683 specifically:

    seed      held-out DSC (rank)   held-out NSD@1mm (rank)
    555613    0.4720 (3)            0.7634 (2)
    65239     0.4749 (2)            0.7569 (3)
    690109    0.4755 (1, shipped)   0.7487 (5, worst)
    740683    0.4693 (5, worst)     0.7557 (4)
    972105    0.4713 (4)            0.7637 (1)

690109 (DSC champion, currently-shipped incumbent) and 972105 (NSD champion) are
COMPLEMENTARY -- 690109 is the worst of the 5 on NSD and 972105 is not the best on DSC,
and T4's rank is mean(DSC rank, NSD rank), so a single-metric pick would be wrong. 555613
is third: consistently near the top on BOTH the 16-01 val-curve signal and the 16-04
held-out measurement. 740683 is EXCLUDED because held-out data (not val-curve proxy data)
shows it is the worst seed on DSC.

HONESTY CAVEAT (do not drop this if this file is ever revised again): the per-seed
differences are ALL far smaller than one SE_proxy (mean of each seed's own
SE-of-mean-DSC-across-the-8-held-out-subjects) = 0.0385 -- DSC full range 0.0062 (~0.16
SE), NSD@1mm full range 0.0150 (~0.39 SE). Individual seeds are therefore statistically
indistinguishable from one another on this n=8 read; the 3-of-5 membership choice above is
WEAK-EVIDENCE-DRIVEN, not "the 3 best seeds" in any statistically defensible sense. The
one STRONG finding in the same screen is that `ensemble5` (all 5 seeds) beats every
individual seed's own best number on EVERY metric, EVERY NSD tolerance (1/2/3mm), and
BOTH aggregation conventions (mean-then-average and pooled) -- including beating 690109 on
690109's own best metric (DSC) and beating 972105 on 972105's own best metric (NSD). The
value of ensembling here is averaging out noise, not selecting a champion; a 3-of-5 subset
is a timing-budget compromise (D-21), not a claim that these 3 seeds are superior in any
statistically significant sense. Connected-component filtering was screened
(`ensemble5_ccfilter`) and is DEFINITIVELY VETOED by the same data -- substantially worse
on every metric (e.g. NSD@1mm mean-then-average 0.5662 vs ensemble5's 0.7715) because the
trigeminal nerve and its accompanying vessel are not reliably single-connected structures;
this file does not implement any CC filtering.

Same 2-flag CLI contract as the shipped containers/task4_predict.py (AUTHORITATIVE FOMO26
wiki 640840): --t2 --output. --model_ckpt is DROPPED entirely (fixed internal SEED_CKPTS
instead), exactly as task1_ensD_predict.py dropped --model_ckpt for its own SEED_CKPTS and
as task4_ens5_predict.py did for its own 5-member SEED_CKPTS. Output is a single .nii.gz
MULTICLASS mask {0=bg, 1=nerve, 2=vessel}, SAME dims+affine as the input.

THE ENSEMBLE MATH IDENTITY (D-09, restated verbatim so a future reader does not "simplify"
this into something else -- see cluster/task4_ens3_reference_predict.py for the
independently-coded reference computation that proves it, and reused (unforked)
cluster/task4_ens5_equivalence.py for the equivalence gate): logit mean, never probability
mean, never mask majority-vote. Average the raw per-class logits across the N checkpoints
(N=3 here) and argmax ONCE at the end.

D-13 -- THE PHASE'S KEY TECHNICAL CONSTRAINT. Unlike T1's clsreg_logits() (which already
returns pre-softmax logits and can be called once per seed with no further plumbing), T4's
seg path has NO public function that stops before argmax: containers/predict_base.py:288-352's
seg_predict_mask() computes logits internally and argmaxes them in place at line 347, with no
seam to intercept the pre-argmax tensor. This wrapper therefore reimplements the seg inference
path LOCALLY: the checkpoint-independent stages (RAS stack + optional spacing conform, the seg
test transform, the pad-box arithmetic -- predict_base.py:304-318) run ONCE; the model-dependent
stages (the sliding-window forward pass + the pad-crop reversal -- predict_base.py:319-337) run
PER SEED, accumulating a logit_sum on the WORKING grid; then the reverse-spacing-conform
(predict_base.py:339-345) and argmax (predict_base.py:347) run ONCE on the averaged logits, and
the final RAS->original reorient (predict_base.py:349-351) runs ONCE. This ordering is not a
stylistic choice: trilinear F.interpolate and the arithmetic mean are both linear operators, so
reverse_conform(mean(logits)) == mean(reverse_conform(logits)) exactly (an internal record's
derivation) -- cluster/task4_ens3_reference_predict.py computes the SAME ensemble in the OPPOSITE
order (reverse-conform per seed, THEN sum) specifically to exercise this identity in production,
not just at --selftest, and reused cluster/task4_ens5_equivalence.py's G-equiv gate is what
actually verifies the two paths agree, not the derivation alone. Every stage copied from
predict_base.py below carries a citing comment ("predict_base.py:NNN-NNN") -- this file NEVER
edits predict_base.py itself (D-13; confirmed by a `git status containers/predict_base.py` check
with zero modification).

Strict full-load assert per checkpoint (load_seg_asserted): computed DYNAMICALLY from the
freshly-built resenc_unet_b's own state_dict() -- unlike containers/task1_ensD_predict.py's
load_late_fusion_asserted(), which hardcodes T1's own fixed late-fusion tensor count, this file
NEVER hardcodes an expected tensor count, since T4's resenc_unet_b(input_channels=1,
output_channels=3) has an entirely different tensor count.

Two pre-argmax side-cars are written per case (never altering the primary --output contract):
(1) <output-stem>.logit_stats.json, a small per-class {mean,std,min,max} summary -- cheap and
human-readable, but too blunt to catch a boundary-localized bug in structures as small as the
trigeminal nerve/vessel; (2) <output-stem>.mean_logits.npy, the FULL pre-argmax mean-logit
tensor (float32, shape [3, D, H, W]) -- this is what the reused
cluster/task4_ens5_equivalence.py's primary/sensitive layer actually compares, voxel by voxel
Both are diagnostic
additions only, never read by the organizer's harness.

Sequential load -> infer -> `del model`, never simultaneous residency -- copied from
containers/task1_ensD_predict.py's own proven pattern (and task4_ens5_predict.py's own copy
of it).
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

# 3 of the 5 archived v3-stem seeds (D-11 lists all 5: run_ids 555613, 65239, 690109, 740683,
# 972105) -- 555613, 690109, 972105 selected per the held-out DSC/NSD complementarity
# rationale in the module docstring (16-04 offline screen, job 2034799 -- OVERTURNED the
# earlier val-curve-only pick of 740683), baked into /app/model_seed{0..2}.ckpt by
# cluster/slurm/build_task4_ens3.slurm -- resolved programmatically there via asparagus's own
# detect_id, never hand-transcribed into this file (D-12).
SEED_CKPTS = [f"/app/model_seed{i}.ckpt" for i in range(3)]


def load_seg_asserted(ckpt_path):
    """Build the T4 seg net (resenc_unet_b, input_channels=1, output_channels=3) and load
    ckpt_path with a STRICT full-load assert. Key-cleaning is byte-identical to
    predict_base.load_model's own loop (strip a leading "model.", strip any "_orig_mod."
    substring -- predict_base.py:158-166) -- copied verbatim, never reinvented -- but tightened
    to a hard assert (predict_base.load_model uses strict=False with NO assert at all, which is
    not strict enough for a submission artifact per this project's own established convention).

    The assert is computed DYNAMICALLY from `net.state_dict()` -- no hardcoded expected tensor
    count anywhere (an internal record flag: do not carry T1's magic number over; T4's net has a
    different tensor count than T1's late-fusion net).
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
            f"task4_ens3_predict: {ckpt_path} did not strictly full-load "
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
    contract. Duplicated (not shared via import) in cluster/task4_ens3_reference_predict.py and
    reused cluster/task4_ens5_equivalence.py -- all must independently agree on this
    derivation."""
    out = str(output_path)
    if out.endswith(".nii.gz"):
        stem = out[: -len(".nii.gz")]
    else:
        stem = os.path.splitext(out)[0]
    return stem + ".logit_stats.json", stem + ".mean_logits.npy"


def main():
    parser = argparse.ArgumentParser(
        description="Task 4 SEG010 Trigeminal -- 3-seed logit-mean ensemble "
                    "(Phase 16 gap closure 16-06b, replacing the 5-seed variant that failed "
                    "G-timing)"
    )
    parser.add_argument("--t2", required=True, help="T2 NIfTI (single input modality)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output dir (default /output)")
    args = parser.parse_args()

    # ---- ONE-TIME stages: checkpoint-independent, run once regardless of seed count ---------
    # predict_base.py:304 -- IMPORTED directly, identical for every seed, never touches a model.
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

    # ---- PER-SEED stages: the actual ensemble point (predict_base.py:319-337) ---------------
    logit_sum = None
    per_seed_fg_voxels = []
    for i, ckpt_path in enumerate(SEED_CKPTS):
        model = load_seg_asserted(ckpt_path)
        model = model.to(dev)
        with torch.no_grad():
            if dev == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # predict_base.py:325 -- the forward pass, PER SEED.
                    logits = model.sliding_window_predict(data=x, patch_size=list(SEG_PATCH), overlap=0.5)
            else:
                logits = model.sliding_window_predict(data=x, patch_size=list(SEG_PATCH), overlap=0.5)
        logits = logits.float().cpu()  # predict_base.py:328 -- (1, n_cls, X', Y', Z')

        # reverse Torch_Pad, PER SEED -- copied verbatim from predict_base.py:330-337.
        s = logits.shape
        logits = logits[
            :, :,
            pad_box[0]: s[2] - pad_box[1],
            pad_box[2]: s[3] - pad_box[3],
            pad_box[4]: s[4] - pad_box[5],
        ]

        seed_mask = torch.argmax(logits, dim=1).squeeze(0).numpy().astype(np.uint8)
        per_seed_fg_voxels.append(int((seed_mask > 0).sum()))
        print(f"[task4_ens3] seed{i} ckpt={ckpt_path} fg_voxels={per_seed_fg_voxels[-1]}")

        logit_sum = logits if logit_sum is None else logit_sum + logits
        del model  # sequential load -> infer -> del, never simultaneous residency

    mean_logits = logit_sum / len(SEED_CKPTS)

    # ---- ONCE, on the AVERAGED logits: reverse the spacing conform -- predict_base.py:339-345.
    # Exact no-op when no conform was applied (grids already equal). Mathematically identical to
    # the reference script's per-seed reverse-then-sum order (both are linear operators).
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
    per_class_stats["per_seed_fg_voxels"] = per_seed_fg_voxels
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
    print(f"[task4_ens3] ensemble fg_voxels={int((mask_orig > 0).sum())} "
          f"labels={sorted(set(int(v) for v in mask_orig.flatten()))} -> {out_path}")
    print(f"[task4_ens3] wrote side-cars: {stats_path} {npy_path}")


if __name__ == "__main__":
    main()
