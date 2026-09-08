#!/usr/bin/env python3
"""
Task 4 (Open-Track VALIDATION read ONLY) -- SEG010 Trigeminal Neuralgia through the project's
primus (ViT) inference path. Becomes /app/predict.py inside the Phase-21 T4 image
(task4_vit_p21vit733044.sif).

NOT the shipped Methods containers/task4_predict.py and NOT task4_kfold3.sif (the T4 TEST pick).
The T4 TEST quotas on both tracks are consumed, so nothing here can ship; this wrapper exists to
buy ONE hidden-set VALIDATION read of a ViT encoder on T4.

AUTHORITATIVE contract (FOMO26 Synapse wiki 640840), identical to the shipped T4 wrapper:
    flags : --t2 --output          (exactly these two -- no --model_ckpt, one internal head)
            The contract flag is --t2 and it reads the released t2w.nii.gz. The FOMO25-era
            spelling with a trailing w is WRONG for FOMO26 and would argparse-fail into a wasted
            gate run: the flag name and the released filename are NOT the same string.
    output: .nii.gz MULTICLASS {0,1,2} mask (0=bg, 1=nerve, 2=vessel) with the INPUT's own dims
            and affine. No label remap anywhere -- argmax over 3 channels.

WHAT THIS SHIPS
---------------
ONE fixed internal checkpoint /app/model.ckpt -- the Phase-21 primus_m finetune of SEG010 on the
reconstructive pretrain stem 733044 (finetune job 2069051, resolved at build time by EXACT path
from that job's own certified run record, never by a newest-file search). No --model_ckpt flag,
per the T3 ViT wrapper's precedent.

GEOMETRY -- FORCED, and t4 IS the task that needs the conform
------------------------------------------------------------
patch_size 160^3 (the sliding-window patch; eva.pos_embed is built for 20^3 = 8000 tokens and
RAISES at 128^3, so predict_base's shared 128-cube cls/reg constant is NOT importable here and is
deliberately absent from this file), PLUS the trained-spacing conform.

TARGET_SPACING is predict_base.T4_TRAINED_SPACING, IMPORTED BY NAME AND NEVER RE-TYPED AS A
LITERAL. That matters for two reasons: predict_base.py's bytes are baked into six already-uploaded
TEST images and must not be edited, so importing the name means this wrapper and every shipped T4
container can never disagree about the number; and a re-typed literal is a second source of truth
that a future edit can desynchronise silently.

Why the conform is required at all, unchanged from the shipped resenc T4 head's reasoning: SEG010
is 40/40 subjects at (0.5, 0.49, 0.49) mm -- one of only two heads that ever saw a single geometry
-- while the organizers confirmed hidden T4 receives NO preprocessing at all. The seg failure mode
differs from T3's: there is no crop, so field of view is never lost, but each 160-voxel patch
spans ~80 mm at 0.5 mm and ~160 mm at 1.0 mm, so the network would meet the ~2-3 mm nerve at the
wrong scale. seg_predict_mask does the conform on the LOGITS and argmaxes only after the round
trip back to the native RAS grid, so the {0,1,2} contract is preserved by construction and the
written mask stays voxel-aligned with the input the evaluator supplied.

NOTE, so nobody "optimises" it away: the conform is NOT a no-op at the trained spacing. The
released T4 in-plane zoom is not exactly 0.5, so the identity shortcut in
predict_base._resample_to_spacing never fires and trilinear interpolation runs on every case.
That was measured on the resenc path (the SAME released case emitting different fg_voxels through
the two images) and is expected here too.

THE NEGATIVE CONTROL FOR THIS NET IS A COUNTER-LIVENESS DEMONSTRATION, NOT A DEFECT MODE
----------------------------------------------------------------------------------------
primus_m() has no late_fusion parameter (asparagus primus.py:214), and gardening_tools'
Primus._encode calls self.eva(x) UNCONDITIONALLY, so the Phase-6 silent-headless-backbone defect
is STRUCTURALLY IMPOSSIBLE on this net. containers/p21_gate_t124.py records
negative_control_kind = "counter_liveness" for t4 in its own JSON field and must never present it
as a defect-mode control.

THE `if __name__` GUARD AT THE BOTTOM IS LOAD-BEARING, NOT STYLE
----------------------------------------------------------------
containers/p21_gate_t124.py does `from predict import load_primus_asserted, LOAD_AUDIT` plus the
module constants, so the gate can never certify a divergent COPY of this loader. An unguarded
module-level main() call would fire argparse on import and abort the gate.

PAPER / KNOWLEDGE TRACK. Nothing this wrapper produces can be uploaded by the plan that wrote
it; the shipped v3=89708 Methods lineup and every containers/*.sif are untouched.
"""
import argparse
import os
import sys

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from predict_base import (
    seg_predict_mask, write_seg_nii, SEG_PATCH, T4_TRAINED_SPACING, DEFAULT_OUTPUT,
)
from asparagus.modules.networks.primus import primus_m

# --- module constants: p21_gate_t124.py imports and asserts these against the staged spec ----
#   VIT_EXPECTED_TENSORS = 384, MEASURED on a real primus_m(1, 3) instantiation (job 2069053;
#                          grads 383/383 + 1 buffer)
VIT_TARGET = (160, 160, 160)
VIT_PATCH_EMBED_SIZE = 8
VIT_EXPECTED_TENSORS = 384
VIT_EXPECTED_TOKENS = 8000
IN_CHANNELS = 1
OUT_CHANNELS = 3
# primus_m() takes no such argument; None records "structurally absent", never "False".
LATE_FUSION = None
# IMPORTED BY NAME from predict_base -- never re-typed as a literal here. See GEOMETRY above.
TARGET_SPACING = T4_TRAINED_SPACING
CKPT = "/app/model.ckpt"

STACKED_FLAGS = ("--t2",)

LOAD_AUDIT = {}


def load_primus_asserted(ckpt_path):
    """Build the Phase-21 T4 ViT seg net and load ckpt_path with a STRICT 384/384 assert.

    Key-cleaning is copied VERBATIM from predict_base.py:158-164 (strip a leading "model.", then
    remove any "_orig_mod." substring), so this loader's notion of a matching key can never
    diverge from the shipped wrappers'.
    """
    net = primus_m(
        input_channels=IN_CHANNELS,             # SEG010 n_modalities = 1 (t2w)
        output_channels=OUT_CHANNELS,           # SEG010 n_classes = 3 -> {0,1,2} via argmax
        patch_size=VIT_TARGET,
        patch_embed_size=VIT_PATCH_EMBED_SIZE,
    )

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

    LOAD_AUDIT[ckpt_path] = {
        "matched": len(matched),
        "own": len(own),
        "shape_bad": len(shape_bad),
        "n_ckpt_tensors": len(cleaned),
        "required": VIT_EXPECTED_TENSORS,
        # `getattr` rather than an attribute access: primus_m has no late_fusion, and asking for
        # one that is absent must record None rather than raise.
        "late_fusion": getattr(net, "late_fusion", None),
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "global_step": ckpt.get("global_step") if isinstance(ckpt, dict) else None,
    }

    if len(shape_bad) != 0 or len(matched) != len(own) or len(own) != VIT_EXPECTED_TENSORS:
        print(f"FATAL strict-load-assert failed for {ckpt_path}: "
              f"model tensors={len(own)} (expected {VIT_EXPECTED_TENSORS}) "
              f"matched={len(matched)} shape_bad={len(shape_bad)}", file=sys.stderr)
        raise SystemExit(
            f"task4_vit_predict: {ckpt_path} did not strictly full-load (matched={len(matched)}/"
            f"{len(own)}, shape_bad={len(shape_bad)}, required {VIT_EXPECTED_TENSORS}/"
            f"{VIT_EXPECTED_TENSORS})"
        )

    net.load_state_dict(
        {k: v for k, v in cleaned.items() if k in own and own[k].shape == v.shape},
        strict=False,
    )
    net.eval()
    return net


def _log_pre_crop_geometry(paths):
    """STDERR print of the input's RAS shape, zooms and conformed shape. A PRINT, NOT A GATE.

    Never raises. Records what the conform will actually do to this case, so a hidden volume with
    an unusual spacing is post-hoc readable from the organizers' own logs -- the released cases
    are 360x512x512 at ~0.5 mm and conform to nearly themselves, but nothing guarantees the
    hidden ones do.
    """
    try:
        import nibabel as nib

        target = tuple(float(v) for v in TARGET_SPACING)
        for p in paths:
            ras = nib.as_closest_canonical(nib.load(p))
            shape = tuple(int(s) for s in ras.shape[:3])
            zooms = tuple(float(z) for z in ras.header.get_zooms()[:3])
            if any(z <= 0 for z in zooms):
                conformed = shape           # degenerate header: the conform is a no-op
            else:
                conformed = tuple(
                    max(1, int(round(n * (s / t))))
                    for n, s, t in zip(shape, zooms, target)
                )
            print(f"[task4_vit] pre-window geometry: {os.path.basename(p)} ras_shape={shape} "
                  f"zooms_mm={zooms} conform_target_mm={target} conformed_shape={conformed} "
                  f"patch={VIT_TARGET}", file=sys.stderr)
    except Exception as exc:
        print(f"[task4_vit] pre-window geometry unavailable "
              f"({type(exc).__name__}: {exc})", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description="Task 4 SEG010 Trigeminal -- single-head primus (ViT) 3-class seg, Phase 21 "
                    "Open-Track VALIDATION read only, never a Methods artifact"
    )
    parser.add_argument("--t2", required=True,
                        help="T2 NIfTI, the single input modality (released as t2w.nii.gz)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help="Output FILE path for the .nii.gz mask (default /output)")
    args = parser.parse_args()

    stacked = [args.t2]
    _log_pre_crop_geometry(stacked)

    model = load_primus_asserted(CKPT)
    mask, reference_nii = seg_predict_mask(
        model, stacked,
        patch_size=SEG_PATCH,                       # (160,160,160), imported by name
        target_spacing=TARGET_SPACING,              # predict_base.T4_TRAINED_SPACING, by name
    )

    out_path = write_seg_nii(args.output, mask, reference_nii)   # exact .nii.gz FILE path
    labels = sorted(set(int(x) for x in mask.flatten()))
    print(f"[task4_vit] fg_voxels={int((mask > 0).sum())} labels={labels} -> {out_path}")


if __name__ == "__main__":
    main()
