#!/usr/bin/env python3
"""
Task 2 (Open-Track VALIDATION read ONLY) -- SEG009 Meningioma through the project's primus (ViT)
inference path. Becomes /app/predict.py inside the Phase-21 T2 image
(task2_vit_p21vit733044.sif).

NOT the shipped Methods containers/task2_predict.py and NOT containers/task2_armB_predict.py
(the presumptive Methods TEST artifact). The T2 TEST quotas on both tracks are consumed, so
nothing here can ship; this wrapper exists to buy ONE hidden-set VALIDATION read of a ViT
encoder on T2.

AUTHORITATIVE contract (FOMO26 Synapse wiki 640840), identical to the shipped T2 wrapper:
    flags : --flair --dwi --t2s --swi --output
            The evaluator supplies flair+dwi plus EXACTLY ONE of t2s/swi, so --t2s and --swi are
            required=False with default None. Making either required=True is an argparse
            SystemExit against the evaluator -> no output -> a wasted attempt. The official
            container-validator exercises exactly that one-of shape.
            --dwi reads the b1000 volume (released filename dwi_b1000.nii.gz).
    output: .nii.gz BINARY {0,1} mask with the INPUT's own dims and affine.

WHAT THIS SHIPS
---------------
ONE fixed internal checkpoint /app/model.ckpt -- the Phase-21 primus_m finetune of SEG009 on the
reconstructive pretrain stem 733044 (finetune job 2069050, resolved at build time by EXACT path
from that job's own certified run record, never by a newest-file search). No --model_ckpt flag,
per the T3 ViT wrapper's precedent of replacing that flag with a fixed internal path.

╔══════════════════════════════════════════════════════════════════════════════════════════════╗
║ TARGET_SPACING IS None ON PURPOSE. DO NOT COPY ARM-B'S CONFORM INTO THIS FILE.               ║
║                                                                                              ║
║ containers/task2_armB_predict.py hardcodes an isotropic millimetre conform because THAT head ║
║ was finetuned on SEG009i_FOMO26_Meningioma_ISO -- the ISO variant, materialised by            ║
║ asparagus_preprocessing at a fixed isotropic target_spacing. THIS head is finetuned on        ║
║ SEG009_FOMO26_Meningioma at NATIVE spacing (cluster/ijepa_ft/p21_ft_overrides.sh, case t2:    ║
║ P21_TASK="SEG009_FOMO26_Meningioma"). Copying arm-B's conform here would resample every       ║
║ hidden case onto a grid this head never saw -- i.e. it would INJECT exactly the train-serve   ║
║ geometry mismatch that a conform exists to REMOVE. That is not a nuance: the arm-B conform is ║
║ what took hidden NSD 0.126 -> 0.182 for the resenc head, and applying it to a native-spacing  ║
║ head inverts the sign of the argument.                                                       ║
║                                                                                              ║
║ None is an EXACT no-op inside predict_base._resample_to_spacing: the same object is returned  ║
║ and no interpolation call is made at all.                                                    ║
╚══════════════════════════════════════════════════════════════════════════════════════════════╝

GEOMETRY -- FORCED, not a choice
-------------------------------
patch_size 160^3, which for the seg path is the whole geometry contract (the sliding window
patch; default_finetune_seg.yaml already carries [160,160,160] and the dispatched override
re-asserts it). eva.pos_embed is built for 20^3 = 8000 tokens and RAISES at 128^3, so
predict_base's shared 128-cube cls/reg constant is NOT importable here and is deliberately
absent from this file.

THE NEGATIVE CONTROL FOR THIS NET IS A COUNTER-LIVENESS DEMONSTRATION, NOT A DEFECT MODE
----------------------------------------------------------------------------------------
primus_m() has no late_fusion parameter at all (asparagus primus.py:214), and gardening_tools'
Primus._encode calls self.eva(x) UNCONDITIONALLY, so the Phase-6 silent-headless-backbone defect
is STRUCTURALLY IMPOSSIBLE on this net. containers/p21_gate_t124.py therefore records
negative_control_kind = "counter_liveness" for t2 and says so in its own JSON field: hooking
net.eva and forwarding through net.encoder(x) alone proves the counter is not stuck at a positive
value, and it must NEVER be presented as a defect-mode control.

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

from predict_base import seg_predict_mask, write_seg_nii, SEG_PATCH, DEFAULT_OUTPUT
from asparagus.modules.networks.primus import primus_m

# --- module constants: p21_gate_t124.py imports and asserts these against the staged spec ----
#   VIT_EXPECTED_TENSORS = 384, MEASURED on a real primus_m(2, 2) instantiation (job 2069053;
#                          grads 383/383 + 1 buffer)
VIT_TARGET = (160, 160, 160)
VIT_PATCH_EMBED_SIZE = 8
VIT_EXPECTED_TENSORS = 384
VIT_EXPECTED_TOKENS = 8000
IN_CHANNELS = 2
OUT_CHANNELS = 2
# primus_m() takes no such argument; None records "structurally absent", never "False".
LATE_FUSION = None
# READ THE BOXED BLOCK ABOVE BEFORE CHANGING THIS LINE.
TARGET_SPACING = None
CKPT = "/app/model.ckpt"

STACKED_FLAGS = ("--flair", "--dwi")

LOAD_AUDIT = {}


def load_primus_asserted(ckpt_path):
    """Build the Phase-21 T2 ViT seg net and load ckpt_path with a STRICT 384/384 assert.

    Key-cleaning is copied VERBATIM from predict_base.py:158-164 (strip a leading "model.", then
    remove any "_orig_mod." substring), so this loader's notion of a matching key can never
    diverge from the shipped wrappers'.
    """
    net = primus_m(
        input_channels=IN_CHANNELS,             # SEG009 n_modalities = 2 (flair, dwi_b1000)
        output_channels=OUT_CHANNELS,           # SEG009 n_classes = 2 -> binary via argmax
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
            f"task2_vit_predict: {ckpt_path} did not strictly full-load (matched={len(matched)}/"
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
    """STDERR print of each input's RAS shape and zooms. A PRINT, NOT A GATE; never raises.

    For the seg path there is no crop, so field of view is never lost -- what this makes
    post-hoc readable is the min-pad-up that Torch_Pad applies when a case is smaller than the
    160-voxel window on some axis, and any cross-modality grid disagreement (predict_base's
    _stack_raw_ras resamples-and-warns rather than crashing).
    """
    try:
        import nibabel as nib

        for p in paths:
            ras = nib.as_closest_canonical(nib.load(p))
            shape = tuple(int(s) for s in ras.shape[:3])
            zooms = tuple(float(z) for z in ras.header.get_zooms()[:3])
            short_axes = [i for i, (s, t) in enumerate(zip(shape, VIT_TARGET)) if s < t]
            print(f"[task2_vit] pre-window geometry: {os.path.basename(p)} ras_shape={shape} "
                  f"zooms_mm={zooms} patch={VIT_TARGET} axes_padded_up={short_axes} "
                  f"conform=NONE(native SEG009, by design)", file=sys.stderr)
    except Exception as exc:
        print(f"[task2_vit] pre-window geometry unavailable "
              f"({type(exc).__name__}: {exc})", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description="Task 2 SEG009 Meningioma -- single-head primus (ViT) binary seg, Phase 21 "
                    "Open-Track VALIDATION read only, never a Methods artifact"
    )
    parser.add_argument("--flair", required=True, help="FLAIR NIfTI (stacked, channel 0)")
    parser.add_argument("--dwi", required=True,
                        help="DWI b1000 NIfTI (stacked, channel 1; released as dwi_b1000.nii.gz)")
    parser.add_argument("--t2s", required=False, default=None,
                        help="T2* NIfTI (ACCEPTED, NOT stacked). required=False on purpose: the "
                             "evaluator supplies exactly ONE of t2s/swi.")
    parser.add_argument("--swi", required=False, default=None,
                        help="SWI NIfTI (ACCEPTED, NOT stacked). required=False on purpose.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help="Output FILE path for the .nii.gz mask (default /output)")
    args = parser.parse_args()

    stacked = [args.flair, args.dwi]                # TRAINED ORDER -- do not reorder
    _log_pre_crop_geometry(stacked)

    model = load_primus_asserted(CKPT)
    mask, reference_nii = seg_predict_mask(
        model, stacked,
        patch_size=SEG_PATCH,                       # (160,160,160), imported by name
        target_spacing=TARGET_SPACING,              # None -> exact no-op. SEE THE BOXED BLOCK.
    )

    out_path = write_seg_nii(args.output, mask, reference_nii)   # exact .nii.gz FILE path
    labels = sorted(set(int(x) for x in mask.flatten()))
    print(f"[task2_vit] fg_voxels={int((mask > 0).sum())} labels={labels} -> {out_path}")


if __name__ == "__main__":
    main()
