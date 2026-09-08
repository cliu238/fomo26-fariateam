#!/usr/bin/env python3
"""
Task 1 (Open-Track VALIDATION read ONLY) -- CLS002 Infarct through the project's primus (ViT)
inference path. Becomes /app/predict.py inside the Phase-21 T1 image
(task1_vit_p21vit733044.sif).

NOT the shipped Methods containers/task1_predict.py, and not a candidate to replace it or
task1_ensD_predict.py: the T1 TEST quotas on both tracks are consumed, so nothing here can ship.
This wrapper exists to buy ONE hidden-set VALIDATION read of a ViT encoder on T1.

AUTHORITATIVE contract (FOMO26 Synapse wiki 640840), identical to the shipped T1 wrapper:
    flags : --flair --adc --dwi --t2s --swi --output
            The evaluator supplies flair+adc+dwi plus EXACTLY ONE of t2s/swi, so --t2s and
            --swi are required=False with default None. Making either required=True is an
            argparse SystemExit against the evaluator -> no output -> a wasted attempt. The
            official container-validator exercises exactly that one-of shape.
            --dwi reads the b1000 volume (released filename dwi_b1000.nii.gz); the FOMO25-era
            flag spelling is wrong for FOMO26.
    output: .txt scalar = softmax P(class 1). NEVER argmax -- the metric is AUROC, and a
            discrete label throws away the whole ranking.

WHAT THIS SHIPS
---------------
ONE fixed internal checkpoint /app/model.ckpt -- the Phase-21 primus_m_clsreg finetune of
CLS002 on the reconstructive pretrain stem 733044 (finetune job 2069052, resolved at build time
by EXACT path from that job's own certified run record, never by a newest-file search). There is
deliberately no --model_ckpt flag: the T3 ViT wrapper established replacing that flag with a
fixed internal path, and a flag the evaluator never passes is a flag that can only be wrong.

GEOMETRY -- FORCED, not a choice
-------------------------------
160^3 patch/target, NO spacing conform (TARGET_SPACING is None -> predict_base's
_resample_to_spacing returns the SAME OBJECT, an exact no-op with no interpolation call at all).
Two independent reasons, and they must not be conflated:
  * 160^3 is forced. The Phase-20/21 "inseparable triple" is
    +model._cls_net.late_fusion=true, training.patch_size=[160,160,160],
    training.target_size=[160,160,160]; eva.pos_embed is built for 20^3 = 8000 tokens and RAISES
    at 128^3. predict_base's shared 128-cube cls/reg constant is therefore NOT importable here
    and is deliberately absent from this file, exactly as in containers/task3_vit_predict.py.
  * The absence of a conform is also forced, but by the DATA rather than by eva: CLS002 spans 11
    distinct native voxel spacings, so there is no single trained spacing to conform to and
    conforming would move hidden data AWAY from what this head saw. This is the same reasoning
    predict_base's v3 header records for the shipped T1/T2/T5 heads. Do NOT "improve" it by
    copying T3's or T4's conform in.

LATE FUSION IS LOAD-BEARING, AND AT 3 CHANNELS IT IS NOT SHAPE-INVISIBLE
-----------------------------------------------------------------------
PrimusCLSREG._encode (asparagus primus.py:154-161) branches on self.late_fusion. The False
branch is `return self.encoder(x)` and NEVER calls self.eva, leaving mean-pool(Conv3d) -> Linear
-- the Phase-6 headless defect. At input_channels=1 the two branches are shape-identical, which
is why the T3 gate needs an eva forward hook to see the difference at all. HERE, at
input_channels=3, they are NOT shape-identical: primus.py:65 builds
PatchEmbed(..., 1 if late_fusion else input_channels, ...) and primus.py:97 sizes
ClsRegHead(input_channels = embed_dim * input_channels if late_fusion else embed_dim), so the
twin differs in the stem projection AND the head width. Strict loading can therefore see the T1
defect too -- which is why containers/p21_gate_t124.py records BOTH readings for t1
(negative_control_calls == 0 AND negative_control_shape_bad > 0) and states that the second one
is a genuine difference from T3, not a restatement of it.

The eva hook still fires exactly ONCE for this net, not once per modality: _encode reshapes to
x.view(B*N, 1, ...) and makes a single _encode_single call on a batch of B*N. Measured (job
2069055, recorded in cluster/ijepa_ft/results/p21_ft_t124_jobmap.json). The per-batch COST is
still ~3x a single-modality net's, because the eva batch is multiplied even though the call
count is not.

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

from predict_base import clsreg_logits, write_txt, DEFAULT_OUTPUT
from asparagus.modules.networks.primus import primus_m_clsreg

# --- module constants: p21_gate_t124.py imports and asserts these against the staged spec, so
# --- they live at module level as LITERALS. G-prov's digest of this file is then the audit
# --- trail for every one of them, rather than a runtime lookup nobody can re-check later.
#
#   VIT_TARGET            == training.patch_size == training.target_size (the dispatched
#                            override, re-asserted by the ft wrapper from hydra/overrides.yaml)
#   VIT_PATCH_EMBED_SIZE  == configs/model/core/primus.yaml:31
#   VIT_EXPECTED_TENSORS  == 376, MEASURED on a real primus_m_clsreg(3, 2, late_fusion=True)
#                            instantiation (job 2069055; grads 375/375 + 1 buffer)
#   VIT_EXPECTED_TOKENS   == (160 / 8)^3 = 20^3 -- the eva hook's first input is (B, 8000, 864)
VIT_TARGET = (160, 160, 160)
VIT_PATCH_EMBED_SIZE = 8
VIT_EXPECTED_TENSORS = 376
VIT_EXPECTED_TOKENS = 8000
IN_CHANNELS = 3
OUT_CHANNELS = 2
LATE_FUSION = True
# None is an EXACT no-op inside predict_base._resample_to_spacing (same object returned, no
# interpolation call). See the GEOMETRY block above for why t1 gets no conform.
TARGET_SPACING = None
CKPT = "/app/model.ckpt"

# The flags whose volumes are actually stacked, in TRAINED ORDER. --t2s/--swi are accepted and
# ignored: the head has no 4th/5th channel, and defining them prevents an argparse SystemExit.
STACKED_FLAGS = ("--flair", "--adc", "--dwi")

# Observability side-channel for p21_gate_t124.py, keyed by checkpoint path. Populated by
# load_primus_asserted as a pure side effect: the loader's SIGNATURE stays at one return value
# so the gate calls it unchanged, while the gate's JSON quotes the SHIPPED loader's own
# matched/own/shape_bad counts instead of a re-implemented copy that could silently diverge.
LOAD_AUDIT = {}


def load_primus_asserted(ckpt_path):
    """Build the Phase-21 T1 ViT net and load ckpt_path with a STRICT 376/376 full-load assert.

    Key-cleaning below is copied VERBATIM from predict_base.py:158-164 (strip a leading
    "model.", then remove any "_orig_mod." substring) -- never a reinvented prefix stripper, so
    this loader's notion of a matching key can never diverge from the shipped wrappers'. The
    "_orig_mod." prefix appears because the finetune ran under compile_mode "default".
    """
    net = primus_m_clsreg(
        input_channels=IN_CHANNELS,             # CLS002 n_modalities = 3
        output_channels=OUT_CHANNELS,           # CLS002 n_classes = 2 -> softmax, never argmax
        patch_size=VIT_TARGET,                  # == training.patch_size == training.target_size
        patch_embed_size=VIT_PATCH_EMBED_SIZE,
        dropout_rate=0.0,
        late_fusion=LATE_FUSION,                # LOAD-BEARING (primus.py:154-161)
    )
    if net.late_fusion is not True:
        raise SystemExit(
            f"task1_vit_predict: constructed net.late_fusion={net.late_fusion!r}, expected True. "
            "PrimusCLSREG._encode (primus.py:154-161) would return self.encoder(x) and never "
            "call self.eva -- a headless mean-pool(Conv3d)->Linear model, the Phase-6 defect."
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
        # the CHECKPOINT's own tensor count, distinct from `own` which is the constructed NET's
        # count -- p21_gate_t124.py reports this one as `n_state_dict`, so the two must not be
        # conflated.
        "n_ckpt_tensors": len(cleaned),
        "required": VIT_EXPECTED_TENSORS,
        "late_fusion": bool(net.late_fusion),
        # epoch/global_step are the ONLY discriminators between best.ckpt and last.ckpt, whose
        # file sizes are identical.
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "global_step": ckpt.get("global_step") if isinstance(ckpt, dict) else None,
    }

    if len(shape_bad) != 0 or len(matched) != len(own) or len(own) != VIT_EXPECTED_TENSORS:
        print(f"FATAL strict-load-assert failed for {ckpt_path}: "
              f"model tensors={len(own)} (expected {VIT_EXPECTED_TENSORS}) "
              f"matched={len(matched)} shape_bad={len(shape_bad)}", file=sys.stderr)
        raise SystemExit(
            f"task1_vit_predict: {ckpt_path} did not strictly full-load (matched={len(matched)}/"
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
    """Print each input's RAS shape and header zooms to STDERR, plus which axes will be PADDED.

    THIS IS A PRINT, NOT A GATE, and it must never raise. It exists so the deployment risk is
    post-hoc readable from the organizers' own logs: a hidden case shorter than 160 voxels on
    some axis takes a constant-fill pad path (asparagus Torch_Pad, pad_value = "min" of the
    ALREADY z-normed volume) that the ViT never saw at training. Same class of risk recorded for
    T5's 104 mm box and for the T3 ViT wrapper.
    """
    try:
        import nibabel as nib

        for p in paths:
            ras = nib.as_closest_canonical(nib.load(p))
            shape = tuple(int(s) for s in ras.shape[:3])
            zooms = tuple(float(z) for z in ras.header.get_zooms()[:3])
            short_axes = [i for i, (s, t) in enumerate(zip(shape, VIT_TARGET)) if s < t]
            print(f"[task1_vit] pre-crop geometry: {os.path.basename(p)} ras_shape={shape} "
                  f"zooms_mm={zooms} target={VIT_TARGET} axes_padded={short_axes} "
                  f"conform=NONE(by design)", file=sys.stderr)
    except Exception as exc:                     # never fail the case over a log line
        print(f"[task1_vit] pre-crop geometry unavailable "
              f"({type(exc).__name__}: {exc})", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description="Task 1 CLS002 Infarct -- single-head primus (ViT), Phase 21 Open-Track "
                    "VALIDATION read only, never a Methods artifact"
    )
    parser.add_argument("--flair", required=True, help="FLAIR NIfTI (stacked, channel 0)")
    parser.add_argument("--adc", required=True, help="ADC NIfTI (stacked, channel 1)")
    parser.add_argument("--dwi", required=True,
                        help="DWI b1000 NIfTI (stacked, channel 2; released as dwi_b1000.nii.gz)")
    parser.add_argument("--t2s", required=False, default=None,
                        help="T2* NIfTI (ACCEPTED, NOT stacked). required=False on purpose: the "
                             "evaluator supplies exactly ONE of t2s/swi.")
    parser.add_argument("--swi", required=False, default=None,
                        help="SWI NIfTI (ACCEPTED, NOT stacked). required=False on purpose.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help="Output FILE path for the scalar .txt (default /output)")
    args = parser.parse_args()

    stacked = [args.flair, args.adc, args.dwi]      # TRAINED ORDER -- do not reorder
    _log_pre_crop_geometry(stacked)

    model = load_primus_asserted(CKPT)
    logits = clsreg_logits(
        model, stacked,
        target_size=VIT_TARGET,                    # 160^3 -- forced by eva's pos_embed
        target_spacing=TARGET_SPACING,             # None -> exact no-op, by design
    )                                              # (1, 2) float32 on CPU
    prob = torch.softmax(logits, dim=-1)[0, 1].item()   # P(positive); NEVER argmax (AUROC)

    out_path = write_txt(args.output, prob)        # --output is the exact .txt FILE path
    print(f"[task1_vit] prob={prob:.6f} -> {out_path}")


if __name__ == "__main__":
    main()
