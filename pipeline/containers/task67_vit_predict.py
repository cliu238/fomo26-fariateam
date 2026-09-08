#!/usr/bin/env python3
"""
Tasks 6 + 7 -- SHARED embedding wrapper, primus (ViT) PRETRAINED-STEM variant.

an earlier plan (EXTRA-PLAN, owner-directed 2026-08-19: "t1到t7都要有至少一个投valid ...
这个是为后面论文做准备"). Open-Track VAL read only. Becomes /app/predict.py inside the
Phase-21 T6+T7 primus image.

AUTHORITATIVE contract (FOMO26 Synapse wiki 640840), IDENTICAL to the resenc wrappers:
    flags : --input --output        (ONE container covers BOTH task 6 and task 7)
    output: a 1-D .npy embedding per case

WHAT DIFFERS FROM containers/task67_centred_predict.py -- EXACTLY TWO THINGS
---------------------------------------------------------------------------
1. /app/model.ckpt is the primus PRETRAIN stem (run_id 733044, the reconstructive/AMAES-family
   arm -- the same stem as this phase's T3 read and its three queued T1/T2/T4 finetunes, so the
   cross-task ViT grid is stem-consistent), loaded by containers/p21_primus_stem.py instead of
   predict_base.load_model. That loader refuses a finetuned head and asserts an EXACT 374/374
   stem-subtree cover.
2. The frozen centring constant is 864-d instead of 320-d, because primus_m's embed_dim is 864
   (asparagus primus.py:305) where resenc_unet_b_clsreg's deepest stage is 320. The dimension is
   FORCED by the encoder under test; it is not a tuning choice, and the assert below refuses a
   mean whose width disagrees with the loaded stem's own FEATURE_DIM -- which is exactly what
   catches the resenc 320-d constant baked into a ViT image by mistake.

EVERYTHING ELSE IS THE SAME CODE, NOT MERELY THE SAME IDEA
----------------------------------------------------------
`predict_base.embed` is called UNCHANGED, at EMB_TARGET, so the ENTIRE preprocessing and pooling
chain is shared with the resenc containers that already have hidden VAL scores: RAS reorient ->
raw stack -> CPU_clsreg_val_test_transforms_crop(160^3, normalize=True) -> _encode ->
AdaptiveAvgPool3d((1,1,1)) -> flatten. This is the ONE place the ViT needs no geometric
concession at all:
predict_base.EMB_TARGET is ALREADY (160, 160, 160), which is precisely primus's trained
(160/8)^3 = 8000-token geometry. Zero preprocessing confound on this task.

`_encode` on a late-fusion PrimusCLSREG returns (1, 864, 20, 20, 20) (measured, job 2069062), a
5-D tensor -- so predict_base's `AdaptiveAvgPool3d` + `flatten` path applies to it verbatim and
needed no adaptation. Do NOT "modernise" it into a token-mean: that would be a second, unmeasured
pooling convention.

THE ONE NUMERIC DEVIATION, AND WHY IT IS THE SMALLER EVIL
---------------------------------------------------------
This wrapper pins CUDA out of view BEFORE torch is imported, so predict_base._device() resolves
to "cpu" THROUGH ITS OWN LOGIC and embed() takes its fp32 branch. predict_base is not patched and
embed() is not wrapped; the device policy is simply resolved differently by the same code.

The reason is that a centring constant MUST be computed in the same arithmetic as the embedding
it centres, or the fix is mis-applied -- and this project has no GPU budget to spare for a
494-subject derivation while three Phase-21 finetunes are queued, which is exactly why T5 and
T6+T7 were separated out as the no-GPU reads. So the constant is derived on CPU fp32 and served
on CPU fp32: self-consistent by construction.

The cost of NOT matching the resenc containers' bf16-on-GPU policy is already MEASURED, not
guessed. cluster/t67cond/verdict_labels.yaml records the full 2x3 sweep: {centred, fp32} is a WIN
at mean_dF1 0.314648 / mean_dAUROC 0.084293, {centred, bf16} is a WIN at 0.276686 / 0.081227,
`bf16_defect: false`, `bf16_cost_fraction: 0.042088`. So fp32 is the SLIGHTLY BETTER side of a
~4% axis, and bf16 was the resenc arms' primary only because it matched their served device path.
Recorded as a deviation rather than smoothed over: this arm and the resenc arms differ in
arithmetic precision by that swept amount, on top of the encoder difference under test.

THE CENTRING FIX IS APPLIED, AND THAT IS NOT OPTIONAL
-----------------------------------------------------
Subtracting a frozen constant mean is the difference between T6 macro-F1 0.358 and 0.464 on the
hidden set. It was a diagnosed embedding OFFSET defect, never a representation problem
Omitting it here would make the ViT look worse
for a reason that has nothing to do with the encoder, which is the one thing this comparison
exists to measure. The constant is /app/t67_centring_mean.json, re-derived FOR THIS STEM over the
same 494-subject Task_3 cohort through this same embed() path -- never inherited from v3 or from
cx_xmodal, exactly as containers/t67_centring_mean_cxxmodal.json was re-derived rather than
inherited.

predict_base.py is NOT touched by this file.
"""
import argparse
import glob
import json
import os
import sys

# BEFORE torch is imported anywhere (numpy is harmless, but predict_base imports torch). This
# makes torch.cuda.is_available() False, so predict_base._device() returns "cpu" by its own
# logic and embed() takes its fp32 branch -- see "THE ONE NUMERIC DEVIATION" above. Setting it
# after the import would be a no-op, which is why this line is here and not in main().
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predict_base import embed, write_npy, get_case_id, EMB_TARGET, DEFAULT_CKPT, DEFAULT_OUTPUT
from p21_primus_stem import load_primus_stem_asserted, assert_head_never_used, FEATURE_DIM

DEFAULT_MEAN_PATH = "/app/t67_centring_mean.json"

# Loaded once at module import -- the frozen centring constant.
with open(DEFAULT_MEAN_PATH) as _f:
    _MEAN_JSON = json.load(_f)
MEAN = np.array(_MEAN_JSON["mean_vector"], dtype=np.float32)
# THREE separate asserts, because each catches a different real mistake and a single combined
# one would let two of them hide behind the third.
#   (a) the JSON's own declared width must match its payload -- a truncated file;
#   (b) the payload must be FEATURE_DIM wide -- this is what refuses the resenc 320-d constant
#       containers/t67_centring_mean.json in a ViT image (WHAT VALUE FAILS: 320);
#   (c) the constant must be finite -- a NaN would silently poison every embedding.
assert MEAN.shape == (int(_MEAN_JSON["dim"]),), \
    f"t67_centring_mean.json declares dim={_MEAN_JSON['dim']} but mean_vector is {MEAN.shape}"
assert MEAN.shape == (FEATURE_DIM,), (
    f"t67_centring_mean.json mean_vector is {MEAN.shape}, but this container's stem emits "
    f"{FEATURE_DIM}-d features. A 320-d constant here is the resenc container's constant and "
    f"would silently corrupt every embedding.")
assert np.all(np.isfinite(MEAN)), "t67_centring_mean.json mean_vector carries non-finite values"


def _resolve_cases(input_path):
    """--input may be a single NIfTI file OR a directory of cases. Yield (case_id, path).

    Copied VERBATIM from containers/task67_centred_predict.py so the multi-case fallback cannot
    diverge between the two arms of the comparison.
    """
    if os.path.isdir(input_path):
        paths = sorted(glob.glob(os.path.join(input_path, "*.nii.gz")))
        paths += sorted(glob.glob(os.path.join(input_path, "*.nii")))
        for p in paths:
            yield get_case_id(p), p
    else:
        yield get_case_id(input_path), input_path


def main():
    parser = argparse.ArgumentParser(
        description="Tasks 6+7 shared embedding, primus ViT frozen pretrained stem (centred) "
                    "-- 1D .npy per case; Phase-21 Open-Track VAL read only")
    parser.add_argument("--input", required=True, help="NIfTI file OR a directory of cases")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output dir (default /output)")
    parser.add_argument("--model_ckpt", default=DEFAULT_CKPT,
                        help="primus PRETRAIN stem (default /app/model.ckpt)")
    args = parser.parse_args()

    # The device the constant was derived on and the device this run uses must agree. WHAT VALUE
    # FAILS: any build where CUDA_VISIBLE_DEVICES is forced non-empty from outside, which would
    # send embed() down its bf16 branch while the baked constant is fp32.
    import torch as _torch
    if _torch.cuda.is_available():
        raise SystemExit(
            "task67_vit: torch.cuda.is_available() is True despite CUDA_VISIBLE_DEVICES=%r. "
            "embed() would then run bf16 autocast while /app/t67_centring_mean.json was derived "
            "in fp32, so the centring constant would be applied in the wrong arithmetic. "
            "REFUSING rather than silently mis-centring every embedding."
            % (os.environ.get("CUDA_VISIBLE_DEVICES"),))

    model = load_primus_stem_asserted(args.model_ckpt)
    geom = assert_head_never_used(model)
    print(f"[task67_vit] stem loaded: 374/374 stem tensors, encode shape "
          f"{geom['encode_out_shape']}, tokens {geom['token_count']}, feature_dim {FEATURE_DIM}")
    print(f"[task67_vit] centring constant: dim={_MEAN_JSON['dim']} n={_MEAN_JSON.get('n')} "
          f"cohort={_MEAN_JSON.get('cohort')!r} dtype_source={_MEAN_JSON.get('dtype_source')!r}")

    # The evaluator passes ONE --input file + ONE --output .npy path -> write to args.output.
    # If --input is a directory (multi-case fallback), write each to <output parent>/<case>.npy.
    cases = list(_resolve_cases(args.input))
    multi = len(cases) > 1
    out_dir = os.path.dirname(str(args.output)) or "."
    for case_id, path in cases:
        emb = embed(model, [path], target_size=EMB_TARGET)   # 1D, dim=864
        emb = emb - MEAN                                     # the centring fix
        dest = os.path.join(out_dir, f"{case_id}.npy") if multi else args.output
        out_path = write_npy(dest, emb)                      # asserts ndim==1
        print(f"[task67_vit] case={case_id} dim={emb.shape[0]} -> {out_path}")


if __name__ == "__main__":
    main()
