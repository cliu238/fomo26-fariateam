#!/usr/bin/env python3
"""
Task 3 (Open-Track hidden read ONLY) -- REGR002 Brain age through the project's FIRST primus
(ViT) inference path. Becomes /app/predict.py inside the Phase-21 image.

NOT the shipped Methods containers/task3_predict.py and never a candidate to replace it. Both
T3 TEST quotas are already consumed, so nothing here can ship; this wrapper exists to buy one
hidden-set read of a ViT encoder on Open-Track T3 VAL queue 9619547.

AUTHORITATIVE contract (FOMO26 Synapse wiki 640840), identical to the shipped T3 wrapper:
    flags : --t1 --output          (exactly these two -- no --model_ckpt, there are three heads)
    output: .txt scalar in YEARS, written from the regression logit directly, with no
            activation and no scaling (asparagus clsreg_module.py:229). This is regression:
            no probability transform and no class selection anywhere in this file.

WHAT THIS SHIPS
---------------
Three fixed internal checkpoints /app/model_seed{0,1,2}.ckpt -- the three seeds of ONE Phase-20
ViT arm, each a `primus_m_clsreg` finetune of REGR002 at 160^3 / 1.0 mm. Paths are resolved at
build time from cluster/open_track/p21_vit_head_pins.json, never hand-transcribed here (the
established naming: task1_ensD_predict.py:77, task4_ens3_predict.py:133).

GEOMETRY -- FORCED, not a choice
-------------------------------
1.0 mm isotropic conform (predict_base.T3_TRAINED_SPACING) then a 160^3 center crop. The
"inseparable triple" recorded identically in cluster/ijepa_ft/results/b1_runs.json and
b3_arm_runs.json is `+model._cls_net.late_fusion=true`, `training.patch_size=[160,160,160]`,
`training.target_size=[160,160,160]`; eva.pos_embed is built for 20^3 = 8000 tokens and RAISES
at 128^3. predict_base's shared 128-cube cls/reg constant is therefore NOT importable here and
is deliberately absent from this file, and predict_base's resenc-only network builder is not
imported either (it can only construct resenc_unet_b_clsreg / resenc_unet_b). Everything else in
predict_base -- _stack_raw_ras, _resample_to_spacing, the val/test transform, the bf16 forward,
write_txt -- is reused UNCHANGED: that is the validated path that scored MAE 9.676 / CORR 0.666,
rank 1 of 17, on this exact hidden set.

The conform is required for the same reason it is required for the shipped resenc T3 head: the
organizers deliver hidden T3 at native acquisition spacing with no resample
(docs/organizer_reply_20260802.md) while REGR002 is 494/494 at exactly 1.0 mm, so a fixed VOXEL
crop would scan a different anatomical extent at every other spacing. It is an exact no-op on
already-1 mm input (predict_base._resample_to_spacing returns the same object).

THE ENSEMBLE
------------
Arithmetic MEAN of the three per-seed scalars, computed ONCE. For a scalar regression head the
"logit mean" and the "prediction mean" are the SAME operation -- the head emits the prediction
directly with no activation, so averaging logits and averaging predictions are identical by
construction. There is deliberately only one code path; do not add a second.

PERFORMANCE (read before "optimising" anything)
----------------------------------------------
Preprocessing runs THREE times, once per clsreg_logits call, because clsreg_logits is reused
unchanged rather than refactored. Estimated total 30-60 s against the 120 s/case budget
(an internal record Q3; comparators: task1_ensD.sif 35.64 s, task4_ens3.sif 89.43 s, and the
permanently-banned task4_ens5.sif at 136.91 s). If the MEASURED G-timing in an earlier plan exceeds
~100 s, the FIRST remedy is to strip `optimizer_states` at stage time (1.688 GiB -> 0.563 GiB per
checkpoint, removing ~2/3 of the squashfs read) because that cannot change a single output bit.
Caching the preprocessed tensor across the three heads is the SECOND remedy and does touch the
forward path, so it needs its own equivalence evidence.

The strip remedy has a PRE-SPECIFIED two-digest form and must never be improvised under deadline
pressure. cluster/open_track/p21_vit_head_pins.json carries, per head, a `strip_remedy` block
with the exact deterministic command, `source_sha256`, a `stripped_sha256` that starts null,
`state_dict_equivalence_verified` that starts false, and a `state_dict_equivalence_evidence`
object (`command`, `rc`, `n_tensors_total`, `n_tensors_matched`, `n_tensors_mismatched`,
`compared_utc`) that starts null. An earlier plan step (vii) and p21_primus_provenance_gate.py
assertion 1 accept the stripped digest ONLY once those fields are filled in by actually running
the recorded command AND the evidence object reports `rc` 0 with `n_tensors_matched` 376 -- the
COUNT, not the boolean, is what those gates read, because a boolean they read and trust would be
a self-asserted answer. Recorded honestly: this DOES admit a second, derived digest that matches
nothing on disk, which is a real widening of the provenance chain. It is fixed in form here so it
cannot be invented later. What compensates is an earlier plan's G-prov (baked digest == staged digest
for every /app file) plus p21_gate.py checks 6 and 7, whose per-head sha256 and
`epoch`/`global_step` read from INSIDE the built image survive a strip and still discriminate a
wrong checkpoint (best.ckpt is epoch 26 / step 6750 for run 575247; last.ckpt is epoch 49 /
step 12500, and the two files are byte-size identical so size proves nothing).

No graph compilation at inference. The checkpoints were produced under compile_mode "default",
and cluster/ijepa_ft/results/b1_smoke.json measured a +43 s one-time warmup; if the organizers
invoke the container once per case that is charged per case, 36% of the budget for zero benefit.
predict_base never compiles -- keep it that way.

THE `if __name__` GUARD AT THE BOTTOM IS LOAD-BEARING, NOT STYLE
----------------------------------------------------------------
containers/p21_gate.py does `from predict import load_primus_asserted, ...` so that the gate can
never test a divergent COPY of this loader. An unguarded module-level main() call would fire
argparse on import and abort the gate. Both precedents in this repo already do it
(task1_ensD_predict.py, task3_predict.py) -- mirror them, do not invent a variant.
"""
import argparse
import os
import sys

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from predict_base import clsreg_logits, write_txt, T3_TRAINED_SPACING, DEFAULT_OUTPUT
from asparagus.modules.networks.primus import primus_m_clsreg

# --- module constants: p21_gate.py imports and asserts these, so they live at module level ---
#
# Every value is DERIVED at source, none guessed:
#   VIT_TARGET           == training.patch_size == training.target_size (p20_ft_primus.slurm:198)
#   VIT_PATCH_EMBED_SIZE == configs/model/core/primus.yaml:31; confirmed on the artifact,
#                           encoder.proj.weight is (864, 1, 8, 8, 8)
#   VIT_EXPECTED_TENSORS  = 376 measured on run_id=575247/checkpoints/best.ckpt
#                           (375 parameters + 1 buffer, mask_token)
#   VIT_EXPECTED_TOKENS   = (160 / 8)^3 = 20^3 -- the eva hook's first input is (B, 8000, 864)
VIT_TARGET = (160, 160, 160)
VIT_PATCH_EMBED_SIZE = 8
VIT_EXPECTED_TENSORS = 376
VIT_EXPECTED_TOKENS = 8000

# Three fixed internal checkpoint paths -- replaces any single-checkpoint flag entirely.
SEED_CKPTS = [f"/app/model_seed{i}.ckpt" for i in range(3)]

# Observability side-channel for p21_gate.py, keyed by checkpoint path. Populated by
# load_primus_asserted as a pure side effect: the loader's SIGNATURE stays at one return value
# so the gate calls it unchanged, while the gate's JSON report quotes the SHIPPED loader's own
# matched/own/shape_bad counts instead of a re-implemented copy that could silently diverge.
LOAD_AUDIT = {}


def load_primus_asserted(ckpt_path):
    """Build the Phase-20 ViT net and load ckpt_path with a STRICT 376/376 full-load assert.

    The `net.late_fusion is True` check below is CHEAP AND NOT SUFFICIENT. At input_channels=1
    both fusion modes give identical weight shapes and identical state-dict key sets
    (primus.py:65 PatchEmbed(..., 1 if late_fusion else input_channels, ...) and primus.py:97
    ClsRegHead(input_channels = embed_dim * input_channels if late_fusion else embed_dim) both
    collapse to the same values), so strict loading, cluster/g4_silent_load_audit.py and the
    official validator are ALL blind to a headless model. Only PrimusCLSREG._encode
    (primus.py:154-161) differs: the False branch is `return self.encoder(x)` and NEVER calls
    self.eva, which is exactly the Phase-6 MAE 15.573 defect. THE REAL CONTROL IS THE `eva`
    FORWARD HOOK IN containers/p21_gate.py (check 4), with its late_fusion=False negative
    control (check 5) proving that hook can observe zero calls.

    Key-cleaning below is copied VERBATIM from predict_base.py:158-164 (strip a leading
    "model.", then remove any "_orig_mod." substring) -- never a reinvented prefix stripper, so
    this loader's notion of a matching key can never diverge from the shipped wrappers'. The
    "_orig_mod." prefix is present because the finetune ran under compile_mode "default"
    (hyper_parameters.compile_mode, measured on the artifact).
    """
    net = primus_m_clsreg(
        input_channels=1,                       # REGR002 n_modalities
        output_channels=1,                      # REGR002 n_classes -> SCALAR head, NEVER 2
        patch_size=VIT_TARGET,                  # == training.patch_size == training.target_size
        patch_embed_size=VIT_PATCH_EMBED_SIZE,
        dropout_rate=0.0,
        late_fusion=True,                       # LOAD-BEARING (primus.py:154-161)
    )
    if net.late_fusion is not True:
        raise SystemExit(
            f"task3_vit_predict: constructed net.late_fusion={net.late_fusion!r}, expected True. "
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
        # the CHECKPOINT's own tensor count (376 measured), distinct from `own` which is the
        # constructed NET's count -- p21_gate.py reports this one as `n_state_dict`, the key
        # An earlier plan step (xiv) asserts, so the two must not be conflated
        "n_ckpt_tensors": len(cleaned),
        "required": VIT_EXPECTED_TENSORS,
        "late_fusion": bool(net.late_fusion),
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "global_step": ckpt.get("global_step") if isinstance(ckpt, dict) else None,
    }

    if len(shape_bad) != 0 or len(matched) != len(own) or len(own) != VIT_EXPECTED_TENSORS:
        print(f"FATAL strict-load-assert failed for {ckpt_path}: "
              f"model tensors={len(own)} (expected {VIT_EXPECTED_TENSORS}) "
              f"matched={len(matched)} shape_bad={len(shape_bad)}", file=sys.stderr)
        raise SystemExit(
            f"task3_vit_predict: {ckpt_path} did not strictly full-load (matched={len(matched)}/"
            f"{len(own)}, shape_bad={len(shape_bad)}, required {VIT_EXPECTED_TENSORS}/"
            f"{VIT_EXPECTED_TENSORS})"
        )

    net.load_state_dict(
        {k: v for k, v in cleaned.items() if k in own and own[k].shape == v.shape},
        strict=False,
    )
    net.eval()
    return net


def _log_pre_crop_geometry(t1_path):
    """Print the input's RAS shape, header zooms and the 1 mm-conformed shape to STDERR.

    THIS IS A PRINT, NOT A GATE, and it must never raise. It exists so an internal record's U2.2
    deployment risk is post-hoc readable from the organizers' own logs: all 494 released T3
    volumes are 176x256x256 @ 1.0 mm, so the 160-cube crop always crops and never pads, but a
    hidden case shorter than 160 mm on some axis would take a constant-fill pad path the ViT
    never saw at training (asparagus Torch_Pad, pad_value="min" of the ALREADY z-normed volume).
    Same class of risk already recorded for T5's 104 mm box.
    """
    try:
        import nibabel as nib

        ras = nib.as_closest_canonical(nib.load(t1_path))
        shape = tuple(int(s) for s in ras.shape[:3])
        zooms = tuple(float(z) for z in ras.header.get_zooms()[:3])
        if any(z <= 0 for z in zooms):
            conformed = shape                    # degenerate header: the conform is a no-op
        else:
            conformed = tuple(
                max(1, int(round(n * (s / t))))
                for n, s, t in zip(shape, zooms, T3_TRAINED_SPACING)
            )
        short_axes = [i for i, (c, t) in enumerate(zip(conformed, VIT_TARGET)) if c < t]
        print(f"[task3_vit] pre-crop geometry: ras_shape={shape} zooms_mm={zooms} "
              f"conformed_1mm_shape={conformed} target={VIT_TARGET} "
              f"axes_padded={short_axes}", file=sys.stderr)
    except Exception as exc:                     # never fail the case over a log line
        print(f"[task3_vit] pre-crop geometry unavailable "
              f"({type(exc).__name__}: {exc})", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description="Task 3 REGR002 Brain age -- 3-seed primus (ViT) ensemble, Phase 21 "
                    "Open-Track hidden read only, never a Methods artifact"
    )
    parser.add_argument("--t1", required=True, help="T1 NIfTI input")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help="Output FILE path for the scalar .txt (default /output)")
    args = parser.parse_args()

    _log_pre_crop_geometry(args.t1)

    per_seed_ages = []
    for ckpt_path in SEED_CKPTS:
        model = load_primus_asserted(ckpt_path)
        logits = clsreg_logits(
            model, [args.t1],
            target_size=VIT_TARGET,                 # 160^3 -- the ONLY change vs the resenc path
            target_spacing=T3_TRAINED_SPACING,      # conform to the trained 1.0 mm iso first
        )                                           # (1, 1) float32 on CPU
        per_seed_ages.append(float(logits[0, 0].item()))   # scalar years, straight from the head
        del model                                   # load -> forward -> del, one net resident
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # The 3-seed ensemble, computed ONCE. Mean of the raw regression logits == mean of the
    # predictions for a scalar head with no activation; there is no second convention to pick.
    ensemble_age = sum(per_seed_ages) / len(per_seed_ages)

    out_path = write_txt(args.output, ensemble_age)   # --output is the exact .txt FILE path

    per_seed_str = " ".join(f"seed{i}={a:.6f}" for i, a in enumerate(per_seed_ages))
    print(f"[task3_vit] per-seed ages (years): {per_seed_str}")
    print(f"[task3_vit] ensemble age={ensemble_age:.6f} -> {out_path}")


if __name__ == "__main__":
    main()
