#!/usr/bin/env python3
"""
G4 — silent partial-load audit for the shipped FOMO26 containers.

WHY. `containers/predict_base.py:165` loads the checkpoint with
`load_state_dict(..., strict=False)`. That call cannot fail: a key present in the model but
absent from the checkpoint stays at its Kaiming random init, silently, and the container
still emits a well-formed prediction. This project has already been bitten by exactly this
failure class once (T1's 3-channel stem never received pretrained weights — 2,592 params
stayed random, reproduced three times), and the official validator cannot see it: its 19
fixtures are 32x32x16 synthetic noise, so a half-random network passes format validation.

`docs/final_plan_20260803.md` lists this as required pre-flight gate **G4**. Job `2011320`
(CPU, COMPLETED rc=0) ran this gate for t1-t5 and passed clean (450/500/450/500/450 tensors
loaded, 0 params left random, 0 shape mismatches, weights verifiably changed) — that job is
the t1-t5-only baseline this revision extends, not re-derives.

WHAT (this revision). Two things changed from the job-2011320 script:
  1. Extended to t6/t7 (the v3 pretrained-stem containers), which job 2011320 did not cover
     at all. t6/t7 are checked ENCODER-SCOPED (zero missing AND zero unexpected among
     `encoder.*` keys only), not whole-model, because `task67_predict.py` loads the v3 stem
     with `model_type="cls_reg"` and calls only `model._encode(x)` — the audited model is
     built as `resenc_unet_b_clsreg` (decoder = a small `ClsRegHead`-style `decoder.fc.*`),
     but the real checkpoint was produced by `asp_pretrain` with `pretrain_net:
     resenc_unet_b` (decoder = a full `ResidualUNetDecoder`, e.g. `decoder.decoder_conv*.*`,
     `decoder.upsample*.*`). Verified directly: identical encoder key sets between the two
     builds, completely DISJOINT decoder key sets — so scoping only `missing` (not
     `unexpected`) would leave the checkpoint's real decoder tensors counted as unscoped
     `unexpected`, which verdicts `UNUSED_CKPT_TENSORS` instead of `CLEAN`. Both remainders
     are harmless for t6/t7 because `predict_base.embed` calls only `model._encode(x)` — no
     code path ever reads a decoder weight for tasks 6/7.
  2. `audit()` is now split into a pure `audit_state_dict(task, cleaned)` core (no file I/O,
     directly unit-testable against a synthetic dict) plus a thin file-backed wrapper. A new
     `--selftest` CLI mode exercises 5 scenarios with no checkpoint, no GPU, no cluster —
     including the exact disjoint-decoder shape described above.

WHAT (2026-08-08, an earlier task). Extended for T1 arm-D's late-fusion 6-seed ensemble
(`task1_ensD.sif`): TASK_SPEC entries may now be an optional 5-tuple whose 5th element is
`late_fusion` (default `False` for every pre-existing 4-tuple entry, so all 7 original rows are
byte-for-byte unaffected). `build()` threads `late_fusion` ONLY into the `cls_reg` branch's
`resenc_unet_b_clsreg(..., late_fusion=...)` call — the `seg` branch does not accept the kwarg
and is untouched. A 6th `--selftest` check proves the two fusion modes are NOT silently
interchangeable at T1's real `input_channels=3` (flair+adc+dwi) — see `run_selftest()` for why
`input_channels=1` (the value literally suggested by an earlier task's own planning doc) cannot
demonstrate this at all: `ResidualEncoderUNetCLSREG`'s encoder always receives
`input_channels=1 if late_fusion else input_channels`, and its decoder receives
`features_per_stage[-1] * input_channels if late_fusion else features_per_stage[-1]` — at
`input_channels=1` both expressions collapse to the same value regardless of `late_fusion`, so a
1-channel late-fusion checkpoint IS bit-for-bit shape-interchangeable with a 1-channel
early-fusion net. Only at `input_channels > 1` (T1's real value is 3) does the encoder's first
conv (1 vs 3 in-channels) and the decoder's Linear (320 vs 960 in-features) actually diverge —
which is also exactly the real production risk this gate exists to catch (an arm-D late-fusion
checkpoint silently loaded by `predict_base.load_model`'s early-fusion default, the same
architecture as the existing `"t1"` TASK_SPEC row).

For every task, this reconstructs the network with the EXACT constructor arguments the
shipped wrapper passes, applies the EXACT key-cleaning the wrapper applies, and reports:
  - missing keys   -> parameters left at random init (the silent failure)
  - unexpected keys-> checkpoint tensors the model never consumes
  - shape mismatches (PyTorch raises on these even under strict=False, so a clean run also
    proves no tensor was silently reshaped)
  - per-tensor element counts, so "N of M tensors" can be restated as "K of P parameters"
  - for encoder-scoped tasks: the out-of-scope missing/unexpected remainders, reported
    (never dropped) and never fatal.

Read-only: opens the checkpoint, builds a model in memory, loads nothing to disk, writes no
file inside the container. No GPU. Nothing is rebuilt, retrained or submitted.
"""
import argparse
import copy
import json
import sys

import torch

from asparagus.modules.networks.resenc_unet import resenc_unet_b_clsreg, resenc_unet_b

# (model_type, input_channels, output_channels, scope[, late_fusion]) exactly as each shipped
# wrapper calls load_model() / embed(). Sources: containers/task{1,2,3,4,5}_predict.py,
# task67_predict.py, containers/task1_ensD_predict.py.
#
# scope="full"    -> zero missing AND zero unexpected across the ENTIRE state_dict (t1-t5:
#                     the shipped wrapper loads the whole model and uses the whole model).
# scope="encoder" -> zero missing AND zero unexpected among "encoder."-prefixed keys ONLY
#                     (t6/t7: task67_predict.py calls only model._encode(x); the checkpoint's
#                     decoder tensors are a real, disjoint-name remainder from a different
#                     decoder class — see module docstring point 1 — reported but non-fatal).
# late_fusion (5th element, OPTIONAL, default False) -> threaded into build()'s cls_reg branch
#                     only. Every pre-existing 4-tuple row below is unaffected (unpacked as
#                     late_fusion=False by audit_state_dict, byte-for-byte the old behavior).
TASK_SPEC = {
    "t1": ("cls_reg", 3, 2, "full"),      # CLS002 infarct: flair+adc+dwi
    "t2": ("seg", 2, 2, "full"),          # SEG009 meningioma: flair+dwi, binary
    "t3": ("cls_reg", 1, 1, "full"),      # REGR002 brain age: t1, scalar
    "t4": ("seg", 1, 3, "full"),          # SEG010 trigeminal: t2, {bg, nerve, vessel}
    "t5": ("cls_reg", 1, 2, "full"),      # CLS003 polymicrogyria: t1
    "t6": ("cls_reg", 1, 2, "encoder"),   # v3 pretrained stem, embedding via model._encode(x)
    "t7": ("cls_reg", 1, 2, "encoder"),   # same wrapper/model as t6 (task67_predict.py)
    # An earlier task: T1 arm-D 6-seed late-fusion ensemble (task1_ensD.sif). Same 3-modality
    # contract as "t1" above (flair+adc+dwi); late_fusion=True is the ONLY difference, and it
    # is what this file's new selftest checks 6a/6b exist to prove is load-bearing.
    "t1_armd": ("cls_reg", 3, 2, "full", True),
}

ENCODER_PREFIX = "encoder."


def build(model_type, in_ch, out_ch, late_fusion=False):
    """`late_fusion` is threaded ONLY into the cls_reg branch — resenc_unet_b (seg) has no such
    kwarg and every seg TASK_SPEC row (t2, t4) omits the 5th tuple element, so this parameter
    defaults to False and the seg branch is byte-for-byte untouched."""
    if model_type == "cls_reg":
        return resenc_unet_b_clsreg(
            input_channels=in_ch, output_channels=out_ch, dimensions="3D",
            late_fusion=late_fusion,
        )
    return resenc_unet_b(dimensions="3D", input_channels=in_ch, output_channels=out_ch)


def clean_keys(state_dict):
    """Byte-identical to predict_base.load_model's cleaning loop."""
    cleaned = {}
    for k, v in state_dict.items():
        nk = k
        if nk.startswith("model."):
            nk = nk[len("model."):]
        nk = nk.replace("_orig_mod.", "")
        cleaned[nk] = v
    return cleaned


def audit_state_dict(task, cleaned):
    """Pure core: no file I/O, no torch.load — directly unit-testable against a synthetic
    state_dict (see run_selftest). `task` selects a TASK_SPEC entry (real or a temporary
    _selftest_* entry); `cleaned` is an already key-cleaned state_dict."""
    spec = TASK_SPEC[task]
    model_type, in_ch, out_ch, scope = spec[:4]
    late_fusion = spec[4] if len(spec) > 4 else False

    model = build(model_type, in_ch, out_ch, late_fusion=late_fusion)
    model_sd = model.state_dict()

    # Compute missing/unexpected from the KEY SETS rather than from load_state_dict's return
    # value. The network subclasses gardening_tools' BaseNet, which overrides load_state_dict
    # and returns None instead of PyTorch's _IncompatibleKeys namedtuple — so the shipped
    # wrapper could not inspect the result even if it wanted to. That is itself part of what
    # makes this failure class silent, and it is recorded in the output below.
    missing_all = sorted(set(model_sd) - set(cleaned))       # left at random init (unscoped)
    unexpected_all = sorted(set(cleaned) - set(model_sd))     # never consumed (unscoped)
    shared = sorted(set(model_sd) & set(cleaned))
    mismatched = [
        {
            "key": k,
            "model_shape": list(model_sd[k].shape),
            "ckpt_shape": list(cleaned[k].shape),
        }
        for k in shared
        if tuple(model_sd[k].shape) != tuple(cleaned[k].shape)
    ]

    # Scope both missing AND unexpected symmetrically. For scope=="full" this is a no-op
    # (in-scope == unscoped, out-of-scope lists are empty). For scope=="encoder" (t6/t7),
    # filter to encoder.* keys and record the remainder — the real checkpoint's decoder
    # tensors (a genuinely different decoder class, disjoint names from the audited model's
    # decoder — see module docstring) — as expected/benign, never silently dropped and never
    # counted against the verdict, because predict_base.embed never reads a decoder weight.
    if scope == "encoder":
        missing = [k for k in missing_all if k.startswith(ENCODER_PREFIX)]
        unexpected = [k for k in unexpected_all if k.startswith(ENCODER_PREFIX)]
        missing_keys_out_of_scope = [k for k in missing_all if not k.startswith(ENCODER_PREFIX)]
        unexpected_keys_out_of_scope = [k for k in unexpected_all if not k.startswith(ENCODER_PREFIX)]
    else:
        missing = missing_all
        unexpected = unexpected_all
        missing_keys_out_of_scope = []
        unexpected_keys_out_of_scope = []

    # Snapshot a few tensors so we can PROVE the load actually mutated the weights rather
    # than silently no-op'ing (a random-init model and a loaded model must differ). Restrict
    # the probe candidate to scope-matching keys — for t6/t7 that means an encoder tensor,
    # since predict_base.embed never touches a decoder weight.
    scope_prefix = ENCODER_PREFIX if scope == "encoder" else None
    probe_candidates = [
        k for k in shared
        if (scope_prefix is None or k.startswith(scope_prefix)) and model_sd[k].numel() > 1000
    ]
    probe_key = probe_candidates[0] if probe_candidates else None
    before = model_sd[probe_key].clone() if probe_key else None

    try:
        model.load_state_dict(cleaned, strict=False)
        shape_error = None
    except RuntimeError as exc:
        shape_error = str(exc)

    after = model.state_dict()[probe_key] if probe_key else None
    weights_actually_changed = (
        bool((before != after).any().item()) if probe_key is not None else None
    )
    # n_missing/n_unexpected tensor counts are driven by the IN-SCOPE lists only — never the
    # _all versions — same as VERDICT below.
    n_missing_params = sum(int(model_sd[k].numel()) for k in missing if k in model_sd)
    n_total_params = sum(int(v.numel()) for v in model_sd.values())

    return {
        "task": task,
        "model_type": model_type,
        "input_channels": in_ch,
        "output_channels": out_ch,
        "scope": scope,
        "late_fusion": late_fusion,
        "n_tensors_model": len(model_sd),
        "n_tensors_ckpt_cleaned": len(cleaned),
        "n_tensors_loaded": len(model_sd) - len(missing),
        "n_missing_tensors": len(missing),
        "n_unexpected_tensors": len(unexpected),
        "n_params_model": n_total_params,
        "n_params_left_random": n_missing_params,
        "frac_params_left_random": (
            n_missing_params / n_total_params if n_total_params else None
        ),
        "n_shape_mismatches": len(mismatched),
        "shape_mismatches": mismatched[:20],
        "missing_keys": missing[:60],
        "unexpected_keys": unexpected[:60],
        "missing_keys_out_of_scope": missing_keys_out_of_scope[:60],
        "unexpected_keys_out_of_scope": unexpected_keys_out_of_scope[:60],
        "shape_error": shape_error,
        "probe_key": probe_key,
        "weights_actually_changed": weights_actually_changed,
        "load_state_dict_returns_none": True,
        # VERDICT is driven entirely by the IN-SCOPE missing/unexpected (never the _all
        # versions): SHAPE_MISMATCH > LOAD_WAS_NOOP > CLEAN > SILENT_PARTIAL_LOAD >
        # UNUSED_CKPT_TENSORS. main()'s non-zero-exit set stays exactly
        # {SILENT_PARTIAL_LOAD, SHAPE_MISMATCH, LOAD_WAS_NOOP}, unchanged by this fix — a
        # correctly-scoped t6/t7 (which now legitimately verdicts CLEAN) can never trip
        # build_all.sh's G4_FAIL gate, and even a genuine future UNUSED_CKPT_TENSORS stays
        # non-fatal by design, exactly as for t1-t5 today.
        "VERDICT": (
            "SHAPE_MISMATCH" if (shape_error or mismatched)
            else "LOAD_WAS_NOOP" if weights_actually_changed is False
            else "CLEAN" if not missing and not unexpected
            else "SILENT_PARTIAL_LOAD" if missing
            else "UNUSED_CKPT_TENSORS"
        ),
    }


def audit(task, ckpt_path):
    """Thin file-backed wrapper around audit_state_dict: torch.load + clean_keys, then
    merge in ckpt/epoch/global_step provenance fields."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    cleaned = clean_keys(raw)

    result = audit_state_dict(task, cleaned)
    result["ckpt"] = ckpt_path
    result["epoch"] = ckpt.get("epoch") if isinstance(ckpt, dict) else None
    result["global_step"] = ckpt.get("global_step") if isinstance(ckpt, dict) else None
    return result


def run_selftest():
    """No checkpoint, no GPU, no cluster. Six checks proving the scope logic is correct,
    including the exact real-world t6/t7 shape (check 5): a genuinely disjoint decoder class
    sharing only the encoder config must verdict CLEAN under encoder scope, with its
    remainder reported, not silently dropped and not falsely flagged as a defect. Check 6
 proves late_fusion is load-bearing, not a no-op flag — see below for why it
    must run at input_channels=3, not 1."""
    results = []

    def check(name, cond):
        results.append((name, bool(cond)))
        print(f"[selftest] {name}: {'PASS' if cond else 'FAIL'}")

    # Temporarily register two throwaway TASK_SPEC entries so audit_state_dict can be
    # exercised at both scopes against the identical checkpoint.
    TASK_SPEC["_selftest_full"] = ("cls_reg", 1, 2, "full")
    TASK_SPEC["_selftest_encoder"] = ("cls_reg", 1, 2, "encoder")
    # An earlier task, check 6 below: registered here (not inline at point of use) so the `finally`
    # cleanup list stays a flat, obviously-complete set, matching this function's own style.
    TASK_SPEC["_selftest_latefusion"] = ("cls_reg", 3, 2, "full", True)
    try:
        # A second, independently-initialized instance (a donor) stands in for "the real
        # checkpoint" — copy its state_dict so mutating the audited model's weights during
        # load_state_dict cannot alias the donor's tensors.
        donor = build("cls_reg", 1, 2)
        full_ckpt = copy.deepcopy(donor.state_dict())
        encoder_only_ckpt = {k: v for k, v in full_ckpt.items() if k.startswith(ENCODER_PREFIX)}
        # Simulates the historical T1 failure: one encoder tensor never made it into the ckpt.
        one_key = next(iter(encoder_only_ckpt))
        encoder_missing_one_ckpt = {k: v for k, v in encoder_only_ckpt.items() if k != one_key}

        r1 = audit_state_dict("_selftest_full", full_ckpt)
        check("1 full-scope, full checkpoint -> CLEAN", r1["VERDICT"] == "CLEAN")

        r2 = audit_state_dict("_selftest_encoder", encoder_only_ckpt)
        check(
            "2 encoder-scope, encoder-only checkpoint -> CLEAN with out-of-scope remainder",
            r2["VERDICT"] == "CLEAN" and len(r2["missing_keys_out_of_scope"]) > 0,
        )

        # The IDENTICAL checkpoint under the wrong scope is caught — proves scope is not a
        # no-op flag: the same encoder-only dict verdicts CLEAN as "encoder" but
        # SILENT_PARTIAL_LOAD as "full" (the decoder is legitimately missing under "full").
        r3 = audit_state_dict("_selftest_full", encoder_only_ckpt)
        check(
            "3 full-scope, encoder-only checkpoint -> SILENT_PARTIAL_LOAD",
            r3["VERDICT"] == "SILENT_PARTIAL_LOAD",
        )

        r4 = audit_state_dict("_selftest_encoder", encoder_missing_one_ckpt)
        check(
            "4 encoder-scope, one encoder key missing -> SILENT_PARTIAL_LOAD, key caught",
            r4["VERDICT"] == "SILENT_PARTIAL_LOAD" and one_key in r4["missing_keys"],
        )

        # Check 5 — the case this revision exists for. A real resenc_unet_b (seg) donor has
        # a genuinely disjoint decoder from resenc_unet_b_clsreg (ClsRegHead-style decoder),
        # unlike checks 1-4's filtered-subset donors — this reproduces the exact real-world
        # t6/t7 shape: identical encoder config, completely different decoder class.
        seg_donor = build("seg", 1, 2)
        disjoint_decoder_ckpt = seg_donor.state_dict()  # no deepcopy needed; nothing mutates it
        r5 = audit_state_dict("_selftest_encoder", disjoint_decoder_ckpt)
        check(
            "5 encoder-scope, disjoint-decoder checkpoint (real t6/t7 shape) -> CLEAN, "
            "decoder remainder reported in unexpected_keys_out_of_scope",
            r5["VERDICT"] == "CLEAN" and len(r5["unexpected_keys_out_of_scope"]) > 0,
        )

        # Check 6 — the case T1 arm-D's task1_ensD.sif exists to be gated by:
        # late_fusion must NOT be silently interchangeable with early fusion at the SAME
        # declared modality count. This MUST run at input_channels=3 (T1's real flair+adc+dwi
        # count), never 1: ResidualEncoderUNetCLSREG's encoder always receives
        # `input_channels=1 if late_fusion else input_channels`, and its decoder receives
        # `features_per_stage[-1] * input_channels if late_fusion else features_per_stage[-1]`.
        # At input_channels=1 BOTH expressions collapse to the identical value regardless of
        # late_fusion (1 if True else 1 == 1; 320*1 if True else 320 == 320) — a 1-channel
        # late-fusion checkpoint is bit-for-bit shape-interchangeable with a 1-channel
        # early-fusion net, so a check built that way could never demonstrate non-
        # interchangeability (it would silently, incorrectly, verdict CLEAN both ways). At
        # input_channels=3 the two diverge for real: encoder in-channels 1 vs 3, decoder
        # in-features 320 vs 960 (matching cluster/t1_arms/README.md's measured "head
        # Linear(960,2)" for late-fusion T1 vs early fusion's 320).
        latefusion_donor = build("cls_reg", 3, 2, late_fusion=True)
        latefusion_ckpt = copy.deepcopy(latefusion_donor.state_dict())

        r6a = audit_state_dict("_selftest_latefusion", latefusion_ckpt)
        check(
            "6a late-fusion(3ch) checkpoint vs its own late-fusion(3ch) spec -> CLEAN",
            r6a["VERDICT"] == "CLEAN",
        )

        # Compared against the REAL, unmodified "t1" TASK_SPEC row (early-fusion, in_ch=3) --
        # the exact architecture predict_base.load_model()'s early-fusion default would build,
        # and exactly the silent-misload this whole gate exists to catch for arm D (T-kjo-04).
        r6b = audit_state_dict("t1", latefusion_ckpt)
        check(
            "6b late-fusion(3ch) checkpoint vs the real early-fusion 't1' spec -> NOT silently "
            "CLEAN (SILENT_PARTIAL_LOAD or SHAPE_MISMATCH)",
            r6b["VERDICT"] in ("SILENT_PARTIAL_LOAD", "SHAPE_MISMATCH"),
        )
    finally:
        del TASK_SPEC["_selftest_full"]
        del TASK_SPEC["_selftest_encoder"]
        del TASK_SPEC["_selftest_latefusion"]

    ok = all(passed for _, passed in results)
    print("SELFTEST OK" if ok else "SELFTEST FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description="G4 silent partial-load audit")
    ap.add_argument("--task", required=False, default=None, choices=sorted(
        k for k in TASK_SPEC if not k.startswith("_selftest")
    ))
    ap.add_argument("--ckpt", default="/app/model.ckpt")
    ap.add_argument(
        "--selftest", action="store_true",
        help="Run 6 local self-checks (no checkpoint, no GPU, no cluster) and exit.",
    )
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if run_selftest() else 1)

    if args.task is None:
        ap.error("--task is required unless --selftest is given")

    res = audit(args.task, args.ckpt)
    print(json.dumps(res, indent=2))
    print(f"\n### G4 {args.task}: {res['VERDICT']} — "
          f"{res['n_tensors_loaded']}/{res['n_tensors_model']} tensors loaded "
          f"(scope={res['scope']}), "
          f"{res['n_params_left_random']:,} of {res['n_params_model']:,} params left random "
          f"({100 * (res['frac_params_left_random'] or 0):.4f}%)")
    # Non-zero exit only for the failure this gate exists to catch.
    sys.exit(1 if res["VERDICT"] in ("SILENT_PARTIAL_LOAD", "SHAPE_MISMATCH", "LOAD_WAS_NOOP") else 0)


if __name__ == "__main__":
    main()
