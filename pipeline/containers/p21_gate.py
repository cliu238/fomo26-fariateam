#!/usr/bin/env python3
"""
p21_gate.py -- the IN-CONTAINER positive control that proves the ViT actually runs.

Staged into the Phase-21 image as /app/p21_gate.py and invoked by the build job with `$?`
captured DIRECTLY on the next line -- never through a pipe, never through `tee` or `grep`, whose
exit status is the LAST command's and which has already turned a real failure into
"ALL GATES PASSED" once in this repo. Redirecting
stdout to a file (`> gate.json`) is safe and is the intended usage: every human-readable line
goes to STDERR, so STDOUT is a single well-formed JSON object and nothing else.

WHY THIS FILE EXISTS
--------------------
`PrimusCLSREG._encode` (asparagus primus.py:154-161) branches on `self.late_fusion`. The False
branch is `return self.encoder(x)` and NEVER calls `self.eva`, leaving
mean-pool(Conv3d_8^3) -> Linear(864 -> 1) -- roughly 443 K trainable parameters, no attention.
That is precisely what Phase 6 measured at MAE 15.573.

At `input_channels=1` the two branches are INDISTINGUISHABLE to every instrument this project
already owns:
  * weight shapes are identical -- primus.py:65 `PatchEmbed(patch_embed_size,
    1 if late_fusion else input_channels, embed_dim)` and primus.py:97
    `ClsRegHead(input_channels = embed_dim * input_channels if late_fusion else embed_dim)`
    both collapse to the same values at 1 channel, so `strict=True` loading cannot see it;
  * `cluster/g4_silent_load_audit.py` says so itself for the algebraically identical resenc
    case (lines 47-56): *"at input_channels=1 both expressions collapse to the same value
    regardless of late_fusion, so a 1-channel late-fusion checkpoint IS bit-for-bit
    shape-interchangeable with a 1-channel early-fusion net"*. Its `--task t3` row also builds a
    resenc net, so it is the WRONG gate for this container twice over;
  * the official container-validator's fixtures are 32x32x16 synthetic noise and a headless
    model emits a perfectly well-formed scalar.

The ONLY instrument that can see it is an `eva` forward hook. A headless container would burn
one of only two unrecoverable Open-T3 VAL attempts and produce a number indistinguishable from
"the ViT is bad".

TWO INVOCATION MODES, because the killer gate must run at BUILD TIME on a CPU node
----------------------------------------------------------------------------------
The `late_fusion` question is ARCHITECTURAL, not numerical: a zeros tensor on CPU answers it
exactly as well as a real volume on an H100.
  --synthetic   forward torch.zeros(1, 1, 160, 160, 160) straight through model(x) under
                no_grad. No nibabel, no clsreg_logits, no GPU -> runs on --partition=cpu.
  --t1 <path>   the REAL path, through the shipped wrapper's own clsreg_logits call
                (1.0 mm conform -> z-norm -> pad -> 160-cube center crop -> bf16 forward).
                This is the only mode that measures peak GPU memory and the three per-seed
                scalars, because those are numerical and the synthetic input is not
                representative of them.
Exactly one of --synthetic and --t1 must be given; neither is a default.
Checks 1, 2, 3, 4, 5, 6-digests and 7 run in BOTH modes. Check 6's SCALAR distinctness and the
peak-memory report require --t1.

IT IMPORTS THE SHIPPED WRAPPER, IT DOES NOT DUPLICATE IT
--------------------------------------------------------
`import predict` (falling back to `task3_vit_predict` when /app/predict.py is absent, so the
gate is also runnable from a repo checkout) gives this gate the SAME `load_primus_asserted`,
`VIT_TARGET`, `VIT_EXPECTED_TOKENS` and `SEED_CKPTS` that the container will actually use at
inference. A gate that tests a COPY of the loader can pass while the shipped loader is broken;
that is the failure mode this import prevents. The wrapper guards `main()` behind
`if __name__ == "__main__"`, so importing it does not fire argparse.

The ONE place duplication is unavoidable and correct is the negative control (check 5): the
shipped loader refuses `late_fusion=False` by construction, so the control has to build and load
its own early-fusion twin. That is the control, not the thing under test.

THE MODULE BODY IS STDLIB + argparse ONLY -- THIS IS STRUCTURAL, NOT STYLE
-------------------------------------------------------------------------
`import predict` transitively pulls asparagus.modules.networks.primus -> timm, which is absent
from the authoring Mac (that IS blocker B1) and absent from the pinned base image until the
Phase-21 overlay installs it. A module-level heavy import therefore raises ModuleNotFoundError
BEFORE argparse ever runs, and `python3 containers/p21_gate.py --help` would exit non-zero no
matter how argparse is arranged. So: the module body imports only os/sys/json/hashlib/argparse/
time; `build_argparser()` and its `parse_args()` run entirely on that; and EVERY wrapper, torch,
nibabel and asparagus import happens INSIDE main(), after parse_args() returns. The familiar
rule "construct argparse before importing torch" is necessary but NOT sufficient here -- it says
nothing about the `import predict` line, which is the one that actually breaks --help.

EXIT CODES -- one per failure class, so the build log names what broke
---------------------------------------------------------------------
  0   every check passed (and only then is the string PASS printed anywhere)
  2   usage / environment (mode not chosen, --device disagrees with the real path's device)
  71  check 1  predict_base.T3_TRAINED_SPACING is not 1.0 mm isotropic
  72  check 2  the wrapper's VIT_TARGET / token arithmetic is not the trained 160-cube / 8000
  73  check 3  a head did not strictly full-load 376/376, or its net.late_fusion is not True
  74  check 4  POSITIVE CONTROL: the eva forward hook fired < 1 time, or not with 8000 tokens
  75  check 5  NEGATIVE CONTROL: a late_fusion=False twin's eva hook did NOT observe zero calls
               (or the twin could not be established at all) -- if this fires, the hook is not
               measuring what it claims and the WHOLE gate is void, check 4 included
  76  check 6  the three heads are not distinct (digests, or scalars in --t1 mode)
  77  check 7  a baked checkpoint's epoch/global_step or digest does not match the pin record
Check 5 is what makes check 4 a gate rather than a decoration, and `--negative-control-only`
runs it alone so the build job can put a demonstration that this gate CAN fail into its own log.

The per-check entries in the JSON's `checks` object are the lowercase string "ok", NOT "PASS",
on purpose: the ONLY occurrence of "PASS" on any output stream is the terminal `verdict` written
by `finish_pass()`, one line above its `sys.exit(0)`. So even a careless `grep -q PASS` over a
failing run's output cannot match -- which is exactly the class of mistake that already turned a
real failure into a success signal in this repo.

PAPER/KNOWLEDGE TRACK. Nothing this gate guards can ship: both T3 TEST quotas are consumed.
It exists so that two irreplaceable VAL attempts are not spent on a headless model.
"""
import argparse
import hashlib
import json
import os
import sys
import time

# One exit code per failure class (see the docstring). Distinct integers on purpose: a build log
# that says "exit 74" names the eva positive control without anyone having to read the JSON.
EXIT_SPACING = 71
EXIT_TARGET = 72
EXIT_LOAD = 73
EXIT_EVA_POSITIVE = 74
EXIT_NEG_CONTROL = 75
EXIT_DISTINCT = 76
EXIT_PINS = 77
EXIT_USAGE = 2

EXPECTED_SPACING = (1.0, 1.0, 1.0)   # predict_base.T3_TRAINED_SPACING, REGR002 494/494 @ 1.0 mm
EXPECTED_TARGET = (160, 160, 160)    # training.patch_size == training.target_size
EXPECTED_TENSORS = 376               # measured on run_id=575247/checkpoints/best.ckpt
DEFAULT_PINS = "/app/p21_vit_head_pins.json"
PINS_SCHEMA = "p21_vit_head_pins/1"

# best.ckpt vs last.ckpt for run 575247, measured 2026-08-18. The two files are BYTE-SIZE
# IDENTICAL, so size proves nothing and only the digest and the epoch/global_step discriminate
# them. Quoted in check 7's failure message so the operator is told what actually went wrong.
BEST_LAST_HINT = "best.ckpt is epoch 26 / global_step 6750 for run 575247; last.ckpt is epoch 49 / global_step 12500"


def _sha256(path):
    """Streaming sha256 of a file (the checkpoints are ~1.7 GiB each)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pin_field(head, *names):
    """First present, non-null value among `names`, with the field name that supplied it.

    Two spellings are accepted for each pinned value because the record is written by a later
    plan. ABSENCE OF ALL OF THEM IS A HARD FAILURE at the call site -- this helper never lets a
    missing pin turn into a skipped check.
    """
    for name in names:
        if name in head and head[name] is not None:
            return head[name], name
    return None, None


def _stripped_digest_accepted(head, expected_tensors):
    """Whether a baked digest may be the strip-remedy's DERIVED digest rather than best.ckpt's.

    The strip remedy (drop `optimizer_states`, 1.688 GiB -> 0.563 GiB per checkpoint) is
    pre-specified in p21_vit_head_pins.json precisely so it cannot be improvised under deadline
    pressure. It DOES admit a second digest that matches nothing on disk, which is a real
    widening of the provenance chain -- so it is admitted ONLY on evidence, and the evidence
    that counts is the COUNT, never the self-asserted boolean
    `state_dict_equivalence_verified`: a boolean this gate reads and trusts would be an answer
    the artifact gave about itself.
    """
    remedy = head.get("strip_remedy") or {}
    evidence = remedy.get("state_dict_equivalence_evidence")
    if not isinstance(evidence, dict):
        return False, ("strip_remedy.state_dict_equivalence_evidence is null -- the recorded "
                       "deterministic strip command was never actually run and compared")
    if evidence.get("rc") != 0:
        return False, f"strip_remedy evidence rc={evidence.get('rc')!r}, required 0"
    if evidence.get("n_tensors_matched") != expected_tensors:
        return False, (f"strip_remedy evidence n_tensors_matched="
                       f"{evidence.get('n_tensors_matched')!r}, required {expected_tensors}")
    if evidence.get("n_tensors_mismatched") != 0:
        return False, (f"strip_remedy evidence n_tensors_mismatched="
                       f"{evidence.get('n_tensors_mismatched')!r}, required 0")
    return True, "strip_remedy evidence complete (rc 0, all tensors matched)"


def _clean_state_dict(state_dict):
    """predict_base.py:158-164's key-cleaning loop, for the NEGATIVE CONTROL only.

    The shipped `load_primus_asserted` refuses late_fusion=False by construction, so check 5's
    early-fusion twin cannot reuse it and this duplication is unavoidable. It is byte-identical
    logic (strip a leading "model.", then remove any "_orig_mod." substring) so the control's
    notion of a matching key is the same as the wrapper's.
    """
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        if new_key.startswith("model."):
            new_key = new_key[len("model."):]
        new_key = new_key.replace("_orig_mod.", "")
        cleaned[new_key] = value
    return cleaned


def _positive_control_forward(torch, net, mode, t1_path, clsreg_logits, vit_target, spacing,
                              device):
    """CHECK 4 -- THE POSITIVE CONTROL. Does `eva` appear in the forward graph at all?

    Deliberately written out separately from `_negative_control_forward` below rather than
    factored into one shared helper: the two are INDEPENDENT INSTRUMENTS with opposite required
    readings, and keeping them separate means an edit aimed at one can never silently weaken the
    other. Hook shape adapted from cluster/ijepa_ft/preflight_primus_ft.py:199-232.
    """
    calls = {"n": 0}
    tokens = {"n": None}

    def _hook(_module, inputs, _output):
        calls["n"] += 1
        if tokens["n"] is None and inputs and hasattr(inputs[0], "shape"):
            shape = tuple(inputs[0].shape)
            if len(shape) == 3:                      # (B, tokens, embed_dim)
                tokens["n"] = int(shape[1])

    handle = net.eva.register_forward_hook(_hook)
    try:
        if mode == "synthetic":
            net = net.to(device)
            x = torch.zeros(1, 1, *tuple(vit_target), device=device)
            with torch.no_grad():
                out = net(x)
            scalar = float(out.reshape(-1)[0].item())
            del x, out
        else:
            logits = clsreg_logits(net, [t1_path], target_size=tuple(vit_target),
                                   target_spacing=spacing)
            scalar = float(logits[0, 0].item())
    finally:
        handle.remove()
    return scalar, calls["n"], tokens["n"]


def _negative_control_forward(torch, twin, mode, t1_path, clsreg_logits, vit_target, spacing,
                              device):
    """CHECK 5 -- THE NEGATIVE CONTROL. The same hook on a headless twin must read ZERO.

    See `_positive_control_forward`'s docstring for why this is written out rather than shared.
    If this reading is not zero, the hook is not measuring what it claims, and check 4's
    "eva fired" is a decoration rather than evidence -- so the whole gate is void, not just
    this check.
    """
    calls = {"n": 0}

    def _hook(_module, _inputs, _output):
        calls["n"] += 1

    handle = twin.eva.register_forward_hook(_hook)
    try:
        if mode == "synthetic":
            twin = twin.to(device)
            x = torch.zeros(1, 1, *tuple(vit_target), device=device)
            with torch.no_grad():
                out = twin(x)
            scalar = float(out.reshape(-1)[0].item())
            del x, out
        else:
            logits = clsreg_logits(twin, [t1_path], target_size=tuple(vit_target),
                                   target_spacing=spacing)
            scalar = float(logits[0, 0].item())
    finally:
        handle.remove()
    return scalar, calls["n"]


def build_argparser():
    """Constructed and parsed on the stdlib module body alone -- see the docstring."""
    parser = argparse.ArgumentParser(
        prog="p21_gate.py",
        description="Phase-21 in-container primus gate: proves the eva transformer is in the "
                    "forward graph, with a late_fusion=False negative control that proves the "
                    "gate can fail. Exit codes 71-77, one per failure class.",
    )
    parser.add_argument("--t1", default=None,
                        help="REAL path: run the shipped clsreg_logits chain on this T1 NIfTI "
                             "(1.0 mm conform + 160-cube crop). Measures peak GPU memory and "
                             "the three per-seed scalars. Mutually exclusive with --synthetic.")
    parser.add_argument("--synthetic", action="store_true",
                        help="ARCHITECTURAL path: forward torch.zeros(1,1,160,160,160) straight "
                             "through model(x). No nibabel, no GPU needed -- this is how the "
                             "killer late_fusion check runs on a CPU-only build node.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Device for the synthetic forward (default auto). In --t1 mode the "
                             "device is chosen by predict_base, and a disagreeing explicit "
                             "value is a usage error rather than a silent override.")
    parser.add_argument("--negative-control-only", dest="negative_control_only",
                        action="store_true",
                        help="Run check 5 alone, so a build log can demonstrate that this gate "
                             "is capable of failing.")
    parser.add_argument("--pins", default=DEFAULT_PINS,
                        help=f"Head pin record for check 7 (default {DEFAULT_PINS})")
    return parser


def main(argv=None):
    started = time.time()
    parser = build_argparser()
    args = parser.parse_args(argv)

    if bool(args.synthetic) == bool(args.t1):
        parser.error("exactly one of --synthetic and --t1 is required; neither is a default")
    mode = "synthetic" if args.synthetic else "real"

    # --- every heavy import lives here, AFTER parse_args, so --help works without timm --------
    sys.path.insert(0, "/app")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    try:
        import predict as wrapper                       # the SHIPPED /app/predict.py
    except ModuleNotFoundError as exc:
        if exc.name != "predict":
            raise                                       # e.g. a missing timm must NOT be masked
        import task3_vit_predict as wrapper              # repo-checkout fallback

    import torch
    from predict_base import T3_TRAINED_SPACING, clsreg_logits, _device
    from asparagus.modules.networks.primus import primus_m_clsreg

    vit_target = tuple(int(v) for v in wrapper.VIT_TARGET)
    vit_tokens = int(wrapper.VIT_EXPECTED_TOKENS)
    vit_tensors = int(wrapper.VIT_EXPECTED_TENSORS)
    patch_embed = int(wrapper.VIT_PATCH_EMBED_SIZE)
    seed_ckpts = list(wrapper.SEED_CKPTS)

    if mode == "synthetic":
        device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" \
            else args.device
        if device == "cuda" and not torch.cuda.is_available():
            print("FATAL p21_gate exit 2: --device cuda requested but torch.cuda.is_available() "
                  "is False", file=sys.stderr)
            sys.exit(EXIT_USAGE)
    else:
        # clsreg_logits picks its own device via predict_base._device(); report it rather than
        # pretend --device governs it, and refuse a disagreeing explicit request out loud.
        device = _device()
        if args.device != "auto" and args.device != device:
            print(f"FATAL p21_gate exit 2: --device {args.device} requested, but the --t1 path "
                  f"runs through predict_base._device() == {device!r}. This gate will not "
                  f"silently disagree with its own flag.", file=sys.stderr)
            sys.exit(EXIT_USAGE)

    record = {
        "schema": "p21_gate/1",
        "mode": mode,
        "negative_control_only": bool(args.negative_control_only),
        "wrapper_module": wrapper.__name__,
        "wrapper_file": getattr(wrapper, "__file__", None),
        "t1": args.t1,
        "device_requested": args.device,
        "device_effective": device,
        "pins_path": args.pins,
        "vit_target": list(vit_target),
        "vit_expected_tokens": vit_tokens,
        "vit_expected_tensors": vit_tensors,
        "seed_ckpts": seed_ckpts,
        "checks": {},
        "heads": [],
        "digests": [],
        "scalars": [],
        "epoch_global_step": [],
        "eva_hook_calls": 0,
        "token_count": None,
        "negative_control_calls": None,
        "negative_control_matched": None,
        "negative_control_own": None,
        "negative_control_scalar": None,
        "scalars_gated": mode == "real",
        "scalars_distinct": None,
        "digests_distinct": None,
        "peak_gpu_mib": None,
        "arm": None,
        "verdict": None,
        "failure": None,
    }

    def fail(code, message):
        record["failure"] = message
        record["verdict"] = "FAIL"
        record["elapsed_s"] = round(time.time() - started, 3)
        print(f"FATAL p21_gate exit {code}: {message}", file=sys.stderr)
        print(json.dumps(record, indent=2, sort_keys=True))
        sys.stdout.flush()
        sys.exit(code)

    def finish_pass():
        record["failure"] = None
        record["verdict"] = "PASS"
        record["elapsed_s"] = round(time.time() - started, 3)
        print(json.dumps(record, indent=2, sort_keys=True))
        sys.stdout.flush()
        sys.exit(0)

    def run_negative_control():
        """CHECK 5. Build a late_fusion=False twin, load the SAME checkpoint, require 0 calls."""
        ckpt_path = seed_ckpts[0]
        if not os.path.exists(ckpt_path):
            fail(EXIT_NEG_CONTROL,
                 f"negative control cannot be established: {ckpt_path} does not exist")
        twin = primus_m_clsreg(
            input_channels=1, output_channels=1, patch_size=tuple(vit_target),
            patch_embed_size=patch_embed, dropout_rate=0.0,
            late_fusion=False,          # THE POINT: the headless branch of primus.py:154-161
        )
        if twin.late_fusion is not False:
            fail(EXIT_NEG_CONTROL,
                 f"negative control twin reports late_fusion={twin.late_fusion!r}, expected False")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        cleaned = _clean_state_dict(raw)
        own = twin.state_dict()
        matched = [k for k, v in cleaned.items() if k in own and own[k].shape == v.shape]
        shape_bad = [k for k, v in cleaned.items() if k in own and own[k].shape != v.shape]
        record["negative_control_matched"] = len(matched)
        record["negative_control_own"] = len(own)
        # The twin MUST load just as cleanly as the real net -- that is the whole demonstration
        # that strict loading is blind here. If it does not, the documented premise
        # no longer holds and this gate's reasoning needs re-deriving, so
        # fail loudly instead of proceeding on a control nobody has validated.
        if len(shape_bad) != 0 or len(matched) != len(own) or len(own) != vit_tensors:
            fail(EXIT_NEG_CONTROL,
                 f"negative control twin did not load cleanly (matched={len(matched)}/{len(own)}, "
                 f"shape_bad={len(shape_bad)}, required {vit_tensors}/{vit_tensors}). The premise "
                 f"that late_fusion is shape-interchangeable at input_channels=1 no longer holds; "
                 f"re-derive this gate before trusting check 4.")
        twin.load_state_dict(
            {k: v for k, v in cleaned.items() if k in own and own[k].shape == v.shape},
            strict=False,
        )
        twin.eval()
        neg_scalar, neg_calls = _negative_control_forward(
            torch, twin, mode, args.t1, clsreg_logits, vit_target, T3_TRAINED_SPACING, device)
        record["negative_control_calls"] = neg_calls
        record["negative_control_scalar"] = neg_scalar
        if neg_calls != 0:
            fail(EXIT_NEG_CONTROL,
                 f"negative control observed {neg_calls} eva forward-hook calls on a "
                 f"late_fusion=False net, expected exactly 0. The hook is not measuring what it "
                 f"claims, so check 4's positive reading is a decoration and THE WHOLE GATE IS "
                 f"VOID -- do not interpret any other check in this run.")
        del twin, ckpt, raw, cleaned, own
        if device == "cuda":
            torch.cuda.empty_cache()
        record["checks"]["5_eva_negative_control"] = "ok"
        print(f"[p21_gate] check 5 negative control: eva hook fired {neg_calls} times on a "
              f"late_fusion=False twin (required 0) -- the hook CAN read zero, so check 4 is a "
              f"gate and not a decoration", file=sys.stderr)

    # --- --negative-control-only: check 5 alone -------------------------------------------
    if args.negative_control_only:
        for skipped in ("1_conform_spacing", "2_vit_target", "3_strict_load",
                        "4_eva_positive_control", "6_distinctness", "7_checkpoint_identity"):
            record["checks"][skipped] = "SKIPPED"
        run_negative_control()
        finish_pass()

    # --- CHECK 1: the conform is the trained 1.0 mm isotropic ------------------------------
    spacing = tuple(float(s) for s in T3_TRAINED_SPACING)
    record["t3_trained_spacing"] = list(spacing)
    if spacing != EXPECTED_SPACING:
        fail(EXIT_SPACING,
             f"predict_base.T3_TRAINED_SPACING is {spacing}, expected {EXPECTED_SPACING}. "
             f"REGR002 is 494/494 subjects at exactly 1.0 mm and the organizers deliver hidden "
             f"T3 at native spacing with no resample, so a non-1.0 mm conform scans the wrong "
             f"anatomical extent -- the defect that collapsed T3 to MAE 14.48.")
    record["checks"]["1_conform_spacing"] = "ok"

    # --- CHECK 2: the trained 160-cube, and the token arithmetic that follows from it ------
    if vit_target != EXPECTED_TARGET:
        fail(EXIT_TARGET,
             f"wrapper VIT_TARGET is {vit_target}, expected {EXPECTED_TARGET} "
             f"(training.patch_size == training.target_size; eva.pos_embed is built for 20^3 "
             f"tokens and raises at 128^3)")
    if any(axis % patch_embed != 0 for axis in vit_target):
        fail(EXIT_TARGET,
             f"VIT_TARGET {vit_target} is not divisible by patch_embed_size {patch_embed}")
    derived_tokens = 1
    for axis in vit_target:
        derived_tokens *= axis // patch_embed
    if derived_tokens != vit_tokens:
        fail(EXIT_TARGET,
             f"token arithmetic disagrees: (160/{patch_embed})^3 = {derived_tokens} but the "
             f"wrapper's VIT_EXPECTED_TOKENS is {vit_tokens}. The eva hook's assertion would be "
             f"checking the wrong number.")
    if vit_tensors != EXPECTED_TENSORS:
        fail(EXIT_TARGET,
             f"wrapper VIT_EXPECTED_TENSORS is {vit_tensors}, expected {EXPECTED_TENSORS} "
             f"(375 parameters + 1 buffer, measured on run_id=575247/checkpoints/best.ckpt)")
    record["derived_tokens"] = derived_tokens
    record["checks"]["2_vit_target"] = "ok"

    # --- pin record for check 7, loaded before any head is touched ------------------------
    if not os.path.exists(args.pins):
        fail(EXIT_PINS, f"pin record {args.pins} does not exist; check 7 cannot run and a "
                        f"skipped identity check is exactly how best.ckpt and last.ckpt get "
                        f"confused ({BEST_LAST_HINT})")
    try:
        with open(args.pins) as handle:
            pins = json.load(handle)
    except Exception as exc:
        fail(EXIT_PINS, f"pin record {args.pins} is not readable JSON ({type(exc).__name__}: {exc})")
    if pins.get("schema") != PINS_SCHEMA:
        fail(EXIT_PINS, f"pin record schema is {pins.get('schema')!r}, expected {PINS_SCHEMA!r}")
    if not isinstance(pins.get("heads"), list) or not pins["heads"]:
        fail(EXIT_PINS, f"pin record {args.pins} carries no 'heads' list")
    if not all(isinstance(head_entry, dict) for head_entry in pins["heads"]):
        fail(EXIT_PINS, f"pin record {args.pins} has a non-object entry in 'heads'")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # --- CHECKS 3, 4 and 7, per head ------------------------------------------------------
    observed_tokens = set()
    for seed_index, ckpt_path in enumerate(seed_ckpts):
        if not os.path.exists(ckpt_path):
            fail(EXIT_LOAD, f"seed {seed_index}: {ckpt_path} does not exist")
        digest = _sha256(ckpt_path)
        size_bytes = os.path.getsize(ckpt_path)

        try:
            net = wrapper.load_primus_asserted(ckpt_path)
        except SystemExit as exc:
            fail(EXIT_LOAD, f"seed {seed_index}: the shipped load_primus_asserted refused "
                            f"{ckpt_path} -- {exc}")
        except Exception as exc:
            fail(EXIT_LOAD, f"seed {seed_index}: load_primus_asserted raised "
                            f"{type(exc).__name__}: {exc}")

        audit = getattr(wrapper, "LOAD_AUDIT", {}).get(ckpt_path)
        if not isinstance(audit, dict):
            fail(EXIT_LOAD,
                 f"seed {seed_index}: the wrapper recorded no LOAD_AUDIT entry for {ckpt_path}. "
                 f"This gate reports the SHIPPED loader's own tensor counts rather than a "
                 f"re-implemented copy; without the entry it would have to guess.")
        if (audit.get("shape_bad") != 0 or audit.get("matched") != audit.get("own")
                or audit.get("own") != vit_tensors):
            fail(EXIT_LOAD,
                 f"seed {seed_index}: strict load not clean -- matched={audit.get('matched')}/"
                 f"{audit.get('own')}, shape_bad={audit.get('shape_bad')}, required "
                 f"{vit_tensors}/{vit_tensors}")
        if net.late_fusion is not True:
            fail(EXIT_LOAD,
                 f"seed {seed_index}: net.late_fusion is {net.late_fusion!r}, expected True. "
                 f"primus.py:154-161's False branch returns self.encoder(x) and never calls "
                 f"self.eva -- a headless mean-pool(Conv3d)->Linear model.")

        scalar, calls, tokens = _positive_control_forward(
            torch, net, mode, args.t1, clsreg_logits, vit_target, T3_TRAINED_SPACING, device)
        if calls < 1:
            fail(EXIT_EVA_POSITIVE,
                 f"seed {seed_index}: the eva forward hook fired {calls} times, expected >= 1. "
                 f"THE TRANSFORMER IS NOT IN THE FORWARD GRAPH -- this is the Phase-6 MAE 15.573 "
                 f"defect, and it is invisible to strict loading, to g4_silent_load_audit.py and "
                 f"to the official validator.")
        if tokens != vit_tokens:
            fail(EXIT_EVA_POSITIVE,
                 f"seed {seed_index}: the eva hook saw token_count={tokens!r}, expected "
                 f"{vit_tokens} (= (160/{patch_embed})^3). The transformer ran, but on the wrong "
                 f"geometry.")
        observed_tokens.add(tokens)

        # --- CHECK 7 for this head: identity by digest, then epoch/global_step -------------
        head = matched_field = None
        for candidate in pins["heads"]:
            if candidate.get("best_sha256") == digest:
                head, matched_field = candidate, "best_sha256"
                break
        if head is None:
            for candidate in pins["heads"]:
                if candidate.get("last_sha256") == digest:
                    fail(EXIT_PINS,
                         f"seed {seed_index}: {ckpt_path} is the LAST checkpoint of run "
                         f"{candidate.get('run_id')}, not best.ckpt. Both arms' published MAEs "
                         f"are best.json numbers and an unmatched selector has already produced "
                         f"a +0.0553 confound in this project. {BEST_LAST_HINT}.")
        if head is None:
            for candidate in pins["heads"]:
                remedy = candidate.get("strip_remedy") or {}
                if remedy.get("stripped_sha256") and remedy["stripped_sha256"] == digest:
                    ok, why = _stripped_digest_accepted(candidate, vit_tensors)
                    if not ok:
                        fail(EXIT_PINS,
                             f"seed {seed_index}: {ckpt_path} matches the strip-remedy digest of "
                             f"run {candidate.get('run_id')}, but that derived digest is not "
                             f"admissible -- {why}")
                    head, matched_field = candidate, "strip_remedy.stripped_sha256"
                    break
        if head is None:
            fail(EXIT_PINS,
                 f"seed {seed_index}: sha256 {digest} of {ckpt_path} matches NO pinned head in "
                 f"{args.pins}. The baked checkpoint is not one of the six recorded Phase-20 "
                 f"heads.")

        pinned_epoch, epoch_field = _pin_field(head, "best_epoch", "epoch")
        pinned_step, step_field = _pin_field(head, "best_global_step", "global_step")
        if pinned_epoch is None or pinned_step is None:
            fail(EXIT_PINS,
                 f"seed {seed_index}: pin record for run {head.get('run_id')} carries no "
                 f"epoch/global_step (looked for best_epoch|epoch and "
                 f"best_global_step|global_step). Check 7 refuses to pass on a missing pin -- "
                 f"epoch and global_step are the ONLY discriminators between best.ckpt and "
                 f"last.ckpt, whose file sizes are identical.")
        actual_epoch = audit.get("epoch")
        actual_step = audit.get("global_step")
        if actual_epoch is None or actual_step is None:
            fail(EXIT_PINS,
                 f"seed {seed_index}: {ckpt_path} carries no epoch/global_step of its own "
                 f"(read {actual_epoch!r}/{actual_step!r}). Those two fields are the ONLY "
                 f"discriminators between best.ckpt and last.ckpt, so check 7 cannot pass "
                 f"without them. If this is a stripped checkpoint, the strip command dropped "
                 f"fields it must preserve.")
        if int(actual_epoch) != int(pinned_epoch) or int(actual_step) != int(pinned_step):
            fail(EXIT_PINS,
                 f"seed {seed_index}: {ckpt_path} reports epoch={actual_epoch} "
                 f"global_step={actual_step}, but the pin record (run {head.get('run_id')}, "
                 f"{epoch_field}/{step_field}) says epoch={pinned_epoch} "
                 f"global_step={pinned_step}. {BEST_LAST_HINT}.")

        record["heads"].append({
            "seed": seed_index,
            "path": ckpt_path,
            "sha256": digest,
            "digest_matched_field": matched_field,
            "size_bytes": size_bytes,
            "run_id": head.get("run_id"),
            "arm": head.get("arm"),
            "matched": audit.get("matched"),
            "own": audit.get("own"),
            "shape_bad": audit.get("shape_bad"),
            "n_state_dict": audit.get("n_ckpt_tensors"),
            "epoch": actual_epoch,
            "global_step": actual_step,
            "late_fusion": bool(net.late_fusion),
            "eva_hook_calls": calls,
            "token_count": tokens,
            "scalar": scalar,
        })
        record["digests"].append(digest)
        record["scalars"].append(scalar)
        record["epoch_global_step"].append([actual_epoch, actual_step])
        record["eva_hook_calls"] += calls

        del net
        if device == "cuda":
            torch.cuda.empty_cache()

    if len(observed_tokens) != 1:
        fail(EXIT_EVA_POSITIVE,
             f"the three heads disagree on token_count: {sorted(observed_tokens)}")
    record["token_count"] = observed_tokens.pop()
    record["checks"]["3_strict_load"] = "ok"
    record["checks"]["4_eva_positive_control"] = "ok"
    print(f"[p21_gate] check 4 positive control: eva fired {record['eva_hook_calls']} times "
          f"across {len(seed_ckpts)} heads with token_count={record['token_count']}",
          file=sys.stderr)

    # --- CHECK 6: three distinct heads, not one checkpoint baked three times ---------------
    record["digests_distinct"] = len(set(record["digests"])) == len(record["digests"])
    if not record["digests_distinct"]:
        fail(EXIT_DISTINCT,
             f"the three baked /app/model_seed*.ckpt digests are not pairwise distinct: "
             f"{record['digests']}. The same checkpoint was baked more than once, so the "
             f"'3-seed ensemble' is a single head averaged with itself.")
    record["scalars_distinct"] = len(set(record["scalars"])) == len(record["scalars"])
    if record["scalars_gated"] and not record["scalars_distinct"]:
        fail(EXIT_DISTINCT,
             f"the three heads produced non-distinct scalars on one input: {record['scalars']}. "
             f"READ THE DIGESTS FIRST: they are pairwise distinct in this run, so this is NOT "
             f"three copies of one checkpoint. Two genuinely different heads CAN collide on the "
             f"bf16 lattice that torch.autocast puts predictions on (spacing 0.25-0.5 yr in "
             f"[64,128)); re-run this gate on a different --t1 case before concluding anything, "
             f"and never 'fix' the bf16 path, which is what produced the internal numbers.")
    arms = {h.get("arm") for h in record["heads"]}
    if len(arms) != 1:
        fail(EXIT_PINS,
             f"the three baked heads span more than one SSL arm: {sorted(str(a) for a in arms)}. "
             f"One container must carry one arm's three seeds; mixing them makes the read "
             f"uninterpretable.")
    record["arm"] = record["heads"][0].get("arm")
    run_ids = [h.get("run_id") for h in record["heads"]]
    if len(set(run_ids)) != len(run_ids):
        fail(EXIT_PINS, f"the three baked heads do not come from three distinct runs: {run_ids}")
    record["checks"]["6_distinctness"] = "ok"
    record["checks"]["7_checkpoint_identity"] = "ok"

    # --- CHECK 5: the negative control that makes check 4 a gate ---------------------------
    run_negative_control()

    if device == "cuda":
        record["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 2)

    finish_pass()


if __name__ == "__main__":
    main()
