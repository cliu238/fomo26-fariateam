#!/usr/bin/env python3
"""
p21_stem_gate.py -- the IN-CONTAINER positive control for the two STEM-ONLY primus images.

an earlier plan (EXTRA-PLAN, owner-directed). Staged into both images as /app/p21_stem_gate.py
and invoked by the build job with `$?` captured DIRECTLY on the next line -- never through a pipe,
never through `tee` or `grep`, whose exit status is the LAST command's and which has already
turned a real failure into "ALL GATES PASSED" once in this repo
Redirecting stdout to a file is the intended usage:
every human-readable line goes to STDERR, so STDOUT is one well-formed JSON object and nothing
else.

WHY A SIBLING OF containers/p21_gate.py RATHER THAN A REUSE OF IT
----------------------------------------------------------------
p21_gate.py is bound to the T3 image's shape in ways that are not parameters: it reads
`wrapper.SEED_CKPTS` and requires exactly THREE pairwise-distinct FINETUNED heads, it asserts a
strict 376/376 full load, it asserts `predict_base.T3_TRAINED_SPACING` is 1 mm isotropic, and its
check 6 requires three DISTINCT per-seed scalars. A stem-only image has ONE pretrained checkpoint,
loads 374 of 376 tensors by design, and (for T5) must have NO spacing conform at all. Pointing
p21_gate.py at these images would refuse a correct build on four separate counts.

What is NOT duplicated is the thing under test. This gate `import predict`s the SHIPPED
/app/predict.py and calls the SHIPPED `p21_primus_stem.load_primus_stem_asserted`, so it can never
pass while the shipped loader is broken. The ONE place duplication is unavoidable and correct is
the negative control: the shipped loader refuses late_fusion=False by construction, so the control
has to build and load its own early-fusion twin. That is the control, not the thing under test.

THE KILLER CHECK, and why shape cannot substitute for it
--------------------------------------------------------
`PrimusCLSREG._encode` (asparagus primus.py:154-161) returns `self.encoder(x)` and NEVER calls
`self.eva` when late_fusion is False. At input_channels=1 the two modes have identical weight
shapes AND identical state-dict key sets, so strict loading is blind. Worse here than for T3: on
a stem-only net the early-fusion `_encode` output is (1, 864, 20, 20, 20) -- THE SAME SHAPE as
the late-fusion output -- so `assert_head_never_used`'s shape check is blind too, and this gate's
own check 5 measures exactly that and records it. An eva forward hook is the only instrument that
can see it, and its NEGATIVE control is what makes the positive reading evidence.

FORWARDS GO THROUGH `_encode`, NEVER `forward()`
-----------------------------------------------
A stem-only net's `decoder.fc` is at its InitWeights_He values because a pretrain checkpoint has
no clsreg head. Both readouts under test read `_encode` and never the head, so this gate does the
same: calling `net(x)` would put random weights in the measured path and would measure something
no container ever computes.

THE MODULE BODY IS STDLIB + argparse ONLY -- STRUCTURAL, NOT STYLE. `import predict` transitively
pulls asparagus -> timm, absent from the authoring Mac and from the pinned base until the
Phase-21 overlay installs it, so a module-level heavy import would break `--help` no matter how
argparse is arranged.

EXIT CODES -- one per failure class, so the build log names what broke
---------------------------------------------------------------------
  0   every check passed (and only then is the string PASS printed anywhere)
  2   usage / environment
  61  check 1  geometry: target, patch size or token arithmetic is not the trained 160-cube/8000
               (for t67, also predict_base.EMB_TARGET; for t5, also the feed's iso/box/anchor)
  62  check 2  the stem did not load per contract (374/374, only the 2 head tensors unfilled,
               no finetune marker keys), or net parity against task3_vit_predict failed
  63  check 3  POSITIVE CONTROL: the eva forward hook fired < 1 time, or not with 8000 tokens
  64  check 4  NEGATIVE CONTROL: a late_fusion=False twin's eva hook did NOT observe zero calls
               -- if this fires, the hook is not measuring what it claims and the WHOLE gate is
               void, check 3 included
  65  check 5  the baked head / centring constant does not belong to this container
  66  check 6  T5 ONLY: the no-conform assertion failed
  67  check 7  a baked digest could not be read
Check 4 is what makes check 3 a gate rather than a decoration, and `--negative-control-only` runs
it alone so the build job can put a demonstration that this gate CAN fail into its own log.

The per-check entries in the JSON's `checks` object are the lowercase string "ok", NOT "PASS", on
purpose: the ONLY occurrence of "PASS" on any output stream is the terminal `verdict`.

PAPER/KNOWLEDGE TRACK. Nothing this gate guards can ship: all twelve TEST quotas are consumed.
"""
import argparse
import hashlib
import json
import os
import sys
import time

EXIT_USAGE = 2
EXIT_GEOMETRY = 61
EXIT_STEM_LOAD = 62
EXIT_EVA_POSITIVE = 63
EXIT_NEG_CONTROL = 64
EXIT_ARTIFACT = 65
EXIT_T5_CONFORM = 66
EXIT_DIGEST = 67

EXPECTED_TARGET = (160, 160, 160)
EXPECTED_TOKENS = 8000
EXPECTED_PATCH = 8
EXPECTED_FEATURE_DIM = 864
EXPECTED_STEM_TENSORS = 374
EXPECTED_NET_TENSORS = 376
# The two tensors a pretrain stem legitimately leaves unfilled. Anything else unfilled means part
# of the transformer is still random.
EXPECTED_UNFILLED = ("decoder.fc.bias", "decoder.fc.weight")
# The 1.0 mm conform constant's IDENTIFIER, assembled from fragments at run time so that this
# file does not itself contain the literal it asserts is absent from the T5 wrapper. Without the
# fragments the check would match this gate's own source if it were ever pointed at it, and -- the
# defect actually seen in this phase -- an audit note that reproduces the forbidden identifier
# makes its own assertion unsatisfiable.
T5_FORBIDDEN_IDENTIFIERS = ("T3_TRAINED" + "_SPACING", "clsreg" + "_logits")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hook_encode(torch, net, target):
    """Run `_encode` with a forward hook on `net.eva`. Returns (calls, token_count, out_shape).

    Written out separately from `_negative_hook_encode` below on purpose: the two are INDEPENDENT
    INSTRUMENTS with opposite required readings, and keeping them separate means an edit aimed at
    one can never silently weaken the other.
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
        with torch.no_grad():
            out = net._encode(torch.zeros(1, 1, *tuple(target)))
    finally:
        handle.remove()
    return calls["n"], tokens["n"], tuple(int(s) for s in out.shape)


def _negative_hook_encode(torch, twin, target):
    """The same hook on a headless twin must read ZERO. See `_hook_encode`'s docstring for why
    this is written out rather than shared. If this reading is not zero, check 3's "eva fired" is
    a decoration rather than evidence, so the whole gate is void."""
    calls = {"n": 0}

    def _hook(_module, _inputs, _output):
        calls["n"] += 1

    handle = twin.eva.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            out = twin._encode(torch.zeros(1, 1, *tuple(target)))
    finally:
        handle.remove()
    return calls["n"], tuple(int(s) for s in out.shape)


def build_argparser():
    parser = argparse.ArgumentParser(
        prog="p21_stem_gate.py",
        description="Phase-21 in-container gate for the stem-only primus images: proves the eva "
                    "transformer is in the forward graph, with a late_fusion=False negative "
                    "control that proves the gate can fail. Exit codes 61-67.")
    parser.add_argument("--task", choices=("t5", "t67"), required=True,
                        help="which stem-only container this image is")
    parser.add_argument("--negative-control-only", dest="negative_control_only",
                        action="store_true",
                        help="run check 4 alone, so a build log can demonstrate that this gate "
                             "is capable of failing")
    parser.add_argument("--ckpt", default="/app/model.ckpt")
    parser.add_argument("--head", default="/app/t5_probe_head.json",
                        help="T5 only: the baked probe head")
    parser.add_argument("--mean", default="/app/t67_centring_mean.json",
                        help="T6+T7 only: the baked centring constant")
    return parser


def main(argv=None):
    started = time.time()
    parser = build_argparser()
    args = parser.parse_args(argv)

    sys.path.insert(0, "/app")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    try:
        import predict as wrapper                       # the SHIPPED /app/predict.py
    except ModuleNotFoundError as exc:
        if exc.name != "predict":
            raise                                       # e.g. a missing timm must NOT be masked
        wrapper = None                                  # repo-checkout fallback, resolved below
    if wrapper is None:
        modname = "task5_vit_probe_predict" if args.task == "t5" else "task67_vit_predict"
        wrapper = __import__(modname)

    import torch
    import predict_base as PB
    import p21_primus_stem as PS
    from asparagus.modules.networks.primus import primus_m_clsreg

    record = {
        "schema": "p21_stem_gate/1",
        "task": args.task,
        "negative_control_only": bool(args.negative_control_only),
        "wrapper_module": wrapper.__name__,
        "wrapper_file": getattr(wrapper, "__file__", None),
        "ckpt": args.ckpt,
        "device_effective": "cpu",
        "torch": torch.__version__,
        "checks": {},
        "eva_hook_calls": 0,
        "token_count": None,
        "negative_control_calls": None,
        "negative_control_matched": None,
        "negative_control_own": None,
        "negative_control_encode_shape": None,
        "negative_control_shape_equals_positive": None,
        "stem_load_audit": None,
        "encode_out_shape": None,
        "feature_dim": None,
        "baked_digests": {},
        "artifact": {},
        "verdict": None,
        "failure": None,
    }

    def fail(code, message):
        record["failure"] = message
        record["verdict"] = "FAIL"
        record["elapsed_s"] = round(time.time() - started, 3)
        print("FATAL p21_stem_gate exit %d: %s" % (code, message), file=sys.stderr)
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

    # ---- digests of everything baked that this gate reads ---------------------------------
    for path in (args.ckpt, getattr(wrapper, "__file__", None),
                 args.head if args.task == "t5" else args.mean):
        if path and os.path.isfile(path):
            try:
                record["baked_digests"][path] = _sha256(path)
            except OSError as exc:
                fail(EXIT_DIGEST, "cannot hash %s: %s" % (path, exc))
        elif path:
            fail(EXIT_DIGEST, "expected baked file is absent: %s" % path)

    # ---- CHECK 4 (the negative control) is defined first so --negative-control-only can run it
    def run_negative_control():
        if not os.path.exists(args.ckpt):
            fail(EXIT_NEG_CONTROL,
                 "negative control cannot be established: %s does not exist" % args.ckpt)
        twin = primus_m_clsreg(input_channels=1, output_channels=1,
                              patch_size=EXPECTED_TARGET, patch_embed_size=EXPECTED_PATCH,
                              dropout_rate=0.0, late_fusion=False)
        if twin.late_fusion is not False:
            fail(EXIT_NEG_CONTROL, "the twin reports late_fusion=%r, expected False"
                 % (twin.late_fusion,))
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        cleaned = {}
        for k, v in state.items():
            nk = k[len("model."):] if k.startswith("model.") else k
            cleaned[nk.replace("_orig_mod.", "")] = v
        own = twin.state_dict()
        matched = {k: v for k, v in cleaned.items()
                   if k in own and own[k].shape == v.shape and PS._is_stem_key(k)}
        twin.load_state_dict(matched, strict=False)
        twin.eval()
        record["negative_control_matched"] = len(matched)
        record["negative_control_own"] = len([k for k in own if PS._is_stem_key(k)])
        if record["negative_control_matched"] != EXPECTED_STEM_TENSORS:
            fail(EXIT_NEG_CONTROL,
                 "the headless twin loaded %d of the %d stem tensors. If it cannot load the SAME "
                 "stem cleanly then late_fusion is NOT shape-interchangeable at "
                 "input_channels=1 and this whole gate needs re-deriving."
                 % (record["negative_control_matched"], EXPECTED_STEM_TENSORS))
        calls, shape = _negative_hook_encode(torch, twin, EXPECTED_TARGET)
        record["negative_control_calls"] = calls
        record["negative_control_encode_shape"] = list(shape)
        if calls != 0:
            fail(EXIT_NEG_CONTROL,
                 "the late_fusion=False twin's eva hook observed %d calls, required exactly 0. "
                 "Without a zero reading the positive control is a decoration, not a gate."
                 % calls)
        record["checks"]["4_eva_negative_control"] = "ok"
        print("  negative control: twin loaded %d/%d stem tensors, eva hook fired %d times, "
              "_encode -> %s" % (record["negative_control_matched"],
                                 record["negative_control_own"], calls, shape), file=sys.stderr)

    if args.negative_control_only:
        run_negative_control()
        finish_pass()

    # ---- CHECK 1: geometry ---------------------------------------------------------------
    geom = {"vit_target": [int(v) for v in PS.VIT_TARGET],
            "patch_embed_size": int(PS.VIT_PATCH_EMBED_SIZE),
            "expected_tokens": int(PS.VIT_EXPECTED_TOKENS),
            "feature_dim": int(PS.FEATURE_DIM),
            "emb_target": [int(v) for v in PB.EMB_TARGET]}
    record["artifact"]["geometry"] = geom
    if tuple(geom["vit_target"]) != EXPECTED_TARGET:
        fail(EXIT_GEOMETRY, "VIT_TARGET is %s, expected %s" % (geom["vit_target"], list(EXPECTED_TARGET)))
    if geom["patch_embed_size"] != EXPECTED_PATCH:
        fail(EXIT_GEOMETRY, "patch_embed_size is %d, expected %d" % (geom["patch_embed_size"], EXPECTED_PATCH))
    tok = (EXPECTED_TARGET[0] // EXPECTED_PATCH) ** 3
    if geom["expected_tokens"] != EXPECTED_TOKENS or tok != EXPECTED_TOKENS:
        fail(EXIT_GEOMETRY, "token arithmetic gives %d / pinned %d, expected %d"
             % (tok, geom["expected_tokens"], EXPECTED_TOKENS))
    if geom["feature_dim"] != EXPECTED_FEATURE_DIM:
        fail(EXIT_GEOMETRY, "FEATURE_DIM is %d, expected %d" % (geom["feature_dim"], EXPECTED_FEATURE_DIM))
    if args.task == "t67":
        if tuple(geom["emb_target"]) != EXPECTED_TARGET:
            fail(EXIT_GEOMETRY, "predict_base.EMB_TARGET is %s; primus's abs pos-embed is built "
                 "for 160^3 and RAISES elsewhere" % (geom["emb_target"],))
    else:
        import t5_probe_feed as PF
        feed = {"iso": float(PF.ISO), "box_vox": int(PF.BOX),
                "box_mm": round(float(PF.BOX) * float(PF.ISO), 4),
                "centring": PF.ANCHOR_DEFAULT, "mask_rel_thr": float(PF.MASK_REL_THR)}
        record["artifact"]["t5_feed"] = feed
        if (feed["iso"], feed["box_vox"], feed["centring"]) != (0.65, 160, "A_centroid"):
            fail(EXIT_GEOMETRY, "the T5 feed is %r, expected iso 0.65 / box 160 / A_centroid -- "
                 "the baked coefficients are only valid for the feed they were fitted on" % (feed,))
        if feed["box_vox"] != EXPECTED_TARGET[0]:
            fail(EXIT_GEOMETRY, "the T5 box is %d voxels but primus's pos-embed is built for %d"
                 % (feed["box_vox"], EXPECTED_TARGET[0]))
    record["checks"]["1_geometry"] = "ok"

    # ---- CHECK 2: the stem load contract, through the SHIPPED loader ----------------------
    try:
        PS.assert_net_parity()
    except SystemExit as exc:
        fail(EXIT_STEM_LOAD, "net parity against task3_vit_predict failed: %s" % exc)
    try:
        net = PS.load_primus_stem_asserted(args.ckpt)
    except SystemExit as exc:
        fail(EXIT_STEM_LOAD, "the shipped stem loader REFUSED %s: %s" % (args.ckpt, exc))
    audit = dict(PS.STEM_LOAD_AUDIT[args.ckpt])
    record["stem_load_audit"] = audit
    record["feature_dim"] = audit["feature_dim"]
    if audit["stem_matched"] != EXPECTED_STEM_TENSORS:
        fail(EXIT_STEM_LOAD, "stem_matched %r, expected %d" % (audit["stem_matched"], EXPECTED_STEM_TENSORS))
    if audit["net_n_tensors"] != EXPECTED_NET_TENSORS:
        fail(EXIT_STEM_LOAD, "net_n_tensors %r, expected %d" % (audit["net_n_tensors"], EXPECTED_NET_TENSORS))
    if tuple(sorted(audit["unfilled_net_keys"])) != EXPECTED_UNFILLED:
        fail(EXIT_STEM_LOAD, "unfilled net keys %r, expected exactly %s -- anything else means "
             "part of the transformer is still random"
             % (audit["unfilled_net_keys"], list(EXPECTED_UNFILLED)))
    if audit["finetune_marker_keys_present"]:
        fail(EXIT_STEM_LOAD, "the checkpoint carries %r -- that is a FINETUNED head, not a "
             "pretrain stem" % (audit["finetune_marker_keys_present"],))
    if audit["late_fusion"] is not True:
        fail(EXIT_STEM_LOAD, "late_fusion is %r, expected True" % (audit["late_fusion"],))
    record["checks"]["2_stem_load"] = "ok"

    # ---- CHECK 3: THE POSITIVE CONTROL ----------------------------------------------------
    calls, tokens, out_shape = _hook_encode(torch, net, EXPECTED_TARGET)
    record["eva_hook_calls"] = calls
    record["token_count"] = tokens
    record["encode_out_shape"] = list(out_shape)
    if not isinstance(calls, int) or calls < 1:
        fail(EXIT_EVA_POSITIVE,
             "eva_hook_calls is %r, required >= 1. A headless late_fusion=False container is "
             "SHAPE-INVISIBLE on a stem-only net -- its _encode output is the SAME "
             "(1, 864, 20, 20, 20) -- and this hook is the only instrument that can see it."
             % (calls,))
    if tokens != EXPECTED_TOKENS:
        fail(EXIT_EVA_POSITIVE, "token_count is %r, required exactly %d = (160/8)^3"
             % (tokens, EXPECTED_TOKENS))
    if tuple(out_shape) != (1, EXPECTED_FEATURE_DIM, 20, 20, 20):
        fail(EXIT_EVA_POSITIVE, "_encode produced %s, expected (1, %d, 20, 20, 20)"
             % (list(out_shape), EXPECTED_FEATURE_DIM))
    record["checks"]["3_eva_positive_control"] = "ok"

    # ---- CHECK 4: the negative control ---------------------------------------------------
    run_negative_control()
    record["negative_control_shape_equals_positive"] = (
        list(out_shape) == record["negative_control_encode_shape"])
    if not record["negative_control_shape_equals_positive"]:
        print("  NOTE: the twin's _encode shape differs from the real net's; on this "
              "architecture they are expected to be equal, which is exactly why shape cannot "
              "substitute for the hook.", file=sys.stderr)

    # ---- CHECK 5: the baked artifact belongs to THIS container ----------------------------
    if args.task == "t5":
        with open(args.head) as fh:
            head = json.load(fh)
        art = {"arm": head.get("arm"), "C": head.get("C"),
               "C_selection": head.get("C_selection"), "C_pinned": head.get("C_pinned"),
               "n_coef": len(head.get("coef") or []),
               "iso_mm": head.get("iso_mm"), "box_vox": head.get("box_vox"),
               "centring": head.get("centring"),
               "pre_registered_verdict": head.get("pre_registered_verdict"),
               "in_sample_auroc": head.get("in_sample_auroc")}
        record["artifact"]["head"] = art
        try:
            wrapper._assert_head_is_for_this_container(head)
        except SystemExit as exc:
            fail(EXIT_ARTIFACT, "the SHIPPED wrapper refused its own baked head: %s" % exc)
        if art["n_coef"] != EXPECTED_FEATURE_DIM:
            fail(EXIT_ARTIFACT, "the baked head has %d coefficients, expected %d"
                 % (art["n_coef"], EXPECTED_FEATURE_DIM))
        if art["C_pinned"] is not True:
            fail(EXIT_ARTIFACT,
                 "the baked head reports C_pinned=%r. For a NEW encoder arm the regularisation "
                 "strength must be PINNED by inheritance, never selected on T5's 48 released "
                 "subjects -- that is the operation behind internal 1.0000 against a hidden "
                 "0.4796." % (art["C_pinned"],))
    else:
        with open(args.mean) as fh:
            mean = json.load(fh)
        art = {"dim": mean.get("dim"), "n": mean.get("n"), "arm": mean.get("arm"),
               "dtype_source": mean.get("dtype_source"),
               "stem_run_id": mean.get("stem_run_id"),
               "stability_worst_cosine": mean.get("stability_worst_cosine"),
               "n_mean_values": len(mean.get("mean_vector") or [])}
        record["artifact"]["centring_mean"] = art
        if art["dim"] != EXPECTED_FEATURE_DIM or art["n_mean_values"] != EXPECTED_FEATURE_DIM:
            fail(EXIT_ARTIFACT,
                 "the baked centring constant is dim=%r with %d values, expected %d. A 320-wide "
                 "constant here is the resenc container's and would corrupt every embedding."
                 % (art["dim"], art["n_mean_values"], EXPECTED_FEATURE_DIM))
        if art["n"] != 494:
            fail(EXIT_ARTIFACT, "the constant reports n=%r, expected the 494-subject Task_3 "
                 "cohort" % (art["n"],))
        # The wrapper's own module-level asserts already ran at import; state that as measured.
        if getattr(wrapper, "MEAN", None) is None or len(wrapper.MEAN) != EXPECTED_FEATURE_DIM:
            fail(EXIT_ARTIFACT, "the SHIPPED wrapper's MEAN is %r wide, expected %d"
                 % (None if getattr(wrapper, "MEAN", None) is None else len(wrapper.MEAN),
                    EXPECTED_FEATURE_DIM))
    record["checks"]["5_baked_artifact"] = "ok"

    # ---- CHECK 6: T5 ONLY -- the no-conform assertion -------------------------------------
    if args.task == "t5":
        src_path = getattr(wrapper, "__file__", None)
        if not src_path or not os.path.isfile(src_path):
            fail(EXIT_T5_CONFORM, "cannot read the wrapper source to assert the conform's "
                 "absence (path %r)" % (src_path,))
        with open(src_path) as fh:
            src = fh.read()
        hits = [ident for ident in T5_FORBIDDEN_IDENTIFIERS if ident in src]
        record["artifact"]["t5_forbidden_identifier_hits"] = hits
        record["artifact"]["t5_target_spacing"] = None
        if hits:
            fail(EXIT_T5_CONFORM,
                 "the T5 wrapper source names %r. T5's finetune set spans six native spacings, "
                 "so there is no single trained spacing to conform to, and the fitted probe's "
                 "coefficients are only valid for the feed's own 0.65 mm resample. The conform "
                 "must be absent by construction, not merely passed as None." % (hits,))
        # POSITIVE CONTROL for this absence check: it must find the identifiers when they ARE
        # present, or "no hits" would be vacuous. WHAT VALUE FAILS: a source that contains them.
        probe = "x = " + T5_FORBIDDEN_IDENTIFIERS[0] + "\ny = " + T5_FORBIDDEN_IDENTIFIERS[1]
        control_hits = [i for i in T5_FORBIDDEN_IDENTIFIERS if i in probe]
        record["artifact"]["t5_absence_check_positive_control_hits"] = len(control_hits)
        if len(control_hits) != len(T5_FORBIDDEN_IDENTIFIERS):
            fail(EXIT_T5_CONFORM,
                 "the absence check found %d of %d identifiers in a string that contains BOTH, "
                 "so its zero reading on the wrapper proves nothing"
                 % (len(control_hits), len(T5_FORBIDDEN_IDENTIFIERS)))
        record["checks"]["6_t5_no_conform"] = "ok"

    # ---- CHECK 7: the head-never-used parity, via the SHIPPED helper ----------------------
    try:
        hgeom = PS.assert_head_never_used(net)
    except SystemExit as exc:
        fail(EXIT_ARTIFACT, "assert_head_never_used refused: %s" % exc)
    record["artifact"]["head_never_used"] = hgeom
    record["checks"]["7_head_never_used"] = "ok"

    finish_pass()


if __name__ == "__main__":
    main()
