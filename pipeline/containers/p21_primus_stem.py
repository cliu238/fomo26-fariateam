#!/usr/bin/env python3
"""
p21_primus_stem.py -- load the primus (ViT) PRETRAINED STEM as a frozen feature extractor.

an earlier plan (EXTRA-PLAN, owner-directed). Shared by BOTH stem-only primus containers:
    containers/task5_vit_probe_predict.py    (T5, frozen stem + refit L2-logistic probe)
    containers/task67_vit_predict.py         (T6+T7, frozen stem -> 1D embedding .npy)

WHY THIS IS NOT containers/task3_vit_predict.py's load_primus_asserted
----------------------------------------------------------------------
That loader asserts a STRICT 376/376 FULL load, because a T3 head is a FINETUNED
`primus_m_clsreg` and every tensor in the net must come from the checkpoint. A PRETRAIN stem
cannot satisfy that assert and must not be made to: `primus_m_clsreg` carries two tensors the
pretrain net does not have at all. Measured on the real artifact (job 2069062, cpu079,
2026-08-19T11:33Z, stem 733044 last.ckpt):

    net (primus_m_clsreg, 160^3, patch 8, late_fusion=True) : 376 tensors
    pretrain checkpoint after key cleaning                  : 384 tensors
    matched exactly (0 shape mismatches)                    : 374
    checkpoint keys the net does not have                    : 10, ALL under `decoder.`
                                                              (the pretrain PatchDecode head)
    net keys the checkpoint does not have                    : 2, exactly
                                                              decoder.fc.weight and decoder.fc.bias

So the stem contract is `374 = 376 - 2`, and the two unfilled tensors are EXACTLY the clsreg
head. NEITHER readout in this phase touches that head: T5 reads `_encode` and applies its own
baked linear probe; T6/T7 reads `_encode` and global-average-pools. `forward()` is therefore
NEVER called on a net built by this module, and `assert_head_never_used()` exists so a caller
can state that as a checked fact rather than a hope.

WHAT IS REUSED RATHER THAN RE-DERIVED
-------------------------------------
The four geometry constants come from `containers/task3_vit_predict.py` BY IMPORT, never by
re-typing: VIT_TARGET, VIT_PATCH_EMBED_SIZE, VIT_EXPECTED_TENSORS, VIT_EXPECTED_TOKENS. That
file is the one already gated at 8000 tokens on a real GPU (an earlier plan: eva_hook_calls 3,
token_count 8000, negative_control_calls 0) and it is staged into both new images unmodified, so
G-prov shows the same digest in all three Phase-21 containers. `_build_net()` then constructs the
net with EXACTLY the arguments that file's loader uses, and `assert_net_parity()` MEASURES that
the constructed net has VIT_EXPECTED_TENSORS tensors -- the count that file itself pins -- so a
silent divergence in the constructor is caught rather than assumed away.

⚠️ containers/task3_vit_predict.py IS NOT EDITED BY THIS PLAN. Its bytes are baked into two
already-built 8.6 GB images and hashed into cluster/open_track/p21_build_result_{recon,pred}.json
and both t3_vit_*_gates_result.json evidence records, one of which backs an in-flight Open-T3 VAL
submission. Extracting a shared helper out of it would change its digest and break that chain.
This module therefore imports from it and duplicates NOTHING except the one thing that must be
different: the load contract.

late_fusion IS LOAD-BEARING AND THIS CHECK IS NOT SUFFICIENT
------------------------------------------------------------
`PrimusCLSREG._encode` (asparagus primus.py:154-161) returns `self.encoder(x)` and NEVER calls
`self.eva` when late_fusion is False -- a headless mean-pool(Conv3d)->Linear model, the Phase-6
MAE 15.573 defect. At input_channels=1 both modes give identical weight shapes AND identical
state-dict key sets, so strict loading, this module's 374/374 assert, and the official validator
are ALL blind to it. THE REAL CONTROL IS THE eva FORWARD HOOK in containers/p21_stem_gate.py,
with its late_fusion=False negative-control twin proving the hook can observe zero calls.

Frozen, eval, CPU, fp32 -- deliberately, and for the SAME reason the resenc T5 probe is
(containers/t5_probe_feed.py's deviation 3): a standardized linear model on 864 features does not
survive bf16's ~3 decimal digits. Measured cost of fp32 on CPU: 8.17-8.37 s per 160^3 forward at
8 threads (job 2069062), against a 120 s/case budget.
"""
import os
import sys

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

# The geometry constants are IMPORTED, never re-typed. See "WHAT IS REUSED" above.
from task3_vit_predict import (
    VIT_TARGET,
    VIT_PATCH_EMBED_SIZE,
    VIT_EXPECTED_TENSORS,
    VIT_EXPECTED_TOKENS,
)
from asparagus.modules.networks.primus import primus_m_clsreg

# ─── the stem contract, every number MEASURED on stem 733044 (job 2069062) ───────────────
# The two prefixes plus the one bare key that together are the pretrained transformer.
STEM_PREFIXES = ("encoder.", "eva.")
STEM_BARE_KEYS = ("mask_token",)
# 374 = 376 net tensors - the 2 clsreg-head tensors below. Asserted, not hoped for.
STEM_EXPECTED_TENSORS = 374
# The ONLY two net tensors a pretrain stem cannot fill. They stay at their InitWeights_He values
# and are never read, because nothing in this phase calls forward().
HEAD_ONLY_KEYS = ("decoder.fc.weight", "decoder.fc.bias")
# PRESENCE of either of these in a checkpoint means it is a FINETUNED clsreg head, not a
# pretrain stem. This is a SECOND discriminator, orthogonal to the digest pin in
# cluster/open_track/p21_stem_provenance_gate.py: it fires on content, not on identity, so a
# finetuned head is refused even if someone renamed the file to model.ckpt.
FINETUNE_MARKER_KEYS = HEAD_ONLY_KEYS
# 864 = primus_m embed_dim (asparagus primus.py:305), x1 modality under late fusion. NOT 320:
# that is the resenc deepest-stage width, and this is a DIFFERENT ENCODER. The dimension change
# is forced by the architecture under test and is not a free choice.
FEATURE_DIM = 864

# Observability side-channel, keyed by checkpoint path. Mirrors task3_vit_predict.LOAD_AUDIT so
# containers/p21_stem_gate.py can quote the SHIPPED loader's own counts instead of a
# re-implemented copy that could silently diverge.
STEM_LOAD_AUDIT = {}


def _is_stem_key(key):
    return key.startswith(STEM_PREFIXES) or key in STEM_BARE_KEYS


def _build_net():
    """`primus_m_clsreg` with EXACTLY task3_vit_predict.load_primus_asserted's arguments.

    output_channels=1 is that file's REGR002 scalar-head value, kept identical here so the
    constructed object is the same net the gated T3 image builds -- which is what makes
    `assert_net_parity` below a real measurement instead of a tautology. The head is never used
    (see the module docstring), so its width is irrelevant to every number this module produces;
    keeping it EQUAL to T3's is what buys the parity check.
    """
    return primus_m_clsreg(
        input_channels=1,
        output_channels=1,
        patch_size=VIT_TARGET,
        patch_embed_size=VIT_PATCH_EMBED_SIZE,
        dropout_rate=0.0,
        late_fusion=True,
    )


def assert_net_parity():
    """MEASURE that this module builds the same net task3_vit_predict pins at 376 tensors.

    WHAT VALUE MAKES THIS FAIL: any constructor drift that changes the tensor census -- e.g.
    patch_embed_size=16 (which also changes eva.pos_embed's token count), or a different primus
    size. Demonstrated in containers/p21_stem_gate.py check 2b, which builds a deliberately
    wrong net and requires this function to raise.
    """
    net = _build_net()
    n = len(net.state_dict())
    if n != VIT_EXPECTED_TENSORS:
        raise SystemExit(
            "p21_primus_stem: constructed net has %d tensors but task3_vit_predict pins "
            "VIT_EXPECTED_TENSORS=%d -- the two modules' net constructors have DIVERGED, so "
            "nothing this module measures is comparable to the gated T3 path."
            % (n, VIT_EXPECTED_TENSORS))
    if net.late_fusion is not True:
        raise SystemExit("p21_primus_stem: constructed net.late_fusion=%r, expected True"
                         % (net.late_fusion,))
    stem_keys = [k for k in net.state_dict() if _is_stem_key(k)]
    if len(stem_keys) != STEM_EXPECTED_TENSORS:
        raise SystemExit(
            "p21_primus_stem: the net's stem subtree is %d tensors, expected %d"
            % (len(stem_keys), STEM_EXPECTED_TENSORS))
    return {"net_n_tensors": n, "stem_subtree_n": len(stem_keys),
            "expected_tokens": int(VIT_EXPECTED_TOKENS),
            "target": tuple(int(v) for v in VIT_TARGET)}


def load_primus_stem_asserted(ckpt_path):
    """Build the net and load ONLY the pretrained stem subtree, with an EXACT-COVERAGE assert.

    Returns the frozen, eval-mode, CPU fp32 net. Raises SystemExit on any of:
      * a checkpoint that carries a clsreg head (i.e. is a FINETUNE, not a pretrain stem);
      * any shape mismatch on a stem tensor;
      * a stem subtree that is not covered EXACTLY -- neither a missing net stem tensor nor an
        extra checkpoint stem tensor is tolerated;
      * unfilled net tensors other than the two clsreg-head tensors.

    Key-cleaning is copied VERBATIM from predict_base.py:158-164 and task3_vit_predict.py:163-169
    (strip a leading "model.", then remove every "_orig_mod." substring), so this loader's notion
    of a matching key can never diverge from the shipped wrappers'.
    """
    parity = assert_net_parity()
    net = _build_net()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    cleaned = {}
    for k, v in state_dict.items():
        nk = k[len("model."):] if k.startswith("model.") else k
        cleaned[nk.replace("_orig_mod.", "")] = v

    finetune_markers = [k for k in FINETUNE_MARKER_KEYS if k in cleaned]

    own = net.state_dict()
    net_stem = {k for k in own if _is_stem_key(k)}
    ckpt_stem = {k for k in cleaned if _is_stem_key(k)}
    matched = {k for k in ckpt_stem if k in own and own[k].shape == cleaned[k].shape}
    shape_bad = sorted(k for k in ckpt_stem if k in own and own[k].shape != cleaned[k].shape)
    unfilled = sorted(set(own) - matched)

    STEM_LOAD_AUDIT[ckpt_path] = {
        "n_ckpt_tensors": len(cleaned),
        "net_n_tensors": len(own),
        "stem_matched": len(matched),
        "stem_required": STEM_EXPECTED_TENSORS,
        "net_stem_keys": len(net_stem),
        "ckpt_stem_keys": len(ckpt_stem),
        "net_stem_missing": sorted(net_stem - matched),
        "ckpt_stem_extra": sorted(ckpt_stem - net_stem),
        "shape_bad": len(shape_bad),
        "shape_bad_keys": shape_bad[:8],
        "unfilled_net_keys": unfilled,
        "finetune_marker_keys_present": finetune_markers,
        "late_fusion": bool(net.late_fusion),
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "global_step": ckpt.get("global_step") if isinstance(ckpt, dict) else None,
        "feature_dim": FEATURE_DIM,
        "net_parity": parity,
    }

    if finetune_markers:
        raise SystemExit(
            "p21_primus_stem: %s carries %s -- those keys exist ONLY in a FINETUNED "
            "primus_m_clsreg head, so this file is a finetune and not a pretrain stem. "
            "REFUSING: a T5/T6/T7 stem container must ship the PRETRAINED encoder."
            % (ckpt_path, finetune_markers))
    if shape_bad:
        raise SystemExit("p21_primus_stem: %s has %d stem tensor(s) of the wrong shape: %s"
                         % (ckpt_path, len(shape_bad), shape_bad[:8]))
    if len(matched) != STEM_EXPECTED_TENSORS or net_stem - matched or ckpt_stem - net_stem:
        raise SystemExit(
            "p21_primus_stem: %s did not cover the stem subtree EXACTLY "
            "(matched=%d required=%d net_missing=%s ckpt_extra=%s)"
            % (ckpt_path, len(matched), STEM_EXPECTED_TENSORS,
               sorted(net_stem - matched)[:8], sorted(ckpt_stem - net_stem)[:8]))
    if tuple(unfilled) != tuple(sorted(HEAD_ONLY_KEYS)):
        raise SystemExit(
            "p21_primus_stem: after loading, the unfilled net tensors are %s but the ONLY "
            "tensors a pretrain stem may leave unfilled are %s. Anything else means part of "
            "the transformer is still at its random initialisation."
            % (unfilled, sorted(HEAD_ONLY_KEYS)))

    net.load_state_dict({k: cleaned[k] for k in sorted(matched)}, strict=False)
    for p in net.parameters():
        p.requires_grad = False
    net.eval()
    return net


def assert_head_never_used(net):
    """State as a CHECKED fact that the randomly-initialised clsreg head cannot contribute.

    `_encode` returns (1, 864, 20, 20, 20) -- a pre-head tensor. `decoder` maps that to a scalar.
    If a readout ever produced a value of head width instead of FEATURE_DIM width, this fires.
    WHAT VALUE MAKES IT FAIL: calling `net(x)` and passing the result here (shape (1, 1)).
    """
    with torch.no_grad():
        out = net._encode(torch.zeros(1, 1, *tuple(VIT_TARGET)))
    shape = tuple(int(s) for s in out.shape)
    tok = VIT_TARGET[0] // VIT_PATCH_EMBED_SIZE
    want = (1, FEATURE_DIM, tok, tok, tok)
    if shape != want:
        raise SystemExit(
            "p21_primus_stem: _encode produced %s, expected %s. Either the head is in the "
            "path or the geometry is not the trained one." % (shape, want))
    return {"encode_out_shape": list(shape), "tokens_per_axis": int(tok),
            "token_count": int(tok ** 3)}
