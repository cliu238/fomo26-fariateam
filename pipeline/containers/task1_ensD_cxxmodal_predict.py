#!/usr/bin/env python3
"""
Task 1 -- CLS002 Infarct, ARM-D k-SEED LATE-FUSION ENSEMBLE on the cx_xmodal (429236) stem
(task1_ensD_cxxmodal.sif).

an earlier plan: the T1 OPEN-TRACK entry. This is a copy of containers/task1_ensD_predict.py
with EXACTLY ONE functional change -- SEED_CKPTS is DISCOVERED from the staged
/app/model_seed*.ckpt files instead of being hardcoded as range(6). Everything else (the
late-fusion strict loader, the trained-modality stacking order [flair, adc, dwi], the logit-mean,
the one-of t2s/swi handling, the .txt probability output) is copied verbatim.

WHY A SEPARATE FILE. containers/task1_ensD_predict.py is BAKED into the shipped, already-uploaded
Methods TEST artifact task1_ensD.sif (sha256 e105f0c3...d1237, pinned in the frozen Methods
manifest, uploaded to a TOTAL/1 queue with its attempt consumed). Editing it would put a shipped
artifact's source out of sync with its bytes. It is therefore NOT touched; the Open container
carries this wrapper instead.

WHY DISCOVERY RATHER THAN range(6). The pre-registered downgrade ladder (19-08 Task 1, from
docs/open_track_cxxmodal_plan_20260816.md section 5.3) permits shipping k < 6 members if some
seeds never land. With a hardcoded range(6) such a rung is a DEAD END: the wrapper would look for
six baked checkpoints a k<6 build never staged, the container would fail its own contract, and
the burnt build+gate cycle would still end in EXCLUDED. Discovery makes every rung produce a
working container. (In the event, all six seeds landed and k == 6.)

THE ENSEMBLE MATH IDENTITY (restated verbatim from the Methods wrapper so a future reader does
not "simplify" this into something else -- see cluster/t1_ensD_reference_predict.py for the
independently-coded reference computation that proves it): for 2-class logits
[logit_neg, logit_pos],
    softmax(mean_over_seeds(raw_2vector_logits))[1] == sigmoid(mean_over_seeds(logit_pos - logit_neg))
exactly, because the mean is linear and softmax(a, b)[1] = sigmoid(b - a) identically. This
wrapper therefore averages the raw (1, 2) logits tensors across the k checkpoints and softmaxes
ONCE at the end, while cluster/t1_ensD_reference_predict.py independently averages the per-seed
SCALAR MARGINS and applies sigmoid once. Both implement the SAME pre-registered "logit mean,
never probability mean" rule; a disagreement between the two (checked by
cluster/t1_ensD_equivalence.py, G-equiv) signals a real bug -- not a legitimate alternate
convention.

CLI CONTRACT (AUTHORITATIVE FOMO26 wiki 640840, unchanged): --flair --adc --dwi --t2s --swi
--output. The evaluator ALWAYS supplies flair+adc+dwi plus EXACTLY ONE of t2s/swi, so --t2s/--swi
are accepted-but-never-required-and-never-stacked (the head has no 4th/5th channel; defining them
prevents an argparse SystemExit against the evaluator). The DWI flag is --dwi, NEVER FOMO25's
--dwi_b1000. Output is a single .txt softmax probability of the positive class (NEVER argmax --
the metric is AUROC).

NEVER imports predict_base.load_model -- that is the early-fusion default this arm exists to
avoid (see cluster/g4_silent_load_audit.py's t1_armd selftest checks 6a/6b for why that
substitution is silent and dangerous). Loading is done here by load_late_fusion_asserted(), a
STRICT (exactly 450/450 tensors, no fuzz factor) late-fusion loader.
"""
import argparse
import glob
import os
import re
import sys
import zipfile

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from predict_base import clsreg_logits, write_txt, CLSREG_TARGET, DEFAULT_OUTPUT
from asparagus.modules.networks.resenc_unet import resenc_unet_b_clsreg

# Arm D's own trained-and-inferred spacing (CLS102_FOMO26_Infarct2mm). Defined LOCALLY, exactly
# like the Methods wrapper -- deliberately NOT added to predict_base.py's shared
# T3_TRAINED_SPACING/T4_TRAINED_SPACING block (predict_base.py is never edited by this plan).
ARM_D_TARGET_SPACING = (2.0, 2.0, 2.0)

SEED_CKPT_GLOB = "/app/model_seed*.ckpt"
_SEED_RE = re.compile(r"model_seed(\d+)\.ckpt$")


def discover_seed_ckpts(pattern=SEED_CKPT_GLOB):
    """Return the baked member checkpoints, sorted by their trailing seed INDEX numerically.

    A plain lexicographic sort would order model_seed10 before model_seed2. The ensemble is a
    logit MEAN and is therefore order-independent, so ordering is cosmetic for the result -- but
    it is load-bearing for the per-seed diagnostic print line that a human reads when comparing
    this container against the reference path, so it is done properly.
    """
    found = []
    for path in glob.glob(pattern):
        m = _SEED_RE.search(os.path.basename(path))
        if m is None:
            raise SystemExit(
                "task1_ensD_cxxmodal_predict: %s matched %s but carries no parseable seed index"
                % (path, pattern)
            )
        found.append((int(m.group(1)), path))
    found.sort(key=lambda t: t[0])
    return [p for _, p in found], [s for s, _ in found]


SEED_CKPTS, SEED_INDICES = discover_seed_ckpts()

# ---- import-time assertions on the discovered member list --------------------------------
# A silently EMPTY member list would make the ensemble loop a no-op and the container would emit
# a garbage constant instead of crashing. A silently TRUNCATED list would ship a smaller ensemble
# than the evidence file claims. Both must be loud.
if not SEED_CKPTS:
    raise SystemExit(
        "task1_ensD_cxxmodal_predict: no member checkpoints matched %s -- the container was "
        "built with an empty %%files block. Refusing to run." % SEED_CKPT_GLOB
    )
for _p in SEED_CKPTS:
    if not os.path.isfile(_p):
        raise SystemExit("task1_ensD_cxxmodal_predict: %s is not a readable file" % _p)
    if os.path.getsize(_p) <= 0:
        raise SystemExit("task1_ensD_cxxmodal_predict: %s is zero bytes" % _p)
    # A torch checkpoint is a zip archive; is_zipfile is an O(1) structural "this will load"
    # check. The FULL tensor-level load assert (exactly 450/450 matched, zero shape mismatches)
    # runs on EVERY member inside load_late_fusion_asserted() below, once per case -- so a
    # member that is structurally sound but semantically wrong is still caught. It is
    # deliberately NOT duplicated here: torch.load-ing k x ~1.08 GB twice per case would roughly
    # double the wall clock against a 120 s/case budget, buying no assertion the strict loader
    # does not already make.
    if not zipfile.is_zipfile(_p):
        raise SystemExit(
            "task1_ensD_cxxmodal_predict: %s is not a torch checkpoint archive (not a zip) -- "
            "it cannot load" % _p
        )
print("[task1_ensD_cxxmodal] discovered %d member checkpoint(s): seeds %s"
      % (len(SEED_CKPTS), " ".join(str(s) for s in SEED_INDICES)))


def load_late_fusion_asserted(ckpt_path):
    """Build the arm-D late-fusion net and load ckpt_path with a STRICT full-load assert.

    Copied verbatim from containers/task1_ensD_predict.py. Requires EXACTLY 450/450 tensors
    matched with zero shape mismatches, because this is a submission artifact feeding the hidden
    set, not a research comparison. Key-cleaning is byte-identical to predict_base.load_model's
    own loop (strip a leading "model.", strip any "_orig_mod." substring) -- copied, never
    reinvented, so this loader's notion of a "matching" key can never silently diverge from what
    the shipped wrappers consider a match.
    """
    net = resenc_unet_b_clsreg(
        input_channels=3, output_channels=2, dimensions="3D", late_fusion=True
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

    if len(shape_bad) != 0 or len(matched) != len(own) or len(own) != 450:
        print(f"FATAL strict-load-assert failed for {ckpt_path}: "
              f"model tensors={len(own)} (expected 450) matched={len(matched)} "
              f"shape_bad={len(shape_bad)}", file=sys.stderr)
        raise SystemExit(
            f"task1_ensD_cxxmodal_predict: {ckpt_path} did not strictly full-load "
            f"(matched={len(matched)}/{len(own)}, shape_bad={len(shape_bad)}, required 450/450)"
        )

    net.load_state_dict(
        {k: v for k, v in cleaned.items() if k in own and own[k].shape == v.shape},
        strict=False,
    )
    net.eval()
    return net


def main():
    parser = argparse.ArgumentParser(
        description="Task 1 CLS002 Infarct -- ARM-D k-seed late-fusion ensemble on the cx_xmodal "
                    "(429236) stem (Phase 19 Plan 08, Open Track)"
    )
    parser.add_argument("--flair", required=True, help="FLAIR NIfTI (stacked, channel 0)")
    parser.add_argument("--adc", required=True, help="ADC NIfTI (stacked, channel 1)")
    parser.add_argument("--dwi", required=True, help="DWI NIfTI (stacked, channel 2)")
    parser.add_argument("--t2s", required=False, default=None, help="T2* NIfTI (accepted, NOT stacked)")
    parser.add_argument("--swi", required=False, default=None, help="SWI NIfTI (accepted, NOT stacked)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output dir (default /output)")
    args = parser.parse_args()

    logit_sum = None
    per_seed_probs = []
    for seed_idx, ckpt_path in zip(SEED_INDICES, SEED_CKPTS):
        model = load_late_fusion_asserted(ckpt_path)
        # Stack ONLY the 3 trained modalities IN TRAINED ORDER [flair, adc, dwi] -- identical to
        # the shipped task1_predict.py.
        logits = clsreg_logits(
            model, [args.flair, args.adc, args.dwi],
            target_size=CLSREG_TARGET, target_spacing=ARM_D_TARGET_SPACING,
        )  # (1, 2) float32 CPU
        per_seed_probs.append((seed_idx, torch.softmax(logits, dim=-1)[0, 1].item()))
        logit_sum = logits if logit_sum is None else logit_sum + logits
        del model

    mean_logits = logit_sum / len(SEED_CKPTS)
    prob = torch.softmax(mean_logits, dim=-1)[0, 1].item()  # P(positive) -- NEVER argmax (AUROC metric)

    out_path = write_txt(args.output, prob)  # --output is the exact .txt file path

    per_seed_str = " ".join(f"seed{i}={p:.6f}" for i, p in per_seed_probs)
    print(f"[task1_ensD_cxxmodal] per-seed probs: {per_seed_str}")
    print(f"[task1_ensD_cxxmodal] n_members={len(SEED_CKPTS)} ensemble prob={prob:.6f} -> {out_path}")


if __name__ == "__main__":
    main()
