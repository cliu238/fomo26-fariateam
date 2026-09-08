#!/usr/bin/env python3
"""
p21_gate_t124.py -- the IN-CONTAINER gate for the Phase-21 T1 / T2 / T4 primus (ViT) images.

Staged into each image as /app/p21_gate_t124.py and invoked with `$?` captured DIRECTLY on the
next line -- never through a pipe, never through `tee` or `grep`, whose exit status is the LAST
command's and which has already turned a real failure into "ALL GATES PASSED" once in this repo.
Redirecting stdout to a file (`> gate.json`) is safe and IS the intended usage: every
human-readable line goes to STDERR, so STDOUT is a single well-formed JSON object and nothing
else.

WHY THIS IS A SIBLING OF containers/p21_gate.py AND NOT AN EDIT TO IT
--------------------------------------------------------------------
containers/p21_gate.py is correct and is NOT modified here. It is also structurally bound to the
T3 three-head clsreg image:
  * it asserts `net.late_fusion is True` UNCONDITIONALLY (check 3), which would refuse a
    perfectly correct T2/T4 seg image -- `primus_m()` has no late_fusion argument at all
    (asparagus primus.py:214), so the attribute is structurally absent rather than False;
  * it resolves THREE seed-indexed heads from `SEED_CKPTS` / p21_vit_head_pins.json and asserts
    they are pairwise distinct (check 6), which is undefined for a single head;
  * it hardcodes 376 expected tensors and the 1.0 mm T3 conform (checks 1 and 2), neither of
    which is right for t2/t4 (384 tensors; no conform / 0.5 mm respectively);
  * and its own digest is quoted in committed records that back a built image and an in-flight
    submission (9776493), so widening it would touch a gate whose selftest already certifies
    shipped artifacts.
cluster/open_track/p21_stem_provenance_gate.py established the answer in exactly this situation:
write a SIBLING with a narrower job, taking its pinned constants from the same literals.

WHAT IT PROVES, AND THE VALUE THAT FAILS EACH CHECK
---------------------------------------------------
  1_spec_agreement          exit 78  every wrapper module constant equals the staged spec field
                                     for --task. FAILS on ANY inequality -- that is the whole
                                     point of baking literals AND shipping a spec.
  2_geometry                exit 72  VIT_TARGET == (160,160,160), VIT_PATCH_EMBED_SIZE == 8,
                                     (160/8)^3 == VIT_EXPECTED_TOKENS == 8000, and t4's
                                     TARGET_SPACING == (0.5,0.5,0.5) while t1/t2's is None.
                                     FAILS on 128^3 (eva.pos_embed RAISES there), on a non-None
                                     t2 spacing (the arm-B conform trap), or on 4096 tokens.
  3_strict_load             exit 73  the SHIPPED load_primus_asserted's own LOAD_AUDIT reports
                                     matched == own == n_state_dict_expected and shape_bad == 0.
                                     Also reports epoch/global_step -- the ONLY discriminators
                                     between best.ckpt and last.ckpt, whose sizes are identical.
                                     Skipped, WITH the reason recorded, under --no-ckpt.
  4_eva_positive_control    exit 74  an `eva` forward hook fires >= 1 time with
                                     token_count == 8000. FAILS at 0 calls, which for t1 is the
                                     Phase-6 silent-headless-backbone defect and for t2/t4 is a
                                     dead-backbone signal.
  5_eva_negative_control    exit 75  the same hook reads EXACTLY 0 on a control. FAILS on
                                     anything else -- and if it fires, check 4 is a decoration
                                     rather than evidence and THE WHOLE GATE IS VOID.
  6_checkpoint_identity     exit 77  the baked checkpoint is NOT either primus PRETRAIN stem
                                     digest, and carries an epoch/global_step of its own.
  --                        exit 2   usage / device disagreement.
  --                        exit 79  this gate's own selftest failed, so it computed NO verdict.

THE NEGATIVE CONTROL IS A DIFFERENT INSTRUMENT FOR CLS AND FOR SEG, AND THE JSON SAYS SO
----------------------------------------------------------------------------------------
`negative_control_kind` is a first-class field, never a comment, because conflating the two would
overstate what the seg images have been shown:

  t1 -> "defect_mode".   A `late_fusion=False` twin IS the real Phase-6 defect
      (PrimusCLSREG._encode's False branch is `return self.encoder(x)` and never calls
      self.eva). TWO readings are recorded: `negative_control_calls == 0` proves the hook can
      observe zero, AND `negative_control_shape_bad > 0` -- which is a GENUINE DIFFERENCE from
      the T3 gate and must be stated as one. At input_channels=1 (T3) both fusion modes give
      identical shapes, so strict loading is BLIND to the defect; at input_channels=3 (T1) the
      twin's PatchEmbed(3 vs 1) and ClsRegHead(864*3 vs 864) differ, so strict loading is NOT
      blind and the T1 headless defect is caught twice over.

  t2/t4 -> "counter_liveness".  The defect mode is STRUCTURALLY IMPOSSIBLE:
      gardening_tools' Primus.encode calls self.eva(x) unconditionally, and primus_m() takes no
      late_fusion argument to turn off. So the control hooks net.eva, forwards through
      net.encoder(x) ALONE, and asserts exactly 0 calls. That proves the counter is not stuck at
      a positive value. IT IS NOT A DEFECT-MODE CONTROL AND THIS RECORD MUST NEVER PRESENT IT AS
      ONE. What it does not and cannot show is that a headless seg net would be caught, because
      no headless seg net can be constructed.

IT IMPORTS THE SHIPPED WRAPPER, IT DOES NOT DUPLICATE IT
--------------------------------------------------------
`from predict import load_primus_asserted, LOAD_AUDIT` plus the module constants (falling back to
the task's repo-checkout module name when /app/predict.py is absent). A gate that tests a COPY of
the loader can pass while the shipped loader is broken; that is the failure mode this import
prevents. The wrappers guard main() behind `if __name__ == "__main__"`, so importing them does not
fire argparse.

The ONE place duplication is unavoidable and correct is the t1 negative control: the shipped
loader refuses late_fusion=False by construction, so the control has to build and load its own
early-fusion twin. That is the control, not the thing under test.

THE MODULE BODY IS STDLIB + argparse ONLY -- STRUCTURAL, NOT STYLE
-----------------------------------------------------------------
`import predict` transitively pulls asparagus.modules.networks.primus -> timm, which is absent
from the authoring Mac and absent from the pinned base image until the Phase-21 overlay installs
it. A module-level heavy import would raise ModuleNotFoundError BEFORE argparse ever ran, so
`--help` and `--selftest` would exit non-zero no matter how argparse were arranged. Therefore:
the module body imports only argparse/copy/hashlib/json/os/sys/tempfile/time; build_argparser()
and parse_args() run on that alone; and EVERY torch, nibabel and asparagus import happens INSIDE
main(), after parse_args() returns.

`evaluate()` IS A PURE FUNCTION OF AN OBSERVATION, WHICH IS WHAT MAKES --selftest POSSIBLE
-----------------------------------------------------------------------------------------
All grading lives in evaluate(obs); all IO and all torch live in measure(). --selftest therefore
needs no image, no weights and no GPU: it builds a good synthetic observation per task, mutates
it once per refusal code, and asserts each mutant returns THAT code with a distinct message and
writes no file. This is the p21_collapse_check.py --self-test discipline: prove the gate CAN
fail, on named values, BEFORE the artifact it will judge exists.

The per-check entries in `checks` are the lowercase string "ok", never "PASS": the ONLY occurrence
of "PASS" on any stream is the terminal `verdict`. A careless `grep -q PASS` over a failing run
therefore cannot match.

PAPER / KNOWLEDGE TRACK. This gate uploads nothing, names no queue, and reads no credential.
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile
import time

# One exit code per failure class. Distinct integers on purpose: a build log that says "exit 74"
# names the eva positive control without anyone having to open the JSON.
EXIT_PASS = 0
EXIT_USAGE = 2
EXIT_GEOMETRY = 72
EXIT_LOAD = 73
EXIT_EVA_POSITIVE = 74
EXIT_NEG_CONTROL = 75
EXIT_IDENTITY = 77
EXIT_SPEC = 78
EXIT_SELFTEST = 79

CHECKS = (
    "1_spec_agreement",
    "2_geometry",
    "3_strict_load",
    "4_eva_positive_control",
    "5_eva_negative_control",
    "6_checkpoint_identity",
)
EXIT_OF = {
    "1_spec_agreement": EXIT_SPEC,
    "2_geometry": EXIT_GEOMETRY,
    "3_strict_load": EXIT_LOAD,
    "4_eva_positive_control": EXIT_EVA_POSITIVE,
    "5_eva_negative_control": EXIT_NEG_CONTROL,
    "6_checkpoint_identity": EXIT_IDENTITY,
}
# Priority when several fire at once. Check 6 leads because a PRETRAIN stem baked where the
# FINETUNED head belongs is an identity failure every other check here would happily pass; then
# the spec/geometry disagreements, which invalidate the interpretation of everything after them.
EXIT_PRIORITY = (
    "6_checkpoint_identity",
    "1_spec_agreement",
    "2_geometry",
    "3_strict_load",
    "4_eva_positive_control",
    "5_eva_negative_control",
)

SPEC_SCHEMA = "p21_t124_taskspec/1"
DEFAULT_SPEC = "/app/p21_t124_taskspec.json"
DEFAULT_CKPT = "/app/model.ckpt"
TASKS = ("t1", "t2", "t4")
EXPECTED_TARGET = (160, 160, 160)
EXPECTED_PATCH_EMBED = 8
EXPECTED_TOKENS = 8000

# The primus PRETRAIN stem digests, as LITERALS so this gate's own selftest asserts them by value.
# Identical values to cluster/open_track/p21_stem_provenance_gate.py:60-63. A baked checkpoint
# equal to either of these means the PRETRAINED STEM was baked where the FINETUNED head belongs --
# a container that would emit well-formed nonsense and pass every other check in this file.
PRIMUS_STEM_SHA256 = {
    "733044": "3cdb48376e20f6097eb5a58df31ead06d6f5bef0684420a5a601983ededa7559",  # recon / AMAES
    "715576": "8e09c60a20e510fb7625a0a690b6d243a71da303c67501ae7761188734c8aa25",  # pred / I-JEPA
}

# The UNION of every modality flag over the spec's three tasks. Registered as literals because
# argparse must be built on the stdlib module body alone, before --spec can be read; check 1 then
# asserts that every flag the spec actually names is one this parser accepts, so the literal list
# cannot silently drift from the spec.
ALL_MODALITY_FLAGS = ("--flair", "--adc", "--dwi", "--t2s", "--swi", "--t2")

BEST_LAST_HINT = ("epoch and global_step are the ONLY discriminators between best.ckpt and "
                  "last.ckpt: the two files are byte-size identical, so size proves nothing")


def _sha256(path, chunk=1 << 20):
    """Streaming sha256 of a file (the checkpoints are ~1.7 GiB)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _tup(value):
    """A hashable, comparable tuple form of a JSON list / python tuple / None."""
    if value is None:
        return None
    return tuple(value)


# ============================================================================== the pure grader

def evaluate(obs):
    """Grade an observation. PURE: no IO, no torch, no file is created or written.

    Returns the record. `problems` maps a check id to a list of named failure strings, each of
    which quotes the VALUE that failed it.
    """
    fired = {}

    def fire(check, message):
        fired.setdefault(check, []).append(message)

    task = obs.get("task")
    spec = obs.get("spec") or {}
    wc = obs.get("wrapper_constants") or {}
    checks = {c: "ok" for c in CHECKS}
    skipped = {}

    # ---- check 1: the wrapper's baked constants equal the staged spec --------------------
    if spec.get("schema") != SPEC_SCHEMA:
        fire("1_spec_agreement",
             "the staged spec's schema is %r, expected the literal %r"
             % (spec.get("schema"), SPEC_SCHEMA))
    tspec = spec.get(task) if isinstance(spec.get(task), dict) else None
    if tspec is None:
        fire("1_spec_agreement",
             "the staged spec carries no object for --task %r (has %r)"
             % (task, sorted(k for k in spec if k in TASKS)))
    else:
        pairs = (
            ("VIT_TARGET", _tup(wc.get("VIT_TARGET")), _tup(tspec.get("target_size"))),
            ("VIT_EXPECTED_TENSORS", wc.get("VIT_EXPECTED_TENSORS"),
             tspec.get("n_state_dict_expected")),
            ("VIT_EXPECTED_TOKENS", wc.get("VIT_EXPECTED_TOKENS"), tspec.get("expected_tokens")),
            ("IN_CHANNELS", wc.get("IN_CHANNELS"), tspec.get("in_channels")),
            ("OUT_CHANNELS", wc.get("OUT_CHANNELS"), tspec.get("out_channels")),
            ("LATE_FUSION", wc.get("LATE_FUSION"), tspec.get("late_fusion")),
            ("TARGET_SPACING", _tup(wc.get("TARGET_SPACING")), _tup(tspec.get("target_spacing"))),
        )
        for name, baked, staged in pairs:
            if baked != staged:
                fire("1_spec_agreement",
                     "the wrapper's baked %s is %r but the staged spec says %r. The two forms are "
                     "deliberately redundant precisely so this can be caught rather than assumed."
                     % (name, baked, staged))
        if wc.get("CKPT") != DEFAULT_CKPT:
            fire("1_spec_agreement",
                 "the wrapper's baked CKPT is %r, expected the fixed internal path %r"
                 % (wc.get("CKPT"), DEFAULT_CKPT))
        if obs.get("negative_control_kind") != tspec.get("negative_control_kind"):
            fire("1_spec_agreement",
                 "this run's negative_control_kind is %r but the staged spec says %r -- a "
                 "counter-liveness reading must never be recorded under a defect-mode label"
                 % (obs.get("negative_control_kind"), tspec.get("negative_control_kind")))
        unknown = [f for f, _fn in (list(tspec.get("required_modalities") or [])
                                    + list(tspec.get("optional_modalities") or []))
                   if f not in ALL_MODALITY_FLAGS]
        if unknown:
            fire("1_spec_agreement",
                 "the staged spec names modality flag(s) %r that this gate's argparse does not "
                 "accept (it accepts %r), so the real-path check could never be run for them"
                 % (unknown, list(ALL_MODALITY_FLAGS)))
        missing_required = [f for f, _fn in (tspec.get("required_modalities") or [])
                            if obs.get("mode") == "real" and not (obs.get("inputs") or {}).get(f)]
        if missing_required:
            fire("1_spec_agreement",
                 "real-path mode was requested but required modality flag(s) %r were not supplied"
                 % (missing_required,))

    # ---- check 2: the forced geometry, and the token arithmetic that follows from it -----
    target = _tup(wc.get("VIT_TARGET"))
    patch_embed = wc.get("VIT_PATCH_EMBED_SIZE")
    tokens = wc.get("VIT_EXPECTED_TOKENS")
    if target != EXPECTED_TARGET:
        fire("2_geometry",
             "the wrapper's VIT_TARGET is %r, expected %r. eva.pos_embed is built for 20^3 = 8000 "
             "tokens and RAISES at 128^3, so predict_base's shared 128-cube cls/reg constant is "
             "not usable on this architecture at all." % (target, EXPECTED_TARGET))
    if patch_embed != EXPECTED_PATCH_EMBED:
        fire("2_geometry",
             "VIT_PATCH_EMBED_SIZE is %r, expected %r (configs/model/core/primus.yaml:31)"
             % (patch_embed, EXPECTED_PATCH_EMBED))
    if target and patch_embed:
        if any((axis % patch_embed) != 0 for axis in target):
            fire("2_geometry",
                 "VIT_TARGET %r is not divisible by patch_embed_size %r -- Primus.__init__ "
                 "asserts all(j %% i == 0) and would raise" % (target, patch_embed))
        else:
            derived = 1
            for axis in target:
                derived *= axis // patch_embed
            if derived != tokens or tokens != EXPECTED_TOKENS:
                fire("2_geometry",
                     "token arithmetic disagrees: (%r / %r) cubed = %r, the wrapper's "
                     "VIT_EXPECTED_TOKENS is %r, and the architecture's value is %r. The eva "
                     "hook's assertion would be checking the wrong number."
                     % (target[0], patch_embed, derived, tokens, EXPECTED_TOKENS))
    spacing = _tup(wc.get("TARGET_SPACING"))
    if task == "t4":
        if spacing != (0.5, 0.5, 0.5):
            fire("2_geometry",
                 "t4's TARGET_SPACING is %r, expected (0.5, 0.5, 0.5) -- SEG010 is 40/40 subjects "
                 "at (0.5, 0.49, 0.49) mm and the organizers deliver hidden T4 unpreprocessed, so "
                 "each 160-voxel patch would meet the 2-3 mm nerve at the wrong scale" % (spacing,))
    elif task in ("t1", "t2"):
        if spacing is not None:
            fire("2_geometry",
                 "%s's TARGET_SPACING is %r, expected None. For t2 in particular a non-None value "
                 "is the arm-B trap: that conform belongs to the SEG009i (ISO) head, and applying "
                 "it to this native-spacing head would INJECT the train-serve geometry mismatch a "
                 "conform exists to remove." % (task, spacing))

    # ---- check 3: the strict full-load, read from the SHIPPED loader's own audit ---------
    expected_tensors = wc.get("VIT_EXPECTED_TENSORS")
    if obs.get("no_ckpt"):
        checks["3_strict_load"] = "SKIPPED"
        skipped["3_strict_load"] = (obs.get("load_skipped_reason")
                                    or "--no-ckpt: no checkpoint was loaded")
    elif obs.get("negative_control_only"):
        checks["3_strict_load"] = "SKIPPED"
        skipped["3_strict_load"] = "--negative-control-only: check 5 runs alone"
    else:
        audit = obs.get("load_audit")
        if not isinstance(audit, dict):
            fire("3_strict_load",
                 "the wrapper recorded no LOAD_AUDIT entry for the baked checkpoint. This gate "
                 "reports the SHIPPED loader's own tensor counts rather than a re-implemented "
                 "copy; without the entry it would have to guess.")
        else:
            if (audit.get("shape_bad") != 0
                    or audit.get("matched") != audit.get("own")
                    or audit.get("own") != expected_tensors):
                fire("3_strict_load",
                     "strict load not clean -- matched=%r/%r, shape_bad=%r, required %r/%r"
                     % (audit.get("matched"), audit.get("own"), audit.get("shape_bad"),
                        expected_tensors, expected_tensors))
            if audit.get("n_ckpt_tensors") is None:
                fire("3_strict_load",
                     "the audit carries no n_ckpt_tensors, so the CHECKPOINT's own tensor count "
                     "(as distinct from the constructed net's) was never measured")

    # ---- check 4: the eva POSITIVE control ----------------------------------------------
    if obs.get("negative_control_only"):
        checks["4_eva_positive_control"] = "SKIPPED"
        skipped["4_eva_positive_control"] = "--negative-control-only: check 5 runs alone"
    else:
        calls = obs.get("eva_hook_calls")
        seen_tokens = obs.get("token_count")
        if not isinstance(calls, int) or isinstance(calls, bool) or calls < 1:
            fire("4_eva_positive_control",
                 "the eva forward hook fired %r times, required >= 1. THE TRANSFORMER IS NOT IN "
                 "THE FORWARD GRAPH. For t1 that is the Phase-6 headless defect, invisible to "
                 "strict loading and to the official validator; for t2/t4 it is a dead backbone."
                 % (calls,))
        if seen_tokens != EXPECTED_TOKENS:
            fire("4_eva_positive_control",
                 "the eva hook saw token_count=%r, required exactly %r = (160/8)^3. The "
                 "transformer ran, but on the wrong geometry."
                 % (seen_tokens, EXPECTED_TOKENS))

    # ---- check 5: the NEGATIVE control ---------------------------------------------------
    kind = obs.get("negative_control_kind")
    neg_calls = obs.get("negative_control_calls")
    if neg_calls != 0:
        fire("5_eva_negative_control",
             "the negative control observed %r eva forward-hook calls, required EXACTLY 0. The "
             "hook is not measuring what it claims, so check 4's positive reading is a decoration "
             "and THE WHOLE GATE IS VOID -- do not interpret any other check in this run."
             % (neg_calls,))
    if kind not in ("defect_mode", "counter_liveness"):
        fire("5_eva_negative_control",
             "negative_control_kind is %r, expected 'defect_mode' (t1) or 'counter_liveness' "
             "(t2/t4). An unlabelled control invites a counter-liveness reading being quoted as a "
             "defect-mode one." % (kind,))
    if task == "t1" and kind == "defect_mode" and not obs.get("no_ckpt"):
        shape_bad = obs.get("negative_control_shape_bad")
        if not isinstance(shape_bad, int) or isinstance(shape_bad, bool) or shape_bad <= 0:
            fire("5_eva_negative_control",
                 "the t1 late_fusion=False twin reported negative_control_shape_bad=%r, required "
                 "> 0. At input_channels=3 the twin's PatchEmbed(3 vs 1) and ClsRegHead(864*3 vs "
                 "864) MUST differ in shape; a zero here means the twin is shape-interchangeable "
                 "after all, the documented premise no longer holds, and this gate's second t1 "
                 "reading needs re-deriving before check 4 is trusted." % (shape_bad,))

    # ---- check 6: the baked checkpoint is a FINETUNED head, not a PRETRAIN stem ----------
    if obs.get("no_ckpt"):
        checks["6_checkpoint_identity"] = "SKIPPED"
        skipped["6_checkpoint_identity"] = (obs.get("load_skipped_reason")
                                            or "--no-ckpt: no checkpoint was hashed")
    elif obs.get("negative_control_only"):
        checks["6_checkpoint_identity"] = "SKIPPED"
        skipped["6_checkpoint_identity"] = "--negative-control-only: check 5 runs alone"
    else:
        digest = obs.get("ckpt_sha256")
        for run_id, stem_digest in sorted(PRIMUS_STEM_SHA256.items()):
            if digest == stem_digest:
                fire("6_checkpoint_identity",
                     "the baked %s IS the primus PRETRAIN stem of run %s (sha256 %s). That means "
                     "the pretrained stem was baked where the FINETUNED head belongs -- a "
                     "container that emits well-formed nonsense and that every other check in "
                     "this file would pass." % (DEFAULT_CKPT, run_id, digest))
        if not (isinstance(digest, str) and len(digest) == 64):
            fire("6_checkpoint_identity",
                 "the baked checkpoint digest is %r, expected a 64-hex sha256" % (digest,))
        if obs.get("ckpt_epoch") is None or obs.get("ckpt_global_step") is None:
            fire("6_checkpoint_identity",
                 "the baked checkpoint reports epoch=%r global_step=%r; both are required. %s."
                 % (obs.get("ckpt_epoch"), obs.get("ckpt_global_step"), BEST_LAST_HINT))

    for check in fired:
        checks[check] = "REFUSE"
    verdict = "PASS" if not fired else "FAIL"
    exit_code = EXIT_PASS
    for check in EXIT_PRIORITY:
        if check in fired:
            exit_code = EXIT_OF[check]
            break

    record = {
        "schema": "p21_gate_t124/1",
        "plan": "quick/260819-f0z",
        "task": task,
        "mode": obs.get("mode"),
        "no_ckpt": bool(obs.get("no_ckpt")),
        "negative_control_only": bool(obs.get("negative_control_only")),
        "device_requested": obs.get("device_requested"),
        "device_effective": obs.get("device_effective"),
        "wrapper_module": obs.get("wrapper_module"),
        "wrapper_file": obs.get("wrapper_file"),
        "spec_path": obs.get("spec_path"),
        "spec_sha256": obs.get("spec_sha256"),
        "inputs": obs.get("inputs"),
        "wrapper_constants": wc,
        "spec_agreement": "ok" if "1_spec_agreement" not in fired else "REFUSE",

        # the field names the build job and the gates writer read, by these EXACT names
        "n_state_dict": (obs.get("load_audit") or {}).get("n_ckpt_tensors"),
        "n_state_dict_expected": expected_tensors,
        "matched": (obs.get("load_audit") or {}).get("matched"),
        "own": (obs.get("load_audit") or {}).get("own"),
        "shape_bad": (obs.get("load_audit") or {}).get("shape_bad"),
        "epoch": obs.get("ckpt_epoch"),
        "global_step": obs.get("ckpt_global_step"),
        "ckpt_sha256": obs.get("ckpt_sha256"),
        "ckpt_size_bytes": obs.get("ckpt_size_bytes"),
        "eva_hook_calls": obs.get("eva_hook_calls"),
        "token_count": obs.get("token_count"),
        "forward_out_shape": obs.get("forward_out_shape"),
        "negative_control_kind": kind,
        "negative_control_calls": neg_calls,
        "negative_control_shape_bad": obs.get("negative_control_shape_bad"),
        "negative_control_matched": obs.get("negative_control_matched"),
        "negative_control_own": obs.get("negative_control_own"),
        "negative_control_honest_note": _negative_control_note(task, kind),
        "peak_gpu_mib": obs.get("peak_gpu_mib"),
        "late_fusion_observed": obs.get("late_fusion_observed"),

        "checks": checks,
        "skipped_reasons": skipped,
        "problems": {c: msgs for c, msgs in sorted(fired.items())},
        "verdict": verdict,
        "exit_code": exit_code,
        "attempts_consumed_by_this_gate": 0,
        "uploaded": False,
    }
    return record


def _negative_control_note(task, kind):
    """The verbatim honesty note that travels with every seg negative-control reading."""
    if kind == "counter_liveness":
        return ("COUNTER-LIVENESS ONLY, NOT A DEFECT-MODE CONTROL. primus_m() takes no "
                "late_fusion argument (asparagus primus.py:214) and gardening_tools' "
                "Primus.encode calls self.eva(x) UNCONDITIONALLY, so the Phase-6 "
                "silent-headless-backbone defect is STRUCTURALLY IMPOSSIBLE on this net and no "
                "headless twin can be constructed to test for it. This reading -- hook net.eva, "
                "forward net.encoder(x) alone, observe exactly 0 calls -- proves only that the "
                "counter is not stuck at a positive value, which is what makes check 4's "
                "positive reading a measurement rather than a decoration. It must never be "
                "quoted as evidence that a headless seg net would be caught.")
    if kind == "defect_mode":
        return ("DEFECT-MODE CONTROL. The late_fusion=False twin IS the real Phase-6 defect: "
                "PrimusCLSREG._encode's False branch returns self.encoder(x) and never calls "
                "self.eva. Two readings are recorded. negative_control_calls == 0 proves the hook "
                "can observe zero. negative_control_shape_bad > 0 is a GENUINE DIFFERENCE FROM "
                "THE T3 GATE: at input_channels=1 both fusion modes give identical shapes so "
                "strict loading is blind, whereas at input_channels=3 the twin's PatchEmbed and "
                "ClsRegHead widths differ, so strict loading is NOT blind here and the defect is "
                "caught twice over.")
    return "negative_control_kind is not one of the two recognised kinds; no note applies."


# ================================================================================ the argparser

def build_argparser():
    """Constructed and parsed on the stdlib module body alone -- see the docstring."""
    parser = argparse.ArgumentParser(
        prog="p21_gate_t124.py",
        description="Phase-21 in-container primus gate for T1/T2/T4: proves the eva transformer "
                    "is in the forward graph, with a per-task negative control and a "
                    "wrapper-constants-versus-spec cross-check. Exit codes 72-79.",
    )
    parser.add_argument("--task", choices=TASKS, default=None,
                        help="which task's image this is (required unless --selftest)")
    parser.add_argument("--spec", default=DEFAULT_SPEC,
                        help="the staged task spec (default %s)" % DEFAULT_SPEC)
    parser.add_argument("--ckpt", default=DEFAULT_CKPT,
                        help="the baked checkpoint (default %s)" % DEFAULT_CKPT)
    for flag in ALL_MODALITY_FLAGS:
        parser.add_argument(flag, default=None,
                            help="modality input for the REAL path; which flags are required is "
                                 "read from the spec for --task, never hardcoded here")
    parser.add_argument("--synthetic", action="store_true",
                        help="ARCHITECTURAL path: forward torch.zeros(1, C, 160, 160, 160) "
                             "straight through the net. No nibabel, no GPU -- this is how the "
                             "killer eva check runs on a CPU-only build node.")
    parser.add_argument("--no-ckpt", dest="no_ckpt", action="store_true",
                        help="construct the net from scratch and load nothing. Checks 3 and 6 are "
                             "SKIPPED with the reason recorded; 4 and 5 still measure.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="device for the synthetic forward. In real mode the device is chosen "
                             "by predict_base and a disagreeing explicit value is a usage error "
                             "rather than a silent override.")
    parser.add_argument("--negative-control-only", dest="negative_control_only",
                        action="store_true",
                        help="run check 5 alone, so a build log can demonstrate this gate is "
                             "capable of failing.")
    parser.add_argument("--selftest", action="store_true",
                        help="grade synthetic observations and exit; needs no image, no weights "
                             "and no GPU.")
    parser.add_argument("--quiet", action="store_true")
    return parser


# ==================================================================================== measure()

def _positive_control_forward(torch, net, task, mode, inputs, wc, api):
    """CHECK 4 -- THE POSITIVE CONTROL. Does `eva` appear in the forward graph at all?

    Written out separately from _negative_control_forward rather than factored into one shared
    helper: the two are INDEPENDENT INSTRUMENTS with opposite required readings, and keeping them
    separate means an edit aimed at one can never silently weaken the other.
    """
    calls = {"n": 0}
    tokens = {"n": None}

    def _hook(_module, hook_inputs, _output):
        calls["n"] += 1
        if tokens["n"] is None and hook_inputs and hasattr(hook_inputs[0], "shape"):
            shape = tuple(hook_inputs[0].shape)
            if len(shape) == 3:                      # (B, tokens, embed_dim)
                tokens["n"] = int(shape[1])

    handle = net.eva.register_forward_hook(_hook)
    out_shape = None
    try:
        if mode == "synthetic":
            device = api["device"]
            net = net.to(device)
            x = torch.zeros(1, int(wc["IN_CHANNELS"]), *tuple(wc["VIT_TARGET"]), device=device)
            with torch.no_grad():
                out = net(x)
            out_shape = [int(v) for v in out.shape]
            del x, out
        elif task == "t1":
            logits = api["clsreg_logits"](net, inputs, target_size=tuple(wc["VIT_TARGET"]),
                                          target_spacing=wc["TARGET_SPACING"])
            out_shape = [int(v) for v in logits.shape]
        else:
            mask, _ref = api["seg_predict_mask"](net, inputs,
                                                 patch_size=tuple(wc["VIT_TARGET"]),
                                                 target_spacing=wc["TARGET_SPACING"])
            out_shape = [int(v) for v in mask.shape]
    finally:
        handle.remove()
    return calls["n"], tokens["n"], out_shape


def _negative_control_t1(torch, primus_m_clsreg, ckpt_path, wc, api, no_ckpt):
    """CHECK 5 for t1 -- the DEFECT-MODE control: a late_fusion=False twin must read ZERO calls.

    The shipped load_primus_asserted refuses late_fusion=False by construction, so the twin
    cannot reuse it and this key-cleaning duplication is unavoidable. It is byte-identical logic
    to predict_base.py:158-164 so the control's notion of a matching key equals the wrapper's.
    """
    twin = primus_m_clsreg(
        input_channels=int(wc["IN_CHANNELS"]),
        output_channels=int(wc["OUT_CHANNELS"]),
        patch_size=tuple(wc["VIT_TARGET"]),
        patch_embed_size=int(wc["VIT_PATCH_EMBED_SIZE"]),
        dropout_rate=0.0,
        late_fusion=False,                # THE POINT: primus.py:154-161's headless branch
    )
    if twin.late_fusion is not False:
        raise RuntimeError("the t1 negative-control twin reports late_fusion=%r, expected False"
                           % (twin.late_fusion,))
    matched = own = shape_bad = None
    if not no_ckpt:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        cleaned = {}
        for k, v in raw.items():
            nk = k
            if nk.startswith("model."):
                nk = nk[len("model."):]
            nk = nk.replace("_orig_mod.", "")
            cleaned[nk] = v
        own_sd = twin.state_dict()
        matched = len([k for k, v in cleaned.items()
                       if k in own_sd and own_sd[k].shape == v.shape])
        shape_bad = len([k for k, v in cleaned.items()
                         if k in own_sd and own_sd[k].shape != v.shape])
        own = len(own_sd)
        twin.load_state_dict({k: v for k, v in cleaned.items()
                              if k in own_sd and own_sd[k].shape == v.shape}, strict=False)
        del ckpt, raw, cleaned, own_sd
    twin.eval()

    calls = {"n": 0}

    def _hook(_module, _inputs, _output):
        calls["n"] += 1

    handle = twin.eva.register_forward_hook(_hook)
    try:
        device = api["device"]
        twin = twin.to(device)
        x = torch.zeros(1, int(wc["IN_CHANNELS"]), *tuple(wc["VIT_TARGET"]), device=device)
        with torch.no_grad():
            twin(x)
        del x
    finally:
        handle.remove()
    del twin
    return calls["n"], matched, own, shape_bad


def _negative_control_seg(torch, net, wc, api):
    """CHECK 5 for t2/t4 -- the COUNTER-LIVENESS demonstration. NOT a defect-mode control.

    See _negative_control_note(): no headless seg net can be constructed, because
    gardening_tools' Primus.encode calls self.eva(x) unconditionally and primus_m() has no
    late_fusion argument. So this hooks net.eva and forwards net.encoder(x) ALONE -- the patch
    embedding only -- and requires exactly 0 calls. It proves the counter is not stuck at a
    positive value; it does NOT prove a headless seg net would be caught, and the record says so
    in negative_control_honest_note.
    """
    calls = {"n": 0}

    def _hook(_module, _inputs, _output):
        calls["n"] += 1

    handle = net.eva.register_forward_hook(_hook)
    try:
        device = api["device"]
        net = net.to(device)
        x = torch.zeros(1, int(wc["IN_CHANNELS"]), *tuple(wc["VIT_TARGET"]), device=device)
        with torch.no_grad():
            net.encoder(x)
        del x
    finally:
        handle.remove()
    return calls["n"]


def measure(args, log):
    """Do all the IO and all the torch. Returns the observation dict evaluate() grades."""
    sys.path.insert(0, "/app")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    with open(args.spec, encoding="utf-8") as handle:
        spec = json.load(handle)
    spec_sha = _sha256(args.spec)

    wrapper_by_task = {t: (spec.get(t) or {}).get("wrapper") for t in TASKS}
    try:
        import predict as wrapper                       # the SHIPPED /app/predict.py
    except ModuleNotFoundError as exc:
        if exc.name != "predict":
            raise                                       # a missing timm must NOT be masked
        module_name = str(wrapper_by_task.get(args.task) or "").replace(".py", "")
        if not module_name:
            raise
        wrapper = __import__(module_name)                # repo-checkout fallback

    import torch
    from predict_base import clsreg_logits, seg_predict_mask, _device
    from asparagus.modules.networks.primus import primus_m_clsreg

    wc = {
        "VIT_TARGET": [int(v) for v in wrapper.VIT_TARGET],
        "VIT_PATCH_EMBED_SIZE": int(wrapper.VIT_PATCH_EMBED_SIZE),
        "VIT_EXPECTED_TENSORS": int(wrapper.VIT_EXPECTED_TENSORS),
        "VIT_EXPECTED_TOKENS": int(wrapper.VIT_EXPECTED_TOKENS),
        "IN_CHANNELS": int(wrapper.IN_CHANNELS),
        "OUT_CHANNELS": int(wrapper.OUT_CHANNELS),
        "LATE_FUSION": wrapper.LATE_FUSION,
        "TARGET_SPACING": (None if wrapper.TARGET_SPACING is None
                           else [float(v) for v in wrapper.TARGET_SPACING]),
        "CKPT": str(wrapper.CKPT),
    }

    mode = "synthetic" if args.synthetic else "real"
    if mode == "synthetic":
        device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" \
            else args.device
        if device == "cuda" and not torch.cuda.is_available():
            log("FATAL p21_gate_t124 exit 2: --device cuda requested but "
                "torch.cuda.is_available() is False")
            sys.exit(EXIT_USAGE)
    else:
        # clsreg_logits / seg_predict_mask pick their own device via predict_base._device();
        # report it rather than pretend --device governs it, and refuse a disagreeing explicit
        # request out loud.
        device = _device()
        if args.device != "auto" and args.device != device:
            log("FATAL p21_gate_t124 exit 2: --device %s requested, but the real path runs "
                "through predict_base._device() == %r. This gate will not silently disagree "
                "with its own flag." % (args.device, device))
            sys.exit(EXIT_USAGE)

    tspec = spec.get(args.task) or {}
    inputs = {}
    for flag, _fn in (list(tspec.get("required_modalities") or [])
                      + list(tspec.get("optional_modalities") or [])):
        value = getattr(args, flag.lstrip("-").replace("-", "_"), None)
        if value:
            inputs[flag] = value
    stacked = [inputs[f] for f in (tspec.get("stacked_flags") or []) if f in inputs]

    api = {"clsreg_logits": clsreg_logits, "seg_predict_mask": seg_predict_mask,
           "device": device}

    obs = {
        "task": args.task,
        "spec": spec,
        "spec_path": args.spec,
        "spec_sha256": spec_sha,
        "wrapper_module": wrapper.__name__,
        "wrapper_file": getattr(wrapper, "__file__", None),
        "wrapper_constants": wc,
        "mode": mode,
        "no_ckpt": bool(args.no_ckpt),
        "negative_control_only": bool(args.negative_control_only),
        "device_requested": args.device,
        "device_effective": device,
        "inputs": inputs,
        "negative_control_kind": tspec.get("negative_control_kind"),
        "load_audit": None,
        "load_skipped_reason": None,
        "eva_hook_calls": None,
        "token_count": None,
        "forward_out_shape": None,
        "negative_control_calls": None,
        "negative_control_shape_bad": None,
        "negative_control_matched": None,
        "negative_control_own": None,
        "ckpt_sha256": None,
        "ckpt_size_bytes": None,
        "ckpt_epoch": None,
        "ckpt_global_step": None,
        "peak_gpu_mib": None,
        "late_fusion_observed": None,
    }

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # ---- build the net, and load it unless --no-ckpt ------------------------------------
    if args.no_ckpt:
        obs["load_skipped_reason"] = ("--no-ckpt: the net is constructed from scratch and NOTHING "
                                      "is loaded, so checks 3 and 6 have no observation to grade")
        if args.task == "t1":
            net = primus_m_clsreg(
                input_channels=wc["IN_CHANNELS"], output_channels=wc["OUT_CHANNELS"],
                patch_size=tuple(wc["VIT_TARGET"]),
                patch_embed_size=wc["VIT_PATCH_EMBED_SIZE"],
                dropout_rate=0.0, late_fusion=True)
        else:
            from asparagus.modules.networks.primus import primus_m
            net = primus_m(input_channels=wc["IN_CHANNELS"], output_channels=wc["OUT_CHANNELS"],
                           patch_size=tuple(wc["VIT_TARGET"]),
                           patch_embed_size=wc["VIT_PATCH_EMBED_SIZE"])
        net.eval()
    else:
        if not os.path.isfile(args.ckpt):
            log("FATAL p21_gate_t124 exit %d: the baked checkpoint %s does not exist"
                % (EXIT_LOAD, args.ckpt))
            obs["load_audit"] = None
            record = evaluate(obs)
            record["failure"] = "the baked checkpoint %s does not exist" % args.ckpt
            print(json.dumps(record, indent=2, sort_keys=True))
            sys.stdout.flush()
            sys.exit(EXIT_LOAD)
        obs["ckpt_sha256"] = _sha256(args.ckpt)
        obs["ckpt_size_bytes"] = os.path.getsize(args.ckpt)
        log("  baked %s  size=%d  sha256=%s"
            % (args.ckpt, obs["ckpt_size_bytes"], obs["ckpt_sha256"]))
        try:
            net = wrapper.load_primus_asserted(args.ckpt)
        except SystemExit as exc:
            log("FATAL p21_gate_t124 exit %d: the SHIPPED load_primus_asserted refused %s -- %s"
                % (EXIT_LOAD, args.ckpt, exc))
            record = evaluate(obs)
            record["failure"] = "load_primus_asserted refused %s: %s" % (args.ckpt, exc)
            print(json.dumps(record, indent=2, sort_keys=True))
            sys.stdout.flush()
            sys.exit(EXIT_LOAD)
        audit = dict((getattr(wrapper, "LOAD_AUDIT", {}) or {}).get(args.ckpt) or {})
        obs["load_audit"] = audit or None
        obs["ckpt_epoch"] = audit.get("epoch")
        obs["ckpt_global_step"] = audit.get("global_step")
        obs["late_fusion_observed"] = audit.get("late_fusion")

    # ---- check 5 first when it is the only thing asked for ------------------------------
    if args.negative_control_only:
        if args.task == "t1":
            (obs["negative_control_calls"], obs["negative_control_matched"],
             obs["negative_control_own"], obs["negative_control_shape_bad"]) = \
                _negative_control_t1(torch, primus_m_clsreg, args.ckpt, wc, api, args.no_ckpt)
        else:
            obs["negative_control_calls"] = _negative_control_seg(torch, net, wc, api)
        log("  check 5 (%s): the eva hook fired %r times on the control, required exactly 0"
            % (obs["negative_control_kind"], obs["negative_control_calls"]))
        return obs

    # ---- check 4: the positive control --------------------------------------------------
    if mode == "real" and not stacked:
        log("FATAL p21_gate_t124 exit 2: real-path mode needs the task's stacked modality flags "
            "%r; got %r" % (tspec.get("stacked_flags"), sorted(inputs)))
        sys.exit(EXIT_USAGE)
    (obs["eva_hook_calls"], obs["token_count"], obs["forward_out_shape"]) = \
        _positive_control_forward(torch, net, args.task, mode, stacked, wc, api)
    log("  check 4: eva fired %r times, token_count=%r, forward out shape %r"
        % (obs["eva_hook_calls"], obs["token_count"], obs["forward_out_shape"]))

    # ---- check 5: the negative control that makes check 4 a gate ------------------------
    if args.task == "t1":
        (obs["negative_control_calls"], obs["negative_control_matched"],
         obs["negative_control_own"], obs["negative_control_shape_bad"]) = \
            _negative_control_t1(torch, primus_m_clsreg, args.ckpt, wc, api, args.no_ckpt)
        log("  check 5 (defect_mode): the late_fusion=False twin's eva hook fired %r times "
            "(required 0) and it loaded matched=%r/%r with shape_bad=%r (required > 0 at 3 "
            "channels -- strict loading is NOT blind here, unlike at 1 channel)"
            % (obs["negative_control_calls"], obs["negative_control_matched"],
               obs["negative_control_own"], obs["negative_control_shape_bad"]))
    else:
        obs["negative_control_calls"] = _negative_control_seg(torch, net, wc, api)
        log("  check 5 (counter_liveness): net.encoder(x) alone fired the eva hook %r times "
            "(required 0). This is a counter-liveness demonstration, NOT a defect-mode control."
            % (obs["negative_control_calls"],))

    if device == "cuda":
        obs["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 2)
    del net
    if device == "cuda":
        torch.cuda.empty_cache()
    return obs


# ==================================================================================== selftest

def _good_observation(task):
    """A synthetic observation for `task` that must PASS. Every mutation below starts here."""
    spec = {
        "schema": SPEC_SCHEMA,
        "t1": {"target_size": [160, 160, 160], "n_state_dict_expected": 376,
               "expected_tokens": 8000, "in_channels": 3, "out_channels": 2,
               "late_fusion": True, "target_spacing": None,
               "negative_control_kind": "defect_mode",
               "required_modalities": [["--flair", "flair.nii.gz"], ["--adc", "adc.nii.gz"],
                                       ["--dwi", "dwi_b1000.nii.gz"]],
               "optional_modalities": [["--t2s", "t2s.nii.gz"], ["--swi", "swi.nii.gz"]],
               "stacked_flags": ["--flair", "--adc", "--dwi"]},
        "t2": {"target_size": [160, 160, 160], "n_state_dict_expected": 384,
               "expected_tokens": 8000, "in_channels": 2, "out_channels": 2,
               "late_fusion": None, "target_spacing": None,
               "negative_control_kind": "counter_liveness",
               "required_modalities": [["--flair", "flair.nii.gz"],
                                       ["--dwi", "dwi_b1000.nii.gz"]],
               "optional_modalities": [["--t2s", "t2s.nii.gz"], ["--swi", "swi.nii.gz"]],
               "stacked_flags": ["--flair", "--dwi"]},
        "t4": {"target_size": [160, 160, 160], "n_state_dict_expected": 384,
               "expected_tokens": 8000, "in_channels": 1, "out_channels": 3,
               "late_fusion": None, "target_spacing": [0.5, 0.5, 0.5],
               "negative_control_kind": "counter_liveness",
               "required_modalities": [["--t2", "t2w.nii.gz"]],
               "optional_modalities": [], "stacked_flags": ["--t2"]},
    }
    t = spec[task]
    n = t["n_state_dict_expected"]
    obs = {
        "task": task,
        "spec": spec,
        "spec_path": "/app/p21_t124_taskspec.json",
        "spec_sha256": hashlib.sha256(b"spec").hexdigest(),
        "wrapper_module": "predict",
        "wrapper_file": "/app/predict.py",
        "wrapper_constants": {
            "VIT_TARGET": [160, 160, 160],
            "VIT_PATCH_EMBED_SIZE": 8,
            "VIT_EXPECTED_TENSORS": n,
            "VIT_EXPECTED_TOKENS": 8000,
            "IN_CHANNELS": t["in_channels"],
            "OUT_CHANNELS": t["out_channels"],
            "LATE_FUSION": t["late_fusion"],
            "TARGET_SPACING": t["target_spacing"],
            "CKPT": DEFAULT_CKPT,
        },
        "mode": "synthetic",
        "no_ckpt": False,
        "negative_control_only": False,
        "device_requested": "auto",
        "device_effective": "cpu",
        "inputs": {},
        "negative_control_kind": t["negative_control_kind"],
        "load_audit": {"matched": n, "own": n, "shape_bad": 0, "n_ckpt_tensors": n,
                       "required": n, "late_fusion": t["late_fusion"],
                       "epoch": 26, "global_step": 6750},
        "load_skipped_reason": None,
        "eva_hook_calls": 1,
        "token_count": 8000,
        "forward_out_shape": [1, t["out_channels"]],
        "negative_control_calls": 0,
        "negative_control_shape_bad": (2 if task == "t1" else None),
        "negative_control_matched": (374 if task == "t1" else None),
        "negative_control_own": (n if task == "t1" else None),
        "ckpt_sha256": hashlib.sha256(b"a-finetuned-head").hexdigest(),
        "ckpt_size_bytes": 1_700_000_000,
        "ckpt_epoch": 26,
        "ckpt_global_step": 6750,
        "peak_gpu_mib": None,
        "late_fusion_observed": t["late_fusion"],
    }
    return obs


def selftest(quiet=False):
    """Grade synthetic observations. Proves each refusal code CAN fire, on a NAMED value."""
    results = []
    codes_demonstrated = {}
    messages = []
    probe_dir = tempfile.mkdtemp(prefix="p21gate_t124_selftest_")
    before = sorted(os.listdir(probe_dir))

    def check(name, ok):
        results.append((name, bool(ok)))
        if not quiet:
            print("  %-4s %s" % ("ok" if ok else "FAIL", name))

    def run(task, mutate=None):
        obs = copy.deepcopy(_good_observation(task))
        if mutate:
            mutate(obs)
        return evaluate(obs)

    def fires(code_name, task, mutate):
        rec = run(task, mutate)
        hit = (rec["checks"].get(code_name) == "REFUSE" and rec["verdict"] == "FAIL")
        if hit:
            codes_demonstrated.setdefault(EXIT_OF[code_name], set()).add(code_name)
            for msg in rec["problems"].get(code_name, []):
                messages.append(msg)
        return hit

    def exits(task, mutate, code):
        return run(task, mutate)["exit_code"] == code

    # ---- the good fixtures must PASS, or every refusal below proves nothing -------------
    for task in TASKS:
        base = run(task)
        check("s00_%s_good_fixture_PASSES_with_exit_0" % task,
              base["verdict"] == "PASS" and base["exit_code"] == EXIT_PASS)
        check("s01_%s_every_check_reads_ok_on_the_good_fixture" % task,
              all(v == "ok" for v in base["checks"].values()))
        check("s02_%s_records_its_own_negative_control_kind" % task,
              base["negative_control_kind"] == (_good_observation(task)["negative_control_kind"]))
    check("s03_the_two_negative_control_kinds_carry_DIFFERENT_honest_notes",
          _negative_control_note("t1", "defect_mode")
          != _negative_control_note("t2", "counter_liveness")
          and "NOT A DEFECT-MODE CONTROL" in _negative_control_note("t2", "counter_liveness"))

    # ---- 78 spec agreement --------------------------------------------------------------
    check("s10_78_fires_on_a_baked_channel_count_that_differs_from_the_spec",
          fires("1_spec_agreement", "t1",
                lambda o: o["wrapper_constants"].__setitem__("IN_CHANNELS", 1)))
    check("s11_78_fires_on_a_wrong_spec_schema",
          fires("1_spec_agreement", "t2", lambda o: o["spec"].__setitem__("schema", "nope/1")))
    check("s12_78_fires_when_a_counter_liveness_reading_is_labelled_defect_mode",
          fires("1_spec_agreement", "t2",
                lambda o: o.__setitem__("negative_control_kind", "defect_mode")))
    check("s13_78_fires_on_a_baked_tensor_count_that_differs_from_the_spec",
          fires("1_spec_agreement", "t4",
                lambda o: o["wrapper_constants"].__setitem__("VIT_EXPECTED_TENSORS", 376)))
    check("s14_78_fires_when_the_baked_CKPT_is_not_the_fixed_internal_path",
          fires("1_spec_agreement", "t1",
                lambda o: o["wrapper_constants"].__setitem__("CKPT", "/tmp/elsewhere.ckpt")))
    check("s15_78_fires_when_the_spec_names_a_flag_the_parser_cannot_accept",
          fires("1_spec_agreement", "t4",
                lambda o: o["spec"]["t4"].__setitem__("required_modalities",
                                                      [["--t2w", "t2w.nii.gz"]])))

    # ---- 72 geometry --------------------------------------------------------------------
    check("s20_72_fires_on_the_128_cube_that_eva_pos_embed_raises_at",
          fires("2_geometry", "t1",
                lambda o: o["wrapper_constants"].__setitem__("VIT_TARGET", [128, 128, 128])))
    check("s21_72_fires_when_t2_carries_a_conform_the_armB_trap",
          fires("2_geometry", "t2",
                lambda o: (o["wrapper_constants"].__setitem__("TARGET_SPACING", [1.0, 1.0, 1.0]),
                           o["spec"]["t2"].__setitem__("target_spacing", [1.0, 1.0, 1.0]))))
    check("s22_72_fires_when_t4_LOSES_its_0p5mm_conform",
          fires("2_geometry", "t4",
                lambda o: (o["wrapper_constants"].__setitem__("TARGET_SPACING", None),
                           o["spec"]["t4"].__setitem__("target_spacing", None))))
    check("s23_72_fires_on_a_token_count_that_disagrees_with_the_arithmetic",
          fires("2_geometry", "t2",
                lambda o: (o["wrapper_constants"].__setitem__("VIT_EXPECTED_TOKENS", 4096),
                           o["spec"]["t2"].__setitem__("expected_tokens", 4096))))
    check("s24_72_fires_on_a_patch_embed_size_that_does_not_divide_160",
          fires("2_geometry", "t4",
                lambda o: o["wrapper_constants"].__setitem__("VIT_PATCH_EMBED_SIZE", 7)))

    # ---- 73 strict load ----------------------------------------------------------------
    check("s30_73_fires_when_the_load_is_partial",
          fires("3_strict_load", "t2",
                lambda o: o["load_audit"].__setitem__("matched", 300)))
    check("s31_73_fires_on_any_shape_mismatch",
          fires("3_strict_load", "t4", lambda o: o["load_audit"].__setitem__("shape_bad", 2)))
    check("s32_73_fires_when_the_net_has_the_wrong_tensor_count",
          fires("3_strict_load", "t1",
                lambda o: (o["load_audit"].__setitem__("own", 384),
                           o["load_audit"].__setitem__("matched", 384))))
    check("s33_73_fires_when_the_wrapper_recorded_no_LOAD_AUDIT_at_all",
          fires("3_strict_load", "t1", lambda o: o.__setitem__("load_audit", None)))
    check("s34_no_ckpt_SKIPS_checks_3_and_6_with_a_recorded_reason_and_still_passes",
          (lambda r: r["verdict"] == "PASS"
                     and r["checks"]["3_strict_load"] == "SKIPPED"
                     and r["checks"]["6_checkpoint_identity"] == "SKIPPED"
                     and bool(r["skipped_reasons"].get("3_strict_load")))(
              run("t2", lambda o: (o.__setitem__("no_ckpt", True),
                                   o.__setitem__("load_audit", None),
                                   o.__setitem__("ckpt_sha256", None),
                                   o.__setitem__("ckpt_epoch", None),
                                   o.__setitem__("ckpt_global_step", None),
                                   o.__setitem__("load_skipped_reason", "--no-ckpt")))))

    # ---- 74 the eva POSITIVE control ---------------------------------------------------
    check("s40_74_fires_when_the_eva_hook_never_fires_the_Phase6_headless_defect",
          fires("4_eva_positive_control", "t1", lambda o: o.__setitem__("eva_hook_calls", 0)))
    check("s41_74_fires_when_eva_runs_on_the_wrong_geometry",
          fires("4_eva_positive_control", "t4", lambda o: o.__setitem__("token_count", 4096)))
    check("s42_74_fires_when_the_call_count_is_absent_rather_than_zero",
          fires("4_eva_positive_control", "t2", lambda o: o.__setitem__("eva_hook_calls", None)))

    # ---- 75 the NEGATIVE control -------------------------------------------------------
    check("s50_75_fires_when_the_control_reads_nonzero_which_VOIDS_the_whole_gate",
          fires("5_eva_negative_control", "t2",
                lambda o: o.__setitem__("negative_control_calls", 1)))
    check("s51_75_fires_when_the_t1_defect_twin_is_shape_interchangeable_after_all",
          fires("5_eva_negative_control", "t1",
                lambda o: o.__setitem__("negative_control_shape_bad", 0)))
    check("s52_75_fires_on_an_unlabelled_negative_control_kind",
          fires("5_eva_negative_control", "t4",
                lambda o: (o.__setitem__("negative_control_kind", None),
                           o["spec"]["t4"].__setitem__("negative_control_kind", None))))
    check("s53_the_t1_shape_bad_reading_is_NOT_required_under_no_ckpt",
          run("t1", lambda o: (o.__setitem__("no_ckpt", True),
                               o.__setitem__("load_audit", None),
                               o.__setitem__("negative_control_shape_bad", None),
                               o.__setitem__("ckpt_sha256", None),
                               o.__setitem__("ckpt_epoch", None),
                               o.__setitem__("ckpt_global_step", None)))["verdict"] == "PASS")

    # ---- 77 checkpoint identity --------------------------------------------------------
    check("s60_77_fires_when_the_733044_PRETRAIN_stem_is_baked_where_the_head_belongs",
          fires("6_checkpoint_identity", "t1",
                lambda o: o.__setitem__("ckpt_sha256", PRIMUS_STEM_SHA256["733044"])))
    check("s61_77_fires_when_the_715576_PRETRAIN_stem_is_baked_where_the_head_belongs",
          fires("6_checkpoint_identity", "t4",
                lambda o: o.__setitem__("ckpt_sha256", PRIMUS_STEM_SHA256["715576"])))
    check("s62_77_fires_when_the_baked_checkpoint_carries_no_epoch",
          fires("6_checkpoint_identity", "t2", lambda o: o.__setitem__("ckpt_epoch", None)))
    check("s63_77_fires_when_the_baked_checkpoint_carries_no_global_step",
          fires("6_checkpoint_identity", "t2", lambda o: o.__setitem__("ckpt_global_step", None)))
    check("s64_77_fires_on_a_digest_that_is_not_64_hex",
          fires("6_checkpoint_identity", "t1", lambda o: o.__setitem__("ckpt_sha256", "short")))

    # ---- exit-code priority ------------------------------------------------------------
    check("s70_check_6_LEADS_the_exit_priority_over_a_simultaneous_check_3",
          exits("t1", lambda o: (o.__setitem__("ckpt_sha256", PRIMUS_STEM_SHA256["733044"]),
                                 o["load_audit"].__setitem__("shape_bad", 5)), EXIT_IDENTITY))
    check("s71_check_1_LEADS_over_a_simultaneous_check_4",
          exits("t2", lambda o: (o["wrapper_constants"].__setitem__("IN_CHANNELS", 9),
                                 o.__setitem__("eva_hook_calls", 0)), EXIT_SPEC))
    check("s72_a_lone_check_5_failure_exits_75_and_not_0",
          exits("t4", lambda o: o.__setitem__("negative_control_calls", 3), EXIT_NEG_CONTROL))

    # ---- the pinned literals themselves ------------------------------------------------
    check("s80_the_733044_stem_literal_is_the_recon_primus_pretrain_digest",
          PRIMUS_STEM_SHA256["733044"]
          == "3cdb48376e20f6097eb5a58df31ead06d6f5bef0684420a5a601983ededa7559")
    check("s81_the_715576_stem_literal_is_the_pred_primus_pretrain_digest",
          PRIMUS_STEM_SHA256["715576"]
          == "8e09c60a20e510fb7625a0a690b6d243a71da303c67501ae7761188734c8aa25")
    check("s82_the_forced_geometry_literals_are_160_cube_patch8_and_8000_tokens",
          EXPECTED_TARGET == (160, 160, 160) and EXPECTED_PATCH_EMBED == 8
          and EXPECTED_TOKENS == (160 // 8) ** 3 == 8000)
    check("s83_every_check_has_its_own_distinct_exit_code",
          len(set(EXIT_OF.values())) == len(CHECKS) == len(EXIT_PRIORITY))

    # ---- the refusal messages must be distinct, and grading must write nothing ----------
    check("s90_every_refusal_message_collected_above_is_distinct",
          len(set(messages)) == len(messages) and len(messages) > 0)
    after = sorted(os.listdir(probe_dir))
    check("s91_grading_wrote_no_file_evaluate_is_pure", before == after)
    try:
        os.rmdir(probe_dir)
    except OSError:
        pass

    n_codes = len(codes_demonstrated)
    n_ok = sum(1 for _, ok in results if ok)
    print("SELFTEST %d/%d assertions" % (n_ok, len(results)))
    print("selftest demonstrated %d refusal codes of %d (%s), over %d mutations, writing 0 files"
          % (n_codes, len(EXIT_OF), ", ".join(str(c) for c in sorted(codes_demonstrated)),
             len(messages)))
    if n_ok != len(results) or n_codes != len(EXIT_OF):
        for name, ok in results:
            if not ok:
                print("  FAILED: %s" % name)
        return EXIT_SELFTEST
    return EXIT_PASS


# ======================================================================================== main

def main(argv=None):
    started = time.time()
    parser = build_argparser()
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest(quiet=args.quiet)

    if not args.task:
        parser.error("--task is required unless --selftest is given")

    def log(message):
        print(message, file=sys.stderr)

    # The selftest ALWAYS runs before a real verdict: a gate whose own grading logic is broken
    # must not certify anything. Exit 79 says it computed NO verdict at all.
    rc = selftest(quiet=True)
    if rc != EXIT_PASS:
        log("FATAL p21_gate_t124 exit %d: this gate's own selftest FAILED, so it computed no "
            "verdict." % EXIT_SELFTEST)
        return EXIT_SELFTEST

    obs = measure(args, log)
    record = evaluate(obs)
    record["elapsed_s"] = round(time.time() - started, 3)
    record["failure"] = None
    if record["verdict"] != "PASS":
        flat = []
        for check in EXIT_PRIORITY:
            for msg in record["problems"].get(check, []):
                flat.append("%s: %s" % (check, msg))
                log("FATAL p21_gate_t124 exit %d -- %s: %s"
                    % (record["exit_code"], check, msg))
        record["failure"] = " | ".join(flat)
    print(json.dumps(record, indent=2, sort_keys=True))
    sys.stdout.flush()
    return record["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
