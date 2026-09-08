#!/usr/bin/env python3
"""
an earlier plan, M1 -- mirror TTA's per-case cost measured INSIDE an existing container, against the
hard 120 s/case budget, on the same node/GPU/subjects as a same-job re-measurement of the shipped
3-member ensemble container.

WHY. Phase 17's Layer 0 already measured mirror TTA at 97.02 s/case, but that figure is a
CLUSTER-PATH measurement (bare `python3` driving `t4_ensemble_screen.load_seg_logits`), not a
container one. `docs/t4_layer0_readout_20260810.md` says so in its own words: *"in-container
timing is unmeasured and is the test that would actually settle shippability"*. The CR-01
correction then flipped Layer 0 from NULL to CLEARS_BAR, making mirror TTA a live candidate for
the first time -- and putting it in direct competition with the already-shipped 3-member
ensemble, because only one of them fits inside 120 s/case. This script settles the cost half of
that competition.

WHAT THIS IS NOT.
  * NOT a build. This script NEVER creates an image, never writes into `$R/containers/`, and
    proves it did not: the repo's own G-invariant shape (`sha256sum $R/containers/*.sif
    $R/containers/canonical_sha256.txt` into a before file and an after file, then `diff`,
    required EMPTY) brackets every container invocation. ⚠️ `containers/canonical_sha256.txt`
    holds NO image hash -- it holds exactly one hash, the locked v3 stem's `model.ckpt` -- so it
    is used ONLY for the separate stem-provenance assertion, never for image invariance.
  * NOT an accuracy measurement. Nothing here scores DSC/NSD; that is M2's job
    (`cluster/t4_headtohead_screen.py`).
  * NOT a hidden-score forecast (D-17/SEED-004).

THE OVERLAY -- the mechanism that makes an in-container mirror measurement possible without a
build, and the two traps it has to avoid.

  (1) DERIVE FROM THE BAKED COPY, NEVER FROM HEAD. `task4_geo.sif` was built 2026-08-02, while
      commit `fce124e` modified `containers/predict_base.py` on 2026-08-04. An overlay derived
      from the HEAD working tree would make `single_nomirror` run the image's Aug-2 code and
      `single_mirror8` run HEAD-plus-mirror, so the measured delta would be mirror PLUS code
      drift -- exactly the cross-software-stack offset this repo's equivalence harnesses exist to
      prevent (memory: a bf16 ULP gap once faked three gate failures). So: extract the baked text
      with `apptainer exec <sif> cat /app/predict_base.py`, derive from THAT, and both arms
      differ by the mirror flag alone BY CONSTRUCTION.

  (2) THE ANCHOR IS THE FULL CALL-SITE LITERAL. The bare substring `overlap=0.5)` matches THREE
      sites in `containers/predict_base.py`, one of them prose inside a docstring (line 291). An
      overlay anchored on it would rewrite the docstring too and trip the exactly-2 assertion on
      EVERY run -- and because synthetic fixtures would never catch that, the failure would only
      surface after `sbatch`. The anchor used here is therefore the full literal
      `sliding_window_predict(data=x, patch_size=list(patch_size), overlap=0.5)`, which occurs
      exactly 2 times, and `--selftest` includes a NON-SYNTHETIC case that counts it in the REAL
      repo file so anchor drift fails on the Mac before any dispatch.

THREE INDEPENDENT PROOFS the mirrored code path actually ran (one of them structural):
  * the exactly-2-replacement assertion (raises on 0, 1 or >2), plus a diff-shape assertion that
    the derived text differs from the baked text ONLY by those two edits plus one marker line;
  * the literal token `MIRROR_PROBE_ACTIVE` present in every mirror run's stdout and ABSENT from
    every baseline run's;
  * a differing output-mask sha256 between `single_mirror8` and `single_nomirror` for the same
    subject. ⚠️ TWO hashes are recorded per row, not one: `output_sha256` (the .nii.gz FILE) and
    `output_mask_sha256` (the DECOMPRESSED uint8 voxel array's own bytes). Both must differ. The
    file hash alone would be a weak proof -- a gzip container can differ for reasons that have
    nothing to do with the voxels -- so the array hash is the one that actually carries the
    claim, and it is asserted independently. Of the three proofs this is still the weakest; the
    exactly-2-replacement assertion is structural and the stdout marker is direct.

`gardening_tools` inside the image is pinned to 0.3.4 (`containers/Apptainer.def`), whose
`BaseNet.sliding_window_predict(self, data, patch_size, overlap, mirror=False)` already
implements the full nnU-Net-style 8-way flip-average internally -- zero new augmentation code.
A pre-flight assertion confirms that `mirror` parameter exists INSIDE the image; if it ever does
not, the documented fallback is to implement the 8 flips in the overlay itself and record
`mirror_impl = "overlay_explicit_flips"` rather than `"gardening_tools_native"`.

USAGE.
  --selftest   pure stdlib, Mac-runnable, ZERO apptainer / GPU / torch / cluster. Proves the
               2-replacement assertion (raises on 0, 1 and 3 occurrences), the diff-shape
               assertion (raises when a fourth, unexpected line differs), the margin/verdict
               arithmetic against hand-computed values at 101.9 / 102.0 / 119.9 / 120.1 seconds
               (thresholds read from the LOCKED prereg, never re-typed here), the
               anchor-comparability arithmetic, and -- NON-SYNTHETICALLY -- that the anchor
               literal occurs exactly 2 times in the REAL `containers/predict_base.py`.
  (real run)   cluster compute node, inside the SLURM job
               (`cluster/slurm/t4_incontainer_mirror_timing.slurm`, partition `nvl` PINNED).
               Runs on the node, NOT inside a container, and shells out to `apptainer exec`.
"""
import argparse
import difflib
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import container_timing_harness as cth  # noqa: E402 -- TASK_RAW/EXT/BUDGET_SEC + resolve_inputs()'s
# own real-case discovery convention, reused rather than hand-rolled.

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)

FOMO_ROOT = os.environ.get("FOMO_ROOT", "/scratch/<cluster-user>/cliu238/fomo26")

# The LOCKED pre-registration this script reads its thresholds from -- never re-typed here
# (cluster/t4_m2_headtohead_prereg.json, committed BEFORE any of these numbers existed).
PREREG_PATH = os.path.join(_HERE, "t4_m2_headtohead_prereg.json")

# The timing precedent whose five subjects this run reuses so the numbers are directly
# comparable (worst_timing_sec = 93.05506587028503, budget_sec = 120.0).
PRECEDENT_PATH = os.path.join(_HERE, "task4_kfold3_equivalence_result.json")

# Stem-provenance constant (Phase-2 R4 invariant) -- the ONE hash containers/canonical_sha256.txt
# actually holds. It is the locked v3 stem's model.ckpt, NOT any image hash.
STEM_CANONICAL_SHA256 = "9919fb1e300e3afff17313821b72d14d4a9d41a18aadb32ae25a482ef1c8dab1"

# --- the overlay anchor. READ THE MODULE DOCSTRING BEFORE CHANGING EITHER OF THESE. ----------
ANCHOR = "sliding_window_predict(data=x, patch_size=list(patch_size), overlap=0.5)"
ANCHOR_MIRRORED = "sliding_window_predict(data=x, patch_size=list(patch_size), overlap=0.5, mirror=True)"
EXPECTED_REPLACEMENTS = 2
MARKER_TOKEN = "MIRROR_PROBE_ACTIVE"
MARKER_STMT = 'print("' + MARKER_TOKEN + ' mirror=True", flush=True)'
NOGRAD_LINE = "with torch.no_grad():"

CONFIGS = ("kfold3_anchor", "single_nomirror", "single_mirror8")


# =============================================================================================
# PURE helpers -- every one of these is exercised by --selftest with zero cluster/GPU/apptainer.
# =============================================================================================

def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_mask_array(path):
    """sha256 of the DECOMPRESSED voxel array's own bytes. Stronger than hashing the .nii.gz
    file: a gzip container can differ for reasons unrelated to the voxels, so a file-hash-only
    "the outputs differ" proof could pass for the wrong reason. nibabel is imported lazily so
    --selftest stays pure stdlib."""
    import nibabel as nib
    import numpy as np
    arr = np.asarray(nib.load(path).dataobj).astype("uint8")
    return hashlib.sha256(arr.tobytes(order="C")).hexdigest()


def count_anchor(text):
    return text.count(ANCHOR)


def derive_mirror_overlay(baked_text):
    """baked module text -> (derived_text, n_replacements).

    RAISES, naming both the expected and the actual count, if the anchor does not occur EXACTLY
    twice -- a silently-unapplied overlay would produce a fast, meaningless "mirror" number, and
    an over-applied one would rewrite a docstring. Also inserts exactly ONE marker line, placed
    immediately before the seg inference call's own `with torch.no_grad():` (so the marker fires
    on the cuda AND the non-cuda branch, not just one of them)."""
    n = count_anchor(baked_text)
    if n != EXPECTED_REPLACEMENTS:
        raise RuntimeError(
            f"derive_mirror_overlay: expected the anchor literal to occur exactly "
            f"{EXPECTED_REPLACEMENTS} times, found {n}. Anchor={ANCHOR!r}. A count of 0/1 means "
            f"the baked module drifted and the overlay would silently no-op (producing a fast, "
            f"meaningless 'mirror' timing); a count above {EXPECTED_REPLACEMENTS} means the "
            f"anchor is too loose and would rewrite unrelated text. Refusing to proceed."
        )

    lines = baked_text.splitlines()
    anchor_idx = next((i for i, ln in enumerate(lines) if ANCHOR in ln), None)
    if anchor_idx is None:
        raise RuntimeError("derive_mirror_overlay: anchor counted but no line contains it")

    j = anchor_idx
    while j >= 0 and lines[j].strip() != NOGRAD_LINE:
        j -= 1
    if j < 0:
        raise RuntimeError(
            f"derive_mirror_overlay: could not find the enclosing {NOGRAD_LINE!r} above the "
            f"first anchor line (index {anchor_idx}) -- refusing to guess where to place the "
            f"{MARKER_TOKEN} marker."
        )
    indent = lines[j][: len(lines[j]) - len(lines[j].lstrip())]

    out = []
    for i, ln in enumerate(lines):
        if i == j:
            out.append(indent + MARKER_STMT)
        out.append(ln.replace(ANCHOR, ANCHOR_MIRRORED) if ANCHOR in ln else ln)
    derived = "\n".join(out) + ("\n" if baked_text.endswith("\n") else "")
    return derived, n


def assert_overlay_diff(baked_text, derived_text):
    """RAISES unless the derived text differs from the baked text by EXACTLY: two changed lines
    (each differing from its baked counterpart solely by the inserted mirror kwarg) plus one
    added marker line. Returns a short human-readable summary string. `n=0` on the unified diff
    keeps the hunks to the changed lines alone."""
    diff = list(difflib.unified_diff(baked_text.splitlines(), derived_text.splitlines(),
                                     fromfile="baked", tofile="derived", lineterm="", n=0))
    removed = [ln[1:] for ln in diff if ln.startswith("-") and not ln.startswith("---")]
    added = [ln[1:] for ln in diff if ln.startswith("+") and not ln.startswith("+++")]

    marker_added = [ln for ln in added if MARKER_TOKEN in ln]
    other_added = [ln for ln in added if MARKER_TOKEN not in ln]

    problems = []
    if len(removed) != EXPECTED_REPLACEMENTS:
        problems.append(f"expected {EXPECTED_REPLACEMENTS} removed lines, got {len(removed)}")
    if len(marker_added) != 1:
        problems.append(f"expected exactly 1 added {MARKER_TOKEN} marker line, got {len(marker_added)}")
    if len(other_added) != EXPECTED_REPLACEMENTS:
        problems.append(f"expected {EXPECTED_REPLACEMENTS} non-marker added lines, got {len(other_added)}")
    if not problems:
        expect = sorted(ln.replace(ANCHOR, ANCHOR_MIRRORED) for ln in removed)
        if sorted(other_added) != expect:
            problems.append("a non-marker changed line differs from its baked counterpart by "
                            "something other than the inserted mirror kwarg")
    if problems:
        raise RuntimeError(
            "assert_overlay_diff: the derived overlay does NOT differ from the baked module by "
            "exactly the two mirror edits plus one marker line -- "
            + "; ".join(problems)
            + "\nOFFENDING DIFF:\n" + "\n".join(diff)
        )
    return (f"{len(removed)} line(s) changed (mirror kwarg inserted at the two "
            f"sliding_window_predict call sites) + 1 added line ({MARKER_TOKEN} marker); "
            f"no other difference from the baked module")


def _eval_condition(expr, ns):
    return bool(eval(expr, {"__builtins__": {}}, ns))  # noqa: S307 -- LOCKED, project-owned prereg only


def load_prereg(path=PREREG_PATH):
    with open(path) as f:
        prereg = json.load(f)
    if not prereg.get("locked"):
        raise RuntimeError(
            f"load_prereg: {path} is not locked (locked={prereg.get('locked')!r}) -- refusing to "
            f"read a threshold out of an unlocked pre-registration"
        )
    return prereg


def m1_verdict(worst_timing_sec_single_mirror8, m1_block):
    """Applies the LOCKED m1_timing.verdict_rules top-down. Every threshold lives in the prereg
    JSON; none is re-typed here. RAISES rather than returning a default if no rule matched (a
    verdict that could not be derived from the locked rule is never invented)."""
    if worst_timing_sec_single_mirror8 is None:
        raise RuntimeError("m1_verdict: worst_timing_sec_single_mirror8 is None -- refusing to "
                            "emit a verdict from a missing measurement")
    ns = {"worst_timing_sec_single_mirror8": float(worst_timing_sec_single_mirror8)}
    for rule in m1_block["verdict_rules"]:
        if _eval_condition(rule["condition"], ns):
            return rule["verdict"]
    raise RuntimeError(
        f"m1_verdict: no locked verdict rule matched worst_timing_sec_single_mirror8="
        f"{worst_timing_sec_single_mirror8!r} -- the locked rule set is not exhaustive; refusing "
        f"to fabricate a verdict."
    )


def margin_frac(seconds, budget_sec):
    """Fraction of the budget left unused. Positive == headroom, negative == over budget."""
    return (budget_sec - seconds) / budget_sec


def anchor_comparability(measured_sec, precedent_sec, tol_frac):
    """(delta_frac, 'COMPARABLE'|'DIVERGENT'). delta_frac is SIGNED relative deviation; the
    verdict uses its absolute value against the locked tolerance."""
    delta = (measured_sec - precedent_sec) / precedent_sec
    return delta, ("DIVERGENT" if abs(delta) > tol_frac else "COMPARABLE")


# =============================================================================================
# --selftest -- pure stdlib. NO apptainer, NO GPU, NO torch, NO cluster, NO network.
# =============================================================================================

_FAKE_BAKED = '''\
def seg_predict_mask(model, nifti_paths, patch_size=SEG_PATCH, target_spacing=None):
    """Docstring prose that mentions sliding_window_predict(patch=160, overlap=0.5) under bf16."""
    x = x.to(dev)
    with torch.no_grad():
        if dev == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model.sliding_window_predict(data=x, patch_size=list(patch_size), overlap=0.5)
        else:
            logits = model.sliding_window_predict(data=x, patch_size=list(patch_size), overlap=0.5)
    return logits
'''


def run_selftest():
    results = []

    def check(name, cond):
        results.append((name, bool(cond)))
        print(f"[selftest] {name}: {'PASS' if cond else 'FAIL'}")

    # ---------------------------------------------------------------------------------------
    # (a) the exactly-2 replacement assertion, on synthetic fixtures: 0, 1 and 3 occurrences
    #     must each RAISE; exactly 2 must succeed.
    # ---------------------------------------------------------------------------------------
    check("a synthetic baked fixture carries the anchor exactly twice (and the docstring's bare "
          "prose form is NOT counted)", count_anchor(_FAKE_BAKED) == 2)
    derived, n = derive_mirror_overlay(_FAKE_BAKED)
    check(f"a derive_mirror_overlay reports n_replacements == 2 (got {n})", n == 2)
    check("a the derived overlay contains the mirrored call literal twice and the bare anchor "
          "zero times", derived.count(ANCHOR_MIRRORED) == 2 and count_anchor(derived) == 0)

    for label, fixture in (
        ("0 occurrences", _FAKE_BAKED.replace(ANCHOR, "sliding_window_predict(data=x)")),
        ("1 occurrence", _FAKE_BAKED.replace(ANCHOR, "sliding_window_predict(data=x)", 1)),
        ("3 occurrences", _FAKE_BAKED + "\n" + " " * 8 + "logits = model." + ANCHOR + "\n"),
    ):
        raised = False
        try:
            derive_mirror_overlay(fixture)
        except RuntimeError as exc:
            raised = "exactly" in str(exc) and "Refusing" in str(exc)
        check(f"a derive_mirror_overlay RAISES on a fixture with {label} "
              f"(a silently-unapplied or over-applied overlay must never reach sbatch)", raised)

    # ---------------------------------------------------------------------------------------
    # (b) the diff-shape assertion: the honest overlay passes; a fourth, unexpected changed line
    #     must RAISE.
    # ---------------------------------------------------------------------------------------
    summary = assert_overlay_diff(_FAKE_BAKED, derived)
    check(f"b assert_overlay_diff accepts the honest overlay ({summary})", bool(summary))
    tampered = derived.replace('    x = x.to(dev)', '    x = x.to(dev)  # unexpected extra edit')
    raised = False
    try:
        assert_overlay_diff(_FAKE_BAKED, tampered)
    except RuntimeError as exc:
        raised = "does NOT differ from the baked module by exactly" in str(exc)
    check("b assert_overlay_diff RAISES when a fourth, unexpected line differs (an overlay that "
          "carries any change beyond the two mirror edits + the marker is not a mirror control)",
          raised)
    raised = False
    try:
        assert_overlay_diff(_FAKE_BAKED, _FAKE_BAKED.replace(ANCHOR, ANCHOR_MIRRORED))
    except RuntimeError as exc:
        raised = "marker line" in str(exc)
    check("b assert_overlay_diff RAISES when the marker line is missing (the stdout proof would "
          "silently never fire)", raised)

    # ---------------------------------------------------------------------------------------
    # (c) margin/verdict arithmetic at the four hand-computed boundary seconds -- thresholds
    #     read from the LOCKED prereg, never re-typed here.
    # ---------------------------------------------------------------------------------------
    prereg = load_prereg()
    m1 = prereg["m1_timing"]
    budget = m1["budget_sec"]
    check(f"c the locked prereg's budget_sec ({budget}) equals container_timing_harness's own "
          f"BUDGET_SEC ({cth.BUDGET_SEC})", budget == cth.BUDGET_SEC)
    check("c the locked prereg's margin threshold is budget * (1 - 0.15) = 102.0",
          abs(m1["margin_threshold_sec"] - budget * (1.0 - m1["budget_margin_required_frac"])) < 1e-9)
    for secs, expect in ((101.9, "FITS_WITH_MARGIN"), (102.0, "FITS_WITH_MARGIN"),
                         (119.9, "FITS_NO_MARGIN"), (120.1, "OVER_BUDGET")):
        got = m1_verdict(secs, m1)
        check(f"c m1_verdict({secs}) == {expect} (got {got})", got == expect)
    check("c margin_frac(102.0, 120.0) == 0.15 exactly (hand: (120-102)/120)",
          abs(margin_frac(102.0, 120.0) - 0.15) < 1e-12)
    check("c margin_frac(120.1, 120.0) is NEGATIVE (over budget reads as negative headroom, "
          "never as a small positive)", margin_frac(120.1, 120.0) < 0)

    # ---------------------------------------------------------------------------------------
    # (d) anchor-comparability arithmetic against the locked 15% relative tolerance.
    # ---------------------------------------------------------------------------------------
    prec = m1["anchor_precedent_sec"]
    tol = m1["budget_margin_required_frac"]
    for measured, expect in ((prec, "COMPARABLE"),
                             (prec * 1.14, "COMPARABLE"),
                             (prec * 1.16, "DIVERGENT"),
                             (prec * 0.84, "DIVERGENT")):
        delta, verd = anchor_comparability(measured, prec, tol)
        check(f"d anchor_comparability({measured:.4f} vs {prec:.4f}) == {expect} "
              f"(delta_frac={delta:+.4f}, tol={tol})", verd == expect)

    # ---------------------------------------------------------------------------------------
    # (e) NON-SYNTHETIC -- open the REAL repo file and count the anchor. Synthetic fixtures are
    #     exactly what let the 3-match anchor bug reach sbatch once; this case fails LOUDLY on
    #     the Mac, before any dispatch, if containers/predict_base.py ever drifts.
    # ---------------------------------------------------------------------------------------
    real_path = os.path.join(_REPO, "containers", "predict_base.py")
    if not os.path.isfile(real_path):
        print(f"[selftest] WARNING: the real {real_path} is ABSENT -- the non-synthetic anchor "
              f"case is SKIPPED. This is only acceptable when the repo file is genuinely not "
              f"present (e.g. a deployed cluster copy of cluster/ alone); it is NEVER a silent "
              f"pass.", file=sys.stderr)
        check("e (SKIPPED, file absent -- warned loudly above) real containers/predict_base.py "
              "anchor count", True)
    else:
        real_text = open(real_path).read()
        real_n = count_anchor(real_text)
        bare_n = len(re.findall(re.escape("overlap=0.5" + ")"), real_text))
        check(f"e NON-SYNTHETIC: the anchor literal occurs exactly 2 times in the REAL "
              f"containers/predict_base.py (got {real_n})", real_n == 2)
        check(f"e NON-SYNTHETIC: the bare short substring occurs 3 times in that same real file "
              f"(got {bare_n}) -- which is precisely why it is NOT the anchor", bare_n == 3)
        real_derived, real_reps = derive_mirror_overlay(real_text)
        real_summary = assert_overlay_diff(real_text, real_derived)
        check(f"e NON-SYNTHETIC: deriving the overlay from the REAL file yields exactly 2 "
              f"replacements and passes the diff-shape assertion ({real_summary})",
              real_reps == 2)

    ok_all = all(passed for _, passed in results)
    print("SELFTEST OK" if ok_all else "SELFTEST FAILED")
    return ok_all


# =============================================================================================
# Real run -- compute node, OUTSIDE any container, shelling out to `apptainer exec`.
# =============================================================================================

def _run(cmd, timeout=600, env=None, shell=False):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env,
                          shell=shell)


def _require(proc, what):
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-12:])
        raise RuntimeError(f"{what}: exit={proc.returncode}\n{tail}")
    return proc.stdout


def sif_hash_snapshot(out_path):
    """This repo's own G-invariant shape (build_t1_ensD.slurm:62/202, build_geo_fix.slurm:36/172,
    t3_probe_band.slurm:111/160): hash every shipped image plus canonical_sha256.txt into a file
    so a before/after `diff` can prove byte-identity."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cmd = f"sha256sum {FOMO_ROOT}/containers/*.sif {FOMO_ROOT}/containers/canonical_sha256.txt > {out_path}"
    _require(_run(cmd, shell=True), f"sif_hash_snapshot -> {out_path}")
    return out_path


def stem_canonical_ok():
    path = os.path.join(FOMO_ROOT, "containers", "canonical_sha256.txt")
    hashes = [ln.strip() for ln in open(path) if ln.strip() and not ln.strip().startswith("#")]
    if len(hashes) != 1:
        raise RuntimeError(
            f"stem_canonical_ok: expected exactly ONE non-comment hash line in {path}, got "
            f"{len(hashes)}: {hashes!r}"
        )
    return hashes[0] == STEM_CANONICAL_SHA256, hashes[0]


def apptainer_exec(sif, argv, binds, timeout=600, extra_env=None):
    env = dict(os.environ)
    env["APPTAINERENV_PYTHONDONTWRITEBYTECODE"] = "1"
    env["SINGULARITYENV_PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_env:
        env.update(extra_env)
    cmd = ["apptainer", "exec", "--nv"]
    for b in binds:
        cmd += ["--bind", b]
    cmd += [sif] + list(argv)
    return cmd, _run(cmd, timeout=timeout, env=env)


def extract_baked_module(sif):
    cmd, proc = apptainer_exec(sif, ["cat", "/app/predict_base.py"],
                               [f"{FOMO_ROOT}:{FOMO_ROOT}"], timeout=600)
    _require(proc, f"extract_baked_module ({' '.join(cmd)})")
    text = proc.stdout
    if ANCHOR not in text:
        raise RuntimeError(
            "extract_baked_module: `apptainer exec <sif> cat /app/predict_base.py` returned "
            "text that does not contain the anchor at all -- refusing to derive an overlay from "
            "an unrecognized baked module."
        )
    return text


def probe_mirror_kwarg(sif):
    """Pre-flight (i): the container's OWN gardening_tools must expose a `mirror` parameter on
    sliding_window_predict. Walks the installed package rather than hardcoding a module path."""
    probe = (
        "import inspect, importlib, pkgutil, gardening_tools\n"
        "found=[]\n"
        "for m in pkgutil.walk_packages(gardening_tools.__path__, gardening_tools.__name__+'.'):\n"
        "    try: mod=importlib.import_module(m.name)\n"
        "    except Exception: continue\n"
        "    for nm,obj in vars(mod).items():\n"
        "        if inspect.isclass(obj) and 'sliding_window_predict' in getattr(obj,'__dict__',{}):\n"
        "            found.append((m.name,nm,str(inspect.signature(obj.sliding_window_predict))))\n"
        "print('SWP_SIGNATURES=' + repr(found))\n"
    )
    cmd, proc = apptainer_exec(sif, ["python", "-c", probe], [f"{FOMO_ROOT}:{FOMO_ROOT}"],
                               timeout=600)
    _require(proc, f"probe_mirror_kwarg ({' '.join(cmd[:6])} ...)")
    line = next((l for l in proc.stdout.splitlines() if l.startswith("SWP_SIGNATURES=")), "")
    sigs = line[len("SWP_SIGNATURES="):]
    if not sigs or "mirror" not in sigs:
        raise RuntimeError(
            "probe_mirror_kwarg: the container's own gardening_tools does NOT expose a `mirror` "
            f"parameter on sliding_window_predict (signatures seen: {sigs!r}). STOP and report. "
            "The documented fallback is to implement the 8 flip/average passes inside the "
            "derived overlay itself and record mirror_impl='overlay_explicit_flips' -- do NOT "
            "silently proceed with a native-mirror assumption."
        )
    return sigs


def t2_path_for(sid):
    """The subject's T2 input, resolved through container_timing_harness's OWN real-case
    discovery convention (TASK_RAW/Task_4/Task_4/preprocessed/<sid>/ses*/t2w.nii.gz) rather than
    a hand-rolled path scheme. `resolve_inputs(4)`'s own answer is asserted to live under the
    same root, so a convention change upstream fails here instead of silently diverging."""
    base = os.path.join(cth.TASK_RAW, "Task_4", "Task_4", "preprocessed")
    ref_args, ref_source = cth.resolve_inputs(4)
    if ref_source != "real" or ref_args[0] != "--t2" or not ref_args[1].startswith(base):
        raise RuntimeError(
            f"t2_path_for: container_timing_harness.resolve_inputs(4) returned "
            f"{ref_args!r} (source={ref_source!r}), which does not match the expected real-case "
            f"convention rooted at {base!r} -- refusing to hand-roll a substitute path scheme."
        )
    cands = sorted(glob.glob(os.path.join(base, sid, "ses*", "t2w.nii.gz")))
    if not cands:
        raise FileNotFoundError(f"t2_path_for: no t2w.nii.gz for {sid} under {base}/{sid}/ses*/")
    return cands[0]


def run_real(args):
    t0 = time.time()
    prereg = load_prereg(args.prereg)
    m1 = prereg["m1_timing"]
    budget_sec = float(m1["budget_sec"])
    precedent_sec = float(m1["anchor_precedent_sec"])
    tol_frac = float(m1["budget_margin_required_frac"])

    with open(args.precedent) as f:
        precedent_doc = json.load(f)
    subjects = list(precedent_doc["subjects"])
    if float(precedent_doc["worst_timing_sec"]) != precedent_sec:
        raise RuntimeError(
            f"run_real: the precedent file's worst_timing_sec "
            f"({precedent_doc['worst_timing_sec']!r}) disagrees with the locked prereg's "
            f"anchor_precedent_sec ({precedent_sec!r}) -- refusing to measure against an "
            f"ambiguous anchor."
        )
    print(f"subjects (from {args.precedent}): {subjects}", flush=True)

    sif_paths = {
        "kfold3_anchor": os.path.join(FOMO_ROOT, "t4kfold3_build", "task4_kfold3.sif"),
        "single_nomirror": os.path.join(FOMO_ROOT, "geo_build", "task4_geo.sif"),
        "single_mirror8": os.path.join(FOMO_ROOT, "geo_build", "task4_geo.sif"),
    }
    for cfg, p in sif_paths.items():
        if not os.path.isfile(p):
            raise FileNotFoundError(f"run_real: config {cfg!r} image missing: {p}")
    sif_sha256 = {p: sha256_file(p) for p in sorted(set(sif_paths.values()))}
    for p, h in sif_sha256.items():
        print(f"  image {p}  sha256={h}", flush=True)

    # ---- pre-flight (ii): D-20 shipped-artifact invariance, BEFORE any container runs --------
    logs_dir = os.path.join(FOMO_ROOT, "logs")
    sif_before = sif_hash_snapshot(os.path.join(logs_dir, f"sif_before_{args.tag}.txt"))
    stem_ok, stem_seen = stem_canonical_ok()
    if not stem_ok:
        raise RuntimeError(
            f"run_real: containers/canonical_sha256.txt's single hash is {stem_seen!r}, expected "
            f"the locked v3 stem model.ckpt {STEM_CANONICAL_SHA256!r} (Phase-2 R4 invariant)."
        )
    print(f"stem-provenance assertion OK ({stem_seen})", flush=True)

    # ---- STEP 1: extract the container's OWN baked module -----------------------------------
    baked_text = extract_baked_module(sif_paths["single_mirror8"])
    baked_sha = sha256_text(baked_text)
    head_path = os.path.join(FOMO_ROOT, "containers", "predict_base.py")
    head_sha = sha256_file(head_path) if os.path.isfile(head_path) else None
    baked_differs_from_head = (head_sha is not None and head_sha != baked_sha)
    print(f"predict_base baked sha256 = {baked_sha}", flush=True)
    print(f"predict_base HEAD  sha256 = {head_sha}  (differs={baked_differs_from_head})", flush=True)

    # ---- pre-flight (i): the container's own gardening_tools exposes `mirror` ----------------
    swp_sigs = probe_mirror_kwarg(sif_paths["single_mirror8"])
    mirror_impl = "gardening_tools_native"
    print(f"mirror kwarg preflight OK -- {swp_sigs}", flush=True)

    # ---- STEP 2: derive the overlay FROM THE BAKED TEXT, assert its shape, write it ----------
    derived_text, n_replacements = derive_mirror_overlay(baked_text)
    overlay_diff_summary = assert_overlay_diff(baked_text, derived_text)
    overlay_dir = os.path.join(FOMO_ROOT, "t4_mirror_probe")
    os.makedirs(overlay_dir, exist_ok=True)
    overlay_path = os.path.join(overlay_dir, "predict_base_mirror.py")
    with open(overlay_path, "w") as f:
        f.write(derived_text)
    derived_sha = sha256_text(derived_text)
    print(f"overlay written to {overlay_path}  sha256={derived_sha}\n  {overlay_diff_summary}",
          flush=True)

    out_root = os.path.join(FOMO_ROOT, "t4_mirror_probe", f"outputs_{args.tag}")
    os.makedirs(out_root, exist_ok=True)

    def invoke(cfg, sid, timed=True):
        t2 = t2_path_for(sid)
        ses_dir = os.path.dirname(t2)
        out_dir = os.path.join(out_root, cfg, sid)
        os.makedirs(out_dir, exist_ok=True)
        out_name = f"{sid}{cth.EXT[4]}"
        binds = [f"{FOMO_ROOT}:{FOMO_ROOT}", f"{ses_dir}:/input:ro", f"{out_dir}:/output"]
        if cfg == "single_mirror8":
            binds.append(f"{overlay_path}:/app/predict_base.py:ro")
        argv = ["python", "/app/predict.py",
                "--t2", f"/input/{os.path.basename(t2)}",
                "--output", f"/output/{out_name}"]
        env = dict(os.environ)
        env["APPTAINERENV_PYTHONDONTWRITEBYTECODE"] = "1"
        env["SINGULARITYENV_PYTHONDONTWRITEBYTECODE"] = "1"
        cmd = ["apptainer", "exec", "--nv"]
        for b in binds:
            cmd += ["--bind", b]
        cmd += [sif_paths[cfg]] + argv
        print(f"[{cfg}/{sid}] $ {' '.join(cmd)}", flush=True)
        t_start = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
        seconds = time.perf_counter() - t_start
        if proc.returncode != 0:
            tail = "\n".join((proc.stderr or "").strip().splitlines()[-15:])
            raise RuntimeError(f"invoke({cfg},{sid}): exit={proc.returncode}\n{tail}")
        out_file = os.path.join(out_dir, out_name)
        if not os.path.isfile(out_file):
            raise RuntimeError(f"invoke({cfg},{sid}): rc=0 but no output at {out_file}")
        marker_seen = MARKER_TOKEN in (proc.stdout or "") or MARKER_TOKEN in (proc.stderr or "")
        row = {"sid": sid, "config": cfg, "seconds": seconds, "returncode": proc.returncode,
               "output_sha256": sha256_file(out_file),
               "output_mask_sha256": sha256_mask_array(out_file),
               "marker_seen": bool(marker_seen), "timed": bool(timed)}
        print(f"[{cfg}/{sid}] {seconds:.2f}s  marker_seen={marker_seen}  "
              f"out_sha256={row['output_sha256'][:16]}...  "
              f"mask_sha256={row['output_mask_sha256'][:16]}...", flush=True)
        return row

    # ---- WARM-UP (WR-04): one throwaway invocation, EXCLUDED from the result ----------------
    warmup = invoke("single_nomirror", subjects[0], timed=False)
    print(f"warm-up (EXCLUDED from the result): {warmup['seconds']:.2f}s", flush=True)

    rows = []
    for sid in subjects:
        for cfg in CONFIGS:
            rows.append(invoke(cfg, sid, timed=True))

    # ---- pre-flight (ii) closing half: the invariance diff --------------------------------
    sif_after = sif_hash_snapshot(os.path.join(logs_dir, f"sif_after_{args.tag}.txt"))
    diff_proc = _run(["diff", sif_before, sif_after], timeout=120)
    sif_invariant_diff_empty = (diff_proc.returncode == 0 and not diff_proc.stdout.strip())
    if not sif_invariant_diff_empty:
        raise RuntimeError(
            f"run_real: D-20 INVARIANCE FAILED -- diff {sif_before} {sif_after} is non-empty:\n"
            f"{diff_proc.stdout}"
        )
    print("D-20 invariance OK -- shipped .sif + canonical_sha256.txt byte-identical", flush=True)

    # ---- the two stdout/output proofs the overlay actually executed -------------------------
    for r in rows:
        if r["config"] == "single_mirror8" and not r["marker_seen"]:
            raise RuntimeError(f"run_real: {MARKER_TOKEN} ABSENT from a single_mirror8 run "
                                f"({r['sid']}) -- the overlay did not execute.")
        if r["config"] != "single_mirror8" and r["marker_seen"]:
            raise RuntimeError(f"run_real: {MARKER_TOKEN} PRESENT in a {r['config']} run "
                                f"({r['sid']}) -- the baseline is not a baseline.")
    by = {(r["config"], r["sid"]): r for r in rows}
    for sid in subjects:
        a, b = by[("single_mirror8", sid)], by[("single_nomirror", sid)]
        if a["output_sha256"] == b["output_sha256"]:
            raise RuntimeError(
                f"run_real: {sid}'s single_mirror8 output FILE sha256 is IDENTICAL to "
                f"single_nomirror's -- an 8-way flip average that changes nothing means the "
                f"overlay did not take effect."
            )
        if a["output_mask_sha256"] == b["output_mask_sha256"]:
            raise RuntimeError(
                f"run_real: {sid}'s single_mirror8 DECOMPRESSED mask array sha256 is IDENTICAL "
                f"to single_nomirror's. This is the load-bearing half of the check -- a file "
                f"hash can differ for gzip-container reasons alone, but identical voxels mean "
                f"the mirrored code path produced the same prediction, i.e. the overlay did not "
                f"take effect."
            )

    worst = {c: max(r["seconds"] for r in rows if r["config"] == c) for c in CONFIGS}
    mean = {c: sum(r["seconds"] for r in rows if r["config"] == c)
                 / len([r for r in rows if r["config"] == c]) for c in CONFIGS}
    margins = {c: margin_frac(worst[c], budget_sec) for c in CONFIGS}
    anchor_delta_frac, anchor_cmp = anchor_comparability(worst["kfold3_anchor"], precedent_sec,
                                                          tol_frac)
    verdict = m1_verdict(worst["single_mirror8"], m1)

    gpu = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
               timeout=120)
    gpu_name, gpu_mem = None, None
    if gpu.returncode == 0 and gpu.stdout.strip():
        first = gpu.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        gpu_name = parts[0]
        if len(parts) > 1:
            m = re.search(r"(\d+)", parts[1])
            gpu_mem = int(m.group(1)) if m else None
    ap_ver = _run(["apptainer", "--version"], timeout=120)

    doc = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase": "17", "plan": "17-07", "measurement": "M1",
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "hostname": os.uname().nodename,
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
        "gpu_name": gpu_name,
        "gpu_memory_total_mb": gpu_mem,
        "apptainer_version": (ap_ver.stdout or "").strip() or None,
        "sif_paths": sif_paths,
        "sif_sha256": sif_sha256,
        "predict_base_baked_sha256": baked_sha,
        "predict_base_head_sha256": head_sha,
        "baked_differs_from_head": baked_differs_from_head,
        "overlay_derived_from": "baked",
        "predict_base_mirror_sha256": derived_sha,
        "predict_base_mirror_path": overlay_path,
        "overlay_diff_summary": overlay_diff_summary,
        "n_replacements": n_replacements,
        "mirror_impl": mirror_impl,
        "sliding_window_predict_signatures": swp_sigs,
        "sif_invariant_diff_empty": sif_invariant_diff_empty,
        "sif_before_path": sif_before,
        "sif_after_path": sif_after,
        "stem_canonical_sha256_ok": stem_ok,
        "warmup_row_excluded": warmup,
        "subjects": subjects,
        "rows": rows,
        "worst_timing_sec_by_config": worst,
        "mean_timing_sec_by_config": mean,
        "budget_sec": budget_sec,
        "margin_frac_by_config": margins,
        "anchor_precedent_sec": precedent_sec,
        "anchor_delta_frac": anchor_delta_frac,
        "anchor_comparability": anchor_cmp,
        "verdict_m1": verdict,
        "prereg_path": os.path.abspath(args.prereg),
        "d17_caveat": (
            "COST measurement only, on 5 released subjects, inside existing images -- never a "
            "hidden-score forecast (D-17/SEED-004) and never an accuracy claim. The worst case "
            "here is the worst of five released cases; the hidden population's own case-size "
            "distribution has never been seen. FITS_NO_MARGIN alone does NOT authorize a hidden "
            "read (locked prereg, m1_timing.fits_no_margin_is_not_authorization)."
        ),
    }
    if anchor_cmp == "DIVERGENT":
        doc["ship_rule_evaluable"] = False
        doc["hardware_divergence_rule"] = m1["hardware_divergence_rule"]

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"\nwrote {out_path}", flush=True)
    print(f"verdict_m1={verdict}  anchor_comparability={anchor_cmp} "
          f"(delta_frac={anchor_delta_frac:+.4f})", flush=True)
    for c in CONFIGS:
        print(f"  {c:16s} worst={worst[c]:7.2f}s  mean={mean[c]:7.2f}s  "
              f"margin_frac={margins[c]:+.4f}", flush=True)
    print(f"total elapsed {time.time() - t0:.1f}s", flush=True)
    return 0


def build_argparser():
    ap = argparse.ArgumentParser(
        description="Plan 17-07 M1 -- in-container mirror-TTA per-case timing against the 120 "
                    "s/case budget, with a same-job re-measurement of the shipped 3-member "
                    "ensemble as the hardware anchor. Never creates an image."
    )
    ap.add_argument("--selftest", action="store_true",
                    help="Run local self-checks (pure stdlib; no apptainer/GPU/torch/cluster).")
    ap.add_argument("--out", default="cluster/t4_incontainer_mirror_timing_result.json",
                    help="Output JSON path.")
    ap.add_argument("--prereg", default=PREREG_PATH,
                    help="LOCKED cluster/t4_m2_headtohead_prereg.json -- every threshold is read "
                         "from here, never re-typed into this script.")
    ap.add_argument("--precedent", default=PRECEDENT_PATH,
                    help="cluster/task4_kfold3_equivalence_result.json -- supplies the five "
                         "subjects and the 93.055 s anchor precedent.")
    ap.add_argument("--tag", default=os.environ.get("SLURM_JOB_ID", "local"),
                    help="Suffix for the per-run scratch/log artifacts.")
    return ap


def main():
    args = build_argparser().parse_args()
    if args.selftest:
        return 0 if run_selftest() else 1
    return run_real(args)


if __name__ == "__main__":
    sys.exit(main())
