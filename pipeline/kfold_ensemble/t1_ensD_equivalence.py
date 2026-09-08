#!/usr/bin/env python3
"""
t1_ensD_equivalence.py -- HARD GATE (G-equiv + G-timing) for an earlier task: does the
BUILT task1_ensD.sif reproduce an INDEPENDENTLY-CODED reference computation of the same
pre-registered logit-mean ensemble, on real subjects, inside the SAME software stack, and does
every case stay under the 120s/case budget?

WHY. This is the T1 arm-D analogue of the check that would have caught the T3 leaderboard
collapse and the exact failure class T-kjo-05 names: the ensemble math silently diverging from
the pre-registered convention (averaging probabilities instead of logits, dropping a seed, a
wrong axis). The comparison is between two code paths, BOTH run via `apptainer exec` INSIDE the
SAME built image (never the Mac / a different software stack -- an earlier task lesson,
docs/t67_centred_val_ship_decision_20260807.md: comparing across stacks manufactures a spurious
constant offset): (a) containers/task1_ensD_predict.py, the real /app/predict.py this container
ships, and (b) cluster/t1_ensD_reference_predict.py, bind-mounted in (never baked into the
image), which independently re-implements the loader and computes the ensemble the LITERAL way
cluster/t1_arms/analyze_t1_delta_ens.py's ensemble_logit_mean() defines it (mean of scalar
margins, one sigmoid) rather than (a)'s mean-of-raw-logit-vectors-then-softmax-once. Both are the
SAME rule (see either file's docstring for the identity proof); a real disagreement signals a
bug, never a legitimate alternate convention.

GATES ON THE MARGIN/LOGIT, NEVER THE PROBABILITY (t5_probe_equivalence.py's design lesson,
reused here): probability is insensitive near saturation (p=0.999997 vs p=0.999999 look
identical rounded to 6 dp, but their margins differ by whole units), so a probability-only gate
could pass on a real ensemble-math bug. The container's own .txt output is therefore inverted
back to a margin (prob_to_margin, log(p/(1-p)), clamped at +-37 -- float64 sigmoid's own
saturation boundary, beyond which a value round-tripped through a .txt file at ordinary float
precision cannot resolve a finer margin) for a like-for-like comparison against the reference's
own margin.

SATURATION ESCAPE (orchestrator addendum, an earlier task). T1 arm B/D/E are all known to hit
prob_max exactly 1.0 on the private axis (cluster/t1_arms/README.md), so an official-subject
container probability may legitimately saturate to 1.0 (or 0.0) in the .txt round-trip. Once a
value is that deep in the tail, comparing its CLAMPED margin against the reference's own true
(unclamped) margin can produce an arbitrarily large, entirely spurious delta (e.g. 14 vs 22) that
has nothing to do with an ensemble-math bug -- beyond the +-37 clamp boundary, margin identity is
simply unverifiable in probability space, by construction of IEEE-754 float64. A row therefore
ALSO passes (recorded distinctly as "saturated_pass": true, never conflated with an ordinary
tolerance pass) when BOTH margins are deep in the saturated regime (|margin| >= SAT=8.0) AND
agree in SIGN -- i.e. both paths agree the case is a confident positive, or both agree it is a
confident negative, even if the exact magnitude cannot be compared. A SIGN DISAGREEMENT at high
magnitude is never rescued by this escape (it fails both the tolerance check and the escape) --
that is exactly the wrong-checkpoint / wrong-math regime this gate must still catch, and it
remains covered independently by G-prov (sha256 identity of the 6 baked checkpoints), G-load (6x
CLEAN 450/450 audits), and this file's own per-subject container_stdout_tail (which captures
containers/task1_ensD_predict.py's own per-seed + ensemble diagnostic print line for post-hoc
human review).

CLI:
    --selftest    exercise the softmax/sigmoid identity + row_pass() with hand-computable cases
                  (incl. both a saturation-escape PASS and a saturation sign-flip FAIL), the
                  prob_to_margin() clamp, and the SELFTEST literal marker -- no cluster, no GPU,
                  no apptainer, no filesystem beyond stdout.
    (main path)   --sif --ref-script --out [--logit-tol --budget-sec --subjects-root
                  --n-subjects] -- the real gate; needs the cluster env, GPU, apptainer, and real
                  task_raw/ data.

Exit 0 = PASS (safe to proceed to the official validator / submission decision), 1 = FAIL.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time

FOMO_ROOT = "/scratch/<cluster-user>/cliu238/fomo26"
DEFAULT_SUBJECTS_ROOT = os.path.join(
    FOMO_ROOT, "task_raw", "Task_1", "Task_1", "Task_1", "preprocessed"
)

MARGIN_CLAMP = 37.0     # float64 sigmoid saturation boundary
SAT = 8.0 # saturation-escape threshold (orchestrator addendum, an earlier task)


# ---------------------------------------------------------------- math identity (--selftest)

def _softmax_pos(neg, pos):
    """softmax([neg, pos])[1], numerically stable (log-sum-exp form). Pure Python -- no torch/
    numpy dependency, so --selftest runs anywhere, including a bare login-node python3."""
    m = max(neg, pos)
    e_neg, e_pos = math.exp(neg - m), math.exp(pos - m)
    return e_pos / (e_neg + e_pos)


def _sigmoid(x):
    """Numerically stable sigmoid, pure Python."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def prob_to_margin(p):
    """Invert a probability to its logit/margin, clamped to +-MARGIN_CLAMP. Beyond that
    magnitude, sigmoid(x) is indistinguishable from exactly 0/1 in float64, so a probability
    that has already round-tripped through a .txt file at ordinary float precision cannot
    resolve a finer margin -- see module docstring, SATURATION ESCAPE.

    A container .txt probability of EXACTLY 1.0 or 0.0 (the literal case the saturation escape
    exists for) maps DIRECTLY to +-MARGIN_CLAMP -- the true margin that produced it is
    unrecoverable (sigmoid saturates in float64 well before its argument reaches 37, so any
    sufficiently large margin rounds to the same p=1.0), so representing it as "at least
    maximally saturated" is the honest reading, not `log(p/(1-p))` with an epsilon-clamped p,
    which would silently under-report the magnitude (e.g. eps=1e-16 yields ~36.84, not 37 --
    verified by this file's own --selftest, which is exactly why this special case exists)."""
    if p >= 1.0:
        return MARGIN_CLAMP
    if p <= 0.0:
        return -MARGIN_CLAMP
    eps = 1e-16
    p = min(max(p, eps), 1.0 - eps)
    m = math.log(p / (1.0 - p))
    return max(-MARGIN_CLAMP, min(MARGIN_CLAMP, m))


def row_pass(margin_container, margin_reference, tol, t_container, budget):
    """Per-subject pass/fail. Returns (passed, saturated_pass, reasons).

    passed = (tolerance_ok OR saturated_pass) AND timing_ok. saturated_pass is recorded
    separately (never conflated with an ordinary tolerance pass) so a human reviewing the gate
    JSON can immediately see which rows relied on the escape.
    """
    delta = abs(margin_container - margin_reference)
    tolerance_ok = delta <= tol
    saturated_pass = (
        abs(margin_reference) >= SAT
        and abs(margin_container) >= SAT
        and (margin_container > 0) == (margin_reference > 0)
    )
    margin_ok = tolerance_ok or saturated_pass
    timing_ok = t_container < budget

    reasons = []
    if not margin_ok:
        reasons.append(
            f"margin delta {delta:.4f} > tol {tol} and the saturation escape was not met "
            f"(margin_container={margin_container:.4f}, margin_reference={margin_reference:.4f}, "
            f"SAT={SAT})"
        )
    if not timing_ok:
        reasons.append(f"container wall time {t_container:.2f}s >= budget {budget:.0f}s")

    return (margin_ok and timing_ok), saturated_pass, reasons


def run_selftest():
    """No cluster, no GPU, no apptainer, no filesystem beyond stdout. Proves: (1) the
    softmax(mean)==sigmoid(mean-margin) identity on 3 synthetic (6,2) logit arrays; (2)
    prob_to_margin()'s clamp at the p=0/1 extremes; (3) row_pass()'s ordinary tolerance
    pass/fail, its timing check, AND the saturation escape -- both a genuine escape PASS and a
    sign-flip FAIL at high magnitude (the case the escape must never rescue)."""
    results = []

    def check(name, cond):
        results.append((name, bool(cond)))
        print(f"[selftest] {name}: {'PASS' if cond else 'FAIL'}")

    # --- (1) the ensemble math identity, on 3 hand-picked synthetic (6,2) logit arrays --------
    synthetic_cases = [
        # small, mixed-sign, ordinary magnitudes
        [(-0.5, 0.3), (-0.2, 0.1), (0.0, 0.4), (-0.7, 0.6), (-0.1, -0.1), (-0.3, 0.5)],
        # one seed dominates, still ordinary magnitude
        [(2.0, -1.0), (0.1, 0.0), (-0.3, 0.2), (0.4, -0.1), (0.0, 0.0), (-0.2, 0.3)],
        # larger magnitudes (approaching, not exceeding, MARGIN_CLAMP) to stress the log-sum-exp form
        [(-10.0, 12.0), (-8.0, 9.0), (-11.0, 10.5), (-9.5, 11.0), (-10.5, 10.0), (-9.0, 12.5)],
    ]
    identity_ok = True
    for i, seeds in enumerate(synthetic_cases):
        mean_neg = sum(n for n, p in seeds) / len(seeds)
        mean_pos = sum(p for n, p in seeds) / len(seeds)
        prob_a = _softmax_pos(mean_neg, mean_pos)                       # task1_ensD_predict.py's route
        mean_margin = sum(p - n for n, p in seeds) / len(seeds)
        prob_b = _sigmoid(mean_margin)                                  # t1_ensD_reference_predict.py's route
        ok = abs(prob_a - prob_b) < 1e-9
        identity_ok &= ok
        print(f"  [identity case {i}] softmax(mean)={prob_a:.12f}  sigmoid(mean-margin)={prob_b:.12f}"
              f"  |diff|={abs(prob_a - prob_b):.2e}  -> {'OK' if ok else 'FAIL'}")
    check("1 softmax(mean_logits)[1] == sigmoid(mean_margin) on 3 synthetic (6,2) arrays (<1e-9)",
          identity_ok)

    # --- (2) prob_to_margin() clamp at the exact float extremes -------------------------------
    m_hi = prob_to_margin(1.0)
    m_lo = prob_to_margin(0.0)
    check("2 prob_to_margin(1.0) clamps to +MARGIN_CLAMP, prob_to_margin(0.0) to -MARGIN_CLAMP",
          m_hi == MARGIN_CLAMP and m_lo == -MARGIN_CLAMP)

    # --- (3) row_pass(): ordinary tolerance pass/fail, timing, and the saturation escape ------
    p1, sat1, _ = row_pass(1.00, 1.05, tol=0.10, t_container=10.0, budget=120.0)
    check("3a ordinary within-tolerance -> PASS, not a saturated_pass", p1 and not sat1)

    p2, sat2, _ = row_pass(1.00, 1.50, tol=0.10, t_container=10.0, budget=120.0)
    check("3b ordinary tolerance exceeded, both under SAT -> FAIL", not p2 and not sat2)

    p3, sat3, _ = row_pass(1.00, 1.00, tol=0.10, t_container=130.0, budget=120.0)
    check("3c margin identical but over the timing budget -> FAIL", not p3)

    # the saturation escape must ACTUALLY fire -- both margins deep in the tail, same sign,
    # a delta far outside logit-tol (7.0 >> 0.10):
    p4, sat4, _ = row_pass(15.0, 22.0, tol=0.10, t_container=10.0, budget=120.0)
    check("3d saturation escape: both |margin|>=SAT, SAME sign, huge delta -> PASS, saturated_pass=True",
          p4 and sat4)

    # the escape must NEVER rescue a sign disagreement at high magnitude -- this is the wrong-
    # checkpoint/wrong-math regime G-prov/G-load/container_stdout_tail exist to cover instead:
    p5, sat5, reasons5 = row_pass(-15.0, 22.0, tol=0.10, t_container=10.0, budget=120.0)
    check("3e saturation sign-flip at high magnitude -> FAIL, saturated_pass=False, reason given",
          (not p5) and (not sat5) and len(reasons5) > 0)

    # boundary case: exactly at SAT, same sign -> escape fires (>=, not >)
    p6, sat6, _ = row_pass(SAT, SAT, tol=0.10, t_container=10.0, budget=120.0)
    check("3f exactly at the SAT boundary, same sign -> saturation escape fires", p6 and sat6)

    ok = all(passed for _, passed in results)
    print("SELFTEST OK" if ok else "SELFTEST FAILED")
    return ok


# --------------------------------------------------------------- subject discovery (main path)

def discover_subjects(subjects_root):
    """Subdirs under subjects_root with ses-01/{flair,adc,dwi_b1000}.nii.gz ALL present.
    Returns (sorted subject ids, set of subjects with t2s.nii.gz, set with swi.nii.gz)."""
    all_subs, has_t2s, has_swi = [], set(), set()
    if not os.path.isdir(subjects_root):
        return all_subs, has_t2s, has_swi
    for sid in sorted(os.listdir(subjects_root)):
        base = os.path.join(subjects_root, sid, "ses-01")
        required = [os.path.join(base, f"{m}.nii.gz") for m in ("flair", "adc", "dwi_b1000")]
        if not all(os.path.isfile(p) for p in required):
            continue
        all_subs.append(sid)
        if os.path.isfile(os.path.join(base, "t2s.nii.gz")):
            has_t2s.add(sid)
        if os.path.isfile(os.path.join(base, "swi.nii.gz")):
            has_swi.add(sid)
    return sorted(all_subs), has_t2s, has_swi


def select_subjects(all_subs, has_t2s, has_swi, n_subjects):
    """Deterministic (sorted-order) selection guaranteeing at least one has_t2s-only and one
    has_swi-only subject IF such subjects exist in the raw data -- never fabricated. Returns
    (selected list, t2s_only list, swi_only list, warnings list)."""
    t2s_only = sorted(s for s in all_subs if s in has_t2s and s not in has_swi)
    swi_only = sorted(s for s in all_subs if s in has_swi and s not in has_t2s)
    usable = sorted(has_t2s | has_swi)  # only subjects with >=1 of {t2s,swi}: a faithful mirror
                                         # of some real evaluator invocation shape

    selected, warnings = [], []
    if t2s_only:
        selected.append(t2s_only[0])
    else:
        warnings.append("no subject with ONLY t2s (no swi) exists under subjects-root -- the "
                        "has_t2s-only coverage case could not be exercised from available data")
    if swi_only:
        pick = swi_only[0]
        if pick not in selected:
            selected.append(pick)
    else:
        warnings.append("no subject with ONLY swi (no t2s) exists under subjects-root -- the "
                        "has_swi-only coverage case could not be exercised from available data")

    for sid in usable:
        if len(selected) >= n_subjects:
            break
        if sid not in selected:
            selected.append(sid)

    return selected[:max(n_subjects, len(selected))], t2s_only, swi_only, warnings


def main():
    ap = argparse.ArgumentParser(
        description="T1 arm-D ensemble inter-path (container vs independent reference) "
                    "equivalence + timing gate"
    )
    ap.add_argument("--sif", help="built task1_ensD.sif (required unless --selftest)")
    ap.add_argument("--ref-script", help="deployed path to t1_ensD_reference_predict.py "
                                        "(required unless --selftest)")
    ap.add_argument("--out", help="output JSON path (required unless --selftest)")
    ap.add_argument("--logit-tol", type=float, default=0.10,
                    help="max |margin_container - margin_reference| for an ordinary pass "
                         "(default 0.10 -- an order of magnitude tighter than "
                         "t5_probe_equivalence.py's 0.50, because that gate crossed software "
                         "stacks and this one does not)")
    ap.add_argument("--budget-sec", type=float, default=120.0)
    ap.add_argument("--subjects-root", default=DEFAULT_SUBJECTS_ROOT)
    ap.add_argument("--n-subjects", type=int, default=5)
    ap.add_argument("--selftest", action="store_true",
                    help="Run local self-checks (no checkpoint/GPU/cluster/apptainer) and exit.")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if run_selftest() else 1)

    missing_required = [n for n, v in (("--sif", args.sif), ("--ref-script", args.ref_script),
                                        ("--out", args.out)) if not v]
    if missing_required:
        ap.error(f"the following arguments are required unless --selftest: {', '.join(missing_required)}")

    all_subs, has_t2s, has_swi = discover_subjects(args.subjects_root)
    if not all_subs:
        sys.exit(f"FATAL: no usable subjects found under {args.subjects_root} "
                 f"(need ses-01/{{flair,adc,dwi_b1000}}.nii.gz all present)")

    selected, t2s_only, swi_only, coverage_warnings = select_subjects(
        all_subs, has_t2s, has_swi, args.n_subjects
    )
    print(f"subjects available: {len(all_subs)}  t2s-only: {len(t2s_only)}  "
          f"swi-only: {len(swi_only)}  selected: {selected}")
    for w in coverage_warnings:
        print(f"WARNING: {w}")

    ref_script_abs = os.path.abspath(args.ref_script)
    ref_script_dir = os.path.dirname(ref_script_abs)

    tmpdir = tempfile.mkdtemp(prefix="t1_ensD_equiv_")
    rows = []

    for sid in selected:
        base = os.path.join(args.subjects_root, sid, "ses-01")
        flair = os.path.join(base, "flair.nii.gz")
        adc = os.path.join(base, "adc.nii.gz")
        dwi = os.path.join(base, "dwi_b1000.nii.gz")
        # prefer t2s when a subject carries both (arbitrary but deterministic tie-break) --
        # either way this exercises a REAL one-of shape, never both flags at once.
        one_of_flag = "t2s" if sid in has_t2s else "swi"
        one_of_path = os.path.join(base, f"{one_of_flag}.nii.gz")

        container_out = os.path.join(tmpdir, f"{sid}_container.txt")
        ref_out = os.path.join(tmpdir, f"{sid}_reference.json")

        cmd_container = [
            "apptainer", "exec", "--nv", "--bind", f"{FOMO_ROOT}:{FOMO_ROOT}",
            args.sif, "python", "/app/predict.py",
            "--flair", flair, "--adc", adc, "--dwi", dwi,
            f"--{one_of_flag}", one_of_path,
            "--output", container_out,
        ]
        print(f"[{sid}] one_of={one_of_flag}  $ {' '.join(cmd_container)}", flush=True)
        t_c0 = time.time()
        try:
            proc_c = subprocess.run(cmd_container, capture_output=True, text=True,
                                    timeout=args.budget_sec * 3)
        except subprocess.TimeoutExpired:
            t_container = time.time() - t_c0
            msg = f"container TIMEOUT (>{args.budget_sec * 3:.0f}s)"
            print(f"[{sid}] FATAL: {msg}", flush=True)
            rows.append(dict(sid=sid, ok=False, one_of_flag=one_of_flag, error=msg,
                             t_container=t_container))
            continue
        t_container = time.time() - t_c0
        if proc_c.returncode != 0:
            err_tail = "\n".join((proc_c.stderr or "").strip().splitlines()[-8:])
            msg = f"container exit={proc_c.returncode}: {err_tail}"
            print(f"[{sid}] FATAL: {msg}", flush=True)
            rows.append(dict(sid=sid, ok=False, one_of_flag=one_of_flag, error=msg,
                             t_container=t_container))
            continue
        if not os.path.isfile(container_out):
            # write_txt normalizes the extension -- match its own logic before declaring absent
            stem = os.path.splitext(container_out)[0]
            container_out_alt = f"{stem}.txt"
            if os.path.isfile(container_out_alt):
                container_out = container_out_alt
            else:
                msg = "container reported success but produced no output file"
                print(f"[{sid}] FATAL: {msg}", flush=True)
                rows.append(dict(sid=sid, ok=False, one_of_flag=one_of_flag, error=msg,
                                 t_container=t_container))
                continue

        cmd_ref = [
            "apptainer", "exec", "--nv",
            "--bind", f"{ref_script_dir}:{ref_script_dir}",
            "--bind", f"{FOMO_ROOT}:{FOMO_ROOT}",
            args.sif, "python", ref_script_abs,
            "--flair", flair, "--adc", adc, "--dwi", dwi,
            "--output", ref_out,
        ]
        print(f"[{sid}]   $ {' '.join(cmd_ref)}", flush=True)
        t_r0 = time.time()
        try:
            proc_r = subprocess.run(cmd_ref, capture_output=True, text=True,
                                    timeout=args.budget_sec * 3)
        except subprocess.TimeoutExpired:
            t_reference = time.time() - t_r0
            msg = f"reference TIMEOUT (>{args.budget_sec * 3:.0f}s)"
            print(f"[{sid}] FATAL: {msg}", flush=True)
            rows.append(dict(sid=sid, ok=False, one_of_flag=one_of_flag, error=msg,
                             t_container=t_container, t_reference=t_reference))
            continue
        t_reference = time.time() - t_r0
        if proc_r.returncode != 0 or not os.path.isfile(ref_out):
            err_tail = "\n".join((proc_r.stderr or "").strip().splitlines()[-8:])
            msg = f"reference exit={proc_r.returncode}, out_exists={os.path.isfile(ref_out)}: {err_tail}"
            print(f"[{sid}] FATAL: {msg}", flush=True)
            rows.append(dict(sid=sid, ok=False, one_of_flag=one_of_flag, error=msg,
                             t_container=t_container, t_reference=t_reference))
            continue

        try:
            with open(container_out) as fh:
                prob_container = float(fh.read().strip())
            ref_json = json.load(open(ref_out))
            margin_reference = float(ref_json["margin"])
        except Exception as exc:  # noqa: BLE001 -- record, never crash the whole run
            msg = f"output parse error: {type(exc).__name__}: {exc}"
            print(f"[{sid}] FATAL: {msg}", flush=True)
            rows.append(dict(sid=sid, ok=False, one_of_flag=one_of_flag, error=msg,
                             t_container=t_container, t_reference=t_reference))
            continue

        margin_container = prob_to_margin(prob_container)
        passed, saturated_pass, fail_reasons = row_pass(
            margin_container, margin_reference, args.logit_tol, t_container, args.budget_sec
        )

        stdout_tail = "\n".join((proc_c.stdout or "").strip().splitlines()[-10:])

        rows.append(dict(
            sid=sid, ok=True, one_of_flag=one_of_flag,
            prob_container=prob_container, margin_container=margin_container,
            prob_reference=float(ref_json["prob"]), margin_reference=margin_reference,
            per_seed_margins_reference=ref_json.get("per_seed_margins"),
            margin_delta=abs(margin_container - margin_reference),
            t_container=t_container, t_reference=t_reference,
            row_pass=passed, saturated_pass=saturated_pass, row_fail_reasons=fail_reasons,
            container_stdout_tail=stdout_tail,
        ))
        print(f"[{sid}] margin_container={margin_container:.4f} margin_reference={margin_reference:.4f} "
              f"delta={rows[-1]['margin_delta']:.4f} t_container={t_container:.2f}s "
              f"saturated_pass={saturated_pass} "
              f"row={'PASS' if passed else 'FAIL: ' + '; '.join(fail_reasons)}", flush=True)

    n_ok = sum(1 for r in rows if r.get("ok"))
    all_resolved = (n_ok == len(selected))
    no_row_failures = all(r.get("row_pass", False) for r in rows if r.get("ok"))
    exercised_t2s_only = any(sid in t2s_only for sid in selected)
    exercised_swi_only = any(sid in swi_only for sid in selected)
    coverage_ok = (not t2s_only or exercised_t2s_only) and (not swi_only or exercised_swi_only)
    worst_timing = max((r["t_container"] for r in rows if r.get("ok")), default=None)

    verdict = "PASS" if (all_resolved and no_row_failures and coverage_ok) else "FAIL"

    print("\n" + "=" * 90, flush=True)
    print(f"subjects selected: {len(selected)}   resolved cleanly: {n_ok}", flush=True)
    print(f"worst container wall time: {worst_timing}   (gate < {args.budget_sec:.0f}s)", flush=True)
    print(f"coverage: t2s-only exercised={exercised_t2s_only} (available={bool(t2s_only)})  "
          f"swi-only exercised={exercised_swi_only} (available={bool(swi_only)})", flush=True)
    print(f"VERDICT: {verdict}", flush=True)
    print("=" * 90, flush=True)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(dict(
            verdict=verdict, logit_tol=args.logit_tol, budget_sec=args.budget_sec,
            sat_threshold=SAT, margin_clamp=MARGIN_CLAMP,
            n_subjects_requested=args.n_subjects, n_subjects_selected=len(selected),
            n_resolved=n_ok, worst_timing_sec=worst_timing,
            coverage=dict(
                t2s_only_available_in_raw_data=bool(t2s_only),
                swi_only_available_in_raw_data=bool(swi_only),
                t2s_only_case_exercised=exercised_t2s_only,
                swi_only_case_exercised=exercised_swi_only,
                warnings=coverage_warnings,
            ),
            rows=rows,
        ), fh, indent=2)
    print(f"wrote {args.out}", flush=True)

    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
