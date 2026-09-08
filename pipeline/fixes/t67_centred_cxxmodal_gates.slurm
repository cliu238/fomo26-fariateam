#!/bin/bash
#SBATCH --job-name=t67-cxxmodal-gates
#SBATCH --partition=a100,nvl,l40s,h100
#SBATCH --account=<cluster-user>
#SBATCH --exclude=n06,n07,n09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t67-cxxmodal-gates-%j.out
# =============================================================================
# t67_centred_cxxmodal_gates.slurm — an earlier plan, Task 2.
#
# ONE GPU job running, IN ORDER and stopping at the first failure:
#   1. G-stem      the baked /app/model.ckpt IS the 429236 stem (db5da774…f099e) and is
#                  NOT the v3 stem (9919fb1e…dab1); the baked /app/t67_centring_mean.json
#                  IS the cxxmodal constant and is NOT the v3 constant.
#   2. G-equiv     the container's emitted embedding equals an independent in-image raw
#                  (uncentred) forward of the SAME stem, minus the SAME baked constant.
#   3. G-timing    the real contract path (--input <file> --output <file>.npy) over >= 5
#                  released subjects INCLUDING the largest, worst wall time < 120 s/case,
#                  every output a finite 1-D 320-element array.
#   4. validator   the OFFICIAL fomo26/container-validator, --task task6_and_7 --no-gpu,
#                  run ONLY when 1-3 all passed.
#
# WHY G-equiv COMPARES THE CONTAINER AGAINST ITSELF, NOT AGAINST ANOTHER IMAGE
#   cluster/t67cond/equivalence_check.py's hard gate is
#       task6_centred.sif(x) == task6.sif(x) - baked_mean
#   i.e. the reference is a SECOND container carrying the same stem with NO centring. No such
#   image exists for the 429236 stem, and task6.sif carries the *v3* stem, so reusing it here
#   would compare two different encoders and the gate would be meaningless. Instead the
#   reference is produced INSIDE THE IMAGE UNDER TEST: /app/predict_base.py's embed() driven
#   directly, same /app/model.ckpt, same pinned PyTorch/CUDA stack, no centring. That is the
#   same isolation (exactly one intentional change) with a strictly stronger like-for-like
#   guarantee — both sides are the identical software stack by construction rather than by
#   assumption.
#
#   The documented bf16-ULP trap is why this matters: the FIRST version of the v3 gate compared
#   the container against the $R/fomo_env-generated emb/ cache and saw a constant 3.125e-02
#   max|delta| on EVERY subject — one bf16 ULP — which the UNMODIFIED shipped task6.sif
#   reproduced identically with zero centring involved. Gates must compare like software
#   stacks. The cache comparison is retained below as a REPORTING-ONLY cosine and is never
# gated on. Reference
#
# SIZING — backfill-friendly, revised at dispatch 2026-08-16. The first submission asked
# a100,nvl / 64G / 1:30 and the scheduler estimated a start ~24 h out ("Priority": fair-share
# is depleted and the six-seed T1 array sits ahead of it on the same two partitions). Under a
# depleted fair-share factor short jobs start via BACKFILL, not priority, so the ask was cut to
# four partitions / 32G / 1:00 and the pending job's Reason immediately went Priority -> None.
# l40s is safe here: the 429236 embedding pass (job 2064232) ran on an NVIDIA L40S, and this is
# the same single 160^3 forward. Measured need is ~25-30 min: 2x og_assert_methods_intact
# (~54 GB hashed each), a 1.1 GB stem extraction, 20 apptainer execs, the validator, and one
# 4.6 GB sif hash.
#
# EXIT CODES / RC DISCIPLINE
#   Every rc is captured directly from $? on the line after the command that produces it.
#   No `/usr/bin/time -v` (it does not exist on this cluster). No gate is piped through
#   grep/tee/head — a pipeline's status is the LAST command's and silently swallows failures
#   (job 2011346 printed a green light while the container never ran).
#   Verdicts are read from the measurement JSON by a separate assertion step whose own rc is
#   captured; a MISSING file or a MISSING key exits non-zero. Absence is never a pass.
#     99  dead GPU node / no GPU visible
#     79/78/77/76  open_build_guard.sh refusals (Methods lineup / collision / stem / v3 digest)
#      2  a required input is missing
#      1  a gate failed
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
PY=$R/fomo_env/bin/python

OPEN_ARM="${OPEN_ARM:-cxxmodal}"
OUT_DIR="${OUT_DIR:-$R/t67cond_cxxmodal/build}"
SIF_NAME="${SIF_NAME:-task6_centred_cxxmodal.sif}"
SIF="$OUT_DIR/$SIF_NAME"
MEAN_JSON="${MEAN_JSON:-$R/cluster_staging/t67_centring_mean_cxxmodal.json}"
V3_MEAN_JSON="${V3_MEAN_JSON:-$R/cluster_staging/t67_centring_mean.json}"
CXX_STEM_SHA="${CXX_STEM_SHA:-db5da774642187c6b61dfe3e5cf579f6c59a8044eb55e306abd3ea5a3d7f099e}"
V3_STEM_SHA="${V3_STEM_SHA:-9919fb1e300e3afff17313821b72d14d4a9d41a18aadb32ae25a482ef1c8dab1}"
TASK3_RAW="${TASK3_RAW:-$R/task_raw/Task_3/Task_3/Task_3/preprocessed}"
EMB_CACHE="${EMB_CACHE:-$R/t67cond/emb_cxxmodal/bf16}"
N_SUBJECTS="${N_SUBJECTS:-10}"
TOL_ABS="${TOL_ABS:-1e-3}"
TIMING_CAP="${TIMING_CAP:-120.0}"

MEAS_JSON=$OUT_DIR/t67_equiv_timing_cxxmodal.json
RESULT=$OUT_DIR/t67_gates_result.json
TMPD=$OUT_DIR/gatetmp
DRIVER=$OUT_DIR/t67_equiv_timing_cxxmodal.py
RAWPY=$OUT_DIR/raw_embed_incontainer.py

hostname; date -u
echo "OPEN_ARM=$OPEN_ARM  SIF=$SIF"

# --- dead-GPU node check FIRST -------------------------------------------------------
GPU_LIST=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>&1)
RC_GPU=$?
echo "GPUs: $GPU_LIST"
if [ "$RC_GPU" -ne 0 ] || [ -z "$GPU_LIST" ]; then
    echo "FATAL: dead GPU node — nvidia-smi rc=$RC_GPU, list='$GPU_LIST'" >&2
    exit 99
fi

module purge
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp
mkdir -p "$TMPD"

# --- required inputs ------------------------------------------------------------------
for f in "$SIF" "$MEAN_JSON" "$V3_MEAN_JSON"; do
    [ -s "$f" ] || { echo "FATAL: missing or empty required input: $f" >&2; exit 2; }
done
[ -d "$TASK3_RAW" ] || { echo "FATAL: missing Task_3 preprocessed root: $TASK3_RAW" >&2; exit 2; }
[ -d "$EMB_CACHE" ] || { echo "FATAL: missing cxxmodal embedding cache: $EMB_CACHE" >&2; exit 2; }

# --- Methods-lineup protection --------------------------------------------------------
GUARD=$R/cluster/open_track/open_build_guard.sh
[ -f "$GUARD" ] || { echo "FATAL: missing $GUARD — refusing to run unguarded" >&2; exit 79; }
# shellcheck source=/dev/null
source "$GUARD"
og_load_pins
og_verify_stem
og_assert_methods_intact before_gates

echo
echo "################################################################################"
echo "# 1. G-stem — what is actually BAKED into the image"
echo "################################################################################"
# 🚨 AN EMPTY VALUE MUST NEVER SATISFY A "MUST NOT EQUAL" TEST. Sibling an earlier plan ran an
# in-container probe on the DSAI LOGIN NODE, where `apptainer` is NOT on PATH, got an EMPTY
# string back, and the empty variable then compared "not equal" to the forbidden v3 digest —
# printing a PASS on a measurement that never happened. This job runs on a COMPUTE node (where
# apptainer exists) AND every digest is well-formedness-checked (64 lowercase hex) before it is
# allowed near any comparison. og__is_hex64 below is that check; it fails closed.
og__is_hex64() {
    case "${1:-}" in
        *[!0-9a-f]* | "") return 1 ;;
    esac
    [ "${#1}" -eq 64 ]
}
command -v apptainer >/dev/null 2>&1 || {
    echo "FATAL: apptainer is not on PATH on this host — an in-container probe here would" >&2
    echo "       return an empty string, and an empty string silently satisfies every" >&2
    echo "       'must not equal the v3 digest' test. Refusing to measure nothing." >&2
    exit 2
}

G_STEM_RC=0
apptainer exec "$SIF" cat /app/model.ckpt > "$TMPD/baked_model.ckpt"
RC_X=$?
if [ "$RC_X" -ne 0 ]; then
    echo "G-stem FAIL: could not read /app/model.ckpt from the image (rc=$RC_X)" >&2
    G_STEM_RC=1
fi
BAKED_STEM_SHA=""
BAKED_MEAN_SHA=""
if [ "$G_STEM_RC" -eq 0 ]; then
    if [ ! -s "$TMPD/baked_model.ckpt" ]; then
        echo "G-stem FAIL: extracted /app/model.ckpt is empty" >&2; G_STEM_RC=1
    fi
fi
if [ "$G_STEM_RC" -eq 0 ]; then
    BAKED_STEM_SHA=$(sha256sum "$TMPD/baked_model.ckpt" | awk '{print $1}')
    echo "baked /app/model.ckpt sha256 = ${BAKED_STEM_SHA:-<EMPTY>}  ($(stat -c%s "$TMPD/baked_model.ckpt") bytes)"
    echo "expected (429236)            = $CXX_STEM_SHA"
    echo "must NOT be (v3=89708)       = $V3_STEM_SHA"
    if ! og__is_hex64 "$BAKED_STEM_SHA"; then
        echo "G-stem FAIL: measured stem digest is not 64 lowercase hex — the measurement did" >&2
        echo "             not happen; refusing to compare an unmeasured value" >&2
        G_STEM_RC=1
    else
        if [ "$BAKED_STEM_SHA" != "$CXX_STEM_SHA" ]; then
            echo "G-stem FAIL: baked stem is NOT the 429236 stem" >&2; G_STEM_RC=1
        fi
        if [ "$BAKED_STEM_SHA" = "$V3_STEM_SHA" ]; then
            echo "G-stem FAIL: baked stem IS the v3 stem" >&2; G_STEM_RC=1
        fi
    fi
fi
if [ "$G_STEM_RC" -eq 0 ]; then
    apptainer exec "$SIF" cat /app/t67_centring_mean.json > "$TMPD/baked_mean.json"
    RC_X=$?
    if [ "$RC_X" -ne 0 ] || [ ! -s "$TMPD/baked_mean.json" ]; then
        echo "G-stem FAIL: could not read a non-empty /app/t67_centring_mean.json (rc=$RC_X)" >&2
        G_STEM_RC=1
    else
        BAKED_MEAN_SHA=$(sha256sum "$TMPD/baked_mean.json" | awk '{print $1}')
        CXX_MEAN_SHA=$(sha256sum "$MEAN_JSON" | awk '{print $1}')
        V3_MEAN_SHA=$(sha256sum "$V3_MEAN_JSON" | awk '{print $1}')
        echo "baked /app/t67_centring_mean.json sha256 = ${BAKED_MEAN_SHA:-<EMPTY>}"
        echo "cxxmodal constant sha256                 = ${CXX_MEAN_SHA:-<EMPTY>}"
        echo "v3 constant sha256 (must differ)         = ${V3_MEAN_SHA:-<EMPTY>}"
        if ! og__is_hex64 "$BAKED_MEAN_SHA" || ! og__is_hex64 "$CXX_MEAN_SHA" \
           || ! og__is_hex64 "$V3_MEAN_SHA"; then
            echo "G-stem FAIL: a centring-constant digest is not 64 lowercase hex — refusing to" >&2
            echo "             compare an unmeasured value" >&2
            G_STEM_RC=1
        else
            if [ "$BAKED_MEAN_SHA" != "$CXX_MEAN_SHA" ]; then
                echo "G-stem FAIL: baked centring constant is not the cxxmodal one" >&2; G_STEM_RC=1
            fi
            if [ "$BAKED_MEAN_SHA" = "$V3_MEAN_SHA" ]; then
                echo "G-stem FAIL: baked centring constant IS the v3 one" >&2; G_STEM_RC=1
            fi
            if [ "$CXX_MEAN_SHA" = "$V3_MEAN_SHA" ]; then
                echo "G-stem FAIL: the cxxmodal constant file IS byte-identical to the v3 one —" >&2
                echo "             the refit did not happen" >&2; G_STEM_RC=1
            fi
        fi
    fi
fi
# Redundant hard backstop on the same bytes, from the other direction. Only reached when the
# positive compares already passed, so it can only ever confirm them.
if [ "$G_STEM_RC" -eq 0 ]; then og_refuse_v3_digest "$TMPD/baked_model.ckpt"; fi
echo "G_STEM_RC=$G_STEM_RC"
rm -f "$TMPD/baked_model.ckpt"

# --- the in-image RAW (uncentred) reference path --------------------------------------
# Bound into the container at run time, never baked. It uses the image's OWN /app/predict_base.py
# and /app/model.ckpt, so both sides of G-equiv are the identical software stack.
cat > "$RAWPY" <<'RAWEOF'
import argparse
import sys

sys.path.insert(0, "/app")
import numpy as np
from predict_base import load_model, embed, EMB_TARGET, DEFAULT_CKPT

ap = argparse.ArgumentParser(description="RAW (uncentred) 320-d embedding, inside the image")
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--model_ckpt", default=DEFAULT_CKPT)
a = ap.parse_args()

model = load_model(a.model_ckpt, model_type="cls_reg", input_channels=1, output_channels=2)
emb = embed(model, [a.input], target_size=EMB_TARGET)
assert emb.ndim == 1 and emb.shape[0] == 320, "unexpected raw embedding shape %s" % (emb.shape,)
np.save(a.output, emb)
print("[raw] %s dim=%d -> %s" % (a.input, emb.shape[0], a.output))
RAWEOF

# --- the G-equiv + G-timing measurement driver ----------------------------------------
cat > "$DRIVER" <<'DRIVEREOF'
#!/usr/bin/env python3
"""G-equiv + G-timing for the T6+7 Open (cxxmodal) container.

G-equiv  : container(/app/predict.py) output == in-image RAW embed() output - baked mean.
           Both sides run `apptainer exec` on the SAME image, so the comparison is
           like-software-stacks by construction (the bf16-ULP trap that faked three
           failures on this container family came from comparing across stacks).
G-timing : the REAL contract path (--input <file> --output <file>.npy), wall-clock per
           case around the apptainer exec, >= 5 released subjects INCLUDING the largest.
           Never /usr/bin/time -v; never piped through grep.

Exit 0 iff BOTH gates pass; 95 otherwise. The verdicts also land in the JSON, which the
caller re-reads with its own rc — so a crash here can never read as a pass.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np


def cosine(a, b):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def apptainer_run(sif, binds, argv):
    cmd = ["apptainer", "exec", "--nv"]
    for b in binds:
        cmd += ["--bind", b]
    cmd += [sif] + argv
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sif", required=True)
    ap.add_argument("--raw-script", required=True)
    ap.add_argument("--mean", required=True)
    ap.add_argument("--task3-raw", required=True)
    ap.add_argument("--emb-cache", required=True)
    ap.add_argument("--tmpdir", required=True)
    ap.add_argument("--n-subjects", type=int, default=10)
    ap.add_argument("--tol-abs", type=float, default=1e-3)
    ap.add_argument("--timing-cap", type=float, default=120.0)
    ap.add_argument("--min-timing-cases", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mean = np.array(json.load(open(args.mean))["mean_vector"], dtype=np.float32)
    assert mean.shape == (320,), "baked mean has shape %s" % (mean.shape,)

    # Subject selection: every released Task_3 subject with a t1w, sorted by FILE SIZE.
    # The largest is always included (the timing worst case); the rest are spread evenly
    # across the size distribution so the sample is not all-small.
    cands = []
    for d in sorted(os.listdir(args.task3_raw)):
        p = os.path.join(args.task3_raw, d, "ses-01", "t1w.nii.gz")
        if os.path.isfile(p):
            cands.append((os.path.getsize(p), d, p))
    if len(cands) < args.min_timing_cases:
        print("FATAL: only %d candidate subjects" % len(cands), file=sys.stderr)
        sys.exit(95)
    cands.sort()
    n = min(args.n_subjects, len(cands))
    idxs = sorted({int(round(i * (len(cands) - 1) / float(n - 1))) for i in range(n)})
    if (len(cands) - 1) not in idxs:
        idxs[-1] = len(cands) - 1
    selected = [cands[i] for i in idxs]
    print("selected %d subjects (largest included: %s, %d bytes)"
          % (len(selected), selected[-1][1], selected[-1][0]))

    binds = [
        "%s:%s:ro" % (os.path.abspath(args.task3_raw), os.path.abspath(args.task3_raw)),
        "%s:%s" % (os.path.abspath(args.tmpdir), os.path.abspath(args.tmpdir)),
        "%s:%s:ro" % (os.path.abspath(os.path.dirname(args.raw_script)),
                      os.path.abspath(os.path.dirname(args.raw_script))),
    ]

    per_subject = []
    worst_delta = 0.0
    worst_sec = 0.0
    min_cos_cache = 1.0
    n_equiv_ok = 0
    n_timed_ok = 0

    for size_b, subj, nii in selected:
        row = {"subject": subj, "input_bytes": size_b, "input": nii}

        out_npy = os.path.join(args.tmpdir, "%s_centred.npy" % subj)
        if os.path.exists(out_npy):
            os.remove(out_npy)
        proc, elapsed = apptainer_run(
            args.sif, binds,
            ["python", "/app/predict.py", "--input", nii, "--output", out_npy])
        row["contract_rc"] = proc.returncode
        row["elapsed_sec"] = round(elapsed, 3)
        if proc.returncode != 0 or not os.path.isfile(out_npy):
            row["error"] = "contract path failed rc=%d" % proc.returncode
            row["stderr_tail"] = proc.stderr[-1500:]
            per_subject.append(row)
            print("%s: CONTRACT FAIL rc=%d" % (subj, proc.returncode), file=sys.stderr)
            continue
        centred = np.load(out_npy)
        row["dtype"] = str(centred.dtype)
        row["shape"] = list(centred.shape)
        row["ndim"] = int(centred.ndim)
        finite = bool(np.all(np.isfinite(centred)))
        row["all_finite"] = finite
        shape_ok = (centred.ndim == 1 and centred.shape[0] == 320)
        row["shape_ok"] = bool(shape_ok)
        timing_ok = bool(shape_ok and finite and elapsed < args.timing_cap)
        row["timing_pass"] = timing_ok
        worst_sec = max(worst_sec, elapsed)
        if timing_ok:
            n_timed_ok += 1
        if not shape_ok or not finite:
            row["error"] = "output not a finite 1-D 320-element array"
            per_subject.append(row)
            print("%s: OUTPUT INVALID shape=%s finite=%s" % (subj, centred.shape, finite),
                  file=sys.stderr)
            continue

        raw_npy = os.path.join(args.tmpdir, "%s_raw.npy" % subj)
        if os.path.exists(raw_npy):
            os.remove(raw_npy)
        proc_r, elapsed_r = apptainer_run(
            args.sif, binds,
            ["python", args.raw_script, "--input", nii, "--output", raw_npy])
        row["raw_rc"] = proc_r.returncode
        row["raw_elapsed_sec"] = round(elapsed_r, 3)
        if proc_r.returncode != 0 or not os.path.isfile(raw_npy):
            row["error"] = "in-image raw reference failed rc=%d" % proc_r.returncode
            row["stderr_tail"] = proc_r.stderr[-1500:]
            per_subject.append(row)
            print("%s: RAW REF FAIL rc=%d" % (subj, proc_r.returncode), file=sys.stderr)
            continue
        raw = np.load(raw_npy).astype(np.float32)
        expected = raw - mean
        delta = float(np.max(np.abs(centred.astype(np.float32) - expected)))
        row["max_abs_delta_vs_in_image_raw_minus_mean"] = delta
        row["equiv_pass"] = bool(delta < args.tol_abs)
        worst_delta = max(worst_delta, delta)
        if row["equiv_pass"]:
            n_equiv_ok += 1

        cache_p = os.path.join(args.emb_cache, "t3_%s.npy" % subj)
        if os.path.isfile(cache_p):
            cached = np.load(cache_p).astype(np.float32)
            c = cosine(raw, cached)
            row["cosine_raw_vs_cached_REPORTING_ONLY"] = c
            min_cos_cache = min(min_cos_cache, c)
        per_subject.append(row)
        print("%s: t=%.2fs delta=%.3e equiv=%s cos_cache(reporting)=%s"
              % (subj, elapsed, delta, row["equiv_pass"],
                 row.get("cosine_raw_vs_cached_REPORTING_ONLY")))

    n_sel = len(selected)
    g_equiv_pass = bool(n_equiv_ok == n_sel and n_sel >= args.min_timing_cases
                        and worst_delta < args.tol_abs
                        and not any("error" in r for r in per_subject))
    g_timing_pass = bool(n_timed_ok == n_sel and n_sel >= args.min_timing_cases
                         and worst_sec < args.timing_cap
                         and not any("error" in r for r in per_subject))

    report = {
        "schema": "t67_open_equiv_timing/1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sif": args.sif,
        "mean_json": args.mean,
        "n_selected": n_sel,
        "n_equiv_ok": n_equiv_ok,
        "n_timed_ok": n_timed_ok,
        "tol_abs": args.tol_abs,
        "timing_cap_sec": args.timing_cap,
        "min_timing_cases": args.min_timing_cases,
        "equiv_worst_abs_delta": worst_delta,
        "timing_worst_sec": round(worst_sec, 3),
        "largest_input_subject": selected[-1][1],
        "largest_input_bytes": selected[-1][0],
        "min_cosine_raw_vs_cached_REPORTING_ONLY": min_cos_cache,
        "g_equiv_pass": g_equiv_pass,
        "g_timing_pass": g_timing_pass,
        "per_subject": per_subject,
        "reference_path_note": (
            "The G-equiv reference is an in-image RAW (uncentred) embed() over the SAME "
            "/app/model.ckpt inside the SAME container, not a second image: no uncentred "
            "429236 container exists and task6.sif carries the v3 stem. Both sides therefore "
            "run the identical pinned software stack by construction. The cosine against the "
            "$R/fomo_env-generated emb_cxxmodal cache is REPORTING ONLY and is never gated on "
            "- it inherits the documented container-vs-fomo_env bf16-ULP stack gap on one side."
        ),
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print("\nequiv_worst_abs_delta=%.6e (bound < %g)" % (worst_delta, args.tol_abs))
    print("timing_worst_sec=%.3f (cap %.1f)" % (worst_sec, args.timing_cap))
    print("n_selected=%d n_equiv_ok=%d n_timed_ok=%d" % (n_sel, n_equiv_ok, n_timed_ok))
    print("g_equiv_pass=%s g_timing_pass=%s" % (g_equiv_pass, g_timing_pass))
    print("wrote %s" % args.out)
    if not (g_equiv_pass and g_timing_pass):
        print("G-EQUIV/G-TIMING GATE FAILED", file=sys.stderr)
        sys.exit(95)


if __name__ == "__main__":
    main()
DRIVEREOF

echo
echo "################################################################################"
echo "# 2+3. G-equiv (container vs in-image raw - baked mean) and G-timing (contract path)"
echo "################################################################################"
RC_MEAS=1
if [ "$G_STEM_RC" -eq 0 ]; then
    rm -f "$MEAS_JSON"
    "$PY" "$DRIVER" \
        --sif "$SIF" \
        --raw-script "$RAWPY" \
        --mean "$MEAN_JSON" \
        --task3-raw "$TASK3_RAW" \
        --emb-cache "$EMB_CACHE" \
        --tmpdir "$TMPD" \
        --n-subjects "$N_SUBJECTS" \
        --tol-abs "$TOL_ABS" \
        --timing-cap "$TIMING_CAP" \
        --out "$MEAS_JSON"
    RC_MEAS=$?
    echo "measurement driver rc=$RC_MEAS"
else
    echo "SKIPPING the measurement driver — G-stem did not pass (rc=$G_STEM_RC)."
fi

# Verdicts are re-read from the JSON the gate itself wrote, each with its own captured rc.
# A missing file, a missing key or a false value all exit non-zero: absence is never a pass.
"$PY" - "$MEAS_JSON" g_equiv_pass <<'ASSERTEOF'
import json, os, sys
p, key = sys.argv[1], sys.argv[2]
if not os.path.isfile(p):
    print("ASSERT FAIL: %s does not exist" % p, file=sys.stderr); sys.exit(1)
d = json.load(open(p))
if key not in d:
    print("ASSERT FAIL: %s has no key %s" % (p, key), file=sys.stderr); sys.exit(1)
if d[key] is not True:
    print("ASSERT FAIL: %s is %r" % (key, d[key]), file=sys.stderr); sys.exit(1)
print("ASSERT OK: %s is True" % key)
ASSERTEOF
G_EQUIV_RC=$?
echo "G_EQUIV_RC=$G_EQUIV_RC"

"$PY" - "$MEAS_JSON" g_timing_pass <<'ASSERTEOF'
import json, os, sys
p, key = sys.argv[1], sys.argv[2]
if not os.path.isfile(p):
    print("ASSERT FAIL: %s does not exist" % p, file=sys.stderr); sys.exit(1)
d = json.load(open(p))
if key not in d:
    print("ASSERT FAIL: %s has no key %s" % (p, key), file=sys.stderr); sys.exit(1)
if d[key] is not True:
    print("ASSERT FAIL: %s is %r" % (key, d[key]), file=sys.stderr); sys.exit(1)
print("ASSERT OK: %s is True" % key)
ASSERTEOF
G_TIMING_RC=$?
echo "G_TIMING_RC=$G_TIMING_RC"

echo
echo "################################################################################"
echo "# 4. OFFICIAL validator (--task task6_and_7 --no-gpu) — only if 1-3 all passed"
echo "################################################################################"
VALIDATOR_RC=""
if [ "$G_STEM_RC" -eq 0 ] && [ "$G_EQUIV_RC" -eq 0 ] && [ "$G_TIMING_RC" -eq 0 ]; then
    [ -d "$R/official_validator" ] || { echo "FATAL: $R/official_validator missing" >&2; exit 2; }
    ( cd "$R/official_validator" && "$PY" container_validator/validate.py \
          --task task6_and_7 --sif "$SIF" --no-gpu ) > "$OUT_DIR/official_validator.log" 2>&1
    VALIDATOR_RC=$?
    tail -40 "$OUT_DIR/official_validator.log"
    echo "validator rc=$VALIDATOR_RC"
else
    echo "SKIPPING the official validator — an earlier gate did not pass."
fi

echo
echo "################################################################################"
echo "# assemble $RESULT"
echo "################################################################################"
G_STEM_RC="$G_STEM_RC" G_EQUIV_RC="$G_EQUIV_RC" G_TIMING_RC="$G_TIMING_RC" \
VALIDATOR_RC="${VALIDATOR_RC:-}" RC_MEAS="$RC_MEAS" \
BAKED_STEM_SHA="$BAKED_STEM_SHA" BAKED_MEAN_SHA="$BAKED_MEAN_SHA" \
CXX_STEM_SHA="$CXX_STEM_SHA" V3_STEM_SHA="$V3_STEM_SHA" \
SIF="$SIF" OPEN_ARM="$OPEN_ARM" MEAS_JSON="$MEAS_JSON" RESULT="$RESULT" \
SLURM_JOB_ID="${SLURM_JOB_ID:-local}" \
"$PY" - <<'ASSEMBLEEOF'
import hashlib
import json
import os
import time


def env_int(name):
    v = os.environ.get(name, "")
    if v == "":
        return None
    return int(v)


def hex64(v):
    """True only for a well-formed 64-lowercase-hex digest.

    v3_digest_absent must NOT be derivable from an UNMEASURED value. Written as
    `baked != v3` alone, an empty/None baked digest evaluates True and reports the v3 stem
    absent from a container nobody looked inside — the exact false PASS sibling plan 19-04
    hit when `apptainer` was missing from the login node's PATH. Absence of a measurement is
    never evidence of absence of the digest.
    """
    if not isinstance(v, str) or len(v) != 64:
        return False
    return all(c in "0123456789abcdef" for c in v)


meas_path = os.environ["MEAS_JSON"]
meas = json.load(open(meas_path)) if os.path.isfile(meas_path) else {}

sif = os.environ["SIF"]
h = hashlib.sha256()
if os.path.isfile(sif):
    with open(sif, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    sif_sha = h.hexdigest()
    sif_size = os.path.getsize(sif)
else:
    sif_sha, sif_size = None, None

baked_stem = os.environ.get("BAKED_STEM_SHA") or None
expected_stem = os.environ.get("CXX_STEM_SHA")
v3_stem = os.environ.get("V3_STEM_SHA")
# Positive-measurement form: a well-formed digest that IS the 429236 stem and is NOT v3.
v3_digest_absent = bool(hex64(baked_stem) and baked_stem == expected_stem
                        and baked_stem != v3_stem)

out = {
    "schema": "t67_open_gates/1",
    "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "open_arm": os.environ.get("OPEN_ARM"),
    "sif": sif,
    "sif_sha256": sif_sha,
    "sif_size_bytes": sif_size,
    "baked_stem_sha256": baked_stem,
    "expected_stem_sha256": expected_stem,
    "v3_stem_sha256": v3_stem,
    "v3_digest_absent": v3_digest_absent,
    "v3_digest_absent_basis": (
        "measured: /app/model.ckpt extracted from the image on a COMPUTE node, digest is "
        "well-formed 64-hex, equals the pinned 429236 stem and differs from the v3 stem"
        if v3_digest_absent else
        "NOT ESTABLISHED — the baked digest was not measured or does not match the pin"),
    "baked_centring_mean_sha256": os.environ.get("BAKED_MEAN_SHA") or None,
    "g_stem_rc": env_int("G_STEM_RC"),
    "g_equiv_rc": env_int("G_EQUIV_RC"),
    "g_timing_rc": env_int("G_TIMING_RC"),
    "validator_rc": env_int("VALIDATOR_RC"),
    "measurement_driver_rc": env_int("RC_MEAS"),
    "equiv_worst_abs_delta": meas.get("equiv_worst_abs_delta"),
    "equiv_tol_abs": meas.get("tol_abs"),
    "timing_worst_sec": meas.get("timing_worst_sec"),
    "timing_cap_sec": meas.get("timing_cap_sec"),
    "n_timing_cases": meas.get("n_selected"),
    "n_equiv_ok": meas.get("n_equiv_ok"),
    "n_timed_ok": meas.get("n_timed_ok"),
    "largest_input_subject": meas.get("largest_input_subject"),
    "largest_input_bytes": meas.get("largest_input_bytes"),
    "min_cosine_raw_vs_cached_REPORTING_ONLY":
        meas.get("min_cosine_raw_vs_cached_REPORTING_ONLY"),
    "embedding_shape": (meas.get("per_subject") or [{}])[0].get("shape"),
    "all_outputs_finite": all(r.get("all_finite") is True
                              for r in (meas.get("per_subject") or [])) or None,
    "measurement_json": meas_path,
}
with open(os.environ["RESULT"], "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps({k: v for k, v in out.items() if k != "per_subject"}, indent=2))
print("wrote %s" % os.environ["RESULT"])
ASSEMBLEEOF
RC_ASSEMBLE=$?
echo "assemble rc=$RC_ASSEMBLE"

echo
echo "### Methods TEST lineup intact AFTER the gates ###"
og_assert_methods_intact after_gates

echo
echo "================ T6+7 OPEN (cxxmodal) GATE SUMMARY ================"
echo "G_STEM_RC=$G_STEM_RC  G_EQUIV_RC=$G_EQUIV_RC  G_TIMING_RC=$G_TIMING_RC  VALIDATOR_RC=${VALIDATOR_RC:-<not run>}"
OVERALL=1
if [ "$G_STEM_RC" -eq 0 ] && [ "$G_EQUIV_RC" -eq 0 ] && [ "$G_TIMING_RC" -eq 0 ] \
   && [ -n "$VALIDATOR_RC" ] && [ "$VALIDATOR_RC" -eq 0 ] && [ "$RC_ASSEMBLE" -eq 0 ]; then
    echo "ALL GATES PASSED (stem + equivalence + timing + official validator)."
    OVERALL=0
else
    echo "GATE(S) FAILED — DO NOT SUBMIT."
fi
date -u
exit $OVERALL
