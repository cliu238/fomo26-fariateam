#!/usr/bin/env python3
"""embed_shipped_path.py — an earlier task, Task 1 (work item A).

Produce 494 Task_3 + 48 Task_5 embeddings under BOTH bf16 and float32 using the LITERAL
shipped T6/T7 inference code — the module extracted out of `containers/task6.sif` by
`cluster/slurm/t67cond_extract.slurm`, imported, not a Mac copy and not a reimplementation.

WHY IT MATTERS THAT THIS IS THE SHIPPED MODULE. The question under test is whether the
embedding the container emits today is mis-conditioned for the organizers' linear probe.
An embedding produced by a *re-implementation* of the container's preprocessing answers a
different question. So the code is extracted from the .sif and imported, and every way that
could silently go wrong is gated:

  CUDA gate (91)         the shipped `embed()` silently falls back to CPU fp32 when CUDA is
                         absent, which would make the "bf16" arm secretly float32 and the
                         bf16 half of the question vacuous. Dead GPU nodes on this cluster
                         do exactly that: print a run-id, then run without a GPU.
  stem sha256 (97)       before AND after — the 320-d vector is meaningless if the weights moved.
  AST gate (96)          the sif is the 2026-06-15 pre-geometry-conform build (cb61c74) and the
                         cluster copy is 5b46e84; `embed`/`_load_ras`/`load_model`/`EMB_TARGET`
                         must be AST-EQUAL while `_clsreg_input`/`_stack_raw_ras` must differ in
                         EXACTLY the `target_spacing` arity. Anything else means the provenance
                         story is wrong and the run must not proceed.
  kwargs gate (89)       `model_type`/`input_channels`/`output_channels` are read out of the
                         extracted `/app/predict.py` by AST rather than retyped. A wrong value
                         yields a different 320-d vector that passes every other gate.
  count gate (94)        exactly 494 + 48 subjects.
  equivalence gate (95)  the cached-preprocessing path is proven BITWISE equal to calling the
                         shipped `embed()` end-to-end, on 16 subjects. This is what licenses
                         computing `_clsreg_input` once and feeding both arms from it. The
                         component that certifies is not the component that produces.
  artifact gate (93)     every written .npy reloaded and checked for shape/dtype/finiteness.

Run:  $R/fomo_env/bin/python $R/cluster/t67cond/embed_shipped_path.py
      (add --dry-gates to run the AST / kwargs / subject-list gates only, no GPU, no writes)
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import socket
import sys
import time

import numpy as np

R = os.environ.get("FOMO_ROOT", "/scratch/<cluster-user>/cliu238/fomo26")

SHIPPED_DIR = os.path.join(R, "t67cond", "shipped")
SHIPPED_BASE = os.path.join(SHIPPED_DIR, "predict_base.py")
SHIPPED_WRAPPER = os.path.join(SHIPPED_DIR, "task67_predict.py")
CLUSTER_BASE = os.path.join(R, "containers", "predict_base.py")
CLUSTER_WRAPPER = os.path.join(R, "containers", "task67_predict.py")

# ── STEM / OUTPUT PARAMETERIZATION ───────────────────────────
# Every one of the four env vars below defaults to EXACTLY the v3 constant this script
# has always used, so an unset-env invocation is byte-identical to today's behaviour.
#
# WHY OUT_DIR AND MANIFEST MUST BE REDIRECTED FOR ANY NON-v3 STEM:
#   $R/t67cond/emb/ and $R/t67cond/embed_manifest.json are the evidence documenting the
#   ALREADY-SUBMITTED v3 Methods T6+7 container (containers/t67_centring_mean.json is the
#   elementwise mean of the 494 embeddings in that directory). Regenerating them under a
#   different stem in place would silently destroy the provenance of a shipped artifact.
#   Point T67_OUT_DIR / T67_MANIFEST somewhere stem-tagged instead.
#
# Nothing else in this file changes: the die(91) CUDA gate, the die(97) before/after stem-sha
# gates, the die(94) 494+48 count gates and the per-subject equivalence gate are untouched.
# The equivalence gate recomputes its reference from the SAME loaded model, so it stays valid
# under any stem.
OUT_DIR = os.environ.get("T67_OUT_DIR", os.path.join(R, "t67cond", "emb"))
MANIFEST = os.environ.get("T67_MANIFEST", os.path.join(R, "t67cond", "embed_manifest.json"))

# The single pretrained stem shared by all 7 containers (v3, run_id=89708) — the DEFAULT.
_STEM_V3 = os.path.join(
    R, "models/PT902_FOMO300K_HF/resenc_unet_b__3D/script=pretrain/"
    "root=lejepa__stem=pretrain_v3/leaf=projects/lejepa/pretrain/"
    "lejepa_resenc_b_v3__clargs=logger.wandb_logging=true,"
    "training.accumulate_grad_batches=8,training.batch_size=4/"
    "split_99_01_00__fold=0/run_id=89708/checkpoints/last.ckpt",
)
STEM = os.environ.get("T67_STEM", _STEM_V3)
EXPECTED_STEM_SHA = os.environ.get(
    "T67_STEM_SHA", "9919fb1e300e3afff17313821b72d14d4a9d41a18aadb32ae25a482ef1c8dab1"
)
# Recorded into the manifest so the output self-identifies which pretrain produced it.
STEM_RUN_ID = os.environ.get("T67_STEM_RUN_ID", "89708")

T3_ROOT = os.path.join(R, "task_raw/Task_3/Task_3/Task_3/preprocessed")
T5_ROOT = os.path.join(R, "task_raw/Task_5/preprocessed")
N_T3_EXPECTED = 494
N_T5_EXPECTED = 48
N_EQUIV = 16


def die(code: int, msg: str) -> "None":
    print(f"FATAL[{code}]: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ─────────────────────────── gate 4: the AST gate ───────────────────────────────

def _top_funcs(tree: ast.Module) -> dict:
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


def _assign_of(tree: ast.Module, name: str):
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in n.targets
        ):
            return n
    return None


def _argnames(fn: ast.FunctionDef) -> list:
    return [a.arg for a in fn.args.args]


def _find_call(fn: ast.FunctionDef, callee: str):
    """Every Call node inside `fn` whose callee is the bare name `callee`."""
    out = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == callee:
            out.append(node)
    return out


def ast_gate(sif_src: str, cluster_src: str) -> tuple:
    """Return (ok: bool, table: list[dict]). Encodes the VERIFIED provenance difference:
    the sif is cb61c74 (2026-06-15, pre-geometry-conform); the cluster copy is 5b46e84."""
    ts, tc = ast.parse(sif_src), ast.parse(cluster_src)
    fs, fc = _top_funcs(ts), _top_funcs(tc)
    table = []
    ok = True

    def rec(name, status, detail):
        nonlocal ok
        table.append({"symbol": name, "status": status, "detail": detail})
        if status == "UNEXPECTED":
            ok = False

    # (a) must be AST-EQUAL
    for name in ("embed", "_load_ras", "load_model"):
        a, b = fs.get(name), fc.get(name)
        if a is None or b is None:
            rec(name, "UNEXPECTED", f"missing (sif={a is not None}, cluster={b is not None})")
        elif ast.dump(a) == ast.dump(b):
            rec(name, "EQUAL", "ast.dump identical")
        else:
            rec(name, "UNEXPECTED", "expected AST-EQUAL, got a difference")

    a, b = _assign_of(ts, "EMB_TARGET"), _assign_of(tc, "EMB_TARGET")
    if a is None or b is None:
        rec("EMB_TARGET", "UNEXPECTED", "assignment not found")
    elif ast.dump(a) == ast.dump(b):
        rec("EMB_TARGET", "EQUAL", "ast.dump identical")
    else:
        rec("EMB_TARGET", "UNEXPECTED", "expected AST-EQUAL, got a difference")

    # (b) must differ in EXACTLY the target_spacing arity and nothing else
    for name, sif_args, cl_args in (
        ("_clsreg_input", ["nifti_paths", "target_size"],
         ["nifti_paths", "target_size", "target_spacing"]),
        ("_stack_raw_ras", ["nifti_paths"], ["nifti_paths", "target_spacing"]),
    ):
        a, b = fs.get(name), fc.get(name)
        if a is None or b is None:
            rec(name, "UNEXPECTED", f"missing (sif={a is not None}, cluster={b is not None})")
            continue
        if ast.dump(a) == ast.dump(b):
            rec(name, "UNEXPECTED", "expected a target_spacing arity DIFFERENCE, got AST-EQUAL")
            continue
        problems = []
        if _argnames(a) != sif_args:
            problems.append(f"sif args {_argnames(a)} != {sif_args}")
        if _argnames(b) != cl_args:
            problems.append(f"cluster args {_argnames(b)} != {cl_args}")
        if len(a.args.defaults) != 0:
            problems.append(f"sif has {len(a.args.defaults)} defaults, expected 0")
        if len(b.args.defaults) != 1:
            problems.append(f"cluster has {len(b.args.defaults)} defaults, expected 1")
        elif not (isinstance(b.args.defaults[0], ast.Constant) and b.args.defaults[0].value is None):
            problems.append("cluster default for target_spacing is not the constant None")
        if problems:
            rec(name, "UNEXPECTED", "; ".join(problems))
        else:
            rec(name, "EXPECTED-DIFF",
                f"sif{tuple(sif_args)} vs cluster{tuple(cl_args)}=None — target_spacing arity only")

    # (c) in BOTH files, embed() calls _clsreg_input with exactly 2 positional args, 0 kwargs.
    #     This is what makes the arity difference invisible to the T6/T7 path.
    for label, fmap in (("sif", fs), ("cluster", fc)):
        emb = fmap.get("embed")
        if emb is None:
            rec(f"embed->_clsreg_input[{label}]", "UNEXPECTED", "embed missing")
            continue
        calls = _find_call(emb, "_clsreg_input")
        if len(calls) != 1:
            rec(f"embed->_clsreg_input[{label}]", "UNEXPECTED", f"{len(calls)} call sites, expected 1")
        elif len(calls[0].args) != 2 or len(calls[0].keywords) != 0:
            rec(f"embed->_clsreg_input[{label}]", "UNEXPECTED",
                f"{len(calls[0].args)} positional / {len(calls[0].keywords)} keyword args, expected 2/0")
        else:
            rec(f"embed->_clsreg_input[{label}]", "EQUAL", "2 positional, 0 keyword")

    # (d) the cross-modality guard (fce124e) must be ABSENT from the sif. Its presence would
    #     mean the sif is not the Jun-15 build and the whole provenance story is wrong.
    srr = fs.get("_stack_raw_ras")
    if srr is None:
        rec("sif:_stack_raw_ras guard", "UNEXPECTED", "function missing")
    else:
        has_guard = any(
            isinstance(n, ast.For)
            and isinstance(n.iter, ast.Call)
            and isinstance(n.iter.func, ast.Name)
            and n.iter.func.id == "range"
            and len(n.iter.args) == 2
            for n in ast.walk(srr)
        )
        if has_guard:
            rec("sif:_stack_raw_ras guard", "UNEXPECTED",
                "cross-modality range(1, len(arrs)) guard PRESENT — sif is not the Jun-15 build")
        else:
            rec("sif:_stack_raw_ras guard", "EQUAL",
                "cross-modality guard absent, as expected for cb61c74")

    return ok, table


# ─────────────────────── gate 5: the load_model kwargs gate ─────────────────────

def kwargs_gate(wrapper_src: str) -> dict:
    """AST-read load_model(...)'s keywords out of the extracted /app/predict.py, and confirm
    embed(...) is called with target_size=EMB_TARGET. Returns the parsed kwargs dict."""
    tree = ast.parse(wrapper_src)
    lm = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "load_model"
    ]
    if len(lm) != 1:
        die(89, f"expected exactly 1 load_model(...) call in the extracted wrapper, found {len(lm)}")
    kw = {}
    for k in lm[0].keywords:
        if k.arg is None or not isinstance(k.value, ast.Constant):
            die(89, f"load_model kwarg {k.arg!r} is not a literal constant")
        kw[k.arg] = k.value.value
    expected = {"model_type": "cls_reg", "input_channels": 1, "output_channels": 2}
    if kw != expected:
        die(89, f"load_model kwargs {kw} != {expected}")

    emb = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "embed"
    ]
    if len(emb) != 1:
        die(89, f"expected exactly 1 embed(...) call in the extracted wrapper, found {len(emb)}")
    ts_kw = [k for k in emb[0].keywords if k.arg == "target_size"]
    if len(ts_kw) != 1 or not (isinstance(ts_kw[0].value, ast.Name) and ts_kw[0].value.id == "EMB_TARGET"):
        die(89, "embed(...) is not called with target_size=EMB_TARGET in the extracted wrapper")
    return kw


# ────────────────────────────── subject discovery ───────────────────────────────

def build_subjects() -> list:
    subs = []
    if not os.path.isdir(T3_ROOT):
        die(94, f"Task_3 root missing: {T3_ROOT}")
    for d in sorted(os.listdir(T3_ROOT)):
        p = os.path.join(T3_ROOT, d, "ses-01", "t1w.nii.gz")
        if os.path.isfile(p):
            subs.append(("t3_" + d, p))
    n3 = len(subs)
    if n3 != N_T3_EXPECTED:
        die(94, f"expected {N_T3_EXPECTED} Task_3 subjects, found {n3}")

    if not os.path.isdir(T5_ROOT):
        die(94, f"Task_5 root missing: {T5_ROOT}")
    t5 = []
    for d in sorted(os.listdir(T5_ROOT)):
        p = os.path.join(T5_ROOT, d, "ses_01", "t1.nii.gz")
        if os.path.isfile(p):
            t5.append(("t5_" + d, p))
    if len(t5) != N_T5_EXPECTED:
        die(94, f"expected {N_T5_EXPECTED} Task_5 subjects, found {len(t5)}")
    subs.extend(t5)
    return subs


# ────────────────────────────────── main ────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-gates", action="store_true",
                    help="run the AST / kwargs / subject-list gates only (no GPU, no writes)")
    ap.add_argument("--cpu-smoke", type=int, default=0, metavar="N",
                    help="PLUMBING TEST ONLY: run the encode->pool->flatten->save chain for N "
                         "subjects on CPU and exit. Writes ONLY to $R/t67cond/_cpusmoke/ and "
                         "never to emb/ or the manifest, so it cannot satisfy any Task-1 gate. "
                         "The bf16 arm is NOT exercised (CPU has no cuda autocast) — this "
                         "answers 'does the chain run', never 'is the result right'.")
    args = ap.parse_args()

    t0 = time.time()
    man = {
        "quick_id": "260806-wfv",
        "hostname": socket.gethostname(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dry_gates": bool(args.dry_gates),
    }

    for f in (SHIPPED_BASE, SHIPPED_WRAPPER, CLUSTER_BASE, CLUSTER_WRAPPER):
        if not os.path.isfile(f) or os.path.getsize(f) == 0:
            die(87, f"required source missing or empty: {f} (did the extract job run?)")

    # ── (1) CUDA gate ───────────────────────────────────────────────────────────
    if args.cpu_smoke:
        print("=" * 78)
        print("CPU-SMOKE: PLUMBING TEST ONLY. The CUDA gate is bypassed, so the bf16 arm is")
        print("NOT exercised and NOTHING here is a measurement. Output goes to _cpusmoke/ and")
        print("no manifest is written, so this run cannot satisfy any Task-1 gate.")
        print("=" * 78)
        import torch  # noqa: PLC0415
        man["cuda_gate"] = "BYPASSED(cpu-smoke)"
        man["gpu_name"] = None
    elif args.dry_gates:
        man["cuda_gate"] = "SKIPPED(dry-gates)"
        man["gpu_name"] = None
        torch = None
    else:
        import torch  # noqa: PLC0415  (deliberate: --dry-gates must not need torch/CUDA)
        if not torch.cuda.is_available():
            die(91, "torch.cuda.is_available() is False. The shipped embed() silently falls back "
                    "to CPU float32, which would make the bf16 arm secretly float32. This is the "
                    "dead-GPU-node signature (job starts, prints a run-id, no GPU) — abort.")
        man["cuda_gate"] = "PASS"
        man["gpu_name"] = torch.cuda.get_device_name(0)
        print(f"[gate 1] CUDA OK — {man['gpu_name']}", flush=True)

    # ── (2) stem sha256 BEFORE ──────────────────────────────────────────────────
    if not os.path.isfile(STEM):
        die(97, f"stem not found: {STEM}")
    sha_before = sha256_file(STEM)
    man["stem_path"] = STEM
    man["stem_run_id"] = STEM_RUN_ID
    man["stem_sha256_before"] = sha_before
    if sha_before != EXPECTED_STEM_SHA:
        die(97, f"stem sha256 {sha_before} != expected {EXPECTED_STEM_SHA}")
    print(f"[gate 2] stem sha256 OK ({sha_before[:12]}…)", flush=True)

    # ── (3) import the SHIPPED module ───────────────────────────────────────────
    sif_src = open(SHIPPED_BASE).read()
    cluster_src = open(CLUSTER_BASE).read()
    wrapper_src = open(SHIPPED_WRAPPER).read()
    man["md5"] = {
        "sif_predict_base": md5_file(SHIPPED_BASE),
        "sif_task67_predict": md5_file(SHIPPED_WRAPPER),
        "cluster_predict_base": md5_file(CLUSTER_BASE),
        "cluster_task67_predict": md5_file(CLUSTER_WRAPPER),
    }
    print(f"[gate 3] md5 {json.dumps(man['md5'], indent=2)}", flush=True)

    # ── (4) AST gate ────────────────────────────────────────────────────────────
    ok, table = ast_gate(sif_src, cluster_src)
    man["ast_table"] = table
    man["ast_gate"] = "PASS" if ok else "FAIL"
    print("[gate 4] AST table:")
    for row in table:
        print(f"    {row['status']:<14} {row['symbol']:<32} {row['detail']}")
    if not ok:
        die(96, "AST gate FAILED — the extracted module is not the build this plan verified")

    # ── (5) load_model kwargs gate ──────────────────────────────────────────────
    kw = kwargs_gate(wrapper_src)
    man["load_model_kwargs"] = kw
    # cb61c74 touched both copies of the wrapper, so equality is expected here.
    man["wrapper_ast_equal_to_cluster_copy"] = (
        ast.dump(ast.parse(wrapper_src)) == ast.dump(ast.parse(open(CLUSTER_WRAPPER).read()))
    )
    print(f"[gate 5] load_model kwargs parsed from the extracted wrapper: {kw}")
    print(f"         extracted wrapper AST == cluster copy: {man['wrapper_ast_equal_to_cluster_copy']}")

    # ── (6) subject list ────────────────────────────────────────────────────────
    subjects = build_subjects()
    man["n_subjects"] = len(subjects)
    man["n_t3"] = sum(1 for p, _ in subjects if p.startswith("t3_"))
    man["n_t5"] = sum(1 for p, _ in subjects if p.startswith("t5_"))
    print(f"[gate 6] subjects: {man['n_t3']} Task_3 + {man['n_t5']} Task_5 = {len(subjects)}")

    if args.dry_gates:
        print("\n=== DRY-GATES OK (AST + kwargs + subject list) — no GPU work performed ===")
        return

    # ── build the model from the PARSED kwargs, never from retyped literals ─────
    sys.path.insert(0, SHIPPED_DIR)
    from predict_base import load_model, embed, _clsreg_input, EMB_TARGET  # noqa: E402
    print(f"[import] shipped predict_base from {SHIPPED_DIR}; EMB_TARGET={EMB_TARGET}")
    man["emb_target"] = list(EMB_TARGET)

    dev = "cpu" if args.cpu_smoke else "cuda"
    model = load_model(STEM, **kw)
    model = model.to(dev)
    model.eval()
    pool = torch.nn.AdaptiveAvgPool3d((1, 1, 1))

    if args.cpu_smoke:
        subjects = subjects[:args.cpu_smoke]
        out_root = os.path.join(R, "t67cond", "_cpusmoke")
    else:
        out_root = OUT_DIR
    bf_dir = os.path.join(out_root, "bf16")
    fp_dir = os.path.join(out_root, "fp32")
    os.makedirs(bf_dir, exist_ok=True)
    os.makedirs(fp_dir, exist_ok=True)

    # ── (7) per-subject: one shipped preprocessing, two arms ────────────────────
    # Computing _clsreg_input ONCE and feeding both arms makes "the only difference is
    # autocast" structural rather than an assumption. Gate (8) proves the cached path is
    # bitwise identical to the shipped end-to-end embed().
    equiv_checked = 0
    equiv_fail = []
    for i, (ptid, path) in enumerate(subjects):
        x = _clsreg_input([path], EMB_TARGET).to(dev)

        if args.cpu_smoke:
            # No cuda autocast on CPU. This deliberately produces an fp32 copy in the bf16
            # slot — which is exactly why --cpu-smoke writes to a throwaway directory and
            # why the CUDA gate exists in the real run.
            with torch.no_grad():
                s = model._encode(x)
                d = s[-1] if isinstance(s, list) else s
                e_bf16 = torch.flatten(pool(d), 1).squeeze(0).float().cpu().numpy()
        else:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                s = model._encode(x)
                d = s[-1] if isinstance(s, list) else s
                e_bf16 = torch.flatten(pool(d), 1).squeeze(0).float().cpu().numpy()

        with torch.no_grad():
            s = model._encode(x)
            d = s[-1] if isinstance(s, list) else s
            e_fp32 = torch.flatten(pool(d), 1).squeeze(0).float().cpu().numpy()

        np.save(os.path.join(bf_dir, f"{ptid}.npy"), np.asarray(e_bf16, dtype=np.float32))
        np.save(os.path.join(fp_dir, f"{ptid}.npy"), np.asarray(e_fp32, dtype=np.float32))

        # ── (8) equivalence gate on the first 16 Task_3 subjects ────────────────
        if ptid.startswith("t3_") and equiv_checked < N_EQUIV:
            ref = embed(model, [path], target_size=EMB_TARGET)   # recomputes _clsreg_input
            if not np.array_equal(np.asarray(ref, dtype=np.float32), np.asarray(e_bf16, dtype=np.float32)):
                equiv_fail.append((ptid, float(np.max(np.abs(np.asarray(ref, np.float64)
                                                             - np.asarray(e_bf16, np.float64))))))
            equiv_checked += 1

        if i % 50 == 0 or i == len(subjects) - 1:
            print(f"  [{i+1:>4}/{len(subjects)}] {ptid}  ({time.time()-t0:.0f}s)", flush=True)

    if args.cpu_smoke:
        for arm, d in (("bf16", bf_dir), ("fp32", fp_dir)):
            for f in sorted(os.listdir(d)):
                a = np.load(os.path.join(d, f))
                assert a.ndim == 1 and a.shape == (320,) and a.dtype == np.float32 \
                    and np.isfinite(a).all(), (arm, f, a.shape, a.dtype)
        if equiv_fail:
            die(95, f"CPU-SMOKE: the cached-tensor path is not bitwise equal to the shipped "
                    f"embed() on {equiv_fail} — the plumbing is wrong regardless of dtype")
        print(f"\nCPU-SMOKE plumbing OK on {len(subjects)} subject(s): "
              f"encode -> pool -> flatten -> (320,) float32 -> save/reload, and the shipped "
              f"embed() path matched the cached path bitwise {equiv_checked}/{equiv_checked} "
              f"time(s). NOT A MEASUREMENT — no manifest written, output in {out_root}.")
        return

    man["equivalence_gate_n"] = equiv_checked
    if equiv_checked != N_EQUIV:
        die(95, f"equivalence gate ran on {equiv_checked} subjects, expected {N_EQUIV}")
    if equiv_fail:
        man["equivalence_gate"] = "FAIL"
        for ptid, mx in equiv_fail:
            print(f"  EQUIVALENCE FAIL {ptid}  max|delta|={mx:.6g}", file=sys.stderr)
        die(95, f"{len(equiv_fail)}/{equiv_checked} subjects are NOT bitwise equal to the shipped "
                "embed(). Do not downgrade to a tolerance — non-determinism in the shipped path "
                "would itself be the finding.")
    man["equivalence_gate"] = "PASS"
    print(f"[gate 8] equivalence PASS — {equiv_checked}/{equiv_checked} bitwise equal to shipped embed()")

    # ── (9) artifact gate ───────────────────────────────────────────────────────
    counts = {}
    for arm, d in (("bf16", bf_dir), ("fp32", fp_dir)):
        files = sorted(f for f in os.listdir(d) if f.endswith(".npy"))
        counts[arm] = len(files)
        if len(files) != len(subjects):
            die(93, f"{arm}: {len(files)} .npy files, expected {len(subjects)}")
        for f in files:
            a = np.load(os.path.join(d, f))
            if a.ndim != 1 or a.shape != (320,) or a.dtype != np.float32 or not np.isfinite(a).all():
                die(93, f"{arm}/{f}: ndim={a.ndim} shape={a.shape} dtype={a.dtype} "
                        f"finite={bool(np.isfinite(a).all())}")
    man["file_counts"] = counts
    print(f"[gate 9] artifact gate PASS — {counts}")

    # ── (2b) stem sha256 AFTER ──────────────────────────────────────────────────
    sha_after = sha256_file(STEM)
    man["stem_sha256_after"] = sha_after
    if sha_after != EXPECTED_STEM_SHA:
        die(97, f"stem sha256 CHANGED during the run: {sha_after} != {EXPECTED_STEM_SHA}")
    print(f"[gate 2b] stem sha256 unchanged ({sha_after[:12]}…)")

    man["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    man["elapsed_s"] = round(time.time() - t0, 1)
    with open(MANIFEST, "w") as f:
        json.dump(man, f, indent=2, sort_keys=True)
    print(f"\n=== EMBED OK in {man['elapsed_s']}s -> {MANIFEST} ===")


if __name__ == "__main__":
    main()
