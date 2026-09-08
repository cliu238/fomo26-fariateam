#!/bin/bash
#SBATCH --job-name=t4-kfold3-cxxmodal-gates
#SBATCH --partition=h100
#SBATCH --account=<cluster-user>
#SBATCH --exclude=h06,h07
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/<cluster-user>/cliu238/fomo26/logs/t4-kfold3-cxxmodal-gates-%j.out
# =============================================================================
# t4_kfold3_cxxmodal_gates.slurm -- ONE GPU job running the SIX gates of an earlier plan,
# IN ORDER, STOPPING AT THE FIRST FAILURE, with every rc captured from `$?` on the line after
# the command that produced it and NEVER piped through tee/grep/head (a pipeline's status is
# the LAST command's, which silently swallows a refusal -- job 2011346's false PASS).
#
#   1. G-forbidden  the built .sif digest is not a6ed4e01…f108b73 (task4_ens5.sif's bytes;
#                   its filename differs from the shippable task4_ens3.sif by ONE character,
#                   so every block on it keys on the DIGEST)
#   2. G-stem       the baked /app/model_fold*.ckpt digests: exactly N of them and no
#                   stragglers, each well-formed 64-hex, each equal to its SOURCE preserved
#                   checkpoint re-hashed from disk, pairwise distinct, none equal to the v3
#                   stem 9919fb1e…dab1, and the v3 digest absent on a COMPLETE /app read
#   3. G-conform    predict_base inside the image reports the T4 0.5 mm iso opt-in AND the
#                   baked /app/predict.py actually passes it to _stack_raw_ras
#   4. G-equiv      per-voxel logit agreement, container vs the independent offline reference
#   5. G-TIMING     the decisive gate: the real contract path over >= 5 released subjects,
#                   worst per-case wall time < 120.0 s, with full output validation
#   6. validator    the official container validator, --task task4 --no-gpu
#
# ⚠️ WHY THE /app DIGESTS ARE READ ON A **COMPUTE** NODE. `apptainer` is NOT on the DSAI login
# node's PATH. There, `apptainer exec … sha256sum /app/model.ckpt` returns an EMPTY STRING, and
# an empty variable satisfies every `!=` comparison -- i.e. a forbidden-constant check "passes"
# while measuring nothing. This project has hit that twice. Every digest below is therefore
# asserted NON-EMPTY and 64-hex BEFORE it is compared, and an unreadable digest is an ERROR, not
# a silent pass.
#
# ⚠️ NODE CHOICE IS A PRE-REGISTERED MEASUREMENT DECISION, NOT A RETUNE. The organizers state
# H100 80 GB / 32 CPU, so this job requests the h100 partition with 32 CPUs. h06 is EXCLUDED
# because this project has measured it at roughly 1.75x slower than h09 on both the T4 seg
# finetune (3:51-4:30 vs 2:23) and the 19-08 T1 gate (62.07 s vs the Methods build's 35.64 s).
# Measuring a 120 s/case budget on a node 1.75x slower than the target hardware measures the
# node, not the container. This exclusion is fixed HERE, before any timing is observed; if the
# worst case still exceeds 120 s the container is DEAD and the remedy is to drop to two members,
# rebuild and re-gate -- never to loosen this gate.
#
# ⚠️ HONEST LIMIT ON THE TIMING MEASUREMENT, recorded before it is taken: all 40 released T4
# subjects are byte-identically shaped (360, 512, 512) at (0.5, 0.488, 0.488) mm. "Including the
# largest subject" is therefore DEGENERATE on this set -- every case is the largest, and the
# released data carries no information about a larger hidden case. The organizers apply NO
# preprocessing to T4, so a hidden case could be bigger. The empirical reassurance is not this
# measurement but the fact that v3's 3-member task4_kfold3.sif measured 93.06 s here and was
# accepted and SCORED on the organizers' own hardware.
#
# ⚠️ G-equiv's reference path is k=3-SPECIFIC. cluster/task4_kfold3_reference_predict.py
# hardcodes `range(3)`, and that hardcoding is exactly what makes it an INDEPENDENT path --
# teaching it to discover members would remove the independence the gate measures. So this job
# ASSERTS n_members == 3 before running it and FAILS LOUDLY otherwise, rather than silently
# skipping the gate under a reduced-member ladder rung.
#
# ⚠️ DELIBERATELY NOT `source $R/.env`. `apptainer exec` inherits the host environment, so
# exporting SYNAPSE_AUTH_TOKEN / WANDB_API_KEY into this shell would make them visible inside
# the image during every gate below (19-08's threat flag). `cd $R` alone suffices: python-dotenv
# loads .env in-process.
# =============================================================================
set -uo pipefail
R=/scratch/<cluster-user>/cliu238/fomo26
OUT_DIR="${OUT_DIR:-$R/t4kfold3_cxxmodal_build}"
SIF_NAME="${SIF_NAME:-task4_kfold3_cxxmodal.sif}"
ARM="${ARM:-cxxmodal}"
FOLDS="${FOLDS:?FOLDS must be set (space-separated, ranked order) -- refusing to guess the membership}"
D="$OUT_DIR"
SIF="$D/$SIF_NAME"
CKPT_DIR=$R/cluster/kfold_cv/results_multiarm_ckpts
TASK_LABEL=SEG010_FOMO26_TrigeminalNeuralgia
FORBIDDEN_SHA=a6ed4e018b142bbd4e4b5104bd751a29b7285eed3ed3dcfc64cff8124f108b73
V3_STEM_SHA=9919fb1e300e3afff17313821b72d14d4a9d41a18aadb32ae25a482ef1c8dab1
CX_STEM_SHA=db5da774642187c6b61dfe3e5cf579f6c59a8044eb55e306abd3ea5a3d7f099e
BUDGET_SEC=120.0
N_TIMING_SUBJECTS="${N_TIMING_SUBJECTS:-6}"

read -r -a FOLD_ARR <<< "$FOLDS"
N_MEMBERS=${#FOLD_ARR[@]}

RES=$D/t4_gates_result.json
mkdir -p "$D"
hostname; date -u
NODE=$(hostname)

module purge
module load gcc/9.3.0 python/3.11.9
source $R/fomo_env/bin/activate
cd $R
export APPTAINER_CACHEDIR=$R/.apptainer_cache APPTAINER_TMPDIR=$R/.apptainer_tmp

echo "### CONFIG ###"
echo "  SIF        = $SIF"
echo "  ARM        = $ARM"
echo "  FOLDS      = $FOLDS  (n_members=$N_MEMBERS)"
echo "  NODE       = $NODE"
echo "  BUDGET_SEC = $BUDGET_SEC"

[ -f "$SIF" ] || { echo "FATAL: built container not found: $SIF" >&2; exit 2; }

echo
echo "### PREFLIGHT — torch-based GPU check (nvidia-smi reports healthy GPUs that torch refuses) ###"
python3 - <<'PYEOF'
import sys, torch
if not torch.cuda.is_available():
    print("PREFLIGHT: torch.cuda.is_available() is False -- dead GPU node.", file=sys.stderr)
    sys.exit(42)
free, total = torch.cuda.mem_get_info()
print(f"PREFLIGHT: torch sees {torch.cuda.get_device_name(0)}  free={free/2**20:.0f} MiB  total={total/2**20:.0f} MiB")
try:
    x = torch.zeros(int(2e9 // 4), device="cuda")
    del x
    torch.cuda.empty_cache()
except Exception as e:
    print(f"PREFLIGHT: could not allocate ~2GiB on the device: {e}", file=sys.stderr)
    sys.exit(42)
if free / 2**20 < 60000:
    print(f"PREFLIGHT: only {free/2**20:.0f} MiB free, floor is 60000 MiB.", file=sys.stderr)
    sys.exit(42)
print("PREFLIGHT OK")
PYEOF
PREFLIGHT_RC=$?
if [ "$PREFLIGHT_RC" -ne 0 ]; then
    echo "PREFLIGHT FAILED rc=${PREFLIGHT_RC} on ${NODE} — exiting without running gates" >&2
    exit $PREFLIGHT_RC
fi

RC_FORBIDDEN=""; RC_STEM=""; RC_CONFORM=""; RC_EQUIV=""; RC_TIMING=""; RC_VALIDATOR=""

# ── GATE 1: G-forbidden ─────────────────────────────────────────────────────────────────────
echo
echo "################ GATE 1 — G-forbidden ################"
source "$R/cluster/open_track/open_build_guard.sh"
og_load_pins
( og_refuse_forbidden_digest "$SIF" )
RC_FORBIDDEN=$?
echo "G-forbidden rc=${RC_FORBIDDEN}"

# ── GATE 2: G-stem ──────────────────────────────────────────────────────────────────────────
if [ "$RC_FORBIDDEN" -eq 0 ]; then
    echo
    echo "################ GATE 2 — G-stem ################"
    APP_LIST=$(apptainer exec "$SIF" sh -c 'ls -1 /app' 2>/dev/null)
    APP_DIGESTS=$(apptainer exec "$SIF" sh -c 'for f in /app/*; do [ -f "$f" ] && sha256sum "$f"; done' 2>/dev/null)
    printf '%s\n' "$APP_DIGESTS" > "$D/app_digests.txt"
    printf '%s\n' "$APP_LIST" > "$D/app_listing.txt"
    SRC_DIGESTS=""
    S=0
    while [ "$S" -lt "$N_MEMBERS" ]; do
        SRC="$CKPT_DIR/${ARM}__${TASK_LABEL}_fold${FOLD_ARR[$S]}_best.ckpt"
        if [ ! -f "$SRC" ]; then
            echo "FATAL: source preserved ckpt missing for position=$S fold=${FOLD_ARR[$S]}: $SRC" >&2
            SRC_DIGESTS=""
            break
        fi
        SRC_DIGESTS="${SRC_DIGESTS}${S} $(sha256sum "$SRC" | awk '{print $1}')"$'\n'
        S=$((S + 1))
    done
    printf '%s' "$SRC_DIGESTS" > "$D/src_digests.txt"
    python3 - "$D" "$N_MEMBERS" "$V3_STEM_SHA" "$CX_STEM_SHA" <<'PYEOF'
import json, os, re, sys
D, n_members, v3_sha, cx_sha = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
HEX = re.compile(r'^[0-9a-f]{64}$')
out = {"gate": "G-stem", "n_members_expected": n_members}
errs = []

app = {}
for line in open(os.path.join(D, "app_digests.txt")):
    line = line.strip()
    if not line:
        continue
    parts = line.split(None, 1)
    if len(parts) != 2:
        errs.append(f"unparseable /app digest line: {line!r}")
        continue
    dg, path = parts[0], parts[1].strip()
    if not HEX.match(dg):
        errs.append(f"/app digest for {path} is NOT well-formed 64-hex: {dg!r} "
                    f"(an empty or malformed digest must never satisfy an inequality test)")
        continue
    app[path] = dg
out["n_app_files_hashed"] = len(app)
out["app_files"] = sorted(app)
if not app:
    errs.append("ZERO /app files hashed -- an absence claim on an empty read is vacuous. "
                "apptainer is not on the login node's PATH; this gate must run on a compute node.")

members = {p: d for p, d in app.items() if re.match(r'^/app/model_fold\d+\.ckpt$', p)}
out["members_found"] = sorted(members)
out["n_members_found"] = len(members)
if len(members) != n_members:
    errs.append(f"expected exactly {n_members} /app/model_fold*.ckpt, found {len(members)} "
                f"({sorted(members)}) -- stragglers from an earlier build are a real hazard")

src = {}
for line in open(os.path.join(D, "src_digests.txt")):
    line = line.strip()
    if not line:
        continue
    pos, dg = line.split()
    if not HEX.match(dg):
        errs.append(f"source digest for position {pos} is not 64-hex: {dg!r}")
        continue
    src[int(pos)] = dg
out["source_digests"] = {str(k): v for k, v in sorted(src.items())}
if len(src) != n_members:
    errs.append(f"re-hashed {len(src)} source checkpoints from disk, expected {n_members}")

out["baked_vs_source"] = {}
for pos in range(n_members):
    baked = app.get(f"/app/model_fold{pos}.ckpt")
    want = src.get(pos)
    ok = bool(baked) and bool(want) and baked == want
    out["baked_vs_source"][str(pos)] = {"baked": baked, "source": want, "match": ok}
    if not ok:
        errs.append(f"position {pos}: baked {baked!r} != source-of-truth {want!r}")

vals = [d for d in members.values()]
out["members_pairwise_distinct"] = len(set(vals)) == len(vals) and len(vals) > 0
if not out["members_pairwise_distinct"]:
    errs.append(f"members are NOT pairwise distinct: {sorted(vals)}")

out["v3_digest_absent"] = v3_sha not in app.values()
out["v3_absence_read_complete"] = bool(app) and not errs[:0] and len(app) > 0
if not out["v3_digest_absent"]:
    errs.append(f"the v3 stem digest {v3_sha} IS PRESENT inside the image -- the organizers "
                f"forbid the same foundation model on both TEST tracks")
out["no_member_equals_cx_stem"] = cx_sha not in vals
if not out["no_member_equals_cx_stem"]:
    errs.append("a member equals the BARE cxxmodal stem -- a pretrained stem was shipped where a "
                "finetuned head belongs")
out["cx_stem_digest_present_in_image"] = cx_sha in app.values()

out["errors"] = errs
out["verdict"] = "PASS" if not errs else "FAIL"
json.dump(out, open(os.path.join(D, "gate_stem.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "app_files"}, indent=1))
sys.exit(0 if not errs else 1)
PYEOF
    RC_STEM=$?
    echo "G-stem rc=${RC_STEM}"
fi

# ── GATE 3: G-conform ───────────────────────────────────────────────────────────────────────
if [ -n "$RC_STEM" ] && [ "$RC_STEM" -eq 0 ]; then
    echo
    echo "################ GATE 3 — G-conform ################"
    # The verdict is written to a BOUND FILE, never scraped from stdout: a stray warning on the
    # container's stdout would otherwise corrupt the JSON and turn a real verdict into a parse
    # error that reads like a gate failure (or, worse, into a truthy blob).
    rm -f "$D/gate_conform.json"
    apptainer exec --bind "$R:$R" "$SIF" python3 -c "
import json, sys
sys.path.insert(0, '/app')
import predict_base as pb
src = open('/app/predict.py').read()
out = {
    'gate': 'G-conform',
    't4_trained_spacing': list(pb.T4_TRAINED_SPACING) if pb.T4_TRAINED_SPACING else None,
    't3_trained_spacing': list(pb.T3_TRAINED_SPACING) if pb.T3_TRAINED_SPACING else None,
    'seg_patch': list(pb.SEG_PATCH),
}
errs = []
if out['t4_trained_spacing'] != [0.5, 0.5, 0.5]:
    errs.append(f\"T4_TRAINED_SPACING is {out['t4_trained_spacing']}, expected [0.5, 0.5, 0.5]\")
# POSITIVE CONTROL: the probe must read REAL, DIFFERENT values, not one constant blob. If T3's
# 1.0 mm and T4's 0.5 mm both came back equal, the probe would be reading something else.
if out['t3_trained_spacing'] != [1.0, 1.0, 1.0]:
    errs.append(f\"positive control failed: T3_TRAINED_SPACING is {out['t3_trained_spacing']}, expected [1.0, 1.0, 1.0]\")
if out['t3_trained_spacing'] == out['t4_trained_spacing']:
    errs.append('positive control failed: T3 and T4 spacings are equal -- the probe is not reading per-task values')
# BEHAVIOURAL claim, not just a constant: the baked wrapper must actually USE the opt-in.
out['predict_py_passes_t4_spacing'] = 'target_spacing=T4_TRAINED_SPACING' in src
if not out['predict_py_passes_t4_spacing']:
    errs.append('/app/predict.py does not pass target_spacing=T4_TRAINED_SPACING to _stack_raw_ras -- the conform is declared but not applied')
out['errors'] = errs
out['verdict'] = 'PASS' if not errs else 'FAIL'
json.dump(out, open('$D/gate_conform.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
sys.exit(0 if not errs else 1)
" > "$D/gate_conform.log" 2>&1
    RC_CONFORM=$?
    cat "$D/gate_conform.log"
    # A gate that wrote nothing has measured nothing.
    if [ ! -s "$D/gate_conform.json" ]; then
        echo "FATAL: G-conform wrote no verdict file — treating as FAIL, never as a pass." >&2
        RC_CONFORM=91
    fi
    echo "G-conform rc=${RC_CONFORM}"
fi

# ── GATE 4: G-equiv ─────────────────────────────────────────────────────────────────────────
if [ -n "$RC_CONFORM" ] && [ "$RC_CONFORM" -eq 0 ]; then
    echo
    echo "################ GATE 4 — G-equiv (container vs independent offline reference) ################"
    if [ "$N_MEMBERS" -ne 3 ]; then
        echo "FATAL: the reference path cluster/task4_kfold3_reference_predict.py hardcodes range(3)" >&2
        echo "       and n_members=$N_MEMBERS. That hardcoding is what makes it INDEPENDENT, so it is" >&2
        echo "       not 'fixed' here; the gate FAILS LOUDLY rather than being silently skipped." >&2
        RC_EQUIV=90
    else
        [ -f "$R/cluster/task4_kfold3_reference_predict.py" ] || { echo "ERROR: reference script missing" >&2; exit 2; }
        [ -f "$R/cluster/task4_ens5_equivalence.py" ] || { echo "ERROR: reused equivalence script missing" >&2; exit 2; }
        python3 "$R/cluster/task4_ens5_equivalence.py" \
            --sif "$SIF" \
            --ref-script "$R/cluster/task4_kfold3_reference_predict.py" \
            --out "$D/t4_kfold3_cxxmodal_equivalence_result.json"
        RC_EQUIV=$?
    fi
    echo "G-equiv rc=${RC_EQUIV}"
fi

# ── GATE 5: G-TIMING (the decisive gate) ────────────────────────────────────────────────────
if [ -n "$RC_EQUIV" ] && [ "$RC_EQUIV" -eq 0 ]; then
    echo
    echo "################ GATE 5 — G-TIMING + output contract ################"
    python3 - "$SIF" "$D" "$N_TIMING_SUBJECTS" "$BUDGET_SEC" "$N_MEMBERS" <<'PYEOF'
import json, os, subprocess, sys, time
import numpy as np
import nibabel as nib

sif, D, n_want, budget, n_members = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
FOMO_ROOT = "/scratch/<cluster-user>/cliu238/fomo26"
ROOT = f"{FOMO_ROOT}/task_raw/Task_4/Task_4/preprocessed"

cands = []
for sid in sorted(os.listdir(ROOT)):
    p = os.path.join(ROOT, sid, "ses-01", "t2w.nii.gz")
    if os.path.isfile(p):
        h = nib.load(p)
        cands.append((int(np.prod(h.shape)), sid, p, tuple(int(v) for v in h.shape)))
if not cands:
    print("FATAL: no released T4 subjects found", file=sys.stderr); sys.exit(2)

max_vox = max(c[0] for c in cands)
largest = sorted([c for c in cands if c[0] == max_vox], key=lambda c: c[1])
# Deterministic selection: the max-voxel subject first (it is the "largest" the gate requires),
# then the lowest-numbered subjects, never a random draw.
picked, seen = [], set()
for c in [largest[-1]] + sorted(cands, key=lambda c: c[1]):
    if c[1] not in seen:
        picked.append(c); seen.add(c[1])
    if len(picked) >= n_want:
        break

homogeneous = len({c[0] for c in cands}) == 1
print(f"released subjects n={len(cands)}  max_voxels={max_vox}  homogeneous={homogeneous}")
print(f"selected: {[c[1] for c in picked]}")

tmp = os.path.join(D, "timing_out")
os.makedirs(tmp, exist_ok=True)
rows, errs = [], []
for vox, sid, t2, shape in picked:
    out = os.path.join(tmp, f"{sid}.nii.gz")
    if os.path.exists(out):
        os.remove(out)
    cmd = ["apptainer", "exec", "--nv", "--bind", f"{FOMO_ROOT}:{FOMO_ROOT}", sif,
           "python", "/app/predict.py", "--t2", t2, "--output", out]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=budget * 4)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc = -9
        proc = None
    el = time.time() - t0
    row = {"sid": sid, "voxels": vox, "input_shape": list(shape), "wall_sec": round(el, 3), "rc": rc}
    if rc != 0:
        row["error"] = "TIMEOUT" if rc == -9 else ((proc.stderr or "").strip().splitlines() or [""])[-1]
        errs.append(f"{sid}: container rc={rc}")
    elif not os.path.isfile(out):
        row["error"] = "no output file"
        errs.append(f"{sid}: container reported success but wrote no output")
    else:
        im_in, im_out = nib.load(t2), nib.load(out)
        arr = np.asarray(im_out.dataobj)
        labs = sorted(int(v) for v in np.unique(arr))
        row.update({
            "output_shape": list(int(v) for v in im_out.shape),
            "dims_match": list(im_out.shape) == list(im_in.shape),
            # The GATE uses a 1e-5 mm tolerance; bitwise equality is recorded separately but is
            # NOT the pass condition. write_seg_nii passes the reference affine AND header
            # through nibabel, which recomputes the qform quaternion on save, so an exact-bit
            # requirement risks a FALSE failure that says nothing about the contract. 1e-5 mm is
            # ten thousand times finer than the 0.488 mm voxel. Fixed before any measurement.
            "affine_match": bool(np.allclose(im_out.affine, im_in.affine, rtol=0, atol=1e-5)),
            "affine_exact_bitwise": bool(np.array_equal(im_out.affine, im_in.affine)),
            "affine_max_abs_delta": float(np.max(np.abs(im_out.affine - im_in.affine))),
            "labels": labs,
            "labels_subset_012": set(labs) <= {0, 1, 2},
            "has_nan_or_inf": bool(np.isnan(arr).any() or np.isinf(arr).any()),
            "fg_voxels": int((arr > 0).sum()),
        })
        if not row["dims_match"]:
            errs.append(f"{sid}: output dims {row['output_shape']} != input {list(im_in.shape)}")
        if not row["affine_match"]:
            errs.append(f"{sid}: output affine differs from input affine by "
                        f"{row['affine_max_abs_delta']:.3e} mm (tolerance 1e-5)")
        if not row["labels_subset_012"]:
            errs.append(f"{sid}: labels {labs} not a subset of {{0,1,2}}")
        if row["has_nan_or_inf"]:
            errs.append(f"{sid}: output contains nan/inf")
        if el >= budget:
            errs.append(f"{sid}: wall {el:.3f}s >= budget {budget}s")
    print(f"  [{sid}] rc={rc} wall={el:.2f}s " + json.dumps({k: row[k] for k in row if k in
          ("labels", "dims_match", "affine_match", "fg_voxels")}), flush=True)
    rows.append(row)

timings = [r["wall_sec"] for r in rows if r["rc"] == 0]
worst = max(timings) if timings else None
# Marginal cost against the 23.74 s/member + 18.2 s model, using this run's own worst case.
model_est = 23.74 * n_members + 18.2
out = {
    "gate": "G-TIMING",
    "budget_sec": budget,
    "n_cases": len(rows),
    "n_cases_ok": len(timings),
    "released_set_homogeneous": homogeneous,
    "largest_subject_included": picked[0][1],
    "max_voxels": max_vox,
    "worst_timing_sec": worst,
    "median_timing_sec": float(np.median(timings)) if timings else None,
    "cost_model_est_sec": round(model_est, 2),
    "cost_model": "23.74 s/member + 18.2 s fixed",
    "measured_minus_model_sec": round(worst - model_est, 2) if worst is not None else None,
    "implied_marginal_sec_per_member": round((worst - 18.2) / n_members, 2) if worst is not None else None,
    "rows": rows,
    "errors": errs,
}
if len(rows) < 5:
    out["errors"].append(f"only {len(rows)} timing cases, gate requires >= 5")
out["verdict"] = "PASS" if not out["errors"] else "FAIL"
json.dump(out, open(os.path.join(D, "gate_timing.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
sys.exit(0 if not out["errors"] else 1)
PYEOF
    RC_TIMING=$?
    echo "G-TIMING rc=${RC_TIMING}"
fi

# ── GATE 6: official validator ──────────────────────────────────────────────────────────────
if [ -n "$RC_TIMING" ] && [ "$RC_TIMING" -eq 0 ]; then
    echo
    echo "################ GATE 6 — official validator (--no-gpu) ################"
    ( cd "$R/official_validator" && python3 container_validator/validate.py \
          --task task4 --sif "$SIF" --no-gpu ) > "$D/official_validator.log" 2>&1
    RC_VALIDATOR=$?
    cat "$D/official_validator.log"
    echo "official validator rc=${RC_VALIDATOR}"
fi

# ── assemble the machine-readable verdict from the gates' OWN FILES, never from this log ────
echo
echo "### assembling $RES ###"
SIF_SHA=$(sha256sum "$SIF" | awk '{print $1}')
SIF_BYTES=$(stat -c%s "$SIF")
python3 - "$D" "$RES" "$SIF" "$SIF_SHA" "$SIF_BYTES" "$NODE" "$ARM" "$FOLDS" "$N_MEMBERS" \
        "${RC_FORBIDDEN:-null}" "${RC_STEM:-null}" "${RC_CONFORM:-null}" "${RC_EQUIV:-null}" \
        "${RC_TIMING:-null}" "${RC_VALIDATOR:-null}" "$FORBIDDEN_SHA" <<'PYEOF'
import json, os, sys, time
(D, RES, sif, sif_sha, sif_bytes, node, arm, folds, n_members,
 rc_forb, rc_stem, rc_conf, rc_equiv, rc_time, rc_val, forbidden) = sys.argv[1:17]


def n(x):
    return None if x in ("", "null") else int(x)


def load(p):
    fp = os.path.join(D, p)
    if not os.path.isfile(fp):
        return None
    try:
        return json.load(open(fp))
    except Exception as e:
        return {"_unreadable": str(e)}


stem = load("gate_stem.json")
conf = load("gate_conform.json")
timing = load("gate_timing.json")
equiv = load("t4_kfold3_cxxmodal_equivalence_result.json")

rcs = {"G_forbidden": n(rc_forb), "G_stem": n(rc_stem), "G_conform": n(rc_conf),
       "G_equiv": n(rc_equiv), "G_timing": n(rc_time), "official_validator": n(rc_val)}
doc = {
    "schema": "t4_open_gates/1",
    "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "plan": "19-09",
    "node": node,
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "sif_path": sif,
    "sif_sha256": sif_sha,
    "sif_bytes": int(sif_bytes),
    "arm": arm,
    "folds": folds,
    "n_members": int(n_members),
    "forbidden_sha256": forbidden,
    "built_digest_is_forbidden": sif_sha == forbidden,
    "rcs": rcs,
    "n_gates": len(rcs),
    "n_gates_rc0": sum(1 for v in rcs.values() if v == 0),
    "gate_stem": stem,
    "gate_conform": conf,
    "gate_timing": {k: v for k, v in (timing or {}).items() if k != "rows"} if timing else None,
    "gate_timing_rows": (timing or {}).get("rows") if timing else None,
    "gate_equiv": {k: v for k, v in (equiv or {}).items() if k != "rows"} if equiv else None,
}
doc["timing_worst_sec"] = (timing or {}).get("worst_timing_sec") if timing else None
doc["n_timing_cases"] = (timing or {}).get("n_cases") if timing else None
doc["equiv_worst_max_abs_logit_delta"] = (equiv or {}).get("worst_max_abs_logit_delta") if equiv else None
doc["equiv_logit_tol"] = (equiv or {}).get("logit_tol") if equiv else None
doc["v3_digest_absent"] = (stem or {}).get("v3_digest_absent") if stem else None
doc["all_gates_rc0"] = all(v == 0 for v in rcs.values())
doc["verdict"] = "PASS" if (doc["all_gates_rc0"] and not doc["built_digest_is_forbidden"]) else "FAIL"
json.dump(doc, open(RES, "w"), indent=1)
print(json.dumps({k: v for k, v in doc.items()
                  if k not in ("gate_stem", "gate_conform", "gate_timing_rows", "gate_equiv")}, indent=1))
PYEOF
ASSEMBLE_RC=$?

echo
echo "================ T4 K-FOLD CXXMODAL OPEN GATES SUMMARY ================"
echo "rcs: forbidden=${RC_FORBIDDEN:-SKIPPED} stem=${RC_STEM:-SKIPPED} conform=${RC_CONFORM:-SKIPPED} equiv=${RC_EQUIV:-SKIPPED} timing=${RC_TIMING:-SKIPPED} validator=${RC_VALIDATOR:-SKIPPED}"
OVERALL=0
for V in "$RC_FORBIDDEN" "$RC_STEM" "$RC_CONFORM" "$RC_EQUIV" "$RC_TIMING" "$RC_VALIDATOR"; do
    if [ -z "$V" ] || [ "$V" -ne 0 ]; then OVERALL=1; fi
done
if [ "$ASSEMBLE_RC" -ne 0 ]; then
    echo "FATAL: could not assemble $RES (rc=$ASSEMBLE_RC) — a gate result that was not written is not a gate result." >&2
    OVERALL=1
fi
[ -f "$RES" ] || { echo "FATAL: $RES was not written" >&2; OVERALL=1; }
if [ "$OVERALL" -eq 0 ]; then echo "ALL SIX GATES PASSED."; else echo "GATE(S) FAILED OR SKIPPED — see $RES"; fi
date -u
exit $OVERALL
