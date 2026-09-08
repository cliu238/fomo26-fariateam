#!/usr/bin/env python3
"""
T5 CUE-FREE FROZEN PROBE — settles "is there ANY cue-free signal in the released T5 data?"

RUNS INSIDE the SHIPPED task5.sif, read-only. NOTHING is submitted, NOTHING is rebuilt,
NOTHING is trained: torch.no_grad() everywhere, no optimizer, no checkpoint write.

BACKGROUND. The released T5 set (n=48, 24 case / 24 control) carries a severe preprocessing
shortcut: the container crops to a fixed 128-VOXEL box, so subjects whose RAS-axis-1 voxel
count is < 128 receive a zero PAD BAND, and 14 of the 15 padded subjects are CONTROLS. The fed
voxel count on axis 1 alone predicts the label at AUROC 0.84 (native) / 0.92 (0.65 mm conform)
— i.e. our own preprocessing paints the label into the input as a black stripe. The shipped head
scores held-out AUROC 1.0000 internally and 0.4796 (chance) on the hidden validation set.
The only condition measured so far that removes the cue (G6_ax1crop111) gave held-out AUROC
0.5000 on 6 pos / 4 neg = 24 pairs, whose exact null central-95% interval is [0.125, 0.875].
So cue-free signal is neither proven absent nor proven present. That is what this job settles.

DESIGN — a FROZEN probe, not a finetune.
  FEED (primary, "CUEFREE"): resample every subject to 0.65 mm ISOTROPIC (PMG is a mm-scale
    gyral abnormality; 1.0 mm was already shown to make the head degenerate), then crop a
    FIXED-MILLIMETRE box CENTRED ON THE HEAD CENTROID, with the box size chosen by measurement
    so that EVERY subject's imaged head fully covers it => byte-shape-identical tensors,
    ZERO padding anywhere, no label-correlated geometry. Intensity z-score is computed INSIDE
    the fed box (deliberately NOT the container's whole-volume Torch_Normalize, whose statistics
    depend on how much neck/background is in the FOV and would re-import a FOV cue).
  FEED (secondary, "CUEFREE_HARM"): same, but every subject is first blurred to a COMMON
    effective resolution (the cohort's coarsest native spacing, per axis) before resampling, so
    that interpolation blur — which tracks native spacing and is NOT captured by any voxel-count
    scalar — cannot carry the label either.
  FEED (contrast, "NATIVE"): the SHIPPED container feed, byte-for-byte — /app/predict_base
    (v2, no conform) _clsreg_input(128^3): raw RAS -> whole-volume Torch_Normalize -> Torch_Pad
    -> CenterCrop. This is the geometry that carries the cue, so it quantifies how much of the
    apparent internal performance was the cue.
  ENCODER: the frozen v3 stem, run_id=89708, sha256 9919fb1e...dab1 — the SAME pretrained stem
    every shipped container is built on. Global-average-pooled final encoder stage = 320-d
    (feature_dim=320 for resenc_unet_b_clsreg), exactly as cluster/frozen_probe_cls.py.
    NOTE the stem, not the finetuned /app/model.ckpt: the finetuned encoder was trained on these
    48 labels (through the cue), so any cross-validation on its features would be leakage.
    A random-init (Kaiming) encoder of the identical architecture is run as a reference arm.
  CLASSIFIER: L2 logistic regression, NESTED cross-validation (inner loop picks C, outer loop
    estimates performance), repeated 5x5 stratified — see t5_cuefree_stats.py.

CENTRING is chosen by a PRE-REGISTERED, LABEL-BLIND-OUTCOME rule (it uses labels only through
the control scalars, never through any AUROC of the probe itself): two candidate centre
definitions are measured in the census and the one whose CENTRE-OFFSET control scalars leak
least is used. Rationale: the confounded axis is exactly the axis on which the FOV truncates
the head, so a mask-derived centre could itself smuggle the cue back in. If neither centring
is clean the job reports VOID rather than a number.

Outputs (under $R/t5cuefree/):
  census.json      per-subject native geometry, head mask bbox/centroid, both centrings
  choices.json     the chosen centring, the chosen box, and the proof that nobody padded
  features.npz     X_<arm> [48, 320] (+ all-stage pooled features), y, sids
  scalars.json     every geometry scalar per arm, computed ON THE FED TENSORS
  stats.json       written by t5_cuefree_stats.py (here if sklearn is importable, else on the Mac)
"""

import hashlib
import inspect
import json
import os
import sys
import time

sys.path.insert(0, "/app")                       # SHIPPED predict_base (v2) wins the import
import nibabel as nib                            # noqa: E402
import numpy as np                               # noqa: E402
import torch                                     # noqa: E402
import torch.nn.functional as F                  # noqa: E402

import predict_base as PB                        # noqa: E402  /app/predict_base.py (v2, shipped)

from asparagus.modules.networks.resenc_unet import resenc_unet_b_clsreg          # noqa: E402
from asparagus.pipeline.auto_configuration.checkpoint import (                   # noqa: E402
    load_checkpoint_state_dict,
)

R = "/scratch/<cluster-user>/cliu238/fomo26"
RAW = R + "/task_raw/Task_5/preprocessed"
LABELS_CSV = R + "/raw_labels/CLS003_FOMO26_Polymicrogyria/labels.csv"
ASP = R + "/processed_data/CLS003_FOMO26_Polymicrogyria"
STEM = os.environ["T5CF_STEM"]
# ── STEM SHA / OUTPUT DIR ────────────────────────────────────────────
# Both default to EXACTLY the v3 constants, so an unset-env run is byte-identical to today.
STEM_SHA = os.environ.get(
    "T5CF_STEM_SHA", "9919fb1e300e3afff17313821b72d14d4a9d41a18aadb32ae25a482ef1c8dab1"
)
W = R + "/t5cuefree"          # the SCRIPT dir — the slurm invokes $W/t5_cuefree_probe.py.
                              # Never repoint this; repoint OUT instead.
# OUT is the OUTPUT dir. It defaults to W (today's behaviour), but MUST be redirected for any
# non-v3 stem: choices.json / census.json / scalars.json / features.npz under $W are the v3
# probe's artifacts, and the shipped Methods task5_probe.sif was fitted from them. Separating
# the script dir from the output dir is what makes a second stem safe to run here.
OUT = os.environ.get("T5CF_OUT", W)

# ══ OPT-IN CROP RE-ANCHORING SCREEN ═══════════════════════════════
# EVERYTHING below is inert when T5CF_ANCHOR is unset: the two-candidate pre-registered
# selection, the box search, the five arms and every written artifact are byte-for-byte today's.
#
#   T5CF_ANCHOR   unset (default) => today's behaviour. "C_peakarea" => the anchor under test,
#                 with the box size PINNED at 160 voxels and the largest-feasible-box search
#                 BYPASSED (a smaller box would change the fed content and make the comparison
#                 against v3 not like-for-like; fit_probe_head.check_choices would also reject
#                 the head on box_vox/box_mm).
#   T5CF_PHASE    unset/"full" (default) => today's end-to-end behaviour. "census" => STOP
#                 immediately before load_encoder: no encoder is constructed, no forward is run,
#                 no features.npz is written. The cheap measurement gates the expensive one.
#   T5CF_PREREG   the COMMITTED pre-registration; its Delta grid, offset grid and power_basis are
#                 read from it and asserted against the literals below, never re-typed.
ANCHOR = os.environ.get("T5CF_ANCHOR") or None
PHASE = (os.environ.get("T5CF_PHASE") or "full").strip().lower()
PINNED_BOX_VOX = 160
DELTA_GRID_MM = [0, 2, -2, 5, -5, 10, -10, 20, -20, 30, -30]
OFFSET_GRID_MM = [0, 1, -1, 2, -2, 2.5, -2.5, 5, -5, 10, -10, 15, -15, 20, -20, 30, -30]
JITTER_FATAL_VOX = 3
MDE_BAND_SIGMA = 0.545        # 0.38532 * sqrt(2): the mean separation that moves AUROC to 0.65


def _mount_norm(p):
    """Normalise the /weka/scratch <-> /scratch mount alias, exactly as
    cluster/open_track/open_build_guard.sh's og__canon does. Without this a string compare can
    be smuggled past by the other spelling of the same directory."""
    p = os.path.realpath(os.path.abspath(p))
    if p.startswith("/weka/scratch/"):
        return "/scratch/" + p[len("/weka/scratch/"):]
    if p == "/weka/scratch":
        return "/scratch"
    return p


# ── B3a FAIL-FAST. DETECTION IS NOT PREVENTION on an irreplaceable artifact. ───────────────
# $W/{features.npz,scalars.json,stats.json,census.json,choices.json} are the v3 probe's
# artifacts and the SHIPPED Methods task5_probe.sif was fitted from them; census.json and
# choices.json exist NOWHERE ELSE — not in git (cluster/t5cuefree/README.md:55-59 records
# choices.json's deliberate absence from the repo). T5CF_OUT defaults to W, so an unset
# T5CF_OUT — or `apptainer --cleanenv`, or a site-wide APPTAINER_CLEANENV=1 stripping it back
# to the default — would overwrite them IN PLACE. Refuse before makedirs, before anything.
if ANCHOR and _mount_norm(OUT) == _mount_norm(W):
    raise SystemExit(
        "FATAL(260817-ie2): T5CF_ANCHOR=%s but the OUTPUT dir resolves onto the PROTECTED v3 "
        "probe directory.\n  T5CF_OUT resolves to : %s\n  protected v3 dir      : %s\n"
        "census.json and choices.json exist ONLY there. Set T5CF_OUT to a NEW directory "
        "(the wrapper uses $R/t5cuefree_reanchor/out)." % (ANCHOR, _mount_norm(OUT),
                                                          _mount_norm(W)))

os.makedirs(OUT, exist_ok=True)

ISO = 0.65                    # mm, the primary common isotropic spacing
BOX_CAND = (160, 128, 96, 64)  # candidate fed side lengths in VOXELS; all multiples of 32
                               # (resenc_unet_b downsamples by 2 five times => /32 must be exact)
NATIVE_TARGET = (128, 128, 128)  # PB.CLSREG_TARGET — the shipped crop
# Declared at module scope so choices.json can be written on the census-phase path too, where
# the forwards loop (and its local ARMS) is never reached. ALL FIVE are load-bearing:
# fit_probe_head.py reads CUEFREE_rand, CUEFREE_HARM_v3 and NATIVE_v3 unconditionally.
ARMS_DECL = ("CUEFREE_v3", "CUEFREE_rand", "CUEFREE_HARM_v3", "NATIVE_v3", "NATIVE_rand")
# Census-computed rows mirrored verbatim into every CUEFREE scalar row on the FULL path. The two
# criterion scalars come first; the rest are the pre-registered per-subject diagnostics.
MIRRORED_CENSUS_KEYS = (
    "mask_in_box_frac", "mask_in_box_centroid_mm_ax1",
    "mask_in_box_frac_Acentroid", "mask_in_box_centroid_mm_ax1_Acentroid",
    "mask_in_box_empty", "mask_in_box_empty_Acentroid",
    "anchor_shift_mm_ax1", "anchor_jitter_vox", "anchor_jitter_indeterminate",
    "anchor_at_profile_edge", "anchor_peak_prominence", "anchor_rival_gap_vox",
    "vertex_touches_boundary", "mask_bbox_half_extent_vox",
    "origin_vox_C", "origin_vox_Acentroid", "feasible_C", "feasible_Acentroid",
    "slack_mm_ax1", "shift_room_mm_ax1", "anchor_j_star_vox")
MASK_REL_THR = 0.15           # head mask = vol > MASK_REL_THR * p99(vol>0)
VERTEX_GAP_MM = 10.0          # centring B: box's superior face sits this far below the vertex


# ─── metrics ────────────────────────────────────────────────────────────────────────────

def auroc(y, s):
    """Mann-Whitney AUROC with proper midrank tie handling. A CONSTANT s gives exactly 0.5."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n1, n0 = len(pos), len(neg)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


# ─── re-anchoring screen: module + pre-registration loading, and the fed-content scalars ──
#
# The AUROC used by the power block is the SAME Mann-Whitney implementation as the rest of the
# project. It is imported from t5_cuefree_stats when that module is reachable inside the image,
# and otherwise falls back to THIS file's own `auroc` above, which is the identical rank formula
# with identical midrank tie handling. Which path was taken is RECORDED, never assumed.
# There is no scikit-learn and no scipy anywhere on this path — the sweep is pure numpy on a
# boolean array.

def _resolve_auroc():
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from t5_cuefree_stats import auroc as _a                          # noqa: PLC0415
        return _a, "t5_cuefree_stats.auroc"
    except Exception:                                                     # noqa: BLE001
        return auroc, "t5_cuefree_probe.auroc (identical Mann-Whitney rank formula)"


def _load_anchor_module():
    """Load containers/t5_probe_anchor.py BY ABSOLUTE PATH.

    NEVER by name: `sys.path.insert(0, "/app")` at the top of this file makes a name import
    resolve against the SHIPPED image first, which is exactly the substitution the byte gate
    exists to prevent."""
    import importlib.util                                                 # noqa: PLC0415
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.environ.get("T5CF_ANCHOR_MODULE"),
             os.path.join(here, "t5_probe_anchor.py"),
             os.path.join(here, "containers", "t5_probe_anchor.py")]
    for p in cands:
        if p and os.path.isfile(p):
            spec = importlib.util.spec_from_file_location("t5_probe_anchor_screen", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            print("  anchor module: %s (sha256 %s)"
                  % (p, hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]))
            return mod, p, hashlib.sha256(open(p, "rb").read()).hexdigest()
    raise SystemExit("FATAL(260817-ie2): t5_probe_anchor.py not found; tried %s" % cands)


def _load_prereg():
    """Read the COMMITTED pre-registration and ASSERT this file's grids against it, so a literal
    here can never silently diverge from the criterion that was fixed before any number."""
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.environ.get("T5CF_PREREG") or os.path.join(here, "PREREG_20260817.json")
    if not os.path.isfile(p):
        raise SystemExit("FATAL(260817-ie2): pre-registration not found at %s. The census power "
                         "block copies power_basis from it and must not invent one." % p)
    pr = json.load(open(p))
    g = pr["G_criterion_power_protocol"]
    if list(g["delta_grid_mm"]) != list(DELTA_GRID_MM):
        raise SystemExit("FATAL: delta grid drift — prereg %s vs code %s"
                         % (g["delta_grid_mm"], DELTA_GRID_MM))
    if [float(v) for v in g["offset_grid_mm"]] != [float(v) for v in OFFSET_GRID_MM]:
        raise SystemExit("FATAL: offset grid drift — prereg %s vs code %s"
                         % (g["offset_grid_mm"], OFFSET_GRID_MM))
    if list(pr["criterion_scalars"]) != ["mask_in_box_frac", "mask_in_box_centroid_mm_ax1"]:
        raise SystemExit("FATAL: criterion scalars drift — prereg %s" % pr["criterion_scalars"])
    return pr, p, hashlib.sha256(open(p, "rb").read()).hexdigest()


def _origin_for(centre, nvox):
    """The crop origin the feed uses: round(centre - N/2) per axis. Same rule as
    containers/t5_probe_feed.assemble_box and as zbox() below."""
    return [int(round(float(centre[a]) - nvox / 2.0)) for a in range(3)]


def _box_in_array(origin, nvox, shape):
    """Per-axis feasibility for the PINNED box: 0 <= o and o + N <= dim."""
    return [bool(origin[a] >= 0 and origin[a] + nvox <= int(shape[a])) for a in range(3)]


def _mask_in_box(m, origin, nvox):
    """The two FED-CONTENT criterion scalars, read off the head mask inside the crop.

    Returns (frac, centroid_mm_ax1, empty, in_array). `frac` is what fraction of the fed box is
    head; `centroid_mm_ax1` is the mean axis-1 index of the head voxels IN THE CROP'S OWN FRAME,
    in mm — both invariant to where the acquired slab starts and how big it is, and both
    readable off the fed voxels. That is why they, and not centre_mm_ax1 / origin_vox_ax1, are
    the pre-registered criterion. A box that leaves the array returns (None, None, None, False)
    rather than a clamped number: clamping would invent a measurement.
    """
    if not all(_box_in_array(origin, nvox, m.shape)):
        return None, None, None, False
    crop = m[origin[0]:origin[0] + nvox,
             origin[1]:origin[1] + nvox,
             origin[2]:origin[2] + nvox]
    tot = int(crop.sum())
    frac = float(crop.mean())
    if tot == 0:
        return frac, None, True, True
    per_j = crop.sum(axis=(0, 2)).astype(np.float64)
    cen_mm = float(ISO * float((per_j * np.arange(nvox)).sum()) / float(tot))
    return frac, cen_mm, False, True


def _finite_or_none(x):
    """Keep census.json STRICT JSON: an infinite jitter becomes null and is flagged separately,
    so a reader cannot mistake `Infinity` for a measured number."""
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return None
    return xf if np.isfinite(xf) else None


def _ols_slope(xs, ys):
    """Per-subject OLS slope of a scalar against the axis-1 offset, in units per mm."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if xs.size < 2:
        return None
    xm, ym = xs.mean(), ys.mean()
    den = float(((xs - xm) ** 2).sum())
    if den <= 0.0:
        return None
    return float(((xs - xm) * (ys - ym)).sum() / den)


# ─── labels ─────────────────────────────────────────────────────────────────────────────

def load_labels():
    """Parse the raw label CSV exactly as cluster/g3_t5_sanity.py / t5_geometry_probe.py do."""
    import csv
    lab = {}
    with open(LABELS_CSV) as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            if "/preprocessed/" in row[0]:
                sid = row[0].split("/preprocessed/")[-1].split("/")[0]
                try:
                    lab[sid] = int(float(row[1].strip()))
                except ValueError:
                    pass
    return lab


def crosscheck_asparagus_labels(lab, sids, n_each=3):
    """Independent label cross-check against the asparagus .pt copy (obj[1] = the label).
    Only a spot check: each .pt holds the full volume, so all 48 would be ~10 GB of IO."""
    import glob
    pos = [s for s in sids if lab[s] == 1][:n_each]
    neg = [s for s in sids if lab[s] == 0][:n_each]
    out, ok = {}, True
    for sid in pos + neg:
        hits = glob.glob(ASP + "/**/*%s*" % sid, recursive=True)
        pt = [h for h in hits if h.endswith(".pt")]
        if not pt:
            out[sid] = "no .pt found"
            continue
        obj = torch.load(pt[0], map_location="cpu", weights_only=False)
        y = int(obj[1].squeeze().item()) if isinstance(obj, list) else None
        out[sid] = {"asparagus_label": y, "csv_label": lab[sid], "file": os.path.basename(pt[0])}
        if y is not None and y != lab[sid]:
            ok = False
    return out, ok


# ─── geometry operators (self-contained; the shipped v2 image has no resampler) ──────────

def resample_to_spacing(vol, src, tgt, mode="trilinear"):
    """Same contract as containers/predict_base.py:_resample_to_spacing (v3): exact identity —
    the same object, no interpolation — when the computed output shape equals the input shape."""
    src_shape = tuple(int(s) for s in vol.shape)
    if any(s <= 0 for s in src):
        return vol
    new_shape = tuple(max(1, int(round(n * (s / t)))) for n, s, t in zip(src_shape, src, tgt))
    if new_shape == src_shape:
        return vol
    return F.interpolate(vol[None, None].float(), size=new_shape, mode=mode,
                         align_corners=False)[0, 0]


def gaussian_blur_3d(vol, sigmas_vox):
    """Separable Gaussian blur, sigma in VOXELS per axis. torch-only (no scipy dependency)."""
    x = vol[None, None].float()
    for ax, sg in enumerate(sigmas_vox):
        if sg <= 1e-3:
            continue
        rad = max(1, int(np.ceil(3.0 * sg)))
        t = torch.arange(-rad, rad + 1, dtype=torch.float32)
        k = torch.exp(-0.5 * (t / sg) ** 2)
        k = k / k.sum()
        shape = [1, 1, 1, 1, 1]
        shape[2 + ax] = k.numel()
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - ax)] = rad
        pad[2 * (2 - ax) + 1] = rad
        x = F.conv3d(F.pad(x, pad, mode="replicate"), k.view(shape))
    return x[0, 0]


def head_mask(vol):
    """Threshold head mask + its bbox and centroid, in VOXEL units of `vol`'s own grid.
    scipy is used for the largest-connected-component cleanup when available; the fallback is
    the bare threshold (recorded in the census either way)."""
    v = vol.numpy() if torch.is_tensor(vol) else vol
    fg = v[v > 0]
    p99 = float(np.percentile(fg, 99.0)) if fg.size else float(v.max())
    m = v > (MASK_REL_THR * p99)
    how = "threshold"
    try:
        from scipy import ndimage as ndi
        m2 = ndi.binary_opening(m, ndi.generate_binary_structure(3, 1), iterations=2)
        lab, n = ndi.label(m2)
        if n >= 1:
            sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
            m = lab == (1 + int(np.argmax(sizes)))
            how = "threshold+opening+largestCC"
    except Exception as exc:                                            # noqa: BLE001
        how = "threshold (scipy unavailable: %s)" % str(exc)[:60]
    idx = [np.where(m.any(axis=tuple(a for a in (0, 1, 2) if a != ax)))[0] for ax in (0, 1, 2)]
    bbox = [(int(i[0]), int(i[-1])) for i in idx]
    coords = np.array(np.nonzero(m), dtype=np.float64)
    centroid = tuple(float(c) for c in coords.mean(axis=1))
    return m, bbox, centroid, how, p99


# ─── encoder ────────────────────────────────────────────────────────────────────────────

def _strip(sd):
    out = {}
    for k, v in sd.items():
        k2 = k[len("model."):] if k.startswith("model.") else k
        k2 = k2.replace("_orig_mod.", "")
        out[k2] = v
    return out


def load_encoder(ckpt_path=None, seed=1234):
    """ckpt_path=None → a random-init (Kaiming) reference encoder of the identical architecture.
    No file is ever written. Everything is frozen + eval."""
    torch.manual_seed(seed)
    model = resenc_unet_b_clsreg(input_channels=1, output_channels=2, dimensions="3D")
    if ckpt_path is not None:
        sd = _strip(load_checkpoint_state_dict(ckpt_path))
        enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
        if not enc:
            raise SystemExit("FATAL: no encoder.* keys in %s" % ckpt_path)
        missing, unexpected = model.encoder.load_state_dict(enc, strict=False)
        print("  encoder load: %d encoder keys | missing=%d unexpected=%d"
              % (len(enc), len(missing), len(unexpected)))
        if missing or unexpected:
            print("  missing: %s" % list(missing)[:6])
            print("  unexpected: %s" % list(unexpected)[:6])
            raise SystemExit("FATAL: v3 stem did not load exactly into the encoder — probe VOID")
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return model


@torch.no_grad()
def pooled_features(model, x):
    """x: (1,1,N,N,N). Returns (primary_320d, all_stages_concat) as float32 numpy."""
    skips = model._encode(x)
    per = [s.mean(dim=(2, 3, 4)).squeeze(0).float().cpu().numpy() for s in skips]
    return per[-1].astype(np.float32), np.concatenate(per).astype(np.float32), \
        [list(s.shape) for s in skips]


# ─── main ───────────────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    os.makedirs(W, exist_ok=True)
    nthr = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    torch.set_num_threads(nthr)
    print("torch %s | threads %d | cuda %s" % (torch.__version__, nthr, torch.cuda.is_available()))
    print("GUARD /app/predict_base.clsreg_logits params: %s"
          % list(inspect.signature(PB.clsreg_logits).parameters))
    assert "target_spacing" not in inspect.signature(PB.clsreg_logits).parameters, \
        "FATAL: /app/predict_base is not the shipped v2 — the NATIVE contrast arm would be wrong"
    print("GUARD shipped Torch_Normalize source (the container's whole-volume z-score):")
    try:
        from gardening_tools.modules.transforms.normalize import Torch_Normalize
        print("\n".join("      " + ln for ln in
                        inspect.getsource(Torch_Normalize).splitlines()[:28]))
    except Exception as exc:                                             # noqa: BLE001
        print("      (unavailable: %s)" % exc)
    print("resample operator sha256(source) = %s"
          % hashlib.sha256(inspect.getsource(resample_to_spacing).encode()).hexdigest()[:16])

    # ---- re-anchoring screen setup (inert unless T5CF_ANCHOR is set) -------------------
    anchor_mod = anchor_path = anchor_sha = None
    prereg = prereg_path = prereg_sha = None
    AUROC_FN, AUROC_IMPL = auroc, "t5_cuefree_probe.auroc"
    if ANCHOR:
        print("\n" + "=" * 110)
        print("RE-ANCHORING SCREEN — T5CF_ANCHOR=%s  T5CF_PHASE=%s  (quick task 260817-ie2)"
              % (ANCHOR, PHASE))
        print("OUT=%s   (the protected v3 dir %s is NOT this path — checked at import)"
              % (OUT, W))
        print("=" * 110)
        if ANCHOR != "C_peakarea":
            raise SystemExit("FATAL(260817-ie2): the pre-registered anchor under test is "
                             "C_peakarea; T5CF_ANCHOR=%r is not pre-registered and a different "
                             "anchor needs a NEW pre-registration." % ANCHOR)
        anchor_mod, anchor_path, anchor_sha = _load_anchor_module()
        prereg, prereg_path, prereg_sha = _load_prereg()
        AUROC_FN, AUROC_IMPL = _resolve_auroc()
        print("  pre-registration: %s (sha256 %s)" % (prereg_path, prereg_sha[:16]))
        print("  AUROC implementation: %s" % AUROC_IMPL)
        print("  box size PINNED at %d voxels (%.1f mm); the largest-feasible-box search is "
              "BYPASSED" % (PINNED_BOX_VOX, PINNED_BOX_VOX * ISO))
        print("  Delta grid (mm): %s" % DELTA_GRID_MM)
        print("  offset grid (mm): %s" % OFFSET_GRID_MM)

    # ---- labels -----------------------------------------------------------------------
    lab = load_labels()
    import glob
    subs = []
    for sid in sorted(os.listdir(RAW)):
        f = glob.glob(RAW + "/" + sid + "/*/t1.nii.gz")
        if f and sid in lab:
            subs.append((sid, f[0]))
    sids = [s for s, _ in subs]
    y = np.array([lab[s] for s in sids], dtype=int)
    print("\nLABEL SOURCE (primary): %s" % LABELS_CSV)
    print("IMAGE SOURCE          : %s/<sid>/<ses>/t1.nii.gz" % RAW)
    print("n=%d  pos(case)=%d  neg(control)=%d" % (len(sids), int(y.sum()), int((1 - y).sum())))
    if not (len(sids) == 48 and y.sum() == 24 and (1 - y).sum() == 24):
        raise SystemExit("FATAL: expected 48 subjects 24/24, got n=%d %d/%d"
                         % (len(sids), y.sum(), (1 - y).sum()))
    xc, xc_ok = crosscheck_asparagus_labels(lab, sids)
    print("LABEL CROSS-CHECK vs the asparagus copy %s: %s" % (ASP, "AGREE" if xc_ok else "DISAGREE"))
    for k, v in xc.items():
        print("   %s %s" % (k, v))
    if not xc_ok:
        raise SystemExit("FATAL: label sources disagree — probe VOID")

    # ---- census (no forwards; this is what picks the centring and the box) --------------
    print("\n" + "=" * 110)
    print("CENSUS — native geometry + head mask on the %.2f mm grid" % ISO)
    print("=" * 110)
    def iso_volume(path):
        """Load RAS, resample to the common isotropic grid. Recomputed per use rather than
        cached, so peak RSS stays at one volume instead of 48."""
        d, ras, _ = PB._load_ras(path)
        # FIX 2026-08-03: shipped task5.sif predates the geometry fix and has no
        # PB._spacing_of; it is a one-liner over the nibabel header. Inlined so the
        # probe keeps running in the OLD container, which the assert above requires.
        sp = tuple(float(z) for z in ras.header.get_zooms()[:3])
        t = torch.from_numpy(np.ascontiguousarray(d)).float()
        return resample_to_spacing(t, sp, (ISO, ISO, ISO)), sp, d.shape

    census = {}
    for k, (sid, path) in enumerate(subs, 1):
        v, sp, nshape = iso_volume(path)
        m, bbox, cen, how, p99 = head_mask(v)
        touch = [int(bbox[a][0] <= 1 or bbox[a][1] >= v.shape[a] - 2) for a in range(3)]
        cA = list(cen)          # centring A: head-mask centroid
        cB = list(cen)          # centring B: axis-2 vertex-anchored (resolved once N is known)
        census[sid] = dict(
            y=int(lab[sid]), native_shape=[int(s) for s in nshape],
            native_spacing=[round(float(s), 4) for s in sp],
            native_mm=[round(float(s) * n, 1) for s, n in zip(sp, nshape)],
            iso_shape=[int(s) for s in v.shape],
            mask_how=how, mask_p99=p99,
            mask_bbox_vox=[list(b) for b in bbox],
            mask_mm=[round((b[1] - b[0] + 1) * ISO, 1) for b in bbox],
            mask_touches_boundary=touch,
            centroid_vox=[round(c, 2) for c in cA],
            vertex_vox=int(bbox[2][1]),
            centreA=[round(c, 2) for c in cA], centreB=[round(c, 2) for c in cB],
        )

        # ── THE WHOLE CENSUS-PHASE MEASUREMENT (C1) ──────────────────────────────────────
        # It lives HERE, inside the census loop, because this is the ONLY place the head-mask
        # ARRAY `m` is in scope — it is deleted three lines below and never rebuilt. Doing it
        # here also puts every expensive-phase precondition strictly BEFORE load_encoder, so a
        # screen that cannot discriminate costs one CPU hour instead of five.
        if ANCHOR:
            NVp = PINNED_BOX_VOX
            shape = [int(s) for s in v.shape]
            j_star, adiag = anchor_mod.axis1_peak_area_index(m, int(bbox[2][1]), iso_mm=ISO)

            cC = list(cen)
            cC[1] = float(j_star)
            o_A = _origin_for(cen, NVp)          # the counterfactual A_centroid origin
            o_C = _origin_for(cC, NVp)           # the anchored origin actually under test
            feas_A = _box_in_array(o_A, NVp, shape)
            feas_C = _box_in_array(o_C, NVp, shape)

            fracC, cenmmC, emptyC, inarrC = _mask_in_box(m, o_C, NVp)
            fracA, cenmmA, emptyA, _inarrA = _mask_in_box(m, o_A, NVp)

            # anchor freedom on axis 1: total room in the array, and the largest displacement
            # from the A_centroid origin that keeps the PINNED box inside it.
            slack_mm = ISO * max(0, shape[1] - NVp)
            shift_room_mm = ISO * max(0, max(o_A[1], shape[1] - NVp - o_A[1]))

            # THE DELTA SWEEP — pure numpy on a boolean array; no scikit-learn, no scipy.
            sweep = {}
            if inarrC:
                for d in OFFSET_GRID_MM:
                    o1d = o_C[1] + int(round(float(d) / ISO))
                    key = repr(float(d))
                    if o1d < 0 or o1d + NVp > shape[1]:
                        sweep[key] = {"skipped": True}
                        continue
                    f_, c_, e_, ok_ = _mask_in_box(m, [o_C[0], o1d, o_C[2]], NVp)
                    if not ok_:
                        sweep[key] = {"skipped": True}
                        continue
                    sweep[key] = {"skipped": False, "origin_ax1": int(o1d),
                                  "mask_in_box_frac": f_,
                                  "mask_in_box_centroid_mm_ax1": c_, "empty": bool(e_)}

            jitter = _finite_or_none(adiag.get("anchor_jitter_vox"))
            census[sid].update(
                anchor=ANCHOR, anchor_j_star_vox=float(j_star),
                anchored_centre_vox=[float(x) for x in cC],
                anchor_shift_mm_ax1=float((float(j_star) - float(cen[1])) * ISO),
                anchor_at_profile_edge=bool(adiag["anchor_at_profile_edge"]),
                anchor_jitter_vox=jitter,
                # An UNMEASURABLE jitter is FATAL, not benign: a profile that could not be
                # truncation-probed has not been shown robust, and a gate that silently passes
                # the case it cannot test is not a gate.
                anchor_jitter_indeterminate=bool(jitter is None),
                anchor_jitter_probes_vox=adiag.get("anchor_jitter_probes_vox"),
                anchor_peak_prominence=_finite_or_none(adiag.get("anchor_peak_prominence")),
                anchor_rival_gap_vox=_finite_or_none(adiag.get("anchor_rival_gap_vox")),
                anchor_rival_n=int(adiag.get("anchor_rival_n", 0)),
                anchor_argmax_set_size=int(adiag.get("anchor_argmax_set_size", 0)),
                anchor_support_lo=adiag.get("anchor_support_lo"),
                anchor_support_hi=adiag.get("anchor_support_hi"),
                anchor_profile_len=int(adiag.get("profile_len", 0)),
                # The census's own mask_touches_boundary[2] ORs BOTH ends of axis 2 and must NOT
                # be used raw; only the SUPERIOR end can have truncated the vault the anchor
                # profile is restricted to.
                vertex_touches_boundary=bool(int(bbox[2][1]) >= shape[2] - 2),
                mask_bbox_half_extent_vox=[
                    float(min(cC[a] - max(bbox[a][0], 0), min(bbox[a][1], shape[a] - 1) - cC[a]))
                    for a in range(3)],
                box_vox_pinned=int(NVp),
                origin_vox_C=[int(x) for x in o_C], origin_vox_Acentroid=[int(x) for x in o_A],
                feasible_C=bool(all(feas_C)), feasible_C_per_axis=feas_C,
                feasible_Acentroid=bool(all(feas_A)), feasible_Acentroid_per_axis=feas_A,
                mask_in_box_frac=fracC, mask_in_box_centroid_mm_ax1=cenmmC,
                mask_in_box_empty=(None if emptyC is None else bool(emptyC)),
                mask_in_box_frac_Acentroid=fracA,
                mask_in_box_centroid_mm_ax1_Acentroid=cenmmA,
                mask_in_box_empty_Acentroid=(None if emptyA is None else bool(emptyA)),
                slack_mm_ax1=float(slack_mm), shift_room_mm_ax1=float(shift_room_mm),
                delta_sweep=sweep,
            )

        del v, m
        if k % 8 == 0 or k == len(subs):
            print("  [%2d/%d] %s native %s @ %s -> iso %s  mask_mm %s touch %s (%.0f s)"
                  % (k, len(subs), sid, census[sid]["native_shape"],
                     census[sid]["native_spacing"], census[sid]["iso_shape"],
                     census[sid]["mask_mm"], touch, time.time() - t0), flush=True)

    # centring B needs the box size, so it is resolved jointly with the box below.
    # Feasible half-extent for a centre c on axis a = min(c - lo, hi - c) in voxels, where
    # [lo,hi] is the head-mask bbox INTERSECTED with the array bounds.
    def half_extents(centre_of):
        H = {}
        for sid in sids:
            c = centre_of(sid)
            bb = census[sid]["mask_bbox_vox"]
            sh = census[sid]["iso_shape"]
            H[sid] = [min(c[a] - max(bb[a][0], 0), min(bb[a][1], sh[a] - 1) - c[a])
                      for a in range(3)]
        return H

    cenA = lambda sid: census[sid]["centroid_vox"]                       # noqa: E731

    def cenB_for(nvox):
        def f(sid):
            c = list(census[sid]["centroid_vox"])
            c[2] = census[sid]["vertex_vox"] - VERTEX_GAP_MM / ISO - nvox / 2.0
            return c
        return f

    print("\n" + "=" * 110)
    print("BOX + CENTRING SELECTION (pre-registered rule; uses control scalars only)")
    print("=" * 110)
    cand = {}
    for name, cf in (("A_centroid", lambda n: cenA), ("B_vertex", cenB_for)):
        for nvox in BOX_CAND:
            centre_of = cf(nvox)
            H = half_extents(centre_of)
            worst = min(min(H[s]) for s in sids)
            need = nvox / 2.0
            ok = worst >= need
            # control scalars of the centring itself: the crop centre, and its offset from the
            # array centre, per axis (mm). If the CENTRING leaks the label, so does the crop.
            ctrl = {}
            for a in range(3):
                ctrl["centre_mm_ax%d" % a] = auroc(
                    y, [centre_of(s)[a] * ISO for s in sids])
                ctrl["centre_minus_arraycentre_mm_ax%d" % a] = auroc(
                    y, [(centre_of(s)[a] - census[s]["iso_shape"][a] / 2.0) * ISO for s in sids])
            worst_ctrl = max(abs(v - 0.5) for v in ctrl.values())
            cand["%s|%d" % (name, nvox)] = dict(
                fits=bool(ok), worst_half_vox=round(float(worst), 2), need_half_vox=need,
                ctrl=ctrl, worst_ctrl_dev=round(worst_ctrl, 4))
            print("  %-11s N=%3d (%6.1f mm)  fits=%-5s worst_half=%6.2f need=%5.1f  "
                  "worst |ctrlAUROC-0.5| = %.4f"
                  % (name, nvox, nvox * ISO, ok, worst, need, worst_ctrl))

    feasible = {k: v for k, v in cand.items() if v["fits"]}
    if not feasible:
        json.dump(dict(census=census, candidates=cand), open(OUT + "/choices.json", "w"), indent=1)
        raise SystemExit("VOID-PREPROC: no common anatomical box exists for all 48 subjects at "
                         "any candidate size — the released set has no cue-free feed geometry.")
    # PRE-REGISTERED: take the LARGEST feasible box; among centrings feasible at that box, take
    # the one whose centre-offset control scalars deviate least from 0.5.
    best_n = max(int(k.split("|")[1]) for k in feasible)
    pick = min([k for k in feasible if k.endswith("|%d" % best_n)],
               key=lambda k: feasible[k]["worst_ctrl_dev"])
    cname = pick.split("|")[0]
    NV = best_n
    centre_of = (cenA if cname == "A_centroid" else cenB_for(NV))
    print("\n  CHOSEN: centring %s, box %d^3 voxels = %.1f mm^3 at %.2f mm iso"
          % (cname, NV, NV * ISO, ISO))
    print("  (largest feasible box; tie-break = smallest centring-control leak)")

    # cohort-coarsest native spacing per axis → the harmonisation target
    smax = [max(census[s]["native_spacing"][a] for s in sids) for a in range(3)]
    print("  resolution-harmonisation target (cohort max native spacing) = %s mm" % smax)

    box_size_pinned = False
    if ANCHOR:
        # OVERRIDE, not a re-run of the selection rule. The candidate table above is retained
        # verbatim in choices.json as the A_centroid/B_vertex context, but the box size is
        # PINNED and the centring is the anchor under test — feasibility is ASSERTED below, not
        # optimised. A smaller box would change the FED CONTENT and make the comparison against
        # v3 not like-for-like, and fit_probe_head.check_choices would reject the head on
        # box_vox/box_mm.
        NV = PINNED_BOX_VOX
        cname = ANCHOR
        box_size_pinned = True
        pick = "%s|%d" % (cname, NV)
        centre_of = lambda sid: census[sid]["anchored_centre_vox"]        # noqa: E731
        print("\n  OVERRIDE (T5CF_ANCHOR): centring %s, box PINNED at %d^3 voxels = %.1f mm"
              % (cname, NV, NV * ISO))
        print("  (the largest-feasible-box search above is BYPASSED; its table is kept as "
              "context only)")

    def dump_choices(stage_shapes_obj, stem_sha):
        obj = dict(
            iso=ISO, box_vox=NV, box_mm=NV * ISO, centring=cname, arms=ARMS_DECL,
            vertex_gap_mm=VERTEX_GAP_MM, harmonisation_target_mm=smax,
            native_target=list(NATIVE_TARGET), stage_shapes=stage_shapes_obj,
            candidates=cand, chosen=pick, stem=STEM, stem_sha256=stem_sha,
            label_source=LABELS_CSV, image_source=RAW, label_crosscheck=xc)
        if ANCHOR:
            obj.update(box_size_pinned=box_size_pinned, anchor=ANCHOR,
                       anchor_module=anchor_path, anchor_module_sha256=anchor_sha,
                       prereg=prereg_path, prereg_sha256=prereg_sha,
                       phase=PHASE, auroc_impl=AUROC_IMPL,
                       selection_rule_bypassed=True,
                       quick_task="260817-ie2")
        json.dump(obj, open(OUT + "/choices.json", "w"), indent=1)

    # ---- stem provenance -----------------------------------------------------------------
    # Hoisted above the census-phase exit (from the ENCODERS section below) so the digest
    # assertion runs and is recorded in choices.json on BOTH phases. No encoder is constructed
    # here; this only reads and hashes the checkpoint file.
    print("\nv3 stem: %s" % STEM)
    got = hashlib.sha256(open(STEM, "rb").read()).hexdigest()
    print("v3 stem sha256 = %s (expected %s)" % (got, STEM_SHA))
    if got != STEM_SHA:
        raise SystemExit("FATAL: v3 stem sha256 mismatch")

    # ══ CENSUS-PHASE DELIVERABLE: feasibility, then THE MEASURED POWER OF THIS SCREEN ═════
    if ANCHOR:
        # ---- 1. feasibility of the PINNED box, per subject, per axis --------------------
        infeasible = [sid for sid in sids if not census[sid]["feasible_C"]]
        k_infeasible = len(infeasible)

        # ---- 2. anchor freedom on axis 1 ------------------------------------------------
        slack = [census[s]["slack_mm_ax1"] for s in sids]
        room = [census[s]["shift_room_mm_ax1"] for s in sids]
        realized = [census[s]["anchor_shift_mm_ax1"] for s in sids]
        yv = np.array([census[s]["y"] for s in sids], dtype=int)
        rz = np.array(realized, dtype=np.float64)

        def _dist(v):
            v = np.asarray(v, dtype=np.float64)
            return {"min": float(v.min()), "p10": float(np.percentile(v, 10)),
                    "median": float(np.median(v)), "max": float(v.max()),
                    "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else None}

        anchor_freedom = {
            "n": len(sids),
            "slack_mm_ax1": _dist(slack),
            "shift_room_mm_ax1": _dist(room),
            "largest_feasible_anchor_shift_mm": float(np.max(room)),
            "realized_anchor_shift_mm_ax1": _dist(realized),
            "observed_anchor_shift_mm": float(np.max(np.abs(rz))),
            "realized_shift_class_differential_mm": float(rz[yv == 1].mean()
                                                          - rz[yv == 0].mean()),
            "per_subject": {s: {"slack_mm_ax1": census[s]["slack_mm_ax1"],
                                "shift_room_mm_ax1": census[s]["shift_room_mm_ax1"],
                                "realized_anchor_shift_mm_ax1": census[s]["anchor_shift_mm_ax1"]}
                            for s in sids},
            "definitions": prereg["G_criterion_power_protocol"]["anchor_freedom_definitions"],
        }

        # ---- 3. G-criterion-power: sd, slope, analytic MDE, label-correlated AUROC, MDE --
        crit = {}
        for scalar in ("mask_in_box_frac", "mask_in_box_centroid_mm_ax1"):
            at0, slopes, used = [], [], []
            for s in sids:
                sw = census[s].get("delta_sweep") or {}
                pts = [(float(dk), sw[dk][scalar]) for dk in sw
                       if not sw[dk].get("skipped") and sw[dk].get(scalar) is not None]
                if not pts:
                    continue
                z = dict(pts).get(0.0)
                if z is None:
                    continue
                used.append(s)
                at0.append(float(z))
                sl = _ols_slope([p[0] for p in pts], [p[1] for p in pts])
                if sl is not None:
                    slopes.append(sl)
            sd0 = float(np.std(at0, ddof=1)) if len(at0) > 1 else None
            slope = float(np.mean(slopes)) if slopes else None
            slope_sd = float(np.std(slopes, ddof=1)) if len(slopes) > 1 else None
            mde_an = (float(MDE_BAND_SIGMA * sd0 / abs(slope))
                      if (sd0 is not None and slope not in (None, 0.0)) else None)

            # (d) label-correlated displacement: shift the two classes by +/- Delta/2
            auc_tab, mde_meas = {}, None
            for D in [d for d in DELTA_GRID_MM if d > 0]:
                sc_vals, yy, nskip = [], [], 0
                for s, ysub in zip(sids, yv):
                    sw = census[s].get("delta_sweep") or {}
                    half = (D / 2.0) if ysub == 1 else (-D / 2.0)
                    row = sw.get(repr(float(half)))
                    if row is None or row.get("skipped") or row.get(scalar) is None:
                        nskip += 1
                        continue
                    sc_vals.append(float(row[scalar]))
                    yy.append(int(ysub))
                npos, nneg = int(sum(yy)), int(len(yy) - sum(yy))
                minn = int(prereg["G_criterion_power_protocol"]
                           ["min_class_n_for_a_reported_auroc"])
                a_val = (float(AUROC_FN(yy, sc_vals))
                         if (npos >= minn and nneg >= minn) else None)
                auc_tab[repr(float(D))] = {"auroc": a_val, "n_used": len(yy),
                                           "n_pos_used": npos, "n_neg_used": nneg,
                                           "n_skipped": nskip}
                if (a_val is not None and abs(a_val - 0.5) >= float(prereg["band"])
                        and mde_meas is None):
                    mde_meas = float(D)
            smallest_delta = min(d for d in DELTA_GRID_MM if d > 0)
            crit[scalar] = {
                "n_used": len(used), "n_subjects_total": len(sids),
                "sd_at_zero": sd0, "slope_per_mm": slope, "slope_per_mm_sd": slope_sd,
                "mde_analytic_mm": mde_an,
                "auroc_under_label_correlated_shift": auc_tab,
                "mde_measured_mm": mde_meas,
                "mde_measured_is_null_means": ("no Delta on the grid reached the band; treat as "
                                               "> %g mm (+inf) in every comparison"
                                               % max(DELTA_GRID_MM)),
                # A measured MDE equal to the SMALLEST positive Delta on the grid is an UPPER
                # BOUND, not a measurement: the true MDE is somewhere in (0, that Delta] and the
                # grid cannot resolve it. Recorded so "MDE = 2 mm" is never read as "the screen
                # needs 2 mm" when the analytic estimate says it needs far less.
                "mde_measured_is_grid_limited": bool(mde_meas is not None
                                                     and mde_meas == smallest_delta),
                "delta_grid_smallest_positive_mm": float(smallest_delta),
                "mde_measured_grid_limited_means": (
                    "the band was already tripped at the smallest Delta on the grid, so the "
                    "measured value is an UPPER BOUND on the true MDE, not an estimate of it; "
                    "compare mde_analytic_mm, which is not grid-limited"),
            }
        mdes = [crit[s]["mde_measured_mm"] for s in crit]
        screen_mde = (min(v for v in mdes if v is not None)
                      if any(v is not None for v in mdes) else None)
        criterion_power_measured = dict(
            crit,
            screen_mde_measured_mm=screen_mde,
            screen_mde_is_null_means=("neither criterion scalar tripped the band anywhere on the "
                                      "Delta grid; treat screen_mde_measured_mm as +inf"),
            delta_grid_mm=list(DELTA_GRID_MM), offset_grid_mm=list(OFFSET_GRID_MM),
            band=float(prereg["band"]), n_subjects=len(sids),
            auroc_impl=AUROC_IMPL,
            mde_analytic_formula=prereg["G_criterion_power_protocol"]["mde_analytic_formula"],
            criterion_scalars=list(prereg["criterion_scalars"]))

        census["criterion_power_measured"] = criterion_power_measured
        census["anchor_freedom"] = anchor_freedom
        census["power_basis"] = prereg["G_criterion_power_protocol"]["power_basis"]

        # ---- 4. write the evidence BEFORE any exit (W6) ---------------------------------
        json.dump(census, open(OUT + "/census.json", "w"), indent=1, allow_nan=False)
        dump_choices({}, got)

        lfs = anchor_freedom["largest_feasible_anchor_shift_mm"]
        obs = anchor_freedom["observed_anchor_shift_mm"]
        print("\n" + "=" * 110)
        print("G-criterion-power — THE MEASURED POWER OF THIS SCREEN, on all %d real masks, "
              "with NO encoder loaded" % len(sids))
        print("=" * 110)
        for s in ("mask_in_box_frac", "mask_in_box_centroid_mm_ax1"):
            c = crit[s]
            print("  %-32s n_used=%d  sd@0=%s  slope/mm=%s  MDE_analytic=%s mm  "
                  "MDE_measured=%s mm"
                  % (s, c["n_used"], c["sd_at_zero"], c["slope_per_mm"],
                     c["mde_analytic_mm"], c["mde_measured_mm"]))
            for dk in sorted(c["auroc_under_label_correlated_shift"], key=float):
                r_ = c["auroc_under_label_correlated_shift"][dk]
                print("        Delta=%-6s AUROC %s  (n=%d, %d+/%d-, skipped %d)"
                      % (dk, r_["auroc"], r_["n_used"], r_["n_pos_used"], r_["n_neg_used"],
                         r_["n_skipped"]))
        print("  screen_mde_measured_mm            = %s" % screen_mde)
        print("  largest_feasible_anchor_shift_mm  = %.4f" % lfs)
        print("  observed_anchor_shift_mm          = %.4f" % obs)
        print("  realized_shift_class_differential = %+.4f mm"
              % anchor_freedom["realized_shift_class_differential_mm"])
        print("  slack_mm_ax1  min %.2f  p10 %.2f  median %.2f  max %.2f"
              % (anchor_freedom["slack_mm_ax1"]["min"], anchor_freedom["slack_mm_ax1"]["p10"],
                 anchor_freedom["slack_mm_ax1"]["median"],
                 anchor_freedom["slack_mm_ax1"]["max"]))
        pb = census["power_basis"]
        print("  power basis: n %d/%d, SE(AUROC|null) %.4f, band = %.2f SE, %.3f needed for 80%%"
              % (pb["n_pos"], pb["n_neg"], pb["se_auroc_null"], pb["band_in_se"],
                 pb["true_auroc_for_80pct_power"]))
        print("  NOTE: the GATE itself is adjudicated on the Mac by "
              "evaluate_prereg_20260817.py --mode census-gate, from the COMMITTED "
              "pre-registration. This job measures; it does not decide.")

        deg = {"anchor_at_profile_edge": [s for s in sids
                                          if census[s]["anchor_at_profile_edge"]],
               "anchor_jitter_gt_%d" % JITTER_FATAL_VOX: [
                   s for s in sids
                   if census[s]["anchor_jitter_indeterminate"]
                   or (census[s]["anchor_jitter_vox"] or 0.0) > JITTER_FATAL_VOX],
               "mask_in_box_empty": [s for s in sids if census[s]["mask_in_box_empty"]],
               "vertex_touches_boundary": [s for s in sids
                                           if census[s]["vertex_touches_boundary"]]}
        print("  degeneracy counts: %s" % {k_: len(v_) for k_, v_ in deg.items()})

        # ---- 5. feasibility STOP (W6: the marker is written FIRST) ----------------------
        if k_infeasible:
            json.dump({"k_infeasible": k_infeasible,
                       "box_vox": NV, "anchor": ANCHOR,
                       "subjects": [{"sid": s,
                                     "origin_vox_C": census[s]["origin_vox_C"],
                                     "iso_shape": census[s]["iso_shape"],
                                     "feasible_per_axis": census[s]["feasible_C_per_axis"],
                                     "offending_axes": [a for a in range(3)
                                                        if not census[s]["feasible_C_per_axis"][a]]}
                                    for s in infeasible],
                       "note": ("The complete criterion_power_measured and anchor_freedom blocks "
                                "are still in census.json, computed over the feasible subjects "
                                "(n_used recorded). Per the pre-registered <=2-subject fallback "
                                "this run is NOT a total loss: report the anchor shift and the "
                                "measured MDE alongside FAIL-INFEASIBLE (n=k).")},
                      open(OUT + "/INFEASIBLE.json", "w"), indent=1)
            raise SystemExit("FAIL-INFEASIBLE (n=%d): the pinned %d^3 box leaves the array for "
                             "%s. census.json, choices.json and INFEASIBLE.json are written."
                             % (k_infeasible, NV, infeasible))

        # ---- 6. THE PHASE SWITCH — stop before the first expensive line -----------------
        if PHASE == "census":
            print("\n" + "=" * 110)
            print("T5CF_PHASE=census — STOPPING HERE, immediately before load_encoder().")
            print("No encoder is constructed, no forward is run, no features.npz is written.")
            print("The gate that authorises the expensive phase is "
                  "evaluate_prereg_20260817.py --mode census-gate on run/census.json.")
            print("=" * 110, flush=True)
            print("wrote %s/census.json and %s/choices.json" % (OUT, OUT))
            print("total %.1f min" % ((time.time() - t0) / 60.0))
            raise SystemExit(0)

    # ---- encoders ---------------------------------------------------------------------
    print("\n" + "=" * 110)
    print("ENCODERS (frozen, eval, no_grad)")
    print("=" * 110)
    print("v3 stem: %s (sha256 verified above)" % STEM)
    enc_v3 = load_encoder(STEM)
    enc_rand = load_encoder(None, seed=1234)
    print("random-init reference encoder: identical architecture, torch.manual_seed(1234)")

    # ---- feed builders ----------------------------------------------------------------
    def zbox(v, sid, blur=None):
        """Crop the fixed-mm box for `sid` out of iso volume `v` (optionally blurred first).
        Returns (fed_tensor_1x1xN^3, raw_crop_numpy, origin_vox)."""
        src = v if blur is None else gaussian_blur_3d(v, blur)
        c = centre_of(sid)
        o = [int(round(c[a] - NV / 2.0)) for a in range(3)]
        for a in range(3):
            if o[a] < 0 or o[a] + NV > src.shape[a]:
                raise SystemExit("FATAL: box would need PADDING for %s axis %d (o=%d N=%d dim=%d)"
                                 % (sid, a, o[a], NV, src.shape[a]))
        crop = src[o[0]:o[0] + NV, o[1]:o[1] + NV, o[2]:o[2] + NV].contiguous()
        raw = crop.numpy().copy()
        mu, sd = float(crop.mean()), float(crop.std())
        fed = (crop - mu) / (sd if sd > 1e-6 else 1.0)
        return fed[None, None], raw, o, mu, sd

    ARMS = list(ARMS_DECL)
    Xp = {a: [] for a in ARMS}          # primary 320-d
    Xa = {a: [] for a in ARMS}          # all-stage concat
    sc = {"CUEFREE": [], "CUEFREE_HARM": [], "NATIVE": []}
    stage_shapes = {}

    print("\n" + "=" * 110)
    print("FORWARDS — %d subjects x {CUEFREE, CUEFREE_HARM, NATIVE}, 2 encoders on the "
          "cue-free and native feeds" % len(sids))
    print("=" * 110, flush=True)
    for k, (sid, path) in enumerate(subs, 1):
        v, _sp, _ns = iso_volume(path)
        # --- CUEFREE ---
        fed, raw, o, mu, sd = zbox(v, sid)
        p, a_, sh = pooled_features(enc_v3, fed)
        Xp["CUEFREE_v3"].append(p); Xa["CUEFREE_v3"].append(a_)
        stage_shapes["CUEFREE"] = sh
        p, a_, _ = pooled_features(enc_rand, fed)
        Xp["CUEFREE_rand"].append(p); Xa["CUEFREE_rand"].append(a_)
        cf_row = dict(
            sid=sid, y=int(lab[sid]),
            fed_shape=[NV, NV, NV], pad_vox=[0, 0, 0],
            fed_mm=[round(NV * ISO, 3)] * 3, fed_spacing=[ISO] * 3,
            origin_vox=o, centre_mm=[round(centre_of(sid)[a] * ISO, 2) for a in range(3)],
            centre_off_mm=[round((centre_of(sid)[a] - v.shape[a] / 2.0) * ISO, 2)
                           for a in range(3)],
            n_zero_raw=int((raw == 0).sum()), n_zero_fed=int((fed.numpy() == 0).sum()),
            raw_mean=mu, raw_sd=sd,
            mask_mm=census[sid]["mask_mm"], native_mm=census[sid]["native_mm"],
            native_shape=census[sid]["native_shape"],
            native_spacing=census[sid]["native_spacing"],
            upsample_factor=[round(census[sid]["native_spacing"][a] / ISO, 3) for a in range(3)])
        if ANCHOR:
            # MIRRORED from the in-memory census dict, computed ONCE in the census loop while
            # the mask array was live (C1). Deliberately NOT recomputed here: head_mask(v) is
            # deleted at the end of the census loop, and a recompute would be a second
            # measurement that could disagree with the one the gate was decided on.
            # G-census-reproduced is the stronger check that the census itself is deterministic.
            cf_row.update({key: census[sid][key] for key in MIRRORED_CENSUS_KEYS})
        sc["CUEFREE"].append(cf_row)
        # --- CUEFREE_HARM ---
        sig = [np.sqrt(max(0.0, (smax[a] / 2.3548) ** 2
                           - (census[sid]["native_spacing"][a] / 2.3548) ** 2)) / ISO
               for a in range(3)]
        fedh, rawh, oh, muh, sdh = zbox(v, sid, blur=sig)
        p, a_, _ = pooled_features(enc_v3, fedh)
        Xp["CUEFREE_HARM_v3"].append(p); Xa["CUEFREE_HARM_v3"].append(a_)
        sc["CUEFREE_HARM"].append(dict(
            sid=sid, y=int(lab[sid]), fed_shape=[NV, NV, NV], pad_vox=[0, 0, 0],
            fed_mm=[round(NV * ISO, 3)] * 3, fed_spacing=[ISO] * 3, origin_vox=oh,
            blur_sigma_vox=[round(s, 3) for s in sig],
            n_zero_raw=int((rawh == 0).sum()), n_zero_fed=int((fedh.numpy() == 0).sum()),
            raw_mean=muh, raw_sd=sdh, mask_mm=census[sid]["mask_mm"],
            native_mm=census[sid]["native_mm"], native_shape=census[sid]["native_shape"],
            native_spacing=census[sid]["native_spacing"]))
        # --- NATIVE (the SHIPPED container feed, byte-for-byte) ---
        xn = PB._clsreg_input([path], NATIVE_TARGET)
        p, a_, sh = pooled_features(enc_v3, xn)
        Xp["NATIVE_v3"].append(p); Xa["NATIVE_v3"].append(a_)
        stage_shapes["NATIVE"] = sh
        p, a_, _ = pooled_features(enc_rand, xn)
        Xp["NATIVE_rand"].append(p); Xa["NATIVE_rand"].append(a_)
        nsh = census[sid]["native_shape"]
        nsp = census[sid]["native_spacing"]
        sc["NATIVE"].append(dict(
            sid=sid, y=int(lab[sid]), fed_shape=list(NATIVE_TARGET),
            pad_vox=[max(0, NATIVE_TARGET[a] - nsh[a]) for a in range(3)],
            fed_mm=[round(NATIVE_TARGET[a] * nsp[a], 1) for a in range(3)],
            fed_spacing=nsp, origin_vox=[0, 0, 0],
            n_zero_raw=int((xn.numpy() == 0).sum()), n_zero_fed=int((xn.numpy() == 0).sum()),
            raw_mean=float(xn.mean()), raw_sd=float(xn.std()),
            mask_mm=census[sid]["mask_mm"], native_mm=census[sid]["native_mm"],
            native_shape=nsh, native_spacing=nsp,
            native_vox_ax=[int(n) for n in nsh]))
        del v
        if k % 4 == 0 or k == len(subs):
            print("   [%2d/%d] %s done (%.0f s elapsed, %.1f s/subj)"
                  % (k, len(subs), sid, time.time() - t0, (time.time() - t0) / k), flush=True)

    # ---- save -------------------------------------------------------------------------
    np.savez_compressed(
        OUT + "/features.npz", y=y, sids=np.array(sids),
        **{("Xp_" + a): np.stack(Xp[a]) for a in ARMS},
        **{("Xa_" + a): np.stack(Xa[a]) for a in ARMS})
    dump_choices(stage_shapes, got)
    json.dump(census, open(OUT + "/census.json", "w"), indent=1, allow_nan=False)
    json.dump(sc, open(OUT + "/scalars.json", "w"), indent=1)
    print("\nwrote %s/features.npz choices.json census.json scalars.json" % OUT)

    # ---- inline negative control (also recomputed by the stats script) -----------------
    print("\n" + "=" * 110)
    print("NEGATIVE CONTROL — AUROC of every geometry scalar OF THE FED TENSORS as a label")
    print("predictor. GATE: every one must satisfy |AUROC - 0.5| <= 0.05, else the number is VOID.")
    print("=" * 110)
    GATE = ("fed_shape", "pad_vox", "fed_mm", "fed_spacing", "mask_mm",
            "n_zero_raw", "n_zero_fed")
    for feed in ("CUEFREE", "CUEFREE_HARM", "NATIVE"):
        rows = sc[feed]
        yy = [r["y"] for r in rows]
        print("\n  --- %s%s ---"
              % (feed, "   (SHIPPED feed = the CONTRAST arm; it is EXPECTED to leak and never "
                       "gates the verdict)" if feed == "NATIVE" else ""))
        for key in ("fed_shape", "pad_vox", "fed_mm", "fed_spacing", "mask_mm", "origin_vox",
                    "centre_mm", "centre_off_mm", "native_mm", "native_shape",
                    "native_spacing", "upsample_factor", "blur_sigma_vox"):
            if key not in rows[0]:
                continue
            for a in range(3):
                vals = [r[key][a] for r in rows]
                tag = "const" if len(set(vals)) == 1 else ""
                aa = auroc(yy, vals)
                flag = "  <== LEAK" if abs(aa - 0.5) > 0.05 else ""
                print("    %-6s %-22s ax%d  AUROC %.4f  %-5s%s"
                      % ("GATE" if key in GATE else "report", key, a, aa, tag, flag))
        for key in ("n_zero_raw", "n_zero_fed", "raw_mean", "raw_sd"):
            vals = [r[key] for r in rows]
            aa = auroc(yy, vals)
            flag = "  <== LEAK" if abs(aa - 0.5) > 0.05 else ""
            print("    %-6s %-22s      AUROC %.4f  %-5s%s"
                  % ("GATE" if key in GATE else "report", key, aa,
                     "const" if len(set(vals)) == 1 else "", flag))

    # ---- stats (here if sklearn exists, else deferred to the Mac) ----------------------
    print("\n" + "=" * 110)
    try:
        import sklearn                                                  # noqa: F401
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import t5_cuefree_stats as ST
        ST.run(OUT + "/features.npz", OUT + "/scalars.json",
               OUT + "/choices.json", OUT + "/stats.json")
    except ImportError as exc:
        print("STATS_DEFERRED: sklearn not importable inside the image (%s)." % exc)
        print("Pull %s/features.npz + scalars.json + choices.json and run "
              "t5_cuefree_stats.py off-cluster." % OUT)
    print("\ntotal %.1f min" % ((time.time() - t0) / 60.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
