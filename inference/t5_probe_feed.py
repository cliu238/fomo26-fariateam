#!/usr/bin/env python3
"""
T5 cue-free frozen-probe feed — PORTED VERBATIM from the measurement script.

WHY A SEPARATE MODULE INSTEAD OF predict_base.py
------------------------------------------------
The Task-3 score collapse was a train/inference feed mismatch. The probe whose AUROC justifies
this container (0.7625 nested-CV, see inference/t5_probe_head.json) was measured by a
standalone measurement script, NOT by predict_base's asparagus-transform path. Re-expressing
that feed in predict_base's idiom would re-open exactly the failure mode that cost us Task 3,
so the operators below are copied from the probe rather than re-derived. `predict_base.py` is
deliberately left untouched — tasks 1-4/6/7 must not move.

THREE DELIBERATE DEVIATIONS from the probe, all in the direction of never crashing. The probe ran
on 48 curated subjects and `raise SystemExit`-ed on anything unexpected; on the hidden set a crash
means no output, which forfeits the case.
  1. OUT-OF-BOUNDS BOX. The probe refused when the box left the array. Here the origin is clamped
     and, when an axis is shorter than the box, the volume is zero-padded symmetrically. For every
     one of the 48 released subjects the box is strictly interior (worst half-extent 94.28 voxels
     against a required 80.0), so BOTH paths are inert on the released set and the assembled
     tensor is bit-identical to the probe's crop there. Equivalence is preserved by construction;
     the new paths only ever fire on unseen geometry.
  2. scipy. Its absence would silently change the head mask, hence the centroid, hence the crop.
     All 48 census rows read `threshold+opening+largestCC`, so scipy WAS present when the features
     were computed. `scipy_ok()` lets the caller assert this at validation time; at inference a
     missing scipy degrades loudly rather than raising.
  3. CPU fp32. The probe never called `.to("cuda")` and never used autocast, so its 320-d features
     are CPU fp32. bf16 autocast (what predict_base uses) carries ~3 decimal digits, which is not
     enough for a standardized 320-d linear model. Measured cost of staying in fp32: ~2.2 s per
     forward at 160^3 (288 forwards in 10m21s), far inside the 120 s/case budget.
"""
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F

from asparagus.modules.networks.resenc_unet import resenc_unet_b_clsreg

# ─── the spec — do not "tidy" these numbers ──────────────────────────────────────────────
# PROVENANCE:
#   ISO and BOX DO come from the measurement run's own recorded choices (`iso` 0.65,
#   `box_vox` 160, `box_mm` 104.0).
#   MASK_REL_THR = 0.15 does NOT. Those recorded choices have no mask-threshold field at all,
#   and 0.15 has no recorded provenance. It is load-bearing regardless: the 48x320 features
#   were computed WITH it, so changing the value invalidates the fitted head in
#   t5_probe_head.json and voids the 48/48 per-subject equivalence gate. Leave it alone.
ISO = 0.65              # mm, isotropic resample target
BOX = 160               # fed side length in VOXELS -> 160 * 0.65 = 104.0 mm
MASK_REL_THR = 0.15     # head mask = vol > MASK_REL_THR * p99(vol[vol > 0])
FEATURE_DIM = 320       # deepest encoder stage of resenc_unet_b_clsreg

# ─── OPT-IN CROP RE-ANCHORING — OFF BY DEFAULT ────────────────────────────────────────────
# `ANCHOR_DEFAULT` is duplicated here as a LITERAL rather than imported, because the optional
# anchor module must NOT be imported at module scope: see the lazy-import comment in
# assemble_fed_tensor below. The duplicate is CHECKED against the anchor module's own constant
# inside that lazy branch, so the two cannot drift silently.
# At this default value NOTHING changes: head_mask/assemble_box/feature_320d all take exactly
# the code path that produced the 48x320 features behind t5_probe_head.json and the shipped
# Task-5 probe container. The optional anchor module is NOT part of this release, so the
# non-default branch is inert here; the default path never touches it.
ANCHOR_DEFAULT = "A_centroid"


def scipy_ok():
    """True when the largest-connected-component cleanup branch is available. The features were
    computed WITH it (census mask_how = threshold+opening+largestCC x48)."""
    try:
        from scipy import ndimage  # noqa: F401
        return True
    except Exception:                                                   # noqa: BLE001
        return False


def resample_to_spacing(vol, src, tgt, mode="trilinear"):
    """Exact identity — same object, no interpolation — when the computed output shape equals the
    input shape. Verbatim from the probe."""
    src_shape = tuple(int(s) for s in vol.shape)
    if any(s <= 0 for s in src):
        return vol
    new_shape = tuple(max(1, int(round(n * (s / t)))) for n, s, t in zip(src_shape, src, tgt))
    if new_shape == src_shape:
        return vol
    return F.interpolate(vol[None, None].float(), size=new_shape, mode=mode,
                         align_corners=False)[0, 0]


def head_mask_full(vol):
    """Threshold head mask + centroid + the axis-2 vertex index, in VOXEL units of vol's own
    grid. VERBATIM from the probe (and from this module's own pre-change `head_mask`) except that
    a missing scipy returns a flag instead of being swallowed silently.

    Split out so the opt-in `C_peakarea` anchor can see the MASK ARRAY and the vertex, which
    `head_mask`'s (centroid, how) return type discards. The computation is byte-for-byte the one
    that produced the shipped features; `head_mask` below is now a pure delegation and its
    public arity is unchanged.

    Returns (mask, centroid, how, vertex_idx) where `vertex_idx` is the SUPERIOR end of the mask
    bbox on axis 2 — the same quantity the measurement driver's census records as `vertex_vox`.
    """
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
    if not m.any():                       # degenerate input: fall back to the whole array
        m = np.ones_like(m, dtype=bool)
        how += "+EMPTY_MASK_FALLBACK"
    coords = np.array(np.nonzero(m), dtype=np.float64)
    centroid = tuple(float(c) for c in coords.mean(axis=1))
    z_any = np.flatnonzero(m.any(axis=(0, 1)))
    vertex_idx = int(z_any[-1]) if z_any.size else int(m.shape[2] - 1)
    return m, centroid, how, vertex_idx


def head_mask(vol):
    """Threshold head mask + centroid in VOXEL units of vol's own grid. UNCHANGED public arity
    and UNCHANGED return value — a two-line delegation to head_mask_full above."""
    _m, centroid, how, _vertex = head_mask_full(vol)
    return centroid, how


def _spacing_of(nii):
    return tuple(float(z) for z in nii.header.get_zooms()[:3])


def assemble_box(src, centroid):
    """Crop the BOX^3 voxel box centred on `centroid` out of `src`, zero-padding only where the
    box leaves the array. Returns (box_tensor, origin, note). On the released 48 this reduces
    EXACTLY to the probe's `src[o0:o0+BOX, ...]` slice."""
    o, note = [], []
    for a in range(3):
        oa = int(round(centroid[a] - BOX / 2.0))
        dim = int(src.shape[a])
        if dim >= BOX:
            clamped = min(max(oa, 0), dim - BOX)
            if clamped != oa:
                note.append("axis%d origin clamped %d->%d" % (a, oa, clamped))
            oa = clamped
        else:
            note.append("axis%d SHORTER than box (dim=%d < %d) -> zero-padded" % (a, dim, BOX))
        o.append(oa)

    box = torch.zeros((BOX, BOX, BOX), dtype=torch.float32)
    sl_src, sl_dst = [], []
    for a in range(3):
        lo = max(0, o[a])
        hi = min(int(src.shape[a]), o[a] + BOX)
        sl_src.append(slice(lo, hi))
        d0 = lo - o[a]
        sl_dst.append(slice(d0, d0 + (hi - lo)))
    box[sl_dst[0], sl_dst[1], sl_dst[2]] = src[sl_src[0], sl_src[1], sl_src[2]].float()
    return box.contiguous(), o, ("; ".join(note) if note else "interior (no clamp, no pad)")


def load_stem_encoder(ckpt_path):
    """Load ONLY the encoder.* weights of the pretrained stem, and assert an exact load —
    the probe treated any missing/unexpected key as VOID, so the container must not accept a
    partial load either. Frozen, eval, CPU, fp32."""
    model = resenc_unet_b_clsreg(input_channels=1, output_channels=2, dimensions="3D")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    cleaned = {}
    for k, v in sd.items():
        nk = k[len("model."):] if k.startswith("model.") else k
        cleaned[nk.replace("_orig_mod.", "")] = v
    enc = {k[len("encoder."):]: v for k, v in cleaned.items() if k.startswith("encoder.")}
    if not enc:
        raise RuntimeError("no encoder.* keys in %s" % ckpt_path)
    missing, unexpected = model.encoder.load_state_dict(enc, strict=False)
    if missing or unexpected:
        raise RuntimeError("v3 stem did not load exactly: missing=%d unexpected=%d (%s / %s)"
                           % (len(missing), len(unexpected),
                              list(missing)[:4], list(unexpected)[:4]))
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return model, len(enc)


def _load_anchor_module():
    """Load `t5_probe_anchor` BY ABSOLUTE PATH, next to this file.

    Reached ONLY from the non-default anchor branch. A plain `import t5_probe_anchor` is tried
    first (so the dependency is greppable and works in a normal checkout), with the path load as
    the fallback for the container, where `sys.path` is dominated by `/app`.
    """
    try:
        import t5_probe_anchor                                          # noqa: PLC0415
        return t5_probe_anchor
    except ImportError:
        import importlib.util as _ilu                                   # noqa: PLC0415
        import os as _os                                                # noqa: PLC0415
        p = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "t5_probe_anchor.py")
        spec = _ilu.spec_from_file_location("t5_probe_anchor", p)
        if spec is None or spec.loader is None:
            raise RuntimeError("cannot load the anchor module from %s" % p)
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


@torch.no_grad()
def assemble_fed_tensor(nifti_path, anchor=ANCHOR_DEFAULT, verbose=False):
    """Everything `feature_320d` does UP TO the encoder, and nothing after it.

    This is the SINGLE implementation of the assembly — `feature_320d` calls it rather than
    repeating it, so the two cannot drift. It is a separate function so that a test can prove
    48/48 bit-identity of the FED TENSOR between the frozen pre-anchor reference module and the
    modified one WITHOUT loading a 90 M-parameter encoder 96 times.

    Returns (fed, origin, note, how, meta).
    """
    orig = nib.load(nifti_path)
    ras = nib.as_closest_canonical(orig)            # permute/flip only, never a resample
    data = ras.get_fdata(dtype=np.float32)
    vol = torch.from_numpy(np.ascontiguousarray(data)).float()

    iso = resample_to_spacing(vol, _spacing_of(ras), (ISO, ISO, ISO))
    mask, centroid, how, vertex_idx = head_mask_full(iso)
    anchor_diag = {"anchor": ANCHOR_DEFAULT}
    if anchor != ANCHOR_DEFAULT:
        # ⚠️ THE IMPORT IS LAZY, AND MUST STAY LAZY. The container build stages a FIXED
        # three-file list — predict_base.py, t5_probe_feed.py, task5_polymicrogyria_predict.py —
        # plus the head JSON and the stem. The anchor module is NOT staged, so a module-scope
        # import here would produce an image that raises ImportError at /app/predict.py IMPORT
        # time on any future rebuild. Keeping it inside this branch also makes "off by default"
        # literally true: the default path never touches the module at all.
        anchor_mod = _load_anchor_module()
        if anchor_mod.ANCHOR_DEFAULT != ANCHOR_DEFAULT:
            raise RuntimeError("anchor-default drift: %s has %r, this module has %r"
                               % (anchor_mod.__file__, anchor_mod.ANCHOR_DEFAULT, ANCHOR_DEFAULT))
        centroid, anchor_diag = anchor_mod.anchor_centre(
            mask, centroid, vertex_idx, iso_mm=ISO, anchor=anchor)
        if verbose:
            print("[t5probe] ANCHOR=%s j_star=%.2f shift=%+.2f mm (centroid ax1 %.2f)"
                  % (anchor, anchor_diag.get("anchor_j_star_vox", float("nan")),
                     anchor_diag.get("anchor_shift_mm_ax1", float("nan")),
                     anchor_diag.get("anchor_centroid_vox_ax1", float("nan"))))

    box, origin, note = assemble_box(iso, centroid)

    mu, sd = float(box.mean()), float(box.std())    # z-score INSIDE the box, not whole-volume
    fed = ((box - mu) / (sd if sd > 1e-6 else 1.0))[None, None]

    meta = {"native_shape": tuple(int(s) for s in vol.shape),
            "native_spacing": tuple(round(s, 4) for s in _spacing_of(ras)),
            "iso_shape": tuple(int(s) for s in iso.shape),
            "vertex_idx": int(vertex_idx), "mu": mu, "sd": sd,
            "anchor": anchor, "anchor_diag": anchor_diag}
    return fed, origin, note, how, meta


@torch.no_grad()
def feature_320d(model, nifti_path, verbose=True, *, anchor=ANCHOR_DEFAULT):
    """NIfTI path -> the 320-d feature the probe was fitted on. CPU fp32 throughout.

    `anchor` is KEYWORD-ONLY and appended after `verbose` ON PURPOSE: the existing callers pass
    positionally (`PF.feature_320d(model, args.t1)` in the wrapper, and
    `PF.feature_320d(model, path, verbose=(k < 3))` in the equivalence check), so a positional
    parameter here would silently re-bind one of their arguments.

    At `anchor == ANCHOR_DEFAULT` this function produces a BIT-IDENTICAL fed tensor to the
    pre-change one — proved on all 48 released subjects against a frozen copy of the pre-anchor
    module. The anchor module is never imported on that path.
    """
    fed, origin, note, how, meta = assemble_fed_tensor(nifti_path, anchor=anchor, verbose=verbose)

    skips = model._encode(fed)
    deepest = skips[-1] if isinstance(skips, (list, tuple)) else skips
    feat = deepest.mean(dim=(2, 3, 4)).squeeze(0).float().cpu().numpy()

    if verbose:
        print("[t5probe] native %s @ %s mm -> iso %s | mask=%s | origin=%s | %s | mu=%.4f sd=%.4f"
              % (meta["native_shape"], meta["native_spacing"], meta["iso_shape"],
                 how, origin, note, meta["mu"], meta["sd"]))
    if feat.shape != (FEATURE_DIM,):
        raise RuntimeError("expected %d-d feature, got %s" % (FEATURE_DIM, feat.shape))
    return feat


def probe_probability(feat, head):
    """StandardScaler + L2 logistic, evaluated from the fitted coefficients in
    t5_probe_head.json. Identical to sklearn's predict_proba[:, 1]."""
    z = (np.asarray(feat, dtype=np.float64) - np.asarray(head["scaler_mean"])) \
        / np.asarray(head["scaler_scale"])
    logit = float(np.dot(z, np.asarray(head["coef"])) + head["intercept"])
    return 1.0 / (1.0 + np.exp(-logit)), logit
