#!/usr/bin/env python3
"""
Tasks 6 + 7 — SHARED embedding wrapper, CENTRED variant.

Identical to the uncentred embedding wrapper with exactly ONE behavioral change: after embed()
produces the 320-d embedding, subtract a frozen constant mean vector before write_npy.
Everything else (argument parsing, --input/--output contract, multi-case fallback) is unchanged.

The subtracted constant is /app/t67_centring_mean.json — the elementwise mean of all 494
Task_3 (REGR002_FOMO26_BrainAge) bf16 embeddings. It was frozen only after clearing a gate:
>=0.98 cosine to every one of the 5 measured seed-specific train-only means behind the
"centred, bf16 wins" verdict, so a single fixed vector is a faithful stand-in for the
per-seed means it replaces. See tools/freeze_t67_centring_mean.py for the derivation.

predict_base.py is NOT touched by this file.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predict_base import load_model, embed, write_npy, get_case_id, EMB_TARGET, DEFAULT_CKPT, DEFAULT_OUTPUT

DEFAULT_MEAN_PATH = "/app/t67_centring_mean.json"

# Loaded once at module import — the frozen centring constant.
with open(DEFAULT_MEAN_PATH) as _f:
    _MEAN_JSON = json.load(_f)
MEAN = np.array(_MEAN_JSON["mean_vector"], dtype=np.float32)
assert MEAN.shape == (320,), f"t67_centring_mean.json mean_vector has shape {MEAN.shape}, expected (320,)"


def _resolve_cases(input_path):
    """--input may be a single NIfTI file OR a directory of cases. Yield (case_id, path)."""
    if os.path.isdir(input_path):
        paths = sorted(glob.glob(os.path.join(input_path, "*.nii.gz")))
        paths += sorted(glob.glob(os.path.join(input_path, "*.nii")))
        for p in paths:
            yield get_case_id(p), p
    else:
        yield get_case_id(input_path), input_path


def main():
    parser = argparse.ArgumentParser(description="Tasks 6+7 shared embedding (centred) — 1D .npy per case")
    parser.add_argument("--input", required=True, help="NIfTI file OR a directory of cases")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output dir (default /output)")
    parser.add_argument("--model_ckpt", default=DEFAULT_CKPT, help="Checkpoint (default /app/model.ckpt)")
    args = parser.parse_args()

    # Encoder only via _encode; output_channels is irrelevant to the embedding.
    model = load_model(args.model_ckpt, model_type="cls_reg", input_channels=1, output_channels=2)

    # The evaluator passes ONE --input file + ONE --output .npy path -> write to args.output.
    # If --input is a directory (multi-case fallback), write each to <output parent>/<case>.npy.
    cases = list(_resolve_cases(args.input))
    multi = len(cases) > 1
    out_dir = os.path.dirname(str(args.output)) or "."
    for case_id, path in cases:
        emb = embed(model, [path], target_size=EMB_TARGET)   # 1D, dim=320
        emb = emb - MEAN                                       # the ONLY change vs the uncentred wrapper
        dest = os.path.join(out_dir, f"{case_id}.npy") if multi else args.output
        out_path = write_npy(dest, emb)                       # asserts ndim==1
        print(f"[task67_centred] case={case_id} dim={emb.shape[0]} -> {out_path}")


if __name__ == "__main__":
    main()
