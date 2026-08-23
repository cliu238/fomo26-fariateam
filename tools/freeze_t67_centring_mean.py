#!/usr/bin/env python3
"""Freeze the shippable T6/T7 centring constant from the 494-subject Task_3 bf16 cohort.

Reads the cached raw + centred-arm embeddings produced (and equivalence-gated) by the
embedding-centring measurement, and writes the frozen mean vector as JSON with full
provenance — the file the Task 6/7 wrapper subtracts at inference time.

The constant only ships if it clears the stability gate below: >= 0.98 cosine to every one of
the 5 measured seed-specific train-only means. A single fixed vector that failed that gate
would not be a faithful stand-in for the per-seed means it replaces.

Usage:
    python freeze_t67_centring_mean.py --root <embedding-cache-dir> --out <output.json> \
        --verdict-sha256 <sha256 of the measurement verdict's source file>
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np


def load_npy(path):
    arr = np.load(path)
    assert arr.shape == (320,), f"{path}: unexpected shape {arr.shape}"
    arr = arr.astype(np.float32)
    assert np.all(np.isfinite(arr)), f"{path}: non-finite values"
    return arr


def cosine(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True,
                    help="directory holding the cached embeddings (emb/bf16 and emb_arms)")
    ap.add_argument("--out", required=True, help="output json path")
    ap.add_argument("--verdict-sha256", required=True,
                     help="sha256 of probe_sweep_results.json, recorded verbatim as provenance link")
    args = ap.parse_args()

    root = args.root
    bf16_dir = os.path.join(root, "emb", "bf16")
    arms_dir = os.path.join(root, "emb_arms")

    # (a) Load all 494 Task_3 bf16 embeddings, compute the candidate constant.
    t3_files = sorted(glob.glob(os.path.join(bf16_dir, "t3_*.npy")))
    assert len(t3_files) == 494, f"expected 494 t3 bf16 files, found {len(t3_files)}"
    t3_arrs = {}
    for f in t3_files:
        subj = os.path.basename(f)[len("t3_"):-len(".npy")]
        t3_arrs[subj] = load_npy(f)
    stacked = np.stack(list(t3_arrs.values()), axis=0)
    assert stacked.shape == (494, 320)
    mean_t3_494_bf16 = stacked.mean(axis=0)
    assert mean_t3_494_bf16.shape == (320,)
    assert np.all(np.isfinite(mean_t3_494_bf16))

    # (b) Stability check: back out each seed's exact per-seed train-only mean via
    # raw[p] - centred_seed_k[p], for >= 5 subjects per seed; assert internal agreement,
    # then cosine(mean_t3_494_bf16, mu_train_seed_k) for all 5 seeds, assert >= 0.98.
    seeds = [42, 43, 44, 45, 46]
    check_subjects = sorted(list(t3_arrs.keys()))[:10]  # >= 5 required; use 10 for margin
    stability = {}
    for seed in seeds:
        centred_dir = os.path.join(arms_dir, f"bf16__centred__seed{seed}")
        mu_estimates = []
        for subj in check_subjects:
            raw_path = os.path.join(bf16_dir, f"t3_{subj}.npy")
            centred_path = os.path.join(centred_dir, f"t3_{subj}.npy")
            assert os.path.isfile(raw_path), raw_path
            assert os.path.isfile(centred_path), centred_path
            raw = load_npy(raw_path)
            centred = load_npy(centred_path)
            mu = raw - centred
            mu_estimates.append(mu)
        mu_estimates = np.stack(mu_estimates, axis=0)
        # internal agreement: max pairwise |delta| across the >=5 subject-derived mu estimates
        max_pairwise_delta = 0.0
        n = mu_estimates.shape[0]
        for i in range(n):
            for j in range(i + 1, n):
                d = float(np.max(np.abs(mu_estimates[i] - mu_estimates[j])))
                max_pairwise_delta = max(max_pairwise_delta, d)
        assert max_pairwise_delta < 1e-4, (
            f"seed{seed}: mu_train back-out disagrees across subjects "
            f"(max pairwise |delta|={max_pairwise_delta}); centred = raw - mu identity may be wrong"
        )
        mu_train_seed_k = mu_estimates.mean(axis=0)
        cos = cosine(mean_t3_494_bf16, mu_train_seed_k)
        assert cos >= 0.98, f"seed{seed}: cosine {cos} < 0.98 vs full-cohort mean"
        stability[f"seed{seed}"] = cos
        print(f"seed{seed}: max_pairwise_delta={max_pairwise_delta:.2e} cosine={cos:.6f}")

    # (c) Pooled 542 (t3 + t5) mean, report-only.
    t5_files = sorted(glob.glob(os.path.join(bf16_dir, "t5_*.npy")))
    assert len(t5_files) == 48, f"expected 48 t5 bf16 files, found {len(t5_files)}"
    t5_arrs = [load_npy(f) for f in t5_files]
    pooled = np.concatenate([stacked, np.stack(t5_arrs, axis=0)], axis=0)
    assert pooled.shape == (542, 320)
    mean_pooled_542_bf16 = pooled.mean(axis=0)
    cosine_pooled_vs_t3 = cosine(mean_pooled_542_bf16, mean_t3_494_bf16)
    print(f"pooled-542 vs t3-494 cosine (report only): {cosine_pooled_vs_t3:.6f}")

    # source_files_sha256: sha256 of the sorted-and-concatenated 494 npy file contents (manifest hash)
    hasher = hashlib.sha256()
    for f in t3_files:
        hasher.update(os.path.basename(f).encode())
        with open(f, "rb") as fh:
            hasher.update(fh.read())
    source_files_sha256 = hasher.hexdigest()

    out = {
        "mean_vector": mean_t3_494_bf16.tolist(),
        "dim": 320,
        "dtype_source": "bf16",
        "cohort": "Task_3 REGR002_FOMO26_BrainAge, all 494 finetune-set subjects",
        "n": 494,
        "derivation": (
            "elementwise mean over 494 cached bf16 embeddings produced by the shipped "
            "Task 6 container's encoder path, equivalence-gated bitwise vs the live "
            "shipped embed()"
        ),
        "derived_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_files_sha256": source_files_sha256,
        "stability_vs_measured_seeds": stability,
        "pooled_542_comparison": {
            "mean_vector_pooled": mean_pooled_542_bf16.tolist(),
            "cosine_to_t3_494": cosine_pooled_vs_t3,
        },
        "firewall": (
            "label-free; derived only from sanctioned FOMO300K-derived finetune-set embeddings "
            "(Task_3); zero T6/T7 hidden or scored subjects touched"
        ),
        "measurement_verdict_source": (
            f"verdict labels sha256 {args.verdict_sha256}"
        ),
    }

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out}")
    print("ALL STABILITY CHECKS PASS (>=0.98 cosine vs every measured seed)")


if __name__ == "__main__":
    main()
