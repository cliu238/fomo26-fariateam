#!/usr/bin/env python3
"""
build_kfold_splits.py — genuine disjoint k-fold CV split generator for the 4
official FOMO26 finetune datasets (CLS002, SEG009, SEG010, CLS003).

WHY THIS EXISTS
----------------------------------------
asparagus's own `data.fold=` mechanism is NOT k-fold CV. Verified by reading
`asparagus_preprocessing/utils/splitting.py::split()`: it always writes ONE
FIXED 10% test set (`TEST_80_10_10.json`, base_seed=28300211, no
seed_increment on the test carve-out) and 5 DIFFERENT reshuffles of the
train/val 90% pool (`split_80_10_10.json`). Looping `data.fold=0..4` re-tests
the SAME tiny held-out set 5 times — it does not increase effective test-n.

This script writes NEW split files with the SAME two-file schema asparagus
already expects, so no asparagus code changes are needed:
  - `<task>/kfold{k}_f{i}_train.json` = a LIST containing exactly ONE
    {"train": [...], "val": [...]} dict (so `data.fold=0` always selects it,
    regardless of which CV fold this is)
  - `<task>/kfold{k}_f{i}_TEST.json`  = a flat list of that fold's held-out
    subject paths (disjoint across folds, union == all subjects)

PURE STDLIB — json, random, os, argparse, sys only. No torch/sklearn import
anywhere in this file, so `--selftest` needs zero cluster environment.

USAGE
-----
  # Selftest (no cluster / no data needed):
  python3 build_kfold_splits.py --selftest

  # Real split generation (run on the cluster, login node, lightweight):
  python3 build_kfold_splits.py --task CLS002_FOMO26_Infarct --kind cls \\
      --k 5 --seed 42 --data-root "$ASPARAGUS_DATA"
"""

import argparse
import json
import os
import random
import sys


def make_kfold_test_partitions(all_files, k, seed):
    """
    Deterministically partition `all_files` into `k` disjoint, nearly-equal
    contiguous chunks (sizes differ by at most 1). Union of all chunks ==
    the input set exactly (no drops, no dupes).

    Returns: list of k lists.
    """
    ordered = sorted(all_files)
    rng = random.Random(seed)
    shuffled = ordered[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    base_size = n // k
    remainder = n % k

    partitions = []
    idx = 0
    for i in range(k):
        # First `remainder` chunks get one extra element (sizes differ by at most 1)
        this_size = base_size + (1 if i < remainder else 0)
        partitions.append(shuffled[idx: idx + this_size])
        idx += this_size

    assert idx == n, f"partition index mismatch: idx={idx} n={n}"
    return partitions


def make_fold_train_val(train_pool, seed, val_ratio=0.1):
    """
    Shuffle a copy of `train_pool` with a fixed seed and carve off
    max(1, round(val_ratio * len(train_pool))) as val; the rest as train.

    Returns: {"train": [...], "val": [...]}
    """
    rng = random.Random(seed)
    pool = train_pool[:]
    rng.shuffle(pool)

    n_val = max(1, round(val_ratio * len(pool)))
    n_val = min(n_val, len(pool) - 1) if len(pool) > 1 else 0

    val = pool[:n_val]
    train = pool[n_val:]
    return {"train": train, "val": val}


def build_folds(all_files, k, seed):
    """
    Build k CV folds, each with a disjoint held-out test partition and a
    seeded train/val carve-out of the remaining pool.

    Returns: list of k dicts {"fold": i, "test": [...], "train": [...], "val": [...]}

    Raises AssertionError (with a clear message) if:
      - the k test partitions are not pairwise disjoint
      - their union does not equal set(all_files) exactly
      - for any fold, train or val leaks into that fold's own test set
    """
    partitions = make_kfold_test_partitions(all_files, k, seed)

    # ── Disjointness + coverage invariant (pairwise disjoint, union == input) ──
    all_set = set(all_files)
    union_check = set()
    for i, part_i in enumerate(partitions):
        part_i_set = set(part_i)
        overlap_with_union = part_i_set & union_check
        assert not overlap_with_union, (
            f"DISJOINT_CHECK=FAIL: fold {i}'s test partition overlaps a prior "
            f"fold's test partition on {len(overlap_with_union)} entries "
            f"(e.g. {sorted(overlap_with_union)[:3]})"
        )
        union_check |= part_i_set
    assert union_check == all_set, (
        f"DISJOINT_CHECK=FAIL: union of all k test partitions ({len(union_check)}) "
        f"!= input set ({len(all_set)}); missing={len(all_set - union_check)} "
        f"extra={len(union_check - all_set)}"
    )

    folds = []
    for i, test_i in enumerate(partitions):
        test_i_set = set(test_i)
        train_pool_i = [f for f in all_files if f not in test_i_set]
        trainval_i = make_fold_train_val(train_pool_i, seed=seed * 1000 + i)

        # ── No-leakage invariant: train/val must never intersect this fold's test ──
        train_overlap = set(trainval_i["train"]) & test_i_set
        val_overlap = set(trainval_i["val"]) & test_i_set
        assert not train_overlap, (
            f"DISJOINT_CHECK=FAIL: fold {i} train set leaks into its own test set "
            f"on {len(train_overlap)} entries"
        )
        assert not val_overlap, (
            f"DISJOINT_CHECK=FAIL: fold {i} val set leaks into its own test set "
            f"on {len(val_overlap)} entries"
        )

        folds.append({
            "fold": i,
            "test": test_i,
            "train": trainval_i["train"],
            "val": trainval_i["val"],
        })

    return folds


def _selftest():
    """
    Build a synthetic list of 23 dummy subject strings, run build_folds(k=5),
    and re-verify the disjointness/coverage/no-leakage invariant EXPLICITLY
    (not just relying on the internal assert) before printing SELFTEST OK.
    """
    dummy = [f"sub-{i:03d}.pt" for i in range(23)]
    try:
        folds = build_folds(dummy, k=5, seed=42)
    except AssertionError as exc:
        print(f"SELFTEST FAIL: build_folds raised: {exc}")
        return 1

    # Explicit external re-verification (do not just trust the internal assert)
    all_test_concat = []
    for f in folds:
        all_test_concat.extend(f["test"])

    ok = True
    reasons = []

    if len(all_test_concat) != len(set(all_test_concat)):
        ok = False
        reasons.append("duplicate entries across fold test sets")

    if set(all_test_concat) != set(dummy):
        ok = False
        missing = set(dummy) - set(all_test_concat)
        extra = set(all_test_concat) - set(dummy)
        reasons.append(f"coverage mismatch: missing={missing} extra={extra}")

    sizes = [len(f["test"]) for f in folds]
    if max(sizes) - min(sizes) > 1:
        ok = False
        reasons.append(f"fold sizes differ by more than 1: {sizes}")

    for f in folds:
        test_set = set(f["test"])
        if set(f["train"]) & test_set:
            ok = False
            reasons.append(f"fold {f['fold']}: train leaks into test")
        if set(f["val"]) & test_set:
            ok = False
            reasons.append(f"fold {f['fold']}: val leaks into test")
        if set(f["train"]) & set(f["val"]):
            ok = False
            reasons.append(f"fold {f['fold']}: train/val overlap")

    if not ok:
        print("SELFTEST FAIL: " + "; ".join(reasons))
        return 1

    print(f"SELFTEST fold sizes: {sizes} (n_total={len(dummy)}, k=5)")
    print("SELFTEST OK")
    return 0


def _real_run(args):
    data_root = args.data_root
    task = args.task

    paths_json = os.path.join(data_root, task, "paths.json")
    if not os.path.isfile(paths_json):
        print(f"ERROR: paths.json not found at {paths_json}")
        return 1

    with open(paths_json) as f:
        all_files = json.load(f)

    if not isinstance(all_files, list):
        print(f"ERROR: paths.json at {paths_json} is not a flat JSON list "
              f"(got {type(all_files).__name__})")
        return 1

    n_total = len(all_files)

    # LOO-fallback rule: fewer folds only if the dataset turns out too small.
    k_requested = args.k
    if n_total >= 10:
        k_used = k_requested
    else:
        k_used = max(2, n_total)

    print(f"KFOLD_TASK={task} K_USED={k_used} N_TOTAL={n_total}")
    if k_used != k_requested:
        print(f"NOTE: N_TOTAL={n_total} < 10 -> LOO-fallback K_USED={k_used} "
              f"(requested k={k_requested})")

    try:
        folds = build_folds(all_files, k=k_used, seed=args.seed)
    except AssertionError as exc:
        print(f"DISJOINT_CHECK=FAIL: {exc}")
        return 1

    out_dir = os.path.join(data_root, task)
    os.makedirs(out_dir, exist_ok=True)

    for f in folds:
        i = f["fold"]
        # Prefix carries the ACTUAL fold count (was hardcoded "kfold5" — a bug that
        # made --k 8 overwrite the k=5 split files). kfold5_* and kfold8_* now coexist.
        train_path = os.path.join(out_dir, f"kfold{k_used}_f{i}_train.json")
        test_path = os.path.join(out_dir, f"kfold{k_used}_f{i}_TEST.json")

        # LIST containing exactly ONE dict -> data.fold=0 always selects it
        train_payload = [{"train": f["train"], "val": f["val"]}]
        with open(train_path, "w") as fh:
            json.dump(train_payload, fh)

        # Flat list of held-out subject paths
        with open(test_path, "w") as fh:
            json.dump(f["test"], fh)

        print(f"FOLD={i} N_TEST={len(f['test'])} N_TRAIN={len(f['train'])} "
              f"N_VAL={len(f['val'])}")

    print("DISJOINT_CHECK=PASS")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Genuine disjoint k-fold CV split generator for FOMO26 finetune tasks "
                    "(asparagus's own data.fold= is NOT k-fold CV — see module docstring)."
    )
    parser.add_argument("--task", help="Task folder name under --data-root (e.g. CLS002_FOMO26_Infarct)")
    parser.add_argument("--kind", choices=["cls", "seg"], help="Informational only; does not affect partition logic")
    parser.add_argument("--k", type=int, default=5, help="Requested number of folds (default 5)")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed (default 42)")
    parser.add_argument("--data-root", help="ASPARAGUS_DATA root (contains <task>/paths.json)")
    parser.add_argument("--selftest", action="store_true",
                        help="Run the zero-cluster-dependency selftest (no --data-root/--task needed)")
    args = parser.parse_args()

    if args.selftest:
        sys.exit(_selftest())

    if not args.task or not args.data_root:
        parser.error("--task and --data-root are required unless --selftest is given")

    sys.exit(_real_run(args))


if __name__ == "__main__":
    main()
