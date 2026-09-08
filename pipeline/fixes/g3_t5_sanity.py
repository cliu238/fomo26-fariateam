#!/usr/bin/env python3
"""
G3 — T5 sanity: does the SHIPPED task5 head discriminate at all?

WHY. T5 scored AUROC **0.4796 on the hidden set — below the 0.5 chance line** (rank 7/10; 4 of the
10 scored rows in the field are also sub-chance). Before spending either remaining T5 attempt we
need to know which of three very different things is true:

  (a) the head is fine and the hidden set is simply hard / shifted    -> hold, change nothing
  (b) the head is DEGENERATE (emits a near-constant probability)      -> a new head is required
  (c) the head is INVERTED (discriminates, but with the wrong sign)   -> a 1-line fix, huge payoff

These are distinguishable from the released data alone, for free. Note (c) would be invisible to
every gate we have run: the official validator only checks that the output is a float in [0,1].

WHAT. Runs the **actual shipped `task5.sif`** over all 48 released CLS003 subjects on CPU — the
real container and the real `predict.py`, not a checkpoint reload — collects the probability it
writes, and computes AUROC against the released labels, split by fold-0 train/held-out membership.

Reading it:
  AUROC ~ 0.5 with a tiny probability spread  -> DEGENERATE (b)
  AUROC clearly < 0.5                         -> INVERTED (c); 1 - p is the fix
  AUROC clearly > 0.5 on held-out             -> head is fine (a); the hidden set differs
  high on train, ~0.5 on held-out             -> overfit, which is its own answer

Deliberately end-to-end through the container so the measurement includes every preprocessing step
the evaluator will apply, including the deliberate decision NOT to conform T5's spacing.
"""
import csv
import json
import os
import subprocess
import sys
import time

R = "/scratch/<cluster-user>/cliu238/fomo26"
SIF = f"{R}/containers/task5.sif"
RAW = f"{R}/task_raw/Task_5/preprocessed"
LABELS = f"{R}/raw_labels/CLS003_FOMO26_Polymicrogyria/labels.csv"
SPLIT = f"{R}/processed_data/CLS003_FOMO26_Polymicrogyria"
WORK = f"{R}/g3_t5"
OUT = f"{WORK}/g3_t5_sanity.json"


def load_labels():
    lab = {}
    with open(LABELS) as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            path, y = row[0], row[1].strip()
            sid = None
            if "/preprocessed/" in path:
                sid = path.split("/preprocessed/")[-1].split("/")[0]
            if sid is None:
                continue
            try:
                lab[sid] = int(float(y))
            except ValueError:
                pass
    return lab


def membership():
    def sids(paths):
        out = set()
        for p in paths:
            if "/preprocessed/" in str(p):
                out.add(str(p).split("/preprocessed/")[-1].split("/")[0])
        return out
    tr = va = te = set()
    f = f"{SPLIT}/split_80_10_10.json"
    if os.path.isfile(f):
        d = json.load(open(f))
        tr, va = sids(d[0].get("train", [])), sids(d[0].get("val", []))
    f2 = f"{SPLIT}/TEST_80_10_10.json"
    if os.path.isfile(f2):
        te = sids(json.load(open(f2)))
    return tr, (va | te)


def auroc(pairs):
    """Mann-Whitney AUROC with proper tie handling (midranks)."""
    pos = [p for y, p in pairs if y == 1]
    neg = [p for y, p in pairs if y == 0]
    if not pos or not neg:
        return float("nan"), len(pos), len(neg)
    vals = sorted(set(pos + neg))
    rank = {}
    ordered = sorted(pos + neg)
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1] == ordered[i]:
            j += 1
        r = (i + j) / 2.0 + 1.0            # midrank, 1-based
        rank[ordered[i]] = r
        i = j + 1
    rsum = sum(rank[p] for p in pos)
    n1, n0 = len(pos), len(neg)
    return (rsum - n1 * (n1 + 1) / 2.0) / (n1 * n0), n1, n0


def main():
    os.makedirs(WORK, exist_ok=True)
    lab = load_labels()
    train, heldout = membership()
    subs = sorted(d for d in os.listdir(RAW) if os.path.isdir(f"{RAW}/{d}"))
    print(f"container : {SIF}")
    print(f"subjects  : {len(subs)}   labels: {len(lab)}   train: {len(train)}   held-out: {len(heldout)}")
    print(f"held-out ids: {sorted(heldout)}\n", flush=True)

    recs = []
    for n, sid in enumerate(subs, 1):
        t1 = None
        for ses in sorted(os.listdir(f"{RAW}/{sid}")):
            c = f"{RAW}/{sid}/{ses}/t1.nii.gz"
            if os.path.isfile(c):
                t1 = c
                break
        if t1 is None or sid not in lab:
            print(f"  skip {sid} (t1={t1 is not None} label={sid in lab})", flush=True)
            continue
        outp = f"{WORK}/{sid}.txt"
        if not os.path.isfile(outp):
            # --bind is REQUIRED: apptainer does not auto-mount /scratch on every DSAI node.
            # Omitting it produced a false 0/7 once already (job 1983671).
            cmd = ["apptainer", "exec", "--bind", f"{R}:{R}", SIF,
                   "python", "/app/predict.py", "--t1", t1, "--output", outp]
            t0 = time.time()
            pr = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            dt = time.time() - t0
            if pr.returncode != 0:
                print(f"  ERR {sid} rc={pr.returncode}: {pr.stderr.strip()[-160:]}", flush=True)
                continue
        else:
            dt = 0.0
        try:
            p = float(open(outp).read().strip())
        except Exception as e:
            print(f"  ERR {sid} unreadable output: {e}", flush=True)
            continue
        recs.append({"sid": sid, "y": lab[sid], "p": p,
                     "membership": "train" if sid in train else "held_out"})
        if n % 5 == 0 or dt > 0:
            print(f"  [{n}/{len(subs)}] {sid} y={lab[sid]} p={p:.6f} ({dt:.1f}s)", flush=True)

    json.dump(recs, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}  ({len(recs)} cases)\n", flush=True)

    print("=" * 92)
    print("G3 — T5 SHIPPED HEAD, end-to-end through task5.sif on released data")
    print("=" * 92)
    for memb in ("ALL", "train", "held_out"):
        sel = [r for r in recs if memb == "ALL" or r["membership"] == memb]
        if not sel:
            continue
        ps = [r["p"] for r in sel]
        a, n1, n0 = auroc([(r["y"], r["p"]) for r in sel])
        mn, mx = min(ps), max(ps)
        mean = sum(ps) / len(ps)
        sd = (sum((x - mean) ** 2 for x in ps) / max(1, len(ps) - 1)) ** 0.5
        print(f"\n  {memb:9s} n={len(sel):3d} (pos={n1} neg={n0})")
        print(f"     AUROC        = {a:.4f}   (1-AUROC = {1-a:.4f})")
        print(f"     prob spread  = min {mn:.6f}  max {mx:.6f}  mean {mean:.6f}  sd {sd:.6f}")
        if memb == "held_out":
            print(f"     mean p | y=1 = {sum(r['p'] for r in sel if r['y']==1)/max(1,n1):.6f}")
            print(f"     mean p | y=0 = {sum(r['p'] for r in sel if r['y']==0)/max(1,n0):.6f}")

    print("\n" + "-" * 92)
    print("VERDICT")
    all_ps = [r["p"] for r in recs]
    m = sum(all_ps) / len(all_ps)
    sd = (sum((x - m) ** 2 for x in all_ps) / max(1, len(all_ps) - 1)) ** 0.5
    a_all, _, _ = auroc([(r["y"], r["p"]) for r in recs])
    ho = [r for r in recs if r["membership"] == "held_out"]
    a_ho, _, _ = auroc([(r["y"], r["p"]) for r in ho]) if ho else (float("nan"), 0, 0)
    if sd < 1e-3:
        print("  (b) DEGENERATE — the head emits an essentially constant probability.")
        print("      A new head is required; no threshold or sign change can help.")
    elif a_all < 0.40:
        print(f"  (c) INVERTED — AUROC {a_all:.4f} on all data, i.e. 1-p would score {1-a_all:.4f}.")
        print("      ⚠️ Confirm on HELD-OUT before acting; an inverted TRAIN fit is a different bug.")
    elif a_ho == a_ho and a_ho > 0.65:
        print(f"  (a) The head discriminates on held-out data (AUROC {a_ho:.4f}).")
        print("      The sub-chance hidden score is then a distribution-shift story, not a broken head.")
    else:
        print(f"  AMBIGUOUS — all-data AUROC {a_all:.4f}, held-out {a_ho:.4f}, prob sd {sd:.4f}.")
        print("      Not degenerate, not cleanly inverted. Do NOT spend a T5 attempt on this evidence.")
    print("-" * 92)
    print("⚠️ n is small (48 total, ~10 held-out): a held-out AUROC here has a very wide CI.")
    print("   Treat this gate as a KILL check for (b)/(c), never as a promote signal.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
