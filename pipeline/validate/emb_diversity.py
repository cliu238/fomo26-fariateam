#!/usr/bin/env python3
"""Does the task6/7 embedding actually DISCRIMINATE, or is it near-constant?

Runs task6.sif on 15 real inputs spanning ALL FIVE datasets and 5 different contrasts
(T1w 1mm, T2w 0.5mm, FLAIR, DWI, ADC, T1 PPMR). If the encoder forward pass were broken,
embeddings would be identical (or differ only by noise) regardless of contrast.
READ-ONLY: reads task_raw + task6.sif, writes only to EMB_TMP.
"""
import itertools, os, subprocess, sys, time
import numpy as np

ROOT = "/scratch/<cluster-user>/cliu238/fomo26"
RAW = os.path.join(ROOT, "task_raw")
TMP = os.environ.get("EMB_TMP", os.path.join(ROOT, "_validation_ro", "emb"))
os.makedirs(TMP, exist_ok=True)

INPUTS = [
    ("T3_t1w_sub001", f"{RAW}/Task_3/Task_3/Task_3/preprocessed/sub-001/ses-01/t1w.nii.gz"),
    ("T3_t1w_sub198", f"{RAW}/Task_3/Task_3/Task_3/preprocessed/sub-198/ses-01/t1w.nii.gz"),
    ("T3_t1w_sub396", f"{RAW}/Task_3/Task_3/Task_3/preprocessed/sub-396/ses-01/t1w.nii.gz"),
    ("T4_t2w_sub01", f"{RAW}/Task_4/Task_4/preprocessed/sub-01/ses-01/t2w.nii.gz"),
    ("T4_t2w_sub14", f"{RAW}/Task_4/Task_4/preprocessed/sub-14/ses-01/t2w.nii.gz"),
    ("T1_flair_sub01", f"{RAW}/Task_1/Task_1/Task_1/preprocessed/sub-01/ses-01/flair.nii.gz"),
    ("T1_flair_sub09", f"{RAW}/Task_1/Task_1/Task_1/preprocessed/sub-09/ses-01/flair.nii.gz"),
    ("T1_adc_sub01", f"{RAW}/Task_1/Task_1/Task_1/preprocessed/sub-01/ses-01/adc.nii.gz"),
    ("T1_dwi_sub01", f"{RAW}/Task_1/Task_1/Task_1/preprocessed/sub-01/ses-01/dwi_b1000.nii.gz"),
    ("T2_flair_sub01", f"{RAW}/Task_2/Task_2/Task_2/preprocessed/sub-01/ses-01/flair.nii.gz"),
    ("T2_dwi_sub16", f"{RAW}/Task_2/Task_2/Task_2/preprocessed/sub-16/ses-01/dwi_b1000.nii.gz"),
    ("T5_t1_sub25", f"{RAW}/Task_5/preprocessed/sub_25/ses_01/t1.nii.gz"),
    ("T5_t1_sub05", f"{RAW}/Task_5/preprocessed/sub_05/ses_01/t1.nii.gz"),
    ("T5_t1_sub24", f"{RAW}/Task_5/preprocessed/sub_24/ses_01/t1.nii.gz"),
    ("T3_t1w_sub494", f"{RAW}/Task_3/Task_3/Task_3/preprocessed/sub-494/ses-01/t1w.nii.gz"),
]


def main():
    r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or not [l for l in r.stdout.splitlines() if l.startswith("GPU ")]:
        print("TRIPWIRE_FAIL: no GPU — ABORT"); sys.exit(3)
    print("GPU:", r.stdout.strip())
    sif = os.path.join(ROOT, "containers", "task6.sif")
    vecs, names = [], []
    for name, path in INPUTS:
        if not os.path.isfile(path):
            print(f"  MISSING {name} {path}"); continue
        out = os.path.join(TMP, name + ".npy")
        t0 = time.perf_counter()
        p = subprocess.run(["apptainer", "exec", "--nv", sif, "python", "/app/predict.py",
                            "--input", path, "--output", out],
                           capture_output=True, text=True, timeout=600)
        el = time.perf_counter() - t0
        if p.returncode != 0:
            print(f"  {name}: CRASH rc={p.returncode} {el:.1f}s\n" +
                  "\n".join("    " + l for l in p.stderr.strip().splitlines()[-6:]))
            continue
        v = np.load(out)
        vecs.append(v); names.append(name)
        print(f"  {name:18s} {el:5.1f}s dim={v.shape[0]} norm={np.linalg.norm(v):.3f} "
              f"std={v.std():.4f} min={v.min():.4f} max={v.max():.4f} nzero={int((v==0).sum())}")
    M = np.stack(vecs)
    print(f"\nn={len(M)} dim={M.shape[1]}")
    print(f"all-identical: {bool(np.allclose(M, M[0], atol=1e-8))}")
    print(f"per-dim std across cases: mean={M.std(0).mean():.5f} max={M.std(0).max():.5f} "
          f"min={M.std(0).min():.6f}; per-dim mean magnitude={np.abs(M.mean(0)).mean():.5f}")
    n = np.linalg.norm(M, axis=1, keepdims=True)
    C = (M / n) @ (M / n).T
    off = C[~np.eye(len(M), dtype=bool)]
    print(f"pairwise cosine: min={off.min():.6f} max={off.max():.6f} mean={off.mean():.6f}")
    D = np.linalg.norm(M[:, None] - M[None], axis=-1)
    offd = D[~np.eye(len(M), dtype=bool)]
    print(f"pairwise L2   : min={offd.min():.4f} max={offd.max():.4f} mean={offd.mean():.4f} "
          f"(mean norm={n.mean():.3f})")
    # after centering (what a linear probe effectively sees)
    Mc = M - M.mean(0)
    nc = np.linalg.norm(Mc, axis=1, keepdims=True)
    Cc = (Mc / nc) @ (Mc / nc).T
    offc = Cc[~np.eye(len(M), dtype=bool)]
    print(f"CENTERED cosine: min={offc.min():.4f} max={offc.max():.4f} mean={offc.mean():.4f}")
    ev = np.linalg.svd(Mc, compute_uv=False) ** 2
    ev = ev / ev.sum()
    print(f"centered PCA explained-variance (top 6): {np.round(ev[:6], 4)}")
    print(f"effective rank (exp of entropy): {np.exp(-(ev[ev>0]*np.log(ev[ev>0])).sum()):.2f}")
    # nearest neighbour by contrast group
    print("\nnearest neighbour of each case (by centered cosine):")
    for i, nm in enumerate(names):
        j = int(np.argmax(np.where(np.eye(len(M))[i] > 0, -9, Cc[i])))
        print(f"  {nm:18s} -> {names[j]}  ({Cc[i, j]:.4f})")


if __name__ == "__main__":
    main()
