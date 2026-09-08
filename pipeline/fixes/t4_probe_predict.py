"""T4 geometry probe — stage 2 of 3. Runs INSIDE task4.sif.

Loads the seg model ONCE, predicts every perturbed volume, writes each mask to
/probe/preds/<sid>__<cond>.nii.gz on the PERTURBED grid (seg_predict_mask already
restores the input orientation/grid). Scoring happens host-side in stage 3, so this
script needs nothing beyond what the container already ships.

Path remap: the manifest stores HOST paths; the probe dir is bound at /probe inside the
container, so every path is remapped by basename (same host-vs-container path bug class
the validator hit — handled up front).
"""
import json
import os
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, "/app")
from predict_base import load_model, seg_predict_mask, SEG_PATCH, DEFAULT_CKPT

PROBE = "/probe"
PRED_DIR = os.path.join(PROBE, "preds")
os.makedirs(PRED_DIR, exist_ok=True)

man = json.load(open(os.path.join(PROBE, "manifest.json")))

# task4: seg net, 1 input modality (t2w), 3 output channels (0=bg, 1=nerve, 2=vessel).
model = load_model(DEFAULT_CKPT, model_type="seg", input_channels=1, output_channels=3)
print(f"model loaded; {len(man)} volumes to predict", flush=True)

n_ok = n_err = 0
for i, m in enumerate(man):
    p_in = os.path.join(PROBE, "inputs", os.path.basename(m["path"]))
    p_out = os.path.join(PRED_DIR, os.path.basename(m["path"]))
    if os.path.isfile(p_out):
        n_ok += 1
        continue
    try:
        mask, ref = seg_predict_mask(model, [p_in], patch_size=SEG_PATCH)
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), ref.affine), p_out)
        n_ok += 1
    except Exception as exc:
        n_err += 1
        print(f"  ERR {m['sid']} {m['cond']}: {str(exc)[:110]}", flush=True)
    if i % 10 == 0:
        print(f"  ...{i}/{len(man)}  ok={n_ok} err={n_err}", flush=True)

print(f"DONE predicted ok={n_ok} err={n_err} of {len(man)}", flush=True)
