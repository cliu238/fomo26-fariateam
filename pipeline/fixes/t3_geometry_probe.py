"""Controlled T3 geometry probe: same subjects, known ages, ONLY the voxel geometry changes.

Tests the hypothesis that task3.sif silently depends on the input being ~1mm isotropic,
because predict_base does NO resampling and CenterCrops 128^3 in VOXEL space.
Generates perturbed NIfTIs, then scores them all with ONE in-container model load.
"""
import csv, json, os, sys, numpy as np, nibabel as nib
from scipy.ndimage import zoom

R="/scratch/<cluster-user>/cliu238/fomo26"
OUT=f"{R}/t3probe"; os.makedirs(OUT, exist_ok=True)
N=int(os.environ.get("NSUBJ","30"))

ages={}
for row in csv.reader(open(f"{R}/raw_labels/REGR002_FOMO26_BrainAge/labels.csv")):
    if len(row)>=2:
        sid=row[0].split("/preprocessed/")[-1].split("/")[0]
        try: ages[sid]=float(row[1])
        except Exception: pass

test=json.load(open(f"{R}/processed_data/REGR002_FOMO26_BrainAge/TEST_80_10_10.json"))
subs=[]
for p in test:
    sid=str(p).split("/preprocessed/")[-1].split("/")[0]
    raw=f"{R}/task_raw/Task_3/Task_3/Task_3/preprocessed/{sid}/ses-01/t1w.nii.gz"
    if sid in ages and os.path.isfile(raw): subs.append((sid,raw,ages[sid]))
subs=subs[:N]
print(f"subjects with age+image: {len(subs)}", flush=True)

def save(arr, zooms, path):
    aff=np.diag(list(zooms)+[1.0])
    aff[:3,3] = -np.array(arr.shape[:3])*np.array(zooms)/2.0   # keep brain centred
    nib.save(nib.Nifti1Image(arr.astype(np.float32), aff), path)

CONDS=["A_asis_1mm","B_iso0.7mm","C_iso1.5mm","D_aniso_1x1x5mm","E_shift40vox"]
man=[]
for sid,raw,age in subs:
    im=nib.load(raw); a=np.asarray(im.dataobj, dtype=np.float32)
    z=[float(x) for x in im.header.get_zooms()[:3]]
    for c in CONDS:
        f=f"{OUT}/{sid}__{c}.nii.gz"
        if not os.path.isfile(f):
            if c=="A_asis_1mm":   save(a, z, f)
            elif c=="B_iso0.7mm": save(zoom(a,[1/0.7]*3,order=1), [0.7]*3, f)
            elif c=="C_iso1.5mm": save(zoom(a,[1/1.5]*3,order=1), [1.5]*3, f)
            elif c=="D_aniso_1x1x5mm":
                small=zoom(a,[1,1,1/5.0],order=1); save(small,[1.0,1.0,5.0], f)
            elif c=="E_shift40vox":
                b=np.zeros_like(a); b[40:,:,:]=a[:-40,:,:]; save(b, z, f)
        man.append({"sid":sid,"cond":c,"age":age,"path":f})
json.dump(man, open(f"{OUT}/manifest.json","w"))
print(f"generated {len(man)} volumes across {len(CONDS)} conditions", flush=True)
