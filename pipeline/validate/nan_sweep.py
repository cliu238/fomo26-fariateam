#!/usr/bin/env python3
"""Full-corpus sweep of every real FOMO26 finetune input volume: NaN/Inf, ndim,
orientation, dtype. READ-ONLY."""
import glob, os
import numpy as np, nibabel as nib
from nibabel.orientations import aff2axcodes
R="/scratch/<cluster-user>/cliu238/fomo26/task_raw"
BASES=[("1",f"{R}/Task_1/Task_1/Task_1/preprocessed"),("2",f"{R}/Task_2/Task_2/Task_2/preprocessed"),
       ("3",f"{R}/Task_3/Task_3/Task_3/preprocessed"),("4",f"{R}/Task_4/Task_4/preprocessed"),
       ("5",f"{R}/Task_5/preprocessed")]
tot=0; bad_nan=[]; bad_nd=[]; ax=set(); dt=set()
for t,b in BASES:
    fs=sorted(glob.glob(os.path.join(b,"*","ses*","*.nii.gz")))
    for p in fs:
        im=nib.load(p); d=np.asanyarray(im.dataobj)
        tot+=1
        ax.add("".join(aff2axcodes(im.affine))); dt.add(str(im.header.get_data_dtype()))
        if d.ndim!=3: bad_nd.append((t,p,d.shape))
        f=d.astype(np.float32)
        nn=int(np.isnan(f).sum()); ni=int(np.isinf(f).sum())
        if nn or ni: bad_nan.append((t,p,nn,ni))
    print(f"task{t}: {len(fs)} volumes scanned",flush=True)
print(f"\nTOTAL volumes scanned: {tot}")
print(f"orientations seen: {sorted(ax)}")
print(f"header dtypes seen: {sorted(dt)}")
print(f"volumes with NaN or Inf: {len(bad_nan)}")
for x in bad_nan[:20]: print("  ",x)
print(f"volumes NOT 3-D: {len(bad_nd)}")
for x in bad_nd[:20]: print("  ",x)
