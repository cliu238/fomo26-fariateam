# Finetuning

One recipe, five tasks. Only the entry point, the dataset, the head type and the epoch budget
change between tasks; everything else is deliberately held fixed so that comparisons between
encoders are not confounded by per-task tuning.

| file | what it is |
|---|---|
| `run_finetune.sh` | the launcher, parameterised over the five tasks |
| `data/CLS102_FOMO26_Infarct2mm.py` | Task 1 re-materialized at 2.0 mm isotropic |
| `data/SEG009i_FOMO26_Meningioma_ISO.py` | Task 2 re-materialized at 1.0 mm isotropic |
| `data/build_kfold_splits.py` | K-fold split builder (Task 4 ships a 3-member ensemble from an 8-fold family) |

## The shared recipe

```
model.finetune_lr=1e-4        training.epochs=30 (Task 3: 50)
training.warmup_epochs=4      training.batch_size=8
hardware.num_devices=1        data.train_split=split_80_10_10
segmentation only: training.decoder_warmup_epochs=2
```

Optimizer, schedule and augmentation are the framework defaults (SGD with Nesterov momentum
0.99, weight decay 3e-5, linear warm-up then cosine decay; the framework's standard
finetuning augmentation). The encoder is loaded by name and fully finetuned; heads and
segmentation decoders start from a random initialisation.

Two of these are not defaults and both matter:

- **`finetune_lr=1e-4`.** The framework default is `1e-3`. At `1e-3` the pretrained encoder is
  destroyed early in finetuning: a pretrained and a randomly initialised encoder end up in the
  same place, so any experiment comparing encoders at that learning rate measures nothing. If
  you are benchmarking foundation models with this framework, check this first.
- **`epochs=30`.** The finetuning sets are small (21 to 494 subjects). At 100 epochs they
  overfit; 30 epochs with 4 warm-up epochs was stable on all five tasks.

## Per task

| task | entry point | dataset | head | epochs | notes |
|---|---|---|---|---|---|
| 1 infarct | `asp_finetune_cls` | `CLS102_FOMO26_Infarct2mm` | `resenc_unet_b_clsreg` | 30 | late fusion; 6-seed logit-mean ensemble |
| 2 meningioma | `asp_finetune_seg` | `SEG009i_FOMO26_Meningioma_ISO` | `resenc_unet_b` | 30 | single model |
| 3 brain age | `asp_finetune_reg` | `REGR002_FOMO26_BrainAge` | `resenc_unet_b_clsreg` | 50 | single model |
| 4 trigeminal | `asp_finetune_seg` | `SEG010_FOMO26_TrigeminalNeuralgia` | `resenc_unet_b` | 30 | 8-fold CV, 3 folds ensembled |
| 5 polymicrogyria | `asp_finetune_cls` | `CLS003_FOMO26_Polymicrogyria` | `resenc_unet_b_clsreg` | 30 | **not shipped** — see below |

```bash
CKPT_PATH=/path/to/pretrained.ckpt ./run_finetune.sh t3
for s in 0 1 2 3 4 5; do SEED=$s CKPT_PATH=... ./run_finetune.sh t1; done   # Task 1 ensemble
python data/build_kfold_splits.py --task SEG010_FOMO26_TrigeminalNeuralgia \
       --kind seg --k 8 --seed 42 --data-root "$ASPARAGUS_DATA"
for f in 0 1 2 3 4 5 6 7; do FOLD=$f CKPT_PATH=... ./run_finetune.sh t4; done
```

### Task 1 — why 2 mm and late fusion

At native spacing the fixed 128-voxel centre crop covers a different amount of anatomy for
every subject: in-plane spacing ranges 0.439–0.898 mm across the released subjects, so
128 voxels spans 56–115 mm, while the acquired coverage is 158–250 mm. Most of the head is
cropped away, by a different amount per subject. Re-materializing at 2.0 mm isotropic makes
that crop a fixed 256 mm box for everyone.

Late fusion (`+model._cls_net.late_fusion=true`) passes each input sequence through the *same*
single-channel encoder and fuses the pooled features before the head. The pretrained encoder
has a 1-channel stem; under early fusion the first layer would have to change shape and could
not receive the pretrained weights at all.

These two changes plus the ensemble were introduced together, so we cannot attribute the
improvement to any one of them — on a separate evaluation cohort the geometry change alone was
not significant.

### Task 4 — why 8 folds and only 3 members

The finetuning set is 40 subjects. An 8-fold cross-validation retrain lets every subject train
in 7 of 8 folds, instead of the 32/40 a single split gives. The container ships 3 of those
fold models, logit-averaged: not because 3 was best, but because inference must fit the
challenge's 120 s/case budget, and each member costs about 24 s on top of ~18 s of fixed
overhead. Five members would have exceeded the budget.

Note for anyone reading the split files: the builder originally hardcoded a `kfold5_` filename
prefix regardless of `--k`, so a `--k 8` run wrote files named `kfold5_*`. That is fixed here
(the prefix now carries the real fold count), but it is worth knowing if you inherit old
splits.

### Task 5 — the finetuned head is not what we shipped

A finetuned classifier reached a near-perfect internal metric and then scored at chance on the
hidden validation set. The cause is a dataset-level shortcut: acquisition geometry recorded in
the image header alone predicts this label on the released subjects at AUROC 0.93. The shipped
model is therefore a frozen encoder plus a logistic probe on a fixed anatomical box
(`inference/t5_probe_feed.py`, `tools/fit_t5_probe_head.py`). We could not demonstrate that the
probe is fully free of the same shortcut, and we say so in the shipped artifact itself.

The general lesson we took from this: before trusting any internal metric, check whether
metadata alone predicts the label.
