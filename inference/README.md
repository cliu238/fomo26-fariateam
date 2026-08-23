# Inference containers

The six containers we submitted. Seven tasks, six images: Tasks 6 and 7 share one embedding
container. All six derive from the same pretrained encoder.

| container | task | what it holds |
|---|---|---|
| `task1_infarct_predict.py` | 1, infarct classification | 6 finetuned seeds, logit-averaged; inputs resampled to 2.0 mm |
| `task2_meningioma_predict.py` | 2, meningioma segmentation | one finetuned model at 1.0 mm |
| `task3_brainage_predict.py` | 3, brain-age regression | one finetuned model; **inference-time conform to 1.0 mm** |
| `task4_trigeminal_predict.py` | 4, trigeminal segmentation | 3 cross-validation folds, logit-averaged; **inference-time conform to 0.5 mm** |
| `task5_polymicrogyria_predict.py` | 5, polymicrogyria classification | frozen encoder + logistic probe (`t5_probe_head.json`, feed in `t5_probe_feed.py`) |
| `task67_embedding_predict.py` | 6 and 7, linear probing / fairness | frozen encoder, writes a 320-d embedding, centred by `t67_centring_mean.json` |

`predict_base.py` is shared by all six.

## The one change worth copying: inference-time spacing conform

This is the single largest effect we measured, and it costs nothing to apply.

The framework crops a fixed number of **voxels**. If a head is finetuned on data at one
spacing and then run on data delivered at native spacing, the anatomical field of view changes
silently from subject to subject. Two of our tasks are finetuned on a single-spacing set —
brain age (494/494 subjects at exactly 1.0 mm) and trigeminal segmentation (40/40 at 0.5 mm) —
and both collapsed on hidden data at native spacing. Resampling the input to the finetuning
set's spacing before the crop, at inference only, fixed it:

| task | before | after | (validation-stage) |
|---|---|---|---|
| 3, brain age | MAE 14.48 y | **MAE 9.68 y** | correlation 0.24 → 0.67 |
| 4, trigeminal | 0.363 DSC / 0.583 NSD | **0.389 / 0.618** | same head, conform only |

The rule every wrapper follows is the same: **make the inference geometry match the geometry the
head was trained on.** There are two ways to get there, and the shipped containers use both:

| task | how train/test geometry is made to agree | conform at inference |
|---|---|---|
| 3, 4 | the finetuning set already sat at one spacing | **yes** — 1.0 mm / 0.5 mm; no retraining needed |
| 1, 2 | the finetuning set was re-materialized at a fixed spacing (`finetuning/data/`) | yes — to that same 2.0 mm / 1.0 mm |
| 5 | the probe feed defines its own geometry | yes — 0.65 mm plus a fixed 104 mm box |
| 6+7 | none needed | no — consumes the preprocessed volume as delivered |

Re-materializing and retraining (Tasks 1, 2) is the better fix when you can afford it. The
inference-only conform (Tasks 3, 4) is the cheap one, and it is the right fix precisely when
the finetuning set is *narrow* in spacing while the test data is not. Neither is a no-op you
should apply blindly: passing `target_spacing=None` really is an exact no-op — no interpolation
call is made at all — and that is the correct choice when the head genuinely trained across a
range of fields of view.

## What the wrappers replicate

The wrappers reproduce the framework's own validation/test path exactly, so that container
output matches what the trainer would produce:

- GPU + bf16 autocast (an early version ran on CPU in float32 and was ~10x over the time
  budget on segmentation, and produced out-of-distribution pooled features for the
  classification and embedding heads);
- RAS reorientation of every input modality;
- the framework's own test transforms — z-normalisation, min-pad-up and a centre crop for
  classification/regression/embedding; z-normalisation and min-pad-up followed by sliding-window
  prediction for segmentation, then unpad and reorient the mask back onto the input grid.

## Timing

The challenge budget is 120 s per case. Measured on an H100, each Task-4 ensemble member costs
about 24 s on top of ~18 s of fixed overhead, which is why that container ships three members
and not five — the member count is set by the budget, not by accuracy.

## Building

```bash
export ASPARAGUS_DIR=/path/to/asparagus        # staged into the image and pip-installed
./build.sh base                                # shared base, once
./build.sh task2 /path/to/task2_finetuned.ckpt
./build.sh task3 /path/to/task3_finetuned.ckpt
./build.sh task1 seed0.ckpt seed1.ckpt seed2.ckpt seed3.ckpt seed4.ckpt seed5.ckpt
./build.sh task4 fold_a.ckpt fold_b.ckpt fold_c.ckpt
./build.sh task5  /path/to/pretrained.ckpt     # frozen encoder
./build.sh task67 /path/to/pretrained.ckpt     # frozen encoder
```

Build on x86_64; cross-building for amd64 from Apple silicon fails.

Every dependency in `Apptainer.def` is pinned, including the base image by digest, because an
earlier rebuild from a floating tag silently drifted seven packages (one of them a *downgrade*).
Pinning makes future builds reproducible; it does not make a rebuild byte-identical to an
earlier image, since the image format is not bit-reproducible even from identical inputs.
Verify a rebuild by package manifest and behaviour, not by image hash.

## Running

Each wrapper takes the case's input sequences as named arguments and writes to `/output`,
following the challenge's container contract:

```bash
apptainer run --nv --bind /path/to/case:/input --bind /path/to/out:/output task3.sif \
    --t1 /input/t1.nii.gz --output /output/prediction.txt

apptainer run --nv --bind /path/to/case:/input --bind /path/to/out:/output task2.sif \
    --flair /input/flair.nii.gz --dwi /input/dwi.nii.gz --output /output/prediction.nii.gz
```

Run `--help` on any container to see the sequences it expects. Classification and regression
write a text file, segmentation writes a NIfTI mask on the input grid, and the Task-6/7
container writes a 320-d `.npy` embedding.

## A note on the Task-5 artifact

`t5_probe_head.json` carries its own pre-registered verdict field, and that verdict is
**VOID**: the gate we wrote in advance to decide whether the probe is free of the
acquisition-geometry shortcut did not return a usable answer. We ship the artifact with that
field intact rather than quietly dropping it. See `finetuning/README.md` for the background.
