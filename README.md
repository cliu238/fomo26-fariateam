# FOMO26 — FariaTeam

Code for our entries to the **FOMO26 Foundation Model Challenge for Brain MRI**
(MICCAI 2026). This release covers our LeJEPA foundation encoder — pretrained on FOMO300K
with a [LeJEPA](https://arxiv.org/abs/2511.08544) objective — together with the
task-adaptation recipes and the six inference containers built on it for the seven challenge
tasks. How this code maps onto our two final challenge entries is stated precisely below.

Chunyi (Eric) Liu, Joshua Shun Liu, Andreia V. Faria — Johns Hopkins University.

**About the numbers in this repository.** The organizers have published the final test
results: https://fomo26.github.io/results/.

Final standings (the organizers' weighted average of per-task ranks — the two segmentation
tasks weighted 25% each, the other five tasks 10% each; lower is better):

- Methods track: **3rd of 33 teams** (weighted average rank 9.275)
- Open track: **2nd of 16 teams** (weighted average rank 5.45)

We were the only team to place in the top 3 of both tracks.

Every number quoted inside this repository predates that announcement and is one of two
things, each labelled at the place it is used:

- *hidden-validation* reads — scored by the organizers on held-out data during the validation
  stage, which they state does not determine the test-phase ranking;
- *internal* reads — our own splits, cross-validation folds or ablations, often at small n.

They are here as the evidence for engineering decisions, not as standings.

## What is here

```
pretraining/   the LeJEPA objective, its configs, and an ablation sweep
finetuning/    one shared finetuning recipe across the five supervised tasks
inference/     the six containers we submitted, including the inference-time geometry fix
tools/         scripts that produce the shipped non-network artifacts and a random-init control
```

## How this code relates to our final entries

We fielded two different foundation models, one per track. The track assignment changed late
in the challenge, so it is worth stating precisely:

- **Methods track:** our second, independently pretrained encoder, which adds a cross-modal
  content/style objective and is pretrained on FOMO300K only. It was originally submitted on
  the Open track; on 27 August 2026 the organizers reclassified it to the Methods track,
  since the Open track is reserved for models whose pretraining goes beyond FOMO300K. Its
  pretraining code is not in this release and will be added separately.
- **Open track:** the LeJEPA encoder from this repository, continued for a short pretraining
  tail (2,133 further steps) on roughly 13,300 brain-MRI scans from a private Johns Hopkins
  cohort plus a replayed FOMO300K fraction. The private data was used for pretraining only;
  none of it is redistributed or described here beyond this count.

The task-adaptation recipes and inference wrappers in this repository were used for both
final entries, with each task head refit per encoder; the containers described here are the
six built from the LeJEPA encoder.

Pretrained encoder weights for the models described here are published at
https://huggingface.co/cliu56/fomo26-fariateam-encoders. They are encoder-only extracts and are
released under CC BY-NC-SA 4.0 behind an access gate, which is a different licence from this
repository's Apache-2.0 code: the weights are derived from FOMO300K, whose CC BY-NC-SA
ShareAlike terms carry over to anything built on it, and whose constituent datasets carry Data
Use Agreements that must travel with the weights. Accepting those terms on the model page is
what the gate is for.

## The method

**Pretraining.** V = 4 independently augmented 3D views of each volume go through the same
encoder and projector. An invariance term pulls their projections together; SIGReg pushes the
distribution of projections towards an isotropic Gaussian, which is the only thing preventing
collapse — there is no teacher, no stop-gradient, no momentum encoder, no predictor, no
masking. A small reconstruction term through the U-Net decoder keeps that decoder trained, so
the segmentation tasks inherit something useful from pretraining rather than a random decoder.
Backbone: the challenge's `resenc_unet_b`, unmodified.

**Finetuning.** One recipe for every task, deliberately not tuned per task, so that encoder
comparisons are not confounded. The single most important setting is the finetuning learning
rate: the framework default of `1e-3` destroys the pretrained encoder, and at that setting a
pretrained and a randomly initialised encoder are indistinguishable.

**Inference.** Six containers. Tasks 1–4 ship finetuned heads; Task 5 ships a frozen encoder
with a logistic probe; Tasks 6 and 7 share one container that writes a 320-d embedding. All
six derive from the same pretrained encoder.

## What we would tell another team

These are the findings that changed our own decisions, in rough order of how much they moved
numbers:

**1. Input geometry mattered more than the pretraining objective.** The framework crops a fixed
number of *voxels*, so a subject scanned at 0.5 mm and one scanned at 1.0 mm have the network
look at anatomical boxes differing twofold in millimetres. When a head is finetuned on data at
one spacing and then run on data delivered at native spacing, the field of view silently
changes and performance collapses.

The fix is to make train and inference geometry agree, and there are two ways to do it. Where
the finetuning set already sat at a single spacing (brain age, trigeminal), resampling the
input at inference time — a few lines, no retraining — moved brain age from 14.5 to 9.7 years
MAE and trigeminal segmentation by +0.026 Dice on hidden validation data. Where it did not
(infarct, meningioma), we re-materialized the finetuning data at a fixed spacing and conformed
to the same one at inference. Five of our six containers end up doing one or the other; the
exception is the embedding container, which consumes the preprocessed volume as delivered. See
`inference/predict_base.py` and `finetuning/data/`.

**2. Metadata shortcuts before internal metrics.** On Task 5, anatomical coverage read from the
image header alone — no image content at all — predicts the label at AUROC 0.93 on the released
subjects *(internal)*. Our finetuned classifier reached a near-perfect internal metric and then
scored at chance, 0.48 AUROC, on hidden validation. We replaced it with a frozen encoder and a
logistic probe on a fixed anatomical box, which reads 0.69 on hidden validation *(its own
internal nested-CV estimate was 0.76, CI 0.64–0.91 — the gap between those two is itself worth
noting)*. We still cannot prove the probe is free of the same shortcut, and the shipped artifact
says so in a field of its own. Run a metadata-only control before trusting any internal number.

**3. Pretraining run-to-run variance is large.** Two pretraining runs of an *identical* recipe,
compared at identical length, differed downstream by about as much as the differences we were
trying to measure between recipes. Comparing pretraining objectives with finetuning-seed error
bars alone is not enough; that comparison needs repeated pretraining runs, which is expensive
and, in our reading, rarely done.

**4. Keep checkpoint selection identical across compared runs.** An unmatched best-vs-last
checkpoint choice was worth +0.055 AUROC to us — larger than the effect we were trying to
measure at the time.

**5. Small negative results.** Test-time augmentation (8-way mirroring) helped internally and
then did nothing on hidden data. A ViT backbone (Primus) collapsed to a near-constant predictor
at every finetuning learning rate we tried and lost to the CNN encoder on brain age by a wide
margin — though frozen linear probing on the same ViT features behaved normally, so what we
observed is a gradient-finetuning failure in this low-data regime, not evidence about ViTs in
general. Our LeJEPA encoder ties the challenge's AMAES baseline recipe on segmentation and is
ahead only on brain age; on the rest we report no ordering.

## Reproducing

Each directory has its own README with the exact commands. In short:

```bash
# 1. install the challenge framework and apply the LeJEPA overlay
#    (pretraining/README.md has the exact steps and version pins)
./pretraining/run_pretrain.sh

# 2. finetune, one task at a time
CKPT_PATH=/path/to/pretrained.ckpt ./finetuning/run_finetune.sh t3

# 3. build the containers
#    (inference/README.md)
```

Two checks run on CPU in seconds (torch + torchvision only), with no framework, no GPU and no data:

```bash
python pretraining/lejepa/sigreg.py --selftest
python pretraining/tests/test_lejepa_smoke.py
```

## Citing

See `CITATION.cff`. Please also cite the LeJEPA paper, the asparagus framework and the FOMO26
challenge itself; `NOTICE` lists what this work builds on.

## Licence

Apache 2.0 (`LICENSE`). The challenge data is not redistributed here and remains subject to the
organizers' terms.
