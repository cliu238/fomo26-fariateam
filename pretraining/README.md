# Pretraining

LeJEPA pretraining on FOMO300K: the objective behind our Methods-track foundation model.

The encoder is the challenge backbone (`resenc_unet_b`, a 3D residual-encoder U-Net, ~90.3 M
parameters in the encoder) used unmodified. Everything here is the *objective* that trains it.

| file | what it is |
|---|---|
| `lejepa/lejepa_module.py` | the pretraining module: multi-view invariance + SIGReg, plus the auxiliary reconstruction term |
| `lejepa/sigreg.py` | the anti-collapse term, with a runnable statistical self-test |
| `configs/lejepa_resenc_b_v3.yaml` | **the shipped recipe** |
| `configs/lejepa_resenc_b.yaml` | plain LeJEPA baseline (no strong augmentation, no reconstruction) |
| `configs/ablations/aux_recon_*.yaml` | reconstruction-weight sweep, 0.0 to 0.5 |
| `run_pretrain.sh` | launch script |
| `tests/test_lejepa_smoke.py` | CPU smoke test, no framework or data required |

## The objective in one paragraph

For each volume we build V = 4 independently augmented 3D views and pass all of them through
the same encoder and the same projector. An invariance term pulls the four projected
embeddings together; SIGReg pushes the *distribution* of projected embeddings towards an
isotropic Gaussian, which is what stops the whole thing collapsing to a constant. There is no
teacher network, no stop-gradient, no momentum encoder, no predictor and no masking — the
views are symmetric by construction. On top of that, a small MSE reconstruction term through
the U-Net decoder (weight 0.1) acts as a stability anchor: without a small reconstruction weight
the projector collapses. It is not decoder initialisation for the downstream tasks — the
segmentation finetune in this repository runs with `load_decoder: False` — and it is not a
performance knob (larger weights are downstream worse).

## Install

Pinned versions matter here; the framework, torch and lightning are ABI-coupled.

```
python 3.11
torch 2.6.0   torchvision 0.21.0   lightning 2.4.0
asparagus 0.4.0            (the challenge-provided framework, commit a074e1f)
asparagus_preprocessing 0.1.6
```

This directory is an **overlay** on asparagus rather than a fork of it, so that what is ours
is unambiguous. To apply it:

```bash
# 1. install the challenge framework
git clone https://github.com/Sllambias/asparagus.git
cd asparagus && git checkout a074e1f && pip install -e . && cd ..

# 2. drop in the LeJEPA module (both files go in the same package, the relative import
#    between them then resolves)
cp pretraining/lejepa/lejepa_module.py pretraining/lejepa/sigreg.py \
   asparagus/asparagus/modules/lightning_modules/

# 3. register it so the config can name it
cat >> asparagus/asparagus/modules/lightning_modules/__init__.py <<'EOF'
from .lejepa_module import LeJEPASelfSupervisedModule
EOF

# 4. add the configs
mkdir -p asparagus/configs/projects/lejepa/pretrain
cp pretraining/configs/*.yaml            asparagus/configs/projects/lejepa/pretrain/
cp pretraining/configs/ablations/*.yaml  asparagus/configs/projects/lejepa/pretrain/
```

asparagus reads its paths from environment variables (`ASPARAGUS_DATA`, `ASPARAGUS_MODELS`,
`ASPARAGUS_CONFIGS`, `ASPARAGUS_RESULTS`, `ASPARAGUS_RAW_LABELS`); it also loads a `.env` from
the working directory. Materialize FOMO300K with the challenge's own preprocessing before
running anything here.

## Run

```bash
./run_pretrain.sh                     # the shipped recipe, 4 GPUs
```

The shipped encoder was trained on 4x H100 NVL (96 GB) on one node for about three days.

## Verify without a cluster

Both checks run on CPU in seconds and need only torch (the smoke test also imports torchvision):

```bash
python pretraining/lejepa/sigreg.py --selftest     # statistical check of the SIGReg term
python pretraining/tests/test_lejepa_smoke.py      # end-to-end step on a tiny stand-in model
```

The smoke test asserts the thing that is easy to get wrong: with the shipped settings the
auxiliary reconstruction term must actually deliver gradient to the decoder, and with the
plain settings the decoder must stay frozen.

## What "v3" changes, and why

| setting | plain | shipped | why |
|---|---|---|---|
| `strong_augment` | False | **True** | with weak augmentation the invariance term is already near zero at initialisation on 3D brain MRI — the views are too similar for the encoder to learn from |
| `freeze_decoder` | True | **False** | see below |
| `aux_recon_weight` | 0.0 | **0.1** | gives the decoder a gradient path, which is what keeps the projector from collapsing; it is not decoder initialisation for the downstream tasks |

`freeze_decoder: False` and `aux_recon_weight > 0` must be set together. The LeJEPA terms use
an encoder-only forward, so a trainable decoder with no gradient path makes distributed
training report unused parameters. This also means the decoder-unfreeze and the reconstruction
term cannot be ablated separately — the cleanest decomposition available is
`{strong augmentation}` versus `{unfreeze + reconstruction}` as a bundle.

### What the reconstruction weight does (`configs/ablations/`)

It is a stability anchor, not a performance knob:

| weight | outcome |
|---|---|
| 0.0 (with strong augmentation) | projector collapses early in training |
| 0.03, 0.05 | stable |
| 0.1 (shipped) | stable; best downstream brain age of the points we ran |
| 0.25 | stable; downstream brain age **worse** (4.57 vs 4.14 MAE) |
| 0.5 | stable; worse again (4.74) |

Those MAE figures are an internal 3-seed finetuning read on the brain-age task, not a hidden
validation result, and each weight is a **single** pretraining run — given how large
run-to-run variance turned out to be (below), treat the ordering as indicative rather than
established.

Two things follow. First, more reconstruction is not better: the term earns its place by
keeping training stable, not by improving transfer. Second, with the *weak* augmentation of the
plain recipe, weight 0 is perfectly stable — so it is strong augmentation that creates the need
for the anchor. By elimination, the augmentation is what drives this recipe's advantage; the
decoder-unfreeze and reconstruction are passengers that make it feasible.

## Things that cost us time

- **Dataloader workers.** The framework defaults to 40 workers. On a node with fewer cores
  than that this OOM-kills the host rather than failing cleanly. Set `hardware.num_workers`
  to at most the number of CPUs you were allocated.
- **Run length is set by samples, not epochs.** `training.max_samples` controls it. An
  "epoch" in this framework is a fixed number of batches, not a pass over the data, so epoch
  counts are not comparable across GPU counts — report optimizer steps and samples seen.
- **The pretraining checkpoint is overwritten in place.** The callback writes one filename and
  keeps overwriting it, so a finished run leaves only its final state. If you want to study
  downstream quality as a function of pretraining length, snapshot the checkpoint out of the
  run directory while the job is still running; otherwise that trajectory is unrecoverable.
- **Run-to-run variance is large.** Two pretraining runs of an identical recipe, compared at
  identical length, differed downstream by about as much as the differences we were trying to
  measure between recipes. Any claim that one pretraining recipe beats another needs more than
  finetuning-seed error bars — it needs repeated pretraining runs.
