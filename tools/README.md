# Tools

Small scripts that produce the artifacts the containers ship, plus the control we consider
mandatory for any claim about a pretrained encoder.

| script | what it does |
|---|---|
| `create_random_init_checkpoint.py` | writes a randomly initialised checkpoint with the same architecture as a pretrained one |
| `fit_t5_probe_head.py` | fits the Task-5 logistic probe and writes `t5_probe_head.json` |
| `freeze_t67_centring_mean.py` | computes the Task-6/7 embedding centring vector and writes `t67_centring_mean.json` |

## The random-init control

`create_random_init_checkpoint.py` produces a checkpoint that is architecturally identical to
a pretrained one but has never seen data. Finetuning from it, with the exact same recipe and
the same number of seeds, is the only way to say what pretraining actually bought.

We would argue this is not optional. Two findings in this project depended on it:

- at the framework's default finetuning learning rate (`1e-3`) a pretrained encoder and a
  random one finish in the same place — without the control we would have reported a
  pretraining effect that was really a learning-rate artifact;
- on several tasks the honest answer is "no measurable ordering", which you can only state if
  you ran the control.

## The Task-5 probe

`fit_t5_probe_head.py` takes pooled encoder features for the Task-5 finetuning subjects and
fits a standardised, L2-regularised logistic regression, selecting the regularisation strength
by repeated out-of-fold AUROC. The features come from a frozen encoder run over the same feed
geometry the container uses at inference: 0.65 mm isotropic resampling, a fixed 104 mm box on
the head-mask centroid, z-scoring inside the box, then a mean-pool of the deepest encoder
stage (`inference/t5_probe_feed.py` is that feed).

The output JSON records the fitted scaler and coefficients along with the diagnostics we
pre-registered — nested-CV AUROC, a permutation p-value, a random-encoder control, and the
verdict of the cue-free gate, which came back VOID. All of that ships inside the container.

## The Task-6/7 centring vector

`freeze_t67_centring_mean.py` computes the element-wise mean of the embeddings of the Task-3
finetuning subjects under the same frozen encoder, and freezes it into a JSON. The container
subtracts it from every embedding it writes.

This exists because our first embedding container had a large constant offset in embedding
space: macro-F1 was 0.358 while AUROC was 0.627. Recentring moved F1 to 0.464 and barely moved
AUROC — the signature of an offset that destroys an argmax decision while leaving the ranking
intact. If you evaluate embeddings with both a threshold-free and a threshold-dependent metric
and only one of them is bad, suspect an offset before you suspect the representation.

The vector is a function of the encoder weights, so it must be recomputed for any other
encoder. It is derived only from finetuning-set embeddings; no scored or hidden subject is
involved.
