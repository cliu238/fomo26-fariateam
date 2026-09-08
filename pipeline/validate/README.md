# Pre-submission validation probes (2026-08-01)

Diagnostic scripts written during the from-source pre-submission audit. They are the
reproducible evidence behind the robustness findings in
`docs/presubmission_verification_20260801.md`. None of them modify a `.sif`, a checkpoint,
or anything on Synapse — all are read-only against the built containers.

- `input_survey.json` — survey of all 735 organizer-released volumes: dimensionality, dtype,
  spacing, NaN/Inf incidence. This is what establishes that **0 of 735 are 4-D and 0 contain
  NaN/Inf**, which is the whole basis for not rebuilding the containers defensively.
- `edge_cases.py` / `.slurm` — feeds deliberately hostile inputs (4-D `(X,Y,Z,1)`, mismatched
  modality shapes, unusual orientations, anisotropic spacing, integer dtypes, undersized
  volumes) to the real `.sif`. Source of the "4-D crashes every container" finding and of the
  confirmation that orientation/anisotropy/dtype are all handled correctly.
- `nan_sweep.py` / `.slurm` — NaN/Inf propagation: shows T1/3/5 emit the literal string `nan`
  at rc=0 and T2/4 emit an all-zero mask, i.e. a silent, format-valid failure.
- `emb_diversity.py` / `.slurm` — T6/T7 embedding structure across subjects and contrasts.

Re-run any of these before a future rebuild; they are the regression suite for the
robustness gaps we consciously accepted rather than patched.
