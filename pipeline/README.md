# `pipeline/` — the code that produced the FOMO26 results

This directory is the **cluster-side pipeline** behind the FOMO26 submissions described in the
repository root `README.md`: the pretraining launches, the preprocessing call sites, the per-task
finetunes, the k-fold and ensemble builders, the container builds, the validator and probe runs,
the submission bookkeeping, and the in-flight fixes that changed the leaderboard outcome.

The four directories published in August 2026 — `pretraining/`, `finetuning/`, `inference/`,
`tools/` — are a curated, self-contained subset and are **unchanged** by this release. This tree is
the wider machinery around them. Where the two overlap, the earlier publication wins and this tree
does not duplicate it (see *What is not here*).

**Licence:** Apache-2.0, as the rest of this repository. The pretrained encoder weights are a
separate artefact under CC BY-NC-SA 4.0 and are gated elsewhere (see the root `README.md`).

---

## What this is, honestly

These are **research operations scripts**, not a library. They were written to run on one specific
SLURM cluster against one specific data layout, and they are published as the historical record of
what was actually executed — not rewritten into something more general. Expect absolute cluster
paths, `#SBATCH` headers, partition and account flags, and long header comments arguing why a
particular gate exists. That argument-in-the-header style is deliberate: for most of these files
the reasoning is the useful part.

They will not run as-is anywhere else. They are readable, auditable and citable, which is the point.

---

## Layout

```
pipeline/
  README.md              this file
  MANIFEST.tsv           published path <- source path, stage, sha256, for every file here
  env/          (3)      install runbook, phase-0 environment verification, data-root layout
  pretrain/    (24)      LeJEPA pretraining launches: v3 (the shipped stem), its arms, the
                         cross-modal (cx_xmodal) runs, the R0/R1/R2 baselines, smoke gates
  preprocess/   (3)      the preprocessing call sites and the 1 mm conform
  finetune/    (11)      per-task finetune launches T1-T5, plus the k-fold and multi-arm drivers
  kfold_ensemble/ (17)   k-fold split builders, collectors, ensemble reference predictors and
                         container-vs-reference equivalence checks
  containers/  (38)      the .sif build launches and the per-task predict wrappers
  validate/    (25)      the organizers' official-validator wrappers, the container validation
                         launches, the pre-submission probes and the timing gates
  submit/       (6)      TEST-stage lineup freeze, queue probes, rank readout, submission tooling
  fixes/       (62)      the in-flight fixes: the T3/T4 geometry conform, the T5 cue-free probe,
                         the T6/T7 embedding centring, the T4 k-fold, and the G1-G5 gates
```

`MANIFEST.tsv` gives, for every file, the path it had in the private working repository. Nothing
here was renamed to hide where it came from.

---

## What is not here, and why

The full candidate pool was **1,604 tracked files** under `cluster/`, `containers/` and `scripts/`
in the private working repository. Every one of them was given a verdict by an ordered, first-match-
wins rule set, and the whole table is re-derivable by re-running the selector. **189** are here.

| Rule | Files | Why |
|---|---:|---|
| `R1-EXCLUDED-DIR` | 593 | private-cohort directories, excluded **by location** regardless of content |
| `R2-RESULT-ARTIFACT` | 482 | results artefacts (`.json .npz .csv .out .log .png .ckpt .sif …`) and environment files. Results are not pipeline code and are the highest-risk surface; the exception list is **empty** |
| `R3-PRIVATE-COHORT` | 72 | reads or names a private cohort, by path or by content |
| `R3b-PER-SUBJECT-DISCLOSURE` | 12 | a comment binds a **named released subject** to a value, a label, a split membership or an imaging attribute |
| `R4-ORGANIZER-CODE` | 0 | no challenge-framework source is redistributed here (checked, not assumed) |
| `R5-SIGREG-LICENCE` | 0 | no SIGReg implementation is re-shipped; the one publishable copy is already at `pretraining/lejepa/sigreg.py` |
| `R6-ALREADY-PUBLISHED` | 15 | a content twin of a file already published in this repository — not re-shipped, and not re-shipped under a different name |
| `R7b-IMPORT-COHERENCE` | 6 | would import a module this release does not publish |
| `R8-DEFERRED` | 235 | survives every content rule but is **arm-selection, screening or post-hoc analysis** rather than the chain that produced the shipped artefacts |

**The deferral is a first cut, not a claim that the rest does not exist.** The named deferred areas,
with counts: Open-track exploration 41 · pretraining-duration curves 21 · Primus/ViT arms 19 ·
frozen-probe and spike screens 18 · diagnostics and visualisation 17 · I-JEPA arms 16 · T4 screens
16 · T1 arms 10+9 · T4 atlas arm 9 · Open-track private-continuation 9 · T2 arms 8+9 · T5 readout
screens 8 · post-hoc/talk analysis 8 · SC5 screens 5 · ViT variants of the T5/T6/T7 paths 4 ·
cross-modal snapshot curve 2 · notes and runbooks 3 · other 3.

Four of the twelve `R3b` exclusions would have been a one-line edit. They are excluded anyway: on
a surface that cannot be un-published, an auditable line — *"excluded because a comment binds a
subject id to a label"* — is worth more than four files.

### The six shipped predict scripts are already published

`inference/` already carries the sanitised, documented versions of the **shipped** per-task
inference wrappers, plus `predict_base.py` and `t5_probe_feed.py`. They are not duplicated here.
Several wrappers in `pipeline/containers/` **import** `predict_base` or `t5_probe_feed` — those
modules are in `inference/`, which is where the container build stages them from.

---

## Redaction

Five substitutions were applied to the copies published here, and to nothing else. Where you see a
placeholder, that is what it stands for:

| Placeholder | What it replaced |
|---|---|
| `<cluster-user>` | a colleague's cluster account name |
| `<slurm-account>` | a colleague's SLURM allocation account name |
| `<user>@<login-host>` | an ssh login string containing a colleague's account name |
| `<repo-root>` | an absolute path to this project on one laptop |
| `<container-validator-checkout>` | an absolute path to a local checkout of the organizers' container validator |

510 substitutions across 146 of the 189 files. The first three are other people's institutional
account names; the last two are absolute paths on one laptop, one of which pointed at a file holding
an API token. *(The originals are deliberately not listed here — a redaction note that names what it
redacted is not a redaction.)* Everything else is unchanged — the cluster path structure, the SLURM headers, the node
names, the job ids. Rewriting those would make these no longer the scripts that produced the
results, which is the only thing they are good for.

The substitution is a token map and its inverse reproduces every source file byte-for-byte
(verified per file by sha256 before publication).

### Internal cross-references

These scripts were written inside a private working repository and their comments cited internal
task and plan records by number. Those citations have been removed: where the comment carried real
technical content it is kept and only the pointer is dropped, and a comment that was nothing but a
pointer is gone. 289 comment and docstring lines across 100 files were rewritten and 10 were
removed; the rewrite is recorded and reversible, and no code, string data or program output was
touched by it.

**Short opaque tokens — six digits, a dash, three characters — do still appear inside some program
output**: in provenance fields of the JSON records these scripts write, in a few container labels,
and in log banners. They are **internal provenance tags**: they say which piece of internal work
produced an artefact, they resolve to nothing outside our own tree, and they are left in place
because removing them would change the output schema of scripts whose whole purpose is to have
produced a specific, checkable artefact. 61 such tokens survive, in 27 files.

---

## Reading order, if you want the interesting parts

- `fixes/t3_*` and `fixes/t4_*` — the geometry conform. A head finetuned at one spacing and served
  a fixed-voxel crop at another sees a different anatomical field of view; conforming at inference
  was the single most consequential engineering result in the challenge.
- `fixes/t5_cuefree_probe.py`, `fixes/t5_geometry_probe.py` — why an internal AUROC of 1.000 meant
  nothing, and how the shortcut was isolated.
- `fixes/t67cond/` (as `fixes/conditioning_stats.py`, `fixes/equivalence_check.py`, …) — the
  embedding-centring fix, and the equivalence gates that proved the shipped path was unchanged.
- `containers/build_all.sh` and `pipeline/containers/build_*.slurm` — how each `.sif` was built and
  what had to pass before it was allowed to exist.
- `validate/` — the pre-submission probes: edge cases, embedding diversity, NaN sweeps, timing.

---

## Citation

See `CITATION.cff` in the repository root.
