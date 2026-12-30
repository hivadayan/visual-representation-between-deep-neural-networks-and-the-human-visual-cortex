# NSD → V1 stimulus-response matrix

Build a stimulus × voxel matrix of fMRI responses from the
[Natural Scenes Dataset](https://naturalscenesdataset.org), then compare
V1 with visual model representations. The default run is subject 01,
`special100`, V1 and `betas_fithrf_GLMdenoise_RR`.

This page covers installation, data access, commands, outputs and layout.
For the scientific account see [Methods](docs/METHODS.md), the canonical
[Results](docs/RESULTS.md), [Validation](docs/VALIDATION.md) and
[NSD decisions / holdout chronology](docs/DECISIONS.md). For dated changes,
see the [changelog](CHANGELOG.md). Interpretation limits are collected in
[Limitations](../README.md#limitations).

## Install

Run commands below from this directory. Python ≥ 3.10 is required.

```bash
cd nsd-extraction
python -m pip install -c constraints.txt -e ".[rsa,figures]"
python -m pip install -c constraints.txt -e ".[dev]"  # tests and lint
```

The editable install provides the `nsd-extract` command. The pip-compiled
`constraints.txt` pins tested versions. For extraction and tests without
PyTorch, install `python -m pip install -c constraints.txt -e ".[dev]"`.
For CPU-only PyTorch wheels, see the [CI install](../.github/workflows/tests.yml).

## Data access

Inputs are accessed anonymously from `s3://natural-scenes-dataset` via HTTPS.
Metadata is small; beta files are streamed as resumable compressed prefixes,
not downloaded in full. Only the matching stimulus images are fetched by
HTTP range. Inputs, caches and outputs default to `<project>/data`. Beta
caches are large; for a project in a synced folder, redirect them:

```powershell
$env:NSD_DATA_ROOT = "C:\nsd-extract-data"
```

```bash
export NSD_DATA_ROOT=/data/nsd-extract
```

## Commands

### Extract responses

```bash
nsd-extract fetch
nsd-extract extract --only-session 9  # restricted pilot
nsd-extract extract                   # full subject-01 special100
nsd-extract extract --subject 2       # another participant
```

Extraction options include `--method mean|median|none`, `--force` and
`--offline`. The pilot has trial rows, not image-averaged rows; an offline
run skips the network HDF5 cross-check. See [check coverage](docs/VALIDATION.md#validation-check-coverage-by-run-type).

### Select a holdout

The CLI accepts `special100` (default), `holdout25`,
`holdout25_first30` and `holdout14_first30` as `--subset`. Run extraction
for every participant/subset needed before RSA; subsets have separate
processed directories. Frozen lists and provenance are checked on load.

```bash
nsd-extract extract --subset holdout25
nsd-extract extract --subject 2 --subset holdout25_first30
nsd-extract extract --subject 2 --subset holdout14_first30
```

See [Methods](docs/METHODS.md#rdms-and-layer-ranking) and the
[freeze chronology](docs/DECISIONS.md#holdout-freeze-chronology) for
selection rules and limits.

### VGG16, RSA and controls

Requires a completed, validated extraction for the requested subject and
subset. By default the commands use subject 01 and `special100`.

```bash
nsd-extract rsa-vgg16 --fetch-only      # stimuli only; no torch
nsd-extract rsa-vgg16 --fetch-weights   # weights + RSA
nsd-extract rsa-vgg16 --controls        # additional controls
nsd-extract rsa-generalize --fetch-weights
nsd-extract rsa-generalize --holdout-subset holdout25_first30
nsd-extract rsa-vgg16 --subject 2 --subset holdout25_first30
```

For an existing official checkpoint use `--weights-path
path/to/vgg16-397923af.pth` instead of `--fetch-weights`. The official
checkpoint is available at
`https://pytorch.s3.amazonaws.com/models/vgg16-397923af.pth`; its SHA-256
prefix is `397923af`. `--source path/to/nsd_stimuli.hdf5` uses a local
stimulus archive instead of remote byte ranges. RSA options include
`--batch-size`, `--device` and `--pool-size`; other pool sizes write to
separate directories.

### Cross-subject runs

Extract and run `rsa-vgg16` for each included subject first. The commands
below aggregate only subjects with published, scientifically validated
responses:

```bash
nsd-extract rsa-cross-subject --subjects 1 2 3 4 5 6 7 8
nsd-extract rsa-cross-subject --subjects 1 2 3 4 5 6 7 8 --holdout --holdout-subset holdout25_first30
nsd-extract rsa-cross-subject --subjects 1 2 5 7 --holdout
nsd-extract rsa-cross-subject --subjects 1 2 3 4 5 6 7 8 --holdout --holdout-subset holdout14_first30
```

The original `holdout25` requires more public beta sessions than some
participants have. First-30 subsets have a different availability rule;
see [Methods](docs/METHODS.md) and [Results](docs/RESULTS.md).

### Figures, export and tests

The full offline suite has 180 tests with the `rsa`, `figures` and `dev`
extras installed; CI also runs the core tests on Python 3.10-3.12 without torch.

```bash
nsd-extract figures "$NSD_DATA_ROOT/processed/subj01_special100_v1/rsa_vgg16"
python -m pytest -o addopts= -q -rs
```

On PowerShell, substitute
`"$env:NSD_DATA_ROOT/processed/subj01_special100_v1/rsa_vgg16"` in the
figures command. `--export-pdf-dir <dir>` exports A4 pages;
`--order native` disables V1-RDM clustering order. From the repository
root, run `python scripts/export_results.py` to refresh the curated
[`results/` index](../results/README.md) (set `NSD_DATA_ROOT` or pass
`--data-root`).

## Outputs

`data/processed/<run_tag>/` keeps each subject/subset separate:
`subj01_special100_v1`, `subj02_holdout25_first30_v1`, etc.
Restricted runs add `_sessionNN`. The default image-level run writes:

| File | Meaning |
|---|---|
| `fmri_v1.npy` | float32 percent signal change, images × V1 voxels (trial rows for restricted/`none` runs) |
| `image_ids.npy` | 1-based nsdIds in matrix-row order |
| `trial_responses.npy` | unaggregated float32 trial × voxel responses |
| `trial_manifest.csv` | trial-to-image, repetition, session and beta mapping |
| `image_metadata.csv` | per-image metadata aligned with the matrix |
| `rep_sd.npy` | across-repetition voxel SD when aggregation applies |
| `roi_v1_mask.npz` | V1 mask and voxel coordinates |
| `validation_report.json` | named checks, statuses, configuration, hashes and publication state |

`fmri_v1.npy` is the comparison matrix; `trial_responses.npy` preserves
individual presentations for re-aggregation. Published arrays are withheld
if essential validation fails. Details are in
[Validation](docs/VALIDATION.md#validation-check-coverage-by-run-type).

Within a run, `rsa_vgg16/` contains `features_conv*.npy`,
`rdm_conv*.npy`, `rdm_v1.npy`, `image_ids.npy`, `layer_scores.csv` and
`summary.json`; `--controls` adds `baselines.csv`. Alternative pooling
uses `rsa_vgg16_poolN/`. `rsa_vgg16_generalization.json` records
single-subject holdout scoring. Cross-subject directories
`cross_subject_<subset>_v1/` contain fold and aggregate JSONs;
holdout runs use `cross_subject_holdout_rsa.json` and
`cross_subject_holdout_folds.json`, while development runs use
`cross_subject_rsa.json` and `cross_subject_folds.json`.
Figures are written to `rsa_vgg16/figures/`; see the
[export index](../results/README.md) for tracked derived files.

## Layout

```text
src/nsd_extract/   extraction, stimulus access, RSA, figures and CLI
tests/             synthetic offline tests
docs/METHODS.md    preprocessing, feature extraction and statistics
docs/RESULTS.md    primary, development and sensitivity results
docs/VALIDATION.md extraction tests and real-data checks
docs/DECISIONS.md  NSD conventions and holdout provenance
```
