# NSD → V1 stimulus–response matrix

Builds a **stimulus × voxel** matrix of human fMRI responses from the
[Natural Scenes Dataset](https://naturalscenesdataset.org) so it can be
compared with any other visual representation matrix (e.g. DNN features, RSA).

Target of this repository: **subject 01**, **special100** images, **V1**,
processed `betas_fithrf_GLMdenoise_RR`, final shape **`(100, 1350)`**
(images × voxels, percent signal change).

No DNN feature extraction and no RSA is implemented here — this repository
stops at a validated response matrix.

## Status

| Item | State |
|---|---|
| Full pipeline (design → ROI → betas → trials → average → outputs) | implemented |
| Unit tests (synthetic, offline) | 35 passing |
| Subject 01 / session 09 reproduction (13 trials × 1350 voxels) | **passes all essential checks** |
| Full 100-image run across 30 sessions | **not run yet** (≈10 GB of streaming) |

The full run is deliberately not claimed as validated: it has not been
executed. See `docs/VALIDATION.md`.

## Install

```bash
cd nsd-extraction
python -m pip install -r requirements.txt
```

Python ≥ 3.10. Dependencies: numpy, pandas, scipy, h5py, nibabel, requests;
pytest for the tests.

## Data access

All inputs are read anonymously from `s3://natural-scenes-dataset`
(HTTPS). Nothing is downloaded in full: metadata files are small, and beta
files are streamed as **resumable compressed prefixes** cut off just after the
last volume a run needs.

By default raw inputs, caches and outputs go to `<project>/data`. Beta caches
are large (hundreds of MB per session), so if the project lives in a synced
folder (cloud-synced storage) set:

```bash
# PowerShell
$env:NSD_DATA_ROOT = "C:\nsd-extract-data"
# bash
export NSD_DATA_ROOT=/data/nsd-extract
```

## Run

```bash
# 1. metadata + ROI masks only (~11 MB)
python -m nsd_extract.cli fetch

# 2. reproduce the session-09 check (13 trials x 1350 voxels)
python -m nsd_extract.cli extract --only-session 9

# 3. full special100 run (30 sessions, ~10 GB streamed)
python -m nsd_extract.cli extract

# optional flags: --method mean|median|none  --force  --offline
```

`PYTHONPATH=src` is required unless the package is installed
(`python -m pip install -e .` is not configured; use `$env:PYTHONPATH="src"`).

## Outputs

Written to `data/processed/<run_tag>/` (`run_tag` =
`subj01_special100_v1`, plus `_sessionNN` for restricted runs):

| File | Content |
|---|---|
| `fmri_v1.npy` | `float32 (n_rows, 1350)` percent signal change |
| `image_ids.npy` | `int32 (n_rows,)` **1-based** nsdIds, one per matrix row |
| `trial_manifest.csv` | one row per trial: image_index, nsd_id, rep_index, flat_trial, session, trial_in_session, beta_scaling |
| `image_metadata.csv` | one row per image: nsdId (1-based), 0-based index, COCO id/split, n_reps, sessions |
| `rep_sd.npy` | across-repetition SD per voxel (full run only) |
| `roi_v1_mask.npz` | boolean V1 mask + `(N, 3)` voxel coordinates |
| `validation_report.json` | every check with `pass` / `fail` / `skip`, config, hashes |

For a full run `n_rows = 100` (one row per image, repetitions averaged).
For `--only-session` the rows are **trials**, not images.

## Validation

```bash
python -m pytest            # 35 synthetic tests, no network
```

`validation_report.json` records three states. A check that was not executed
is `skip`, never `pass`, and `scientifically_validated` is true only when there
are no `fail` and no `skip` entries.

Checks performed on a real run:

- design: 30,000 trials, 10,000 images, every image exactly 3 times
- mapping: every subset image's trials match `nsd_stim_info_merged.csv`
  (this catches the 0-based/1-based trap in both directions)
- ROI: V1 = V1v + V1d = 1,350 voxels, 1.8 mm grid
- spatial: ROI affine identical to the beta affine
- betas: no all-zero trials, finite values after `/300` scaling
- validation: NIfTI-derived betas match the independent HDF5 copy voxel-for-voxel
- output: shape, dtype, finiteness

## Layout

```
src/nsd_extract/
  config.py      paths, NSD constants, S3 URLs
  io_remote.py   range-validated HTTP file, resumable downloads
  metadata.py    expdesign / stim-info / id-list loaders
  design.py      trial table, subset selection, CSV cross-check
  roi.py         mask loading, affine/shape assertions
  betas.py       NIfTI streaming, HDF5 voxel reads, /300 scaling
  extract.py     per-session extraction + int16 cache
  aggregate.py   repetition combination (mean/median/none)
  validate.py    check runner and JSON report
  pipeline.py    orchestration
  cli.py         command line entry point
tests/           synthetic, offline
docs/            decisions and validation report
```

## Scientific caveats

- Betas are single-trial GLM estimates; they are noisy. Repetition averaging
  (3 presentations) reduces but does not remove this noise.
- `/300` is the NSD convention for converting stored int16 weights to percent
  signal change (`cvnlab/nsdcode`).
- V1 here is the `prf-visualrois` V1v+V1d definition. `Kastner2015` V1
  (1,229 voxels) is available in the same directory but is not used.
- Voxel columns are in `np.argwhere(mask)` order over `(x, y, z)`; the mask is
  saved alongside so the ordering is reproducible.
