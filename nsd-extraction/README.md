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
| Unit tests (synthetic, offline) | 66 passing |
| Subject 01 / session 09 reproduction (13 trials × 1350 voxels) | **pass — 21 pass, 0 fail, 2 skip** (offline pilot; HDF5 cross-check skipped) |
| Full 100-image run across 30 sessions | **completed and published**: `trial_responses.npy` `(300, 1350)`, `fmri_v1.npy` `(100, 1350)`, `image_ids.npy` 100 ids |
| Full-run validation | **22 pass, 0 fail, 0 skip**; `published: True`, `scientifically_validated: True` |

See `docs/VALIDATION.md` for the definitive real-data results and remaining
sampling/scientific caveats.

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

| File | Content | Full run | `--only-session` |
|---|---|---|---|
| `fmri_v1.npy` | percent signal change, float32 | `(100, 1350)` one row per image | `(n_trials, 1350)` trial rows |
| `image_ids.npy` | **1-based** nsdIds, int32 | `(100,)`, one per matrix row | `(n_trials,)`, one per matrix row |
| `trial_responses.npy` | **unaggregated** trial responses, float32 | `(300, 1350)` | `(n_trials, 1350)` |
| `trial_manifest.csv` | one row per trial: image_index, nsd_id, rep_index, flat_trial, session, trial_in_session, beta_scaling | 300 rows | `n_trials` rows |
| `image_metadata.csv` | one row per image: nsdId (1-based), 0-based index, COCO id/split, n_reps, sessions | 100 rows, same order as `image_ids.npy` | distinct images |
| `rep_sd.npy` | across-repetition SD per voxel | `(100, 1350)` | — |
| `roi_v1_mask.npz` | boolean V1 mask + `(N, 3)` voxel coordinates | always | always |
| `validation_report.json` | every check with `pass` / `fail` / `skip`, config, hashes, `published` | always | always |

**Row alignment is enforced, not assumed.** `fmri_v1.npy`, `image_ids.npy`
and `image_metadata.csv` must have the same number of rows; `trial_responses.npy`
must have one row per `trial_manifest.csv` row. The run fails if they disagree.

`fmri_v1.npy` and `trial_responses.npy` answer different questions: the former
is what you compare against a model representation, the latter is the raw
evidence you can re-aggregate differently (e.g. median, or excluding a bad
rep). For `--only-session` there is no cross-session averaging, so
`fmri_v1.npy` equals `trial_responses.npy`.

**Publication gate.** The final arrays are written only if every essential
check passes. If any check fails, the previous run's final arrays are removed
and `PUBLICATION_BLOCKED.txt` records why, so a failed run can never leave a
file that looks like a valid matrix.

## Validation

```bash
python -m pytest            # 66 synthetic tests, no network
```

`validation_report.json` records three states. A check that was not executed
is `skip`, never `pass`, and `scientifically_validated` is true only when there
are no `fail` and no `skip` entries.

Checks performed on a real run:

- design: 30,000 trials, 10,000 images, every image exactly 3 times
- mapping: every subset image's trials match `nsd_stim_info_merged.csv`
  (this catches the 0-based/1-based trap in both directions)
- ROI: V1 = V1v + V1d = 1,350 voxels, 1.8 mm grid
- spatial: ROI affine identical to the beta affine **in every processed
  session**, re-checked before any cached session array is reused
- betas: no all-zero trials, finite values after `/300` scaling
- validation: trial-level int16 NIfTI betas match the independent HDF5 copy
  voxel-for-voxel, **before aggregation**
- output: trial and averaged matrices validated separately for shape, dtype
  and finiteness; image ids, image metadata and trial manifest checked
  row-by-row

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
