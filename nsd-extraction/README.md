# NSD → V1 stimulus–response matrix

Builds a **stimulus × voxel** matrix of human fMRI responses from the
[Natural Scenes Dataset](https://naturalscenesdataset.org) so it can be
compared with any other visual representation matrix (e.g. DNN features, RSA).

Target of this repository: **subject 01**, **special100** images, **V1**,
processed `betas_fithrf_GLMdenoise_RR`, final shape **`(100, 1350)`**
(images × voxels, percent signal change).

The original pipeline produces the validated response matrix. An optional
second-stage command now fetches **only its 100 matching NSD stimulus images**
and compares VGG16 convolutional-layer RDMs against a V1 RDM.

## Status

| Item | State |
|---|---|
| Full pipeline (design → ROI → betas → trials → average → outputs) | implemented |
| Unit tests (synthetic, offline) | 109 passing with PyTorch installed (including the new RSA/retrieval tests) |
| Subject 01 / session 09 reproduction (13 trials × 1350 voxels) | **pass — 21 pass, 0 fail, 2 skip** (offline pilot; HDF5 cross-check skipped) |
| Full 100-image run across 30 sessions | **completed and published**: `trial_responses.npy` `(300, 1350)`, `fmri_v1.npy` `(100, 1350)`, `image_ids.npy` 100 ids |
| Full-run validation | **22 pass, 0 fail, 0 skip**; `published: True`, `scientifically_validated: True` |
| Stage 2 NSD stimuli | **100/100 retrieved**, 100/100 PNG hashes verified, in `image_ids.npy` order |
| Stage 2 pretrained VGG16/RSA on real images | **completed**: 13/13 layer RDMs; best layer `conv2_1`, Spearman ρ = 0.354 |
| Stage 2 V1 reliability | three equal-length single-presentation RDM comparisons: mean ρ = 0.251; assumption-dependent three-repetition reliability ≈ 0.501 |
| Spatial-pooling sensitivity | `conv2_1` ranks first at 1×1, 7×7 and 14×14; outputs stored separately |
| Cross-subject RSA | not performed: only subject 01 has a full validated V1 response matrix here |

See `docs/VALIDATION.md` for the definitive real-data results and remaining
sampling/scientific caveats.

## Install

```bash
cd nsd-extraction
python -m pip install -r requirements.txt
```

Python ≥ 3.10. Dependencies: numpy, pandas, scipy, h5py, nibabel, requests;
pytest for the tests.

For the optional VGG16 stage, install matching PyTorch/torchvision builds
(CPU example; see PyTorch installation instructions for a GPU build):

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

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

## Stage 2: VGG16 and RSA

With `NSD_DATA_ROOT` pointing at the **full** subject-01/special100/V1 run
(see above), use:

```bash
python -m nsd_extract.cli rsa-vgg16 --fetch-only  # images only; no torch needed
python -m nsd_extract.cli rsa-vgg16 --fetch-weights # also fetch official model weights, then run RSA
# optional: --batch-size 2 --device cuda --pool-size 7
# if torchvision's weights host is unavailable: --weights-path path/to/vgg16-397923af.pth
```

The official torchvision checkpoint is also hosted at
`https://pytorch.s3.amazonaws.com/models/vgg16-397923af.pth` (553,433,881
bytes). `--fetch-weights` retrieves it via verified, resumable HTTP ranges
under `data/raw/models/`. If you download it separately, verify its SHA-256 begins with
`397923af` and pass its path via `--weights-path`. Never use random weights
for the reported layer comparison.

The source is the public `nsd_stimuli.hdf5` in NSD's S3 bucket. `imgBrick`
is a contiguous uncompressed uint8 array; the command verifies its layout,
then uses HTTP byte ranges to read only the requested 1-based `nsdId - 1`
indices. The **39.6 GB archive is never downloaded**. Exact RGB pixels are
saved losslessly under `data/raw/stimuli/nsd/` with per-image hashes and a
resumable source manifest. Files are loaded in `image_ids.npy` order, checked
against `image_metadata.csv` and the published `fmri_v1.npy` matrix. An optional
`--source path/to/nsd_stimuli.hdf5` permits use of a local archive instead.

The analysis uses pretrained `torchvision` VGG16 `IMAGENET1K_V1` weights and
their official input transform. For each of the 13 convolution stages, the
post-ReLU output is adaptively averaged onto a 7×7 spatial grid, flattened
into an **images × features** matrix, and converted into an **images × images**
RDM (`1 - Pearson correlation` between image feature patterns). The V1 matrix
is converted to an RDM by the same definition. Spearman correlation of the
4,950 unique off-diagonal entries ranks the 13 layers.

The separate `data/processed/subj01_special100_v1/rsa_vgg16/` directory stores
`features_conv*.npy`, `rdm_conv*.npy` (13 each), `rdm_v1.npy`, `image_ids.npy`,
`layer_scores.csv` and `summary.json`. The original phase-one outputs are not
modified. Other pooling sizes write to separate `rsa_vgg16_poolN/` directories
so the 7×7 result is preserved. Feature reuse requires the exact same saved
image-ID sequence, image source, pooling size, and model checkpoint. Scores
describe this one subject's V1 and depend on preprocessing and pooling;
image pairs are not independent observations.

### Actual results (subject 01, special100, V1, 100 images)

| Layer | Spearman ρ | Layer | Spearman ρ |
|---|---|---|---|
| conv1_1 | 0.186 | conv3_3 | 0.108 |
| conv1_2 | 0.100 | conv4_1 | 0.149 |
| **conv2_1** | **0.354** | conv4_2 | 0.086 |
| conv2_2 | 0.217 | conv4_3 | 0.050 |
| conv3_1 | 0.307 | conv5_1 | 0.051 |
| conv3_2 | 0.215 | conv5_2 | 0.012 |
| | | conv5_3 | 0.026 |

`conv2_1` has the highest observed 7×7 score, followed by `conv3_1` and
`conv2_2`; the later layers have much weaker associations. The top-layer
advantage over `conv3_1` is not established by this single-subject analysis
(paired stimulus bootstrap interval for their difference crosses zero).

Pooling sensitivity (same images, checkpoint, metric, and V1 matrix):

| Adaptive spatial grid | Highest layer (ρ) | Second layer (ρ) | Output directory |
|---|---|---|---|
| 1×1 (global pooling) | `conv2_1` (0.224) | `conv3_1` (0.197) | `rsa_vgg16_pool1/` |
| 7×7 (baseline) | `conv2_1` (0.354) | `conv3_1` (0.307) | `rsa_vgg16/` |
| 14×14 (finer grid) | `conv2_1` (0.345) | `conv3_1` (0.301) | `rsa_vgg16_pool14/` |

The ordering of the top two survives these pooling choices, but their score
magnitudes vary. This does not substitute for validation across subjects:
only subject 01 has a full V1 response matrix in the local data root, and
other subjects require separate validated fMRI extraction.

**V1 reliability (exploratory):** each of the three single-presentation RDMs
is compared with the other two, so each comparison uses equal-length halves.
The three Spearman correlations are 0.273, 0.253 and 0.226 (mean 0.251).
Extrapolating with Spearman–Brown for **three** repetitions gives reliability
≈ 0.501, suggesting an approximate model-correlation ceiling of √0.501 ≈
0.708 **only if** RDM ranks have independent, exchangeable additive noise.
Because RDM distances and ranks are nonlinear, this is a heuristic, **not an
empirically measured maximum**. The previously reported 0.73 came from
incorrectly treating a one-versus-two repetition comparison as equal halves
and should not be used. Replicate across subjects before generalizing.


### Figures

```bash
PYTHONPATH=src python -m nsd_extract.figures "C:/Users/user/nsd-extract-data/processed/subj01_special100_v1/rsa_vgg16"
```

Writes PNG (220 dpi) and PDF to `rsa_vgg16/figures/` without touching the
saved arrays:

- `rdm_v1_and_13_layers.*` — V1 plus the 13 layer RDMs, per-panel rank
  percentile on one shared 0–100 scale, images ordered by hierarchical
  clustering of the V1 RDM (same order in every panel).
- `rdm_v1_and_13_layers_raw.*` — raw `1 − r` on one shared scale, showing why
  raw magnitudes cannot be compared across feature widths.
- `rdm_rank_differences_vs_v1.*` — per-pair rank difference (layer − V1);
  descriptive, since the 4,950 pairs are not independent.
- `rsa_scores_by_layer.*` — ρ per layer and the change from the previous layer.

`--export-pdf-dir <dir>` additionally writes one A4 page per figure with a
short explanation. `--order native` restores the native image order; whichever
order is used is saved as `figure_image_order.csv`.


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
python -m pytest            # 113 synthetic/offline tests with torch, no network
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
  stimuli.py     range-based retrieval of the selected NSD stimulus pixels
  rsa.py         VGG16 feature matrices, layer RDMs and V1 comparisons
  model_weights.py  verified/resumable official VGG16 checkpoint retrieval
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
