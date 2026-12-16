# NSD → V1 stimulus–response matrix

Builds a **stimulus × voxel** matrix of human fMRI responses from the
[Natural Scenes Dataset](https://naturalscenesdataset.org) so it can be
compared with any other visual representation matrix (e.g. DNN features, RSA).

The original pilot target is **subject 01**, **special100** images, **V1**,
processed `betas_fithrf_GLMdenoise_RR`, final shape **`(100, 1350)`**
(images × voxels, percent signal change).

The original pipeline produces the validated response matrix. An optional
second-stage command now fetches **only its 100 matching NSD stimulus images**
and compares VGG16 convolutional-layer RDMs against a V1 RDM.

## Status

| Item | State |
|---|---|
| Full pipeline (design → ROI → betas → trials → average → outputs) | implemented |
| Unit tests (synthetic, offline) | 143 passing with PyTorch installed (including RSA, retrieval, cross-subject, holdout, per-subject-grid, parallel-prefetch and retry tests) |
| Subject 01 / session 09 reproduction (13 trials × 1350 voxels) | **pass — 21 pass, 0 fail, 2 skip** (offline pilot; HDF5 cross-check skipped) |
| Full 100-image run across 30 sessions | **completed and published**: `trial_responses.npy` `(300, 1350)`, `fmri_v1.npy` `(100, 1350)`, `image_ids.npy` 100 ids |
| Full-run validation | **22 pass, 0 fail, 0 skip**; `published: True`, `scientifically_validated: True` |
| Stage 2 NSD stimuli | **100/100 retrieved**, 100/100 PNG hashes verified, in `image_ids.npy` order |
| Stage 2 pretrained VGG16/RSA on real images | **completed**: 13/13 layer RDMs; best layer `conv2_1`, Spearman ρ = 0.354 |
| Stage 2 V1 reliability | three equal-length single-presentation RDM comparisons: mean ρ = 0.251; assumption-dependent three-repetition reliability ≈ 0.501 |
| Spatial-pooling sensitivity | `conv2_1` ranks first at 1×1, 7×7 and 14×14; outputs stored separately |
| Subject-01 unseen-image holdout | **completed and validated**: 25 new shared images, 75 trial responses, 22 pass / 0 fail / 0 skip; development-selected `conv2_1` Spearman ρ = 0.435 |
| Cross-subject RSA | **eight subjects validated** (22/0/0 each); LOSO selected `conv2_1` in 8/8 folds, held-out ρ = 0.209–0.354 (mean 0.282) |
| Cross-subject × cross-stimulus holdout | **four subjects with complete 25-image coverage**; `conv2_1` selected 4/4, held-out ρ = 0.224–0.520 (mean 0.394) |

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

## Stimulus generalization split

The development set is the existing `special100` set (100 images). The
generalization holdout is `holdout25`: 25 IDs selected with seed `20261212`
from `shared1000 - special100`, using IDs only and never fMRI or RSA scores.
The exact IDs are written to `data/raw/metadata/holdout25.tsv` and are
verified on every run. The two sets are written to separate processed
directories. The frozen development winner is read from the existing
`subj01_special100_v1/rsa_vgg16/summary.json` rather than recomputed.
`rsa-generalize` refuses overlapping IDs, non-100/25 splits, or different
pooling, stimulus source, or checkpoint hash. The holdout result is written
under `subj01_holdout25_v1/rsa_vgg16_generalization.json`; no holdout score
is used to pick a layer. The result includes a reproducible 2,000-draw
image-level bootstrap interval (duplicate self-pairs excluded); it is
exploratory and does not establish a population or cross-subject interval.

```bash
# extract the independent 25-image fMRI set
PYTHONPATH=src python -m nsd_extract.cli extract --subset holdout25
# for an additional participant (subject-specific ROI, cache, and output):
PYTHONPATH=src python -m nsd_extract.cli extract --subject 2 --subset holdout25
```

## Stage 2: VGG16 and RSA

With `NSD_DATA_ROOT` pointing at the **full** subject-01/special100/V1 run
(see above), use:

```bash
python -m nsd_extract.cli rsa-vgg16 --fetch-only  # images only; no torch needed
python -m nsd_extract.cli rsa-vgg16 --fetch-weights # also fetch official model weights, then run RSA
# freeze the best development layer and score it on holdout25
python -m nsd_extract.cli rsa-generalize --fetch-weights
# or pass --weights-path <existing official checkpoint>
# optional: --batch-size 2 --device cuda --pool-size 7
# if torchvision's weights host is unavailable: --weights-path path/to/vgg16-397923af.pth
```

### Actual subject-01 unseen-image result

The frozen 25-image holdout was extracted from 35 sessions. Its validated
`fmri_v1.npy` is `(25, 1350)`, its `trial_responses.npy` is `(75, 1350)`,
and its validation report records **22 pass, 0 fail, 0 skip**, published and
scientifically validated. The 25 IDs are disjoint from the development 100.
VGG16 uses the same official checkpoint, 7×7 pooling, preprocessing and RSA
metric as the development analysis:

| Selection set | Fixed layer | Spearman ρ |
|---|---|---:|
| Development (`special100`, 100 images, 4,950 pairs) | `conv2_1` | 0.354 |
| Holdout (25 previously unused shared images, 300 pairs) | `conv2_1` | **0.435** |

The exploratory **95% image-bootstrap percentile interval is 0.205–0.611**
(2,000 draws, fixed layer). Pairs are dependent; the interval resamples
*images*, excludes duplicate self-pairs, and does not account for participant
variability. The holdout estimate is not proof that similarity improved or
generalizes to other subjects. Because `special100` is a designated subset,
some difference between scores may reflect image-set composition. The holdout
stage has been run for subject 01 only; the cross-subject stage is below.

### Cross-subject generalization

The cross-subject stage uses the same 100 development images for every
participant. Each participant's V1 betas come from their own `func1pt8mm`
atlas, so the V1 voxel count and spatial grid can differ (subject 01 is
81×104×83; subject 02 is 82×106×84). ROI files, session caches and processed
outputs are kept per subject and are never shared.

Layer selection is leave-one-subject-out: for each held-out participant, the
layer with the highest mean Spearman ρ across the **other** participants is
fixed, then scored on the held-out participant. Held-out scores never enter
selection. At least two validated participants are needed; four or more are
recommended because two- or three-subject folds are descriptive only. This
tests whether the layer-selection procedure transfers between people; it is
not a population test, and the shared 100 images keep stimulus composition
fixed. The image-bootstrap interval is computed per held-out subject only.

```bash
PYTHONPATH=src python -m nsd_extract.cli extract --subject 2
PYTHONPATH=src python -m nsd_extract.cli rsa-vgg16 --subject 2
PYTHONPATH=src python -m nsd_extract.cli rsa-cross-subject --subjects 1 2 3 4
```

Outputs: `data/processed/cross_subject_special100_v1/cross_subject_rsa.json`
and `cross_subject_folds.json`. The summary records `layer_selection_counts`
and a `paired_layer_comparison` (per-subject ρ difference between the two best
layers, a subject bootstrap interval and an exact sign test). A subject is
included only after its `validation_report.json` is published and
scientifically validated.

### Eight-subject result

| Subject | V1 voxels | Own best layer | Selected layer | Held-out ρ | 95% image bootstrap |
|---|---:|---|---|---:|---|
| 01 | 1,350 | `conv2_1` | `conv2_1` | 0.3535 | 0.2329 – 0.4723 |
| 02 | 1,102 | `conv2_1` | `conv2_1` | 0.3392 | 0.1880 – 0.4634 |
| 03 | 1,254 | `conv2_1` | `conv2_1` | 0.2958 | 0.1654 – 0.4180 |
| 04 | 877 | `conv2_1` | `conv2_1` | 0.3069 | 0.1546 – 0.4401 |
| 05 | 1,113 | `conv2_1` | `conv2_1` | 0.2267 | 0.0971 – 0.3533 |
| 06 | 1,127 | `conv2_1` | `conv2_1` | 0.2094 | 0.0797 – 0.3271 |
| 07 | 1,142 | `conv3_1` | `conv2_1` | 0.3082 | 0.1772 – 0.4293 |
| 08 | 1,074 | `conv2_1` | `conv2_1` | 0.2174 | 0.0803 – 0.3438 |

Leave-one-subject-out selected `conv2_1` in **8/8** folds. It was also the
held-out subject's own best layer in **7/8** folds; subject 07 individually
preferred `conv3_1`, but the training-subject mean still selected `conv2_1`,
which scored ρ = 0.308 on that subject. Mean held-out ρ = 0.2821
(min 0.2094, max 0.3535); every image-bootstrap interval excludes zero. Model
RDMs are identical across subjects, and no held-out score entered selection.

A paired per-subject comparison is stored as `paired_layer_comparison`:
`conv2_1` exceeded `conv3_1` in 7/8 subjects, mean Δρ = 0.0236 (subject
bootstrap 0.0070 – 0.0368; exact sign test p = 0.0703). This is descriptive —
the eight subjects share one image set and are not a random sample — but it
shows the early-layer advantage is consistent in sign rather than resting on
one participant.

Together this is evidence that the `conv2_1` preference transfers across these
eight participants. It remains an exploratory fixed-image-set analysis, not a
population test, and the per-subject intervals resample images rather than
subjects.

### Cross-subject × cross-stimulus stage

The strongest test combines both holdouts: the layer is selected from training
subjects' `special100` scores, then scored on each held-out participant's own
25-image `holdout25` set — images unseen during development for every subject.
Holdout scores never enter selection, and the command refuses overlapping
image IDs, inconsistent settings, mismatched model RDMs, or summaries that do
not reproduce their saved RDMs.

Not every public subject has 40 beta sessions. Direct HEAD requests to the
release find 40 sessions for subjects 01, 02, 05 and 07, but only 32 for 03 and
06 and 30 for 04 and 08; the missing objects return `NoSuchKey`. Of the 25
holdout images, only 14 have all three presentations inside available sessions
for all eight subjects, whereas the four complete subjects cover all 25. The
reported analysis therefore uses those four subjects on the full holdout set;
forcing eight subjects would shrink it to 14 images / 91 pairs. Subjects
03, 04, 06 and 08 remain in the eight-subject development analysis above.

| Subject | Selected | Holdout ρ | 95% image bootstrap | Own holdout best |
|---|---|---:|---|---|
| 01 | `conv2_1` | 0.4350 | 0.205 – 0.611 | `conv2_1` |
| 02 | `conv2_1` | 0.5196 | 0.254 – 0.672 | `conv2_1` |
| 05 | `conv2_1` | 0.2239 | −0.023 – 0.447 | `conv1_1` |
| 07 | `conv2_1` | 0.3966 | 0.130 – 0.604 | `conv2_1` |

`conv2_1` was selected in **4/4** folds and was each subject's own holdout best
in **3/4**; subject 05 preferred `conv1_1`. Mean holdout ρ = **0.394**
(min 0.224, max 0.520). Subject 05's interval includes zero, so the
cross-stimulus evidence is weaker than the development result even where data
are complete. This is a four-participant descriptive result on one frozen image
set, not a population estimate.

```bash
PYTHONPATH=src python -m nsd_extract.cli rsa-vgg16 --subject 2 --subset holdout25
PYTHONPATH=src python -m nsd_extract.cli rsa-cross-subject --subjects 1 2 5 7 --holdout
```

Outputs: `data/processed/cross_subject_holdout25_v1/cross_subject_holdout_rsa.json`
and `cross_subject_holdout_folds.json`. `holdout25` was frozen for subject 01,
so it is stimulus-unseen for the other subjects but not a fresh random sample.

### First-30-session holdout sets (new)

All eight subjects have three repetitions inside sessions 1–30 for **515**
shared images. All 100 `special100` images are among them, leaving 415 eligible
images outside development. Of the original `holdout25`, only 14 are eligible
in sessions 1–30 for all eight subjects; excluding all original holdout IDs
leaves **401 untouched eligible images**.

Two additional frozen subsets are defined from IDs and trial-session metadata
only, before inspecting any fMRI/RSA results:

- `holdout14_first30`: the 14 availability-matched images from the original
  `holdout25` (a secondary sensitivity set, not a new random sample).
- `holdout25_first30`: a seeded random sample without replacement of 25 IDs
  from the 401 untouched eligible images (`seed = 20261216`). The TSV and
  `holdout25_first30_selection.json` record the rule, seed, eligible-pool
  count/hash, exclusions, and IDs.

The first-30-session eligibility is verified against the full 8-subject trial
design; extraction rejects a subset if any image lacks three repetitions within
sessions 1–30 or falls outside the frozen lists. For `holdout25_first30`, the
across-stimuli analysis scores subject 01's frozen development layer on these
25 images, and the across-subjects × across-stimuli analysis selects on
training subjects' `special100` scores and scores the held-out participant on
its own 25 images. The `holdout14_first30` set is reported separately.

```bash
PYTHONPATH=src python -m nsd_extract.cli extract --subject 2 --subset holdout25_first30
PYTHONPATH=src python -m nsd_extract.cli rsa-vgg16 --subject 2 --subset holdout25_first30
PYTHONPATH=src python -m nsd_extract.cli rsa-generalize --holdout-subset holdout25_first30
PYTHONPATH=src python -m nsd_extract.cli rsa-cross-subject --subjects 1 2 3 4 5 6 7 8 --holdout --holdout-subset holdout25_first30
```

Outputs: `data/processed/cross_subject_holdout25_first30_v1/` and
`subj01_holdout25_first30_v1/rsa_vgg16_generalization.json`.

Both first-30 analyses completed with all eight subjects extracted at 23 pass,
0 fail, 0 skip (`published: true`, `scientifically_validated: true`) and the
official VGG16 checkpoint hash matching the frozen development baseline.

**Subject 01 across stimuli (new frozen random 25).** The fixed development
winner `conv2_1` (ρ = 0.3535 on `special100`) scored **ρ = 0.4365** on the new
holdout (95% image bootstrap 0.1690–0.6458; 2000 replicates). This was also the
new holdout's diagnostic best layer, but holdout scores did not select it.
This single-subject result is consistent with the earlier `holdout25` result
(ρ = 0.4350).

**Eight subjects × new frozen random 25.** In every fold, `conv2_1` was
selected from the other seven subjects' `special100` scores only.

| Subject | Selected | Holdout ρ | 95% image bootstrap | Own holdout best |
|---|---|---:|---|---|
| 01 | `conv2_1` | 0.4365 | 0.1690 – 0.6458 | `conv2_1` |
| 02 | `conv2_1` | 0.3019 | 0.0281 – 0.5476 | `conv3_1` |
| 03 | `conv2_1` | 0.2345 | −0.0440 – 0.4814 | `conv2_1` |
| 04 | `conv2_1` | 0.1891 | −0.0703 – 0.4602 | `conv1_1` |
| 05 | `conv2_1` | 0.0862 | −0.1691 – 0.3617 | `conv2_1` |
| 06 | `conv2_1` | 0.1119 | −0.1767 – 0.4080 | `conv3_2` |
| 07 | `conv2_1` | 0.2031 | −0.0511 – 0.4646 | `conv2_2` |
| 08 | `conv2_1` | 0.1512 | −0.0875 – 0.4274 | `conv2_1` |

`conv2_1` was selected in **8/8** folds but was each subject's own holdout best
in only **4/8**. Mean holdout ρ = **0.2143** (min 0.0862, max 0.4365); only
subjects 01 and 02 have image-bootstrap intervals excluding zero. This
prospective cross-subject × cross-stimulus result is weaker and more
heterogeneous than the 0.2821 development LOSO mean and the earlier four-subject
`holdout25` mean. It is an exploratory eight-subject result on one shared
25-image set, not a population estimate.

Outputs: `data/processed/cross_subject_holdout25_first30_v1/` and per-subject
`subjNN_holdout25_first30_v1/rsa_vgg16_generalization.json` (for subject 01).

**Secondary 14-image availability-matched set (`holdout14_first30`).** All
eight extractions again passed 23 checks (0 fail, 0 skip). Subject 01's fixed
`conv2_1` scored **ρ = 0.4835** (95% image bootstrap 0.0282–0.7317; its
diagnostic best here was `conv1_1` at 0.5185). In the eight-subject LOSO ×
cross-stimulus run, `conv2_1` was selected 8/8 times; mean holdout ρ =
**0.4267** (min −0.0342, max 0.7050), with 4/8 image-bootstrap intervals
excluding zero and the selected layer matching each subject's own holdout best
in 3/8. These 14 images are the availability-matched subset of the original
`holdout25`, not a fresh random draw; with only 91 pairs the intervals are wide.
This secondary result is reported separately from the primary prospective
25-image holdout.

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
