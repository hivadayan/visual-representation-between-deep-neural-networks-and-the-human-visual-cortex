# Validation report

Scope: the committed pipeline in `src/nsd_extract/`, run on
subject 01 / special100 / V1 / `betas_fithrf_GLMdenoise_RR`.

Bottom line:

| Claim | Status |
|---|---|
| Unit tests (synthetic, offline) | 180 / 180 pass |
| Session 09 reproduction: 13 trials × 1350 voxels, from committed source | pass (offline pilot; two skipped checks: HDF5 cross-check disabled and no cross-session averaging; see [check coverage](#validation-check-coverage-by-run-type)) |
| Full 100-image special100 matrix, `(100, 1350)` | RUN AND PUBLISHED (300 trials × 1350 voxels unaggregated, 100 images × 1350 voxels averaged) |
| Full-run validation report | validated; `dataset published: True`; `scientifically_validated: True` (see [check coverage](#validation-check-coverage-by-run-type)) |
| Extraction scientifically validated | Yes for this run; see [Limitations](../../README.md#limitations) |

Environment of the recorded run: Python 3.10.11, numpy 2.2.6.

## Validation check coverage by run type

`validate.py` records each check's `name`, `status` and `detail` in
`validation_report.json`. `pipeline.py` adds a conditional check:
`design: holdout images fully presented within sessions 1-30` is recorded only
for the `holdout25_first30` and `holdout14_first30` subsets. Those full runs
therefore report 23 checks, while `special100` and `holdout25` report 22.
All completed full-run extractions in this report passed every included check
with 0 failures and 0 skips (the offline session-09 pilot has 0 failures and
two expected skips). Session-restricted and `--method none` runs swap the
image-level aggregation/shape checks for their trial-level equivalents (and
may add the conditional in-session aggregation check). The table below is the
definitive per-check coverage map.

| Check name | What it verifies | Included in |
|---|---|---|
| `inputs: metadata and ROI files present` | All metadata, design, atlas, and ROI input files exist before extraction. | All runs |
| `design: 30,000 trials x 10,000 images for subject` | Design table is readable; records its trial count and maximum nsdId. | All runs |
| `design: every image seen exactly 3 times` | Each image appears exactly three times in the design. | All runs |
| `ids: <subset> is a subset of shared1000` | Selected subset has the expected size, no duplicate IDs, and only shared1000 IDs; `<subset>` is the run subset name. | All runs |
| `design: holdout images fully presented within sessions 1-30` | Every holdout image has three trials and no selected trial is after session 30. | First-30 holdout runs only (`holdout25_first30`, `holdout14_first30`); this is the extra 23rd check. |
| `mapping: trial indices agree with nsd_stim_info_merged.csv` | Trial selection and image IDs match the official NSD stim-info table. | All runs |
| `roi: V1 voxel count` | ROI mask contains the expected V1 voxels (the ROI name and labels come from config). | All runs |
| `roi: 3-D volume with 1.8 mm spacing` | Atlas is a 3-D volume with the expected 1.8 mm grid spacing. | All runs |
| `spatial: ROI affine == beta affine` | Atlas/ROI affine matches the beta header affine. | All runs |
| `spatial: ROI grid matches every processed session` | Every processed session's beta grid matches the ROI grid. | All runs |
| `betas: trial count extracted` | Number of extracted raw trial vectors equals the number of selected trials. | All runs |
| `betas: no all-zero trials` | No extracted trial vector is all zeros. | All runs |
| `scaling: finite values only` | Percent-signal-change values contain no NaN or infinity. | All runs |
| `aggregate: <method> over 3 repetitions per image` | Per-image repetition combination (mean or median) and repetition counts. | Image-level runs (no `--only-session`, `--method mean` or `median`) |
| `aggregate: repetitions averaged` | Records that image-level averaging was not applicable (skip status). | Trial-level runs (`--only-session` or `--method none`) |
| `output: trial responses shape` | `trial_responses.npy` has shape trials x voxels. | All runs |
| `output: trial responses float32 and finite` | `trial_responses.npy` is float32 and finite. | All runs |
| `output: averaged matrix shape` | `fmri_v1.npy` has shape images x voxels. | Image-level runs |
| `output: trial matrix shape` | `fmri_v1.npy` has shape trials x voxels. | Trial-level runs |
| `output: image ids match matrix rows` | `image_ids.npy` aligns with matrix rows (image-level) or trial rows (trial-level). | All runs |
| `output: image metadata matches ids` | `image_metadata.csv` rows match the stored image IDs. | All runs |
| `output: trial manifest matches trial responses` | `trial_manifest.csv` row order and values match trial responses. | All runs |
| `output: matrix float32 and finite` | The main matrix written to `fmri_v1.npy` is float32 and finite. | All runs |
| `aggregate: mean of in-session repetitions (real data)` | Aggregates images whose three repetitions all fall inside the restricted session. | Session-restricted runs, only when at least one image has all three repetitions in that session. |
| `validation: NIfTI betas == remote HDF5 sample` | Independent live HDF5 versus NIfTI int16 cross-check on sampled trials and voxels. | All runs; recorded as `skip` when the network check is disabled (`--offline`). |
| `output: dataset published` | Publication gate: final arrays were written, or withheld because of failures. | All runs |

First-30 provenance/tamper checks for the frozen ID lists happen while loading inputs; a mismatch aborts before the validation report is built, so they are not separate rows in the recorded check table.

---

## Automated tests

```
cd nsd-extraction
python -m pip install -c constraints.txt -e ".[rsa,figures]"
python -m pip install -c constraints.txt -e ".[dev]"
python -m pytest -o addopts= -q -rs
```

The suite is fully offline: metadata comes from synthetic fixtures, beta
files are generated as real gzipped int16 NIfTIs in `tmp_path`, and range
requests are served by a local `ThreadingHTTPServer` with switchable faults.

| File | Tests | Covers |
|---|---|---|
| `tests/test_aggregate.py` | 6 | mean/median/none, SD, uneven counts, wrong image count, row mismatch |
| `tests/test_betas.py` | 23 | per-subject NIfTI grids, header/volumes, truncated prefix, resumable and parallel ordered prefix writes, transient-network retry, bare-416 size probe, retryable statuses, rejection of short/wrong-range/mid-file-truncated/inconsistent-total/416-inside-file responses; EOF-only acceptance of a 416 at file end; contradictory 416 totals rejected; `/300` scaling |
| `tests/test_cli.py` | 16 | console script and figures command, fetch-only, offline extract, `all`, nonzero exit on failed checks, per-subject and first-30 holdout paths, cross-subject subject resolution, `--holdout` and `--holdout-subset` path sets, `rsa-generalize` subset selection, `rsa-vgg16 --controls` forwarding |
| `tests/test_design.py` | 7 | session/volume arithmetic, ids from `subjectim[masterordering-1]`, 3 reps, subset ordering, CSV cross-check exact/off-by-one |
| `tests/test_export_results.py` | 4 | curated result export on synthetic trees: file selection/exclusion, JSON paths rewritten relative to `NSD_DATA_ROOT` (URLs preserved), oversized-figure skipping, README index, CLI data-root handling |
| `tests/test_extract.py` | 10 | requested volumes, cache reuse, cache invalidation, beta-variant and changed-source-URL cache/prefix isolation, corrupt prefix recovery, structural cache rejection, atlas/beta grid mismatch rejection, every-session grid check, trial assembly preserves frame order |
| `tests/test_io_remote.py` | 33 | exact/block-boundary reads; rejection of short/wrong/ignored range responses; 416 handling; header parser; validated resumed downloads (valid resume, incorrect resume offset, truncated response, unexpected/inconsistent file size, preserved valid cached file, corrupted but correctly sized `.part` never promoted); existing-file checksum enforcement (valid cached file preserved, corrupted same-size file redownloaded, wrong-size file redownloaded) |
| `tests/test_metadata.py` | 10 | reproducible disjoint holdout selection, first-30 eligibility across all subjects, seeded untouched-pool selection, 14-image availability subset, tamper verification, expdesign conventions, stim-info indexing, ID-list validation, provenance loading |
| `tests/test_outputs.py` | 6 | synthetic end-to-end output writing (4 images × 3 reps, multi-session, known voxels): row alignment and separate `trial_responses.npy`; restricted-run and `--method none` trial rows; HDF5/NIfTI mismatch blocks publication; shape/id mismatch blocks publication; stale `rep_sd.npy` removed when switching aggregation |
| `tests/test_roi.py` | 7 | label selection/validation, shape and affine mismatch rejection, per-label counts |
| `tests/test_repository_paths.py` | 2 | detect machine-specific paths in tracked and untracked repository files |
| `tests/test_stimuli_rsa.py` | 47 | stimuli alignment and cache, RDM/bootstrap properties, paired image-bootstrap difference, frozen development winner, LOSO leakage guards, cross-subject holdout checks, pooling sensitivity, across-subject ranked-RDM ceiling (identical/random RDMs, 12 randomized bound-order checks, ID mismatch, validated-run gate, figure band), checkpoint hash, permutation tests, untrained controls and dynamic captions |
| `tests/test_thesis_invariants.py` | 9 | trial/design ordering, repetition averaging, RDM symmetry and permutation equivariance, no cross-image leakage, determinism of design, aggregation and RDMs |

`test_extract.py` writes and streams a gzipped NIfTI file over local HTTP.

## Real-data run: session 09 (offline pilot)

```
$env:NSD_DATA_ROOT = Join-Path $HOME "nsd-extract-data"
nsd-extract extract --only-session 9 --offline --force
```

Result (actual, this run): `dataset published: True`; `scientifically_validated: false`
because two checks were skipped (see [check coverage](#validation-check-coverage-by-run-type)).

Key outcomes: 13 trials × 1350 voxels extracted from session 09 using a
cached beta prefix; trial and matrix outputs are row-aligned;
`image_ids.npy` has 13 trial ids
(trial-row mode), `trial_responses.npy` is `(13, 1350)`; 2 images with all 3
repetitions in-session were aggregated as a real-data check; ROI/beta grid
matched for the processed session.

Skips in this run: `validation: NIfTI betas == remote HDF5 sample`
(`--offline`, network cross-check not executed) and `aggregate: repetitions
averaged` (session-restricted run).

## Full real-data run: subject 01 / special100 / 30 sessions

```
$env:NSD_DATA_ROOT = Join-Path $HOME "nsd-extract-data"
nsd-extract extract          # network HDF5 cross-check enabled
```

Actual result: `dataset published: True`; `scientifically_validated: True` (all
included checks passed; see [check coverage](#validation-check-coverage-by-run-type)).
Output directory:
`$NSD_DATA_ROOT/processed/subj01_special100_v1/`.
The validation report is saved alongside the processed outputs.

Outputs verified from disk (independent of the JSON report):

- `trial_responses.npy`: `(300, 1350)`, float32, finite, no all-zero rows.
- `fmri_v1.npy`: `(100, 1350)`, float32, finite.
- `image_ids.npy`: 100 unique 1-based nsdIds, in matrix row order.
- `rep_sd.npy`: `(100, 1350)`; `roi_v1_mask.npz`: mask `(81, 104, 83)`,
  `voxels` `(1350, 3)`. `V = 1350` was obtained from the saved validated ROI
  mask, not hardcoded.
- `trial_manifest.csv`: 300 rows, 30 sessions, 100 images × exactly 3
  repetitions each (`rep_index` 0/1/2 per image), `image_index` 0-99.
- `image_metadata.csv`: 100 rows, `nsd_id` order identical to `image_ids.npy`.
- Matrix ordering: every `fmri_v1.npy` row equals the mean of its three
  corresponding `trial_responses.npy` rows (max abs discrepancy 0).
- Beta scaling: `trial_responses * 300` is int16-valued to within float32
  rounding (max residual `5.65e-4`), consistent with NSD `/300` scaling.
- Network HDF5 cross-check passed live: 3 trials × 6 voxels, int16,
  pre-aggregation; all 30 processed sessions matched the ROI voxel grid;
  mapping against `nsd_stim_info_merged.csv` passed for 100/100 images with 0
  mismatches; aggregation check passed with `reps [3]`.

Compression/cache note: 29 sessions streamed compressed beta prefixes and
session 09 reused its cache (`cache hit (betas_fithrf_GLMdenoise_RR)`).

For validation scope see [Limitations](../../README.md#limitations).
For RSA outcomes see [Results](RESULTS.md); for analysis rules see [Methods](METHODS.md).

## Full scientific validation for this run

The completed run's `validation_report.json` confirms:

1. `outputs.matrix_shape == [100, 1350]` and
   `outputs.trial_matrix_shape == [300, 1350]`;
2. `summary.fail == 0` and `summary.skip == 0`;
3. `published == true` and `scientifically_validated == true`;
4. `validation_context.network_check_enabled == true`,
   `hdf5_cross_check_status == "pass"`, and no skipped/failed checks.

The matrix was published and validated for subject 01 / special100 / V1 /
`betas_fithrf_GLMdenoise_RR`. See [Limitations](../../README.md#limitations).
