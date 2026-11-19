# Validation report

Scope: the committed pipeline in `src/nsd_extract/`, run on
**subject 01 / special100 / V1 / `betas_fithrf_GLMdenoise_RR`**.

Bottom line:

| Claim | Status |
|---|---|
| Unit tests (synthetic, offline) | **66 / 66 pass** |
| Session 09 reproduction: 13 trials × 1350 voxels, from committed source | **pass — 21 checks pass, 0 fail, 2 skip** (offline pilot; HDF5 cross-check skipped, session-restricted aggregation not applicable) |
| Full 100-image special100 matrix, `(100, 1350)` | **RUN AND PUBLISHED** (300 trials × 1350 voxels unaggregated, 100 images × 1350 voxels averaged) |
| Full-run validation report | **22 pass, 0 fail, 0 skip**; `dataset published: True`; `scientifically_validated: True` |
| Extraction scientifically validated | **YES for this full subject-01 / special100 / V1 run**, with the sampling/caveat limits in section C |

Environment of the recorded run: Python 3.10.11, numpy 2.2.6,
Windows-10-10.0.26200, data root `C:\Users\user\nsd-extract-data`.

---

## A. Automated tests — 66 passed, 0 failed

```
cd nsd-extraction
python -m pytest -q       # 66 passed, no network access
```

The suite is fully offline: metadata comes from synthetic fixtures, beta
files are generated as real gzipped int16 NIfTIs in `tmp_path`, and range
requests are served by a local `ThreadingHTTPServer` with switchable faults.

| File | Tests | Covers |
|---|---|---|
| `tests/test_aggregate.py` | 6 | mean/median/none, SD, uneven counts, wrong image count, row mismatch |
| `tests/test_betas.py` | 13 | NIfTI header/volumes, truncated prefix, resumable prefix; rejection of short/wrong-range/mid-file-truncated/inconsistent-total/416-inside-file responses; EOF-only acceptance of a 416 at file end; contradictory 416 totals rejected; `/300` scaling |
| `tests/test_design.py` | 7 | session/volume arithmetic, ids from `subjectim[masterordering-1]`, 3 reps, subset ordering, CSV cross-check exact/off-by-one |
| `tests/test_extract.py` | 9 | requested volumes, cache reuse, cache invalidation, **beta-variant and changed-source-URL cache/prefix isolation**, structural cache rejection, atlas/beta grid mismatch rejection, every-session grid check, trial assembly preserves frame order |
| `tests/test_io_remote.py` | 18 | exact/block-boundary reads; rejection of short/wrong/ignored range responses; 416 handling; header parser; **validated resumed downloads** (valid resume, incorrect resume offset, truncated response, unexpected/inconsistent file size, preserved valid cached file, corrupted but correctly sized `.part` never promoted); **existing-file checksum enforcement** (valid cached file preserved, corrupted same-size file redownloaded, wrong-size file redownloaded) |
| `tests/test_outputs.py` | 6 | synthetic end-to-end output writing (4 images × 3 reps, multi-session, known voxels): row alignment and separate `trial_responses.npy`; restricted-run and `--method none` trial rows; HDF5/NIfTI mismatch blocks publication; shape/id mismatch blocks publication; **stale `rep_sd.npy` removed when switching aggregation** |
| `tests/test_roi.py` | 7 | label selection/validation, shape and affine mismatch rejection, per-label counts |

Corrective review (v0.3.0 follow-up): fixed strict validation of resumed metadata downloads (`io_remote.download`), beta-source/variant cache isolation including compressed-prefix paths and source metadata in signatures (`extract.py`), and removal of stale non-applicable outputs such as `rep_sd.npy` across aggregation changes (`pipeline.py`). Source manifest and validation reports record beta/processing identity and validation context (skipped vs executed/network checks).

Final cache-integrity corrections (v5): compressed-prefix cache paths now include exact source URL identity (in addition to subject/space/variant/session) so changed source URLs cannot reuse incompatible bytes (`extract.py`), and `io_remote.download()` never promotes a complete-sized `.part` on byte count alone (trusted checksum verification when provided; otherwise safe redownload), preventing acceptance of corrupted but correctly sized partial files. Session-09 pilot re-reproduced offline with existing real-data prefix copied to the new URL-hashed cache path: 21 pass, 0 fail, 2 skip, `dataset published: True`, `scientifically_validated: False`.

Final existing-file checksum fix (v6): `io_remote.download()` now validates `expected_sha256` on an existing destination before returning it; a corrupted same-size file is invalidated and safely redownloaded, and the replacement is checksum-verified again before publication. Valid cached files with a matching checksum are preserved. When no trusted checksum is supplied, size/existence matching is retained but explicitly not treated as cryptographic verification. Regression tests cover valid cached files, corrupted same-size files, wrong-size files, and supplied checksums.

Nothing is mocked in a way that hides a real failure: the NIfTI path in
`test_extract.py` writes and then streams a genuine gzipped file over HTTP.

## B. Real-data run — session 09 (reproduced with fixed pipeline)

```
$env:PYTHONPATH = "src"
$env:NSD_DATA_ROOT = "C:\Users\user\nsd-extract-data"
python -m nsd_extract.cli extract --only-session 9 --offline --force
```

Result (actual, this run): **21 pass, 0 fail, 2 skip**; `dataset published: True`;
`scientifically_validated: false` (skips remain).

Key outcomes: 13 trials × 1350 voxels extracted from session 09 using the
existing cached beta prefix (cache invalidated by the stricter grid-aware
signature, so values were re-decoded from the cached prefix, not re-downloaded);
trial and matrix outputs are row-aligned; `image_ids.npy` has 13 trial ids
(trial-row mode), `trial_responses.npy` is `(13, 1350)`; 2 images with all 3
repetitions in-session were aggregated as a real-data check; ROI/beta grid
matched for the processed session.

Skips in this run: `validation: NIfTI betas == remote HDF5 sample`
(`--offline`, network cross-check not executed) and `aggregate: repetitions
averaged` (session-restricted run). A prior committed-state pilot run on the
same session recorded the HDF5 cross-check as passing (3 trials × 6 voxels,
int16, pre-aggregation); that network check was not re-run in this offline
reproduction. The extraction/value-computation path for selected volumes is
unchanged by these fixes, but bit-identity to the overwritten prior pilot
artifacts was not re-verified here because this reproduction replaced them.

## B2. Full real-data run — subject 01 / special100 / 30 sessions (completed)

```
$env:PYTHONPATH = "src"
$env:NSD_DATA_ROOT = "C:\Users\user\nsd-extract-data"
python -m nsd_extract.cli extract          # network HDF5 cross-check enabled
```

Actual result: **22 pass, 0 fail, 0 skip**; `dataset published: True`;
`scientifically_validated: True`. Output directory:
`C:\Users\user\nsd-extract-data\processed\subj01_special100_v1\`.
Full log: `C:\Users\user\AppData\Local\Temp\local-temp\special100_full.log`.

Outputs verified from disk (independent of the JSON report):

- `trial_responses.npy`: `(300, 1350)`, float32, finite, no all-zero rows.
- `fmri_v1.npy`: `(100, 1350)`, float32, finite.
- `image_ids.npy`: 100 unique 1-based nsdIds, in matrix row order.
- `rep_sd.npy`: `(100, 1350)`; `roi_v1_mask.npz`: mask `(81, 104, 83)`,
  `voxels` `(1350, 3)`. **`V = 1350` was obtained from the saved validated ROI
  mask**, not hardcoded.
- `trial_manifest.csv`: 300 rows, 30 sessions, 100 images × exactly 3
  repetitions each (`rep_index` 0/1/2 per image), `image_index` 0–99.
- `image_metadata.csv`: 100 rows, `nsd_id` order identical to `image_ids.npy`.
- Matrix ordering: every `fmri_v1.npy` row equals the mean of its three
  corresponding `trial_responses.npy` rows (max abs discrepancy **0**).
- Beta scaling: `trial_responses * 300` is int16-valued to within float32
  rounding (max residual `5.65e-4`), consistent with NSD `/300` scaling.
- Network HDF5 cross-check passed live: 3 trials × 6 voxels, int16,
  pre-aggregation; all 30 processed sessions matched the ROI voxel grid;
  mapping against `nsd_stim_info_merged.csv` passed for 100/100 images with 0
  mismatches; aggregation check passed with `reps [3]`.

Compression/cache note: 29 sessions streamed new compressed beta prefixes and
session 09 reused its URL-hashed cache (`cache hit
(betas_fithrf_GLMdenoise_RR)`), confirming that the v5 compressed-prefix source
identity remains correct on real data.

## C. Checks not exhaustively performed / remaining limits

| Item | Why | Consequence |
|---|---|---|
| HDF5 cross-check at more than 3 trials × 6 voxels | each HDF5 chunk read costs ~2–3 s | the two access paths are proven consistent at a live 3×6 sample, not exhaustively across all 300×1350 values |
| Numerical comparison against `cvnlab/nsdcode` output | MATLAB/`nsdcode` not installed; official manual is behind the data-access agreement | scaling (`/300`) is taken from `nsdcode` convention and checked for int16 round-trip, not re-derived from MATLAB |
| DNN features / RSA | explicitly out of scope for this task | no representational-similarity analysis was started |

## D. Known limitations

- Single-trial betas are noisy; 3-repetition averaging helps but the resulting
  matrix still carries estimation noise. That is a property of the data, not
  a pipeline defect, but it must be kept in mind for any RSA.
- V1 definition is `prf-visualrois` V1v+V1d (1350 voxels). The alternative
  `Kastner2015` V1 (1229 voxels) was rejected; results are definition-specific.
- The compressed-prefix strategy is an engineering trade-off: it reads only
  up to the last needed volume, so it depends on gzip being decodable
  sequentially (it is) and on a stable `COMPRESSION_ESTIMATE` (over-estimates
  are safe; under-estimates trigger a retry with a larger prefix).

## E. Full scientific validation — achieved for this run

The completed run's `validation_report.json` confirms:

1. `outputs.matrix_shape == [100, 1350]` and
   `outputs.trial_matrix_shape == [300, 1350]`;
2. `summary == {"pass": 22, "fail": 0, "skip": 0}`;
3. `published == true` and `scientifically_validated == true`;
4. `validation_context.network_check_enabled == true`,
   `hdf5_cross_check_status == "pass"`, and no skipped/failed checks.

The matrix may therefore be described as **published and scientifically
validated for subject 01 / special100 / V1 / `betas_fithrf_GLMdenoise_RR`**,
subject to the sampling limits in section C and the scientific caveats in
section D. No RSA or DNN feature extraction has been performed.
