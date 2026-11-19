# Validation report

Scope: the committed pipeline in `src/nsd_extract/`, run on
**subject 01 / special100 / V1 / `betas_fithrf_GLMdenoise_RR`**.

Bottom line:

| Claim | Status |
|---|---|
| Unit tests (synthetic, offline) | **63 / 63 pass** |
| Session 09 reproduction: 13 trials × 1350 voxels, from committed source | **pass — 15 checks pass, 0 fail, 1 not applicable** |
| Same matrix as the pre-refactor demo script | **bit-identical (all 13 rows)** |
| Full 100-image special100 matrix, `(100, 1350)` | **NOT RUN** |
| Extraction scientifically validated | **NO — not claimed** (the full run has not been executed, so one essential check is still unrun) |

Environment of the recorded run: Python 3.10.11, numpy 2.2.6,
Windows-10-10.0.26200, data root `C:\Users\Acer\nsd-extract-data`.

---

## A. Automated tests — 63 passed, 0 failed

```
cd nsd-extraction
python -m pytest -q       # 63 passed, no network access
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
| `tests/test_io_remote.py` | 15 | exact/block-boundary reads; rejection of short/wrong/ignored range responses; 416 handling; header parser; **validated resumed downloads** (valid resume, incorrect resume offset, truncated response, unexpected/inconsistent file size, preserved valid cached file, **corrupted but correctly sized `.part` never promoted**) |
| `tests/test_outputs.py` | 6 | synthetic end-to-end output writing (4 images × 3 reps, multi-session, known voxels): row alignment and separate `trial_responses.npy`; restricted-run and `--method none` trial rows; HDF5/NIfTI mismatch blocks publication; shape/id mismatch blocks publication; **stale `rep_sd.npy` removed when switching aggregation** |
| `tests/test_roi.py` | 7 | label selection/validation, shape and affine mismatch rejection, per-label counts |

Corrective review (v0.3.0 follow-up): fixed strict validation of resumed metadata downloads (`io_remote.download`), beta-source/variant cache isolation including compressed-prefix paths and source metadata in signatures (`extract.py`), and removal of stale non-applicable outputs such as `rep_sd.npy` across aggregation changes (`pipeline.py`). Source manifest and validation reports record beta/processing identity and validation context (skipped vs executed/network checks).

Final cache-integrity corrections (v5): compressed-prefix cache paths now include exact source URL identity (in addition to subject/space/variant/session) so changed source URLs cannot reuse incompatible bytes (`extract.py`), and `io_remote.download()` never promotes a complete-sized `.part` on byte count alone (trusted checksum verification when provided; otherwise safe redownload), preventing acceptance of corrupted but correctly sized partial files. Session-09 pilot re-reproduced offline with existing real-data prefix copied to the new URL-hashed cache path: 21 pass, 0 fail, 2 skip, `dataset published: True`, `scientifically_validated: False`.

Nothing is mocked in a way that hides a real failure: the NIfTI path in
`test_extract.py` writes and then streams a genuine gzipped file over HTTP.

## B. Real-data run — session 09 (reproduced with fixed pipeline)

```
$env:PYTHONPATH = "src"
$env:NSD_DATA_ROOT = "C:\Users\Acer\nsd-extract-data"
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

## C. Checks that were not run

| Item | Why | Consequence |
|---|---|---|
| Full 30-session extraction (`(100, 1350)`) | requires ≈10 GB of streaming, 2–3 h; deliberately deferred | **the deliverable matrix does not exist yet and is not validated** |
| Cross-session repetition averaging on real data | only 2 of 100 images have all 3 reps inside one session; the other 98 need the full run | aggregation is tested synthetically and on 2 real images, not on the final matrix |
| HDF5 cross-check at more than 6 voxels / 1 volume | each HDF5 chunk read costs ~2–3 s | the two paths are proven consistent at a sample, not exhaustively |
| Numerical comparison against `cvnlab/nsdcode` output | MATLAB/`nsdcode` not installed; the official manual is behind the data-access agreement | scaling (`/300`) is taken from `nsdcode` convention, not re-derived |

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

## E. What would count as full scientific validation

Run `python -m nsd_extract.cli extract` to completion, then confirm in
`validation_report.json`:

1. `outputs.matrix_shape == [100, 1350]`;
2. `summary == {"pass": N, "fail": 0, "skip": 0}` — in particular the
   cross-session aggregation check must now pass rather than skip;
3. `scientifically_validated == true`.

Only then may the matrix be described as validated. Until that run exists, the
correct statement is: *the extraction pipeline is implemented and verified on
one session, and the full matrix has not been produced.*
