# Validation report

Scope: the committed pipeline in `src/nsd_extract/`, run on
**subject 01 / special100 / V1 / `betas_fithrf_GLMdenoise_RR`**.

Bottom line:

| Claim | Status |
|---|---|
| Unit tests (synthetic, offline) | **35 / 35 pass** |
| Session 09 reproduction: 13 trials × 1350 voxels, from committed source | **pass — 15 checks pass, 0 fail, 1 not applicable** |
| Same matrix as the pre-refactor demo script | **bit-identical (all 13 rows)** |
| Full 100-image special100 matrix, `(100, 1350)` | **NOT RUN** |
| Extraction scientifically validated | **NO — not claimed** (the full run has not been executed, so one essential check is still unrun) |

Environment of the recorded run: Python 3.10.11, numpy 2.2.6,
Windows-10-10.0.26200, data root `C:\Users\Acer\nsd-extract-data`.

---

## A. Automated tests — 35 passed, 0 failed

```
cd nsd-extraction
python -m pytest          # 35 passed in 9.0s, no network access
```

The suite is fully offline: metadata comes from synthetic fixtures, beta
files are generated as real gzipped int16 NIfTIs in `tmp_path`, and range
requests are served by a local `ThreadingHTTPServer` with switchable faults.

| File | Tests | Covers |
|---|---|---|
| `tests/test_io_remote.py` | 6 | exact-byte reads, block-boundary crossing, and rejection of a **short body**, a **wrong `Content-Range`**, and a **server that ignores `Range`** (status 200); header parser |
| `tests/test_design.py` | 7 | session/volume arithmetic, ids from `subjectim[masterordering-1]`, 3 reps per image, subset ordering, CSV cross-check accepts a match and **fails on a single off-by-one** |
| `tests/test_roi.py` | 7 | label selection, empty-label rejection, shape and **affine mismatch rejection**, per-label counts |
| `tests/test_betas.py` | 5 | NIfTI header parsing, reading only requested volumes, **truncated prefix raises**, resumable prefix download, `/300` scaling |
| `tests/test_extract.py` | 4 | requested volumes extracted, cache reuse with the server disabled, cache invalidation when volumes change, trial assembly preserves frame order across sessions |
| `tests/test_aggregate.py` | 6 | mean/median/none, SD, uneven counts rejected, wrong image count rejected, row mismatch rejected |

Nothing is mocked in a way that hides a real failure: the NIfTI path in
`test_extract.py` writes and then streams a genuine gzipped file over HTTP.

## B. Real-data run — session 09

```
$env:PYTHONPATH = "src"
$env:NSD_DATA_ROOT = "C:\Users\Acer\nsd-extract-data"
python -m nsd_extract.cli all --only-session 9
```

Result: **15 pass, 0 fail, 1 skip**.

| # | Check | Result | Detail |
|---|---|---|---|
| 1 | inputs: metadata and ROI files present | pass | `source_manifest.json` written with SHA-256 per file |
| 2 | design: 30,000 trials × 10,000 images | pass | 30000 trials, max nsdId 73000 |
| 3 | design: every image seen exactly 3 times | pass | ok |
| 4 | ids: special100 (100) ⊆ shared1000 | pass | 100 ids, all present |
| 5 | mapping: trial indices agree with `nsd_stim_info_merged.csv` | pass | 100 images checked, 0 mismatches |
| 6 | roi: V1 voxel count | pass | 1350 = label 1 (V1v) 594 + label 2 (V1d) 756 |
| 7 | roi: 3-D volume, 1.8 mm spacing | pass | `(81, 104, 83)`, zooms `(1.8, 1.8, 1.8)` |
| 8 | spatial: ROI affine == beta affine | pass | identical sform |
| 9 | betas: trial count extracted | pass | 13 |
| 10 | betas: no all-zero trials | pass | 0 of 13 |
| 11 | scaling: finite values only | pass | 0 NaN, 0 Inf |
| 12 | output: matrix shape | pass | `(13, 1350)` |
| 13 | output: float32 and finite | pass | dtype float32 |
| 14 | aggregate: mean of in-session repetitions (real data) | pass | 2 images × 1350 voxels with all 3 reps in session 09 |
| 15 | validation: NIfTI betas == remote HDF5 sample | pass | 6 voxels identical, session 9, volume 281 |
| — | aggregate: repetitions averaged | **skip** | restricted run: 13 trials, no cross-session averaging |

Check 15 is the independent data-integrity test: it re-reads the same numbers
from the **HDF5** copy of the betas (a separate file, separate chunking, and
the transposed `(time, z, y, x)` axis order) over HTTP range requests and
requires exact int16 equality with the values derived from the NIfTI stream.

Check 5 is the independent mapping test: for all 100 special100 images it
compares the trials derived from `masterordering`/`subjectim` against the flat
trial indices recorded in the official stimulus metadata, and requires exact
set equality. Because the CSV is indexed by **0-based** nsdId while the design
uses **1-based** ids, this check fails loudly on either direction of an
off-by-one — it caught exactly that bug during development.

### Reproduction evidence

The session-09 matrix produced by the committed CLI is **bit-identical** to
the matrix produced earlier by the throwaway exploration script (all 13 rows,
float32 equality, no tolerance):

```
pipeline (13, 1350) float32 | demo (13, 1350) float32
all 13 rows bit-identical to the temporary demo: True
```

Trial rows themselves are reproducible from the manifest; e.g. row 0 is
nsdId 27436, flat trial 6281 (session 9, volume 281), rep 0.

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
