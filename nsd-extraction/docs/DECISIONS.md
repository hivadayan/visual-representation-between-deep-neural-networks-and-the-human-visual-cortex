# Preprocessing decisions

Every choice below was verified against the actual files in
`s3://natural-scenes-dataset`, not assumed from documentation (the official
NSD Data Manual is behind the data-access agreement and was not available when
this pipeline was written).

## Identifiers

- `subjectim` is **(8, 10000)** and stores **1-based** nsdIds.
- `masterordering` is **(30000,)** and stores **1-based** slot indices.
- `sharedix` and `special100.tsv` / `shared1000.tsv` contain **1-based** nsdIds.
- `nsd_stim_info_merged.csv` has 73,000 rows indexed by **0-based** nsdId, and
  its `subjectN_rep*` columns are **1-based** flat trial indices with `0`
  meaning "not shown to this subject".

Consequence: a CSV lookup must use `nsd_id - 1`, while all IDs written to
outputs are 1-based. This was the single most dangerous off-by-one in the
project; `crosscheck_against_stim_info()` now fails loudly if it regresses.

    flat_trial       = 0 .. 29999
    session          = flat_trial // 750 + 1
    trial_in_session = flat_trial % 750          # volume index in the beta file
    slot             = masterordering[flat_trial] - 1
    nsd_id           = subjectim[subject - 1, slot]        # 1-based

## ROI

`prf-visualrois.nii.gz`, labels 1 (V1v) + 2 (V1d) = **1,350 voxels**.
`Kastner2015` V1 (1,229 voxels) was considered and rejected in favour of the
larger, pRF-defined region. Values ≤ 0 are background and excluded.

Masks are never intersected silently with `nsdgeneral` or `brainmask`; if a
future step needs that, it must be an explicit, recorded choice.

## Spatial grid

Betas and ROIs are both `func1pt8mm`, 81×104×83, 1.8 mm, sform
`[[1.8,0,0,-72],[0,1.8,0,-92.7],[0,0,1.8,-73.8]]`. `assert_same_grid()` refuses
to combine volumes with different shapes or affines.

## Beta values

`betas_fithrf_GLMdenoise_RR`, stored as **int16**, converted to percent signal
change by dividing by **300** once, at the end of extraction. No other scaling,
detrending, z-scoring or baseline correction is applied.

Axis order differs between formats and both are handled explicitly:

- NIfTI: `(81, 104, 83, 750)`, x fastest → read as `(75 …, x, y, z)`.
- HDF5: `(750, 83, 104, 81)` → index as `dset[volume, z, y, x]`.

## Access strategy

Full NIfTI downloads would be 40 × 467 MB ≈ 18 GB. Only the 30 sessions that
contain special100 trials are needed, and only up to the last needed volume.

Chosen approach: resumable **compressed prefix** download per session plus
sequential gzip decoding, keeping only the requested time points in memory.
Measured: 407 MB / 5 min for session 09 (last volume 575).

Remote HDF5 chunk reads were benchmarked and rejected as the primary path:
chunks are one voxel each (1,500 bytes), scattered across a 1.09 GB file, and
one chunk costs 2–3 s over HTTP (60 voxels pulled 315 MB). HDF5 is used only
for an independent spot-check of the NIfTI path.

## Repetitions

Each special100 image is seen exactly 3 times by each subject. Default
combination is the **arithmetic mean**; `median` and `none` (keep all 300
rows) are available. `rep_sd.npy` keeps the across-repetition SD for QC.

## Validation philosophy

- A check that could not run is recorded as `skip`; `scientifically_validated`
  requires zero `fail` and zero `skip`.
- Missing data never gets dropped silently: the trial table must contain
  exactly 3 trials per image or the run aborts.
- Raw inputs are hashed (SHA-256) into `data/raw/metadata/source_manifest.json`.

## Output semantics

- `fmri_v1.npy` is the comparison matrix: images × voxels for a full run,
  trial rows for `--only-session`.
- `trial_responses.npy` always keeps the unaggregated trials, aligned with
  `trial_manifest.csv`. Aggregation is lossy; the trials are the evidence.
- `image_ids.npy` is built from `trials.groupby("image_index")["nsd_id"].first()`
  so it is in **matrix row order**, which is the order `aggregate_repetitions`
  produces (sorted `image_index`). The previous version wrote all 300 trial
  ids beside a 100-row matrix; that is now a failing check, not a comment.
- Shapes are validated separately for the trial matrix and the averaged
  matrix, and the ids/metadata are checked against them row by row.

## Publication gate

Essential checks gate the final dataset. Files in `FINAL_DATASETS`
(`fmri_v1.npy`, `image_ids.npy`, `image_metadata.csv`, `trial_responses.npy`,
`rep_sd.npy`) are written only if no check failed. On failure the previous
run's copies are deleted and `PUBLICATION_BLOCKED.txt` lists the failing
checks, so stale or misaligned arrays cannot survive a bad run. A `skip` does
not block publication but does keep `scientifically_validated` false.

## HTTP range validation

Two independent layers refuse to trust a range response:

- `HTTPRangeFile` (used by h5py) requires status 206, an exact matching
  `Content-Range`, a consistent total, and a body of exactly the requested
  length. A 416 is only legitimate when the request starts at or past the
  known file size; a 416 inside the file raises instead of returning `b""`,
  and `read()` never advances the position on a short block.
- `ensure_prefix()` validates the requested interval, the returned interval,
  the total size, and the body length for every chunk. A short body is
  accepted only when the server also reports that it is the end of the file;
  otherwise the bytes are discarded and the download fails.

## Cache validation

A session cache is reused only when its signature matches (volumes, mask
SHA-1, atlas grid SHA-1) and the stored array is int16 with the expected
`(n_volumes, n_voxels)` shape and finite values. Structurally bad arrays are
re-extracted; an atlas/beta grid mismatch is a hard error because
re-downloading cannot fix it. Every processed session's beta affine is also
compared against the atlas grid during extraction.
