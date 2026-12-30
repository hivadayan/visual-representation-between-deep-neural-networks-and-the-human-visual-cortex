# Preprocessing decisions

Every NSD convention below was also verified against the actual files in
`s3://natural-scenes-dataset`, not assumed solely from the publicly readable
[official NSD Data Manual](https://cvnlab.slite.page/p/CT9Fwl4_hc/NSD-Data-Manual).
Relevant manual sections are cited where they document a convention used here.

## NSD conventions checklist

- Image IDs use different 0-based and 1-based conventions across source files;
  the mapping is handled explicitly under [Identifiers](#identifiers).
- Each scanning session contains 750 stimulus trials
  ([manual: Results of single-trial GLM](https://cvnlab.slite.page/p/6CusMRYfk0/Functional-data-NSD#bd0cbb9f)),
  used to derive session and trial-in-session indices from the flat trial number.
- Beta files and ROI masks must occupy matching coordinate spaces; mismatched
  grids are rejected rather than resampled (see [Spatial grid](#spatial-grid)).
- Beta scaling and the alignment of image rows with fMRI trials require
  explicit checks; both are validated before publication (see
  [Beta values](#beta-values) and [Output semantics](#output-semantics)).
- Missing or invalid measurements are recorded as failures
  (see [Validation philosophy](#validation-philosophy)).

## Identifiers

- `subjectim` is (8, 10000) and stores 1-based nsdIds.
- `masterordering` is (30000,) and stores 1-based slot indices.
- `sharedix` and `special100.tsv` / `shared1000.tsv` contain 1-based nsdIds.
- `nsd_stim_info_merged.csv` has 73,000 rows indexed by 0-based nsdId, and
  its `subjectN_rep*` columns are 1-based flat trial indices with `0`
  meaning "not shown to this subject".

The manual's [Information regarding the NSD experiment](https://cvnlab.slite.page/p/NKalgWd__F/Experiments#bfb23b56)
documents the 1-based `nsd_expdesign.mat` indices and image-list IDs, the
0-based CSV `nsdId`, and the 1-based CSV trial IDs (with `0` for absent images).

Consequence: a CSV lookup uses `nsd_id - 1`, while all IDs written to
outputs are 1-based. `crosscheck_against_stim_info()` rejects mismatches.

    flat_trial       = 0 .. 29999
    session          = flat_trial // 750 + 1
    trial_in_session = flat_trial % 750          # volume index in the beta file
    slot             = masterordering[flat_trial] - 1
    nsd_id           = subjectim[subject - 1, slot]        # 1-based

## ROI

`prf-visualrois.nii.gz`, labels 1 (V1v) + 2 (V1d) = 1,350 voxels.
The manual's [ROIs: ROI files](https://cvnlab.slite.page/p/X_7BBMgghj/ROIs#c5518e3e)
identifies the label key shared by surface and volume ROIs; the published
[prf-visualrois label key](https://natural-scenes-dataset.s3.amazonaws.com/nsddata/freesurfer/subj01/label/prf-visualrois.mgz.ctab)
gives the integer-to-name mapping.
`Kastner2015` V1 (1,229 voxels) was considered and rejected in favour of the
larger, pRF-defined region. Values ≤ 0 are excluded: the manual distinguishes
non-cortical voxels (`-1`) from unlabeled voxels (`0`).

Masks are never intersected silently with `nsdgeneral` or `brainmask`; if a
future step needs that, it must be an explicit, recorded choice.

## Spatial grid

Betas and ROIs are both `func1pt8mm`, 1.8 mm, sform
`[[1.8,0,0,-72],[0,1.8,0,-92.7],[0,0,1.8,-73.8]]` for subject 01. The
`func1pt8mm` grid is per participant: subject 01 is 81×104×83, subject 02
is 82×106×84, and the affine translation differs. The NIfTI parser therefore
accepts any positive 3-D shape; `assert_same_grid()` refuses to combine
volumes from different subjects or spaces.

## Beta values

`betas_fithrf_GLMdenoise_RR`, stored as int16, converted to percent signal
change by dividing by 300 once, at the end of extraction. No other scaling,
detrending, z-scoring or baseline correction is applied.
See the manual's [File format issues for betas](https://cvnlab.slite.page/p/6CusMRYfk0/Functional-data-NSD#035bbb1e)
and [Results of single-trial GLM](https://cvnlab.slite.page/p/6CusMRYfk0/Functional-data-NSD#bd0cbb9f).

Axis order differs between formats and both are handled explicitly:

- NIfTI: `(81, 104, 83, 750)` for subject 01, x fastest → read as
  `(75 …, x, y, z)`; other participants use their own grid shape.
- HDF5: `(750, 83, 104, 81)` → index as `dset[volume, z, y, x]`.

## Access strategy

Full NIfTI downloads would be 40 × 467 MB ≈ 18 GB. Only the 30 sessions that
contain special100 trials are needed, and only up to the last needed volume.

Chosen approach: resumable compressed prefix download per session plus
sequential gzip decoding, keeping only the requested time points in memory.
Measured: 407 MB / 5 min for session 09 (last volume 575).

Remote HDF5 chunk reads were benchmarked and rejected as the primary path:
chunks are one voxel each (1,500 bytes), scattered across a 1.09 GB file, and
one chunk costs 2-3 s over HTTP (60 voxels pulled 315 MB). HDF5 is used only
for an independent spot-check of the NIfTI path.

Since each participant needs its own ~17 GB of prefixes, ranges are
fetched concurrently (default 6 workers, 4 MB chunks) while responses are
written strictly in order. Progress is logged per chunk. Transient DNS or
connection failures retry with backoff and resume from the on-disk prefix,
so an interrupted run does not restart a session.

## Repetitions

Each special100 image is seen exactly 3 times by each subject. Default
combination is the arithmetic mean; `median` and `none` (keep all 300
rows) are available. `rep_sd.npy` keeps the across-repetition SD for QC.

## Cross-subject evaluation

Eight validated participants are compared on the same 100-image `special100`
set. Each participant keeps their own ROI, grid, betas and cache; only image
IDs and model features are shared, so no voxel correspondence is assumed.

For the V1 noise ceiling, rank-transform each participant's RDM upper triangle
and compare it with the mean rank-RDM of all participants (upper) or all *other*
participants (lower), averaging Spearman ρ over participants (Nili et al.,
2014). Image IDs and their order must match exactly; no silent reordering or
interpolation is allowed. The same calculation applies to validated
cross-stimulus holdout subjects on identical IDs, with layer mean ρ normalized
by the lower bound only when it is positive. The three-repetition
Spearman-Brown extrapolation is labeled as a secondary heuristic.

Layer selection is leave-one-subject-out: the layer with the best mean training
ρ is fixed before the held-out subject is scored. See
[Limitations](../../README.md#limitations) for the scope of fold comparisons.

`paired_layer_comparison` keeps each subject paired rather than averaging
scores across subjects first; `layer_selection_counts` records fold choices.
The numerical outcomes are in [Results](RESULTS.md#development-special100).

The cross-stimulus stage (`--holdout`) reuses the frozen 25-image `holdout25`
set. For each held-out participant the layer is still selected from training
subjects' `special100` scores; only the scoring images change. Before scoring,
the command verifies that development and holdout settings agree, that model
RDMs are identical across subjects on both image sets, and that every stored
summary reproduces its saved RDMs. `holdout25` was frozen for subject 01, so it
is unseen for the other participants but is not a fresh random draw.

HEAD probes find 40 beta sessions for subjects 01, 02, 05 and 07, 32 for 03
and 06, and 30 for 04 and 08. See
[Limitations](../../README.md#limitations) for the availability constraint.
Requiring all eight subjects would leave only 14 of the 25 holdout images with
three trials each (91 pairs), while the four complete subjects cover all 25.
The four-subject full-holdout analysis is a sensitivity analysis; the
eight-subject `special100` LOSO is the development result. See
[Results](RESULTS.md#sensitivity) for the heterogeneity and estimates.

## First-30-session holdout sets

The public first-30-session eligibility is 515 shared images with three
repetitions for every subject. All 100 `special100` images are inside it; the
original `holdout25` overlaps it in only 14 images; 401 untouched eligible
images remain after excluding both.

Two frozen holdout definitions follow from trial-session metadata only:

- `holdout14_first30` is the 14-image overlap of the original `holdout25` with
  the first-30 eligible set. It is a secondary availability-matched check, not
  a fresh sample.
- `holdout25_first30` is 25 IDs drawn uniformly without replacement by seed
  `20261216` from the 401 untouched eligible images. Selection uses IDs and
  design statistics only, never fMRI responses or RSA scores. Its TSV and
  selection provenance JSON are verified on every extraction and overwrite-tamper
  checked.

### Holdout freeze chronology

- Original `holdout25`: the seeded (`20261212`) 25-image list in
  `data/raw/metadata/holdout25.tsv` was frozen after the subject-01
  `special100` development layer was available and before subject 01 was
  scored on those 25 images. It has no separate `holdout25_selection.json`:
  the seed, disjoint-ID rule and TSV verification are in `metadata.py`. It
  was later reused for the four-subject cross-stimulus sensitivity analysis,
  not freshly drawn for those participants.
- `holdout25_first30`: the local
  `data/raw/metadata/holdout25_first30_selection.json` records seed
  `20261216`, the 401-image eligible-pool hash, the excluded `special100`
  and original `holdout25` IDs, and the 25 selected IDs. It was defined
  after the `holdout25` results were known, including the earlier
  four-subject comparison. The IDs were drawn without fMRI responses or RSA
  scores and frozen before their own evaluation. See
  [Limitations](../../README.md#limitations) for the implication.
- `holdout14_first30`: the local
  `data/raw/metadata/holdout14_first30_selection.json` records no seed:
  it deterministically retains the 14 original `holdout25` IDs eligible
  for all eight subjects in sessions 1-30. This availability-based
  definition followed the original `holdout25` results and precedes its
  own eight-subject evaluation. These images had already been scored in
  the original holdout for the four complete subjects.

The Dec 12 development analysis preceded the Dec 16 first-30 holdout
addition, which introduced the selection code, descriptions and results
together. The selection JSONs document rules and IDs, not timestamps;
the milestone dates do not establish a separate within-commit freeze time
for either first-30 set. The "after earlier results" ordering is documented
by the analyses and their stated sequence, not by a timestamp in those JSONs.

The eight-subject leave-one-subject-out × cross-stimulus analysis on the new
25-image set is the primary reported result; subject-01 generalization
is a diagnostic within it. The 14-image
set is a separate sensitivity analysis; `special100` is the development
result and the four-subject original holdout is another sensitivity analysis.

The analyses' scores and intervals are in [Results](RESULTS.md); extraction
check coverage is in [Validation](VALIDATION.md#validation-check-coverage-by-run-type).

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
  so it is in matrix row order, which is the order `aggregate_repetitions`
  produces (sorted `image_index`). An ID/matrix row mismatch fails validation.
- Shapes are validated separately for the trial matrix and the averaged
  matrix, and the ids/metadata are checked against them row by row.
- `rep_sd.npy` and session-only aggregated arrays are removed when they do not
  apply to the current run.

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
- `io_remote.download()` validates resumed responses (status, range offset,
  total size and body length) before appending. A complete-sized `.part` file
  is promoted only if a supplied SHA-256 matches; otherwise it is redownloaded.
  Existing destination files are checked against a supplied SHA-256 before
  reuse, and mismatches are redownloaded. Without a trusted checksum, reuse of
  an existing file is based on size/existence, not cryptographic verification.

## Cache validation

A session cache and its compressed prefix are named by subject, space,
beta variant, session and source URL identity. A session cache is reused only
when its signature matches the exact source URL and selected volumes, mask
SHA-1 and atlas grid SHA-1, and its stored int16 array has the expected
`(n_volumes, n_voxels)` shape. Structurally bad arrays are re-extracted;
an atlas/beta grid mismatch is a hard error because re-downloading cannot
fix it. Every processed session's beta affine is also compared against the
atlas grid during extraction.
