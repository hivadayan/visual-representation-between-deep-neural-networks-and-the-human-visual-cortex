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
