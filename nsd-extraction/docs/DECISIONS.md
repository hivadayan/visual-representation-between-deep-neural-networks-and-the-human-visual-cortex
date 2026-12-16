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

Betas and ROIs are both `func1pt8mm`, 1.8 mm, sform
`[[1.8,0,0,-72],[0,1.8,0,-92.7],[0,0,1.8,-73.8]]` for subject 01. The
`func1pt8mm` grid is **per participant**: subject 01 is 81×104×83, subject 02
is 82×106×84, and the affine translation differs. The NIfTI parser therefore
accepts any positive 3-D shape; `assert_same_grid()` refuses to combine
volumes from different subjects or spaces.

## Beta values

`betas_fithrf_GLMdenoise_RR`, stored as **int16**, converted to percent signal
change by dividing by **300** once, at the end of extraction. No other scaling,
detrending, z-scoring or baseline correction is applied.

Axis order differs between formats and both are handled explicitly:

- NIfTI: `(81, 104, 83, 750)` for subject 01, x fastest → read as
  `(75 …, x, y, z)`; other participants use their own grid shape.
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

Since each participant needs its own ~17 GB of prefixes, ranges are now
fetched concurrently (default 6 workers, 4 MB chunks) while responses are
still written strictly in order. The initial pilot measured ~0.2 MB/s
sequential versus ~0.4 MB/s with 6–8 concurrent ranges; later subjects
sustained ~4–5 MB/s (11–15 GB per subject in 30–55 minutes). More than 12
workers did not help. A stalled range therefore costs one chunk, not the whole
session, and progress is logged per chunk. Transient DNS or connection
failures retry with backoff and resume from the on-disk prefix, so an
interrupted run does not restart a session.

## Repetitions

Each special100 image is seen exactly 3 times by each subject. Default
combination is the **arithmetic mean**; `median` and `none` (keep all 300
rows) are available. `rep_sd.npy` keeps the across-repetition SD for QC.

## Cross-subject evaluation

Eight validated participants are compared on the same 100-image `special100`
set. Each participant keeps their own ROI, grid, betas and cache; only image
IDs and model features are shared, so no voxel correspondence is assumed.

Layer selection is leave-one-subject-out: the layer with the best mean training
ρ is fixed before the held-out subject is scored, so held-out scores never
enter selection. The shared image set holds stimulus composition fixed but
makes folds correlated; results are descriptive about participants, not a
population estimate.

Two additions guard against over-reading "`conv2_1` won every fold":

- `layer_selection_counts` records how often each layer was chosen.
- `paired_layer_comparison` keeps each subject paired and reports the
  per-subject ρ difference between the two best layers, a subject bootstrap
  interval and an exact sign test. Averaging ρ over subjects first would let a
  uniformly weaker subject distort the ranking; the paired difference does not.
  Subject 07 individually preferred `conv3_1`, yet the training mean still
  selected `conv2_1`, which scored ρ = 0.308 on that subject.

The cross-stimulus stage (`--holdout`) reuses the frozen 25-image `holdout25`
set. For each held-out participant the layer is still selected from training
subjects' `special100` scores; only the scoring images change. Before scoring,
the command verifies that development and holdout settings agree, that model
RDMs are identical across subjects on both image sets, and that every stored
summary reproduces its saved RDMs. `holdout25` was frozen for subject 01, so it
is unseen for the other participants but is not a fresh random draw.

Who can enter this stage is fixed by the public release, not by our choice.
HEAD probes find 40 beta sessions for subjects 01, 02, 05 and 07, 32 for 03
and 06, and 30 for 04 and 08; the remaining keys genuinely do not exist.
Requiring all eight subjects would leave only 14 of the 25 holdout images with
three trials each (91 pairs), while the four complete subjects cover all 25.
We report the four-subject full-holdout analysis (mean ρ = 0.394,
`conv2_1` selected 4/4) and keep the eight-subject `special100` LOSO as the
development result, rather than lowering the holdout to a 14-image subset.
Subject 05's bootstrap interval includes zero and its own holdout best is
`conv1_1`; that heterogeneity is reported rather than smoothed away.

## First-30-session holdout sets (new)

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

The new 25-image set is the primary prospective holdout for both the
subject-01 across-stimuli generalization (fixed `conv2_1` from `special100`)
and the eight-subject leave-one-subject-out × cross-stimulus analysis. The
14-image set is reported separately with the same selection rules. Neither
result replaces the original 100-image or 25-image analyses.

Completed results on the frozen random `holdout25_first30` set:

- Subject 01, fixed `conv2_1`: ρ = 0.4365 (95% image bootstrap 0.1690–0.6458),
  consistent with its earlier `holdout25` score of 0.4350.
- Eight-subject LOSO × cross-stimulus: `conv2_1` selected in 8/8 folds, mean
  holdout ρ = 0.2143 (min 0.0862, max 0.4365), own holdout best in 4/8, and
  only two of eight image-bootstrap intervals exclude zero. This is weaker
  than the 0.2821 `special100` development mean and the earlier four-subject
  `holdout25` mean. It is reported as the primary prospective result without
  replacing or pooling the earlier analyses.
- All eight subjects' `holdout25_first30` extractions validated at 23 pass,
  0 fail, 0 skip; the official VGG16 checkpoint hash matched the frozen
  development baseline.

Secondary `holdout14_first30` results (14 original-holdout images eligible in
sessions 1–30 for all eight; not a new random sample, only 91 pairs):

- All eight extractions validated at 23 pass, 0 fail, 0 skip.
- Subject 01, fixed `conv2_1`: ρ = 0.4835 (95% image bootstrap 0.0282–0.7317);
  its diagnostic best was `conv1_1` (0.5185).
- Eight-subject LOSO × cross-stimulus: `conv2_1` selected 8/8, mean holdout
  ρ = 0.4267 (min −0.0342, max 0.7050), 4/8 intervals excluding zero, selected
  layer matching the subject's own holdout best in 3/8. The higher point
  estimate than the primary 25-image set comes with wider intervals and an
  availability-selected subset, so it is reported separately and not treated
  as stronger evidence or as a replacement for `holdout25_first30`.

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
