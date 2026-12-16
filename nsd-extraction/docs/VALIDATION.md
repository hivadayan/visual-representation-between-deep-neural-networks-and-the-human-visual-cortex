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

## A. Automated tests — 143 passed, 0 failed

```
cd nsd-extraction
python -m pytest       # 143 passed, no network access
```

The suite is fully offline: metadata comes from synthetic fixtures, beta
files are generated as real gzipped int16 NIfTIs in `tmp_path`, and range
requests are served by a local `ThreadingHTTPServer` with switchable faults.

| File | Tests | Covers |
|---|---|---|
| `tests/test_aggregate.py` | 6 | mean/median/none, SD, uneven counts, wrong image count, row mismatch |
| `tests/test_betas.py` | 23 | per-subject NIfTI grids, header/volumes, truncated prefix, resumable and **parallel ordered** prefix writes, transient-network retry, bare-416 size probe, retryable statuses, rejection of short/wrong-range/mid-file-truncated/inconsistent-total/416-inside-file responses; EOF-only acceptance of a 416 at file end; contradictory 416 totals rejected; `/300` scaling |
| `tests/test_cli.py` | 13 | command parsing, fetch-only, offline extract, `all`, nonzero exit on failed checks, per-subject and first-30 holdout paths, cross-subject subject resolution, `--holdout` and `--holdout-subset` path sets, `rsa-generalize` subset selection |
| `tests/test_design.py` | 7 | session/volume arithmetic, ids from `subjectim[masterordering-1]`, 3 reps, subset ordering, CSV cross-check exact/off-by-one |
| `tests/test_extract.py` | 10 | requested volumes, cache reuse, cache invalidation, **beta-variant and changed-source-URL cache/prefix isolation**, corrupt prefix recovery, structural cache rejection, atlas/beta grid mismatch rejection, every-session grid check, trial assembly preserves frame order |
| `tests/test_io_remote.py` | 33 | exact/block-boundary reads; rejection of short/wrong/ignored range responses; 416 handling; header parser; **validated resumed downloads** (valid resume, incorrect resume offset, truncated response, unexpected/inconsistent file size, preserved valid cached file, corrupted but correctly sized `.part` never promoted); **existing-file checksum enforcement** (valid cached file preserved, corrupted same-size file redownloaded, wrong-size file redownloaded) |
| `tests/test_metadata.py` | 10 | reproducible disjoint holdout selection, first-30 eligibility across all subjects, seeded untouched-pool selection, 14-image availability subset, tamper verification, expdesign conventions, stim-info indexing, ID-list validation, provenance loading |
| `tests/test_outputs.py` | 6 | synthetic end-to-end output writing (4 images × 3 reps, multi-session, known voxels): row alignment and separate `trial_responses.npy`; restricted-run and `--method none` trial rows; HDF5/NIfTI mismatch blocks publication; shape/id mismatch blocks publication; **stale `rep_sd.npy` removed when switching aggregation** |
| `tests/test_roi.py` | 7 | label selection/validation, shape and affine mismatch rejection, per-label counts |
| `tests/test_stimuli_rsa.py` | 19 | stimuli alignment and cache, RDM/bootstrap properties, frozen development winner (25 and 14 images), LOSO leakage guards, paired layer comparison and selection counts, cross-subject × cross-stimulus holdout guards and holdout-subset provenance, pooling sensitivity, noise ceiling, checkpoint hash |
| `tests/test_thesis_invariants.py` | 9 | trial/design ordering, repetition averaging, RDM symmetry and permutation equivariance, no cross-image leakage, determinism of design, aggregation and RDMs |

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
section D. RSA results are reported in section F and in the README.

## F. Eight-subject cross-subject RSA

Subjects 01–08 were extracted with the same pipeline on each participant's own
`func1pt8mm` grid and ROI. Every run reports **22 pass, 0 fail, 0 skip** and
`published: true`, `scientifically_validated: true`:

| Subject | Matrix | V1 voxels |
|---|---|---:|
| 01 | 100 × 1,350 | 1,350 |
| 02 | 100 × 1,102 | 1,102 |
| 03 | 100 × 1,254 | 1,254 |
| 04 | 100 × 877 | 877 |
| 05 | 100 × 1,113 | 1,113 |
| 06 | 100 × 1,127 | 1,127 |
| 07 | 100 × 1,142 | 1,142 |
| 08 | 100 × 1,074 | 1,074 |

Voxel counts differ because each ROI is defined in that participant's own
anatomy; no voxel correspondence across subjects is assumed.

RSA used the official VGG16 checkpoint, 7×7 pooling and the identical 100
`special100` images for every participant. Leave-one-subject-out selects the
layer on the other seven subjects, then scores it on the held-out subject:

| Subject | Selected layer | Held-out ρ | 95% image bootstrap | Own best layer |
|---|---|---:|---|---|
| 01 | `conv2_1` | 0.3535 | 0.2329 – 0.4723 | `conv2_1` |
| 02 | `conv2_1` | 0.3392 | 0.1880 – 0.4634 | `conv2_1` |
| 03 | `conv2_1` | 0.2958 | 0.1654 – 0.4180 | `conv2_1` |
| 04 | `conv2_1` | 0.3069 | 0.1546 – 0.4401 | `conv2_1` |
| 05 | `conv2_1` | 0.2267 | 0.0971 – 0.3533 | `conv2_1` |
| 06 | `conv2_1` | 0.2094 | 0.0797 – 0.3271 | `conv2_1` |
| 07 | `conv2_1` | 0.3082 | 0.1772 – 0.4293 | `conv3_1` |
| 08 | `conv2_1` | 0.2174 | 0.0803 – 0.3438 | `conv2_1` |

`conv2_1` was selected in **8/8** folds; it was also the held-out subject's
own best layer in **7/8** folds. Subject 07 individually preferred `conv3_1`,
but the training-subject mean selected `conv2_1`, which still scored ρ = 0.308
on that subject — evidence that the selection rule is not merely tracking each
subject's own ranking. Mean held-out ρ = **0.2821** (min 0.2094, max 0.3535),
and every bootstrap interval excludes zero. Model RDMs are verified identical
across subjects, and no held-out score entered its own selection.

The stored `paired_layer_comparison` keeps subjects paired: `conv2_1` exceeded
`conv3_1` in **7/8** subjects, mean Δρ = **0.0236** (subject bootstrap
0.0070 – 0.0368), exact two-sided sign test p = **0.0703**. This is descriptive:
the eight subjects share one image set, so they are not independent population
draws, and the sign test has little power at n = 8.

Caveat: the analysis fixes one shared image set, and the intervals resample
images within a subject, not subjects. It supports transfer of the layer
preference across these eight participants but is not a population estimate.
Results are stored in `data/processed/cross_subject_special100_v1/`.

## G. Cross-subject × cross-stimulus holdout (four subjects, 25 images)

This stage selects the layer from training subjects' `special100` scores and
scores it on each held-out participant's own `holdout25` RDMs. Holdout scores
never enter selection; the run verifies development/holdout settings, identical
model RDMs across subjects, and that every summary reproduces its saved RDMs.

Session availability in the public release limits who can be scored on all 25
images. HEAD probes return 40 sessions for subjects 01, 02, 05 and 07, 32 for
03 and 06, and 30 for 04 and 08 (missing keys return `NoSuchKey`). All 25
holdout images have three trials within available sessions for the four
complete subjects, but only 14 do for all eight. The reported analysis
therefore uses subjects 01, 02, 05 and 07.

| Subject | Selected | Holdout ρ | 95% image bootstrap | Own holdout best |
|---|---|---:|---|---|
| 01 | `conv2_1` | 0.4350 | 0.2049 – 0.6109 | `conv2_1` |
| 02 | `conv2_1` | 0.5196 | 0.2538 – 0.6718 | `conv2_1` |
| 05 | `conv2_1` | 0.2239 | −0.0232 – 0.4473 | `conv1_1` |
| 07 | `conv2_1` | 0.3966 | 0.1304 – 0.6043 | `conv2_1` |

`conv2_1` was selected in **4/4** folds and was the subject's own holdout best
in **3/4**. Mean holdout ρ = **0.3937** (min 0.2239, max 0.5196), 2000
bootstrap replicates per subject. Subject 05's interval includes zero and its
own best layer is `conv1_1`, so the cross-stimulus evidence is weaker and less
homogeneous than the eight-subject development result. This is a descriptive
four-participant result on one frozen image set, not a population estimate.
Results are stored in `data/processed/cross_subject_holdout25_v1/`.

## H. Prospective first-30-session random holdout (25 images, eight subjects)

The frozen `holdout25_first30` set is 25 images sampled by seed `20261216` from
the 401 first-30-eligible shared images outside `special100` and the original
`holdout25`. Selection used metadata only. All eight subjects' extractions
passed **23 checks, 0 fail, 0 skip** with `published: true` and
`scientifically_validated: true`.

Subject 01's fixed development winner `conv2_1` (development ρ = 0.3535) scored
**ρ = 0.4365** on these 25 images (2000-replicate 95% image bootstrap
0.1690–0.6458).

Leave-one-subject-out × cross-stimulus selected `conv2_1` from the training
subjects' `special100` scores in **8/8** folds:

| Subject | Holdout ρ | 95% image bootstrap | Own holdout best |
|---|---:|---|---|
| 01 | 0.4365 | 0.1690 – 0.6458 | `conv2_1` |
| 02 | 0.3019 | 0.0281 – 0.5476 | `conv3_1` |
| 03 | 0.2345 | −0.0440 – 0.4814 | `conv2_1` |
| 04 | 0.1891 | −0.0703 – 0.4602 | `conv1_1` |
| 05 | 0.0862 | −0.1691 – 0.3617 | `conv2_1` |
| 06 | 0.1119 | −0.1767 – 0.4080 | `conv3_2` |
| 07 | 0.2031 | −0.0511 – 0.4646 | `conv2_2` |
| 08 | 0.1512 | −0.0875 – 0.4274 | `conv2_1` |

Mean holdout ρ = **0.2143** (min 0.0862, max 0.4365); the selected layer was
also the subject's own holdout best in **4/8** folds, and only subjects 01 and
02 have intervals excluding zero. Holdout scores never entered layer selection,
and the run passed its development/holdout settings and RDM-reproduction guards.
This prospective result is weaker and more heterogeneous than the earlier
development and four-subject holdout results; it does not replace them.
Results are stored in `data/processed/cross_subject_holdout25_first30_v1/` and
`processed/subj01_holdout25_first30_v1/rsa_vgg16_generalization.json`.

## I. Secondary 14-image availability-matched set (`holdout14_first30`)

This set is the overlap of the original `holdout25` with the first-30-eligible
shared images for all eight subjects; it is not a fresh random sample. All
eight extractions passed **23 checks, 0 fail, 0 skip** with `published: true`
and `scientifically_validated: true`.

Subject 01's fixed development winner `conv2_1` scored **ρ = 0.4835** (95%
image bootstrap 0.0282–0.7317); its diagnostic best on this small set was
`conv1_1` (0.5185).

In the eight-subject LOSO × cross-stimulus analysis, `conv2_1` was selected in
**8/8** folds:

| Subject | Holdout ρ | 95% image bootstrap | Own holdout best |
|---|---:|---|---|
| 01 | 0.4835 | 0.0282 – 0.7317 | `conv1_1` |
| 02 | 0.5004 | 0.0713 – 0.7611 | `conv1_1` |
| 03 | 0.4766 | −0.0023 – 0.7796 | `conv1_1` |
| 04 | 0.7050 | 0.3297 – 0.8301 | `conv2_1` |
| 05 | 0.2367 | −0.1542 – 0.5511 | `conv3_3` |
| 06 | 0.4295 | −0.0419 – 0.7346 | `conv2_1` |
| 07 | 0.6163 | 0.2152 – 0.8125 | `conv2_1` |
| 08 | −0.0342 | −0.2920 – 0.3370 | `conv2_2` |

Mean holdout ρ = **0.4267** (min −0.0342, max 0.7050), with 4/8 bootstrap
intervals excluding zero and the selected layer matching the subject's own
holdout best in **3/8** folds. With only 14 images (91 pairs), intervals are
wide and heterogeneous; because this subset was chosen by session availability
from the original holdout rather than randomly, its higher point estimate is
secondary and does not replace the primary 25-image prospective result.
Results are stored in `data/processed/cross_subject_holdout14_first30_v1/` and
`processed/subj01_holdout14_first30_v1/rsa_vgg16_generalization.json`.
