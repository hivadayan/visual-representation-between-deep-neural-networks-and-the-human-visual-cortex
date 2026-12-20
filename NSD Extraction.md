# NSD Extraction

This project builds a reproducible Python pipeline that matches visual
stimuli from the Natural Scenes Dataset (NSD) with processed human fMRI
responses for representational analysis.

## Starting point

- Use the Natural Scenes Dataset.
- The initial extraction uses subject 01, the `special100` image subset, V1,
  and existing processed beta estimates.
- Neural-network training is outside the scope of the extraction stage.

## Data handling

The pipeline uses dataset metadata to link stimulus IDs to presentation trials,
extracts the matching processed betas within the V1 region of interest, and
combines repeated presentations using a documented method. It saves both the
response arrays and the metadata needed to check their alignment. The official
NSD documentation should be consulted where available; file layouts and
indexing are checked against the data itself.

## NSD conventions to check

- Image IDs use different 0-based and 1-based conventions across source files.
- Each scanning session contains 750 stimulus trials.
- Beta files and ROI masks must occupy matching coordinate spaces.
- Beta scaling and the alignment of image rows with fMRI trials require
  explicit checks.
- Missing or invalid measurements must be reported rather than silently
  discarded.

## Implementation

The implementation uses Python, NumPy, Pandas, h5py, and NiBabel, with separate
modules for data access, extraction, and validation. Raw inputs stay separate
from processed results. Small-subset checks and tests for dimensions and image
alignment precede full extraction; preprocessing choices are recorded in
`nsd-extraction/docs/DECISIONS.md`.

## Core outputs

- `image_metadata.csv`
- `trial_manifest.csv`
- `image_ids.npy`
- `fmri_v1.npy`
- `validation_report.json`

The pipeline reads only the needed parts of the NSD dataset rather than
downloading the full archive. Usage, validation, and later RSA analyses are
documented in `nsd-extraction/README.md`.
