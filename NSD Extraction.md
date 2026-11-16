# NSD Extraction

**description:** Build, validate, and maintain a reproducible Python data-extraction pipeline for the Natural Scenes Dataset.

## Research objective

Extract matching visual stimuli and processed human fMRI responses from NSD for subsequent representational analysis.

## Research scope

- Use the Natural Scenes Dataset.
- Start with subject 01 and the `special100` image subset.
- Focus initially on the V1 visual cortex.
- Use existing processed fMRI beta estimates.
- Do not train any neural networks at this stage.

## Required workflow

1. Read the official NSD Data Manual before implementing loaders.
2. Inspect the available dataset files and metadata.
3. Identify stimulus IDs and corresponding presentation trials.
4. Load processed fMRI beta estimates.
5. Load the brain region-of-interest mask.
6. Extract the selected voxel responses.
7. Match responses to the correct image IDs.
8. Combine repeated image presentations using a documented method.
9. Save numerical arrays and their associated metadata.
10. Validate all extracted data.

## Important NSD rules

- Distinguish between 0-based and 1-based image IDs.
- Account for 750 stimulus trials per scanning session.
- Use matching coordinate spaces for beta files and ROI masks.
- Check the documented scaling of beta estimates.
- Never assume that image rows and fMRI trials are already aligned.
- Never silently discard missing or invalid measurements.

## Implementation guidelines

- Use Python, NumPy, Pandas, h5py, and NiBabel.
- Reuse established NSD packages where appropriate.
- Write modular functions instead of one large script.
- Keep raw data separate from processed data.
- Provide validation tests for dimensions and image alignment.
- Use small subsets before large-scale extraction.
- Document all preprocessing decisions.

## Expected outputs

- `image_metadata.csv`
- `trial_manifest.csv`
- `image_ids.npy`
- `fmri_v1.npy`
- `validation_report.json`

## Development approach

- Implement one pipeline stage at a time.
- Explain the purpose and input/output of each function.
- Test the current stage before implementing the next one.
- Do not download the entire NSD dataset.
