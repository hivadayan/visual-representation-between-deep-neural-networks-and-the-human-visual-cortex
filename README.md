# Visual representation between deep neural networks and the human visual cortex

Do pretrained deep neural networks and human visual cortex organize images in
similar ways? This repository extracts validated V1 fMRI responses from the
Natural Scenes Dataset (NSD), builds representational dissimilarity matrices
(RDMs), and compares them with pretrained VGG16. The
[results](nsd-extraction/docs/RESULTS.md) distinguish the primary new-image
analysis from development and sensitivity analyses.

![RSA Spearman correlation by VGG16 layer for subject 01](results/subj01_special100_v1/rsa_vgg16/figures/rsa_scores_by_layer.png)

Subject 01: layer scores against the V1 RDM, with control references and the
subject-01 V1 ceiling from the across-subject comparison. Full-resolution
figures and source data are indexed in
[`results/README.md`](results/README.md).

## Results

| Role | Analysis | Images | Subjects | Mean held-out rho | Subject range |
|---|---|---:|---:|---:|---:|
| Primary | `holdout25_first30` cross-stimulus LOSO | 25 | 8 | 0.2143 | 0.0862 to 0.4365 |
| Development | `special100` LOSO | 100 | 8 | 0.2821 | 0.2094 to 0.3535 |
| Sensitivity | `holdout25` cross-stimulus LOSO | 25 | 4 | 0.3937 | 0.2239 to 0.5196 |
| Sensitivity | `holdout14_first30` cross-stimulus LOSO | 14 | 8 | 0.4267 | -0.0342 to 0.7050 |

The [canonical results page](nsd-extraction/docs/RESULTS.md) has all reported
scores, fold tables, controls and pooling comparisons. The
[methods](nsd-extraction/docs/METHODS.md) describe the RDM and evaluation
procedures, and the [freeze chronology](nsd-extraction/docs/DECISIONS.md#holdout-freeze-chronology)
explains why "primary" does not mean preregistered before the earlier holdout.

## Quickstart

Requires Python ≥ 3.10. The VGG16 stage additionally needs PyTorch and
torchvision; subset extraction and tests run without them.

```bash
cd nsd-extraction
python -m pip install -c constraints.txt -e ".[rsa,figures]"

export NSD_DATA_ROOT=/path/to/nsd-data   # PowerShell: $env:NSD_DATA_ROOT = Join-Path $HOME "nsd-extract-data"

nsd-extract fetch                    # metadata + ROI masks (~11 MB)
nsd-extract extract                  # subject 01, special100, 30 sessions (~10 GB streamed)
nsd-extract rsa-vgg16 --fetch-weights --controls
nsd-extract figures "$NSD_DATA_ROOT/processed/subj01_special100_v1/rsa_vgg16"

cd ..
python scripts/export_results.py                   # refresh the curated results/ directory
```

For the session-09 pilot, holdout, cross-subject and validation commands see
[`nsd-extraction/README.md`](nsd-extraction/README.md).

## Repository map

```
.
├── README.md                      # this overview
├── results/                       # tracked small derived outputs; file index in results/README.md
├── scripts/export_results.py      # copies curated outputs and relativizes JSON paths
└── nsd-extraction/
    ├── README.md                  # installation, data access, commands, outputs
    ├── docs/METHODS.md            # feature extraction, RDMs and statistics
    ├── docs/RESULTS.md            # primary, development and sensitivity outcomes
    ├── docs/DECISIONS.md          # NSD conventions and preprocessing decisions
    ├── docs/VALIDATION.md         # validation matrix, real-data checks and limits
    ├── src/nsd_extract/           # extraction, RSA, controls, validation, figures, CLI
    ├── tests/                     # synthetic, offline tests
    ├── pyproject.toml               # editable install, console script and extras
    └── constraints.txt              # pip-compiled dependency pins
```

Methods and decisions: [`nsd-extraction/docs/METHODS.md`](nsd-extraction/docs/METHODS.md)
and [`nsd-extraction/docs/DECISIONS.md`](nsd-extraction/docs/DECISIONS.md).
Validation: [`nsd-extraction/docs/VALIDATION.md`](nsd-extraction/docs/VALIDATION.md).
Usage details: [`nsd-extraction/README.md`](nsd-extraction/README.md).
Every exported file and its producing command:
[`results/README.md`](results/README.md).

## Limitations

- Single-trial betas are noisy. Three-presentation averaging reduces, but does
  not remove, estimation noise.
- Results depend on the `prf-visualrois` V1v + V1d definition. Other regions
  and the alternative `Kastner2015` V1 were not analysed.
- The eight participants share development and holdout images. LOSO folds
  overlap in training subjects, so their scores, subject-bootstrap intervals
  and sign tests describe these participants, not a population. Image-bootstrap
  intervals resample images within a fixed subject and layer, not independent
  RDM pairs or new subjects. Permutation tests assume exchangeable image labels.
- The top-layer difference is uncertain and holdout effects vary by subject.
  Pixel, Gabor and untrained-VGG16 controls also correlate with V1; pretrained
  features do not uniquely explain the observed RDM structure.
- The torchvision VGG16 weight transform resizes images to a 256-pixel shorter
  edge and center-crops to 224 by 224; pretrained and untrained VGG16 see
  that crop, while pixel and Gabor controls use the full image. Their scores
  therefore differ in image coverage as well as model. The saved results and
  figures use the center-crop pipeline. Comparing full-image VGG16 fairly
  requires a local real-data re-run of analyses, controls and figures; none
  has been run for this change.
- Only subjects 01, 02, 05 and 07 have all 40 beta sessions needed for the
  original 25-image holdout. The first-30-session sets use different image
  availability and were defined after the original holdout results were known.
  The primary reported analysis was not prospectively preregistered.
- Across-subject V1 bounds apply to these people and images; their upper bound
  includes the subject being scored, and a nonpositive lower bound cannot
  normalize model scores. The secondary single-subject Spearman-Brown estimate
  assumes independent, exchangeable additive noise in RDM ranks. It is an
  extrapolation, not a measured maximum model correlation.
- The live HDF5/NIfTI comparison covers 3 trials and 6 voxels, not every
  extracted value. The `/300` scaling follows the NSD convention and was
  checked for int16 round-trip, not independently against `cvnlab/nsdcode`.
  Offline and synthetic runs do not replace the live cross-check; reports
  with skipped checks are not scientifically validated.

## References

If you use this work, cite the repository using [`CITATION.cff`](CITATION.cff)
and acknowledge the dataset and methods:

- Allen, E. J., St-Yves, G., Wu, Y., Breedlove, J. L., Prince, J. S.,
  Dowdle, L. T., Nau, M., Caron, B., Pestilli, F., Charest, I.,
  Hutchinson, J. B., Naselaris, T., & Kay, K. (2022). A massive 7T fMRI
  dataset to bridge cognitive neuroscience and artificial intelligence.
  *Nature Neuroscience*, 25(1), 116-126.
  https://doi.org/10.1038/s41593-021-00962-x
- Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for
  large-scale image recognition. *International Conference on Learning
  Representations (ICLR)*.
  https://www.robots.ox.ac.uk/~vgg/publications/2015/Simonyan15/
- Kriegeskorte, N., Mur, M., & Bandettini, P. (2008). Representational
  similarity analysis - connecting the branches of systems neuroscience.
  *Frontiers in Systems Neuroscience*, 2, 4.
  https://doi.org/10.3389/neuro.06.004.2008
- Nili, H., Wingfield, C., Walther, A., Su, L., Marslen-Wilson, W., &
  Kriegeskorte, N. (2014). A toolbox for representational similarity analysis.
  *PLoS Computational Biology*, 10(4), e1003553.
  https://doi.org/10.1371/journal.pcbi.1003553

## Data access and terms

NSD data is used under the NSD Terms and Conditions. Users must agree to them
before accessing the data at [naturalscenesdataset.org](https://naturalscenesdataset.org/).
This repository redistributes no raw NSD data or stimulus images. The MIT
[license](LICENSE) applies to this repository's software, not to NSD data.
