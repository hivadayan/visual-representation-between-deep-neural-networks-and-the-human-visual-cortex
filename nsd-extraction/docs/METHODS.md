# Methods

The [usage guide](../README.md) contains runnable commands and output paths;
[results](RESULTS.md) contains the reported scores; [validation](VALIDATION.md)
covers extraction checks. Selection provenance and NSD-specific decisions are
recorded in [Decisions](DECISIONS.md).

## NSD extraction and stimulus alignment

The `prf-visualrois` V1v+V1d mask is applied in each participant's own
`func1pt8mm` grid; voxel correspondence between participants is not assumed.
Processed `betas_fithrf_GLMdenoise_RR` int16 estimates are divided by 300
to obtain percent signal change. The three presentations of an image are
averaged by default, while the unaggregated trials and voxel ordering are
retained for audit. See [NSD conventions](DECISIONS.md#nsd-conventions-checklist)
and [output semantics](DECISIONS.md#output-semantics).

Sequential gzip decoding of compressed prefixes retries an underestimated
prefix with more bytes. See the [Limitations](../../README.md#limitations)
for the scope of the ROI and validation checks.

The NSD `nsd_stimuli.hdf5` `imgBrick` is a contiguous uncompressed RGB array.
HTTP byte ranges fetch only requested 1-based `nsdId - 1` positions, without
downloading the full archive. Lossless PNGs and a source manifest are checked
against `image_ids.npy`, `image_metadata.csv`, and the published fMRI matrix.
The same image-ID order is used for model and V1 RDMs.

## VGG16 features and pooling

The reported model uses pretrained torchvision VGG16 `IMAGENET1K_V1` weights
and their official input transform. The checkpoint is verified before use;
random initialization is used only for the labeled negative control. For
these weights, the transform resizes the shorter image edge to 256 pixels,
then takes a 224-by-224 center crop before normalization. Pretrained and
untrained VGG16 therefore see the center crop, while the grayscale pixel
and Gabor-energy controls use the full uncropped image (resized for the pixel
baseline). Their scores do not compare identical image coverage. The saved
model results and figures reflect this center-crop pipeline; switching to
full-image model preprocessing requires re-running the real-data analyses,
controls and figures rather than reinterpreting the published scores.
For each of the 13 convolution stages, take the post-ReLU activation,
adaptively average its spatial axes onto a 7×7 grid, and flatten to an
images × features matrix. Pool-size alternatives write to separate
directories; reuse of cached features requires matching ordered image IDs,
source, pool size, and checkpoint hash. Model-side controls may reuse RDMs
only when their image sequence and configuration agree.

## RDMs and layer ranking

For either model features or V1 voxel responses, dissimilarity between two
image patterns is `1 − Pearson correlation` across feature or voxel
dimensions. An RDM is square, symmetric, and has a zero diagonal.
Spearman correlation between the unique upper-triangular entries of each
model RDM and the V1 RDM ranks layers. See
[Limitations](../../README.md#limitations) for the sampling unit.

The development set is `special100`. The original `holdout25` was sampled
from `shared1000 − special100` using IDs alone; it was frozen after the
development layer was known. The first-30-session sets were defined after
the original holdout results were known. `holdout25_first30` draws from
eligible images excluding both development and original holdout IDs, without
looking at fMRI or RSA scores for those images; `holdout14_first30` is the
availability-matched portion of the old holdout. Exact seeds, exclusions,
provenance and freeze ordering are in
[the decision log](DECISIONS.md#holdout-freeze-chronology).

For single-subject cross-stimulus generalization the development-winning
layer is frozen before scoring a disjoint holdout RDM. The command rejects
overlapping IDs, different pooling/stimulus sources/checkpoint hashes, and
invalid saved summaries. For cross-subject leave-one-subject-out (LOSO)
selection, each fold chooses the layer with the highest *mean* development
Spearman score among the other participants, then scores that layer on the
held-out participant. Cross-stimulus LOSO changes only the scoring images.
Held-out scores do not participate in selection. Per-subject ROI and beta
caches remain separate.

## Uncertainty, controls and ceilings

Image-level percentile bootstrap intervals use 2,000 draws and resample
*images*, excluding duplicate self-pairs after resampling. The paired
top-two image bootstrap uses shared resamples for both layers; the
cross-subject paired comparison takes per-participant layer differences,
bootstraps participants and also reports an exact two-sided sign test.
See [Limitations](../../README.md#limitations) for the scope of these intervals.

Controls use the same RDM metric: randomly initialized VGG16 with seeds
0, 1 and 2 and the same preprocessing and spatial pooling; flattened
grayscale 64×64 pixels;
and quadrature Gabor energy with four orientations and three wavelengths
(4, 8, 16 pixels), pooled onto the baseline grid. A label-permutation null
permutes V1 RDM rows and columns together for 10,000 draws with seed
`20261212`. One-sided per-layer p-values use
`(1 + exceedances) / (1 + draws)`; a max-across-layers
statistic controls the family-wise error rate. See
[Limitations](../../README.md#limitations) for the null assumption and controls.

The across-subject V1 ceiling average-rank transforms each participant's
upper-triangular V1 RDM. The lower bound correlates each person's ranks with
the mean of the *other* participants; the upper bound includes that person
in the mean. A separate single-subject Spearman-Brown extrapolation compares
equal-length single-presentation RDMs. See
[Limitations](../../README.md#limitations) for their interpretation.

## References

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
This repository redistributes no raw NSD data or stimulus images.
