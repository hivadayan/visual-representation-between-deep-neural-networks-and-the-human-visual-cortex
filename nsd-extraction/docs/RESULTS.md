# RSA results

This is the single narrative location for the reported RSA scores and result
tables. Machine-readable values and figures are indexed in
[`../../results/README.md`](../../results/README.md). For evaluation rules see
[Methods](METHODS.md); for extraction checks see [Validation](VALIDATION.md).

| Role | Analysis | Images | Subjects | Own best | Selected folds | Mean held-out ρ | Subject range | Intervals excluding zero |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Primary | `holdout25_first30` LOSO × cross-stimulus | 25 | 8 | 4/8 | 8/8 | 0.2143 | 0.0862–0.4365 | 2/8 |
| Development | `special100` LOSO | 100 | 8 | 7/8 | 8/8 | 0.2821 | 0.2094–0.3535 | 8/8 |
| Sensitivity | `holdout25` LOSO × cross-stimulus | 25 | 4 | 3/4 | 4/4 | 0.3937 | 0.2239–0.5196 | 3/4 |
| Sensitivity | `holdout14_first30` LOSO × cross-stimulus | 14 | 8 | 3/8 | 8/8 | 0.4267 | −0.0342–0.7050 | 4/8 |

## Primary: `holdout25_first30`

Eight-subject leave-one-subject-out (LOSO) × cross-stimulus evaluation on a new,
shared image set. Each fold selects a layer from the other subjects'
`special100` scores and tests it on the held-out participant's new images.
`conv2_1` was selected in every fold, but was the subject's own holdout best in
only 4/8. Mean held-out Spearman ρ = 0.2143 (range 0.0862–0.4365);
only 2/8 image-bootstrap intervals exclude zero.

| Subject | Selected | Holdout ρ | 95% image bootstrap | Own holdout best |
|---|---|---:|---|---|
| 01 | `conv2_1` | 0.4365 | 0.1690 – 0.6458 | `conv2_1` |
| 02 | `conv2_1` | 0.3019 | 0.0281 – 0.5476 | `conv3_1` |
| 03 | `conv2_1` | 0.2345 | −0.0440 – 0.4814 | `conv2_1` |
| 04 | `conv2_1` | 0.1891 | −0.0703 – 0.4602 | `conv1_1` |
| 05 | `conv2_1` | 0.0862 | −0.1691 – 0.3617 | `conv2_1` |
| 06 | `conv2_1` | 0.1119 | −0.1767 – 0.4080 | `conv3_2` |
| 07 | `conv2_1` | 0.2031 | −0.0511 – 0.4646 | `conv2_2` |
| 08 | `conv2_1` | 0.1512 | −0.0875 – 0.4274 | `conv2_1` |

Across-subject V1 ceiling (lower–upper, ranked RDMs): 0.590–0.698.
The mean model score reaches 36.3% of the lower bound. Subject 01's
fixed development winner was also its diagnostic holdout best. The set was
selected without fMRI or RSA scores. See the
[freeze chronology](DECISIONS.md#holdout-freeze-chronology) and
[Limitations](../../README.md#limitations).

The [primary holdout score figure](../../results/subj01_holdout25_first30_v1/rsa_vgg16/figures/rsa_scores_by_layer.png)
shows subject 01's layer scores and that subject's own across-subject V1
ceiling bounds as a gray band on these same 25 images (rather than the
eight-subject mean bounds). The [development score figure](../../results/subj01_special100_v1/rsa_vgg16/figures/rsa_scores_by_layer.png)
uses the corresponding subject-01 bounds for the 100-image set.

## Development: `special100`

On the shared development images, `conv2_1` was each subject's own best in
7/8 folds and LOSO selected it in every fold. Mean held-out ρ = 0.2821
(range 0.2094–0.3535); all per-subject image-bootstrap intervals exclude
zero. Subject 07 preferred `conv3_1` individually.

| Subject | V1 voxels | Own best layer | Selected layer | Held-out ρ | 95% image bootstrap |
|---|---:|---|---|---:|---|
| 01 | 1,350 | `conv2_1` | `conv2_1` | 0.3535 | 0.2329 – 0.4723 |
| 02 | 1,102 | `conv2_1` | `conv2_1` | 0.3392 | 0.1880 – 0.4634 |
| 03 | 1,254 | `conv2_1` | `conv2_1` | 0.2958 | 0.1654 – 0.4180 |
| 04 | 877 | `conv2_1` | `conv2_1` | 0.3069 | 0.1546 – 0.4401 |
| 05 | 1,113 | `conv2_1` | `conv2_1` | 0.2267 | 0.0971 – 0.3533 |
| 06 | 1,127 | `conv2_1` | `conv2_1` | 0.2094 | 0.0797 – 0.3271 |
| 07 | 1,142 | `conv3_1` | `conv2_1` | 0.3082 | 0.1772 – 0.4293 |
| 08 | 1,074 | `conv2_1` | `conv2_1` | 0.2174 | 0.0803 – 0.3438 |

In the paired subject comparison `conv2_1` beat `conv3_1` in 7/8 subjects:
mean Δρ = 0.0236, subject-bootstrap interval 0.0070–0.0368, exact
two-sided sign-test p = 0.0703. The V1 ceiling is 0.631–0.728 and
the mean model score is 44.7% of its lower bound. For interval scope see
[Limitations](../../README.md#limitations).

### Subject 01 layer scores

Pretrained VGG16 on the baseline spatial grid:

| Layer | Spearman ρ | Layer | Spearman ρ |
|---|---:|---|---:|
| `conv1_1` | 0.186 | `conv3_3` | 0.108 |
| `conv1_2` | 0.100 | `conv4_1` | 0.149 |
| `conv2_1` | 0.354 | `conv4_2` | 0.086 |
| `conv2_2` | 0.217 | `conv4_3` | 0.050 |
| `conv3_1` | 0.307 | `conv5_1` | 0.051 |
| `conv3_2` | 0.215 | `conv5_2` | 0.012 |
| | | `conv5_3` | 0.026 |

The paired image-bootstrap interval for the top-two difference is
−0.032–0.120 and includes zero.

## Sensitivity

### Original `holdout25`: four complete subjects

Only four participants have all the required public beta sessions. The frozen
development selection is scored on each participant's holdout RDM. The selected
layer matched the subject's own holdout best in 3/4 folds. Mean holdout ρ =
0.3937; one interval includes zero. This reuses the original holdout,
not a fresh sample for the other subjects.

| Subject | Selected | Holdout ρ | 95% image bootstrap | Own holdout best |
|---|---|---:|---|---|
| 01 | `conv2_1` | 0.4350 | 0.2049 – 0.6109 | `conv2_1` |
| 02 | `conv2_1` | 0.5196 | 0.2538 – 0.6718 | `conv2_1` |
| 05 | `conv2_1` | 0.2239 | −0.0232 – 0.4473 | `conv1_1` |
| 07 | `conv2_1` | 0.3966 | 0.1304 – 0.6043 | `conv2_1` |

Subject 01's original-holdout diagnostic used the fixed development winner;
see [Limitations](../../README.md#limitations) for interval scope.

### Availability-matched `holdout14_first30`

This is the subset of the original holdout available within the first thirty
sessions of every participant, not a new random sample. Mean holdout ρ =
0.4267; the selected layer matched each subject's diagnostic best in
3/8 folds and 4/8 intervals exclude zero. The smaller image set gives wide
intervals; this does not supersede the primary analysis.

| Subject | Selected | Holdout ρ | 95% image bootstrap | Own holdout best |
|---|---|---:|---|---|
| 01 | `conv2_1` | 0.4835 | 0.0282 – 0.7317 | `conv1_1` |
| 02 | `conv2_1` | 0.5004 | 0.0713 – 0.7611 | `conv1_1` |
| 03 | `conv2_1` | 0.4766 | −0.0023 – 0.7796 | `conv1_1` |
| 04 | `conv2_1` | 0.7050 | 0.3297 – 0.8301 | `conv2_1` |
| 05 | `conv2_1` | 0.2367 | −0.1542 – 0.5511 | `conv3_3` |
| 06 | `conv2_1` | 0.4295 | −0.0419 – 0.7346 | `conv2_1` |
| 07 | `conv2_1` | 0.6163 | 0.2152 – 0.8125 | `conv2_1` |
| 08 | `conv2_1` | −0.0342 | −0.2920 – 0.3370 | `conv2_2` |

### Spatial pooling (subject 01, development images)

| Adaptive grid | Highest layer (ρ) | Second layer (ρ) | Output directory |
|---|---|---|---|
| 1×1 | `conv2_1` (0.224) | `conv3_1` (0.197) | `rsa_vgg16_pool1/` |
| 7×7 | `conv2_1` (0.354) | `conv3_1` (0.307) | `rsa_vgg16/` |
| 14×14 | `conv2_1` (0.345) | `conv3_1` (0.301) | `rsa_vgg16_pool14/` |

The ordering survives these grids but the magnitudes change.

### Controls and label permutation (`special100`)

| Subject-01 analysis | Spearman ρ |
|---|---:|
| Grayscale pixel baseline | 0.034 |
| Gabor energy baseline | 0.157 |
| Untrained VGG16, three-seed layer means (range across layers) | 0.122–0.286 |
| Untrained `conv2_1`, mean (min–max across seeds) | 0.219 (0.187–0.239) |

On `special100`, untrained VGG16 matches or exceeds pretrained VGG16 in 10 of
13 layers for subject 01 (all except `conv1_1`, `conv2_1` and `conv3_1`).
Untrained `conv4_1` reaches 0.286 for subject 01 and 0.241 averaged across
eight subjects, approaching pretrained `conv2_1` (0.354 / 0.282,
respectively). These comparisons use layer means across three untrained
seeds; see [Limitations](../../README.md#limitations) for the different
image coverage of VGG16 and low-level controls. The label-permutation test
gave raw and max-statistic family-wise p = 0.0001 for `conv2_1`; six layers passed
the adjusted threshold: `conv1_1`, `conv2_1`, `conv2_2`, `conv3_1`,
`conv3_2` and `conv4_1`. Across subjects, mean pixel ρ =
0.021 (range −0.010–0.040), mean Gabor ρ = 0.129
(0.018–0.200), mean untrained-layer ρ = 0.100–0.241
(`conv2_1`: 0.199), and
family-wise p ranged 0.0001–0.0017. See
[Limitations](../../README.md#limitations) for control interpretation.

### Secondary single-subject reliability heuristic

The three equal-length single-presentation RDM comparisons were 0.273,
0.253, and 0.226 (mean 0.251). Spearman–Brown extrapolation for
three repetitions gives reliability ≈ 0.501, hence a conditional
model-correlation ceiling ≈ 0.708. See
[Limitations](../../README.md#limitations) for assumptions.
