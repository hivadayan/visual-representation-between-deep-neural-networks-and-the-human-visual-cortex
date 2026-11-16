"""ROI masks and spatial-grid validation."""

from __future__ import annotations

import numpy as np
import pytest

from nsd_extract.roi import (
    SpatialGridError,
    assert_same_grid,
    label_counts,
    roi_label_counts,
    roi_mask,
    voxel_indices,
)

AFFINE = np.array([[1.8, 0, 0, -72.0],
                   [0, 1.8, 0, -92.7],
                   [0, 0, 1.8, -73.8],
                   [0, 0, 0, 1.0]])


def test_v1_mask_selects_only_requested_labels():
    atlas = np.zeros((4, 3, 2))
    atlas[0, 0, 0] = 1
    atlas[1, 1, 1] = 2
    atlas[2, 2, 0] = 3
    atlas[3, 0, 1] = -1
    mask = roi_mask(atlas, (1, 2))
    assert mask.sum() == 2
    assert np.array_equal(voxel_indices(mask), [[0, 0, 0], [1, 1, 1]])


def test_mask_rejects_empty_label_set():
    atlas = np.zeros((3, 3, 3))
    with pytest.raises(ValueError):
        roi_mask(atlas, (1, 2))


def test_identical_grids_pass():
    assert_same_grid((81, 104, 83), AFFINE, (81, 104, 83), AFFINE.copy())


def test_shape_mismatch_is_rejected():
    with pytest.raises(SpatialGridError, match="shape"):
        assert_same_grid((81, 104, 83), AFFINE, (81, 104, 82), AFFINE)


def test_affine_mismatch_is_rejected():
    shifted = AFFINE.copy()
    shifted[0, 3] += 1.8
    with pytest.raises(SpatialGridError, match="affine"):
        assert_same_grid((81, 104, 83), AFFINE, (81, 104, 83), shifted)


def test_label_counts_ignore_background():
    atlas = np.array([[0, 1, 1], [-1, 2, 2]])
    assert label_counts(atlas) == {0: 1, 1: 2, 2: 2}


def test_roi_label_counts_reports_each_subregion():
    atlas = np.array([[0, 1, 1], [-1, 2, 2], [3, 3, 3]])
    assert roi_label_counts(atlas, (1, 2)) == {"label 1": 2, "label 2": 2}
    assert roi_label_counts(atlas, (1, 2, 3))["label 3"] == 3
    assert roi_label_counts(atlas, (1, 9))["label 9"] == 0
