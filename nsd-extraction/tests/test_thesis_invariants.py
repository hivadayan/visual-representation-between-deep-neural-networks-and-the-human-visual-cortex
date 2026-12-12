"""Thesis invariants for the NSD special100 / subj01 / V1 RSA pipeline.

These tests check the properties the analysis depends on, using the real
project modules and the synthetic design fixtures. They never contact the
network and never claim real-data measurements: shapes such as
``100 x 1350`` are exercised as structural contracts of the pipeline, not as
evidence that a particular subject's data has been downloaded.

Covered invariants
------------------
* alignment   - trial rows follow the design and the stimulus CSV exactly
* repetition  - 300 trials collapse to 100 images by arithmetic mean
* rdm         - representational dissimilarity matrices are valid metrics
* leakage     - no trial or metadata from one image leaks into another row
* determinism - identical inputs produce bit-identical outputs
"""

from __future__ import annotations

import numpy as np
import pytest

from nsd_extract.aggregate import aggregate_repetitions
from nsd_extract.design import (
    build_trial_table,
    crosscheck_against_stim_info,
    image_metadata_frame,
)
from nsd_extract.extract import grid_signature

TRIALS_PER_SESSION = 750
N_IMAGES = 100
N_VOXELS = 1350  # structural shape of the V1 special100 matrix


def _trial_frame(ids, n_reps: int = 3):
    rows = []
    for image_index, nsd_id in enumerate(ids):
        for rep in range(n_reps):
            rows.append({"image_index": image_index, "rep_index": rep,
                         "nsd_id": nsd_id})
    import pandas as pd

    return pd.DataFrame(rows)


def _correlation_rdm(features: np.ndarray) -> np.ndarray:
    """1 - Pearson correlation, the RDM used for the RSA read-out."""
    x = np.asarray(features, dtype=np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    rdm = 1.0 - unit @ unit.T
    np.fill_diagonal(rdm, 0.0)
    return rdm


# --------------------------------------------------------------------------- #
# Alignment
# --------------------------------------------------------------------------- #
def test_trial_order_alignment_follows_design_and_stim_info(design, stim_info):
    """Rows must be ordered by image, then repetition, with exact trial ids."""
    table = build_trial_table(design, 1)
    ids = np.array([5, 1, 100, 42], dtype=np.int64)
    trials = table.for_images(ids)

    assert len(trials) == len(ids) * 3
    assert trials["image_index"].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert trials["rep_index"].tolist() == [0, 1, 2] * len(ids)
    assert trials["nsd_id"].tolist() == [5, 5, 5, 1, 1, 1, 100, 100, 100, 42, 42, 42]

    # Each row's flat trial must decode to the same image through the design,
    # and the session/volume arithmetic must be self-consistent.
    flat_ids = design.image_ids_for_subject(1)
    for _, row in trials.iterrows():
        flat = int(row["flat_trial"])
        assert flat_ids[flat] == int(row["nsd_id"])
        assert int(row["session"]) == flat // TRIALS_PER_SESSION + 1
        assert int(row["trial_in_session"]) == flat % TRIALS_PER_SESSION

    # Independent evidence: the stimulus CSV lists the same flat trials.
    result = crosscheck_against_stim_info(table.frame, stim_info, 1, ids)
    assert result == {"images_checked": len(ids), "mismatches": 0}


def test_special100_selection_keeps_design_row_order(design):
    """The 100 special images must keep the requested order, 3 rows each."""
    ids = np.arange(1, N_IMAGES + 1, dtype=np.int64)
    trials = build_trial_table(design, 1).for_images(ids)

    assert len(trials) == 300
    assert trials["nsd_id"].to_numpy().reshape(N_IMAGES, 3).tolist() == \
        [[int(v)] * 3 for v in ids]
    assert trials["image_index"].to_numpy().reshape(N_IMAGES, 3).tolist() == \
        [[i] * 3 for i in range(N_IMAGES)]
    assert trials["rep_index"].to_numpy().reshape(N_IMAGES, 3).tolist() == \
        [[0, 1, 2]] * N_IMAGES


# --------------------------------------------------------------------------- #
# Repetition averaging
# --------------------------------------------------------------------------- #
def test_repetition_averaging_collapses_300_trials_to_100_images(design):
    """300 fMRI trials -> 100 images; each row is the exact mean of its 3 reps."""
    ids = np.arange(1, N_IMAGES + 1, dtype=np.int64)
    trials = build_trial_table(design, 1).for_images(ids).reset_index(drop=True)
    assert len(trials) == 300

    # Row value equals its image index in every voxel, so the expected mean of
    # image i is exactly i and the across-repetition SD must be zero.
    values = np.repeat(np.arange(N_IMAGES, dtype=np.float32), 3)[:, None]
    values = np.repeat(values, N_VOXELS, axis=1)

    agg, sd, counts = aggregate_repetitions(values, trials, n_images=N_IMAGES)
    assert agg.shape == (N_IMAGES, N_VOXELS)
    assert agg.dtype == np.float32
    np.testing.assert_array_equal(agg[:, 0], np.arange(N_IMAGES, dtype=np.float32))
    assert np.all(sd == 0)
    assert counts.tolist() == [3] * N_IMAGES


def test_repetition_averaging_is_permutation_invariant():
    """Shuffling the 3 repetitions of each image must not change the mean."""
    rng = np.random.default_rng(7)
    ids = np.arange(10, 20)
    trials = _trial_frame(ids)
    data = rng.normal(size=(len(trials), 6)).astype(np.float32)

    agg, sd, _ = aggregate_repetitions(data, trials, n_images=len(ids))

    expected = data.reshape(len(ids), 3, 6).mean(axis=1)
    expected_sd = data.reshape(len(ids), 3, 6).std(axis=1)
    np.testing.assert_allclose(agg, expected, rtol=0, atol=1e-6)
    np.testing.assert_allclose(sd, expected_sd, rtol=0, atol=1e-6)

    # Permute rows within each image (same trials, different storage order).
    order = np.concatenate([np.array([i * 3 + 2, i * 3, i * 3 + 1])
                            for i in range(len(ids))])
    permuted = data[order]
    agg_perm, _, _ = aggregate_repetitions(
        permuted, trials.iloc[order].reset_index(drop=True), n_images=len(ids)
    )
    np.testing.assert_allclose(agg_perm, agg, rtol=0, atol=1e-6)


# --------------------------------------------------------------------------- #
# RDM properties
# --------------------------------------------------------------------------- #
def test_rdm_is_symmetric_with_zero_diagonal_and_bounded():
    """A valid RDM is a symmetric, zero-diagonal, bounded dissimilarity matrix."""
    rng = np.random.default_rng(0)
    features = rng.normal(size=(N_IMAGES, 256)).astype(np.float32)
    features[1] = features[0]  # identical images must be at distance zero

    rdm = _correlation_rdm(features)

    assert rdm.shape == (N_IMAGES, N_IMAGES)
    np.testing.assert_allclose(np.diag(rdm), 0.0, atol=1e-12)
    np.testing.assert_allclose(rdm, rdm.T, atol=1e-12)
    assert np.all(rdm >= -1e-9)
    assert np.all(rdm <= 2.0 + 1e-9)
    assert rdm[0, 1] == pytest.approx(0.0, abs=1e-6)


def test_rdm_permutation_equivariance():
    """Permuting images must permute RDM rows and columns, not alter values."""
    rng = np.random.default_rng(3)
    features = rng.normal(size=(40, 128)).astype(np.float32)
    rdm = _correlation_rdm(features)
    perm = rng.permutation(len(features))

    np.testing.assert_allclose(
        _correlation_rdm(features[perm]), rdm[np.ix_(perm, perm)], atol=1e-12
    )


# --------------------------------------------------------------------------- #
# Leakage
# --------------------------------------------------------------------------- #
def test_no_cross_image_leakage_in_trials_metadata_or_averaging(design, stim_info):
    """Every trial, metadata field and averaged row must belong to one image."""
    ids = np.array([7, 3], dtype=np.int64)
    trials = build_trial_table(design, 1).for_images(ids)
    flat_ids = design.image_ids_for_subject(1)

    # 1) Trial rows: no image's flat trials appear under another image.
    for nsd_id in ids:
        sub = trials[trials["nsd_id"] == nsd_id]
        assert len(sub) == 3
        assert set(sub["image_index"]) == {int(np.where(ids == nsd_id)[0][0])}
        for flat in sub["flat_trial"]:
            assert flat_ids[int(flat)] == int(nsd_id)

    # 2) Metadata: each row lists only that image's own flat trials.
    meta = image_metadata_frame(trials, stim_info, ids)
    for row, nsd_id in enumerate(ids):
        listed = {int(v) for v in str(meta.loc[row, "flat_trials"]).split()}
        own = set(trials.loc[trials["nsd_id"] == nsd_id, "flat_trial"].astype(int))
        assert listed == own
        assert int(meta.loc[row, "n_reps"]) == len(own)

    # 3) Averaging: image values stay in their own output row.
    data = trials["nsd_id"].to_numpy(dtype=np.float32)[:, None] * np.ones(
        (1, 4), dtype=np.float32
    )
    agg, _, _ = aggregate_repetitions(
        data, trials.reset_index(drop=True), n_images=len(ids)
    )
    assert agg[:, 0].tolist() == ids.astype(np.float32).tolist()


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
def test_determinism_of_design_aggregation_and_rdm():
    """Repeated runs on identical inputs must be bit-identical."""
    rng_a = np.random.default_rng(11)
    rng_b = np.random.default_rng(11)
    ids = np.arange(1, 21)
    trials = _trial_frame(ids)
    data_a = rng_a.normal(size=(len(trials), 8)).astype(np.float32)
    data_b = rng_b.normal(size=(len(trials), 8)).astype(np.float32)
    np.testing.assert_array_equal(data_a, data_b)

    agg_a, sd_a, counts_a = aggregate_repetitions(data_a, trials, n_images=len(ids))
    agg_b, sd_b, counts_b = aggregate_repetitions(data_b, trials, n_images=len(ids))
    np.testing.assert_array_equal(agg_a, agg_b)
    np.testing.assert_array_equal(sd_a, sd_b)
    np.testing.assert_array_equal(counts_a, counts_b)

    np.testing.assert_array_equal(_correlation_rdm(agg_a), _correlation_rdm(agg_b))


def test_determinism_of_trial_table_and_grid_signature(design):
    """The trial table and cache grid signature must be reproducible."""
    first = build_trial_table(design, 1).frame
    second = build_trial_table(design, 1).frame
    assert first.equals(second)

    affine = np.array([[1.8, 0, 0, -72.0],
                       [0, 1.8, 0, -92.7],
                       [0, 0, 1.8, -73.8],
                       [0, 0, 0, 1.0]])
    assert grid_signature((81, 104, 83), affine) == \
        grid_signature((81, 104, 83), affine.copy())

    # A different grid must produce a different signature (cache invalidation).
    shifted = affine.copy()
    shifted[0, 3] += 1.8
    assert grid_signature((81, 104, 83), shifted) != \
        grid_signature((81, 104, 83), affine)
