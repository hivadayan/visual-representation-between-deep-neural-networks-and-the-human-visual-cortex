"""Repetition combination."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nsd_extract.aggregate import aggregate_repetitions


def _frame(counts=(3, 3)) -> pd.DataFrame:
    rows = []
    for image, n in enumerate(counts):
        for rep in range(n):
            rows.append({"image_index": image, "rep_index": rep})
    return pd.DataFrame(rows)


def test_mean_and_sd_across_repetitions():
    trials = np.array([[1, 2], [3, 4], [5, 6], [10, 20], [10, 20], [10, 20]], dtype=np.float32)
    agg, sd, counts = aggregate_repetitions(trials, _frame(), n_images=2)
    np.testing.assert_allclose(agg, [[3, 4], [10, 20]])
    np.testing.assert_allclose(sd[0], [np.std([1, 3, 5]), np.std([2, 4, 6])])
    assert counts.tolist() == [3, 3]
    assert agg.dtype == np.float32


def test_median():
    trials = np.array([[1], [2], [100], [5], [5], [5]], dtype=np.float32)
    agg, _, _ = aggregate_repetitions(trials, _frame(), n_images=2, method="median")
    np.testing.assert_allclose(agg, [[2], [5]])


def test_none_returns_trials_unchanged():
    trials = np.arange(12, dtype=np.float32).reshape(6, 2)
    agg, sd, _ = aggregate_repetitions(trials, _frame(), n_images=2, method="none")
    np.testing.assert_array_equal(agg, trials)
    np.testing.assert_array_equal(sd, np.zeros_like(trials))


def test_uneven_counts_rejected():
    with pytest.raises(ValueError, match="uneven"):
        aggregate_repetitions(np.zeros((4, 2)), _frame((3, 1)), n_images=2)


def test_wrong_image_count_rejected():
    with pytest.raises(ValueError, match="expected 3 images"):
        aggregate_repetitions(np.zeros((6, 2)), _frame(), n_images=3)


def test_row_count_mismatch_rejected():
    with pytest.raises(ValueError, match="rows"):
        aggregate_repetitions(np.zeros((5, 2)), _frame(), n_images=2)
