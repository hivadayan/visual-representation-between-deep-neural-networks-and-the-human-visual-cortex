"""Trial mapping: sessions, repetitions, 0/1-based ids, CSV agreement."""

from __future__ import annotations

import numpy as np
import pytest

from nsd_extract.design import (
    build_trial_table,
    check_rep_counts,
    crosscheck_against_stim_info,
    image_metadata_frame,
)
from nsd_extract.metadata import MetadataError


def test_session_and_trial_arithmetic(design):
    table = build_trial_table(design, 1)
    frame = table.frame
    assert len(frame) == 30_000
    assert frame["session"].iloc[0] == 1
    assert frame["session"].iloc[749] == 1
    assert frame["session"].iloc[750] == 2
    assert frame["trial_in_session"].iloc[750] == 0
    assert frame["session"].max() == 40
    assert (frame["nsd_index0"] == frame["nsd_id"] - 1).all()


def test_ids_come_from_subjectim_via_masterordering(design):
    frame = build_trial_table(design, 1).frame
    expected = design.subjectim[0, design.masterordering - 1]
    assert np.array_equal(frame["nsd_id"].to_numpy(), expected)


def test_every_image_appears_three_times(design):
    frame = build_trial_table(design, 1).frame
    check_rep_counts(frame, n_images=10_000, n_reps=3)
    with pytest.raises(MetadataError):
        check_rep_counts(frame.iloc[:-1], n_images=10_000, n_reps=3)


def test_subset_ordering(design):
    table = build_trial_table(design, 1)
    ids = np.array([50, 10, 30])
    sub = table.for_images(ids)
    assert list(sub["image_index"]) == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert list(sub["nsd_id"].unique()) == [50, 10, 30]
    assert list(sub["rep_index"]) == [0, 1, 2] * 3


def test_csv_crosscheck_accepts_matching_trials(design, stim_info):
    table = build_trial_table(design, 1)
    ids = np.array([1, 2, 3])
    result = crosscheck_against_stim_info(table.frame, stim_info, 1, ids)
    assert result == {"images_checked": 3, "mismatches": 0}


def test_csv_crosscheck_detects_off_by_one(design, stim_info):
    table = build_trial_table(design, 1)
    broken = stim_info.copy()
    broken.loc[2, "subject1_rep0"] += 1
    with pytest.raises(MetadataError, match="disagrees"):
        crosscheck_against_stim_info(table.frame, broken, 1, np.array([1, 2, 3]))


def test_image_metadata_row_order(design, stim_info):
    table = build_trial_table(design, 1)
    ids = np.array([7, 5, 9])
    meta = image_metadata_frame(table.for_images(ids), stim_info, ids)
    assert list(meta["nsd_id"]) == [7, 5, 9]
    assert list(meta["image_index"]) == [0, 1, 2]
    assert (meta["n_reps"] == 3).all()
