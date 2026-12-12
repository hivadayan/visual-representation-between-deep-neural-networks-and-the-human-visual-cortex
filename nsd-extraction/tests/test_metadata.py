"""Metadata loaders: shapes, 0/1-based conventions and provenance checks."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest
import scipy.io as sio

from nsd_extract.config import N_IMAGES_TOTAL, N_TRIALS_TOTAL, Config
from nsd_extract.metadata import (
    MetadataError,
    load_all,
    load_expdesign,
    load_id_list,
    load_stim_info,
)


def _valid_design() -> dict[str, np.ndarray]:
    return {
        "subjectim": np.tile(np.arange(1, 10_001, dtype=np.int32), (8, 1)),
        "masterordering": np.tile(
            np.arange(1, 10_001, dtype=np.int32), 3
        ).reshape(1, N_TRIALS_TOTAL),
        "sharedix": np.arange(1, 1_001, dtype=np.int32).reshape(1, 1_000),
    }


@pytest.fixture(scope="module")
def design_mat(tmp_path_factory):
    path = tmp_path_factory.mktemp("metadata") / "nsd_expdesign.mat"
    sio.savemat(path, _valid_design())
    return path


@pytest.fixture(scope="module")
def stim_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("metadata") / "nsd_stim_info_merged.csv"
    frame = pd.DataFrame({"nsdId": np.arange(N_IMAGES_TOTAL, dtype=np.int64)})
    for subject in range(1, 9):
        for rep in range(3):
            # 0 means "image not shown to this subject"; the loader only
            # validates presence and ordering, not the trial values.
            frame[f"subject{subject}_rep{rep}"] = 0
    frame.to_csv(path, index=False)
    return path


def test_load_expdesign_normalises_shapes_and_conventions(design_mat):
    design = load_expdesign(design_mat)

    assert design.subjectim.shape == (8, 10_000)
    assert design.masterordering.shape == (N_TRIALS_TOTAL,)
    assert design.sharedix.shape == (1_000,)
    ids = design.image_ids_for_subject(1)
    assert ids.shape == (N_TRIALS_TOTAL,)
    # masterordering is 1-based, so the first trial uses slot 1.
    assert ids[0] == design.subjectim[0, design.masterordering[0] - 1]

    for bad in (0, 9):
        with pytest.raises(MetadataError, match="subject must be 1..8"):
            design.image_ids_for_subject(bad)


def test_load_expdesign_rejects_wrong_shapes(tmp_path):
    cases = {
        "subjectim shape": {"subjectim": np.ones((8, 9_999), dtype=np.int32)},
        "masterordering shape": {
            "masterordering": np.ones((1, 100), dtype=np.int32)
        },
        "sharedix shape": {"sharedix": np.ones((1, 10), dtype=np.int32)},
        "outside 1..73000": {
            "subjectim": np.zeros((8, 10_000), dtype=np.int32)
        },
        "masterordering values": {
            "masterordering": np.zeros((1, N_TRIALS_TOTAL), dtype=np.int32)
        },
    }
    for match, override in cases.items():
        payload = _valid_design()
        payload.update(override)
        path = tmp_path / f"{match.split()[0]}_{len(match)}.mat"
        sio.savemat(path, payload)
        with pytest.raises(MetadataError, match=match):
            load_expdesign(path)


def test_load_stim_info_indexes_by_zero_based_nsd_id(stim_csv):
    frame = load_stim_info(stim_csv)

    assert len(frame) == N_IMAGES_TOTAL
    assert frame.index[0] == 0
    assert frame.loc[5, "nsdId"] == 5
    assert frame.loc[0, "subject1_rep0"] == 0


def test_load_stim_info_rejects_bad_tables(tmp_path, stim_csv):
    missing = tmp_path / "missing.csv"
    pd.DataFrame({"image": [1, 2]}).to_csv(missing, index=False)
    with pytest.raises(MetadataError, match="nsdId column missing"):
        load_stim_info(missing)

    short = tmp_path / "short.csv"
    pd.DataFrame({"nsdId": [0, 1]}).to_csv(short, index=False)
    with pytest.raises(MetadataError, match="expected 73000"):
        load_stim_info(short)

    unsorted = tmp_path / "unsorted.csv"
    frame = pd.read_csv(stim_csv)
    frame.loc[[0, 1], "nsdId"] = [1, 0]
    frame.to_csv(unsorted, index=False)
    with pytest.raises(MetadataError, match="not ordered"):
        load_stim_info(unsorted)

    incomplete = tmp_path / "incomplete.csv"
    pd.read_csv(stim_csv).drop(columns=["subject8_rep2"]).to_csv(
        incomplete, index=False
    )
    with pytest.raises(MetadataError, match="missing rep columns"):
        load_stim_info(incomplete)


def test_load_id_list_requires_unique_in_range_ids(tmp_path):
    good = tmp_path / "ids.tsv"
    good.write_text("1\n2\n73000\n", encoding="utf-8")
    np.testing.assert_array_equal(load_id_list(good), [1, 2, 73_000])

    empty = tmp_path / "empty.tsv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(MetadataError, match="empty"):
        load_id_list(empty)

    zero = tmp_path / "zero.tsv"
    zero.write_text("0\n1\n", encoding="utf-8")
    with pytest.raises(MetadataError, match="outside 1..73000"):
        load_id_list(zero)

    duplicate = tmp_path / "duplicate.tsv"
    duplicate.write_text("7\n7\n", encoding="utf-8")
    with pytest.raises(MetadataError, match="duplicate"):
        load_id_list(duplicate)


def test_load_all_reads_the_configured_provenance_files(
    tmp_path, design_mat, stim_csv
):
    cfg = Config(project_root=tmp_path / "project")
    cfg.ensure_dirs()
    shutil.copy(design_mat, cfg.expdesign_mat)
    shutil.copy(stim_csv, cfg.stim_info_csv)
    cfg.special100_tsv.write_text("\n".join(str(i) for i in range(1, 101)),
                                  encoding="utf-8")
    cfg.shared1000_tsv.write_text("\n".join(str(i) for i in range(1, 1_001)),
                                  encoding="utf-8")

    design, stim_info, special, shared = load_all(cfg)
    assert design.masterordering.shape == (N_TRIALS_TOTAL,)
    assert len(stim_info) == N_IMAGES_TOTAL
    assert special.tolist() == list(range(1, 101))
    assert shared.tolist() == list(range(1, 1_001))
