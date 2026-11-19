"""End-to-end output writing on a small synthetic dataset.

These tests execute the real output functions - not a reimplementation - with
4 images x 3 repetitions across several sessions and known voxel values, then
read every saved file back and check that arrays and metadata agree row by row.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nsd_extract.aggregate import aggregate_repetitions
from nsd_extract.config import Config
from nsd_extract.pipeline import FINAL_DATASETS, _finish
from nsd_extract.validate import Report

IDS = [11, 22, 33, 44]
# Every image is shown in three different sessions.
SESSIONS = [[2, 5, 9], [3, 6, 10], [4, 7, 11], [1, 8, 12]]
N_VOX = 5


@pytest.fixture
def cfg(tmp_path) -> Config:
    config = Config(project_root=tmp_path / "project")
    config.ensure_dirs()
    return config


def _trials(session_filter=None) -> pd.DataFrame:
    rows = []
    for i, nsd_id in enumerate(IDS):
        for rep, session in enumerate(SESSIONS[i]):
            rows.append({
                "image_index": i,
                "nsd_id": nsd_id,
                "rep_index": rep,
                "flat_trial": i * 3 + rep,
                "session": session,
                "trial_in_session": 100 + rep,
            })
    frame = pd.DataFrame(rows)
    if session_filter is not None:
        frame = frame[frame["session"].isin(session_filter)].reset_index(drop=True)
    return frame


def _trial_data(trials: pd.DataFrame) -> np.ndarray:
    values = np.empty((len(trials), N_VOX), dtype=np.float32)
    for row, rec in trials.iterrows():
        values[row] = rec["nsd_id"] / 10.0 + rec["rep_index"] + np.arange(N_VOX)
    return values


def _mask_and_atlas():
    mask = np.zeros((2, 2, 3), dtype=bool)
    mask.flat[:N_VOX] = True
    atlas = np.zeros(mask.shape, dtype=np.int16)
    atlas.flat[:N_VOX] = 1
    atlas.flat[0] = 2
    return mask, atlas, np.argwhere(mask)


def _run(cfg, trials, trial_data, matrix, rep_sd, stim_info, only_session=None,
         method="mean", network_check=False, raw=None):
    mask, atlas, vox = _mask_and_atlas()
    if raw is None:
        raw = np.zeros_like(trial_data, dtype=np.int16)  # unused when offline
    report = Report()
    payload = _finish(
        cfg, report, trials, trial_data, matrix, rep_sd, raw, mask, vox,
        only_session, method, network_check, stim_info, atlas,
    )
    return payload


def test_full_run_outputs_are_row_aligned(cfg, stim_info):
    trials = _trials()
    trial_data = _trial_data(trials)
    matrix, rep_sd, _ = aggregate_repetitions(
        trial_data, trials.reset_index(drop=True), n_images=len(IDS)
    )
    payload = _run(cfg, trials, trial_data, matrix, rep_sd, stim_info)

    assert payload["outputs"]["published"] is True
    assert payload["summary"]["fail"] == 0

    saved = np.load(cfg.fmri_v1_npy)
    assert saved.shape == (len(IDS), N_VOX)
    np.testing.assert_allclose(saved, matrix)

    ids = np.load(cfg.image_ids_npy)
    assert ids.shape == (len(IDS),)          # image-level, not 12 trials
    assert ids.tolist() == IDS

    assert np.load(cfg.trial_responses_npy).shape == (len(trials), N_VOX)
    np.testing.assert_allclose(np.load(cfg.trial_responses_npy), trial_data)

    manifest = pd.read_csv(cfg.trial_manifest_csv)
    assert len(manifest) == len(trials)
    assert manifest["row_index"].tolist() == list(range(len(trials)))
    assert manifest["nsd_id"].tolist() == trials["nsd_id"].tolist()
    assert manifest["session"].tolist() == trials["session"].tolist()
    assert manifest["trial_in_session"].tolist() == trials["trial_in_session"].tolist()

    meta = pd.read_csv(cfg.image_metadata_csv)
    assert len(meta) == len(IDS)
    assert meta["nsd_id"].tolist() == IDS
    assert meta["image_index"].tolist() == list(range(len(IDS)))
    assert (meta["n_reps"] == 3).all()

    # A spot check that row i really is the mean of image i's three trials.
    np.testing.assert_allclose(saved[1], trial_data[3:6].mean(axis=0))

    report = json.loads(cfg.validation_report_json.read_text())
    assert report["published"] is True


def test_restricted_run_keeps_trial_rows(cfg, stim_info):
    trials = _trials(session_filter=[2, 3])
    trial_data = _trial_data(trials)
    payload = _run(cfg, trials, trial_data, trial_data, None, stim_info, only_session=2)

    assert payload["outputs"]["published"] is True
    assert payload["outputs"]["only_session"] == 2
    saved = np.load(cfg.fmri_v1_npy)
    assert saved.shape == (len(trials), N_VOX)
    assert np.load(cfg.image_ids_npy).tolist() == trials["nsd_id"].tolist()
    assert np.load(cfg.trial_responses_npy).shape == (len(trials), N_VOX)
    meta = pd.read_csv(cfg.image_metadata_csv)
    assert len(meta) == trials["nsd_id"].nunique()


def test_full_run_method_none_keeps_trial_rows(cfg, stim_info):
    """``--method none`` must still publish one id per trial, not per image."""
    trials = _trials()
    trial_data = _trial_data(trials)
    payload = _run(cfg, trials, trial_data, trial_data, None, stim_info,
                   method="none")

    assert payload["outputs"]["published"] is True
    assert payload["outputs"]["aggregation"] == "none"
    assert np.load(cfg.image_ids_npy).tolist() == trials["nsd_id"].tolist()
    assert np.load(cfg.fmri_v1_npy).shape == (len(trials), N_VOX)
    np.testing.assert_allclose(np.load(cfg.trial_responses_npy), trial_data)
    assert len(pd.read_csv(cfg.image_metadata_csv)) == len(IDS)
    assert payload["summary"]["fail"] == 0


def saved_checks(payload) -> list[dict]:
    """Return check records from the payload's companion report file."""
    report = json.loads(Path(payload["outputs"]["validation_report_json"]).read_text())
    return report["checks"]


def test_scientific_check_failure_withholds_the_dataset(cfg, stim_info, monkeypatch):
    """An HDF5/NIfTI mismatch must never look like a valid final dataset."""
    trials = _trials()
    trial_data = _trial_data(trials)
    matrix, rep_sd, _ = aggregate_repetitions(
        trial_data, trials.reset_index(drop=True), n_images=len(IDS)
    )
    raw = np.ones_like(trial_data, dtype=np.int16)
    monkeypatch.setattr(
        "nsd_extract.betas.read_hdf5_voxels",
        lambda *args, **kwargs: np.full(6, 999, dtype=np.int16),
    )
    payload = _run(cfg, trials, trial_data, matrix, rep_sd, stim_info,
                   network_check=True, raw=raw)

    assert payload["outputs"]["published"] is False
    assert any(c["status"] == "fail" and "HDF5" in c["name"]
               for c in saved_checks(payload))
    for name in FINAL_DATASETS:
        assert not (cfg.processed_dir / name).exists(), f"{name} must not be published"
    assert cfg.publication_blocked_txt.exists()


def test_rep_sd_removed_when_switching_to_method_none(cfg, stim_info):
    """Averaged rep_sd.npy from a previous run must not survive a trial-level run."""
    trials = _trials()
    trial_data = _trial_data(trials)
    matrix, rep_sd, _ = aggregate_repetitions(
        trial_data, trials.reset_index(drop=True), n_images=len(IDS)
    )

    first = _run(cfg, trials, trial_data, matrix, rep_sd, stim_info, method="mean")
    assert first["outputs"]["published"] is True
    assert (cfg.processed_dir / "rep_sd.npy").exists()

    second = _run(cfg, trials, trial_data, trial_data, None, stim_info, method="none")
    assert second["outputs"]["published"] is True
    assert second["outputs"]["aggregation"] == "none"
    assert np.load(cfg.image_ids_npy).tolist() == trials["nsd_id"].tolist()
    assert np.load(cfg.fmri_v1_npy).shape == (len(trials), N_VOX)
    assert not (cfg.processed_dir / "rep_sd.npy").exists(), \
        "stale averaged rep_sd.npy must not remain for a trial-level run"


def test_failed_check_withholds_the_dataset(cfg, stim_info):
    trials = _trials()
    trial_data = _trial_data(trials)
    matrix, rep_sd, _ = aggregate_repetitions(
        trial_data, trials.reset_index(drop=True), n_images=len(IDS)
    )
    # Simulate the historical bug: a 100-row matrix written beside 300 ids.
    broken = matrix[:2]
    cfg.fmri_v1_npy.write_bytes(b"stale dataset from an earlier run")

    payload = _run(cfg, trials, trial_data, broken, rep_sd, stim_info)

    assert payload["outputs"]["published"] is False
    assert payload["summary"]["fail"] >= 1
    assert cfg.publication_blocked_txt.exists()
    assert "essential checks failed" in cfg.publication_blocked_txt.read_text()
    for name in FINAL_DATASETS:
        assert not (cfg.processed_dir / name).exists(), f"{name} must not be published"
