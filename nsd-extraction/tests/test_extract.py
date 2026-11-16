"""Session extraction: volume selection, orientation, caching, trial ordering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nsd_extract.config import Config
from nsd_extract.extract import extract_session
from nsd_extract import pipeline


@pytest.fixture
def cfg(tmp_path):
    config = Config(project_root=tmp_path / "project")
    config.ensure_dirs()
    return config


def _mask() -> np.ndarray:
    mask = np.zeros((81, 104, 83), dtype=bool)
    mask[0, 0, 0] = True
    mask[5, 6, 7] = True
    mask[80, 103, 82] = True
    return mask


def _volumes(n: int = 12) -> np.ndarray:
    return np.random.default_rng(2).integers(-2000, 2000, (n, 81, 104, 83)).astype(np.int16)


def test_extracts_requested_volumes(cfg, range_server, nifti_gz, monkeypatch):
    vols = _volumes()
    url, set_payload, _ = range_server
    set_payload(nifti_gz(vols))
    monkeypatch.setattr(Config, "betas_nifti_url", lambda self, session: url)

    out = extract_session(cfg, 1, [3, 11], _mask(), verbose=False)
    assert out.shape == (2, 3)
    np.testing.assert_array_equal(out, vols[[3, 11]][:, _mask()])


def test_cache_is_reused_without_network(cfg, range_server, nifti_gz, monkeypatch):
    vols = _volumes()
    url, set_payload, set_mode = range_server
    set_payload(nifti_gz(vols))
    monkeypatch.setattr(Config, "betas_nifti_url", lambda self, session: url)

    first = extract_session(cfg, 1, [2, 5], _mask(), verbose=False)
    set_payload(b"")            # server now useless: cache must carry the run
    set_mode("ignore_range")
    second = extract_session(cfg, 1, [2, 5], _mask(), verbose=False)
    np.testing.assert_array_equal(first, second)


def test_different_volumes_invalidate_cache(cfg, range_server, nifti_gz, monkeypatch):
    vols = _volumes()
    url, set_payload, _ = range_server
    set_payload(nifti_gz(vols))
    monkeypatch.setattr(Config, "betas_nifti_url", lambda self, session: url)

    extract_session(cfg, 1, [1], _mask(), verbose=False)
    out = extract_session(cfg, 1, [4], _mask(), verbose=False)
    np.testing.assert_array_equal(out, vols[[4]][:, _mask()])


def test_trial_assembly_preserves_frame_order(monkeypatch):
    frame = pd.DataFrame({
        "image_index": [0, 0, 1, 1],
        "rep_index": [0, 1, 0, 1],
        "session": [2, 1, 1, 2],
        "trial_in_session": [10, 20, 30, 40],
    })
    seen = {}

    def fake_extract(cfg, session, volumes, mask, **kwargs):
        seen.setdefault(session, list(volumes))
        base = session * 1000
        return np.array([[base + v] for v in volumes], dtype=np.int16)

    monkeypatch.setattr(pipeline, "extract_session", fake_extract)
    mask = np.zeros((2, 2, 2), dtype=bool)
    mask[0, 0, 0] = True
    out = pipeline.extract_trials(Config(), frame, mask, verbose=False)

    assert seen == {1: [20, 30], 2: [10, 40]}
    np.testing.assert_array_equal(out[:, 0], [2010, 1020, 1030, 2040])
