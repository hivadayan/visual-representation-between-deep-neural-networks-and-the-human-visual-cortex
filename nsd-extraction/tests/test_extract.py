"""Session extraction: volume selection, orientation, caching, trial ordering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nsd_extract.config import Config
from nsd_extract.extract import cache_paths, extract_session
from nsd_extract import pipeline
from nsd_extract.roi import SpatialGridError

AFFINE = np.array([[1.8, 0, 0, -72.0],
                   [0, 1.8, 0, -92.7],
                   [0, 0, 1.8, -73.8],
                   [0, 0, 0, 1.0]])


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


def test_corrupt_prefix_redownloads_before_extraction(
    cfg, range_server, nifti_gz, monkeypatch
):
    vols = _volumes()
    url, set_payload, _ = range_server
    set_payload(nifti_gz(vols))
    monkeypatch.setattr(Config, "betas_nifti_url", lambda self, session: url)

    extract_session(cfg, 1, [2], _mask(), verbose=False)
    _, part = cache_paths(cfg, 1)
    corrupted = bytearray(part.read_bytes())
    corrupted[len(corrupted) // 2:len(corrupted) // 2 + 4096] = b"\xff" * 4096
    part.write_bytes(corrupted)

    repaired = extract_session(cfg, 1, [11], _mask(), verbose=False)
    np.testing.assert_array_equal(repaired, vols[[11]][:, _mask()])
    assert part.read_bytes() != corrupted


def test_changing_beta_variant_invalidates_cache(cfg, range_server, nifti_gz, monkeypatch):
    """A different beta-processing variant must never reuse another variant's cache."""
    from dataclasses import replace

    url, set_payload, _ = range_server
    monkeypatch.setattr(Config, "betas_nifti_url", lambda self, session: url)

    vols_a = _volumes(12)
    set_payload(nifti_gz(vols_a))
    out_a = extract_session(cfg, 1, [3, 11], _mask(), verbose=False)

    cfg_b = replace(cfg, beta_variant="betas_other_variant")
    vols_b = (vols_a + 100).astype(np.int16)
    set_payload(nifti_gz(vols_b))
    out_b = extract_session(cfg_b, 1, [3, 11], _mask(), verbose=False)

    np.testing.assert_array_equal(out_a, vols_a[[3, 11]][:, _mask()])
    np.testing.assert_array_equal(out_b, vols_b[[3, 11]][:, _mask()])
    assert not np.array_equal(out_a, out_b)

    cache_a, part_a = cache_paths(cfg, 1)
    cache_b, part_b = cache_paths(cfg_b, 1)
    assert cache_a != cache_b and part_a != part_b
    assert cache_a.exists() and cache_b.exists()


def test_changing_source_url_invalidates_compressed_prefix_cache(
    cfg, range_server, nifti_gz, monkeypatch
):
    """Different source URL must not reuse bytes from an incompatible prefix.

    Same subject/session/space/beta variant, but source A and B serve different
    voxel values. The compressed prefix path includes exact source identity, so
    switching to URL B must return B's actual values (not A's cached prefix).
    """
    url, set_payload, _ = range_server
    url_a = url + "A"
    url_b = url + "B"

    vols_a = np.full((12, 81, 104, 83), 100, dtype=np.int16)
    set_payload(nifti_gz(vols_a))
    monkeypatch.setattr(Config, "betas_nifti_url", lambda self, session: url_a)
    out_a = extract_session(cfg, 1, [3, 11], _mask(), verbose=False)

    vols_b = np.full((12, 81, 104, 83), 700, dtype=np.int16)
    set_payload(nifti_gz(vols_b))
    monkeypatch.setattr(Config, "betas_nifti_url", lambda self, session: url_b)
    out_b = extract_session(cfg, 1, [3, 11], _mask(), verbose=False)

    np.testing.assert_array_equal(out_a, vols_a[[3, 11]][:, _mask()])
    np.testing.assert_array_equal(out_b, vols_b[[3, 11]][:, _mask()])
    assert not np.array_equal(out_a, out_b)

    monkeypatch.setattr(Config, "betas_nifti_url", lambda self, session: url_a)
    cache_a, part_a = cache_paths(cfg, 1)
    monkeypatch.setattr(Config, "betas_nifti_url", lambda self, session: url_b)
    cache_b, part_b = cache_paths(cfg, 1)
    assert part_a != part_b
    assert cache_a != cache_b
    assert part_a.exists() and part_b.exists()


def test_different_volumes_invalidate_cache(cfg, range_server, nifti_gz, monkeypatch):
    vols = _volumes()
    url, set_payload, _ = range_server
    set_payload(nifti_gz(vols))
    monkeypatch.setattr(Config, "betas_nifti_url", lambda self, session: url)

    extract_session(cfg, 1, [1], _mask(), verbose=False)
    out = extract_session(cfg, 1, [4], _mask(), verbose=False)
    np.testing.assert_array_equal(out, vols[[4]][:, _mask()])


def test_cache_rejects_structurally_bad_array(cfg, range_server, nifti_gz, monkeypatch):
    """A cache whose array shape no longer matches must be re-extracted."""
    vols = _volumes()
    url, set_payload, _ = range_server
    set_payload(nifti_gz(vols))
    monkeypatch.setattr(Config, "betas_nifti_url", lambda self, session: url)

    expected = extract_session(cfg, 1, [2, 5], _mask(), verbose=False)
    cache, _ = cache_paths(cfg, 1)
    with np.load(cache, allow_pickle=False) as npz:
        meta = npz["meta"]
    np.savez_compressed(cache, raw=np.zeros((3, 3), dtype=np.int16), meta=meta)

    again = extract_session(cfg, 1, [2, 5], _mask(), verbose=False)
    np.testing.assert_array_equal(again, expected)


def test_extract_rejects_grid_mismatch(cfg, range_server, nifti_gz, monkeypatch):
    vols = _volumes()
    url, set_payload, _ = range_server
    set_payload(nifti_gz(vols))
    monkeypatch.setattr(Config, "betas_nifti_url", lambda self, session: url)

    good = ((81, 104, 83), AFFINE)
    extract_session(cfg, 1, [2], _mask(), expected_grid=good, verbose=False)

    shifted = AFFINE.copy()
    shifted[0, 3] += 1.8
    with pytest.raises(SpatialGridError, match="affine"):
        extract_session(cfg, 1, [2], _mask(),
                        expected_grid=((81, 104, 83), shifted), verbose=False)


def test_session_grid_check_covers_every_session(cfg, nifti_gz):
    from nsd_extract.extract import cache_paths
    from nsd_extract.pipeline import _check_session_grids

    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    for session in (2, 5):
        _, part = cache_paths(cfg, session)
        part.write_bytes(nifti_gz(_volumes(2)))

    trials = pd.DataFrame({"session": [2, 5]})
    detail = _check_session_grids(cfg, trials, (81, 104, 83), AFFINE)
    assert "2 session" in detail

    shifted = AFFINE.copy()
    shifted[2, 3] += 1.8
    with pytest.raises(SpatialGridError, match="affine"):
        _check_session_grids(cfg, trials, (81, 104, 83), shifted)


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
