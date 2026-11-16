"""NIfTI parsing, streaming extraction, prefix resumption and /300 scaling."""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pytest

from nsd_extract.betas import (
    InsufficientPrefix,
    ensure_prefix,
    parse_nifti_header,
    percent_signal_change,
    read_nifti_volumes,
)


def _volumes(n: int = 8) -> np.ndarray:
    rng = np.random.default_rng(1)
    vols = rng.integers(-5000, 5000, size=(n, 81, 104, 83)).astype(np.int16)
    vols[0, 5, 6, 7] = 1234
    return vols


def _header_of(path: Path):
    raw = zlib.decompress(path.read_bytes(), 16 + zlib.MAX_WBITS)
    return parse_nifti_header(raw[:352])


def test_header_parsing(tmp_path: Path, nifti_gz):
    path = tmp_path / "betas.nii.gz"
    path.write_bytes(nifti_gz(_volumes(2)))
    header = _header_of(path)
    assert header.shape == (81, 104, 83)
    assert header.dtype == "<i2"
    assert header.vox_offset == 352
    assert header.volume_bytes == 81 * 104 * 83 * 2
    assert np.isclose(header.affine[0, 3], -72.0)


def test_reads_only_requested_volumes(tmp_path: Path, nifti_gz):
    vols = _volumes()
    path = tmp_path / "betas.nii.gz"
    path.write_bytes(nifti_gz(vols))
    out = read_nifti_volumes(path, _header_of(path), [0, 2])
    assert out.shape == (2, 81, 104, 83)
    assert out[0, 5, 6, 7] == 1234          # (x, y, z) orientation preserved
    np.testing.assert_array_equal(out[1], vols[2])


def test_truncated_prefix_raises(tmp_path: Path, nifti_gz):
    path = tmp_path / "betas.nii.gz"
    path.write_bytes(nifti_gz(_volumes()))
    partial = tmp_path / "part.gz"
    partial.write_bytes(path.read_bytes()[:600])
    with pytest.raises(InsufficientPrefix):
        read_nifti_volumes(partial, _header_of(path), [7])


def test_ensure_prefix_resumes(range_server, tmp_path: Path, nifti_gz):
    payload = nifti_gz(_volumes(4))
    url, set_payload, _ = range_server
    set_payload(payload)
    part = tmp_path / "betas.part"
    part.write_bytes(payload[:500])          # simulate an interrupted download
    have = ensure_prefix(url, part, 3000, chunk=1000)
    assert have >= 3000
    assert part.read_bytes()[:3000] == payload[:3000]


def test_percent_signal_change():
    raw = np.array([[0, 300, -600]], dtype=np.int16)
    out = percent_signal_change(raw)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[0.0, 1.0, -2.0]])
