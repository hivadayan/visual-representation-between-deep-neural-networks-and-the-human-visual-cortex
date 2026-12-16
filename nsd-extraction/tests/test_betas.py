"""NIfTI parsing, streaming extraction, prefix resumption and /300 scaling."""

from __future__ import annotations

import struct
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

from nsd_extract import betas
from nsd_extract.betas import (
    BetaReadError,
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


def test_non_subject01_grid_is_parsed_and_read(tmp_path: Path, nifti_gz):
    """func1pt8mm grids differ per participant (e.g. subject 02); don't reject."""
    shape = (82, 106, 84)
    rng = np.random.default_rng(4)
    vols = rng.integers(-5000, 5000, size=(3, *shape)).astype(np.int16)
    vols[1, 7, 8, 9] = 4321
    path = tmp_path / "betas.nii.gz"
    path.write_bytes(nifti_gz(vols, shape))
    header = _header_of(path)
    assert header.shape == shape
    assert header.volume_bytes == 82 * 106 * 84 * 2
    out = read_nifti_volumes(path, header, [0, 1])
    assert out.shape == (2, *shape)
    assert out[1, 7, 8, 9] == 4321
    np.testing.assert_array_equal(out[0], vols[0])


def test_invalid_spatial_shape_is_rejected(nifti_gz):
    raw = zlib.decompress(nifti_gz(_volumes(1)), 16 + zlib.MAX_WBITS)
    header = bytearray(raw[:352])
    struct.pack_into("<h", header, 42, 0)  # dim[2] = 0
    with pytest.raises(BetaReadError, match="invalid spatial shape"):
        parse_nifti_header(bytes(header))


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


def test_ensure_prefix_parallel_matches_payload(range_server, tmp_path: Path):
    payload = bytes(range(256)) * 80          # 20,480 bytes
    url, set_payload, _ = range_server
    set_payload(payload)
    part = tmp_path / "betas.part"
    part.write_bytes(payload[:1500])
    have = ensure_prefix(url, part, 7000, chunk=1500, workers=4)
    assert have >= 7000
    assert part.read_bytes()[:7000] == payload[:7000]


def test_parallel_prefix_writes_chunks_in_request_order(tmp_path: Path, monkeypatch):
    """Out-of-order completion must never reorder bytes on disk."""
    payload = bytes(range(256)) * 40
    part = tmp_path / "betas.part"

    def fake_fetch(session, url, start, end, *, total_size=None, attempts=4,
                   timeout=(30, 120)):
        last = min(end, len(payload) - 1)
        time.sleep(0.01 * (10 - start // 1000))   # earlier chunks finish last
        return payload[start:last + 1], last, len(payload)

    monkeypatch.setattr(betas, "_fetch_prefix_chunk", fake_fetch)
    have = ensure_prefix("http://example.invalid/file", part, 10_000,
                         chunk=1000, workers=5)
    assert have == 10_000
    assert part.read_bytes() == payload[:10_000]


def test_ensure_prefix_retries_transient_network_failure(tmp_path: Path, monkeypatch):
    """A DNS/connection outage must resume, not abort the whole extraction."""
    payload = bytes(range(256)) * 40
    part = tmp_path / "betas.part"
    calls = {"n": 0}

    def flaky_fetch(session, url, start, end, *, total_size=None, attempts=6,
                    timeout=(30, 120)):
        calls["n"] += 1
        if calls["n"] == 1:
            raise betas.TransientBetaError("simulated getaddrinfo failure")
        last = min(end, len(payload) - 1)
        return payload[start:last + 1], last, len(payload)

    monkeypatch.setattr(betas, "_fetch_prefix_chunk", flaky_fetch)
    have = ensure_prefix("http://example.invalid/file", part, 4000,
                         chunk=1000, workers=1, retries=2, retry_delay=0.01)
    assert have == 4000
    assert part.read_bytes() == payload[:4000]
    assert calls["n"] == 5, "the failed chunk is retried after resuming"


def test_ensure_prefix_stops_at_eof_without_error(range_server, tmp_path: Path):
    payload = b"e" * 2500
    url, set_payload, _ = range_server
    set_payload(payload)
    part = tmp_path / "betas.part"
    # Ask for more than the file contains; unknown size must resolve to EOF.
    have = ensure_prefix(url, part, 9000, chunk=1000, workers=4)
    assert have == len(payload)
    assert part.read_bytes() == payload


def test_ensure_prefix_rejects_short_body(range_server, tmp_path: Path):
    payload = b"p" * 4000
    url, set_payload, set_mode = range_server
    set_payload(payload)
    set_mode("truncate")
    part = tmp_path / "betas.part"
    with pytest.raises(BetaReadError, match="short range body"):
        ensure_prefix(url, part, 3000, chunk=1000)
    # Nothing unverified may be appended to the prefix.
    assert not part.exists() or part.stat().st_size <= 1000


def test_ensure_prefix_rejects_wrong_content_range(range_server, tmp_path: Path):
    payload = b"r" * 4000
    url, set_payload, set_mode = range_server
    set_payload(payload)
    set_mode("bad_content_range")
    with pytest.raises(BetaReadError, match="Content-Range starts at"):
        ensure_prefix(url, tmp_path / "betas.part", 3000, chunk=1000)


def test_ensure_prefix_rejects_mid_file_truncation(range_server, tmp_path: Path):
    """A shortened body with a matching short Content-Range is still a bug.

    This is the case the previous implementation accepted: the response stops
    mid-file, yet the header agrees with the truncated length.
    """
    payload = b"v" * 4000
    url, set_payload, set_mode = range_server
    set_payload(payload)
    set_mode("short_with_matching_range")
    part = tmp_path / "betas.part"
    with pytest.raises(BetaReadError, match="stopped at 994"):
        ensure_prefix(url, part, 3000, chunk=1000)
    assert not part.exists() or part.stat().st_size == 0


def test_ensure_prefix_rejects_inconsistent_total(range_server, tmp_path: Path):
    payload = b"s" * 4000
    url, set_payload, set_mode = range_server
    set_payload(payload)
    set_mode("wrong_total")
    with pytest.raises(BetaReadError, match="expected 4000|bytes, expected"):
        ensure_prefix(url, tmp_path / "betas.part", 3000, chunk=1000,
                      total_size=len(payload))


def test_ensure_prefix_rejects_416_inside_file(range_server, tmp_path: Path):
    payload = b"t" * 4000
    url, set_payload, set_mode = range_server
    set_payload(payload)
    set_mode("forbidden_416")
    with pytest.raises(BetaReadError, match="unexpected HTTP 416"):
        ensure_prefix(url, tmp_path / "betas.part", 3000, total_size=len(payload))


def test_ensure_prefix_stops_cleanly_at_eof(range_server, tmp_path: Path):
    payload = b"u" * 2500
    url, set_payload, _ = range_server
    set_payload(payload)
    part = tmp_path / "betas.part"
    have = ensure_prefix(url, part, 5000, chunk=1000)
    assert have == len(payload)          # EOF, not a truncated accept
    assert part.read_bytes() == payload


def test_ensure_prefix_accepts_a_416_only_at_eof(range_server, tmp_path: Path):
    """A 416 with a matching total is EOF only when the start is past it."""
    payload = b"e" * 2500
    url, set_payload, set_mode = range_server
    set_payload(payload)
    set_mode("eof_416")
    part = tmp_path / "betas.part"
    part.write_bytes(payload)              # already at the real end of the file
    have = ensure_prefix(url, part, 3000, chunk=1000)  # no total_size supplied
    assert have == len(payload)
    assert part.read_bytes() == payload


def test_ensure_prefix_rejects_contradictory_416_total(range_server, tmp_path: Path):
    payload = b"f" * 2500
    url, set_payload, set_mode = range_server
    set_payload(payload)
    set_mode("eof_416")
    part = tmp_path / "betas.part"
    part.write_bytes(payload)
    with pytest.raises(BetaReadError, match="expected 4000 on HTTP 416"):
        ensure_prefix(url, part, 3000, chunk=1000, total_size=4000)


def test_ensure_prefix_resolves_bare_416_with_a_size_probe(
        range_server, tmp_path: Path):
    """A 416 without Content-Range is EOF when an independent probe agrees."""
    payload = b"g" * 2500
    url, set_payload, set_mode = range_server
    set_payload(payload)
    set_mode("bare_416")
    part = tmp_path / "betas.part"
    part.write_bytes(payload)
    assert ensure_prefix(url, part, 3000, chunk=1000) == len(payload)
    assert part.read_bytes() == payload


def test_ensure_prefix_rejects_bare_416_inside_file(range_server, tmp_path: Path):
    payload = b"h" * 2500
    url, set_payload, set_mode = range_server
    set_payload(payload)
    set_mode("bare_416")
    with pytest.raises(BetaReadError, match="unexpected HTTP 416"):
        ensure_prefix(url, tmp_path / "betas.part", 2000, chunk=1000)


def test_ensure_prefix_rejects_bare_416_with_contradictory_probe(
        range_server, tmp_path: Path):
    payload = b"i" * 2500
    url, set_payload, set_mode = range_server
    set_payload(payload)
    set_mode("bare_416")
    with pytest.raises(BetaReadError, match="expected 4000 on HTTP 416"):
        ensure_prefix(url, tmp_path / "betas.part", 3000, chunk=1000,
                      total_size=4000)


def test_retryable_http_status_is_classified_transient(range_server, tmp_path: Path):
    """S3 edges sometimes 404 a valid range; that must be retried, not fatal."""
    url, set_payload, set_mode = range_server
    set_payload(b"j" * 1000)
    set_mode("not_found")
    with pytest.raises(betas.TransientBetaError, match="HTTP 404"):
        ensure_prefix(url, tmp_path / "betas.part", 500, chunk=1000, retries=0)


def test_percent_signal_change():
    raw = np.array([[0, 300, -600]], dtype=np.int16)
    out = percent_signal_change(raw)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[0.0, 1.0, -2.0]])
