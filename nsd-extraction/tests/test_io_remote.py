"""Range-request correctness: a short or rewritten body must never be accepted."""

from __future__ import annotations

import pytest

from nsd_extract import io_remote
from nsd_extract.io_remote import (
    HTTPRangeFile, RangeRequestError, _parse_content_range, download,
    sha256_file,
)


@pytest.fixture(autouse=True)
def no_retry_sleep(monkeypatch):
    """Keep failure-path tests fast by removing the exponential backoff."""
    monkeypatch.setattr(io_remote.time, "sleep", lambda *_: None)


def test_reads_exact_bytes(range_server):
    url, set_payload, _ = range_server
    set_payload(bytes(range(256)) * 400)
    with HTTPRangeFile(url, block_size=1024, cache_bytes=1 << 20) as fh:
        assert fh.size == 102_400
        assert fh.read(10) == bytes(range(10))
        fh.seek(1000)
        assert fh.read(4) == bytes([232, 233, 234, 235])


def test_crosses_block_boundaries(range_server):
    url, set_payload, _ = range_server
    data = bytes(range(256)) * 100
    set_payload(data)
    with HTTPRangeFile(url, block_size=1000) as fh:
        fh.seek(950)
        assert fh.read(200) == data[950:1150]


def test_rejects_short_body(range_server):
    url, set_payload, set_mode = range_server
    set_payload(b"x" * 5000)
    set_mode("truncate")
    with HTTPRangeFile(url, block_size=1024, cache_bytes=1 << 20) as fh:
        with pytest.raises(RangeRequestError, match="short range body"):
            fh.read(1024)


def test_rejects_wrong_content_range(range_server):
    url, set_payload, set_mode = range_server
    set_payload(b"y" * 5000)
    set_mode("bad_content_range")
    with HTTPRangeFile(url, block_size=1024) as fh:
        fh.seek(1024)                       # block 1: header still claims byte 0
        with pytest.raises(RangeRequestError, match="Content-Range mismatch"):
            fh.read(64)


def test_rejects_server_that_ignores_range(range_server):
    url, set_payload, set_mode = range_server
    set_payload(b"z" * 5000)
    set_mode("ignore_range")
    with HTTPRangeFile(url, block_size=1024) as fh:
        with pytest.raises(RangeRequestError, match="expected HTTP 206"):
            fh.read(1024)


def test_unexpected_416_inside_file_is_rejected(range_server):
    """A 416 for a block inside a known file must never look like EOF."""
    url, set_payload, set_mode = range_server
    set_payload(b"q" * 5000)
    set_mode("forbidden_416")
    with HTTPRangeFile(url, block_size=1024) as fh:
        with pytest.raises(RangeRequestError, match="unexpected HTTP 416"):
            fh.read(64)
        # The position must not advance as though bytes had been read.
        assert fh.tell() == 0


def test_416_past_eof_is_an_empty_read(range_server):
    url, set_payload, set_mode = range_server
    set_payload(b"w" * 3000)
    set_mode("forbidden_416")
    with HTTPRangeFile(url, block_size=1024) as fh:
        fh.seek(fh.size)          # genuinely past EOF
        assert fh.read(64) == b""


def test_parse_content_range():
    assert _parse_content_range("bytes 0-99/1000") == (0, 99, 1000)
    assert _parse_content_range("bytes 5-9/*") == (5, 9, None)
    with pytest.raises(RangeRequestError):
        _parse_content_range(None)
    with pytest.raises(RangeRequestError):
        _parse_content_range("bytes garbage")


# ---------------------------------------------------------------------------
# download(): resumed metadata downloads must be strictly validated
# ---------------------------------------------------------------------------
def test_download_resumes_from_valid_partial(range_server, tmp_path):
    payload = bytes(range(256)) * 40  # 10240 bytes
    url, set_payload, _ = range_server
    set_payload(payload)
    dest = tmp_path / "meta.bin"
    dest.with_suffix(".bin.part").write_bytes(payload[:4096])

    out = download(url, dest, expected_size=len(payload), attempts=2)
    assert out == dest
    assert dest.read_bytes() == payload
    assert not dest.with_suffix(".bin.part").exists()


def test_download_rejects_incorrect_resume_offset(range_server, tmp_path):
    payload = b"abcdefghij" * 500
    url, set_payload, set_mode = range_server
    set_payload(payload)
    set_mode("wrong_resume_offset")
    dest = tmp_path / "meta.bin"
    part = dest.with_suffix(".bin.part")
    part.write_bytes(payload[:400])

    with pytest.raises(IOError, match="Content-Range starts at 0, expected 400"):
        download(url, dest, expected_size=len(payload), attempts=1)
    assert not dest.exists()
    # Invalid resume offset must not be accepted/appended as valid data.
    assert not part.exists() or part.read_bytes() == payload[:400]


def test_download_rejects_truncated_response(range_server, tmp_path):
    payload = b"x" * 5000
    url, set_payload, set_mode = range_server
    set_payload(payload)
    set_mode("truncate")
    dest = tmp_path / "meta.bin"
    # Force a ranged resume so the server's range-response faults apply.
    dest.with_suffix(".bin.part").write_bytes(payload[:200])

    with pytest.raises(IOError, match="Content-Length|response body length|Content-Range"):
        download(url, dest, expected_size=len(payload), attempts=1)
    assert not dest.exists()


def test_download_rejects_unexpected_file_size(range_server, tmp_path):
    payload = b"z" * 5000
    url, set_payload, set_mode = range_server
    set_payload(payload)
    set_mode("shrink_total")
    dest = tmp_path / "meta.bin"
    # Force a ranged resume so the server reports a (wrong) total.
    dest.with_suffix(".bin.part").write_bytes(payload[:200])

    with pytest.raises(IOError, match="remote (file size changed|total)|size mismatch|expected"):
        download(url, dest, expected_size=len(payload), attempts=1)
    assert not dest.exists()


def test_download_rejects_inconsistent_total_on_resume(range_server, tmp_path):
    payload = b"y" * 5000
    url, set_payload, set_mode = range_server
    set_payload(payload)
    set_mode("wrong_total")
    dest = tmp_path / "meta.bin"
    dest.with_suffix(".bin.part").write_bytes(payload[:300])

    with pytest.raises(IOError, match="remote (file size changed|total)|expected 5000"):
        download(url, dest, expected_size=len(payload), attempts=1)
    assert not dest.exists()


def test_download_preserves_valid_cached_file(range_server, tmp_path):
    payload = b"cached" * 100
    url, set_payload, _ = range_server
    set_payload(b"DIFFERENT")
    dest = tmp_path / "meta.bin"
    dest.write_bytes(payload)

    out = download(url, dest, expected_size=len(payload), attempts=1)
    assert out == dest
    assert dest.read_bytes() == payload


def test_download_rejects_corrupted_complete_sized_part(range_server, tmp_path):
    """A complete-sized .part with wrong bytes must never be promoted."""
    payload = b"correct-payload-" * 80
    corrupt = b"CORRUPT-payload-" * 80
    assert len(corrupt) == len(payload)
    assert corrupt != payload

    url, set_payload, _ = range_server
    set_payload(payload)
    dest = tmp_path / "meta.bin"
    part = dest.with_suffix(".bin.part")
    part.write_bytes(corrupt)

    out = download(url, dest, expected_size=len(payload), attempts=2)
    assert out == dest
    assert dest.read_bytes() == payload
    assert dest.read_bytes() != corrupt
    assert not part.exists()


# ---------------------------------------------------------------------------
# Existing-file checksum validation (v6): expected_sha256 must be enforced
# ---------------------------------------------------------------------------
def test_download_preserves_valid_existing_file_with_checksum(range_server, tmp_path):
    payload = b"correct!"
    url, set_payload, _ = range_server
    set_payload(b"WRONGPAYLOAD")  # server must not be contacted
    dest = tmp_path / "meta.bin"
    dest.write_bytes(payload)
    digest = sha256_file(dest)

    out = download(url, dest, expected_size=len(payload),
                   expected_sha256=digest, attempts=1)
    assert out == dest
    assert dest.read_bytes() == payload


def test_download_redownloads_corrupted_existing_file_with_checksum(range_server, tmp_path):
    payload = b"correct!"
    url, set_payload, _ = range_server
    set_payload(payload)
    dest = tmp_path / "meta.bin"
    dest.write_bytes(b"corrupt!")  # same size, wrong contents
    import hashlib
    digest = hashlib.sha256(payload).hexdigest()

    out = download(url, dest, expected_size=len(payload),
                   expected_sha256=digest, attempts=2)
    assert out == dest
    assert dest.read_bytes() == payload
    assert dest.read_bytes() != b"corrupt!"


def test_download_redownloads_existing_file_with_wrong_size(range_server, tmp_path):
    payload = b"correct!"
    url, set_payload, _ = range_server
    set_payload(payload)
    dest = tmp_path / "meta.bin"
    dest.write_bytes(b"too-short")

    out = download(url, dest, expected_size=len(payload), attempts=2)
    assert out == dest
    assert dest.read_bytes() == payload

