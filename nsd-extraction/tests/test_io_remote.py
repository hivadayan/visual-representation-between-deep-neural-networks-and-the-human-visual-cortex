"""Range-request correctness: a short or rewritten body must never be accepted."""

from __future__ import annotations

import pytest

from nsd_extract import io_remote
from nsd_extract.io_remote import HTTPRangeFile, RangeRequestError, _parse_content_range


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
