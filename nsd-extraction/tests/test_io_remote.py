"""Range-request correctness: a short or rewritten body must never be accepted.

The tests exercise the real :mod:`requests`-based implementation against a
local HTTP server with switchable faults. No test reaches the internet.
"""

from __future__ import annotations

import io
import json

import pytest

from nsd_extract import io_remote
from nsd_extract.io_remote import (
    HTTPRangeFile,
    RangeRequestError,
    _parse_content_range,
    download,
    head_size,
    sha256_file,
    write_source_manifest,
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
    with HTTPRangeFile(url, block_size=1024, cache_bytes=1 << 20) as fh, \
            pytest.raises(RangeRequestError, match="short range body"):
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
    with HTTPRangeFile(url, block_size=1024) as fh, \
            pytest.raises(RangeRequestError, match="expected HTTP 206"):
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


def test_mid_read_failure_does_not_advance_position(range_server):
    """A failure on block 2 must leave the file position at the read start.

    The first block is served, the second returns HTTP 500. If ``read``
    advanced ``_pos`` per block, the stream would silently skip the bytes it
    failed to deliver.
    """
    url, set_payload, set_mode = range_server
    set_payload(b"m" * 5000)
    set_mode("fail_second_block")
    with HTTPRangeFile(url, block_size=512) as fh:
        with pytest.raises(RangeRequestError, match="failed after retries"):
            fh.read(1024)               # needs blocks 0 and 1
        assert fh.tell() == 0
        # A later successful read starts at the same byte, not at 512.
        set_mode("ok")
        assert fh.read(8) == b"m" * 8


def test_416_past_eof_is_an_empty_read(range_server):
    url, set_payload, set_mode = range_server
    set_payload(b"w" * 3000)
    set_mode("forbidden_416")
    with HTTPRangeFile(url, block_size=1024) as fh:
        fh.seek(fh.size)          # genuinely past EOF
        assert fh.read(64) == b""
        assert fh.readinto(bytearray(4)) == 0


def test_blocks_are_cached_and_counted(range_server):
    url, set_payload, _ = range_server
    data = bytes(range(256)) * 40
    set_payload(data)
    with HTTPRangeFile(url, block_size=1024) as fh:
        assert fh.read(16) == data[:16]
        assert fh.read(16) == data[16:32]        # same block, cache hit
        assert fh.seek(512) == 512
        assert fh.read(8) == data[512:520]       # still block 0
        assert fh.stats["requests"] == 1
        assert fh.stats["bytes"] == 1024
        fh.seek(2048)
        assert fh.read(4) == data[2048:2052]     # block 2
        assert fh.stats["requests"] == 2


def test_readinto_seek_whence_and_limits(range_server):
    url, set_payload, _ = range_server
    data = bytes(range(256)) * 8
    set_payload(data)
    with HTTPRangeFile(url, block_size=512) as fh:
        assert fh.readable() and fh.seekable() and not fh.writable()
        buf = bytearray(4)
        fh.seek(10)
        assert fh.readinto(buf) == 4
        assert bytes(buf) == data[10:14]
        assert fh.tell() == 14
        assert fh.seek(-4, io.SEEK_CUR) == 10
        assert fh.seek(-4, io.SEEK_END) == len(data) - 4
        with pytest.raises(ValueError, match="invalid whence"):
            fh.seek(0, 99)
        with pytest.raises(ValueError, match="negative"):
            fh.seek(-1)
        # A read longer than the remaining file is clamped at EOF.
        fh.seek(len(data) - 2)
        assert fh.read(100) == data[-2:]
        assert fh.read(1) == b""


def test_parse_content_range():
    assert _parse_content_range("bytes 0-99/1000") == (0, 99, 1000)
    assert _parse_content_range("bytes 5-9/*") == (5, 9, None)
    with pytest.raises(RangeRequestError):
        _parse_content_range(None)
    with pytest.raises(RangeRequestError):
        _parse_content_range("bytes garbage")
    with pytest.raises(RangeRequestError, match="unit"):
        _parse_content_range("items 0-9/10")
    with pytest.raises(RangeRequestError, match="nonsensical"):
        _parse_content_range("bytes 9-5/10")


# ---------------------------------------------------------------------------
# head_size(): learn the size without ever reading the body
# ---------------------------------------------------------------------------
class _FakeResponse:
    def __init__(self, status: int, headers: dict[str, str]) -> None:
        self.status_code = status
        self.headers = headers
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class _FakeSession:
    def __init__(self, head: _FakeResponse, get: _FakeResponse | None = None) -> None:
        self._head = head
        self._get = get
        self.get_kwargs: dict = {}
        self.get_calls = 0

    def head(self, url, **kwargs) -> _FakeResponse:
        return self._head

    def get(self, url, **kwargs) -> _FakeResponse:
        self.get_calls += 1
        self.get_kwargs = kwargs
        assert self._get is not None
        return self._get

    def close(self) -> None:
        pass


def test_head_size_uses_head_content_length():
    head = _FakeResponse(200, {"Content-Length": "42"})
    session = _FakeSession(head)
    assert head_size("http://example.invalid/blob", session=session) == 42
    assert session.get_calls == 0
    assert head.closed


def test_head_size_range_fallback_is_streamed_and_not_consumed():
    """When HEAD omits the length, the 1-byte range body must not be read."""
    head = _FakeResponse(200, {})
    ranged = _FakeResponse(206, {"Content-Range": "bytes 0-0/1234"})
    session = _FakeSession(head, ranged)
    assert head_size("http://example.invalid/blob", session=session) == 1234
    assert session.get_kwargs.get("stream") is True
    assert session.get_kwargs["headers"] == {"Range": "bytes=0-0"}
    assert ranged.closed


def test_head_size_fallback_accepts_200_content_length():
    head = _FakeResponse(500, {})
    full = _FakeResponse(200, {"Content-Length": "777"})
    session = _FakeSession(head, full)
    assert head_size("http://example.invalid/blob", session=session) == 777
    assert session.get_kwargs.get("stream") is True


def test_head_size_rejects_unknown_and_error_responses():
    with pytest.raises(RangeRequestError, match="no Content-Length"):
        head_size("http://example.invalid/blob", session=_FakeSession(
            _FakeResponse(500, {}), _FakeResponse(200, {})
        ))
    with pytest.raises(RangeRequestError, match="cannot determine size"):
        head_size("http://example.invalid/blob", session=_FakeSession(
            _FakeResponse(500, {}), _FakeResponse(404, {})
        ))
    with pytest.raises(RangeRequestError, match="did not report a total"):
        head_size("http://example.invalid/blob", session=_FakeSession(
            _FakeResponse(500, {}),
            _FakeResponse(206, {"Content-Range": "bytes 0-0/*"}),
        ))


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


def test_download_learns_total_from_range_response(range_server, tmp_path):
    """Without ``expected_size`` the 206 ``Content-Range`` total is authoritative."""
    payload = b"learn-the-total" * 300
    url, set_payload, _ = range_server
    set_payload(payload)
    dest = tmp_path / "meta.bin"
    dest.with_suffix(".bin.part").write_bytes(payload[:2000])

    out = download(url, dest, attempts=1)
    assert out == dest
    assert dest.read_bytes() == payload


def test_download_restarts_when_server_ignores_range(range_server, tmp_path):
    payload = b"restart-safely" * 500
    url, set_payload, set_mode = range_server
    set_payload(payload)
    set_mode("ignore_range")
    dest = tmp_path / "meta.bin"
    dest.with_suffix(".bin.part").write_bytes(payload[:1234])

    out = download(url, dest, expected_size=len(payload), attempts=1)
    assert out == dest
    assert dest.read_bytes() == payload


def test_download_discards_oversized_partial(range_server, tmp_path):
    payload = b"shrink" * 500
    url, set_payload, _ = range_server
    set_payload(payload)
    dest = tmp_path / "meta.bin"
    dest.with_suffix(".bin.part").write_bytes(payload + b"extra-bytes")

    out = download(url, dest, expected_size=len(payload), attempts=1)
    assert out == dest
    assert dest.read_bytes() == payload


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


def test_download_rejects_server_error(range_server, tmp_path):
    url, set_payload, set_mode = range_server
    set_payload(b"unreachable")
    set_mode("not_found")
    dest = tmp_path / "meta.bin"

    with pytest.raises(IOError, match="download failed after 1 attempts"):
        download(url, dest, attempts=1)
    assert not dest.exists()


def test_download_rejects_empty_body(range_server, tmp_path):
    url, set_payload, _ = range_server
    set_payload(b"")
    dest = tmp_path / "meta.bin"

    with pytest.raises(IOError, match="empty file"):
        download(url, dest, attempts=1)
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


def test_download_promotes_complete_part_with_verified_checksum(
    range_server, tmp_path
):
    """A checksum-verified complete .part is promoted without another request."""
    payload = b"verified-part" * 100
    url, set_payload, _ = range_server
    set_payload(b"server must not be contacted")
    dest = tmp_path / "meta.bin"
    dest.with_suffix(".bin.part").write_bytes(payload)

    out = download(url, dest, expected_size=len(payload),
                   expected_sha256=sha256_file(dest.with_suffix(".bin.part")),
                   attempts=1)
    assert out == dest
    assert dest.read_bytes() == payload


def test_download_rejects_checksum_mismatch(range_server, tmp_path):
    payload = b"real bytes" * 100
    url, set_payload, _ = range_server
    set_payload(payload)
    dest = tmp_path / "meta.bin"

    with pytest.raises(IOError, match="sha256 mismatch"):
        download(url, dest, expected_size=len(payload),
                 expected_sha256="0" * 64, attempts=1)
    assert not dest.exists()
    assert not dest.with_suffix(".bin.part").exists()


# ---------------------------------------------------------------------------
# Existing-file checksum validation: expected_sha256 must be enforced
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


# ---------------------------------------------------------------------------
# Provenance manifest
# ---------------------------------------------------------------------------
def test_write_source_manifest_records_entries_and_base(tmp_path):
    dest = tmp_path / "nested" / "source_manifest.json"
    entries = [{"file": "special100.tsv", "sha256": "abc", "bytes": 12}]
    write_source_manifest(entries, dest)

    payload = json.loads(dest.read_text(encoding="utf-8"))
    assert payload["files"] == entries
    assert payload["s3_base"].startswith("https://")
    assert payload["generated_at"].endswith("Z")
