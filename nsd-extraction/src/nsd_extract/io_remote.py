"""HTTP access to the public NSD S3 bucket.

Only small metadata files are ever downloaded in full. Betas are read through
HTTP range requests, either exact slices (NIfTI streaming) or via :mod:`h5py`
with a seekable file object.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import requests

from .config import S3_BASE

CHUNK = 1 << 20  # 1 MiB for bulk downloads
USER_AGENT = "nsd-extract/0.1 (+research pipeline)"


class RemoteError(IOError):
    """Base class for remote-access failures."""


class RangeRequestError(RemoteError):
    """A range request was answered with something we cannot trust.

    Raised for non-206 statuses, mismatched ``Content-Range`` headers, or a
    body whose length differs from the requested interval.
    """


def _parse_content_range(value: Optional[str]) -> tuple[int, int, Optional[int]]:
    """Parse ``bytes START-END/TOTAL`` into ``(start, end, total)``.

    ``TOTAL`` may be ``*`` (unknown), in which case ``None`` is returned. A
    missing or malformed header is rejected rather than trusted.
    """
    if not value:
        raise RangeRequestError("missing Content-Range header on a 206 response")
    unit, _, spec = value.strip().partition(" ")
    if unit.lower() != "bytes":
        raise RangeRequestError(f"unsupported Content-Range unit: {value!r}")
    span, _, total = spec.partition("/")
    first, _, last = span.partition("-")
    try:
        start, end = int(first), int(last)
        size = None if total.strip() == "*" else int(total)
    except ValueError as exc:
        raise RangeRequestError(f"malformed Content-Range: {value!r}") from exc
    if start < 0 or end < start:
        raise RangeRequestError(f"nonsensical Content-Range: {value!r}")
    return start, end, size


# --------------------------------------------------------------------------- #
# Session handling
# --------------------------------------------------------------------------- #
def new_session() -> requests.Session:
    """Return a keep-alive session with a descriptive user agent."""
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


# --------------------------------------------------------------------------- #
# Small-file downloads
# --------------------------------------------------------------------------- #
def _content_length(headers) -> Optional[int]:
    value = headers.get("Content-Length")
    if value is None:
        return None
    try:
        length = int(value)
    except (TypeError, ValueError):
        return None
    return length if length >= 0 else None


def _stream_to_file(response, path: Path, *, offset: int, expected: Optional[int]) -> int:
    """Append ``response`` body to ``path`` and return bytes written.

    If ``expected`` is given, the body must contain exactly that many bytes; on
    mismatch the file is truncated back to ``offset`` so a retry can resume from
    a known-good position instead of appending corrupt bytes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "r+b" if offset else "wb"
    with path.open(mode) as fh:
        if offset:
            fh.seek(offset)
            fh.truncate(offset)
        written = 0
        for chunk in response.iter_content(CHUNK):
            if not chunk:
                continue
            fh.write(chunk)
            written += len(chunk)
        if expected is not None and written != expected:
            fh.truncate(offset)
            raise RangeRequestError(
                f"response body length {written} != expected {expected}"
            )
    return written


def download(
    url: str,
    dest: Path,
    *,
    force: bool = False,
    session: Optional[requests.Session] = None,
    expected_size: Optional[int] = None,
    expected_sha256: Optional[str] = None,
    attempts: int = 5,
) -> Path:
    """Download ``url`` to ``dest`` atomically, resuming after interruptions.

    Bytes accumulate in ``dest.part``; each retry continues from the current
    file size with a ``Range`` request. Resumed responses are strictly
    validated (status, ``Content-Range`` offset/interval, total size, and body
    length) so an incorrect or truncated range is never appended. The rename to
    ``dest`` happens only after the body is complete and consistent.

    A complete-sized ``.part`` is never promoted on byte count alone. If a
    trusted checksum is provided it must verify; otherwise the partial is treated
    as unverified and safely redownloaded.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        if expected_size is not None and dest.stat().st_size != expected_size:
            # An existing file with the wrong size is not a valid cache.
            dest.unlink()
        elif expected_sha256 is not None:
            # A trusted checksum is supplied: verify before reusing the cached file.
            if sha256_file(dest) == expected_sha256:
                return dest
            dest.unlink()
        else:
            # No trusted checksum available: size/existence match is preserved but
            # does not constitute cryptographic integrity verification.
            return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    if force and tmp.exists():
        tmp.unlink()

    own = session is None
    session = session or new_session()
    last: Optional[Exception] = None
    known_total = int(expected_size) if expected_size is not None else None
    try:
        for attempt in range(attempts):
            try:
                have = tmp.stat().st_size if tmp.exists() else 0
                if known_total is not None:
                    if have > known_total:
                        # Partial is larger than the file can be: unsafe to keep.
                        tmp.unlink(missing_ok=True)
                        have = 0
                    elif have == known_total:
                        # Size alone never proves content integrity. Promote only if
                        # a trusted checksum verifies; otherwise force safe redownload.
                        if expected_sha256 is not None and sha256_file(tmp) == expected_sha256:
                            tmp.replace(dest)
                            return dest
                        tmp.unlink(missing_ok=True)
                        have = 0

                headers = {"Range": f"bytes={have}-"} if have else {}
                with session.get(url, headers=headers, stream=True,
                                 timeout=(30, 180)) as r:
                    if have and r.status_code == 200:
                        # Range ignored: restarting is the only safe recovery.
                        tmp.unlink(missing_ok=True)
                        have = 0
                        headers = {}

                    if have:
                        if r.status_code != 206:
                            raise RangeRequestError(
                                f"resumed download requires HTTP 206, got {r.status_code}"
                            )
                        got_start, got_end, total = _parse_content_range(
                            r.headers.get("Content-Range")
                        )
                        if got_start != have:
                            # Wrong offset: appending would corrupt the file.
                            # Drop the partial and restart safely on a retry.
                            tmp.unlink(missing_ok=True)
                            raise RangeRequestError(
                                f"Content-Range starts at {got_start}, expected {have}"
                            )
                        expected_span = got_end - got_start + 1
                        cl = _content_length(r.headers)
                        if cl is not None and cl != expected_span:
                            raise RangeRequestError(
                                f"Content-Length {cl} != Content-Range span {expected_span}"
                            )
                        if total is not None:
                            if known_total is None:
                                known_total = total
                            elif total != known_total:
                                tmp.unlink(missing_ok=True)
                                raise RangeRequestError(
                                    f"remote file size changed: {known_total} -> {total}"
                                )
                        if expected_size is not None and known_total is not None \
                                and known_total != expected_size:
                            tmp.unlink(missing_ok=True)
                            raise RangeRequestError(
                                f"remote total {known_total} != expected {expected_size}"
                            )
                        written = _stream_to_file(r, tmp, offset=have,
                                                  expected=expected_span)
                        if tmp.stat().st_size != have + written:
                            raise RangeRequestError(
                                f"partial size {tmp.stat().st_size} after writing "
                                f"{written} bytes from offset {have}"
                            )
                        if known_total is not None and tmp.stat().st_size > known_total:
                            tmp.unlink(missing_ok=True)
                            raise RangeRequestError(
                                f"downloaded {tmp.stat().st_size} bytes exceeds total "
                                f"{known_total}"
                            )
                    else:
                        if r.status_code not in (200, 206):
                            r.raise_for_status()
                            raise RangeRequestError(
                                f"unexpected HTTP {r.status_code} for full download"
                            )
                        full_total: Optional[int] = None
                        if r.status_code == 206:
                            got_start, got_end, full_total = _parse_content_range(
                                r.headers.get("Content-Range")
                            )
                            if got_start != 0:
                                raise RangeRequestError(
                                    f"full download started at offset {got_start}"
                                )
                            full_span: Optional[int] = got_end - got_start + 1
                        else:
                            full_span = _content_length(r.headers)
                        if full_total is not None:
                            if known_total is None:
                                known_total = full_total
                            elif full_total != known_total:
                                tmp.unlink(missing_ok=True)
                                raise RangeRequestError(
                                    f"remote file size changed: {known_total} -> {full_total}"
                                )
                        cl = _content_length(r.headers)
                        if full_span is not None and cl is not None and cl != full_span:
                            raise RangeRequestError(
                                f"Content-Length {cl} != expected span {full_span}"
                            )
                        if expected_size is not None and known_total is not None \
                                and known_total != expected_size:
                            tmp.unlink(missing_ok=True)
                            raise RangeRequestError(
                                f"remote total {known_total} != expected {expected_size}"
                            )
                        _stream_to_file(r, tmp, offset=0, expected=full_span)

                final_size = tmp.stat().st_size if tmp.exists() else 0
                if expected_size is not None and final_size != expected_size:
                    raise RangeRequestError(
                        f"size mismatch for {url}: got {final_size}, expected {expected_size}"
                    )
                if known_total is not None and final_size != known_total:
                    raise RangeRequestError(
                        f"size mismatch for {url}: got {final_size}, expected total {known_total}"
                    )
                if final_size == 0:
                    raise RangeRequestError(f"download produced an empty file: {url}")
                if expected_sha256 is not None:
                    actual = sha256_file(tmp)
                    if actual != expected_sha256:
                        tmp.unlink(missing_ok=True)
                        raise RangeRequestError(
                            f"sha256 mismatch for {url}: got {actual}, "
                            f"expected {expected_sha256}"
                        )
                tmp.replace(dest)
                return dest
            except (requests.RequestException, IOError, RangeRequestError) as exc:
                last = exc
                if attempt < attempts - 1:
                    time.sleep(2 * (attempt + 1))
        raise IOError(f"download failed after {attempts} attempts: {last}")
    finally:
        if own:
            session.close()


def sha256_file(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(block)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def head_size(url: str, session: Optional[requests.Session] = None) -> int:
    """Return the remote file size without reading the file body.

    A HEAD request is tried first. Some S3 endpoints omit ``Content-Length`` on
    HEAD, so the fallback asks for a single byte with a ``Range`` request and
    reads only the response headers. The body is never consumed: if a server
    ignores ``Range``, closing the streamed response prevents downloading a
    multi-hundred-megabyte beta file just to learn its size.
    """
    own = session is None
    session = session or new_session()
    try:
        r = session.head(url, timeout=60, allow_redirects=True)
        try:
            if r.status_code == 200:
                length = _content_length(r.headers)
                if length is not None:
                    return length
        finally:
            r.close()

        with session.get(url, headers={"Range": "bytes=0-0"}, timeout=60,
                         stream=True) as r:
            if r.status_code == 206:
                _, _, total = _parse_content_range(r.headers.get("Content-Range"))
                if total is None:
                    raise RangeRequestError(
                        f"server did not report a total size for {url}"
                    )
                return total
            if r.status_code == 200:
                length = _content_length(r.headers)
                if length is None:
                    raise RangeRequestError(
                        f"no Content-Length and no Content-Range total for {url}"
                    )
                return length
            raise RangeRequestError(
                f"cannot determine size of {url}: HTTP {r.status_code}"
            )
    finally:
        if own:
            session.close()


# --------------------------------------------------------------------------- #
# Seekable HTTP file for h5py
# --------------------------------------------------------------------------- #
class HTTPRangeFile(io.RawIOBase):
    """Read-only seekable file backed by HTTP range requests.

    h5py's ``fileobj`` driver performs many small reads. To keep the number of
    network round trips low, reads are served from aligned blocks kept in a
    bounded LRU cache. Every block fetch is a single ``Range`` request on a
    keep-alive connection.
    """

    def __init__(
        self,
        url: str,
        *,
        block_size: int = 16 * 1024,
        cache_bytes: int = 96 * 1024 * 1024,
        session: Optional[requests.Session] = None,
        timeout: int = 120,
    ) -> None:
        super().__init__()
        self.url = url
        self.block_size = int(block_size)
        self.cache_bytes = int(cache_bytes)
        self.timeout = timeout
        self._session = session or new_session()
        self._owns_session = session is None
        self._size: Optional[int] = None
        self._pos = 0
        self._cache: "OrderedDict[int, bytes]" = OrderedDict()
        self._n_requests = 0
        self._n_bytes = 0

    # -- info -------------------------------------------------------------
    @property
    def size(self) -> int:
        if self._size is None:
            self._size = head_size(self.url, session=self._session)
        return self._size

    @property
    def stats(self) -> dict:
        return {"requests": self._n_requests, "bytes": self._n_bytes}

    # -- io.RawIOBase -----------------------------------------------------
    def readable(self) -> bool:  # noqa: D102
        return True

    def seekable(self) -> bool:  # noqa: D102
        return True

    def writable(self) -> bool:  # noqa: D102
        return False

    def tell(self) -> int:  # noqa: D102
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:  # noqa: D102
        if whence == io.SEEK_SET:
            pos = offset
        elif whence == io.SEEK_CUR:
            pos = self._pos + offset
        elif whence == io.SEEK_END:
            pos = self.size + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        if pos < 0:
            raise ValueError("negative seek position")
        self._pos = pos
        return self._pos

    def readinto(self, b) -> int:  # noqa: D102
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)

    def read(self, n: int = -1) -> bytes:  # noqa: D102
        if n is None or n < 0:
            n = self.size - self._pos
        if n == 0 or self._pos >= self.size:
            return b""
        end = min(self._pos + n, self.size)
        out = bytearray()
        pos = self._pos
        while pos < end:
            block_idx, block_off = divmod(pos, self.block_size)
            block = self._get_block(block_idx)
            take = min(self.block_size - block_off, end - pos)
            if len(block) < block_off + take:
                # Never advance the position as though bytes were read.
                raise RangeRequestError(
                    f"block {block_idx} has {len(block)} bytes, needed "
                    f"{block_off + take} for offset {pos}"
                )
            out += block[block_off : block_off + take]
            pos += take
        # Commit the position only once every requested byte was read, so a
        # failure mid-read leaves the stream exactly where it started.
        self._pos = pos
        return bytes(out)

    def close(self) -> None:  # noqa: D102
        if not self.closed:
            self._cache.clear()
            if self._owns_session:
                self._session.close()
        super().close()

    # -- internals --------------------------------------------------------
    def _get_block(self, index: int) -> bytes:
        cached = self._cache.get(index)
        if cached is not None:
            self._cache.move_to_end(index)
            return cached

        start = index * self.block_size
        end = min(start + self.block_size, self.size) - 1
        expected = end - start + 1
        if expected <= 0:
            # Callers only ask for blocks that start inside the file; an empty
            # block here means the position was advanced past EOF.
            raise RangeRequestError(
                f"block {index} starts at {start}, beyond file size {self.size}"
            )
        last_exc: Optional[Exception] = None
        for attempt in range(4):
            try:
                data = self._fetch_range(start, end, expected)
                if data is None:
                    # Only _fetch_range may return None, and only when the
                    # request genuinely starts at or past EOF. That cannot
                    # happen for a block that read() decided to fetch.
                    raise RangeRequestError(
                        f"server reported EOF (416) for bytes={start}-{end} "
                        f"inside a file of {self.size} bytes"
                    )
                if len(data) != expected:
                    raise RangeRequestError(
                        f"block {index}: expected {expected} bytes, got {len(data)}"
                    )
                self._cache[index] = data
                self._evict()
                return data
            except (requests.RequestException, OSError) as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(0.5 * (2**attempt))
        raise RangeRequestError(
            f"range request {start}-{end} failed after retries: {last_exc}"
        ) from last_exc

    def _fetch_range(self, start: int, end: int, expected: int) -> Optional[bytes]:
        """Fetch ``bytes=start-end`` and prove the server honoured it exactly.

        A truncated or ignored range must never be accepted: h5py would then
        read neighbouring bytes as if they belonged to this block. Every
        response is therefore checked for status 206, for a ``Content-Range``
        header covering the requested interval, and for a body of the exact
        requested length.
        """
        r = self._session.get(
            self.url,
            headers={"Range": f"bytes={start}-{end}"},
            timeout=self.timeout,
        )
        if r.status_code == 416:
            if start >= self.size:
                # Legitimately past EOF: the caller asked beyond the file.
                return None
            raise RangeRequestError(
                f"unexpected HTTP 416 for bytes={start}-{end} inside a file "
                f"of {self.size} bytes"
            )
        if r.status_code != 206:
            raise RangeRequestError(
                f"expected HTTP 206 for bytes={start}-{end}, got {r.status_code}"
            )

        content_range = r.headers.get("Content-Range")
        got_start, got_end, total = _parse_content_range(content_range)
        if got_start != start or got_end != end:
            raise RangeRequestError(
                f"Content-Range mismatch: asked {start}-{end}, "
                f"got {content_range!r}"
            )
        if total is not None and total != self.size:
            raise RangeRequestError(
                f"server reports total size {total}, expected {self.size}"
            )

        data = r.content
        if len(data) != expected:
            raise RangeRequestError(
                f"short range body: asked {expected} bytes ({start}-{end}), "
                f"received {len(data)}"
            )
        self._n_requests += 1
        self._n_bytes += len(data)
        return data

    def _evict(self) -> None:
        while sum(len(v) for v in self._cache.values()) > self.cache_bytes:
            self._cache.popitem(last=False)


# --------------------------------------------------------------------------- #
# Source manifest
# --------------------------------------------------------------------------- #
def write_source_manifest(entries: list[dict], dest: Path) -> None:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "s3_base": S3_BASE,
        "files": entries,
    }
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
