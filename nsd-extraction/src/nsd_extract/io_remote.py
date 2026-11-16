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
def download(
    url: str,
    dest: Path,
    *,
    force: bool = False,
    session: Optional[requests.Session] = None,
    expected_size: Optional[int] = None,
) -> Path:
    """Download ``url`` to ``dest`` atomically.

    Writes to ``dest.part`` first and renames only after the full body has been
    received, so an interrupted download can never masquerade as a valid file.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        if expected_size is None or dest.stat().st_size == expected_size:
            return dest

    own = session is None
    session = session or new_session()
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with session.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            total = 0
            with tmp.open("wb") as fh:
                for chunk in r.iter_content(CHUNK):
                    if chunk:
                        fh.write(chunk)
                        total += len(chunk)
        if expected_size is not None and total != expected_size:
            raise IOError(
                f"size mismatch for {url}: got {total}, expected {expected_size}"
            )
        tmp.replace(dest)
    finally:
        if own:
            session.close()
    return dest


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
    """Return Content-Length for ``url`` (HEAD, with a Range fallback)."""
    own = session is None
    session = session or new_session()
    try:
        r = session.head(url, timeout=60, allow_redirects=True)
        if r.status_code == 200 and "Content-Length" in r.headers:
            return int(r.headers["Content-Length"])
        r = session.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        return int(r.headers["Content-Range"].split("/")[-1])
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
        while self._pos < end:
            block_idx, block_off = divmod(self._pos, self.block_size)
            block = self._get_block(block_idx)
            take = min(self.block_size - block_off, end - self._pos)
            out += block[block_off : block_off + take]
            self._pos += take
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
        last_exc: Optional[Exception] = None
        for attempt in range(4):
            try:
                r = self._session.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=self.timeout,
                )
                if r.status_code == 416:  # past EOF
                    return b""
                r.raise_for_status()
                if r.status_code != 206:
                    raise IOError(
                        f"expected HTTP 206 for range request, got {r.status_code}"
                    )
                data = r.content
                self._n_requests += 1
                self._n_bytes += len(data)
                self._cache[index] = data
                self._evict()
                return data
            except Exception as exc:  # pragma: no cover - network retry path
                last_exc = exc
                time.sleep(0.5 * (2**attempt))
        raise IOError(f"range request failed: {last_exc}")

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
