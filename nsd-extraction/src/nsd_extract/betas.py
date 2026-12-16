"""Reading processed NSD betas from S3.

Two access paths are implemented:

* **NIfTI streaming** (primary): the beta file for one session is a gzip
  stream, so volumes must be decompressed in order. We download a resumable
  compressed *prefix* just long enough to cover the last needed volume and
  decode only the volumes we asked for. Cost scales with the volume index,
  typically 10-40x less than pulling the whole file.
* **HDF5 voxel reads** (validation): the companion ``.hdf5`` file stores the
  same numbers chunked per voxel, so individual voxels can be fetched over
  HTTP range requests and compared with the NIfTI-derived values.

Stored betas are int16 in units of 1/300 percent signal change; see
:func:`percent_signal_change`.
"""

from __future__ import annotations

import struct
import time
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import requests

from .config import Config
from .io_remote import (
    HTTPRangeFile,
    _parse_content_range,
    head_size,
    new_session,
)

# NSD func1pt8mm grids are per-participant. Subject 01 uses
# 81 x 104 x 83 voxels at 1.8 mm; other participants differ slightly (e.g.
# subject 02 is 82 x 106 x 84). The header must therefore accept any positive
# 3-D shape and let the caller compare it with that subject's atlas grid.
SUBJECT01_SHAPE = (81, 104, 83)
NIFTI_DTYPES = {2: "u1", 4: "<i2", 8: "<i4", 16: "<f4", 64: "<f8", 512: "<u2"}


class BetaReadError(IOError):
    """The beta file could not be read as expected."""


class TransientBetaError(BetaReadError):
    """A range request failed after all connection-level retries.

    The caller may retry later; the compressed prefix is resumable and no
    unverified bytes were appended.
    """


# S3/CDN edges occasionally answer a valid range with 404 or a throttle status.
# These are retried as transient before the whole-prefix retry gives up.
RETRYABLE_HTTP_STATUS = frozenset({404, 408, 425, 429, 500, 502, 503, 504})


class InsufficientPrefix(BetaReadError):
    """The cached compressed prefix does not reach the requested volume."""


def _parse_unsatisfied_range(value: Optional[str]) -> Optional[int]:
    """Parse an HTTP 416 ``Content-Range: bytes */TOTAL`` header."""
    if not value:
        return None
    unit, sep, spec = value.strip().partition(" ")
    if unit.lower() != "bytes" or not sep or not spec.startswith("*/"):
        return None
    try:
        return int(spec[2:])
    except ValueError:
        return None


@dataclass(frozen=True)
class NiftiHeader:
    shape: tuple[int, int, int]
    datatype: int
    dtype: str
    vox_offset: int
    voxel_bytes: int
    affine: np.ndarray

    @property
    def volume_bytes(self) -> int:
        return int(np.prod(self.shape)) * self.voxel_bytes


def parse_nifti_header(raw: bytes) -> NiftiHeader:
    """Parse the 348-byte NIfTI-1 header at the start of a decompressed stream."""
    if len(raw) < 352:
        raise BetaReadError(f"need at least 352 header bytes, got {len(raw)}")
    if struct.unpack("<i", raw[:4])[0] != 348:
        raise BetaReadError("not a little-endian NIfTI-1 file")
    dim = struct.unpack("<8h", raw[40:56])
    datatype = struct.unpack("<h", raw[70:72])[0]
    vox_offset = int(struct.unpack("<f", raw[108:112])[0])
    if dim[0] != 4:
        raise BetaReadError(f"expected a 4-D beta file, dim[0]={dim[0]}")
    shape = tuple(int(v) for v in dim[1:4])
    if any(v < 1 for v in shape):
        raise BetaReadError(f"invalid spatial shape {shape}")
    if datatype not in NIFTI_DTYPES:
        raise BetaReadError(f"unsupported NIfTI datatype {datatype}")
    srow = np.array(struct.unpack("<12f", raw[280:328]), dtype=float).reshape(3, 4)
    affine = np.vstack([srow, [0.0, 0.0, 0.0, 1.0]])
    dtype = NIFTI_DTYPES[datatype]
    return NiftiHeader(
        shape=shape,
        datatype=datatype,
        dtype=dtype,
        vox_offset=vox_offset,
        voxel_bytes=np.dtype(dtype).itemsize,
        affine=affine,
    )


# Compressed bytes per raw byte, measured on subject 01 (467 MB -> 1049 MB).
COMPRESSION_ESTIMATE = 0.48


def prefix_target(header: NiftiHeader, last_volume: int) -> int:
    """Compressed byte count estimated to cover ``last_volume``."""
    raw = header.vox_offset + header.volume_bytes * (last_volume + 1)
    return int(raw * COMPRESSION_ESTIMATE) + (2 << 20)


def _fetch_prefix_chunk(
    session: requests.Session,
    url: str,
    start: int,
    end: int,
    *,
    total_size: Optional[int] = None,
    attempts: int = 6,
    timeout: tuple[int, int] | int = (30, 120),
) -> tuple[bytes, int, Optional[int]]:
    """Fetch ``bytes=start-end`` and prove the server honoured the request.

    Returns ``(body, last_byte, total)``. ``last_byte`` may be lower than
    ``end`` only when the server also reports that the file ends there, which
    is a legitimate EOF and is signalled to the caller. Anything else - a
    different start, a stop before EOF, an inconsistent total, or a body that
    does not match the interval - raises :class:`BetaReadError`. A 416 without
    a ``Content-Range`` total is resolved with an independent size probe before
    being treated as EOF or as an error.
    """
    last_exc: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            r = session.get(
                url, headers={"Range": f"bytes={start}-{end}"}, timeout=timeout
            )
            if r.status_code == 416:
                # A 416 is only an EOF when the request starts at or past the
                # real end of the file. Without a known size, the server's
                # ``bytes */TOTAL`` header supplies the evidence; never treat
                # an unexplained 416 as a successful empty read.
                if total_size is not None and start >= total_size:
                    return b"", start - 1, total_size
                reported_total = _parse_unsatisfied_range(
                    r.headers.get("Content-Range")
                )
                if reported_total is not None:
                    if total_size is not None and reported_total != total_size:
                        raise BetaReadError(
                            f"server reports {reported_total} bytes, expected "
                            f"{total_size} on HTTP 416"
                        )
                    if start >= reported_total:
                        return b"", start - 1, reported_total
                else:
                    # Some endpoints return a bare 416 with no Content-Range.
                    # Probe the object size independently: a start at or past
                    # the real end is a legitimate EOF for a prefix download.
                    try:
                        actual = head_size(url, session=session)
                    except Exception:
                        actual = None
                    if actual is not None:
                        if total_size is not None and actual != total_size:
                            raise BetaReadError(
                                f"server reports {actual} bytes, expected "
                                f"{total_size} on HTTP 416"
                            )
                        if start >= actual:
                            return b"", start - 1, actual
                raise BetaReadError(
                    f"unexpected HTTP 416 for bytes={start}-{end} "
                    f"(known size {total_size})"
                )
            if r.status_code != 206:
                if r.status_code in RETRYABLE_HTTP_STATUS:
                    raise TransientBetaError(
                        f"range {start}-{end} returned HTTP {r.status_code}"
                    )
                raise BetaReadError(
                    f"range {start}-{end} returned HTTP {r.status_code}"
                )

            got_start, got_end, total = _parse_content_range(
                r.headers.get("Content-Range")
            )
            if got_start != start:
                raise BetaReadError(
                    f"Content-Range starts at {got_start}, asked {start}"
                )
            if got_end > end:
                raise BetaReadError(
                    f"Content-Range ends at {got_end}, asked at most {end}"
                )
            if total is not None:
                if total_size is not None and total != total_size:
                    raise BetaReadError(
                        f"server reports {total} bytes, expected {total_size}"
                    )
                if got_end >= total:
                    raise BetaReadError(
                        f"Content-Range end {got_end} is beyond file size {total}"
                    )

            body = r.content
            expected = got_end - got_start + 1
            if len(body) != expected:
                raise BetaReadError(
                    f"short range body for {start}-{got_end}: "
                    f"{len(body)} != {expected}"
                )

            if got_end < end:
                # The server stopped early. That is only acceptable if it also
                # says this is the end of the file; otherwise bytes are missing.
                if total is None:
                    raise BetaReadError(
                        f"range stopped at {got_end} before {end} and the "
                        f"total size is unknown"
                    )
                if got_end != total - 1:
                    raise BetaReadError(
                        f"range stopped at {got_end}, before EOF {total - 1} "
                        f"and before the requested end {end}"
                    )
            return body, got_end, total
        except BetaReadError:
            raise
        except Exception as exc:  # network errors are worth retrying
            last_exc = exc
            if attempt < attempts - 1:
                time.sleep(min(20.0, 2.0 ** (attempt + 1)))
    raise TransientBetaError(
        f"range {start}-{end} failed after {attempts} attempts: {last_exc}"
    ) from last_exc


def _ensure_prefix_once(
    url: str,
    part_path: Path,
    target_bytes: int,
    *,
    session: Optional[requests.Session] = None,
    chunk: int = 4 << 20,
    total_size: Optional[int] = None,
    attempts: int = 4,
    workers: int = 6,
    verbose: bool = False,
) -> int:
    """Grow ``part_path`` to ``target_bytes`` using resumable range requests.

    Every response is validated against the request (status, ``Content-Range``
    start/end, total size, and body length). A short body is rejected unless
    the server also reports the end of the file, in which case the prefix is
    simply complete and the loop stops.

    Up to ``workers`` non-overlapping byte ranges are requested concurrently.
    Responses are still written strictly in order, so a stalled chunk cannot
    corrupt the prefix; every request uses its own connection because
    ``requests.Session`` is not thread-safe. Set ``workers=1`` for strictly
    sequential downloads in tests or constrained environments.
    """
    part_path = Path(part_path)
    part_path.parent.mkdir(parents=True, exist_ok=True)
    if total_size is not None:
        target_bytes = min(int(target_bytes), int(total_size))
    have = part_path.stat().st_size if part_path.exists() else 0
    if have >= target_bytes:
        return have

    own = session is None
    session = session or new_session()
    known_total = total_size
    workers = max(1, int(workers))
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    pending: deque[tuple[int, int, object]] = deque()
    next_start = have

    def submit(start: int):
        end = min(start + chunk, target_bytes) - 1
        if known_total is not None:
            end = min(end, known_total - 1)
        future = (pool.submit(_fetch_prefix_chunk, new_session(), url, start,
                              end, total_size=known_total, attempts=attempts)
                  if pool is not None else None)
        return start, end, future

    try:
        with part_path.open("ab") as fh:
            while have < target_bytes:
                while len(pending) < workers and next_start < target_bytes:
                    if known_total is not None and next_start >= known_total:
                        break
                    pending.append(submit(next_start))
                    next_start += chunk
                if not pending:
                    break
                start, end, future = pending.popleft()
                if future is None:
                    body, got_end, total = _fetch_prefix_chunk(
                        session, url, start, end,
                        total_size=known_total, attempts=attempts,
                    )
                else:
                    body, got_end, total = future.result()
                if total is not None:
                    if known_total is None:
                        known_total = total
                    elif total != known_total:
                        raise BetaReadError(
                            f"file size changed during download: {known_total} "
                            f"-> {total}"
                        )
                if not body:  # 416 at EOF
                    break
                if start != have:
                    raise BetaReadError(
                        f"range starts at {start}, but the prefix ends at {have}"
                    )
                fh.write(body)
                have += len(body)
                if verbose:
                    print(
                        f"      prefix {have / 1e6:.0f}/"
                        f"{target_bytes / 1e6:.0f} MB",
                        flush=True,
                    )
                if got_end < end:  # server reported EOF: prefix is complete
                    break
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        if own:
            session.close()
    return have


def ensure_prefix(
    url: str,
    part_path: Path,
    target_bytes: int,
    *,
    session: Optional[requests.Session] = None,
    chunk: int = 4 << 20,
    total_size: Optional[int] = None,
    attempts: int = 6,
    workers: int = 6,
    retries: int = 3,
    retry_delay: float = 10.0,
    verbose: bool = False,
) -> int:
    """Grow the prefix, retrying transient network failures as a whole.

    The download is resumable from the on-disk prefix, so a DNS outage or a
    dropped connection costs only the chunks that had not completed. Retryable
    HTTP statuses (404 edge misses, throttles, 5xx) are retried as a whole;
    protocol errors (bad ranges, wrong totals) are not.
    """
    delay = retry_delay
    for attempt in range(retries + 1):
        try:
            return _ensure_prefix_once(
                url, part_path, target_bytes, session=session, chunk=chunk,
                total_size=total_size, attempts=attempts, workers=workers,
                verbose=verbose,
            )
        except TransientBetaError as exc:
            if attempt >= retries:
                raise
            if verbose:
                print(
                    f"      network hiccup; retrying in {delay:.0f}s "
                    f"({exc})",
                    flush=True,
                )
            time.sleep(delay)
            delay = min(120.0, delay * 2)
    raise AssertionError("unreachable")


def read_nifti_volumes(
    path: Path, header: NiftiHeader, volumes: Iterable[int]
) -> np.ndarray:
    """Decode selected time points from a (possibly truncated) gzipped NIfTI.

    Returns ``(len(volumes), *header.shape)`` in ``(x, y, z)`` order. Raises
    :class:`InsufficientPrefix` if the prefix stops before a requested volume.
    """
    requested = [int(v) for v in volumes]
    order = sorted(set(requested))
    out: dict[int, np.ndarray] = {}
    buf = bytearray()
    buf_start = 0
    produced = 0
    vol_bytes = header.volume_bytes
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    with Path(path).open("rb") as fh:
        for vol in order:
            need_end = header.vox_offset + (vol + 1) * vol_bytes
            while produced < need_end:
                chunk = fh.read(4 << 20)
                if not chunk:
                    raise InsufficientPrefix(
                        f"prefix ends after {produced} raw bytes, "
                        f"need {need_end} for volume {vol}"
                    )
                data = d.decompress(chunk)
                if data:
                    buf += data
                    produced += len(data)
                elif d.eof:
                    raise InsufficientPrefix(
                        f"gzip stream ended at {produced} raw bytes, "
                        f"need {need_end} for volume {vol}"
                    )
            start = header.vox_offset + vol * vol_bytes
            drop = start - buf_start
            if drop > 0:
                del buf[:drop]
                buf_start += drop
            frame = np.frombuffer(bytes(buf[:vol_bytes]), dtype=header.dtype)
            out[vol] = frame.reshape(header.shape, order="F")
    return np.stack([out[v] for v in requested]) if requested else np.empty((0,))


def percent_signal_change(raw: np.ndarray, divisor: float = 300.0) -> np.ndarray:
    """Convert stored int16 beta weights to percent signal change.

    NSD stores betas scaled by 300 (cvnlab/nsdcode divides by 300), so this is
    the only scaling applied anywhere in the pipeline.
    """
    return np.asarray(raw, dtype=np.float32) / np.float32(divisor)


def read_hdf5_voxels(
    cfg: Config,
    session: int,
    volume: int,
    voxels: np.ndarray,
    *,
    block_size: int = 1 << 20,
    cache_bytes: int = 32 << 20,
) -> np.ndarray:
    """Read ``voxels`` for one time point from the remote HDF5 beta file.

    The HDF5 dataset is ``(time, z, y, x)`` int16 - transposed relative to the
    NIfTI - so indexing must be ``dset[volume, z, y, x]``.

    This path is slow (one HTTP range request per voxel) and exists only to
    validate the fast NIfTI path.
    """
    import h5py  # imported lazily: only needed for cross-checks

    handle = HTTPRangeFile(
        cfg.betas_url(session), block_size=block_size, cache_bytes=cache_bytes
    )
    try:
        with h5py.File(handle, "r") as f:
            dset = f["betas"]
            values = [dset[int(volume), int(z), int(y), int(x)] for x, y, z in voxels]
    finally:
        handle.close()
    return np.asarray(values, dtype=np.int16)


