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
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import requests

from .config import Config
from .io_remote import HTTPRangeFile, new_session

# NSD func1pt8mm grid: 81 x 104 x 83 voxels at 1.8 mm.
SPATIAL_SHAPE = (81, 104, 83)
NIFTI_DTYPES = {2: "u1", 4: "<i2", 8: "<i4", 16: "<f4", 64: "<f8", 512: "<u2"}


class BetaReadError(IOError):
    """The beta file could not be read as expected."""


class InsufficientPrefix(BetaReadError):
    """The cached compressed prefix does not reach the requested volume."""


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
    if shape != SPATIAL_SHAPE:
        raise BetaReadError(f"unexpected spatial shape {shape}, expected {SPATIAL_SHAPE}")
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


def _content_range_end(value: Optional[str]) -> Optional[int]:
    """Return the last byte index from a ``Content-Range`` header, if parseable."""
    if not value or "/" not in value:
        return None
    span = value.split(" ", 1)[-1].split("/")[0]
    _, _, last = span.partition("-")
    try:
        return int(last)
    except ValueError:
        return None


def ensure_prefix(
    url: str,
    part_path: Path,
    target_bytes: int,
    *,
    session: Optional[requests.Session] = None,
    chunk: int = 32 << 20,
    total_size: Optional[int] = None,
) -> int:
    """Grow ``part_path`` to ``target_bytes`` using resumable range requests."""
    part_path = Path(part_path)
    part_path.parent.mkdir(parents=True, exist_ok=True)
    have = part_path.stat().st_size if part_path.exists() else 0
    if total_size is not None:
        target_bytes = min(target_bytes, total_size)
    if have >= target_bytes:
        return have

    own = session is None
    session = session or new_session()
    try:
        with part_path.open("ab") as fh:
            while have < target_bytes:
                end = min(target_bytes, have + chunk) - 1
                r = session.get(
                    url, headers={"Range": f"bytes={have}-{end}"}, timeout=600
                )
                if r.status_code != 206:
                    raise BetaReadError(
                        f"range {have}-{end} returned HTTP {r.status_code}"
                    )
                data = r.content
                expected = end - have + 1
                if len(data) != expected:
                    # A shorter body is only acceptable when the server also
                    # signals that the file ends early (we hit EOF).
                    if _content_range_end(r.headers.get("Content-Range")) == have + len(data) - 1:
                        fh.write(data)
                        have += len(data)
                        break
                    raise BetaReadError(
                        f"short range body for {have}-{end}: "
                        f"{len(data)} != {expected}"
                    )
                fh.write(data)
                have += len(data)
    finally:
        if own:
            session.close()
    return have


def read_nifti_volumes(
    path: Path, header: NiftiHeader, volumes: Iterable[int]
) -> np.ndarray:
    """Decode selected time points from a (possibly truncated) gzipped NIfTI.

    Returns ``(len(volumes), 81, 104, 83)`` in ``(x, y, z)`` order. Raises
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


