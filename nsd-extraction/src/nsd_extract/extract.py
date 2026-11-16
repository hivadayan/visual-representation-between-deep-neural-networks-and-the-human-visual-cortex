"""Trial-level extraction: pull the needed volumes of one session and keep V1.

Each session's beta file is streamed once; only the requested time points are
materialised, and the result is cached as int16 (``n_volumes x n_voxels``) so
re-runs never touch the network again.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

from .betas import (
    InsufficientPrefix,
    NiftiHeader,
    ensure_prefix,
    parse_nifti_header,
    prefix_target,
    read_nifti_volumes,
)
from .config import Config


def read_header_from_prefix(part_path: Path) -> NiftiHeader:
    """Decompress just enough of a (possibly truncated) gzip to parse its header."""
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    with Path(part_path).open("rb") as fh:
        raw = d.decompress(fh.read(2 << 20))
    return parse_nifti_header(raw[:352])


def cache_paths(cfg: Config, session: int) -> tuple[Path, Path]:
    stem = f"betas_session{session:02d}"
    return (
        cfg.cache_dir / f"{stem}_v1.npz",
        cfg.cache_dir / f"{stem}.nii.gz.part",
    )


def extract_session(
    cfg: Config,
    session: int,
    volumes,
    mask: np.ndarray,
    *,
    force: bool = False,
    verbose: bool = True,
) -> np.ndarray:
    """Return ``(len(volumes), mask.sum())`` int16 betas for one session.

    ``volumes`` are 0-based volume indices inside ``betas_sessionXX.nii.gz``;
    rows are returned in the same order as given.
    """
    vol_list = [int(v) for v in volumes]
    if not vol_list:
        raise ValueError("no volumes requested")
    mask = np.asarray(mask, dtype=bool)
    cache, part = cache_paths(cfg, session)
    signature = {
        "session": int(session),
        "volumes": vol_list,
        "n_voxels": int(mask.sum()),
        # stable across processes (Python's hash() is salted)
        "mask_sha1": hashlib.sha1(
            np.packbits(mask).tobytes() + str(mask.shape).encode()
        ).hexdigest(),
    }

    if cache.exists() and not force:
        with np.load(cache, allow_pickle=False) as npz:
            stored = json.loads(str(npz["meta"]))
            if stored == signature:
                if verbose:
                    print(f"    session {session:02d}: cache hit")
                return npz["raw"]

    url = cfg.betas_nifti_url(session)
    factor = 1.0
    last_error = None
    for _ in range(6):
        if part.exists():
            header = read_header_from_prefix(part)
        else:
            ensure_prefix(url, part, 1 << 20)
            header = read_header_from_prefix(part)
        target = int(prefix_target(header, max(vol_list)) * factor)
        if verbose:
            print(
                f"    session {session:02d}: need volumes up to {max(vol_list)}, "
                f"prefix target {target / 1e6:.0f} MB"
            )
        ensure_prefix(url, part, target)
        try:
            stack = read_nifti_volumes(part, header, vol_list)
            raw = stack[:, mask]
            break
        except InsufficientPrefix as exc:  # prefix too short: grow and retry
            last_error = exc
            factor *= 1.25
            if verbose:
                print(f"      prefix too short ({exc}); extending")
    else:
        raise InsufficientPrefix(str(last_error))

    np.savez_compressed(
        cache,
        raw=raw,
        meta=np.array(json.dumps(signature)),
    )
    return raw
