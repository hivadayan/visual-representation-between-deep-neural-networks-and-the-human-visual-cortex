"""Trial-level extraction: pull the needed volumes of one session and keep V1.

Each session's beta file is streamed once; only the requested time points are
materialised, and the result is cached as int16 (``n_volumes x n_voxels``) so
re-runs never touch the network again.

A cache is only reused when its signature matches *and* the stored array is
structurally sound (int16, expected shape). When the caller supplies the atlas
grid, every session's beta affine is checked against it before extraction and
again before a cached array is returned, so a mask from a different space can
never be applied to a session silently.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path
from typing import Optional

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
from .roi import assert_same_grid


def read_header_from_prefix(part_path: Path) -> NiftiHeader:
    """Decompress just enough of a (possibly truncated) gzip to parse its header."""
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    with Path(part_path).open("rb") as fh:
        raw = d.decompress(fh.read(2 << 20))
    return parse_nifti_header(raw[:352])


def cache_paths(cfg: Config, session: int) -> tuple[Path, Path]:
    """Paths for one session's extracted cache and its compressed source prefix.

    The compressed prefix is a resumable copy of a specific remote beta file, so
    its path must identify that source exactly. The path therefore includes the
    exact source URL identity as well as subject/space/variant/session, ensuring
    that bytes from a different source can never be reused.
    """
    url = cfg.betas_nifti_url(session)
    src = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
    stem = f"betas_{cfg.space}_{cfg.beta_variant}_session{int(session):02d}_{src}"
    return (
        cfg.cache_dir / f"{stem}_v1.npz",
        cfg.cache_dir / f"{stem}.nii.gz.part",
    )


def grid_signature(shape, affine) -> dict:
    """Stable description of a voxel grid, for cache invalidation."""
    return {
        "grid_shape": [int(v) for v in shape],
        "grid_sha1": hashlib.sha1(
            np.asarray(shape, dtype=np.int64).tobytes()
            + np.asarray(affine, dtype=np.float64).tobytes()
        ).hexdigest(),
    }


def _validate_grid(header: NiftiHeader, expected_grid, label: str) -> None:
    shape, affine = expected_grid
    assert_same_grid(shape, affine, header.shape, header.affine,
                     labels=(label, "betas"))


def _load_cached(
    cache: Path,
    signature: dict,
    n_volumes: int,
    n_voxels: int,
    expected_grid,
    part: Path,
) -> Optional[np.ndarray]:
    """Return a validated cached array, or ``None`` if the cache is unusable.

    A cache that fails a *structural* check is discarded (the data will be
    re-extracted), but a grid mismatch is raised: it means the atlas and the
    beta file disagree, which re-downloading cannot fix.
    """
    try:
        with np.load(cache, allow_pickle=False) as npz:
            stored = json.loads(str(npz["meta"]))
            if stored != signature:
                return None
            raw = npz["raw"]
            if raw.dtype != np.int16:
                return None
            if raw.shape != (n_volumes, n_voxels):
                return None
            if not np.isfinite(raw).all():
                return None
    except (OSError, ValueError, KeyError):
        return None

    if expected_grid is not None and part.exists():
        _validate_grid(read_header_from_prefix(part), expected_grid,
                       "atlas")
    return raw


def extract_session(
    cfg: Config,
    session: int,
    volumes,
    mask: np.ndarray,
    *,
    expected_grid: Optional[tuple[tuple[int, ...], np.ndarray]] = None,
    force: bool = False,
    verbose: bool = True,
) -> np.ndarray:
    """Return ``(len(volumes), mask.sum())`` int16 betas for one session.

    ``volumes`` are 0-based volume indices inside ``betas_sessionXX.nii.gz``;
    rows are returned in the same order as given. ``expected_grid`` is the
    atlas ``(shape, affine)``; when given, the beta grid must match it.
    """
    vol_list = [int(v) for v in volumes]
    if not vol_list:
        raise ValueError("no volumes requested")
    mask = np.asarray(mask, dtype=bool)
    n_voxels = int(mask.sum())
    cache, part = cache_paths(cfg, session)
    url = cfg.betas_nifti_url(session)
    signature = {
        "subject": int(cfg.subject),
        "space": cfg.space,
        "beta_variant": cfg.beta_variant,
        "source_url": url,
        "session": int(session),
        "volumes": vol_list,
        "n_voxels": n_voxels,
        # stable across processes (Python's hash() is salted)
        "mask_sha1": hashlib.sha1(
            np.packbits(mask).tobytes() + str(mask.shape).encode()
        ).hexdigest(),
    }
    if expected_grid is not None:
        signature.update(grid_signature(*expected_grid))

    if cache.exists() and not force:
        raw = _load_cached(cache, signature, len(vol_list), n_voxels,
                           expected_grid, part)
        if raw is not None:
            if verbose:
                print(f"    session {session:02d}: cache hit ({cfg.beta_variant})")
            return raw

    factor = 1.0
    last_error = None
    for _ in range(6):
        try:
            if not part.exists():
                ensure_prefix(url, part, 1 << 20)
            header = read_header_from_prefix(part)
        except zlib.error as exc:
            # Even a damaged prefix's first blocks may contain a readable
            # header; handle both early and late gzip corruption.
            try:
                part.unlink()
            except PermissionError as locked:
                raise RuntimeError(
                    f"corrupt beta prefix {part} is in use by another process; "
                    "stop the other extraction before retrying"
                ) from locked
            last_error = exc
            factor = 1.0
            continue
        if expected_grid is not None:
            _validate_grid(header, expected_grid, "atlas")
        target = int(prefix_target(header, max(vol_list)) * factor)
        if verbose:
            print(
                f"    session {session:02d}: need volumes up to {max(vol_list)}, "
                f"prefix target {target / 1e6:.0f} MB"
            )
        ensure_prefix(url, part, target, verbose=verbose)
        try:
            stack = read_nifti_volumes(part, header, vol_list)
            raw = stack[:, mask]
            break
        except (InsufficientPrefix, zlib.error) as exc:
            # A killed process or interrupted transfer can leave a partial
            # prefix with the expected size but invalid gzip blocks.  Do not
            # append to it: discard only this session's prefix and restart it
            # through the validated range downloader.
            if isinstance(exc, zlib.error) and part.exists():
                try:
                    part.unlink()
                except PermissionError as locked:
                    raise RuntimeError(
                        f"corrupt beta prefix {part} is in use by another process; "
                        "stop the other extraction before retrying"
                    ) from locked
                factor = 1.0
            # prefix too short: grow and retry; corrupt prefix: redownload
            last_error = exc
            factor *= 1.25
            if verbose:
                print(f"      invalid/short prefix ({exc}); retrying")
    else:
        raise InsufficientPrefix(str(last_error))

    if raw.shape != (len(vol_list), n_voxels):
        raise InsufficientPrefix(
            f"decoded stack has shape {raw.shape}, expected "
            f"{(len(vol_list), n_voxels)}"
        )

    np.savez_compressed(
        cache,
        raw=raw,
        meta=np.array(json.dumps(signature)),
    )
    return raw
