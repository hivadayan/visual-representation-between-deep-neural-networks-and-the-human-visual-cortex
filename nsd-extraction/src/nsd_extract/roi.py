"""ROI masks and spatial-grid validation.

The betas and every ROI file live in ``func1pt8mm``; this module refuses to
combine volumes whose shapes or affines differ, because a silent
misalignment would scramble voxel identity without any visible error.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np


class SpatialGridError(ValueError):
    """Two volumes do not share a voxel grid."""


def load_volume(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a NIfTI volume as ``(data, affine, header_shape)``.

    Data is returned with its on-disk dtype preserved (no ``get_fdata`` cast).
    """
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if data.ndim != 3:
        raise SpatialGridError(f"{path}: expected a 3-D volume, got shape {data.shape}")
    return data, np.asarray(img.affine, dtype=float), np.asarray(data.shape)


def assert_same_grid(
    shape_a, affine_a, shape_b, affine_b, *, atol: float = 1e-4, labels=("A", "B")
) -> None:
    """Raise :class:`SpatialGridError` unless two volumes share a grid."""
    if tuple(shape_a) != tuple(shape_b):
        raise SpatialGridError(
            f"{labels[0]} shape {tuple(shape_a)} != {labels[1]} shape {tuple(shape_b)}"
        )
    if not np.allclose(np.asarray(affine_a), np.asarray(affine_b), atol=atol):
        raise SpatialGridError(
            f"{labels[0]} and {labels[1]} affines differ:\n"
            f"{np.asarray(affine_a)}\nvs\n{np.asarray(affine_b)}"
        )


def roi_mask(atlas: np.ndarray, labels: tuple[int, ...]) -> np.ndarray:
    """Boolean mask of the voxels whose atlas value is in ``labels``."""
    if not labels:
        raise ValueError("at least one ROI label is required")
    mask = np.isin(atlas.astype(np.int64), np.asarray(labels, dtype=np.int64))
    if not mask.any():
        raise ValueError(f"no voxels carry labels {labels}")
    return mask


def voxel_indices(mask: np.ndarray) -> np.ndarray:
    """``(N, 3)`` integer voxel coordinates in ``(x, y, z)`` order."""
    return np.argwhere(mask).astype(np.int64)


def label_counts(atlas: np.ndarray) -> dict[int, int]:
    """Voxel count per non-negative atlas label, for reporting."""
    values, counts = np.unique(atlas.astype(np.int64), return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts) if v >= 0}


def roi_label_counts(atlas: np.ndarray, labels: tuple[int, ...]) -> dict[str, int]:
    """Voxel count for each requested label, e.g. ``{"V1v": 594, "V1d": 756}``.

    Kept separate from :func:`label_counts` so the report can show the
    per-subregion split of a merged mask instead of a single total.
    """
    counts = label_counts(atlas)
    return {f"label {int(name)}": counts.get(int(name), 0) for name in labels}
