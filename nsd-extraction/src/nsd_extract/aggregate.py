"""Combining repeated presentations of the same image.

Default: arithmetic mean across repetitions, which is what most NSD analyses
use. Per-repetition values are preserved by the caller, and the across-rep
standard deviation is returned so noise levels can be reported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def aggregate_repetitions(
    trials: np.ndarray,
    frame: pd.DataFrame,
    n_images: int,
    method: str = "mean",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse ``(n_trials, n_voxels)`` into ``(n_images, n_voxels)``.

    Parameters
    ----------
    trials:
        Matrix in the row order of ``frame``.
    frame:
        Must carry ``image_index`` and ``rep_index`` (already sorted).
    n_images:
        Expected number of distinct images.
    method:
        ``"mean"``, ``"median"`` or ``"none"`` (returns the trial matrix
        unchanged, so callers can keep all 300 rows).

    Returns
    -------
    (aggregated, sd, counts)
    """
    if len(trials) != len(frame):
        raise ValueError(f"matrix has {len(trials)} rows but frame has {len(frame)}")
    counts = frame.groupby("image_index").size().to_numpy()
    if len(counts) != n_images:
        raise ValueError(f"expected {n_images} images, found {len(counts)}")
    if len(np.unique(counts)) != 1:
        raise ValueError(f"uneven repetition counts: {np.unique(counts)}")

    if method == "none":
        return trials, np.zeros_like(trials), counts

    order = np.argsort(frame["image_index"].to_numpy(), kind="stable")
    sorted_trials = trials[order]
    blocks = sorted_trials.reshape(n_images, counts[0], trials.shape[1])
    if method == "mean":
        agg = blocks.mean(axis=1)
    elif method == "median":
        agg = np.median(blocks, axis=1)
    else:
        raise ValueError(f"unknown aggregation method: {method!r}")
    sd = blocks.std(axis=1, ddof=0)
    return agg.astype(np.float32), sd.astype(np.float32), counts
