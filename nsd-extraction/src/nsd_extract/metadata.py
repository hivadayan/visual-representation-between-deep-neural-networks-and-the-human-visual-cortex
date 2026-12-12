"""Loaders for NSD metadata files.

Verified conventions (subject to the NSD Data Manual):

* ``nsd_expdesign.mat``
    - ``subjectim``      (8, 10000) int32, **1-based nsdIds**
    - ``masterordering`` (1, 30000) int32, **1-based slot indices** into
      ``subjectim``; index = 0-based flat trial
    - ``sharedix``       (1, 1000) int32, **1-based nsdIds** of the shared set

* ``nsd_stim_info_merged.csv``
    - row index = **0-based** nsdId (the ``nsdId`` column equals the index)
    - ``subjectN_rep0..2`` = **1-based** flat trial indices, ``0`` = absent
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

from .config import Config, N_IMAGES_TOTAL, N_TRIALS_TOTAL


class MetadataError(ValueError):
    """Raised when a metadata file violates a documented invariant."""


@dataclass(frozen=True)
class ExpDesign:
    subjectim: np.ndarray        # (8, 10000) 1-based nsdIds
    masterordering: np.ndarray   # (30000,)   1-based slots
    sharedix: np.ndarray         # (1000,)    1-based nsdIds

    def validate(self) -> "ExpDesign":
        if self.subjectim.shape != (8, 10_000):
            raise MetadataError(f"subjectim shape {self.subjectim.shape} != (8, 10000)")
        if self.subjectim.min() < 1 or self.subjectim.max() > N_IMAGES_TOTAL:
            raise MetadataError("subjectim values outside 1..73000")
        if self.masterordering.shape != (N_TRIALS_TOTAL,):
            raise MetadataError(
                f"masterordering shape {self.masterordering.shape} != ({N_TRIALS_TOTAL},)"
            )
        if self.masterordering.min() < 1 or self.masterordering.max() > 10_000:
            raise MetadataError("masterordering values outside 1..10000")
        if self.sharedix.shape != (1_000,):
            raise MetadataError(f"sharedix shape {self.sharedix.shape} != (1000,)")
        if self.sharedix.min() < 1 or self.sharedix.max() > N_IMAGES_TOTAL:
            raise MetadataError("sharedix values outside 1..73000")
        return self

    def image_ids_for_subject(self, subject: int) -> np.ndarray:
        """Return the (30000,) 1-based nsdIds in flat-trial order."""
        if not 1 <= subject <= 8:
            raise MetadataError(f"subject must be 1..8, got {subject}")
        return self.subjectim[subject - 1, self.masterordering - 1]


def load_expdesign(path: Path) -> ExpDesign:
    """Read ``nsd_expdesign.mat`` and normalise dtypes/shapes."""
    mat = sio.loadmat(Path(path))
    design = ExpDesign(
        subjectim=np.asarray(mat["subjectim"], dtype=np.int64),
        masterordering=np.ravel(np.asarray(mat["masterordering"], dtype=np.int64)),
        sharedix=np.ravel(np.asarray(mat["sharedix"], dtype=np.int64)),
    )
    return design.validate()


def load_stim_info(path: Path) -> pd.DataFrame:
    """Read the merged stimulus table indexed by 0-based nsdId."""
    df = pd.read_csv(path)
    if "nsdId" not in df.columns:
        raise MetadataError("nsdId column missing from stim info")
    if len(df) != N_IMAGES_TOTAL:
        raise MetadataError(f"stim info has {len(df)} rows, expected {N_IMAGES_TOTAL}")
    if not np.array_equal(df["nsdId"].to_numpy(), np.arange(N_IMAGES_TOTAL)):
        raise MetadataError("stim info is not ordered by 0-based nsdId")
    df = df.set_index("nsdId", drop=False)
    rep_cols = [f"subject{s}_rep{k}" for s in range(1, 9) for k in range(3)]
    missing = [c for c in rep_cols if c not in df.columns]
    if missing:
        raise MetadataError(f"missing rep columns: {missing[:4]} ...")
    return df


def load_id_list(path: Path) -> np.ndarray:
    """Read a one-column TSV of **1-based** nsdIds."""
    try:
        values = pd.read_csv(path, header=None, dtype=np.int64).iloc[:, 0].to_numpy()
    except pd.errors.EmptyDataError as exc:
        raise MetadataError(f"{path} is empty") from exc
    if values.size == 0:
        raise MetadataError(f"{path} is empty")
    if values.min() < 1 or values.max() > N_IMAGES_TOTAL:
        raise MetadataError(f"{path} contains IDs outside 1..73000")
    if len(np.unique(values)) != values.size:
        raise MetadataError(f"{path} contains duplicate IDs")
    return values


def load_all(cfg: Config) -> tuple[ExpDesign, pd.DataFrame, np.ndarray, np.ndarray]:
    """Convenience loader for design, stim info, special100 and shared1000."""
    return (
        load_expdesign(cfg.expdesign_mat),
        load_stim_info(cfg.stim_info_csv),
        load_id_list(cfg.special100_tsv),
        load_id_list(cfg.shared1000_tsv),
    )
