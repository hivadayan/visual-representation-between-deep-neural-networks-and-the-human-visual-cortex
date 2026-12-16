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

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

from .config import (
    Config,
    FIRST30_SESSIONS,
    N_IMAGES_TOTAL,
    N_TRIALS_TOTAL,
    TRIALS_PER_SESSION,
)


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


def select_holdout_ids(
    special: np.ndarray,
    shared: np.ndarray,
    *,
    size: int = 25,
    seed: int = 20261212,
) -> np.ndarray:
    """Select IDs from shared1000 excluding special100, without response data."""
    candidates = np.array(
        sorted(set(np.asarray(shared).tolist()) - set(np.asarray(special).tolist())),
        dtype=np.int64,
    )
    if size < 1 or size > len(candidates):
        raise MetadataError(f"holdout size {size} is outside 1..{len(candidates)}")
    return np.sort(np.random.default_rng(seed).choice(
        candidates, size=size, replace=False
    ))


def ensure_holdout_ids(cfg: Config, special: np.ndarray, shared: np.ndarray) -> np.ndarray:
    """Create or verify the deterministic holdout ID list."""
    selected = select_holdout_ids(
        special, shared, size=cfg.holdout_size, seed=cfg.holdout_seed
    )
    if cfg.holdout25_tsv.exists():
        existing = load_id_list(cfg.holdout25_tsv)
        if not np.array_equal(existing, selected):
            raise MetadataError("existing holdout25.tsv does not match its seed/size")
    else:
        cfg.holdout25_tsv.write_text(
            "\n".join(str(int(v)) for v in selected) + "\n", encoding="utf-8"
        )
    return selected


def _id_list_sha256(ids: np.ndarray) -> str:
    payload = ("\n".join(str(int(v)) for v in ids) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def first30_eligible_ids(
    design: ExpDesign,
    shared: np.ndarray,
    *,
    n_sessions: int = FIRST30_SESSIONS,
) -> np.ndarray:
    """Shared images with all three repetitions in sessions 1..n for all subjects."""
    if not 1 <= int(n_sessions) <= 40:
        raise MetadataError(f"n_sessions must be within 1..40, got {n_sessions}")
    n_trials = int(n_sessions) * TRIALS_PER_SESSION
    common: set[int] | None = None
    for subject in range(1, 9):
        early = design.image_ids_for_subject(subject)[:n_trials]
        ids, counts = np.unique(early, return_counts=True)
        triple = set(ids[counts == 3].tolist())
        common = triple if common is None else common & triple
    return np.array(
        sorted((common or set()) & set(np.asarray(shared).tolist())),
        dtype=np.int64,
    )


def first30_untouched_pool_ids(
    design: ExpDesign,
    special: np.ndarray,
    shared: np.ndarray,
    excluded: np.ndarray,
    *,
    n_sessions: int = FIRST30_SESSIONS,
) -> np.ndarray:
    """First-30-session eligible images excluding special100 and prior holdout IDs."""
    eligible = set(first30_eligible_ids(design, shared, n_sessions=n_sessions).tolist())
    return np.array(
        sorted(
            eligible
            - set(np.asarray(special).tolist())
            - set(np.asarray(excluded).tolist())
        ),
        dtype=np.int64,
    )


def select_first30_holdout_ids(
    design: ExpDesign,
    special: np.ndarray,
    shared: np.ndarray,
    excluded: np.ndarray,
    *,
    size: int = 25,
    seed: int = 20261216,
    n_sessions: int = FIRST30_SESSIONS,
) -> np.ndarray:
    """Seeded random sample without replacement from the untouched eligible pool."""
    pool = first30_untouched_pool_ids(
        design, special, shared, excluded, n_sessions=n_sessions
    )
    if size < 1 or size > len(pool):
        raise MetadataError(
            f"first30 holdout size {size} is outside 1..{len(pool)}"
        )
    return np.sort(
        np.random.default_rng(seed).choice(pool, size=size, replace=False)
    )


def select_first30_old_holdout_ids(
    design: ExpDesign,
    shared: np.ndarray,
    old_holdout: np.ndarray,
    *,
    n_sessions: int = FIRST30_SESSIONS,
) -> np.ndarray:
    """Original holdout25 images fully presented in sessions 1..n for all subjects."""
    eligible = set(first30_eligible_ids(design, shared, n_sessions=n_sessions).tolist())
    return np.array(
        sorted(v for v in np.asarray(old_holdout).tolist() if int(v) in eligible),
        dtype=np.int64,
    )


def _write_or_verify_text(path: Path, text: str, label: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise MetadataError(f"existing {label} does not match deterministic selection")
        return
    path.write_text(text, encoding="utf-8")


def _selection_provenance(
    *,
    subset: str,
    rule: str,
    image_ids: np.ndarray,
    pool: np.ndarray,
    n_sessions: int,
    seed: int | None,
    excluded: dict[str, list[int]] | None = None,
) -> dict:
    return {
        "subset": subset,
        "selection_rule": rule,
        "eligibility": (
            f"shared1000 images with exactly 3 repetitions in sessions "
            f"1-{n_sessions} for each of subjects 1-8"
        ),
        "n_sessions": int(n_sessions),
        "size": int(len(image_ids)),
        "seed": seed,
        "exclusions": excluded or {},
        "eligible_pool_size": int(len(pool)),
        "eligible_pool_sha256": _id_list_sha256(pool),
        "image_ids": [int(v) for v in image_ids],
    }


def ensure_first30_holdout_ids(
    cfg: Config,
    design: ExpDesign,
    special: np.ndarray,
    shared: np.ndarray,
    old_holdout: np.ndarray,
) -> np.ndarray:
    """Create or verify the new seeded 25-image first-30-session holdout."""
    selected = select_first30_holdout_ids(
        design, special, shared, old_holdout,
        size=cfg.holdout_size, seed=cfg.first30_seed,
        n_sessions=cfg.first30_sessions,
    )
    pool = first30_untouched_pool_ids(
        design, special, shared, old_holdout, n_sessions=cfg.first30_sessions
    )
    _write_or_verify_text(
        cfg.holdout25_first30_tsv,
        "\n".join(str(int(v)) for v in selected) + "\n",
        "holdout25_first30.tsv",
    )
    provenance = _selection_provenance(
        subset="holdout25_first30",
        rule=(
            "seeded random sample without replacement from the first-30-session-"
            "eligible shared pool outside special100 and the original holdout25"
        ),
        image_ids=selected,
        pool=pool,
        n_sessions=cfg.first30_sessions,
        seed=cfg.first30_seed,
        excluded={
            "special100": [int(v) for v in special],
            "holdout25": [int(v) for v in old_holdout],
        },
    )
    _write_or_verify_text(
        cfg.holdout25_first30_selection_json,
        json.dumps(provenance, indent=2) + "\n",
        "holdout25_first30_selection.json",
    )
    return selected


def ensure_first30_old_holdout_ids(
    cfg: Config,
    design: ExpDesign,
    shared: np.ndarray,
    old_holdout: np.ndarray,
) -> np.ndarray:
    """Create or verify the availability-matched subset of the original holdout25."""
    selected = select_first30_old_holdout_ids(
        design, shared, old_holdout, n_sessions=cfg.first30_sessions
    )
    if len(selected) == 0:
        raise MetadataError("no original holdout25 image is eligible in sessions 1-30")
    pool = first30_eligible_ids(
        design, shared, n_sessions=cfg.first30_sessions
    )
    _write_or_verify_text(
        cfg.holdout14_first30_tsv,
        "\n".join(str(int(v)) for v in selected) + "\n",
        "holdout14_first30.tsv",
    )
    provenance = _selection_provenance(
        subset="holdout14_first30",
        rule=(
            "subset of the original holdout25 IDs that have all three repetitions "
            "within sessions 1-30 for all eight subjects; no new selection"
        ),
        image_ids=selected,
        pool=pool,
        n_sessions=cfg.first30_sessions,
        seed=None,
        excluded={"original_holdout25_not_eligible": [
            int(v) for v in np.asarray(old_holdout).tolist()
            if int(v) not in set(selected.tolist())
        ]},
    )
    _write_or_verify_text(
        cfg.holdout14_first30_selection_json,
        json.dumps(provenance, indent=2) + "\n",
        "holdout14_first30_selection.json",
    )
    return selected


def load_all(cfg: Config) -> tuple[ExpDesign, pd.DataFrame, np.ndarray, np.ndarray]:
    """Convenience loader for design, stim info, special100 and shared1000."""
    return (
        load_expdesign(cfg.expdesign_mat),
        load_stim_info(cfg.stim_info_csv),
        load_id_list(cfg.special100_tsv),
        load_id_list(cfg.shared1000_tsv),
    )
