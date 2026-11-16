"""NSD experimental design: flat trials -> sessions -> images.

Verified conventions (see docs/DECISIONS.md):

* ``masterordering[t]`` is a **1-based** image slot for flat trial ``t``.
* ``subjectim[subject-1, slot-1]`` is the **1-based** NSD image id (nsdId).
* ``flat_trial // 750 + 1`` is the 1-based session, ``flat_trial % 750`` the
  0-based volume index inside that session's beta file.
* ``nsd_stim_info_merged.csv`` is indexed by **0-based** nsdId and stores
  **1-based** flat trial indices (0 = image not shown to that subject).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import TRIALS_PER_SESSION
from .metadata import ExpDesign, MetadataError


@dataclass(frozen=True)
class TrialTable:
    """Flat-trial table for one subject, in flat-trial order."""

    frame: pd.DataFrame

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def nsd_ids(self) -> np.ndarray:
        return self.frame["nsd_id"].to_numpy()

    def for_images(self, image_ids: np.ndarray) -> pd.DataFrame:
        """Rows for the given 1-based nsdIds, ordered by image then repetition."""
        wanted = np.asarray(image_ids, dtype=np.int64)
        sub = self.frame[self.frame["nsd_id"].isin(wanted)].copy()
        if sub.empty:
            raise MetadataError("no trials found for the requested image ids")
        sub["image_index"] = sub["nsd_id"].map({v: i for i, v in enumerate(wanted)})
        sub["rep_index"] = sub.groupby("nsd_id").cumcount()
        return sub.sort_values(["image_index", "rep_index"]).reset_index(drop=True)


def build_trial_table(design: ExpDesign, subject: int) -> TrialTable:
    """Build the 30,000-row trial table for ``subject`` (1-based)."""
    nsd_ids = design.image_ids_for_subject(subject)
    flat = np.arange(nsd_ids.size, dtype=np.int64)
    frame = pd.DataFrame(
        {
            "flat_trial": flat,
            "session": flat // TRIALS_PER_SESSION + 1,
            "trial_in_session": flat % TRIALS_PER_SESSION,
            "image_slot": design.masterordering - 1,
            "nsd_id": nsd_ids,
            "nsd_index0": nsd_ids - 1,
        }
    )
    return TrialTable(frame)


def check_rep_counts(trials: pd.DataFrame, n_images: int, n_reps: int = 3) -> None:
    """Assert every image contributes exactly ``n_reps`` trials."""
    counts = trials.groupby("nsd_id").size()
    if len(counts) != n_images:
        raise MetadataError(
            f"expected {n_images} distinct images, found {len(counts)}"
        )
    bad = counts[counts != n_reps]
    if len(bad):
        raise MetadataError(
            f"{len(bad)} images do not have {n_reps} repetitions: "
            f"{bad.head().to_dict()}"
        )


def crosscheck_against_stim_info(
    trials: pd.DataFrame,
    stim_info: pd.DataFrame,
    subject: int,
    image_ids: np.ndarray,
) -> dict:
    """Independently verify trial mapping against the stimulus metadata CSV.

    For every requested image the CSV lists that subject's flat trial indices
    (``subjectN_rep0..2``, 1-based, 0 = absent). We require an exact
    set-equality with the trials derived from ``masterordering``; a single
    off-by-one would show up here.
    """
    rep_cols = [f"subject{subject}_rep{k}" for k in range(3)]
    checked, mismatches = 0, []
    for nsd_id in np.asarray(image_ids):
        # The CSV is indexed by 0-based nsdId, while every id in the design and
        # in special100/shared1000 is 1-based.
        expected = sorted(int(v) - 1 for v in stim_info.loc[int(nsd_id) - 1, rep_cols] if int(v) > 0)
        got = sorted(int(v) for v in trials.loc[trials.nsd_id == nsd_id, "flat_trial"])
        checked += 1
        if expected != got:
            mismatches.append({"nsd_id": int(nsd_id), "csv": expected, "design": got})
    if mismatches:
        raise MetadataError(
            f"trial mapping disagrees with stim info for {len(mismatches)} images: "
            f"{mismatches[:3]}"
        )
    return {"images_checked": checked, "mismatches": 0}


def image_metadata_frame(
    trials: pd.DataFrame,
    stim_info: pd.DataFrame,
    special_ids: np.ndarray,
) -> pd.DataFrame:
    """One row per image, in matrix row order."""
    rows = []
    for idx, nsd_id in enumerate(np.asarray(special_ids, dtype=np.int64)):
        sub = trials[trials.nsd_id == nsd_id]
        rec = stim_info.loc[int(nsd_id) - 1]
        rows.append(
            {
                "image_index": idx,
                "nsd_id": int(nsd_id),
                "nsd_index0": int(nsd_id) - 1,
                "coco_id": int(rec["cocoId"]),
                "coco_split": str(rec["cocoSplit"]),
                "shared1000": bool(rec["shared1000"]),
                "n_reps": int(len(sub)),
                "sessions": " ".join(str(s) for s in sub.session),
                "flat_trials": " ".join(str(t) for t in sub.flat_trial),
            }
        )
    return pd.DataFrame(rows)
