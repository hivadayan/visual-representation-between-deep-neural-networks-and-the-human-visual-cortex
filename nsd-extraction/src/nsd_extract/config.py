"""Central configuration and path layout.

All pipeline paths are derived from ``project_root`` so raw inputs and processed
outputs can never be confused with each other.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
S3_BASE = "https://natural-scenes-dataset.s3.amazonaws.com"

# NSD design constants (verified against nsd_expdesign.mat).
N_SESSIONS = 40
TRIALS_PER_SESSION = 750
N_TRIALS_TOTAL = N_SESSIONS * TRIALS_PER_SESSION  # 30,000
N_IMAGES_TOTAL = 73_000

# Publicly complete session coverage for all participants stops at session 30
# for subjects 04 and 08; this defines the shared first-30-session eligibility.
FIRST30_SESSIONS = 30
SUBSETS = ("special100", "holdout25", "holdout25_first30", "holdout14_first30")
HOLDOUT_SUBSETS = ("holdout25", "holdout25_first30", "holdout14_first30")


@dataclass(frozen=True)
class Config:
    """Immutable pipeline configuration.

    Parameters
    ----------
    project_root:
        Root of the ``nsd-extraction`` project. Defaults to the directory that
        contains ``src/``.
    subject:
        1-based NSD subject index (1-8).
    space:
        Preprocessed functional space. ``func1pt8mm`` is the 1.8-mm volume that
        all beta files and ROI masks in this pipeline use.
    atlas:
        ROI atlas file name (without ``.nii.gz``) inside ``func1pt8mm/roi``.
    roi_name:
        Human-readable ROI label written into metadata.
    roi_labels:
        Integer labels in ``atlas`` that make up the ROI. For
        ``prf-visualrois``: 1 = V1v, 2 = V1d.
    beta_variant:
        Beta directory under ``nsddata_betas/ppdata/subjXX/func1pt8mm``.
    subset:
        Image subset name; one of ``SUBSETS``.
    beta_scaling:
        Divisor that converts stored int16 beta weights to percent signal
        change (NSD convention: 300).
    """

    project_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
    )
    subject: int = 1
    space: str = "func1pt8mm"
    atlas: str = "prf-visualrois"
    roi_name: str = "V1"
    roi_labels: tuple[int, ...] = (1, 2)
    beta_variant: str = "betas_fithrf_GLMdenoise_RR"
    subset: str = "special100"
    holdout_seed: int = 20261212
    holdout_size: int = 25
    first30_seed: int = 20261216
    first30_sessions: int = FIRST30_SESSIONS
    beta_scaling: float = 300.0
    # Optional suffix so a restricted re-run (e.g. one session) writes to its
    # own processed directory instead of overwriting the full-run outputs.
    run_suffix: str = ""

    # ------------------------------------------------------------------ paths
    @property
    def subject_tag(self) -> str:
        return f"subj{self.subject:02d}"

    @property
    def data_root(self) -> Path:
        """Where raw inputs and outputs live.

        Defaults to ``<project>/data``. Set ``NSD_DATA_ROOT`` to keep the
        multi-hundred-megabyte beta caches out of cloud-synced folders.
        """
        override = os.environ.get("NSD_DATA_ROOT")
        return Path(override) if override else self.project_root / "data"

    @property
    def run_tag(self) -> str:
        return f"{self.subject_tag}_{self.subset}_{self.roi_name.lower()}{self.run_suffix}"

    @property
    def raw_dir(self) -> Path:
        return self.data_root / "raw"

    @property
    def metadata_dir(self) -> Path:
        return self.raw_dir / "metadata"

    @property
    def roi_dir(self) -> Path:
        # Preserve the validated subject-01 file layout. Other subjects must
        # never overwrite or silently reuse subject-01 anatomical ROI masks.
        root = self.metadata_dir / "roi"
        return root if self.subject == 1 else root / self.subject_tag

    @property
    def cache_dir(self) -> Path:
        return self.raw_dir / "cache" / self.subject_tag

    @property
    def processed_dir(self) -> Path:
        return self.data_root / "processed" / self.run_tag

    @property
    def tests_dir(self) -> Path:
        return self.project_root / "tests"

    # --------------------------------------------------------------- metadata
    @property
    def stim_info_csv(self) -> Path:
        return self.metadata_dir / "nsd_stim_info_merged.csv"

    @property
    def expdesign_mat(self) -> Path:
        return self.metadata_dir / "nsd_expdesign.mat"

    @property
    def special100_tsv(self) -> Path:
        return self.metadata_dir / "special100.tsv"

    @property
    def holdout25_tsv(self) -> Path:
        return self.metadata_dir / "holdout25.tsv"

    @property
    def holdout25_first30_tsv(self) -> Path:
        return self.metadata_dir / "holdout25_first30.tsv"

    @property
    def holdout25_first30_selection_json(self) -> Path:
        return self.metadata_dir / "holdout25_first30_selection.json"

    @property
    def holdout14_first30_tsv(self) -> Path:
        return self.metadata_dir / "holdout14_first30.tsv"

    @property
    def holdout14_first30_selection_json(self) -> Path:
        return self.metadata_dir / "holdout14_first30_selection.json"

    @property
    def shared1000_tsv(self) -> Path:
        return self.metadata_dir / "shared1000.tsv"

    @property
    def atlas_path(self) -> Path:
        return self.roi_dir / f"{self.atlas}.nii.gz"

    @property
    def nsdgeneral_path(self) -> Path:
        return self.roi_dir / "nsdgeneral.nii.gz"

    # --------------------------------------------------------------- outputs
    @property
    def image_metadata_csv(self) -> Path:
        return self.processed_dir / "image_metadata.csv"

    @property
    def trial_manifest_csv(self) -> Path:
        return self.processed_dir / "trial_manifest.csv"

    @property
    def image_ids_npy(self) -> Path:
        return self.processed_dir / "image_ids.npy"

    @property
    def trial_responses_npy(self) -> Path:
        return self.processed_dir / "trial_responses.npy"

    @property
    def publication_blocked_txt(self) -> Path:
        return self.processed_dir / "PUBLICATION_BLOCKED.txt"

    @property
    def fmri_v1_npy(self) -> Path:
        return self.processed_dir / "fmri_v1.npy"

    @property
    def validation_report_json(self) -> Path:
        return self.processed_dir / "validation_report.json"

    @property
    def roi_mask_npz(self) -> Path:
        return self.processed_dir / "roi_v1_mask.npz"

    @property
    def manifest_json(self) -> Path:
        return self.metadata_dir / "source_manifest.json"

    # ---------------------------------------------------------------- remote
    def betas_url(self, session: int) -> str:
        """Anonymous S3 URL for one session's HDF5 beta file."""
        key = (
            f"nsddata_betas/ppdata/{self.subject_tag}/{self.space}/"
            f"{self.beta_variant}/betas_session{session:02d}.hdf5"
        )
        return f"{S3_BASE}/{key}"

    def betas_nifti_url(self, session: int) -> str:
        key = (
            f"nsddata_betas/ppdata/{self.subject_tag}/{self.space}/"
            f"{self.beta_variant}/betas_session{session:02d}.nii.gz"
        )
        return f"{S3_BASE}/{key}"

    def session_cache_path(self, session: int) -> Path:
        return self.cache_dir / f"betas_session{session:02d}_v1_int16.npy"

    def session_cache_meta_path(self, session: int) -> Path:
        return self.cache_dir / f"betas_session{session:02d}_v1_int16.json"

    def ensure_dirs(self) -> None:
        for path in (
            self.metadata_dir,
            self.roi_dir,
            self.cache_dir,
            self.processed_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


REQUIRED_METADATA = ("nsd_stim_info_merged.csv", "nsd_expdesign.mat",
                     "special100.tsv", "shared1000.tsv")

REQUIRED_ROI_FILES = ("prf-visualrois.nii.gz", "Kastner2015.nii.gz",
                      "nsdgeneral.nii.gz", "brainmask.nii.gz")
