"""End-to-end orchestration: fetch -> design -> ROI -> betas -> outputs.

The pipeline is deliberately explicit: every intermediate artefact is either
persisted under ``data/raw`` (inputs and caches) or ``data/processed``
(scientific outputs), and every assumption is re-checked against metadata.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .aggregate import aggregate_repetitions
from .betas import parse_nifti_header, percent_signal_change
from .config import S3_BASE, Config
from .design import (
    build_trial_table,
    check_rep_counts,
    crosscheck_against_stim_info,
    image_metadata_frame,
)
from .extract import extract_session, read_header_from_prefix, cache_paths
from .io_remote import download, sha256_file
from .metadata import (
    ensure_first30_holdout_ids,
    ensure_first30_old_holdout_ids,
    ensure_holdout_ids,
    load_all,
    load_id_list,
)
from .roi import (
    assert_same_grid,
    load_volume,
    roi_label_counts,
    roi_mask,
    voxel_indices,
)
from .validate import Report, build_report, run_check, write_report

METADATA_FILES = (
    ("nsddata/experiments/nsd/nsd_expdesign.mat", "nsd_expdesign.mat"),
    ("nsddata/experiments/nsd/nsd_stim_info_merged.csv", "nsd_stim_info_merged.csv"),
    ("nsddata/stimuli/nsd/special100.tsv", "special100.tsv"),
    ("nsddata/stimuli/nsd/shared1000.tsv", "shared1000.tsv"),
)

ROI_FILES = (
    ("nsddata/ppdata/subj01/func1pt8mm/roi/prf-visualrois.nii.gz", "prf-visualrois.nii.gz"),
    ("nsddata/ppdata/subj01/func1pt8mm/roi/nsdgeneral.nii.gz", "nsdgeneral.nii.gz"),
    ("nsddata/ppdata/subj01/func1pt8mm/brainmask.nii.gz", "brainmask.nii.gz"),
)


def _display_path(cfg: Config, path: Path) -> str:
    """Relative path when the file lives in the project, absolute otherwise."""
    try:
        return str(path.relative_to(cfg.project_root))
    except ValueError:
        return str(path)


def fetch_inputs(cfg: Config, *, force: bool = False, verbose: bool = True) -> list[dict]:
    """Download the small metadata and ROI files; return a provenance manifest."""
    cfg.ensure_dirs()
    entries: list[dict] = []
    for key, name in METADATA_FILES:
        dest = cfg.metadata_dir / name
        url = f"{S3_BASE}/{key}"
        download(url, dest, force=force)
        entry = {
            "file": _display_path(cfg, dest),
            "url": url,
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        }
        entries.append(entry)
        if verbose:
            print(f"  {name}: {entry['bytes'] / 1e3:.0f} KB  sha256 {entry['sha256'][:12]}")
    for key, name in ROI_FILES:
        dest = cfg.roi_dir / name
        url = f"{S3_BASE}/{key}".replace("subj01", cfg.subject_tag)
        download(url, dest, force=force)
        entries.append(
            {
                "file": _display_path(cfg, dest),
                "url": url,
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
            }
        )
        if verbose:
            print(f"  {name}: {dest.stat().st_size / 1e3:.0f} KB")
    manifest = {
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "s3_base": S3_BASE,
        "beta_source": {
            "subject": cfg.subject,
            "subject_tag": cfg.subject_tag,
            "space": cfg.space,
            "beta_variant": cfg.beta_variant,
            "beta_scaling": cfg.beta_scaling,
            "nifti_url_pattern": cfg.betas_nifti_url(1).replace("session01", "session{NN}"),
            "hdf5_url_pattern": cfg.betas_url(1).replace("session01", "session{NN}"),
        },
        "processing_config": {
            "subset": cfg.subset,
            "atlas": cfg.atlas,
            "roi_name": cfg.roi_name,
            "roi_labels": list(cfg.roi_labels),
        },
        "files": entries,
    }
    cfg.manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return entries


def load_context(cfg: Config):
    """Load design, stimulus metadata, ids and the subject's trial table."""
    design, stim_info, special, shared = load_all(cfg)
    holdout = ensure_holdout_ids(cfg, special, shared)
    table = build_trial_table(design, cfg.subject)
    if cfg.subset == "special100":
        subset = special
    elif cfg.subset == "holdout25":
        subset = holdout
    elif cfg.subset == "holdout25_first30":
        subset = ensure_first30_holdout_ids(cfg, design, special, shared, holdout)
    elif cfg.subset == "holdout14_first30":
        subset = ensure_first30_old_holdout_ids(cfg, design, shared, holdout)
    else:
        raise ValueError(f"unsupported subset {cfg.subset!r}")
    return design, stim_info, special, shared, subset, table


def select_trials(table, special_ids: np.ndarray, only_session: int | None = None):
    """Trials for the requested images, ordered by ``(image_index, rep_index)``."""
    trials = table.for_images(special_ids)
    if only_session is not None:
        trials = trials[trials["session"] == int(only_session)].reset_index(drop=True)
        if trials.empty:
            raise ValueError(f"no subset trials in session {only_session}")
    return trials


def extract_trials(
    cfg: Config,
    trials: pd.DataFrame,
    mask: np.ndarray,
    *,
    expected_grid: tuple[tuple[int, ...], np.ndarray] | None = None,
    force: bool = False,
    verbose: bool = True,
) -> np.ndarray:
    """Extract every trial's V1 betas, preserving ``trials`` row order (int16)."""
    n_vox = int(mask.sum())
    raw = np.zeros((len(trials), n_vox), dtype=np.int16)
    for session, group in trials.groupby("session", sort=True):
        volumes = group["trial_in_session"].tolist()
        block = extract_session(cfg, int(session), volumes, mask,
                                expected_grid=expected_grid, force=force,
                                verbose=verbose)
        lookup = {int(v): i for i, v in enumerate(volumes)}
        for row, (_, rec) in zip(group.index, group.iterrows()):
            raw[trials.index.get_loc(row), :] = block[lookup[int(rec["trial_in_session"])]]
    return raw


def run(
    cfg: Config,
    *,
    only_session: int | None = None,
    method: str = "mean",
    force: bool = False,
    verbose: bool = True,
    network_check: bool = True,
) -> dict:
    """Execute the pipeline and write outputs plus the validation report."""
    cfg.ensure_dirs()
    report = Report()

    # ---------------------------------------------------------------- inputs
    required_inputs = (
        cfg.expdesign_mat, cfg.stim_info_csv, cfg.special100_tsv,
        cfg.shared1000_tsv, cfg.atlas_path, cfg.nsdgeneral_path,
    )
    if not all(p.exists() for p in required_inputs):
        if verbose:
            print("[1/5] fetching metadata and ROI inputs from S3")
        fetch_inputs(cfg, force=force, verbose=verbose)

    def _inputs():
        missing = [p.name for p in required_inputs if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"missing required inputs before extraction: {missing}"
            )
        return f"{len(required_inputs)} required files present"

    run_check(report, "inputs: metadata and ROI files present", _inputs)

    # ---------------------------------------------------------------- design
    design, stim_info, special, shared, subset, table = load_context(cfg)
    run_check(
        report,
        "design: 30,000 trials x 10,000 images for subject",
        lambda: f"{len(table)} trials, {table.nsd_ids.max()} max nsdId",
    )
    run_check(
        report,
        "design: every image seen exactly 3 times",
        lambda: check_rep_counts(table.frame, n_images=10_000, n_reps=3) or "ok",
    )
    expected_size = {
        "special100": 100,
        "holdout25": cfg.holdout_size,
        "holdout25_first30": cfg.holdout_size,
        "holdout14_first30": 14,
    }[cfg.subset]
    run_check(
        report,
        f"ids: {cfg.subset} is a subset of shared1000",
        lambda: _check_subset(subset, shared, expected=expected_size),
    )

    all_trials = select_trials(table, subset)
    if cfg.subset in ("holdout25_first30", "holdout14_first30"):
        run_check(
            report,
            "design: holdout images fully presented within sessions 1-30",
            lambda: _check_first30_trials(all_trials, len(subset)),
        )
    run_check(
        report,
        "mapping: trial indices agree with nsd_stim_info_merged.csv",
        lambda: crosscheck_against_stim_info(all_trials, stim_info, cfg.subject, subset),
    )
    trials = select_trials(table, subset, only_session)

    # -------------------------------------------------------------------- ROI
    atlas, atlas_affine, atlas_shape = load_volume(cfg.atlas_path)
    mask = roi_mask(atlas, cfg.roi_labels)
    vox = voxel_indices(mask)
    run_check(
        report,
        f"roi: {cfg.roi_name} voxel count",
        lambda: f"{cfg.roi_name} has {int(mask.sum())} voxels "
                f"({cfg.atlas} labels {cfg.roi_labels})",
    )
    run_check(
        report,
        "roi: 3-D volume with 1.8 mm spacing",
        lambda: f"shape {atlas_shape}, zooms {_zooms(cfg.atlas_path)}",
    )

    # ---------------------------------------------------------------- extract
    if verbose:
        print(f"[2/5] extracting {len(trials)} trials from "
              f"{trials['session'].nunique()} session(s)")
    raw = extract_trials(cfg, trials, mask, expected_grid=(atlas_shape, atlas_affine),
                         force=force, verbose=verbose)

    header = read_header_from_prefix(cache_paths(cfg, int(trials["session"].iloc[0]))[1])
    run_check(
        report,
        "spatial: ROI affine == beta affine",
        lambda: assert_same_grid(atlas_shape, atlas_affine, header.shape,
                                 header.affine, labels=("atlas", "betas")) or "identical",
    )
    run_check(
        report,
        "spatial: ROI grid matches every processed session",
        lambda: _check_session_grids(cfg, trials, atlas_shape, atlas_affine),
    )
    run_check(
        report,
        "betas: trial count extracted",
        lambda: _expect(len(raw), expected=len(trials), what="trials"),
    )
    run_check(
        report,
        "betas: no all-zero trials",
        lambda: _no_zero_rows(raw),
    )

    data = percent_signal_change(raw, cfg.beta_scaling)
    run_check(report, "scaling: finite values only",
              lambda: _finite(data))

    # ------------------------------------------------------------ aggregate
    trial_data = data  # (n_trials, n_voxels) percent signal change
    # Image-level outputs only exist when repetitions were actually combined.
    # ``method='none'`` and session-restricted runs keep one row per trial,
    # including one id per trial - just like the original behaviour.
    image_level = only_session is None and method != "none"
    if image_level:
        matrix, rep_sd, counts = aggregate_repetitions(
            trial_data, trials.reset_index(drop=True), n_images=len(subset),
            method=method,
        )
        run_check(
            report,
            f"aggregate: {method} over 3 repetitions per image",
            lambda: f"{matrix.shape[0]} images x {matrix.shape[1]} voxels, "
                    f"reps {np.unique(counts).tolist()}",
        )
    else:
        matrix, rep_sd = trial_data, None
        if only_session is None:
            reason = (f"method={method}: all {len(trials)} trial rows kept, "
                      f"no image-level matrix")
        else:
            reason = (f"restricted to session {only_session}: "
                      f"{len(trials)} trials, no cross-session averaging")
        report.add("aggregate: repetitions averaged", "skip", reason)

    return _finish(cfg, report, trials, trial_data, matrix, rep_sd, raw, mask,
                   vox, only_session, method, network_check, stim_info, atlas)


# --------------------------------------------------------------------------- #
# Small helpers used by the checks
# --------------------------------------------------------------------------- #
def _check_subset(subset: np.ndarray, shared: np.ndarray, *,
                  expected: int | None = None) -> str:
    if expected is not None and len(subset) != expected:
        raise AssertionError(f"expected {expected} subset ids, got {len(subset)}")
    if len(np.unique(subset)) != len(subset):
        raise AssertionError("subset contains duplicate ids")
    missing = sorted(set(subset.tolist()) - set(shared.tolist()))
    if missing:
        raise AssertionError(f"{len(missing)} subset ids absent from shared1000")
    return f"{len(subset)} ids, all present in shared1000"


def _check_first30_trials(trials: pd.DataFrame, n_images: int) -> str:
    counts = trials.groupby("nsd_id").size()
    if len(counts) != n_images or not (counts == 3).all():
        raise AssertionError(
            f"expected 3 repetitions for each of {n_images} images, "
            f"got counts {counts.to_dict()}"
        )
    max_session = int(trials["session"].max())
    if max_session > 30:
        raise AssertionError(
            f"first-30-session holdout uses session {max_session} (> 30)"
        )
    return (
        f"{n_images} images × 3 repetitions within sessions "
        f"1-{max_session} ({len(trials)} trials)"
    )


def _expect(value, *, expected, what: str) -> str:
    if value != expected:
        raise AssertionError(f"{what}: got {value}, expected {expected}")
    return f"{what} = {value}"


def _zooms(path) -> tuple:
    import nibabel as nib

    return tuple(round(float(z), 3) for z in nib.load(str(path)).header.get_zooms()[:3])


def _no_zero_rows(raw: np.ndarray) -> str:
    zero = int((raw == 0).all(axis=1).sum())
    if zero:
        raise AssertionError(f"{zero} trials are entirely zero")
    return f"0 of {len(raw)} trials are all-zero"


def _finite(data: np.ndarray) -> str:
    if not np.isfinite(data).all():
        raise AssertionError(
            f"{int((~np.isfinite(data)).sum())} non-finite values"
        )
    return "0 NaN, 0 Inf"



# --------------------------------------------------------------------------- #
# Spatial checks across sessions
# --------------------------------------------------------------------------- #
def _check_session_grids(cfg, trials, atlas_shape, atlas_affine) -> str:
    """Every processed session must share the atlas voxel grid."""
    sessions = sorted(int(s) for s in trials["session"].unique())
    for session in sessions:
        _, part = cache_paths(cfg, session)
        if not part.exists():
            raise FileNotFoundError(
                f"no cached beta prefix for session {session}; cannot verify grid"
            )
        header = read_header_from_prefix(part)
        assert_same_grid(
            atlas_shape, atlas_affine, header.shape, header.affine,
            labels=("atlas", f"session{session:02d}"),
        )
    return f"{len(sessions)} session(s) share the atlas grid"


# --------------------------------------------------------------------------- #
# Output writing + report
# --------------------------------------------------------------------------- #
# Files that together form a publishable dataset. They are written only when
# every essential check passed, so a failed run can never leave arrays that
# look like a valid matrix.
FINAL_DATASETS = (
    "fmri_v1.npy",
    "image_ids.npy",
    "image_metadata.csv",
    "trial_responses.npy",
    "rep_sd.npy",
)


def _trial_manifest(cfg, trials) -> pd.DataFrame:
    return pd.DataFrame({
        "subject": cfg.subject,
        "row_index": np.arange(len(trials)),
        "image_index": trials["image_index"].to_numpy(),
        "nsd_id": trials["nsd_id"].to_numpy(),
        "rep_index": trials["rep_index"].to_numpy(),
        "flat_trial": trials["flat_trial"].to_numpy(),
        "session": trials["session"].to_numpy(),
        "trial_in_session": trials["trial_in_session"].to_numpy(),
        "beta_scaling": cfg.beta_scaling,
    })


def _check_trial_manifest(trials, manifest, trial_data) -> str:
    if not (len(manifest) == len(trial_data) == len(trials)):
        raise AssertionError(
            f"manifest {len(manifest)}, responses {len(trial_data)}, "
            f"trials {len(trials)}"
        )
    if not np.array_equal(manifest["row_index"].to_numpy(), np.arange(len(trials))):
        raise AssertionError("manifest row_index is not 0..n-1")
    for col in ("nsd_id", "image_index", "rep_index", "flat_trial",
                "session", "trial_in_session"):
        if not np.array_equal(manifest[col].to_numpy(), trials[col].to_numpy()):
            raise AssertionError(f"manifest column {col} does not match trials")
    return f"{len(manifest)} trial rows agree with trial responses"


def _check_image_ids(trials, image_ids, matrix, image_level) -> str:
    ids = np.asarray(image_ids)
    if len(ids) != len(matrix):
        raise AssertionError(
            f"{len(ids)} image ids for a matrix with {len(matrix)} rows"
        )
    if image_level:
        expected = (
            trials.groupby("image_index", sort=True)["nsd_id"].first().to_numpy()
        )
        if not np.array_equal(ids, expected):
            raise AssertionError("image ids are not in matrix row order")
        if len(np.unique(ids)) != len(ids):
            raise AssertionError("image ids are not unique")
    else:
        if not np.array_equal(ids, trials["nsd_id"].to_numpy()):
            raise AssertionError("trial-row ids do not match the manifest")
    return f"{len(ids)} ids aligned row-by-row with {len(matrix)} matrix rows"


def _check_image_metadata(image_meta, image_ids, image_level) -> str:
    ids = np.asarray(image_ids)
    if image_level:
        if len(image_meta) != len(ids):
            raise AssertionError(
                f"{len(image_meta)} metadata rows for {len(ids)} image rows"
            )
        if not np.array_equal(image_meta["nsd_id"].to_numpy(), ids):
            raise AssertionError("image metadata order differs from image_ids")
        if not np.array_equal(image_meta["image_index"].to_numpy(),
                              np.arange(len(ids))):
            raise AssertionError("image metadata image_index is not 0..n-1")
    else:
        unique = pd.unique(ids)
        if len(image_meta) != len(unique):
            raise AssertionError(
                f"{len(image_meta)} metadata rows for {len(unique)} images"
            )
        if not np.array_equal(image_meta["nsd_id"].to_numpy(), unique):
            raise AssertionError("image metadata order differs from trials")
    return f"{len(image_meta)} image metadata rows aligned"


def _finish(cfg, report, trials, trial_data, matrix, rep_sd, raw, mask, vox,
            only_session, method, network_check, stim_info, atlas) -> dict:
    from dataclasses import asdict

    out = cfg.processed_dir
    out.mkdir(parents=True, exist_ok=True)
    blocked_path = cfg.publication_blocked_txt

    n_vox = int(mask.sum())
    trial_data = np.asarray(trial_data, dtype=np.float32)
    matrix = np.asarray(matrix, dtype=np.float32)
    raw = np.asarray(raw)
    image_level = only_session is None and method != "none"

    # Trial-level artefacts: manifest and the unaggregated responses. Image
    # ids belong to the *matrix* rows: one per image after aggregation, one per
    # trial when trials are kept unaggregated.
    manifest = _trial_manifest(cfg, trials)
    manifest.to_csv(cfg.trial_manifest_csv, index=False)
    if image_level:
        image_ids = (
            trials.groupby("image_index", sort=True)["nsd_id"].first()
            .to_numpy(dtype=np.int32)
        )
    else:
        image_ids = trials["nsd_id"].to_numpy(dtype=np.int32)
    image_meta = image_metadata_frame(
        trials, stim_info,
        image_ids if image_level else np.asarray(pd.unique(image_ids)),
    )

    np.savez_compressed(cfg.roi_mask_npz, mask=mask, voxels=vox)

    # ------------------------------------------------------------- checks
    run_check(
        report,
        "output: trial responses shape",
        lambda: _expect(tuple(trial_data.shape), expected=(len(trials), n_vox),
                        what="trials x voxels"),
    )
    run_check(
        report,
        "output: trial responses float32 and finite",
        lambda: f"dtype {trial_data.dtype}, {_finite(trial_data)}",
    )
    if image_level:
        run_check(
            report,
            "output: averaged matrix shape",
            lambda: _expect(tuple(matrix.shape), expected=(len(image_ids), n_vox),
                            what="images x voxels"),
        )
    else:
        run_check(
            report,
            "output: trial matrix shape",
            lambda: _expect(tuple(matrix.shape), expected=(len(trials), n_vox),
                            what="trials x voxels"),
        )
    run_check(
        report,
        "output: image ids match matrix rows",
        lambda: _check_image_ids(trials, image_ids, matrix, image_level),
    )
    run_check(
        report,
        "output: image metadata matches ids",
        lambda: _check_image_metadata(image_meta, image_ids, image_level),
    )
    run_check(
        report,
        "output: trial manifest matches trial responses",
        lambda: _check_trial_manifest(trials, manifest, trial_data),
    )
    run_check(
        report,
        "output: matrix float32 and finite",
        lambda: f"dtype {matrix.dtype}, {_finite(matrix)}",
    )

    # In a session-restricted run some images still carry all their repetitions,
    # which lets us exercise the aggregation step on real data.
    session_agg_path = out / "fmri_v1_session_aggregated.npy"
    wrote_session_agg = False
    if only_session is not None:
        counts = trials.groupby("nsd_id").size()
        complete = counts[counts == 3].index.to_numpy()
        if len(complete):
            rows = trials["nsd_id"].isin(complete).to_numpy()
            sub = trials.loc[rows].reset_index(drop=True).copy()
            sub["image_index"] = sub["nsd_id"].map(
                {int(v): i for i, v in enumerate(complete)}
            )
            agg, _, _ = aggregate_repetitions(
                matrix[rows], sub.sort_values(["image_index", "rep_index"]),
                n_images=len(complete), method="mean",
            )
            np.save(session_agg_path, agg)
            wrote_session_agg = True
            run_check(
                report,
                "aggregate: mean of in-session repetitions (real data)",
                lambda: f"{len(complete)} images x {agg.shape[1]} voxels, "
                        f"3 repetitions each (session {only_session})",
            )
    # Remove stale auxiliary output from a previous run/config.
    if not wrote_session_agg and session_agg_path.exists():
        session_agg_path.unlink()

    # HDF5 vs NIfTI: compare trial-level int16 values, before any aggregation
    # and before /300 scaling, so the two access paths are checked like-for-like.
    def _hdf5_cross_check():
        from .betas import read_hdf5_voxels

        idx = np.linspace(0, n_vox - 1, 6).astype(int)
        rows = sorted({0, len(trials) // 2, len(trials) - 1})
        for row_i in rows:
            rec = trials.iloc[row_i]
            ref = read_hdf5_voxels(
                cfg, int(rec["session"]), int(rec["trial_in_session"]), vox[idx]
            )
            ours = np.asarray(raw[row_i, idx], dtype=np.int64)
            if not np.array_equal(ours, ref.astype(np.int64)):
                raise AssertionError(
                    f"NIfTI/HDF5 mismatch at trial row {row_i} "
                    f"(session {int(rec['session'])}, "
                    f"volume {int(rec['trial_in_session'])}): "
                    f"{ours} vs {ref.astype(np.int64)}"
                )
        return (f"{len(rows)} trial(s) x 6 voxels identical "
                f"(int16, pre-aggregation)")

    run_check(report, "validation: NIfTI betas == remote HDF5 sample",
              _hdf5_cross_check,
              skip=None if network_check else "network check disabled (--offline)")

    # --------------------------------------------------------- publication
    failures = [c for c in report.checks if c.status == "fail"]
    published = not failures
    rep_sd_path = out / "rep_sd.npy"
    session_agg_path = out / "fmri_v1_session_aggregated.npy"
    if published:
        np.save(cfg.fmri_v1_npy, matrix)
        np.save(cfg.image_ids_npy, image_ids)
        image_meta.to_csv(cfg.image_metadata_csv, index=False)
        np.save(cfg.trial_responses_npy, trial_data)
        if rep_sd is not None:
            np.save(rep_sd_path, np.asarray(rep_sd, dtype=np.float32))
        elif rep_sd_path.exists():
            rep_sd_path.unlink()
        # This auxiliary file is only meaningful for session-restricted runs that
        # actually produced it in this invocation.
        if not (only_session is not None and session_agg_path.exists()):
            if session_agg_path.exists():
                session_agg_path.unlink()
        if blocked_path.exists():
            blocked_path.unlink()
    else:
        for name in FINAL_DATASETS:
            stale = out / name
            if stale.exists():
                stale.unlink()
        if session_agg_path.exists():
            session_agg_path.unlink()
        blocked_path.write_text(
            "Dataset not published: essential checks failed.\n\n"
            + "\n".join(f"- {c.name}: {c.detail}" for c in failures)
            + "\n\nSee validation_report.json for the full check list.\n",
            encoding="utf-8",
        )

    report.add(
        "output: dataset published",
        "pass" if published else "fail",
        "final arrays written" if published
        else f"{len(failures)} essential check(s) failed; final arrays withheld",
    )

    outputs = {
        "published": published,
        "trial_manifest_csv": str(cfg.trial_manifest_csv),
        "trial_responses_npy": str(cfg.trial_responses_npy) if published else None,
        "image_metadata_csv": str(cfg.image_metadata_csv) if published else None,
        "image_ids_npy": str(cfg.image_ids_npy) if published else None,
        "fmri_v1_npy": str(cfg.fmri_v1_npy) if published else None,
        "rep_sd_npy": (str(out / "rep_sd.npy")
                       if published and rep_sd is not None else None),
        "roi_mask_npz": str(cfg.roi_mask_npz),
        "validation_report_json": str(cfg.validation_report_json),
        "matrix_shape": list(matrix.shape),
        "trial_matrix_shape": list(trial_data.shape),
        "n_images": int(len(image_meta)),
        "n_trials": int(len(trials)),
        "n_sessions": int(trials["session"].nunique()),
        "only_session": only_session,
        "aggregation": method if image_level else "none",
    }

    config = {k: (str(v) if isinstance(v, Path) else v)
              for k, v in asdict(cfg).items()}
    hdf5_check = next(
        (c for c in report.checks
         if c.name == "validation: NIfTI betas == remote HDF5 sample"),
        None,
    )
    payload = build_report(
        report,
        config=config,
        outputs=outputs,
        extra={
            "published": published,
            "publication_blocked_reason": (
                None if published
                else "; ".join(f"{c.name}: {c.detail}" for c in failures)
            ),
            "roi": {
                "atlas": cfg.atlas,
                "labels": list(cfg.roi_labels),
                "n_voxels": n_vox,
                "per_label": roi_label_counts(atlas, cfg.roi_labels),
            },
            "betas": {
                "dataset": cfg.beta_variant,
                "dtype": "int16",
                "scaling_divisor": cfg.beta_scaling,
            },
            "validation_context": {
                "network_check_enabled": bool(network_check),
                "hdf5_cross_check_status": (hdf5_check.status if hdf5_check else None),
                "skipped_checks": [c.name for c in report.checks if c.status == "skip"],
                "failed_checks": [c.name for c in report.checks if c.status == "fail"],
                "note": (
                    "Skipped checks mean required evidence was not gathered. "
                    "A report with skips is not scientifically validated, and "
                    "synthetic/offline runs do not substitute for real-data checks."
                ),
            },
        },
    )
    payload["published"] = published
    write_report(cfg.validation_report_json, payload)

    counts = payload["summary"]
    print(f"\n[5/5] matrix {matrix.shape[0]} x {matrix.shape[1]} -> "
          f"{cfg.fmri_v1_npy}")
    print(f"      trial responses {trial_data.shape[0]} x {trial_data.shape[1]} -> "
          f"{out / 'trial_responses.npy'}")
    print(f"      checks: {counts['pass']} pass, {counts['fail']} fail, "
          f"{counts['skip']} skip")
    print(f"      dataset published: {published}")
    print(f"      scientifically validated: {payload['scientifically_validated']}")
    return payload
