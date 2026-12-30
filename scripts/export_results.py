#!/usr/bin/env python3
"""Export the small, reviewable NSD result artifacts into ``results/``.

The script reads ``$NSD_DATA_ROOT/processed`` and copies only derived text and
figure files (no arrays, betas, stimulus images, or PDFs). Directory structure
below ``processed/`` is preserved, and absolute local paths inside JSON files
are rewritten relative to ``$NSD_DATA_ROOT`` when they are inside it. It also writes a ``README.md``
with one line per exported file and the command that produced it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

MAX_FIGURE_BYTES = 1_000_000

_WINDOWS_ABS = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")
_URL = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_EMBEDDED_WINDOWS_PATH = re.compile(r"(?<![A-Za-z0-9])(?P<path>[A-Za-z]:[\\/].*)$")
_POSIX_ROOT = re.compile(r"^/(?:Users|home|mnt|var|tmp|opt|data)(?:/|$)", re.I)
_EMBEDDED_POSIX_PATH = re.compile(
    r"(?<![\w/:])(?P<path>/(?:Users|home|mnt|var|tmp|opt|data)(?:/|$).*)$", re.I
)
_EMBEDDED_PARENT_PATH = re.compile(r"(?<![\w/])(?P<path>\.\.[\\/].*)$")
_RUN_RE = re.compile(
    r"^subj(?P<subject>\d+)_"
    r"(?P<subset>holdout25_first30|holdout14_first30|holdout25|special100)"
    r"_v1(?:_session(?P<session>\d+))?$"
)

FIGURE_DESCRIPTIONS = {
    "rdm_v1_and_13_layers.png": (
        "Figure 1: V1 and 13 VGG16 layer RDMs, rank-normalised on a shared "
        "0-100 percentile scale."
    ),
    "rdm_v1_and_13_layers_raw.png": (
        "Figure 2: raw 1 - r distance RDMs on one shared colour scale."
    ),
    "rdm_rank_differences_vs_v1.png": (
        "Figure 3: per-pair rank difference between each layer RDM and V1."
    ),
    "rsa_scores_by_layer.png": (
        "Figure 4: RSA Spearman rho per VGG16 layer with layer-to-layer "
        "changes, controls and a matching subject-specific V1 ceiling band."
    ),
}


def _is_absolute_path(value: str, data_root: Path) -> bool:
    root = data_root.as_posix()
    return bool(
        _WINDOWS_ABS.match(value)
        or _POSIX_ROOT.match(value)
        or (root.startswith("/") and (value == root or value.startswith(root + "/")))
    )


def _relative_to_data_root(value: str, data_root: Path) -> str:
    """Return ``value`` as a forward-slash path relative to ``data_root``."""
    if _WINDOWS_ABS.match(value):
        import ntpath

        root = str(data_root)
        if not _WINDOWS_ABS.match(root):
            root = os.path.abspath(root)
        try:
            rel = ntpath.relpath(ntpath.normpath(value), ntpath.normpath(root))
        except ValueError:
            return "<outside-data-root>"
    else:
        try:
            rel = os.path.relpath(value, str(data_root))
        except ValueError:
            return "<outside-data-root>"
    rel = rel.replace("\\", "/")
    return "<outside-data-root>" if rel == ".." or rel.startswith("../") else rel


def _rewrite_string(value: str, data_root: Path) -> str:
    if _URL.match(value):
        return value
    if value == ".." or value.startswith(("../", "..\\")):
        return "<outside-data-root>"
    if _is_absolute_path(value, data_root):
        return _relative_to_data_root(value, data_root)
    patterns = [_EMBEDDED_WINDOWS_PATH, _EMBEDDED_POSIX_PATH, _EMBEDDED_PARENT_PATH]
    root = data_root.as_posix()
    if root.startswith("/") and not _POSIX_ROOT.match(root):
        patterns.append(re.compile(
            rf"(?<![\w/:])(?P<path>{re.escape(root)}(?:/|$).*)"
        ))
    for pattern in patterns:
        match = pattern.search(value)
        if match:
            prefix = value[:match.start()]
            path = match.group("path")
            return prefix + (
                "<outside-data-root>"
                if pattern is _EMBEDDED_PARENT_PATH
                else _relative_to_data_root(path, data_root)
            )
    return value


def rewrite_json_paths(value, data_root: Path):
    """Recursively rewrite absolute local paths in decoded JSON values."""
    if isinstance(value, dict):
        rewritten = {
            key: rewrite_json_paths(item, data_root)
            for key, item in value.items()
        }
        config = rewritten.get("config")
        if isinstance(config, dict) and "project_root" in config:
            config["project_root"] = "nsd-extraction"
        return rewritten
    if isinstance(value, list):
        return [rewrite_json_paths(item, data_root) for item in value]
    if isinstance(value, str):
        return _rewrite_string(value, data_root)
    return value


def _is_noise_ceiling_file(name: str) -> bool:
    lower = name.lower()
    return (
        "noise" in lower
        and "ceiling" in lower
        and Path(name).suffix.lower() in {".json", ".csv", ".txt", ".tsv"}
    )


def _selection_kind(rel: Path) -> str | None:
    """Classify a processed-relative path, or return ``None`` to skip it."""
    name = rel.name
    parent = rel.parent.name
    parts = rel.parts

    if name == "validation_report.json":
        return "validation"
    if parent == "rsa_vgg16" or parent.startswith("rsa_vgg16_pool"):
        if name in {"layer_scores.csv", "summary.json", "baselines.csv"}:
            return "rsa"
    if name == "rsa_vgg16_generalization.json":
        return "holdout"
    if parts and parts[0].startswith("cross_subject_") and rel.suffix.lower() == ".json":
        return "cross"
    if parent == "figures" and rel.suffix.lower() == ".png":
        return "figure"
    if _is_noise_ceiling_file(name):
        return "noise"
    return None


def _parse_run(run: str) -> tuple[int, str, int | None] | None:
    match = _RUN_RE.match(run)
    if not match:
        return None
    session = match.group("session")
    return (
        int(match.group("subject")),
        match.group("subset"),
        int(session) if session is not None else None,
    )


def _extract_command(subject: int, subset: str, session: int | None) -> str:
    parts = ["nsd-extract", "extract", "--subject", str(subject)]
    if session is not None:
        parts.extend(["--only-session", str(session)])
    elif subset != "special100":
        parts.extend(["--subset", subset])
    return " ".join(parts)


def _rsa_command(subject: int, subset: str, pool_size: int | None) -> str:
    parts = ["nsd-extract", "rsa-vgg16", "--subject", str(subject)]
    if subset != "special100":
        parts.extend(["--subset", subset])
    if pool_size is not None:
        parts.extend(["--pool-size", str(pool_size)])
    elif subset == "special100":
        parts.extend(["--controls"])
    return " ".join(parts)


def _cross_subject_command(run: str) -> str:
    base = "nsd-extract rsa-cross-subject"
    if run == "cross_subject_special100_v1":
        return f"{base} --subjects 1 2 3 4 5 6 7 8"
    if run == "cross_subject_holdout25_v1":
        return f"{base} --subjects 1 2 5 7 --holdout"
    if run == "cross_subject_holdout25_first30_v1":
        return (
            f"{base} --subjects 1 2 3 4 5 6 7 8 --holdout "
            "--holdout-subset holdout25_first30"
        )
    if run == "cross_subject_holdout14_first30_v1":
        return (
            f"{base} --subjects 1 2 3 4 5 6 7 8 --holdout "
            "--holdout-subset holdout14_first30"
        )
    return f"{base} --subjects 1 2 3 4 5 6 7 8"


def describe_result(rel: Path) -> tuple[str, str]:
    """Return ``(description, command)`` for one exported result file."""
    parts = rel.parts
    run = parts[0]
    name = rel.name
    parsed = _parse_run(run)

    if name == "validation_report.json":
        if parsed is not None:
            subject, subset, session = parsed
            description = (
                f"Validation checks, counts, and provenance for {run}."
            )
            return description, _extract_command(subject, subset, session)
        return f"Validation checks, counts, and provenance for {run}.", (
            "nsd-extract extract"
        )

    if name == "rsa_vgg16_generalization.json":
        if parsed is not None:
            subject, subset, _ = parsed
            cmd = (
                "nsd-extract rsa-generalize "
                f"--holdout-subset {subset}"
            )
            if subject != 1:
                cmd += f" --holdout-dir <NSD_DATA_ROOT>/processed/{run}"
            description = (
                f"Frozen development layer scored on {subset} for subject "
                f"{subject:02d}, including its image-bootstrap interval."
            )
            return description, cmd
        return "Holdout generalization result.", (
            "nsd-extract rsa-generalize"
        )

    if parts[0].startswith("cross_subject_"):
        command = _cross_subject_command(run)
        if name.endswith("_rsa.json"):
            if "holdout" in run:
                description = (
                    "Cross-subject x cross-stimulus holdout summary: layer "
                    "selection on training subjects plus held-out scores."
                )
            else:
                description = (
                    "Eight-subject leave-one-subject-out RSA summary, paired "
                    "comparison, and controls."
                )
        else:
            description = "Per-subject leave-one-subject-out fold details."
        return description, command

    if parsed is not None:
        subject, subset, session = parsed
        parent = rel.parent.name
        if name == "summary.json":
            description = (
                f"RSA summary for {run}: layer scores, noise ceiling, and run "
                "metadata."
            )
            if parent == "rsa_vgg16" or parent.startswith("rsa_vgg16_pool"):
                pool_size = None
                match = re.match(r"rsa_vgg16_pool(\d+)$", parent)
                if match:
                    pool_size = int(match.group(1))
                return description, _rsa_command(subject, subset, pool_size)
            return description, _extract_command(subject, subset, session)
        if name == "layer_scores.csv":
            description = f"Per-layer Spearman rho against the V1 RDM for {run}."
            pool_size = None
            match = re.match(r"rsa_vgg16_pool(\d+)$", parent)
            if match:
                pool_size = int(match.group(1))
            return description, _rsa_command(subject, subset, pool_size)
        if name == "baselines.csv":
            description = (
                "Pixel, Gabor, untrained-VGG16, and permutation controls for "
                f"{run}."
            )
            return description, _rsa_command(subject, subset, None)

    if rel.parent.name == "figures" and rel.suffix.lower() == ".png":
        description = FIGURE_DESCRIPTIONS.get(
            name, f"RSA figure for {run}."
        )
        rsa_run = run
        if len(parts) >= 3 and (
            parts[1] == "rsa_vgg16" or parts[1].startswith("rsa_vgg16_pool")
        ):
            rsa_run = f"{run}/{parts[1]}"
        command = (
            "nsd-extract figures "
            f"\"<NSD_DATA_ROOT>/processed/{rsa_run}\""
        )
        return description, command

    if _is_noise_ceiling_file(name):
        description = f"V1 noise-ceiling output for {run}."
        if parsed is not None:
            subject, subset, session = parsed
            return description, _rsa_command(subject, subset, None)
        return description, "nsd-extract rsa-vgg16"

    return f"Derived result file from {run}.", (
        "nsd-extract"
    )


def write_readme(results_root: Path, copied: list[Path]) -> Path:
    """Write the one-line-per-file result index."""
    lines = [
        "# Exported results",
        "",
        "Generated by `scripts/export_results.py` from `$NSD_DATA_ROOT/processed`.",
        "JSON paths inside `$NSD_DATA_ROOT` are relative to it; outside paths "
        "are redacted and `config.project_root` is `nsd-extraction`.",
        "Arrays, betas, trial/RDM matrices, stimulus images, and PDFs "
        "are intentionally excluded.",
        "Install with `python -m pip install -e \".[rsa,figures]\"` and run "
        "pipeline commands from `nsd-extraction/`.",
        "Noise-ceiling estimates are embedded in each RSA `summary.json` under "
        "`v1_noise_ceiling`; separate noise-ceiling files are listed if present.",
        "For interpretation see [Limitations](../README.md#limitations).",
        "",
        "| File | What it is | Command that produced it |",
        "|---|---|---|",
    ]
    for rel in sorted(copied, key=lambda p: p.as_posix()):
        description, command = describe_result(rel)
        lines.append(f"| `{rel.as_posix()}` | {description} | `{command}` |")
    path = results_root / "README.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_results(
    data_root: Path,
    results_root: Path,
    *,
    max_figure_bytes: int = MAX_FIGURE_BYTES,
    write_index: bool = True,
) -> list[Path]:
    """Copy curated result files from ``data_root`` into ``results_root``."""
    data_root = Path(data_root).resolve()
    processed = data_root / "processed"
    results_root = Path(results_root)
    if not processed.is_dir():
        raise FileNotFoundError(f"missing processed directory: {processed}")

    results_root.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for src in sorted(processed.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(processed)
        kind = _selection_kind(rel)
        if kind is None:
            continue
        if kind == "figure" and src.stat().st_size > max_figure_bytes:
            print(
                f"skipping oversized figure ({src.stat().st_size} bytes): {rel}",
                file=sys.stderr,
            )
            continue
        dest = results_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix.lower() == ".json":
            data = json.loads(src.read_text(encoding="utf-8"))
            rewritten = rewrite_json_paths(data, data_root)
            dest.write_text(
                json.dumps(rewritten, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        else:
            shutil.copy2(src, dest)
        copied.append(rel)
    if write_index:
        write_readme(results_root, copied)
    return copied


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Copy small derived NSD results into the tracked results/ directory."
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="NSD data root containing processed/ (default: $NSD_DATA_ROOT)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results",
        help="destination directory (default: <repo>/results)",
    )
    args = parser.parse_args(argv)

    raw_root = args.data_root or os.environ.get("NSD_DATA_ROOT")
    if not raw_root:
        parser.error("set NSD_DATA_ROOT or pass --data-root")
    data_root = Path(raw_root)
    if not (data_root / "processed").is_dir():
        parser.error(f"processed directory not found under {data_root}")

    copied = export_results(data_root, args.output)
    print(
        f"exported {len(copied)} files to {args.output} "
        f"(README.md written)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
