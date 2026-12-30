"""Tests for the small derived-results exporter (synthetic processed trees)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import export_results  # noqa: E402


def _write(path: Path, text: str = "placeholder\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_json(path: Path, payload) -> Path:
    return _write(path, json.dumps(payload, indent=2) + "\n")


def _write_bytes(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _json_strings(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _json_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _json_strings(item)
    elif isinstance(value, str):
        yield value


def _assert_no_absolute_paths(value):
    for text in _json_strings(value):
        assert not re.match(r"^[A-Za-z]:[\\/]", text), text
        assert not text.startswith("\\\\"), text


def _synthetic_tree(tmp_path: Path):
    data_root = tmp_path / "nsd-data"
    processed = data_root / "processed"
    project_root = tmp_path / "project"

    run = processed / "subj01_special100_v1"
    _write_json(run / "validation_report.json", {
        "config": {"project_root": str(project_root)},
        "outputs": {
            "fmri_v1_npy": str(run / "fmri_v1.npy"),
            "image_metadata_csv": str(run / "image_metadata.csv"),
        },
        "nested": [str(data_root / "processed" / "subj01_special100_v1" / "image_ids.npy")],
        "checks": [{"name": "example", "status": "pass", "detail": "ok"}],
    })
    # Heavy/raw files that must never be copied.
    _write_bytes(run / "fmri_v1.npy", b"npy")
    _write_bytes(run / "trial_responses.npy", b"npy")
    _write_bytes(run / "image_ids.npy", b"npy")
    _write_bytes(run / "roi_v1_mask.npz", b"npz")
    _write(run / "trial_manifest.csv", "trial\n")
    _write(run / "image_metadata.csv", "image\n")

    rsa = run / "rsa_vgg16"
    _write_json(rsa / "summary.json", {
        "n_images": 100,
        "n_pairs": 4950,
        "brain_matrix": str(run / "fmri_v1.npy"),
        "stimulus_source": (
            "https://natural-scenes-dataset.s3.amazonaws.com/nsddata_stimuli/"
            "stimuli/nsd/nsd_stimuli.hdf5"
        ),
        "stimulus_cache": str(data_root / "raw" / "stimuli" / "nsd"),
        "weights": (
            "local torchvision VGG16 checkpoint: "
            + str(data_root / "raw" / "models" / "vgg16-397923af.pth")
        ),
        "best_layer": {"layer": "conv2_1", "spearman_rho": 0.3535},
        "paired_image_bootstrap_difference": {
            "lower": -0.032,
            "upper": 0.120,
            "better_layer": "conv2_1",
            "worse_layer": "conv3_1",
        },
        "v1_noise_ceiling": {"approximate_model_correlation_ceiling": 0.708},
    })
    _write(rsa / "layer_scores.csv", "layer,spearman_rho\nconv2_1,0.3535\n")
    _write(rsa / "baselines.csv", "name,spearman_rho\npixel,0.034\n")
    _write_json(rsa / "noise_ceiling.json", {"reliability": 0.501})
    _write_bytes(rsa / "rdm_v1.npy", b"npy")
    _write_bytes(rsa / "features_conv1_1.npy", b"npy")

    figs = rsa / "figures"
    png1 = b"\x89PNG\r\n\x1a\nfigure-one"
    png2 = b"\x89PNG\r\n\x1a\nfigure-two"
    _write_bytes(figs / "rdm_v1_and_13_layers.png", png1)
    _write_bytes(figs / "rsa_scores_by_layer.png", png2)
    _write_bytes(figs / "rdm_v1_and_13_layers.pdf", b"%PDF-1.4")
    _write_json(figs / "figure_manifest.json", {
        "source": str(rsa),
        "figures": [str(figs / "rdm_v1_and_13_layers.png")],
    })
    _write(figs / "figure_image_order.csv", "position,image_id\n1,1\n")

    pool = run / "rsa_vgg16_pool1"
    _write_json(pool / "summary.json", {"brain_matrix": str(run / "fmri_v1.npy")})
    _write(pool / "layer_scores.csv", "layer,spearman_rho\nconv2_1,0.224\n")

    holdout = processed / "subj01_holdout25_v1"
    _write_json(holdout / "validation_report.json", {
        "outputs": {"fmri_v1_npy": str(holdout / "fmri_v1.npy")},
    })
    _write_json(holdout / "rsa_vgg16" / "summary.json", {
        "brain_matrix": str(holdout / "fmri_v1.npy"),
    })
    _write(holdout / "rsa_vgg16" / "layer_scores.csv", "layer,spearman_rho\n")
    _write_json(holdout / "rsa_vgg16_generalization.json", {
        "development_summary": str(run / "rsa_vgg16" / "summary.json"),
        "holdout_score_fixed_layer": 0.435,
    })
    _write(holdout / "trial_manifest.csv", "trial\n")

    cross = processed / "cross_subject_special100_v1"
    _write_json(cross / "cross_subject_rsa.json", {
        "n_subjects": 8,
        "layer_selection_counts": {"conv2_1": 8},
    })
    _write_json(cross / "cross_subject_folds.json", [
        {"subject": "subj01_special100_v1", "held_out_score": 0.3535},
    ])
    holdout_cross = processed / "cross_subject_holdout25_v1"
    _write_json(holdout_cross / "cross_subject_holdout_rsa.json", {
        "n_subjects": 4,
    })
    _write_json(holdout_cross / "cross_subject_holdout_folds.json", [])

    return data_root, project_root, png1, png2


def test_export_copies_only_curated_files_and_rewrites_json_paths(tmp_path):
    data_root, _, png1, png2 = _synthetic_tree(tmp_path)
    output = tmp_path / "results"

    copied = export_results.export_results(data_root, output)
    copied_set = {p.as_posix() for p in copied}
    expected = {
        "subj01_special100_v1/validation_report.json",
        "subj01_special100_v1/rsa_vgg16/summary.json",
        "subj01_special100_v1/rsa_vgg16/layer_scores.csv",
        "subj01_special100_v1/rsa_vgg16/baselines.csv",
        "subj01_special100_v1/rsa_vgg16/noise_ceiling.json",
        "subj01_special100_v1/rsa_vgg16/figures/rdm_v1_and_13_layers.png",
        "subj01_special100_v1/rsa_vgg16/figures/rsa_scores_by_layer.png",
        "subj01_special100_v1/rsa_vgg16_pool1/summary.json",
        "subj01_special100_v1/rsa_vgg16_pool1/layer_scores.csv",
        "subj01_holdout25_v1/validation_report.json",
        "subj01_holdout25_v1/rsa_vgg16/summary.json",
        "subj01_holdout25_v1/rsa_vgg16/layer_scores.csv",
        "subj01_holdout25_v1/rsa_vgg16_generalization.json",
        "cross_subject_special100_v1/cross_subject_rsa.json",
        "cross_subject_special100_v1/cross_subject_folds.json",
        "cross_subject_holdout25_v1/cross_subject_holdout_rsa.json",
        "cross_subject_holdout25_v1/cross_subject_holdout_folds.json",
    }
    assert copied_set == expected

    for rel in (
        "subj01_special100_v1/fmri_v1.npy",
        "subj01_special100_v1/rsa_vgg16/rdm_v1.npy",
        "subj01_special100_v1/trial_manifest.csv",
        "subj01_holdout25_v1/trial_manifest.csv",
        "subj01_special100_v1/rsa_vgg16/figures/rdm_v1_and_13_layers.pdf",
        "subj01_special100_v1/rsa_vgg16/figures/figure_manifest.json",
        "subj01_special100_v1/rsa_vgg16/figures/figure_image_order.csv",
    ):
        assert not (output / rel).exists()

    summary = json.loads(
        (output / "subj01_special100_v1/rsa_vgg16/summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["n_images"] == 100
    assert summary["best_layer"]["spearman_rho"] == pytest.approx(0.3535)
    assert summary["brain_matrix"] == "processed/subj01_special100_v1/fmri_v1.npy"
    assert summary["stimulus_source"] == (
        "https://natural-scenes-dataset.s3.amazonaws.com/nsddata_stimuli/"
        "stimuli/nsd/nsd_stimuli.hdf5"
    )
    assert summary["stimulus_cache"] == "raw/stimuli/nsd"
    assert summary["weights"] == (
        "local torchvision VGG16 checkpoint: "
        "raw/models/vgg16-397923af.pth"
    )
    _assert_no_absolute_paths(summary)

    pool_summary = json.loads(
        (output / "subj01_special100_v1/rsa_vgg16_pool1/summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert pool_summary["brain_matrix"] == (
        "processed/subj01_special100_v1/fmri_v1.npy"
    )

    report = json.loads(
        (output / "subj01_special100_v1/validation_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["outputs"]["fmri_v1_npy"] == (
        "processed/subj01_special100_v1/fmri_v1.npy"
    )
    assert report["outputs"]["image_metadata_csv"] == (
        "processed/subj01_special100_v1/image_metadata.csv"
    )
    assert report["nested"] == [
        "processed/subj01_special100_v1/image_ids.npy"
    ]
    assert report["config"]["project_root"] == "nsd-extraction"
    _assert_no_absolute_paths(report)

    generalization = json.loads(
        (output / "subj01_holdout25_v1/rsa_vgg16_generalization.json").read_text(
            encoding="utf-8"
        )
    )
    assert generalization["development_summary"] == (
        "processed/subj01_special100_v1/rsa_vgg16/summary.json"
    )
    _assert_no_absolute_paths(generalization)

    cross = json.loads(
        (output / "cross_subject_special100_v1/cross_subject_rsa.json").read_text(
            encoding="utf-8"
        )
    )
    assert cross == {"n_subjects": 8, "layer_selection_counts": {"conv2_1": 8}}

    assert (output / "subj01_special100_v1/rsa_vgg16/layer_scores.csv").read_bytes() == (
        data_root / "processed/subj01_special100_v1/rsa_vgg16/layer_scores.csv"
    ).read_bytes()
    assert (output / "subj01_special100_v1/rsa_vgg16/figures/rdm_v1_and_13_layers.png").read_bytes() == png1
    assert (output / "subj01_special100_v1/rsa_vgg16/figures/rsa_scores_by_layer.png").read_bytes() == png2

    readme = (output / "README.md").read_text(encoding="utf-8")
    rows = [
        line for line in readme.splitlines()
        if line.startswith("| `")
    ]
    assert len(rows) == len(expected)
    for rel in expected:
        assert f"`{rel}`" in readme
    assert "rsa-vgg16 --subject 1 --controls" in readme
    assert "rsa-vgg16 --subject 1 --pool-size 1" in readme
    assert "rsa-generalize --holdout-subset holdout25" in readme
    assert "rsa-cross-subject --subjects 1 2 3 4 5 6 7 8" in readme
    assert "rsa-cross-subject --subjects 1 2 5 7 --holdout" in readme
    assert "nsd-extract figures" in readme


def test_export_skips_oversized_figures(tmp_path, capsys):
    data_root = tmp_path / "nsd-data"
    figs = (
        data_root
        / "processed"
        / "subj01_special100_v1"
        / "rsa_vgg16"
        / "figures"
    )
    small = b"\x89PNG\r\n\x1a\nsmall"
    _write_bytes(figs / "rsa_scores_by_layer.png", small)
    _write_bytes(figs / "rdm_v1_and_13_layers.png", small + b"x" * 100)
    _write(
        data_root / "processed" / "subj01_special100_v1" / "rsa_vgg16" / "summary.json",
        "{}\n",
    )

    output = tmp_path / "results"
    copied = export_results.export_results(
        data_root, output, max_figure_bytes=50
    )

    assert [p.as_posix() for p in copied] == [
        "subj01_special100_v1/rsa_vgg16/figures/rsa_scores_by_layer.png",
        "subj01_special100_v1/rsa_vgg16/summary.json",
    ]
    assert (output / "subj01_special100_v1/rsa_vgg16/figures/rsa_scores_by_layer.png").is_file()
    assert not (
        output / "subj01_special100_v1/rsa_vgg16/figures/rdm_v1_and_13_layers.png"
    ).exists()
    assert "skipping oversized figure" in capsys.readouterr().err


def test_export_cli_uses_explicit_data_root_and_writes_readme(tmp_path):
    data_root, _, _, _ = _synthetic_tree(tmp_path)
    output = tmp_path / "exported"

    assert export_results.main([
        "--data-root", str(data_root),
        "--output", str(output),
    ]) == 0

    assert (output / "README.md").is_file()
    assert (
        output / "subj01_special100_v1" / "rsa_vgg16" / "summary.json"
    ).is_file()
    assert not (output / "subj01_special100_v1" / "fmri_v1.npy").exists()


def test_export_cli_requires_data_root(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("NSD_DATA_ROOT", raising=False)
    with pytest.raises(SystemExit) as excinfo:
        export_results.main(["--output", str(tmp_path / "out")])
    assert excinfo.value.code == 2
    assert "set NSD_DATA_ROOT or pass --data-root" in capsys.readouterr().err


@pytest.mark.parametrize("text", [
    "scaled by /300 as documented",
    "mean / median comparison",
])
def test_export_preserves_slashes_in_prose(tmp_path, text):
    data_root = tmp_path / "nsd-data"
    assert export_results._rewrite_string(text, data_root) == text
    source = data_root / "processed/subj01_special100_v1/validation_report.json"
    _write_json(source, {"checks": [{"detail": text}]})
    output = tmp_path / "results"
    export_results.export_results(data_root, output)
    report = json.loads(
        (output / "subj01_special100_v1/validation_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["checks"][0]["detail"] == text


def test_export_sanitizes_paths_outside_data_root(tmp_path):
    data_root = tmp_path / "nsd-data"
    project = tmp_path / "private" / "project"
    source = data_root / "processed/subj01_special100_v1/validation_report.json"
    _write_json(source, {
        "config": {"project_root": str(project)},
        "elsewhere": str(project / "file.txt"),
        "within": str(data_root / "processed" / "source.npy"),
        "relative_escape": "../private/file.txt",
        "embedded_escape": "stored at ../private/file.txt",
    })
    output = tmp_path / "results"
    export_results.export_results(data_root, output)
    report = json.loads(
        (output / "subj01_special100_v1/validation_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["config"]["project_root"] == "nsd-extraction"
    assert report["elsewhere"] == "<outside-data-root>"
    assert report["within"] == "processed/source.npy"
    assert report["relative_escape"] == "<outside-data-root>"
    assert report["embedded_escape"] == "stored at <outside-data-root>"
    assert ".." not in json.dumps(report)


def test_export_sanitizes_other_drive_paths(tmp_path):
    root = tmp_path / "nsd-data"
    other_drive = "Z:" if root.drive.upper() != "Z:" else "Y:"
    assert export_results._rewrite_string(
        other_drive + r"\private\project\file.txt", root,
    ) == "<outside-data-root>"
