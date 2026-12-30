"""Offline checks for selective byte-range stimulus retrieval and RSA math."""

import json
import hashlib
import csv
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from nsd_extract import rsa
from nsd_extract import model_weights
from nsd_extract.rsa import compare_rdms, correlation_rdm
from nsd_extract.stimuli import aligned_ids, fetch_stimuli


def test_selective_remote_stimuli_and_cache(tmp_path, range_server):
    url, set_payload, _ = range_server
    images = np.arange(4 * 3 * 4 * 3, dtype=np.uint8).reshape((4, 3, 4, 3))
    h5path = tmp_path / "sample.hdf5"
    with h5py.File(h5path, "w") as h5:
        h5.create_dataset("imgBrick", data=images)
    set_payload(h5path.read_bytes())
    ids = np.array([4, 1, 3], dtype=np.int32)
    cache = tmp_path / "stimuli"
    paths = fetch_stimuli(ids, cache, source=url, expected_shape=(3, 4, 3))
    assert [p.name for p in paths] == ["nsd_00004.png", "nsd_00001.png", "nsd_00003.png"]
    for path, nsd_id in zip(paths, ids):
        with Image.open(path) as image:
            np.testing.assert_array_equal(np.asarray(image), images[nsd_id - 1])
    manifest = json.loads((cache / "stimulus_manifest.json").read_text())
    assert manifest["images"]["4"]["nsd_index0"] == 3
    paths[0].write_bytes(b"corrupt")
    again = fetch_stimuli(ids, cache, source=url, expected_shape=(3, 4, 3))
    with Image.open(again[0]) as image:
        np.testing.assert_array_equal(np.asarray(image), images[3])
    # A complete verified cache is reusable even when the source is unreachable.
    _, _, set_mode = range_server
    set_mode("not_found")
    warm = fetch_stimuli(ids, cache, source=url, expected_shape=(3, 4, 3))
    assert warm == again


def test_stimuli_reject_invalid_ids_and_layout(tmp_path):
    with pytest.raises(ValueError, match="1-based"):
        fetch_stimuli(np.array([0, 1]), tmp_path)
    with pytest.raises(ValueError, match="1-based"):
        fetch_stimuli(np.array([2, 2]), tmp_path)
    source = tmp_path / "chunked.hdf5"
    with h5py.File(source, "w") as h5:
        h5.create_dataset("imgBrick", shape=(3, 2, 2, 3), dtype="uint8", chunks=True)
    with pytest.raises(ValueError, match="layout changed"):
        fetch_stimuli(np.array([1]), tmp_path / "cache", source=source,
                      expected_shape=(2, 2, 3))


def test_alignment_requires_image_level_published_run(tmp_path):
    ids = np.arange(1, 101, dtype=np.int32)
    np.save(tmp_path / "image_ids.npy", ids)
    np.save(tmp_path / "fmri_v1.npy", np.ones((100, 1350), dtype=np.float32))
    pd.DataFrame({"nsd_id": ids, "nsd_index0": ids - 1}).to_csv(
        tmp_path / "image_metadata.csv", index=False)
    report = tmp_path / "validation_report.json"
    report.write_text(json.dumps({"published": True, "outputs": {"aggregation": "mean"}}))
    np.testing.assert_array_equal(aligned_ids(tmp_path), ids)
    pd.DataFrame({"nsd_id": ids[::-1], "nsd_index0": ids[::-1] - 1}).to_csv(
        tmp_path / "image_metadata.csv", index=False)
    with pytest.raises(ValueError, match="not aligned"):
        aligned_ids(tmp_path)
    report.write_text(json.dumps({"published": False, "outputs": {"aggregation": "mean"}}))
    with pytest.raises(ValueError, match="published"):
        aligned_ids(tmp_path)


def test_correlation_rdm_and_spearman():
    x = np.array([[1, 2, 3], [3, 2, 1], [1, 3, 2]], dtype=np.float32)
    rdm = correlation_rdm(x)
    assert rdm.shape == (3, 3)
    np.testing.assert_allclose(rdm, rdm.T, atol=1e-7)
    np.testing.assert_array_equal(rdm.diagonal(), np.zeros(3))
    assert rdm[0, 1] == pytest.approx(2)
    assert compare_rdms(rdm, rdm) == pytest.approx(1)
    with pytest.raises(ValueError, match="constant"):
        correlation_rdm(np.ones((3, 3)))


def test_full_rsa_output_alignment_offline(tmp_path, monkeypatch):
    ids = np.arange(1, 101, dtype=np.int32)
    rng = np.random.default_rng(42)
    brain = rng.normal(size=(100, 1350)).astype(np.float32)
    np.save(tmp_path / "image_ids.npy", ids)
    np.save(tmp_path / "fmri_v1.npy", brain)
    pd.DataFrame({"nsd_id": ids, "nsd_index0": ids - 1}).to_csv(
        tmp_path / "image_metadata.csv", index=False)
    (tmp_path / "validation_report.json").write_text(json.dumps({
        "published": True, "outputs": {"aggregation": "mean"},
    }))

    def fake_fetch(requested, cache_dir, **kwargs):
        np.testing.assert_array_equal(requested, ids)
        return [cache_dir / f"nsd_{n:05d}.png" for n in ids]

    calls = []

    def fake_extract(paths, **kwargs):
        assert len(paths) == 100
        calls.append(kwargs["pool_size"])
        return {name: rng.normal(size=(100, 16)).astype(np.float32)
                for name in rsa.LAYER_NAMES}

    monkeypatch.setattr(rsa, "fetch_stimuli", fake_fetch)
    monkeypatch.setattr(rsa, "extract_vgg16", fake_extract)
    summary = rsa.run_vgg16_rsa(tmp_path, tmp_path / "cache")
    out = tmp_path / "rsa_vgg16"
    assert summary["n_layers"] == 13
    assert summary["n_pairs"] == 4950
    paired = summary["paired_image_bootstrap_difference"]
    assert paired["seed"] == 20261212
    assert paired["replicates"] == 2000
    assert paired["interval"] == [paired["lower"], paired["upper"]]
    assert paired["lower"] <= paired["upper"]
    assert paired["better_layer"] == summary["best_layer"]["layer"]
    np.testing.assert_array_equal(np.load(out / "image_ids.npy"), ids)
    assert np.load(out / "rdm_v1.npy").shape == (100, 100)
    assert np.load(out / "rdm_conv1_1.npy").shape == (100, 100)
    assert np.load(out / "features_conv1_1.npy").shape == (100, 16)
    assert len(pd.read_csv(out / "layer_scores.csv")) == 13
    rsa.run_vgg16_rsa(tmp_path, tmp_path / "cache")
    assert calls == [7], "same IDs and configuration must reuse features"

    # A complete 100-image set in a different row order must not reuse cached
    # features from the original ordering.
    reordered = ids[::-1].copy()
    np.save(tmp_path / "image_ids.npy", reordered)
    pd.DataFrame({"nsd_id": reordered, "nsd_index0": reordered - 1}).to_csv(
        tmp_path / "image_metadata.csv", index=False)
    monkeypatch.setattr(rsa, "fetch_stimuli", lambda requested, cache_dir, **kwargs:
                        [cache_dir / f"nsd_{n:05d}.png" for n in requested])
    rsa.run_vgg16_rsa(tmp_path, tmp_path / "cache")
    assert calls == [7, 7], "different IDs must re-extract features"
    np.testing.assert_array_equal(np.load(out / "image_ids.npy"), reordered)

    rsa.run_vgg16_rsa(tmp_path, tmp_path / "cache", pool_size=1)
    assert calls == [7, 7, 1]
    assert (tmp_path / "rsa_vgg16_pool1" / "summary.json").exists()
    assert (out / "summary.json").exists(), "pooling sensitivity must preserve baseline"


@pytest.mark.parametrize("broken_summary", ["not JSON", "unreadable"])
def test_corrupt_summary_recomputes_cached_features(tmp_path, monkeypatch, broken_summary):
    ids = np.arange(1, 11, dtype=np.int32)
    rng = np.random.default_rng(42)
    np.save(tmp_path / "image_ids.npy", ids)
    np.save(tmp_path / "fmri_v1.npy", rng.normal(size=(10, 8)).astype(np.float32))
    pd.DataFrame({"nsd_id": ids, "nsd_index0": ids - 1}).to_csv(
        tmp_path / "image_metadata.csv", index=False,
    )
    (tmp_path / "validation_report.json").write_text(json.dumps({
        "published": True, "outputs": {"aggregation": "mean"},
    }))
    out = tmp_path / "rsa_vgg16"
    out.mkdir()
    summary_path = out / "summary.json"
    summary_path.write_text(broken_summary, encoding="utf-8")
    np.save(out / "image_ids.npy", ids)
    monkeypatch.setattr(rsa, "fetch_stimuli", lambda requested, cache_dir, **kwargs: [
        cache_dir / f"nsd_{int(n):05d}.png" for n in requested
    ])
    original_read_text = Path.read_text
    if broken_summary == "unreadable":
        def fail_summary_read(path, *args, **kwargs):
            if path == summary_path:
                raise OSError("summary unavailable")
            return original_read_text(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", fail_summary_read)

    calls = []

    def fake_extract(paths, **kwargs):
        calls.append(len(paths))
        return {name: rng.normal(size=(10, 9)).astype(np.float32)
                for name in rsa.LAYER_NAMES}

    monkeypatch.setattr(rsa, "extract_vgg16", fake_extract)
    result = rsa.run_vgg16_rsa(tmp_path, tmp_path / "cache", n_bootstrap=20)
    assert calls == [10]
    assert result["n_images"] == 10
    assert np.load(out / "features_conv1_1.npy").shape == (10, 9)


def test_generalization_reuses_frozen_development_result(tmp_path, monkeypatch):
    dev, test = tmp_path / "development", tmp_path / "holdout"
    baseline = dev / "rsa_vgg16"
    baseline.mkdir(parents=True)
    test.mkdir()
    dev_ids = np.arange(1, 101, dtype=np.int32)
    test_ids = np.arange(101, 126, dtype=np.int32)
    np.save(baseline / "image_ids.npy", dev_ids)
    (baseline / "summary.json").write_text(json.dumps({
        "n_images": 100,
        "best_layer": {"layer": "conv2_1", "spearman_rho": 0.35},
        "stimulus_source": rsa.STIMULI_URL,
        "spatial_pooling": "adaptive average pool 7x7",
        "weights_sha256": None,
    }))
    monkeypatch.setattr(rsa, "aligned_ids",
                        lambda directory: dev_ids if directory == dev else test_ids)
    calls = []

    def fake_run(directory, cache, **kwargs):
        calls.append(directory)
        return {
            "n_images": 25,
            "scores": [{"layer": "conv2_1", "spearman_rho": 0.19},
                       {"layer": "conv3_1", "spearman_rho": 0.28}],
        }

    monkeypatch.setattr(rsa, "run_vgg16_rsa", fake_run)
    monkeypatch.setattr(rsa, "image_bootstrap_interval",
                        lambda *args: {"lower": 0.1, "upper": 0.4})
    original_load = rsa.np.load

    def fake_load(path, *args, **kwargs):
        if Path(path).name.startswith("rdm_"):
            return np.zeros((25, 25), dtype=np.float32)
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(rsa.np, "load", fake_load)
    result = rsa.run_vgg16_generalization(dev, test, tmp_path / "cache")
    assert calls == [test], "do not recompute or overwrite historical development RSA"
    assert result["development_best_layer"] == "conv2_1"
    assert result["holdout_score_fixed_layer"] == 0.19
    assert result["holdout_image_bootstrap_interval"]["lower"] == 0.1
    test_ids[0] = dev_ids[0]
    with pytest.raises(ValueError, match="overlap"):
        rsa.run_vgg16_generalization(dev, test, tmp_path / "cache")
    assert calls == [test], "overlapping test IDs must fail before scoring"


def test_holdout_generalization_accepts_14_image_availability_subset(
        tmp_path, monkeypatch):
    rsa = pytest.importorskip("nsd_extract.rsa")
    dev, test = tmp_path / "dev", tmp_path / "test14"
    (dev / "rsa_vgg16").mkdir(parents=True)
    (test / "rsa_vgg16").mkdir(parents=True)
    dev_ids = np.arange(1, 101, dtype=np.int32)
    test_ids = np.arange(201, 215, dtype=np.int32)
    np.save(dev / "rsa_vgg16" / "image_ids.npy", dev_ids)
    (dev / "rsa_vgg16" / "summary.json").write_text(json.dumps({
        "n_images": 100,
        "best_layer": {"layer": "conv2_1", "spearman_rho": 0.35},
        "stimulus_source": rsa.STIMULI_URL,
        "spatial_pooling": "adaptive average pool 7x7",
        "weights_sha256": None,
    }), encoding="utf-8")
    for name in ("v1", "conv2_1"):
        np.save(test / "rsa_vgg16" / f"rdm_{name}.npy",
                np.zeros((14, 14), dtype=np.float32))
    monkeypatch.setattr(
        rsa, "aligned_ids",
        lambda directory: dev_ids if directory == dev else test_ids,
    )
    monkeypatch.setattr(rsa, "run_vgg16_rsa", lambda *args, **kwargs: {
        "n_images": 14,
        "scores": [{"layer": "conv2_1", "spearman_rho": 0.21}],
    })
    monkeypatch.setattr(rsa, "image_bootstrap_interval",
                        lambda *args: {"lower": 0.0, "upper": 0.4})
    result = rsa.run_vgg16_generalization(dev, test, tmp_path / "cache")
    assert result["holdout_images"] == 14
    assert result["holdout_score_fixed_layer"] == 0.21
    assert (test / "rsa_vgg16_generalization.json").is_file()

    monkeypatch.setattr(rsa, "aligned_ids", lambda directory: (
        dev_ids if directory == dev else np.arange(201, 214, dtype=np.int32)
    ))
    with pytest.raises(ValueError, match="14- or 25-image holdout"):
        rsa.run_vgg16_generalization(dev, test, tmp_path / "cache")


def test_image_bootstrap_resamples_images_deterministically():
    rng = np.random.default_rng(42)
    brain = rsa.correlation_rdm(rng.normal(size=(25, 12)))
    model = rsa.correlation_rdm(rng.normal(size=(25, 12)))
    first = rsa.image_bootstrap_interval(brain, model, n_bootstrap=100)
    second = rsa.image_bootstrap_interval(brain, model, n_bootstrap=100)
    assert first == second
    assert first["replicates"] == 100
    assert first["lower"] <= first["upper"]
    assert first["method"] == "95% percentile bootstrap over images; duplicate self-pairs excluded"
    assert "caveat" not in first


def test_paired_image_bootstrap_identical_layers_give_zero_interval():
    rng = np.random.default_rng(42)
    brain = rsa.correlation_rdm(rng.normal(size=(20, 10)))
    model = rsa.correlation_rdm(rng.normal(size=(20, 8)))
    result = rsa.paired_image_bootstrap_difference(
        brain, model, model.copy(), seed=3, n_bootstrap=80,
    )
    assert result["interval"] == [0.0, 0.0]
    assert result["lower"] == 0.0
    assert result["upper"] == 0.0
    assert result["observed_difference"] == 0.0
    assert result["replicates"] == 80
    assert result["method"] == "95% paired image bootstrap of rho difference; duplicate self-pairs excluded"
    assert "caveat" not in result


def test_paired_image_bootstrap_is_deterministic_for_fixed_seed():
    rng = np.random.default_rng(43)
    brain = rsa.correlation_rdm(rng.normal(size=(20, 10)))
    model_a = rsa.correlation_rdm(rng.normal(size=(20, 8)))
    model_b = rsa.correlation_rdm(rng.normal(size=(20, 8)))
    first = rsa.paired_image_bootstrap_difference(
        brain, model_a, model_b, seed=11, n_bootstrap=100,
    )
    second = rsa.paired_image_bootstrap_difference(
        brain, model_a, model_b, seed=11, n_bootstrap=100,
    )
    assert first == second
    assert first["seed"] == 11
    assert first["replicates"] == 100
    assert first["lower"] <= first["upper"]


def test_paired_image_bootstrap_uses_same_resample_for_both_layers():
    from scipy.stats import spearmanr

    rng = np.random.default_rng(44)
    brain = rsa.correlation_rdm(rng.normal(size=(14, 9)))
    model_a = rsa.correlation_rdm(rng.normal(size=(14, 7)))
    model_b = rsa.correlation_rdm(rng.normal(size=(14, 5)))
    seed, n_bootstrap = 17, 40
    result = rsa.paired_image_bootstrap_difference(
        brain, model_a, model_b, seed=seed, n_bootstrap=n_bootstrap,
    )
    sample_rng = np.random.default_rng(seed)
    upper = np.triu_indices(len(brain), 1)
    differences = []
    for _ in range(n_bootstrap):
        sample = sample_rng.integers(len(brain), size=len(brain))
        first, second = sample[upper[0]], sample[upper[1]]
        different = first != second
        if different.sum() < 3:
            continue
        rows, cols = first[different], second[different]
        rho_a = float(spearmanr(brain[rows, cols], model_a[rows, cols]).statistic)
        rho_b = float(spearmanr(brain[rows, cols], model_b[rows, cols]).statistic)
        if np.isfinite(rho_a) and np.isfinite(rho_b):
            differences.append(rho_a - rho_b)
    low, high = np.quantile(differences, [0.025, 0.975])
    assert result["replicates"] == len(differences)
    assert result["lower"] == pytest.approx(float(low))
    assert result["upper"] == pytest.approx(float(high))


def test_captions_rebuild_from_synthetic_summary_and_layer_scores(tmp_path):
    from nsd_extract import figures

    out = tmp_path / "run"
    out.mkdir()
    scores = pd.DataFrame({
        "layer": list(rsa.LAYER_NAMES),
        "spearman_rho": np.linspace(0.05, 0.45, len(rsa.LAYER_NAMES)),
    })
    scores.to_csv(out / "layer_scores.csv", index=False)

    def synthetic_summary(lower=-0.05, upper=0.07, best="conv2_1",
                          best_rho=0.41, n_images=64):
        return {
            "n_images": n_images,
            "n_pairs": n_images * (n_images - 1) // 2,
            "n_layers": len(rsa.LAYER_NAMES),
            "brain_matrix": "subj01_special100_v1/fmri_v1.npy",
            "spatial_pooling": "adaptive average pool 7x7",
            "best_layer": {"layer": best, "spearman_rho": best_rho},
            "scores": [
                {"layer": layer, "spearman_rho": float(rho)}
                for layer, rho in zip(rsa.LAYER_NAMES,
                                      np.linspace(0.05, 0.45,
                                                  len(rsa.LAYER_NAMES)))
            ],
            "paired_image_bootstrap_difference": {
                "lower": lower,
                "upper": upper,
                "better_layer": best,
                "worse_layer": "conv3_1",
                "replicates": 2000,
                "seed": 20261212,
            },
        }

    (out / "summary.json").write_text(json.dumps(synthetic_summary()),
                                      encoding="utf-8")
    first = figures._figure_notes(
        figures._read_summary(out), figures._read_layer_scores(out)
    )
    body4 = next(note["body"] for note in first
                 if note["stem"] == "rsa_scores_by_layer")
    body1 = next(note["body"] for note in first
                 if note["stem"] == "rdm_v1_and_13_layers")
    assert "-0.050 to 0.070" in body4
    assert "includes zero" in body4
    assert "64 × 64" in body1
    assert all("cross-subject" not in note["body"] for note in first)

    changed = synthetic_summary(
        lower=-0.20, upper=-0.10, best="conv3_1", best_rho=0.52,
        n_images=84,
    )
    (out / "summary.json").write_text(json.dumps(changed), encoding="utf-8")
    second = figures._figure_notes(
        figures._read_summary(out), figures._read_layer_scores(out)
    )
    assert [n["body"] for n in second] != [n["body"] for n in first]
    assert "-0.200 to -0.100" in next(
        n["body"] for n in second if n["stem"] == "rsa_scores_by_layer"
    )
    assert "84 × 84" in next(
        n["body"] for n in second if n["stem"] == "rdm_v1_and_13_layers"
    )
    assert "conv3_1 (ρ = 0.520)" in next(
        n["body"] for n in second if n["stem"] == "rsa_scores_by_layer"
    )
    assert figures._figure4_body(None) != body4


def test_cross_subject_selection_never_uses_held_out_scores(tmp_path, monkeypatch):
    ids = np.arange(1, 11, dtype=np.int32)
    dirs = [tmp_path / f"subj{n:02d}" for n in range(1, 5)]
    for position, directory in enumerate(dirs):
        rsa_dir = directory / "rsa_vgg16"
        rsa_dir.mkdir(parents=True)
        (directory / "validation_report.json").write_text(json.dumps({
            "published": True, "scientifically_validated": True,
        }))
        scores = []
        for name in rsa.LAYER_NAMES:
            value = 0.30 if name == "conv2_1" else 0.10
            if position == 0 and name == "conv5_1":
                value = 0.90  # held-out subject's own favourite must be ignored
            scores.append({"layer": name, "spearman_rho": value})
        (rsa_dir / "summary.json").write_text(json.dumps({"scores": scores}))
        rdm = rsa.correlation_rdm(np.random.default_rng(42).normal(size=(10, 6)))
        for name in ("v1", *rsa.LAYER_NAMES):
            np.save(rsa_dir / f"rdm_{name}.npy", rdm)
    monkeypatch.setattr(rsa, "aligned_ids", lambda directory: ids)
    monkeypatch.setattr(rsa, "image_bootstrap_interval",
                        lambda *args, **kwargs: {"lower": 0.0, "upper": 1.0})
    result = rsa.run_cross_subject_rsa(dirs, output_dir=tmp_path / "out",
                                       n_bootstrap=10)
    assert result["n_subjects"] == 4
    ceiling = result["across_subject_noise_ceiling"]
    assert ceiling["lower_bound"] == pytest.approx(1.0)
    assert ceiling["upper_bound"] == pytest.approx(1.0)
    assert ceiling["layers"]["conv2_1"]["fraction_of_lower_bound"] == pytest.approx(
        ceiling["layers"]["conv2_1"]["mean_rho"]
    )
    assert result["folds"][0]["selected_layer"] == "conv2_1"
    # Every other fold trains on subject 0, whose conv5_1 score dominates.
    assert all(fold["selected_layer"] == "conv5_1" for fold in result["folds"][1:])
    held_out = result["folds"][0]
    assert held_out["held_out_best_layer_diagnostic"] == "conv5_1"
    assert held_out["held_out_score"] == 0.30, "fixed layer is scored, not the best"
    assert (tmp_path / "out" / "cross_subject_rsa.json").is_file()
    assert (tmp_path / "out" / "cross_subject_folds.json").is_file()

    # Changing only the held-out subject's scores must not change its selection.
    scores = json.loads((dirs[0] / "rsa_vgg16" / "summary.json").read_text())
    for row in scores["scores"]:
        row["spearman_rho"] = 0.95
    (dirs[0] / "rsa_vgg16" / "summary.json").write_text(json.dumps(scores))
    again = rsa.run_cross_subject_rsa(dirs, output_dir=tmp_path / "out2",
                                      n_bootstrap=10)
    assert again["folds"][0]["selected_layer"] == "conv2_1"
    assert again["folds"][0]["training_mean_scores"] == held_out["training_mean_scores"]

    with pytest.raises(ValueError, match="at least two"):
        rsa.run_cross_subject_rsa(dirs[:1], output_dir=tmp_path / "out3")
    two = rsa.run_cross_subject_rsa(dirs[:2], output_dir=tmp_path / "out3b")
    assert two["small_sample_warning"], "two-subject folds must be flagged"
    assert len(two["folds"]) == 2

    swapped = ids[::-1].copy()
    monkeypatch.setattr(rsa, "aligned_ids",
                        lambda directory: ids if directory != dirs[1] else swapped)
    with pytest.raises(ValueError, match="identical image-ID order"):
        rsa.run_cross_subject_rsa(dirs, output_dir=tmp_path / "out4")

    monkeypatch.setattr(rsa, "aligned_ids", lambda directory: ids)
    np.save(dirs[1] / "rsa_vgg16" / "rdm_conv1_1.npy",
            np.ones((10, 10), dtype=np.float32))
    with pytest.raises(ValueError, match="model RDM conv1_1 differs"):
        rsa.run_cross_subject_rsa(dirs, output_dir=tmp_path / "out5")


def test_paired_layer_comparison_keeps_subjects_paired():
    tables = [
        {"conv2_1": 0.40, "conv3_1": 0.20, "conv5_1": 0.10},
        {"conv2_1": 0.35, "conv3_1": 0.25, "conv5_1": 0.15},
        {"conv2_1": 0.30, "conv3_1": 0.28, "conv5_1": 0.12},
        {"conv2_1": 0.05, "conv3_1": 0.04, "conv5_1": 0.10},
    ]
    result = rsa.paired_layer_comparison(tables, n_bootstrap=200, seed=7)
    # Mean rho ranks conv2_1 first even though one subject prefers conv5_1.
    assert result["better_layer"] == "conv2_1"
    assert result["worse_layer"] == "conv3_1"
    assert result["n_subjects"] == 4
    assert result["subjects_with_better_layer_higher"] == 4
    assert result["mean_difference"] == pytest.approx(
        np.mean([t["conv2_1"] - t["conv3_1"] for t in tables])
    )
    assert 0 <= result["sign_test_two_sided_p"] <= 1
    low, high = result["subject_bootstrap_interval"]
    assert low <= result["mean_difference"] <= high
    assert rsa.paired_layer_comparison(tables, n_bootstrap=200, seed=7) == result

    # A subject-level preference reversal must be visible in the paired signs.
    reversed_tables = [dict(t) for t in tables]
    reversed_tables[3] = {"conv2_1": 0.05, "conv3_1": 0.08, "conv5_1": 0.10}
    reversed_result = rsa.paired_layer_comparison(reversed_tables, n_bootstrap=50)
    assert reversed_result["subjects_with_better_layer_higher"] == 3
    assert reversed_result["per_subject_differences"][3] < 0

    with pytest.raises(ValueError, match="at least two subjects"):
        rsa.paired_layer_comparison(tables[:1])
    with pytest.raises(ValueError, match="same layers"):
        rsa.paired_layer_comparison([tables[0], {"conv2_1": 0.1, "conv3_1": 0.2}])
    with pytest.raises(ValueError, match="at least two layers"):
        rsa.paired_layer_comparison([{"conv2_1": 0.1}, {"conv2_1": 0.2}])
    with pytest.raises(ValueError, match="finite"):
        rsa.paired_layer_comparison(
            [{"conv2_1": 0.4, "conv3_1": 0.2}, {"conv2_1": float("nan"), "conv3_1": 0.2}]
        )


def test_holdout_generalization_selects_on_development_only(tmp_path, monkeypatch):
    rsa = pytest.importorskip("nsd_extract.rsa")

    def models(n, seed):
        rng = np.random.default_rng(seed)
        return {name: rsa.correlation_rdm(rng.normal(size=(n, 6)))
                for name in rsa.LAYER_NAMES}

    def write_run(directory, ids, brain, layer_models, *, pooling="7x7"):
        rsa_dir = directory / "rsa_vgg16"
        rsa_dir.mkdir(parents=True, exist_ok=True)
        (directory / "validation_report.json").write_text(json.dumps({
            "published": True, "scientifically_validated": True,
        }))
        np.save(rsa_dir / "image_ids.npy", ids)
        np.save(rsa_dir / "rdm_v1.npy", brain)
        scores = []
        for name in rsa.LAYER_NAMES:
            np.save(rsa_dir / f"rdm_{name}.npy", layer_models[name])
            scores.append({"layer": name,
                           "spearman_rho": rsa.compare_rdms(brain, layer_models[name])})
        summary = {
            "n_images": len(ids),
            "spatial_pooling": f"adaptive average pool {pooling}",
            "weights_sha256": "abc",
            "preprocessing": "p",
            "activation": "a",
            "distance": "1 - Pearson correlation across features per image pair",
            "comparison": "Spearman rho of RDM upper triangles, diagonal excluded",
            "stimulus_source": "s",
            "scores": scores,
        }
        (rsa_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    dev_ids = np.arange(1, 12, dtype=np.int32)
    hold_ids = np.arange(101, 109, dtype=np.int32)
    dev_models = models(len(dev_ids), 11)
    hold_models = models(len(hold_ids), 22)
    dev_dirs, hold_dirs, mapping = [], [], {}

    for index in range(5):
        dev = tmp_path / f"subj{index}" / "dev"
        hold = tmp_path / f"subj{index}" / "hold"
        favour = "conv3_1" if index == 4 else "conv2_1"
        dev_brain = 0.9 * dev_models[favour] + 0.1 * dev_models["conv4_1"]
        hold_brain = 0.8 * hold_models[favour] + 0.2 * hold_models["conv4_1"]
        write_run(dev, dev_ids, dev_brain, dev_models)
        write_run(hold, hold_ids, hold_brain, hold_models)
        dev_dirs.append(dev)
        hold_dirs.append(hold)
        mapping[dev] = dev_ids
        mapping[hold] = hold_ids

    monkeypatch.setattr(rsa, "aligned_ids", lambda directory: mapping[directory])
    result = rsa.run_cross_subject_holdout_rsa(
        dev_dirs, hold_dirs, output_dir=tmp_path / "out", n_bootstrap=50,
    )
    # Aggregate development selection dominates one subject's own favourite.
    assert all(fold["selected_layer"] == "conv2_1" for fold in result["folds"])
    assert result["n_subjects"] == 5
    assert result["holdout_subset"] == "holdout25"
    assert result["development_images"] == len(dev_ids)
    assert result["holdout_images"] == len(hold_ids)
    assert result["holdout_image_ids"] == hold_ids.tolist()
    ceiling = result["across_subject_noise_ceiling"]
    assert ceiling["lower_bound"] <= ceiling["upper_bound"]
    assert ceiling["layers"]["conv2_1"]["mean_rho"] == pytest.approx(
        np.mean([json.loads(
            (directory / "rsa_vgg16" / "summary.json").read_text()
        )["scores"][2]["spearman_rho"] for directory in hold_dirs])
    )
    if ceiling["lower_bound"] > 0:
        assert ceiling["layers"]["conv2_1"]["fraction_of_lower_bound"] == pytest.approx(
            ceiling["layers"]["conv2_1"]["mean_rho"] / ceiling["lower_bound"]
        )
    assert result["layer_selection_counts"]["conv2_1"] == 5
    assert (tmp_path / "out" / "cross_subject_holdout_rsa.json").is_file()
    assert (tmp_path / "out" / "cross_subject_holdout_folds.json").is_file()
    fold = result["folds"][0]
    assert fold["holdout_score"] == pytest.approx(
        json.loads((hold_dirs[0] / "rsa_vgg16" / "summary.json").read_text()
                   )["scores"][2]["spearman_rho"]
    )
    assert fold["holdout_image_bootstrap_interval"]["replicates"] == 50

    # Replacing a held-out subject's holdout data must not change selection.
    flipped = 0.95 * hold_models["conv3_1"] + 0.05 * hold_models["conv4_1"]
    write_run(hold_dirs[0], hold_ids, flipped, hold_models)
    again = rsa.run_cross_subject_holdout_rsa(
        dev_dirs, hold_dirs, output_dir=tmp_path / "out2", n_bootstrap=20,
        holdout_subset="holdout25_first30",
    )
    assert again["holdout_subset"] == "holdout25_first30"
    assert again["method"] == "Development-set LOSO selection; shared holdout-set scoring"
    assert again["holdout_subset"] == "holdout25_first30"
    assert again["folds"][0]["selected_layer"] == "conv2_1"
    assert again["folds"][0]["holdout_best_layer_diagnostic"] == "conv3_1"
    flipped_scores = {
        row["layer"]: row["spearman_rho"]
        for row in json.loads(
            (hold_dirs[0] / "rsa_vgg16" / "summary.json").read_text()
        )["scores"]
    }
    assert again["folds"][0]["holdout_score"] == pytest.approx(
        flipped_scores["conv2_1"])
    assert again["folds"][0]["holdout_score"] < flipped_scores["conv3_1"]

    with pytest.raises(ValueError, match="at least two subjects"):
        rsa.run_cross_subject_holdout_rsa(
            dev_dirs[:1], hold_dirs[:1], output_dir=tmp_path / "out3")
    with pytest.raises(ValueError, match="at least two subjects"):
        rsa.run_cross_subject_holdout_rsa(
            dev_dirs, hold_dirs[:2], output_dir=tmp_path / "out3b")

    overlapping = dict(mapping)
    overlap_ids = np.concatenate([hold_ids[:7], dev_ids[:1]])
    for directory in hold_dirs:
        overlapping[directory] = overlap_ids
    monkeypatch.setattr(rsa, "aligned_ids", lambda directory: overlapping[directory])
    with pytest.raises(ValueError, match="overlap"):
        rsa.run_cross_subject_holdout_rsa(
            dev_dirs, hold_dirs, output_dir=tmp_path / "out4")

    other_ids = np.concatenate([hold_ids[:7], [999]])
    mismatched = dict(mapping)
    mismatched[hold_dirs[1]] = other_ids
    monkeypatch.setattr(rsa, "aligned_ids", lambda directory: mismatched[directory])
    with pytest.raises(ValueError, match="holdout image set"):
        rsa.run_cross_subject_holdout_rsa(
            dev_dirs, hold_dirs, output_dir=tmp_path / "out5")

    monkeypatch.setattr(rsa, "aligned_ids", lambda directory: mapping[directory])
    write_run(dev_dirs[1], dev_ids, 0.9 * dev_models["conv2_1"]
              + 0.1 * dev_models["conv4_1"], dev_models, pooling="14x14")
    with pytest.raises(ValueError, match="spatial_pooling"):
        rsa.run_cross_subject_holdout_rsa(
            dev_dirs, hold_dirs, output_dir=tmp_path / "out6")

    write_run(dev_dirs[1], dev_ids, 0.9 * dev_models["conv2_1"]
              + 0.1 * dev_models["conv4_1"], dev_models)
    summary_path = dev_dirs[1] / "rsa_vgg16" / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["scores"][0]["spearman_rho"] += 0.5
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="disagrees with saved RDMs"):
        rsa.run_cross_subject_holdout_rsa(
            dev_dirs, hold_dirs, output_dir=tmp_path / "out7")


def test_cross_subject_counts_layer_selections(tmp_path, monkeypatch):
    ids = np.arange(1, 8, dtype=np.int32)
    dirs = [tmp_path / f"subj{n:02d}" for n in range(1, 4)]
    for directory in dirs:
        rsa_dir = directory / "rsa_vgg16"
        rsa_dir.mkdir(parents=True)
        (directory / "validation_report.json").write_text(json.dumps({
            "published": True, "scientifically_validated": True,
        }))
        scores = [{"layer": name, "spearman_rho": 0.30 if name == "conv2_1" else 0.10}
                  for name in rsa.LAYER_NAMES]
        (rsa_dir / "summary.json").write_text(json.dumps({"scores": scores}))
        rdm = rsa.correlation_rdm(np.random.default_rng(43).normal(size=(7, 5)))
        for name in ("v1", *rsa.LAYER_NAMES):
            np.save(rsa_dir / f"rdm_{name}.npy", rdm)
    monkeypatch.setattr(rsa, "aligned_ids", lambda directory: ids)
    monkeypatch.setattr(rsa, "image_bootstrap_interval",
                        lambda *args, **kwargs: {"lower": 0.0, "upper": 1.0})
    result = rsa.run_cross_subject_rsa(dirs, output_dir=tmp_path / "out", n_bootstrap=5)
    counts = result["layer_selection_counts"]
    assert set(counts) == set(rsa.LAYER_NAMES)
    assert counts["conv2_1"] == 3
    assert sum(counts.values()) == result["n_subjects"]
    assert result["paired_layer_comparison"]["better_layer"] == "conv2_1"


def test_across_subject_ceiling_identical_rdms_are_one():
    ids = np.arange(20, dtype=np.int32)
    rdm = rsa.correlation_rdm(np.random.default_rng(11).normal(size=(20, 7)))
    ceiling = rsa.across_subject_noise_ceiling([ids] * 8, [rdm] * 8)
    assert ceiling["lower_bound"] == pytest.approx(1.0)
    assert ceiling["upper_bound"] == pytest.approx(1.0)
    assert ceiling["lower_per_subject"] == pytest.approx([1.0] * 8)


def test_across_subject_ceiling_independent_rdms_and_rank_mean():
    rng = np.random.default_rng(62)
    ids = np.arange(90, dtype=np.int32)
    rdms = [rsa.correlation_rdm(rng.normal(size=(90, 12))) for _ in range(8)]
    ceiling = rsa.across_subject_noise_ceiling([ids] * 8, rdms)
    # Leave-one-out group RDMs are independent. The all-subject upper mean
    # includes self and therefore has positive finite-N correlation (~1/sqrt(8)).
    assert abs(ceiling["lower_bound"]) < 0.10
    assert 0.20 < ceiling["upper_bound"] < 0.50
    assert ceiling["lower_bound"] <= ceiling["upper_bound"]
    upper = np.triu_indices(len(ids), 1)
    ranks = np.array([rsa.rankdata(rdm[upper]) for rdm in rdms])
    assert ceiling["lower_per_subject"][0] == pytest.approx(
        rsa.spearmanr(ranks[0], ranks[1:].mean(axis=0)).statistic
    )
    assert ceiling["upper_per_subject"][0] == pytest.approx(
        rsa.spearmanr(ranks[0], ranks.mean(axis=0)).statistic
    )


@pytest.mark.parametrize("seed", range(12))
def test_across_subject_ceiling_lower_never_exceeds_upper(seed):
    rng = np.random.default_rng(seed)
    ids = np.arange(30, dtype=np.int32)
    shared = rng.normal(size=(len(ids), 10))
    rdms = [
        rsa.correlation_rdm(shared + rng.normal(size=shared.shape))
        for _ in range(3 + seed % 6)
    ]
    ceiling = rsa.across_subject_noise_ceiling([ids] * len(rdms), rdms)
    assert ceiling["lower_bound"] <= ceiling["upper_bound"]


def test_across_subject_ceiling_rejects_mismatched_ids_and_invalid_rdms():
    ids = np.arange(6, dtype=np.int32)
    rdm = rsa.correlation_rdm(np.random.default_rng(9).normal(size=(6, 4)))
    with pytest.raises(ValueError, match="identical image IDs"):
        rsa.across_subject_noise_ceiling(
            [ids, ids[::-1]], [rdm, rdm],
        )
    with pytest.raises(ValueError, match="nonconstant"):
        rsa.across_subject_noise_ceiling(
            [ids, ids], [rdm, np.zeros_like(rdm)],
        )
    with pytest.raises(ValueError, match="at least two"):
        rsa.across_subject_noise_ceiling([ids], [rdm])


def test_score_figure_draws_matching_across_subject_ceiling(tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.axes
    from nsd_extract import figures

    run = tmp_path / "subj01_special100_v1" / "rsa_vgg16"
    run.mkdir(parents=True)
    ids = np.arange(1, 13, dtype=np.int32)
    rng = np.random.default_rng(16)
    brain = rsa.correlation_rdm(rng.normal(size=(len(ids), 6)))
    np.save(run / "image_ids.npy", ids)
    np.save(run / "rdm_v1.npy", brain)
    rows = []
    for name in rsa.LAYER_NAMES:
        model = rsa.correlation_rdm(rng.normal(size=(len(ids), 6)))
        np.save(run / f"rdm_{name}.npy", model)
        rows.append({"layer": name, "spearman_rho": rsa.compare_rdms(brain, model)})
    pd.DataFrame(rows).to_csv(run / "layer_scores.csv", index=False)
    cross = tmp_path / "cross_subject_special100_v1"
    cross.mkdir()
    payload = {
        "subjects": ["subj01_special100_v1", "subj02_special100_v1"],
        "image_ids": ids.tolist(),
        "across_subject_noise_ceiling": {
            "lower_bound": 0.3, "upper_bound": 0.5,
            "lower_per_subject": [0.2, 0.4],
            "upper_per_subject": [0.35, 0.6],
        },
    }
    summary = cross / "cross_subject_rsa.json"
    summary.write_text(json.dumps(payload))
    spans = []
    original = matplotlib.axes.Axes.axhspan

    def record_span(self, ymin, ymax, *args, **kwargs):
        spans.append((ymin, ymax, kwargs.get("color")))
        return original(self, ymin, ymax, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "axhspan", record_span)
    paths = figures.plot_layer_scores(run, tmp_path)
    assert all(path.is_file() for path in paths)
    assert spans == [(0.2, 0.35, "#888888")]
    ceiling = figures._load_across_subject_ceiling(run, ids)
    assert ceiling["subject"] == "subject-01"
    caption = figures._figure4_body_with_rows(None, [], ceiling)
    assert "subject-01 V1 ceiling (0.200–0.350)" in caption
    payload["image_ids"][0] = 999
    summary.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="image IDs disagree"):
        figures.plot_layer_scores(run, tmp_path)


def test_holdout_ceiling_uses_subject_index_from_development_names(tmp_path):
    from nsd_extract import figures

    run = tmp_path / "subj02_holdout25_first30_v1" / "rsa_vgg16"
    run.mkdir(parents=True)
    ids = np.arange(20, 45, dtype=np.int32)
    cross = tmp_path / "cross_subject_holdout25_first30_v1"
    cross.mkdir()
    (cross / "cross_subject_holdout_rsa.json").write_text(json.dumps({
        "subjects": ["subj01_special100_v1", "subj02_special100_v1"],
        "holdout_image_ids": ids.tolist(),
        "across_subject_noise_ceiling": {
            "lower_bound": 0.4, "upper_bound": 0.7,
            "lower_per_subject": [0.3, 0.61],
            "upper_per_subject": [0.5, 0.75],
        },
    }))
    assert figures._load_across_subject_ceiling(run, ids) == {
        "subject": "subject-02", "lower_bound": 0.61, "upper_bound": 0.75,
    }


def test_score_labels_follow_bar_sign_and_skip_annotated_peak(tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.axes
    from nsd_extract import figures

    values = np.array([0.11, 0.31] + [0.09] * 8 + [-0.03, -0.02, -0.01])
    scores = pd.DataFrame({"layer": rsa.LAYER_NAMES, "spearman_rho": values})
    monkeypatch.setattr(figures, "_load", lambda out: (np.arange(12), None, {}, scores))
    monkeypatch.setattr(figures, "_load_baselines", lambda out: None)
    monkeypatch.setattr(figures, "_load_across_subject_ceiling",
                        lambda out, ids: None)
    labels = []
    original_text = matplotlib.axes.Axes.text

    def record_text(self, x, y, text, *args, **kwargs):
        if text in {f"{value:.2f}" for value in values}:
            labels.append((x, y, kwargs.get("va")))
        return original_text(self, x, y, text, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "text", record_text)
    assert all(path.is_file() for path in figures.plot_layer_scores(tmp_path, tmp_path))
    assert {x for x, _, _ in labels} == set(range(13)) - {1}
    for x, y, alignment in labels:
        value = values[int(x)]
        assert (y < value and alignment == "top") if value < 0 else (
            y > value and alignment == "bottom"
        )


def test_cross_subject_ceiling_requires_validated_runs(tmp_path, monkeypatch):
    dirs = [tmp_path / "subj01", tmp_path / "subj02"]
    for directory in dirs:
        directory.mkdir()
        (directory / "validation_report.json").write_text(json.dumps({
            "published": True, "scientifically_validated": False,
        }))
    monkeypatch.setattr(rsa, "aligned_ids", lambda directory: np.arange(6))
    with pytest.raises(ValueError, match="not published and scientifically validated"):
        rsa.run_cross_subject_rsa(dirs, output_dir=tmp_path / "output")


def test_cross_subject_controls_aggregate_per_subject_scores():
    def control_block(offset):
        per_layer = {}
        permutation_layers = {}
        for index, name in enumerate(rsa.LAYER_NAMES):
            seed_rhos = [
                {"seed": seed,
                 "spearman_rho": offset + 0.01 * seed + 0.001 * index}
                for seed in (0, 1, 2)
            ]
            values = [row["spearman_rho"] for row in seed_rhos]
            per_layer[name] = {
                "seed_rhos": seed_rhos,
                "mean_rho": float(np.mean(values)),
                "min_rho": float(min(values)),
                "max_rho": float(max(values)),
                "range_rho": float(max(values) - min(values)),
            }
            permutation_layers[name] = {
                "observed_rho": offset,
                "permutation_p_value": 0.25,
                "family_wise_adjusted_p_value": 0.5,
            }
        return {
            "untrained_weights": {
                "control_only": True, "seeds": [0, 1, 2], "n_seeds": 3,
                "per_layer": per_layer,
            },
            "low_level_baselines": {
                name: {"spearman_rho": offset + 0.02}
                for name in rsa.LOW_LEVEL_BASELINES
            },
            "permutation_test": {
                "n_permutations": 100, "seed": 7,
                "per_layer": permutation_layers,
                "family_wise": {"p_value": 0.1 + offset},
            },
        }

    summaries = [
        {"controls": control_block(0.1)},
        {"controls": control_block(0.2)},
    ]
    result = rsa.aggregate_controls_across_subjects(summaries, ["subj01", "subj02"])
    assert result["n_subjects"] == 2
    assert result["subjects"] == ["subj01", "subj02"]
    assert result["untrained_weights"]["seeds"] == [0, 1, 2]
    layer = result["untrained_weights"]["per_layer"]["conv2_1"]
    assert layer["per_subject"]["subj01"]["mean_rho"] == pytest.approx(
        0.1 + 0.01 + 2 * 0.001
    )
    assert layer["mean_rho_across_subjects"] == pytest.approx(
        np.mean([r["mean_rho"] for r in layer["per_subject"].values()])
    )
    baseline = result["low_level_baselines"]["pixel_grayscale_64"]
    assert baseline["mean_rho_across_subjects"] == pytest.approx(0.17)
    assert result["permutation_test"]["family_wise_p_value_min_across_subjects"] == pytest.approx(0.2)
    assert result["permutation_test"]["family_wise_p_value_max_across_subjects"] == pytest.approx(0.3)
    assert rsa.aggregate_controls_across_subjects([{}, {}], ["a", "b"]) is None
    mismatched = [{"controls": control_block(0.1)}, {"controls": control_block(0.2)}]
    mismatched[1]["controls"]["untrained_weights"]["seeds"] = [0, 1, 2]
    mismatched[1]["controls"]["permutation_test"]["seed"] = 99
    with pytest.raises(ValueError, match="permutation settings"):
        rsa.aggregate_controls_across_subjects(mismatched, ["a", "b"])


def test_vgg_hooks_capture_thirteen_stages_without_weights(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    models = pytest.importorskip("torchvision.models")
    from torch import nn

    class TinyVGG(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            for i in range(13):
                layers.extend((nn.Conv2d(3 if i == 0 else 1, 1, 1), nn.ReLU()))
            self.features = nn.Sequential(*layers)

    monkeypatch.setattr(models, "vgg16", lambda weights=None: TinyVGG())
    path = tmp_path / "sample.png"
    Image.fromarray(np.full((8, 8, 3), 127, dtype=np.uint8)).save(path)
    result = rsa.extract_vgg16([path], batch_size=1, pool_size=3)
    assert len(result) == 13
    assert result["conv1_1"].shape == (1, 9)
    assert result["conv5_3"].shape == (1, 9)


def test_permuted_rdm_stays_symmetric_with_zero_diagonal():
    rng = np.random.default_rng(21)
    rdm = rsa.correlation_rdm(rng.normal(size=(9, 5)))
    order = rng.permutation(9)
    permuted = rsa.permuted_rdm(rdm, order)
    np.testing.assert_allclose(permuted, permuted.T, atol=1e-12)
    np.testing.assert_array_equal(permuted.diagonal(), np.zeros(9))
    np.testing.assert_allclose(permuted, rdm[np.ix_(order, order)])
    upper = np.triu_indices(9, 1)
    np.testing.assert_allclose(np.sort(permuted[upper]), np.sort(rdm[upper]))
    with pytest.raises(ValueError, match="permutation"):
        rsa.permuted_rdm(rdm, np.arange(8))


def test_permutation_test_matches_explicit_label_permutations():
    rng = np.random.default_rng(33)
    brain = rsa.correlation_rdm(rng.normal(size=(10, 5)))
    model = rsa.correlation_rdm(rng.normal(size=(10, 5)))
    n_permutations, seed = 49, 13
    result = rsa.permutation_test_rdms(
        brain, {"layer": model}, n_permutations=n_permutations, seed=seed,
    )
    observed = rsa.compare_rdms(brain, model)
    permutation_rng = np.random.default_rng(seed)
    null_rhos = []
    for _ in range(n_permutations):
        order = permutation_rng.permutation(len(brain))
        permuted = rsa.permuted_rdm(brain, order)
        np.testing.assert_allclose(permuted, permuted.T)
        np.testing.assert_array_equal(permuted.diagonal(), np.zeros(len(brain)))
        null_rhos.append(rsa.compare_rdms(permuted, model))
    expected_p = (
        1 + sum(rho >= observed - 1e-12 for rho in null_rhos)
    ) / (n_permutations + 1)
    layer = result["per_layer"]["layer"]
    assert layer["observed_rho"] == pytest.approx(observed)
    assert layer["permutation_p_value"] == pytest.approx(expected_p)
    assert result["family_wise"]["p_value"] == pytest.approx(expected_p)
    assert result["family_wise"]["method"].startswith("max statistic across 1 model layers")


def test_permutation_test_identical_rdms_gives_tiny_p_value():
    rng = np.random.default_rng(1)
    rdm = rsa.correlation_rdm(rng.normal(size=(16, 8)))
    result = rsa.permutation_test_rdms(
        rdm, {"conv2_1": rdm}, n_permutations=999, seed=7,
    )
    layer = result["per_layer"]["conv2_1"]
    assert layer["observed_rho"] == pytest.approx(1.0)
    assert layer["permutation_p_value"] <= 0.01
    assert result["family_wise"]["p_value"] <= 0.01


def test_permutation_test_unrelated_rdms_not_systematically_small():
    rng = np.random.default_rng(99)
    brain = rsa.correlation_rdm(rng.normal(size=(20, 8)))
    models = {
        f"model_{index}": rsa.correlation_rdm(rng.normal(size=(20, 8)))
        for index in range(40)
    }
    result = rsa.permutation_test_rdms(
        brain, models, n_permutations=399, seed=123,
    )
    p_values = np.asarray([
        row["permutation_p_value"] for row in result["per_layer"].values()
    ])
    assert p_values.mean() > 0.30
    assert np.median(p_values) > 0.25
    assert (p_values < 0.05).mean() < 0.20


def test_untrained_seed_features_are_deterministic(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    models = pytest.importorskip("torchvision.models")
    from torch import nn

    class TinyRandomVGG(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            channels = 3
            for _ in range(13):
                layers.extend((nn.Conv2d(channels, 6, kernel_size=1), nn.ReLU()))
                channels = 6
            self.features = nn.Sequential(*layers)

    monkeypatch.setattr(models, "vgg16", lambda weights=None: TinyRandomVGG())
    rng = np.random.default_rng(4)
    paths = []
    for index in range(2):
        path = tmp_path / f"image_{index}.png"
        Image.fromarray(
            rng.integers(0, 256, size=(6, 6, 3), dtype=np.uint8)
        ).save(path)
        paths.append(path)

    first = rsa.extract_vgg16(paths, batch_size=1, pool_size=2, untrained_seed=17)
    second = rsa.extract_vgg16(paths, batch_size=1, pool_size=2, untrained_seed=17)
    other = rsa.extract_vgg16(paths, batch_size=1, pool_size=2, untrained_seed=18)
    for name in rsa.LAYER_NAMES:
        np.testing.assert_array_equal(first[name], second[name])
    assert any(
        not np.array_equal(first[name], other[name]) for name in rsa.LAYER_NAMES
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        rsa.extract_vgg16(
            paths, weights_path=tmp_path / "weights.pth", untrained_seed=17,
        )


def test_controls_written_to_summary_baselines_and_figure(tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from nsd_extract import figures

    ids = np.arange(1, 13, dtype=np.int32)
    rng = np.random.default_rng(12)
    np.save(tmp_path / "image_ids.npy", ids)
    np.save(tmp_path / "fmri_v1.npy", rng.normal(size=(12, 24)).astype(np.float32))
    pd.DataFrame({"nsd_id": ids, "nsd_index0": ids - 1}).to_csv(
        tmp_path / "image_metadata.csv", index=False,
    )
    (tmp_path / "validation_report.json").write_text(json.dumps({
        "published": True, "outputs": {"aggregation": "mean"},
    }))

    def fake_fetch(requested, cache_dir, **kwargs):
        return [cache_dir / f"nsd_{int(n):05d}.png" for n in requested]

    def fake_extract(paths, **kwargs):
        assert "untrained_seed" not in kwargs
        return {
            name: rng.normal(size=(12, 8)).astype(np.float32)
            for name in rsa.LAYER_NAMES
        }

    control_arrays = {
        "baseline_pixel_grayscale_64": rsa.correlation_rdm(
            rng.normal(size=(12, 8))
        ),
        "baseline_gabor_energy_7x7": rsa.correlation_rdm(
            rng.normal(size=(12, 8))
        ),
    }
    for seed in rsa.UNTRAINED_SEEDS:
        for name in rsa.LAYER_NAMES:
            control_arrays[f"untrained_{seed}_{name}"] = rsa.correlation_rdm(
                rng.normal(size=(12, 8))
            )
    monkeypatch.setattr(rsa, "fetch_stimuli", fake_fetch)
    monkeypatch.setattr(rsa, "extract_vgg16", fake_extract)
    monkeypatch.setattr(
        rsa, "load_or_compute_model_controls", lambda *args, **kwargs: control_arrays
    )
    summary = rsa.run_vgg16_rsa(
        tmp_path, tmp_path / "cache", controls=True, n_permutations=99,
    )
    out = tmp_path / "rsa_vgg16"
    frame = pd.read_csv(out / "baselines.csv")
    assert len(frame) == len(rsa.LAYER_NAMES) + 2
    layers = frame[frame["entry_type"] == "vgg16_layer"]
    assert list(layers["name"]) == list(rsa.LAYER_NAMES)
    low_level = frame[frame["entry_type"] == "low_level_baseline"]
    assert set(low_level["name"]) == set(rsa.LOW_LEVEL_BASELINES)
    controls = summary["controls"]
    assert controls["untrained_weights"]["control_only"] is True
    assert controls["untrained_weights"]["n_seeds"] == 3
    for name in rsa.LAYER_NAMES:
        layer = controls["untrained_weights"]["per_layer"][name]
        assert layer["min_rho"] <= layer["mean_rho"] <= layer["max_rho"]
        assert layer["range_rho"] == pytest.approx(
            layer["max_rho"] - layer["min_rho"]
        )
        assert len(layer["seed_rhos"]) == 3
    assert controls["permutation_test"]["n_permutations"] == 99
    assert summary["best_layer"] == max(
        summary["scores"], key=lambda row: row["spearman_rho"]
    )
    fig_dir = tmp_path / "figures"
    fig_dir.mkdir()
    paths = figures.plot_layer_scores(out, fig_dir)
    assert all(path.is_file() for path in paths)

    again = rsa.run_vgg16_rsa(tmp_path, tmp_path / "cache", controls=False)
    assert again["controls"] == controls
    assert (out / "baselines.csv").is_file()


def test_v1_noise_ceiling_from_repetitions(tmp_path):
    rng = np.random.default_rng(3)
    n_images, reps, n_vox = 6, 3, 9
    base = rng.normal(size=(n_images, n_vox))
    trials = np.repeat(base, reps, axis=0) + rng.normal(scale=0.3, size=(n_images * reps, n_vox))
    np.save(tmp_path / "trial_responses.npy", trials)
    frame = pd.DataFrame({
        "image_index": np.repeat(np.arange(n_images), reps),
        "rep_index": np.tile(np.arange(reps), n_images),
    })
    frame.to_csv(tmp_path / "trial_manifest.csv", index=False)
    ceiling = rsa.v1_noise_ceiling(tmp_path)
    assert ceiling["method"] == "Spearman-Brown extrapolation of three single-presentation RDM correlations"
    assert "interpretation" not in ceiling
    expected = [rsa.compare_rdms(
        rsa.correlation_rdm(trials[a::reps]), rsa.correlation_rdm(trials[b::reps]))
        for a, b in ((0, 1), (0, 2), (1, 2))]
    assert ceiling["single_repetition_pair_rhos"] == pytest.approx(expected)
    pair_mean = np.mean(expected)
    assert ceiling["three_repetition_reliability_estimate"] == pytest.approx(
        3 * pair_mean / (1 + 2 * pair_mean))
    assert ceiling["approximate_model_correlation_ceiling"] == pytest.approx(
        np.sqrt(ceiling["three_repetition_reliability_estimate"]))
    shuffled = rng.permutation(len(trials))
    np.save(tmp_path / "trial_responses.npy", trials[shuffled])
    frame = frame.iloc[shuffled].reset_index(drop=True)
    frame.to_csv(tmp_path / "trial_manifest.csv", index=False)
    assert rsa.v1_noise_ceiling(tmp_path)["single_repetition_pair_rhos"] == pytest.approx(expected)
    frame.loc[0, "rep_index"] = (int(frame.loc[0, "rep_index"]) + 1) % 3
    frame.to_csv(tmp_path / "trial_manifest.csv", index=False)
    with pytest.raises(ValueError, match="exactly the three repetitions"):
        rsa.v1_noise_ceiling(tmp_path)


def test_official_checkpoint_range_download_and_hash(tmp_path, range_server, monkeypatch):
    url, set_payload, _ = range_server
    payload = bytes(range(251)) * 17
    set_payload(payload)
    monkeypatch.setattr(model_weights, "VGG16_URL", url)
    monkeypatch.setattr(model_weights, "VGG16_BYTES", len(payload))
    monkeypatch.setattr(model_weights, "VGG16_SHA256_PREFIX",
                        hashlib.sha256(payload).hexdigest()[:8])
    dest = tmp_path / "weights.pth"
    assert model_weights.fetch_vgg16_weights(dest, chunk_size=800, workers=3) == dest
    assert dest.read_bytes() == payload
    assert model_weights.fetch_vgg16_weights(dest, chunk_size=800) == dest
    assert not dest.with_name(dest.name + ".chunks").exists()


def test_rank_percentile_is_bounded_and_monotone():
    from nsd_extract.figures import rank_percentile_rdm

    rng = np.random.default_rng(3)
    rdm = rsa.correlation_rdm(rng.normal(size=(10, 6)))
    pct = rank_percentile_rdm(rdm)
    upper = np.triu_indices(10, 1)
    values = pct[upper]
    # A percentile map must stay in (0, 100]; the earlier bug produced values
    # scaled by n_pairs because len(np.triu_indices(...)) is 2, not the count.
    assert values.min() > 0.0
    assert values.max() <= 100.0
    np.testing.assert_allclose(values.mean(), 50.0, atol=1e-4)
    order = np.argsort(rdm[upper], kind="stable")
    assert np.all(np.diff(values[order]) >= 0)
    np.testing.assert_allclose(pct, pct.T)
    np.testing.assert_array_equal(pct.diagonal(), np.zeros(10))


def test_v1_cluster_order_is_a_permutation():
    from nsd_extract.figures import v1_cluster_order

    rng = np.random.default_rng(5)
    brain = rsa.correlation_rdm(rng.normal(size=(15, 8)))
    order = v1_cluster_order(brain)
    assert order.shape == (15,)
    np.testing.assert_array_equal(np.sort(order), np.arange(15))


def test_rank_difference_is_symmetric_and_zero_for_identical():
    from nsd_extract.figures import rank_difference_rdm

    rng = np.random.default_rng(7)
    brain = rsa.correlation_rdm(rng.normal(size=(8, 5)))
    model = rsa.correlation_rdm(rng.normal(size=(8, 5)))
    diff = rank_difference_rdm(model, brain)
    np.testing.assert_allclose(diff, diff.T, atol=1e-6)
    np.testing.assert_array_equal(diff.diagonal(), np.zeros(8))
    np.testing.assert_array_equal(rank_difference_rdm(brain, brain), np.zeros((8, 8)))


def test_figures_generate_from_saved_rdms(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from nsd_extract import figures

    out = tmp_path / "rsa"
    out.mkdir()
    rng = np.random.default_rng(11)
    ids = np.arange(1, 13, dtype=np.int32)
    np.save(out / "image_ids.npy", ids)
    brain = rsa.correlation_rdm(rng.normal(size=(12, 40)))
    np.save(out / "rdm_v1.npy", brain)
    rows = []
    for name in rsa.LAYER_NAMES:
        rdm = rsa.correlation_rdm(rng.normal(size=(12, 40)))
        np.save(out / f"rdm_{name}.npy", rdm)
        rows.append({"layer": name, "spearman_rho": rsa.compare_rdms(brain, rdm)})
    with (out / "layer_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=("layer", "spearman_rho"))
        writer.writeheader()
        writer.writerows(rows)
    manifest = figures.make_figures(out, tmp_path / "figs")
    names = {Path(p).name for p in manifest["figures"]}
    assert {"rdm_v1_and_13_layers.png", "rdm_rank_differences_vs_v1.png",
            "rsa_scores_by_layer.png"} <= names
    assert all(Path(p).is_file() for p in manifest["figures"])
    assert (tmp_path / "figs" / "figure_manifest.json").is_file()
    assert (tmp_path / "figs" / "figure_image_order.csv").is_file()

    pdfs = figures.export_annotated_pdfs(tmp_path / "figs", tmp_path / "desk")
    assert len(pdfs) == 4
    assert len({p.name for p in pdfs}) == 4
    assert all(p.is_file() and p.stat().st_size > 1000 for p in pdfs)
