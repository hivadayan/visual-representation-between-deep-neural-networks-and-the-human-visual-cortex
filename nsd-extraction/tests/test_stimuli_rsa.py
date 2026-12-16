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


def test_cross_subject_selection_never_uses_held_out_scores(tmp_path, monkeypatch):
    ids = np.arange(1, 11, dtype=np.int32)
    dirs = [tmp_path / f"subj{n:02d}" for n in range(1, 5)]
    for position, directory in enumerate(dirs):
        rsa_dir = directory / "rsa_vgg16"
        rsa_dir.mkdir(parents=True)
        scores = []
        for name in rsa.LAYER_NAMES:
            value = 0.30 if name == "conv2_1" else 0.10
            if position == 0 and name == "conv5_1":
                value = 0.90  # held-out subject's own favourite must be ignored
            scores.append({"layer": name, "spearman_rho": value})
        (rsa_dir / "summary.json").write_text(json.dumps({"scores": scores}))
        for name in ("v1", *rsa.LAYER_NAMES):
            np.save(rsa_dir / f"rdm_{name}.npy", np.zeros((10, 10), dtype=np.float32))
    monkeypatch.setattr(rsa, "aligned_ids", lambda directory: ids)
    monkeypatch.setattr(rsa, "image_bootstrap_interval",
                        lambda *args, **kwargs: {"lower": 0.0, "upper": 1.0})
    result = rsa.run_cross_subject_rsa(dirs, output_dir=tmp_path / "out",
                                       n_bootstrap=10)
    assert result["n_subjects"] == 4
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
    assert "sessions 1-30" in again["caveat"]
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
        scores = [{"layer": name, "spearman_rho": 0.30 if name == "conv2_1" else 0.10}
                  for name in rsa.LAYER_NAMES]
        (rsa_dir / "summary.json").write_text(json.dumps({"scores": scores}))
        for name in ("v1", *rsa.LAYER_NAMES):
            np.save(rsa_dir / f"rdm_{name}.npy", np.zeros((7, 7), dtype=np.float32))
    monkeypatch.setattr(rsa, "aligned_ids", lambda directory: ids)
    monkeypatch.setattr(rsa, "image_bootstrap_interval",
                        lambda *args, **kwargs: {"lower": 0.0, "upper": 1.0})
    result = rsa.run_cross_subject_rsa(dirs, output_dir=tmp_path / "out", n_bootstrap=5)
    counts = result["layer_selection_counts"]
    assert set(counts) == set(rsa.LAYER_NAMES)
    assert counts["conv2_1"] == 3
    assert sum(counts.values()) == result["n_subjects"]
    assert result["paired_layer_comparison"]["better_layer"] == "conv2_1"


def test_vgg_hooks_capture_thirteen_stages_without_weights(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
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
