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
