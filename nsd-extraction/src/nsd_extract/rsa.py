"""Image-aligned VGG16 convolutional features and V1/model RSA."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binomtest, spearmanr

from .io_remote import sha256_file
from .stimuli import STIMULI_URL, aligned_ids, fetch_stimuli

LAYER_NAMES = tuple(
    f"conv{block}_{layer}" for block, count in enumerate((2, 2, 3, 3, 3), 1)
    for layer in range(1, count + 1)
)


def correlation_rdm(features: np.ndarray) -> np.ndarray:
    """Image × image correlation-distance RDM from image × feature patterns."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 3 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("features must be a finite (>=3 images, >=2 features) matrix")
    x = x - x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("constant or near-constant image feature pattern")
    x /= norms
    similarity = np.clip(x @ x.T, -1.0, 1.0)
    rdm = 1.0 - similarity
    rdm = (rdm + rdm.T) * 0.5
    np.fill_diagonal(rdm, 0.0)
    return rdm.astype(np.float32)


def compare_rdms(brain: np.ndarray, model: np.ndarray) -> float:
    """Spearman rho of unique upper-triangle entries (excluding diagonal)."""
    if (brain.shape != model.shape or brain.ndim != 2
            or brain.shape[0] < 3 or brain.shape[0] != brain.shape[1]
            or not np.isfinite(brain).all() or not np.isfinite(model).all()):
        raise ValueError("RDMs must be aligned, finite, square image matrices")
    idx = np.triu_indices(len(brain), k=1)
    rho = float(spearmanr(brain[idx], model[idx]).statistic)
    if not np.isfinite(rho):
        raise ValueError("constant or invalid RDM upper triangle")
    return rho


def image_bootstrap_interval(
    brain: np.ndarray,
    model: np.ndarray,
    *,
    seed: int = 20261212,
    n_bootstrap: int = 2000,
) -> dict:
    """Exploratory percentile interval resampling images, not RDM pairs.

    Identical image IDs sampled twice do not contribute a zero-distance
    self-pair. Model/layer selection is treated as fixed, and the interval
    does not account for variability between subjects.
    """
    if (brain.shape != model.shape or brain.ndim != 2 or
            brain.shape[0] != brain.shape[1] or brain.shape[0] < 3 or
            n_bootstrap < 1):
        raise ValueError("need matching square RDMs and positive bootstrap count")
    rng = np.random.default_rng(seed)
    n_images = len(brain)
    upper = np.triu_indices(n_images, 1)
    scores = []
    for _ in range(n_bootstrap):
        sample = rng.integers(n_images, size=n_images)
        first, second = sample[upper[0]], sample[upper[1]]
        different = first != second
        if different.sum() < 3:
            continue
        rho = float(spearmanr(
            brain[first[different], second[different]],
            model[first[different], second[different]],
        ).statistic)
        if np.isfinite(rho):
            scores.append(rho)
    if not scores:
        raise ValueError("no valid image bootstrap replicates")
    low, high = np.quantile(scores, [0.025, 0.975])
    return {
        "lower": float(low), "upper": float(high),
        "seed": seed, "replicates": len(scores),
        "method": "95% percentile bootstrap over images; duplicate self-pairs excluded",
        "caveat": "Exploratory, fixed-layer, single-subject interval; not independent pair samples.",
    }


def paired_layer_comparison(
    score_tables: list[dict[str, float]],
    *,
    seed: int = 20261212,
    n_bootstrap: int = 2000,
) -> dict:
    """Compare the two best layers through per-subject paired differences.

    Layers are ranked by mean rho over subjects; the difference then keeps each
    subject paired with itself, so a subject who is uniformly weaker cannot
    dominate the ranking. The sign test treats subjects as exchangeable, which
    is descriptive here: participants share one image set and are not a random
    sample of people.
    """
    if len(score_tables) < 2:
        raise ValueError("paired layer comparison requires at least two subjects")
    layers = list(score_tables[0])
    if len(layers) < 2:
        raise ValueError("paired layer comparison needs at least two layers")
    if any(list(table) != layers for table in score_tables[1:]):
        raise ValueError("subjects must supply the same layers in the same order")
    values = np.asarray([[table[name] for name in layers] for table in score_tables],
                        dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("layer scores must be finite")
    means = values.mean(axis=0)
    order = np.argsort(-means, kind="stable")
    better, worse = layers[order[0]], layers[order[1]]
    differences = values[:, order[0]] - values[:, order[1]]
    rng = np.random.default_rng(seed)
    boot = np.asarray([
        rng.choice(differences, size=len(differences), replace=True).mean()
        for _ in range(n_bootstrap)
    ])
    low, high = np.quantile(boot, [0.025, 0.975])
    positives = int((differences > 0).sum())
    return {
        "better_layer": better,
        "worse_layer": worse,
        "subject_mean_scores": {
            name: float(mean) for name, mean in zip(layers, means)
        },
        "mean_difference": float(differences.mean()),
        "per_subject_differences": [float(value) for value in differences],
        "subjects_with_better_layer_higher": positives,
        "n_subjects": len(differences),
        "sign_test_two_sided_p": float(
            binomtest(positives, len(differences), 0.5).pvalue
        ),
        "subject_bootstrap_interval": [float(low), float(high)],
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "method": "paired per-subject rho difference; better layer ranked by mean rho",
        "caveat": "Subjects share one image set and are not a random sample; "
                  "interval and sign test are descriptive, not population inference.",
    }


def extract_vgg16(paths: list[Path], *, batch_size: int = 4, device: str = "cpu",
                  pool_size: int = 7, weights_path: Path | None = None) -> dict[str, np.ndarray]:
    """Post-ReLU activations for 13 VGG16 convolution stages; spatially pooled.

    Pooling preserves a coarse spatial grid, avoiding multi-GB early-layer
    feature matrices. All layers use the same ImageNet preprocessing and grid.
    """
    if not paths or batch_size < 1 or pool_size < 1:
        raise ValueError("need images, positive batch size and positive pool size")
    try:
        import torch
        from torch import nn
        from torchvision.models import VGG16_Weights, vgg16
    except (ImportError, OSError) as exc:
        raise RuntimeError("install matching torch and torchvision builds for VGG16 RSA") from exc

    weights = VGG16_Weights.IMAGENET1K_V1
    if weights_path is None:
        model = vgg16(weights=weights)
    else:
        model = vgg16(weights=None)
        # A local torchvision VGG16 state_dict avoids a network request. Do
        # not execute arbitrary pickle contents from an untrusted checkpoint.
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
    # RSA uses convolution stages only; release VGG16's very large dense head
    # after checking/loading the complete official checkpoint.
    model.classifier = nn.Identity()
    model = model.to(device).eval()
    transform = weights.transforms()
    pool = nn.AdaptiveAvgPool2d((pool_size, pool_size))
    names = list(LAYER_NAMES)
    relus = [module for module in model.features if isinstance(module, nn.ReLU)]
    if len(relus) != len(names):
        raise ValueError(f"expected 13 convolutional ReLUs, got {len(relus)}")
    batches: dict[str, list[np.ndarray]] = {name: [] for name in names}
    handles = []

    def capture(name):
        def hook(_module, _input, output):
            batches[name].append(pool(output).flatten(1).detach().cpu().numpy())
        return hook

    try:
        for name, relu in zip(names, relus):
            handles.append(relu.register_forward_hook(capture(name)))
        with torch.inference_mode():
            for start in range(0, len(paths), batch_size):
                tensors = []
                for path in paths[start:start + batch_size]:
                    with Image.open(path) as image:
                        tensors.append(transform(image.convert("RGB")))
                model.features(torch.stack(tensors).to(device))
                print(f"VGG16 images {min(start + batch_size, len(paths))}/{len(paths)}",
                      flush=True)
    finally:
        for handle in handles:
            handle.remove()
    result = {name: np.concatenate(chunks, axis=0).astype(np.float32)
              for name, chunks in batches.items()}
    if any(len(feature) != len(paths) or not np.isfinite(feature).all()
           for feature in result.values()):
        raise ValueError("missing or non-finite VGG16 activation")
    return result


def v1_noise_ceiling(processed_dir: Path) -> dict:
    """Estimate V1 RDM reliability from three *equally sized* repetitions.

    The three single-presentation RDMs are compared in pairs. Classical
    Spearman-Brown extrapolation to an average of three is only approximate:
    it assumes exchangeable, independent additive noise in RDM ranks, whereas
    correlation distances and ranks are nonlinear transformations of betas.
    This is not a rigorously established maximum model score.
    """
    trials = np.load(Path(processed_dir) / "trial_responses.npy", allow_pickle=False)
    manifest = pd.read_csv(Path(processed_dir) / "trial_manifest.csv")
    if len(trials) != len(manifest) or trials.ndim != 2 or len(trials) == 0:
        raise ValueError("trial responses and manifest have incompatible shapes")
    ordered = manifest.sort_values(["image_index", "rep_index"])
    n_images = int(ordered["image_index"].max()) + 1
    if (n_images < 3 or len(trials) != n_images * 3
            or not np.array_equal(ordered["image_index"], np.repeat(np.arange(n_images), 3))
            or not np.array_equal(ordered["rep_index"], np.tile(np.arange(3), n_images))):
        raise ValueError("each image must have exactly the three repetitions 0, 1, 2")
    blocks = trials[ordered.index.to_numpy()].reshape(n_images, 3, trials.shape[1])
    rdms = [correlation_rdm(blocks[:, rep, :]) for rep in range(3)]
    pairs = [compare_rdms(rdms[i], rdms[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    mean_pair = float(np.mean(pairs))
    # This is an extrapolation under a model, not an observed ground-truth
    # ceiling. Negative pair reliability has no interpretable square-root bound.
    reliability = 3 * mean_pair / (1 + 2 * mean_pair) if mean_pair > 0 else None
    return {
        "single_repetition_pair_rhos": pairs,
        "mean_single_repetition_rho": mean_pair,
        "three_repetition_reliability_estimate": reliability,
        "approximate_model_correlation_ceiling": (
            float(np.sqrt(reliability)) if reliability is not None else None
        ),
        "interpretation": (
            "Exploratory Spearman-Brown extrapolation from equal-length single-"
            "presentation RDM rank correlations to three averaged repetitions; "
            "assumes independent, exchangeable additive noise in RDM ranks. "
            "Not a measured or strict maximum model correlation."
        ),
    }


def run_vgg16_rsa(processed_dir: Path, cache_dir: Path, *,
                  source: str | Path = STIMULI_URL, batch_size: int = 4,
                  device: str = "cpu", pool_size: int = 7,
                  fetch_only: bool = False,
                  weights_path: Path | None = None,
                  reuse_features: bool = True) -> dict:
    """Fetch exact NSD images and compare 13 layer RDMs with the V1 RDM."""
    processed_dir = Path(processed_dir)
    ids = aligned_ids(processed_dir)
    paths = fetch_stimuli(ids, cache_dir, source=source)
    if fetch_only:
        return {"images": len(paths), "cache_dir": str(cache_dir)}

    brain = np.load(processed_dir / "fmri_v1.npy", allow_pickle=False)
    brain_rdm = correlation_rdm(brain)
    out = processed_dir / ("rsa_vgg16" if pool_size == 7
                           else f"rsa_vgg16_pool{pool_size}")
    out.mkdir(parents=True, exist_ok=True)

    def cached_features() -> dict[str, np.ndarray] | None:
        if not reuse_features:
            return None
        summary_path = out / "summary.json"
        ids_path = out / "image_ids.npy"
        if not summary_path.exists() or not ids_path.exists():
            return None
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        expected_weights = sha256_file(weights_path) if weights_path else None
        if (previous.get("n_images") != len(ids)
                or previous.get("spatial_pooling") != f"adaptive average pool {pool_size}x{pool_size}"
                or previous.get("weights_sha256") != expected_weights
                or previous.get("stimulus_source") != str(source)
                or not np.array_equal(np.load(ids_path, allow_pickle=False), ids)):
            return None
        result = {}
        for name in LAYER_NAMES:
            path = out / f"features_{name}.npy"
            if not path.exists():
                return None
            matrix = np.load(path, allow_pickle=False)
            if matrix.shape[0] != len(ids):
                return None
            result[name] = matrix
        print("VGG16 features: reusing cached activation matrices", flush=True)
        return result

    features = cached_features()
    if features is None:
        features = extract_vgg16(paths, batch_size=batch_size, device=device,
                                 pool_size=pool_size, weights_path=weights_path)
    rdms = {name: correlation_rdm(matrix) for name, matrix in features.items()}
    scores = [{"layer": name, "spearman_rho": compare_rdms(brain_rdm, rdm)}
              for name, rdm in rdms.items()]
    np.save(out / "image_ids.npy", ids)
    np.save(out / "rdm_v1.npy", brain_rdm)
    for name in features:
        np.save(out / f"features_{name}.npy", features[name])
        np.save(out / f"rdm_{name}.npy", rdms[name])
    with (out / "layer_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=("layer", "spearman_rho"))
        writer.writeheader()
        writer.writerows(scores)
    winner = max(scores, key=lambda row: row["spearman_rho"])
    try:
        ceiling = v1_noise_ceiling(processed_dir)
    except (FileNotFoundError, ValueError) as exc:
        ceiling = {"error": str(exc)}
    summary = {
        "n_images": len(ids), "n_pairs": len(ids) * (len(ids) - 1) // 2,
        "n_layers": len(features), "brain_matrix": str(processed_dir / "fmri_v1.npy"),
        "stimulus_source": str(source), "stimulus_cache": str(cache_dir),
        "model": "torchvision.models.vgg16",
        "weights": ("IMAGENET1K_V1" if weights_path is None
                    else f"local torchvision VGG16 checkpoint: {weights_path}"),
        "weights_sha256": sha256_file(weights_path) if weights_path else None,
        "preprocessing": "torchvision VGG16_Weights.IMAGENET1K_V1.transforms()",
        "activation": "post-ReLU convolution stage",
        "spatial_pooling": f"adaptive average pool {pool_size}x{pool_size}",
        "distance": "1 - Pearson correlation across features per image pair",
        "comparison": "Spearman rho of RDM upper triangles, diagonal excluded",
        "v1_noise_ceiling": ceiling,
        "best_layer": winner, "scores": scores,
        "caveat": "One subject/ROI; layer selection and pooling can affect rankings. "
                  "Image pairs are not independent samples.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_vgg16_generalization(
    development_dir: Path,
    holdout_dir: Path,
    cache_dir: Path,
    **kwargs,
) -> dict:
    """Score the previously published development winner on unseen images.

    The historical development result is read without recomputation or edits,
    and no holdout image is fetched before the ID and checkpoint checks pass.
    """
    development_dir = Path(development_dir)
    holdout_dir = Path(holdout_dir)
    development_ids = aligned_ids(development_dir)
    holdout_ids = aligned_ids(holdout_dir)
    if len(development_ids) != 100 or len(holdout_ids) not in (14, 25):
        raise ValueError(
            "generalization requires 100 development and a 14- or 25-image holdout"
        )
    if np.intersect1d(development_ids, holdout_ids).size:
        raise ValueError("development and holdout stimulus IDs overlap")
    baseline = development_dir / "rsa_vgg16" / "summary.json"
    saved_ids = development_dir / "rsa_vgg16" / "image_ids.npy"
    if not baseline.exists() or not saved_ids.exists():
        raise ValueError("published development RSA outputs are missing")
    development = json.loads(baseline.read_text(encoding="utf-8"))
    expected_hash = (
        sha256_file(kwargs["weights_path"]) if kwargs.get("weights_path") else None
    )
    if (not np.array_equal(np.load(saved_ids, allow_pickle=False), development_ids)
            or development.get("n_images") != len(development_ids)
            or development.get("spatial_pooling") !=
            f"adaptive average pool {kwargs.get('pool_size', 7)}x{kwargs.get('pool_size', 7)}"
            or development.get("stimulus_source") != str(kwargs.get("source", STIMULI_URL))
            or development.get("weights_sha256") != expected_hash):
        raise ValueError("development RSA settings or IDs differ from the frozen baseline")
    chosen = development["best_layer"]["layer"]
    holdout = run_vgg16_rsa(
        holdout_dir, Path(cache_dir) / "holdout", **kwargs
    )
    holdout_scores = {
        row["layer"]: float(row["spearman_rho"]) for row in holdout["scores"]
    }
    holdout_rsa_dir = holdout_dir / (
        "rsa_vgg16" if kwargs.get("pool_size", 7) == 7
        else f"rsa_vgg16_pool{kwargs['pool_size']}"
    )
    brain_rdm = np.load(holdout_rsa_dir / "rdm_v1.npy", allow_pickle=False)
    chosen_rdm = np.load(
        holdout_rsa_dir / f"rdm_{chosen}.npy", allow_pickle=False
    )
    interval = image_bootstrap_interval(brain_rdm, chosen_rdm)
    result = {
        "development_images": development["n_images"],
        "holdout_images": holdout["n_images"],
        "development_best_layer": chosen,
        "development_summary": str(baseline),
        "development_image_ids": development_ids.tolist(),
        "holdout_image_ids": holdout_ids.tolist(),
        "weights_sha256": expected_hash,
        "development_score": float(development["best_layer"]["spearman_rho"]),
        "holdout_score_fixed_layer": holdout_scores[chosen],
        "holdout_image_bootstrap_interval": interval,
        "holdout_layer_scores_diagnostic": holdout_scores,
        "selection_rule": "best development-set Spearman RSA layer only",
        "leakage_guard": "holdout score did not select layer, pooling, or preprocessing",
    }
    Path(holdout_dir).joinpath("rsa_vgg16_generalization.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def run_cross_subject_rsa(
    processed_dirs: list[Path],
    *,
    output_dir: Path,
    n_bootstrap: int = 2000,
    seed: int = 20261212,
) -> dict:
    """Leave-one-subject-out layer selection on the *same* shared image set.

    For each held-out subject, the layer with the highest mean Spearman rho
    among the training subjects is fixed, then scored on that subject. This
    measures participant generalization of the layer-selection procedure; all
    subjects use identical image IDs, and no voxel correspondence is required.
    """
    processed_dirs = [Path(p) for p in processed_dirs]
    if len(processed_dirs) < 2:
        raise ValueError("cross-subject evaluation requires at least two subjects")
    image_sets = [aligned_ids(p) for p in processed_dirs]
    if any(not np.array_equal(image_sets[0], ids) for ids in image_sets[1:]):
        raise ValueError("subjects must have identical image-ID order")
    score_tables, rdms = [], []
    for directory in processed_dirs:
        summary_path = Path(directory) / "rsa_vgg16" / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        scores = {row["layer"]: float(row["spearman_rho"])
                  for row in summary["scores"]}
        if tuple(scores) != LAYER_NAMES:
            raise ValueError(f"{summary_path} does not contain the expected layers")
        score_tables.append(scores)
        rsa_dir = Path(directory) / "rsa_vgg16"
        rdms.append({
            name: np.load(rsa_dir / f"rdm_{name}.npy", allow_pickle=False)
            for name in ("v1", *LAYER_NAMES)
        })
    for index in range(1, len(rdms)):
        for name in LAYER_NAMES:
            if not np.allclose(rdms[index][name], rdms[0][name], atol=1e-6):
                raise ValueError(
                    f"model RDM {name} differs for "
                    f"{processed_dirs[index].name}; images or features disagree"
                )
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    folds = []
    folds_path = Path(output_dir) / "cross_subject_folds.json"
    for held in range(len(processed_dirs)):
        training = [i for i in range(len(processed_dirs)) if i != held]
        chosen = max(
            LAYER_NAMES,
            key=lambda name: float(np.mean([score_tables[i][name]
                                            for i in training])),
        )
        interval = image_bootstrap_interval(
            rdms[held]["v1"], rdms[held][chosen],
            seed=seed, n_bootstrap=n_bootstrap,
        )
        folds.append({
            "subject": processed_dirs[held].name,
            "held_out_score": score_tables[held][chosen],
            "selected_layer": chosen,
            "training_mean_scores": {
                name: float(np.mean([score_tables[i][name] for i in training]))
                for name in LAYER_NAMES
            },
            "held_out_mean_rho_across_layers": float(
                np.mean(list(score_tables[held].values()))
            ),
            "held_out_best_layer_diagnostic": max(
                score_tables[held], key=score_tables[held].get
            ),
            "held_out_image_bootstrap_interval": interval,
            "image_ids_equal_to_reference": True,
        })
    folds_path.write_text(json.dumps(folds, indent=2), encoding="utf-8")
    held_scores = [f["held_out_score"] for f in folds]
    best_diagnostic = [f["held_out_best_layer_diagnostic"] == f["selected_layer"]
                       for f in folds]
    selection_counts = {
        name: sum(1 for f in folds if f["selected_layer"] == name)
        for name in LAYER_NAMES
    }
    result = {
        "n_subjects": len(processed_dirs),
        "subjects": [p.name for p in processed_dirs],
        "selection_rule": "mean training-subject Spearman rho; layer fixed before held-out scoring",
        "n_bootstrap": n_bootstrap,
        "image_ids": image_sets[0].tolist(),
        "folds": folds,
        "held_out_mean_rho": float(np.mean(held_scores)),
        "held_out_min_rho": float(np.min(held_scores)),
        "held_out_max_rho": float(np.max(held_scores)),
        "selected_layer_was_held_out_best_count": int(sum(best_diagnostic)),
        "layer_selection_counts": selection_counts,
        "paired_layer_comparison": paired_layer_comparison(
            score_tables, seed=seed, n_bootstrap=n_bootstrap,
        ),
        "caveat": ("Leave-one-subject-out on one shared image set. Subject-specific "
                   "image composition is held fixed; exploratory, not a population test."),
        "small_sample_warning": (
            None if len(processed_dirs) >= 4 else
            "Fewer than four subjects: folds are descriptive, not a stable "
            "selection estimate."
        ),
        "model_rdms_consistent_across_subjects": True,
        "leakage_guard": "held-out subject's scores never influence its selected layer",
    }
    (Path(output_dir) / "cross_subject_rsa.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


_RSA_SETTING_KEYS = (
    "spatial_pooling", "weights_sha256", "preprocessing", "activation",
    "distance", "comparison", "stimulus_source",
)


def _read_layer_scores(summary_path: Path) -> tuple[dict, dict[str, float]]:
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    scores = {row["layer"]: float(row["spearman_rho"])
              for row in summary["scores"]}
    if tuple(scores) != LAYER_NAMES:
        raise ValueError(f"{summary_path} does not contain the expected layers")
    return summary, scores


def _load_rdms(rsa_dir: Path) -> dict[str, np.ndarray]:
    return {name: np.load(Path(rsa_dir) / f"rdm_{name}.npy", allow_pickle=False)
            for name in ("v1", *LAYER_NAMES)}


def run_cross_subject_holdout_rsa(
    development_dirs: list[Path],
    holdout_dirs: list[Path],
    *,
    output_dir: Path,
    n_bootstrap: int = 2000,
    seed: int = 20261212,
    holdout_subset: str = "holdout25",
) -> dict:
    """Select a layer on development images, score it on unseen images.

    For each held-out participant, the layer is chosen from the *other*
    participants' ``special100`` scores and then scored on that participant's
    own holdout images. Holdout scores never enter selection, model RDMs must be
    identical across subjects, and every summary is re-checked against its saved
    RDMs before use.
    """
    development_dirs = [Path(p) for p in development_dirs]
    holdout_dirs = [Path(p) for p in holdout_dirs]
    n_subjects = len(development_dirs)
    if n_subjects < 2 or len(holdout_dirs) != n_subjects:
        raise ValueError(
            "need matched development and holdout directories for at least two subjects"
        )
    development_ids = [aligned_ids(p) for p in development_dirs]
    holdout_ids = [aligned_ids(p) for p in holdout_dirs]
    if any(not np.array_equal(development_ids[0], ids)
           for ids in development_ids[1:]):
        raise ValueError("subjects must share one development image set in the same order")
    if any(not np.array_equal(holdout_ids[0], ids) for ids in holdout_ids[1:]):
        raise ValueError("subjects must share one holdout image set in the same order")
    if np.intersect1d(development_ids[0], holdout_ids[0]).size:
        raise ValueError("development and holdout stimulus IDs overlap")
    if len(holdout_ids[0]) < 5:
        raise ValueError("holdout set is too small for bootstrap resampling")

    development_scores, holdout_scores = [], []
    summaries: list[tuple[dict, dict]] = []
    for development, holdout in zip(development_dirs, holdout_dirs):
        dev_summary, dev_scores = _read_layer_scores(
            development / "rsa_vgg16" / "summary.json"
        )
        hold_summary, hold_scores = _read_layer_scores(
            holdout / "rsa_vgg16" / "summary.json"
        )
        for summary, ids, label in ((dev_summary, development_ids[0], "development"),
                                    (hold_summary, holdout_ids[0], "holdout")):
            if summary.get("n_images") != len(ids):
                raise ValueError(f"{label} RSA summary image count disagrees with IDs")
        development_scores.append(dev_scores)
        holdout_scores.append(hold_scores)
        summaries.append((dev_summary, hold_summary))

    reference = summaries[0][0]
    for dev_summary, hold_summary in summaries:
        for summary, label in ((dev_summary, "development"), (hold_summary, "holdout")):
            for key in _RSA_SETTING_KEYS:
                if summary.get(key) != reference.get(key):
                    raise ValueError(
                        f"{label} RSA setting {key!r} differs across subjects"
                    )

    for directory, ids in zip(development_dirs, development_ids):
        saved = Path(directory) / "rsa_vgg16" / "image_ids.npy"
        if not saved.exists() or not np.array_equal(np.load(saved), ids):
            raise ValueError(f"{saved} disagrees with the published image order")
    for directory, ids in zip(holdout_dirs, holdout_ids):
        saved = Path(directory) / "rsa_vgg16" / "image_ids.npy"
        if not saved.exists() or not np.array_equal(np.load(saved), ids):
            raise ValueError(f"{saved} disagrees with the published image order")

    development_rdms = [
        _load_rdms(Path(directory) / "rsa_vgg16") for directory in development_dirs
    ]
    holdout_rdms = [
        _load_rdms(Path(directory) / "rsa_vgg16") for directory in holdout_dirs
    ]
    for index in range(1, n_subjects):
        for name in LAYER_NAMES:
            if not np.allclose(holdout_rdms[index][name], holdout_rdms[0][name],
                               atol=1e-6):
                raise ValueError(
                    f"model RDM {name} differs on holdout images for "
                    f"{holdout_dirs[index].name}"
                )
            if not np.allclose(development_rdms[index][name],
                               development_rdms[0][name], atol=1e-6):
                raise ValueError(
                    f"model RDM {name} differs on development images for "
                    f"{development_dirs[index].name}"
                )
    for index in range(n_subjects):
        for rdms, scores, label in (
            (development_rdms[index], development_scores[index], "development"),
            (holdout_rdms[index], holdout_scores[index], "holdout"),
        ):
            for name in LAYER_NAMES:
                if not np.isclose(compare_rdms(rdms["v1"], rdms[name]),
                                  scores[name], atol=1e-9, rtol=0.0):
                    raise ValueError(
                        f"{label} RSA score for {name} disagrees with saved RDMs"
                    )

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    folds = []
    for held in range(n_subjects):
        training = [i for i in range(n_subjects) if i != held]
        chosen = max(
            LAYER_NAMES,
            key=lambda name: float(np.mean([development_scores[i][name]
                                            for i in training])),
        )
        interval = image_bootstrap_interval(
            holdout_rdms[held]["v1"], holdout_rdms[held][chosen],
            seed=seed, n_bootstrap=n_bootstrap,
        )
        folds.append({
            "subject": development_dirs[held].name,
            "selected_layer": chosen,
            "development_training_mean_scores": {
                name: float(np.mean([development_scores[i][name] for i in training]))
                for name in LAYER_NAMES
            },
            "holdout_score": holdout_scores[held][chosen],
            "holdout_mean_rho_across_layers": float(
                np.mean(list(holdout_scores[held].values()))
            ),
            "holdout_best_layer_diagnostic": max(
                holdout_scores[held], key=holdout_scores[held].get
            ),
            "holdout_image_bootstrap_interval": interval,
        })
    folds_path = Path(output_dir) / "cross_subject_holdout_folds.json"
    folds_path.write_text(json.dumps(folds, indent=2), encoding="utf-8")
    holdout_values = [fold["holdout_score"] for fold in folds]
    diagnostic = [fold["holdout_best_layer_diagnostic"] == fold["selected_layer"]
                  for fold in folds]
    if holdout_subset == "holdout25_first30":
        holdout_note = (
            "Seeded random 25-image holdout drawn from the 401 untouched "
            "shared images with all three repetitions inside sessions 1-30 for "
            "all eight subjects (outside special100 and the original holdout25)."
        )
    elif holdout_subset == "holdout14_first30":
        holdout_note = (
            "Availability-matched 14-image subset of the original holdout25: "
            "only images with all three repetitions inside sessions 1-30 for "
            "all eight subjects."
        )
    else:
        holdout_note = (
            "One frozen 25-image holdout set (selected for subject 01; unseen "
            "by every subject during development)."
        )
    result = {
        "n_subjects": n_subjects,
        "subjects": [p.name for p in development_dirs],
        "holdout_subset": holdout_subset,
        "selection_rule": (
            "best mean development-set Spearman rho on training subjects; "
            "layer fixed before holdout scoring"
        ),
        "n_bootstrap": n_bootstrap,
        "development_images": len(development_ids[0]),
        "holdout_images": len(holdout_ids[0]),
        "development_image_ids": development_ids[0].tolist(),
        "holdout_image_ids": holdout_ids[0].tolist(),
        "folds": folds,
        "holdout_mean_rho": float(np.mean(holdout_values)),
        "holdout_min_rho": float(np.min(holdout_values)),
        "holdout_max_rho": float(np.max(holdout_values)),
        "layer_selection_counts": {
            name: sum(1 for fold in folds if fold["selected_layer"] == name)
            for name in LAYER_NAMES
        },
        "selected_layer_was_holdout_best_count": int(sum(diagnostic)),
        "settings_consistent_across_subjects": True,
        "model_rdms_consistent_across_subjects": True,
        "leakage_guard": (
            "held-out subject's holdout scores and RDMs never influence its "
            "selected layer; development scores alone select"
        ),
        "caveat": (
            "Cross-subject and cross-stimulus evaluation on one shared frozen "
            "holdout set. " + holdout_note +
            " Exploratory, not a population estimate."
        ),
    }
    (Path(output_dir) / "cross_subject_holdout_rsa.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result
