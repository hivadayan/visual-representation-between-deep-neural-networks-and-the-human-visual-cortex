"""Image-aligned VGG16 convolutional features and V1/model RSA."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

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
