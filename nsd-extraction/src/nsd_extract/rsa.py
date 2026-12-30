"""Image-aligned VGG16 convolutional features and V1/model RSA."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import fft as scipy_fft
from scipy.stats import binomtest, rankdata, spearmanr

from .io_remote import sha256_file
from .stimuli import STIMULI_URL, aligned_ids, fetch_stimuli

LAYER_NAMES = tuple(
    f"conv{block}_{layer}" for block, count in enumerate((2, 2, 3, 3, 3), 1)
    for layer in range(1, count + 1)
)

UNTRAINED_SEEDS = (0, 1, 2)
PERMUTATION_SEED = 20261212
N_PERMUTATIONS = 10000
PIXEL_BASELINE_SIZE = 64
GABOR_ORIENTATIONS = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GABOR_WAVELENGTHS = (4.0, 8.0, 16.0)
GABOR_SIGMA_RATIO = 0.56
GABOR_GAMMA = 0.5
CONTROL_CACHE_VERSION = 1
LOW_LEVEL_BASELINES = ("pixel_grayscale_64", "gabor_energy_7x7")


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


def across_subject_noise_ceiling(
    image_ids: list[np.ndarray], brain_rdms: list[np.ndarray],
) -> dict:
    """Nili-style across-subject bounds from rank-transformed V1 RDMs.

    The upper group mean includes the tested subject; the lower group mean
    leaves it out. Spearman correlation is computed over unique image pairs.
    """
    if len(brain_rdms) < 2 or len(image_ids) != len(brain_rdms):
        raise ValueError("noise ceiling requires at least two subjects with image IDs")
    reference = np.asarray(image_ids[0])
    if (reference.ndim != 1 or len(reference) < 3 or
            any(not np.array_equal(reference, ids) for ids in image_ids[1:])):
        raise ValueError("noise ceiling requires identical image IDs in the same order")
    upper = np.triu_indices(len(reference), k=1)
    ranked = []
    for rdm in brain_rdms:
        rdm = np.asarray(rdm, dtype=np.float64)
        if (rdm.shape != (len(reference), len(reference))
                or not np.isfinite(rdm).all()
                or not np.allclose(rdm, rdm.T)
                or not np.allclose(np.diag(rdm), 0)):
            raise ValueError("noise ceiling requires aligned, finite, symmetric RDMs")
        values = rdm[upper]
        if np.ptp(values) <= 1e-12:
            raise ValueError("noise ceiling requires nonconstant RDM upper triangles")
        ranked.append(rankdata(values, method="average"))
    ranks = np.stack(ranked)
    total = ranks.sum(axis=0)
    upper_scores = []
    lower_scores = []
    for subject in ranks:
        upper_scores.append(float(spearmanr(subject, total / len(ranks)).statistic))
        lower_scores.append(float(spearmanr(
            subject, (total - subject) / (len(ranks) - 1),
        ).statistic))
    if not np.isfinite(upper_scores + lower_scores).all():
        raise ValueError("noise ceiling group mean has no rank variation")
    upper_mean = float(np.mean(upper_scores))
    lower_mean = float(np.mean(lower_scores))
    if lower_mean > upper_mean + 1e-12:
        raise ValueError("noise ceiling lower bound exceeds upper bound")
    return {
        "lower_bound": lower_mean,
        "upper_bound": upper_mean,
        "lower_per_subject": lower_scores,
        "upper_per_subject": upper_scores,
        "n_subjects": len(ranks),
        "n_images": len(reference),
        "method": "Mean V1 rank-RDM correlation with other subjects (lower) or all subjects (upper)",
    }


def _ceiling_layer_fractions(
    ceiling: dict, score_tables: list[dict[str, float]],
) -> dict[str, dict[str, float | None]]:
    lower = ceiling["lower_bound"]
    return {
        name: {
            "mean_rho": float(np.mean([scores[name] for scores in score_tables])),
            "fraction_of_lower_bound": (
                float(np.mean([scores[name] for scores in score_tables]) / lower)
                if lower > 0 else None
            ),
        }
        for name in LAYER_NAMES
    }


def _require_validated_subjects(directories: list[Path]) -> None:
    for directory in directories:
        report = json.loads(
            (directory / "validation_report.json").read_text(encoding="utf-8")
        )
        if not (report.get("published") and report.get("scientifically_validated")):
            raise ValueError(f"{directory} is not published and scientifically validated")


def permuted_rdm(rdm: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    """Relabel an RDM by permuting rows and columns together."""
    arr = np.asarray(rdm, dtype=np.float64)
    order = np.asarray(permutation)
    if (arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 3
            or not np.isfinite(arr).all()):
        raise ValueError("RDM must be a finite square matrix with at least 3 images")
    n = len(arr)
    if (order.shape != (n,) or order.dtype.kind not in "iu"
            or not np.array_equal(np.sort(order), np.arange(n))):
        raise ValueError("permutation must be a permutation of image indices")
    out = arr[np.ix_(order, order)]
    out = (out + out.T) * 0.5
    np.fill_diagonal(out, 0.0)
    return out


def permutation_test_rdms(
    brain: np.ndarray,
    models: dict[str, np.ndarray],
    *,
    n_permutations: int = N_PERMUTATIONS,
    seed: int = PERMUTATION_SEED,
) -> dict:
    """One-sided label-permutation test of RDM association.

    Image labels of the V1 RDM are permuted (rows and columns together) on each
    draw. The same draw is applied to every model layer, allowing a max
    statistic across layers for family-wise error control. The p-value is the
    finite-sample Monte Carlo tail ``(1 + exceedances) / (1 + permutations)``.
    Only positive association is tested because RSA is directional here.
    """
    brain = np.asarray(brain, dtype=np.float64)
    names = list(models)
    if (brain.ndim != 2 or brain.shape[0] != brain.shape[1] or brain.shape[0] < 3
            or not np.isfinite(brain).all() or not names):
        raise ValueError("need a finite square brain RDM with at least 3 images and models")
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    n = len(brain)
    upper = np.triu_indices(n, k=1)
    iu, ju = upper
    for name in names:
        model = np.asarray(models[name], dtype=np.float64)
        if (model.shape != brain.shape or not np.isfinite(model).all()):
            raise ValueError(f"model RDM {name} must be finite and match the brain RDM")

    brain_ranks = rankdata(brain[upper], method="average")
    brain_rank_matrix = np.zeros((n, n), dtype=np.float64)
    brain_rank_matrix[upper] = brain_ranks
    brain_rank_matrix[(ju, iu)] = brain_ranks
    brain_centered = brain_ranks - brain_ranks.mean()
    brain_norm = float(np.linalg.norm(brain_centered))
    if brain_norm <= 1e-12:
        raise ValueError("constant or invalid brain RDM upper triangle")

    model_rank_vectors = []
    observed = []
    for name in names:
        ranks = rankdata(np.asarray(models[name], dtype=np.float64)[upper],
                         method="average")
        centered = ranks - ranks.mean()
        norm = float(np.linalg.norm(centered))
        if norm <= 1e-12:
            raise ValueError(f"constant or invalid RDM upper triangle for {name}")
        unit = centered / norm
        model_rank_vectors.append(unit)
        observed.append(float(np.dot(unit, brain_centered) / brain_norm))
    observed_array = np.asarray(observed, dtype=np.float64)
    model_matrix = np.stack(model_rank_vectors, axis=0)

    rng = np.random.default_rng(seed)
    exceedances = np.zeros(len(names), dtype=np.int64)
    perm_max = np.empty(n_permutations, dtype=np.float64)
    tolerance = 1e-12
    for draw in range(n_permutations):
        order = rng.permutation(n)
        permuted_ranks = brain_rank_matrix[order[iu], order[ju]]
        centered = permuted_ranks - permuted_ranks.mean()
        denom = float(np.linalg.norm(centered))
        if denom <= 1e-12:
            raise ValueError("constant or invalid permuted brain RDM upper triangle")
        rhos = (model_matrix @ centered) / denom
        exceedances += rhos >= observed_array - tolerance
        perm_max[draw] = float(rhos.max())

    raw_p = (1 + exceedances) / (n_permutations + 1)
    best_index = int(np.argmax(observed_array))
    max_counts = np.asarray([
        int((perm_max >= value - tolerance).sum()) for value in observed_array
    ])
    adjusted_p = (1 + max_counts) / (n_permutations + 1)
    family_wise_p = (1 + int((perm_max >= observed_array[best_index] - tolerance).sum())) / (
        n_permutations + 1
    )
    per_layer = {
        name: {
            "observed_rho": float(observed_array[index]),
            "permutation_p_value": float(raw_p[index]),
            "family_wise_adjusted_p_value": float(adjusted_p[index]),
        }
        for index, name in enumerate(names)
    }
    return {
        "n_permutations": n_permutations,
        "seed": seed,
        "alternative": "greater",
        "per_layer": per_layer,
        "family_wise": {
            "method": (
                f"max statistic across {len(names)} model layers; shared V1 label "
                "permutation per draw; one-sided"
            ),
            "observed_max_rho": float(observed_array[best_index]),
            "best_layer": names[best_index],
            "p_value": float(family_wise_p),
        },
    }


def _load_grayscale(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    with Image.open(path) as image:
        gray = image.convert("L")
        if size is not None:
            gray = gray.resize(size, Image.Resampling.BILINEAR)
        return np.asarray(gray, dtype=np.float64)


def pixel_baseline_rdm(
    paths: list[Path], *, size: int = PIXEL_BASELINE_SIZE,
) -> np.ndarray:
    """Grayscale 64x64 pixel-vector RDM (same correlation-distance definition)."""
    if size < 1 or not paths:
        raise ValueError("need images and a positive pixel-baseline size")
    features = np.stack([
        _load_grayscale(path, (size, size)).reshape(-1) for path in paths
    ])
    return correlation_rdm(features)


def _gabor_kernels(
    *,
    orientations: tuple[float, ...] = GABOR_ORIENTATIONS,
    wavelengths: tuple[float, ...] = GABOR_WAVELENGTHS,
    sigma_ratio: float = GABOR_SIGMA_RATIO,
    gamma: float = GABOR_GAMMA,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fixed quadrature Gabor pairs (even/odd) with zero-mean even kernels."""
    if sigma_ratio <= 0 or gamma <= 0 or not orientations or not wavelengths:
        raise ValueError("Gabor bank needs positive parameters and at least one filter")
    kernels = []
    for wavelength in wavelengths:
        sigma = sigma_ratio * wavelength
        radius = max(1, int(np.ceil(3.0 * sigma)))
        coords = np.arange(-radius, radius + 1, dtype=np.float64)
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        for angle in orientations:
            xr = xx * np.cos(angle) + yy * np.sin(angle)
            yr = -xx * np.sin(angle) + yy * np.cos(angle)
            envelope = np.exp(-(xr * xr + gamma * gamma * yr * yr)
                              / (2.0 * sigma * sigma))
            even = envelope * np.cos(2.0 * np.pi * xr / wavelength)
            odd = envelope * np.sin(2.0 * np.pi * xr / wavelength)
            even -= even.mean()
            scale = np.sqrt(np.sum(even * even) + np.sum(odd * odd))
            if scale <= 1e-12:
                raise ValueError("degenerate Gabor kernel")
            kernels.append((even / scale, odd / scale))
    return kernels


def _adaptive_avg_pool_2d(matrix: np.ndarray, output_size: int) -> np.ndarray:
    """Adaptive average pooling with the same bins as PyTorch's 2-D pool."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or output_size < 1 or output_size > min(matrix.shape):
        raise ValueError("pool size must fit within a 2-D feature map")
    height, width = matrix.shape
    pooled = np.empty((output_size, output_size), dtype=np.float64)
    for row in range(output_size):
        y0 = (row * height) // output_size
        y1 = ((row + 1) * height + output_size - 1) // output_size
        for col in range(output_size):
            x0 = (col * width) // output_size
            x1 = ((col + 1) * width + output_size - 1) // output_size
            pooled[row, col] = matrix[y0:y1, x0:x1].mean()
    return pooled


def gabor_energy_baseline_rdm(
    paths: list[Path], *, pool_size: int = 7,
    orientations: tuple[float, ...] = GABOR_ORIENTATIONS,
    wavelengths: tuple[float, ...] = GABOR_WAVELENGTHS,
    sigma_ratio: float = GABOR_SIGMA_RATIO,
    gamma: float = GABOR_GAMMA,
) -> np.ndarray:
    """Fixed Gabor-quadrature energy pooled on an adaptive 7x7 grid."""
    if not paths or pool_size < 1:
        raise ValueError("need images and a positive pooling grid")
    images = [_load_grayscale(path) for path in paths]
    shape = images[0].shape
    if any(image.shape != shape for image in images):
        raise ValueError("all images must have the same shape for the Gabor baseline")
    height, width = shape
    kernels = _gabor_kernels(
        orientations=orientations, wavelengths=wavelengths,
        sigma_ratio=sigma_ratio, gamma=gamma,
    )
    max_kernel = max(kernel.shape[0] for pair in kernels for kernel in pair)
    fft_shape = (
        scipy_fft.next_fast_len(height + max_kernel - 1),
        scipy_fft.next_fast_len(width + max_kernel - 1),
    )
    kernel_ffts = []
    for even, odd in kernels:
        kh, kw = even.shape
        top, left = (kh - 1) // 2, (kw - 1) // 2
        even_padded = np.zeros(fft_shape, dtype=np.float64)
        odd_padded = np.zeros(fft_shape, dtype=np.float64)
        even_padded[:kh, :kw] = even
        odd_padded[:kh, :kw] = odd
        kernel_ffts.append((
            scipy_fft.rfft2(even_padded), scipy_fft.rfft2(odd_padded), top, left,
        ))
    features = []
    for image in images:
        image_fft = scipy_fft.rfft2(image, s=fft_shape)
        pooled_filters = []
        for even_fft, odd_fft, top, left in kernel_ffts:
            even_response = scipy_fft.irfft2(
                image_fft * even_fft, s=fft_shape
            )[top:top + height, left:left + width]
            odd_response = scipy_fft.irfft2(
                image_fft * odd_fft, s=fft_shape
            )[top:top + height, left:left + width]
            energy = np.sqrt(even_response * even_response
                             + odd_response * odd_response)
            pooled_filters.append(_adaptive_avg_pool_2d(energy, pool_size).reshape(-1))
        features.append(np.concatenate(pooled_filters))
    return correlation_rdm(np.stack(features))


def image_bootstrap_interval(
    brain: np.ndarray,
    model: np.ndarray,
    *,
    seed: int = 20261212,
    n_bootstrap: int = 2000,
) -> dict:
    """Percentile interval resampling images, not RDM pairs.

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
    }


def paired_image_bootstrap_difference(
    brain_rdm: np.ndarray,
    model_rdm_a: np.ndarray,
    model_rdm_b: np.ndarray,
    seed: int = 20261212,
    n_bootstrap: int = 2000,
) -> dict:
    """Percentile interval for the paired difference rho_a - rho_b.

    Each replicate resamples images once, applies that same resample to both
    layer RDMs and the V1 RDM, excludes duplicate self-pairs, and records
    Spearman(model_a, brain) minus Spearman(model_b, brain). Identical layers
    therefore yield an interval of exactly [0, 0].
    """
    brain = np.asarray(brain_rdm, dtype=np.float64)
    model_a = np.asarray(model_rdm_a, dtype=np.float64)
    model_b = np.asarray(model_rdm_b, dtype=np.float64)
    if (brain.ndim != 2 or brain.shape[0] != brain.shape[1]
            or brain.shape[0] < 3 or n_bootstrap < 1):
        raise ValueError("need matching square RDMs and positive bootstrap count")
    if model_a.shape != brain.shape or model_b.shape != brain.shape:
        raise ValueError("need matching square RDMs and positive bootstrap count")
    if not (np.isfinite(brain).all() and np.isfinite(model_a).all()
            and np.isfinite(model_b).all()):
        raise ValueError("RDMs must be finite")
    rng = np.random.default_rng(seed)
    n_images = len(brain)
    upper = np.triu_indices(n_images, 1)
    differences = []
    for _ in range(n_bootstrap):
        sample = rng.integers(n_images, size=n_images)
        first, second = sample[upper[0]], sample[upper[1]]
        different = first != second
        if different.sum() < 3:
            continue
        rows, cols = first[different], second[different]
        brain_pairs = brain[rows, cols]
        rho_a = float(spearmanr(brain_pairs, model_a[rows, cols]).statistic)
        rho_b = float(spearmanr(brain_pairs, model_b[rows, cols]).statistic)
        if np.isfinite(rho_a) and np.isfinite(rho_b):
            differences.append(rho_a - rho_b)
    if not differences:
        raise ValueError("no valid paired image bootstrap replicates")
    low, high = np.quantile(differences, [0.025, 0.975])
    return {
        "lower": float(low),
        "upper": float(high),
        "interval": [float(low), float(high)],
        "seed": seed,
        "replicates": len(differences),
        "observed_difference": (
            compare_rdms(brain, model_a) - compare_rdms(brain, model_b)
        ),
        "method": "95% paired image bootstrap of rho difference; duplicate self-pairs excluded",
    }


def paired_layer_comparison(
    score_tables: list[dict[str, float]],
    *,
    seed: int = 20261212,
    n_bootstrap: int = 2000,
) -> dict:
    """Compare the two best layers through per-subject paired differences.

    Layers are ranked by mean rho over subjects; differences pair each subject
    with itself. For the scope of the sign test, see the repository Limitations.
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
    }


def extract_vgg16(paths: list[Path], *, batch_size: int = 4, device: str = "cpu",
                  pool_size: int = 7, weights_path: Path | None = None,
                  untrained_seed: int | None = None) -> dict[str, np.ndarray]:
    """Post-ReLU activations for 13 VGG16 convolution stages; spatially pooled.

    Pooling preserves a coarse spatial grid, avoiding multi-GB early-layer
    feature matrices. All layers use the same ImageNet preprocessing and grid.
    ``untrained_seed`` builds the same VGG16 architecture with seeded random
    initialization for a labeled negative control; it is never the reported
    model.
    """
    if not paths or batch_size < 1 or pool_size < 1:
        raise ValueError("need images, positive batch size and positive pool size")
    if untrained_seed is not None and weights_path is not None:
        raise ValueError("untrained_seed and weights_path are mutually exclusive")
    try:
        import torch
        from torch import nn
        from torchvision.models import VGG16_Weights, vgg16
    except (ImportError, OSError) as exc:
        raise RuntimeError("install matching torch and torchvision builds for VGG16 RSA") from exc

    weights = VGG16_Weights.IMAGENET1K_V1
    if untrained_seed is not None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(untrained_seed))
            model = vgg16(weights=None)
    elif weights_path is None:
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
                label = ("VGG16 untrained seed "
                         f"{untrained_seed}" if untrained_seed is not None else "VGG16")
                print(f"{label} images {min(start + batch_size, len(paths))}/{len(paths)}",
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

    The three single-presentation RDMs are compared in pairs. See the
    repository Limitations for the assumptions of this extrapolation.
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
        "method": "Spearman-Brown extrapolation of three single-presentation RDM correlations",
    }


def _image_ids_digest(ids: np.ndarray) -> str:
    return hashlib.sha256(
        ",".join(str(int(value)) for value in np.asarray(ids).reshape(-1)).encode("ascii")
    ).hexdigest()


def _package_version(distribution: str) -> str:
    import importlib.metadata as metadata
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "unavailable"


def model_controls_cache_path(
    cache_dir: Path, ids: np.ndarray, *, pool_size: int, seeds: tuple[int, ...],
    source: str | Path,
) -> Path:
    payload = {
        "schema": CONTROL_CACHE_VERSION,
        "image_ids": [int(value) for value in np.asarray(ids).reshape(-1)],
        "pool_size": int(pool_size),
        "seeds": [int(seed) for seed in seeds],
        "source": str(source),
        "torch": _package_version("torch"),
        "torchvision": _package_version("torchvision"),
        "pixel_size": PIXEL_BASELINE_SIZE,
        "gabor": {
            "orientations": [float(value) for value in GABOR_ORIENTATIONS],
            "wavelengths": [float(value) for value in GABOR_WAVELENGTHS],
            "sigma_ratio": GABOR_SIGMA_RATIO,
            "gamma": GABOR_GAMMA,
            "pool_size": 7,
        },
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]
    return Path(cache_dir) / "controls" / f"model_controls_{digest}.npz"


def load_or_compute_model_controls(
    paths: list[Path], ids: np.ndarray, cache_dir: Path, *,
    batch_size: int, device: str, pool_size: int, seeds: tuple[int, ...],
    source: str | Path = STIMULI_URL,
) -> dict[str, np.ndarray]:
    """Load or compute model-side controls, shared across subjects on same IDs.

    The untrained networks use the same architecture, preprocessing, spatial
    pooling and distance metric as the reported VGG16, differing only in their
    seeded random initialization. They are controls, never the reported model.
    """
    seeds = tuple(int(seed) for seed in seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("untrained control seeds must be non-empty and unique")
    expected = [f"untrained_{seed}_{name}" for seed in seeds for name in LAYER_NAMES]
    expected += ["baseline_pixel_grayscale_64", "baseline_gabor_energy_7x7"]
    cache_path = model_controls_cache_path(
        cache_dir, ids, pool_size=pool_size, seeds=seeds, source=source,
    )
    if cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as saved:
                arrays = {key: saved[key] for key in saved.files}
            if all(key in arrays for key in expected):
                print("model controls: reusing cached RDMs", flush=True)
                return {key: arrays[key] for key in expected}
        except (OSError, ValueError):
            pass
    arrays = {
        "baseline_pixel_grayscale_64": pixel_baseline_rdm(paths),
        "baseline_gabor_energy_7x7": gabor_energy_baseline_rdm(paths, pool_size=7),
    }
    for seed in seeds:
        print(f"untrained VGG16 control: seed {seed}", flush=True)
        features = extract_vgg16(
            paths, batch_size=batch_size, device=device, pool_size=pool_size,
            untrained_seed=seed,
        )
        for name in LAYER_NAMES:
            arrays[f"untrained_{seed}_{name}"] = correlation_rdm(features[name])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".npz.part")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    temporary.replace(cache_path)
    return {key: arrays[key] for key in expected}


def compute_controls_summary(
    ids: np.ndarray, brain_rdm: np.ndarray, pretrained_rdms: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray], *, seeds: tuple[int, ...], pool_size: int,
    weights_sha256: str | None, stimulus_source: str | Path,
    n_permutations: int = N_PERMUTATIONS,
    permutation_seed: int = PERMUTATION_SEED,
) -> dict:
    """Compute control scores, low-level baselines and label-permutation tests."""
    seeds = tuple(int(seed) for seed in seeds)
    untrained_layers = {}
    for name in LAYER_NAMES:
        seed_rhos = [
            {
                "seed": seed,
                "spearman_rho": compare_rdms(
                    brain_rdm, arrays[f"untrained_{seed}_{name}"]
                ),
            }
            for seed in seeds
        ]
        values = np.asarray([row["spearman_rho"] for row in seed_rhos], dtype=np.float64)
        untrained_layers[name] = {
            "seed_rhos": seed_rhos,
            "mean_rho": float(values.mean()),
            "min_rho": float(values.min()),
            "max_rho": float(values.max()),
            "range_rho": float(values.max() - values.min()),
        }
    low_level = {
        "pixel_grayscale_64": {
            "spearman_rho": compare_rdms(
                brain_rdm, arrays["baseline_pixel_grayscale_64"]
            ),
            "description": (
                "Grayscale images resized to 64x64; flattened pixel vectors; "
                "same 1 - Pearson correlation RDM definition."
            ),
            "preprocessing": "PIL convert('L'); bilinear resize to 64x64",
        },
        "gabor_energy_7x7": {
            "spearman_rho": compare_rdms(
                brain_rdm, arrays["baseline_gabor_energy_7x7"]
            ),
            "description": (
                "Quadrature Gabor-filter energy pooled on a 7x7 adaptive average "
                "grid; same 1 - Pearson correlation RDM definition."
            ),
            "parameters": {
                "orientations_degrees": [
                    float(np.degrees(angle)) for angle in GABOR_ORIENTATIONS
                ],
                "wavelengths_pixels": list(GABOR_WAVELENGTHS),
                "sigma_ratio": GABOR_SIGMA_RATIO,
                "aspect_gamma": GABOR_GAMMA,
                "pooling": "adaptive average pool 7x7",
                "grayscale": "PIL convert('L') at native resolution",
                "quadrature": "sqrt(even^2 + odd^2)",
            },
        },
    }
    permutation = permutation_test_rdms(
        brain_rdm, {name: pretrained_rdms[name] for name in LAYER_NAMES},
        n_permutations=n_permutations, seed=permutation_seed,
    )
    return {
        "image_ids_sha256": _image_ids_digest(ids),
        "n_images": len(ids),
        "spatial_pooling": f"adaptive average pool {pool_size}x{pool_size}",
        "weights_sha256": weights_sha256,
        "stimulus_source": str(stimulus_source),
        "untrained_weights": {
            "control_only": True,
            "seeds": list(seeds),
            "n_seeds": len(seeds),
            "initialization": (
                "torch.manual_seed(seed) before torchvision.models.vgg16(weights=None); "
                "same architecture, preprocessing, pooling and RDM metric as reported model"
            ),
            "per_layer": untrained_layers,
        },
        "low_level_baselines": low_level,
        "permutation_test": permutation,
        "method": "Untrained VGG16, low-level baseline and label-permutation controls",
    }


def write_baselines_csv(path: Path, controls: dict) -> None:
    """Write layer controls and low-level baselines next to layer_scores.csv."""
    untrained = controls["untrained_weights"]
    seeds = [int(seed) for seed in untrained["seeds"]]
    per_layer = untrained["per_layer"]
    permutation = controls["permutation_test"]["per_layer"]
    fieldnames = [
        "entry_type", "name", "spearman_rho",
        "untrained_mean_rho", "untrained_min_rho", "untrained_max_rho",
        *[f"untrained_seed_{seed}_rho" for seed in seeds],
        "permutation_p_value", "family_wise_adjusted_p_value",
    ]
    rows = []
    for name in LAYER_NAMES:
        layer = per_layer[name]
        seed_values = {row["seed"]: row["spearman_rho"] for row in layer["seed_rhos"]}
        rows.append({
            "entry_type": "vgg16_layer",
            "name": name,
            "spearman_rho": permutation[name]["observed_rho"],
            "untrained_mean_rho": layer["mean_rho"],
            "untrained_min_rho": layer["min_rho"],
            "untrained_max_rho": layer["max_rho"],
            **{f"untrained_seed_{seed}_rho": seed_values[seed] for seed in seeds},
            "permutation_p_value": permutation[name]["permutation_p_value"],
            "family_wise_adjusted_p_value":
                permutation[name]["family_wise_adjusted_p_value"],
        })
    for name in LOW_LEVEL_BASELINES:
        rows.append({
            "entry_type": "low_level_baseline",
            "name": name,
            "spearman_rho": controls["low_level_baselines"][name]["spearman_rho"],
            "untrained_mean_rho": "", "untrained_min_rho": "",
            "untrained_max_rho": "",
            **{f"untrained_seed_{seed}_rho": "" for seed in seeds},
            "permutation_p_value": "", "family_wise_adjusted_p_value": "",
        })
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_vgg16_rsa(processed_dir: Path, cache_dir: Path, *,
                  source: str | Path = STIMULI_URL, batch_size: int = 4,
                  device: str = "cpu", pool_size: int = 7,
                  fetch_only: bool = False,
                  weights_path: Path | None = None,
                  reuse_features: bool = True, controls: bool = False,
                  n_permutations: int = N_PERMUTATIONS,
                  permutation_seed: int = PERMUTATION_SEED,
                  bootstrap_seed: int = 20261212,
                  n_bootstrap: int = 2000,
                  untrained_seeds: tuple[int, ...] = UNTRAINED_SEEDS) -> dict:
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
    summary_path = out / "summary.json"
    previous_summary = {}
    if summary_path.is_file():
        try:
            previous_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous_summary = {}

    def cached_features() -> dict[str, np.ndarray] | None:
        if not reuse_features:
            return None
        summary_path = out / "summary.json"
        ids_path = out / "image_ids.npy"
        if not summary_path.exists() or not ids_path.exists():
            return None
        try:
            previous = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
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
    weights_sha = sha256_file(weights_path) if weights_path else None
    controls_summary = None
    baselines_path = out / "baselines.csv"
    if controls:
        control_arrays = load_or_compute_model_controls(
            paths, ids, cache_dir, batch_size=batch_size, device=device,
            pool_size=pool_size, seeds=tuple(untrained_seeds), source=source,
        )
        controls_summary = compute_controls_summary(
            ids, brain_rdm, rdms, control_arrays, seeds=tuple(untrained_seeds),
            pool_size=pool_size, weights_sha256=weights_sha,
            stimulus_source=source, n_permutations=n_permutations,
            permutation_seed=permutation_seed,
        )
        write_baselines_csv(baselines_path, controls_summary)
    else:
        prior_controls = previous_summary.get("controls")
        if (isinstance(prior_controls, dict) and baselines_path.is_file()
                and prior_controls.get("image_ids_sha256") == _image_ids_digest(ids)
                and prior_controls.get("n_images") == len(ids)
                and prior_controls.get("spatial_pooling")
                == f"adaptive average pool {pool_size}x{pool_size}"
                and prior_controls.get("weights_sha256") == weights_sha
                and prior_controls.get("stimulus_source") == str(source)):
            controls_summary = prior_controls
        elif baselines_path.exists():
            baselines_path.unlink()
    ranked_scores = sorted(
        scores, key=lambda row: row["spearman_rho"], reverse=True
    )
    top_layer, second_layer = ranked_scores[0], ranked_scores[1]
    paired_bootstrap = paired_image_bootstrap_difference(
        brain_rdm,
        rdms[top_layer["layer"]],
        rdms[second_layer["layer"]],
        seed=bootstrap_seed,
        n_bootstrap=n_bootstrap,
    )
    paired_bootstrap["better_layer"] = top_layer["layer"]
    paired_bootstrap["worse_layer"] = second_layer["layer"]
    winner = top_layer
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
        "weights_sha256": weights_sha,
        "preprocessing": "torchvision VGG16_Weights.IMAGENET1K_V1.transforms()",
        "activation": "post-ReLU convolution stage",
        "spatial_pooling": f"adaptive average pool {pool_size}x{pool_size}",
        "distance": "1 - Pearson correlation across features per image pair",
        "comparison": "Spearman rho of RDM upper triangles, diagonal excluded",
        "v1_noise_ceiling": ceiling,
        "best_layer": winner, "scores": scores,
        "paired_image_bootstrap_difference": paired_bootstrap,
        "method": "Spearman correlation of V1 and model RDM upper triangles",
    }
    if controls_summary is not None:
        summary["controls"] = controls_summary
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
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


def aggregate_controls_across_subjects(
    summaries: list[dict], subject_names: list[str],
) -> dict | None:
    """Summarize per-subject controls when every subject has them."""
    controls = [summary.get("controls") for summary in summaries]
    if not all(isinstance(control, dict) for control in controls):
        return None
    reference = controls[0]
    seeds = [int(seed) for seed in reference["untrained_weights"]["seeds"]]
    reference_perm = reference["permutation_test"]
    for name, control in zip(subject_names, controls):
        if [int(seed) for seed in control["untrained_weights"]["seeds"]] != seeds:
            raise ValueError(f"control seeds differ for {name}")
        permutation = control["permutation_test"]
        if (permutation.get("n_permutations") != reference_perm.get("n_permutations")
                or permutation.get("seed") != reference_perm.get("seed")):
            raise ValueError(f"permutation settings differ for {name}")
        for layer in LAYER_NAMES:
            if layer not in control["untrained_weights"]["per_layer"]:
                raise ValueError(f"missing untrained control layer {layer} for {name}")
            if layer not in permutation["per_layer"]:
                raise ValueError(f"missing permutation result for {layer} and {name}")
        for baseline in LOW_LEVEL_BASELINES:
            if baseline not in control["low_level_baselines"]:
                raise ValueError(f"missing low-level baseline {baseline} for {name}")

    untrained_per_layer = {}
    for layer in LAYER_NAMES:
        per_subject = {}
        all_seed_scores = []
        for subject, control in zip(subject_names, controls):
            layer_result = control["untrained_weights"]["per_layer"][layer]
            per_subject[subject] = {
                "mean_rho": float(layer_result["mean_rho"]),
                "min_rho": float(layer_result["min_rho"]),
                "max_rho": float(layer_result["max_rho"]),
            }
            all_seed_scores.extend(
                float(row["spearman_rho"]) for row in layer_result["seed_rhos"]
            )
        subject_means = [row["mean_rho"] for row in per_subject.values()]
        untrained_per_layer[layer] = {
            "mean_rho_across_subjects": float(np.mean(subject_means)),
            "min_rho_across_subjects": float(np.min(subject_means)),
            "max_rho_across_subjects": float(np.max(subject_means)),
            "min_seed_rho_across_subjects": float(np.min(all_seed_scores)),
            "max_seed_rho_across_subjects": float(np.max(all_seed_scores)),
            "per_subject": per_subject,
        }

    low_level = {}
    for baseline in LOW_LEVEL_BASELINES:
        per_subject = {
            subject: float(control["low_level_baselines"][baseline]["spearman_rho"])
            for subject, control in zip(subject_names, controls)
        }
        values = list(per_subject.values())
        low_level[baseline] = {
            "mean_rho_across_subjects": float(np.mean(values)),
            "min_rho_across_subjects": float(np.min(values)),
            "max_rho_across_subjects": float(np.max(values)),
            "per_subject": per_subject,
        }

    family_p = {
        subject: float(control["permutation_test"]["family_wise"]["p_value"])
        for subject, control in zip(subject_names, controls)
    }
    permutation = {
        "n_permutations": reference_perm["n_permutations"],
        "seed": reference_perm["seed"],
        "alternative": reference_perm.get("alternative", "greater"),
        "family_wise_p_value_by_subject": family_p,
        "family_wise_p_value_min_across_subjects": float(np.min(list(family_p.values()))),
        "family_wise_p_value_max_across_subjects": float(np.max(list(family_p.values()))),
        "per_layer_p_value_by_subject": {
            layer: {
                subject: float(control["permutation_test"]["per_layer"][layer]
                               ["permutation_p_value"])
                for subject, control in zip(subject_names, controls)
            }
            for layer in LAYER_NAMES
        },
        "per_layer_family_wise_adjusted_p_value_by_subject": {
            layer: {
                subject: float(control["permutation_test"]["per_layer"][layer]
                               ["family_wise_adjusted_p_value"])
                for subject, control in zip(subject_names, controls)
            }
            for layer in LAYER_NAMES
        },
    }
    return {
        "n_subjects": len(subjects := list(subject_names)),
        "subjects": subjects,
        "untrained_weights": {
            "seeds": seeds,
            "n_seeds": len(seeds),
            "per_layer": untrained_per_layer,
        },
        "low_level_baselines": low_level,
        "permutation_test": permutation,
        "method": "Per-subject control scores aggregated across subjects",
    }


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
    _require_validated_subjects(processed_dirs)
    image_sets = [aligned_ids(p) for p in processed_dirs]
    if any(not np.array_equal(image_sets[0], ids) for ids in image_sets[1:]):
        raise ValueError("subjects must have identical image-ID order")
    score_tables, rdms, summaries = [], [], []
    for directory in processed_dirs:
        summary_path = Path(directory) / "rsa_vgg16" / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        scores = {row["layer"]: float(row["spearman_rho"])
                  for row in summary["scores"]}
        if tuple(scores) != LAYER_NAMES:
            raise ValueError(f"{summary_path} does not contain the expected layers")
        summaries.append(summary)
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
    ceiling = across_subject_noise_ceiling(
        image_sets, [subject["v1"] for subject in rdms],
    )
    ceiling["layers"] = _ceiling_layer_fractions(ceiling, score_tables)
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
        "across_subject_noise_ceiling": ceiling,
        "paired_layer_comparison": paired_layer_comparison(
            score_tables, seed=seed, n_bootstrap=n_bootstrap,
        ),
        "method": "Leave-one-subject-out layer selection and scoring on shared images",
        "small_sample_warning": (
            None if len(processed_dirs) >= 4 else
            "Fewer than four subjects: folds are descriptive, not a stable "
            "selection estimate."
        ),
        "model_rdms_consistent_across_subjects": True,
        "leakage_guard": "held-out subject's scores never influence its selected layer",
    }
    controls = aggregate_controls_across_subjects(
        summaries, [directory.name for directory in processed_dirs],
    )
    if controls is not None:
        result["controls"] = controls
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
    _require_validated_subjects(development_dirs + holdout_dirs)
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

    ceiling = across_subject_noise_ceiling(
        holdout_ids, [subject["v1"] for subject in holdout_rdms],
    )
    ceiling["layers"] = _ceiling_layer_fractions(ceiling, holdout_scores)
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
        "across_subject_noise_ceiling": ceiling,
        "selected_layer_was_holdout_best_count": int(sum(diagnostic)),
        "settings_consistent_across_subjects": True,
        "model_rdms_consistent_across_subjects": True,
        "leakage_guard": (
            "held-out subject's holdout scores and RDMs never influence its "
            "selected layer; development scores alone select"
        ),
        "method": "Development-set LOSO selection; shared holdout-set scoring",
    }
    (Path(output_dir) / "cross_subject_holdout_rsa.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result
