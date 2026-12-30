"""Figures for the saved VGG16-versus-V1 RSA result.

Reads saved RDMs and scores from ``rsa.run_vgg16_rsa``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .rsa import LAYER_NAMES, compare_rdms

SEQUENTIAL_CMAP = "viridis"
DIVERGING_CMAP = "RdBu_r"


def _ranking(values: np.ndarray) -> np.ndarray:
    """Average ranks (1 = most similar pair) for a vector of dissimilarities."""
    from scipy.stats import rankdata

    return rankdata(values, method="average").astype(np.float32)


def rank_difference_rdm(model: np.ndarray, brain: np.ndarray) -> np.ndarray:
    """Per-pair change in ranking between the layer RDM and the V1 RDM.

    Positive values mean the pair is *less* similar under the layer than
    under V1 (lower similarity rank). The diagonal is set to zero.
    """
    if model.shape != brain.shape or model.ndim != 2 or model.shape[0] != model.shape[1]:
        raise ValueError("model and brain RDMs must be aligned square matrices")
    upper = np.triu_indices(len(brain), k=1)
    # Distance rank 1 = smallest distance = most similar. Rank differences
    # therefore track relative dissimilarity across image pairs.
    diff = np.zeros_like(brain, dtype=np.float64)
    diff[upper] = _ranking(model[upper]) - _ranking(brain[upper])
    diff[(upper[1], upper[0])] = diff[upper]
    return diff.astype(np.float32)


def rank_percentile_rdm(rdm: np.ndarray) -> np.ndarray:
    """Map each pair's dissimilarity to a 0-100 percentile rank.

    Every panel then uses the same 0-100 scale and the same metric (rank)
    that the Spearman RSA score is based on. Absolute distances are *not*
    comparable across feature spaces and are shown separately.
    """
    rdm = np.asarray(rdm, dtype=np.float64)
    if rdm.shape != (len(rdm), len(rdm)):
        raise ValueError("RDM must be square")
    upper = np.triu_indices(len(rdm), k=1)
    n_pairs = upper[0].size  # len(upper) would be 2: the tuple of index arrays
    ranks = (_ranking(rdm[upper]) - 0.5) / n_pairs * 100.0
    out = np.zeros_like(rdm)
    out[upper] = ranks
    out[(upper[1], upper[0])] = ranks
    return out


def v1_cluster_order(brain: np.ndarray) -> np.ndarray:
    """Display order that clusters V1's most similar image pairs together.

    Average-linkage hierarchical clustering of the V1 RDM with optimal leaf
    ordering. Only the *display order* changes: every RDM value and every pair
    comparison stays exactly as saved.
    """
    from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
    from scipy.spatial.distance import squareform

    brain = np.asarray(brain, dtype=np.float64)
    n = len(brain)
    if brain.shape != (n, n):
        raise ValueError("V1 RDM must be square")
    condensed = squareform(brain, checks=False)
    tree = linkage(condensed, method="average")
    tree = optimal_leaf_ordering(tree, condensed)
    order = np.asarray(leaves_list(tree), dtype=np.intp)
    if not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError("clustering did not return a permutation of the images")
    return order


def _reorder(matrix: np.ndarray, order: np.ndarray) -> np.ndarray:
    return matrix[np.ix_(order, order)]


def _load(out: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], pd.DataFrame]:
    out = Path(out)
    ids = np.load(out / "image_ids.npy", allow_pickle=False)
    brain = np.load(out / "rdm_v1.npy", allow_pickle=False)
    scores = pd.read_csv(out / "layer_scores.csv")
    missing = [name for name in LAYER_NAMES if not (out / f"rdm_{name}.npy").exists()]
    if missing:
        raise FileNotFoundError(f"missing layer RDMs: {missing}")
    models = {name: np.load(out / f"rdm_{name}.npy", allow_pickle=False)
              for name in LAYER_NAMES}
    if brain.shape != (len(ids), len(ids)):
        raise ValueError("V1 RDM shape does not match image_ids.npy")
    for name, rdm in models.items():
        if rdm.shape != brain.shape:
            raise ValueError(f"{name} RDM shape does not match the V1 RDM")
        if not np.array_equal(rdm, rdm.T) or not np.allclose(np.diag(rdm), 0):
            raise ValueError(f"{name} RDM is not a zero-diagonal symmetric RDM")
    for name, rho in zip(scores["layer"], scores["spearman_rho"]):
        if abs(compare_rdms(brain, models[name]) - rho) > 1e-9:
            raise ValueError(f"stored score for {name} does not match its RDM")
    return ids, brain, models, scores


def _load_baselines(out: Path) -> dict | None:
    path = Path(out) / "baselines.csv"
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    required = {
        "entry_type", "name", "spearman_rho",
        "untrained_mean_rho", "untrained_min_rho", "untrained_max_rho",
    }
    if not required <= set(frame.columns):
        raise ValueError("baselines.csv is missing required columns")
    layers = frame[frame["entry_type"] == "vgg16_layer"].set_index("name")
    if any(name not in layers.index for name in LAYER_NAMES):
        raise ValueError("baselines.csv must include every VGG16 layer")
    if layers[["untrained_mean_rho", "untrained_min_rho", "untrained_max_rho"]].isna().any().any():
        raise ValueError("untrained control columns must be numeric for every layer")
    layer_controls = {
        name: {
            "mean": float(layers.loc[name, "untrained_mean_rho"]),
            "min": float(layers.loc[name, "untrained_min_rho"]),
            "max": float(layers.loc[name, "untrained_max_rho"]),
        }
        for name in LAYER_NAMES
    }
    low_rows = frame[frame["entry_type"] == "low_level_baseline"]
    low_level = {
        str(row["name"]): float(row["spearman_rho"])
        for _, row in low_rows.iterrows()
    }
    return {"layers": layer_controls, "baselines": low_level}


def _load_across_subject_ceiling(out: Path, ids: np.ndarray) -> dict | None:
    """Find this subject's same-image-set ceiling next to its run."""
    out = Path(out)
    match = re.fullmatch(r"subj\d+_(.+)_v1", out.parent.name)
    if not match or out.name != "rsa_vgg16":
        return None
    subset = match.group(1)
    filename = ("cross_subject_rsa.json" if subset == "special100"
                else "cross_subject_holdout_rsa.json")
    path = out.parent.parent / f"cross_subject_{subset}_v1" / filename
    if not path.is_file():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    key = "image_ids" if subset == "special100" else "holdout_image_ids"
    subject_id = out.parent.name.split("_", 1)[0]
    subjects = result.get("subjects", [])
    matches = [
        index for index, name in enumerate(subjects)
        if name.split("_", 1)[0] == subject_id
    ]
    if len(matches) != 1:
        raise ValueError(f"{path} does not include {out.parent.name}")
    if not np.array_equal(result.get(key), ids):
        raise ValueError(f"{path} image IDs disagree with the figure source")
    ceiling = result.get("across_subject_noise_ceiling")
    if not isinstance(ceiling, dict):
        return None
    lowers = ceiling.get("lower_per_subject")
    uppers = ceiling.get("upper_per_subject")
    if (not isinstance(lowers, list) or not isinstance(uppers, list)
            or len(lowers) != len(subjects) or len(uppers) != len(subjects)):
        raise ValueError(f"{path} has missing per-subject noise ceiling bounds")
    lower = float(lowers[matches[0]])
    upper = float(uppers[matches[0]])
    if not (np.isfinite(lower) and np.isfinite(upper) and lower <= upper):
        raise ValueError(f"{path} has invalid noise ceiling bounds")
    return {
        "subject": _subject_label(out),
        "lower_bound": lower,
        "upper_bound": upper,
    }


def _style(plt) -> None:
    plt.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 220,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _rdm_grid(panels, cmap, vmin, vmax, colorbar_label, title, path: Path,
              plt, order: np.ndarray) -> list[Path]:
    """Draw a 2x7 grid of RDM panels with one shared colour scale.

    ``order`` is applied identically to every panel.
    """
    fig, axes = plt.subplots(2, 7, figsize=(21, 7.2), constrained_layout=True)
    image = None
    for ax, (panel_title, matrix) in zip(axes.flat, panels):
        image = ax.imshow(_reorder(matrix, order), cmap=cmap, vmin=vmin, vmax=vmax,
                          interpolation="nearest", aspect="equal")
        ax.set_title(panel_title, fontweight="bold" if panel_title.startswith("V1") else "normal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=axes, shrink=0.6, label=colorbar_label)
    fig.suptitle(title, fontsize=12)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return [path, path.with_suffix(".pdf")]


def plot_rdms(out: Path, fig_dir: Path, order: np.ndarray) -> list[Path]:
    """V1 RDM plus the 13 layer RDMs.

    The main figure is rank-normalised (0-100 percentile), matching the rank
    metric used by RSA. A supplementary figure keeps raw dissimilarity on one
    shared scale so the magnitude differences remain visible. Both use the V1
    cluster display order.
    """
    import matplotlib.pyplot as plt

    _style(plt)
    ids, brain, models, _ = _load(out)
    panels = [("V1 (fMRI)", brain)] + [(name, models[name]) for name in LAYER_NAMES]
    upper = np.triu_indices(len(ids), 1)

    ranked = [(name, rank_percentile_rdm(matrix)) for name, matrix in panels]
    written = _rdm_grid(
        ranked, SEQUENTIAL_CMAP, 0, 100,
        "dissimilarity percentile (0 = most similar pair)",
        f"Representational dissimilarity matrices: {len(ids)} NSD images\n"
        "images ordered by hierarchical clustering of the V1 RDM; same order and "
        "scale in every panel",
        fig_dir / "rdm_v1_and_13_layers.png", plt, order)

    everything = np.concatenate([matrix[upper] for _, matrix in panels])
    raw_vmax = float(np.percentile(everything, 99))
    written += _rdm_grid(
        panels, SEQUENTIAL_CMAP, 0, raw_vmax,
        "dissimilarity  (1 − Pearson r)",
        "Raw RDMs on one shared colour scale (99th percentile)\n"
        "V1 cluster order; same colour scale and image order in every panel",
        fig_dir / "rdm_v1_and_13_layers_raw.png", plt, order)
    return written


def plot_rdm_differences(out: Path, fig_dir: Path, order: np.ndarray) -> list[Path]:
    """One rank-difference heatmap per layer comparing its RDM with V1.

    All panels use the V1 cluster display order, so a block that V1 treats as
    similar stays in the same screen position across every layer.
    """
    import matplotlib.pyplot as plt

    _style(plt)
    ids, brain, models, scores = _load(out)
    diffs = {name: rank_difference_rdm(models[name], brain) for name in LAYER_NAMES}
    limit = max(float(np.percentile(np.abs(d[np.triu_indices(len(ids), 1)]), 98))
                for d in diffs.values())
    rhos = dict(zip(scores["layer"], scores["spearman_rho"]))
    fig, axes = plt.subplots(2, 7, figsize=(21, 7.2), constrained_layout=True)
    panels = [(name, diffs[name]) for name in LAYER_NAMES] + [("V1 (reference)", brain)]
    for ax, (title, diff) in zip(axes.flat, panels):
        ax.set_xticks([])
        ax.set_yticks([])
        shown = _reorder(diff, order)
        if title.startswith("V1"):
            ax.imshow(shown, cmap=SEQUENTIAL_CMAP, vmin=0,
                      vmax=float(np.percentile(diff[np.triu_indices(len(ids), 1)], 98)),
                      interpolation="nearest", aspect="equal")
            ax.set_title("V1 RDM (reference; dissimilarity scale)", fontweight="bold")
        else:
            ax.imshow(shown, cmap=DIVERGING_CMAP, vmin=-limit, vmax=limit,
                      interpolation="nearest", aspect="equal")
            ax.set_title(f"{title}   (ρ = {rhos[title]:.3f})")
    mappable = plt.cm.ScalarMappable(
        cmap=DIVERGING_CMAP,
        norm=plt.Normalize(vmin=-limit, vmax=limit))
    fig.colorbar(mappable, ax=axes, shrink=0.6,
                 label="dissimilarity-rank difference  (layer − V1)")
    fig.suptitle("Where each layer's image-pair ranking differs from V1\n"
                 "V1 cluster order; red = pair more dissimilar under the layer than "
                 "under V1; blue = pair more similar",
                 fontsize=12)
    path = fig_dir / "rdm_rank_differences_vs_v1.png"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return [path, path.with_suffix(".pdf")]


def plot_layer_scores(out: Path, fig_dir: Path) -> list[Path]:
    """RSA score by layer with controls and the layer-to-layer change."""
    import matplotlib.pyplot as plt

    _style(plt)
    ids, brain, models, scores = _load(out)
    baselines = _load_baselines(out)
    ceiling = _load_across_subject_ceiling(out, ids)
    order = scores.set_index("layer").loc[list(LAYER_NAMES)]
    rho = order["spearman_rho"].to_numpy()
    x = np.arange(len(LAYER_NAMES))
    changes = np.diff(rho, prepend=np.nan)  # change from the preceding layer

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 7.4), sharex=True,
                                   constrained_layout=True,
                                   gridspec_kw={"height_ratios": (3, 2)})
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in changes[1:]]
    if ceiling is not None:
        lower = ceiling["lower_bound"]
        upper = ceiling["upper_bound"]
        ax1.axhspan(lower, upper, color="#888888", alpha=0.28,
                    label=f"{ceiling['subject']} V1 ceiling ({lower:.3f}–{upper:.3f})",
                    zorder=0)
    ax1.bar(x, rho, color="#4c72b0", width=0.65, label="pretrained VGG16 (reported)")
    ax1.plot(x, rho, color="#222222", marker="o", linewidth=1.2, markersize=4)
    plotted_values = list(rho)
    if ceiling is not None:
        plotted_values.extend([lower, upper])
    if baselines is not None:
        untrained = baselines["layers"]
        control_mean = np.asarray([
            untrained[name]["mean"] for name in LAYER_NAMES
        ])
        control_min = np.asarray([
            untrained[name]["min"] for name in LAYER_NAMES
        ])
        control_max = np.asarray([
            untrained[name]["max"] for name in LAYER_NAMES
        ])
        ax1.fill_between(x, control_min, control_max, color="#7f7f7f", alpha=0.18,
                         label="untrained VGG16 range across seeds")
        ax1.plot(x, control_mean, color="#555555", linestyle="--", linewidth=1.2,
                 marker=".", markersize=4, label="untrained VGG16 mean")
        low_style = {
            "pixel_grayscale_64": ("#1b9e77", "-.", "pixel baseline: grayscale 64x64"),
            "gabor_energy_7x7": ("#d95f02", ":", "Gabor baseline: 4x3, 7x7"),
        }
        for name, value in baselines["baselines"].items():
            color, linestyle, label = low_style.get(
                name, ("#7570b3", (0, (3, 2, 1, 2)), name)
            )
            ax1.axhline(value, color=color, linestyle=linestyle, linewidth=1.3,
                        label=f"{label} (ρ={value:.3f})")
        plotted_values.extend(control_min)
        plotted_values.extend(control_max)
        plotted_values.extend(baselines["baselines"].values())
    best = int(np.argmax(rho))
    ax1.annotate(f"highest: ρ = {rho[best]:.3f}",
                 xy=(best, rho[best] + 0.003),
                 xytext=(best - 0.65, rho[best] + 0.065),
                 ha="right", va="bottom",
                 arrowprops={"arrowstyle": "->", "color": "#444444"}, fontsize=9)
    ax1.axhline(0, color="#999999", linewidth=0.8)
    ax1.set_ylabel("Spearman ρ  (layer RDM vs V1 RDM)")
    subject = _subject_label(out)
    ax1.set_title(
        f"RSA comparison of each VGG16 convolutional layer with {subject} V1",
        fontweight="bold",
    )
    data_min = min(0.0, float(np.min(plotted_values)))
    data_max = max(0.0, float(np.max(plotted_values)))
    span = max(data_max - data_min, 0.1)
    ax1.set_ylim(data_min - 0.06 * span, data_max + 0.20 * span)
    if baselines is not None or ceiling is not None:
        ax1.legend(loc="upper right", fontsize=7.2, ncol=2, framealpha=0.92)
    for i, value in enumerate(rho):
        if i == best:
            continue  # The peak annotation already supplies its value.
        offset = 0.006 if value >= 0 else -0.006
        ax1.text(i, value + offset, f"{value:.2f}", ha="center",
                 va="bottom" if value >= 0 else "top", fontsize=7)

    ax2.bar(x[1:], changes[1:], color=colors)
    ax2.axhline(0, color="#999999", linewidth=0.8)
    ax2.set_ylabel("ρ change from\nprevious layer")
    ax2.set_xlabel("VGG16 convolutional layer, in network order")
    ax2.set_xticks(x)
    ax2.set_xticklabels(LAYER_NAMES, rotation=45, ha="right")
    ax2.set_title("Layer-to-layer change (red = improvement over the preceding layer)",
                  fontsize=9)
    path = fig_dir / "rsa_scores_by_layer.png"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return [path, path.with_suffix(".pdf")]


def _positive_int(value) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _summary_count(summary: dict | None, key: str) -> int | None:
    if not isinstance(summary, dict):
        return None
    return _positive_int(summary.get(key))


def _subject_label(out: Path) -> str:
    match = re.match(r"subj(\d+)_", Path(out).parent.name)
    return f"subject-{match.group(1)}" if match else "the participant's"


def _read_summary(out: Path) -> dict | None:
    path = Path(out) / "summary.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_layer_scores(out: Path) -> pd.DataFrame | None:
    path = Path(out) / "layer_scores.csv"
    if not path.is_file():
        return None
    try:
        frame = pd.read_csv(path)
    except (OSError, ValueError, pd.errors.EmptyDataError,
            pd.errors.ParserError):
        return None
    if not {"layer", "spearman_rho"} <= set(frame.columns):
        return None
    return frame


def _score_rows(summary: dict | None,
                layer_scores: pd.DataFrame | None) -> list[tuple[str, float]]:
    rows: list[tuple[str, float]] = []
    if isinstance(layer_scores, pd.DataFrame):
        for _, row in layer_scores.iterrows():
            try:
                layer = str(row["layer"])
                rho = float(row["spearman_rho"])
            except (KeyError, TypeError, ValueError):
                continue
            if layer and np.isfinite(rho):
                rows.append((layer, rho))
    if rows:
        return rows
    if isinstance(summary, dict) and isinstance(summary.get("scores"), list):
        for row in summary["scores"]:
            if not isinstance(row, dict):
                continue
            try:
                layer = str(row["layer"])
                rho = float(row["spearman_rho"])
            except (KeyError, TypeError, ValueError):
                continue
            if layer and np.isfinite(rho):
                rows.append((layer, rho))
    return rows


def _n_images(summary: dict | None) -> int | None:
    return _summary_count(summary, "n_images")


def _n_pairs(summary: dict | None) -> int | None:
    pairs = _summary_count(summary, "n_pairs")
    if pairs is not None:
        return pairs
    n_images = _n_images(summary)
    if n_images is not None and n_images > 1:
        return n_images * (n_images - 1) // 2
    return None


def _n_layers(summary: dict | None,
              score_rows: list[tuple[str, float]]) -> int | None:
    layers = _summary_count(summary, "n_layers")
    if layers is not None:
        return layers
    return len(score_rows) or None


def _summary_subject(summary: dict | None) -> str | None:
    if not isinstance(summary, dict):
        return None
    match = re.search(r"subj(\d+)", str(summary.get("brain_matrix", "")))
    return f"subject-{match.group(1)}" if match else None


def _top_score_rows(summary: dict | None,
                    score_rows: list[tuple[str, float]],
                    limit: int = 3) -> list[tuple[str, float]]:
    ranked = sorted(score_rows, key=lambda row: row[1], reverse=True)
    best = None
    if isinstance(summary, dict) and isinstance(summary.get("best_layer"), dict):
        block = summary["best_layer"]
        try:
            layer = str(block["layer"])
            rho = float(block["spearman_rho"])
        except (KeyError, TypeError, ValueError):
            pass
        else:
            if layer and np.isfinite(rho):
                best = (layer, rho)
    if best is None and ranked:
        best = ranked[0]
    if best is None:
        return []
    followers = [row for row in ranked if row[0] != best[0]]
    return [best, *followers[:limit - 1]]


def _pooling_phrase(summary: dict | None) -> str | None:
    if isinstance(summary, dict):
        pooling = summary.get("spatial_pooling")
        if isinstance(pooling, str) and pooling.strip():
            return pooling.strip()
    return None


def _figure1_body(summary: dict | None,
                  score_rows: list[tuple[str, float]]) -> str:
    n_images = _n_images(summary)
    n_layers = _n_layers(summary, score_rows)
    n_pairs = _n_pairs(summary)
    pooling = _pooling_phrase(summary)
    if n_images is not None:
        intro = (
            f"Each panel is a {n_images} × {n_images} representational "
            f"dissimilarity matrix (RDM) for the same {n_images} NSD images."
        )
    else:
        intro = (
            "Each panel is a representational dissimilarity matrix (RDM) for the "
            "same NSD images."
        )
    if n_layers is not None:
        remainder = (
            f"Panel 1 is V1 fMRI; the remaining {n_layers} panels are the "
            "convolutional layers of VGG16 with ImageNet weights"
            + (f", each summarised by {pooling}." if pooling else ".")
        )
    else:
        remainder = (
            "Panel 1 is V1 fMRI; the remaining panels are the convolutional "
            "layers of VGG16 with ImageNet weights"
            + (f", each summarised by {pooling}." if pooling else ".")
        )
    pairs = (
        f"its {n_pairs:,} image pairs"
        if n_pairs is not None else "its image pairs"
    )
    return (
        f"{intro} Entry (i, j) is 1 − Pearson r between the response patterns "
        "evoked by images i and j, so dark cells mark similar image pairs and "
        "bright cells mark dissimilar ones. "
        f"{remainder} Every panel is rank-normalised over {pairs} on a common "
        "0–100 percentile scale, because raw distances are not comparable "
        "between feature spaces of different width. Images are ordered by "
        "average-linkage hierarchical clustering of the V1 RDM, and that same "
        "order is used in every panel."
    )


def _figure2_body(summary: dict | None,
                  score_rows: list[tuple[str, float]]) -> str:
    n_images = _n_images(summary)
    n_layers = _n_layers(summary, score_rows)
    if n_layers is not None and n_images is not None:
        same = (
            f"The same {n_layers + 1} matrices as Figure 1 for the same "
            f"{n_images} images"
        )
    elif n_layers is not None:
        same = f"The same {n_layers + 1} matrices as Figure 1"
    elif n_images is not None:
        same = f"The same matrices as Figure 1 for the same {n_images} images"
    else:
        same = "The same matrices as Figure 1"
    return (
        f"{same}, but showing raw 1 − Pearson r values with a single shared "
        "colour scale running to the 99th percentile of all pairwise values. "
        "Dark cells mark similar image pairs and bright cells mark dissimilar "
        "ones. Images use the same V1 cluster order as Figure 1, and the "
        "colour mapping is shared across all panels."
    )


def _figure3_body(summary: dict | None,
                  score_rows: list[tuple[str, float]]) -> str:
    n_pairs = _n_pairs(summary)
    pairs = (
        f" over the {n_pairs:,} off-diagonal pairs"
        if n_pairs is not None else " over the off-diagonal pairs"
    )
    return (
        "For every image pair, the average rank of its dissimilarity under the "
        f"layer minus the average rank under V1{pairs}. Red means the layer "
        "ranks the pair as more dissimilar than V1 does; blue means more "
        "similar. The values are rank differences, not differences in "
        "activation or in raw distance. The final panel is the V1 RDM on its "
        "own dissimilarity scale, for reference. The Spearman ρ in each layer "
        "title is its score from layer_scores.csv."
    )


def _top_scores_sentence(summary: dict | None,
                         score_rows: list[tuple[str, float]]) -> str:
    top = _top_score_rows(summary, score_rows)
    if not top:
        return "The highest-scoring layer is annotated in the upper panel."
    if len(top) == 1:
        layer, rho = top[0]
        return f"The peak is {layer} (ρ = {rho:.3f})."
    if len(top) == 2:
        (first, first_rho), (second, second_rho) = top
        return (
            f"The peak is {first} (ρ = {first_rho:.3f}), followed by "
            f"{second} ({second_rho:.3f})."
        )
    (first, first_rho), (second, second_rho), (third, third_rho) = top[:3]
    return (
        f"The peak is {first} (ρ = {first_rho:.3f}), followed by "
        f"{second} ({second_rho:.3f}) and {third} ({third_rho:.3f})."
    )


def _bootstrap_sentence(summary: dict | None) -> str:
    block = (
        summary.get("paired_image_bootstrap_difference")
        if isinstance(summary, dict) else None
    )
    if not (isinstance(block, dict) and {"lower", "upper"} <= set(block)):
        return (
            "A paired image-bootstrap interval for the top two layers is not "
            "available in summary.json."
        )
    lower = float(block["lower"])
    upper = float(block["upper"])
    better = block.get("better_layer")
    worse = block.get("worse_layer")
    if better and worse:
        difference = f"ρ({better}) − ρ({worse})"
    else:
        difference = "ρ_a − ρ_b for the top two layers"
    sentence = (
        f"The paired image-bootstrap 95% interval for {difference} is "
        f"{lower:.3f} to {upper:.3f}"
    )
    extras = []
    replicates = _positive_int(block.get("replicates"))
    if replicates is not None:
        extras.append(f"{replicates:,} replicates")
    seed = block.get("seed")
    if seed is not None:
        extras.append(f"seed {seed}")
    if extras:
        sentence += f" ({', '.join(extras)})"
    if lower <= 0.0 <= upper:
        sentence += "; the interval includes zero."
    else:
        sentence += "; the interval excludes zero."
    return sentence


def _seed_range_phrase(summary: dict | None) -> str:
    controls = summary.get("controls") if isinstance(summary, dict) else None
    untrained = (
        controls.get("untrained_weights")
        if isinstance(controls, dict) else None
    )
    if isinstance(untrained, dict):
        n_seeds = _positive_int(untrained.get("n_seeds"))
        if n_seeds is None and isinstance(untrained.get("seeds"), list):
            n_seeds = _positive_int(len(untrained["seeds"]))
        if n_seeds is not None:
            return f"{n_seeds}-seed"
    return "seed"


def _figure4_body_with_rows(summary: dict | None,
                            score_rows: list[tuple[str, float]],
                            ceiling: dict | None = None) -> str:
    subject = _summary_subject(summary)
    v1 = f"{subject} V1 RDM" if subject else "the V1 RDM"
    top = _top_scores_sentence(summary, score_rows)
    comparison = _bootstrap_sentence(summary)
    seeds = _seed_range_phrase(summary)
    ceiling_note = (
        f"The gray band shows the {ceiling['subject']} V1 ceiling "
        f"({ceiling['lower_bound']:.3f}–{ceiling['upper_bound']:.3f}): "
        "the lower bound excludes this subject from the group mean; the upper "
        "bound includes this subject. "
        if ceiling is not None else ""
    )
    return (
        f"Spearman ρ between each layer RDM and {v1}, in network order. {top} "
        "The lower panel shows the change from the preceding layer, with red "
        "marking an improvement and blue a decrease. "
        f"{comparison} {ceiling_note}When baselines.csv is present, the upper panel overlays "
        "the untrained-weight mean and "
        f"{seeds} range plus pixel and Gabor reference lines; random weights "
        "are a labeled control only and never the reported model."
    )


def _figure4_body(summary: dict | None = None,
                  layer_scores: pd.DataFrame | None = None) -> str:
    return _figure4_body_with_rows(
        summary, _score_rows(summary, layer_scores)
    )


FIGURE_NOTES = (
    {
        "stem": "rdm_v1_and_13_layers",
        "pdf_name": "RSA_Figure1_V1_and_VGG16_RDMs.pdf",
        "title": "Figure 1: V1 and VGG16 representational dissimilarity matrices",
    },
    {
        "stem": "rdm_v1_and_13_layers_raw",
        "pdf_name": "RSA_Figure2_Raw_RDMs.pdf",
        "title": "Figure 2: Raw RDMs on one shared colour scale",
    },
    {
        "stem": "rdm_rank_differences_vs_v1",
        "pdf_name": "RSA_Figure3_Rank_differences_vs_V1.pdf",
        "title": "Figure 3: Rank differences between each layer RDM and V1",
    },
    {
        "stem": "rsa_scores_by_layer",
        "pdf_name": "RSA_Figure4_RSA_scores_by_layer.pdf",
        "title": "Figure 4: RSA score for each VGG16 layer",
    },
)


def _figure_notes(summary: dict | None = None,
                  layer_scores: pd.DataFrame | None = None,
                  ceiling: dict | None = None) -> list[dict]:
    score_rows = _score_rows(summary, layer_scores)
    bodies = {
        "rdm_v1_and_13_layers": _figure1_body(summary, score_rows),
        "rdm_v1_and_13_layers_raw": _figure2_body(summary, score_rows),
        "rdm_rank_differences_vs_v1": _figure3_body(summary, score_rows),
        "rsa_scores_by_layer": _figure4_body_with_rows(summary, score_rows, ceiling),
    }
    notes = []
    for note in FIGURE_NOTES:
        entry = dict(note)
        entry["body"] = bodies[entry["stem"]]
        notes.append(entry)
    return notes


def _footer_text(summary: dict | None,
                 score_rows: list[tuple[str, float]]) -> str:
    parts = []
    subject = _summary_subject(summary)
    if subject:
        parts.append(subject)
    n_images = _n_images(summary)
    if n_images is not None:
        parts.append(f"{n_images} images")
    n_layers = _n_layers(summary, score_rows)
    if n_layers is not None:
        parts.append(f"VGG16, {n_layers} layers")
    n_pairs = _n_pairs(summary)
    if n_pairs is not None:
        parts.append(f"Spearman over {n_pairs:,} image pairs")
    return " · ".join(parts)


def export_annotated_pdfs(fig_dir: Path, dest: Path,
                          preview_dir: Path | None = None,
                          summary: dict | None = None,
                          layer_scores: pd.DataFrame | None = None) -> list[Path]:
    """Write one A4-landscape PDF per figure, with its explanation below it.

    The source PNGs are embedded at full resolution; the underlying arrays are
    untouched. ``preview_dir`` additionally saves each page as a PNG for review.
    If ``summary`` or ``layer_scores`` is omitted, the matching file next to
    ``fig_dir`` is used when present so captions are rendered from the saved
    run at export time.
    """
    import textwrap

    import matplotlib.pyplot as plt

    fig_dir = Path(fig_dir)
    dest = Path(dest)
    if summary is None:
        summary = _read_summary(fig_dir.parent)
    if layer_scores is None:
        layer_scores = _read_layer_scores(fig_dir.parent)
    score_rows = _score_rows(summary, layer_scores)
    footer = _footer_text(summary, score_rows)
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    source_ids = fig_dir.parent / "image_ids.npy"
    ceiling = (_load_across_subject_ceiling(
        fig_dir.parent, np.load(source_ids, allow_pickle=False),
    ) if source_ids.is_file() else None)
    for note in _figure_notes(summary, layer_scores, ceiling):
        png = fig_dir / f"{note['stem']}.png"
        if not png.is_file():
            raise FileNotFoundError(f"missing figure image: {png}")
        fig = plt.figure(figsize=(11.69, 8.27))  # A4 landscape
        ax = fig.add_axes([0.02, 0.31, 0.96, 0.60])
        ax.imshow(plt.imread(png))
        ax.axis("off")
        fig.text(0.5, 0.955, note["title"], ha="center", va="center",
                 fontsize=13.5, fontweight="bold")
        fig.text(0.03, 0.265, textwrap.fill(note["body"], width=118),
                 ha="left", va="top", fontsize=9.2, linespacing=1.4)
        fig.text(0.97, 0.025, footer,
                 ha="right", va="bottom", fontsize=7.5, color="#555555")
        out = dest / note["pdf_name"]
        fig.savefig(out, format="pdf")
        if preview_dir is not None:
            preview_dir = Path(preview_dir)
            preview_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(preview_dir / f"{note['stem']}_page.png", dpi=110)
        plt.close(fig)
        written.append(out)
    return written


def make_figures(out: Path, fig_dir: Path | None = None,
                 order_mode: str = "clustered") -> dict:
    """Generate all figures and a small machine-readable manifest."""
    out = Path(out)
    fig_dir = Path(fig_dir) if fig_dir is not None else out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ids, brain, _, scores = _load(out)
    if order_mode == "clustered":
        order = v1_cluster_order(brain)
        order_note = (
            "Images ordered by average-linkage hierarchical clustering of the V1 "
            "RDM with optimal leaf ordering; identical order in every panel."
        )
    elif order_mode == "native":
        order = np.arange(len(ids), dtype=np.intp)
        order_note = "Images kept in the native image_ids.npy order."
    else:
        raise ValueError(f"unknown order mode: {order_mode!r}")

    written = (plot_rdms(out, fig_dir, order)
               + plot_rdm_differences(out, fig_dir, order)
               + plot_layer_scores(out, fig_dir))

    order_file = fig_dir / "figure_image_order.csv"
    pd.DataFrame({
        "position": np.arange(1, len(order) + 1, dtype=np.int32),
        "image_id": np.asarray(ids)[order].astype(np.int64),
    }).to_csv(order_file, index=False)

    manifest = {
        "source": str(out),
        "figures": [str(p) for p in written],
        "layers": list(LAYER_NAMES),
        "scores": dict(zip(scores["layer"], scores["spearman_rho"])),
        "image_order": order_note,
        "image_order_file": str(order_file),
        "difference_definition": (
            "Per image pair: average rank of dissimilarity under the layer minus "
            "average rank under V1; positive = less similar under the layer "
            "(lower similarity rank), negative = more similar."
        ),
        "rdm_figure_scale": (
            "Main RDM figure: per-panel dissimilarity percentile (0-100), the rank "
            "metric used by RSA. Supplementary *_raw.png: raw 1 - Pearson r on one "
            "shared scale."
        ),
        "note": "RDM distances use 1 - Pearson correlation; difference maps use ranks.",
    }
    ceiling = _load_across_subject_ceiling(out, ids)
    if ceiling is not None:
        manifest["across_subject_noise_ceiling"] = {
            "lower_bound": ceiling["lower_bound"],
            "upper_bound": ceiling["upper_bound"],
        }
    (fig_dir / "figure_manifest.json").write_text(json.dumps(manifest, indent=2),
                                                 encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot saved VGG16/V1 RSA results.")
    parser.add_argument("out", type=Path,
                        help="RSA output directory containing rdm_*.npy and layer_scores.csv")
    parser.add_argument("--fig-dir", type=Path, default=None)
    parser.add_argument("--order", choices=("clustered", "native"), default="clustered",
                        help="image display order (default: V1 hierarchical clustering)")
    parser.add_argument("--export-pdf-dir", type=Path, default=None,
                        help="also write annotated, self-contained PDFs to this directory")
    args = parser.parse_args(argv)
    manifest = make_figures(args.out, args.fig_dir, order_mode=args.order)
    if args.export_pdf_dir is not None:
        fig_dir = args.fig_dir or Path(args.out) / "figures"
        pdfs = export_annotated_pdfs(
            fig_dir,
            args.export_pdf_dir,
            summary=_read_summary(args.out),
            layer_scores=_read_layer_scores(args.out),
        )
        manifest["annotated_pdfs"] = [str(p) for p in pdfs]
    print(json.dumps(manifest["figures"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
