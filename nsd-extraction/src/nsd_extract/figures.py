"""Figures for the saved VGG16-versus-V1 RSA result.

Reads the RDMs and scores written by ``rsa.run_vgg16_rsa``; it never alters or
recomputes the underlying analysis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .rsa import LAYER_NAMES, compare_rdms, correlation_rdm

# A consistent, perceptually ordered palette for sequential heatmaps.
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
        # Scores are re-derived from the saved matrices, not trusted blindly.
        if abs(compare_rdms(brain, models[name]) - rho) > 1e-9:
            raise ValueError(f"stored score for {name} does not match its RDM")
    return ids, brain, models, scores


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
        "Representational dissimilarity matrices: 100 NSD images\n"
        "images ordered by hierarchical clustering of the V1 RDM; same order and "
        "scale in every panel",
        fig_dir / "rdm_v1_and_13_layers.png", plt, order)

    everything = np.concatenate([matrix[upper] for _, matrix in panels])
    raw_vmax = float(np.percentile(everything, 99))
    written += _rdm_grid(
        panels, SEQUENTIAL_CMAP, 0, raw_vmax,
        "dissimilarity  (1 − Pearson r)",
        "Raw RDMs on one shared colour scale (99th percentile)\n"
        "V1 cluster order; deep layers sit near the scale maximum; "
        "use the rank figure for structure",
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
    # One shared colourbar for the rank-difference panels.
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
    """RSA score by layer with the layer-to-layer change on a second panel."""
    import matplotlib.pyplot as plt

    _style(plt)
    _, brain, models, scores = _load(out)
    order = scores.set_index("layer").loc[list(LAYER_NAMES)]
    rho = order["spearman_rho"].to_numpy()
    x = np.arange(len(LAYER_NAMES))
    changes = np.diff(rho, prepend=np.nan)  # change from the preceding layer

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True,
                                   constrained_layout=True,
                                   gridspec_kw={"height_ratios": (3, 2)})
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in changes[1:]]
    ax1.bar(x, rho, color="#4c72b0", width=0.65)
    ax1.plot(x, rho, color="#222222", marker="o", linewidth=1.2, markersize=4)
    best = int(np.argmax(rho))
    ax1.annotate(f"highest: ρ = {rho[best]:.3f}",
                 xy=(best, rho[best]), xytext=(best + 0.2, rho[best] + 0.03),
                 arrowprops={"arrowstyle": "->", "color": "#444444"}, fontsize=9)
    ax1.axhline(0, color="#999999", linewidth=0.8)
    ax1.set_ylabel("Spearman ρ  (layer RDM vs V1 RDM)")
    ax1.set_title("RSA comparison of each VGG16 convolutional layer with subject-01 V1",
                  fontweight="bold")
    ax1.set_ylim(0, max(rho) * 1.18)
    for i, value in enumerate(rho):
        ax1.text(i, value + 0.006, f"{value:.2f}", ha="center", fontsize=7)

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


FIGURE_NOTES = (
    {
        "stem": "rdm_v1_and_13_layers",
        "pdf_name": "RSA_Figure1_V1_and_VGG16_RDMs.pdf",
        "title": "Figure 1 — V1 and VGG16 representational dissimilarity matrices",
        "body": (
            "Each panel is a 100 × 100 representational dissimilarity matrix (RDM) for the same "
            "100 NSD images. Entry (i, j) is 1 − Pearson r between the response patterns evoked "
            "by images i and j, so dark cells mark similar image pairs and bright cells mark "
            "dissimilar ones. Panel 1 is subject-01 V1 fMRI; the remaining 13 panels are the "
            "convolutional layers of VGG16 with ImageNet weights, each summarised by 7 × 7 average "
            "pooling. Every panel is rank-normalised over its 4,950 image pairs on a common 0–100 "
            "percentile scale, because raw distances are not comparable between feature spaces of "
            "different width. Images are ordered by average-linkage hierarchical clustering of the "
            "V1 RDM, and that same order is used in every panel. The block of low dissimilarity near "
            "the V1 diagonal is partly reproduced by early and middle layers."
        ),
    },
    {
        "stem": "rdm_v1_and_13_layers_raw",
        "pdf_name": "RSA_Figure2_Raw_RDMs.pdf",
        "title": "Figure 2 — Raw RDMs on one shared colour scale",
        "body": (
            "The same 14 matrices as Figure 1, but showing raw 1 − Pearson r values with a single "
            "shared scale running to the 99th percentile of all pairwise values. V1 spans roughly "
            "0.11–0.90, whereas the deeper layers occupy a narrow band near 0.9 and therefore look "
            "almost uniform. This figure makes the magnitude difference visible and shows why the "
            "rank-normalised version (Figure 1) is the right one for comparing structure: absolute "
            "dissimilarity depends on feature width, which grows from 3,136 to 25,088 units across "
            "the network."
        ),
    },
    {
        "stem": "rdm_rank_differences_vs_v1",
        "pdf_name": "RSA_Figure3_Rank_differences_vs_V1.pdf",
        "title": "Figure 3 — Rank differences between each layer RDM and V1",
        "body": (
            "For every image pair, the average rank of its dissimilarity under the layer minus the "
            "average rank under V1, over the 4,950 pairs. Red means the layer ranks the pair as more "
            "dissimilar than V1 does; blue means more similar. The values are rank differences, not "
            "differences in activation or in raw distance. These maps are descriptive: the 4,950 "
            "pairs are not independent (each image enters 99 pairs), so the colours imply no "
            "significance threshold. The final panel is the V1 RDM on its own dissimilarity scale, "
            "for reference. The Spearman ρ in each title summarises overall agreement."
        ),
    },
    {
        "stem": "rsa_scores_by_layer",
        "pdf_name": "RSA_Figure4_RSA_scores_by_layer.pdf",
        "title": "Figure 4 — RSA score for each VGG16 layer",
        "body": (
            "Spearman ρ between each layer RDM and the subject-01 V1 RDM, in network order. The peak "
            "is conv2_1 (ρ = 0.354), followed by conv3_1 (0.307) and conv2_2 (0.217); agreement falls "
            "through conv4–conv5. The lower panel shows the change from the preceding layer, with red "
            "marking an improvement. The conv2_1 advantage over conv3_1 is small relative to sampling "
            "uncertainty (paired stimulus bootstrap 95% interval approximately −0.03 to 0.12), so the "
            "ranking of the top two layers is not firmly established. These are single-subject, "
            "100-image results; no cross-subject validation was performed."
        ),
    },
)


def export_annotated_pdfs(fig_dir: Path, dest: Path,
                          preview_dir: Path | None = None) -> list[Path]:
    """Write one A4-landscape PDF per figure, with its explanation below it.

    The source PNGs are embedded at full resolution; the underlying arrays are
    untouched. ``preview_dir`` additionally saves each page as a PNG for review.
    """
    import textwrap

    import matplotlib.pyplot as plt

    fig_dir = Path(fig_dir)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for note in FIGURE_NOTES:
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
        fig.text(0.97, 0.025,
                 "subject 01 · NSD special100 · 100 images · VGG16 7×7 pooling · "
                 "Spearman over 4,950 image pairs · exploratory",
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
        pdfs = export_annotated_pdfs(fig_dir, args.export_pdf_dir)
        manifest["annotated_pdfs"] = [str(p) for p in pdfs]
    print(json.dumps(manifest["figures"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
