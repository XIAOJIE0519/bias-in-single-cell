from __future__ import annotations

import os
import sys
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(os.environ.get("BIAS_PROJECT_ROOT", Path(__file__).resolve().parents[4]))
PACKAGE = Path(__file__).resolve().parent.parent
OUT = PACKAGE / "analysis"
AUDIT = OUT / "scvi_controlled_AM_audit_R6.h5ad"
METRICS = OUT / "global_integration_metrics_R6.csv"
SUMMARY = OUT / "scvi_within_celltype_summary_R6.csv"
COMPOSITION = OUT / "scvi_within_celltype_cluster_composition_R6.csv"
SENSITIVITY = OUT / "scvi_within_celltype_resolution_sensitivity_R6.csv"
MULTI_SUMMARY = OUT / "multicelltype_within_type_summary_R6.csv"
sys.path.insert(0, str(PACKAGE / "source"))
from figure_style import COMPOSITION_CMAP, COLORS, STUDIES, panel_title, save_figure, style_axis


CONTROLLED_STUDIES = ["GSE173896", "GSE227691"]
STUDY_ORDER = ["GSE132771", "GSE159354", "GSE171524", "GSE173896", "GSE227691"]
CELLTYPE_LABELS = {
    "Alveolar macrophages": "AM",
    "M2 macrophages": "M2",
    "Natural killer cells": "NK",
    "CD4-positive, alpha-beta T cells": "CD4 T",
    "Classical monocytes": "monocytes",
    "Alveolar type II cells": "AT2",
    "Alveolar type I cells": "AT1",
    "Ciliated cells": "ciliated",
    "Fibroblasts": "fibroblasts",
    "Endothelial cells": "endothelial",
}
CELLTYPE_ORDER = list(CELLTYPE_LABELS)


def draw_metric_matrix(ax: plt.Axes, metrics: pd.DataFrame) -> None:
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.1, 2.7)
    panel_title(ax, "B", "Did study mixing improve across all five studies?")
    metric_index = metrics.set_index("method")
    before = metric_index.loc["Unintegrated PCA"]
    after = metric_index.loc["Harmony"]
    rows = [
        (1.80, "Batch ASW", "Do cells group by study? Near 0 means weak separation.", "batch_ASW"),
        (0.95, "iLISI", "How many effective study labels among 90 nearby cells?", "iLISI"),
    ]
    for y, name, meaning, column in rows:
        ax.add_patch(Rectangle((0.0, y - 0.30), 1.0, 0.62, facecolor="#EEF6F2", edgecolor="none", zorder=0))
        ax.text(0.025, y + 0.10, name, ha="left", va="center", fontsize=6.1, fontweight="bold")
        ax.text(0.20, y + 0.10, meaning, ha="left", va="center", fontsize=5.2)
        ax.text(0.20, y - 0.12, f"PCA {float(before[column]):.3f}  →  Harmony {float(after[column]):.3f}", ha="left", va="center", fontsize=5.3, color=COLORS["harmony"])
    ax.text(0.02, 0.24, "Global neighborhood summaries; neither tests association within a cell type.", fontsize=5.0, color=COLORS["muted"], ha="left")


def draw_workflow(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_title(ax, "A", "Fit the full dataset before extracting two studies")
    boxes = [
        ("All five studies", "120,287 cells\n28 samples"),
        ("Integrate together", "Harmony\nand scVI"),
        ("Then extract", "GSE173896 +\nGSE227691\n40,482 cells"),
        ("Test within", "10 cell types\n30,433 cells"),
    ]
    xs = [0.015, 0.265, 0.515, 0.765]
    for i, (title, detail) in enumerate(boxes):
        ax.add_patch(Rectangle((xs[i], 0.27), 0.22, 0.52, facecolor="#F3F5F7", edgecolor="#C6CED6", linewidth=0.55))
        ax.text(xs[i] + 0.11, 0.64, title, ha="center", va="center", fontsize=5.4, fontweight="bold")
        ax.text(xs[i] + 0.11, 0.46, detail, ha="center", va="center", fontsize=5.2, color=COLORS["muted"])
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((xs[i] + 0.222, 0.53), (xs[i + 1] - 0.006, 0.53), arrowstyle="-|>", mutation_scale=5.5, linewidth=0.65, color=COLORS["muted"]))
    ax.text(0.015, 0.08, "Global diagnostics use full-data Harmony; local tests use each full-data embedding.", ha="left", va="center", fontsize=5.2, color=COLORS["text"])


def draw_multicelltype(ax: plt.Axes, summary: pd.DataFrame) -> None:
    panel_title(ax, "C", "Study association remains in several cell types")
    data = summary.copy()
    data["celltype"] = pd.Categorical(data["celltype"], categories=CELLTYPE_ORDER, ordered=True)
    data = data.sort_values("celltype")
    y_positions = np.arange(len(CELLTYPE_ORDER))
    offsets = {"Unintegrated PCA": 0.22, "Harmony": 0.0, "scVI": -0.22}
    colors = {"Unintegrated PCA": COLORS["unintegrated"], "Harmony": COLORS["harmony"], "scVI": COLORS["scvi"]}
    labels = {"Unintegrated PCA": "PCA", "Harmony": "Harmony", "scVI": "scVI"}
    for method in ["Unintegrated PCA", "Harmony", "scVI"]:
        block = data.loc[data["method"].eq(method)].set_index("celltype").reindex(CELLTYPE_ORDER)
        y = y_positions + offsets[method]
        ax.scatter(block["cramers_v"], y, s=18, color=colors[method], edgecolor="white", linewidth=0.35, label=labels[method], zorder=3)
    ax.set_yticks(y_positions, [CELLTYPE_LABELS[x] for x in CELLTYPE_ORDER], fontsize=5.6)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(len(CELLTYPE_ORDER) - 0.55, -0.55)
    ax.set_xlabel("Cluster-study association (Cramér's V; higher means stronger)", fontsize=6.2)
    ax.xaxis.set_ticks([0, 0.25, 0.50, 0.75, 1.0])
    ax.tick_params(axis="x", labelsize=5.4)
    ax.legend(frameon=False, fontsize=5.5, ncol=3, loc="lower right", handletextpad=0.25, columnspacing=0.8)
    style_axis(ax)


def plot_umap(ax: plt.Axes, xy: np.ndarray, studies: np.ndarray, title: str) -> None:
    for study in CONTROLLED_STUDIES:
        mask = studies == study
        ax.scatter(xy[mask, 0], xy[mask, 1], s=2.5, alpha=0.62, color=COLORS[study], linewidths=0, rasterized=True, label=study)
    ax.margins(0.04)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_box_aspect(1)
    ax.set_title(title, fontsize=6.8, pad=1.0, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    style_axis(ax)


def draw_embeddings(fig: plt.Figure, audit: ad.AnnData) -> None:
    fig.text(0.06, 0.295, "D  An alveolar macrophage example", ha="left", va="bottom", fontsize=8.5, fontweight="bold", color=COLORS["text"])
    ax_h = fig.add_axes([0.06, 0.135, 0.16, 0.145])
    ax_s = fig.add_axes([0.235, 0.135, 0.16, 0.145])
    studies = audit.obs["dataset_id"].astype(str).to_numpy()
    plot_umap(ax_h, np.asarray(audit.obsm["X_umap_Harmony"]), studies, "Harmony")
    plot_umap(ax_s, np.asarray(audit.obsm["X_umap_scVI"]), studies, "scVI")
    ax_s.legend(frameon=False, fontsize=5.0, markerscale=1.8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, handletextpad=0.25, columnspacing=0.5)


def draw_composition(fig: plt.Figure, composition: pd.DataFrame) -> None:
    fig.text(0.43, 0.295, "E  Local clusters have unequal study composition", ha="left", va="bottom", fontsize=8.5, fontweight="bold", color=COLORS["text"])
    ax_h = fig.add_axes([0.43, 0.135, 0.105, 0.145])
    ax_s = fig.add_axes([0.565, 0.135, 0.105, 0.145])
    for ax, method in zip([ax_h, ax_s], ["Harmony", "scVI"]):
        data = composition.loc[composition["method"].eq(method)].copy()
        tab = data.pivot(index="cluster", columns="study", values="fraction").fillna(0).reindex(columns=CONTROLLED_STUDIES, fill_value=0)
        tab = tab.loc[sorted(tab.index, key=lambda x: int(str(x)))]
        for i, idx in enumerate(tab.index):
            for k, study in enumerate(CONTROLLED_STUDIES):
                val = float(tab.loc[idx, study])
                ax.add_patch(Rectangle((k - 0.5, i - 0.5), 1, 1, facecolor=COMPOSITION_CMAP(min(0.999, max(0.0, val))), edgecolor="white", linewidth=0.35, zorder=1))
        ax.set_xlim(-0.5, len(CONTROLLED_STUDIES) - 0.5)
        ax.set_ylim(len(tab.index) - 0.5, -0.5)
        ax.set_title(method, fontsize=6.6, fontweight="bold", pad=1.0)
        ax.set_xticks(range(len(CONTROLLED_STUDIES)), ["GSE173896", "GSE227691"], rotation=90, fontsize=5.0)
        ax.set_yticks(range(len(tab.index)), [str(idx) for idx in tab.index], fontsize=5.2)
        ax.tick_params(length=1.7, pad=1)
        style_axis(ax)
    fig.text(0.43, 0.065, "Darker shading indicates a larger fraction of cells from that study.", fontsize=5.2, color=COLORS["muted"], ha="left")


def draw_resolution(ax: plt.Axes, sensitivity: pd.DataFrame) -> None:
    for method, color, marker in [("Harmony", COLORS["harmony"], "o"), ("scVI", COLORS["scvi"], "s")]:
        data = sensitivity.loc[sensitivity["method"].eq(method)].sort_values("resolution")
        ax.plot(data["resolution"], data["cramers_v"], color=color, marker=marker, markersize=3.1, linewidth=1.25, label=method)
    panel_title(ax, "F", "By resolution")
    ax.set_xlabel("Leiden resolution", fontsize=6.2)
    ax.set_ylabel("Cluster-study association (V)", fontsize=6.2)
    ax.set_ylim(0, 0.8)
    ax.set_xticks(sorted(sensitivity["resolution"].unique()))
    ax.tick_params(labelsize=5.2)
    ax.legend(frameon=False, fontsize=5.2, loc="upper left", handlelength=1.2)
    style_axis(ax)


def main() -> None:
    for path in [AUDIT, METRICS, SUMMARY, COMPOSITION, SENSITIVITY, MULTI_SUMMARY]:
        if not path.exists():
            raise FileNotFoundError(path)
    audit = ad.read_h5ad(AUDIT)
    metrics = pd.read_csv(METRICS)
    summary = pd.read_csv(SUMMARY)
    composition = pd.read_csv(COMPOSITION)
    sensitivity = pd.read_csv(SENSITIVITY)
    multicell = pd.read_csv(MULTI_SUMMARY)
    if set(summary["method"]) != {"Harmony", "scVI"}:
        raise ValueError("Expected Harmony and scVI AM summary rows")
    if set(multicell["method"]) != {"Unintegrated PCA", "Harmony", "scVI"}:
        raise ValueError("Expected PCA, Harmony and scVI multi-cell-type rows")
    if list(multicell["celltype"].drop_duplicates()) != CELLTYPE_ORDER:
        # The CSV is sorted by cell type and method; compare sets and use the
        # explicit order in the plotting routine.
        if set(multicell["celltype"]) != set(CELLTYPE_ORDER):
            raise ValueError("Multi-cell-type summary does not contain the selected cell types")

    fig = plt.figure(figsize=(7.6, 7.7), constrained_layout=False)
    ax_a = fig.add_axes([0.06, 0.70, 0.43, 0.23])
    ax_b = fig.add_axes([0.51, 0.70, 0.43, 0.23])
    ax_c = fig.add_axes([0.06, 0.385, 0.88, 0.245])
    ax_f = fig.add_axes([0.76, 0.135, 0.20, 0.145])

    draw_workflow(ax_a)
    draw_metric_matrix(ax_b, metrics)
    draw_multicelltype(ax_c, multicell)
    draw_embeddings(fig, audit)
    draw_composition(fig, composition)
    draw_resolution(ax_f, sensitivity)
    save_figure(fig, PACKAGE / "figures" / "Figure1_R6")
    print("Wrote", PACKAGE / "figures" / "Figure1_R6.svg")


if __name__ == "__main__":
    main()
