from __future__ import annotations

import sys
import os
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

ROOT = Path(os.environ.get("BIAS_PROJECT_ROOT", Path(__file__).resolve().parents[4]))
V4 = Path(__file__).resolve().parent.parent
OUT = V4 / "analysis"
AUDIT = OUT / "scvi_controlled_AM_audit.h5ad"
METRICS = OUT / "global_integration_metrics_v4.csv"
SUMMARY = OUT / "scvi_within_celltype_summary.csv"
COMPOSITION = OUT / "scvi_within_celltype_cluster_composition.csv"
SENSITIVITY = OUT / "scvi_within_celltype_resolution_sensitivity.csv"
DONOR_STATE = OUT / "controlled_donor_state_v4.csv"
sys.path.insert(0, str(V4 / "source"))
from figure_style import COMPOSITION_CMAP, COLORS, panel_title, save_figure, style_axis, STUDIES


CONTROLLED_STUDIES = ["GSE173896", "GSE227691"]
STUDY_ORDER = ["GSE132771", "GSE159354", "GSE171524", "GSE173896", "GSE227691"]


def draw_metric_matrix(ax: plt.Axes, metrics: pd.DataFrame) -> None:
    """A direct before/after matrix; each metric has its own direction semantics."""
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.2, 5.95)
    panel_title(ax, "B", "Global diagnostics: what changed?")
    headers = [(0.02, "metric"), (0.31, "measures"), (0.52, "desirable"), (0.67, "before to after"), (0.89, "call")]
    for x, label in headers:
        ax.text(x, 5.48, label, ha="left", va="center", fontsize=4.8, fontweight="bold", color=COLORS["muted"])
    rows = [
        ("Batch ASW", "study separation", "closer to 0", "improves", "good"),
        ("iLISI", "study-label diversity", "higher", "improves", "good"),
        ("Cell-type ASW", "cell-type separation", "higher", "minimal", "neutral"),
        ("cLISI", "cell-type mixing", "lower", "worsens", "bad"),
        ("Graph connectivity", "graph coherence", "higher", "minimal", "neutral"),
    ]
    metric_index = metrics.set_index("method")
    y_values = [4.8, 3.9, 3.0, 2.1, 1.2]
    for y, (name, meaning, direction, status, status_key) in zip(y_values, rows):
        bg = {"good": "#EEF6F2", "neutral": "#F3F5F7", "bad": "#FBEDEF"}[status_key]
        ax.add_patch(Rectangle((0.0, y - 0.37), 1.0, 0.72, facecolor=bg, edgecolor="none", zorder=0))
        before = float(metric_index.loc["unintegrated", {"Batch ASW": "batch_ASW", "iLISI": "iLISI", "Cell-type ASW": "celltype_ASW", "cLISI": "cLISI", "Graph connectivity": "graph_connectivity"}[name]])
        after = float(metric_index.loc["Harmony", {"Batch ASW": "batch_ASW", "iLISI": "iLISI", "Cell-type ASW": "celltype_ASW", "cLISI": "cLISI", "Graph connectivity": "graph_connectivity"}[name]])
        ax.text(0.02, y, name, ha="left", va="center", fontsize=5.9, fontweight="bold")
        ax.text(0.31, y, meaning, ha="left", va="center", fontsize=5.2)
        ax.text(0.52, y, direction, ha="left", va="center", fontsize=5.2, color=COLORS["muted"])
        ax.text(0.67, y, f"{before:.3f} to {after:.3f}", ha="left", va="center", fontsize=4.9, family="DejaVu Sans Mono")
        ax.text(0.89, y, status, ha="left", va="center", fontsize=5.2, fontweight="bold", color=COLORS[status_key])
    ax.text(0.02, 0.40, "Global diagnostics do not test exchangeability within a cell type.", fontsize=5.2, color=COLORS["muted"], ha="left")
    ax.text(0.02, 0.12, "Higher cLISI indicates more cell-type mixing under the stated convention.", fontsize=5.2, color=COLORS["bad"], ha="left")


def plot_umap(ax: plt.Axes, xy: np.ndarray, studies: np.ndarray, title: str) -> None:
    for study in CONTROLLED_STUDIES:
        mask = studies == study
        ax.scatter(xy[mask, 0], xy[mask, 1], s=2.5, alpha=0.62, color=COLORS[study], linewidths=0, rasterized=True, label=study)
    # Keep each embedding square without imposing incompatible coordinates
    # across methods. Harmony and scVI have different latent-coordinate ranges.
    ax.margins(0.04)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_box_aspect(1)
    ax.set_title(title, fontsize=6.8, pad=1.0, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    style_axis(ax)


def draw_embeddings(fig: plt.Figure, audit: ad.AnnData) -> None:
    fig.text(0.06, 0.465, "D  Controlled AM embeddings", ha="left", va="bottom", fontsize=8.5, fontweight="bold", color=COLORS["text"])
    ax_h = fig.add_axes([0.06, 0.20, 0.16, 0.16])
    ax_s = fig.add_axes([0.235, 0.20, 0.16, 0.16])
    xy_h = np.asarray(audit.obsm["X_umap_Harmony"])
    xy_s = np.asarray(audit.obsm["X_umap_scVI"])
    studies = audit.obs["dataset_id"].astype(str).to_numpy()
    plot_umap(ax_h, xy_h, studies, "Harmony")
    plot_umap(ax_s, xy_s, studies, "scVI")
    ax_s.legend(frameon=False, fontsize=5.4, markerscale=2.0, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, handletextpad=0.25, columnspacing=0.5)


def draw_composition(fig: plt.Figure, composition: pd.DataFrame) -> None:
    fig.text(0.43, 0.465, "E  Study composition of AM clusters", ha="left", va="bottom", fontsize=8.5, fontweight="bold", color=COLORS["text"])
    ax_h = fig.add_axes([0.43, 0.20, 0.105, 0.16])
    ax_s = fig.add_axes([0.565, 0.20, 0.105, 0.16])
    studies = CONTROLLED_STUDIES
    for ax, method in zip([ax_h, ax_s], ["Harmony", "scVI"]):
        data = composition.loc[composition["method"].eq(method)].copy()
        tab = data.pivot(index="cluster", columns="study", values="fraction").fillna(0)
        tab = tab.reindex(columns=studies, fill_value=0)
        # Preserve the integer cluster labels while sorting; reindexing an
        # integer index with strings would silently create all-NaN rows.
        tab = tab.loc[sorted(tab.index, key=lambda x: int(str(x)))]
        # A slightly expanded upper bound prevents exact 100% cells from
        # mapping to the colormap endpoint and keeps the enrichment pattern
        # visibly distinct in both raster and vector exports.
        # Draw cells explicitly so the compact matrix remains visible and
        # editable in the SVG export, including 0% and 100% cells.
        for i, idx in enumerate(tab.index):
            for k, study in enumerate(studies):
                val = float(tab.loc[idx, study])
                ax.add_patch(Rectangle((k - 0.5, i - 0.5), 1, 1,
                                       facecolor=COMPOSITION_CMAP(min(0.999, max(0.0, val))),
                                       edgecolor="white", linewidth=0.35, zorder=1))
        ax.set_xlim(-0.5, len(studies) - 0.5)
        ax.set_ylim(len(tab.index) - 0.5, -0.5)
        ax.set_title(method, fontsize=6.6, fontweight="bold", pad=1.0)
        ax.set_xticks(range(len(studies)), ["GSE173896", "GSE227691"], rotation=90, fontsize=5.0)
        enriched = tab.max(axis=1).ge(0.75)
        ylabels = [f"{idx}*" if enriched.loc[idx] else str(idx) for idx in tab.index]
        ax.set_yticks(range(len(tab.index)), ylabels, fontsize=5.2)
        ax.tick_params(length=1.7, pad=1)
        for i, idx in enumerate(tab.index):
            for k, study in enumerate(studies):
                val = float(tab.loc[idx, study])
                if val >= 0.75:
                    ax.text(k, i, f"{val:.0%}", ha="center", va="center", fontsize=4.9, color="white", fontweight="bold")
        style_axis(ax)
    fig.text(0.43, 0.085, "* At least 75% from one study; enrichment does not define a biological subtype.", fontsize=5.2, color=COLORS["muted"], ha="left")


def draw_resolution(ax: plt.Axes, sensitivity: pd.DataFrame) -> None:
    for method, color, marker in [("Harmony", COLORS["harmony"], "o"), ("scVI", COLORS["scvi"], "s")]:
        data = sensitivity.loc[sensitivity["method"].eq(method)].sort_values("resolution")
        ax.plot(data["resolution"], data["cramers_v"], color=color, marker=marker, markersize=3.1, linewidth=1.25, label=method)
    panel_title(ax, "F", "Resolution sensitivity")
    ax.set_xlabel("Leiden resolution", fontsize=6.2)
    ax.set_ylabel("Cramér's V", fontsize=6.2)
    ax.set_ylim(0, 0.8)
    ax.set_xticks(sorted(sensitivity["resolution"].unique()))
    ax.tick_params(labelsize=5.2)
    ax.legend(frameon=False, fontsize=5.2, loc="upper left", handlelength=1.2)
    style_axis(ax)


def main() -> None:
    if not AUDIT.exists():
        raise FileNotFoundError(f"Missing scVI audit object: {AUDIT}")
    audit = ad.read_h5ad(AUDIT)
    metrics = pd.read_csv(METRICS)
    summary = pd.read_csv(SUMMARY)
    composition = pd.read_csv(COMPOSITION)
    sensitivity = pd.read_csv(SENSITIVITY)
    donor_state = pd.read_csv(DONOR_STATE)
    if set(summary["method"]) != {"Harmony", "scVI"}:
        raise ValueError("Expected Harmony and scVI local summary rows")
    fig = plt.figure(figsize=(7.6, 7.6), constrained_layout=False)
    ax_a = fig.add_axes([0.06, 0.56, 0.22, 0.35])
    ax_b = fig.add_axes([0.31, 0.56, 0.43, 0.35])
    ax_c = fig.add_axes([0.77, 0.56, 0.18, 0.35])
    ax_f = fig.add_axes([0.76, 0.20, 0.20, 0.25])

    protocol = pd.DataFrame({
        "study": STUDY_ORDER,
        "samples": [6, 5, 7, 6, 4],
        "cells": [34383, 13289, 32133, 25061, 15421],
        "use": ["diagnostic", "diagnostic", "sensitivity", "controlled", "controlled"],
    })
    for i, row in protocol.iterrows():
        ax_a.barh(i, row["samples"], color=COLORS[row["study"]], height=0.58)
        ax_a.text(row["samples"] - 0.12, i, f"{row['cells']:,}", va="center", ha="right", fontsize=5.3, color="white", fontweight="bold")
        ax_a.text(9.8, i, row["use"], va="center", ha="right", fontsize=5.4, color=COLORS["muted"])
    ax_a.set_yticks(range(len(protocol)), protocol["study"])
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 10.0)
    ax_a.set_xlabel("Control samples", fontsize=6.2)
    ax_a.tick_params(axis="y", labelsize=5.1)
    panel_title(ax_a, "A", "Protocol stress test")
    style_axis(ax_a)

    draw_metric_matrix(ax_b, metrics)

    selected = {
        "Alveolar macrophages": "AM",
        "Alveolar type I cells": "AT1",
        "Alveolar type II cells": "AT2",
        "CD4+ memory T cells": "CD4 T",
        "CD8+ effector T cells": "CD8 T",
    }
    donor = donor_state.loc[donor_state["celltype"].isin(selected)].copy()
    donor["celltype"] = donor["celltype"].map(selected)
    donor = donor.set_index("celltype").loc[list(selected.values())].reset_index()
    donor = donor.rename(columns={"pc1_study_eta_squared": "eta2"})
    bar_colors = [COLORS["state_highlight"] if ct == "AM" else COLORS["state"] for ct in donor["celltype"]]
    ax_c.bar(np.arange(len(donor)), donor["eta2"], color=bar_colors, width=0.68)
    ax_c.set_xticks(np.arange(len(donor)), donor["celltype"])
    ax_c.set_ylabel("Study association (η²)", fontsize=6.1)
    ax_c.set_ylim(0, 1.08)
    ax_c.tick_params(labelsize=5.0)
    panel_title(ax_c, "C", "Sample-level state")
    ax_c.text(0.98, 0.96, "10 samples", transform=ax_c.transAxes, ha="right", va="top", fontsize=5.4, color=COLORS["muted"])
    for i, value in enumerate(donor["eta2"]):
        ax_c.text(i, value + 0.025, f"{value:.2f}", ha="center", va="bottom", fontsize=5.2)
    style_axis(ax_c)

    draw_embeddings(fig, audit)
    draw_composition(fig, composition)
    draw_resolution(ax_f, sensitivity)

    save_figure(fig, V4 / "figures" / "Figure1_V4")
    print("Wrote", V4 / "figures" / "Figure1_V4.svg")


if __name__ == "__main__":
    main()
