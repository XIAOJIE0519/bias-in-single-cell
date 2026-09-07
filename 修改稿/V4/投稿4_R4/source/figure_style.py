from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt


# One visual contract for every V4 manuscript figure.
FIGSIZE = (7.6, 7.5)
FONT_FAMILY = "sans-serif"
FONT_SANS = ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"]
COLORS = {
    # Okabe-Ito-inspired study palette: distinct in print and not a rainbow.
    "GSE132771": "#0072B2",       # blue
    "GSE159354": "#D55E00",       # vermillion
    "GSE171524": "#009E73",       # green
    "GSE173896": "#CC79A7",       # magenta
    "GSE227691": "#E69F00",       # orange
    "unintegrated": "#B9C2CB",
    "harmony": "#264653",
    "scvi": "#7B2D5B",
    "state": "#6E8CA0",
    "state_highlight": "#264653",
    "controlled": "#009E73",
    "diagnostic": "#D55E00",
    "sensitivity": "#CC79A7",
    "text": "#1F2933",
    "muted": "#66727E",
    "good": "#2A7F62",
    "neutral": "#707B86",
    "bad": "#B23A48",
}
STUDIES = ["GSE132771", "GSE159354", "GSE171524", "GSE173896", "GSE227691"]

COMPOSITION_CMAP = LinearSegmentedColormap.from_list(
    "composition_bluegrey",
    ["#F7F8FA", "#E5E9EF", "#C4CED9", "#8798AB", "#4C6278", "#1F3448"],
)

mpl.rcParams.update(
    {
        "font.family": FONT_FAMILY,
        "font.sans-serif": FONT_SANS,
        "font.size": 7.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.0,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": COLORS["text"],
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "legend.fontsize": 6.4,
        "legend.frameon": False,
        "text.color": COLORS["text"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def make_figure():
    fig = plt.figure(figsize=FIGSIZE, constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.03, wspace=0.08, hspace=0.10)
    return fig


def style_axis(ax, *, equal=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2.5, width=0.55, pad=2)
    if equal:
        ax.set_aspect("equal", adjustable="datalim")
    return ax


def panel_title(ax, letter: str, title: str):
    # Keep panel titles inside the physical canvas at manuscript scale.
    ax.set_title(f"{letter}  {title}", loc="left", pad=1.0, fontsize=8.5, fontweight="bold")


def save_figure(fig, stem: Path):
    stem.parent.mkdir(parents=True, exist_ok=True)
    # Editable vector plus high-resolution raster preview.
    fig.savefig(stem.with_suffix(".svg"), transparent=False)
    fig.savefig(stem.with_suffix(".pdf"), transparent=False)
    fig.savefig(stem.with_suffix(".png"), dpi=600, transparent=False)
    plt.close(fig)
