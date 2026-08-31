"""R3 sensitivity analysis: scVI within-cell-type re-clustering.

This script is deliberately limited to the reviewer-requested controlled subset
(GSE173896 + GSE227691).  It fits scVI on the controlled cells using the
pre-existing 2,000-gene HVG set, then applies the *same* neighbour-graph,
Leiden and Cramer's V procedure to the Harmony and scVI representations of
alveolar macrophages.  All quantitative outputs used in the manuscript are
written as CSV/JSON files beside this script.
"""

from __future__ import annotations

import json
import math
import os
import platform
import time
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import scanpy as sc
import scvi
from scipy.stats import chi2_contingency


ad.settings.allow_write_nullable_strings = True

ROOT = Path(os.environ.get("BIAS_PROJECT_ROOT", Path(__file__).resolve().parents[4]))
OUT = Path(__file__).resolve().parent
H5AD = ROOT / "results" / "processed_data" / "adata_annotated.h5ad"
CONTROLLED = ["GSE173896", "GSE227691"]
AM = "Alveolar macrophages"
RESOLUTIONS = [0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
PRIMARY_RESOLUTION = 0.6
N_NEIGHBORS = 15
SEED = 0

np.random.seed(SEED)
sc.settings.verbosity = 0
scvi.settings.seed = SEED


def safe_log10_p(p: float) -> float:
    if p > 0 and np.isfinite(p):
        return float(np.log10(p))
    return float(np.log10(np.finfo(float).tiny))


def cramers_v(table: pd.DataFrame) -> tuple[float, float, float, int, float]:
    table = table.loc[(table.sum(axis=1) > 0), (table.sum(axis=0) > 0)]
    chi2, p, dof, _ = chi2_contingency(table.to_numpy(), correction=False)
    n = int(table.to_numpy().sum())
    denom = n * min(table.shape[0] - 1, table.shape[1] - 1)
    v = math.sqrt(chi2 / denom) if denom > 0 else float("nan")
    return float(chi2), float(p), float(v), int(dof), safe_log10_p(p)


def study_stats(obs: pd.DataFrame, cluster_col: str) -> dict:
    tab = pd.crosstab(obs[cluster_col].astype(str), obs["dataset_id"].astype(str))
    chi2, p, v, dof, log10p = cramers_v(tab)
    fractions = tab.div(tab.sum(axis=1), axis=0)
    return {
        "n_cells": int(len(obs)),
        "n_samples": int(obs["sample_id"].nunique()),
        "n_studies": int(obs["dataset_id"].nunique()),
        "n_clusters": int(obs[cluster_col].nunique()),
        "chi2": chi2,
        "dof": dof,
        "p_value": p,
        "log10_p": log10p,
        "cramers_v": v,
        "max_cluster_study_fraction": float(fractions.to_numpy().max()),
    }


def load_controlled_hvg() -> tuple[ad.AnnData, ad.AnnData, dict]:
    """Load only the controlled subset and HVGs to keep memory bounded."""
    base = ad.read_h5ad(H5AD, backed="r")
    obs = base.obs.copy()
    dataset = obs["dataset_id"].astype(str)
    controlled_mask = dataset.isin(CONTROLLED).to_numpy()
    if "highly_variable" not in base.var.columns:
        raise KeyError("The source H5AD has no pre-existing highly_variable flag")
    hvg_mask = base.var["highly_variable"].to_numpy(dtype=bool)
    if int(hvg_mask.sum()) != 2_000:
        raise ValueError(
            f"Expected the archived 2,000-gene HVG set, found {int(hvg_mask.sum())}"
        )

    ctrl = base[controlled_mask, hvg_mask].to_memory()
    ctrl.obs["dataset_id"] = ctrl.obs["dataset_id"].astype(str)
    ctrl.obs["sample_id"] = ctrl.obs["sample_id"].astype(str)
    ctrl.obs["celltype"] = ctrl.obs["celltype"].astype(str)

    meta = {
        "source_h5ad": str(H5AD),
        "source_shape": [int(base.n_obs), int(base.n_vars)],
        "controlled_studies": CONTROLLED,
        "controlled_n_cells": int(ctrl.n_obs),
        "controlled_n_samples": int(ctrl.obs["sample_id"].nunique()),
        "hvg_source": "adata.var['highly_variable'] from the processed object",
        "n_hvg": int(hvg_mask.sum()),
        "celltype_column": "celltype",
        "study_column": "dataset_id",
        "sample_column": "sample_id",
    }
    return ctrl, base, meta


def fit_scvi(ctrl: ad.AnnData, meta: dict) -> tuple[ad.AnnData, pd.DataFrame]:
    """Fit scVI on the controlled subset and return the latent representation."""
    if "counts" not in ctrl.layers:
        raise KeyError("The controlled AnnData does not contain the counts layer")

    scvi.model.SCVI.setup_anndata(ctrl, layer="counts", batch_key="dataset_id")
    model = scvi.model.SCVI(
        ctrl,
        n_latent=10,
        n_layers=2,
        gene_likelihood="nb",
    )
    train_start = time.time()
    model.train(
        max_epochs=100,
        batch_size=512,
        train_size=0.9,
        early_stopping=True,
        early_stopping_patience=20,
        accelerator="cpu",
        devices=1,
    )
    meta["training_seconds"] = float(time.time() - train_start)
    meta["training"] = {
        "model": "scvi.model.SCVI",
        "n_latent": 10,
        "n_layers": 2,
        "gene_likelihood": "nb",
        "layer": "counts",
        "batch_key": "dataset_id",
        "max_epochs": 100,
        "train_size": 0.9,
        "batch_size": 512,
        "early_stopping": True,
        "early_stopping_patience": 20,
        "accelerator": "cpu",
        "seed": SEED,
    }
    latent = np.asarray(model.get_latent_representation(), dtype=np.float32)
    if latent.shape[0] != ctrl.n_obs or latent.shape[1] != 10:
        raise ValueError(f"Unexpected scVI latent shape: {latent.shape}")
    ctrl.obsm["X_scVI"] = latent
    history = getattr(model, "history", None)
    if history is None:
        history_df = pd.DataFrame()
    elif isinstance(history, pd.DataFrame):
        history_df = history.copy()
    elif hasattr(history, "items"):
        series = []
        for metric, values in history.items():
            if isinstance(values, pd.DataFrame):
                if values.shape[1] != 1:
                    continue
                item = values.iloc[:, 0].rename(str(metric))
            elif isinstance(values, pd.Series):
                item = values.rename(str(metric))
            else:
                item = pd.Series(values, name=str(metric))
            series.append(item)
        history_df = pd.concat(series, axis=1).rename_axis("epoch").reset_index() if series else pd.DataFrame()
    else:
        try:
            history_df = pd.DataFrame(history)
        except ValueError:
            # scvi-tools versions differ: some expose scalar training
            # metadata rather than an epoch-indexed history table.
            history_df = pd.DataFrame([history])
    return ctrl, history_df


def add_graph_and_cluster(sub: ad.AnnData, rep_key: str, resolution: float, method: str) -> None:
    neighbor_key = f"neighbors_{method}"
    cluster_key = f"cluster_{method}"
    sc.pp.neighbors(
        sub,
        use_rep=rep_key,
        n_neighbors=N_NEIGHBORS,
        metric="euclidean",
        key_added=neighbor_key,
    )
    sc.tl.leiden(
        sub,
        resolution=resolution,
        random_state=SEED,
        key_added=cluster_key,
        neighbors_key=neighbor_key,
        flavor="igraph",
        n_iterations=2,
    )


def composition_table(obs: pd.DataFrame, cluster_col: str, method: str) -> pd.DataFrame:
    tab = pd.crosstab(obs[cluster_col].astype(str), obs["dataset_id"].astype(str), normalize="index")
    tab.index.name = "cluster"
    out = tab.reset_index().melt(id_vars="cluster", var_name="study", value_name="fraction")
    out.insert(0, "method", method)
    out.insert(1, "resolution", PRIMARY_RESOLUTION)
    return out


def run_method(am: ad.AnnData, rep_key: str, method: str) -> tuple[dict, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    sub = am.copy()
    add_graph_and_cluster(sub, rep_key, PRIMARY_RESOLUTION, method)
    stats = study_stats(sub.obs, f"cluster_{method}")
    stats.update({"method": method, "representation": rep_key, "resolution": PRIMARY_RESOLUTION})
    comp = composition_table(sub.obs, f"cluster_{method}", method)
    sc.tl.umap(sub, neighbors_key=f"neighbors_{method}", random_state=SEED, min_dist=0.4)
    xy = np.asarray(sub.obsm["X_umap"], dtype=np.float32)

    sensitivity_rows = []
    for resolution in RESOLUTIONS:
        if resolution == PRIMARY_RESOLUTION:
            cluster_col = f"cluster_{method}"
        else:
            cluster_col = f"cluster_{method}_{str(resolution).replace('.', '_')}"
            sc.tl.leiden(
                sub,
                resolution=resolution,
                random_state=SEED,
                key_added=cluster_col,
                neighbors_key=f"neighbors_{method}",
                flavor="igraph",
                n_iterations=2,
            )
        row = study_stats(sub.obs, cluster_col)
        row.update({"method": method, "representation": rep_key, "resolution": resolution})
        sensitivity_rows.append(row)

    cluster_labels = sub.obs[f"cluster_{method}"].astype(str).to_numpy()
    return stats, comp, pd.DataFrame(sensitivity_rows), xy, cluster_labels


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    ctrl, base, meta = load_controlled_hvg()
    ctrl, history = fit_scvi(ctrl, meta)

    # Extract the same AM cells from the full processed object so Harmony uses
    # the original 50-dimensional representation and the original cell order.
    ctrl_am_names = ctrl.obs_names[ctrl.obs["celltype"].eq(AM).to_numpy()]
    base_obs = base.obs.copy()
    base_dataset = base_obs["dataset_id"].astype(str)
    base_am_mask = (
        base_obs["celltype"].astype(str).eq(AM)
        & base_dataset.isin(CONTROLLED)
    ).to_numpy()
    am = base[base_am_mask, :].to_memory()
    am.obs["dataset_id"] = am.obs["dataset_id"].astype(str)
    am.obs["sample_id"] = am.obs["sample_id"].astype(str)
    am.obs["celltype"] = am.obs["celltype"].astype(str)
    if set(am.obs_names) != set(ctrl_am_names):
        raise ValueError("Harmony and scVI AM cell sets do not match")
    ctrl_positions = pd.Series(np.arange(ctrl.n_obs), index=ctrl.obs_names)
    latent = ctrl.obsm["X_scVI"][ctrl_positions.loc[am.obs_names].to_numpy()]
    am.obsm["X_scVI"] = latent.astype(np.float32)
    if "X_pca_harmony" not in am.obsm:
        raise KeyError("The source H5AD has no X_pca_harmony representation")

    harmony_stats, harmony_comp, harmony_sens, harmony_xy, harmony_clusters = run_method(
        am, "X_pca_harmony", "Harmony"
    )
    scvi_stats, scvi_comp, scvi_sens, scvi_xy, scvi_clusters = run_method(am, "X_scVI", "scVI")
    am.obsm["X_umap_Harmony"] = harmony_xy
    am.obsm["X_umap_scVI"] = scvi_xy

    # Keep the saved audit object compact: expression is not needed for the
    # figure or the local graph audit, only the two representations and labels.
    audit_am = ad.AnnData(obs=am.obs.copy())
    audit_am.obsm["X_pca_harmony"] = np.asarray(am.obsm["X_pca_harmony"], dtype=np.float32)
    audit_am.obsm["X_scVI"] = np.asarray(am.obsm["X_scVI"], dtype=np.float32)
    audit_am.obsm["X_umap_Harmony"] = am.obsm["X_umap_Harmony"]
    audit_am.obsm["X_umap_scVI"] = am.obsm["X_umap_scVI"]
    audit_am.obs["cluster_Harmony"] = harmony_clusters
    audit_am.obs["cluster_scVI"] = scvi_clusters
    audit_am.uns["analysis"] = {
        "controlled_studies": CONTROLLED,
        "primary_celltype": AM,
        "n_neighbors": N_NEIGHBORS,
        "primary_resolution": PRIMARY_RESOLUTION,
        "seed": SEED,
    }
    audit_am.write_h5ad(OUT / "scvi_controlled_AM_audit.h5ad", compression="gzip")
    audit_am.obs.reset_index(names="cell_id")[
        ["cell_id", "dataset_id", "sample_id", "celltype", "cluster_Harmony", "cluster_scVI"]
    ].to_csv(OUT / "scvi_controlled_AM_cell_manifest.csv", index=False)

    summary = pd.DataFrame([harmony_stats, scvi_stats])
    summary.to_csv(OUT / "scvi_within_celltype_summary.csv", index=False)
    pd.concat([harmony_comp, scvi_comp], ignore_index=True).to_csv(
        OUT / "scvi_within_celltype_cluster_composition.csv", index=False
    )
    pd.concat([harmony_sens, scvi_sens], ignore_index=True).to_csv(
        OUT / "scvi_within_celltype_resolution_sensitivity.csv", index=False
    )
    if not history.empty:
        history.to_csv(OUT / "scvi_training_history.csv", index=False)

    meta.update(
        {
            "primary_celltype": AM,
            "primary_celltype_n_cells": int(am.n_obs),
            "primary_celltype_n_samples": int(am.obs["sample_id"].nunique()),
            "local_graph": {
                "representations": {"Harmony": "X_pca_harmony", "scVI": "X_scVI"},
                "n_neighbors": N_NEIGHBORS,
                "metric": "euclidean",
                "leiden_flavor": "igraph",
                "leiden_n_iterations": 2,
                "primary_resolution": PRIMARY_RESOLUTION,
                "sensitivity_resolutions": RESOLUTIONS,
                "umap_for_visualization_only": True,
            },
            "software": {
                "python": platform.python_version(),
                "anndata": ad.__version__,
                "scanpy": sc.__version__,
                "scvi-tools": scvi.__version__,
            },
            "total_seconds": float(time.time() - start),
        }
    )
    (OUT / "scvi_within_celltype_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print("Wrote scVI controlled AM audit outputs to", OUT)


if __name__ == "__main__":
    main()
