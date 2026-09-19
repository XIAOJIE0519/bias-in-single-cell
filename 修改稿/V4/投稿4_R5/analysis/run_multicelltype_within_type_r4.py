"""Quantify study association within several controlled cell types for R4.

This analysis addresses the R4 request for a quantitative multi-cell-type
replication.  It uses the controlled GSE173896 + GSE227691 subset, applies the
same 15-neighbour Euclidean graph and Leiden procedure to unintegrated PCA,
Harmony and a single controlled-subset scVI latent space, and reports the
cell-weighted cluster-by-study Cramér's V for each pre-specified cell type.

The effect size is descriptive: cells are nested within samples, and the two
studies remain confounded with biological and technical features.  The
threshold V >= 0.30 is an explicitly labelled descriptive threshold for
counting "substantial" association; it is not an inferential cutoff.
"""

from __future__ import annotations

import json
import math
import os
import platform
import time
from pathlib import Path

import anndata as ad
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
SELECTED_CELLTYPES = [
    "Alveolar macrophages",
    "M2 macrophages",
    "Natural killer cells",
    "CD4-positive, alpha-beta T cells",
    "Classical monocytes",
    "Alveolar type II cells",
    "Alveolar type I cells",
    "Ciliated cells",
    "Fibroblasts",
    "Endothelial cells",
]
MIN_CELLS = 300
MIN_SAMPLES = 7
N_NEIGHBORS = 15
PRIMARY_RESOLUTION = 0.6
SENSITIVITY_RESOLUTIONS = [0.3, 0.6, 1.0]
SUBSTANTIAL_V = 0.30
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
    denominator = n * min(table.shape[0] - 1, table.shape[1] - 1)
    value = math.sqrt(chi2 / denominator) if denominator > 0 else float("nan")
    return float(chi2), float(p), float(value), int(dof), safe_log10_p(p)


def study_stats(obs: pd.DataFrame, cluster_col: str) -> dict:
    table = pd.crosstab(obs[cluster_col].astype(str), obs["dataset_id"].astype(str))
    chi2, p, value, dof, log10p = cramers_v(table)
    fractions = table.div(table.sum(axis=1), axis=0)
    return {
        "n_cells": int(len(obs)),
        "n_samples": int(obs["sample_id"].nunique()),
        "n_studies": int(obs["dataset_id"].nunique()),
        "n_clusters": int(obs[cluster_col].nunique()),
        "chi2": chi2,
        "dof": dof,
        "p_value": p,
        "log10_p": log10p,
        "cramers_v": value,
        "max_cluster_study_fraction": float(fractions.to_numpy().max()),
    }


def run_representation(
    obs: pd.DataFrame,
    representation: np.ndarray,
    method: str,
    celltype: str,
) -> tuple[dict, list[dict]]:
    """Run the same local graph-and-clustering procedure for one cell type."""
    sub_obs = obs.loc[obs["celltype"].eq(celltype)].copy()
    sub_obs.index = sub_obs.index.astype(str)
    if len(sub_obs) < MIN_CELLS or sub_obs["sample_id"].nunique() < MIN_SAMPLES:
        raise ValueError(f"Cell type does not meet pre-specified size criteria: {celltype}")

    positions = obs.index.get_indexer(sub_obs.index)
    if (positions < 0).any():
        raise ValueError(f"Cell-ID lookup failed for {celltype}")
    sub_rep = np.asarray(representation[positions], dtype=np.float32)
    local = ad.AnnData(X=np.zeros((len(sub_obs), 1), dtype=np.float32), obs=sub_obs)
    local.obsm["X_local"] = sub_rep
    neighbor_key = f"neighbors_{method}"
    cluster_key = f"cluster_{method}"
    sc.pp.neighbors(
        local,
        use_rep="X_local",
        n_neighbors=N_NEIGHBORS,
        metric="euclidean",
        key_added=neighbor_key,
    )
    sc.tl.leiden(
        local,
        resolution=PRIMARY_RESOLUTION,
        random_state=SEED,
        key_added=cluster_key,
        neighbors_key=neighbor_key,
        flavor="igraph",
        n_iterations=2,
    )
    primary = study_stats(local.obs, cluster_key)
    primary.update(
        {
            "celltype": celltype,
            "method": method,
            "representation": method,
            "resolution": PRIMARY_RESOLUTION,
        }
    )

    sensitivity = []
    for resolution in SENSITIVITY_RESOLUTIONS:
        if resolution == PRIMARY_RESOLUTION:
            key = cluster_key
        else:
            key = f"{cluster_key}_{str(resolution).replace('.', '_')}"
            sc.tl.leiden(
                local,
                resolution=resolution,
                random_state=SEED,
                key_added=key,
                neighbors_key=neighbor_key,
                flavor="igraph",
                n_iterations=2,
            )
        row = study_stats(local.obs, key)
        row.update(
            {
                "celltype": celltype,
                "method": method,
                "representation": method,
                "resolution": resolution,
            }
        )
        sensitivity.append(row)
    return primary, sensitivity


def fit_scvi(controlled_hvg: ad.AnnData, metadata: dict) -> np.ndarray:
    if "counts" not in controlled_hvg.layers:
        raise KeyError("The processed object does not contain a counts layer")
    scvi.model.SCVI.setup_anndata(
        controlled_hvg,
        layer="counts",
        batch_key="dataset_id",
    )
    model = scvi.model.SCVI(
        controlled_hvg,
        n_latent=10,
        n_layers=2,
        gene_likelihood="nb",
    )
    start = time.time()
    model.train(
        max_epochs=100,
        batch_size=512,
        train_size=0.9,
        early_stopping=True,
        early_stopping_patience=20,
        accelerator="cpu",
        devices=1,
    )
    metadata["training_seconds"] = float(time.time() - start)
    metadata["training"] = {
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
    if latent.shape != (controlled_hvg.n_obs, 10):
        raise ValueError(f"Unexpected scVI latent shape: {latent.shape}")
    return latent


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    base = ad.read_h5ad(H5AD, backed="r")
    base_obs = base.obs.copy()
    base_obs.index = base_obs.index.astype(str)
    for column in ["dataset_id", "sample_id", "celltype"]:
        base_obs[column] = base_obs[column].astype(str)
    controlled_mask = base_obs["dataset_id"].isin(CONTROLLED).to_numpy()
    controlled_ids = base_obs.index[controlled_mask]

    if "highly_variable" not in base.var.columns:
        raise KeyError("The processed object has no highly_variable flag")
    hvg_mask = base.var["highly_variable"].to_numpy(dtype=bool)
    if int(hvg_mask.sum()) != 2000:
        raise ValueError(f"Expected 2,000 HVGs, found {int(hvg_mask.sum())}")

    # scVI is fitted once to the controlled subset and then evaluated locally
    # in each selected cell type. The two PCA representations are taken from
    # the same ordered controlled cell register.
    controlled_hvg = base[controlled_mask, hvg_mask].to_memory()
    controlled_hvg.obs.index = controlled_hvg.obs.index.astype(str)
    for column in ["dataset_id", "sample_id", "celltype"]:
        controlled_hvg.obs[column] = controlled_hvg.obs[column].astype(str)
    if not np.array_equal(controlled_hvg.obs_names.to_numpy(), controlled_ids.to_numpy()):
        raise ValueError("Controlled H5AD cell IDs do not match the manifest order")

    pca = np.asarray(base.obsm["X_pca"])[controlled_mask]
    harmony = np.asarray(base.obsm["X_pca_harmony"])[controlled_mask]
    if pca.shape[0] != len(controlled_ids) or harmony.shape[0] != len(controlled_ids):
        raise ValueError("PCA/Harmony representations do not match controlled cells")
    controlled_hvg.obsm["X_pca"] = pca.astype(np.float32)
    controlled_hvg.obsm["X_pca_harmony"] = harmony.astype(np.float32)

    metadata = {
        "source_h5ad": str(H5AD),
        "source_shape": [int(base.n_obs), int(base.n_vars)],
        "controlled_studies": CONTROLLED,
        "controlled_n_cells": int(len(controlled_ids)),
        "controlled_n_samples": int(controlled_hvg.obs["sample_id"].nunique()),
        "cell_id_order_guard": "exact equality between the controlled manifest and all three representations",
        "hvg_source": "adata.var['highly_variable'] from the processed object",
        "n_hvg": int(hvg_mask.sum()),
        "selected_celltypes": SELECTED_CELLTYPES,
        "selection_rule": f"pre-specified major populations with at least {MIN_CELLS} controlled cells and {MIN_SAMPLES} samples; immune, epithelial, stromal and endothelial populations represented",
        "n_neighbors": N_NEIGHBORS,
        "metric": "euclidean",
        "leiden_flavor": "igraph",
        "leiden_n_iterations": 2,
        "primary_resolution": PRIMARY_RESOLUTION,
        "sensitivity_resolutions": SENSITIVITY_RESOLUTIONS,
        "substantial_association_threshold": "Cramer's V >= 0.30, descriptive only; not an inferential cutoff",
        "study_column": "dataset_id",
        "sample_column": "sample_id",
        "celltype_column": "celltype",
    }
    latent = fit_scvi(controlled_hvg, metadata)
    controlled_hvg.obsm["X_scVI"] = latent

    observations = controlled_hvg.obs[["dataset_id", "sample_id", "celltype"]].copy()
    observations.index = observations.index.astype(str)
    representations = {
        "Unintegrated PCA": np.asarray(controlled_hvg.obsm["X_pca"]),
        "Harmony": np.asarray(controlled_hvg.obsm["X_pca_harmony"]),
        "scVI": np.asarray(controlled_hvg.obsm["X_scVI"]),
    }

    # Check the selected set before analysis so that the reported denominator
    # is known in advance and no cell type is silently dropped.
    counts = observations.groupby("celltype").agg(
        n_cells=("celltype", "size"),
        n_samples=("sample_id", "nunique"),
        n_studies=("dataset_id", "nunique"),
    )
    missing = []
    for celltype in SELECTED_CELLTYPES:
        if celltype not in counts.index:
            missing.append(f"{celltype}: absent")
            continue
        row = counts.loc[celltype]
        if int(row["n_cells"]) < MIN_CELLS or int(row["n_samples"]) < MIN_SAMPLES:
            missing.append(f"{celltype}: n={int(row['n_cells'])}, samples={int(row['n_samples'])}")
        if int(row["n_studies"]) != 2:
            missing.append(f"{celltype}: n_studies={int(row['n_studies'])}")
    if missing:
        raise ValueError("Selection criteria failed: " + "; ".join(missing))

    rows = []
    sensitivity_rows = []
    for celltype in SELECTED_CELLTYPES:
        for method, representation in representations.items():
            primary, sensitivity = run_representation(observations, representation, method, celltype)
            rows.append(primary)
            sensitivity_rows.extend(sensitivity)

    summary = pd.DataFrame(rows)
    summary["substantial_v_ge_0_30"] = summary["cramers_v"] >= SUBSTANTIAL_V
    summary = summary.sort_values(["celltype", "method"]).reset_index(drop=True)
    summary.to_csv(OUT / "multicelltype_within_type_summary_R4.csv", index=False)
    pd.DataFrame(sensitivity_rows).sort_values(["celltype", "method", "resolution"]).to_csv(
        OUT / "multicelltype_within_type_resolution_R4.csv", index=False
    )

    matrix = summary.pivot(index="celltype", columns="method", values="cramers_v").reindex(SELECTED_CELLTYPES)
    matrix.to_csv(OUT / "multicelltype_effect_size_matrix_R4.csv")
    counts.reindex(SELECTED_CELLTYPES).to_csv(OUT / "multicelltype_cell_counts_R4.csv")
    observations.reset_index(names="cell_id").to_csv(OUT / "multicelltype_controlled_cell_manifest_R4.csv", index=False)

    count_summary = {}
    for method in ["Harmony", "scVI"]:
        sub = summary.loc[summary["method"].eq(method)]
        count_summary[method] = {
            "n_celltypes": int(len(sub)),
            "n_ge_0_30": int(sub["substantial_v_ge_0_30"].sum()),
            "median_cramers_v": float(sub["cramers_v"].median()),
            "range_cramers_v": [float(sub["cramers_v"].min()), float(sub["cramers_v"].max())],
        }
    metadata["result_summary"] = count_summary
    metadata["software"] = {
        "python": platform.python_version(),
        "anndata": ad.__version__,
        "scanpy": sc.__version__,
        "scvi-tools": scvi.__version__,
    }
    metadata["total_seconds"] = float(time.time() - started)
    (OUT / "multicelltype_within_type_metadata_R4.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(summary[["celltype", "method", "n_cells", "n_samples", "n_clusters", "cramers_v", "substantial_v_ge_0_30"]].to_string(index=False))
    print(json.dumps(count_summary, indent=2))


if __name__ == "__main__":
    main()
