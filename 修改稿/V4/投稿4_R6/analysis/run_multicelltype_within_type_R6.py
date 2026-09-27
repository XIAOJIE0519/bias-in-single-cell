"""Fit scVI to all five studies, then test study association within cell types.

Harmony is read from the five-study processed object. scVI is fitted once to
the same five-study count matrix. Only after both full-data representations
exist are the two prespecified studies extracted for local analysis.
Cramer's V describes how strongly local clusters are associated with study of
origin; cells are nested within samples and study is confounded with biological
and technical features.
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

from integration_metrics_R6 import average_silhouette_width, lisi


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


def run_am_analysis(observations: pd.DataFrame, representations: dict[str, np.ndarray]) -> dict:
    """Create the detailed AM example from the already integrated spaces."""
    am_mask = observations["celltype"].eq("Alveolar macrophages").to_numpy()
    am_obs = observations.loc[am_mask].copy()
    positions = np.flatnonzero(am_mask)
    if len(am_obs) == 0:
        raise ValueError("No alveolar macrophages in the two-study extraction")

    summary_rows = []
    composition_rows = []
    sensitivity_rows = []
    plot_data = {}
    audit = ad.AnnData(X=np.zeros((len(am_obs), 1), dtype=np.float32), obs=am_obs.copy())
    for method in ["Harmony", "scVI"]:
        local = ad.AnnData(X=np.zeros((len(am_obs), 1), dtype=np.float32), obs=am_obs.copy())
        local.obsm["X_local"] = np.asarray(representations[method][positions], dtype=np.float32)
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
        stats = study_stats(local.obs, cluster_key)
        stats.update({"method": method, "representation": method, "resolution": PRIMARY_RESOLUTION})
        summary_rows.append(stats)

        composition = pd.crosstab(
            local.obs[cluster_key].astype(str),
            local.obs["dataset_id"].astype(str),
            normalize="index",
        )
        composition.index.name = "cluster"
        comp = composition.reset_index().melt(
            id_vars="cluster", var_name="study", value_name="fraction"
        )
        comp.insert(0, "method", method)
        comp.insert(1, "resolution", PRIMARY_RESOLUTION)
        composition_rows.append(comp)

        sc.tl.umap(local, neighbors_key=neighbor_key, random_state=SEED, min_dist=0.4)
        plot_data[f"X_umap_{method}"] = np.asarray(local.obsm["X_umap"], dtype=np.float32)
        plot_data[f"cluster_{method}"] = local.obs[cluster_key].astype(str).to_numpy()
        plot_data[f"X_{method}"] = np.asarray(local.obsm["X_local"], dtype=np.float32)

        for resolution in [0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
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
            row.update({"method": method, "representation": method, "resolution": resolution})
            sensitivity_rows.append(row)

    audit.obsm["X_pca_harmony"] = plot_data["X_Harmony"]
    audit.obsm["X_scVI"] = plot_data["X_scVI"]
    audit.obsm["X_umap_Harmony"] = plot_data["X_umap_Harmony"]
    audit.obsm["X_umap_scVI"] = plot_data["X_umap_scVI"]
    audit.obs["cluster_Harmony"] = plot_data["cluster_Harmony"]
    audit.obs["cluster_scVI"] = plot_data["cluster_scVI"]
    audit.uns["analysis"] = {
        "full_integration_scope": "all five studies",
        "local_extraction_studies": CONTROLLED,
        "celltype": "Alveolar macrophages",
        "n_neighbors": N_NEIGHBORS,
        "primary_resolution": PRIMARY_RESOLUTION,
        "seed": SEED,
    }
    audit.write_h5ad(OUT / "scvi_controlled_AM_audit_R6.h5ad", compression="gzip")
    audit.obs.reset_index(names="cell_id")[
        ["cell_id", "dataset_id", "sample_id", "celltype", "cluster_Harmony", "cluster_scVI"]
    ].to_csv(OUT / "scvi_controlled_AM_cell_manifest_R6.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUT / "scvi_within_celltype_summary_R6.csv", index=False)
    pd.concat(composition_rows, ignore_index=True).to_csv(
        OUT / "scvi_within_celltype_cluster_composition_R6.csv", index=False
    )
    pd.DataFrame(sensitivity_rows).to_csv(
        OUT / "scvi_within_celltype_resolution_sensitivity_R6.csv", index=False
    )
    return {
        "n_cells": int(len(am_obs)),
        "n_samples": int(am_obs["sample_id"].nunique()),
        "method_summary": summary_rows,
    }


def fit_scvi(full_hvg: ad.AnnData, metadata: dict) -> np.ndarray:
    if "counts" not in full_hvg.layers:
        raise KeyError("The processed object does not contain a counts layer")
    scvi.model.SCVI.setup_anndata(
        full_hvg,
        layer="counts",
        batch_key="dataset_id",
    )
    model = scvi.model.SCVI(
        full_hvg,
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
    if latent.shape != (full_hvg.n_obs, 10):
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
    if base_obs["dataset_id"].nunique() != 5:
        raise ValueError("The source object must contain all five studies")
    if not set(CONTROLLED).issubset(set(base_obs["dataset_id"])):
        raise ValueError("The two prespecified local-analysis studies are missing")
    if "X_pca_harmony" not in base.obsm:
        raise KeyError("The source object must contain the full-data Harmony representation")
    controlled_mask = base_obs["dataset_id"].isin(CONTROLLED).to_numpy()
    controlled_ids = base_obs.index[controlled_mask]

    if "highly_variable" not in base.var.columns:
        raise KeyError("The processed object has no highly_variable flag")
    hvg_mask = base.var["highly_variable"].to_numpy(dtype=bool)
    if int(hvg_mask.sum()) != 2000:
        raise ValueError(f"Expected 2,000 HVGs, found {int(hvg_mask.sum())}")

    # Fit scVI once before selecting either study. This mirrors the existing
    # full-five-study Harmony representation in the processed AnnData object.
    full_hvg = base[:, hvg_mask].to_memory()
    full_hvg.obs.index = full_hvg.obs.index.astype(str)
    for column in ["dataset_id", "sample_id", "celltype"]:
        full_hvg.obs[column] = full_hvg.obs[column].astype(str)
    if not np.array_equal(full_hvg.obs_names.to_numpy(), base_obs.index.to_numpy()):
        raise ValueError("Full-data cell IDs changed order during H5AD extraction")

    metadata = {
        "source_h5ad": str(H5AD),
        "source_shape": [int(base.n_obs), int(base.n_vars)],
        "source_studies": sorted(base_obs["dataset_id"].unique().tolist()),
        "source_study_counts": {
            str(k): int(v) for k, v in base_obs["dataset_id"].value_counts().sort_index().items()
        },
        "source_n_samples": int(base_obs["sample_id"].nunique()),
        "integration_scope": "all five studies; scVI fitted before extracting the two local-analysis studies",
        "local_analysis_studies": CONTROLLED,
        "local_analysis_n_cells": int(len(controlled_ids)),
        "local_analysis_n_samples": int(full_hvg.obs.loc[controlled_mask, "sample_id"].nunique()),
        "cell_id_order_guard": "source-order checked for the full latent and controlled extraction",
        "hvg_source": "adata.var['highly_variable'] from the processed five-study object",
        "n_hvg": int(hvg_mask.sum()),
        "selected_celltypes": SELECTED_CELLTYPES,
        "selection_rule": f"pre-specified populations with at least {MIN_CELLS} cells and {MIN_SAMPLES} samples in the two-study extraction",
        "n_neighbors": N_NEIGHBORS,
        "metric": "euclidean",
        "leiden_flavor": "igraph",
        "leiden_n_iterations": 2,
        "primary_resolution": PRIMARY_RESOLUTION,
        "sensitivity_resolutions": SENSITIVITY_RESOLUTIONS,
        "study_column": "dataset_id",
        "sample_column": "sample_id",
        "celltype_column": "celltype",
    }
    training_start = time.time()
    full_scvi = fit_scvi(full_hvg, metadata)
    metadata["scvi_training_seconds"] = float(time.time() - training_start)
    if full_scvi.shape != (base.n_obs, 10):
        raise ValueError(f"Unexpected full-data scVI latent shape: {full_scvi.shape}")
    np.savez_compressed(
        OUT / "scvi_five_study_latent_R6.npz",
        cell_ids=full_hvg.obs_names.to_numpy(dtype=str),
        latent=full_scvi,
    )

    # Recompute global study-mixing diagnostics on the retained 30,000-cell
    # register using embeddings from the full five-study object.
    source_manifest = OUT / "global_metric_cell_manifest_v4.csv"
    if not source_manifest.exists():
        raise FileNotFoundError(source_manifest)
    manifest = pd.read_csv(source_manifest, dtype={"cell_id": str})
    manifest.to_csv(OUT / "global_metric_cell_manifest_R6.csv", index=False)
    global_ids = manifest["cell_id"].astype(str).to_numpy()
    global_positions = base_obs.index.get_indexer(global_ids)
    if (global_positions < 0).any() or len(np.unique(global_ids)) != len(global_ids):
        raise ValueError("The global cell register does not map uniquely to the full object")
    for column in ["dataset_id", "celltype"]:
        observed = base_obs.iloc[global_positions][column].astype(str).to_numpy()
        registered = manifest[column].astype(str).to_numpy()
        if not np.array_equal(observed, registered):
            raise ValueError(f"Global register {column} labels do not match the full object")
    global_rows = []
    global_labels = manifest["dataset_id"].astype(str).to_numpy()
    for method, embedding in [
        ("Unintegrated PCA", np.asarray(base.obsm["X_pca"])[global_positions]),
        ("Harmony", np.asarray(base.obsm["X_pca_harmony"])[global_positions]),
    ]:
        global_rows.append({
            "method": method,
            "batch_ASW": average_silhouette_width(embedding, global_labels),
            "iLISI": lisi(embedding, global_labels, n_neighbors=90),
            "n_cells": int(len(global_ids)),
            "n_studies": int(manifest["dataset_id"].nunique()),
            "source": "recomputed from the full five-study AnnData object using the retained cell register",
        })
    pd.DataFrame(global_rows).to_csv(OUT / "global_integration_metrics_R6.csv", index=False)

    # Only after both full-data integrations are available, extract the two
    # target studies and apply the same local analysis to each representation.
    controlled_hvg = full_hvg[controlled_mask].copy()
    controlled_hvg.obs.index = controlled_hvg.obs.index.astype(str)
    if not np.array_equal(controlled_hvg.obs_names.to_numpy(), controlled_ids.to_numpy()):
        raise ValueError("Controlled extraction cell IDs do not match the source order")

    pca = np.asarray(base.obsm["X_pca"])[controlled_mask]
    harmony = np.asarray(base.obsm["X_pca_harmony"])[controlled_mask]
    if pca.shape[0] != len(controlled_ids) or harmony.shape[0] != len(controlled_ids):
        raise ValueError("PCA/Harmony representations do not match controlled cells")
    controlled_hvg.obsm["X_pca"] = pca.astype(np.float32)
    controlled_hvg.obsm["X_pca_harmony"] = harmony.astype(np.float32)

    latent = full_scvi[controlled_mask]
    if latent.shape[0] != len(controlled_ids):
        raise ValueError("scVI rows do not match the extracted two-study cell set")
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
    summary = summary.sort_values(["celltype", "method"]).reset_index(drop=True)
    summary.to_csv(OUT / "multicelltype_within_type_summary_R6.csv", index=False)
    pd.DataFrame(sensitivity_rows).sort_values(["celltype", "method", "resolution"]).to_csv(
        OUT / "multicelltype_within_type_resolution_R6.csv", index=False
    )

    matrix = summary.pivot(index="celltype", columns="method", values="cramers_v").reindex(SELECTED_CELLTYPES)
    matrix.to_csv(OUT / "multicelltype_effect_size_matrix_R6.csv")
    counts.reindex(SELECTED_CELLTYPES).to_csv(OUT / "multicelltype_cell_counts_R6.csv")
    observations.reset_index(names="cell_id").to_csv(OUT / "multicelltype_controlled_cell_manifest_R6.csv", index=False)

    count_summary = {}
    for method in ["Harmony", "scVI"]:
        sub = summary.loc[summary["method"].eq(method)]
        count_summary[method] = {
            "n_celltypes": int(len(sub)),
            "median_cramers_v": float(sub["cramers_v"].median()),
            "range_cramers_v": [float(sub["cramers_v"].min()), float(sub["cramers_v"].max())],
        }
    metadata["result_summary"] = count_summary
    metadata["AM_example"] = run_am_analysis(
        observations,
        {"Harmony": representations["Harmony"], "scVI": representations["scVI"]},
    )
    metadata["software"] = {
        "python": platform.python_version(),
        "anndata": ad.__version__,
        "scanpy": sc.__version__,
        "scvi-tools": scvi.__version__,
    }
    metadata["total_seconds"] = float(time.time() - started)
    (OUT / "multicelltype_within_type_metadata_R6.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(summary[["celltype", "method", "n_cells", "n_samples", "n_clusters", "cramers_v"]].to_string(index=False))
    print(json.dumps(count_summary, indent=2))


if __name__ == "__main__":
    main()
