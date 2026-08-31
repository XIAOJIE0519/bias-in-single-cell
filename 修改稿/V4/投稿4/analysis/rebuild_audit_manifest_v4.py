"""Rebuild primary cluster labels from the saved local representations.

The first V4 audit object retained cell identifiers and both representations but
did not retain the primary cluster labels. This deterministic repair rebuilds
the two 15-neighbour graphs and resolution-0.6 Leiden partitions, verifies the
resulting cluster-by-study effect sizes against the frozen summary register,
and writes an explicit cell manifest.
"""

from __future__ import annotations

import math
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import chi2_contingency


ad.settings.allow_write_nullable_strings = True

BASE = Path(__file__).resolve().parent
AUDIT = BASE / "scvi_controlled_AM_audit.h5ad"
SUMMARY = BASE / "scvi_within_celltype_summary.csv"
MANIFEST = BASE / "scvi_controlled_AM_cell_manifest.csv"


def cramers_v(obs: pd.DataFrame, cluster_col: str) -> float:
    table = pd.crosstab(obs[cluster_col].astype(str), obs["dataset_id"].astype(str))
    chi2, _, _, _ = chi2_contingency(table.to_numpy(), correction=False)
    denominator = len(obs) * min(table.shape[0] - 1, table.shape[1] - 1)
    return math.sqrt(chi2 / denominator)


def main() -> None:
    audit = ad.read_h5ad(AUDIT)
    expected = pd.read_csv(SUMMARY).set_index("method")
    for method, representation in {"Harmony": "X_pca_harmony", "scVI": "X_scVI"}.items():
        neighbors_key = f"neighbors_{method}"
        cluster_key = f"cluster_{method}"
        sc.pp.neighbors(
            audit,
            use_rep=representation,
            n_neighbors=15,
            metric="euclidean",
            key_added=neighbors_key,
        )
        sc.tl.leiden(
            audit,
            resolution=0.6,
            random_state=0,
            key_added=cluster_key,
            neighbors_key=neighbors_key,
            flavor="igraph",
            n_iterations=2,
        )
        observed_v = cramers_v(audit.obs, cluster_key)
        expected_v = float(expected.loc[method, "cramers_v"])
        if not np.isclose(observed_v, expected_v, atol=1e-12):
            raise RuntimeError(f"{method} Cramer's V mismatch: {observed_v} != {expected_v}")

    repaired = AUDIT.with_name(f"{AUDIT.stem}.repaired{AUDIT.suffix}")
    audit.write_h5ad(repaired, compression="gzip")
    repaired.replace(AUDIT)
    audit.obs.reset_index(names="cell_id")[
        ["cell_id", "dataset_id", "sample_id", "celltype", "cluster_Harmony", "cluster_scVI"]
    ].to_csv(MANIFEST, index=False)
    print(f"Verified and wrote {MANIFEST}")


if __name__ == "__main__":
    main()
