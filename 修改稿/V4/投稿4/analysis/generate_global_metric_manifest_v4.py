"""Generate one exact 30,000-cell manifest for all global representations."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import anndata as ad
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(os.environ.get("BIAS_PROJECT_ROOT", Path(__file__).resolve().parents[4]))
DEFAULT_H5AD = ROOT / "results" / "processed_data" / "adata_annotated.h5ad"
DEFAULT_OUT = Path(__file__).resolve().parent / "global_metric_cell_manifest_v4.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", type=Path, default=DEFAULT_H5AD)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-cells", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    adata = ad.read_h5ad(args.h5ad, backed="r")
    obs = adata.obs[["dataset_id", "sample_id", "celltype"]].copy()
    if args.n_cells >= len(obs):
        selected = obs.index
    else:
        selected, _ = train_test_split(
            obs.index.to_numpy(),
            train_size=args.n_cells,
            random_state=args.seed,
            stratify=obs["dataset_id"].astype(str).to_numpy(),
        )
    manifest = obs.loc[selected].reset_index(names="cell_id")
    if len(manifest) != args.n_cells or not manifest["cell_id"].is_unique:
        raise RuntimeError("Manifest size or cell-ID uniqueness check failed")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out, index=False)
    print(manifest["dataset_id"].value_counts().sort_index().to_string())
    print(f"Wrote {len(manifest):,} cells to {args.out}")


if __name__ == "__main__":
    main()
