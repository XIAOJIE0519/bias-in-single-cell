"""Generate one exact 30,000-cell manifest for all global representations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import anndata as ad
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(os.environ.get("BIAS_PROJECT_ROOT", Path(__file__).resolve().parents[4]))
DEFAULT_H5AD = ROOT / "results" / "processed_data" / "adata_annotated.h5ad"
DEFAULT_OUT = Path(__file__).resolve().parent / "global_metric_cell_manifest_v4.csv"
DEFAULT_METADATA = Path(__file__).resolve().parent / "global_metric_manifest_metadata_v4.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", type=Path, default=DEFAULT_H5AD)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--metadata-out", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--n-cells", type=int, default=30_000)
    parser.add_argument("--min-per-dataset", type=int, default=200)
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
    counts = manifest["dataset_id"].value_counts().sort_index()
    if (counts < args.min_per_dataset).any():
        raise RuntimeError(
            "The selected manifest does not satisfy the minimum cells per dataset: "
            + counts.to_string()
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out, index=False)
    manifest_hash = hashlib.sha256(args.out.read_bytes()).hexdigest().upper()
    metadata = {
        "source_h5ad": str(args.h5ad.resolve()),
        "source_n_cells": int(len(obs)),
        "output_manifest": str(args.out.resolve()),
        "output_sha256": manifest_hash,
        "n_cells": int(args.n_cells),
        "seed": int(args.seed),
        "stratify_by": "dataset_id",
        "minimum_cells_per_dataset": int(args.min_per_dataset),
        "dataset_counts": {str(k): int(v) for k, v in counts.items()},
    }
    args.metadata_out.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(counts.to_string())
    print(f"Wrote {len(manifest):,} cells to {args.out}")
    print(f"Wrote metadata to {args.metadata_out}")


if __name__ == "__main__":
    main()
