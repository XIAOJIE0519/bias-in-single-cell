# JBCB-1487R3 analysis audit package

This directory records the code and compact result registers added for the R3 revision of JBCB-1487. The revised analysis separates two scopes that should not be interpreted as one model fit:

1. a five-study, 30,000-cell global diagnostic register; and
2. a controlled two-study analysis of the same 1,346 alveolar macrophages in Harmony and scVI representations.

## Reproducible controlled analysis

`修改稿/V4/投稿4/analysis/run_scvi_within_celltype_v4.py` fits scVI to the GSE173896 + GSE227691 controlled subset, rebuilds a 15-neighbour graph separately from each representation, runs Leiden clustering over resolutions 0.3 to 1.0, and exports the cluster-by-study results and a cell-level manifest. The primary resolution is 0.6 and the random seed is 0.

The principal outputs are:

- `scvi_within_celltype_summary.csv`
- `scvi_within_celltype_resolution_sensitivity.csv`
- `scvi_within_celltype_cluster_composition.csv`
- `scvi_controlled_AM_cell_manifest.csv`
- `scvi_within_celltype_metadata.json`

The chi-squared statistics and Cramér's V values use cells in the contingency table. Because cells are nested within 10 samples, these are cell-weighted descriptive associations, not sample-level inference or method rankings.

## Global diagnostic register

`global_integration_metrics_v4.csv` contains the archived five-study global values. `generate_global_metric_manifest_v4.py` deterministically recreates the dataset-stratified 30,000-cell selection, writes `global_metric_cell_manifest_v4.csv`, and records the parameters and manifest hash in `global_metric_manifest_metadata_v4.json`. `integration_metrics_v4.py` implements the stated Batch ASW, cell-type ASW, 90-neighbour Gaussian-weighted inverse-Simpson LISI, and graph-connectivity definitions. It requires an explicit cell-ID array for each representation and rejects identity or order mismatches.

The archived global latent matrices were not retained in this workspace. The registered global values therefore cannot be recomputed end to end from the present files. They must not be conflated with the newly fitted controlled two-study scVI model.

## Archived result extraction

The sample-state, sample-level DE, dataset-summary, and five-study Harmony registers were extracted from the archived R1 workbook. Their source path, worksheet names, and SHA-256 hash are recorded in `evidence_provenance_v4.json`. `covariate_availability_v4.csv` records which DE covariates are present in the retained processed object.

## Figure

`build_figure1_combined_v4.py` rebuilds the consolidated figure from the checked registers and the controlled audit object. The source uses one typography and colour contract from `修改稿/V4/投稿4/source/figure_style.py`. The two UMAP panels are independently scaled square views and are used for visualization only.

## Suggested environment

The controlled analysis requires Python with Scanpy, scvi-tools, anndata, pandas, NumPy, SciPy, and matplotlib. Paths are resolved from the repository root or from the optional `BIAS_PROJECT_ROOT` environment variable.
