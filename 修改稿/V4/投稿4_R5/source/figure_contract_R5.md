# R5 Figure 1 Contract

Core conclusion: global study mixing can improve while study-associated structure remains detectable within several cell types in the controlled comparison.

Figure archetype: quantitative grid / asymmetric mixed-modality composite.

Target journal/output: Journal of Bioinformatics and Computational Biology, Critical Comment / Letter; one consolidated main figure.

Backend: Python only (`E:\\python.exe`), with editable SVG text and PDF plus 600-dpi PNG preview.

Panel map:

- A: study design and analysis scope; controlled vs diagnostic/sensitivity studies.
- B: direct metric-interpretation matrix; no common numerical axis.
- C: cell-weighted Cramér’s V across 10 pre-specified cell types and unintegrated PCA, Harmony and scVI.
- D: square controlled AM embeddings for Harmony and scVI; UMAP is visualization only.
- E: controlled AM cluster-by-study composition, directly beside D; ≥75% single-study clusters marked.
- F: AM Cramér’s V across the same Leiden resolution range for Harmony and scVI.

Evidence hierarchy:

- Hero evidence: multi-cell-type local association summary and the detailed controlled AM example (C-F).
- Validation evidence: sample-level η²/DE and global metric diagnostics (B).
- Controls/robustness: five-study scope comparison and AM resolution sensitivity (A, F).

Statistics needed: metric values and preferred directions; 10 selected cell types with ≥300 cells and ≥7 samples; Cramér’s V at resolution 0.6; n=1,346 controlled AM cells from 10 samples; resolutions 0.3-1.0; sample-level η² and Kruskal-Wallis P; DE threshold and tested genes in the manuscript.

Source data needed: `analysis/global_integration_metrics_v4.csv`, `analysis/multicelltype_within_type_summary_R4.csv`, `analysis/multicelltype_within_type_metadata_R4.json`, `analysis/scvi_within_celltype_summary.csv`, `analysis/scvi_within_celltype_cluster_composition.csv`, `analysis/scvi_within_celltype_resolution_sensitivity.csv`.

Image-integrity notes: no microscopy or selective image processing; scatter points are plotted from saved latent/UMAP coordinates; UMAPs are not treated as inferential evidence.

Reviewer risk: make the cross-cell-type analysis primary, keep UMAPs square, keep study legend outside point clouds, mark cLISI as undesirable, and avoid language implying a proven technical cause or validated biological subtype.
