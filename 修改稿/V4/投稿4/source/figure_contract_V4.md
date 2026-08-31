# V4 Figure 1 Contract

Core conclusion: two integration strategies improve selected global study-mixing diagnostics, but study-associated structure remains detectable within alveolar macrophages in the controlled comparison.

Figure archetype: quantitative grid / asymmetric mixed-modality composite.

Target journal/output: Journal of Bioinformatics and Computational Biology, Critical Comment / Letter; one consolidated main figure.

Backend: Python only (`E:\python.exe`), with editable SVG text and PDF plus 600-dpi PNG preview.

Panel map:

- A: protocol-incompatibility stress-test design; controlled vs diagnostic/sensitivity studies.
- B: direct metric-interpretation matrix; no common numerical axis.
- C: sample-level state association; 10 samples, not individual cells.
- D: square controlled AM embeddings for Harmony and scVI; UMAP is visualization only.
- E: controlled AM cluster-by-study composition, directly beside D; ≥75% single-study clusters marked.
- F: Cramér’s V across the same Leiden resolution range for Harmony and scVI.

Evidence hierarchy:

- Hero evidence: controlled AM cluster-by-study association and its cross-method persistence (D–F).
- Validation evidence: sample-level η²/DE and global metric diagnostics (B–C).
- Controls/robustness: five-study stress test and resolution sensitivity (A, F).

Statistics needed: metric values and preferred directions; n=1,346 controlled AM cells from 10 samples; chi-squared/Cramér’s V; resolutions 0.3–1.0; sample-level η² and Kruskal–Wallis P; DE threshold and tested genes in the manuscript.

Source data needed: `analysis/global_integration_metrics_v4.csv`, `analysis/scvi_within_celltype_summary.csv`, `analysis/scvi_within_celltype_cluster_composition.csv`, `analysis/scvi_within_celltype_resolution_sensitivity.csv`.

Image-integrity notes: no microscopy or selective image processing; scatter points are plotted from saved latent/UMAP coordinates; UMAPs are not treated as inferential evidence.

Reviewer risk: make controlled analysis visually primary, keep UMAPs square, keep study legend outside point clouds, mark cLISI as undesirable, and avoid language implying a proven technical cause or validated biological subtype.
