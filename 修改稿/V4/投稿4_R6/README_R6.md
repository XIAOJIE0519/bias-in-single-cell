# JBCB-1487R6 submission package

## Revision scope

- Journal: *Journal of Bioinformatics and Computational Biology*
- Article type: Critical Comment / Letter
- Manuscript: JBCB-1487R6
- Editor deadline: 20 October 2026
- Working branch: `codex/r6-reviewer-revision`
- Code repository: https://github.com/XIAOJIE0519/bias-in-single-cell/tree/codex/r6-reviewer-revision

## What changed in R6

1. Corrected the cross-method workflow: Harmony and scVI use all five studies before GSE173896 and GSE227691 are selected for the local analysis.
2. Recomputed the ten-cell-type and alveolar-macrophage results from those full-data embeddings.
3. Reorganized the Results around three questions: global mixing, local study association, and whether the local pattern also appears after scVI.
4. Explained what Batch ASW, iLISI, Cramér’s V and pseudobulk answer; removed cell-type ASW, cLISI, graph connectivity and the descriptive V cutoff from the narrative and figure.
5. Reworked Figure 1A-B and its legend to show the actual integration and extraction sequence and the conclusion of each panel.
6. Retained one table and one consolidated figure, with no supplementary publication material.

## Submission files

- `Manuscript_R6.docx/.pdf` and `Manuscript_R6_highlighted.docx/.pdf`
- `Response_to_Reviewers_R6.docx/.pdf`
- `cover_letter_R6.docx/.pdf`
- `Response_and_Cover_Letter_R6.docx/.pdf`
- `figures/Figure1_R6.pdf` (editable SVG and 600-dpi PNG also included)

## Reproducibility

`analysis/run_multicelltype_within_type_R6.py` fits one scVI model to the full five-study counts, saves its ordered latent matrix and only then extracts the two selected studies. It also applies the same local graph and clustering procedure to the full-data Harmony representation, computes the ten-cell-type results, and generates the alveolar-macrophage example and resolution analysis. `analysis/global_integration_metrics_R6.csv` contains the recomputed Batch ASW and iLISI values for the retained 30,000-cell register. The cell-ID manifests and metadata record the mapping and model scope.

The two-study extraction contains 40,482 cells from 10 samples. The ten selected cell types contribute 30,433 cells; the remaining extracted cells are not included in the cell-type summary.

The script expects `results/processed_data/adata_annotated.h5ad`, the project’s processed 120,287-cell object, which is not duplicated in this package. The public GEO series are listed in the manuscript. The aggregate sample-level state and differential-expression registers remain carried-forward evidence from an earlier extraction; they were not recalculated for R6 and are explicitly identified as supporting evidence.

`PAPER_CLAIM_AUDIT_R6.md/.json`, `PRE_SUBMISSION_REVIEW_R6.md` and `reviewer_requirements_matrix_R6.md` are internal audit records, not publication supplements.

## Interpretation limits

- Cramér’s V describes cluster association with study; it is not donor-level inference.
- Study association is not assigned a single biological or technical cause.
- UMAPs are for visualization only.
- The sample-level state and differential-expression values are supporting carry-forward registers, not newly reconstructed R6 results.
