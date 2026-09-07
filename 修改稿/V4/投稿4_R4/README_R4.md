# JBCB-1487R4 submission package

## Revision scope

- Journal: *Journal of Bioinformatics and Computational Biology*
- Article type: Critical Comment / Letter
- Manuscript: JBCB-1487R4
- Editor deadline: 3 October 2026
- Working branch: `codex/r4-reviewer-revision`
- Code repository: https://github.com/XIAOJIE0519/bias-in-single-cell/tree/codex/r4-reviewer-revision

## What changed in R4

1. Added a quantitative within-cell-type analysis across 10 pre-specified major populations in the controlled GSE173896 + GSE227691 subset.
2. Applied the same 15-neighbour Euclidean graph, Leiden resolution 0.6 and cell-weighted Cramér’s V procedure to unintegrated PCA, Harmony and scVI.
3. Reported medians, ranges and descriptive counts at V ≥ 0.30: 7/10 cell types after Harmony and 8/10 after scVI.
4. Rewrote the Abstract, Introduction, Results, Discussion and Conclusion in direct language and kept the technical-batch interpretation cautious.
5. Rebuilt Figure 1 with the multi-cell-type effect-size panel, square AM UMAPs, aligned composition matrices and consistent typography.
6. Retained only Table 1 and one consolidated main figure; no supplementary tables or figures are part of the submission package.

## Submission files

- `Manuscript_R4.docx` and `Manuscript_R4.pdf`
- `Manuscript_R4_highlighted.docx` and `Manuscript_R4_highlighted.pdf`
- `Response_to_Reviewers_R4.docx` and `Response_to_Reviewers_R4.pdf`
- `cover_letter_R4.docx` and `cover_letter_R4.pdf`
- `Response_and_Cover_Letter_R4.docx` and `Response_and_Cover_Letter_R4.pdf`
- `figures/Figure1_R4.pdf` (also SVG and 600-dpi PNG)

## Reproducibility outputs

The primary new register is `analysis/multicelltype_within_type_summary_R4.csv`. Supporting outputs are the cell-count register, controlled cell manifest, effect-size matrix, resolution register and metadata JSON. `analysis/run_multicelltype_within_type_r4.py` refits the controlled scVI model and reproduces the three-representation local analysis. The earlier AM scVI audit outputs remain in the same analysis directory. The global metric and aggregate sample-level state/DE registers are retained as traceable secondary evidence from the earlier analysis extraction; archived global latent matrices and a raw-count reconstruction are not included.

`PAPER_CLAIM_AUDIT_R4.md` and `.json` record the final numerical-fidelity audit, disclosed provenance limitations and file hashes. They are internal quality-control records, not supplementary publication files.

## Scope and interpretation guardrails

- Cramér’s V is a cell-weighted descriptive association; it is not donor-aware inference.
- V ≥ 0.30 is a descriptive counting threshold, not a significance cutoff.
- Study association is not labelled as a proven technical batch effect or validated biological subtype.
- UMAPs are visualization only.
- The five-study global values are registered diagnostics; archived global latent matrices are not available for a complete end-to-end rerun.
