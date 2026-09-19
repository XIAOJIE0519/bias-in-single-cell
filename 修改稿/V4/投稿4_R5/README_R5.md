# JBCB-1487R5 submission package

## Revision scope

- Journal: *Journal of Bioinformatics and Computational Biology*
- Article type: Critical Comment / Letter
- Manuscript: JBCB-1487R5
- Editor deadline: 12 October 2026
- Working branch: `codex/r5-reviewer-revision`
- Code repository: https://github.com/XIAOJIE0519/bias-in-single-cell/tree/codex/r5-reviewer-revision

## What changed in R5

1. Rewrote the Abstract without metric names or numerical results, following the requested problem-to-implication order.
2. Added an explicit Introduction workflow: five-study global diagnostic, controlled two-study local analysis and scVI cross-method test.
3. Made the existing 10-cell-type analysis the central evidence and kept the AM and sample-level analyses in supporting roles.
4. Reduced repeated qualifications while retaining the necessary causal and provenance boundaries.
5. Retained Figure 1, Table 1 and the existing analysis registers without adding new experiments or supplementary publication material.

## Submission files

- `Manuscript_R5.docx` and `Manuscript_R5.pdf`
- `Manuscript_R5_highlighted.docx` and `Manuscript_R5_highlighted.pdf`
- `Response_to_Reviewers_R5.docx` and `Response_to_Reviewers_R5.pdf`
- `cover_letter_R5.docx` and `cover_letter_R5.pdf`
- `Response_and_Cover_Letter_R5.docx` and `Response_and_Cover_Letter_R5.pdf`
- `figures/Figure1_R5.pdf` (also SVG and 600-dpi PNG)

## Reproducibility outputs

The central local-analysis register is `analysis/multicelltype_within_type_summary_R4.csv`. Supporting outputs are the cell-count register, controlled cell manifest, effect-size matrix, resolution register and metadata JSON. `analysis/run_multicelltype_within_type_r4.py` refits the controlled scVI model and reproduces the three-representation local analysis. The earlier AM scVI audit outputs remain in the same analysis directory. The global metric and aggregate sample-level state/DE registers are identified as historical extraction results; archived global latent matrices and a raw-count reconstruction are not included.

`PAPER_CLAIM_AUDIT_R5.md` and `.json` record the final numerical-fidelity audit, disclosed provenance limitations and file hashes. They are internal quality-control records, not supplementary publication files.

## Scope and interpretation guardrails

- Cramér’s V is a cell-weighted descriptive association; it is not donor-aware inference.
- V ≥ 0.30 is a descriptive counting threshold, not a significance cutoff.
- Study association is not labelled as a proven technical batch effect or validated biological subtype.
- UMAPs are visualization only.
- The five-study global values are historical registered diagnostics; archived global latent matrices are not available for a complete end-to-end rerun.
