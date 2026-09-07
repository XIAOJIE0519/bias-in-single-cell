# Revision Cover Letter

7 September 2026

Dear Professor Wong,

Thank you for the opportunity to revise Manuscript JBCB-1487R4, entitled “Global study mixing does not rule out within-cell-type study-associated structure in public lung single-cell data.” We are grateful to the reviewer for identifying the main weakness of the previous version. We sincerely apologize that the central message was obscured by unnecessary terminology and that the evidence was too concentrated on alveolar macrophages.

We have completed a focused major revision. The principal new analysis repeats the same local graph-and-clustering procedure across 10 pre-specified major cell types in the controlled GSE173896 + GSE227691 subset, comparing unintegrated PCA, Harmony and scVI. Study-associated local structure at Cramér’s V ≥ 0.30 was retained in 7/10 populations after Harmony and 8/10 after scVI. We report the distribution, medians and ranges rather than relying on a series of UMAPs. The revised Letter now states the central conclusion directly: global study mixing can improve while study-associated structure remains within cell types, so global integration metrics alone do not establish suitability for within-cell-type state or differential-expression analyses.

We also:

- rewrote and shortened the Abstract and simplified the manuscript throughout;
- clarified the complementary scopes of the five-study global diagnostics and the controlled two-study local analysis;
- kept the distinction between observed study association and a proven technical batch effect;
- presented scVI as a cross-method sensitivity analysis rather than a method ranking;
- kept the sample-level pseudobulk and differential-expression results secondary and clarified the confounding and unavailable covariates;
- rebuilt Figure 1 with a quantitative multi-cell-type panel, square AM UMAPs, unified typography and a direct metric-interpretation panel; and
- retained only Table 1 and one consolidated figure, with no supplementary tables or supplementary figures in the submission package.

The revised manuscript, highlighted manuscript, point-by-point response and this cover letter are enclosed. The analysis scripts, result registers and cell manifests are available at https://github.com/XIAOJIE0519/bias-in-single-cell/tree/codex/r4-reviewer-revision.

We appreciate the reviewer’s detailed guidance and apologize again for the shortcomings of the earlier revision. We believe the revised Letter is now clearer, more quantitative across cell types and appropriately cautious about what the data can establish. We hope it will be suitable for reconsideration in the *Journal of Bioinformatics and Computational Biology*.

Sincerely,

The authors
