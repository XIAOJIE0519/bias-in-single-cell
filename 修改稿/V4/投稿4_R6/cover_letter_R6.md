# Revision Cover Letter

27 September 2026

Dear Professor Wong,

Thank you for the opportunity to revise Manuscript JBCB-1487R6, entitled “Global study mixing does not rule out within-cell-type study-associated structure in public lung single-cell data.” We are grateful for the reviewer’s careful explanation of the experimental question and the exposition needed to make it clear.

We apologize that the R5 scVI analysis was fitted on the selected two-study subset. That fit did not test whether study-associated structure remained after integration of the complete five-study dataset. In R6, we fitted scVI to all five studies and then extracted the same two studies from its full-data latent representation. Harmony was also computed on the full five-study object; the manuscript and Figure 1 now state the order explicitly. We recalculated the ten-cell-type and alveolar-macrophage analyses from these representations.

We also rewrote the Results around three questions: whether global mixing improves, whether study association remains within cell types, and whether the same local pattern appears after scVI. The text now explains the meaning of Batch ASW, iLISI, Cramér’s V and pseudobulk before presenting their results. We removed Cell-type ASW, cLISI, graph connectivity and the descriptive Cramér’s V cutoff from the main narrative and figure. Figure 1 now shows the full-five integration and subsequent extraction workflow, and its legend states what each panel demonstrates.

The Letter retains one table and one consolidated figure, with no supplementary tables or figures. Sample-level state and differential-expression results remain supporting evidence; their provenance as registers carried forward from an earlier extraction is stated in the manuscript.

The revised manuscript, highlighted manuscript, point-by-point response and this cover letter are enclosed. The analysis scripts, full scVI latent matrix, result registers and cell manifests are available at https://github.com/XIAOJIE0519/bias-in-single-cell/tree/codex/r6-reviewer-revision. The large processed input object is not duplicated in the repository; its public GEO source series are listed in the manuscript.

We appreciate the reviewer’s direct guidance and hope the corrected analysis and clearer account of its meaning will allow the revised Letter to be reconsidered in the *Journal of Bioinformatics and Computational Biology*.

Sincerely,

The authors
