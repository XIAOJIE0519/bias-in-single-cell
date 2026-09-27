# R6 Figure 1 contract

Core conclusion: the full-data Harmony embedding has greater study-label diversity among nearby cells, but study-associated structure remains detectable within several cell types after selecting the same two studies from each full-data embedding.

Panel map:

- A: five studies are integrated together with Harmony and scVI; only afterward are GSE173896 and GSE227691 extracted for local tests.
- B: Batch ASW and iLISI answer, in plain language, whether global neighborhoods separate or mix study labels; the current values show increased local label diversity, not complete mixing.
- C: complete Cramér’s V distribution across ten prespecified cell types for unintegrated PCA, full-data Harmony and full-data scVI; no cutoff line.
- D: square UMAPs for the alveolar-macrophage cells extracted from the full-data Harmony and scVI embeddings.
- E: study composition of the local alveolar-macrophage clusters; study-dominated clusters show the association of interest.
- F: the same local association across the tested Leiden resolutions.

Figure outputs: editable SVG, vector PDF and 600-dpi PNG, generated with `E:\python.exe` and a shared typography/color contract.

Evidence limit: UMAP is a display only. Cramér’s V is descriptive, not donor-aware inference or evidence of a specific cause. Pseudobulk remains in the text as supporting sample-level evidence.
