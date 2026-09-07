# Response to the Editor and Reviewer

**Journal:** Journal of Bioinformatics and Computational Biology  
**Manuscript No.:** JBCB-1487R4  
**Revised title:** *Global study mixing does not rule out within-cell-type study-associated structure in public lung single-cell data*

Dear Professor Wong and Reviewer,

Thank you for the careful and constructive assessment of our manuscript. We sincerely apologize that the previous revision still made the central point difficult to see and relied too heavily on terminology and a single alveolar-macrophage example. We agree that the evidence needed to be broadened and the presentation made much more direct.

We made a substantial but focused revision. The central question is now stated in plain language: **does better global study mixing imply that study-associated structure has disappeared within each cell type?** We added a quantitative analysis across 10 pre-specified major cell types in the controlled two-study subset, using the same local graph, clustering and Cramér’s V procedure for unintegrated PCA, Harmony and scVI. We rewrote the Abstract, Introduction, Results, Discussion and Conclusion around the direct answer. We also shortened the metric definitions, retained only one table and one consolidated figure, and kept all supplementary tables and figures out of the submission package.

The new multi-cell-type analysis shows that, at Leiden resolution 0.6, Cramér’s V was at least 0.30 in 7/10 selected cell types after Harmony and 8/10 after scVI. The median V values were 0.402 and 0.601, respectively. We use V ≥ 0.30 only as a descriptive counting threshold, not as an inferential cutoff. All cell-weighted results are explicitly labelled descriptive because cells are nested within samples and study remains confounded with biological and technical features.

## Point-by-point response

### R4.1. Clarify the central message and rewrite the Abstract

**Reviewer comment.** The manuscript is harder to follow than necessary because the central message is surrounded by terms such as “within-cell-type exchangeability,” “protocol-incompatibility stress test” and “representation-level association.” The Abstract should state the main finding directly and explain why it matters.

**Response.** We agree. We substantially simplified the language and changed the title to state the practical conclusion rather than foregrounding a method. The Abstract now begins with the global-versus-local question and immediately reports the new cross-cell-type analysis. It states that global study mixing can improve while study-associated structure remains within cell types, and it explains why this matters for cell-state and differential-expression analyses. “Exchangeability” is no longer used as the organizing term; where the concept is relevant, we describe the observable study association directly.

**Changes made.** Rewrote the title, Abstract, Introduction opening, Results opening, Discussion and Conclusion. Removed unnecessary conceptual labels and moved the central answer to the first paragraph of the Abstract and Discussion.

**Location.** Title; Abstract; Introduction; Discussion; Conclusion.

### R4.2. Repeat the local analysis across multiple cell types

**Reviewer comment.** The alveolar-macrophage analysis alone is too narrow. The authors should repeat the analysis across several major and biologically distinct cell types and report a quantitative summary, including how many retain substantial study association after Harmony and scVI.

**Response.** We agree and added the requested analysis. Before calculating effect sizes, we selected 10 major populations spanning immune, epithelial, stromal and endothelial compartments: alveolar macrophages, M2 macrophages, natural killer cells, CD4-positive alpha-beta T cells, classical monocytes, alveolar type II cells, alveolar type I cells, ciliated cells, fibroblasts and endothelial cells. Each selected population had at least 300 controlled cells and seven samples.

For every cell type, we used the same 15-neighbour Euclidean graph, Leiden resolution 0.6, igraph implementation, two iterations and cell-weighted Cramér’s V. We applied the procedure to unintegrated PCA, Harmony and a scVI latent representation fitted once to the controlled GSE173896 + GSE227691 subset. The results are quantitative rather than a collection of UMAPs. In unintegrated PCA, 9/10 cell types had V ≥ 0.30, with median V = 0.847 and range 0.088-0.965. After Harmony, 7/10 met the threshold, with median V = 0.402 and range 0.047-0.605. After scVI, 8/10 met it, with median V = 0.601 and range 0.060-0.831.

The pattern is heterogeneous. Endothelial cells had low V in all three representations, while alveolar type I cells had low V after both integrated representations. Alveolar type II cells, CD4-positive T cells, ciliated cells, classical monocytes, M2 macrophages and natural killer cells retained V ≥ 0.30 after both Harmony and scVI. Fibroblasts illustrate why the distribution matters: V was 0.292 after Harmony but 0.831 after scVI. We do not interpret these values as a ranking of the methods.

**Changes made.** Added a reproducible multi-cell-type analysis script, cell-count register, controlled cell manifest, primary summary, resolution register and metadata JSON. Added a quantitative cross-cell-type panel to Figure 1C and reported the ranges, medians and threshold counts in the Abstract, Results and Response.

**Location.** Results, “Study association persists across several cell types”; Methods, “Multi-cell-type local analysis”; Figure 1C and legend; `analysis/multicelltype_within_type_summary_R4.csv`; `analysis/multicelltype_within_type_metadata_R4.json`; `analysis/run_multicelltype_within_type_r4.py`.

### R4.3. Preserve the distinction between study association and technical batch effect

**Reviewer comment.** Even if study-associated structure appears across cell types, this would not prove that the residual structure is a technical batch effect. The conclusion should remain limited to what the analysis demonstrates.

**Response.** We agree completely. The revised manuscript consistently uses “study-associated structure,” “study association” and “study-enriched cluster.” We no longer describe the residual clusters as proven batch effects or biological subtypes. We state that the two controlled studies still differ in biological sampling and unmeasured protocol-linked features, so the analysis cannot identify a unique technical cause. We also explicitly state that Cramér’s V is a cell-weighted descriptive summary, not donor-aware inference, because cells are nested within samples.

The revised conclusion is deliberately narrower: global mixing and within-cell-type study association are different properties, and global diagnostics alone do not establish that a pooled dataset is suitable for within-cell-type analyses. The new multi-cell-type result strengthens the breadth of this observation without changing its causal interpretation.

**Changes made.** Replaced causal or method-failure language throughout; added the confounding and inference-unit limitations to the Abstract, Results, Methods, Discussion and Figure 1 legend.

**Location.** Abstract; Results, “Study association persists across several cell types” and “Sample-level consequences are secondary evidence”; Methods; Discussion; Conclusion; Figure 1 legend.

### R4.4. Explain the complementary scopes of the global and local analyses earlier

**Reviewer comment.** The five-study global analysis and the within-cell-type analysis answer different questions, but the manuscript makes the reader work too hard to understand their relationship.

**Response.** We agree and now state the distinction before presenting the results. The five-study register asks whether study labels appear more mixed in the global representation. The controlled local analysis asks whether study-associated structure remains after restricting the analysis to a biological cell type. The former is a global representation diagnostic; the latter is directly relevant to local clustering, cell-state analysis and within-type differential expression. We present them as complementary evidence, not as competing estimates or one continuous model fit.

**Changes made.** Reorganized the Introduction and Results so that the two scopes are defined before the numerical results. The controlled two-study analysis is the primary local evidence; the five-study analysis is labelled a broader diagnostic comparison.

**Location.** Introduction; Results, “Study design and analysis scope” and “Global study mixing improved under selected diagnostics”; Figure 1A-C; Methods.

### R4.5. Shorten the discussion of global metrics

**Reviewer comment.** The metric definitions currently occupy too much space. The important point is that the metrics assess particular representation properties and do not directly test whether study-associated structure has disappeared within each cell type.

**Response.** We shortened the metric discussion and retained only the information necessary to interpret the observed changes. The revised Results state that Batch ASW moved closer to zero and iLISI increased, while cell-type ASW and graph connectivity changed little and cLISI moved in the undesirable direction under the stated convention. The Methods give one concise definition for each measure and immediately state what it does not test. The Abstract no longer lists every metric.

**Changes made.** Replaced the former extended metric exposition with a short global-diagnostic paragraph and a direct interpretation matrix in Figure 1B. The matrix shows the information target, desirable direction, before-to-after values and plain-language call.

**Location.** Results, “Global study mixing improved under selected diagnostics”; Methods, “Global integration diagnostics”; Figure 1B and legend; Abstract.

### R4.6. Present scVI as a cross-method sensitivity analysis, not as a worse method

**Reviewer comment.** The scVI analysis is useful because it shows that the qualitative observation is not unique to Harmony, but it should not be presented as evidence that scVI performs worse.

**Response.** We agree. The revised manuscript reports scVI as a second representation and repeats the same local procedure. It does not rank Harmony and scVI. In the AM example, V was 0.420 for Harmony and 0.703 for scVI, but the partitions differ and V is descriptive. The broader cell-type analysis also shows heterogeneous method-specific changes, including low association for endothelial cells in both representations and a larger fibroblast association after scVI. The supported statement is that study-associated local structure can be detected under both representations, not that one method universally performs worse.

**Changes made.** Reframed the scVI analysis in the Abstract, Results, Methods, Discussion and Figure 1 legend; removed comparative language that could be read as method ranking.

**Location.** Results, “Study association persists across several cell types” and “Alveolar macrophages provide a detailed cross-method example”; Methods, “scVI and the AM sensitivity analysis”; Discussion; Figure 1C-F.

### R4.7. Keep pseudobulk and differential expression secondary

**Reviewer comment.** The sample-level pseudobulk and differential-expression results are potentially useful but should not be given more weight than the two-study design supports.

**Response.** We agree. These analyses are now explicitly secondary and appear after the multi-cell-type local result. We define η² as the between-study sum of squares of the 10 sample-level PC1 scores divided by their total sum of squares, and distinguish it from the separate Kruskal-Wallis test. We state that the 472 genes are study-associated sample-level differences, not proven technical batch effects. We also state which covariates were unavailable and therefore not modelled.

**Changes made.** Shortened the pseudobulk/DE section, moved it after the primary local result and strengthened the limitation language.

For transparency, we also clarified that the reported global metric register and the aggregate sample-level state/DE registers were carried forward from the earlier analysis extraction available for this revision. The archived global latent matrices and the raw-count reconstruction needed for a complete end-to-end rerun were not retained in the present package. These registers are therefore reported as secondary, traceable evidence rather than as newly recomputed primary results.

**Location.** Results, “Sample-level consequences are secondary evidence”; Methods, “Sample-level state and differential expression”; Discussion, “Limitations.”

### R4.8. Simplify the manuscript and improve the figure presentation

**Reviewer comment.** The manuscript should be easier to read, with less terminology and a figure that answers the central question quantitatively rather than mainly showing UMAPs.

**Response.** We agree. Figure 1 is now a single consolidated figure with six coordinated panels: study scope, global metric interpretation, the multi-cell-type effect-size summary, paired square AM UMAPs, AM cluster composition and AM resolution sensitivity. Panel C reports the three representations across all 10 selected cell types and marks the descriptive V = 0.30 line. UMAPs remain square, use a shared visual contract and are labelled as visualization only. The AM composition matrices mark study-enriched clusters without assigning subtype identity.

We kept Table 1 as the only retained table and did not include supplementary tables or supplementary figures in the submission package. The analysis CSV files, metadata JSON, cell manifests and scripts are provided for reproducibility rather than as supplementary publication material.

**Changes made.** Rebuilt Figure 1 as `figures/Figure1_R4.pdf/.svg/.png`, unified fonts and colors, and removed the previous multi-table/supplementary package.

**Location.** Figure 1 and legend; Table 1; analysis directory; submission package contents.

## Consolidated change list

- [x] Rewrote the Abstract and Conclusion around the direct global-versus-local answer.
- [x] Added the quantitative analysis across 10 major cell types using unintegrated PCA, Harmony and scVI.
- [x] Reported medians, ranges and the number of cell types with V ≥ 0.30 after Harmony and scVI.
- [x] Preserved the distinction between study association and proven technical batch effect.
- [x] Clarified the different scopes of the five-study global register and controlled two-study local analysis.
- [x] Shortened metric definitions and explicitly interpreted the discordant cLISI and cell-type ASW changes.
- [x] Kept scVI as a sensitivity representation rather than ranking methods.
- [x] Kept sample-level pseudobulk and differential expression secondary and stated the available covariates.
- [x] Retained only Table 1 and one consolidated Figure 1; no supplementary tables or figures are included.
- [x] Added reproducible scripts, registers, metadata and controlled cell manifests to the R4 code branch.

We are grateful for the reviewer’s criticism. We apologize again that the earlier revision did not make the central question sufficiently clear or test the breadth of the observation. The revised Letter is shorter in language, broader in quantitative evidence and more cautious in interpretation.

Sincerely,  
The authors
