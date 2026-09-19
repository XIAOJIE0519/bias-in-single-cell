# Response to the Editor and Reviewer

**Journal:** Journal of Bioinformatics and Computational Biology  
**Manuscript No.:** JBCB-1487R5  
**Revised title:** *Global study mixing does not rule out within-cell-type study-associated structure in public lung single-cell data*

Dear Professor Wong and Reviewer,

Thank you for the careful assessment of our manuscript. We agree that the remaining issue is presentation rather than a need for additional analyses. We therefore made a focused text revision that keeps the existing evidence, figure and table, but presents the argument in the order requested: global mixing, controlled local analysis, cross-method confirmation and practical implication. We did not add analyses, supplementary tables, supplementary figures or a supplementary data package.

The main changes are:

- removed numerical metrics and results from the Abstract;
- added an explicit workflow and qualitative punchline to the Introduction;
- stated why the five-study dataset establishes the global setting and why the controlled two-study subset addresses the local question;
- explained scVI directly as a test of whether the observation is specific to Harmony;
- reduced repeated qualifications about causality, representation differences and inference units, while retaining the necessary limitation once; and
- made the 10-cell-type local analysis the central evidence, with pseudobulk and differential expression presented as supporting evidence.

## Point-by-point response

### R5.1. Rewrite the Abstract in plain language

**Reviewer comment.** The Abstract introduces Batch ASW, iLISI, Cramér’s V and η² before explaining why they matter. It should state the problem, analysis strategy, main result and implication without numerical results.

**Response.** We agree. The Abstract now begins with the practical problem: global study-label mixing is often used to judge integrated single-cell data, whereas downstream analyses are performed within cell types. It then describes the two-stage analysis, states that study-associated structure remains across multiple cell types under both Harmony and scVI, and ends with the implication for downstream analysis. We removed all metric names and numerical results from the Abstract.

**Changes made.** Replaced the previous quantitative Abstract with a five-sentence problem-to-implication summary.

**Location.** Abstract.

### R5.2. Give the Introduction an explicit roadmap and punchline

**Reviewer comment.** The Introduction contains the right question but does not explain, in order, what the authors do, what they find and what the finding means.

**Response.** We rewrote the final Introduction paragraph as an explicit workflow. It now states that the five-study dataset first establishes the global-mixing setting, that the controlled two-study subset is then analyzed within individual cell types, and that scVI is used to test whether the observation is specific to Harmony. The paragraph then summarizes the qualitative result and ends with the direct implication that improved global mixing does not establish the absence of study-associated local structure.

**Changes made.** Added the workflow and qualitative result before the Results section; removed numerical details from the Introduction.

**Location.** Introduction, final paragraph.

### R5.3. Explain the logic of the five-study and two-study datasets

**Reviewer comment.** The five-study analysis establishes the global-mixing setting, whereas the controlled two-study subset examines the local question. The manuscript should explain this experimental logic directly.

**Response.** We agree and now state this logic before presenting the results. The five-study dataset is used first to establish the situation in which global diagnostics indicate improved study mixing. We then restrict the primary local analysis to GSE173896 and GSE227691, two scRNA-seq studies without the enrichment or single-nucleus contrasts represented by the other datasets. The remaining studies provide diagnostic context and are not treated as interchangeable control cohorts. This sequence is now repeated in the Introduction and the opening Results subsection.

**Changes made.** Rewrote the Introduction workflow and the “Study design and analysis scope” paragraph; changed the transition after the global diagnostics to lead directly into the within-cell-type analysis.

**Location.** Introduction; Results, “Study design and analysis scope” and “Global study mixing improved under selected diagnostics”; Table 1.

### R5.4. Explain the purpose of the scVI analysis directly

**Reviewer comment.** scVI was included to test whether the residual within-cell-type association is peculiar to Harmony. The manuscript should state this directly and should not let the method-ranking qualification dominate the presentation.

**Response.** We adopted this framing. The Results now state that scVI was included to test whether the local association was specific to Harmony, followed immediately by the result that the same procedure detected study-associated structure under scVI. We retain one concise clarification that Cramér’s V values are descriptive because the two representations generate different partitions. The cross-method persistence, rather than the numerical difference between the methods, is presented as the relevant result.

**Changes made.** Replaced the former representation-first wording with a direct purpose-result statement and retained only one method-comparison qualification.

**Location.** Results, “Alveolar macrophages provide a detailed cross-method example”; Methods, “scVI and the AM sensitivity analysis”; Figure 1C-F and legend.

### R5.5. Reduce repeated qualifications about technical batch effects

**Reviewer comment.** The distinction between study association and technical batch effect is correct but repeated so often that it obscures the paper’s point. The paper should state the observation directly and qualify it once where necessary.

**Response.** We agree. The revised manuscript states the observation first: global diagnostics indicate improved study mixing, while local structure remains associated with study across multiple cell types. The causal qualification is now consolidated in the Discussion and Limitations: the controlled studies differ in biological, sampling and protocol-linked features, so the analysis does not separate their individual contributions. We removed repeated statements about what the analysis does not prove from the Results and Methods while retaining the inference boundary needed for a Critical Comments article.

**Changes made.** Shortened the local Results qualification, replaced the defensive Discussion paragraph with a direct observational interpretation, and retained one provenance and limitation statement.

**Location.** Results, “Study association persists across several cell types” and “Sample-level analysis provides complementary evidence”; Discussion; Limitations.

### R5.6. Make the ten-cell-type analysis the central evidence

**Reviewer comment.** The ten-cell-type analysis is the strongest part of the revision. The paper should make the sequence global mixing, residual local association, cross-cell-type persistence and cross-method persistence unmistakable.

**Response.** We made this sequence the organizing structure of the Introduction, Results and Discussion. The multi-cell-type analysis now follows immediately after the global diagnostic setting and precedes the detailed alveolar-macrophage example. The quantitative distribution across cell types is retained as the central result; the AM panels provide a detailed illustration rather than the main evidence.

**Changes made.** Reordered and shortened the transitions around the existing results without changing the analysis or Figure 1 panel structure.

**Location.** Introduction; Results, “Global study mixing improved under selected diagnostics” and “Study association persists across several cell types”; Figure 1C.

### R5.7. Keep the Cramér’s V threshold descriptive

**Reviewer comment.** The V ≥ 0.30 threshold should not become the story. The important finding is the distribution of local study association across cell types and representations.

**Response.** We agree. The threshold is now described once as a descriptive summary, and the surrounding text emphasizes the distribution across cell types. The 7/10 and 8/10 counts remain because they summarize the breadth of the observation, but they are not presented as an inferential test.

**Changes made.** Shortened the threshold explanation in the Results and Methods and made the distribution the topic of the following paragraph.

**Location.** Results, “Study association persists across several cell types”; Methods, “Multi-cell-type local analysis”; Figure 1C.

### R5.8. Keep pseudobulk and differential expression as supporting evidence

**Reviewer comment.** The sample-level analyses are useful for showing consequences but should remain secondary to the ten-cell-type local analysis.

**Response.** We retained the pseudobulk and differential-expression analyses after the multi-cell-type result and now describe them explicitly as supporting evidence for why local study association matters downstream. The main claim is carried by the cross-cell-type local analysis; the sample-level results illustrate a possible consequence without creating a second storyline.

**Changes made.** Shortened the sample-level transition and removed repeated methodological qualifications from this section. The numerical results and sample-level unit remain unchanged.

**Location.** Results, “Sample-level analysis provides complementary evidence”; Methods, “Sample-level state and differential expression”; Discussion.

### R5.9. Shorten the paper and retain no supplementary package

**Reviewer comment.** The paper should read as a short Critical Comments article. The readability problem should not be solved by moving material into supplementary data, and no supplementary tables or figures should be added.

**Response.** We followed this instruction. We made text-only microedits, removed repeated explanations and metric detail, retained one table and one consolidated Figure 1, and did not add supplementary tables, figures or analyses. The manuscript remains organized as a short Letter around one observation rather than as a methodological report.

**Changes made.** No new analysis or publication supplement was added; the existing table, figure and analysis registers were retained.

**Location.** Entire manuscript; Table 1; Figure 1; submission package contents.

### R5.10. Clarify the provenance and reproducibility of the historical registers

**Reviewer comment.** The global latent matrices were not retained, and the global metrics and aggregate sample-level registers were carried forward from earlier extractions. This must be stated plainly and distinguished from analyses represented in the current package.

**Response.** We agree and have made the provenance explicit. The manuscript now states that the historical global calculation cannot be rerun end to end because the archived latent matrices are unavailable. It identifies the retained cell-ID manifest, hash and metric register as traceability records, not as a substitute for the missing latent matrices. It also states that the aggregate sample-level state and differential-expression registers were carried forward from an earlier extraction and were not reconstructed from raw counts in this R5 package. The current package keeps these historical registers separate from the scripts, metadata and registers for the central multi-cell-type local analysis.

**Changes made.** Rewrote the provenance paragraph in Methods, updated the sample-level Methods statement and expanded the Limitations paragraph by one sentence. No historical value was recalculated or relabelled as a new result.

**Location.** Methods, “Global integration diagnostics” and “Sample-level state and differential expression”; Discussion, “Limitations”; `PAPER_CLAIM_AUDIT_R5.json`.

We are grateful for the reviewer’s direct guidance. The revised Letter now presents one clear argument: global diagnostics can indicate improved study mixing while local study-associated structure remains across cell types and under more than one integration method.

Sincerely,  
The authors
