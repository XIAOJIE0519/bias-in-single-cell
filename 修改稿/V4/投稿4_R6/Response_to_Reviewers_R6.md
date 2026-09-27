# Response to the Editor and Reviewer

**Journal:** *Journal of Bioinformatics and Computational Biology*  
**Manuscript No.:** JBCB-1487R6  
**Revised title:** *Global study mixing does not rule out within-cell-type study-associated structure in public lung single-cell data*

Dear Professor Wong and Reviewer,

Thank you for the detailed review and for making clear that the remaining issue was substantive, not cosmetic. We rechecked the analysis workflow and found that the reviewer was right to question it. Harmony had been calculated on the complete five-study object, with the two studies extracted afterward. However, in R5 we fitted scVI only to the selected two-study subset. That analysis did not test whether study-associated structure remained after integration of all five studies, as our stated question required. Our description obscured this mismatch, and we apologize for both the analytical error and the lack of clarity. We have now fitted one scVI model to all five studies, extracted the same two studies from that full-data latent representation, and rerun the ten-cell-type and alveolar-macrophage analyses. This is the essential substantive correction in R6.

We also rewrote the Results around the sequence requested: global mixing, within-cell-type association, and a parallel test with scVI. The text and figure now explain what the measurements show before presenting their values. We retained one table and one consolidated figure and added no supplementary publication material.

## Point-by-point response

### R6.1. Integrate all five studies before extracting the two-study comparison

**Reviewer comment.** Harmony or scVI must be applied to the complete five-study dataset, with the two relevant studies extracted only afterward. A separate two-study scVI fit addresses a different question.

**Response.** We agree. We verified the source object and corrected the scVI workflow. Harmony uses the full five-study representation; for scVI, we fitted one model to the counts from all five studies and only then extracted GSE173896 and GSE227691. We reran the within-cell-type results and the alveolar-macrophage example from these embeddings. We are sorry that R5 presented the two methods as parallel tests when its scVI fit did not follow the required design.

**Changes made.** Replaced the subset-only scVI analysis with the full-five-study fit; added an ordered cell-ID check, saved the full latent representation and regenerated the local result registers. Figure 1A and Methods now state that selection occurs after integration.

**Location.** Results, “Study design and analysis scope”; Methods, “Data processing and study assignment” and “scVI and the AM sensitivity analysis”; Figure 1A; analysis script and metadata.

### R6.2. Organize the argument around the three scientific questions

**Reviewer comment.** The Results should ask whether full-data integration improves global mixing, whether local study association remains within cell types, and whether this pattern is specific to Harmony.

**Response.** We followed this sequence. The Results now answer each question in a separate subsection and state the qualitative finding before moving to the next analysis. The ten-cell-type result carries the central claim; the alveolar-macrophage and sample-level analyses are supporting examples.

**Changes made.** Rewrote the Results headings and transitions and aligned the Abstract, Introduction, Discussion and Conclusion with the same argument.

**Location.** Abstract; Introduction; all three principal Results subsections; Discussion; Conclusion.

### R6.3. Explain global metrics through the question they answer

**Reviewer comment.** Define the intuition behind Batch ASW and iLISI before interpreting their values.

**Response.** We now explain that the study-label silhouette asks whether cells are closer to cells from the same study or from other studies, while iLISI summarizes the effective number of study labels among nearby cells. We recalculated both measures from the full-data PCA and Harmony embeddings using the retained 30,000-cell register. The values in R6 therefore replace the prior values: Batch ASW was near zero before and after Harmony (0.037 and −0.027), while median iLISI increased from 1.000 to 2.128. The former indicates little separation into study-specific global clusters by that measure; the latter indicates greater study-label diversity among nearby cells, though not complete mixing across all five studies.

**Changes made.** Replaced the previous values with the reproducible recalculation and revised the interpretation in the text and Figure 1B.

**Location.** Results, “Does Harmony improve overall mixing across studies?”; Methods, “Global integration diagnostics”; Figure 1B; `analysis/global_integration_metrics_R6.csv` and its cell manifest.

### R6.4. Explain local cluster composition before introducing Cramér’s V

**Reviewer comment.** The reader should first understand whether clusters contain cells from both studies similarly or are dominated by one study; Cramér’s V should then summarize that pattern.

**Response.** We now introduce the biological question first and describe Cramér’s V as a summary of how strongly cluster membership informs study of origin. Across the ten prespecified cell types, the median V was 0.402 (range, 0.047–0.605) after Harmony and 0.623 (0.059–0.831) after scVI. We emphasize the variation across cell types and do not treat these values as a direct ranking of methods, whose cluster partitions differ.

**Changes made.** Rewrote the local Results and Methods to lead with cluster composition and report the full distribution without a threshold.

**Location.** Results, “Does global mixing remove study association within cell types?” and “Does the same pattern appear after scVI integration?”; Methods, “Multi-cell-type local analysis”; Figure 1C.

### R6.5. Remove metrics and cutoffs that do not serve the argument

**Reviewer comment.** Cell-type ASW, cLISI and graph connectivity are not explained as necessary to the claim; the V ≥ 0.30 tally should not be the headline.

**Response.** We agree. We removed those three metrics from the main narrative and Figure 1. We also removed the V cutoff and show all ten cell-type results, so the reader can see the distribution rather than an arbitrary threshold count.

**Changes made.** Deleted the metric list and threshold tally; retained only the global study-mixing diagnostics and local cluster-study association needed for the stated question.

**Location.** Results and Figure 1B-C.

### R6.6. State why scVI is included and keep its implementation details proportionate

**Reviewer comment.** Explain scVI as a test of whether the phenomenon is specific to Harmony; avoid giving implementation details more emphasis than the scientific purpose.

**Response.** We now state this purpose before describing the model. The Methods retain the parameters needed to identify the full-data fit, while the analysis script and metadata provide the complete settings and provenance.

**Changes made.** Simplified the prose and explicitly state that the same full-data scVI latent representation was used for all ten cell types and the alveolar-macrophage example, without refitting on the two-study subset.

**Location.** Results, “Does the same pattern appear after scVI integration?”; Methods, “scVI and the AM sensitivity analysis.”

### R6.7. Introduce the sample-level analysis and explain its supporting role

**Reviewer comment.** Explain why sample-level analysis was performed, define pseudobulk, and interpret η² and the gene-level results in context.

**Response.** We now state that this analysis asks whether study differences are also visible when samples, rather than cells, are the units of observation. We define pseudobulk as combining expression within each sample into one profile and clarify that η² refers only to variation among the ten sample-level principal-component scores. We retain this as supporting evidence, not as a second central claim.

**Changes made.** Rewrote the transition and interpretation. The η², Kruskal–Wallis and differential-expression registers were carried forward from an earlier extraction and were not recalculated in R6; this provenance is stated explicitly in Methods and Limitations.

**Location.** Results, “Is study association also visible when samples are the unit?”; Methods, “Sample-level state and differential expression”; Limitations.

### R6.8. Make Figure 1 explain the conclusion of each panel

**Reviewer comment.** The figure should make the full-five-study workflow, global improvement, residual local association, alveolar-macrophage example and resolution sensitivity unmistakable.

**Response.** We redesigned the figure around that sequence. Panel A shows integration of all five studies followed by extraction of the two-study comparison. Panel B gives the global metrics with plain-language interpretation. Panel C shows the complete ten-cell-type distribution. Panels D-E provide the alveolar-macrophage example and cluster composition, and panel F shows that the result is not confined to one tested resolution. The caption states what each set of panels demonstrates.

**Changes made.** Rebuilt Figure 1 and revised its caption; removed the arbitrary Cramér’s V threshold annotation.

**Location.** Figure 1 and its caption.

### R6.9. Use direct language and state the causal limitation once

**Reviewer comment.** Remove jargon that does not clarify the science and clearly distinguish study association from its possible causes.

**Response.** We replaced terms such as “controlled subset,” “diagnostic register” and “cross-method persistence” with direct descriptions of the studies and analyses. The Discussion now states plainly that the observed association is not proof of a technical batch effect because the studies also differ in biological, sampling and protocol-linked features. The remaining Limitations section gives the relevant data scope and unavailable covariates without repeating that causal qualification.

**Changes made.** Simplified wording throughout and consolidated the causal caveat.

**Location.** Introduction; Results; Discussion; Limitations.

### R6.10. Keep the submission a concise Letter and distinguish new from carried-forward evidence

**Reviewer comment.** The paper should be a clear, economical Critical Comment rather than a computational report, with no attempt to move the burden into supplementary material.

**Response.** We retained one table and one consolidated figure, added no supplementary tables or figures, and kept the ten-cell-type result central. We also distinguish the analyses rerun for R6 from the sample-level state and differential-expression registers carried forward from an earlier extraction. The latter are explicitly secondary and are not represented as newly recalculated.

**Changes made.** Removed unnecessary metric reporting and repeated qualifications; retained only the material needed to explain the question, analysis, results and limitation.

**Location.** Entire manuscript; Table 1; Figure 1; Methods and Limitations; R6 analysis package.

We appreciate the reviewer’s frank guidance. We apologize that the previous scVI workflow did not match the question the manuscript claimed to answer. The R6 analysis now follows the full-five-study design, and the revised Letter explains the resulting evidence and its limits directly.

Sincerely,  
The authors
