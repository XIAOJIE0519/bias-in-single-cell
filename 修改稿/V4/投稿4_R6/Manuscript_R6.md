# Global study mixing does not rule out within-cell-type study-associated structure in public lung single-cell data

**Manuscript No.: JBCB-1487R6**  
Zhichao Jiang², Ximing Wang³, Shanjie Luan¹,*

¹ Shandong University, School of Basic Medical Sciences, 44 Wenhua Xi Road, Jinan 250012, Shandong, China  
² School of Information Science and Engineering, Chenggong Campus of Yunnan University, South Outer Ring Road, East University Town, Chenggong District, Kunming 650500, Yunnan, China  
³ South China University of Technology, School of Biomedical Science and Engineering, No. 777 East Xingye Avenue, Panyu District, Guangzhou 511442, Guangdong, China

*Correspondence: Luan20050519@163.com; Tel.: +86 14706399924

## Abstract

Public single-cell RNA sequencing (scRNA-seq) datasets are often combined across studies, and integration is commonly judged by whether study labels mix across the whole dataset. We asked whether that global pattern also holds within individual cell types. We applied Harmony and single-cell variational inference (scVI) to five public lung studies, then selected the same two chronic obstructive pulmonary disease (COPD) scRNA-seq studies from each full-data embedding and rebuilt local cell neighborhoods for ten cell types. Study-label diversity among global neighbors increased, but several cell types still formed clusters with unequal contributions from the two studies under both methods. This pattern was visible in alveolar macrophages and persisted across clustering resolutions. Global mixing therefore does not show that study-associated structure has disappeared from the cell types used for downstream analyses.

**Keywords:** single-cell RNA sequencing; public controls; study heterogeneity; integration diagnostics; within-cell-type structure; sample-level analysis

## Introduction

Public single-cell RNA-sequencing data are frequently pooled for disease comparison, atlas construction and cell-state discovery [1-4]. A label such as healthy or control does not ensure that samples measured the same biological population. Tissue source, handling, enrichment, sorting, molecular modality and sequencing workflow can differ between studies.

The practical question is simple: **if study labels mix better globally after integration, does study-associated structure also disappear within each cell type?** This matters because cell-state clustering and differential expression are usually performed after restricting the data to a biological population. A global representation can therefore look well mixed while still carrying study-associated structure in a local analysis.

We integrated all five studies together with Harmony and scVI. For each method, we first asked whether cells from different studies were more mixed across the full dataset. We then took cells from GSE173896 and GSE227691 out of those same full-data embeddings and examined them within ten cell types. These two studies share COPD context and scRNA-seq modality; the other studies include enriched fractions or single-nucleus data. This design asks whether integration of the complete dataset removes study-associated structure from individual cell types, rather than whether the two selected studies can be integrated when analyzed alone. Study-label diversity among global neighborhoods increased, but local clusters remained associated with study in several cell types under both methods.

## Results

### Study design and analysis scope

After quality control, the dataset contained 120,287 cells from 28 samples and five studies (Table 1). Harmony was applied to all five studies together. We also fitted scVI to the counts from all five studies. Only after each full-data embedding had been generated did we select GSE173896 and GSE227691 for the within-cell-type analysis. Together, these studies contributed 40,482 cells from 10 samples and share COPD context and single-cell RNA-sequencing modality. GSE132771 used lineage-negative or collagen-cell enrichment, GSE159354 included flow-sorted fractions and GSE171524 consisted of frozen rapid-autopsy single-nucleus data. These three studies remained part of both full-data integrations but were not included in the local comparison.

**Table 1. Studies included in the analysis.** Cell counts are after quality control. All five studies were included in both full-data integrations. The two COPD single-cell RNA-sequencing studies were selected afterward for the within-cell-type comparison.

| Study | Samples | Cells after QC | Disease context | Data type | Role in local analysis |
|---|---:|---:|---|---|---|
| GSE173896 | 6 | 25,061 | COPD | scRNA-seq | Primary comparison |
| GSE227691 | 4 | 15,421 | COPD | scRNA-seq | Primary comparison |
| GSE132771 | 6 | 34,383 | Scleroderma/idiopathic pulmonary fibrosis | Enriched single-cell RNA-seq | Full integration only |
| GSE159354 | 5 | 13,289 | Scleroderma/idiopathic pulmonary fibrosis | Sorted single-cell RNA-seq | Full integration only |
| GSE171524 | 7 | 32,133 | COVID-19 | Autopsy single-nucleus RNA-seq | Full integration only |

### Does Harmony improve overall mixing across studies?

We first asked whether cells tended to be closer to cells from the same study or from different studies across the complete dataset, and how many study labels appeared among nearby cells. In the fixed 30,000-cell register, the study-label average silhouette width (Batch ASW) was close to zero before and after Harmony (0.037 and −0.027), indicating little separation into study-specific global clusters by this measure. iLISI summarizes the effective number of study labels among a cell’s 90 nearest neighbors; its median increased from 1.000 to 2.128 after Harmony. Thus, nearby cells represented more studies after integration, although neighborhoods were not evenly drawn from all five studies. These are global summaries and do not establish whether study remains associated with clusters inside a particular cell type (Figure 1B).

### Does global mixing remove study association within cell types?

We next extracted the two studies from the full five-study Harmony embedding and examined ten prespecified cell types (30,433 cells in total). Within each type, we asked whether local clusters contained cells from both studies in similar proportions or whether some clusters were dominated by one study. Cramér’s V summarizes the strength of this cluster-study association: higher values indicate that knowing a cell’s cluster gives more information about its study of origin. Across the ten types, Harmony’s median V was 0.402 (range, 0.047–0.605), with the strength varying across populations. We used the same local graph and clustering procedure for unintegrated principal component analysis (PCA), Harmony and scVI (Figure 1C). The full distribution is shown without an arbitrary cutoff.

### Does the same pattern appear after scVI integration?

To test whether the observation was specific to Harmony, we fitted scVI to the full five-study dataset and then extracted the same two studies from that embedding. Across the ten types, scVI’s median V was 0.623 (range, 0.059–0.831), again with substantial variation between populations (Figure 1C). These values are descriptive, not a direct ranking of methods, because Harmony and scVI produce different cluster partitions. The finding is that cluster-study association remained detectable after either full-data integration.

Alveolar macrophages (AM) provide a concrete example. Among 1,346 cells from the ten selected samples, several local clusters were dominated by one study (Figure 1D-E). Cramér’s V was 0.420 after Harmony and 0.755 after scVI; these values summarize unequal study composition of the clusters, not a ranking of the methods. The association remained when we changed the Leiden resolution from 0.3 to 1.0 (Figure 1F). Uniform Manifold Approximation and Projection (UMAP) displays the cells; cluster composition and Cramér’s V summarize their study association.

### Is study association also visible when samples are the unit?

The main analysis compares clusters within cell types. We also asked whether study differences were visible when each sample, rather than each cell, was the unit of analysis. To do this, we combined expression measurements from alveolar macrophages within each sample into one profile, a procedure called pseudobulk aggregation. Across the ten sample profiles, study accounted for 96.6% of the variation in their first principal-component scores (η² = 0.966), and a rank-based test also detected a difference between studies (Kruskal-Wallis P = 0.0105). Here, η² describes variation among those ten sample-level scores; it does not mean that 96.6% of every gene difference is technical. The sample-level differential-expression analysis identified 472 of 8,056 tested genes at a false-discovery rate (FDR) < 0.05 and absolute log2 fold change ≥ 0.5. These results illustrate why residual study structure may matter downstream, but remain supporting rather than central evidence.

**Figure 1. Global study-label diversity improves after Harmony, while cluster-study association remains locally.** (A) Harmony and scVI were each applied to all five studies before the same two studies were extracted for within-cell-type analysis. The global diagnostic uses the full-data Harmony embedding; local tests use the matching full-data embeddings. (B) In the fixed 30,000-cell register, study-label silhouette scores were near zero before and after Harmony (0.037 and −0.027), while median iLISI increased from 1.000 to 2.128 effective study labels among 90 nearby cells. This indicates greater local study-label diversity, not complete mixing. (C) Across ten cell types, cluster membership remained associated with study in unintegrated PCA and both full-data integrated embeddings; points show the complete distribution, without a cutoff. Cell-type labels are abbreviated: AM, alveolar macrophages; M2, M2 macrophages; NK, natural killer cells; CD4 T, CD4-positive alpha-beta T cells; AT1/AT2, alveolar type I/II cells. (D-E) In AM, the UMAPs and cluster composition show the same local pattern: some clusters are dominated by one study. UMAP is for display; cluster composition and Cramér’s V describe the association. (F) The association persists across tested Leiden resolutions; because the methods yield different clusters, V is descriptive rather than a method ranking.

## Methods

### Data processing and study assignment

The public Gene Expression Omnibus (GEO) datasets are listed in Table 1. The processed object contained 120,287 cells and 30,929 genes. Study, sample and cell-type labels were taken from the object metadata. PCA and Harmony were calculated using the complete five-study object, and scVI was fitted to its counts. The local comparison used GSE173896 and GSE227691, selected from the full-data representations only after integration. These two studies share COPD context and scRNA-seq modality; the other three differ in disease context, enrichment or assay and were retained to define the full-data integration setting, not the local comparison. Age, sex, smoking, tissue region and chemistry metadata were not available in the retained object and were not included as covariates.

### Global integration diagnostics

The global study-mixing calculation used a fixed, study-stratified register of 30,000 cells sampled with seed 42, with at least 200 cells from every study. Batch ASW is the silhouette score based on study labels: it asks whether cells are closer to cells from their own study than to cells from other studies, and values near zero indicate little separation into study-specific clusters. For iLISI, we identified each cell’s 90 nearest neighbors, weighted them by distance and calculated the inverse-Simpson index of their study labels; the median is the effective number of studies represented nearby. iLISI therefore summarizes local study-label diversity, while neither measure tests association within an individual cell type. We recomputed both measures from the full-data PCA and Harmony embeddings using the retained cell-ID register.

### Multi-cell-type local analysis

The multi-cell-type analysis used the two-study local set and 10 populations selected before calculating Cramér’s V: alveolar macrophages, M2 macrophages, natural killer cells, CD4-positive alpha-beta T cells, classical monocytes, alveolar type II cells, alveolar type I cells, ciliated cells, fibroblasts and endothelial cells. Each population had at least 300 cells across the two studies and was present in at least seven samples. Together, these populations cover immune, epithelial, stromal and endothelial cells.

For each selected population, we extracted its cells from the full-data PCA, Harmony and scVI embeddings. We rebuilt a Euclidean graph with 15 neighbors and ran Leiden clustering with the igraph implementation, `random_state = 0`, two iterations and resolution 0.6. We then compared the study labels in each cluster. Cramér’s V summarizes the strength of this cluster-study association on a scale from 0 to 1; larger values indicate that cluster membership more strongly predicts study of origin. It is descriptive because cells from the same sample are not independent. We report the full distribution across the ten cell types rather than applying an association threshold.

### scVI and the AM sensitivity analysis

scVI provides a parallel test of whether the within-cell-type pattern is specific to Harmony. We fitted one scVI model to the counts for all five studies, using the 2,000 highly variable genes selected in the full dataset and `dataset_id` as the batch label. The model used a 10-dimensional latent space, two layers, a negative-binomial likelihood, batch size 512, up to 100 epochs and seed 0. We then extracted the two selected studies from that full-data latent matrix and used the same representation for all ten cell types and the alveolar-macrophage example; scVI was not refitted on the two-study subset.

For the AM example, the same 1,346 cells were extracted from the full-data Harmony and scVI embeddings. The graph, Leiden settings and Cramér’s V calculation were identical. We repeated clustering at resolutions 0.3, 0.4, 0.5, 0.6, 0.8 and 1.0. UMAP was calculated from each local AM graph for display only.

### Sample-level state and differential expression

Pseudobulk analyses treated the sample as the statistical unit by summing expression within cell type and sample. Study η² was calculated for the first principal component of the ten sample-level alveolar-macrophage profiles. Differential expression used a sample-level PyDESeq2 analysis with FDR < 0.05 and absolute log2 fold change ≥ 0.5; cells were not treated as independent samples. The aggregate state and differential-expression registers were carried forward from an earlier extraction and were not recalculated in this R6 package. They support, but do not carry, the central claim.

## Discussion

Across all five studies, Harmony increased study-label diversity among global neighborhoods. Yet when the same full-data embedding was examined within individual cell types, clusters in several populations remained associated with study of origin. The same qualitative pattern appeared after scVI was fitted to all five studies. The ten-cell-type analysis carries this observation; the alveolar-macrophage and sample-level analyses illustrate it in more detail.

The observation is study association, not proof of a technical batch effect: the two studies also differ in biological, sampling and protocol-linked features. When study remains associated with local structure, global metrics alone have not established suitability for within-cell-type analyses.

For practical reuse of public controls, study and sample labels should remain available after integration. Before pooling, investigators should compare source protocols, inspect within-cell-type local association across more than one population and perform sample-level sensitivity analyses. The choice of integration method should be evaluated for the downstream question rather than inferred from a single global metric.

### Limitations

This is a single-tissue case study based on public metadata. The two-study comparison includes 10 samples, six from GSE173896 and four from GSE227691; age, sex, smoking, tissue region and chemistry were unavailable for adjustment. Local results also depend on the cell-type labels, graph parameters and clustering resolution. The aggregate sample-level state and differential-expression registers were carried forward from an earlier extraction and were not recalculated for R6. The claim is limited to the public lung datasets examined here.

## Conclusion

Global study-label diversity can increase while study-associated structure remains within individual cell types. In a two-study lung comparison, this pattern was observed across multiple major populations after Harmony and scVI, with especially clear local association in alveolar macrophages. Global integration metrics are therefore one component of validation and should be complemented by within-cell-type and sample-level checks before pooled public controls are used for downstream analyses.

## Data Availability Statement

The public data used in this study were obtained from the GEO series listed in Table 1. The analysis scripts, result registers and cell manifests are available at https://github.com/XIAOJIE0519/bias-in-single-cell/tree/codex/r6-reviewer-revision.

## Author Contributions

Ximing Wang: Original Writing, Conceptualization, Supervision.  
Zhichao Jiang: Original Writing, Conceptualization, Methodology.  
Shanjie Luan: Conceptualization, Methodology, Software, Writing and Editing, Visualization.

## Ethical approval

Not applicable; the study reanalysed publicly available de-identified datasets.

## Funding

Not applicable.

## Declaration of interests

The authors declare no competing interests.

## AI-assisted tools statement

AI-assisted tools were used for language editing, document organization and code-drafting support. All analyses, numerical results, scientific interpretations and final manuscript text were checked and approved by the authors.

## References

1. Luecken MD, Theis FJ. Current best practices in single-cell RNA-seq analysis: a tutorial. *Mol Syst Biol.* 2019;15:e8746. doi:10.15252/msb.20188746
2. Tran HTN, Ang KS, Chevrier M, et al. A benchmark of batch-effect correction methods for single-cell RNA sequencing data. *Genome Biol.* 2020;21:12. doi:10.1186/s13059-019-1850-9
3. Heumos L, Schaar AC, Lance C, et al. Best practices for single-cell analysis across modalities. *Nat Rev Genet.* 2023;24:550-572. doi:10.1038/s41576-023-00586-w
4. Li M, Zhang X, Ang KS, et al. DISCO: a database of deeply integrated human single-cell omics data. *Nucleic Acids Res.* 2022;50:D596-D602. doi:10.1093/nar/gkab1020
5. Büttner M, Miao Z, Wolf FA, et al. A test metric for assessing single-cell RNA-seq batch correction. *Nat Methods.* 2019;16:43-49. doi:10.1038/s41592-018-0254-1
6. Squair JW, Gautier M, Kathe C, et al. Confronting false discoveries in single-cell differential expression. *Nat Commun.* 2021;12:5692. doi:10.1038/s41467-021-25960-2
7. Crowell HL, Soneson C, Germain PL, et al. muscat detects subpopulation-specific state transitions from multi-sample multi-condition single-cell transcriptomics data. *Nat Commun.* 2020;11:6077. doi:10.1038/s41467-020-19894-4
8. Korsunsky I, Millard N, Fan J, et al. Fast, sensitive and accurate integration of single-cell data with Harmony. *Nat Methods.* 2019;16:1289-1296. doi:10.1038/s41592-019-0619-0
9. Lopez R, Regier J, Cole MB, et al. Deep generative modeling for single-cell transcriptomics. *Nat Methods.* 2018;15:1053-1058. doi:10.1038/s41592-018-0229-2
10. Love MI, Huber W, Anders S. Moderated estimation of fold change and dispersion for RNA-seq data with DESeq2. *Genome Biol.* 2014;15:550. doi:10.1186/s13059-014-0550-8
