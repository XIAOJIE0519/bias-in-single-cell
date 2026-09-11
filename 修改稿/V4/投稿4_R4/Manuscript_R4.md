# Global study mixing does not rule out within-cell-type study-associated structure in public lung single-cell data

**Manuscript No.: JBCB-1487R4**  
Zhichao Jiang², Ximing Wang³, Shanjie Luan¹,*

¹ Shandong University, School of Basic Medical Sciences, 44 Wenhua Xi Road, Jinan 250012, Shandong, China  
² School of Information Science and Engineering, Chenggong Campus of Yunnan University, South Outer Ring Road, East University Town, Chenggong District, Kunming 650500, Yunnan, China  
³ South China University of Technology, School of Biomedical Science and Engineering, No. 777 East Xingye Avenue, Panyu District, Guangzhou 511442, Guangdong, China

*Correspondence: Luan20050519@163.com; Tel.: +86 14706399924

## Abstract

Integration is often judged by whether study labels mix in the global representation. We asked whether that is sufficient for analyses performed within individual cell types. We reanalysed 120,287 cells from 28 public lung control samples across five studies. In a 30,000-cell five-study diagnostic register, Harmony moved Batch ASW closer to zero (0.125 to 0.059) and increased iLISI (1.079 to 1.390). We then applied the same local graph-and-clustering procedure to 10 major cell types in a controlled two-study subset of 40,482 cells from 10 samples, comparing unintegrated PCA, Harmony and scVI. At Leiden resolution 0.6, study association remained at a descriptive threshold of Cramér’s V ≥ 0.30 in 7/10 cell types after Harmony and 8/10 after scVI; the median V values were 0.402 and 0.601, respectively. In alveolar macrophages, V was 0.420 after Harmony and 0.703 after scVI. Sample-level pseudobulk analysis of this population also showed study separation of PC1 (η² = 0.966; 10 samples) and 472 study-associated genes. These results show that global study mixing can improve while study-associated structure remains within cell types. Global integration metrics alone are therefore insufficient evidence that a pooled dataset is suitable for within-cell-type state or differential-expression analyses.

**Keywords:** single-cell RNA sequencing; public controls; study heterogeneity; integration diagnostics; within-cell-type structure; sample-level analysis

## Introduction

Public single-cell RNA-sequencing data are frequently pooled for disease comparison, atlas construction and cell-state discovery [1-4]. A label such as healthy or control does not ensure that samples measured the same biological population. Tissue source, handling, enrichment, sorting, molecular modality and sequencing workflow can differ between studies.

The practical question is simple: **if study labels mix better globally after integration, does study-associated structure also disappear within each cell type?** This matters because cell-state clustering and differential expression are usually performed after restricting the data to a biological population. A global representation can therefore look well mixed while still carrying study-associated structure in a local analysis.

Integration methods change the representation used for comparison [2,5,8,9]. They cannot recover unmeasured metadata or make different sampling and measurement procedures identical. We therefore use a five-study set to establish the global diagnostic pattern and a controlled comparison of two scRNA-seq studies to test the local question. Study association is interpreted as an observed pattern, while the coupling of study with biological and protocol-linked features defines the boundary of causal interpretation.

## Results

### Study design and analysis scope

After quality control, the dataset contained 120,287 cells from 28 samples and five studies (Table 1). GSE173896 and GSE227691 contributed 40,482 cells from 10 samples and were used as the controlled comparison because both are scRNA-seq studies without the enrichment or single-nucleus contrasts represented by the other datasets. GSE132771 used an enriched fraction, GSE159354 used FACS-enriched material and GSE171524 consisted of frozen rapid-autopsy single-nucleus data. These three studies were retained for a broader diagnostic comparison, not treated as interchangeable control cohorts.

**Table 1. Dataset compatibility summary.** Cell counts are after quality control. The controlled subset was used for the primary within-cell-type analysis; the other studies were retained as diagnostic or sensitivity data.

| Study | Samples | Cells after QC | Modality | Protocol class | Use |
|---|---:|---:|---|---|---|
| GSE173896 | 6 | 25,061 | scRNA-seq | controlled study class | controlled |
| GSE227691 | 4 | 15,421 | scRNA-seq | controlled study class | controlled |
| GSE132771 | 6 | 34,383 | scRNA-seq | lineage-negative enriched | diagnostic |
| GSE159354 | 5 | 13,289 | scRNA-seq | FACS enriched | diagnostic |
| GSE171524 | 7 | 32,133 | snRNA-seq | frozen autopsy single nucleus | sensitivity |

### Global study mixing improved under selected diagnostics

In the five-study, 30,000-cell diagnostic register, Harmony moved Batch ASW closer to zero, from 0.125 to 0.059, and increased iLISI from 1.079 to 1.390. These movements indicate weaker global study separation and greater study-label diversity in local neighbourhoods under the selected diagnostics. They do not test whether study-associated structure has disappeared within any particular cell type.

The complementary diagnostics characterize different representation properties. Cell-type ASW changed little (0.050 to 0.052), graph connectivity changed little (0.975 to 0.980), and cLISI increased from 1.080 to 1.210. Under the untransformed inverse-Simpson convention used here, this cLISI shift indicates greater cross-cell-type mixing. Together with the improvement in Batch ASW and iLISI, the pattern shows why global diagnostics and local within-cell-type checks answer complementary questions (Figure 1B).

### Study association persists across several cell types

We next restricted the analysis to the controlled two-study subset and pre-specified 10 major populations spanning immune, epithelial, stromal and endothelial compartments. Each selected population had at least 300 cells and seven samples. For every population, we used the same 15-neighbour Euclidean graph, Leiden resolution 0.6 and cell-weighted Cramér’s V to summarize the association between local clusters and study. We applied this procedure to unintegrated PCA, Harmony and a scVI latent representation fitted once to the controlled subset.

The magnitude of local association varied by cell type and representation (Figure 1C). In unintegrated PCA, 9/10 cell types had V ≥ 0.30, with a median V of 0.847 (range, 0.088-0.965). After Harmony, 7/10 met this descriptive threshold, with a median V of 0.402 (range, 0.047-0.605). After scVI, 8/10 met it, with a median V of 0.601 (range, 0.060-0.831). The threshold is a descriptive counting rule for a readily interpretable level of association; sample-level analyses address donor-level inference because cells are nested within samples.

The distribution varied by cell type. Endothelial cells had low V in all three representations (0.088 for PCA, 0.047 for Harmony and 0.060 for scVI), whereas alveolar type I cells had lower V after both integrations (0.153 and 0.186). In contrast, alveolar type II cells, CD4-positive T cells, ciliated cells, classical monocytes, M2 macrophages and natural killer cells retained V ≥ 0.30 after both Harmony and scVI. Fibroblasts showed V = 0.292 after Harmony but V = 0.831 after scVI. This distribution makes the cross-cell-type result more informative than any single population-level example.

### Alveolar macrophages provide a detailed cross-method example

The alveolar-macrophage (AM) population contained 1,346 cells from all 10 controlled samples. Rebuilding the local graph from Harmony produced seven clusters and Cramér’s V = 0.420 (χ² = 237.89, 6 degrees of freedom, P = 1.58 × 10⁻⁴⁸). The same procedure applied to scVI produced 10 clusters and V = 0.703 (χ² = 665.56, 9 degrees of freedom, P = 1.75 × 10⁻¹³⁷). Study-enriched clusters are visible in the square UMAP and cluster-composition panels (Figure 1D-E). The UMAPs are shown for visualization only; the quantitative result is the cluster-by-study association.

scVI provides a complementary representation rather than a method-ranking test. Because the representations generate different partitions, V is a cell-weighted descriptive summary. Across the tested AM resolutions (0.3, 0.4, 0.5, 0.6, 0.8 and 1.0), V ranged from 0.346 to 0.523 for Harmony and from 0.463 to 0.747 for scVI (Figure 1F). The consistent observation is that the same local procedure detects study-associated structure in both representations.

### Sample-level analysis provides complementary evidence

For AM pseudobulk profiles from the 10 controlled samples, study η² for the data-derived PC1 was 0.966 and the separate Kruskal-Wallis test gave P = 0.0105. η² is the between-study sum of squares of the 10 PC1 scores divided by their total sum of squares; it does not mean that 96.6% of every gene-level difference is technical. A sample-level differential-expression analysis tested 8,056 genes and identified 472 genes at FDR < 0.05 and absolute log2 fold change ≥ 0.5.

These sample-level results complement the local analysis. Study remains coupled to study-specific biological and technical features, and age, sex, smoking status, tissue region and chemistry were not available in the retained processed object for covariate modelling. The 472 genes therefore represent study-associated sample-level differences; the design does not support assigning them to a single technical cause.

**Figure 1. Global and local study association in public lung controls.** (A) Study roles and cell counts. (B) Global metric interpretation; these measures describe representation properties and are complemented by within-cell-type analysis. (C) Cell-weighted Cramér’s V across 10 pre-specified cell types using unintegrated PCA, Harmony and scVI; the dashed line is a descriptive V = 0.30 threshold. (D) Square AM UMAPs. (E) AM cluster composition; * marks ≥75% from one study and does not assign a biological subtype. (F) AM resolution sensitivity. UMAPs provide visual context; quantitative registers provide the evidence.

## Methods

### Data processing and study assignment

The public GEO datasets are listed in Table 1. The processed object contained 120,287 cells and 30,929 genes. Study, sample and cell-type labels were taken from the object metadata. The controlled subset was defined before downstream comparisons as GSE173896 plus GSE227691. Age, sex, smoking, tissue-region and chemistry metadata were not available in the retained object and were not included as covariates.

### Global integration diagnostics

The global metric calculation used a dataset-stratified register of 30,000 unique cells sampled with seed 42; every study contributed more than 200 cells. The retained cell-ID manifest and its SHA-256 hash provide traceability for this register. Batch ASW is the average silhouette width calculated from study labels; values closer to zero indicate weaker study separation. iLISI is the median untransformed inverse-Simpson index of study labels in 90-neighbour local neighbourhoods with Gaussian distance weights; higher values indicate greater study-label diversity. Cell-type ASW measures separation of annotated cell types; cLISI measures local cell-type mixing under the stated inverse-Simpson convention; graph connectivity measures continuity of cell-type-specific neighbourhood graphs. These diagnostics summarize selected representation properties and are not tests of within-cell-type study independence.

The archived global latent matrices were not retained. The registered global values were carried forward from an earlier analysis extraction and are therefore reported transparently, but the historical global calculation cannot be reconstructed end to end from the present files.

### Multi-cell-type local analysis

The multi-cell-type analysis used the controlled subset and 10 populations selected before calculating effect sizes: alveolar macrophages, M2 macrophages, natural killer cells, CD4-positive alpha-beta T cells, classical monocytes, alveolar type II cells, alveolar type I cells, ciliated cells, fibroblasts and endothelial cells. Selection required at least 300 controlled cells and seven samples and was chosen to cover immune, epithelial, stromal and endothelial populations.

For each selected population and representation, we rebuilt a Euclidean graph with 15 neighbours and ran Leiden clustering with the igraph implementation, `random_state = 0`, two iterations and resolution 0.6. We calculated the cell-weighted Cramér’s V from the cluster-by-study contingency table. The analysis was repeated for unintegrated PCA, Harmony and scVI. V summarizes the association observed among cells; with cells nested within samples and study coupled to study-specific features, it serves as a descriptive summary rather than donor-level inference or attribution of a technical cause. The threshold V ≥ 0.30 was used to summarize how many selected cell types retained a substantial association.

### scVI and the AM sensitivity analysis

For the multi-cell-type analysis, one scVI fit was applied to the controlled counts layer using the pre-existing 2,000-gene highly variable gene set, `dataset_id` as the batch key, a 10-dimensional latent space, two model layers, a negative-binomial likelihood, a 90/10 training/validation split, batch size 512, a maximum of 100 epochs, early-stopping patience of 20 epochs and seed 0. The resulting latent matrix was reused across all 10 selected cell types. The detailed AM sensitivity analysis used a separate scVI fit with the same stated configuration. Harmony and scVI are treated as complementary representations for the downstream question rather than ranked on a common performance scale.

For the detailed AM analysis, the same 1,346 cells were extracted from each representation. The graph, Leiden settings and Cramér’s V calculation were identical for Harmony and scVI. The AM resolution sensitivity analysis used resolutions 0.3, 0.4, 0.5, 0.6, 0.8 and 1.0. UMAP was calculated from the within-AM graph for visualization only.

### Sample-level state and differential expression

Pseudobulk analyses treated the sample as the statistical unit. Pseudobulk expression was aggregated within cell type and sample. Study η² was calculated for the first principal component of the sample-level pseudobulk expression matrix. Differential expression used a sample-level PyDESeq2 analysis with FDR < 0.05 and absolute log2 fold change ≥ 0.5. Cell-level observations were not treated as independent samples. The reported aggregate state and differential-expression registers were carried forward from an earlier analysis extraction and were not reconstructed from raw counts in this R4 package; they are presented as complementary sample-level evidence.

## Discussion

The main result is straightforward. Harmony improved two global study-mixing diagnostics in the five-study register, while the controlled local analysis retained study-associated structure across individual cell types. In the controlled two-study analysis, 7/10 selected cell types retained V ≥ 0.30 after Harmony and 8/10 after scVI. The effect varied across cell types, showing why a cross-cell-type local summary adds information beyond global scores or a single-population example.

The data support an observational interpretation. The controlled studies differ in biological sampling and unmeasured protocol-linked features, so the residual association cannot be assigned to a single technical cause. Harmony and scVI are evaluated here as complementary representations for the downstream question. The central implication is that global study-label mixing and within-cell-type study association are distinct properties of an integrated representation. A global UMAP, Batch ASW or iLISI should therefore be paired with local checks before cell-state or differential-expression analysis.

For practical reuse of public controls, study and sample labels should remain available after integration. Before pooling, investigators should compare source protocols, inspect within-cell-type local association across more than one population and perform sample-level sensitivity analyses. The choice of integration method should be evaluated for the downstream question rather than inferred from a single global metric.

### Limitations

This is a single-tissue case study based on public metadata. The controlled comparison includes 10 samples, with six from GSE173896 and four from GSE227691. The multi-cell-type V values are cell-weighted descriptive summaries, while sample-level analyses provide the donor-aware unit. The two studies remain coupled to biological and technical features, and the retained object lacks several potentially important covariates. Local results depend on the cell-type annotations, graph parameters and clustering resolution. The five-study global values are registered diagnostics whose historical latent matrices are not available for a complete end-to-end rerun. These conditions define the claim as an observation in the public lung datasets examined here.

## Conclusion

Global study mixing can improve while study-associated structure remains within individual cell types. In a controlled two-study lung comparison, this pattern was observed across multiple major populations after Harmony and scVI, with especially clear local association in alveolar macrophages. Global integration metrics are therefore one component of validation and should be complemented by within-cell-type and sample-level checks before pooled public controls are used for downstream analyses.

## Data Availability Statement

The public data used in this study were obtained from the GEO series listed in Table 1. The R4 analysis scripts, result registers and cell manifests are available at https://github.com/XIAOJIE0519/bias-in-single-cell/tree/codex/r4-reviewer-revision.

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
