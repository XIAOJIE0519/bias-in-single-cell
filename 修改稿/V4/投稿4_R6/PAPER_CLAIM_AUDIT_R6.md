# Claim and evidence audit: JBCB-1487R6

Audit date: 27 September 2026  
Scope: local numerical, workflow, manuscript and rendered-package consistency check  
Independence: same-agent check; this is not an independent external review  
Outcome: **PASS with the carried-forward sample-level evidence limitation disclosed**

## Central workflow

- The processed full object contains 120,287 cells, 30,929 genes, 28 samples and five studies.
- Harmony coordinates (`X_pca_harmony`) were generated for the full five-study object; the same two studies were selected afterward.
- R6 fitted one scVI model to the counts from all five studies. The saved latent matrix has shape 120,287 × 10, unique ordered cell IDs, and metadata records the full-data fit. The two-study extraction was made only afterward; scVI was not refitted on it.
- The two-study extraction contains 40,482 cells from 10 samples. The ten selected cell types comprise 30,433 cells.

## Numerical checks

| Claim | Source check | Manuscript value |
|---|---|---|
| Global metrics, fixed register | Recomputed from full-data PCA and Harmony embeddings for the retained 30,000-cell ID register | Batch ASW: 0.037 and −0.027; median iLISI: 1.000 and 2.128 |
| Ten cell types, Harmony | R6 summary CSV and metadata | Median Cramér’s V 0.402; range 0.047–0.605 |
| Ten cell types, scVI | R6 summary CSV and metadata | Median Cramér’s V 0.623; range 0.059–0.831 |
| Alveolar macrophages | Same 1,346 cells from 10 samples in the full-data embeddings | Harmony V 0.420; scVI V 0.755 |
| AM resolution sensitivity | R6 sensitivity register at resolutions 0.3–1.0 | Described qualitatively; no threshold count or unsupported p-value |
| Sample-level supporting analysis | Earlier state and differential-expression registers | η² 0.966; Kruskal–Wallis P 0.0105; 472/8,056 genes |

Global metric values were recalculated for R6 and replace values reported in the previous revision. Numerical values in the Results and Figure 1 match the R6 CSV/JSON outputs after rounding. The sample-level η², P value and differential-expression counts were not reconstructed from raw counts in R6; they remain explicitly identified as carried-forward supporting evidence in the manuscript, response and README.

## Reviewer coverage and package

- The response has ten numbered point groups covering the full-data workflow, three-question narrative, intuitive metric interpretation, removal of metrics/cutoffs, scVI purpose, sample-level analysis, Figure 1, direct language, Letter scope and provenance.
- The manuscript contains one table and one consolidated figure; no supplementary publication tables or figures were added.
- Clean manuscript: 7 pages; highlighted manuscript: 7 pages; response: 3 pages; cover letter: 1 page; combined correspondence: 4 pages. The journal’s current World Scientific typesetting template lists 10 reformatted pages for Critical Comments; these Word renderings are a practical length check, not final publisher pagination.
- Clean DOCX has no tracked changes or comments. The highlighted DOCX uses red text to show revisions.
- Figure 1 was visually checked in its generated vector/raster outputs and rendered manuscript. Table 1 remains together across pages, and the full figure caption stays with the figure.

## Remaining limitations / author confirmation

- The processed input AnnData file is approximately 34 GB and is not duplicated in the GitHub package; public GEO accessions are listed in the manuscript.
- Aggregate sample-level state and differential-expression evidence is carried forward, not newly recomputed in R6.
- Cramér’s V is descriptive and does not provide sample-level inference; the analysis identifies association with study, not its biological or technical cause.
- This audit is not an independent peer review and cannot predict the editor’s decision. The authors should confirm the carried-forward sample-level registers against their source and approve the final files before submission.
