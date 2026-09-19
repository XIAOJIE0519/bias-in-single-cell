# Paper claim audit for JBCB-1487R5

Audit date: 19 September 2026  
Outcome: **WARN with no numerical mismatch or scope overclaim**  
Unresolved blockers: **none**  
Review independence: `same-family`  
Acceptance status: `provisional-ready-with-disclosed-limitations`

## Audit basis

A fresh zero-context paper-to-evidence audit examined the unchanged quantitative content carried into `Manuscript_R5.md` against the numerical CSV and JSON registers in this package. It found **0 numerical mismatches** and **0 scope overclaims**. All reported dataset counts, controlled-subset counts, 10-cell-type Cramer's V values, threshold counts, medians, ranges, AM statistics, sample-level eta-squared/P value and differential-expression counts were exact or valid rounded values.

The audit returned WARN rather than PASS because some historical aggregate registers cannot be recalculated end to end from the present files. This is a provenance limitation, not a numerical inconsistency. The manuscript now discloses that the five-study global register and aggregate sample-level state/DE registers were carried forward from an earlier extraction, while the archived global latent matrices and raw-count reconstruction are unavailable.

## Post-audit corrections

The following high-risk points identified during the audit were corrected before the final package was built:

- The two scVI analyses are explicitly described as separate fits: one fit for the 10-cell-type analysis and a separate fit for the detailed AM sensitivity analysis.
- The global manifest metadata points to the retained manifest and records its SHA-256 hash.
- The manuscript no longer claims whole-tissue status, composition analysis, or that missing covariates were imputed.
- Leiden `random_state = 0` is recorded in the multi-cell-type metadata JSON.
- Carry-forward provenance is stated for the global metric and aggregate sample-level registers.
- The final figure was inspected as a PDF/PNG and the final Word/PDF manuscript was checked for stale R4, Figure 2, Table 2 and supplementary-material wording.

## Final claim checks

| Claim group | Result |
|---|---|
| Five-study dataset and 30,000-cell diagnostic register | Exact or valid rounding; historical register limitation disclosed |
| Controlled two-study scope | 40,482 cells, 10 samples, GSE173896 plus GSE227691; exact |
| Multi-cell-type analysis | 10 selected populations; same local procedure; exact |
| Threshold summary | Harmony 7/10 and scVI 8/10 at descriptive V >= 0.30; exact |
| AM sensitivity | 1,346 cells, 10 samples; Harmony V 0.420 and scVI V 0.703; exact or valid rounding |
| Sample-level evidence | eta-squared, Kruskal-Wallis P value and 472-gene count match registers; secondary status and provenance disclosed |
| Causal interpretation | Residual study association is not presented as proven technical batch effect |
| Figure and layout | Figure 1 inspected; square AM UMAPs, aligned panels and complete same-page caption in the Word manuscript |

## Remaining disclosure

The global latent matrices are not retained, so the historical five-study global calculation cannot be reconstructed end to end from this package. The aggregate state/DE registers are also carried-forward evidence rather than newly reconstructed raw-count outputs in R5. These limitations are stated in the Methods, Limitations, Response and README. No critical or major submission blocker remains from the claim audit.
