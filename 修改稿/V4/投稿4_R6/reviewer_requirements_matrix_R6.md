# JBCB-1487R6 reviewer requirements matrix

| Reviewer requirement | R6 action | Evidence |
|---|---|---|
| Fit each integration method to all five studies before selecting two | Harmony is taken from the full five-study processed object; one scVI model is fitted to the full five-study counts; only then are the same two studies extracted | Methods; `analysis/run_multicelltype_within_type_R6.py`; full latent and metadata; Figure 1A; Response R6.1 |
| Make the analysis answer the stated question | Results follow global mixing, local association, and the scVI parallel test | Introduction; three Results headings; Figure 1; Response R6.2 |
| Explain Batch ASW and iLISI intuitively | State the neighborhood question before each metric and interpret the recomputed values | Results and Methods; Figure 1B; `global_integration_metrics_R6.csv` |
| Explain Cramér’s V through cluster composition | Describe whether clusters contain both studies similarly or are dominated by one, then define V as a summary | Results; Methods; Figure 1C-E |
| Remove metrics without a clear role | Removed Cell-type ASW, cLISI and graph connectivity from the narrative and main figure | Results; Figure 1B; Response R6.5 |
| Present the distribution, not an arbitrary cutoff | Removed V ≥ 0.30 counts and threshold line; show all ten cell types | Results; Figure 1C; response R6.5 |
| Explain why scVI is included | Identify it as a parallel test of whether the local pattern is specific to Harmony; compress implementation details to Methods | Results; Methods; Response R6.6 |
| Explain the AM sample-level analysis before its numbers | State the question, define sample aggregation as pseudobulk, explain η² scope and keep it secondary | Results; Methods; Response R6.7 |
| Make Figure 1 tell the argument | Panel A shows full-five fit then two-study extraction; B interprets global changes; C-E show local association; F shows resolution sensitivity | Figure 1 and legend; figure contract; Response R6.8 |
| Use direct language and qualify causality once | Rewrote technical labels and paragraph leads; describe study association before noting the studies’ differences | Results; Discussion; Limitations; Response R6.9 |
| Keep a concise Letter package | Retain one table and one figure; add no publication supplement | Main manuscript; cover letter; README; Response R6.10 |
| Preserve provenance of carried-forward sample-level evidence | Identify aggregate state/DE values as earlier extraction registers, not recalculated in R6 | Methods; Limitations; README; claim audit; Response R6.7 and R6.10 |

## Package gate

- Main tables: 1
- Main figures: 1 consolidated Figure 1
- Supplementary tables/figures: none
- Required R6 reviewer points: 10 grouped responses, each mapped to manuscript locations
- Full-five Harmony and scVI workflow: verified in source and output metadata
