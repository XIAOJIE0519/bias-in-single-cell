# JBCB-1487R5 reviewer requirements matrix

| Requirement | Action in R5 | Evidence / location | Status |
|---|---|---|---|
| State the main message directly and simplify the language | Rewrote the Abstract, Introduction, Results transitions, Discussion and Conclusion around one global-to-local argument | `Manuscript_R5.md`; `Response_to_Reviewers_R5.md` R5.1-R5.2 | complete |
| Repeat local analysis across multiple major cell types | Retained the existing 10 pre-specified populations spanning immune, epithelial, stromal and endothelial compartments | `analysis/run_multicelltype_within_type_r4.py`; metadata JSON; Response R5.6 | complete |
| Make the multi-cell-type result quantitative | Kept the same graph/Leiden/V procedure and quantitative distribution as the central evidence | `analysis/multicelltype_within_type_summary_R4.csv`; Figure 1C; Response R5.6-R5.7 | complete |
| Report how many retain substantial association after Harmony and scVI | Harmony 7/10; scVI 8/10 at descriptive V≥0.30 threshold; retained in Results, removed from Abstract | Results; Response R5.1 and R5.7 | complete |
| Do not equate residual association with technical batch effect | State the observation first and consolidate the biological, sampling and protocol-linked qualification | Results; Methods; Discussion; Response R5.5 | complete |
| Explain global versus local scopes earlier | Define the five-study global setting, controlled two-study local question and scVI test in sequence | Introduction; Results; Figure 1A-C; Response R5.2-R5.3 | complete |
| Shorten metric discussion | Remove metric names from the Abstract and shorten the Results transition while retaining the necessary Methods definitions | Abstract; Figure 1B; Methods; Response R5.1 and R5.3 | complete |
| Present scVI as a test of Harmony specificity | State the purpose and persistence result directly, with one concise descriptive-value qualification | Results; Methods; Response R5.4 | complete |
| Keep pseudobulk/DE secondary | Retain after the local result as supporting evidence and preserve the sample-level unit | Results; Methods; Response R5.8 | complete |
| Preserve the established visual presentation | One consolidated Figure 1; unified fonts/colors; square UMAPs; aligned composition panels | `figures/Figure1_R5.*`; visual QA pages | complete |
| Minimize supplementary material | One retained table, one retained figure, no supplementary tables/figures; no new analysis | README; cover letter; response R5.9 | complete |
| Clarify provenance of historical registers | Explicitly distinguish historical global and aggregate sample-level registers from the current local-analysis package | Methods; Limitations; `PAPER_CLAIM_AUDIT_R5.json`; Response R5.10 | complete |

## Publication-package gate

- Main table count: 1
- Main figure count: 1 consolidated Figure 1
- Supplementary tables: none
- Supplementary figures: none
- Abstract: direct and qualitative
- R5 deadline: 12 October 2026
