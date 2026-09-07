# JBCB-1487R4 reviewer requirements matrix

| Requirement | Action in R4 | Evidence / location | Status |
|---|---|---|---|
| State the main message directly and simplify the language | Rewrote title, Abstract, Introduction, Results, Discussion and Conclusion around global mixing versus within-cell-type study association | `Manuscript_R4.md`; `Response_to_Reviewers_R4.md` R4.1 | complete |
| Repeat local analysis across multiple major cell types | Added 10 pre-specified populations spanning immune, epithelial, stromal and endothelial compartments | `analysis/run_multicelltype_within_type_r4.py`; metadata JSON | complete |
| Make the multi-cell-type result quantitative | Same graph/Leiden/V procedure for PCA, Harmony and scVI; reported median, range and V≥0.30 counts | `analysis/multicelltype_within_type_summary_R4.csv`; Figure 1C | complete |
| Report how many retain substantial association after Harmony and scVI | Harmony 7/10; scVI 8/10 at descriptive V≥0.30 threshold | Abstract; Results; Response R4.2 | complete |
| Do not equate residual association with technical batch effect | Explicitly state biological/protocol confounding and cell-weighted descriptive interpretation | Results; Methods; Discussion; Response R4.3 | complete |
| Explain global versus local scopes earlier | Define global five-study register and controlled two-study local analysis before results | Introduction; Results; Figure 1A-C; Response R4.4 | complete |
| Shorten metric discussion | Keep only information targets, direction and direct readings; retain matrix panel | Figure 1B; Methods; Response R4.5 | complete |
| Present scVI as sensitivity, not worse method | Report cross-method persistence without ranking methods | Results; Methods; Response R4.6 | complete |
| Keep pseudobulk/DE secondary | Moved after local results and clarified 10-sample unit and unavailable covariates | Results; Methods; Response R4.7 | complete |
| Improve visual presentation | One consolidated Figure 1; unified fonts/colors; square UMAPs; aligned composition panels | `figures/Figure1_R4.*`; visual QA pages | complete |
| Minimize supplementary material | One retained table, one retained figure, no supplementary tables/figures | README; cover letter; response | complete |

## Publication-package gate

- Main table count: 1
- Main figure count: 1 consolidated Figure 1
- Supplementary tables: none
- Supplementary figures: none
- Abstract: direct and quantitative
- R4 deadline: 3 October 2026
