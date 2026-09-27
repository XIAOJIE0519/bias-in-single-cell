# Pre-submission review: JBCB-1487R6

**Review date:** 27 September 2026  
**Article type:** Critical Comment / Letter  
**Review basis:** same-agent check of the reviewer’s R6 letter, analysis source and outputs, manuscript, response and rendered DOCX/PDF files. This is a package audit, not an independent external review.

## Summary

The essential analytical concern is now addressed: scVI was refitted to the complete five-study dataset before the two-study extraction, and the ten-cell-type and alveolar-macrophage analyses were regenerated from that embedding. Harmony was verified as a full-five-study representation. The response explicitly acknowledges the R5 scVI mismatch and apologizes for it.

The Results follow the requested three questions. Metrics are introduced through the biological question they address; Cell-type ASW, cLISI, graph connectivity and the V cutoff are absent from the main narrative and figure. Figure 1 shows the analysis sequence, global diagnostics, full ten-type distribution, alveolar-macrophage composition and resolution sensitivity.

## Coverage and factual consistency

- **Workflow:** full five-study Harmony and scVI representations precede extraction of GSE173896 and GSE227691.
- **Global metrics:** the text and figure use the recomputed fixed-register values (Batch ASW 0.037 to −0.027; median iLISI 1.000 to 2.128).
- **Local analyses:** ten selected cell types, 30,433 cells; medians/ranges and AM V values match the R6 result registers after rounding.
- **Sample-level analysis:** introduced as supporting evidence; pseudobulk and η² are explained. The η², Kruskal–Wallis and differential-expression registers are disclosed as carried forward and not recalculated in R6.
- **Response:** ten numbered response groups include changes and locations; the R5 scVI error is acknowledged directly.
- **Scope:** one table, one consolidated figure, no supplementary publication tables or figures.

## Render and layout check

| File | Pages |
|---|---:|
| Manuscript_R6.pdf | 7 |
| Manuscript_R6_highlighted.pdf | 7 |
| Response_to_Reviewers_R6.pdf | 3 |
| cover_letter_R6.pdf | 1 |
| Response_and_Cover_Letter_R6.pdf | 4 |

Table 1 is not split within a row; Figure 1 and the complete caption stay together on one page. Figure 1A distinguishes 40,482 cells in the two-study extraction from 30,433 cells in the ten selected cell types. The clean DOCX has no tracked changes or comments; the highlighted DOCX visibly marks revisions.

The manuscript is within the 10-reformatted-page recommendation for Critical Comments in the World Scientific JBCB typesetting template; final publisher pagination may differ.

## Remaining author checks

1. Confirm the carried-forward sample-level state and differential-expression values against the original source register.
2. Review and approve the corrected full-data scVI results and final wording as authors.
3. Confirm the submission file labels and author details in Editorial Manager.

This review confirms package consistency only. It is not an independent scientific review and does not guarantee an editorial outcome.
