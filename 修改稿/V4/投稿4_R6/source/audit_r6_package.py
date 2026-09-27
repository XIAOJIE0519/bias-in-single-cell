from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
try:
    from pypdf import PdfReader
except ModuleNotFoundError:
    import fitz

    class PdfReader:
        def __init__(self, path):
            self._doc = fitz.open(path)
            self.pages = self._doc

        @staticmethod
        def _page_text(page):
            return page.get_text("text")

base = Path(__file__).resolve().parent.parent
checks = {
    "Manuscript_R6.pdf": [
        "Global study mixing does not rule out within-cell-type study-associated structure",
        "Does Harmony improve overall mixing across studies",
        "Does global mixing remove study association within cell types",
        "Does the same pattern appear after scVI integration",
        "Cramér",
        "pseudobulk",
        "472",
    ],
    "Response_to_Reviewers_R6.pdf": [
        "JBCB-1487R6",
        "R6.1",
        "R6.10",
        "We apologize",
        "all five studies",
    ],
    "cover_letter_R6.pdf": [
        "JBCB-1487R6",
        "Global study mixing does not rule out within-cell-type study-associated structure in public lung single-cell data",
        "all five studies",
        "We apologize",
    ],
    "Response_and_Cover_Letter_R6.pdf": [
        "JBCB-1487R6",
        "Revision Cover Letter",
        "Response to the Editor and Reviewer",
        "R6.1",
        "R6.10",
    ],
    "figures/Figure1_R6.pdf": [
        "Fit the full dataset before extracting two studies",
        "Did study mixing improve across all five studies",
        "Study association remains in several cell types",
        "An alveolar macrophage example",
        "Local clusters have unequal study composition",
        "By resolution",
    ],
}

failures = []
for name, needles in checks.items():
    path = base / name
    if not path.exists():
        candidates = list((base / "qa_render").glob(f"**/{Path(name).name}"))
        if candidates:
            path = candidates[0]
    reader = PdfReader(str(path))
    text = "\n".join((page.extract_text() if hasattr(page, "extract_text") else PdfReader._page_text(page)) or "" for page in reader.pages)
    normalized = " ".join(text.split())
    dehyphenated = re.sub(r"-\s+", "-", normalized)
    print(f"{name}: pages={len(reader.pages)}, bytes={path.stat().st_size}")
    for needle in needles:
        present = needle in text or needle in normalized or needle in dehyphenated
        if needle in {"Supplementary", "R2 analysis package"}:
            print(f"  forbidden[{needle}]={'FOUND' if present else 'absent'}")
        else:
            print(f"  required[{needle[:48]}]={'OK' if present else 'MISSING'}")
            if not present:
                failures.append(f"{name}: missing {needle}")

out = base / "analysis"
latent = np.load(out / "scvi_five_study_latent_R6.npz", allow_pickle=False)
latent_ids = latent["cell_ids"].astype(str)
latent_values = latent["latent"]
if latent_values.shape != (120287, 10) or len(np.unique(latent_ids)) != 120287:
    failures.append("full-data scVI latent shape/IDs do not match the five-study source object")

metadata = json.loads((out / "multicelltype_within_type_metadata_R6.json").read_text(encoding="utf-8"))
if metadata["source_shape"] != [120287, 30929] or len(metadata["source_studies"]) != 5:
    failures.append("local-analysis metadata does not describe the full five-study source")

global_metrics = pd.read_csv(out / "global_integration_metrics_R6.csv").set_index("method")
global_manifest = pd.read_csv(out / "global_metric_cell_manifest_R6.csv")
if len(global_manifest) != 30000 or global_manifest["cell_id"].nunique() != 30000:
    failures.append("global metric cell manifest is not 30,000 unique cells")
expected_global = {
    "Unintegrated PCA": (0.0371089950, 1.0),
    "Harmony": (-0.0271654781, 2.1275817706),
}
for method, (expected_asw, expected_ilisi) in expected_global.items():
    if method not in global_metrics.index or not np.allclose(
        global_metrics.loc[method, ["batch_ASW", "iLISI"]].to_numpy(dtype=float),
        [expected_asw, expected_ilisi],
        atol=1e-8,
    ):
        failures.append(f"global metrics mismatch for {method}")

multi_summary = pd.read_csv(out / "multicelltype_within_type_summary_R6.csv")
cell_counts = pd.read_csv(out / "multicelltype_cell_counts_R6.csv")
cell_manifest = pd.read_csv(out / "multicelltype_controlled_cell_manifest_R6.csv")
if len(cell_counts) != 10 or int(cell_counts["n_cells"].sum()) != 30433 or len(cell_manifest) != 40482:
    failures.append("two-study extraction or ten-cell-type cell counts do not match the manuscript")
expected_local = {
    "Harmony": (0.4020092657, 0.04742855297, 0.6051684866),
    "scVI": (0.6226150765, 0.05879899769, 0.8311285504),
}
for method, expected in expected_local.items():
    values = multi_summary.loc[multi_summary["method"].eq(method), "cramers_v"].to_numpy(dtype=float)
    observed = (float(np.median(values)), float(np.min(values)), float(np.max(values)))
    if len(values) != 10 or not np.allclose(observed, expected, atol=1e-8):
        failures.append(f"ten-cell-type Cramer's V summary mismatch for {method}")

am_summary = pd.read_csv(out / "scvi_within_celltype_summary_R6.csv").set_index("method")
if not np.allclose(
    am_summary.loc[["Harmony", "scVI"], "cramers_v"].to_numpy(dtype=float),
    [0.4204046643, 0.7548546829],
    atol=1e-8,
):
    failures.append("alveolar-macrophage Cramer's V mismatch")

if failures:
    print("FAIL")
    for item in failures:
        print(" -", item)
    raise SystemExit(1)
print("PASS: PDF content, workflow metadata, cell counts and reported metric registers agree")
