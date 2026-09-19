from pathlib import Path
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
    "Manuscript_R5.pdf": [
        "Global study mixing does not rule out within-cell-type study-",
        "if study labels mix better globally after integration",
        "To address this question, we use a two-stage workflow",
        "from 0.125 to 0.059",
        "V = 0.420",
        "cLISI increased",
        "472 genes",
        "7/10",
        "8/10",
        "0.30 threshold",
    ],
    "Response_to_Reviewers_R5.pdf": [
        "JBCB-1487R5",
        "R5.1",
        "R5.10",
        "We did not add analyses",
        "cross-method persistence",
    ],
    "cover_letter_R5.pdf": [
        "JBCB-1487R5",
        "Global study mixing does not rule out within-cell-type study-associated structure in public lung single-cell data",
        "without metric names or numerical results",
        "no supplementary tables",
    ],
    "Response_and_Cover_Letter_R5.pdf": [
        "JBCB-1487R5",
        "Revision Cover Letter",
        "Response to Reviewer",
        "R5.1",
        "R5.10",
    ],
    "figures/Figure1_R5.pdf": [
        "Study design and scope",
        "Global diagnostics",
        "Local study association",
        "Controlled AM embeddings",
        "AM resolution sensitivity",
    ],
}

for name, needles in checks.items():
    path = base / name
    if not path.exists():
        candidates = list((base / "qa_render").glob(f"**/{Path(name).name}"))
        if candidates:
            path = candidates[0]
    reader = PdfReader(str(path))
    text = "\n".join((page.extract_text() if hasattr(page, "extract_text") else PdfReader._page_text(page)) or "" for page in reader.pages)
    normalized = " ".join(text.split())
    print(f"{name}: pages={len(reader.pages)}, bytes={path.stat().st_size}")
    for needle in needles:
        present = needle in text or needle in normalized
        if needle in {"Supplementary", "R2 analysis package"}:
            print(f"  forbidden[{needle}]={'FOUND' if present else 'absent'}")
        else:
            print(f"  required[{needle[:48]}]={'OK' if present else 'MISSING'}")
