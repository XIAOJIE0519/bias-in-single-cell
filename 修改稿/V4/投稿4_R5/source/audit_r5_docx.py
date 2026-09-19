from pathlib import Path
from zipfile import ZipFile
from lxml import etree

base = Path(__file__).resolve().parent.parent
ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
for name in ["Manuscript_R5.docx", "Manuscript_R5_highlighted.docx", "Response_to_Reviewers_R5.docx", "cover_letter_R5.docx", "Response_and_Cover_Letter_R5.docx"]:
    with ZipFile(base / name) as z:
        root = etree.fromstring(z.read("word/document.xml"))
        out = {
            "tracked_insertions": len(root.xpath(".//w:ins", namespaces=ns)),
            "tracked_deletions": len(root.xpath(".//w:del", namespaces=ns)),
            "comments_part": "word/comments.xml" in z.namelist(),
            "red_text_runs": len(root.xpath('.//w:color[@w:val="C00000"]', namespaces=ns)),
            "tables": len(root.xpath(".//w:tbl", namespaces=ns)),
            "pictures": len(root.xpath(".//wp:docPr", namespaces={"wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"})),
        }
    print(name, out)
