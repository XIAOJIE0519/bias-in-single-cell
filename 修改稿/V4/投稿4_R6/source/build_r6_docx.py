from __future__ import annotations

import difflib
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


BASE = Path(__file__).resolve().parent.parent
REFERENCE_MANUSCRIPT = BASE.parent / "投稿4_R5" / "Manuscript_R5.md"


def set_cell_shading(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_text(cell, text, bold=False, color=None):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(8.5)
    if color:
        r.font.color.rgb = RGBColor(*color)


def mark_header_row(row):
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def keep_table_row_together(row):
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def set_picture_alt(run, title, descr):
    inline = run._r.xpath(".//wp:inline")
    if not inline:
        return
    doc_pr = inline[0].find(qn("wp:docPr"))
    if doc_pr is not None:
        doc_pr.set("title", title)
        doc_pr.set("descr", descr)


def add_markdown_runs(p, text, red=False):
    # Handles the limited inline syntax used in the manuscript and response files.
    token_re = re.compile(r"(\*\*.*?\*\*|\*.*?\*|`.*?`)")
    pos = 0
    for m in token_re.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos:m.start()])
            if red:
                r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
        token = m.group(0)
        if token.startswith("**"):
            r = p.add_run(token[2:-2])
            r.bold = True
        elif token.startswith("*"):
            r = p.add_run(token[1:-1])
            r.italic = True
        else:
            r = p.add_run(token[1:-1])
            r.font.name = "Consolas"
        if red:
            r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        if red:
            r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)


def configure_doc(doc: Document, title: str, red_body=False):
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.08
    normal.paragraph_format.space_after = Pt(5)
    for name, size, color in [("Title", 16, (0, 0, 0)), ("Heading 1", 13, (31, 78, 121)), ("Heading 2", 11.5, (31, 78, 121)), ("Heading 3", 10.5, (31, 78, 121))]:
        st = styles[name]
        st.font.name = "Times New Roman"
        st._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(*color)
    section = doc.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rr = footer.add_run(f"{title}  |  JBCB-1487R6")
    rr.font.size = Pt(8)
    rr.font.color.rgb = RGBColor(100, 100, 100)


def add_title_page(doc: Document, title: str, body_lines):
    p = doc.add_paragraph(style="Title")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(title)
    for line in body_lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(3)
        add_markdown_runs(p, line)
    doc.add_page_break()


def reference_line_map(current_lines, reference_lines):
    """Align R6 lines to the immediately preceding R5 manuscript for highlighting."""
    mapping = {}
    matcher = difflib.SequenceMatcher(a=reference_lines, b=current_lines, autojunk=False)
    for tag, a0, a1, b0, b1 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(b1 - b0):
                mapping[b0 + offset] = reference_lines[a0 + offset]
        elif tag == "replace":
            old_block = reference_lines[a0:a1]
            for offset, current in enumerate(current_lines[b0:b1]):
                if offset < len(old_block):
                    mapping[b0 + offset] = old_block[offset]
                elif old_block:
                    mapping[b0 + offset] = max(
                        old_block,
                        key=lambda old: difflib.SequenceMatcher(a=old, b=current, autojunk=False).ratio(),
                    )
    return mapping


def add_diff_markdown_runs(p, current, reference):
    """Render only inserted or replaced R6 tokens in red."""
    token_re = re.compile(r"(\*\*.*?\*\*|\*.*?\*|`.*?`|\s+|[^\s]+)")
    current_tokens = token_re.findall(current)
    reference_tokens = token_re.findall(reference)
    matcher = difflib.SequenceMatcher(a=reference_tokens, b=current_tokens, autojunk=False)
    for tag, _a0, _a1, b0, b1 in matcher.get_opcodes():
        if tag == "delete":
            continue
        add_markdown_runs(p, "".join(current_tokens[b0:b1]), red=tag != "equal")


def add_table(doc, lines, red_flags=None):
    rows = []
    red_flags = red_flags or [False] * len(lines)
    for line, is_red in zip(lines, red_flags):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and all(set(c.replace("-", "").replace(":", "")) <= set(" ") for c in cells):
            continue
        if not cells:
            continue
        rows.append((cells, is_red))
    if not rows:
        return
    ncols = max(len(r[0]) for r in rows)
    table = doc.add_table(rows=1, cols=ncols)
    table.style = "Table Grid"
    mark_header_row(table.rows[0])
    for j, val in enumerate(rows[0][0]):
        set_cell_text(table.rows[0].cells[j], val, bold=True, color=(255, 255, 255))
        set_cell_shading(table.rows[0].cells[j], "1F4E79")
    for row, is_red in rows[1:]:
        cells = table.add_row().cells
        for j in range(ncols):
            val = row[j] if j < len(row) else ""
            set_cell_text(cells[j], val, color=(192, 0, 0) if is_red else None)
    for row in table.rows:
        keep_table_row_together(row)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_manuscript(md_path: Path, out_path: Path, reference_md_path: Path | None = None):
    doc = Document()
    configure_doc(doc, "Manuscript R6")
    lines = md_path.read_text(encoding="utf-8").splitlines()
    if reference_md_path is not None:
        reference_lines = reference_md_path.read_text(encoding="utf-8").splitlines()
        reference_map = reference_line_map(lines, reference_lines)
    else:
        reference_map = {}

    def add_line_runs(paragraph, line_index, text):
        if reference_md_path is None:
            add_markdown_runs(paragraph, text)
        elif line_index in reference_map:
            add_diff_markdown_runs(paragraph, text, reference_map[line_index])
        else:
            add_markdown_runs(paragraph, text, red=True)
    i = 0
    title = None
    # Title and author block.
    if lines and lines[0].startswith("# "):
        title = lines[0][2:].strip()
        i = 1
    p = doc.add_paragraph(style="Title")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_line_runs(p, 0, title or "Manuscript R6")
    while i < len(lines) and not lines[i].startswith("## "):
        line = lines[i].strip()
        if line:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_line_runs(p, i, line)
        i += 1
    doc.add_page_break()

    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("## "):
            p = doc.add_paragraph(style="Heading 1")
            add_line_runs(p, i, line[3:].strip())
            i += 1
            continue
        if line.startswith("### "):
            p = doc.add_paragraph(style="Heading 2")
            add_line_runs(p, i, line[4:].strip())
            i += 1
            continue
        if line.startswith("**Figure 1."):
            fig_no = "Figure1_R6"
            img = BASE / "figures" / f"{fig_no}.png"
            if img.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                run = p.add_run()
                run.add_picture(str(img), width=Inches(5.7))
                set_picture_alt(run, fig_no, f"{fig_no} publication figure")
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.keep_together = True
            add_line_runs(p, i, line)
            for run in p.runs:
                run.font.size = Pt(8.5)
            i += 1
            continue
        if line.startswith("**Table 1."):
            doc.add_page_break()
        if line.startswith("|"):
            table_lines = []
            table_flags = []
            while i < len(lines) and lines[i].startswith("|"):
                table_lines.append(lines[i])
                table_flags.append(
                    reference_md_path is not None
                    and (i not in reference_map or reference_map[i] != lines[i])
                )
                i += 1
            add_table(doc, table_lines, red_flags=table_flags)
            continue
        if line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_line_runs(p, i, line[2:].strip())
            i += 1
            continue
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Inches(0.2)
        add_line_runs(p, i, line.strip())
        i += 1
    doc.save(out_path)


def add_response_content(doc: Document, md_path: Path):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        if not line.strip():
            continue
        if line.startswith("# "):
            p = doc.add_paragraph(style="Title")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_markdown_runs(p, line[2:].strip())
        elif line.startswith("## "):
            p = doc.add_paragraph(style="Heading 1")
            add_markdown_runs(p, line[3:].strip())
        elif line.startswith("### "):
            p = doc.add_paragraph(style="Heading 2")
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.keep_with_next = True
            add_markdown_runs(p, line[4:].strip())
        elif line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_markdown_runs(p, line[2:].strip())
        else:
            p = doc.add_paragraph()
            add_markdown_runs(p, line.strip())


def add_response(md_path: Path, out_path: Path):
    doc = Document()
    configure_doc(doc, "Response to Reviewers")
    doc.styles["Normal"].font.size = Pt(10)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.03
    doc.styles["Normal"].paragraph_format.space_after = Pt(3)
    add_response_content(doc, md_path)
    doc.save(out_path)


def add_cover_content(doc: Document, md_path: Path):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        if not line.strip():
            continue
        if line.startswith("# "):
            p = doc.add_paragraph(style="Title")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_markdown_runs(p, line[2:].strip())
        elif line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_markdown_runs(p, line[2:].strip())
        else:
            p = doc.add_paragraph()
            add_markdown_runs(p, line.strip())


def add_cover(md_path: Path, out_path: Path):
    doc = Document()
    configure_doc(doc, "Revision Cover Letter")
    add_cover_content(doc, md_path)
    doc.save(out_path)


def add_combined(cover_path: Path, response_path: Path, out_path: Path):
    doc = Document()
    configure_doc(doc, "Cover Letter and Response to Reviewers")
    doc.styles["Normal"].font.size = Pt(10)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.03
    doc.styles["Normal"].paragraph_format.space_after = Pt(3)
    add_cover_content(doc, cover_path)
    doc.add_page_break()
    add_response_content(doc, response_path)
    doc.save(out_path)


if __name__ == "__main__":
    add_manuscript(BASE / "Manuscript_R6.md", BASE / "Manuscript_R6.docx")
    add_manuscript(BASE / "Manuscript_R6.md", BASE / "Manuscript_R6_highlighted.docx", reference_md_path=REFERENCE_MANUSCRIPT)
    add_response(BASE / "Response_to_Reviewers_R6.md", BASE / "Response_to_Reviewers_R6.docx")
    add_cover(BASE / "cover_letter_R6.md", BASE / "cover_letter_R6.docx")
    add_combined(BASE / "cover_letter_R6.md", BASE / "Response_to_Reviewers_R6.md", BASE / "Response_and_Cover_Letter_R6.docx")
    print("Five R6 DOCX files written")
