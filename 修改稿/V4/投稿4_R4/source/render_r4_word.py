from pathlib import Path

import win32com.client as win32

base = Path(__file__).resolve().parent.parent
items = [
    ("Manuscript_R4.docx", "Manuscript_R4"),
    ("Manuscript_R4_highlighted.docx", "Manuscript_R4_highlighted"),
    ("Response_to_Reviewers_R4.docx", "Response_to_Reviewers_R4"),
    ("cover_letter_R4.docx", "cover_letter_R4"),
    ("Response_and_Cover_Letter_R4.docx", "Response_and_Cover_Letter_R4"),
]

word = win32.DispatchEx("Word.Application")
word.Visible = False
word.DisplayAlerts = 0
try:
    for name, out_name in items:
        source = base / name
        out_dir = base / "qa_render" / out_name
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / f"{source.stem}.pdf"
        print(f"opening {source}", flush=True)
        doc = word.Documents.Open(
            str(source),
            ConfirmConversions=False,
            ReadOnly=True,
            AddToRecentFiles=False,
            OpenAndRepair=True,
        )
        print(f"opened pages={doc.ComputeStatistics(2)}", flush=True)
        doc.ExportAsFixedFormat(
            OutputFileName=str(target),
            ExportFormat=17,
            OpenAfterExport=False,
            OptimizeFor=0,
            Range=0,
            From=0,
            To=0,
            Item=0,
            IncludeDocProps=True,
            KeepIRM=True,
            CreateBookmarks=0,
            DocStructureTags=True,
            BitmapMissingFonts=True,
            UseISO19005_1=False,
        )
        doc.Close(False)
        print(f"written {target}", flush=True)
finally:
    word.Quit()
