from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

base = Path(__file__).resolve().parent.parent / "qa_pages"
for folder in ["Manuscript_R5", "Manuscript_R5_highlighted", "Response_to_Reviewers_R5", "cover_letter_R5", "Response_and_Cover_Letter_R5"]:
    files = sorted((base / folder).glob("page-*.png"))
    if not files:
        continue
    thumbs = []
    for f in files:
        im = Image.open(f).convert("RGB")
        im.thumbnail((260, 340))
        canvas = Image.new("RGB", (280, 375), "white")
        canvas.paste(im, ((280 - im.width) // 2, 22))
        d = ImageDraw.Draw(canvas)
        d.text((8, 4), f"{folder} / {f.stem}", fill="black")
        thumbs.append(canvas)
    cols = 4
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 280, rows * 375), "#dddddd")
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % cols) * 280, (i // cols) * 375))
    sheet.save(base / f"{folder}_contact_sheet.png")
