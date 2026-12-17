"""Create a one-page Arabic reader check with the installed Waraqa writer."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from waraqa.bidi import visual_label
from waraqa.book import Line, Page
from waraqa.book.page import Source
from waraqa.book.searchable_pdf import write_searchable_pdf

PHRASE = "قَالَ عَبْدُ اللهِ الْفَاكِهِيُّ"
NUMBERS = "٤٧٨٣ ، ٥٦٣٩ ، ٥٩٧٩ ، ٦٣٦٥"
QUOTE = "شَاةً والداً، فَأَنْتَجَ هذَانِ وَوَلَّدَ هَذَا، فَكانَ لِهذَا وَادٍ مِنَ الإِبلِ"
LINES = [
    "اختبار نسخ النص العربي",
    PHRASE,
    "ذَهَبَ عُمَرُ إِلَى الْمَدْرَسَةِ صَبَاحًا.",
    "هَذَا كِتَابٌ - وَهَذَا قَلَمٌ.",
    "قَالَ زَيْدٌ وَعُثْمَانَ، ثُمَّ خَرَجَا.",
    "فَتَحَ عَليٌّ البَابَ ثُمَّ رَجَعَ إلى بَيْتِهِ.",
    "صَاحِبُ  الكِتَابِ",
    "[عُثْمَانُ بْنُ سُلَيْمَانَ السُّوَيْفِيُّ]",
    "«قَالَ عَبْدُ اللهِ»",
    NUMBERS,
    f"أَرْقَامُ الأَحَادِيثِ {NUMBERS} بِالتَّرْتِيبِ",
    QUOTE,
]


def generate(directory, font_path):
    font = ImageFont.truetype(str(font_path), 72)
    style = dict(font=font, anchor="rs", direction="rtl", language="ar")
    width = max(round(font.getlength(text, direction="rtl", language="ar")) for text in LINES) + 200
    height = 150 * len(LINES) + 100
    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    lines = []
    for i, text in enumerate(LINES):
        x, y = width - 100, 150 * i + 145
        draw.text((x, y), text, fill=20, **style)
        left, _, right, _ = draw.textbbox((x, y), text, **style)
        lines.append(Line((left, y - 90, right, y + 36), text, visual_label(text)))

    directory.mkdir(parents=True)
    source = directory / "source.pdf"
    image.save(source, resolution=288, quality=95)
    page = Page("p1", width, height, lines, [], [], [], source=Source(str(source.resolve()), 0, 4))
    write_searchable_pdf([page], directory, directory / "searchable.pdf")
    (directory / "expected.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")


def check(directory):
    from eval.pdf.compare import get_text, normalize
    from waraqa.alphabet import strip_diacritics

    for reader, (text,) in get_text(directory / "searchable.pdf"):
        if normalize(PHRASE) not in normalize(text) or normalize("عَليٌّ البَابَ ثُمَّ") not in normalize(text):
            raise SystemExit(f"{reader} did not recover the marked words")
        if reader in ("MuPDF", "PDF.js") and QUOTE not in text:
            raise SystemExit(f"{reader} did not recover the literal quotation")
        if "صاحب الكتاب" not in strip_diacritics(normalize(text)):
            raise SystemExit(f"{reader} joined words across a double space")
        print(f"{reader} passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New output directory")
    parser.add_argument("font", type=Path, help="Path to Amiri-Regular.ttf")
    parser.add_argument("--check", action="store_true", help="Require the four local readers to recover the samples")
    args = parser.parse_args()
    generate(args.directory, args.font)
    if args.check:
        check(args.directory)
