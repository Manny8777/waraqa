"""Compare the same logical OCR records to a pair of searchable PDFs."""

import argparse
import json
import re
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path

from waraqa.book import load_pages


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", "".join(c for c in text if unicodedata.category(c) != "Cf")).split())


def windows(text, n):
    words = text.split()
    return Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def digits(text):
    return Counter(re.findall("[٠-٩]+", text))


def get_text(path):
    import pymupdf
    import pypdfium2

    with pymupdf.open(path) as pdf:
        pages = [page.get_text() for page in pdf]
    yield "MuPDF", pages
    with pypdfium2.PdfDocument(path) as doc:
        items = []
        for page in doc:
            tp = page.get_textpage()
            items.append(tp.get_text_bounded())
            tp.close()
            page.close()
    yield "PDFium", items
    yield "Poppler", subprocess.check_output(["pdftotext", str(path), "-"]).decode().split("\f")[:-1]
    js = Path(__file__).with_name("extract.mjs")
    yield "PDF.js", json.loads(subprocess.check_output(["node", str(js), str(path)]).decode().splitlines()[-1])


def metrics(text):
    normalized = normalize(text)
    return {"words": windows(normalized, 1), "six words": windows(normalized, 6), "numbers": digits(text)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ocr", type=Path)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    args = p.parse_args()
    records = load_pages(args.ocr)
    refs = [metrics(" ".join(line.text for line in page.in_order())) for page in records]
    if not refs:
        p.error("The OCR cache has no pages")
    for (reader, old), (_, new) in zip(get_text(args.before), get_text(args.after), strict=True):
        print(reader)
        totals = Counter()
        for ref, x, y in zip(refs, old, new, strict=True):
            left, right = metrics(x), metrics(y)
            for name, expected in ref.items():
                a = left[name] & expected
                b = right[name] & expected
                totals[name, "before"] += a.total()
                totals[name, "after"] += b.total()
                totals[name, "total"] += expected.total()
                totals[name, "lost"] += (a - b).total()
        for name in refs[0]:
            print(
                name,
                totals[name, "before"],
                "->",
                totals[name, "after"],
                "/",
                totals[name, "total"],
                "lost",
                totals[name, "lost"],
            )


if __name__ == "__main__":
    main()
