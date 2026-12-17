# Searchable PDF text comparison

Compare two exports against the same OCR. This isolates text extraction from recognition errors. Use pages from one scanned PDF with one OCR record per exported page and keep their order unchanged. Visible native text or skipped images can invalidate the comparison.

## Reproduce issue 5

The source was Waqfeya book 00552, *Riyadh al-Salihin*, al-Fahl edition, from [ieasybooks-org/waqfeya-library](https://huggingface.co/datasets/ieasybooks-org/waqfeya-library/tree/6baff87f74cd3c53a6f3495d25c55b706cb55af8). The SHA-256 of the PDF was `82f17e0c21b5a37d118de23236133fff06a881ed76543ced7facbddc34c1ef05`. Use a local copy. The original sample used one-based pages 16, 26, 41, 61 and 101. The second sample used 36, 49, 84, 106, 205, 278, 378, 486, 514 and 537. Omit the `pages` argument for the full 552-page comparison.

In the baseline environment (commit `71d8b29`), run this once with the source PDF and the Waraqa v1 models. Use absolute paths for the source and the output so both environments can read the cache.

```python
from waraqa.book import convert, load_models

convert("/path/to/book.pdf", "/path/to/cache", pages=[16, 26, 41, 61, 101], models=load_models(version="v1", threads=2))
```

In the candidate checkout install the development dependencies and re-export the cached lines to a new path. Keep the source PDF available. The evaluation used Python 3.12, PyMuPDF 2.2, pypdfium2 5.15.2, Poppler 26.01.0 (`pdftotext` on PATH), Node 25 and PDF.js 6.5.438.

```sh
python -m pip install -e '.[dev]' pymupdf==2.2 pypdfium2==5.15.2
python - <<'PY'
from waraqa.book import load_pages
from waraqa.book.searchable_pdf import write_searchable_pdf

cache = "/path/to/cache"
write_searchable_pdf(load_pages(cache), cache, "candidate.pdf")
PY
npm install --prefix eval/pdf --no-save --no-package-lock pdfjs-dist@6.5.438
python eval/pdf/compare.py /path/to/cache /path/to/cache/searchable.pdf candidate.pdf
```

The counts compare multisets on each page, including repeats. Words and consecutive six-word passages use NFC, ignore Unicode format characters and collapse whitespace. They keep punctuation and vowel marks. Arabic-Indic digit sequences use the raw text and retain digit order within each sequence. A loss is a previously matched occurrence that no longer matches. The reporter's 25 queries were unavailable, so these passage counts cover all windows in the cached lines. Inspect raw text, line breaks, selection rectangles and literal searches separately. The regression tests exercise the reported quotation and line endings with synthetic pages.

## Limits

MuPDF can reverse Arabic-Indic numbers, mirror brackets or move a final mark to the start of the first line in a text object. PDFium can place a final mark after punctuation. In any reader, a line ending in a mark can gain one trailing space. PDFKit requires macOS and is outside this four-reader comparison.

Rotated pages and lines containing Latin letters, ASCII or Persian digits, or explicit formatting characters such as ZWNJ and RLM retain the fixed-width layout. The same fallback applies to runs of three or more spaces, repeated spaces against a hyphen, and marks that would overlap by half the font size or more. The font size depends on the median line height on the page.
