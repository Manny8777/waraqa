from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from waraqa.book import PageOptions
from waraqa.book.analyze import Models, analyze_page
from waraqa.book.layout_detector import Region
from waraqa.ocr import Recognition

ROWS = [(20, y, 300, y + 50) for y in (50, 90, 130)]
PRIMARY = Recognition("هذا سطر", "رطس اذه", 0.45)
RETRY = Recognition("هذا سطر واضح", "حضاو رطس اذه", 0.92)


def _run(*, boxes=ROWS, original=PRIMARY, alternate=RETRY, dense=True, regions=(), english=None):
    gray = np.full((240, 360), 255, dtype=np.uint8)
    gray[:, 20] = np.arange(240)
    crops = []

    def recognize(images, *, crop, split):
        crops.append(images)
        if len(crops) == 1:
            strong = Recognition("يقول الكاتب", "بتاكلا لوقي", 0.98)
            return [original if i == 1 else strong for i in range(len(boxes))]
        return [alternate] * len(images)

    models = Models(
        reader=SimpleNamespace(recognize=recognize),
        lines=SimpleNamespace(detect=lambda image: list(boxes)),
        layout=SimpleNamespace(detect=lambda image: list(regions)),
        couplets=SimpleNamespace(pairs=lambda *args: []),
        english=english,
    )
    page = analyze_page(models, "page", Image.fromarray(gray), options=PageOptions(dense_lines=dense)).page
    return page, crops


def test_dense_reading_keeps_layout_and_only_sees_the_middle_strip():
    normal, original = _run(dense=False)
    result, attempts = _run()
    assert normal.lines[1].text == PRIMARY.text
    assert result.lines[1].text == RETRY.text and result.lines[1].visual == RETRY.visual
    normal.lines[1].text, normal.lines[1].visual = RETRY.text, RETRY.visual
    assert result.to_dict() == normal.to_dict()
    assert np.array_equal(original[0][1], attempts[0][1])
    [[strip]] = attempts[1:]
    assert strip.shape == (40, 280)
    assert np.array_equal(strip[:, 0], np.arange(95, 135))


@pytest.mark.parametrize(
    "boxes",
    [
        ROWS[:2],
        [*ROWS[:2], (305, 130, 600, 180)],
        [(0, 50, 160, 100), ROWS[1], (160, 130, 320, 180)],
        [ROWS[0], ROWS[1], (20, 169, 300, 219)],
        [*ROWS, ROWS[1]],
        [*ROWS, (3, 91, 355, 141)],
        [*ROWS, (145, 110, 165, 121)],
        [*ROWS, (25, 53, 293, 103)],
    ],
)
def test_ambiguous_neighbors_and_column_edges_skip_extra_inference(boxes):
    result, attempts = _run(boxes=boxes)
    assert result.lines[1].text == PRIMARY.text
    assert len(attempts) == 1


@pytest.mark.parametrize("label", ["code", "picture", "formula", "table", "ornament"])
def test_protected_layout_regions(label):
    result, _ = _run(regions=[Region(label, (85, 108, 110, 132), 0.95)])
    assert result.lines[1].text == PRIMARY.text


@pytest.mark.parametrize("text,confidence", [("ح", 0.1), ("(٣)", 0.35), ("كتاب ABC", 0.3), ("هذا سطر", 0.93)])
def test_short_latin_and_confident_lines_keep_the_first_reading(text, confidence):
    result, attempts = _run(original=Recognition(text, text, confidence))
    assert result.lines[1].text == text
    assert len(attempts) == 1


@pytest.mark.parametrize(
    "original, text, confidence",
    [
        ("هذا سطر", "هذا سطر جديد", 0.68),
        ("كلمة نادرة مكتملة", "هذا سطر", 0.99),
        ("قول المؤلف (٣)", "قول المؤلف كامل", 0.98),
        ("قول المؤلف ٣", "قول المؤلف ٤", 0.98),
        ("قول المؤلف", "قول المؤلف ٩", 0.97),
        ("هذا سطر", "هذا سطر D0", 0.99),
    ],
)
def test_confidence_alone_cannot_replace_reading(original, text, confidence):
    result, _ = _run(original=Recognition(original, "قديم", 0.61), alternate=Recognition(text, "بديل", confidence))
    assert result.lines[1].text == original and result.lines[1].visual == "قديم"


def test_english_fallback_decides_on_the_primary_crop():
    seen = []

    def read(crop):
        seen.append(crop)
        return "The English line", 0.86

    result, attempts = _run(english=SimpleNamespace(read=read))
    assert len(attempts) == 1 and np.array_equal(seen[0], attempts[0][1])
    assert result.lines[1].reader == "english"
    assert result.lines[1].text == "The English line"


def test_cli_enables_retry_for_books(monkeypatch, tmp_path):
    import importlib

    from waraqa import cli

    conversion = importlib.import_module("waraqa.book.convert")
    options = []

    def convert(*args, **kwargs):
        options.append(kwargs["options"])
        return SimpleNamespace(epub="", docx="", markdown="", text="", jsonl="", pdf=None, searchable_pdf=None)

    monkeypatch.setattr(conversion, "resolve_model_paths", lambda **kwargs: None)
    monkeypatch.setattr(conversion, "convert", convert)
    cli.main([str(tmp_path / "book.pdf"), "--dense-lines"])
    cli.main([str(tmp_path / "book.pdf")])
    assert [o.dense_lines for o in options] == [True, False]


@pytest.mark.parametrize(("before", "after"), [("١٢٫٥٠٠", "١٢٬٥٠٠"), ("-٣", "٣"), ("٣٪", "٣")])
def test_readings_with_numeric_values_keep_signs_and_separators(before, after):
    primary = Recognition(f"ورد في الحساب {before}", "قديم", 0.44)
    retry = Recognition(f"ورد في الحساب {after}", "جديد", 0.96)
    result, _ = _run(original=primary, alternate=retry)
    assert result.lines[1].text == primary.text


def test_midpoint_does_not_extend_into_formula():
    boxes = [(20, 27, 300, 77), ROWS[1], (20, 140, 300, 190)]
    page, attempts = _run(boxes=boxes, regions=[Region("formula", (60, 84, 280, 89), 0.98)])
    assert page.lines[1].text == PRIMARY.text and len(attempts) == 1


def test_retry_cannot_turn_a_column_edge_into_a_repeated_header():
    from waraqa.book.book_rules import fix_book

    boxes = [(20, 50, 230, 100), (20, 80, 230, 130), (20, 122, 230, 172)]
    different = Recognition("حرف صعب", "بعص فرح", 0.44)
    pages = [_run(boxes=boxes, original=primary)[0] for primary in (RETRY, different, RETRY)]
    fix_book(pages)
    assert [page.lines[1].text for page in pages] == [RETRY.text, different.text, RETRY.text]
    assert all(page.lines[1].role == "body" for page in pages)
