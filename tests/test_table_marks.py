"""Isolated symbols in a retained table, with the normal line detector unchanged."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from waraqa.book.analyze import build_page, detect
from waraqa.book.layout_detector import Region
from waraqa.ocr import Recognition

BOX = (20, 20, 500, 180)
TABLE = Region("table", BOX, 0.98)
PEERS = [(38, 36, 125, 88), (385, 36, 447, 88)]
BODY = (70, 210, 330, 245)


def drawing(mark):
    g = np.full((280, 520), 221, np.uint8)
    for x in (20, 180, 340, 500):
        g[19:182, x - 1 : x + 2] = 5
    for y in (20, 100, 180):
        g[y - 1 : y + 2, 19:502] = 5
    for x in [50, 74, 108, 390, 425]:
        g[47:76, x : x + 4] = 12
    if mark:
        x, y, w, h = mark
        g[y : y + h, x : x + w] = 10
    return Image.fromarray(g)


class Reader:
    def __init__(self, mark, confidence=0.6):
        self.mark = Recognition(mark, mark, confidence)
        self.calls = 0

    def recognize(self, crops, **options):
        self.calls += 1
        if self.calls == 1:
            return [Recognition("٩", "٩", 0.9)] * len(crops)
        return [self.mark] * len(crops)


def read(shape=(226, 60, 24, 2), *, regions=None, mark="-", confidence=0.6, boxes=None):
    image = drawing(shape)
    model = SimpleNamespace(
        reader=Reader(mark, confidence),
        english=None,
        layout=SimpleNamespace(detect=lambda im: [TABLE] if regions is None else regions),
    )
    return detect(model, image, boxes=boxes if boxes is not None else list(PEERS))


@pytest.mark.parametrize("mark", ["-", "–", "—"])
def test_append_only_recognized_mark_and_leave_body_alone(mark):
    boxes = [BODY, *PEERS]
    det = read(mark=mark, boxes=boxes)
    assert boxes == [BODY, *PEERS]
    assert det.boxes[:3] == boxes and det.texts == ["٩", "٩", "٩", mark]
    assert det.visuals == det.texts
    assert det.boxes[-1][0] == 226 and det.boxes[-1][2] == 250
    image = drawing((226, 60, 24, 2))
    couplets = SimpleNamespace(pairs=lambda *args: [])
    original = build_page("p", image, read(None, boxes=boxes), couplets).page
    result = build_page("p", image, det, couplets).page
    assert original.lines[0] == result.lines[0]
    assert result.assets[0].cells == [["٩", mark, "٩"]]


@pytest.mark.parametrize("mark,confidence", [("", 1), ("_", 0.95), ("ـ", 0.95), ("−", 0.95), (".", 0.95), ("-", 0.39)])
def test_rejected_reading_does_not_add_a_line(mark, confidence):
    assert read(mark=mark, confidence=confidence).boxes == PEERS


@pytest.mark.parametrize(
    "shape",
    [None, (180, 60, 25, 2), (190, 23, 18, 2), (196, 61, 2, 2), (238, 48, 13, 22), (220, 74, 24, 2), (230, 60, 75, 3)],
)
def test_empty_cells_border_stubs_specks_digits_and_low_marks_are_ignored(shape):
    assert read(shape).boxes == PEERS


def test_suppressed_tables_and_empty_context_cannot_add_body_text():
    for regions in [[], [Region("table", BOX, 0.3)], [Region("picture", BOX, 1), TABLE]]:
        assert read(regions=regions).boxes == PEERS
    assert read(boxes=PEERS[:1]).boxes == PEERS[:1]
    already = [*PEERS, (226, 53, 250, 69)]
    assert read(boxes=already).boxes == already
    assert read(regions=[TABLE, TABLE]).texts == ["٩", "٩", "-"]


def test_second_mark_blocks_recovery_and_preserves_english_indices():
    page = drawing((226, 60, 24, 2))
    page.paste(0, (268, 53, 278, 62))
    reader = Reader("-")
    model = SimpleNamespace(reader=reader, english=None, layout=SimpleNamespace(detect=lambda im: [TABLE]))
    assert detect(model, page, boxes=list(PEERS)).boxes == PEERS

    def recognize(crops, **options):
        if len(crops) == 1:
            return [Recognition("—", "—", 0.85)]
        return [Recognition("English", "English", 0.55), Recognition("٩", "٩", 0.9), Recognition("٩", "٩", 0.9)]

    model.reader = SimpleNamespace(recognize=recognize)
    model.english = SimpleNamespace(read=lambda crop: ("English text", 0.99))
    result = detect(model, drawing((226, 60, 24, 2)), boxes=[BODY, *PEERS])
    assert result.english == {0}
    assert result.texts == ["English text", "٩", "٩", "—"]
