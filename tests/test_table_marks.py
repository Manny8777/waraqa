"""Isolated symbols in a retained table, with the normal line detector unchanged."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from waraqa.book.analyze import build_page, detect
from waraqa.book.layout_detector import Region
from waraqa.book.roles import Role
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
    for x in (50, 390):
        g[47:76, x : x + 4] = 12
    g[220:236, 80:311] = 5
    if mark:
        x, y, w, h = mark
        g[y : y + h, x : x + w] = 10
    return Image.fromarray(g)


class Reader:
    def __init__(self, mark="-", confidence=0.6, *, originals=None):
        self.originals = originals
        self.mark = Recognition(mark, mark, confidence)
        self.calls = 0

    def recognize(self, crops, **options):
        self.calls += 1
        if self.calls == 1:
            return [Recognition(t, t, 0.9) for t in (self.originals or ["٩"] * len(crops))]
        return [self.mark] * len(crops)


def models(reader, regions=None):
    layout = SimpleNamespace(detect=lambda im: [TABLE] if regions is None else regions)
    return SimpleNamespace(reader=reader, english=None, layout=layout)


def read(shape=(226, 60, 24, 2), *, regions=None, mark="-", confidence=0.6, boxes=None):
    boxes = list(PEERS) if boxes is None else boxes
    reader = Reader(mark, confidence, originals=["هذا نص عربي" if b == BODY else "٩" for b in boxes])
    return detect(models(reader, regions), drawing(shape), boxes=boxes)


@pytest.mark.parametrize("mark", ["-", "–", "—"])
def test_append_only_recognized_mark_and_leave_body_alone(mark):
    boxes = [BODY, *PEERS]
    det = read(mark=mark, boxes=boxes)
    assert boxes == [BODY, *PEERS]
    assert det.boxes[:3] == boxes and det.texts == ["هذا نص عربي", "٩", "٩", mark]
    assert det.visuals == det.texts
    assert det.boxes[-1][0] == 226 and det.boxes[-1][2] == 250
    image = drawing((226, 60, 24, 2))
    couplets = SimpleNamespace(pairs=lambda *args: [])
    original = build_page("p", image, read(None, boxes=boxes), couplets).page
    result = build_page("p", image, det, couplets).page
    assert original.lines[0] == result.lines[0]
    assert result.lines[0].role == Role.BODY
    assert [i for i in result.order if i < len(boxes)] == original.order
    assert result.assets[0].cells == [["٩", mark, "٩"]]


@pytest.mark.parametrize("mark,confidence", [("", 1), ("_", 0.95), ("ـ", 0.95), ("−", 0.95), (".", 0.95), ("-", 0.39)])
def test_rejected_reading_does_not_add_a_line(mark, confidence):
    assert read(mark=mark, confidence=confidence).boxes == PEERS


@pytest.mark.parametrize(
    "shape",
    [
        None,
        (180, 60, 25, 2),
        (190, 23, 18, 2),
        (196, 61, 2, 2),
        (238, 48, 13, 22),
        (220, 74, 24, 2),
        (230, 60, 75, 3),
        (186, 60, 22, 2),
        (220, 60, 36, 2),
    ],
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


def test_second_mark_blocks_recovery_before_a_second_reader_call():
    page = drawing((226, 60, 24, 2))
    page.paste(0, (268, 66, 278, 75))
    reader = Reader("-")
    assert detect(models(reader), page, boxes=list(PEERS)).boxes == PEERS
    assert reader.calls == 1


def test_preserve_english_indices_and_recognized_visual():
    def recognize(crops, **options):
        if len(crops) == 1:
            return [Recognition("—", "visual", 0.4)]
        return [Recognition("English", "English", 0.55), Recognition("٩", "٩", 0.9), Recognition("٩", "٩", 0.9)]

    model = models(SimpleNamespace(recognize=recognize))
    model.english = SimpleNamespace(read=lambda crop: ("English text", 0.99))
    result = detect(model, drawing((226, 60, 24, 2)), boxes=[BODY, *PEERS])
    assert result.english == {0}
    assert result.visuals[-1] == "visual"
    assert result.texts == ["English text", "٩", "٩", "—"]


def test_small_text_region_inside_a_table_cannot_receive_a_dash():
    nested = Region("text", (180, 20, 340, 100), 0.75)
    assert read(regions=[TABLE, nested]).boxes == PEERS


def test_existing_line_overlapping_from_another_row_blocks_the_mark():
    boxes = [*PEERS, (226, 65, 250, 155)]
    assert read(boxes=boxes).boxes == boxes


def test_mark_must_be_in_its_own_table_even_when_two_regions_match_the_frame():
    g = np.full((100, 140), 221, np.uint8)
    for x in (20, 52, 84, 115):
        g[19:81, x - 1 : x + 2] = 5
    for y in (20, 49, 79):
        g[y - 1 : y + 2, 19:117] = 5
    for x in (35, 99):
        g[23:35, x : x + 4] = 12
    g[27, 62:70] = 10
    regions = [Region("table", (28, 28, 108, 72), 0.98), Region("table", (14, 14, 122, 86), 0.96)]
    model = models(Reader(), regions)
    boxes = [(26, 22, 46, 38), (90, 22, 110, 38)]
    result = detect(model, Image.fromarray(g), boxes=boxes)
    assert result.texts == ["٩", "٩", "-"]


def test_clipping_the_crop_cannot_lift_a_low_mark_into_the_peer_band():
    g = np.full((140, 520), 221, np.uint8)
    for x in (20, 180, 340, 500):
        g[19:106, x - 1 : x + 2] = 5
    for y in (20, 62, 104):
        g[y - 1 : y + 2, 19:502] = 5
    for x in (50, 394):
        g[28:56, x : x + 4] = 12
    g[50:52, 220:253] = 10
    table = Region("table", (20, 20, 500, 104), 0.98)
    model = models(Reader(), [table])
    boxes = [(38, 15, 125, 67), (385, 15, 447, 67)]
    assert detect(model, Image.fromarray(g), boxes=boxes).boxes == boxes


@pytest.mark.parametrize("y,expected", [(54, ["-"]), (62, []), (66, [])])
def test_descenders_do_not_lower_the_baseline_for_word_peers(y, expected):
    image = drawing((226, y, 24, 2))
    image.paste(5, (50, 62, 94, 64))

    model = models(Reader(originals=["جميع", "٩"]))
    assert detect(model, image, boxes=list(PEERS)).texts[2:] == expected


def test_a_dash_cannot_reclassify_the_page_as_a_picture():
    image = Image.new("L", (520, 900), 221)
    image.paste(drawing((226, 60, 24, 2)))
    body = [(50, y, 470, y + 34) for y in range(240, 800, 70)]
    for _, y, _, _ in body:
        image.paste(30, (60, y + 8, 460, y + 26))
    peers = [*PEERS, (40, 112, 130, 166), (212, 112, 293, 166), (360, 112, 450, 166)]
    picture = Region("picture", (0, 0, *image.size), 0.88)

    reader = Reader(originals=["هذا نص عربي"] * len(body) + ["٩"] * len(peers))
    model = models(reader, [TABLE, picture])
    result = detect(model, image, boxes=body + peers)
    page = build_page("p", image, result, SimpleNamespace(pairs=lambda *args: [])).page
    assert [a.label for a in page.assets] == ["table"]
    assert all(line.role == Role.BODY for line in page.lines[: len(body)])
    assert result.boxes == body + peers


def test_hollow_marks_and_unreadable_neighbors_do_not_supply_evidence():
    hollow = drawing((226, 60, 24, 5))
    hollow.paste(221, (227, 61, 249, 64))
    assert detect(models(Reader()), hollow, boxes=list(PEERS)).boxes == PEERS
    unreadable = models(Reader(originals=["٩", ""]))
    assert detect(unreadable, drawing((226, 60, 24, 2)), boxes=list(PEERS)).boxes == PEERS


def test_the_entire_stroke_must_clear_the_peer_baseline():
    assert read((226, 61, 24, 4)).texts[-1] == "-"
    assert read((226, 67, 24, 4)).boxes == PEERS


def test_a_wide_descending_curve_is_not_a_reliable_word_baseline():
    image = drawing((226, 72, 24, 2))
    for x in (50, 390):
        image.paste(12, (x, 70, x + 52, 72))
        image.paste(12, (x - 10, 80, x + 62, 82))
    for peers in [["على", "في"], ["كلي", "١٬٢٠٠"], ["٩", "٩"]]:
        model = models(Reader(originals=peers))
        assert detect(model, image, boxes=list(PEERS)).boxes == PEERS


@pytest.mark.parametrize("contact", [(50, 76, 54, 99), (21, 60, 50, 63)])
def test_a_peer_joined_to_the_border_does_not_supply_a_baseline(contact):
    image = drawing((226, 60, 24, 2))
    image.paste(10, contact)
    assert detect(models(Reader()), image, boxes=list(PEERS)).boxes == PEERS


def test_two_lower_peers_cannot_overrule_an_aligned_numeric_peer():
    g = np.full((200, 660), 221, np.uint8)
    for x in (20, 170, 320, 470, 620):
        g[19:182, x - 1 : x + 2] = 5
    for y in (20, 100, 180):
        g[y - 1 : y + 2, 19:622] = 5
    boxes = [(x - 15, 36, x + 30, 88) for x in (66, 212, 523)]
    for x in (66, 212):
        g[48:81, x : x + 6] = 12
    g[41:65, 523:529] = 12
    g[66:68, 385:409] = 12
    table = Region("table", (20, 20, 620, 180), 0.99)
    assert detect(models(Reader(), [table]), Image.fromarray(g), boxes=boxes).boxes == boxes


def test_a_numeric_peer_with_a_dropped_separator_cannot_supply_a_baseline():
    image = drawing((226, 72, 24, 2))
    image.paste(12, (380, 80, 452, 82))  # a low final curve in the other peer
    image.paste(12, (60, 90, 64, 93))  # a separator missing from the reading
    model = models(Reader(originals=["٩", "على"]))
    assert detect(model, image, boxes=list(PEERS)).boxes == PEERS


@pytest.mark.parametrize("y,expected", [(62, ["-"]), (72, [])])
def test_one_low_digit_cannot_pull_down_the_numeric_baseline(y, expected):
    image = drawing((226, y, 24, 2))
    image.paste(12, (380, 80, 452, 82))
    image.paste(12, (66, 47, 70, 76))
    image.paste(12, (82, 47, 86, 91))
    model = models(Reader(originals=["٩٩٩", "على"]))
    assert detect(model, image, boxes=list(PEERS)).texts[2:] == expected
