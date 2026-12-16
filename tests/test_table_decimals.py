"""Protect the printed separator and digit order in short table readings."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from waraqa.book.analyze import detect
from waraqa.book.decimals import decisions
from waraqa.book.layout_detector import Region
from waraqa.ocr import RECOGNIZE_WINDOW, Recognition


def token(*, frame=False):
    page = np.full((70, 100), 230, np.uint8)
    page[18:35, 22:32] = 14
    page[15:33, 59:70] = 14
    for j in range(14):
        left = 45 - j // 3
        page[29 + j, left : left + 3] = 14
    if frame:
        page[3:67, 87:90] = 14
        page[58:61, 5:94] = 14
    return page


def read(text, confidence=0.95):
    return Recognition(text, text, confidence)


class Reader:
    def __init__(self, results):
        self.output = iter(results)
        self.sizes = []

    def recognize(self, crops, *, crop, split):
        views = list(crops)
        self.sizes.append(len(views))
        return [next(self.output) for _ in views]


def retry(original, probes, image=None):
    crop = token() if image is None else image
    return next(decisions(Reader(probes), [crop], [read(original)])).reading


@pytest.mark.parametrize("value,base", [("٥٫٤", "٤ره"), ("٥٫٢", "٥٢"), ("٥٫٠", ".."), ("٥٫١", "١ر٥")])
def test_return_a_whole_agreeing_reading_from_a_framed_crop(value, base):
    image = token(frame=True)
    prior = image.copy()
    best = Recognition(value, "visual", 0.91)
    assert retry(base, [read("٠ ر٥"), read(value, 0.81), best], image) == best
    assert np.array_equal(image, prior)


@pytest.mark.parametrize("alternative", ["٥٬٢", "٥،٢", "٥,٢", "5.2", "٥.٢", "٥٣", "٢٥", "٢٫٥", "٥ر٢"])
def test_do_not_override_conflicting_readings(alternative):
    good = read("٥٫٢")
    assert retry("٥٢", [good, good, read(alternative)]) is None
    if alternative != "٥ر٢":
        assert retry(alternative, [good] * 3) is None


def test_single_or_low_confidence_probe_and_wrong_glyph_count_are_insufficient():
    for answers in [[read("٥٫٢"), read("٥٫٢", 0.74), read("")], [read("٥٫٢٣")] * 3, [read("5.2")] * 3]:
        assert retry("٥٢", answers) is None


def test_abstain_on_paper_noise_flooded_mark_missing_mark_or_joined_ink():
    flooded = token()
    flooded[29:43, 41:48] = 0
    touching = token()
    touching[32, 31:44] = 0
    plain = token()
    plain[:, 33:57] = 230
    for img in [plain, flooded, touching, np.full((65, 86), 240, np.uint8), np.empty((0, 0), np.uint8)]:
        assert retry("٥٢", [], img) is None


def test_many_table_crops_stay_aligned_with_skipped_entries_and_reader_batches():
    count = RECOGNIZE_WINDOW + 5
    crops = [c for _ in range(count) for c in (token(), np.full((30, 55), 240, np.uint8))]
    expected = [f"٥٫{i}" for i in ("٠١٢٣٤٥٦٧٨٩" * count)[:count]]
    reader = Reader([read(t) for t in expected for _ in range(3)])
    result = list(decisions(reader, crops, [read("")] * len(crops)))
    assert [d.reading.text if d.reading else "" for d in result] == [s for t in expected for s in (t, "")]
    assert max(reader.sizes) <= RECOGNIZE_WINDOW


def test_identical_crops_in_prose_and_rejected_tables_are_not_retried():
    raw = Image.fromarray(np.vstack([token(), token()]))
    boxes = [(18, 9, 78, 52), (18, 79, 78, 122)]
    for score in [0.35, 0.99]:
        region = Region("table", (1, 1, 98, 64), score)
        reader = Reader([read("٥٢")] * 2 + [read("٥٫٢")] * 3)
        models = SimpleNamespace(reader=reader, english=None, layout=SimpleNamespace(detect=lambda im, r=region: [r]))
        found = detect(models, raw, boxes=boxes)
        assert found.texts == found.visuals == (["٥٫٢", "٥٢"] if score == 0.99 else ["٥٢"] * 2)


def test_tilted_frame_is_removed_without_dropping_a_tall_peripheral_digit():
    image = token()
    for i in range(5, 65):
        left = 86 + i // 12
        image[i, left : left + 3] = 0
    assert retry("٥٢", [read("٥٫٢")] * 3, image).text == "٥٫٢"
    close = token()[11:48, :].copy()
    close[4:32, 6:10] = 0
    assert retry("٥٢", [read("٥٫٢")] * 3, close) is None


def test_retry_does_not_change_an_existing_decimal_or_guess_a_three_digit_group():
    assert retry("٥٫٢", []) is None
    grouped = token()
    grouped[18:34, 75:81] = 14
    grouped[17:34, 85:91] = 14
    assert retry("١٢٣٤", [], grouped) is None
