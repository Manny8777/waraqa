"""Tests for line preprocessing, contrast normalization, dark-mode inversion, and line cropping."""

from __future__ import annotations

import numpy as np

from waraqa.ocr import (
    LINE_HEIGHT,
    _batches,
    line_crops,
    normalize_contrast,
    preprocess,
    scale_to_height,
    trim_margins,
)


def test_normalize_contrast_inverts_dark_background():
    # Light strokes on a dark background -> dark strokes on a light paper background
    img = np.full((40, 200), 25, dtype=np.uint8)
    img[14:26, 20:180] = 235
    norm = normalize_contrast(img, gentle=True)
    assert norm[0, 0] > 180
    assert norm[20, 100] < 80
    # preprocess(crop=False) must also invert dark-background lines so paper≈0 and ink≈1
    ink = preprocess(img, crop=False)
    assert ink[0, 0] < 0.2
    assert ink[ink.shape[0] // 2, ink.shape[1] // 2] > 0.7


def test_line_crops_preserves_thin_1px_strokes_at_low_dpi():
    # 72-DPI tiny line (h=22px) with a 1px vertical stem (e.g. Arabic Alef) near the right edge
    img = np.full((22, 120), 255, dtype=np.uint8)
    img[5:17, 15:90] = 20
    img[5:17, 108] = 20  # isolated 1px Alef stem on the right
    crops = line_crops(img, split=False)
    assert len(crops) == 1
    # Ensure the isolated 1px Alef was not erased by median blur or cropped away
    assert crops[0].shape[1] >= 95


def test_line_crops_splits_multiline_and_keeps_margins():
    canvas = np.full((120, 240), 245, dtype=np.uint8)
    # Two distinct horizontal text bands
    canvas[20:40, 20:220] = 20
    canvas[75:95, 30:210] = 20
    crops = line_crops(canvas, split=True)
    assert len(crops) == 2
    for c in crops:
        scaled = scale_to_height(c, LINE_HEIGHT)
        assert scaled.shape[0] == LINE_HEIGHT
        assert scaled.dtype == np.float32
        assert scaled.max() > 0.5


def test_trim_margins_and_batches():
    canvas = np.full((200, 400), 250, dtype=np.uint8)
    canvas[90:110, 150:250] = 10
    trimmed = trim_margins(canvas)
    assert trimmed.shape[0] < canvas.shape[0]
    assert trimmed.shape[1] < canvas.shape[1]

    inputs = [np.zeros((48, w), np.float32) for w in (100, 400, 120, 380, 1000)]
    groups = list(_batches(inputs))
    assert sorted(i for g in groups for i in g) == list(range(len(inputs)))
