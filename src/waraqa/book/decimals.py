"""Ask the line reader for independent views of a possible printed Arabic decimal."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ..ocr import RECOGNIZE_WINDOW, Recognition, Waraqa, normalize_contrast

DECIMAL = re.compile(r"[٠-٩]+٫[٠-٩]+")
HAS_DECIMAL = re.compile(r"\d٫\d")
PUNCTUATION = re.compile(r"\d\s*[,،٬.]\s*\d")
MARGINS = ((0.2, 0.4), (1, 1), (1, 0.25))


@dataclass
class Decision:
    reason: str
    reading: Recognition | None = None
    density: float | None = None


@dataclass
class _Candidate:
    ink: np.ndarray
    count: int
    index: int
    density: float


def _parts(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    height, width = mask.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    parts = []
    borders = []
    for k, (x, y, w, h, pixels) in enumerate(stats[1:].tolist(), 1):
        if pixels < 4:
            continue
        # A slightly tilted rule spans many scanlines. An L-shaped frame
        # may surround the number even though none of its ink touches it.
        if (h >= 0.7 * height or w >= 0.7 * width) and pixels <= 0.12 * height * width:
            core = labels[height // 4 : height - height // 4, width // 4 : width - width // 4]
            if not (core == k).any():
                borders.append(k)
                continue
        parts.append((x, y, x + w, y + h))
    if not 3 <= len(parts) <= 12:
        return []
    parts.sort()
    if any(a[2] > b[0] for a, b in zip(parts, parts[1:])):
        return []
    if borders:
        left, right = parts[0][0], parts[-1][2]
        top, bottom = min(b[1] for b in parts), max(b[3] for b in parts)
        # A tall digit in a tight crop can reach both peripheral bands.
        # A rule must also extend well beyond the glyphs that would remain.
        for k in borders:
            _, _, w, h, _ = stats[k]
            if w < 1.5 * (right - left) and h < 1.5 * (bottom - top):
                return []
        if np.isin(labels[top:bottom, left:right], borders).any():
            return []
    return parts


def _candidate(crop: np.ndarray) -> _Candidate | None:
    height, width = crop.shape
    if not 8 <= height <= 512 or not 8 <= width <= min(5 * height, 1024):
        return None
    gray = normalize_contrast(crop, gentle=True)
    paper = float(np.percentile(gray, 90))
    dark = float(gray.min())
    if paper - dark < 24:
        return None
    mask = gray < 0.75 * paper + 0.25 * dark
    parts = _parts(mask)
    if not parts:
        return None
    x0, x1 = parts[0][0], parts[-1][2]
    y0, y1 = min(b[1] for b in parts), max(b[3] for b in parts)
    h = y1 - y0
    if h < 6:
        return None
    marks = []
    for i, (left, top, right, bottom) in enumerate(parts[1:-1], 1):
        a, b = parts[i - 1], parts[i + 1]
        mh = bottom - top
        if (
            top >= y0 + 0.34 * h
            and bottom == y1
            and mh >= 0.5 * h
            and right - left <= 0.75 * mh
            and min(left - a[2], b[0] - right) >= 0.1 * h
            and bottom - max(a[3], b[3]) >= 0.1 * h
            # Between two dot-sized neighbors even a comma looks tall.
            and mh <= max(a[3] - a[1], b[3] - b[1])
        ):
            marks.append(i)
    if len(marks) != 1 or len(parts) - marks[0] - 1 > 2:
        return None
    index = marks[0]
    left, top, right, bottom = parts[index]
    density = float(mask[top:bottom, left:right].mean())
    return _Candidate(gray[y0:y1, x0:x1], len(parts), index, density)


def _views(candidate: _Candidate):
    height = len(candidate.ink)
    for v, h in MARGINS:
        yield np.pad(candidate.ink, ((round(v * height),) * 2, (round(h * height),) * 2), constant_values=255)


def _choose(c: _Candidate, base: Recognition, probes: list[Recognition]) -> Decision:
    good = [
        r
        for r in probes
        if r.confidence >= 0.75
        and DECIMAL.fullmatch(r.text)
        and len(r.text) == c.count
        and r.text.index("٫") == c.index
    ]
    if len(good) < 2:
        return Decision("insufficient agreement", density=c.density)
    best = max(good, key=lambda r: r.confidence)
    digits = best.text.replace("٫", "")
    for r in [base, *probes]:
        if PUNCTUATION.search(r.text):
            return Decision("other punctuation", density=c.density)
        if r.text.isdigit() and r.text != digits:
            return Decision("other digits", density=c.density)
        if HAS_DECIMAL.search(r.text) and r.text != best.text:
            return Decision("other decimal", density=c.density)
    # A border in the original crop can itself produce a confident letter.
    # Keep a competing letter when it survives cropping out the borders.
    if any(r.confidence >= 0.9 and len(r.text) == c.count and re.search(r"\d[^\d\s٫]\d", r.text) for r in probes):
        return Decision("other letter", density=c.density)
    return Decision("accepted", best, c.density)


def decisions(reader: Waraqa, crops: Sequence[np.ndarray], orig: Sequence[Recognition]) -> Iterator[Decision]:
    """One decision per input. Only a complete, unmodified model reading may win."""
    if len(crops) != len(orig):
        raise ValueError("Expected one reading per crop")
    window = RECOGNIZE_WINDOW // len(MARGINS)
    for start in range(0, len(crops), window):
        batch: list[_Candidate | Decision] = []
        for crop, base in zip(crops[start : start + window], orig[start : start + window], strict=True):
            if HAS_DECIMAL.search(base.text):
                batch.append(Decision("already decimal"))
                continue
            item = _candidate(crop)
            if item is None:
                batch.append(Decision("shape"))
            elif item.density > 2 / 3:
                batch.append(Decision("flooded", density=item.density))
            else:
                batch.append(item)
        pending = [item for item in batch if isinstance(item, _Candidate)]
        inputs = (view for c in pending for view in _views(c))
        results = iter(reader.recognize(inputs, crop=False, split=False)) if pending else iter(())
        for i, item in enumerate(batch, start):
            if isinstance(item, Decision):
                yield item
            else:
                yield _choose(item, orig[i], [next(results) for _ in MARGINS])
