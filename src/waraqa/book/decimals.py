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
DELIMITER = re.compile(r"[()\[\]{}|+±−%٪–—-]")
ALTERNATIVE = re.compile(r"\d[^\d\s٫]\d")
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
    paper: int


def _frame(component: np.ndarray) -> bool:
    # A real rule continues almost across the crop. A pair of brackets
    # or a digit touching a rule must not disappear with the border.
    height, width = component.shape
    ys, xs = np.nonzero(component)
    # The line crop adds side margins proportional to text height.
    # On wide crops, a quarter of the width can include enclosing bars.
    margin = min(height, width) // 4
    covered = np.zeros(len(xs), dtype=bool)
    for along, across, length, breadth in ((xs, ys, width, height), (ys, xs, height, width)):
        for side in (across < margin, across >= breadth - margin):
            counts = np.bincount(along[side], minlength=length)
            if np.count_nonzero(counts) < 0.8 * length:
                continue
            # Corners and attached digits must not pull the fitted line
            # toward ink that would then be discarded with the frame.
            thickness = int(np.percentile(counts[counts > 0], 10))
            thin = (counts > 0) & (counts <= thickness + 1)
            if thickness > 0.1 * breadth or np.count_nonzero(thin) < 0.7 * length:
                continue
            fit = side & thin[along]
            slope, intercept = np.polyfit(along[fit], across[fit], 1)
            if abs(slope) > 0.1:
                continue
            # Only a sloping rule needs a pixel of rasterization leeway.
            # A straight rule must keep the same width away from corners.
            tilted = abs(slope) * length >= 1
            if not tilted and np.ptp(counts[thin]):
                continue
            radius = (thickness - 1) / 2 + (1 if tilted else 0.5)
            covered |= side & (np.abs(across - slope * along - intercept) <= radius)
    return bool(covered.all())


def _parts(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    height, width = mask.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    parts = []
    borders = []
    core = labels[height // 4 : height - height // 4, width // 4 : width - width // 4]
    for k, (x, y, w, h, pixels) in enumerate(stats[1:].tolist(), 1):
        if pixels < 4:
            continue
        # A slightly tilted rule spans many scanlines. An L-shaped frame
        # may surround the number even though none of its ink touches it.
        long = h >= 0.7 * height or w >= 0.7 * width
        if long and pixels <= 0.12 * height * width and not (core == k).any():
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
            if not _frame(labels == k):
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
    mark = mask[top:bottom, left:right]
    # A letter between digits can have the same bounds as the separator.
    # Abstain if the widest stroke is only in the flaring lower curve.
    widths = mark.sum(axis=1)
    mid = len(widths) // 2
    if widths[:mid].max() < widths[mid:].max():
        return None
    density = float(mark.mean())
    return _Candidate(gray[y0:y1, x0:x1], len(parts), index, density, round(paper))


def _views(candidate: _Candidate) -> Iterator[np.ndarray]:
    height = len(candidate.ink)
    for v, h in MARGINS:
        yield np.pad(
            candidate.ink, ((round(v * height),) * 2, (round(h * height),) * 2), constant_values=candidate.paper
        )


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
        if DELIMITER.search(r.text) or PUNCTUATION.search(r.text):
            return Decision("other punctuation", density=c.density)
        # Spaces can split a number into separate bidi runs. Compare the
        # digits in their printed order before those runs are reordered.
        compact = "".join(r.visual.split())
        if compact.isdigit() and compact != digits:
            return Decision("other digits", density=c.density)
        if HAS_DECIMAL.search(compact) and compact != best.text:
            return Decision("other decimal", density=c.density)
    # A border in the original crop can itself produce a confident letter.
    # Keep a competing letter when it survives cropping out the borders.
    if any(r.confidence >= 0.9 and len(r.text) == c.count and ALTERNATIVE.search(r.text) for r in probes):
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
