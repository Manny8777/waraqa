"""Find isolated horizontal marks missed by the text detector in ruled tables."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from statistics import median

import cv2
import numpy as np

from ..ocr import Recognition, Waraqa
from .geometry import Box, center, contains_center, intersection_area
from .line_crop import line_crop
from .table_structure import Opening, printed_grid


def _components(gray: np.ndarray, cell: Opening, threshold: float):
    x, y, right, bottom = cell.box
    ink = (gray[y:bottom, x:right] <= threshold).astype(np.uint8)
    stats = cv2.connectedComponentsWithStats(ink)[2]
    return [tuple(map(int, s)) for s in stats[1:] if s[4] > 3]


def _peer_bands(gray: np.ndarray, peers: list[tuple[Opening, Box]], threshold: float) -> list[tuple[float, float]]:
    # OCR boxes include generous margins. Baseline marks such as tatweel
    # should fall below the middle of the other cells' actual ink.
    bands = []
    for other, _ in peers:
        marks = _components(gray, other, threshold)
        if marks:
            start = other.box[1] + min(m[1] for m in marks)
            end = other.box[1] + max(m[1] + m[3] for m in marks)
            inset = 0.2 * (end - start)
            bands.append((start + inset, end - inset))
    return bands


def _candidate(gray: np.ndarray, cell: Opening, threshold: float, typical: float, baseline: float) -> Box | None:
    parts = _components(gray, cell, threshold)
    if len(parts) != 1:
        return None
    x, y, w, h, pixels = parts[0]
    left, top, right, bottom = cell.box
    width = right - left
    height = bottom - top
    if w < max(6, 4 * h) or pixels < 0.75 * w * h or w > width / 3:
        return None
    if min(x, width - x - w) < max(4, 0.04 * width) or min(y, height - y - h) < 0.15 * height:
        return None
    cy = top + y + h / 2
    if w > 0.65 * typical or abs(cy - baseline) > 0.25 * typical:
        return None
    half = max(0.8 * w, 0.35 * typical) / 2
    return left + x, max(top, cy - half), left + x + w, min(bottom, cy + half)


def dash_candidates(gray: np.ndarray, tables: Sequence[Box], boxes: list[Box]) -> Iterator[tuple[Box, np.ndarray]]:
    for table in tables:
        grid = printed_grid(gray, table)
        if not grid:
            continue
        for row in grid.rows:
            if len(row) < 3:
                continue
            top, bottom = row[0].box[1], row[0].box[3]
            nearby = [b for b in boxes if top < center(b)[1] < bottom]
            peers = []
            empty = []
            for cell in row:
                hits = [b for b in nearby if contains_center(cell.box, b)]
                if not hits:
                    empty.append(cell)
                elif len(hits) == 1:
                    peers.append((cell, hits[0]))
            if len(peers) < 2:
                continue
            typical = median(b[3] - b[1] for _, b in peers)
            baseline = median(center(b)[1] for _, b in peers)
            bands = None
            for cell in empty:
                b = _candidate(gray, cell, grid.threshold, typical, baseline)
                if not b or any(intersection_area(b, other) for other in boxes):
                    continue
                if sum(contains_center(t, b) for t in tables) != 1:
                    continue
                if bands is None:
                    bands = _peer_bands(gray, peers, grid.threshold)
                if sum(lo < center(b)[1] < hi for lo, hi in bands) < 2:
                    continue
                x, y, right, bottom = cell.box
                local = b[0] - x, b[1] - y, b[2] - x, b[3] - y
                yield b, line_crop(gray[y:bottom, x:right], local)


def read_dashes(
    reader: Waraqa, gray: np.ndarray, tables: Sequence[Box], boxes: list[Box]
) -> list[tuple[Box, Recognition]]:
    candidates = list(dash_candidates(gray, tables, boxes))
    if not candidates:
        return []
    marks = reader.recognize([crop for _, crop in candidates], crop=False, split=False)
    return [(b, r) for (b, _), r in zip(candidates, marks) if r.text in ("-", "–", "—") and r.confidence >= 0.4]
