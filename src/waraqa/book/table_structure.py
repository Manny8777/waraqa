"""Check a predicted table against closed, upright cells on the page."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np

from .geometry import Box, area, center, contains_center
from .table_rules import MIN_CONTRAST, PAD, table_crop
from .tables import Cell

Interior = tuple[int, int, int, int]


@dataclass(frozen=True)
class Opening:
    box: Interior
    row: int
    col: int
    colspan: int


@dataclass
class PrintedGrid:
    rows: list[list[Opening]]
    columns: list[tuple[int, int]]
    threshold: float


def _openings(paper: np.ndarray, ox: int, oy: int) -> list[Interior]:
    height, width = paper.shape
    found = []
    for x, y, w, h, pixels in cv2.connectedComponentsWithStats(paper)[2][1:]:
        left, top, right, bottom = int(x), int(y), int(x + w), int(y + h)
        if left == 0 or top == 0 or right == width or bottom == height:
            continue
        if min(w, h) < 25 or pixels < 0.65 * w * h:
            continue
        # Openings in glyphs and paper connected around a broken corner
        # must not supply any of the four sides of a cell.
        if paper[top - 1 : bottom + 1, [left - 1, right]].any() or paper[[top - 1, bottom], left:right].any():
            return []
        found.append((left + ox, top + oy, right + ox, bottom + oy))
    return found


def _spaced(bands: list[tuple[int, int]]) -> bool:
    return all(
        0 < following - end <= min(end - start, stop - following) / 4
        for (start, end), (following, stop) in zip(bands, bands[1:])
    )


def printed_grid(gray: np.ndarray, box: Sequence[float]) -> PrintedGrid | None:
    """Require a full tiling with a reference row showing every column boundary."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or not all(map(math.isfinite, box)) or not area(box):
        return None
    crop, x, y = table_crop(gray, box)
    if not crop.size or np.ptp(crop) < MIN_CONTRAST:
        return None
    threshold, paper = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    grouped = defaultdict(list)
    for left, top, right, bottom in _openings(paper, x, y):
        grouped[top, bottom].append((left, right))
    bands = sorted(grouped)
    if len(bands) < 2 or not _spaced(bands):
        return None
    columns = sorted(max(grouped.values(), key=len))
    if len(columns) < 2 or not _spaced(columns):
        return None
    bounds = (columns[0][0], bands[0][0], columns[-1][1], bands[-1][1])
    if any(abs(a - b) > PAD for a, b in zip(box, bounds)):
        return None
    rows = []
    for r, (top, bottom) in enumerate(bands):
        row = []
        col = 0
        for left, right in sorted(grouped[top, bottom]):
            if col >= len(columns) or columns[col][0] != left:
                return None
            width = 1 if columns[col][1] == right else 2
            if col + width > len(columns) or columns[col + width - 1][1] != right:
                return None
            row.append(Opening((left, top, right, bottom), r, col, width))
            col += width
        if col != len(columns):
            return None
        rows.append(row)
    return PrintedGrid(rows, columns, threshold)


def _clear_join(gray: np.ndarray, grid: PrintedGrid, cell: Opening, lines: Sequence[Box]) -> bool:
    x0, y0, x1, y1 = cell.box
    left, right = grid.columns[cell.col][1], grid.columns[cell.col + 1][0]
    mid = (left + right) / 2
    for r in (cell.row - 1, cell.row + 1):
        if 0 <= r < len(grid.rows) and not any(c.col == cell.col + 1 for c in grid.rows[r]):
            return False
    content = [b for b in lines if contains_center(cell.box, b)]
    if not content or len({center(b)[0] < mid for b in content}) > 1:
        return False
    # A faint or interrupted divider can disappear at the Otsu threshold.
    # Compare its path with local paper, including both T junctions.
    strip = gray[y0:y1, left - 2 : right + 2]
    background = np.median(gray[y0:y1, x0:x1], axis=1)
    trace = strip.min(axis=1).astype(float) < background - 6
    if not trace.any():
        return True
    if len(content) != 1:
        return False
    b = content[0]
    if not b[0] < left - 2 < right + 2 < b[2]:
        return False
    # A centered label may cross the absent divider. Require clear paper
    # between that ink and each junction, and reject vertical remnants.
    ys = np.flatnonzero(trace)
    if ys[0] < 0.15 * len(trace) or ys[-1] >= 0.85 * len(trace) or ys[-1] - ys[0] > 0.5 * len(trace):
        return False
    if not b[1] <= ys[0] + y0 <= ys[-1] + y0 <= b[3]:
        return False
    ink = gray[y0:y1, x0:x1] <= grid.threshold
    # A line box alone cannot explain a detached segment parallel to the divider.
    across = ink[ys, left - x0 - 2 : right - x0 + 2]
    if not across.all(axis=1).any() or not across.any(axis=1).all():
        return False
    return bool(ink[ys, : left - x0 - 2].any() and ink[ys, right - x0 + 2 :].any())


def _one_band_per_row(gray: np.ndarray, grid: PrintedGrid, lines: Sequence[Box]) -> bool:
    heights = [row[0].box[3] - row[0].box[1] for row in grid.rows]
    if max(heights) > 1.6 * median(heights) or len(lines) != len(grid.rows) * len(grid.columns):
        return False
    by_y = sorted(lines, key=lambda b: center(b)[1])
    for i, row in enumerate(grid.rows):
        left, top, _, bottom = row[0].box
        right = row[-1].box[2]
        n = len(grid.columns)
        if len(row) != n:
            return False
        occupied = sorted(by_y[i * n : (i + 1) * n], key=lambda b: center(b)[0])
        if not all(contains_center(c.box, b) for c, b in zip(row, occupied)):
            return False
        if max(b[1] for b in occupied) >= min(b[3] for b in occupied):
            return False
        # A second, washed-out horizontal rule still darkens the paper
        # across the row even if its two sides became a single component.
        band = gray[top:bottom, left:right]
        paper = np.percentile(band, 90)
        if np.any((band[1:-1] < paper - 6).mean(axis=1) > 0.6):
            return False
    return True


def reconcile_cells(cells: list[Cell], gray: np.ndarray, box: Sequence[float], lines: Sequence[Box]) -> list[Cell]:
    """Repair only a missing pairwise colspan or one extra predicted row."""
    if not cells or any(
        c.rowspan != 1 or c.colspan != 1 or not area(c.box) or not all(map(math.isfinite, c.box)) for c in cells
    ):
        return cells
    rows = max(c.row for c in cells) + 1
    cols = max(c.col for c in cells) + 1
    if rows < 2 or cols < 2 or len(cells) != rows * cols or len({(c.row, c.col) for c in cells}) != len(cells):
        return cells
    grid = printed_grid(gray, box)
    if not grid or cols != len(grid.columns) or rows - len(grid.rows) not in (0, 1):
        return cells
    for c in cells:
        if c.col < 0 or c.row < 0:
            return cells
        x, y = center(c.box)
        if not grid.columns[c.col][0] < x < grid.columns[c.col][1]:
            return cells
        # With one surplus prediction the matching row can be one earlier.
        first = max(0, c.row - (rows - len(grid.rows)))
        last = min(c.row, len(grid.rows) - 1)
        if not grid.rows[first][0].box[1] < y < grid.rows[last][0].box[3]:
            return cells
    if rows > len(grid.rows):
        if not _one_band_per_row(gray, grid, lines):
            return cells
    else:
        joins = [c for row in grid.rows for c in row if c.colspan > 1]
        if not joins or not all(_clear_join(gray, grid, c, lines) for c in joins):
            return cells
    return [Cell(c.box, c.row, c.col, colspan=c.colspan) for row in grid.rows for c in row]
