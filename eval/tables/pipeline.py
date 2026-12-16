"""Run one page at a time so the replay sees exactly the production inputs."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from waraqa.book import analyze
from waraqa.book.source import iter_pages
from waraqa.book.tables import grid_table

from .grids import serialized, starts, structure
from .metrics import match, placement, recognition, reference
from .resources import FONT_SHA, REVISION, checked, models_at


def analyze_case(models, pdf, case):
    page = next(iter_pages(pdf))
    if not page.source or abs(page.source.scale - case["scale"]) > 0.0001:
        raise ValueError("Rendering scale changed")
    raw = []
    predict = models.tables.cells

    def capture(gray, box):
        result = predict(gray, box)
        raw.append(result)
        return result

    calls = []

    def record(cells, boxes, texts, **context):
        calls.append((cells, boxes, texts, context))
        return grid_table(cells, boxes, texts, **context)

    with (
        patch.object(models.tables, "cells", capture),
        patch.object(analyze, "grid_table", record),
    ):
        result = analyze.analyze_page(models, case["name"], page.image, page.source)
    return result.page, raw, calls


def values(grid):
    return [dict(row=r, col=c, span=[h, w], text=s) for (r, c, h, w), s in grid.items()]


def score_page(case, page, raw, calls):
    truth, lines = reference(case)
    tables = [a for a in page.assets if a.label == "table"]
    grids = [starts(a.cells, a.spans) for a in tables]
    actual = grids[0] if len(grids) == 1 else {}
    counters = Counter(pages=1, tables=len(tables), one_table=int(len(tables) == 1), references=len(lines))
    counters.update(structure(truth, actual))
    for key in (
        "missing",
        "duplicate",
        "split",
        "merged",
        "unmatched",
        "ambiguous",
        "matched",
        "false_dash",
        "false_decimal",
    ):
        counters[key] = 0
    details = dict(
        name=case["name"], split=case["split"], metrics=counters, expected=values(truth), actual=values(actual)
    )
    for kind, exported in serialized(page).items():
        counters[f"{kind}_matches_pipeline"] = int(exported == grids)
        counters[f"{kind}_matches_truth"] = int(exported == [truth])
        if exported != grids:
            details[kind] = [values(g) for g in exported]
    if len(tables) != 1 or len(calls) != 1 or len(raw) != 1 or page.rotation:
        details["excluded"] = (
            f"Tables={len(tables)}, predictions={len(raw)}, placement calls={len(calls)}, orientation={page.rotation}"
        )
        counters.update(recognition(lines, {}, [])[0])
        counters["excluded_pages"] = 1
        counters["geometry_excluded"] = counters["image_excluded"] = len(lines)
        return details
    cells, boxes, texts, _ = calls[0]
    counters["detections"] = len(boxes)
    details["grid_source"] = "model" if cells == raw[0] else "reconciled"
    matched, issues = match(case, lines, boxes)
    details["detection_issues"] = issues
    counters.update(d["kind"] for d in issues)
    counters["matched"] = len(matched)
    rec, details["recognition_errors"] = recognition(lines, matched, texts)
    counters.update(rec)
    tokens = [f"b{i}" if t.strip() else "" for i, t in enumerate(texts)]
    details["detections"] = [dict(token=t, box=b, text=s) for t, b, s in zip(tokens, boxes, texts)]
    details["matched"] = matched
    _replay(details, lines, raw[0], calls[0], tokens, truth, actual)
    return details


def _replay(details, lines, raw, call, tokens, truth, actual):
    cells, boxes, texts, context = call
    counters = details["metrics"]
    variants = [("geometry", raw, {}), ("image", cells, context)]
    if cells != raw:
        variants.append(("corrected_geometry", cells, {}))
    for name, grid, kwargs in variants:
        replay = grid_table(grid, boxes, tokens, **kwargs)
        if replay is None:
            counters[name + "_fallback_pages"] += 1
            counters[name + "_excluded"] = len(lines)
            if name == "image":
                details["grid_source"] = "fallback"
            details[name] = {"excluded": "No model grid or no nonblank OCR"}
            continue
        placed = starts(replay.rows, replay.spans)
        if name == "geometry":
            raw_structure = structure(truth, placed)
            counters.update({f"raw_{k}": v for k, v in raw_structure.items()})
        stats, failures = placement(lines, details["matched"], tokens, placed)
        counters.update({f"{name}_{k}": v for k, v in stats.items()})
        details[name] = failures
        if name == "image":
            reads = dict(zip(tokens, texts))
            reconstructed = {key: " ".join(reads[t] for t in val.split()).strip() for key, val in placed.items()}
            counters["replay_matches_pipeline"] = int(reconstructed == actual)


def gates(page):
    m = Counter(page["metrics"])
    name = page["name"]
    errors = []
    if not all(m[f"{kind}_matches_pipeline"] for kind in ("json", "html", "docx")):
        errors.append("Export changed the grid or its contents")
    if "replay_matches_pipeline" in m and not m["replay_matches_pipeline"]:
        errors.append("ID replay differs from actual readings")
    if name in ("a-upright", "b-separate", "c-upright"):
        if not m["one_table"] or not m["exact_grids"]:
            errors.append("Missing or incorrect control grid")
        if m["image_correct"] != m["references"]:
            errors.append("Control detection or placement changed")
        if m["image_correct_rtl"] != m["image_ordered_rows"]:
            errors.append("RTL order changed")
    if name == "b-separate" and not any((v["row"], v["col"], v["text"]) == (4, 1, "") for v in page["actual"]):
        errors.append("Lost the separate blank cell")
    if name == "c-upright" and m["image_correct_cell_order"] != 3:
        errors.append("Course descriptions changed order")
    return errors


def score(directory: Path, models: Path):
    truth = json.loads((directory / "truth.json").read_text("utf-8"))
    if truth["schema"] != 1 or truth["source"] != "synthetic" or truth["font_sha256"] != FONT_SHA:
        raise ValueError("Expected version 1 synthetic cases rendered in pinned Amiri 1.002")
    from .fixtures import CASES

    if [c["name"] for c in truth["cases"]] != list(CASES):
        raise ValueError("Missing, reordered or duplicated case")
    engine = models_at(models)
    by_source = defaultdict(Counter)
    pages = []
    totals = Counter()
    failures = {}
    for case in truth["cases"]:
        pdf = checked(directory / (case["name"] + ".pdf"), case["pdf_sha256"])
        page = score_page(case, *analyze_case(engine, pdf, case))
        pages.append(page)
        totals.update(page["metrics"])
        by_source[page.get("grid_source", "excluded")].update(page["metrics"])
        if errors := gates(page):
            failures[case["name"]] = errors
    deps = [
        "onnxruntime",
        "opencv-python-headless",
        "numpy",
        "pypdfium2",
        "pillow",
        "reportlab",
        "arabic-reshaper",
        "python-bidi",
    ]
    return dict(
        schema=1,
        manifest_sha256=sha256((directory / "truth.json").read_bytes()).hexdigest(),
        source=truth["source"],
        model_revision=REVISION,
        by_grid_source=by_source,
        font_version=truth["font_version"],
        render_scale=truth["cases"][0]["scale"],
        font_sha256=FONT_SHA,
        versions={k: version(k) for k in deps},
        totals=totals,
        pages=pages,
        failures=failures,
    )
