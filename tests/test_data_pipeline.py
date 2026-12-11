"""Tests for synthetic Arabic lines, synthetic turath pages, real-book Gemini consensus, and benchmarks."""

from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path

from data.align_books import (
    ConsensusConfig,
    GeminiBatchVerifier,
    extract_digital_text,
    filter_consensus_lines,
    parse_gemini_batch_results,
)
from data.synth_lines import ArabicLineRenderer, augment_arabic_text, generate_dataset
from data.synth_turath_pages import TurathPageSynthesizer, generate_coco_dataset
from eval.benchmark import evaluate_line_predictions


def test_synthetic_arabic_line_rendering_and_augmentation(tmp_path: Path):
    fonts_dir = Path("data/fonts") if Path("data/fonts").exists() else None
    renderer = ArabicLineRenderer(fonts_dir=fonts_dir)
    rng = random.Random(7)
    arr = renderer.render_line("بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ", rng=rng, degrade=True)
    assert arr is not None
    assert arr.ndim == 2
    assert arr.shape[0] > 10 and arr.shape[1] > 40
    assert int(arr.max()) - int(arr.min()) > 30

    # Egyptian dotless and digit augmentations keep non-empty normalized labels
    aug = augment_arabic_text("في كتابه عام 1929", random.Random(1))
    assert aug

    labels_tsv = generate_dataset(tmp_path / "synth", count=5, fonts_dir=fonts_dir, seed=0)
    rows = [r.split("\t") for r in labels_tsv.read_text(encoding="utf-8").splitlines() if r.strip()]
    assert len(rows) == 5
    assert all((tmp_path / "synth" / name).exists() for name, _ in rows)


def test_synthetic_turath_pages_all_archetypes_and_coco(tmp_path: Path):
    fonts_dir = Path("data/fonts") if Path("data/fonts").exists() else None
    synth = TurathPageSynthesizer(fonts_dir=fonts_dir)
    rng = random.Random(42)

    seen_labels: set[str] = set()
    for arch in ("matn_sharh", "matn_sharh_marginalia", "modern_prose", "poetry_turath", "table_figure"):
        rgb, anns, got = synth.render_page(rng, archetype=arch, page_num=5)
        assert got == arch
        h, w = rgb.shape[:2]
        assert h > 800 and w > 800
        assert anns
        for a in anns:
            x0, y0, x1, y1 = a.box
            assert 0 <= x0 < x1 <= w
            assert 0 <= y0 < y1 <= h
            seen_labels.add(a.label)
    assert {"matn", "sharh", "marginalia", "footnote", "table", "picture"}.issubset(seen_labels)

    ann_path = generate_coco_dataset(tmp_path / "coco", count=4, fonts_dir=fonts_dir, seed=1, save_debug=True)
    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    assert len(coco["images"]) == 4
    assert len(coco["annotations"]) > 10
    assert len(coco["categories"]) == 20


def test_epub_gemini_batch_and_consensus_filtering(tmp_path: Path):
    # Create a tiny valid Arabic EPUB
    epub_path = tmp_path / "sample.epub"
    with zipfile.ZipFile(epub_path, "w") as z:
        z.writestr(
            "OEBPS/ch1.xhtml",
            '<html lang="ar"><body><p>قَالَ رَسُولُ اللَّهِ ﷺ: إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ.</p>'
            "<p>وهذا حديث عظيم في أصول الإسلام.</p></body></html>",
        )
    digital = extract_digital_text(epub_path)
    assert "إِنَّمَا الْأَعْمَالُ" in digital

    # Build Gemini Batch JSONL and parse simulated Gemini Batch response
    dummy_jpg = tmp_path / "p0001.jpg"
    dummy_jpg.write_bytes(b"\xff\xd8\xff\xe0dummy")
    verifier = GeminiBatchVerifier(api_key="test", model="gemini-3.8-flash")
    batch_in = verifier.write_batch_jsonl([("p0001", dummy_jpg)], tmp_path / "in.jsonl")
    req_obj = json.loads(batch_in.read_text(encoding="utf-8").splitlines()[0])
    assert req_obj["key"] == "p0001"
    assert req_obj["request"]["contents"][0]["parts"][1]["inline_data"]["mime_type"] == "image/jpeg"

    batch_out = tmp_path / "out.jsonl"
    batch_out.write_text(
        json.dumps(
            {
                "key": "p0001",
                "response": {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": "قَالَ رَسُولُ اللَّهِ ﷺ: إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ.\n"
                                        "وهذا حديث عظيم في أصول الإسلام.\n"
                                    }
                                ]
                            }
                        }
                    ]
                },
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    verifier_pages = parse_gemini_batch_results(batch_out)
    assert len(verifier_pages["p0001"]) == 2

    stage1 = [
        {
            "book_id": "b1",
            "page_name": "p0001",
            "crop_rel": "c1.png",
            "stage1_text": "قَالَ رَسُولُ اللَّهِ ﷺ: إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ.",
            "confidence": 0.95,
        },
        {
            "book_id": "b1",
            "page_name": "p0001",
            "crop_rel": "c2.png",
            "stage1_text": "سطر خاطئ تماماً لا يطابق شيئاً",
            "confidence": 0.95,
        },
        {
            "book_id": "b1",
            "page_name": "p0001",
            "crop_rel": "c3.png",
            "stage1_text": "وهذا حديث عظيم في أصول الإسلام.",
            "confidence": 0.40,  # below min_confidence
        },
    ]
    kept, stats = filter_consensus_lines(stage1, verifier_pages, digital_text=digital, config=ConsensusConfig())
    assert len(kept) == 1
    assert kept[0]["label"] == "قَالَ رَسُولُ اللَّهِ ﷺ: إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ."
    assert stats["drop_verifier"] == 1
    assert stats["drop_conf"] == 1


def test_benchmark_line_metrics_and_confusions():
    truths = ["بِسْمِ اللَّهِ الرَّحْمَٰنِ", "في القاهرة ١٩٢٩"]
    preds = ["بسم الله الرحمن", "فى القاهرة 1929"]
    rep = evaluate_line_predictions(preds, truths, elapsed_sec=0.5)
    assert rep.cer_strict > 0.1  # strict penalizes dropped tashkeel & dotless ى / digit change
    assert rep.cer_no_tashkeel < rep.cer_strict
    assert rep.cer_base == 0.0  # identical once tashkeel/dots/digits are folded!
    assert rep.top_confusions
