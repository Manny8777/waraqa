"""Build Arabic and classical turath synthetic text corpus and export held-out real Arabic OCR benchmarks.

Downloads compact single shards (~400 MB total) from open Hugging Face datasets:
1. ``ReligiousLLMs/shamela_all_diacritized_fully`` (shard 0): classical Islamic turath with full tashkeel
2. ``arbml/tashkeelav2`` (test shard): vocalized & unvocalized classical Arabic
3. ``alielfilali01/Hindawi-Books-dataset`` (shard 0): modern Standard Arabic books (Hindawi)
4. ``ahmedheakl/arocrbench_patsocr``: 500 real printed PATS-A01 Arabic line images (held-out eval)
5. ``ahmedheakl/arocrbench_hindawi``: 200 real Hindawi Arabic book pages (held-out whole-page eval)

Usage:
    python data/build_corpus.py --out-corpus data/corpus.txt --eval-dir data/eval --max-lines 250000
"""

from __future__ import annotations

import argparse
import io
import random
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from waraqa.alphabet import DEFAULT_ALPHABET, normalize_label, strip_diacritics  # noqa: E402

ALLOWED = set(DEFAULT_ALPHABET)
ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
MULTI_SPACE = re.compile(r"\s+")

HONORIFIC_TEMPLATES = [
    "قَالَ رَسُولُ اللَّهِ ﷺ: «{}».",
    "عَنْ أَبِي هُرَيْرَةَ ؓ قَالَ: قَالَ النَّبِيُّ ﷺ: {}",
    "قَالَ اللَّهُ ﷻ: ﴿{}﴾.",
    "قَالَ الْإِمَامُ النَّوَوِيُّ ؒ: {}",
    "ذَكَرَهُ ابْنُ حَجَرٍ ؒ فِي فَتْحِ الْبَارِي ({}/{}): {}",
    "({}) أَخْرَجَهُ الْبُخَارِيُّ رَقْم {} وَمُسْلِمٌ رَقْم {}.",
    "فَصْلٌ {}: {} — صَفْحَة {} مِنْ {}.",
    "سَنَة {} هـ / {} م — النِّسْبَة {}٫{}٪.",
    "قَالَ تَعَالَى: ﴿{}﴾ [سُورَةُ {} : {}].",
    "تَقْنِيَة {} فِي مُعَالَجَةِ النُّصُوصِ الْعَرَبِيَّةِ ({}).",
]

TECH_TERMS = [
    "ONNX Runtime",
    "Python 3.12",
    "PyTorch",
    "Unicode UAX #9",
    "UTF-8",
    "EPUB 3",
    "PDF/A",
    "HTTP/2",
    "CPU/GPU",
    "RT-DETRv2",
    "CTC",
    "SQL",
    "JSON",
    "HTML5",
]

SURAH_NAMES = ["الْبَقَرَةِ", "آلِ عِمْرَانَ", "النِّسَاءِ", "الْمَائِدَةِ", "الْأَنْعَامِ", "يُوسُفَ", "الْكَهْفِ", "الْحِجْرِ", "النُّورِ"]


def _clean_and_split(raw: str, rng: random.Random, min_len: int = 20, max_len: int = 85) -> list[str]:
    """Split a paragraph into natural printed-book line lengths whose characters are all in DEFAULT_ALPHABET."""
    out: list[str] = []
    for para in raw.splitlines():
        para = MULTI_SPACE.sub(" ", normalize_label(para)).strip()
        if len(para) < min_len:
            continue
        # Strip characters outside our alphabet (rare exotic Unicode / control chars)
        para = "".join(ch for ch in para if ch in ALLOWED)
        para = MULTI_SPACE.sub(" ", para).strip()
        if len(para) < min_len:
            continue
        words = para.split(" ")
        cur: list[str] = []
        cur_len = 0
        target = rng.randint(36, max_len)
        for w in words:
            if not w:
                continue
            add = len(w) + (1 if cur else 0)
            if cur and cur_len + add > target:
                line = " ".join(cur)
                if len(strip_diacritics(line)) >= 10:
                    out.append(line)
                cur, cur_len = [w], len(w)
                target = rng.randint(36, max_len)
            else:
                cur.append(w)
                cur_len += add
        if cur:
            line = " ".join(cur)
            if len(strip_diacritics(line)) >= 12:
                out.append(line)
    return out


def _synthesize_specialty_lines(base_lines: list[str], count: int, rng: random.Random) -> list[str]:
    """Synthesize realistic turath footnotes, Quranic quotes, honorifics, dates, numbers, and mixed Latin."""
    out: list[str] = []
    short_pool = [ln for ln in base_lines if 18 <= len(strip_diacritics(ln)) <= 50]
    if not short_pool:
        short_pool = base_lines[:1000]
    for _ in range(count):
        k = rng.randint(0, 10)
        frag = rng.choice(short_pool)
        words = frag.split()
        clip = " ".join(words[: rng.randint(1, min(8, max(1, len(words))))])
        if k == 0:
            line = f"قَالَ رَسُولُ اللَّهِ ﷺ: «{clip}»."
        elif k == 1:
            line = f"عَنْ عُمَرَ ؓ قَالَ: {clip}."
        elif k == 2:
            surah = rng.choice(SURAH_NAMES)
            ayah = str(rng.randint(1, 200)).translate(ARABIC_DIGITS)
            line = f"قَالَ اللَّهُ ﷻ: ﴿{clip}﴾ [{surah}: {ayah}]."
        elif k == 3:
            v, p = str(rng.randint(1, 25)).translate(ARABIC_DIGITS), str(rng.randint(1, 600)).translate(ARABIC_DIGITS)
            line = f"قَالَ الْإِمَامُ النَّوَوِيُّ ؒ ({v}/{p}): {clip}."
        elif k == 4:
            n = str(rng.randint(1, 15)).translate(ARABIC_DIGITS)
            r1 = str(rng.randint(1, 7500)).translate(ARABIC_DIGITS)
            r2 = str(rng.randint(1, 3000)).translate(ARABIC_DIGITS)
            line = f"({n}) أخرجه البخاري (رقم {r1})، ومسلم (رقم {r2})."
        elif k == 5:
            p = str(rng.randint(1, 500)).translate(ARABIC_DIGITS)
            tot = str(rng.randint(500, 999)).translate(ARABIC_DIGITS)
            line = f"صفحة {p} من {tot} — {clip}"
        elif k == 6:
            yr_h = str(rng.randint(1280, 1447)).translate(ARABIC_DIGITS)
            yr_m = str(rng.randint(1860, 2026)).translate(ARABIC_DIGITS)
            a, b = str(rng.randint(0, 99)).translate(ARABIC_DIGITS), str(rng.randint(0, 99)).translate(ARABIC_DIGITS)
            line = f"طبعة سنة {yr_h} هـ / {yr_m} م — نسبة {a}٫{b}٪ (عدد {rng.randint(10, 9050)})."
        elif k == 7:
            # Explicit ring-zero vs five discrimination practice (٠ vs ٥, 0 vs 5)
            nums_ar = " ".join(
                str(rng.choice([0, 5, 10, 50, 105, 500, 1050, 2005, 5050])).translate(ARABIC_DIGITS) for _ in range(5)
            )
            nums_en = " ".join(str(rng.choice([0, 5, 10, 50, 105, 500, 1050, 2005, 5050])) for _ in range(4))
            line = f"الأرقام: {nums_ar} — ({nums_en})، ص {str(rng.randint(100, 950)).translate(ARABIC_DIGITS)}."
        elif k == 8:
            # Egyptian/classical dotless final ى (strictly printed)
            egy = " ".join(w[:-1] + "ى" if len(w) >= 2 and w.endswith("ي") else w for w in clip.split())
            line = f"فى كتابه الذى ألفه بالقاهرة: {egy}"
        elif k == 9:
            term = rng.choice(TECH_TERMS)
            yr = rng.randint(1990, 2026)
            line = f"يستخدم نظام {term} في {clip} ({yr})."
        else:
            # Dagger alef & alef wasla classical spelling
            line = f"بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ — ٱلْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ {str(rng.randint(1, 99)).translate(ARABIC_DIGITS)}."
        line = "".join(ch for ch in normalize_label(line) if ch in ALLOWED)
        if line:
            out.append(line)
    return out


def build_corpus(out_path: Path, max_lines: int = 250_000, seed: int = 42) -> Path:
    rng = random.Random(seed)
    n_shamela = int(max_lines * 0.35)
    n_tashkeela = int(max_lines * 0.15)
    n_hindawi = int(max_lines * 0.35)
    n_special = max_lines - (n_shamela + n_tashkeela + n_hindawi)

    lines: list[str] = []

    print("[corpus] downloading Shamela fully-diacritized shard 0...")
    p_shamela = hf_hub_download(
        "ReligiousLLMs/shamela_all_diacritized_fully",
        "data/train-00000-of-00008-c5f0411c0d575a99.parquet",
        repo_type="dataset",
    )
    t_shamela = pq.read_table(p_shamela, columns=["text"])
    shamela_lines: list[str] = []
    idxs = list(range(len(t_shamela)))
    rng.shuffle(idxs)
    for i in idxs:
        txt = t_shamela["text"][i].as_py() or ""
        shamela_lines.extend(_clean_and_split(txt, rng))
        if len(shamela_lines) >= n_shamela:
            break
    lines.extend(shamela_lines[:n_shamela])
    print(f"[corpus] Shamela diacritized: {len(shamela_lines[:n_shamela])} lines")

    print("[corpus] downloading Tashkeela v2 shard...")
    p_tash = hf_hub_download(
        "arbml/tashkeelav2",
        "data/test-00000-of-00001-ffd46a42fa4bfebf.parquet",
        repo_type="dataset",
    )
    t_tash = pq.read_table(p_tash, columns=["diacratized", "text"])
    tash_lines: list[str] = []
    idxs = list(range(len(t_tash)))
    rng.shuffle(idxs)
    for i in idxs:
        # 75% vocalized, 25% unvocalized classical Arabic
        col = "diacratized" if rng.random() < 0.75 else "text"
        txt = t_tash[col][i].as_py() or ""
        tash_lines.extend(_clean_and_split(txt, rng))
        if len(tash_lines) >= n_tashkeela:
            break
    lines.extend(tash_lines[:n_tashkeela])
    print(f"[corpus] Tashkeela v2: {len(tash_lines[:n_tashkeela])} lines")

    print("[corpus] downloading Hindawi Books shard 0...")
    p_hind = hf_hub_download(
        "alielfilali01/Hindawi-Books-dataset",
        "data/train-00000-of-00003-66985de4ae5a39e3.parquet",
        repo_type="dataset",
    )
    t_hind = pq.read_table(p_hind, columns=["ChapterText"])
    hind_lines: list[str] = []
    idxs = list(range(len(t_hind)))
    rng.shuffle(idxs)
    for i in idxs:
        txt = t_hind["ChapterText"][i].as_py() or ""
        hind_lines.extend(_clean_and_split(txt, rng))
        if len(hind_lines) >= n_hindawi:
            break
    lines.extend(hind_lines[:n_hindawi])
    print(f"[corpus] Hindawi modern books: {len(hind_lines[:n_hindawi])} lines")

    special = _synthesize_specialty_lines(lines, n_special, rng)
    lines.extend(special)
    print(f"[corpus] Specialty turath/numbers/mixed: {len(special)} lines")

    rng.shuffle(lines)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[corpus] saved {len(lines)} total lines -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


def export_eval_benchmarks(eval_dir: Path) -> None:
    """Export real printed KITAB-Bench benchmarks (PATS-A01 lines + Hindawi pages) to ``eval_dir``."""
    # 1. PATS-A01 (500 printed Arabic lines)
    pats_dir = eval_dir / "pats"
    (pats_dir / "images").mkdir(parents=True, exist_ok=True)
    p_pats = hf_hub_download("ahmedheakl/arocrbench_patsocr", "data/train-00000-of-00001.parquet", repo_type="dataset")
    t_pats = pq.read_table(p_pats)
    rows: list[str] = []
    for i in range(len(t_pats)):
        im_bytes = t_pats["image"][i].as_py()["bytes"]
        ans = normalize_label(t_pats["answer"][i].as_py() or "")
        if not ans:
            continue
        rel = f"images/pats_{i:04d}.png"
        Image.open(io.BytesIO(im_bytes)).convert("L").save(pats_dir / rel)
        rows.append(f"{rel}\t{ans}")
    (pats_dir / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"[eval] exported PATS-A01: {len(rows)} lines -> {pats_dir}")

    # 2. Hindawi pages (200 real Arabic book pages)
    hind_dir = eval_dir / "hindawi_pages"
    (hind_dir / "images").mkdir(parents=True, exist_ok=True)
    (hind_dir / "truth").mkdir(parents=True, exist_ok=True)
    p_hind = hf_hub_download("ahmedheakl/arocrbench_hindawi", "data/train-00000-of-00001.parquet", repo_type="dataset")
    t_hind = pq.read_table(p_hind)
    for i in range(len(t_hind)):
        im_bytes = t_hind["image"][i].as_py()["bytes"]
        txt = normalize_label(t_hind["text"][i].as_py() or "")
        stem = f"hindawi_{i:04d}"
        Image.open(io.BytesIO(im_bytes)).convert("RGB").save(hind_dir / "images" / f"{stem}.png")
        (hind_dir / "truth" / f"{stem}.txt").write_text(txt + "\n", encoding="utf-8")
    print(f"[eval] exported Hindawi pages: {len(t_hind)} pages -> {hind_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Arabic Stage-1 corpus and export held-out OCR benchmarks.")
    parser.add_argument("--out-corpus", type=Path, default=Path("data/corpus.txt"))
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--max-lines", type=int, default=250_000)
    parser.add_argument("--skip-corpus", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if not args.skip_eval:
        export_eval_benchmarks(args.eval_dir)
    if not args.skip_corpus:
        build_corpus(args.out_corpus, max_lines=args.max_lines, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
