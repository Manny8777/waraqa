"""Synthetic classical Arabic (turath) & modern book page generator with exact COCO layout annotations.

Generates realistic scanned-look Arabic book pages across 5 authentic page archetypes:
1. ``matn_sharh``           — Framed/separated classical Matn block above Sharh commentary + footnotes
2. ``matn_sharh_marginalia``— Bulaq/Halabi style: inner Matn+Sharh + outer Marginalia (hawashi) column
3. ``modern_prose``         — Modern Arabic book page: running header, chapter heading, body, footnotes
4. ``poetry_turath``        — Classical two-hemistich Arabic verse (bayt) + headings + footnotes
5. ``table_figure``         — Reference/textbook page with RTL table + caption + figure + footnotes

Outputs:
- ``images/page_XXXXXX.jpg`` (or ``.png``)
- ``annotations.json`` in COCO detection format using ``waraqa.book.layout_detector.TURATH_LAYOUT_LABELS``
- Optional ``debug/page_XXXXXX.png`` visualizing all ground-truth bounding boxes by class!

Usage:
    python data/synth_turath_pages.py --fonts-dir data/fonts --out data/synth_turath/val --count 20 --debug
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.synth_lines import BUILTIN_SAMPLE_LINES, FontSpec, discover_fonts  # noqa: E402
from waraqa.alphabet import normalize_label  # noqa: E402
from waraqa.book.layout_detector import TURATH_LAYOUT_LABELS  # noqa: E402

CLASS_COLORS = {
    "matn": (180, 40, 40),
    "sharh": (40, 120, 40),
    "marginalia": (160, 40, 180),
    "footnote": (40, 90, 190),
    "text": (50, 140, 90),
    "section_header": (210, 110, 20),
    "page_header": (120, 120, 120),
    "page_footer": (90, 90, 90),
    "table": (20, 150, 170),
    "picture": (200, 50, 130),
    "caption": (140, 100, 30),
}

SAMPLE_MATN_PARAS = [
    ("قَالَ الْمُصَنِّفُ ؒ: وَأَقْسَامُ الْكَلَامِ ثَلَاثَةٌ: اسْمٌ وَفِعْلٌ وَحَرْفٌ جَاءَ لِمَعْنًى، فَالِاسْمُ يُعْرَفُ بِالْخَفْضِ وَالتَّنْوِينِ وَدُخُولِ الْأَلِفِ وَاللَّامِ."),
    (
        "بَابُ الطَّهَارَةِ: الْمِيَاهُ الَّتِي يَجُوزُ بِهَا التَّطْهِيرُ سَبْعُ مِيَاهٍ: "
        "مَاءُ السَّمَاءِ وَمَاءُ الْبَحْرِ وَمَاءُ النَّهْرِ وَمَاءُ الْبِئْرِ وَمَاءُ الْعَيْنِ "
        "وَمَاءُ الثَّلْجِ وَمَاءُ الْبَرَدِ."
    ),
    (
        "قَالَ رَسُولُ اللَّهِ ﷺ: «إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ، وَإِنَّمَا لِكُلِّ امْرِئٍ مَا نَوَى، "
        "فَمَنْ كَانَتْ هِجْرَتُهُ إِلَى اللَّهِ وَرَسُولِهِ فَهِجْرَتُهُ إِلَى اللَّهِ وَرَسُولِهِ»."
    ),
]

SAMPLE_SHARH_PARAS = [
    (
        "قَوْلُهُ: (وَأَقْسَامُ الْكَلَامِ ثَلَاثَةٌ) أَيِ الْكَلِمَاتُ الَّتِي يَتَأَلَّفُ مِنْهَا الْكَلَامُ الْمُفِيدُ "
        "لَا تَخْرُجُ عَنْ هَذِهِ الْأَقْسَامِ الثَّلَاثَةِ بِالِاسْتِقْرَاءِ التَّامِّ عِنْدَ جُمْهُورِ النُّحَاةِ، "
        "وَقَدْ أَشَارَ ابْنُ مَالِكٍ فِي أَلْفِيَّتِهِ إِلَى ذَلِكَ بِقَوْلِهِ: كَلَامُنَا لَفْظٌ مُفِيدٌ كَاسْتَقِمْ."
    ),
    (
        "وَاعْلَمْ أَنَّ الْمُرَادَ بِالْمَاءِ الطَّهُورِ هُوَ الطَّاهِرُ فِي نَفْسِهِ الْمُطَهِّرُ لِغَيْرِهِ، "
        "وَهُوَ الْبَاقِي عَلَى أَصْلِ خِلْقَتِهِ، فَلَا يَضُرُّهُ تَغَيُّرُهُ بِطُولِ الْمُكْثِ "
        "أَوْ بِمَا لَا يَنْفَكُّ عَنْهُ غَالِباً كَالطُّحْلُبِ وَوَرَقِ الشَّجَرِ."
    ),
    (
        "وَهَذَا الْحَدِيثُ أَصْلٌ عَظِيمٌ مِنْ أُصُولِ الْإِسْلَامِ، قَالَ الْإِمَامُ الشَّافِعِيُّ ؒ: "
        "يَدْخُلُ هَذَا الْحَدِيثُ فِي سَبْعِينَ بَاباً مِنَ الْفِقْهِ، "
        "وَقَالَ الْإِمَامُ أَحْمَدُ: أُصُولُ الْإِسْلَامِ عَلَى ثَلَاثَةِ أَحَادِيثَ."
    ),
]

SAMPLE_MARGINALIA = [
    "قَوْلُهُ: (بِالِاسْتِقْرَاءِ التَّامِّ) أَيْ تَتَبُّعِ كَلَامِ الْعَرَبِ نَثْراً وَنَظْماً؛ انْظُرْ حَاشِيَةَ الصَّبَّانِ ج١ ص٤٢.",
    "تَنْبِيهٌ: خَالَفَ أَبُو جَعْفَرِ بْنُ صَابِرٍ فَجَعَلَ اسْمَ الْفِعْلِ قِسْماً رَابِعاً وَسَمَّاهُ خَالِفَةً، وَرَدَّهُ الْجُمْهُورُ.",
    "فَائِدَةٌ: قَوْلُهُ ﷺ «إِنَّمَا» أَدَاةُ حَصْرٍ تُثْبِتُ الْحُكْمَ لِلْمَذْكُورِ وَتَنْفِيهِ عَمَّا عَدَاهُ.",
]

SAMPLE_FOOTNOTES = [
    "(١) أخرجه البخاري في كتاب بدء الوحي (١/٣) رقم ١، ومسلم في كتاب الإمارة رقم ١٩٠٧.",
    "(٢) انظر شرح ابن عقيل على ألفية ابن مالك (١/١٥)، ط. دار التراث بالقاهرة.",
    "(٣) في نسخة (ب): «الْمُعْتَبَرُ عِنْدَ الْمُحَقِّقِينَ»، وهو موافق لما في المطبوعة البولاقية.",
]

SAMPLE_HEADERS = [
    "شرح ابن عقيل على ألفية ابن مالك",
    "المجموع شرح المهذب للإمام النووي",
    "فتح الباري بشرح صحيح البخاري",
    "تفسير القرآن العظيم لابن كثير",
    "مقدمة ابن خلدون — الجزء الأول",
]

SAMPLE_HEADINGS = [
    "الباب الأول: في أصول الفقه وقواعده",
    "فصل في بيان أقسام المياه وأحكامها",
    "المبحث الثاني: في دلالات الألفاظ عند الأصوليين",
    "كتاب البيوع والمعاملات المالية",
]

SAMPLE_COUPLETS = [
    ("قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ", "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ"),
    ("عَلَى قَدْرِ أَهْلِ الْعَزْمِ تَأْتِي الْعَزَائِمُ", "وَتَأْتِي عَلَى قَدْرِ الْكِرَامِ الْمَكَارِمُ"),
    ("وَتَعْظُمُ فِي عَيْنِ الصَّغِيرِ صِغَارُهَا", "وَتَصْغُرُ فِي عَيْنِ الْعَظِيمِ الْعَظَائِمُ"),
    ("إِذَا غَامَرْتَ فِي شَرَفٍ مَرُومِ", "فَلَا تَقْنَعْ بِمَا دُونَ النُّجُومِ"),
]

ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


@dataclass
class BoxAnn:
    label: str
    box: tuple[float, float, float, float]  # x0, y0, x1, y1


def _wrap_rtl(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    usable = max(40, max_width - 12)
    words = text.split(" ")
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), cand, font=font, direction="rtl", language="ar")
        if cur and (bbox[2] - bbox[0]) > usable:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def _draw_rtl_block(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font: ImageFont.FreeTypeFont,
    x0: int,
    x1: int,
    y_start: int,
    y_limit: int,
    leading: float = 1.45,
    fill: int = 18,
    align: str = "right",
) -> tuple[tuple[float, float, float, float] | None, int]:
    """Draw wrapped RTL lines inside [x0, x1] from y_start up to y_limit -> (tight bbox, next_y)."""
    y = y_start
    min_x, min_y, max_x, max_y = float("inf"), float("inf"), 0.0, 0.0
    drawn = 0
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font, direction="rtl", language="ar")
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if y + th > y_limit:
            break
        px = (x0 + x1 - tw) / 2 - bbox[0] if align == "center" else x1 - tw - bbox[0]
        py = y - bbox[1]
        draw.text((px, py), line, fill=fill, font=font, direction="rtl", language="ar")
        lx0, ly0, lx1, ly1 = px + bbox[0], py + bbox[1], px + bbox[2], py + bbox[3]
        min_x, min_y = min(min_x, lx0), min(min_y, ly0)
        max_x, max_y = max(max_x, lx1), max(max_y, ly1)
        y += int(max(th, font.size) * leading)
        drawn += 1
    if not drawn:
        return None, y_start
    return (min_x, min_y, max_x, max_y), y


def _degrade_page(img_rgb: np.ndarray, anns: list[BoxAnn], rng: random.Random) -> tuple[np.ndarray, list[BoxAnn]]:
    """Apply realistic scanned-book page effects (parchment tint, gutter shadow, skew, grain, JPEG)."""
    h, w = img_rgb.shape[:2]
    arr = img_rgb.astype(np.float32)

    # Parchment / aged paper tint (common in turath scans)
    if rng.random() < 0.7:
        tint = np.array([rng.uniform(232, 252), rng.uniform(222, 248), rng.uniform(195, 240)], dtype=np.float32) / 255.0
        arr = arr * tint[None, None, :]

    # Inner binding-gutter shadow on left or right edge
    if rng.random() < 0.65:
        side = rng.choice(("left", "right"))
        depth = rng.uniform(0.10, 0.28)
        span = int(w * rng.uniform(0.06, 0.16))
        ramp = np.linspace(1.0 - depth, 1.0, span, dtype=np.float32)
        mask = np.ones(w, dtype=np.float32)
        if side == "left":
            mask[:span] = ramp
        else:
            mask[-span:] = ramp[::-1]
        arr = arr * mask[None, :, None]

    # Mild page rotation (±1.5 deg) with exact affine bbox update
    out_anns = anns
    if rng.random() < 0.5:
        angle = rng.uniform(-1.5, 1.5)
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        bg = tuple(float(v) for v in np.percentile(arr.reshape(-1, 3), 90, axis=0))
        arr = cv2.warpAffine(arr, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
        updated: list[BoxAnn] = []
        for a in anns:
            x0, y0, x1, y1 = a.box
            pts = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], dtype=np.float32)
            t = pts @ m.T
            nx0, ny0 = float(np.clip(t[:, 0].min(), 0, w)), float(np.clip(t[:, 1].min(), 0, h))
            nx1, ny1 = float(np.clip(t[:, 0].max(), 0, w)), float(np.clip(t[:, 1].max(), 0, h))
            if nx1 - nx0 > 4 and ny1 - ny0 > 4:
                updated.append(BoxAnn(a.label, (nx0, ny0, nx1, ny1)))
        out_anns = updated

    # Optical blur + paper noise
    if rng.random() < 0.4:
        arr = cv2.GaussianBlur(arr, (0, 0), sigmaX=rng.uniform(0.3, 0.8))
    sigma = rng.uniform(1.5, 7.0)
    arr = arr + np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, sigma, arr.shape).astype(np.float32)
    out = np.clip(arr, 0, 255).astype(np.uint8)

    if rng.random() < 0.45:
        ok, enc = cv2.imencode(
            ".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(50, 88)]
        )
        if ok:
            out = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out, out_anns


class TurathPageSynthesizer:
    """Synthesizes classical turath and modern Arabic pages with exact COCO layout annotations."""

    def __init__(self, fonts_dir: Path | None = None, corpus_path: Path | None = None):
        self.fonts: list[FontSpec] = discover_fonts(fonts_dir)
        if not self.fonts:
            raise RuntimeError(f"No Arabic-capable fonts found in {fonts_dir or 'system font paths'}.")
        self.corpus = (
            [normalize_label(x) for x in corpus_path.read_text(encoding="utf-8").splitlines() if len(x.strip()) > 20]
            if corpus_path and corpus_path.exists()
            else list(BUILTIN_SAMPLE_LINES)
        )

    def _font(
        self, rng: random.Random, size: int, sample_text: str = "بسم الله الرحمن الرحيم"
    ) -> ImageFont.FreeTypeFont:
        compat = [f for f in self.fonts if f.covers(sample_text)] or self.fonts
        spec = rng.choice(compat)
        return ImageFont.truetype(str(spec.path), size=size)

    def _paragraph(self, pool: list[str], rng: random.Random, n_sentences: int = 2) -> str:
        return " ".join(rng.choice(pool) for _ in range(n_sentences))

    def render_page(
        self,
        rng: random.Random,
        archetype: str | None = None,
        page_num: int = 1,
    ) -> tuple[np.ndarray, list[BoxAnn], str]:
        w = rng.randint(1000, 1300)
        h = int(w * rng.uniform(1.38, 1.52))
        archetype = (
            archetype
            or rng.choices(
                ["matn_sharh", "matn_sharh_marginalia", "modern_prose", "poetry_turath", "table_figure"],
                weights=[0.30, 0.30, 0.20, 0.10, 0.10],
                k=1,
            )[0]
        )

        canvas = Image.new("RGB", (w, h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        anns: list[BoxAnn] = []

        mx = int(w * rng.uniform(0.08, 0.12))
        my = int(h * rng.uniform(0.06, 0.08))
        base_size = rng.randint(24, 31)
        body_font = self._font(rng, base_size, SAMPLE_SHARH_PARAS[0])
        matn_font = self._font(rng, base_size + rng.randint(2, 5), SAMPLE_MATN_PARAS[0])
        head_font = self._font(rng, base_size + rng.randint(6, 12), SAMPLE_HEADINGS[0])
        note_font = self._font(rng, max(17, int(base_size * 0.78)), SAMPLE_FOOTNOTES[0])
        hdr_font = self._font(rng, max(16, int(base_size * 0.74)), SAMPLE_HEADERS[0])

        # Running header + page number
        y = my
        if rng.random() < 0.85:
            hdr_text = rng.choice(SAMPLE_HEADERS)
            box, y_next = _draw_rtl_block(draw, [hdr_text], hdr_font, mx, w - mx, y, y + 80, align="center", fill=45)
            if box:
                anns.append(BoxAnn("page_header", box))
                if rng.random() < 0.6:
                    draw.line((mx, y_next + 4, w - mx, y_next + 4), fill=(90, 90, 90), width=1)
                y = y_next + int(base_size * 0.9)

        # Page footer number
        footer_top = h - my - int(base_size * 1.4)
        pnum = str(page_num).translate(ARABIC_DIGITS) if rng.random() < 0.8 else str(page_num)
        fbox, _ = _draw_rtl_block(
            draw, [f"— {pnum} —"], hdr_font, mx, w - mx, footer_top, h - 10, align="center", fill=40
        )
        if fbox:
            anns.append(BoxAnn("page_footer", fbox))

        # Reserve bottom area for footnotes when included
        has_footnotes = rng.random() < 0.75
        body_bottom = footer_top - int(h * rng.uniform(0.14, 0.22)) if has_footnotes else footer_top - 24

        # Optional classical double outer frame (very common in Bulaq / turath books)
        if archetype in ("matn_sharh", "matn_sharh_marginalia") and rng.random() < 0.55:
            draw.rectangle((mx - 12, y - 8, w - mx + 12, footer_top - 10), outline=(50, 50, 50), width=2)
            draw.rectangle((mx - 8, y - 4, w - mx + 8, footer_top - 14), outline=(70, 70, 70), width=1)

        if archetype == "matn_sharh":
            # Framed Matn block at top + divider + Sharh commentary underneath
            matn_text = self._paragraph(SAMPLE_MATN_PARAS, rng, rng.randint(1, 2))
            pad_box = 14
            m_lines = _wrap_rtl(draw, matn_text, matn_font, (w - 2 * mx) - 2 * pad_box)
            mbox, y_after = _draw_rtl_block(
                draw, m_lines, matn_font, mx + pad_box, w - mx - pad_box, y + pad_box, int(y + (body_bottom - y) * 0.42)
            )
            if mbox:
                bx0, by0, bx1, by1 = mx, mbox[1] - pad_box, w - mx, mbox[3] + pad_box
                if rng.random() < 0.7:
                    draw.rectangle((bx0, by0, bx1, by1), outline=(45, 45, 45), width=2)
                else:
                    draw.line((mx, by1 + 4, w - mx, by1 + 4), fill=(45, 45, 45), width=2)
                    draw.line((mx, by1 + 8, w - mx, by1 + 8), fill=(45, 45, 45), width=1)
                anns.append(BoxAnn("matn", (bx0, by0, bx1, by1)))
                y = int(by1) + int(base_size * 0.9)

            # Sharh paragraphs below
            sharh_y0 = y
            sharh_boxes: list[tuple[float, float, float, float]] = []
            for _ in range(rng.randint(2, 4)):
                para = self._paragraph(SAMPLE_SHARH_PARAS, rng, rng.randint(1, 2))
                lines = _wrap_rtl(draw, para, body_font, w - 2 * mx)
                sbox, y = _draw_rtl_block(draw, lines, body_font, mx, w - mx, y, body_bottom)
                if sbox:
                    sharh_boxes.append(sbox)
                    y += int(base_size * 0.4)
            if sharh_boxes:
                anns.append(
                    BoxAnn(
                        "sharh",
                        (
                            min(b[0] for b in sharh_boxes),
                            min(sharh_y0, min(b[1] for b in sharh_boxes)),
                            max(b[2] for b in sharh_boxes),
                            max(b[3] for b in sharh_boxes),
                        ),
                    )
                )

        elif archetype == "matn_sharh_marginalia":
            # Outer column (left or right) holds Marginalia (hawashi); inner wide column holds Matn + Sharh
            margin_on_left = rng.random() < 0.65
            margin_w = int((w - 2 * mx) * rng.uniform(0.24, 0.30))
            gutter = 18
            if margin_on_left:
                mg_x0, mg_x1 = mx, mx + margin_w
                main_x0, main_x1 = mg_x1 + gutter, w - mx
                div_x = mg_x1 + gutter // 2
            else:
                main_x0, main_x1 = mx, w - mx - margin_w - gutter
                mg_x0, mg_x1 = main_x1 + gutter, w - mx
                div_x = main_x1 + gutter // 2

            draw.line((div_x, y, div_x, body_bottom), fill=(55, 55, 55), width=2)

            # Marginalia column
            mg_y = y + 6
            mg_boxes = []
            for _ in range(rng.randint(4, 8)):
                mtxt = rng.choice(SAMPLE_MARGINALIA)
                mlines = _wrap_rtl(draw, mtxt, note_font, mg_x1 - mg_x0 - 8)
                b, mg_y = _draw_rtl_block(
                    draw, mlines, note_font, mg_x0 + 4, mg_x1 - 4, mg_y, body_bottom, leading=1.35
                )
                if b:
                    mg_boxes.append(b)
                    mg_y += int(note_font.size * 0.6)
                else:
                    break
            if mg_boxes:
                anns.append(
                    BoxAnn(
                        "marginalia",
                        (
                            min(b[0] for b in mg_boxes),
                            min(b[1] for b in mg_boxes),
                            max(b[2] for b in mg_boxes),
                            max(b[3] for b in mg_boxes),
                        ),
                    )
                )

            # Inner Matn (optional 80% of pages) + Sharh
            cur_y = y + 6
            if rng.random() < 0.85:
                mtxt = self._paragraph(SAMPLE_MATN_PARAS, rng, 1)
                mlines = _wrap_rtl(draw, mtxt, matn_font, main_x1 - main_x0 - 20)
                mbox, _ = _draw_rtl_block(
                    draw,
                    mlines,
                    matn_font,
                    main_x0 + 10,
                    main_x1 - 10,
                    cur_y + 8,
                    int(cur_y + (body_bottom - cur_y) * 0.4),
                )
                if mbox:
                    bx0, by0, bx1, by1 = main_x0 + 2, mbox[1] - 8, main_x1 - 2, mbox[3] + 8
                    draw.rectangle((bx0, by0, bx1, by1), outline=(50, 50, 50), width=1)
                    anns.append(BoxAnn("matn", (bx0, by0, bx1, by1)))
                    cur_y = int(by1) + int(base_size * 0.7)

            sh_boxes = []
            for _ in range(rng.randint(4, 7)):
                para = self._paragraph(SAMPLE_SHARH_PARAS, rng, rng.randint(1, 2))
                slines = _wrap_rtl(draw, para, body_font, main_x1 - main_x0 - 6)
                sbox, cur_y = _draw_rtl_block(draw, slines, body_font, main_x0 + 3, main_x1 - 3, cur_y, body_bottom)
                if sbox:
                    sh_boxes.append(sbox)
                    cur_y += int(base_size * 0.4)
                else:
                    break
            if sh_boxes:
                anns.append(
                    BoxAnn(
                        "sharh",
                        (
                            min(b[0] for b in sh_boxes),
                            min(b[1] for b in sh_boxes),
                            max(b[2] for b in sh_boxes),
                            max(b[3] for b in sh_boxes),
                        ),
                    )
                )

        elif archetype == "modern_prose":
            # Chapter/section heading + flowing Arabic body paragraphs
            hbox, y = _draw_rtl_block(
                draw,
                [rng.choice(SAMPLE_HEADINGS)],
                head_font,
                mx,
                w - mx,
                y,
                y + 120,
                align=rng.choice(("right", "center")),
            )
            if hbox:
                anns.append(BoxAnn("section_header", hbox))
                y += int(base_size * 0.6)
            for _ in range(rng.randint(3, 5)):
                para = self._paragraph(SAMPLE_SHARH_PARAS + list(self.corpus), rng, rng.randint(2, 3))
                lines = _wrap_rtl(draw, para, body_font, w - 2 * mx)
                tbox, y = _draw_rtl_block(draw, lines, body_font, mx, w - mx, y, body_bottom)
                if tbox:
                    anns.append(BoxAnn("text", tbox))
                    y += int(base_size * 0.5)

        elif archetype == "poetry_turath":
            hbox, y = _draw_rtl_block(
                draw, [rng.choice(SAMPLE_HEADINGS)], head_font, mx, w - mx, y, y + 100, align="center"
            )
            if hbox:
                anns.append(BoxAnn("section_header", hbox))
                y += int(base_size * 0.8)
            mid = w // 2
            gap = int(base_size * 1.4)
            verse_boxes = []
            for _ in range(rng.randint(4, 7)):
                r_half, l_half = rng.choice(SAMPLE_COUPLETS)
                rb, y1 = _draw_rtl_block(
                    draw, [r_half], body_font, mid + gap // 2, w - mx, y, body_bottom, align="center"
                )
                lb, y2 = _draw_rtl_block(draw, [l_half], body_font, mx, mid - gap // 2, y, body_bottom, align="center")
                if rb and lb:
                    verse_boxes.extend([rb, lb])
                    y = max(y1, y2) + int(base_size * 0.35)
            if verse_boxes:
                anns.append(
                    BoxAnn(
                        "text",
                        (
                            min(b[0] for b in verse_boxes),
                            min(b[1] for b in verse_boxes),
                            max(b[2] for b in verse_boxes),
                            max(b[3] for b in verse_boxes),
                        ),
                    )
                )

        else:  # table_figure
            # Intro text + ruled RTL table with caption + simple figure diagram with caption
            para = self._paragraph(SAMPLE_SHARH_PARAS, rng, 1)
            tbox, y = _draw_rtl_block(
                draw, _wrap_rtl(draw, para, body_font, w - 2 * mx), body_font, mx, w - mx, y, body_bottom
            )
            if tbox:
                anns.append(BoxAnn("text", tbox))
                y += int(base_size * 0.8)

            cbox, y = _draw_rtl_block(
                draw, ["جدول (١): مقارنة بين القراءات والمصادر"], note_font, mx, w - mx, y, body_bottom, align="center"
            )
            if cbox:
                anns.append(BoxAnn("caption", cbox))
                y += 10

            # Draw a 4x3 ruled RTL table
            n_rows, n_cols = 4, 3
            row_h = int(base_size * 2.0)
            col_w = (w - 2 * mx) // n_cols
            ty0, ty1 = y, min(body_bottom - 20, y + n_rows * row_h)
            if ty1 - ty0 >= 3 * row_h:
                table_data = [
                    ["المصدر", "المؤلف", "الطبعة"],
                    ["صحيح البخاري", "الإمام البخاري", "السلطانية ١٣١١ هـ"],
                    ["الألفية", "ابن مالك", "بولاق ١٢٩٣ هـ"],
                    ["المقدمة", "ابن خلدون", "دار الفكر ١٤٢٠ هـ"],
                ]
                for r in range(n_rows + 1):
                    ry = ty0 + r * row_h
                    draw.line(
                        (mx, ry, mx + n_cols * col_w, ry), fill=(40, 40, 40), width=2 if r in (0, 1, n_rows) else 1
                    )
                for c in range(n_cols + 1):
                    cx = mx + c * col_w
                    draw.line((cx, ty0, cx, ty0 + n_rows * row_h), fill=(40, 40, 40), width=1)
                for r in range(n_rows):
                    for c in range(n_cols):
                        # RTL columns: col 0 is rightmost
                        cx0 = mx + (n_cols - 1 - c) * col_w + 6
                        cx1 = cx0 + col_w - 12
                        _draw_rtl_block(
                            draw,
                            [table_data[r][c]],
                            note_font,
                            cx0,
                            cx1,
                            ty0 + r * row_h + 8,
                            ty0 + (r + 1) * row_h - 4,
                            align="center",
                        )
                anns.append(BoxAnn("table", (mx, ty0, mx + n_cols * col_w, ty0 + n_rows * row_h)))
                y = ty0 + n_rows * row_h + int(base_size * 0.9)

            # Simple schematic box diagram (picture) + caption if room remains
            if body_bottom - y > 240:
                px0, px1 = mx + int((w - 2 * mx) * 0.15), w - mx - int((w - 2 * mx) * 0.15)
                py0, py1 = y, min(body_bottom - 60, y + 180)
                draw.rectangle((px0, py0, px1, py1), fill=(242, 242, 242), outline=(60, 60, 60), width=2)
                draw.ellipse((px0 + 30, py0 + 25, px0 + 150, py1 - 25), outline=(40, 40, 40), width=2)
                draw.rectangle((px1 - 170, py0 + 35, px1 - 30, py1 - 35), outline=(40, 40, 40), width=2)
                draw.line((px0 + 150, (py0 + py1) // 2, px1 - 170, (py0 + py1) // 2), fill=(40, 40, 40), width=2)
                anns.append(BoxAnn("picture", (px0, py0, px1, py1)))
                cap_box, _ = _draw_rtl_block(
                    draw, ["شكل (١): مخطط توضيحي للأقسام"], note_font, mx, w - mx, py1 + 8, body_bottom, align="center"
                )
                if cap_box:
                    anns.append(BoxAnn("caption", cap_box))

        # Footnote separator rule + footnotes
        if has_footnotes:
            rule_y = body_bottom + 10
            rule_len = int((w - 2 * mx) * rng.uniform(0.22, 0.38))
            draw.line((w - mx - rule_len, rule_y, w - mx, rule_y), fill=(35, 35, 35), width=2)
            fn_y = rule_y + 12
            fn_boxes = []
            for note in rng.sample(SAMPLE_FOOTNOTES, k=rng.randint(1, len(SAMPLE_FOOTNOTES))):
                nlines = _wrap_rtl(draw, note, note_font, w - 2 * mx)
                nb, fn_y = _draw_rtl_block(draw, nlines, note_font, mx, w - mx, fn_y, footer_top - 8, leading=1.3)
                if nb:
                    fn_boxes.append(nb)
                    fn_y += 4
            if fn_boxes:
                anns.append(
                    BoxAnn(
                        "footnote",
                        (
                            min(b[0] for b in fn_boxes),
                            min(b[1] for b in fn_boxes),
                            max(b[2] for b in fn_boxes),
                            max(b[3] for b in fn_boxes),
                        ),
                    )
                )

        rgb, degraded_anns = _degrade_page(np.asarray(canvas, dtype=np.uint8), anns, rng)
        return rgb, degraded_anns, archetype


def draw_debug_boxes(rgb: np.ndarray, anns: list[BoxAnn]) -> Image.Image:
    vis = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(vis)
    for a in anns:
        color = CLASS_COLORS.get(a.label, (0, 128, 128))
        draw.rectangle(a.box, outline=color, width=3)
        draw.text((a.box[0] + 4, max(0, a.box[1] - 14)), a.label, fill=color)
    return vis


def generate_coco_dataset(
    out_dir: Path,
    count: int,
    *,
    fonts_dir: Path | None = None,
    corpus_path: Path | None = None,
    seed: int = 0,
    save_debug: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(exist_ok=True)
    dbg_dir = out_dir / "debug"
    if save_debug:
        dbg_dir.mkdir(exist_ok=True)

    synth = TurathPageSynthesizer(fonts_dir=fonts_dir, corpus_path=corpus_path)
    rng = random.Random(seed)
    label_to_id = {name: i + 1 for i, name in enumerate(TURATH_LAYOUT_LABELS)}
    coco = {
        "categories": [{"id": i + 1, "name": name} for i, name in enumerate(TURATH_LAYOUT_LABELS)],
        "images": [],
        "annotations": [],
    }
    ann_id = 1
    for k in range(count):
        rgb, anns, archetype = synth.render_page(rng, page_num=k + 1)
        h, w = rgb.shape[:2]
        fname = f"page_{k:06d}.jpg"
        Image.fromarray(rgb).save(img_dir / fname, quality=90)
        if save_debug and k < 10:
            draw_debug_boxes(rgb, anns).save(dbg_dir / f"page_{k:06d}_{archetype}.png")
        coco["images"].append({"id": k + 1, "file_name": fname, "width": w, "height": h, "archetype": archetype})
        for a in anns:
            x0, y0, x1, y1 = a.box
            bw, bh = x1 - x0, y1 - y0
            if bw <= 1 or bh <= 1 or a.label not in label_to_id:
                continue
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": k + 1,
                    "category_id": label_to_id[a.label],
                    "bbox": [round(x0, 2), round(y0, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    ann_path = out_dir / "annotations.json"
    ann_path.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    return ann_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic classical Arabic turath pages + COCO annotations.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--fonts-dir", type=Path, default=Path("data/fonts"))
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--debug", action="store_true", help="save box overlay PNGs for the first 10 pages")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    ann = generate_coco_dataset(
        args.out, args.count, fonts_dir=args.fonts_dir, corpus_path=args.corpus, seed=args.seed, save_debug=args.debug
    )
    print(f"wrote {ann}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
