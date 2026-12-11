"""Table of contents from headings, nested by Arabic chapter/turath keywords or section numbers."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape

from ..alphabet import strip_diacritics
from .render import Heading

ARABIC_LETTER = re.compile("[ء-يپچژکگیٱ]")
BARE_NUMBER = re.compile(r"[0-9۰-۹٠-٩]{1,3}[.\-]?")
SECTION_NUMBER = re.compile(r"^\s*((?:[0-9۰-۹٠-٩]{1,2}\s*[-–.]\s*){1,4})")
# Level-1 structural keywords across both classical Islamic (turath) and modern Arabic books.
MAJOR_CHAPTER_WORD = re.compile(r"^\s*(?:ال)?(كتاب|باب|جزء|مجلد|قسم|سورة|دفتر|مقدمة|خاتمة)\b")
MINOR_CHAPTER_WORD = re.compile(r"^\s*(?:ال)?(فصل|مبحث|مطلب|مسألة|فرع|تنبيه|فائدة|قاعدة|تمهيد|بخش)\b")


@dataclass
class TocEntry:
    href: str
    text: str
    level: int  # 1..3


def chunk_file(k: int) -> str:
    return f"p{k:04d}.xhtml"


def table_of_contents(headings: Sequence[Heading], n_chunks: int) -> list[TocEntry]:
    """Short headings only; falls back to a list of pages when no headings exist."""
    repeats = Counter(h.text.strip() for h in headings)
    keep = [h for h in headings if _is_toc_worthy(h.text.strip(), repeats)]
    if not keep:
        return [TocEntry(chunk_file(k), str(k + 1), 1) for k in range(n_chunks)]
    clean = [strip_diacritics(h.text.strip()) for h in keep]
    n_major = sum(MAJOR_CHAPTER_WORD.match(c) is not None for c in clean)
    n_minor = sum(MINOR_CHAPTER_WORD.match(c) is not None for c in clean)
    by_major = n_major >= 2 or (n_major >= 1 and n_minor >= 1)
    by_minor = n_minor >= 2
    out: list[TocEntry] = []
    seen_major = False
    seen_chapter = False
    for h, c in zip(keep, clean):
        t = h.text.strip()
        href = f"{chunk_file(h.chunk)}#{h.anchor}"
        minor = BARE_NUMBER.fullmatch(t) is not None or (repeats[t] >= 2 and len(t) < 12)
        if by_major:
            is_major = MAJOR_CHAPTER_WORD.match(c) is not None
            is_minor_kw = MINOR_CHAPTER_WORD.match(c) is not None
            if is_major or not seen_major:
                level = 1
                seen_major = True
                seen_chapter = False
            elif is_minor_kw or not seen_chapter:
                level = 2
                seen_chapter = True
            else:
                level = 3
        elif by_minor:
            is_chapter = MINOR_CHAPTER_WORD.match(c) is not None
            level = 1 if is_chapter or not seen_chapter else 2
            seen_chapter |= is_chapter
        else:
            numbered = SECTION_NUMBER.match(c)
            if minor:
                level = 2 if seen_chapter else 1
            elif numbered:
                level = min(3, len(re.findall("[0-9۰-۹٠-٩]{1,2}", numbered.group(1))))
            else:
                level = 1
            seen_chapter |= not minor
        out.append(TocEntry(href, t, level))
    return out


def _is_toc_worthy(t: str, repeats: Counter) -> bool:
    c = strip_diacritics(t)
    if not 1 <= len(c) <= 140:
        return False
    if repeats[t] >= 2 and len(c) < 40 and c.endswith((":", "：")):
        return False
    if re.fullmatch(r"[A-Za-z]?[0-9.,]+", c):
        return False
    return (
        len(ARABIC_LETTER.findall(c)) >= 2
        or BARE_NUMBER.fullmatch(c) is not None
        or re.search("[A-Za-z]{3}", c) is not None
    )


def nav_html(entries: Sequence[TocEntry]) -> str:
    """Nested <ol>; a level never jumps more than one step deeper than the previous entry."""
    s, depth = "<ol>", 1
    for k, e in enumerate(entries):
        level = max(1, min(e.level, depth + 1 if k else 1))
        while depth < level:
            s = s[: -len("</li>")] + "<ol>"
            depth += 1
        while depth > level:
            s += "</ol></li>"
            depth -= 1
        s += f'<li><a href="{e.href}">{escape(e.text)}</a></li>'
    while depth > 1:
        s += "</ol></li>"
        depth -= 1
    return s + "</ol>"
