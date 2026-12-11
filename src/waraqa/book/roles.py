"""Semantic role of each detected text line on an Arabic / classical turath page."""

from __future__ import annotations

from enum import Enum


class Role(str, Enum):
    BODY = "body"
    MATN = "matn"  # classical base text (متن) set apart from commentary
    SHARH = "sharh"  # commentary (شرح) paired with a matn block on the page
    MARGINALIA = "marginalia"  # margin commentary / hawashi (حاشية / هامش)
    HEADING = "heading"
    HEADER = "header"  # running header repeated at the top/bottom of pages
    PAGE_NUMBER = "pagenum"
    FOOTNOTE = "footnote"
    POETRY = "poetry"  # one half (shatr) of a verse couplet (bayt)
    CAPTION = "caption"
    TABLE = "table"  # text inside a table
    FIGURE_TEXT = "figure_text"  # text inside a picture or chart
    CODE = "code"  # program code, kept left to right, one line each
    OTHER = "other"  # ornaments, watermarks, stamps: excluded from running text

    def __str__(self) -> str:
        return self.value


# Lines that never go into the running text
OUT_OF_FLOW = {Role.HEADER, Role.PAGE_NUMBER, Role.FIGURE_TEXT, Role.OTHER, Role.TABLE}
