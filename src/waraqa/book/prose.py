"""Conservative text eligibility for additional reads of printed Arabic prose."""

from ..alphabet import ARABIC_LETTER_RE
from .book_rules import is_credit
from .roles import Role

PROSE_ROLES = {Role.BODY, Role.MATN, Role.SHARH}


def is_prose(text: str) -> bool:
    return not is_credit(text) and not any(
        ch.isnumeric() or (ch.isalpha() and ch != "ـ" and not ARABIC_LETTER_RE.fullmatch(ch)) for ch in text
    )
