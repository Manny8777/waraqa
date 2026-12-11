"""Download a curated set of SIL-OFL / Apache-2.0 Arabic book fonts for synthetic OCR generation.

Covers classical naskh/turath typography (Amiri, Amiri Quran, Scheherazade New, Noto Naskh Arabic,
Lateef, Harmattan, Markazi Text), modern Arabic publishing fonts (Cairo, Tajawal, Almarai, IBM Plex
Sans Arabic, Noto Kufi Arabic, Readex Pro, El Messiri, Changa, Mada), and calligraphic heading
fonts (Aref Ruqaa, Reem Kufi, Rakkas, Gulzar).

Usage:
    python data/fetch_fonts.py --out data/fonts --core-only   # fast: 6 core book fonts (~3 MB)
    python data/fetch_fonts.py --out data/fonts               # full catalog (~35+ font files)
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from fontTools.ttLib import TTFont

GF = "https://raw.githubusercontent.com/google/fonts/main/ofl"

# (filename, url, is_core_book_font)
FONT_CATALOG: list[tuple[str, str, bool]] = [
    # Classical Naskh & Turath book fonts (highest weight in Arabic books)
    ("Amiri-Regular.ttf", f"{GF}/amiri/Amiri-Regular.ttf", True),
    ("Amiri-Bold.ttf", f"{GF}/amiri/Amiri-Bold.ttf", True),
    ("Amiri-Italic.ttf", f"{GF}/amiri/Amiri-Italic.ttf", False),
    ("AmiriQuran-Regular.ttf", f"{GF}/amiriquran/AmiriQuran-Regular.ttf", True),
    ("ScheherazadeNew-Regular.ttf", f"{GF}/scheherazadenew/ScheherazadeNew-Regular.ttf", True),
    ("ScheherazadeNew-Bold.ttf", f"{GF}/scheherazadenew/ScheherazadeNew-Bold.ttf", False),
    ("NotoNaskhArabic.ttf", f"{GF}/notonaskharabic/NotoNaskhArabic%5Bwght%5D.ttf", True),
    ("Lateef-Regular.ttf", f"{GF}/lateef/Lateef-Regular.ttf", True),
    ("Lateef-Bold.ttf", f"{GF}/lateef/Lateef-Bold.ttf", False),
    ("Harmattan-Regular.ttf", f"{GF}/harmattan/Harmattan-Regular.ttf", False),
    ("Harmattan-Bold.ttf", f"{GF}/harmattan/Harmattan-Bold.ttf", False),
    ("MarkaziText.ttf", f"{GF}/markazitext/MarkaziText%5Bwght%5D.ttf", False),
    ("Alkalami-Regular.ttf", f"{GF}/alkalami/Alkalami-Regular.ttf", False),
    ("Katibeh-Regular.ttf", f"{GF}/katibeh/Katibeh-Regular.ttf", False),
    ("Mirza-Regular.ttf", f"{GF}/mirza/Mirza-Regular.ttf", False),
    ("Mirza-Bold.ttf", f"{GF}/mirza/Mirza-Bold.ttf", False),
    # Modern book, textbook, web & news Arabic fonts
    ("Cairo.ttf", f"{GF}/cairo/Cairo%5Bslnt%2Cwght%5D.ttf", False),
    ("Tajawal-Regular.ttf", f"{GF}/tajawal/Tajawal-Regular.ttf", False),
    ("Tajawal-Bold.ttf", f"{GF}/tajawal/Tajawal-Bold.ttf", False),
    ("Almarai-Regular.ttf", f"{GF}/almarai/Almarai-Regular.ttf", False),
    ("Almarai-Bold.ttf", f"{GF}/almarai/Almarai-Bold.ttf", False),
    ("IBMPlexSansArabic-Regular.ttf", f"{GF}/ibmplexsansarabic/IBMPlexSansArabic-Regular.ttf", False),
    ("IBMPlexSansArabic-Bold.ttf", f"{GF}/ibmplexsansarabic/IBMPlexSansArabic-Bold.ttf", False),
    ("NotoSansArabic.ttf", f"{GF}/notosansarabic/NotoSansArabic%5Bwdth%2Cwght%5D.ttf", False),
    ("NotoKufiArabic.ttf", f"{GF}/notokufiarabic/NotoKufiArabic%5Bwght%5D.ttf", False),
    ("ReadexPro.ttf", f"{GF}/readexpro/ReadexPro%5BHEXP%2Cwght%5D.ttf", False),
    ("ElMessiri.ttf", f"{GF}/elmessiri/ElMessiri%5Bwght%5D.ttf", False),
    ("Changa.ttf", f"{GF}/changa/Changa%5Bwght%5D.ttf", False),
    ("Mada.ttf", f"{GF}/mada/Mada%5Bwght%5D.ttf", False),
    ("Alexandria.ttf", f"{GF}/alexandria/Alexandria%5Bwght%5D.ttf", False),
    ("Vazirmatn.ttf", f"{GF}/vazirmatn/Vazirmatn%5Bwght%5D.ttf", False),
    ("Rubik.ttf", f"{GF}/rubik/Rubik%5Bwght%5D.ttf", False),
    ("BalooBhaijaan2.ttf", f"{GF}/baloobhaijaan2/BalooBhaijaan2%5Bwght%5D.ttf", False),
    # Calligraphic / classical headings & decorative accents
    ("ArefRuqaa-Regular.ttf", f"{GF}/arefruqaa/ArefRuqaa-Regular.ttf", False),
    ("ArefRuqaa-Bold.ttf", f"{GF}/arefruqaa/ArefRuqaa-Bold.ttf", False),
    ("ReemKufi.ttf", f"{GF}/reemkufi/ReemKufi%5Bwght%5D.ttf", False),
    ("Rakkas-Regular.ttf", f"{GF}/rakkas/Rakkas-Regular.ttf", False),
    ("Gulzar-Regular.ttf", f"{GF}/gulzar/Gulzar-Regular.ttf", False),
    ("Lalezar-Regular.ttf", f"{GF}/lalezar/Lalezar-Regular.ttf", False),
]


def _verify_arabic_font(path: Path) -> bool:
    try:
        font = TTFont(str(path))
        cmap = font.getBestCmap() or {}
        # Must cover basic Arabic alphabet (alef, beh, jeem, seen, meem, noon, yeh)
        required = [0x0627, 0x0628, 0x062C, 0x0633, 0x0645, 0x0646, 0x064A]
        return all(cp in cmap for cp in required)
    except Exception:
        return False


def fetch_fonts(out_dir: Path, core_only: bool = False, timeout: int = 20) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    entries = [e for e in FONT_CATALOG if not core_only or e[2]]
    for filename, url, _ in entries:
        dest = out_dir / filename
        if dest.exists() and _verify_arabic_font(dest):
            downloaded.append(dest)
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "waraqa/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            dest.write_bytes(data)
            if _verify_arabic_font(dest):
                downloaded.append(dest)
                print(f"[ok] {filename} ({len(data) // 1024} KB)")
            else:
                dest.unlink(missing_ok=True)
                print(f"[skip] {filename}: failed Arabic glyph verification")
        except Exception as e:
            dest.unlink(missing_ok=True)
            print(f"[warn] {filename}: {e}")
    return downloaded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download open-licensed Arabic fonts for synthetic OCR training.")
    parser.add_argument("--out", type=Path, default=Path("data/fonts"))
    parser.add_argument("--core-only", action="store_true", help="download only the 6 core Naskh/turath book fonts")
    args = parser.parse_args(argv)
    fonts = fetch_fonts(args.out, core_only=args.core_only)
    print(f"ready: {len(fonts)} verified Arabic fonts in {args.out}")
    return 0 if fonts else 1


if __name__ == "__main__":
    raise SystemExit(main())
