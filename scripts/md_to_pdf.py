"""Convert a Markdown file to PDF using pure-Python tooling.

Usage:
    python scripts/md_to_pdf.py docs/dataset_details.md docs/dataset_details.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

import markdown
from xhtml2pdf import pisa

CSS = """
@page { size: A4; margin: 1.8cm 1.6cm; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 10.5pt; color: #1a1a1a; }
h1 { font-size: 18pt; color: #1f3b57; border-bottom: 2px solid #1f77b4; padding-bottom: 4px; }
h2 { font-size: 13.5pt; color: #1f3b57; margin-top: 16px; }
table { width: 100%; margin: 8px 0; }
th, td { border: 1px solid #b0bec5; padding: 4px 6px; font-size: 9.5pt; text-align: left; }
th { background: #e8f4fd; }
code { background: #f2f4f6; padding: 1px 3px; font-family: Courier, monospace; }
pre { background: #f2f4f6; padding: 8px; border-radius: 4px; font-size: 9pt; }
img { width: 72%; display: block; margin: 6px auto; }
"""


_ASCII_MAP = {
    "\u2192": "->", "\u2190": "<-", "\u2194": "<->", "\u21d2": "=>",
    "\u2265": ">=", "\u2264": "<=", "\u00d7": "x", "\u00f7": "/",
    "\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u00b0": " deg",
    "\u2248": "~", "\u0394": "Delta", "\u2212": "-", "\u00b1": "+/-",
}


def _to_ascii(text: str) -> str:
    for src, dst in _ASCII_MAP.items():
        text = text.replace(src, dst)
    return text


def md_to_pdf(md_path: str, pdf_path: str) -> None:
    text = Path(md_path).read_text(encoding="utf-8")
    html_body = markdown.markdown(
        text, extensions=["tables", "fenced_code", "sane_lists"]
    )
    html_body = _to_ascii(html_body)
    html = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html_body}</body></html>"

    Path(pdf_path).parent.mkdir(parents=True, exist_ok=True)
    with open(pdf_path, "wb") as fh:
        result = pisa.CreatePDF(
            src=html, dest=fh, encoding="utf-8", path=str(Path.cwd())
        )
    if result.err:
        raise SystemExit(f"PDF generation failed with {result.err} error(s)")
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "docs/dataset_details.md"
    dst = sys.argv[2] if len(sys.argv) > 2 else str(Path(src).with_suffix(".pdf"))
    md_to_pdf(src, dst)