"""Render the Markdown policy corpus to PDF.

The Markdown is the source of truth — RAG ingests it directly in Phase 2, since
chunking clean Markdown headings beats re-extracting text out of a PDF we just
generated. The PDFs exist so the demo can show a real document to a human, and
so ingestion can be pointed at PDFs to prove the parser handles them.
"""

from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from claimvoice_claims.seed.data import POLICY_DOCS_DIR

PDF_DIR = POLICY_DOCS_DIR.parent / "policy_docs_pdf"

_INLINE_BOLD = re.compile(r"\*\*(.+?)\*\*")
_INLINE_ITALIC = re.compile(r"(?<!\*)\*([^*]+?)\*(?!\*)")


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "h1": ParagraphStyle(
            "h1", parent=base["Heading1"], fontSize=16, spaceBefore=18, spaceAfter=10
        ),
        "h2": ParagraphStyle(
            "h2", parent=base["Heading2"], fontSize=12.5, spaceBefore=12, spaceAfter=6
        ),
        "h3": ParagraphStyle(
            "h3", parent=base["Heading3"], fontSize=11, spaceBefore=9, spaceAfter=4
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["BodyText"],
            fontSize=9.5,
            leading=13.5,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "list": ParagraphStyle(
            "list", parent=base["BodyText"], fontSize=9.5, leading=13.5, leftIndent=18, spaceAfter=3
        ),
        "quote": ParagraphStyle(
            "quote",
            parent=base["BodyText"],
            fontSize=8.5,
            leading=11.5,
            leftIndent=14,
            textColor="#666666",
            spaceAfter=8,
        ),
    }


def _inline(text: str) -> str:
    """Markdown emphasis → ReportLab's mini-HTML. Escape first so policy text
    containing < or & (limits, ranges) doesn't blow up the XML parser."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = _INLINE_BOLD.sub(r"<b>\1</b>", text)
    return _INLINE_ITALIC.sub(r"<i>\1</i>", text)


def markdown_to_flowables(markdown: str, styles: dict[str, ParagraphStyle]) -> list[object]:
    """A deliberately small Markdown subset — headings, paragraphs, lists,
    blockquotes, horizontal rules. That is everything the corpus uses; a full
    Markdown engine here would be dependency weight for no gain."""
    flowables: list[object] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            flowables.append(Paragraph(_inline(" ".join(paragraph)), styles["body"]))
            paragraph.clear()

    for raw in markdown.splitlines():
        line = raw.rstrip()

        if not line.strip():
            flush()
            continue
        if line.startswith("---"):
            flush()
            flowables.append(PageBreak())
            continue
        if line.startswith("### "):
            flush()
            flowables.append(Paragraph(_inline(line[4:]), styles["h3"]))
            continue
        if line.startswith("## "):
            flush()
            flowables.append(Paragraph(_inline(line[3:]), styles["h2"]))
            continue
        if line.startswith("# "):
            flush()
            flowables.append(Paragraph(_inline(line[2:]), styles["h1"]))
            continue
        if line.startswith("> "):
            flush()
            flowables.append(Paragraph(_inline(line[2:]), styles["quote"]))
            continue
        if re.match(r"^\s*(\d+\.|[-*])\s+", line):
            flush()
            item = re.sub(r"^\s*(\d+\.|[-*])\s+", "", line)
            bullet = line.strip().split(" ", 1)[0]
            flowables.append(Paragraph(f"{bullet} {_inline(item)}", styles["list"]))
            continue

        paragraph.append(line.strip())

    flush()
    return flowables


def render_document(md_path: Path, out_dir: Path) -> Path:
    styles = _styles()
    out_path = out_dir / f"{md_path.stem}.pdf"
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=LETTER,
        leftMargin=0.9 * inch,
        rightMargin=0.9 * inch,
        topMargin=0.85 * inch,
        bottomMargin=0.85 * inch,
        title=md_path.stem,
        author="Meridian Mutual Insurance Company (synthetic)",
    )
    flowables = markdown_to_flowables(md_path.read_text(encoding="utf-8"), styles)
    flowables.append(Spacer(1, 12))
    doc.build(flowables)
    return out_path


def render_all(out_dir: Path | None = None) -> list[Path]:
    target = out_dir or PDF_DIR
    target.mkdir(parents=True, exist_ok=True)
    return [render_document(md, target) for md in sorted(POLICY_DOCS_DIR.glob("*.md"))]


def main() -> None:
    written = render_all()
    for path in written:
        print(f"rendered {path.name} ({path.stat().st_size // 1024} KB)")
    print(f"\n{len(written)} policy documents → {PDF_DIR}")


if __name__ == "__main__":
    main()
