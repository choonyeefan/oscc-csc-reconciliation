#!/usr/bin/env python3
"""
md2pdf.py — render a manuscript Markdown file to PDF with ReportLab.

Written because xhtml2pdf silently renders U+0107 (c-acute, as in Petrovic,
Mojsilovic, Jaukovic, Ilic) and U+2010 (HYPHEN) as black boxes regardless of
which TTF is registered -- verified by per-character probe. Corrupting an
author's name to work around a renderer bug is not acceptable, so the layout
is done directly in ReportLab, which embeds the TTF properly.

    python md2pdf.py INPUT.md OUTPUT.pdf

Supports the block types this manuscript actually uses: ATX headings, pipe
tables, ordered lists, paragraphs. Inline: **bold**, *italic*, `code`,
~sub~, ^sup^, bare URLs. Everything else is passed through as text.
"""
import os
import re
import sys
import html as _html

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, KeepTogether,
                                PageTemplate, Paragraph, Spacer, Table,
                                TableStyle)

FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__),
                        "mpl-data", "fonts", "ttf")
BASE, BOLD, ITAL, BITAL, MONO = "DJV", "DJV-b", "DJV-i", "DJV-bi", "DJV-m"


def register_fonts(font_dir=FONT_DIR):
    """Register DejaVu. It covers Greek, maths operators and Latin Extended-A,
    which this manuscript needs (epsilon, Sigma, arrows, c-acute)."""
    for name, filename in [(BASE, "DejaVuSans.ttf"),
                           (BOLD, "DejaVuSans-Bold.ttf"),
                           (ITAL, "DejaVuSans-Oblique.ttf"),
                           (BITAL, "DejaVuSans-BoldOblique.ttf"),
                           (MONO, "DejaVuSansMono.ttf")]:
        pdfmetrics.registerFont(TTFont(name, os.path.join(font_dir, filename)))
    pdfmetrics.registerFontFamily(BASE, normal=BASE, bold=BOLD,
                                  italic=ITAL, boldItalic=BITAL)


def styles(body_size=9.5, leading_ratio=1.42):
    lead = body_size * leading_ratio
    common = dict(fontName=BASE, fontSize=body_size, leading=lead)
    return {
        "title": ParagraphStyle("title", fontName=BOLD, fontSize=14.5,
                                leading=18, spaceAfter=10, alignment=TA_LEFT),
        "h2": ParagraphStyle("h2", fontName=BOLD, fontSize=11.5, leading=14,
                             spaceBefore=13, spaceAfter=4, alignment=TA_LEFT),
        "h3": ParagraphStyle("h3", fontName=BOLD, fontSize=10, leading=12.5,
                             spaceBefore=10, spaceAfter=3, alignment=TA_LEFT),
        "h4": ParagraphStyle("h4", fontName=BOLD, fontSize=9.5, leading=12,
                             spaceBefore=8, spaceAfter=2, alignment=TA_LEFT),
        "body": ParagraphStyle("body", alignment=TA_JUSTIFY, spaceAfter=5,
                               **common),
        "front": ParagraphStyle("front", alignment=TA_LEFT, spaceAfter=3,
                                **common),
        "li": ParagraphStyle("li", alignment=TA_JUSTIFY, spaceAfter=3,
                             leftIndent=14, bulletIndent=2, **common),
        "ref": ParagraphStyle("ref", alignment=TA_LEFT, spaceAfter=4,
                              leftIndent=14, firstLineIndent=-14, **common),
        "cell": ParagraphStyle("cell", fontName=BASE, fontSize=7.8,
                               leading=9.6, alignment=TA_LEFT),
        "cellh": ParagraphStyle("cellh", fontName=BOLD, fontSize=7.8,
                                leading=9.6, alignment=TA_LEFT),
    }


_URL = re.compile(r"(?<![\(\"<])(https?://[^\s<>\)\]]+?)(?=[.,;:]?(?:\s|$))")


def inline(text):
    """Markdown inline -> ReportLab mini-HTML. Escapes first, so source angle
    brackets and ampersands survive."""
    out = _html.escape(text, quote=False)
    out = re.sub(r"\*\*\*(.+?)\*\*\*", r"<b><i>\1</i></b>", out)
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    out = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"<i>\1</i>", out)
    out = re.sub(r"`([^`\n]+?)`", rf'<font face="{MONO}" size="8">\1</font>', out)
    out = re.sub(r"~([^~\s]+?)~", r"<sub>\1</sub>", out)
    out = re.sub(r"\^([^\^\s]+?)\^", r"<super>\1</super>", out)
    # Affiliation markers written as a bare caret plus one letter -- "Wong,^a"
    # and "^a Department of ..." -- which paired-caret syntax does not cover.
    out = re.sub(r"\^([a-z0-9])(?=[\s,.;:]|$)", r"<super>\1</super>", out)
    out = re.sub(r"\[([^\]]+?)\]\(([^)]+?)\)", r'<link href="\2" color="#1a4f8a">\1</link>', out)
    out = _URL.sub(r'<link href="\1" color="#1a4f8a">\1</link>', out)
    # Markdown backslash escapes are source-level only; drop the backslash so
    # "\*" prints as "*" rather than as itself.
    out = re.sub(r"\\([\\`*_{}\[\]()#+\-.!~^|<>&$])", r"\1", out)
    return out


def split_row(line):
    cells = line.strip().strip("|").split("|")
    return [c.strip() for c in cells]


def build_table(rows, st, avail_width):
    header, body = rows[0], rows[1:]
    data = [[Paragraph(inline(c), st["cellh"]) for c in header]]
    for r in body:
        r = r + [""] * (len(header) - len(r))
        data.append([Paragraph(inline(c), st["cell"]) for c in r[:len(header)]])
    ncol = len(header)
    t = Table(data, colWidths=[avail_width / ncol] * ncol, repeatRows=1,
              hAlign="LEFT")
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    return t


def parse(md, st, avail_width):
    """Markdown -> list of flowables."""
    flow, i = [], 0
    lines = md.split("\n")
    in_refs = False
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            level, text = len(m.group(1)), m.group(2).strip()
            in_refs = text.lower().startswith("references")
            key = {1: "title", 2: "h2", 3: "h3"}.get(level, "h4")
            flow.append(Paragraph(inline(text), st[key]))
            i += 1
            continue

        if line.lstrip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                raw = lines[i]
                if not re.match(r"^\s*\|[\s:\-|]+\|\s*$", raw):
                    rows.append(split_row(raw))
                i += 1
            if rows:
                flow.append(Spacer(1, 4))
                flow.append(build_table(rows, st, avail_width))
                flow.append(Spacer(1, 6))
            continue

        m = re.match(r"^\s*(\d+)\.\s+(.*)$", line)
        if m:
            num, buf = m.group(1), [m.group(2)]
            i += 1
            while i < len(lines) and lines[i].strip() and \
                    not re.match(r"^\s*(\d+\.|[-*])\s+|^#{1,6}\s|^\s*\|", lines[i]):
                buf.append(lines[i].strip())
                i += 1
            flow.append(Paragraph(inline(" ".join(buf)), st["li"],
                                  bulletText=f"{num}."))
            continue

        m = re.match(r"^\s*[-*]\s+(.*)$", line)
        if m:
            buf = [m.group(1)]
            i += 1
            while i < len(lines) and lines[i].strip() and \
                    not re.match(r"^\s*(\d+\.|[-*])\s+|^#{1,6}\s|^\s*\|", lines[i]):
                buf.append(lines[i].strip())
                i += 1
            flow.append(Paragraph(inline(" ".join(buf)), st["li"],
                                  bulletText="\u2022"))
            continue

        buf = []
        while i < len(lines) and lines[i].strip() and \
                not re.match(r"^#{1,6}\s|^\s*\||^\s*(\d+\.|[-*])\s+", lines[i]):
            buf.append(lines[i].strip())
            i += 1
        para = " ".join(buf)
        style = st["ref"] if in_refs else st["body"]
        flow.append(Paragraph(inline(para), style))
    return flow


def render(md_path, pdf_path, title=None, font_dir=FONT_DIR):
    register_fonts(font_dir)
    st = styles()
    md = open(md_path, encoding="utf-8").read()
    # U+2010 HYPHEN -> ASCII hyphen-minus: identical in meaning and appearance,
    # and some PDF toolchains lack the glyph.
    md = md.replace("\u2010", "-")

    lm = rm = 2.0 * cm
    tm = bm = 2.1 * cm
    avail = A4[0] - lm - rm

    doc = BaseDocTemplate(pdf_path, pagesize=A4,
                          leftMargin=lm, rightMargin=rm,
                          topMargin=tm, bottomMargin=bm,
                          title=title or os.path.basename(md_path),
                          author="", subject="", creator="")
    frame = Frame(lm, bm, avail, A4[1] - tm - bm, id="body",
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    def footer(canvas, docu):
        canvas.saveState()
        canvas.setFont(BASE, 8)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawCentredString(A4[0] / 2.0, bm - 0.75 * cm, str(docu.page))
        canvas.restoreState()

    doc.addPageTemplates([PageTemplate(id="main", frames=[frame],
                                       onPage=footer)])
    doc.build(parse(md, st, avail))
    return pdf_path


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    out = render(sys.argv[1], sys.argv[2])
    print(f"wrote {out} ({os.path.getsize(out):,} bytes)")
