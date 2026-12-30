#!/usr/bin/env python3
"""Render Paper 0 manuscript and supplement Markdown to cleanly formatted DOCX.

The module contains a small, dependency-light Markdown reader specialised for the
subset used by Paper 0 (headings, paragraphs, blockquote callout, horizontal
rules, bullet and numbered lists, pipe tables, inline bold/italic/code/sub/sup,
[[AUTHOR: ...]] tags) and a python-docx writer that produces publication-readable
Word documents.  It also embeds the figures directly with their captions and
runs automated text/table/heading/citation/number fidelity checks.

Usage:
    /path/to/.venv-dm6/bin/python render_docx.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.table import Table
from docx.text.paragraph import Paragraph

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]  # medcv/

MANUSCRIPT_MD = PROJECT_DIR / "paper0" / "manuscript" / "DRAFT-v8.md"
MANUSCRIPT_OUT = PROJECT_DIR / "paper0" / "manuscript" / "DRAFT-v8.docx"
SUPPLEMENT_MD = PROJECT_DIR / "runs" / "paper0" / "p0-fix6c" / "supplement.md"
CAPTIONS_MD = PROJECT_DIR / "runs" / "paper0" / "p0-fix6c" / "figures" / "CAPTIONS.md"
FIGURES_DIR = PROJECT_DIR / "runs" / "paper0" / "p0-fix6c" / "figures"
SUPPLEMENT_OUT = PROJECT_DIR / "paper0" / "manuscript" / "SUPPLEMENT-v8.docx"
PREVIEW_DIR = PROJECT_DIR / "runs" / "paper0" / "docx_preview"

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------
BODY_FONT = "Calibri"
CODE_FONT = "Consolas"

NAVY_H1 = RGBColor(0x14, 0x30, 0x5B)
NAVY_H2 = RGBColor(0x1F, 0x38, 0x64)
NAVY_H3 = RGBColor(0x2E, 0x54, 0x96)
BODY_TEXT = RGBColor(0x1F, 0x1F, 0x1F)
MUTED_GRAY = RGBColor(0x7F, 0x7F, 0x7F)
CAPTION_TEXT = RGBColor(0x33, 0x33, 0x33)
CODE_COLOR = RGBColor(0x6B, 0x3F, 0x1F)

HEADER_FILL = "F2F5F9"
ALT_ROW_FILL = "F7F9FB"
OUTER_RULE_COLOR = "1F3864"
HEADER_RULE_COLOR = "8FA3BF"
ROW_LINE_COLOR = "DCE3EB"
CALLOUT_FILL = "FFF4E5"
CALLOUT_ACCENT = "C05621"
H1_RULE_COLOR = "B8C4D6"
HEADER_RULE_LINE_COLOR = "D0D7E2"

BODY_SIZE_PT = 10.5
TABLE_CAPTION_SIZE_PT = 10.5
FIGURE_CAPTION_SIZE_PT = 9.5
REFERENCE_SIZE_PT = 10.0

# ---------------------------------------------------------------------------
# OOXML child ordering (Word schema is order-sensitive)
# ---------------------------------------------------------------------------
PPR_ORDER = [
    "w:pStyle", "w:keepNext", "w:keepLines", "w:pageBreakBefore", "w:framePr",
    "w:widowControl", "w:numPr", "w:suppressLineNumbers", "w:pBdr", "w:shd",
    "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap",
    "w:overflowPunct", "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN",
    "w:bidi", "w:adjustRightInd", "w:snapToGrid", "w:spacing", "w:ind",
    "w:contextualSpacing", "w:mirrorIndents", "w:suppressOverlap", "w:jc",
    "w:textDirection", "w:textAlignment", "w:textboxTightWrap", "w:outlineLvl",
    "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange",
]
PPR_ORDER = [qn(t) for t in PPR_ORDER]

TCPR_ORDER = [
    "w:cnfStyle", "w:tcW", "w:gridSpan", "w:hMerge", "w:vMerge", "w:tcBorders",
    "w:shd", "w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText",
    "w:vAlign", "w:hideMark", "w:headers", "w:cellIns", "w:cellDel",
    "w:cellMerge", "w:tcPrChange",
]
TCPR_ORDER = [qn(t) for t in TCPR_ORDER]

TRPR_ORDER = [
    "w:cnfStyle", "w:divId", "w:gridBefore", "w:gridAfter", "w:wBefore",
    "w:wAfter", "w:cantSplit", "w:trHeight", "w:tblHeader", "w:tblCellSpacing",
    "w:jc", "w:hidden", "w:ins", "w:del", "w:trPrChange",
]
TRPR_ORDER = [qn(t) for t in TRPR_ORDER]

TBLPR_ORDER = [
    "w:tblStyle", "w:tblpPr", "w:tblOverlap", "w:bidiVisual",
    "w:tblStyleRowBandSize", "w:tblStyleColBandSize", "w:tblW", "w:jc",
    "w:tblCellSpacing", "w:tblInd", "w:tblBorders", "w:shd", "w:tblLayout",
    "w:tblCellMar", "w:tblLook", "w:tblCaption", "w:tblDescription",
    "w:tblPrChange",
]
TBLPR_ORDER = [qn(t) for t in TBLPR_ORDER]

PBDR_ORDER = [qn(t) for t in ["w:top", "w:left", "w:bottom", "w:right", "w:between", "w:bar"]]
TBLBORDERS_ORDER = [qn(t) for t in ["w:top", "w:left", "w:bottom", "w:right", "w:insideH", "w:insideV"]]
TCBORDERS_ORDER = [qn(t) for t in ["w:top", "w:left", "w:bottom", "w:right", "w:insideH", "w:insideV", "w:tl2br", "w:tr2bl"]]
TBLCELLMAR_ORDER = [qn(t) for t in ["w:top", "w:left", "w:bottom", "w:right", "w:start", "w:end"]]


def _insert_ordered(parent, child, order):
    """Insert child into parent respecting the schema order list."""
    tag = child.tag
    idx = order.index(tag) if tag in order else len(order)
    for existing in list(parent):
        if existing.tag in order and order.index(existing.tag) > idx:
            existing.addprevious(child)
            return child
    parent.append(child)
    return child


def _set_ordered(parent, child, order):
    """Replace any existing child of the same tag with child, in correct order."""
    for existing in list(parent):
        if existing.tag == child.tag:
            parent.remove(existing)
    _insert_ordered(parent, child, order)
    return child


def _el(tag, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn(k), str(v))
    return e


# ---------------------------------------------------------------------------
# Inline Markdown
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RunSpec:
    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False
    sub: bool = False
    sup: bool = False
    highlight: bool = False


def _can_open_italic(text: str, i: int) -> bool:
    if i + 1 >= len(text) or text[i + 1].isspace():
        return False
    if i == 0:
        return True
    prev = text[i - 1]
    return prev.isspace() or prev in "([{\"'“‘—–"


def _find_italic_close(text: str, start: int) -> int:
    j = start
    while True:
        j = text.find("*", j)
        if j == -1:
            return -1
        nxt = text[j + 1] if j + 1 < len(text) else ""
        prev = text[j - 1] if j > 0 else ""
        if nxt == "*" or prev == "*":
            j += 1
            continue
        if prev.isspace():
            j += 1
            continue
        if nxt and not (nxt.isspace() or nxt in ".,;:)]}\"'”’"):
            j += 1
            continue
        return j


def _parse_inline(text: str, *, bold=False, italic=False, code=False,
                  sub=False, sup=False, highlight=False) -> list[RunSpec]:
    runs: list[RunSpec] = []
    buf: list[str] = []

    def flush():
        if buf:
            runs.append(RunSpec("".join(buf), bold=bold, italic=italic, code=code,
                                sub=sub, sup=sup, highlight=highlight))
            buf.clear()

    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        # code span (highest priority at a backtick)
        if ch == "`":
            j = text.find("`", i + 1)
            if j != -1:
                flush()
                runs.append(RunSpec(text[i + 1:j], bold=bold, italic=italic, code=True,
                                    sub=sub, sup=sup, highlight=highlight))
                i = j + 1
                continue
        # author tag
        if text.startswith("[[AUTHOR:", i):
            j = text.find("]]", i)
            if j != -1:
                flush()
                runs.append(RunSpec(text[i:j + 2], bold=bold, italic=italic, code=code,
                                    sub=sub, sup=sup, highlight=True))
                i = j + 2
                continue
        # bold
        if text.startswith("**", i):
            j = text.find("**", i + 2)
            if j != -1:
                flush()
                runs.extend(_parse_inline(text[i + 2:j], bold=True, italic=italic,
                                          code=code, sub=sub, sup=sup, highlight=highlight))
                i = j + 2
                continue
        # italic
        if ch == "*" and not text.startswith("**", i):
            if _can_open_italic(text, i):
                j = _find_italic_close(text, i + 1)
                if j != -1:
                    flush()
                    runs.extend(_parse_inline(text[i + 1:j], bold=bold, italic=True,
                                              code=code, sub=sub, sup=sup, highlight=highlight))
                    i = j + 1
                    continue
        # superscript / subscript tags
        for tag, flag in (("sub", "sub"), ("sup", "sup")):
            opener = f"<{tag}>"
            if text.startswith(opener, i):
                j = text.find(f"</{tag}>", i + len(opener))
                if j != -1:
                    flush()
                    kwargs = dict(bold=bold, italic=italic, code=code, sub=sub, sup=sup,
                                  highlight=highlight)
                    kwargs[flag] = True
                    runs.extend(_parse_inline(text[i + len(opener):j], **kwargs))
                    i = j + len(f"</{tag}>")
                    break
        else:
            buf.append(ch)
            i += 1
            continue
        continue
    flush()
    return runs


def parse_inline(text: str) -> list[RunSpec]:
    """Parse the Paper 0 inline Markdown subset into formatted runs."""
    return _parse_inline(text)


def inline_plain(text: str) -> str:
    """Canonical plain text of an inline Markdown string (as Word sees it)."""
    return "".join(r.text for r in parse_inline(text))


# ---------------------------------------------------------------------------
# Block Markdown
# ---------------------------------------------------------------------------
@dataclass
class Block:
    kind: str  # heading | paragraph | blockquote | hr | bullet_list | ordered_list | table
    text: str = ""
    level: int = 0
    items: list[str] = field(default_factory=list)
    start: int = 1
    header: list[str] = field(default_factory=list)
    aligns: list[str | None] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    line_no: int = 0


def split_table_row(line: str) -> list[str]:
    """Split a Markdown pipe-table row on unescaped pipes; unescape \\|."""
    s = line.strip()
    parts = re.split(r"(?<!\\)\|", s)
    if s.startswith("|"):
        parts = parts[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        parts = parts[:-1]
    return [p.strip().replace("\\|", "|") for p in parts]


def _alignment_from_cell(cell: str) -> str | None:
    c = cell.strip()
    left = c.startswith(":")
    right = c.endswith(":")
    if left and right:
        return "center"
    if right:
        return "right"
    if left:
        return "left"
    return None


def _is_separator_row(line: str) -> bool:
    if not line.strip().startswith("|"):
        return False
    cells = split_table_row(line)
    if not cells:
        return False
    return all(re.fullmatch(r":?-{1,}:?", c.replace(" ", "")) for c in cells)


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_ORDERED_RE = re.compile(r"^(\d+)\.\s+(.*)$")
_BULLET_RE = re.compile(r"^- (.*)$")


def parse_markdown(text: str) -> list[Block]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[Block] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        start_line = i + 1
        # heading
        m = _HEADING_RE.match(line)
        if m:
            blocks.append(Block(kind="heading", level=len(m.group(1)), text=m.group(2).strip(),
                                line_no=start_line))
            i += 1
            continue
        # horizontal rule
        if line.strip() == "---":
            blocks.append(Block(kind="hr", line_no=start_line))
            i += 1
            continue
        # blockquote (consecutive > lines -> one block)
        if line.startswith(">"):
            qlines = []
            while i < n and lines[i].startswith(">"):
                qlines.append(lines[i][1:].lstrip(" ") if lines[i].startswith("> ") else lines[i][1:])
                i += 1
            blocks.append(Block(kind="blockquote", text=" ".join(l.strip() for l in qlines).strip(),
                                line_no=start_line))
            continue
        # table
        if line.strip().startswith("|"):
            tlines = []
            while i < n and lines[i].strip().startswith("|"):
                tlines.append(lines[i])
                i += 1
            if len(tlines) < 2 or not _is_separator_row(tlines[1]):
                raise ValueError(f"Malformed table at line {start_line}: missing separator row")
            header = split_table_row(tlines[0])
            sep = split_table_row(tlines[1])
            aligns = [_alignment_from_cell(c) for c in sep]
            if len(sep) != len(header):
                raise ValueError(f"Table separator column count mismatch at line {start_line}: "
                                 f"{len(sep)} vs {len(header)}")
            rows = []
            for rline in tlines[2:]:
                cells = split_table_row(rline)
                if len(cells) != len(header):
                    raise ValueError(f"Table row column count mismatch at line {start_line}: "
                                     f"{len(cells)} vs {len(header)}")
                rows.append(cells)
            blocks.append(Block(kind="table", header=header, aligns=aligns, rows=rows,
                                line_no=start_line))
            continue
        # bullet list
        mb = _BULLET_RE.match(line)
        if mb:
            items = []
            while i < n:
                mb = _BULLET_RE.match(lines[i])
                if not mb:
                    break
                items.append(mb.group(1).strip())
                i += 1
            blocks.append(Block(kind="bullet_list", items=items, line_no=start_line))
            continue
        # ordered list
        mo = _ORDERED_RE.match(line)
        if mo:
            items = []
            start = int(mo.group(1))
            while i < n:
                mo = _ORDERED_RE.match(lines[i])
                if not mo:
                    break
                items.append(mo.group(2).strip())
                i += 1
            blocks.append(Block(kind="ordered_list", items=items, start=start, line_no=start_line))
            continue
        # paragraph: gather until blank or block starter
        plines = []
        while i < n:
            cur = lines[i]
            if not cur.strip():
                break
            if (_HEADING_RE.match(cur) or cur.strip() == "---" or cur.startswith(">")
                    or cur.strip().startswith("|") or _BULLET_RE.match(cur)
                    or _ORDERED_RE.match(cur)):
                break
            plines.append(cur.strip())
            i += 1
        blocks.append(Block(kind="paragraph", text=" ".join(plines), line_no=start_line))
    return blocks


def expected_paragraph_texts(blocks: Sequence[Block]) -> list[str]:
    """Ordered non-empty body-paragraph texts (without table blocks)."""
    out: list[str] = []
    for b in blocks:
        if b.kind in ("heading", "paragraph", "blockquote"):
            t = inline_plain(b.text)
            if t.strip():
                out.append(t)
        elif b.kind in ("bullet_list", "ordered_list"):
            for it in b.items:
                t = inline_plain(it)
                if t.strip():
                    out.append(t)
        # hr and table produce no body-paragraph text
    return out


def expected_tables(blocks: Sequence[Block]):
    out = []
    for b in blocks:
        if b.kind == "table":
            out.append({
                "header": [inline_plain(c) for c in b.header],
                "rows": [[inline_plain(c) for c in r] for r in b.rows],
            })
    return out


def canonical_source_text(blocks: Sequence[Block]) -> str:
    parts: list[str] = []
    for b in blocks:
        if b.kind in ("heading", "paragraph", "blockquote"):
            parts.append(inline_plain(b.text))
        elif b.kind in ("bullet_list", "ordered_list"):
            parts.extend(inline_plain(it) for it in b.items)
        elif b.kind == "table":
            parts.extend(inline_plain(c) for c in b.header)
            for r in b.rows:
                parts.extend(inline_plain(c) for c in r)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Rendering configuration
# ---------------------------------------------------------------------------
@dataclass
class RenderConfig:
    kind: str  # "manuscript" or "supplement"
    landscape: bool
    header_text: str
    table_font_pt: float
    table_total_width_in: float
    figure_max_w_in: float
    figure_max_h_in: float


MANUSCRIPT_CFG = RenderConfig(
    kind="manuscript",
    landscape=False,
    header_text="Testing only on biopsied patients: an audit of PAD-UFES-20",
    table_font_pt=9.5,
    table_total_width_in=6.5,
    figure_max_w_in=6.2,
    figure_max_h_in=5.2,
)
SUPPLEMENT_CFG = RenderConfig(
    kind="supplement",
    landscape=True,
    header_text="Supplementary material — Testing only on biopsied patients: an audit of PAD-UFES-20",
    table_font_pt=9.0,
    table_total_width_in=9.7,
    figure_max_w_in=9.2,
    figure_max_h_in=5.5,
)


# ---------------------------------------------------------------------------
# python-docx helpers
# ---------------------------------------------------------------------------
def _set_rfonts(rPr, name: str):
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for att in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if qn(att) in rFonts.attrib:
            del rFonts.attrib[qn(att)]
    for att in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rFonts.set(qn(att), name)


def _set_style_font(style, *, name=BODY_FONT, size=None, bold=None, color=None,
                    italic=None):
    rPr = style.element.get_or_add_rPr()
    _set_rfonts(rPr, name)
    if size is not None:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if color is not None:
        style.font.color.rgb = color


def _set_run_font(run, name: str):
    rPr = run._element.get_or_add_rPr()
    _set_rfonts(rPr, name)


def _add_inline_runs(paragraph, text: str, *, size_pt: float | None = BODY_SIZE_PT,
                     color: RGBColor | None = None, bold=False, italic=False):
    for spec in parse_inline(text):
        run = paragraph.add_run(spec.text)
        font = run.font
        if spec.code:
            _set_run_font(run, CODE_FONT)
            base = size_pt if size_pt is not None else BODY_SIZE_PT
            font.size = Pt(max(7.5, base - 0.8))
            font.color.rgb = CODE_COLOR
        else:
            _set_run_font(run, BODY_FONT)
            if size_pt is not None:
                font.size = Pt(size_pt)
            if color is not None:
                font.color.rgb = color
        if spec.bold or bold:
            font.bold = True
        if spec.italic or italic:
            font.italic = True
        if spec.sub:
            font.subscript = True
        if spec.sup:
            font.superscript = True
        if spec.highlight:
            font.highlight_color = WD_COLOR_INDEX.YELLOW


def _add_paragraph_border(paragraph_or_pPr, side: str, *, sz: int, color: str,
                          space: int = 4) -> None:
    if hasattr(paragraph_or_pPr, "_p"):
        pPr = paragraph_or_pPr._p.get_or_add_pPr()
    elif hasattr(paragraph_or_pPr, "element"):
        pPr = paragraph_or_pPr.element.get_or_add_pPr()
    else:
        pPr = paragraph_or_pPr
    pBdr = pPr.find(qn("w:pBdr"))
    if pBdr is None:
        pBdr = OxmlElement("w:pBdr")
        _insert_ordered(pPr, pBdr, PPR_ORDER)
    for existing in pBdr.findall(qn(f"w:{side}")):
        pBdr.remove(existing)
    edge = _el(f"w:{side}", **{"w:val": "single", "w:sz": str(sz), "w:space": str(space),
                               "w:color": color})
    _insert_ordered(pBdr, edge, PBDR_ORDER)


def _shade_paragraph(p, fill: str):
    pPr = p._p.get_or_add_pPr()
    shd = _el("w:shd", **{"w:val": "clear", "w:color": "auto", "w:fill": fill})
    _set_ordered(pPr, shd, PPR_ORDER)


def _configure_styles(doc: Document):
    normal = doc.styles["Normal"]
    _set_style_font(normal, name=BODY_FONT, size=BODY_SIZE_PT, color=BODY_TEXT)
    pf = normal.paragraph_format
    pf.line_spacing = 1.15
    pf.space_before = Pt(0)
    pf.space_after = Pt(5)
    pf.widow_control = True

    specs = {
        1: dict(size=18, color=NAVY_H1, before=16, after=8, line=1.05),
        2: dict(size=13.5, color=NAVY_H2, before=14, after=5, line=1.05),
        3: dict(size=11, color=NAVY_H3, before=10, after=3, line=1.05),
    }
    for level, sp in specs.items():
        st = doc.styles[f"Heading {level}"]
        _set_style_font(st, name=BODY_FONT, size=sp["size"], bold=True, color=sp["color"])
        pf = st.paragraph_format
        pf.keep_with_next = True
        pf.keep_together = True
        pf.space_before = Pt(sp["before"])
        pf.space_after = Pt(sp["after"])
        pf.line_spacing = sp["line"]
        if level == 1:
            _add_paragraph_border(st, "bottom", sz=8, color=H1_RULE_COLOR, space=4)


# ---------------------------------------------------------------------------
# Numbering (bullets and numbered lists via Word numbering XML)
# ---------------------------------------------------------------------------
class NumberingManager:
    def __init__(self, doc: Document):
        self.numbering = doc.part.numbering_part.element
        abs_ids = [int(e.get(qn("w:abstractNumId")))
                   for e in self.numbering.findall(qn("w:abstractNum"))]
        num_ids = [int(e.get(qn("w:numId")))
                   for e in self.numbering.findall(qn("w:num"))]
        self._next_abs = (max(abs_ids) + 1) if abs_ids else 0
        self._next_num = (max(num_ids) + 1) if num_ids else 1
        self.bullet_abs = self._add_abstract("bullet", left=360, hanging=220)
        self.decimal_abs = self._add_abstract("decimal", left=360, hanging=220)
        self.reference_abs = self._add_abstract("decimal", left=432, hanging=432)
        self.bullet_num = self._add_num(self.bullet_abs, start=None)

    def _add_abstract(self, kind: str, *, left: int, hanging: int) -> int:
        aid = self._next_abs
        self._next_abs += 1
        abs_el = _el("w:abstractNum", **{"w:abstractNumId": str(aid)})
        abs_el.append(_el("w:multiLevelType", **{"w:val": "singleLevel"}))
        lvl = _el("w:lvl", **{"w:ilvl": "0"})
        lvl.append(_el("w:start", **{"w:val": "1"}))
        if kind == "bullet":
            lvl.append(_el("w:numFmt", **{"w:val": "bullet"}))
            lvl.append(_el("w:lvlText", **{"w:val": "•"}))
        else:
            lvl.append(_el("w:numFmt", **{"w:val": "decimal"}))
            lvl.append(_el("w:lvlText", **{"w:val": "%1."}))
        lvl.append(_el("w:lvlJc", **{"w:val": "left"}))
        pPr = OxmlElement("w:pPr")
        pPr.append(_el("w:ind", **{"w:left": str(left), "w:hanging": str(hanging)}))
        lvl.append(pPr)
        rPr = OxmlElement("w:rPr")
        rPr.append(_el("w:rFonts", **{"w:ascii": BODY_FONT, "w:hAnsi": BODY_FONT,
                                      "w:hint": "default"}))
        lvl.append(rPr)
        abs_el.append(lvl)
        first_num = self.numbering.find(qn("w:num"))
        if first_num is not None:
            first_num.addprevious(abs_el)
        else:
            self.numbering.append(abs_el)
        return aid

    def _add_num(self, abstract_id: int, *, start: int | None) -> int:
        nid = self._next_num
        self._next_num += 1
        num_el = _el("w:num", **{"w:numId": str(nid)})
        num_el.append(_el("w:abstractNumId", **{"w:val": str(abstract_id)}))
        if start is not None:
            override = OxmlElement("w:lvlOverride")
            override.set(qn("w:ilvl"), "0")
            override.append(_el("w:startOverride", **{"w:val": str(start)}))
            num_el.append(override)
        self.numbering.append(num_el)
        return nid

    def new_ordered(self, *, start: int, references: bool = False) -> int:
        abs_id = self.reference_abs if references else self.decimal_abs
        return self._add_num(abs_id, start=start)


def _apply_numbering(paragraph, num_id: int, *, references: bool):
    pPr = paragraph._p.get_or_add_pPr()
    numPr = OxmlElement("w:numPr")
    numPr.append(_el("w:ilvl", **{"w:val": "0"}))
    numPr.append(_el("w:numId", **{"w:val": str(num_id)}))
    _set_ordered(pPr, numPr, PPR_ORDER)
    pf = paragraph.paragraph_format
    if references:
        pf.left_indent = Inches(0.3)
        pf.first_line_indent = Inches(-0.3)
    else:
        pf.left_indent = Inches(0.3)
        pf.first_line_indent = Inches(-0.2)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def _canonical_len(s: str) -> int:
    return len(inline_plain(s))


_SEGMENT_RE = re.compile(r"[^\s\-/]+[-/]?")


def _longest_break_segment(text: str) -> int:
    longest = 1
    for word in text.split():
        if len(word) <= 12:
            longest = max(longest, len(word))
        else:
            for seg in _SEGMENT_RE.findall(word):
                longest = max(longest, len(seg))
    return longest


def compute_column_widths(header: Sequence[str], rows: Sequence[Sequence[str]],
                          total_twips: int, font_pt: float = 9.0,
                          cell_margin_twips: int = 75) -> list[int]:
    """Heuristic content-aware column widths (twips) summing to total_twips."""
    n = len(header)
    if n == 0:
        return []
    char_w_in = max(0.042, font_pt * 0.0070)
    margin_in = 2.0 * cell_margin_twips / 1440.0
    if n >= 14:
        base_min_in = 0.34
    elif n >= 11:
        base_min_in = 0.40
    elif n >= 8:
        base_min_in = 0.46
    else:
        base_min_in = 0.55

    mins: list[float] = []
    weights: list[float] = []
    for i in range(n):
        col_texts = [header[i]] + [r[i] for r in rows if i < len(r)]
        plain_cols = [inline_plain(s) for s in col_texts]
        lens = [len(s) for s in plain_cols]
        max_len = max(lens) if lens else 0
        longest_seg = max((_longest_break_segment(s) for s in plain_cols), default=1)
        # a header word (bold) and a short data value should not be broken mid-word
        need_word = min(longest_seg, 16) * char_w_in * 1.05 + margin_in
        need_data = (max_len * char_w_in + margin_in) if max_len <= 12 else 0.0
        need_in = max(base_min_in, need_word, need_data)
        mins.append(need_in * 1440.0)
        weight = max(4.0, min(float(max_len), 120.0))
        weight = max(weight, min(longest_seg, 22) * 0.9)
        weights.append(weight)

    total_min = sum(mins)
    if total_min > total_twips:
        scale = total_twips / total_min
        mins = [m * scale for m in mins]
        remaining = 0.0
    else:
        remaining = total_twips - total_min
    sumw = sum(weights) or 1.0
    widths = [m + remaining * (w / sumw) for m, w in zip(mins, weights)]
    widths_i = [int(round(x)) for x in widths]
    widths_i[-1] += total_twips - sum(widths_i)
    if widths_i[-1] < 1:
        # extremely unlikely; fall back to equal widths
        base = total_twips // n
        widths_i = [base] * n
        widths_i[-1] += total_twips - sum(widths_i)
    return widths_i


_NUMERIC_CELL_RE = re.compile(r"^[−+\-]?(?:\d+(?:,\d{3})*)(?:\.\d+)?(?:[eE][+\-]?\d+)?%?$")


def _is_numeric_column(rows: Sequence[Sequence[str]], col: int) -> bool:
    values = []
    for r in rows:
        if col >= len(r):
            continue
        v = inline_plain(r[col]).strip()
        if v and v not in ("—", "–", "-", "n/a", "NR"):
            values.append(v)
    if not values:
        return False
    numeric = sum(1 for v in values if _NUMERIC_CELL_RE.match(v))
    return numeric / len(values) >= 0.6


def _resolve_alignments(header, aligns, rows) -> list[str]:
    out = []
    for i in range(len(header)):
        a = aligns[i] if i < len(aligns) and aligns[i] else None
        if a is None:
            a = "right" if _is_numeric_column(rows, i) else "left"
        out.append(a)
    return out


def _set_cell_width(cell, twips: int):
    tcPr = cell._tc.get_or_add_tcPr()
    tcW = tcPr.find(qn("w:tcW"))
    if tcW is None:
        tcW = OxmlElement("w:tcW")
        _insert_ordered(tcPr, tcW, TCPR_ORDER)
    tcW.set(qn("w:w"), str(twips))
    tcW.set(qn("w:type"), "dxa")


def _shade_cell(cell, fill: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = _el("w:shd", **{"w:val": "clear", "w:color": "auto", "w:fill": fill})
    _set_ordered(tcPr, shd, TCPR_ORDER)


def _border_cell_bottom(cell, *, sz: int, color: str):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        _insert_ordered(tcPr, borders, TCPR_ORDER)
    for existing in borders.findall(qn("w:bottom")):
        borders.remove(existing)
    borders.append(_el("w:bottom", **{"w:val": "single", "w:sz": str(sz), "w:space": "0",
                                     "w:color": color}))


def add_table(doc: Document, block: Block, *, font_size_pt: float,
              total_width_in: float, cell_margin_twips: int = 75) -> Table:
    header = block.header
    rows = block.rows
    ncols = len(header)
    nrows = 1 + len(rows)
    table = doc.add_table(rows=nrows, cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    total_twips = int(round(total_width_in * 1440))
    widths = compute_column_widths(header, rows, total_twips, font_pt=font_size_pt,
                                   cell_margin_twips=cell_margin_twips)
    aligns = _resolve_alignments(header, block.aligns, rows)

    tbl = table._tbl
    tblPr = tbl.tblPr
    # fixed layout + total width
    _set_ordered(tblPr, _el("w:tblW", **{"w:w": str(total_twips), "w:type": "dxa"}),
                 TBLPR_ORDER)
    _set_ordered(tblPr, _el("w:tblLayout", **{"w:type": "fixed"}), TBLPR_ORDER)

    # borders: booktabs style (outer top/bottom rules, thin row dividers, no vertical)
    borders = OxmlElement("w:tblBorders")
    edge_specs = [
        ("top", "single", 12, OUTER_RULE_COLOR),
        ("left", "nil", None, None),
        ("bottom", "single", 12, OUTER_RULE_COLOR),
        ("right", "nil", None, None),
        ("insideH", "single", 4, ROW_LINE_COLOR),
        ("insideV", "nil", None, None),
    ]
    for edge, val, sz, color in edge_specs:
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), val)
        if val != "nil":
            e.set(qn("w:sz"), str(sz))
            e.set(qn("w:space"), "0")
            e.set(qn("w:color"), color)
        borders.append(e)
    _set_ordered(tblPr, borders, TBLPR_ORDER)

    # compact cell margins
    cell_mar = OxmlElement("w:tblCellMar")
    for side, val in (("top", 45), ("left", cell_margin_twips),
                      ("bottom", 45), ("right", cell_margin_twips)):
        cell_mar.append(_el(f"w:{side}", **{"w:w": str(val), "w:type": "dxa"}))
    _set_ordered(tblPr, cell_mar, TBLPR_ORDER)

    # grid columns
    grid = tbl.find(qn("w:tblGrid"))
    if grid is None:
        grid = OxmlElement("w:tblGrid")
        tblPr.addnext(grid)
    for gc in list(grid.findall(qn("w:gridCol"))):
        grid.remove(gc)
    for w in widths:
        grid.append(_el("w:gridCol", **{"w:w": str(w)}))

    align_map = {
        "left": WD_ALIGN_PARAGRAPH.LEFT,
        "center": WD_ALIGN_PARAGRAPH.CENTER,
        "right": WD_ALIGN_PARAGRAPH.RIGHT,
    }

    # vertical alignment: middle for short tables, top for long text cells
    max_cell_len = 0
    for r in rows:
        for c in r:
            max_cell_len = max(max_cell_len, len(inline_plain(c)))
    valign = WD_ALIGN_VERTICAL.TOP if max_cell_len > 120 else WD_ALIGN_VERTICAL.CENTER

    for r_idx in range(nrows):
        row = table.rows[r_idx]
        trPr = row._tr.get_or_add_trPr()
        _set_ordered(trPr, OxmlElement("w:cantSplit"), TRPR_ORDER)
        if r_idx == 0:
            _set_ordered(trPr, OxmlElement("w:tblHeader"), TRPR_ORDER)
        is_header = r_idx == 0
        data_idx = r_idx - 1
        for c_idx in range(ncols):
            cell = row.cells[c_idx]
            _set_cell_width(cell, widths[c_idx])
            cell.vertical_alignment = valign
            if is_header:
                _shade_cell(cell, HEADER_FILL)
                _border_cell_bottom(cell, sz=6, color=HEADER_RULE_COLOR)
            elif data_idx % 2 == 1:
                _shade_cell(cell, ALT_ROW_FILL)
            p = cell.paragraphs[0]
            pf = p.paragraph_format
            pf.space_before = Pt(0)
            pf.space_after = Pt(0)
            pf.line_spacing = 1.0
            p.alignment = align_map[aligns[c_idx]]
            text = header[c_idx] if is_header else rows[data_idx][c_idx]
            _add_inline_runs(p, text, size_pt=font_size_pt,
                             color=NAVY_H2 if is_header else BODY_TEXT,
                             bold=is_header)
    return table


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _fit_image(path: Path, max_w_in: float, max_h_in: float) -> tuple[float, float]:
    with Image.open(path) as im:
        px_w, px_h = im.size
    scale = min(max_w_in / px_w, max_h_in / px_h)
    return px_w * scale, px_h * scale


def add_figure(doc: Document, image_path: Path, cfg: RenderConfig) -> Paragraph:
    if not image_path.exists():
        raise FileNotFoundError(f"Figure image not found: {image_path}")
    w_in, _h_in = _fit_image(image_path, cfg.figure_max_w_in, cfg.figure_max_h_in)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(8)
    pf.space_after = Pt(2)
    pf.keep_with_next = True
    pf.keep_together = True
    run = p.add_run()
    run.add_picture(str(image_path), width=Inches(w_in))
    return p


# ---------------------------------------------------------------------------
# Header / footer
# ---------------------------------------------------------------------------
def _add_page_field(paragraph):
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = "1"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(t)
    run._r.append(fld_end)
    run.font.size = Pt(8.5)
    run.font.color.rgb = MUTED_GRAY
    _set_run_font(run, BODY_FONT)


def _setup_header_footer(section, header_text: str):
    section.different_first_page_header_footer = True

    header = section.header
    hp = header.paragraphs[0]
    hp.text = ""
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp.paragraph_format.space_after = Pt(0)
    run = hp.add_run(header_text)
    _set_run_font(run, BODY_FONT)
    run.font.size = Pt(8.5)
    run.font.color.rgb = MUTED_GRAY
    _add_paragraph_border(hp, "bottom", sz=4, color=HEADER_RULE_LINE_COLOR, space=4)

    # First-page header intentionally empty (suppressed on page 1)
    fph = section.first_page_header
    for fp in fph.paragraphs:
        for r in list(fp.runs):
            r._element.getparent().remove(r._element)
        fp.text = ""

    for footer in (section.footer, section.first_page_footer):
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fp.paragraph_format.space_before = Pt(0)
        fp.paragraph_format.space_after = Pt(0)
        _add_page_field(fp)


def new_document(cfg: RenderConfig) -> Document:
    doc = Document()
    sec = doc.sections[0]
    if cfg.landscape:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width = Inches(11)
        sec.page_height = Inches(8.5)
        margin = 0.65
    else:
        sec.orientation = WD_ORIENT.PORTRAIT
        sec.page_width = Inches(8.5)
        sec.page_height = Inches(11)
        margin = 1.0
    sec.left_margin = sec.right_margin = Inches(margin)
    sec.top_margin = sec.bottom_margin = Inches(margin)
    sec.header_distance = Inches(0.35)
    sec.footer_distance = Inches(0.3)
    _configure_styles(doc)
    _setup_header_footer(sec, cfg.header_text)
    doc.core_properties.title = cfg.header_text
    doc.core_properties.author = "Paper 0 draft renderer"
    return doc


# ---------------------------------------------------------------------------
# Block rendering
# ---------------------------------------------------------------------------
_FIGURE_LABEL_RE = re.compile(r"^\*\*Figure ([A-Z]?\d+)\.")
_SUPP_FIGURE_FILES = {
    "S1": "figS1_patient_flow.png",
    "S2": "figS2_duplicate_analyses.png",
    "S3": "figS3_mechanism.png",
}


def _plain_start(raw: str, prefix: str) -> bool:
    return inline_plain(raw).startswith(prefix)


def render_blocks(doc: Document, blocks: Sequence[Block], cfg: RenderConfig, figures_dir: Path,
                  numbering: NumberingManager, *, page_break_before_first_heading: bool = False):
    in_author_zone = False
    title_done = False
    first_heading_pending = page_break_before_first_heading
    current_section = ""
    prev_block_kind = None
    last_was_table = False
    n_blocks = len(blocks)

    for idx, b in enumerate(blocks):
        next_kind = blocks[idx + 1].kind if idx + 1 < n_blocks else None

        if b.kind == "heading":
            level = min(max(b.level, 1), 3)
            p = doc.add_paragraph(style=f"Heading {level}")
            _add_inline_runs(p, b.text, size_pt=None)
            if first_heading_pending:
                p.paragraph_format.page_break_before = True
                first_heading_pending = False
            if cfg.kind == "manuscript" and level == 1 and not title_done:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                title_done = True
                in_author_zone = True
            if level <= 2:
                current_section = inline_plain(b.text)
            last_was_table = False

        elif b.kind == "hr":
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.space_before = Pt(2)
            pf.space_after = Pt(8)
            pf.line_spacing = 1.0
            _add_paragraph_border(p, "bottom", sz=6, color="C9D2DF", space=1)
            in_author_zone = False
            last_was_table = False

        elif b.kind == "blockquote":
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent = Inches(0.14)
            pf.right_indent = Inches(0.08)
            pf.space_before = Pt(8)
            pf.space_after = Pt(12)
            pf.line_spacing = 1.1
            pf.keep_together = True
            _add_paragraph_border(p, "left", sz=24, color=CALLOUT_ACCENT, space=8)
            _shade_paragraph(p, CALLOUT_FILL)
            _add_inline_runs(p, b.text, size_pt=9.5, color=RGBColor(0x33, 0x2B, 0x22))
            last_was_table = False

        elif b.kind in ("bullet_list", "ordered_list"):
            is_refs = (b.kind == "ordered_list" and current_section == "References")
            if b.kind == "bullet_list":
                num_id = numbering.bullet_num
            else:
                num_id = numbering.new_ordered(start=b.start, references=is_refs)
            size_pt = REFERENCE_SIZE_PT if is_refs else BODY_SIZE_PT
            for item in b.items:
                p = doc.add_paragraph()
                pf = p.paragraph_format
                _apply_numbering(p, num_id, references=is_refs)
                pf.space_after = Pt(3 if not is_refs else 2.5)
                pf.line_spacing = 1.1 if is_refs else 1.15
                pf.keep_together = True
                _add_inline_runs(p, item, size_pt=size_pt)
            last_was_table = False

        elif b.kind == "table":
            if last_was_table:
                spacer = doc.add_paragraph()
                spacer.paragraph_format.space_before = Pt(0)
                spacer.paragraph_format.space_after = Pt(0)
                spacer.paragraph_format.line_spacing = 1.0
                for r in spacer.runs:
                    r.font.size = Pt(4)
            ncols = len(b.header)
            font_pt = cfg.table_font_pt
            lr_tw = 75
            if cfg.kind == "supplement" and ncols >= 12:
                font_pt = 8.5
                lr_tw = 40
            add_table(doc, b, font_size_pt=font_pt,
                      total_width_in=cfg.table_total_width_in,
                      cell_margin_twips=lr_tw)
            last_was_table = True

        elif b.kind == "paragraph":
            plain = inline_plain(b.text)
            # figure caption?
            fig_match = _FIGURE_LABEL_RE.match(b.text)
            is_caption = False
            if fig_match:
                label = fig_match.group(1)
                if cfg.kind == "manuscript" and label in ("1", "2", "3"):
                    fm = re.search(r"File:\s*`([^`]+)`", b.text)
                    if fm:
                        add_figure(doc, figures_dir / f"{fm.group(1)}.png", cfg)
                        is_caption = True
                elif cfg.kind == "supplement":
                    if label in _SUPP_FIGURE_FILES:
                        add_figure(doc, figures_dir / _SUPP_FIGURE_FILES[label], cfg)
                    is_caption = True
            if is_caption:
                p = doc.add_paragraph()
                pf = p.paragraph_format
                pf.space_before = Pt(2)
                pf.space_after = Pt(10)
                pf.line_spacing = 1.1
                pf.keep_together = True
                _add_inline_runs(p, b.text, size_pt=FIGURE_CAPTION_SIZE_PT,
                                 color=CAPTION_TEXT)
                last_was_table = False
                continue

            # author / affiliation zone directly under the manuscript title
            if cfg.kind == "manuscript" and in_author_zone:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pf = p.paragraph_format
                pf.space_after = Pt(2)
                pf.line_spacing = 1.1
                _add_inline_runs(p, b.text, size_pt=11.0)
                last_was_table = False
                continue

            p = doc.add_paragraph()
            pf = p.paragraph_format
            is_footnote = b.text.startswith("*") and not b.text.startswith("**")
            if is_footnote:
                pf.space_before = Pt(0)
                pf.space_after = Pt(8)
                pf.line_spacing = 1.1
                pf.keep_together = True
                _add_inline_runs(p, b.text, size_pt=9.5, color=RGBColor(0x44, 0x44, 0x44))
            else:
                if next_kind == "table":
                    pf.keep_with_next = True
                    if plain.startswith("Table "):
                        pf.space_before = Pt(8)
                        pf.space_after = Pt(4)
                _add_inline_runs(p, b.text, size_pt=BODY_SIZE_PT)
            last_was_table = False
        else:
            raise ValueError(f"Unknown block kind: {b.kind}")

        prev_block_kind = b.kind

    if last_was_table:
        sp = doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(0)
        sp.paragraph_format.line_spacing = 1.0


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def _read(p: Path) -> str:
    return Path(p).read_text(encoding="utf-8")


def build_manuscript_docx(md_path: Path = MANUSCRIPT_MD, figures_dir: Path = FIGURES_DIR,
                          out_path: Path = MANUSCRIPT_OUT) -> tuple[Path, list[Block]]:
    blocks = parse_markdown(_read(md_path))
    doc = new_document(MANUSCRIPT_CFG)
    numbering = NumberingManager(doc)
    render_blocks(doc, blocks, MANUSCRIPT_CFG, Path(figures_dir), numbering)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path, blocks


def build_supplement_docx(supplement_path: Path = SUPPLEMENT_MD,
                          captions_path: Path = CAPTIONS_MD,
                          figures_dir: Path = FIGURES_DIR,
                          out_path: Path = SUPPLEMENT_OUT) -> tuple[Path, list[Block]]:
    blocks = parse_markdown(_read(supplement_path))
    caption_blocks = parse_markdown(_read(captions_path))
    all_blocks = blocks + caption_blocks
    doc = new_document(SUPPLEMENT_CFG)
    numbering = NumberingManager(doc)
    render_blocks(doc, blocks, SUPPLEMENT_CFG, Path(figures_dir), numbering)
    render_blocks(doc, caption_blocks, SUPPLEMENT_CFG, Path(figures_dir), numbering,
                  page_break_before_first_heading=True)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path, all_blocks


# ---------------------------------------------------------------------------
# Fidelity and formatting checks
# ---------------------------------------------------------------------------
class FidelityError(AssertionError):
    pass


_NUMBER_RE = re.compile(r"[0-9]+(?:[.,:/–—\-][0-9]+)*")
_CITATION_RE = re.compile(r"\[\d+(?:,\d+)*\]")

KEY_NUMBERS_MANUSCRIPT = [
    "0.102", "0.033", "0.065", "0.913", "0.811", "1,373", "2,298", "643",
    "140", "783", "590", "730", "0.074", "0.134", "0.003", "0.066",
    "0.047", "0.084", "0.098", "0.071", "0.128",
]


@dataclass
class ExtractedDocx:
    paragraphs: list[str]
    paragraph_styles: list[str]
    tables: list[list[list[str]]]
    all_text: str
    body_items: list[dict]


def extract_docx(path: Path) -> ExtractedDocx:
    doc = Document(str(path))
    paragraphs = [p.text for p in doc.paragraphs]
    styles = [p.style.name for p in doc.paragraphs]
    tables = [[[cell.text for cell in row.cells] for row in table.rows]
              for table in doc.tables]
    all_parts = list(paragraphs)
    for t in tables:
        for row in t:
            all_parts.extend(row)
    all_text = "\n".join(all_parts)
    body_items = []
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            p = Paragraph(child, doc)
            has_drawing = bool(child.findall(".//" + qn("w:drawing")))
            body_items.append({"type": "p", "text": p.text,
                               "style": p.style.name, "image": has_drawing})
        elif child.tag == qn("w:tbl"):
            body_items.append({"type": "tbl", "text": "", "style": "Table",
                               "image": False})
    return ExtractedDocx(paragraphs, styles, tables, all_text, body_items)


def _first_diff(expected: Sequence[str], actual: Sequence[str], what: str):
    if expected == actual:
        return
    n = max(len(expected), len(actual))
    for i in range(n):
        e = expected[i] if i < len(expected) else "<missing>"
        a = actual[i] if i < len(actual) else "<missing>"
        if e != a:
            raise FidelityError(
                f"{what} mismatch at index {i}: expected {e[:120]!r}, got {a[:120]!r} "
                f"(expected {len(expected)}, got {len(actual)})")


def verify_source_fidelity(docx_path: Path, blocks: Sequence[Block], *, landscape: bool,
                           figure_caption_prefixes: Sequence[str] = (),
                           require_citations_1_to_25: bool = False,
                           key_numbers: Sequence[str] = ()):
    """Raise FidelityError if the rendered DOCX lost or altered any source text."""
    ext = extract_docx(docx_path)
    errors: list[str] = []

    # 1. headings
    exp_headings = [inline_plain(b.text) for b in blocks if b.kind == "heading"]
    act_headings = [t for t, s in zip(ext.paragraphs, ext.paragraph_styles)
                    if s.startswith("Heading")]
    if exp_headings != act_headings:
        _first_diff(exp_headings, act_headings, "Heading")
    # 2. paragraph sequence
    exp_paras = expected_paragraph_texts(blocks)
    act_paras = [t for t in ext.paragraphs if t.strip() != ""]
    if exp_paras != act_paras:
        _first_diff(exp_paras, act_paras, "Paragraph text")
    # 3. tables (counts, row counts, every cell)
    exp_tables = expected_tables(blocks)
    if len(exp_tables) != len(ext.tables):
        raise FidelityError(f"Table count mismatch: expected {len(exp_tables)}, got {len(ext.tables)}")
    for ti, (et, at) in enumerate(zip(exp_tables, ext.tables)):
        exp_rows = [et["header"]] + et["rows"]
        if len(exp_rows) != len(at):
            raise FidelityError(f"Table {ti+1} row count mismatch: expected {len(exp_rows)}, got {len(at)}")
        for ri, (er, ar) in enumerate(zip(exp_rows, at)):
            if er != ar:
                for ci in range(max(len(er), len(ar))):
                    e = er[ci] if ci < len(er) else "<missing>"
                    a = ar[ci] if ci < len(ar) else "<missing>"
                    if e != a:
                        raise FidelityError(
                            f"Table {ti+1} row {ri+1} col {ci+1} mismatch: "
                            f"expected {e[:100]!r}, got {a[:100]!r}")
    # 4. citations
    source_text = canonical_source_text(blocks)
    citations = _CITATION_RE.findall(source_text)
    for cit in sorted(set(citations)):
        if cit not in ext.all_text:
            raise FidelityError(f"Citation {cit} not found in rendered DOCX")
    if require_citations_1_to_25:
        covered = set()
        for cit in citations:
            for piece in cit.strip("[]").split(","):
                covered.add(int(piece))
        missing = sorted(set(range(1, 26)) - covered)
        if missing:
            raise FidelityError(f"Source citations do not cover 1..25; missing {missing}")
    # 5. numbers
    nums = set(_NUMBER_RE.findall(source_text))
    missing_nums = sorted(n for n in nums if n not in ext.all_text)
    if missing_nums:
        raise FidelityError(f"Numeric tokens missing from rendered DOCX: {missing_nums[:20]}")
    for key in key_numbers:
        if key not in ext.all_text:
            raise FidelityError(f"Key number {key!r} not found in rendered DOCX")
    # 6. no raw table pipe leftovers
    for t in ext.paragraphs:
        if t.strip().startswith("|") or t.strip().endswith("|"):
            raise FidelityError(f"Raw pipe-table delimiter leaked into paragraph: {t[:80]!r}")
    if "\\|" in ext.all_text:
        raise FidelityError("Escaped pipe '\\|' was not unescaped in rendered DOCX")
    # 7. figures embedded immediately before their captions
    for prefix in figure_caption_prefixes:
        positions = [i for i, it in enumerate(ext.body_items)
                     if it["type"] == "p" and it["text"].startswith(prefix)]
        if len(positions) != 1:
            raise FidelityError(f"Expected one caption starting {prefix!r}, found {len(positions)}")
        pos = positions[0]
        prev = ext.body_items[pos - 1] if pos > 0 else None
        if not prev or prev["type"] != "p" or not prev["image"]:
            raise FidelityError(f"Caption {prefix!r} is not preceded by an embedded figure")
    # 8. page setup
    doc = Document(str(docx_path))
    sec = doc.sections[0]
    if landscape:
        if abs(sec.page_width.inches - 11) > 0.01 or abs(sec.page_height.inches - 8.5) > 0.01:
            raise FidelityError("Supplement page is not US Letter landscape")
        if abs(sec.left_margin.inches - 0.65) > 0.01:
            raise FidelityError("Supplement margins are not 0.65 in")
    else:
        if abs(sec.page_width.inches - 8.5) > 0.01 or abs(sec.page_height.inches - 11) > 0.01:
            raise FidelityError("Manuscript page is not US Letter portrait")
        if abs(sec.left_margin.inches - 1.0) > 0.01:
            raise FidelityError("Manuscript margins are not 1.0 in")
    return {
        "paragraphs": len(ext.paragraphs),
        "tables": len(ext.tables),
        "table_rows": sum(len(t) for t in ext.tables),
        "citation_tokens": len(set(citations)),
        "numeric_tokens": len(nums),
        "figures": len(doc.inline_shapes),
    }


def verify_table_formatting(docx_path: Path) -> dict:
    """Check header repeat, cantSplit, header fill, numeric alignment on every table."""
    doc = Document(str(docx_path))
    header_repeat = 0
    all_cant_split = True
    header_shaded = 0
    for table in doc.tables:
        rows = table.rows
        if not rows:
            continue
        first_trPr = rows[0]._tr.find(qn("w:trPr"))
        if first_trPr is not None and first_trPr.find(qn("w:tblHeader")) is not None:
            header_repeat += 1
        for row in rows:
            trPr = row._tr.find(qn("w:trPr"))
            if trPr is None or trPr.find(qn("w:cantSplit")) is None:
                all_cant_split = False
        first_cell = rows[0].cells[0]
        tcPr = first_cell._tc.find(qn("w:tcPr"))
        shd = tcPr.find(qn("w:shd")) if tcPr is not None else None
        if shd is not None and shd.get(qn("w:fill")) == HEADER_FILL:
            header_shaded += 1
    if header_repeat != len(doc.tables):
        raise FidelityError(f"tblHeader missing on {len(doc.tables) - header_repeat} tables")
    if not all_cant_split:
        raise FidelityError("cantSplit missing on at least one table row")
    if header_shaded != len(doc.tables):
        raise FidelityError(f"Header shading missing on {len(doc.tables) - header_shaded} tables")
    return {"tables": len(doc.tables), "header_repeat": header_repeat,
            "all_cant_split": all_cant_split, "header_shaded": header_shaded}


# ---------------------------------------------------------------------------
# Conversion to PDF and summary
# ---------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pdf_pages(path: Path) -> int | None:
    try:
        from pypdf import PdfReader
        return len(PdfReader(str(path)).pages)
    except Exception:
        return None


def convert_to_pdf(docx_paths: Sequence[Path], outdir: Path,
                   soffice: str | None = None) -> list[Path]:
    soffice_bin = soffice or shutil.which("soffice") or (
        "/opt/homebrew/bin/soffice" if Path("/opt/homebrew/bin/soffice").exists() else None)
    if not soffice_bin:
        raise RuntimeError("soffice (LibreOffice) not found")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    profile_dir = Path(tempfile.mkdtemp(prefix="p0_render_lo_"))
    try:
        cmd = [
            soffice_bin,
            f"-env:UserInstallation=file://{profile_dir}",
            "--headless",
            "--norestore",
            "--convert-to", "pdf",
            "--outdir", str(outdir),
            *[str(p) for p in docx_paths],
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if res.returncode != 0:
            raise RuntimeError(f"soffice failed ({res.returncode}): {res.stderr[-1000:]}")
    finally:
        shutil.rmtree(profile_dir, ignore_errors=True)
    pdfs = []
    for d in docx_paths:
        pdf = outdir / (Path(d).stem + ".pdf")
        if not pdf.exists() or pdf.stat().st_size == 0:
            raise RuntimeError(f"PDF not produced for {d}: {pdf}")
        pdfs.append(pdf)
    return pdfs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manuscript-md", type=Path, default=MANUSCRIPT_MD)
    ap.add_argument("--supplement-md", type=Path, default=SUPPLEMENT_MD)
    ap.add_argument("--captions-md", type=Path, default=CAPTIONS_MD)
    ap.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    ap.add_argument("--manuscript-out", type=Path, default=MANUSCRIPT_OUT)
    ap.add_argument("--supplement-out", type=Path, default=SUPPLEMENT_OUT)
    ap.add_argument("--preview-dir", type=Path, default=PREVIEW_DIR)
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args(argv)

    m_path, m_blocks = build_manuscript_docx(args.manuscript_md, args.figures_dir,
                                             args.manuscript_out)
    s_path, s_blocks = build_supplement_docx(args.supplement_md, args.captions_md,
                                             args.figures_dir, args.supplement_out)

    m_check = verify_source_fidelity(
        m_path, m_blocks, landscape=False,
        figure_caption_prefixes=("Figure 1.", "Figure 2.", "Figure 3."),
        require_citations_1_to_25=True,
        key_numbers=KEY_NUMBERS_MANUSCRIPT,
    )
    m_fmt = verify_table_formatting(m_path)
    s_check = verify_source_fidelity(
        s_path, s_blocks, landscape=True,
        figure_caption_prefixes=("Figure S1.", "Figure S2.", "Figure S3."),
    )
    s_fmt = verify_table_formatting(s_path)

    summary = {
        "manuscript": {
            "path": str(m_path), "bytes": m_path.stat().st_size, "sha256": _sha256(m_path),
            "fidelity": m_check, "table_format": m_fmt,
        },
        "supplement": {
            "path": str(s_path), "bytes": s_path.stat().st_size, "sha256": _sha256(s_path),
            "fidelity": s_check, "table_format": s_fmt,
        },
    }

    if not args.no_pdf:
        pdfs = convert_to_pdf([m_path, s_path], args.preview_dir)
        for key, pdf in zip(("manuscript", "supplement"), pdfs):
            summary[key]["pdf"] = str(pdf)
            summary[key]["pdf_bytes"] = pdf.stat().st_size
            summary[key]["pdf_pages"] = _pdf_pages(pdf)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
