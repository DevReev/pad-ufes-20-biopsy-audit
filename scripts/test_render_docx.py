#!/usr/bin/env python3
"""Tests for the Paper 0 DOCX renderer (render_docx.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml.ns import qn
from docx.shared import Inches

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_docx as R  # noqa: E402


# ---------------------------------------------------------------------------
# Inline Markdown
# ---------------------------------------------------------------------------
def test_inline_markdown_formatting_and_unicode():
    src = ("**Bold Δ<sub>select</sub>** and *italic text* and `fig1_primary_estimates` "
           "and 10⁻¹⁵ [[AUTHOR: full name]] and histopath* / dermatolog*[tiab] "
           "and <sup>A</sup> and −0.0116 × 2 ≈ 3")
    runs = R.parse_inline(src)
    plain = "".join(r.text for r in runs)
    assert plain == ("Bold Δselect and italic text and fig1_primary_estimates "
                     "and 10⁻¹⁵ [[AUTHOR: full name]] and histopath* / dermatolog*[tiab] "
                     "and A and −0.0116 × 2 ≈ 3")
    # bold / italic / code
    assert any(r.text == "Bold Δ" and r.bold for r in runs)
    assert any(r.text == "italic text" and r.italic and not r.bold for r in runs)
    assert any(r.text == "fig1_primary_estimates" and r.code for r in runs)
    # sub / sup
    assert any(r.text == "select" and r.sub for r in runs)
    assert any(r.text == "A" and r.sup for r in runs)
    # author tag highlighted and kept verbatim
    author = [r for r in runs if r.text.startswith("[[AUTHOR:")]
    assert len(author) == 1 and author[0].highlight and author[0].text == "[[AUTHOR: full name]]"
    # stray asterisks preserved as normal text, not italicised
    assert not any(r.italic and "histopath" in r.text for r in runs)
    assert plain.count("*") == 2
    # unicode preserved verbatim
    assert "Δ" in plain and "10⁻¹⁵" in plain and "−0.0116" in plain and "≈" in plain


def test_inline_code_span_not_highlighted():
    runs = R.parse_inline("Fill in the `[[AUTHOR]]` items and [[AUTHOR: x]] tag")
    assert not any(r.highlight for r in runs if r.text == "[[AUTHOR]]")
    highlighted = [r for r in runs if r.highlight]
    assert len(highlighted) == 1 and highlighted[0].text == "[[AUTHOR: x]]"


# ---------------------------------------------------------------------------
# Table row / block parsing
# ---------------------------------------------------------------------------
def test_split_table_row_escaped_pipe():
    cells = R.split_table_row(r"| a | b | \| | x\|y |")
    assert cells == ["a", "b", "|", "x|y"]
    sep = R.split_table_row("|---|:---:|---:|")
    assert sep == ["---", ":---:", "---:"]


def test_parse_markdown_blocks_and_alignments():
    md = """# Title

> **AI-DRAFTED.** callout text

---

A wrapped
paragraph line.

- bullet **one**
- bullet two

3. third
4. fourth

| Name | Value | Note |
|:---|:---:|---:|
| alpha | 0.1 | `x` |
| beta | 0.2 | y |
"""
    blocks = R.parse_markdown(md)
    kinds = [b.kind for b in blocks]
    assert kinds == ["heading", "blockquote", "hr", "paragraph", "bullet_list",
                     "ordered_list", "table"]
    assert blocks[0].level == 1 and blocks[0].text == "Title"
    assert blocks[1].text == "**AI-DRAFTED.** callout text"
    assert blocks[3].text == "A wrapped paragraph line."
    assert blocks[4].items == ["bullet **one**", "bullet two"]
    assert blocks[5].start == 3 and blocks[5].items == ["third", "fourth"]
    tbl = blocks[6]
    assert tbl.header == ["Name", "Value", "Note"]
    assert tbl.aligns == ["left", "center", "right"]
    assert tbl.rows == [["alpha", "0.1", "`x`"], ["beta", "0.2", "y"]]


def test_parse_real_sources_table_integrity():
    draft = R.parse_markdown(R.MANUSCRIPT_MD.read_text(encoding="utf-8"))
    supp = R.parse_markdown(R.SUPPLEMENT_MD.read_text(encoding="utf-8"))
    caps = R.parse_markdown(R.CAPTIONS_MD.read_text(encoding="utf-8"))
    assert sum(b.kind == "table" for b in draft) == 7
    assert sum(b.kind == "table" for b in supp) == 47
    assert caps[0].kind == "heading" and caps[0].text == "Paper 0 — figure captions"
    # every table is rectangular
    for blocks in (draft, supp):
        for b in blocks:
            if b.kind != "table":
                continue
            ncols = len(b.header)
            assert len(b.aligns) == ncols
            for row in b.rows:
                assert len(row) == ncols
    # References section has 25 entries
    ref_blocks = []
    in_refs = False
    for b in draft:
        if b.kind == "heading":
            in_refs = (b.text == "References")
        elif in_refs and b.kind == "ordered_list":
            ref_blocks.append(b)
    assert len(ref_blocks) == 1 and len(ref_blocks[0].items) == 25
    assert ref_blocks[0].start == 1


def test_column_widths_fit_and_respect_short_tokens():
    blocks = R.parse_markdown(R.SUPPLEMENT_MD.read_text(encoding="utf-8"))
    s41 = next(b for b in blocks if b.kind == "table" and b.header[0] == "Analysis")
    total = int(9.7 * 1440)
    widths = R.compute_column_widths(s41.header, s41.rows, total, font_pt=8.5,
                                     cell_margin_twips=40)
    assert len(widths) == 16
    assert sum(widths) == total
    assert all(w > 300 for w in widths)
    # "DINOv2-B/14" should have enough width to stay on one line in its column
    idx_feature = s41.header.index("Feature set")
    char_w = 8.5 * 0.0070
    assert widths[idx_feature] / 1440.0 >= 11 * char_w


# ---------------------------------------------------------------------------
# Synthetic rendering
# ---------------------------------------------------------------------------
SYNTHETIC_MD = """# A Synthetic Paper Title

[[AUTHOR: full name]]¹

Correspondence: [[AUTHOR: email]]

---

## 1. Introduction

> **AI-DRAFTED. NOT YET REVISED BY THE AUTHOR.** A note with `code` and *italic*.

A paragraph with **bold**, Δ<sub>select</sub>, x<sup>2</sup>, 10⁻¹⁵, and a citation [1].

- first bullet
- second bullet with **bold**

1. numbered one
2. numbered two

**Table 1. Demo table.**

| Name | Value | Note |
|---|---|---:|
| alpha | 0.102 | `x` |
| beta | 0.033 | y |

**Figure 1. Demo figure.** Caption with *italic*. File: `demo_fig`.

## 2. Second Section

Final paragraph.
"""


def _make_png(path: Path, size=(600, 300)) -> Path:
    im = Image.new("RGB", size, (240, 244, 250))
    im.save(path)
    return path


def test_synthetic_document_formatting(tmp_path):
    md = tmp_path / "synthetic.md"
    md.write_text(SYNTHETIC_MD, encoding="utf-8")
    fig_dir = tmp_path / "figs"
    fig_dir.mkdir()
    _make_png(fig_dir / "demo_fig.png")
    out = tmp_path / "synthetic.docx"
    out_path, blocks = R.build_manuscript_docx(md, fig_dir, out)
    check = R.verify_source_fidelity(
        out_path, blocks, landscape=False,
        figure_caption_prefixes=("Figure 1.",),
        key_numbers=["0.102", "0.033"],
    )
    fmt = R.verify_table_formatting(out_path)
    assert check["figures"] == 1 and check["tables"] == 1
    assert fmt["header_repeat"] == 1 and fmt["all_cant_split"] and fmt["header_shaded"] == 1

    doc = Document(str(out_path))
    sec = doc.sections[0]
    assert abs(sec.page_width.inches - 8.5) < 0.01
    assert abs(sec.page_height.inches - 11.0) < 0.01
    assert abs(sec.left_margin.inches - 1.0) < 0.01
    assert sec.different_first_page_header_footer is True
    assert sec.header.paragraphs[0].text == R.MANUSCRIPT_CFG.header_text
    assert sec.first_page_header.paragraphs[0].text == ""
    assert "PAGE" in sec.footer.paragraphs[0]._p.xml

    # styles
    normal = doc.styles["Normal"]
    assert normal.font.name == "Calibri"
    assert abs(normal.font.size.pt - 10.5) < 0.01
    assert abs(normal.paragraph_format.line_spacing - 1.15) < 0.01
    for lvl in (1, 2, 3):
        st = doc.styles[f"Heading {lvl}"]
        assert st.font.bold is True
        assert st.paragraph_format.keep_with_next is True
    title = next(p for p in doc.paragraphs if p.text == "A Synthetic Paper Title")
    assert title.style.name == "Heading 1"
    assert title.alignment == WD_ALIGN_PARAGRAPH.CENTER

    # callout
    callout = next(p for p in doc.paragraphs if p.text.startswith("AI-DRAFTED."))
    pPr = callout._p.pPr
    shd = pPr.find(qn("w:shd"))
    assert shd is not None and shd.get(qn("w:fill")) == R.CALLOUT_FILL
    pBdr = pPr.find(qn("w:pBdr"))
    assert pBdr is not None
    left = pBdr.find(qn("w:left"))
    assert left is not None and left.get(qn("w:color")) == R.CALLOUT_ACCENT

    # author highlight + sub/sup + code runs
    all_runs = [r for p in doc.paragraphs for r in p.runs]
    assert any(r.text == "[[AUTHOR: full name]]"
               and r.font.highlight_color == WD_COLOR_INDEX.YELLOW for r in all_runs)
    assert any(r.text == "select" and r.font.subscript for r in all_runs)
    assert any(r.text == "2" and r.font.superscript for r in all_runs)
    assert any(r.text == "code" and r.font.name == "Consolas" for r in all_runs)
    assert "10⁻¹⁵" in "\n".join(p.text for p in doc.paragraphs)

    # table XML properties and numeric alignment
    table = doc.tables[0]
    assert len(table.rows) == 3
    tr0 = table.rows[0]._tr.trPr
    assert tr0.find(qn("w:tblHeader")) is not None and tr0.find(qn("w:cantSplit")) is not None
    for row in table.rows:
        assert row._tr.trPr.find(qn("w:cantSplit")) is not None
    assert table.cell(1, 1).paragraphs[0].alignment == WD_ALIGN_PARAGRAPH.RIGHT
    assert table.cell(0, 0)._tc.tcPr.find(qn("w:shd")).get(qn("w:fill")) == R.HEADER_FILL
    # Value column header should be right aligned too
    assert table.cell(0, 1).paragraphs[0].alignment == WD_ALIGN_PARAGRAPH.RIGHT

    # numbered lists use Word numbering and restart at 1
    num_prs = [p._p.pPr.numPr for p in doc.paragraphs
               if p.text in ("numbered one", "numbered two", "first bullet", "second bullet with bold")]
    assert len(num_prs) == 4

    # figure embedded, centered, width within limit, and caption follows
    assert len(doc.inline_shapes) == 1
    shape = doc.inline_shapes[0]
    assert shape.width <= Inches(R.MANUSCRIPT_CFG.figure_max_w_in) + 1000
    assert shape.height <= Inches(R.MANUSCRIPT_CFG.figure_max_h_in) + 1000


def test_synthetic_supplement_landscape_and_wide_table(tmp_path):
    md = tmp_path / "supp.md"
    wide_header = " | ".join(f"Column {i} heading" for i in range(1, 14))
    wide_align = "|".join(["---"] * 13)
    wide_row = " | ".join(str(i / 10) for i in range(1, 14))
    md.write_text(
        "# Supplementary tables\n\nIntro paragraph.\n\n"
        "### Table S1. Wide\n\n"
        f"| {wide_header} |\n|{wide_align}|\n| {wide_row} |\n",
        encoding="utf-8",
    )
    caps = tmp_path / "caps.md"
    caps.write_text("# Figure captions\n\n**Figure S1. Demo flow.** Caption text.\n",
                    encoding="utf-8")
    figs = tmp_path / "figs"
    figs.mkdir()
    _make_png(figs / "figS1_patient_flow.png")
    out = tmp_path / "supp.docx"
    out_path, blocks = R.build_supplement_docx(md, caps, figs, out)
    check = R.verify_source_fidelity(out_path, blocks, landscape=True,
                                     figure_caption_prefixes=("Figure S1.",))
    R.verify_table_formatting(out_path)
    assert check["tables"] == 1 and check["figures"] == 1
    doc = Document(str(out_path))
    sec = doc.sections[0]
    assert abs(sec.page_width.inches - 11.0) < 0.01
    assert abs(sec.page_height.inches - 8.5) < 0.01
    assert abs(sec.left_margin.inches - 0.65) < 0.01
    table = doc.tables[0]
    assert len(table.columns) == 13
    # wide table uses 8.5 pt text
    run_sizes = [r.font.size.pt for cell in table.rows[0].cells
                 for p in cell.paragraphs for r in p.runs if r.font.size is not None]
    assert run_sizes and all(abs(s - 8.5) < 0.01 for s in run_sizes)
    # caption section starts on a new page
    cap_heading = next(p for p in doc.paragraphs if p.text == "Figure captions")
    assert cap_heading.paragraph_format.page_break_before is True
    # supplementary figure capped at 9.2 x 5.5 in
    shape = doc.inline_shapes[0]
    assert shape.width <= Inches(9.2) + 1000
    assert shape.height <= Inches(5.5) + 1000


# ---------------------------------------------------------------------------
# Fidelity checks and real documents
# ---------------------------------------------------------------------------
def test_fidelity_detects_missing_text(tmp_path):
    md = tmp_path / "synthetic.md"
    md.write_text(SYNTHETIC_MD, encoding="utf-8")
    fig_dir = tmp_path / "figs"
    fig_dir.mkdir()
    _make_png(fig_dir / "demo_fig.png")
    out_path, blocks = R.build_manuscript_docx(md, fig_dir, tmp_path / "out.docx")
    # baseline passes
    R.verify_source_fidelity(out_path, blocks, landscape=False,
                             figure_caption_prefixes=("Figure 1.",))
    # adding an expected paragraph that is not rendered must fail
    tampered = list(blocks) + [R.Block(kind="paragraph", text="Missing paragraph 999.")]
    with pytest.raises(R.FidelityError, match="Paragraph text mismatch"):
        R.verify_source_fidelity(out_path, tampered, landscape=False)


def test_real_documents_build_and_pass_fidelity(tmp_path):
    m_out = tmp_path / "DRAFT-v8.docx"
    s_out = tmp_path / "SUPPLEMENT-v8.docx"
    m_path, m_blocks = R.build_manuscript_docx(R.MANUSCRIPT_MD, R.FIGURES_DIR, m_out)
    s_path, s_blocks = R.build_supplement_docx(R.SUPPLEMENT_MD, R.CAPTIONS_MD,
                                                R.FIGURES_DIR, s_out)
    m_check = R.verify_source_fidelity(
        m_path, m_blocks, landscape=False,
        figure_caption_prefixes=("Figure 1.", "Figure 2.", "Figure 3."),
        require_citations_1_to_25=True,
        key_numbers=R.KEY_NUMBERS_MANUSCRIPT,
    )
    s_check = R.verify_source_fidelity(
        s_path, s_blocks, landscape=True,
        figure_caption_prefixes=("Figure S1.", "Figure S2.", "Figure S3."),
    )
    m_fmt = R.verify_table_formatting(m_path)
    s_fmt = R.verify_table_formatting(s_path)
    assert m_check["tables"] == 7 and m_check["figures"] == 3
    assert m_check["citation_tokens"] == 25
    assert m_check["numeric_tokens"] > 300
    assert s_check["tables"] == 47 and s_check["figures"] == 3
    assert s_check["numeric_tokens"] > 1500
    assert m_fmt["header_repeat"] == 7 and s_fmt["header_repeat"] == 47
    assert m_fmt["all_cant_split"] and s_fmt["all_cant_split"]

    m_doc = Document(str(m_path))
    s_doc = Document(str(s_path))
    # all author-field tags in body text are highlighted (the one code-span example is not)
    m_runs = [r for p in m_doc.paragraphs for r in p.runs]
    tags = [r for r in m_runs if r.text.startswith("[[AUTHOR:") and r.text.endswith("]]")]
    highlighted = [r for r in tags if r.font.highlight_color == WD_COLOR_INDEX.YELLOW]
    assert len(highlighted) >= 9
    for r in tags:
        assert (r.font.highlight_color == WD_COLOR_INDEX.YELLOW) or (r.font.name == "Consolas")
    # references use a hanging indent of 0.3 in
    ref_para = next(p for p in m_doc.paragraphs if p.text.startswith("Pacheco AGC, Lima GR"))
    assert abs(ref_para.paragraph_format.left_indent.inches - 0.3) < 0.01
    assert abs(ref_para.paragraph_format.first_line_indent.inches + 0.3) < 0.01
    # figures respect size caps
    for shape in m_doc.inline_shapes:
        assert shape.width <= Inches(6.2) + 1000
        assert shape.height <= Inches(5.2) + 1000
    for shape in s_doc.inline_shapes:
        assert shape.width <= Inches(9.2) + 1000
        assert shape.height <= Inches(5.5) + 1000
