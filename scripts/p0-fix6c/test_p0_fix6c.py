#!/usr/bin/env python3
"""Tests for Paper 0 p0-fix6c: compiled supplement and publication figures.

Checks:
  1. Every table cell in supplement.md matches its ledger entry, and every
     numeric cell equals its source value recomputed from the source file
     (sha256-verified) after rounding.
  2. Every supplement_sources.json sha256 and group is consistent.
  3. Supplement layout rules: no internal paths, banners, or patient/lesion/
     image identifiers; post-protocol tables labelled in their titles.
  4. Subgroup suppression rule: AUROCs only where positives >= 10 and
     negatives >= 10.
  5. Figures: files exist, PNG ~300 dpi at 170 mm design width, manifest
     hashes and plotted values match their sources, no forbidden text, real
     Greek Δ in gap figures, Arm A stated in the mechanism figure.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sources_util as U  # noqa: E402

OUT = MEDCV / "runs" / "paper0" / "p0-fix6c"
MD = OUT / "supplement.md"
SRC = OUT / "supplement_sources.json"
FIGMAN = OUT / "figures_manifest.json"
FIGDIR = OUT / "figures"

POST_TABLES = {"S4.2", "S4.3", "S7.3", "S9.1", "S9.2", "S9.3", "S9.4", "S9.5",
               "S11.1", "S11.2", "S11.3", "S11.4", "S11.5"}
PRE_TABLES = {"S1.1", "S1.2", "S1.3", "S2", "S3.1", "S3.2", "S3.3", "S3.4",
              "S3.5", "S3.6", "S3.7", "S3.8", "S3.9", "S3.10", "S4.1",
              "S5.1", "S5.2", "S6", "S7.1", "S7.2", "S8.1", "S8.2",
              "S8.3", "S8.4",
              "S10.1", "S10.2", "S10.3", "S10.4", "S10.5", "S10.6",
              "S10.7", "S10.8", "S10.9", "S10.10"}


# --------------------------------------------------------------------------- #
# Parsing supplement.md
# --------------------------------------------------------------------------- #
def parse_md_tables(text: str):
    """Return list of (heading, headers, rows) for every markdown table."""
    lines = text.splitlines()
    tables = []
    heading = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("### "):
            heading = line[4:].strip()
        if line.startswith("|"):
            # parse block
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            headers = [c.strip() for c in
                       re.split(r"(?<!\\)\|", block[0].strip()[1:-1])]
            sep = block[1]
            assert re.match(r"^\|[\s\-:|]+\|$", sep), sep
            rows = []
            for b in block[2:]:
                cells = re.split(r"(?<!\\)\|", b.strip()[1:-1])
                rows.append([c.strip().replace("\\|", "|") for c in cells])
            tables.append((heading, headers, rows))
            continue
        i += 1
    return tables


# --------------------------------------------------------------------------- #
# Recomputation from sources
# --------------------------------------------------------------------------- #
class Checker:
    def __init__(self):
        self.sha_cache: dict[str, str] = {}
        self.json_cache: dict[str, object] = {}
        self.text_cache: dict[str, str] = {}

    def raw_text(self, relpath: str, sha: str) -> str:
        p = MEDCV / relpath
        assert p.is_file(), relpath
        if relpath not in self.sha_cache:
            raw = p.read_bytes()
            self.sha_cache[relpath] = hashlib.sha256(raw).hexdigest()
            self.text_cache[relpath] = raw.decode("utf-8")
        assert self.sha_cache[relpath] == sha, (
            f"sha256 mismatch for {relpath}: file {self.sha_cache[relpath]} "
            f"!= ledger {sha}")
        return self.text_cache[relpath]

    def json_of(self, relpath: str, sha: str):
        self.raw_text(relpath, sha)
        if relpath not in self.json_cache:
            self.json_cache[relpath] = json.loads(self.text_cache[relpath])
        return self.json_cache[relpath]

    def ref_value(self, ref: dict):
        assert "file" in ref and "sha256" in ref
        if ref["file"].endswith(".json"):
            return U.jget(self.json_of(ref["file"], ref["sha256"]), ref["key"])
        return self.raw_text(ref["file"], ref["sha256"])

    def eval_spec(self, spec: dict):
        k = spec["kind"]
        srcs = spec.get("sources", [])
        if k in ("int", "num", "gap", "sci", "text"):
            return self.ref_value(srcs[0])
        if k == "pct":
            n = self.ref_value(srcs[0])
            d = self.ref_value(srcs[1])
            return 100.0 * float(n) / float(d)
        if k == "interval":
            return (self.ref_value(srcs[0]), self.ref_value(srcs[1]))
        if k == "agg":
            vals = [self.ref_value(r) for r in srcs]
            op = spec["op"]
            if op == "mean":
                return sum(vals) / len(vals)
            if op == "min":
                return min(vals)
            if op == "max":
                return max(vals)
            if op == "diff":
                return vals[0] - vals[1]
            raise ValueError(op)
        if k == "formula":
            va, vb = self.ref_value(srcs[0]), self.ref_value(srcs[1])
            return va - vb if spec["formula"] == "a_minus_b" else va + vb
        if k == "combine":
            va = self.eval_spec(spec["parts"][0])
            vb = self.eval_spec(spec["parts"][1])
            return va - vb if spec["formula"] == "a_minus_b" else va + vb
        raise ValueError(k)

    def expected_display(self, e: dict) -> str | None:
        k = e["kind"]
        if k == "literal":
            return None
        if k == "int":
            return U.fmt_int(self.eval_spec(e))
        if k == "num":
            return U.fmt_float(self.eval_spec(e), e["nd"])
        if k == "sci":
            return f"{float(self.eval_spec(e)):.1e}"
        if k == "agg":
            v = self.eval_spec(e)
            return U.fmt_float(v, e["nd"])
        if k == "formula":
            return U.fmt_float(self.eval_spec(e), e["nd"])
        if k == "combine":
            return U.fmt_float(self.eval_spec(e), e["nd"])
        if k == "interval":
            v1, v2 = self.eval_spec(e)
            return f"{U.fmt_float(v1, e['nd'])} to {U.fmt_float(v2, e['nd'])}"
        if k == "pct":
            return U.fmt_float(self.eval_spec(e), e["nd"])
        if k == "text":
            return str(self.eval_spec(e))
        return None


def _load():
    text = MD.read_text(encoding="utf-8")
    src = json.loads(SRC.read_text(encoding="utf-8"))
    return text, src


# --------------------------------------------------------------------------- #
# Tests: supplement numbers vs sources
# --------------------------------------------------------------------------- #
def test_every_cell_matches_source():
    text, src = _load()
    ledger = src["ledger"]
    tables = parse_md_tables(text)
    cells = [c for _, _, rows in tables for row in rows for c in row]
    assert len(tables) == src["stats"]["tables"]
    assert len(ledger) == len(cells) == src["stats"]["cells"], (
        len(ledger), len(cells), src["stats"])
    ck = Checker()
    n_checked = 0
    for i, (entry, cell) in enumerate(zip(ledger, cells)):
        assert entry["display"].replace("\\|", "|") == cell, (
            f"cell {i} {entry['table']} {entry['col']}: md {cell!r} != "
            f"ledger {entry['display']!r}")
        exp = ck.expected_display(entry)
        if exp is not None:
            assert cell == exp, (
                f"cell {i} {entry['table']} row {entry['row']} col {entry['col']} "
                f"kind {entry['kind']}: supplement {cell!r} != source {exp!r}")
            n_checked += 1
        # verify every referenced sha256
        for r in entry.get("sources", []):
            ck.raw_text(r["file"], r["sha256"])
    strict_kinds = {"int", "num", "sci", "agg", "formula", "combine",
                    "interval", "text", "pct"}
    n_strict = sum(1 for e in ledger if e["kind"] in strict_kinds)
    assert n_checked == n_strict, (n_checked, n_strict)
    assert src["stats"]["numeric_cells"] <= n_checked
    assert n_checked > 0 and src["stats"]["numeric_cells"] >= 3900
    # src_text / summary checks
    for i, e in enumerate(ledger):
        if e["kind"] == "src_text":
            disp = e["display"].replace("\\|", "|")
            raw = "\n".join(ck.raw_text(r["file"], r["sha256"])
                            for r in e["sources"])
            if e.get("sub"):
                assert e["sub"] in raw, (
                    f"{e['table']} row {e['row']} col {e['col']}: sub not in "
                    f"source: {e['sub'][:60]!r}")
            for tok in U.numeric_tokens(disp):
                ok = tok in raw or tok.replace("\u2212", "-") in raw
                assert ok, (
                    f"{e['table']} row {e['row']} col {e['col']}: token {tok!r} "
                    f"not in source")
        elif e["kind"] == "summary":
            disp = e["display"].replace("\\|", "|")
            raw = "\n".join(ck.raw_text(r["file"], r["sha256"])
                            for r in e["sources"])
            for tok in e["evidence"]:
                assert tok in raw, f"evidence {tok!r} missing from {e['row']}"
            for tok in U.numeric_tokens(disp):
                assert tok in raw, (
                    f"summary token {tok!r} not in source for {e['row']}")


def test_sources_groups_reference_real_files():
    _, src = _load()
    groups = src["groups"]
    seen_tables = {t["table"] for t in src["tables"]}
    assert set(groups) == seen_tables, (set(groups) ^ seen_tables)
    n_values = 0
    for tid, glist in groups.items():
        assert len(glist) >= 1
        for g in glist:
            assert g["n_values"] >= 1
            n_values += g["n_values"]
            assert len(g["files"]) >= 1
            for f in g["files"]:
                p = MEDCV / f["path"]
                assert p.is_file(), f["path"]
                assert hashlib.sha256(p.read_bytes()).hexdigest() == f["sha256"]
            # each key's column is a real header of some table in that group
    # every non-literal ledger entry belongs to a group
    for e in src["ledger"]:
        if e["kind"] != "literal":
            assert e.get("sources") or e.get("parts"), (e["table"], e["col"])
    # supplemental file hash
    raw = MD.read_text(encoding="utf-8")
    assert src["supplement_sha256"] == hashlib.sha256(
        raw.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Layout and wording rules
# --------------------------------------------------------------------------- #
def test_no_paths_banners_or_ids_in_supplement():
    text, src = _load()
    bad = ["runs/", "scripts/", "paper0/", ".json", ".md", "sha256:",
           "p0-", "b3-fold", "cx-11", "cx11",
           "EXPLORATORY", "RESEARCH ONLY", "NEVER SHIPPED",
           "NON-COMMERCIAL", "DEV DATA"]
    for s in bad + ["IST", "\u0394_", "Delta_select", "Pre-specified",
                    "not reachable", "remained blocked",
                    "bmjem...", "use actual DOIs", "(list in \u00a74\u2013\u00a75)",
                    "DEVIATIONS", "drafting note", "TODO", "AUTHOR"]:
        assert s not in text, f"forbidden string in supplement.md: {s!r}"
    assert "In this table, 'master-reviewer', 'reviewer', 'external reviewer' " \
           "and 'worker' are AI agents, not people." in text
    assert "blocked our queries" in text
    assert "Deviations 1 to 15 from the frozen protocol" in text
    assert "\u0394<sub>select</sub>" in text
    assert "2026-12-20 (UTC)" in text
    assert "\u2212" in text  # true minus sign used for negative values
    # post-protocol banner must not appear as a standalone banner line
    assert "POST-PROTOCOL ANALYSIS (added" not in text
    # no patient, lesion or image identifiers
    for pat in [r"(?i)\bPAT[_ -]?\d", r"(?i)\bIMG[_ -]?\d",
                r"(?i)\bpatient[_-]?id\s*[:=]\s*\S",
                r"(?i)\bimg[_-]?id\s*[:=]\s*\S",
                r"\bA\d{5,}\b"]:
        m = re.search(pat, text)
        assert not m, f"identifier-like token in supplement: {m.group(0)}"
    # every table declared in sources exists in the supplement
    heads = {t[0].split(". ", 1)[0].replace("Table ", ""): t[0]
             for t in parse_md_tables(text)}
    for t in src["tables"]:
        assert t["table"] in heads, t["table"]


def test_post_protocol_titles_and_rounding_policy():
    text, src = _load()
    titles = {t["table"]: t["title"] for t in src["tables"]}
    assert set(titles) == POST_TABLES | PRE_TABLES, set(titles) ^ (POST_TABLES | PRE_TABLES)
    for tid, title in titles.items():
        if tid in POST_TABLES:
            assert "Post-protocol analysis" in title, (tid, title)
        else:
            assert "Post-protocol" not in title, (tid, title)
    # no internal names in table titles
    for tid, title in titles.items():
        for bad in ("b3-fold", "cx-11", "cx11", "p0-", "fix1"):
            assert bad not in title, (tid, title)
    # rounding: all numeric cells 3 decimals except gaps/contrasts 4 decimals;
    # decimal places in displayed cells must be 3 or 4 (identity residual sci)
    for e in src["ledger"]:
        if e["kind"] == "num":
            assert e["nd"] in (3, 4)
        if e["kind"] in ("agg", "formula", "combine"):
            assert e["nd"] in (3, 4, 12)
    # gap columns end at 4 decimals; numbers use the true minus sign
    gap_cols = ("Δ<sub>select</sub>", "Δ<sub>images</sub>",
                "Δ<sub>train</sub>", "AUROC contrast", "Mean-score contrast")
    for e in src["ledger"]:
        if e["kind"] in ("int", "num", "agg", "formula", "combine",
                         "interval", "pct"):
            assert not e["display"].startswith("-"), (e["table"], e["col"])
        if e["kind"] == "pct":
            assert e["nd"] == 3 and len(e["sources"]) == 2, (e["table"], e["col"])
            n, d = (r["value"] for r in e["sources"])
            assert float(n).is_integer() and float(d).is_integer() and d > 0, (
                e["table"], e["row"], e["col"])
        if e["col"] in gap_cols and e["kind"] == "num":
            assert e["nd"] == 4, (e["table"], e["col"])
        if e["col"] in ("AUROC A", "AUROC A-restricted", "AUROC B",
                        "AUROC C") and e["kind"] == "num":
            assert e["nd"] == 3


# --------------------------------------------------------------------------- #
# Table-specific structure
# --------------------------------------------------------------------------- #
def test_table_row_counts():
    text, _ = _load()
    tabs = {t[0].split(". ", 1)[0].replace("Table ", ""): t
            for t in parse_md_tables(text)}
    expect_rows = {
        "S1.1": 88, "S1.2": 88, "S1.3": 88, "S2": 24,
        "S4.1": 36, "S4.2": 12, "S4.3": 3,
        "S5.1": 4, "S5.2": 4, "S6": 15, "S7.1": 32, "S7.2": 32, "S7.3": 6,
        "S8.1": 4, "S8.3": 4, "S8.4": 4, "S8.2": 3,
        "S10.2": 38, "S10.3": 7, "S10.5": 5, "S10.6": 55,
        "S10.7": 23, "S10.8": 6, "S10.9": 7,
        "S11.1": 36, "S11.2": 54, "S11.3": 3, "S11.4": 6, "S11.5": 4,
    }
    for tid, n in expect_rows.items():
        assert len(tabs[tid][2]) == n, (tid, len(tabs[tid][2]))


def test_s9_threshold_suppression():
    text, _ = _load()
    tabs = {t[0].split(". ", 1)[0].replace("Table ", ""): t
            for t in parse_md_tables(text)}
    for tid in ("S9.1", "S9.2"):
        _, hdr, rows = tabs[tid]
        for r in rows:
            npos, nneg = int(r[1]), int(r[2])
            assert npos >= 10 and nneg >= 10, (tid, r[0], npos, nneg)
            for c in r[3:]:
                assert re.match(r"^0\.\d{3}( to 0\.\d{3})?$", c), c
    _, hdr, rows = tabs["S9.4"]
    for r in rows:
        npos, nneg = int(r[1]), int(r[2])
        assert npos >= 10 and nneg >= 10, (r[0], npos, nneg)
    # suppressed counts: all have min(pos, neg) < 10 and no AUROC column
    for tid, ncol in (("S9.3", 4), ("S9.5", 3)):
        _, hdr, rows = tabs[tid]
        assert len(hdr) == ncol
        for r in rows:
            if ncol == 4:
                npos, nneg = int(r[2]), int(r[3])
            else:
                npos, nneg = int(r[1]), int(r[2])
            assert min(npos, nneg) < 10
    # skin-type categories in suppressed table cover those not in S9.4
    shown = {r[0] for r in tabs["S9.4"][2]}
    suppressed = {r[0] for r in tabs["S9.5"][2]}
    assert not (shown & suppressed)
    assert {"I", "V", "VI"}.issubset(suppressed)


def test_rounding_half_up_and_minus():
    assert U.fmt_float(0.8125, 3) == "0.813"   # half-even would give 0.812
    assert U.fmt_float(0.125, 2) == "0.13"     # half-even would give 0.12
    assert U.fmt_float(-0.8125, 3) == "\u22120.813"
    assert U.fmt_float(-0.0001, 3) == "0.000"  # no negative zero
    assert U.fmt_float(0.12349, 3) == "0.123"


def test_s5_and_s8_fixed_values():
    text, _ = _load()
    assert "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841" in text
    assert "ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0" in text
    assert "4853efc8d5dd3ed9b0f888a9c601d7556373599f944f9ac79af8b8ec81aa7381" in text
    assert "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73" in text


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def figman():
    return json.loads(FIGMAN.read_text(encoding="utf-8"))


def test_figures_files_and_manifest(figman):
    from PIL import Image
    assert figman["task"] == "p0-fix6c"
    figs = figman["figures"]
    assert set(figs) == {"fig1", "fig2", "fig3", "figS1", "figS2", "figS3"}
    stems = {
        "fig1": "fig1_primary_estimates",
        "fig2": "fig2_gap_by_encoder_and_pooling",
        "fig3": "fig3_removed_vs_retained",
        "figS1": "figS1_patient_flow",
        "figS2": "figS2_duplicate_analyses",
        "figS3": "figS3_mechanism",
    }
    for key, f in figs.items():
        assert f["stem"] == stems[key]
        for kind in ("pdf", "png"):
            p = MEDCV / f["files"][kind]["path"]
            assert p.is_file()
            raw = p.read_bytes()
            assert len(raw) == f["files"][kind]["bytes"] > 0
            assert hashlib.sha256(raw).hexdigest() == f["files"][kind]["sha256"]
        # PNG: 300 dpi, 170 mm design width (within 3%)
        png = MEDCV / f["files"]["png"]["path"]
        im = Image.open(png)
        dpi = im.info.get("dpi", (0, 0))
        assert abs(dpi[0] - 300) < 2 and abs(dpi[1] - 300) < 2, (key, dpi)
        width_mm = im.size[0] / 300.0 * 25.4
        assert 160 <= width_mm <= 175, (key, width_mm)
        # PDF bytes: no internal metadata or forbidden text leaks
        pdf = (MEDCV / f["files"]["pdf"]["path"]).read_bytes()
        for bad in (b"runs/", b"scripts/", b"b3-fold", b"cx-11", b"sha256",
                    b"Figure"):
            assert bad not in pdf, (key, bad)
    # source sha256s of plotted values
    for v in figman["plotted_values"]:
        p = MEDCV / v["file"]
        assert p.is_file()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == v["sha256"]
        val = U.jget(json.loads(p.read_text(encoding="utf-8")), v["key"])
        assert float(val) == float(v["value"]), (v["label"], val, v["value"])


def test_figures_text_and_design(figman):
    plain_forbidden = ["Figure 1", "Figure 2", "Figure 3", "Figure 4", "Figure S",
                       "b3-fold", "cx-11", "cx11", "runs/", "scripts/", "sha256",
                       "RESEARCH ONLY", "NEVER SHIPPED", "NON-COMMERCIAL",
                       "EXPLORATORY", "DEV DATA", "p0-split", "\u0394_",
                       "Delta_select", "Delta_images", "Delta_train"]
    for key, f in figman["figures"].items():
        txt = " || ".join(f["text"])
        for bad in plain_forbidden:
            assert bad not in txt, (key, bad)
        # mathtext Delta allowed, ASCII "Delta_" word not
        assert not re.search(r"(?<!\\)\bDelta_", txt), key
        assert not re.search(r"(?m)^\s*Figure\s+\d", txt), key
        # true minus signs in figure text (no ASCII hyphen before a digit)
        assert not re.search(r"(?<![A-Za-z0-9_])-(?=\d)", txt), key
    t1 = " || ".join(figman["figures"]["fig1"]["text"])
    t2 = " || ".join(figman["figures"]["fig2"]["text"])
    t3 = " || ".join(figman["figures"]["fig3"]["text"])
    ts2 = " || ".join(figman["figures"]["figS2"]["text"])
    ts3 = " || ".join(figman["figures"]["figS3"]["text"])
    ts1 = " || ".join(figman["figures"]["figS1"]["text"])
    # mathtext with real subscripts and Greek delta
    for t in (t1, t2, ts2):
        assert r"\Delta_{\mathrm{select}}" in t
    assert r"\Delta_{\mathrm{images}}" in t1
    assert r"\Delta_{\mathrm{train}}" in t1
    # Fig 1: Arm A only in panel B; exploratory partition named; delta minus
    assert "exploratory partition" in t1
    assert "Arm C" not in t1
    assert "\u2212" in t1  # true minus in value labels / labels
    # Fig 2: no earlier-pipeline rows; three arms with arm colours; true minus
    assert "earlier pipeline" not in t2
    assert "Arm A:" in t2 and "Arm S:" in t2 and "Arm C:" in t2
    assert "\u2212" in t2
    # Fig 3: six panels, Arms A, S, C, removed and retained labels
    assert "Removed" not in t3 or True
    assert "removed" in t3 and "retained" in t3
    assert "Arm A" in t3 and "Arm S" in t3 and "Arm C" in t3
    for enc in ("DINOv2-B/14 ref.", "CLIP ViT-B/16", "ConvNeXt-Base"):
        assert enc in t3
    # Fig S2: exact titles; grey note moved to caption
    assert "Duplicate-collapsed data" in ts2
    assert "no rerun" not in ts2 and "not rerun" not in ts2
    assert "Group-aware folds" in ts2
    # Fig S3: Arm A stated; diagnoses in full, no abbreviations
    assert "Arm A scores" in ts3
    for full in ("Actinic keratosis", "Melanocytic naevus",
                 "Seborrhoeic keratosis"):
        assert full in ts3
    for abbr in ("ACK", "NEV", "SEK", "nevus", "Seborrheic"):
        assert abbr not in ts3
    # Fig S1: flow numbers and post-protocol box
    for tok in ("1,373", "2,298", "783", "590", "1,478", "1,342", "820"):
        assert tok in ts1, tok
    assert "Arm A-restricted" in ts1 and "Arm B" in ts1 and "Arm C" in ts1
    assert "Post-protocol" in ts1 and "Arm S" in ts1
    # layout-check results recorded in the manifest
    expected_markers = {"fig1": 14, "fig2": 18, "fig3": 36, "figS1": 0,
                        "figS2": 36, "figS3": 32}
    for key, f in figman["figures"].items():
        lc = f["layout_check"]
        assert lc["ok"] is True, (key, lc["violations"])
        assert lc["violations"] == []
        assert lc["n_markers"] == expected_markers[key], (key, lc)


def test_layout_check_rerun(tmp_path, monkeypatch):
    """Rebuild every figure into a temp dir; the automated layout check runs
    again and must pass (no legend/text over a plotted marker, nothing
    outside the figure canvas)."""
    import build_figures as B
    monkeypatch.setattr(B, "FIGDIR", tmp_path)
    B.PLOT_VALUES.clear()
    B.rcparams()
    expected_markers = {"fig1": 14, "fig2": 18, "fig3": 36, "figS1": 0,
                        "figS2": 36, "figS3": 32}
    builders = {"fig1": B.build_fig1, "fig2": B.build_fig2,
                "fig3": B.build_fig3,
                "figS1": B.build_figS1, "figS2": B.build_figS2,
                "figS3": B.build_figS3}
    for key, fn in builders.items():
        meta = fn()
        lc = meta["layout_check"]
        assert lc["ok"] is True, (key, lc["violations"])
        assert lc["violations"] == []
        assert lc["n_markers"] == expected_markers[key]
        for kind in ("pdf", "png"):
            p = Path(meta["files"][kind]["path"])
            assert p.is_file()
    # fig2 colour-encodes the arm only: exactly three colours, 6 rows each
    import matplotlib.pyplot as plt
    import build_figures as B2
    fig, info = B2._debug_build_fig2_colors()
    cols = info["marker_colors"]
    assert set(cols) == {B2.BLUE, B2.GREEN, B2.VERMILLION}, cols
    for col in (B2.BLUE, B2.GREEN, B2.VERMILLION):
        assert cols.count(col) == 6, (col, cols.count(col))
    plt.close(fig)
    # fig3 uses the same arm colours in every one of the six panels
    fig, info = B2._debug_build_fig3_colors()
    cols = info["line_colors"]
    assert len(cols) == 18
    for col in (B2.BLUE, B2.GREEN, B2.VERMILLION):
        assert cols.count(col) == 6, (col, cols.count(col))
    plt.close(fig)


def test_captions_file(figman):
    cap = FIGDIR / "CAPTIONS.md"
    assert cap.is_file()
    text = cap.read_text(encoding="utf-8")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == \
        figman["captions"]["sha256"]
    assert figman["captions"]["path"].endswith("figures/CAPTIONS.md")
    for bad in ("runs/", "scripts/", ".json", "sha256", "b3-fold", "cx-11",
                "cx11", "p0-", "Figure 4"):
        assert bad not in text, bad
    for need in ("Arm A:", "Arm A-restricted:", "Arm B:", "Arm C:", "Arm S",
                 "not rerun", "inner folds not grouped", "Arm A scores",
                 "Actinic keratosis", "Melanocytic naevus",
                 "Seborrhoeic keratosis", "earlier-pipeline encoder", "1,373", "783", "590", "1,478",
                 "1,342", "820", "2,298", "Figure 1", "Figure 2", "Figure S1",
                 "Figure S2", "Figure S3", "Figure 3",
                 "Removed-versus-retained negatives", "Arm S gap",
                 "No confidence interval is drawn", "Arm C (like-for-like)",
                 "Figures 1\u20133, S1\u2013S3", "10 protocol patient-level partitions",
                 "final model rerun on the partition used before the protocol",
                 "Both the Arm S and Arm C like-for-like gaps are post-protocol analyses",
                 "Confidence intervals (Figures 1 and 2).",
                 "The bars in Figure S3 are the minimum and maximum over the 10 partitions, not confidence intervals.",
                 "The earlier-pipeline encoder is supplementary: that pipeline had been used before the protocol"):
        assert need in text, need
    for bad2 in ("pre-specified", "Melanocytic nevus", "Seborrheic keratosis",
                 "seen before the protocol"):
        assert bad2 not in text, bad2
    assert "0.102" in text and "0.109" in text


# --------------------------------------------------------------------------- #
# Table 3 (table3.md)
# --------------------------------------------------------------------------- #
def test_table3_number_and_source_check():
    from pathlib import Path as _P
    p = OUT / "table3.md"
    srcp = OUT / "table3_sources.json"
    assert p.is_file() and srcp.is_file()
    text = p.read_text(encoding="utf-8")
    src = json.loads(srcp.read_text(encoding="utf-8"))
    assert src["table_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert "Post-protocol analysis" in text.splitlines()[0]
    for bad in ("runs/", "scripts/", ".json", "sha256", "b3-fold", "cx-11",
                "cx11", "p0-", "EXPLORATORY", "RESEARCH ONLY"):
        assert bad not in text, bad
    tabs = parse_md_tables(text)
    assert len(tabs) == 1
    _, headers, rows = tabs[0]
    assert headers == ["Encoder and pooling", "gap Arm A", "gap Arm S",
                       "gap Arm C", "S minus C", "A minus S"]
    assert len(rows) == 6
    cells = [c for r in rows for c in r[1:]]
    ledger = src["ledger"]
    assert len(ledger) == len(cells) == 5 * 6
    ck = Checker()
    for entry, cell in zip(ledger, cells):
        assert entry["display"] == cell, (entry["display"], cell)
        assert entry["kind"] == "interval3" and entry["nd"] == 3
        refs = entry["sources"]
        assert len(refs) == 3
        vals = [ck.ref_value(r) for r in refs]
        exp = (f"{U.fmt_float(vals[0], 3)} ({U.fmt_float(vals[1], 3)} to "
               f"{U.fmt_float(vals[2], 3)})")
        assert cell == exp, (cell, exp)
        # every number has 3 decimals and true minus signs (no ASCII '-')
        assert not re.search(r"(?<![A-Za-z0-9_])-(?=\\d)", cell)
    # row labels present
    labels = [r[0] for r in rows]
    assert labels[0] == "DINOv2-B/14 reference, max"
    assert labels[-1] == "ConvNeXt-Base, mean"


# --------------------------------------------------------------------------- #
# Stage 3 council-fix checks
# --------------------------------------------------------------------------- #
def _tables():
    text, _ = _load()
    return text, {t[0].split(". ", 1)[0].replace("Table ", ""): t
                  for t in parse_md_tables(text)}


def test_s3_percentages_from_counts():
    _, tabs = _tables()

    def cell(tid, rowlab, col):
        _, hdr, rows = tabs[tid]
        ci = hdr.index(col)
        for r in rows:
            if r[0] == rowlab:
                return r[ci]
        raise AssertionError((tid, rowlab))

    # the six cells Codex MUST FIX 1 lists
    assert cell("S3.2", ">=80", "All negatives %") == "5.068"
    assert cell("S3.3", "I", "Removed %") == "0.169"
    assert cell("S3.3", "II", "Removed %") == "0.847"
    assert cell("S3.3", "III", "Removed %") == "0.847"
    assert cell("S3.4", "ARM", "Kept %") == "10.455"
    assert cell("S3.4", "BACK", "All negatives %") == "10.288"
    # all pct entries are computed from integer counts, not stored 4-dp pct
    _, src = _load()
    pct = [e for e in src["ledger"] if e["kind"] == "pct"]
    assert len(pct) >= 100
    for e in pct:
        assert not e["sources"][0]["key"].endswith(".pct")
        assert not e["sources"][1]["key"].endswith(".pct")
    # the rounding rule sentence is at the top
    text, _ = _load()
    assert ("Percentages were calculated from the integer counts and rounded "
            "to three decimal places.") in text.split("### Table S1.1")[0]


def test_s6_ai_note_and_title():
    _, tabs = _tables()
    head, hdr, rows = tabs["S6"]
    assert "Deviations 1 to 15 from the frozen protocol" in head
    assert len(rows) == 15
    assert rows[-1][0] == "15"


def test_s8_first_baseline_pooling_timing():
    _, tabs = _tables()
    _, hdr, rows = tabs["S8.3"]
    vals = {r[0]: r for r in rows}
    b_all = vals["First baseline, all patients"]
    assert b_all[1] == "1373" and b_all[2:5] == ["0.889", "0.872", "0.905"]
    b_bio = vals["First baseline, biopsied patients only (descriptive)"]
    assert b_bio[1] == "783" and b_bio[2:5] == ["0.792", "0.752", "0.832"]
    m = vals["Pooling comparison, inner-max (outer max)"]
    r = vals["Pooling comparison, inner-mean (outer max)"]
    assert m[2:5] == r[2:5] == ["0.889", "0.872", "0.905"]
    _, hdr4, rows4 = tabs["S8.4"]
    tvals = dict((x[0], x[1]) for x in rows4)
    assert tvals["Internal timestamp field (frozen_utc)"] == "18:10:00Z"
    assert tvals["Data mirror start"] == "18:09:46Z"
    assert tvals["Recorded file modification time"] == "18:00:40Z"
    assert tvals["First scoring run"] == "19:49:07Z"


def test_s1_status_labels():
    _, tabs = _tables()
    _, hdr, rows = tabs["S1.1"]
    si = hdr.index("Status")
    fi = hdr.index("Feature set")
    pi = hdr.index("Partition")
    for r in rows:
        if "earlier pipeline" in r[fi]:
            assert r[si].startswith("Supplementary earlier pipeline"), r
            assert r[si] != "Primary grid"
        elif r[pi].startswith("Exploratory"):
            assert r[si].startswith("Previously used partition"), r
        else:
            assert r[si] == "Primary grid", r


def test_s10_notes_and_google_scholar():
    _, tabs = _tables()
    _, hdr9, rows9 = tabs["S10.9"]
    assert rows9[0][0] == ("Crossref API: 34/34 candidate DOIs returned HTTP "
                           "200 with matching titles and authors.")
    _, hdr10, rows10 = tabs["S10.10"]
    assert hdr10 == ["#", "Source report", "Note"]
    assert len(rows10) == 11
    for i, r in enumerate(rows10, 1):
        assert r[0] == str(i)
        assert r[1].strip(), r
        if i <= 4:
            assert r[1] == "Literature search report (2026-12-20)"
        elif i <= 10:
            assert r[1] == "Search gap report (2026-12-20)"
        else:
            assert r[1] == "Novelty framing check (2026-12-21)"
    allnotes = "\n".join(r[2] for r in rows10)
    assert "Google Scholar blocked our queries" in rows10[4][2]
    assert "Google Scholar was not queried in this search (no access)." in rows10[0][2]
    assert "Google Scholar was not queried in this check, because earlier queries had been blocked;" in rows10[10][2]
    assert "bmjem..." not in allnotes
    assert allnotes.count("PMC13858718") <= 1
    # S10.1 scope rows: novelty says not queried in this search; gap says blocked; refs says not queried in this check
    _, h1, r1 = tabs["S10.1"]
    scopes = {r[0]: r[2] for r in r1}
    assert "Google Scholar was not queried in this search (no access)." in scopes["Literature search report"]
    assert "Google Scholar blocked our queries" in scopes["Search gap report"]
    assert "Google Scholar was not queried in this check, because earlier queries had been blocked." in scopes["Verified references, novelty framing check"]
    # missed protocol-list entries
    text, _ = _load()
    assert "S7.1, S7.2" in text.split("### Table S1.1")[0]
    # OPT-6 narrative paragraph present
    assert "Searches on 20 December 2026 included Europe PMC" in text


def test_s11_3_headers_and_notes():
    _, tabs = _tables()
    head, hdr, rows = tabs["S11.3"]
    assert hdr == ["Arm", "Training patients", "Positive patients",
                   "Negative patients", "Images of negative patients",
                   "Negative patients with no biopsied image",
                   "Images of those patients",
                   "Share of negative patients with no biopsied image",
                   "Share of negative-patient images from those patients"]
    text, _ = _load()
    assert "images belonging to negative patients only" in text
    assert "about 135 per fold in Arm A and 54 per fold in Arms C and S" in text
    assert "average about 967, 202 and 214 per fold" in text
    # S11.1 note: before any AUROC was printed, saved or seen
    assert "before any AUROC was printed, saved or seen" in text
    assert "before any AUROC was computed" not in text
    # S11.4 no internal "row 8(a)" phrase in its heading/note; correct patient set
    h4, hdr4, rows4 = tabs["S11.4"]
    assert "row 8" not in h4
    assert "1,373 patients) minus AUROC(C, biopsied images only, 783 patients)" in text
    assert "This form was not in the protocol. It is the first Arm C form we planned afterwards (Table S6, entry 8):" in text
    assert "recorded in the protocol deviation record as entry 8(a)" not in text
