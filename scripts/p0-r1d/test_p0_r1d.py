#!/usr/bin/env python3
"""Tests for Paper 0 p0-r1d (stage 2, real files): tables 4, 5, 6, Figure 4
and supplement v9 built from the p0-r1b results and p0-r1a cohort counts.

Checks:
  1. The results input is the expected file (sha256 pinned).
  2. Every table cell matches its ledger entry and every number equals its
     source value recomputed from the source file (sha256-verified) after
     rounding; prose numeric tokens trace to a source.
  3. No synthetic stamp remains; provenance stamps live in the JSON only.
  4. supplement_v9.md = the p0-fix6c supplement with rows 16 and 17 of the
     deviations record added to Table S6 (title updated), plus Tables S12.1
     to S12.8c; S12.6 equals the screening note; S12.7 and Table 5 equal the
     cohort counts.
  5. Reader-facing wording rules (no internal paths, ids, worker names,
     protocol/stamp phrasing or banned labels); British spelling; biopsied
     patients defined as patients with at least one biopsied image.
  6. Table 5 is one table of at most 8 rows; 5 sources pool the three
     smallest as 'Other sources (3)'; long source names render.
  7. Draw counts come from the results file.
  8. Figure 4: files, 300 dpi PNG at 170 mm, manifest hashes, plotted values
     equal their sources, arm colours of Figure 2, panel labels, tick step
     0.05 and shared data-driven x range, no forbidden text, and the
     extended layout check (including tick labels) passes on rebuild and
     catches overlapping tick labels.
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

import r1d_util as U  # noqa: E402

OUT = MEDCV / "runs" / "paper0" / "p0-r1d" / "out"
RESULTS = MEDCV / U.REAL_RESULTS
COHORT = MEDCV / U.COHORT_COUNTS
T4 = OUT / "table4.md"
T4S = OUT / "table4_sources.json"
T5 = OUT / "table5.md"
T5S = OUT / "table5_sources.json"
T6 = OUT / "table6.md"
T6S = OUT / "table6_sources.json"
SUPP = OUT / "supplement_v9.md"
SUPPS = OUT / "supplement_v9_sources.json"
FIGMAN = OUT / "figures_manifest.json"
CAPTION = OUT / "fig4_caption.md"
BASE_SUPP = MEDCV / U.BASE_SUPPLEMENT
SCREEN = MEDCV / U.SCREEN_SOURCE
DEVIATIONS = MEDCV / U.DEVIATIONS
R1F = MEDCV / U.R1F_BY_SOURCE
R1G = MEDCV / U.R1G_PENALTIES

LITERALS = {"95", "0.05"}  # confidence level and alpha (policy literals)

READER_BANNED = [
    "PROTOCOL-R1", "RESEARCH ONLY", "NON-COMMERCIAL", "not registered",
    "all cells", "like-for-like", "Cbio", "size-matched",
    "protocol bootstrap", "Feature set", "stored values", "Paper 0",
]
STAMP_BANNED = ["PROTOCOL-R1", "RESEARCH ONLY", "NON-COMMERCIAL",
                "not registered"]


def parse_md_tables(text: str):
    lines = text.splitlines()
    tables = []
    heading = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("### ") or line.startswith("## "):
            heading = line.lstrip("#").strip()
        if line.startswith("|"):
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


class Checker:
    def __init__(self):
        self.sha = {}
        self.raw = {}
        self.jsonc = {}

    def raw_text(self, relpath: str, sha: str) -> str:
        p = Path(relpath)
        if not p.is_absolute():
            p = MEDCV / relpath
        assert p.is_file(), relpath
        if relpath not in self.sha:
            b = p.read_bytes()
            self.sha[relpath] = hashlib.sha256(b).hexdigest()
            self.raw[relpath] = b.decode("utf-8")
        assert self.sha[relpath] == sha, f"sha256 mismatch for {relpath}"
        return self.raw[relpath]

    def json_of(self, relpath, sha):
        self.raw_text(relpath, sha)
        if relpath not in self.jsonc:
            self.jsonc[relpath] = json.loads(self.raw[relpath])
        return self.jsonc[relpath]

    def ref_value(self, ref):
        assert "file" in ref and "sha256" in ref
        if ref["file"].endswith(".json"):
            return U.jget(self.json_of(ref["file"], ref["sha256"]), ref["key"])
        return self.raw_text(ref["file"], ref["sha256"])

    def eval_spec(self, e):
        k = e["kind"]
        srcs = e.get("sources", [])
        if k in ("int", "num", "text"):
            return self.ref_value(srcs[0])
        if k == "triple":
            return tuple(self.ref_value(r) for r in srcs)
        if k == "sum":
            return sum(self.ref_value(r) for r in srcs)
        if k == "combine":
            va = self.eval_spec(e["parts"][0])
            vb = self.eval_spec(e["parts"][1])
            return va - vb if e["formula"] == "a_minus_b" else va + vb
        if k == "mode":
            dist = self.ref_value(srcs[0])
            return sorted(dist.items(),
                          key=lambda kv: (-kv[1], float(kv[0])))[0][0]
        raise ValueError(k)

    def expected(self, e):
        k = e["kind"]
        if k in ("literal", "src_text", "label"):
            return None
        if k in ("int", "sum"):
            return U.fmt_int(self.eval_spec(e))
        if k == "num":
            return U.fmt_float(self.eval_spec(e), e["nd"])
        if k == "triple":
            p, lo, hi = self.eval_spec(e)
            nd = e["nd"]
            return (f"{U.fmt_float(p, nd)} ({U.fmt_float(lo, nd)} to "
                    f"{U.fmt_float(hi, nd)})")
        if k == "combine":
            return U.fmt_float(self.eval_spec(e), e["nd"])
        if k in ("text", "mode"):
            return str(self.eval_spec(e))
        raise ValueError(k)


def check_doc(md_path: Path, src_path: Path, expect_tables=None):
    text = md_path.read_text(encoding="utf-8")
    src = json.loads(src_path.read_text(encoding="utf-8"))
    tables = parse_md_tables(text)
    if expect_tables is not None:
        tables = [t for t in tables if t[0].startswith(expect_tables)]
    cells = [c for _, _, rows in tables for row in rows for c in row]
    ledger = src["ledger"]
    assert len(tables) == src["stats"]["tables"], (md_path.name, len(tables))
    assert len(ledger) == len(cells) == src["stats"]["cells"], (
        md_path.name, len(ledger), len(cells), src["stats"]["cells"])
    ck = Checker()
    checked = 0
    for i, (e, cell) in enumerate(zip(ledger, cells)):
        assert e["display"].replace("\\|", "|") == cell, (
            f"cell {i} {e['table']} {e['col']}: md {cell!r} != "
            f"ledger {e['display']!r}")
        exp = ck.expected(e)
        if exp is not None:
            assert cell == exp, (
                f"cell {i} {e['table']} row {e['row']} col {e['col']} "
                f"kind {e['kind']}: md {cell!r} != source {exp!r}")
            checked += 1
        for r in e.get("sources", []):
            ck.raw_text(r["file"], r["sha256"])
        if e["kind"] == "src_text":
            raw = "\n".join(ck.raw_text(r["file"], r["sha256"])
                            for r in e["sources"])
            if e.get("sub"):
                assert e["sub"] in raw
            for tok in U.numeric_tokens(cell):
                ok = tok.replace(",", "") in raw.replace(",", "") or \
                    tok.replace("\u2212", "-") in raw
                assert ok, (e["table"], e["row"], e["col"], tok)
    strict = sum(1 for e in ledger
                 if e["kind"] not in ("literal", "src_text", "label"))
    assert checked == strict == src["stats"]["numeric_cells"], (
        md_path.name, checked, strict, src["stats"]["numeric_cells"])
    return text, src, tables


def prose_lines(text: str):
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("|"):
            continue
        out.append(s)
    return out


def allowed_tokens():
    raw_results = RESULTS.read_text(encoding="utf-8")
    raw_screen = SCREEN.read_text(encoding="utf-8")
    raw_r1g = R1G.read_text(encoding="utf-8")
    toks = set(U.numeric_tokens(raw_results)) | \
        set(U.numeric_tokens(raw_screen)) | set(U.numeric_tokens(raw_r1g))
    split = json.loads(raw_r1g)["primary_gap_split"]
    for arm in split.values():
        for k in ("mean_gap_single_penalty_partitions",
                  "mean_gap_mixed_penalty_partitions"):
            s = U.fmt_float(arm[k], 3)
            toks.add(s)
            toks.add(s.replace("\u2212", "-"))
    toks |= LITERALS
    return {x.replace(",", "") for x in toks}


def _need_estimands():
    need = []
    for x in ("A", "C", "S", "Simg"):
        need += [f"auc_all_{x}", f"auc_retained_{x}", f"auc_removed_{x}",
                 f"gap_{x}", f"src_auc_all_{x}", f"src_auc_retained_{x}",
                 f"src_gap_{x}",
                 f"cnt_auc_all_{x}", f"cnt_auc_retained_{x}",
                 f"cnt_gap_{x}",
                 f"cntsrc_auc_all_{x}", f"cntsrc_auc_retained_{x}",
                 f"cntsrc_gap_{x}"]
    need += ["auc_B", "auc_Cbio", "delta_images", "delta_train",
             "gap_A_minus_C", "gap_A_minus_S", "gap_S_minus_C",
             "gap_Simg_minus_C", "gap_A_minus_Simg", "src_gap_Simg_minus_C",
             "cnt_gap_Simg_minus_C", "cntsrc_gap_Simg_minus_C"]
    return need


# --------------------------------------------------------------------------- #
# Inputs, no synthetic stamp, provenance stamps in JSON only
# --------------------------------------------------------------------------- #
def test_results_input_pinned_hash():
    raw = RESULTS.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == U.REAL_RESULTS_SHA256
    rawf = R1F.read_bytes()
    assert hashlib.sha256(rawf).hexdigest() == U.R1F_SHA256
    rawg = R1G.read_bytes()
    assert hashlib.sha256(rawg).hexdigest() == U.R1G_SHA256
    d = json.loads(raw)
    assert not d.get("synthetic", False)
    assert d["n_draws"] == 10
    assert U.bootstrap_draws(d) == 5000
    for cid in U.CELLS:
        for est in _need_estimands():
            e = d["cells"][cid][est]
            assert set(e) == {"point", "ci_lo", "ci_hi", "per_partition"}
            assert len(e["per_partition"]) == 10
            assert e["ci_lo"] <= e["point"] <= e["ci_hi"]
    assert set(d["training_counts"]["arms"]) == {"A", "C", "S", "Simg"}
    assert set(d["fixed_cutoff"]) == set(U.CELLS)


def test_no_synthetic_stamp_remains():
    for p in (T4, T5, T6, CAPTION, SUPP, FIGMAN, T4S, T5S, T6S, SUPPS):
        txt = p.read_text(encoding="utf-8")
        assert "SYNTHETIC DATA" not in txt, p.name
        assert "SYNTHETIC -" not in txt, p.name
        assert "stage 1 build" not in txt, p.name
    for p in (T4S, T5S, T6S, SUPPS, FIGMAN):
        obj = json.loads(p.read_text(encoding="utf-8"))
        assert obj["synthetic"] is False, p.name
        assert obj["header"] == U.HEADER, p.name
        assert obj["stamp"] == U.STAMP, p.name
    man = json.loads(FIGMAN.read_text(encoding="utf-8"))
    assert "SYNTHETIC" not in " ".join(man["figures"]["fig4"]["text"])


def test_provenance_stamps_in_json_only():
    for p in (T4, T5, T6, CAPTION):
        txt = p.read_text(encoding="utf-8")
        for bad in STAMP_BANNED:
            assert bad not in txt, (p.name, bad)
    full = SUPP.read_text(encoding="utf-8")
    added = full.split("## ISIC 2020 replication")[-1]
    for bad in STAMP_BANNED:
        assert bad not in added, bad
    for p in (T4S, T5S, T6S, SUPPS, FIGMAN):
        obj = json.loads(p.read_text(encoding="utf-8"))
        assert obj["header"] == U.HEADER, p.name
        assert obj["stamp"] == U.STAMP, p.name


# --------------------------------------------------------------------------- #
# Tables 4, 5, 6
# --------------------------------------------------------------------------- #
def test_table4_cells_match_source():
    text, src, tables = check_doc(T4, T4S)
    assert len(tables) == 1
    _, headers, rows = tables[0]
    assert headers == ["Encoder and pooling", "Arm A", "Arm S", "Arm S-img",
                       "Arm C", "S-img minus C", "A minus C"]
    assert len(rows) == 6
    assert [r[0] for r in rows] == [
        "DINOv2, maximum", "DINOv2, mean", "CLIP, maximum", "CLIP, mean",
        "ConvNeXt, maximum", "ConvNeXt, mean"]
    for r in rows:
        for c in r[1:]:
            assert re.match(r"^\u2212?\d\.\d{3} \(\u2212?\d\.\d{3} to "
                            r"\u2212?\d\.\d{3}\)$", c), c
    assert src["table_sha256"] == hashlib.sha256(
        text.encode("utf-8")).hexdigest()
    note = [ln for ln in text.splitlines()
            if ln.startswith("Gap = AUROC on all patients")][0]
    assert len(re.findall(r"[.!?](?:\s|$)", note)) == 2, note
    assert "at least one biopsied image" in note


def test_table5_is_one_compact_table():
    text, src, tables = check_doc(T5, T5S)
    assert len(tables) == 1
    _, headers, rows = tables[0]
    assert headers == ["", "Positive", "Retained negative",
                       "Removed negative"]
    assert len(rows) <= 8
    labels = [r[0] for r in rows]
    assert labels[:5] == ["Patients", "Images", "Biopsied images",
                          "Images per patient, mean",
                          "Images per patient, median"]
    assert labels[5].startswith("Patients, ")
    assert labels[6].startswith("Patients, ")
    assert labels[7] == "Other sources (3)"
    d = json.loads(RESULTS.read_text(encoding="utf-8"))
    c = d["counts"]
    pt = [int(x) for x in rows[0][1:]]
    im = [int(x) for x in rows[1][1:]]
    bi = [int(x) for x in rows[2][1:]]
    assert sum(pt) == c["n_patients"] == 2040
    assert sum(im) == c["n_images"] == 32231
    assert sum(bi) == c["n_biopsied_images"] == 1961
    assert pt == [c["n_positive_patients"], c["n_retained_negatives"],
                  c["n_removed_negatives"]]
    for col in (1, 2, 3):
        assert sum(int(r[col]) for r in rows[5:]) == int(rows[0][col])
    # 'Other sources' equals the sum over the three remaining sources
    by_src = d["counts"]["by_source"]
    top2 = sorted(by_src, key=lambda k: (-by_src[k]["n_patients"], k))[:2]
    rest = [k for k in by_src if k not in top2]
    keymap = ["n_positive_patients", "n_retained_negatives",
              "n_removed_negatives"]
    for i, k in enumerate(keymap, start=1):
        assert int(rows[7][i]) == sum(by_src[n][k] for n in rest)
        assert int(rows[5][i]) == by_src[top2[0]][k]
        assert int(rows[6][i]) == by_src[top2[1]][k]
    src["table_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    # long institution names render (> 60 characters)
    assert max(len(lbl) for lbl in labels[5:7]) > 60, labels[5:7]
    assert "at least one biopsied image" in text


def test_table6_main_text_structure_and_source():
    text, src, tables = check_doc(T6, T6S)
    assert len(tables) == 1
    _, headers, rows = tables[0]
    assert headers == ["Encoder and pooling", "Matching", "Arm A",
                       "Arm S-img", "Arm C", "S-img minus C"]
    assert len(rows) == 24
    matchings = ["Plain", "Same source", "Same image-count band",
                 "Same source and image-count band"]
    for i, m in enumerate(matchings):
        assert rows[i][0] == "DINOv2, maximum" and rows[i][1] == m
        for c in rows[i][2:]:
            assert re.match(r"^\u2212?\d\.\d{3} \(\u2212?\d\.\d{3} to "
                            r"\u2212?\d\.\d{3}\)$", c), c
    labels = ["DINOv2, mean", "CLIP, maximum", "CLIP, mean",
              "ConvNeXt, maximum", "ConvNeXt, mean"]
    for bi, enc in enumerate(labels):
        block = rows[4 + 4 * bi: 4 + 4 * (bi + 1)]
        assert [r[0] for r in block] == [enc] * 4
        assert [r[1] for r in block] == matchings
        for r in block:
            assert r[3] == "–" and r[4] == "–"
            assert " to " in r[2] and " to " in r[5]
    t4 = parse_md_tables(T4.read_text(encoding="utf-8"))[0][2]
    assert rows[0][2] == t4[0][1] and rows[0][5] == t4[0][5]
    assert src["table_sha256"] == hashlib.sha256(
        text.encode("utf-8")).hexdigest()
    assert src["primary_cell"] == "dinov2__max"
    assert "at least one biopsied image" in text


def test_table_prose_tokens_trace_and_reader_wording():
    allowed = allowed_tokens()
    for p in (T4, T5, T6, CAPTION):
        txt = p.read_text(encoding="utf-8")
        for bad in READER_BANNED:
            assert bad not in txt, (p.name, bad)
        if p is not CAPTION:
            for line in prose_lines(txt):
                line_c = re.sub(r"S12\.\d+[a-c]?", "S12", line)
                for tok in U.numeric_tokens(line_c):
                    assert tok.replace(",", "") in allowed, (p.name, tok,
                                                             line)
    assert U.fmt_float(0.8125, 3) == "0.813"
    assert U.fmt_float(0.125, 2) == "0.13"
    assert U.fmt_float(-0.8125, 3) == "\u22120.813"
    assert U.fmt_float(-0.0001, 3) == "0.000"


# --------------------------------------------------------------------------- #
# Supplement v9
# --------------------------------------------------------------------------- #
def test_supplement_v9_base_with_deviation_rows_16_17():
    import build_supplement_v9 as BS
    base = BASE_SUPP.read_text(encoding="utf-8")
    dev = DEVIATIONS.read_text(encoding="utf-8")
    full = SUPP.read_text(encoding="utf-8")
    modified, rows = BS.modify_base(base, dev)
    assert full.startswith(modified)
    src = json.loads(SUPPS.read_text(encoding="utf-8"))
    assert src["base_supplement_sha256"] == hashlib.sha256(
        base.encode("utf-8")).hexdigest()
    assert src["modified_base_sha256"] == hashlib.sha256(
        modified.encode("utf-8")).hexdigest()
    assert src["deviations_rows_added"] == [16, 17, 18, 19, 20, 21]
    assert src["supplement_sha256"] == hashlib.sha256(
        full.encode("utf-8")).hexdigest()
    added = full[len(modified):]
    assert src["added_section_sha256"] == hashlib.sha256(
        added.encode("utf-8")).hexdigest()
    # only difference from the base supplement: S6 heading and two rows
    bl = base.splitlines()
    ml = modified.splitlines()
    removed = [x for x in bl if x not in ml]
    added_lines = [x for x in ml if x not in bl]
    assert removed == [
        "### Table S6. Deviations 1 to 15 from the frozen protocol"]
    assert added_lines[0] == (
        "### Table S6. Deviations 1 to 21 from the frozen protocol")
    assert len(added_lines) == 7
    assert all(any(x.startswith(f"| {n} | ")
                   for n in (16, 17, 18, 19, 20, 21))
               for x in added_lines[1:])
    assert rows == added_lines[1:]
    assert [x.split("|")[1].strip() for x in rows] == [
        "16", "17", "18", "19", "20", "21"]
    # rows match the deviations record, sanitised of internal names/paths
    for row in rows:
        for bad in ("p0-", "fix6", "fix1", "rob-t", "worker", "runs/",
                    "scripts/"):
            assert bad not in row, (bad, row)
    assert "Table S6. Deviations 1 to 21 from the frozen protocol" in full
    s6 = [t for t in parse_md_tables(full)
          if t[0].startswith("Table S6.")][0]
    assert len(s6[2]) == 21
    assert [r[0] for r in s6[2]] == [str(i) for i in range(1, 22)]


def test_supplement_v9_tables_present():
    full = SUPP.read_text(encoding="utf-8")
    tables = parse_md_tables(full)
    s12 = [t for t in tables if t[0].startswith("Table S12.")]
    ids = [t[0].split(". ", 1)[0].replace("Table ", "") for t in s12]
    assert ids == ["S12.1", "S12.2", "S12.3", "S12.4a", "S12.4b",
                   "S12.5a", "S12.5b", "S12.6", "S12.7",
                   "S12.8a", "S12.8b", "S12.8c", "S12.9a", "S12.9b",
                   "S12.10"], ids
    d = json.loads(RESULTS.read_text(encoding="utf-8"))
    cohort = json.loads(COHORT.read_text(encoding="utf-8"))
    cb = d["counts"]["count_bands"]["by_band_source_group"]
    bands = U.band_list(d)
    n_band_source = sum(len(cb.get(b, {})) for b in bands)
    n_rows = {tid: len(t[2]) for tid, t in zip(ids, s12)}
    assert n_rows == {
        "S12.1": 66, "S12.2": 84, "S12.3": 78, "S12.4a": 3, "S12.4b": 4,
        "S12.5a": 4, "S12.5b": 6, "S12.6": 7,
        "S12.7": len(cohort["counts"]["source"]["patient_counts"]),
        "S12.8a": 156, "S12.8b": len(bands),
        "S12.8c": n_band_source, "S12.9a": 30, "S12.9b": 5,
        "S12.10": 24}, n_rows
    for tid, t in zip(ids, s12):
        assert "ISIC 2020 replication" in t[0], tid
    by_id = {t[0].split(". ", 1)[0].replace("Table ", ""): t for t in s12}
    assert "(added after the results were seen)" in by_id["S12.9a"][0]
    assert "(added after the results were seen)" in by_id["S12.9b"][0]
    assert "contributing source" in by_id["S12.9a"][0]
    assert by_id["S12.7"][0].endswith("patients and images by source")
    assert by_id["S12.8c"][0].endswith(
        "patients by image-count band, source and group")


def test_supplement_v9_one_row_set_per_table():
    full = SUPP.read_text(encoding="utf-8")
    tables = {t[0].split(". ", 1)[0].replace("Table ", ""): t
              for t in parse_md_tables(full)}
    for tid in ("S12.4a", "S12.4b", "S12.5a", "S12.5b",
                "S12.8a", "S12.8b", "S12.8c", "S12.9a", "S12.9b",
                "S12.10"):
        _, headers, rows = tables[tid]
        for r in rows:
            assert "–" not in r, (tid, r)
    assert "Specificity, all negatives" in tables["S12.5b"][1]
    for tid in ("S12.1", "S12.2", "S12.3"):
        _, _, rows = tables[tid]
        joined = " ".join(" ".join(r) for r in rows)
        for arm in ("Arm A", "Arm S", "Arm S-img", "Arm C"):
            assert arm in joined, (tid, arm)
    arms_5a = {r[0] for r in tables["S12.5a"][2]}
    assert arms_5a == {"Arm A", "Arm C", "Arm S", "Arm S-img"}
    joined_8a = " ".join(" ".join(r) for r in tables["S12.8a"][2])
    for arm in ("Arm A", "Arm S", "Arm S-img", "Arm C"):
        assert joined_8a.count(arm) >= 12, (arm, joined_8a.count(arm))
    assert "Same image-count band:" in joined_8a
    assert "Same image-count band and source:" in joined_8a


def test_supplement_v9_cells_match_source():
    text, src, _ = check_doc(SUPP, SUPPS, expect_tables="Table S12.")
    assert src["stats"]["tables"] == 15
    assert src["stats"]["numeric_cells"] > 1200
    assert {t["table"] for t in src["tables"]} == {
        "S12.1", "S12.2", "S12.3", "S12.4a", "S12.4b", "S12.5a", "S12.5b",
        "S12.6", "S12.7", "S12.8a", "S12.8b", "S12.8c", "S12.9a", "S12.9b",
        "S12.10"}
    for tid, glist in src["groups"].items():
        for g in glist:
            assert g["n_values"] >= 1
            for f in g["files"]:
                p = Path(f["path"])
                if not p.is_absolute():
                    p = MEDCV / f["path"]
                assert p.is_file()
                assert hashlib.sha256(p.read_bytes()).hexdigest() == \
                    f["sha256"]


def test_supplement_v9_screen_table_matches_source():
    full = SUPP.read_text(encoding="utf-8")
    tables = {t[0].split(". ", 1)[0].replace("Table ", ""): t
              for t in parse_md_tables(full)}
    _, headers, rows = tables["S12.6"]
    screen_text = SCREEN.read_text(encoding="utf-8")
    block = []
    started = False
    for line in screen_text.splitlines():
        if line.startswith("|"):
            started = True
            block.append(line)
        elif started:
            break
    sh = [c.strip() for c in re.split(r"(?<!\\)\|", block[0].strip()[1:-1])]
    srows = [[c.strip() for c in re.split(r"(?<!\\)\|", b.strip()[1:-1])]
             for b in block[2:]]
    assert headers == sh
    assert rows == srows


def test_supplement_v9_counts_reconcile():
    full = SUPP.read_text(encoding="utf-8")
    tables = {t[0].split(". ", 1)[0].replace("Table ", ""): t
              for t in parse_md_tables(full)}
    d = json.loads(RESULTS.read_text(encoding="utf-8"))
    cohort = json.loads(COHORT.read_text(encoding="utf-8"))["counts"]
    r1f = json.loads(R1F.read_text(encoding="utf-8"))["sources"]
    s2r = {short: v["raw_source"] for short, v in r1f.items()}
    # S12.7 equals the cohort counts
    rows7 = tables["S12.7"][2]
    src = cohort["source"]
    for r in rows7:
        short = r[0]
        assert short in s2r
        name = s2r[short]
        assert r[1] == str(src["patient_counts"][name])
        assert r[2] == str(src["image_counts"][name])
        assert r[3] == str(src["by_group"][name]["positive"])
        assert r[4] == str(src["by_group"][name]["retained_negative"])
        assert r[5] == str(src["by_group"][name]["removed_negative"])
        for i, g in ((6, "positive"), (7, "retained_negative"),
                     (8, "removed_negative")):
            assert r[i] == str(
                cohort["groups"]["by_group"][g]["source_image_counts"][name])
    assert len(rows7) == len(src["patient_counts"])
    assert [r[0] for r in rows7] == sorted(r1f)
    # S12.8b: band x group sums equal group totals
    rows_b = tables["S12.8b"][2]
    grps = ("positive", "retained_negative", "removed_negative")
    for gi, g in enumerate(grps, start=1):
        assert sum(int(r[gi]) for r in rows_b) == cohort["groups"]["by_group"][g]["patients"]
    # S12.8c: margins equal the source totals and the band totals
    rows_c = tables["S12.8c"][2]
    by_src = {}
    by_band = {}
    for r in rows_c:
        assert r[1] in s2r  # short hospital name only
        by_src.setdefault(r[1], {})
        by_band.setdefault(r[0], {})
        for gi, g in enumerate(grps, start=2):
            by_src[r[1]][g] = by_src[r[1]].get(g, 0) + int(r[gi])
            by_band[r[0]][g] = by_band[r[0]].get(g, 0) + int(r[gi])
    for raw, e in d["counts"]["by_source"].items():
        short = {v: k for k, v in s2r.items()}[raw]
        for g, key in (("positive", "n_positive_patients"),
                       ("retained_negative", "n_retained_negatives"),
                       ("removed_negative", "n_removed_negatives")):
            assert by_src[short][g] == e[key], (short, g)
    cb = d["counts"]["count_bands"]["by_band_group"]
    for band, e in cb.items():
        for g in grps:
            assert by_band[band][g] == e[g], (band, g)
    # S12.4b and S12.5a finite numbers with the expected shape
    assert [r[0] for r in tables["S12.4b"][2]] == [
        "Positive", "Retained negative", "Removed negative", "All patients"]
    assert [r[0] for r in tables["S12.5a"][2]] == [
        "Arm A", "Arm C", "Arm S", "Arm S-img"]


def test_s12_short_hospital_names_and_s12_9():
    import build_supplement_v9 as BS
    base = BASE_SUPP.read_text(encoding="utf-8")
    dev = DEVIATIONS.read_text(encoding="utf-8")
    modified, _ = BS.modify_base(base, dev)
    full = SUPP.read_text(encoding="utf-8")
    added = full[len(modified):]
    r1f = json.loads(R1F.read_text(encoding="utf-8"))
    short_names = sorted(r1f["sources"])
    raw_names = [v["raw_source"] for v in r1f["sources"].values()]
    assert len(short_names) == 5
    # no raw attribution string anywhere in the added S12 section
    for raw in raw_names:
        assert raw not in added, raw
    for token in ("Pascale Guitera", "Department of Dermatology",
                  "ViDIR Group"):
        assert token not in added, token
    for short in short_names:
        assert short in added, short
    tables = {t[0].split(". ", 1)[0].replace("Table ", ""): t
              for t in parse_md_tables(full)}
    assert tables["S12.7"][1][0] == "Source"
    assert [r[0] for r in tables["S12.7"][2]] == short_names
    assert tables["S12.8c"][1][1] == "Source"
    assert {r[1] for r in tables["S12.8c"][2]} <= set(short_names)
    # S12.9a: 5 hospitals x 6 combinations, gaps with 95% CI, 3 decimals
    _, h9a, r9a = tables["S12.9a"]
    assert h9a == ["Source", "Encoder", "Pooling", "Arm A", "Arm S",
                   "Arm S-img", "Arm C", "S-img minus C"]
    assert len(r9a) == 30
    for i, hosp in enumerate(short_names):
        block = r9a[6 * i: 6 * (i + 1)]
        assert [r[0] for r in block] == [hosp] * 6
        assert [(r[1], r[2]) for r in block] == [
            ("DINOv2", "maximum"), ("DINOv2", "mean"), ("CLIP", "maximum"),
            ("CLIP", "mean"), ("ConvNeXt", "maximum"), ("ConvNeXt", "mean")]
        for r in block:
            for c in r[3:]:
                assert re.match(r"^\u2212?\d\.\d{3} \(\u2212?\d\.\d{3} "
                                r"to \u2212?\d\.\d{3}\)$", c), c
    # S12.9b: per hospital patients, pair shares and skipped draws
    _, h9b, r9b = tables["S12.9b"]
    assert h9b == ["Source", "Positive", "Retained negative",
                   "Removed negative",
                   "Share of same-source pairs, full cohort",
                   "Share of same-source pairs, biopsied cohort",
                   "Skipped bootstrap draws"]
    assert [r[0] for r in r9b] == short_names
    for r in r9b:
        h = r1f["sources"][r[0]]
        pc = h["patient_counts"]
        assert r[1] == str(pc["positive"])
        assert r[2] == str(pc["retained_negative"])
        assert r[3] == str(pc["removed_negative"])
        assert r[4] == U.fmt_float(h["pair_share"]["full"], 3)
        assert r[5] == U.fmt_float(h["pair_share"]["retained"], 3)
        assert r[6] == str(h["bootstrap"]["n_skipped"])
    # S12.9 values equal the source for every cell (check_doc covers all)
    check_doc(SUPP, SUPPS, expect_tables="Table S12.")
    src = json.loads(SUPPS.read_text(encoding="utf-8"))
    assert src["by_source_sha256"] == U.R1F_SHA256


def test_stage4_wording_fixes():
    import build_supplement_v9 as BS
    base = BASE_SUPP.read_text(encoding="utf-8")
    dev = DEVIATIONS.read_text(encoding="utf-8")
    modified, _ = BS.modify_base(base, dev)
    full = SUPP.read_text(encoding="utf-8")
    added = full[len(modified):]
    tables = {t[0].split(". ", 1)[0].replace("Table ", ""): t
              for t in parse_md_tables(full)}
    simg = ("also approximately matched on images from negative patients")
    # item 1: Arm S-img wording in S12 intro and S12.9a note
    intro = [ln for ln in added.splitlines() if ln.startswith("Tables S12.1")][0]
    assert f"Arm S-img: as S, {simg}" in intro
    s129a_note = [ln for ln in added.splitlines()
                  if ln.startswith("Gaps within each source:")][0]
    assert f"Arm S-img: as S, {simg}" in s129a_note
    assert "matched on number of images" not in added
    # item 2: S12.5a header
    assert "Images from negative patients" in tables["S12.5a"][1]
    assert "Negative images" not in tables["S12.5a"][1]
    # item 3: S12.5b description
    note_5b = ("Each patient's score was compared with the Arm A cut-off "
               "estimated for that patient's outer fold and model "
               "combination. Sensitivity and specificity were calculated "
               "within each partition and averaged over partitions. The last "
               "column is the mean of the fold-specific cut-offs.")
    assert note_5b in added
    # item 4: S12.9b pair-share definition
    note_9b = ("For each cohort, a source's pair share is its number of "
               "positive-negative patient pairs divided by the sum of those "
               "pair counts across the five sources.")
    assert note_9b in added
    # item 5: 'source' for the measured grouping; attribution sentence once
    attrib = ("Each patient was assigned the most frequent attribution of "
              "their images in the archive; a source can cover more than "
              "one clinic.")
    assert added.count(attrib) == 1
    # 'source' is the grouping word; the proper name "Hospital Clínic de
    # Barcelona" is a short source name and is masked before the check
    r1f_short = json.loads(R1F.read_text(encoding="utf-8"))["sources"]
    masked = added
    for short in r1f_short:
        masked = masked.replace(short, " ")
    assert "hospital" not in masked.lower()
    for tid in ("S12.7", "S12.8c", "S12.9a", "S12.9b"):
        assert tables[tid][1][0] == "Source" or tables[tid][1][1] == "Source", tid
    assert "contributing source" in tables["S12.9a"][0]
    assert "contributing source" in tables["S12.9b"][0]
    for tid in ("S12.7", "S12.8c", "S12.9a", "S12.9b"):
        title = tables[tid][0]
        assert "source" in title, (tid, title)


def test_s12_10_chosen_penalties():
    import build_supplement_v9 as BS
    base = BASE_SUPP.read_text(encoding="utf-8")
    dev = DEVIATIONS.read_text(encoding="utf-8")
    modified, _ = BS.modify_base(base, dev)
    full = SUPP.read_text(encoding="utf-8")
    added = full[len(modified):]
    pen = json.loads(R1G.read_text(encoding="utf-8"))
    tables = {t[0].split(". ", 1)[0].replace("Table ", ""): t
              for t in parse_md_tables(full)}
    heading, headers, rows = tables["S12.10"]
    assert heading == "Table S12.10. ISIC 2020 replication: chosen penalties"
    assert headers == [
        "Encoder", "Pooling", "Arm", "Fits",
        "Fits at the smallest penalty", "Fits at the largest penalty",
        "Most frequent penalty",
        "Partitions (or partition-draw pairs) in which folds chose more than "
        "one penalty"]
    assert len(rows) == 24
    arm_labels = ["Arm A", "Arm S", "Arm S-img", "Arm C"]
    arm_keys = ["A", "S", "Simg", "C"]
    bb_key = {"DINOv2": "dinov2", "CLIP": "clip", "ConvNeXt": "convnext"}
    pl_key = {"maximum": "max", "mean": "mean"}
    i = 0
    for cid in U.CELLS:
        bb, pl = cid.split("__")
        for arm_label, arm in zip(arm_labels, arm_keys):
            r = rows[i]
            node = pen["penalties"][bb][pl][arm]
            assert r[0] == U.BB_NAME[bb] and r[1] == U.POOL_LABEL[pl]
            assert r[2] == arm_label
            assert r[3] == str(node["n_fits"])
            assert r[4] == str(node["smallest_count"]) == "0"
            assert r[5] == str(node["largest_count"]) == "0"
            mode = sorted(node["distribution"].items(),
                          key=lambda kv: (-kv[1], float(kv[0])))[0][0]
            assert r[6] == mode, (cid, arm, r[6], mode)
            mk = ("partition_draw_pairs_with_more_than_one_penalty"
                  if arm in ("S", "Simg")
                  else "partitions_with_more_than_one_penalty")
            assert r[7] == str(node[mk])
            i += 1
    # mixed count at most the denominator (10 partitions or 100 pairs)
    for r in rows:
        assert int(r[7]) <= (100 if r[2] in ("Arm S", "Arm S-img") else 10)
    # note: primary Arm A and Arm C single vs mixed gaps, 3 decimals
    split = pen["primary_gap_split"]
    assert split["A"]["cell"] == "dinov2__max"
    assert split["C"]["cell"] == "dinov2__max"
    a, c = split["A"], split["C"]
    exp = {
        "a_single": U.fmt_float(a["mean_gap_single_penalty_partitions"], 3),
        "a_mixed": U.fmt_float(a["mean_gap_mixed_penalty_partitions"], 3),
        "c_single": U.fmt_float(c["mean_gap_single_penalty_partitions"], 3),
        "c_mixed": U.fmt_float(c["mean_gap_mixed_penalty_partitions"], 3),
    }
    assert (exp["a_single"], exp["a_mixed"], exp["c_single"],
            exp["c_mixed"]) == ("0.073", "0.074", "\u22120.076",
                                "\u22120.062"), exp
    note = [ln for ln in added.splitlines()
            if ln.startswith("Fits are the outer-fold fits")][0]
    assert f"Arm A {exp['a_single']} in " \
           f"{a['n_partitions_single_penalty']} single-penalty partitions " \
           f"and {exp['a_mixed']} in " \
           f"{a['n_partitions_mixed_penalties']} mixed-penalty" in note
    assert f"Arm C {exp['c_single']} in " \
           f"{c['n_partitions_single_penalty']} single-penalty partition " \
           f"and {exp['c_mixed']} in " \
           f"{c['n_partitions_mixed_penalties']} mixed-penalty" in note
    assert "No fit chose the smallest or the largest penalty" in note
    assert "Tables S12.1 to S12.10 report" in added
    src = json.loads(SUPPS.read_text(encoding="utf-8"))
    assert src["penalties_sha256"] == U.R1G_SHA256


def test_supplement_v9_prose_tokens_and_wording():
    import build_supplement_v9 as BS
    base = BASE_SUPP.read_text(encoding="utf-8")
    dev = DEVIATIONS.read_text(encoding="utf-8")
    modified, _ = BS.modify_base(base, dev)
    full = SUPP.read_text(encoding="utf-8")
    assert full.startswith(modified)
    added = full[len(modified):]
    assert "SYNTHETIC" not in added
    allowed = allowed_tokens()
    for line in prose_lines(added):
        line_c = re.sub(r"S12\.\d+[a-c]?", "S12", line)
        for tok in U.numeric_tokens(line_c):
            assert tok.replace(",", "") in allowed, (tok, line)
    bad = ["runs/", "scripts/", "paper0/", ".json", ".md", "sha256:",
           "p0-", "p0_", "r1b", "r1c", "r1d", "r1a", "fix6", "fix5",
           "worker", "coordinator"] + READER_BANNED
    for s in bad:
        assert s not in added, f"forbidden string in supplement addition: {s!r}"
    for pat in [r"(?i)\bPAT[_ -]?\d", r"(?i)\bIMG[_ -]?\d", r"\bA\d{5,}\b"]:
        m = re.search(pat, added)
        assert not m, m.group(0)
    us = [r"\banalyz", r"\bcolor", r"\bcenter", r"\brandomiz", r"\bsummariz",
          r"\borganiz", r"\blabeled", r"\bmodeling", r"\bbehavior",
          r"\bfavor", r"\bprogram\b", r"\bneighbor", r"\bnormaliz",
          r"\bminimiz", r"\bmaximiz", r"\bcharacteriz", r"\bcategoriz"]
    # institution names (source attributions) are quoted verbatim, so mask
    # them before the British-spelling scan
    d = json.loads(RESULTS.read_text(encoding="utf-8"))
    scan_text = added
    for name in d["counts"]["by_source"]:
        scan_text = scan_text.replace(name, " ")
    for pat in us:
        m = re.search(pat, scan_text, flags=re.I)
        assert not m, f"non-British spelling: {m.group(0)}"
    # biopsied-patient definition present
    assert "at least one biopsied image" in added


def test_draws_number_taken_from_file(tmp_path):
    import build_supplement_v9
    d = json.loads(RESULTS.read_text(encoding="utf-8"))
    d["n_draws"] = 7
    d["bootstrap"]["n_boot"] = 1234
    res = tmp_path / "r1_results.json"
    res.write_text(json.dumps(d), encoding="utf-8")
    out = tmp_path / "out"
    build_supplement_v9.build(str(res), out)
    full = (out / "supplement_v9.md").read_text(encoding="utf-8")
    modified, _ = build_supplement_v9.modify_base(
        BASE_SUPP.read_text(encoding="utf-8"),
        DEVIATIONS.read_text(encoding="utf-8"))
    added = full[len(modified):]
    assert "Draws per partition: 7." in added
    assert "1234 draws" in added
    assert "5000" not in added
    check_doc(out / "supplement_v9.md", out / "supplement_v9_sources.json",
              expect_tables="Table S12.")


# --------------------------------------------------------------------------- #
# Figure 4
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def figman():
    return json.loads(FIGMAN.read_text(encoding="utf-8"))


def test_fig4_files_and_manifest(figman):
    from PIL import Image
    assert figman["task"] == "p0-r1d"
    figs = figman["figures"]
    assert set(figs) == {"fig4"}
    f = figs["fig4"]
    for kind in ("pdf", "png"):
        p = MEDCV / f["files"][kind]["path"]
        assert p.is_file()
        raw = p.read_bytes()
        assert len(raw) == f["files"][kind]["bytes"] > 0
        assert hashlib.sha256(raw).hexdigest() == f["files"][kind]["sha256"]
    png = MEDCV / f["files"]["png"]["path"]
    im = Image.open(png)
    dpi = im.info.get("dpi", (0, 0))
    assert abs(dpi[0] - 300) < 2 and abs(dpi[1] - 300) < 2, dpi
    width_mm = im.size[0] / 300.0 * 25.4
    assert 160 <= width_mm <= 175, width_mm
    pdf = (MEDCV / f["files"]["pdf"]["path"]).read_bytes()
    for bad in (b"runs/", b"scripts/", b"b3-fold", b"cx-11", b"sha256",
                b"Figure", b"p0-r1", b"fix6", b"Paper 0", b"PROTOCOL",
                b"RESEARCH ONLY", b"SYNTHETIC"):
        assert bad not in pdf, bad
    for v in figman["plotted_values"]:
        p = MEDCV / v["file"]
        assert p.is_file()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == v["sha256"]
        val = U.jget(json.loads(p.read_text(encoding="utf-8")), v["key"])
        assert float(val) == float(v["value"]), (v["label"], val, v["value"])
    pad_vals = [v for v in figman["plotted_values"]
                if v["label"].startswith("fig4.pad.")]
    assert len(pad_vals) == 6 * 3 * 3
    assert all(v["file"] == U.F6A_PATH for v in pad_vals)
    isic_vals = [v for v in figman["plotted_values"]
                 if v["label"].startswith("fig4.isic.")]
    assert len(isic_vals) == 6 * 4 * 3
    assert all(v["file"] == U.REAL_RESULTS for v in isic_vals)
    assert figman["source_files"]


def test_fig4_text_and_design(figman):
    f = figman["figures"]["fig4"]
    txt = " || ".join(f["text"])
    for bad in ("Figure 1", "Figure 2", "Figure 3", "Figure 4", "Figure S",
                "b3-fold", "cx-11", "cx11", "runs/", "scripts/", "sha256",
                "RESEARCH ONLY", "NEVER SHIPPED", "NON-COMMERCIAL",
                "PROTOCOL-R1", "EXPLORATORY", "DEV DATA", "p0-split",
                "\u0394_", "Delta_select", "p0-r1", "fix6", "dinov2ref",
                "Paper 0", "DINOv2-B/14 reference", "CLIP ViT-B/16",
                "ConvNeXt-Base", "like-for-like", "size-matched",
                "Cbio", "SYNTHETIC"):
        assert bad not in txt, bad
    assert not re.search(r"(?<!\\)\bDelta_", txt)
    assert not re.search(r"(?m)^\s*Figure\s+\d", txt)
    assert not re.search(r"(?<![A-Za-z0-9_])-(?=\d)", txt)
    for need in ("A  PAD-UFES-20", "B  ISIC 2020",
                 "Arm A: trained on everyone",
                 "Arm S: same number of negative patients as C, drawn from "
                 "everyone",
                 "Arm S-img: as S, also approximately matched on images from "
                 "negative patients",
                 "Arm C: trained on biopsied images only",
                 "DINOv2, maximum", "DINOv2, mean", "CLIP, maximum",
                 "CLIP, mean", "ConvNeXt, maximum", "ConvNeXt, mean",
                 "Gap in AUROC (95% CI)"):
        assert need in txt, need
    lc = f["layout_check"]
    assert lc["ok"] is True and lc["violations"] == []
    assert lc["n_markers"] == 6 * 4 + 6 * 3
    assert lc["n_tick_labels"] > 0 and lc["base_ok"] is True
    cap = CAPTION.read_text(encoding="utf-8")
    assert hashlib.sha256(cap.encode("utf-8")).hexdigest() == \
        figman["captions"]["sha256"]
    assert "Figure 4" in cap
    for bad in ("runs/", "scripts/", ".json", "sha256", "b3-fold", "cx-11",
                "p0-", "fix6", "dinov2ref", "worker", "internal",
                "like-for-like", "size-matched", "Paper 0", "all cells",
                "SYNTHETIC", "PROTOCOL-R1", "RESEARCH ONLY"):
        assert bad not in cap, bad
    for need in ("Arm A", "Arm S", "Arm S-img", "Arm C", "PAD-UFES-20",
                 "ISIC 2020", "DINOv2", "CLIP", "ConvNeXt",
                 "ISIC 2020 replication", "at least one biopsied image",
                 "approximately matched on images from negative patients"):
        assert need in cap, need
    assert "matched on number of images" not in cap
    assert "matched on number of images" not in txt
    body = [ln for ln in cap.splitlines()
            if ln.strip() and not ln.startswith("#")]
    words = len(" ".join(body).split())
    assert 75 <= words <= 110, words


def test_fig4_arm_colours_match_fig2(figman):
    import matplotlib.pyplot as plt
    import build_fig4 as B
    B.PLOT_VALUES.clear()
    isic_rows = B.isic_data(U.REAL_RESULTS)
    pad_rows = B.pad_data(U.F6A_PATH)
    fig, ax_pad, ax_isic = B.figure(isic_rows, pad_rows, False)

    def marker_colours(ax):
        out = []
        for l in ax.lines:
            mk = l.get_marker()
            if mk not in (None, "None", "", " ", "_", "|") and \
                    l.get_markersize() > 0:
                out.append(l.get_color())
        return out
    ci = marker_colours(ax_isic)
    cp = marker_colours(ax_pad)
    plt.close(fig)
    assert ci.count(B.BLUE) == 6 and ci.count(B.GREEN) == 6
    assert ci.count(B.VERMILLION) == 6 and ci.count(B.ORANGE) == 6
    assert cp.count(B.BLUE) == 6 and cp.count(B.GREEN) == 6
    assert cp.count(B.VERMILLION) == 6 and cp.count(B.ORANGE) == 0
    assert len(ci) == 24 and len(cp) == 18


def test_fig4_layout_check_rerun_and_x_range(tmp_path):
    import matplotlib.pyplot as plt
    import build_fig4 as B
    B.PLOT_VALUES.clear()
    isic_rows = B.isic_data(U.REAL_RESULTS)
    pad_rows = B.pad_data(U.F6A_PATH)
    fig, ax_pad, ax_isic = B.figure(isic_rows, pad_rows, False)
    assert ax_pad.get_xlim() == ax_isic.get_xlim()
    vals = [r["arms"][a]["ci"][i] for r in isic_rows
            for a in ("A", "S", "Simg", "C") for i in (0, 1)]
    vals += [r["arms"][a]["ci"][i] for r in pad_rows
             for a in ("A", "S", "C") for i in (0, 1)]
    x0, x1 = ax_pad.get_xlim()
    assert x0 <= min(vals) and x1 >= max(vals)
    assert x1 - x0 <= (max(vals) - min(vals)) + 0.2
    assert min(vals) < 0  # real ISIC gaps include negative intervals
    locs = [round(t, 6) for t in ax_pad.get_xticks()]
    steps = {round(b - a, 6) for a, b in zip(locs, locs[1:])}
    assert steps == {0.05}, steps
    plt.close(fig)
    fig, _, _ = B.figure(isic_rows, pad_rows, False)
    meta = B.save_fig(fig, tmp_path, "fig4_rerun", "Gap in AUROC")
    lc = meta["layout_check"]
    assert lc["ok"] is True and lc["violations"] == []
    assert lc["n_markers"] == 42 and lc["n_tick_labels"] > 0
    for kind in ("pdf", "png"):
        assert Path(meta["files"][kind]["path"]).is_file()


def test_extended_layout_check_catches_tick_overlap():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    import build_fig4 as B
    B.PLOT_VALUES.clear()
    isic_rows = B.isic_data(U.REAL_RESULTS)
    pad_rows = B.pad_data(U.F6A_PATH)
    fig, ax_pad, _ = B.figure(isic_rows, pad_rows, False)
    ax_pad.xaxis.set_major_locator(MultipleLocator(0.005))
    rep = B.extended_layout_report(fig)
    plt.close(fig)
    assert rep["ok"] is False
    kinds = {v["kind"] for v in rep["violations"]}
    assert "tick_over_tick" in kinds, kinds
