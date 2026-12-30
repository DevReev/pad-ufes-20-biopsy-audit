#!/usr/bin/env python3
"""Tests for Paper 0 fix5b clean publication figures and checks.

Mac only, aggregate JSON only; no dataset, image, label or per-patient row is
read. Every number in the result files is checked against its source JSON at
full precision, and the plotted arrays are checked bitwise against fix4.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import figures_clean as FC  # noqa: E402
import check_figures as CF  # noqa: E402

T10 = FC.T10
OUT = MEDCV / "runs" / "paper0" / "fix5b"
FIGDIR = OUT / "figures"
MANIFEST = OUT / "figures_manifest.json"
FIX4_MANIFEST = MEDCV / "runs" / "paper0" / "fix4" / "figures_manifest.json"
FIG_KEYS = ("fig1", "fig2", "fig3", "fig4")
BACKBONE_TASK = {
    "dinov2ref": "fix1-t3",
    "clip": "fix1-t4",
    "convnext": "fix1-t5",
    "dinov2cx11": "fix1-t6",
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sign(value):
    if value > 0:
        return "+"
    if value < 0:
        return "-"
    return "0"


@pytest.fixture(scope="module")
def manifest():
    return _read(MANIFEST)


@pytest.fixture(scope="module")
def fix4_manifest():
    return _read(FIX4_MANIFEST)


@pytest.fixture(scope="module")
def payloads():
    return FC.load_payloads(str(MEDCV / "runs" / "paper0"))["payloads"]


def test_manifest_headers_and_checks(manifest):
    assert manifest["header"] == FC.LABEL_HEADER
    assert manifest["task"] == "p0-fix5b"
    assert manifest["publication_figures"] is True
    assert manifest["internal_banner_in_figures"] is False
    for k, v in manifest["checks"].items():
        if isinstance(v, bool):
            assert v is True, k
    assert manifest["checks"]["n_trace_values"] == {
        "fig1": 26, "fig2": 24, "fig3": 36, "fig4": 136}
    assert manifest["fix4_equivalence"]["all_equal"] is True
    assert manifest["checks"]["data_identical_to_fix4"] is True
    raw = MANIFEST.read_text(encoding="utf-8")
    for bad in ("NON-COMMERCIAL", "NEVER SHIPPED", "EXPLORATORY",
                "DEV DATA", "pre-specified", "RESEARCH ONLY"):
        assert bad not in raw
    for key in ("check_report.json", "token_scan.json"):
        obj = _read(OUT / key)
        assert obj["header"] == FC.LABEL_HEADER


def test_figure_files_and_metadata(manifest):
    assert set(manifest["outputs"]) == set(FIG_KEYS)
    for key in FIG_KEYS:
        e = manifest["outputs"][key]
        assert e["stem"] == FC.FIGURE_STEMS[key]
        for kind in ("pdf", "png"):
            rec = e["files"][kind]
            p = (MEDCV / rec["path"])
            assert p.is_file()
            assert p.stat().st_size == rec["bytes"]
            assert _sha(p) == rec["sha256"]
        pdf = MEDCV / e["files"]["pdf"]["path"]
        png = MEDCV / e["files"]["png"]["path"]
        raw = pdf.read_bytes()
        assert raw.startswith(b"%PDF")
        assert b"/Subtype /Image" not in raw
        for bad in ("NON-COMMERCIAL", "NEVER SHIPPED", "EXPLORATORY",
                    "DEV DATA", "RESEARCH ONLY", "pre-specified"):
            assert bad.encode() not in raw
        proc = subprocess.run(["pdftotext", str(pdf), "-"], text=True,
                              capture_output=True, timeout=60)
        assert proc.returncode == 0
        txt = proc.stdout
        for bad in ("NON-COMMERCIAL", "NEVER SHIPPED", "EXPLORATORY",
                    "DEV DATA", "RESEARCH ONLY", "pre-specified"):
            assert bad not in txt and bad not in txt.upper()
        from PIL import Image
        with Image.open(png) as im:
            assert im.size[0] >= 2000 and im.size[1] >= 1500
            dpi = im.info.get("dpi")
            assert dpi is not None
            assert abs(float(dpi[0]) - 300.0) < 0.5
            assert abs(float(dpi[1]) - 300.0) < 0.5


def test_captions_and_token_scan(manifest):
    cap = MEDCV / manifest["captions"]["path"]
    assert _sha(cap) == manifest["captions"]["sha256"]
    text = cap.read_text(encoding="utf-8")
    for bad in ("NON-COMMERCIAL", "NEVER SHIPPED", "EXPLORATORY",
                "DEV DATA", "pre-specified", "RESEARCH ONLY"):
        assert bad not in text and bad not in text.upper()
    for key in FIG_KEYS:
        e = manifest["outputs"][key]
        assert e["stem"] in text
        assert e["files"]["pdf"]["path"] in text
        assert e["files"]["pdf"]["sha256"] in text
        assert e["files"]["png"]["path"] in text
        assert e["files"]["png"]["sha256"] in text
    assert "n = 1,373" in text and "n = 783" in text
    assert "seed 20261220" in text and "5,000 draws" in text
    assert "95% percentile interval" in text
    assert "seen before protocol freeze" in text
    ts = _read(OUT / "token_scan.json")
    assert ts["task"] == "p0-fix5b"
    assert ts["token_files_opened"] is False
    assert ts["credential_hits"] == 0 and ts["hits"] == []
    assert ts["files_scanned"] > 0


def test_fix1_figures_full_precision(manifest):
    p = manifest["plotted"]
    # Figure 1
    f1 = p["fig1"]
    src = _read(MEDCV / "runs/paper0/fix1-t3/out/"
                "protocol_bootstrap__dinov2ref__max.json")
    for est in T10.DELTA_ESTIMANDS:
        node = src["estimands"][est]
        assert f1["estimands"][est]["point"] == node["point"]
        assert f1["estimands"][est]["ci"] == list(node["ci"])
    b3 = _read(MEDCV / "runs/paper0/fix1-t3/out/"
               "dinov2ref__b3-fold__max.json")
    n_non_seen_pos = 0
    for q in f1["partitions"]:
        if q["salt"] == "b3-fold":
            assert q["is_seen"] is True
            assert q["point"] == b3["primary_delta_select"]["point"]
        else:
            assert q["is_seen"] is False
            assert q["point"] == src["estimands"]["delta_select"][
                "per_partition_point"][q["salt"]]
            if q["point"] > 0:
                n_non_seen_pos += 1
    assert f1["sign_pos_10"] == n_non_seen_pos
    for pooling in T10.POOLINGS:
        n_pos = 0
        for bb in T10.PROTOCOL_BACKBONES:
            s = _read(MEDCV / "runs/paper0" / BACKBONE_TASK[bb] / "out" /
                      ("protocol_bootstrap__%s__%s.json" % (bb, pooling)))
            pt = s["estimands"]["delta_select"]["point"]
            rec = f1["three_backbone"][pooling]["signs"][bb]
            assert rec["point"] == pt
            assert rec["sign"] == _sign(pt)
            if pt > 0:
                n_pos += 1
        assert f1["three_backbone"][pooling]["n_pos"] == n_pos

    # Figure 2
    f2 = p["fig2"]
    for row in f2["rows"]:
        s = _read(MEDCV / "runs/paper0" / BACKBONE_TASK[row["backbone"]] /
                  "out" / ("protocol_bootstrap__%s__%s.json"
                           % (row["backbone"], row["pooling"])))
        node = s["estimands"]["delta_select"]
        assert row["point"] == node["point"]
        assert row["ci"] == list(node["ci"])
        assert row["supplementary"] == (
            row["backbone"] == T10.SUPPLEMENTARY_BACKBONE)
        assert row["label"] == T10.BACKBONE_LABELS[row["backbone"]]
    for pooling in T10.POOLINGS:
        sgn = f2["signs"][pooling]["signs"]
        n_pos = 0
        for bb in T10.PROTOCOL_BACKBONES:
            rec = [r for r in f2["rows"]
                   if r["backbone"] == bb and r["pooling"] == pooling][0]
            assert sgn[bb] == _sign(rec["point"])
            if rec["point"] > 0:
                n_pos += 1
        assert f2["signs"][pooling]["n_pos"] == n_pos

    # Figure 3
    f3 = p["fig3"]
    assert len(f3["cells"]) == 36
    seen = set()
    for c in f3["cells"]:
        cell_path = (MEDCV / "runs/paper0/fix1-t7/out/cells" /
                     ("%s.json" % c["cell_id"]))
        obj = _read(cell_path)
        assert c["delta_select"] == obj["primary_delta_select"]["point"]
        assert c["analysis"] == obj["analysis"]
        assert c["backbone"] == obj["backbone"]
        assert int(c["threshold"]) == int(obj["threshold"])
        assert c["pooling"] == obj["pooling"]
        key = (c["analysis"], c["backbone"], c["threshold"], c["pooling"])
        assert key not in seen
        seen.add(key)
    assert len(seen) == 36


def test_fix4_mechanism_full_precision(manifest):
    p = manifest["plotted"]["fig4"]
    tables = _read(MEDCV / "runs/paper0/fix2/tables.json")
    rows = {(r["backbone"], r["pooling"]): r
            for r in tables["mechanism"]["rows"]}
    assert len(p["rows"]) == 8
    for r in p["rows"]:
        s = rows[(r["backbone"], r["pooling"])]
        assert r["backbone_label"] == T10.BACKBONE_LABELS[r["backbone"]]
        assert r["supplementary"] == (
            r["backbone"] == T10.SUPPLEMENTARY_BACKBONE)
        for side, field in (("removed", "auc_pos_vs_removed_neg"),
                            ("retained", "auc_pos_vs_retained_neg")):
            for stat, suffix in (("mean", "_mean"), ("min", "_min"),
                                 ("max", "_max")):
                assert r[side][stat] == s[field + suffix]["value"]
        assert r["contrast"] == s["auc_difference_mean_per_split"]["value"]
        assert r["delta_select"] == s["delta_select_mean"]["value"]
        assert r["fraction_removed"] == s["fraction_removed_590_of_730"][
            "value"]
        assert r["n_positives"] == int(s["n_positives"]["value"])
        assert r["n_removed_negatives"] == int(
            s["n_removed_negatives"]["value"])
        assert r["n_retained_negatives"] == int(
            s["n_retained_negatives"]["value"])

    dx_rows = {(r["backbone"], r["pooling"], r["diagnosis"]): r
               for r in tables["mechanism_by_negative_diagnosis"]["rows"]}
    assert len(p["by_diagnosis"]) == 24
    for r in p["by_diagnosis"]:
        s = dx_rows[(r["backbone"], r["pooling"], r["diagnosis"])]
        assert r["backbone_label"] == T10.BACKBONE_LABELS[r["backbone"]]
        assert r["supplementary"] == (
            r["backbone"] == T10.SUPPLEMENTARY_BACKBONE)
        assert r["auc_pos_vs_removed"] == s["auc_pos_vs_removed_mean"][
            "value"]
        assert r["auc_pos_vs_retained"] == s["auc_pos_vs_retained_mean"][
            "value"]
        assert r["contrast"] == s["auc_contrast_mean_per_split"]["value"]
        assert r["n_removed"] == int(s["n_removed"]["value"])
        assert r["n_retained"] == int(s["n_retained"]["value"])


def test_traces_match_fix4_and_sources(manifest):
    ok, rep = CF._equivalence_checks(manifest)
    assert ok, rep
    for key in FIG_KEYS:
        assert rep["figures"][key]["trace_equal_fix4"] is True
        assert rep["figures"][key]["derived_equal_fix4"] is True
        assert rep["source_trace"][key][
            "trace_values_match_source_json"] is True
        assert rep["source_trace"][key][
            "derived_counts_and_sources_match"] is True
    # Explicitly compare every fix4 trace item with our plotted trace item.
    fix4 = _read(FIX4_MANIFEST)
    for key in FIG_KEYS:
        a = {(t["label"], t["json_path"]): t
             for t in fix4["outputs"][key]["trace"]}
        b = {(t["label"], t["json_path"]): t
             for t in manifest["outputs"][key]["trace"]}
        assert set(a) == set(b)
        for k in a:
            assert a[k]["value"] == b[k]["value"]
            assert a[k]["source_path"] == b[k]["source_path"]
            assert a[k]["source_sha256"] == b[k]["source_sha256"]


def test_text_pdf_and_overlap_checks(manifest, payloads):
    figs = {k: FC.DRAWERS[k](payloads[k]) for k in FIG_KEYS}
    try:
        ok, rep, _ = CF._text_checks(figs)
        assert ok, rep
        for key in FIG_KEYS:
            assert rep[key]["forbidden_hits"] == []
            assert rep[key]["text_overlaps"] == []
            assert rep[key]["text_outside_canvas"] == []
            assert rep[key]["extra_internal_hits"] == []
        ok, rep = CF._geometry_checks(figs, payloads)
        assert ok, rep
        for key in FIG_KEYS:
            assert rep[key]  # non-empty geometry report
        assert rep["fig1"]["fig1A"]["overlaps"] == []
        assert rep["fig1"]["fig1B_texts"]["overlaps"] == []
        assert rep["fig1"]["fig1B_legend"]["overlaps"] == []
        assert rep["fig2"]["fig2"]["overlaps"] == []
        assert rep["fig3"]["panel0_legend"]["overlaps"] == []
        assert rep["fig3"]["panel1"]["n_markers"] == 18
        assert rep["fig4"]["fig4A_legend_vs_data"]["overlaps"] == []
        assert rep["fig4"]["fig4B_legend_vs_markers"]["overlaps"] == []
    finally:
        for f in figs.values():
            plt.close(f)
    ok, prep = CF._pdf_checks(manifest)
    assert ok, prep
    for key in FIG_KEYS:
        assert prep[key]["forbidden_hits"] == []
        assert prep[key]["extra_internal_hits"] == []
    assert prep["fig1"]["has_seen_before_protocol_freeze"] is True
    assert prep["fig2"]["has_seen_before_protocol_freeze"] is True
    assert prep["fig4"]["has_seen_before_protocol_freeze"] is True
    assert prep["fig3"]["has_seen_before_protocol_freeze"] is False


def test_check_report_and_contact_sheet(manifest):
    rep = _read(OUT / "check_report.json")
    assert rep["all_pass"] is True
    assert all(rep["checks"].values())
    assert rep["forbidden_strings_checked"] == list(CF.FORBIDDEN)
    contact = rep["contact_sheet"]
    p = MEDCV / contact["path"]
    assert p.is_file()
    assert p.stat().st_size == contact["bytes"]
    assert _sha(p) == contact["sha256"]
    assert contact["panels"] == list(FIG_KEYS)
    from PIL import Image
    with Image.open(p) as im:
        assert im.size == (contact["width"], contact["height"])
