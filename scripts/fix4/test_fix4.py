#!/usr/bin/env python3
"""Tests for Paper 0 fix4 publication outputs.

Mac only, aggregate JSON only; no dataset, image, label or per-patient row is
read. Token-shaped literals are built at runtime by concatenation.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import figures_publication as F  # noqa: E402
import fix4_common as C  # noqa: E402
import publish_tables as P  # noqa: E402

OUT = MEDCV / "runs" / "paper0" / "fix4"
FIG_KEYS = ("fig1", "fig2", "fig3", "fig4")
EXPECTED_TRACES = {"fig1": 26, "fig2": 24, "fig3": 36, "fig4": 136}
ARM_METRIC_COLS = (
    "auroc", "sensitivity", "achieved_specificity", "calibration_slope",
    "calibration_intercept", "auprc", "auprc_prevalence_baseline",
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resolve(path_str):
    p = Path(path_str)
    return p if p.is_absolute() else MEDCV / p


def _table_rows(text):
    rows = []
    for line in text.splitlines():
        if line.startswith("|") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells and cells[0] in ("backbone",):
                continue
            rows.append(cells)
    return rows


def _numbers_in_cell(cell):
    return re.findall(r"[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?", cell)


def test_publication_figures_and_captions():
    manifest = json.loads((OUT / "figures_manifest.json").read_text())
    assert manifest["publication_figures"] is True
    assert manifest["exploratory_banner_in_figures"] is False
    assert manifest["task"] == "p0-fix4"
    for k, v in manifest["checks"].items():
        if isinstance(v, bool):
            assert v is True, k
    assert manifest["checks"]["n_trace_values"] == EXPECTED_TRACES
    assert manifest["checks"][
        "b3_fold_labelled_seen_before_protocol_freeze"
    ] == "seen before protocol freeze"
    assert manifest["checks"][
        "cx11_labelled_seen_before_protocol_freeze"
    ] == "seen before protocol freeze"
    assert set(manifest["outputs"]) == set(FIG_KEYS)

    captions = (OUT / "figures" / "CAPTIONS.md").read_text()
    assert "pre-specified analysis" in captions
    assert "frozen protocol v1.0" in captions
    assert C.PROTOCOL_SHA256 in captions
    assert "seen before protocol freeze" in captions
    assert "seen before the protocol" not in captions
    assert "EXPLORATORY" not in captions
    for key in FIG_KEYS:
        entry = manifest["outputs"][key]
        pdf = _resolve(entry["files"]["pdf"]["path"])
        png = _resolve(entry["files"]["png"]["path"])
        assert pdf.is_file() and png.is_file()
        assert _sha(pdf) == entry["files"]["pdf"]["sha256"]
        assert _sha(png) == entry["files"]["png"]["sha256"]
        assert entry["files"]["pdf"]["path"] in captions
        assert entry["files"]["pdf"]["sha256"] in captions
        assert entry["files"]["png"]["sha256"] in captions
        raw = pdf.read_bytes()
        assert raw.startswith(b"%PDF")
        assert b"/Subtype /Image" not in raw
        assert b"EXPLORATORY" not in raw
        assert b"DEV DATA" not in raw
        assert b"seen before protocol freeze" in raw
        assert b"seen before the protocol" not in raw
        assert b"SEEN, excluded" not in raw
        assert b"seen-pipeline" not in raw
        assert C.PROTOCOL_BANNER.encode() in raw
        assert C.STAMP.encode() in raw
        if shutil.which("pdftotext"):
            txt = subprocess.run(["pdftotext", str(pdf), "-"], text=True,
                                 capture_output=True, timeout=30)
            assert txt.returncode == 0
            assert "EXPLORATORY" not in txt.stdout
            assert "DEV DATA" not in txt.stdout
            assert C.PROTOCOL_BANNER in txt.stdout
            assert C.STAMP in txt.stdout
            assert "seen before protocol freeze" in txt.stdout
            assert "seen before the protocol" not in txt.stdout
            assert "SEEN, excluded" not in txt.stdout
            assert "seen-pipeline" not in txt.stdout
        from PIL import Image
        with Image.open(png) as im:
            assert im.size[0] >= 2000 and im.size[1] >= 1500
            dpi = im.info.get("dpi")
            assert dpi is not None
            assert abs(float(dpi[0]) - 300.0) < 0.5
            assert abs(float(dpi[1]) - 300.0) < 0.5
        for t in entry["trace"]:
            assert t["source_path"] in captions
            assert t["source_sha256"] in captions

    # Source files listed in captions exist and their sha256 matches.
    caps_sources = {}
    for line in captions.splitlines():
        if "| `" in line and "sha256" not in line:
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 4 and parts[2].startswith("`") \
                    and parts[2].endswith("`"):
                path = parts[2].strip("`")
                sha = parts[3].strip("`")
                if len(sha) == 64:
                    caps_sources[path] = sha
    for key in ("fig1", "fig2", "fig3"):
        for t in manifest["outputs"][key]["trace"]:
            assert caps_sources.get(t["source_path"]) == t["source_sha256"]
    for path, sha in caps_sources.items():
        p = _resolve(path)
        assert p.is_file(), path
        assert _sha(p) == sha, path

    # fix1-t10 and fix3 outputs are untouched.
    for sub in ("fix1-t10", "fix3"):
        prev = json.loads(
            (MEDCV / "runs/paper0" / sub / "figures_manifest.json").read_text())
        for key in ("fig1", "fig2", "fig3"):
            for kind in ("pdf", "png"):
                rec = prev["outputs"][key]["files"][kind]
                p = _resolve(rec["path"])
                assert _sha(p) == rec["sha256"], rec["path"]
        pdf = _resolve(prev["outputs"]["fig1"]["files"]["pdf"]["path"])
        if sub == "fix1-t10":
            assert b"EXPLORATORY" in pdf.read_bytes()
        else:
            assert b"EXPLORATORY" not in pdf.read_bytes()


def test_fig1_overlaps_fixed_and_wording_consistent():
    import matplotlib
    assert matplotlib.get_backend().lower() == "agg"
    pins = F.T10.load_pins(None)
    data, _ = F.T10.load_verified_inputs(str(MEDCV / "runs/paper0"), pins)
    fig_data = F.T10.build_figure_data(data)
    p = fig_data["fig1"]["payload"]
    fig = F.draw_fig1(p, "Figure 1 test")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    header = [t for t in fig.texts
              if t.get_text().startswith("Primary: DINOv2-B/14")]
    assert len(header) == 1
    hb = header[0].get_window_extent(renderer)
    for ax in fig.axes:
        tb = ax.title.get_window_extent(renderer)
        overlap = not (hb.x1 <= tb.x0 or tb.x1 <= hb.x0
                       or hb.y1 <= tb.y0 or tb.y1 <= hb.y0)
        assert not overlap, "header overlaps panel title"
    for t in fig.texts:
        if "seen before protocol freeze" in t.get_text():
            pass
    # Seen annotation must not overlap any point-value label in panel 2.
    ax2 = fig.axes[1]
    seen = [t for t in ax2.texts
            if "seen before protocol freeze" in t.get_text()]
    assert len(seen) == 1
    sb = seen[0].get_window_extent(renderer)
    point_labels = [t for t in ax2.texts
                    if re.fullmatch(r"\d\.\d{3}", t.get_text())]
    assert len(point_labels) == 10
    for t in point_labels:
        tb = t.get_window_extent(renderer)
        overlap = not (sb.x1 <= tb.x0 or tb.x1 <= sb.x0
                       or sb.y1 <= tb.y0 or tb.y1 <= sb.y0)
        assert not overlap, "seen annotation overlaps %s" % t.get_text()
    fig.set_size_inches(13.5, 8.4)
    import matplotlib.pyplot as plt
    plt.close(fig)


def _parse_arm_table(text):
    rows = []
    for cells in _table_rows(text):
        if len(cells) != 12:
            continue
        rows.append(cells)
    return rows


def test_arm_metrics_pub_full_precision():
    path = OUT / "arm_metrics_pub.md"
    text = path.read_text()
    assert "EXPLORATORY" not in text and "DEV DATA" not in text
    assert C.PROTOCOL_BANNER in text
    assert "frozen protocol v1.0" in text
    src_md = MEDCV / "runs/paper0/fix3/arm_metrics.md"
    src_json = MEDCV / "runs/paper0/fix3/arm_metrics.json"
    assert _sha(src_md) in text
    assert _sha(src_json) in text
    arm = json.loads(src_json.read_text())
    cells = {(c["backbone"], c["pooling"], c["arm"]): c
             for c in arm["cells"]}
    rows = _parse_arm_table(text)
    assert len(rows) == 32
    seen = set()
    n_numbers = 0
    for cells_md in rows:
        bb, pooling, arm_name, labels = cells_md[:4]
        key = (bb, pooling, arm_name)
        assert key in cells and key not in seen
        seen.add(key)
        cell = cells[key]
        assert labels == "; ".join(cell["labels"])
        assert cells_md[11] == "S:%s__%s" % (bb, pooling)
        for col_idx, metric in enumerate(ARM_METRIC_COLS, start=4):
            nums = _numbers_in_cell(cells_md[col_idx])
            assert len(nums) == 3
            m = cell["metrics"][metric]
            for token, source in zip(
                    nums, (m["mean"], m["min"], m["max"])):
                assert float(token) == source, (key, metric, token, source)
                n_numbers += 1
    assert len(seen) == 32
    assert n_numbers == 32 * 3 * len(ARM_METRIC_COLS) == 672
    # Same values as the fix3 markdown table, rounded as fix3 displays them.
    assert arm["protocol_sha256"] == C.PROTOCOL_SHA256


def test_mechanism_pub_header_and_full_precision():
    path = OUT / "mechanism_by_diagnosis_pub.md"
    text = path.read_text()
    assert "EXPLORATORY" not in text and "DEV DATA" not in text
    assert C.PROTOCOL_BANNER in text
    assert "frozen protocol v1.0" in text
    src_md = MEDCV / "runs/paper0/fix2/tables.md"
    src_json = MEDCV / "runs/paper0/fix2/tables.json"
    assert _sha(src_md) in text
    assert _sha(src_json) in text
    assert ("AUROC contrast = AUC(positives vs removed) − "
            "AUC(positives vs retained). A positive value means the removed "
            "negatives are easier to separate from the positives.") in text
    assert ("Mean-score contrast = mean score(removed) − "
            "mean score(retained). A negative value means the removed "
            "negatives score lower.") in text
    tables = json.loads(src_json.read_text())
    src_rows = {(r["backbone"], r["pooling"], r["diagnosis"]): r
                for r in
                tables["mechanism_by_negative_diagnosis"]["rows"]}
    rows = [c for c in _table_rows(text) if len(c) == 13]
    assert len(rows) == 24
    seen = set()
    n_numbers = 0
    for cm in rows:
        bb, pooling, diag, labels = cm[:4]
        key = (bb, pooling, diag)
        assert key in src_rows and key not in seen
        seen.add(key)
        r = src_rows[key]
        assert labels == ", ".join(r["labels"])
        assert cm[4] == str(int(r["n_removed"]["value"]))
        assert cm[5] == str(int(r["n_retained"]["value"]))
        assert float(cm[4]) == r["n_removed"]["value"]
        assert float(cm[5]) == r["n_retained"]["value"]
        n_numbers += 2
        for col_idx, (json_key, _hdr) in enumerate(P.MECH_COLS, start=6):
            nums = _numbers_in_cell(cm[col_idx])
            assert len(nums) == 1
            source = r[json_key]["value"]
            assert float(nums[0]) == source, (key, json_key, nums[0], source)
            n_numbers += 1
        assert cm[12] == "`%s`" % r["registry_key"]
    assert len(seen) == 24
    assert n_numbers == 24 * (2 + len(P.MECH_COLS)) == 192


def test_token_scan_report():
    path = OUT / "token_scan.json"
    assert path.is_file()
    rep = json.loads(path.read_text())
    assert rep["task"] == "p0-fix4"
    assert rep["token_files_opened"] is False
    assert rep["credential_hits"] == 0
    assert rep["hits"] == []
    assert rep["files_scanned"] > 0
