#!/usr/bin/env python3
"""Tests for figures_publication.py (Paper 0 fix3 publication figures).

Mac only, aggregate JSON only; no dataset, image, label or per-patient row
is read. Token-shaped literals are built at runtime by concatenation.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
SCRIPT = HERE / "figures_publication.py"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import figures_publication as F  # noqa: E402
import fix3_common as C  # noqa: E402

FIG_KEYS = ("fig1", "fig2", "fig3", "fig4")
EXPECTED_TRACES = 26, 24, 36, 136


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resolve(path_str):
    p = Path(path_str)
    return p if p.is_absolute() else MEDCV / p


def run_cli(args):
    return subprocess.run([sys.executable, str(SCRIPT)] + list(args),
                          capture_output=True, text=True, timeout=180)


def test_publication_outputs_banner_absent_and_captions():
    out = MEDCV / "runs" / "paper0" / "fix3"
    manifest = json.loads((out / "figures_manifest.json").read_text())
    assert manifest["publication_figures"] is True
    assert manifest["exploratory_banner_in_figures"] is False
    for k, v in manifest["checks"].items():
        if isinstance(v, bool):
            assert v is True, k
    assert manifest["checks"]["n_trace_values"] == {
        "fig1": EXPECTED_TRACES[0], "fig2": EXPECTED_TRACES[1],
        "fig3": EXPECTED_TRACES[2], "fig4": EXPECTED_TRACES[3],
    }
    assert set(manifest["outputs"]) == set(FIG_KEYS)

    captions = (out / "figures" / "CAPTIONS.md").read_text()
    assert "pre-specified analysis" in captions
    assert "frozen protocol v1.0" in captions
    assert C.PROTOCOL_SHA256 in captions
    assert "seen before the protocol" in captions
    assert "b3-fold" in captions
    assert "dinov2cx11" in captions and ("cx-11" in captions)
    assert "EXPLORATORY" not in captions

    for key in FIG_KEYS:
        entry = manifest["outputs"][key]
        pdf = _resolve(entry["files"]["pdf"]["path"])
        png = _resolve(entry["files"]["png"]["path"])
        assert pdf.is_file() and png.is_file()
        assert _sha(pdf) == entry["files"]["pdf"]["sha256"]
        assert _sha(png) == entry["files"]["png"]["sha256"]
        raw = pdf.read_bytes()
        assert raw.startswith(b"%PDF")
        assert b"/Subtype /Image" not in raw  # vector only
        assert b"EXPLORATORY" not in raw
        assert b"DEV DATA" not in raw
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
            assert "seen before the protocol" in txt.stdout
        from PIL import Image
        with Image.open(png) as im:
            assert im.size[0] >= 2000 and im.size[1] >= 1500
            dpi = im.info.get("dpi")
            assert dpi is not None
            assert abs(float(dpi[0]) - 300.0) < 0.5
            assert abs(float(dpi[1]) - 300.0) < 0.5
        # Every plotted value has its source path + sha256 in CAPTIONS.md.
        missing = []
        for t in entry["trace"]:
            if t["source_path"] not in captions:
                missing.append(("path", t["label"]))
            if t["source_sha256"] not in captions:
                missing.append(("sha", t["label"]))
        assert not missing, missing[:5]

    # Captions list existing source files whose sha256 matches.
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
    for key in ("fig1", "fig4"):
        for path, sha in list(caps_sources.items()):
            p = _resolve(path)
            assert p.is_file(), path
            assert _sha(p) == sha, path

    # Internal fix1-t10 figures are unchanged (sha matches their manifest
    # and they still carry the internal EXPLORATORY banner).
    t10_manifest = json.loads(
        (MEDCV / "runs/paper0/fix1-t10/figures_manifest.json").read_text())
    for key in ("fig1", "fig2", "fig3"):
        for kind in ("pdf", "png"):
            rec = t10_manifest["outputs"][key]["files"][kind]
            p = _resolve(rec["path"])
            assert _sha(p) == rec["sha256"], rec["path"]
        pdf = _resolve(t10_manifest["outputs"][key]["files"]["pdf"]["path"])
        assert b"EXPLORATORY" in pdf.read_bytes()


def test_mechanism_verified_and_fails_closed_on_tampering(tmp_path):
    pins = F.T10.load_pins(None)
    data, _records = F.T10.load_verified_inputs(
        str(MEDCV / "runs" / "paper0"), pins)
    mech = F.load_fix2_mechanism(
        MEDCV / "runs/paper0/fix2/tables.json", data["grid"])
    assert len(mech["rows"]) == 8
    assert len(mech["by_diagnosis"]) == 24
    assert len(mech["checked_source_files"]) == 80
    for r in mech["rows"]:
        assert r["removed"]["min"] <= r["removed"]["mean"] <= r["removed"]["max"]
        assert r["retained"]["min"] <= r["retained"]["mean"] \
            <= r["retained"]["max"]

    raw = json.loads((MEDCV / "runs/paper0/fix2/tables.json").read_text())
    bad = json.loads(json.dumps(raw))
    bad["mechanism"]["rows"][0]["auc_pos_vs_removed_neg_mean"]["value"] += 0.01
    bad_p = tmp_path / "bad_tables.json"
    bad_p.write_text(json.dumps(bad, indent=2, sort_keys=True) + "\n")
    with pytest.raises(F.Fix3Error):
        F.load_fix2_mechanism(bad_p, data["grid"])

    bad_banner = json.loads(json.dumps(raw))
    bad_banner["banner"] = "something else"
    bad_banner_p = tmp_path / "bad_banner.json"
    bad_banner_p.write_text(json.dumps(bad_banner, indent=2, sort_keys=True)
                            + "\n")
    with pytest.raises(F.Fix3Error):
        F.load_fix2_mechanism(bad_banner_p, data["grid"])


def test_publication_footer_and_metadata_have_no_internal_banner():
    meta = F.publication_pdf_metadata("Title", "creator")
    for val in meta.values():
        assert "EXPLORATORY" not in str(val)
        assert "DEV DATA" not in str(val)
    import matplotlib.pyplot as plt
    fig = plt.figure()
    F.publication_footer(fig)
    texts = [t.get_text() for t in fig.texts]
    joined = " ".join(texts)
    assert "EXPLORATORY" not in joined
    assert "DEV DATA" not in joined
    assert "seen before the protocol" in joined
    assert C.PROTOCOL_BANNER in joined
    assert C.STAMP in joined
    plt.close(fig)


def test_rerun_into_tmp_dir(tmp_path):
    out = tmp_path / "fix3"
    manifest = F.run(str(MEDCV / "runs" / "paper0"), str(out))
    assert manifest["publication_figures"] is True
    for key in FIG_KEYS:
        for kind in ("pdf", "png"):
            p = Path(manifest["outputs"][key]["files"][kind]["path"])
            assert p.is_file()
            assert _sha(p) == manifest["outputs"][key]["files"][kind]["sha256"]
    assert (out / "figures" / "CAPTIONS.md").is_file()
    assert (out / "figures_manifest.json").is_file()
    assert (out / "inputs_manifest.json").is_file()
    assert (out / "NOTES.md").is_file()


def test_token_scan_zero_and_detects_fake_token(tmp_path):
    out = tmp_path / "scan"
    out.mkdir()
    res = run_cli(["--token-scan", "--out-dir", str(out)])
    assert res.returncode == 0, res.stderr
    rep = json.loads((out / "token_scan.json").read_text())
    assert rep["credential_hits"] == 0
    assert rep["token_files_opened"] is False
    assert rep["files_scanned"] >= 1

    fake = "".join(["h", "f", "_"]) + "A" * 24
    (out / "fake_note.txt").write_text("value: " + fake + "\n")
    res2 = run_cli(["--token-scan", "--out-dir", str(out)])
    assert res2.returncode == 1
    rep2 = json.loads((out / "token_scan.json").read_text())
    assert rep2["credential_hits"] == 1
