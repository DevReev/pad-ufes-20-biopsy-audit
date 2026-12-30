#!/usr/bin/env python3
"""Synthetic-fixture tests for t8_timing_note.py (no real report, no network, no data)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t8_timing_note as mod

SYNTH_REPORT = """# Synthetic review

1. First item.
2. Freeze before data: file mtime 18:00:40Z; mirror start 18:09:46Z; first scoring 19:49:07Z. Defect (non-blocking): JSON `frozen_utc` says 18:10:00Z (after mirror push) — inaccurate; do not edit the frozen file; correct in prose. Synthetic tail.
3. Other item.
9. GPU 1.7017 KG-h (v1 1.0136 failed at publish guard + v2 0.6881); cap raise recorded after the runs (process note, honestly booked).
"""

TIMING_QUOTE = (
    "Freeze before data: file mtime 18:00:40Z; mirror start 18:09:46Z; first scoring 19:49:07Z. "
    "Defect (non-blocking): JSON `frozen_utc` says 18:10:00Z (after mirror push) — inaccurate; "
    "do not edit the frozen file; correct in prose."
)

COMPUTE_QUOTE = (
    "GPU 1.7017 KG-h (v1 1.0136 failed at publish guard + v2 0.6881); "
    "cap raise recorded after the runs (process note, honestly booked)."
)

MISSING_TIMING_REPORT = """# Synthetic review

2. Freeze before data: file mtime 01:02:03Z; mirror start 01:02:04Z. Some other sentence. Synthetic tail.
9. GPU 0.5 KG-h (v1 failed at publish guard + v2 0.2); cap raise recorded after the runs (process note, honestly booked).
"""


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "synthetic_report.md"
    p.write_text(text, encoding="utf-8")
    return p


def test_sha256_file_matches_hashlib(tmp_path):
    p = _write(tmp_path, SYNTH_REPORT)
    expected = hashlib.sha256(SYNTH_REPORT.encode("utf-8")).hexdigest()
    assert mod.sha256_file(p) == expected


def test_found_quote_exact_and_all_times(tmp_path):
    p = _write(tmp_path, SYNTH_REPORT)
    note = mod.build_timing_note(p, "synthetic/report.md")

    assert note["found"] is True
    assert note["banner"] == "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
    assert note["stamp"] == note["banner"]
    assert note["source_file"] == "synthetic/report.md"
    assert note["source_sha256"] == hashlib.sha256(SYNTH_REPORT.encode("utf-8")).hexdigest()
    assert note["source_item"] == 2
    assert note["verbatim_quote"] == TIMING_QUOTE
    assert note["verbatim_quote"] in SYNTH_REPORT
    assert note["related_times_utc"] == {
        "frozen_file_mtime": "18:00:40Z",
        "mirror_start": "18:09:46Z",
        "first_scoring": "19:49:07Z",
        "json_frozen_utc": "18:10:00Z",
    }
    assert note["compute_overrun_quote"] == COMPUTE_QUOTE
    assert note["compute_overrun_quote"] in SYNTH_REPORT
    assert note["compute_overrun_quote_found"] is True
    assert note["compute_cpu_h"] == 0.0
    assert "No existing file was edited" in note["statement"]


def test_not_found_when_anchor_absent(tmp_path):
    p = _write(tmp_path, MISSING_TIMING_REPORT)
    note = mod.build_timing_note(p, "synthetic/missing.md")

    assert note["found"] is False
    assert note["verbatim_quote"] is None
    assert note["compute_overrun_quote"] is None
    assert "not all found" in note["statement"]
    assert note["related_times_utc"]["json_frozen_utc"] is None
    assert note["searched_anchors"]


def test_cli_writes_json(tmp_path):
    src = _write(tmp_path, SYNTH_REPORT)
    out = tmp_path / "out" / "timing_note.json"
    rc = mod.main(["--source", str(src), "--source-label", "synthetic/report.md", "--out", str(out)])
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["found"] is True
    assert data["verbatim_quote"] in SYNTH_REPORT
