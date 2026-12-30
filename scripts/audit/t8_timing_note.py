#!/usr/bin/env python3
"""t8_timing_note.py -- extract the B3 PhoneSkin timing discrepancy note (Mac local, zero compute).

EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE

Reads the read-only master review report runs/reports/master-b3-phoneskin.md, records its
sha256, extracts verbatim item 2's timing-defect sentence(s) and item 9's GPU booking sentence,
and writes runs/paper0/audit/t8/timing_note.json. No network, no dataset, no Kaggle or Colab call.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"

TIMING_TIMES_ANCHOR = "file mtime 18:00:40Z; mirror start 18:09:46Z; first scoring 19:49:07Z"
FROZEN_UTC_TOKEN = "frozen_utc"
JSON_FROZEN_UTC_VALUE = "18:10:00Z"
REMEDY_DO_NOT_EDIT = "do not edit the frozen file"
REMEDY_CORRECT_PROSE = "correct in prose"
COMPUTE_ANCHOR_TOKENS = ("publish guard", "honestly booked")

SEARCHED_ANCHORS = [
    TIMING_TIMES_ANCHOR,
    FROZEN_UTC_TOKEN,
    JSON_FROZEN_UTC_VALUE,
    REMEDY_DO_NOT_EDIT,
    REMEDY_CORRECT_PROSE,
    *COMPUTE_ANCHOR_TOKENS,
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sentence_start(text: str, pos: int) -> int:
    cut = 0
    for sep in ("\n", ". "):
        k = text.rfind(sep, 0, pos)
        if k != -1:
            cut = max(cut, k + len(sep))
    return cut


def _sentence_end(text: str, pos: int) -> int:
    m = re.search(r"\.(?=\s|$)", text[pos:])
    if m is None:
        return len(text)
    return pos + m.end()


def extract_timing_quote(text: str):
    """Return the contiguous item-2 quote covering the times anchor and frozen_utc defect."""
    a = text.find(TIMING_TIMES_ANCHOR)
    if a == -1:
        return None
    cand = [p for p in (text.find(FROZEN_UTC_TOKEN, a), text.find(JSON_FROZEN_UTC_VALUE, a)) if p != -1]
    if not cand:
        return None
    anchor_pos = min(cand)
    start = _sentence_start(text, a)
    end = _sentence_end(text, anchor_pos)
    quote = text[start:end].strip()
    if not quote or quote not in text:
        return None
    return quote


def extract_compute_quote(text: str):
    """Return item 9's GPU/booking sentence as a contiguous substring."""
    for line in text.splitlines():
        if all(tok in line for tok in COMPUTE_ANCHOR_TOKENS) and "KG-h" in line:
            body = re.sub(r"^\s*\d+\.\s+", "", line).strip()
            if body and body in text:
                return body
    return None


def _one(pattern: str, text: str):
    m = re.search(pattern, text)
    return m.group(1) if m else None


def build_timing_note(source_path: Path, source_label: str) -> dict:
    text = Path(source_path).read_text(encoding="utf-8")
    digest = sha256_file(Path(source_path))

    timing_quote = extract_timing_quote(text)
    compute_quote = extract_compute_quote(text)

    related = {
        "frozen_file_mtime": None,
        "mirror_start": None,
        "first_scoring": None,
        "json_frozen_utc": None,
    }
    if timing_quote is not None:
        related["frozen_file_mtime"] = _one(r"file mtime (\d{2}:\d{2}:\d{2}Z)", timing_quote)
        related["mirror_start"] = _one(r"mirror start (\d{2}:\d{2}:\d{2}Z)", timing_quote)
        related["first_scoring"] = _one(r"first scoring (\d{2}:\d{2}:\d{2}Z)", timing_quote)
        related["json_frozen_utc"] = _one(
            r"frozen_utc[^0-9]{0,12}says\s+(\d{2}:\d{2}:\d{2}Z)", timing_quote
        )

    remedy_do_not_edit = REMEDY_DO_NOT_EDIT in text
    remedy_correct_prose = REMEDY_CORRECT_PROSE in text

    all_times = all(related[k] is not None for k in related)
    found = bool(
        timing_quote is not None
        and all_times
        and remedy_do_not_edit
        and remedy_correct_prose
    )

    if found:
        statement = (
            "Timing discrepancy confirmed in runs/reports/master-b3-phoneskin.md item 2: "
            "JSON frozen_utc 18:10:00Z post-dates the frozen-file mtime 18:00:40Z and the "
            "mirror start 18:09:46Z (first scoring 19:49:07Z); the report says the frozen "
            "file must not be edited and is corrected in prose. Item 9 records 1.7017 KG-h "
            "(v1 1.0136 failed at publish guard + v2 0.6881) with the cap raise recorded after "
            "the runs. No existing file was edited; compute 0.000 CPU-h (Mac-local zero booking "
            "row; no Kaggle or Colab call)."
        )
    else:
        statement = (
            "Expected timing anchors were not all found in the source report; found=false. "
            "No quote is reported or invented. No existing file was edited; compute 0.000 CPU-h "
            "(Mac-local zero booking row; no Kaggle or Colab call)."
        )

    return {
        "banner": BANNER,
        "stamp": BANNER,
        "found": found,
        "source_file": source_label,
        "source_sha256": digest,
        "source_item": 2,
        "item_numbers": {"timing_discrepancy": 2, "compute_booking": 9},
        "verbatim_quote": timing_quote if found else None,
        "related_times_utc": related,
        "compute_overrun_quote": compute_quote if found else None,
        "compute_overrun_quote_found": compute_quote is not None,
        "searched_anchors": SEARCHED_ANCHORS,
        "remedy_do_not_edit_frozen_file": remedy_do_not_edit,
        "remedy_correct_in_prose": remedy_correct_prose,
        "compute_cpu_h": 0.0,
        "statement": statement,
    }


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default=str(root / "runs/reports/master-b3-phoneskin.md"))
    ap.add_argument("--source-label", default="runs/reports/master-b3-phoneskin.md")
    ap.add_argument("--out", default=str(root / "runs/paper0/audit/t8/timing_note.json"))
    ap.add_argument("--print-json", action="store_true")
    args = ap.parse_args(argv)

    note = build_timing_note(Path(args.source), args.source_label)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(note, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.print_json:
        print(json.dumps(note, indent=2, ensure_ascii=False))
    return 0 if note["found"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
