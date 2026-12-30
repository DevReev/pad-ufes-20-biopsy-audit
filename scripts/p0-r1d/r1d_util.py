#!/usr/bin/env python3
"""r1d_util.py -- shared helpers for Paper 0 p0-r1d (ISIC 2020 replication
tables, Figure 4 and supplement v9).

Reads aggregate JSON / markdown sources only; no labels, features, images,
metadata rows or per-patient rows. Rounding, true minus signs, source
provenance and the ledger format follow `scripts/paper0/p0-fix6c/`
(reused by import).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

MEDCV = Path(__file__).resolve().parents[3]
OUT_DIR = MEDCV / "runs" / "paper0" / "p0-r1d"
SYNTH_DIR = OUT_DIR / "synthetic"

_FIX6C = MEDCV / "scripts" / "paper0" / "p0-fix6c"
if str(_FIX6C) not in sys.path:
    sys.path.insert(0, str(_FIX6C))
import sources_util as F6U  # noqa: E402

from sources_util import (  # noqa: E402
    S, Source, jget, fmt_float, fmt_int, numeric_tokens, sha256_bytes,
    sha256_file,
)

MINUS = "\u2212"
HEADER = ("REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before "
          "scoring; not registered)")
STAMP = "RESEARCH ONLY - NON-COMMERCIAL"
SYNTH_BANNER = "SYNTHETIC DATA - NOT A RESULT"

# Stage-1 (synthetic) locations kept for reference; stage 2 uses the real files
DEFAULT_RESULTS = "runs/paper0/p0-r1d/synthetic/r1_results.json"
DEFAULT_OUTDIR = SYNTH_DIR
# Stage 2 (real) inputs and output directory
REAL_RESULTS = "runs/paper0/p0-r1b/out/r1_results.json"
REAL_RESULTS_SHA256 = (
    "a24243b7fd1047cbafb7f0f551ea74dfe43299e0af380adb1c93c0e4bc5efe69")
COHORT_COUNTS = "runs/paper0/p0-r1a/out/cohort_counts.json"
R1F_BY_SOURCE = "runs/paper0/p0-r1f/out/r1_by_source.json"
R1F_SHA256 = (
    "75659e21abe2a0566d50b2d1413395fb847e537db51bae589f4b1ec7f3e7e694")
R1G_PENALTIES = "runs/paper0/p0-r1g/out/r1_penalties.json"
R1G_SHA256 = (
    "75aa16c5ee2ca0f8e95313404387d5859789dda446b14c7b9bb1f2670d028cee")
OUT2_DIR = OUT_DIR / "out"
F6A_PATH = "runs/paper0/p0-fix6a/out/fix6a_results.json"
BASE_SUPPLEMENT = "runs/paper0/p0-fix6c/supplement.md"
DEVIATIONS = "paper0/DEVIATIONS.md"
SCREEN_SOURCE = "runs/tasks/p0-r1d-screen.md"


def bootstrap_draws(data: dict) -> int:
    """Bootstrap draw count from the results file (n_boot or n_draws)."""
    b = data.get("bootstrap", {})
    for k in ("n_draws", "n_boot"):
        if k in b:
            return int(b[k])
    raise KeyError("bootstrap draw count not found")


def band_list(data: dict) -> list[str]:
    """Count bands present in the by-band counts, in the file's band order."""
    cb = data["counts"]["count_bands"]
    order = cb.get("band_order") or sorted(cb["by_band_group"])
    return [b for b in order if b in cb["by_band_group"]]

BB_ORDER = ["dinov2", "clip", "convnext"]
POOLINGS = ["max", "mean"]
CELLS = [f"{bb}__{pl}" for bb in BB_ORDER for pl in POOLINGS]
BB_NAME = {"dinov2": "DINOv2", "clip": "CLIP", "convnext": "ConvNeXt"}
POOL_LABEL = {"max": "maximum", "mean": "mean"}


def cell_parts(cid: str) -> tuple[str, str]:
    bb, pl = cid.split("__")
    return bb, pl


def cell_label(cid: str) -> tuple[str, str]:
    bb, pl = cell_parts(cid)
    return BB_NAME[bb], POOL_LABEL[pl]


def synth_line(synthetic: bool) -> str:
    """Stage 1 watermark line. Provenance stamps live in the JSON only."""
    if synthetic:
        return f"*{SYNTH_BANNER} (stage 1 build on synthetic values).*"
    return ""


# --------------------------------------------------------------------------- #
# Cell specs (ledger entries; same shape as p0-fix6c)
# --------------------------------------------------------------------------- #
def _ref(source: Source, key: str, group, value) -> dict:
    return {"file": source.relpath, "key": key, "sha256": source.sha256,
            "value": value, "group": group}


def c_lit(display: str) -> dict:
    return {"display": str(display), "kind": "literal", "sources": []}


def c_label(source: Source, key: str, display: str | None = None,
            group=None) -> dict:
    """Text label taken from a source JSON string (e.g. a short hospital
    name); checks the value is a string and carries provenance."""
    v = jget(source.json(), key)
    if not isinstance(v, str):
        raise ValueError(f"label source {source.relpath}:{key} is {type(v)}")
    return {"display": v if display is None else str(display),
            "kind": "label", "nd": None,
            "sources": [_ref(source, key, group, v)]}


def c_int(source: Source, key: str, group=None) -> dict:
    v = jget(source.json(), key)
    iv = int(v)
    if iv != v:
        raise ValueError(f"not an integer: {v!r} at {key}")
    return {"display": fmt_int(iv), "kind": "int", "nd": None,
            "sources": [_ref(source, key, group, v)]}


def c_num(source: Source, key: str, nd: int = 3, group=None) -> dict:
    v = jget(source.json(), key)
    return {"display": fmt_float(v, nd), "kind": "num", "nd": nd,
            "sources": [_ref(source, key, group, v)]}


def c_triple(source: Source, point_key: str, lo_key: str, hi_key: str,
             nd: int = 3, group=None) -> dict:
    """Display 'x (lo to hi)': point and interval from three JSON keys."""
    p = jget(source.json(), point_key)
    lo = jget(source.json(), lo_key)
    hi = jget(source.json(), hi_key)
    disp = (f"{fmt_float(p, nd)} ({fmt_float(lo, nd)} to "
            f"{fmt_float(hi, nd)})")
    return {"display": disp, "kind": "triple", "nd": nd,
            "sources": [_ref(source, k, group, v) for k, v in
                        ((point_key, p), (lo_key, lo), (hi_key, hi))]}


def c_text(source: Source, key: str, group=None) -> dict:
    v = jget(source.json(), key)
    if not isinstance(v, str):
        raise ValueError(f"text source {source.relpath}:{key} is {type(v)}")
    return {"display": v, "kind": "text",
            "sources": [_ref(source, key, group, v)]}


def c_src_text(display: str, source: Source, sub: str | None = None,
               group=None) -> dict:
    return {"display": display, "kind": "src_text", "sub": sub,
            "sources": [_ref(source, "", group, None)]}


def c_combine2(a: dict, b: dict, formula: str = "a_minus_b",
               nd: int = 3) -> dict:
    """Difference/sum of two numeric specs (kind num) displayed at nd."""
    va = a["sources"][0]["value"]
    vb = b["sources"][0]["value"]
    v = va - vb if formula == "a_minus_b" else va + vb
    return {"display": fmt_float(v, nd), "kind": "combine", "formula": formula,
            "nd": nd, "parts": [a, b], "sources": []}


# --------------------------------------------------------------------------- #
# Markdown document with a provenance ledger
# --------------------------------------------------------------------------- #
class TableDoc:
    """Markdown document plus an ordered ledger of table-cell provenance."""

    def __init__(self):
        self.lines: list[str] = []
        self.ledger: list[dict] = []
        self.tables: list[dict] = []
        self.stats = {"tables": 0, "rows": 0, "cells": 0, "numeric_cells": 0}

    def title(self, text: str, level: int = 1):
        self.lines += ["#" * level + " " + text, ""]

    def h(self, text: str):
        self.lines += [f"## {text}", ""]

    def p(self, text: str):
        self.lines += [text, ""]

    def raw(self, line: str):
        self.lines.append(line)

    @staticmethod
    def esc(s) -> str:
        return str(s).replace("|", "\\|").replace("\n", " ").strip()

    def table(self, table_id: str, title: str, headers: list[str],
              rows: list[list[dict]], status: str | None = None,
              note: str | None = None, row_labels: list[str] | None = None,
              heading: str = "### Table {id}. {title}"):
        self.stats["tables"] += 1
        if heading:
            self.lines += ["", heading.format(id=table_id, title=title), ""]
        if status:
            self.lines += [f"*{status}*", ""]
        if note:
            self.lines += [note, ""]
        self.lines.append("| " + " | ".join(self.esc(h) for h in headers) + " |")
        self.lines.append("|" + "---|" * len(headers))
        for ri, row in enumerate(rows):
            if len(row) != len(headers):
                raise ValueError(f"{table_id} row {ri}: {len(row)} cells for "
                                 f"{len(headers)} headers")
            row_label = row_labels[ri] if row_labels else str(ri)
            out = []
            for ci, spec in enumerate(row):
                if not isinstance(spec, dict) or "display" not in spec \
                        or "kind" not in spec:
                    raise TypeError(f"{table_id} r{ri}c{ci}: not a cell spec")
                disp = self.esc(spec["display"])
                entry = {"table": table_id, "row": row_label,
                         "col": headers[ci], "display": disp}
                for k, v in spec.items():
                    if k != "display":
                        entry[k] = v
                self.ledger.append(entry)
                self.stats["cells"] += 1
                if entry["kind"] in ("int", "sum", "num", "triple",
                                     "combine", "mode"):
                    self.stats["numeric_cells"] += 1
                out.append(disp)
            self.lines.append("| " + " | ".join(out) + " |")
            self.stats["rows"] += 1
        self.lines.append("")
        self.tables.append({"table": table_id, "title": title,
                            "status": status, "n_rows": len(rows),
                            "headers": list(headers)})

    def text(self) -> str:
        return "\n".join(self.lines).rstrip() + "\n"

    def groups(self) -> dict:
        """Collapse ledger entries into table cell groups (as p0-fix6c)."""
        def refs_of(spec):
            out = list(spec.get("sources", []))
            for part in spec.get("parts", []):
                out.extend(refs_of(part))
            return out

        groups: dict[tuple, dict] = {}
        for e in self.ledger:
            refs = refs_of(e)
            if not refs:
                continue
            for r in refs:
                gname = r.get("group") or e["table"]
                key = (e["table"], gname)
                g = groups.setdefault(key, {
                    "table": e["table"], "group": gname,
                    "files": {}, "keys": {}, "n_values": 0})
                g["files"][r["file"]] = r["sha256"]
                if r["key"]:
                    g["keys"].setdefault(e["col"], r["key"])
            first = refs[0]
            g = groups[(e["table"], first.get("group") or e["table"])]
            g["n_values"] += 1
        out: dict[str, list] = {}
        for (tid, _), g in groups.items():
            out.setdefault(tid, []).append({
                "group": g["group"],
                "files": [{"path": p, "sha256": h}
                          for p, h in sorted(g["files"].items())],
                "keys": g["keys"],
                "n_values": g["n_values"],
            })
        return out


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")


def rel(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(MEDCV))
    except ValueError:
        return str(p)
