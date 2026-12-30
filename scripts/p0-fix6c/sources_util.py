#!/usr/bin/env python3
"""sources_util.py -- shared helpers for Paper 0 p0-fix6c.

Aggregate JSON/markdown sources only; no labels, features, images or
per-patient rows are read. Every number placed in supplement.md is recorded
in a ledger entry carrying its source file, JSON key and sha256 so that
test_p0_fix6c.py can recompute it from the source file.
"""
from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

MEDCV = Path(__file__).resolve().parents[3]
OUT_DIR = MEDCV / "runs" / "paper0" / "p0-fix6c"
FIG_DIR = OUT_DIR / "figures"

LABEL_HEADER = (
    "POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; "
    "results seen; DEVIATIONS rows 7-8)"
)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path) -> str:
    p = Path(path)
    if not p.is_absolute():
        p = MEDCV / p
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Source:
    """One source file, cached, with its sha256."""

    def __init__(self, relpath: str):
        self.relpath = relpath
        self.abspath = MEDCV / relpath
        self.raw = self.abspath.read_bytes()
        self.sha256 = sha256_bytes(self.raw)
        self._json = None
        self._text = None

    @property
    def text(self) -> str:
        if self._text is None:
            self._text = self.raw.decode("utf-8")
        return self._text

    def json(self):
        if self._json is None:
            self._json = json.loads(self.text)
        return self._json


_SOURCES: dict[str, Source] = {}


def S(relpath: str) -> Source:
    if relpath not in _SOURCES:
        _SOURCES[relpath] = Source(relpath)
    return _SOURCES[relpath]


def jget(obj, path: str):
    """Resolve a dotted JSON path. List elements are addressed by integer part."""
    cur = obj
    if path == "":
        return cur
    for part in path.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        else:
            cur = cur[part]
    return cur


MINUS = "\u2212"  # true minus sign


def fmt_float(value, nd: int) -> str:
    """Round the full-precision value half-up (not half-even) and use a true
    minus sign for negative values."""
    d = Decimal(float(value)).quantize(Decimal(1).scaleb(-nd),
                                       rounding=ROUND_HALF_UP)
    if d == 0:
        d = abs(d)
    s = f"{d:.{nd}f}"
    return s.replace("-", MINUS)


def fmt_int(value) -> str:
    iv = int(value)
    if iv != value:
        raise ValueError(f"not an integer: {value!r}")
    return str(iv)


def _ref(source: Source, key: str, group, value) -> dict:
    return {
        "file": source.relpath,
        "key": key,
        "sha256": source.sha256,
        "value": value,
        "group": group,
    }


# --------------------------------------------------------------------------- #
# Cell spec builders (no ledger side effects; Doc.table records them)
# --------------------------------------------------------------------------- #
def c_int(source: Source, key: str, group=None) -> dict:
    v = jget(source.json(), key)
    return {"display": fmt_int(v), "kind": "int", "nd": None,
            "sources": [_ref(source, key, group, v)]}


def c_num(source: Source, key: str, nd: int = 3, group=None) -> dict:
    v = jget(source.json(), key)
    return {"display": fmt_float(v, nd), "kind": "num", "nd": nd,
            "sources": [_ref(source, key, group, v)]}


def c_gap(source: Source, key: str, group=None) -> dict:
    return c_num(source, key, nd=4, group=group)


def c_agg(pairs, op: str = "mean", nd: int = 3, group=None) -> dict:
    """pairs: list of (Source, key). op in mean/min/max/diff."""
    vals = [jget(s.json(), k) for s, k in pairs]
    if op == "mean":
        v = sum(vals) / len(vals)
    elif op == "min":
        v = min(vals)
    elif op == "max":
        v = max(vals)
    elif op == "diff":
        if len(vals) != 2:
            raise ValueError("diff needs exactly two sources")
        v = vals[0] - vals[1]
    else:
        raise ValueError(op)
    return {"display": fmt_float(v, nd), "kind": "agg", "op": op, "nd": nd,
            "sources": [_ref(s, k, group, rv)
                        for (s, k), rv in zip(pairs, vals)]}


def c_formula(a, b, formula: str = "a_minus_b", nd: int = 3, group=None) -> dict:
    """a, b are (Source, key) pairs."""
    va = jget(a[0].json(), a[1])
    vb = jget(b[0].json(), b[1])
    if formula == "a_minus_b":
        v = va - vb
    elif formula == "a_plus_b":
        v = va + vb
    else:
        raise ValueError(formula)
    return {"display": fmt_float(v, nd), "kind": "formula", "formula": formula,
            "nd": nd,
            "sources": [_ref(a[0], a[1], group, va), _ref(b[0], b[1], group, vb)]}


def c_text(source: Source, key: str, group=None) -> dict:
    v = jget(source.json(), key)
    if not isinstance(v, str):
        raise ValueError(f"text source {source.relpath}:{key} is {type(v)}")
    return {"display": v, "kind": "text",
            "sources": [_ref(source, key, group, v)]}


def c_summary(display: str, source: Source, evidence_tokens, group=None) -> dict:
    """Faithful short summary of source text. Test checks every evidence token
    and every numeric token of display occurs in the raw source file."""
    return {"display": display, "kind": "summary",
            "sources": [_ref(source, "", group, None)],
            "evidence": list(evidence_tokens)}


def c_src_text(display: str, sources, sub: str | None = None,
               group=None) -> dict:
    """Cell text taken from markdown source files. Test checks every numeric
    token of display occurs in one of the source files and, when given, that
    `sub` is a verbatim substring of one source text."""
    if isinstance(sources, Source):
        sources = [sources]
    return {"display": display, "kind": "src_text", "sub": sub,
            "sources": [_ref(s, "", group, None) for s in sources]}


def c_lit(display: str) -> dict:
    return {"display": display, "kind": "literal", "sources": []}


# --------------------------------------------------------------------------- #
# Document
# --------------------------------------------------------------------------- #
class Doc:
    """Markdown document plus an ordered provenance ledger for table cells."""

    def __init__(self):
        self.lines: list[str] = []
        self.ledger: list[dict] = []
        self.tables: list[dict] = []
        self.stats = {"tables": 0, "rows": 0, "cells": 0, "numeric_cells": 0}

    # ---- text -----------------------------------------------------------
    def h(self, text: str, level: int = 2):
        self.lines += ["", "#" * level + " " + text, ""]

    def p(self, text: str):
        self.lines += [text, ""]

    def raw(self, line: str):
        self.lines.append(line)

    # ---- cells ----------------------------------------------------------
    @staticmethod
    def esc(s) -> str:
        return str(s).replace("|", "\\|").replace("\n", " ").strip()

    # ---- table ----------------------------------------------------------
    def table(self, table_id: str, title: str, headers: list[str],
              rows: list[list[dict]], status: str | None = None,
              note: str | None = None, row_labels: list[str] | None = None):
        """rows: list of rows, each a list of cell dicts from the c_* helpers."""
        self.stats["tables"] += 1
        self.lines += ["", f"### Table {table_id}. {title}", ""]
        if status:
            self.lines.append(f"*{status}*")
            self.lines.append("")
        if note:
            self.lines.append(note)
            self.lines.append("")
        self.lines.append("| " + " | ".join(self.esc(h) for h in headers) + " |")
        self.lines.append("|" + "---|" * len(headers))
        for ri, row in enumerate(rows):
            if len(row) != len(headers):
                raise ValueError(
                    f"{table_id} row {ri}: {len(row)} cells for {len(headers)} headers")
            row_label = (row_labels[ri] if row_labels else str(ri))
            out = []
            for ci, spec in enumerate(row):
                if not isinstance(spec, dict) or "display" not in spec or "kind" not in spec:
                    raise TypeError(f"{table_id} r{ri}c{ci}: not a cell spec")
                disp = self.esc(spec["display"])
                entry = {
                    "table": table_id,
                    "row": row_label,
                    "col": headers[ci],
                    "display": disp,
                }
                for k, v in spec.items():
                    if k != "display":
                        entry[k] = v
                self.ledger.append(entry)
                self.stats["cells"] += 1
                if entry["kind"] in ("int", "num", "gap", "sci", "agg",
                                     "formula", "combine", "interval", "pct"):
                    self.stats["numeric_cells"] += 1
                out.append(disp)
            self.lines.append("| " + " | ".join(out) + " |")
            self.stats["rows"] += 1
        self.lines.append("")
        self.tables.append({"table": table_id, "title": title,
                            "status": status, "n_rows": len(rows),
                            "headers": list(headers)})

    # ---- export ---------------------------------------------------------
    def text(self) -> str:
        return "\n".join(self.lines).rstrip() + "\n"

    def groups(self) -> dict:
        """Collapse ledger entries into table cell groups:
        (table, group label) -> files/keys/sha256 and n_values."""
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


def numeric_tokens(text: str) -> list[str]:
    """Numeric tokens (optional sign, comma groups, decimals); digits embedded
    in alphabetic identifiers (S1, p0, T6, cx-11) are skipped."""
    pat = re.compile(r"(?<![A-Za-z0-9_])[-+\u2212]?\d[\d,]*(?:\.\d+)?")
    return [m.group(0) for m in pat.finditer(text)]


# --------------------------------------------------------------------------- #
# Extra builders and the spec evaluator (shared by build and test)
# --------------------------------------------------------------------------- #
def c_interval(lo_source: Source, lo_key: str, hi_source: Source, hi_key: str,
               nd: int = 3, group=None) -> dict:
    v1 = jget(lo_source.json(), lo_key)
    v2 = jget(hi_source.json(), hi_key)
    return {"display": f"{fmt_float(v1, nd)} to {fmt_float(v2, nd)}",
            "kind": "interval", "nd": nd,
            "sources": [_ref(lo_source, lo_key, group, v1),
                        _ref(hi_source, hi_key, group, v2)]}


def c_pct(n_source: Source, n_key: str, d_source: Source, d_key: str,
          nd: int = 3, group=None) -> dict:
    """Percentage = 100 * n / denominator computed from the counts, then
    rounded half-up at nd decimals."""
    n = jget(n_source.json(), n_key)
    d = jget(d_source.json(), d_key)
    v = 100.0 * float(n) / float(d)
    return {"display": fmt_float(v, nd), "kind": "pct", "nd": nd,
            "sources": [_ref(n_source, n_key, group, n),
                        _ref(d_source, d_key, group, d)]}


def c_sci(source: Source, key: str, group=None) -> dict:
    v = jget(source.json(), key)
    return {"display": f"{float(v):.1e}", "kind": "sci", "nd": None,
            "sources": [_ref(source, key, group, v)]}


def _spec_value(spec: dict):
    kind = spec["kind"]
    srcs = spec.get("sources", [])
    if kind in ("int", "num", "gap", "sci"):
        return srcs[0]["value"]
    if kind == "interval":
        return (srcs[0]["value"], srcs[1]["value"])
    if kind == "agg":
        vals = [r["value"] for r in srcs]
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
    if kind == "formula":
        va, vb = srcs[0]["value"], srcs[1]["value"]
        return va - vb if spec["formula"] == "a_minus_b" else va + vb
    if kind == "combine":
        va = _spec_value(spec["parts"][0])
        vb = _spec_value(spec["parts"][1])
        return va - vb if spec["formula"] == "a_minus_b" else va + vb
    raise ValueError(kind)


def c_combine(a_spec: dict, b_spec: dict, formula: str = "a_minus_b",
              nd: int = 4) -> dict:
    v = _spec_value(a_spec) - _spec_value(b_spec) if formula == "a_minus_b" \
        else _spec_value(a_spec) + _spec_value(b_spec)
    return {"display": fmt_float(v, nd), "kind": "combine",
            "formula": formula, "nd": nd, "parts": [a_spec, b_spec],
            "sources": []}
