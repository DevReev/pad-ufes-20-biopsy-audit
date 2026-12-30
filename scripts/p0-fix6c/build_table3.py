#!/usr/bin/env python3
"""build_table3.py -- Paper 0 p0-fix6c Table 3 (manuscript table).

Columns: Encoder and pooling | gap Arm A | gap Arm S | gap Arm C |
S minus C | A minus S.
Values: full-precision fix6a estimates rounded half-up to 3 decimals,
confidence interval in parentheses "(low to high)", true minus signs.

Writes runs/paper0/p0-fix6c/table3.md and table3_sources.json (per-cell
ledger with source file, JSON key and sha256 for the source test).
"""
from __future__ import annotations

import json
import time

import sources_util as U
from sources_util import S, jget, fmt_float

OUT = U.OUT_DIR
F6A = "runs/paper0/p0-fix6a/out/fix6a_results.json"
BB_NAME = {"dinov2ref": "DINOv2-B/14 reference", "clip": "CLIP ViT-B/16",
           "convnext": "ConvNeXt-Base"}
CELLS = [("dinov2ref", "max"), ("dinov2ref", "mean"),
         ("clip", "max"), ("clip", "mean"),
         ("convnext", "max"), ("convnext", "mean")]
COLS = [("gap Arm A", "gap_A"), ("gap Arm S", "gap_S"),
        ("gap Arm C", "gap_C"), ("S minus C", "paired_S_minus_C"),
        ("A minus S", "paired_A_minus_S")]


def build():
    src = S(F6A)
    data = src.json()
    ledger = []
    rows = []
    for bb, pl in CELLS:
        cid = f"{bb}__{pl}"
        label = f"{BB_NAME[bb]}, {pl}"
        cells = [label]
        for colname, key in COLS:
            base = f"item2_estimates.cells.{cid}.estimands.{key}."
            pt = jget(data, base + "point")
            lo = jget(data, base + "ci.0")
            hi = jget(data, base + "ci.1")
            disp = (f"{fmt_float(pt, 3)} ({fmt_float(lo, 3)} to "
                    f"{fmt_float(hi, 3)})")
            refs = [{"file": F6A, "key": base + suf, "sha256": src.sha256,
                     "value": v}
                    for suf, v in (("point", pt), ("ci.0", lo), ("ci.1", hi))]
            ledger.append({"table": "Table3", "row": cid, "col": colname,
                           "display": disp, "kind": "interval3", "nd": 3,
                           "sources": refs})
            cells.append(disp)
        rows.append(cells)

    lines = [
        "# Table 3. Post-protocol analysis: gaps in AUROC for Arms A, S and C",
        "",
        "Gap = AUROC on all patients minus AUROC on the biopsied patients, "
        "mean over the ten patient-level partitions; the 95% confidence "
        "interval is in parentheses (low to high). Values are rounded half-up "
        "from the full-precision value to three decimals; negative values use "
        "a true minus sign. Arm A: A − A-restricted; Arm S: size-matched "
        "training control; Arm C: like-for-like (all patients − biopsied "
        "patients). S minus C and A minus S are paired differences.",
        "",
        "| Encoder and pooling | gap Arm A | gap Arm S | gap Arm C | S minus C | A minus S |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    text = "\n".join(lines) + "\n"
    out_md = OUT / "table3.md"
    out_md.write_text(text, encoding="utf-8")
    sources = {
        "task": "p0-fix6c",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "table_file": "runs/paper0/p0-fix6c/table3.md",
        "table_sha256": U.sha256_bytes(text.encode("utf-8")),
        "source_file": F6A,
        "source_sha256": src.sha256,
        "rounding": {"decimal_places": 3, "mode": "ROUND_HALF_UP",
                     "format": "<point> (<ci low> to <ci high>)"},
        "ledger": ledger,
    }
    out_src = OUT / "table3_sources.json"
    out_src.write_text(json.dumps(sources, indent=1) + "\n", encoding="utf-8")
    print("wrote", out_md.relative_to(U.MEDCV), "cells", len(ledger))


if __name__ == "__main__":
    build()
