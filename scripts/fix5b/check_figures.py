#!/usr/bin/env python3
"""check_figures.py -- checks for Paper 0 fix5b clean publication figures.

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen;
DEVIATIONS rows 7-8)

Checks:
  1. Forbidden internal strings ("NON-COMMERCIAL", "NEVER SHIPPED",
     "EXPLORATORY", "DEV DATA") absent from every matplotlib Text object and
     from the PDF text (pdftotext) and raw PDF bytes/metadata of all four
     figures.
  2. No text-object overlaps (pairwise, all four figures), text within canvas,
     and text clear of error bars/markers/legends.
  3. Plotted arrays identical to fix4 sources: every fix4 figures_manifest
     trace/derived value matches ours bitwise, every source file matches its
     sha256, and every trace value equals the value read from its source JSON.
  4. CAPTIONS.md has journal-style captions, n, CI method, source files, figure
     sha256, and no forbidden strings.
  5. Writes a 4-panel contact-sheet PNG (figures/contact_sheet.png) and
     runs a shape-only token scan over the files touched.

Writes runs/paper0/fix5b/check_report.json and token_scan.json.

CLI: python3 scripts/paper0/fix5b/check_figures.py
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
from matplotlib.text import Text  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import figures_clean as FC  # noqa: E402
import fix4_common as C  # noqa: E402

OUT = MEDCV / "runs" / "paper0" / "fix5b"
FIGDIR = OUT / "figures"
MANIFEST = OUT / "figures_manifest.json"
FIX4_MANIFEST = MEDCV / "runs" / "paper0" / "fix4" / "figures_manifest.json"
FIG_KEYS = ("fig1", "fig2", "fig3", "fig4")
FORBIDDEN = ("NON-COMMERCIAL", "NEVER SHIPPED", "EXPLORATORY", "DEV DATA")
EXTRA_INTERNAL = ("RESEARCH ONLY", "Protocol:", "Stamp:", "pre-specified",
                  "p0-split", "dinov2cx11", "dinov2ref", "p0-fix")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resolve(path_str):
    p = Path(path_str)
    return p if p.is_absolute() else MEDCV / p


def _fail(msg):
    raise RuntimeError(msg)


# --------------------------------------------------------------------------- #
# 1. Matplotlib text objects
# --------------------------------------------------------------------------- #
def _text_objects(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Tick labels for tick locations outside the axis view interval are not
    # rendered; exclude them from the rendered-text checks.
    skip = set()
    for ax in fig.axes:
        xlo, xhi = sorted(ax.get_xlim())
        ylo, yhi = sorted(ax.get_ylim())
        for axis, lo, hi, is_x in (
                (ax.xaxis, xlo, xhi, True),
                (ax.yaxis, ylo, yhi, False)):
            ticks = list(axis.get_major_ticks()) + \
                list(axis.get_minor_ticks())
            for tick in ticks:
                loc = tick.get_loc()
                if loc < lo or loc > hi:
                    skip.add(id(tick.label1))
                    skip.add(id(tick.label2))
    out = []
    seen = set()
    for t in fig.findobj(Text):
        if id(t) in seen or id(t) in skip:
            continue
        seen.add(id(t))
        if not t.get_visible():
            continue
        s = t.get_text()
        if not s or not s.strip():
            continue
        try:
            bb = t.get_window_extent(renderer=renderer)
        except Exception:  # noqa: BLE001
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        out.append((t, s, bb))
    return out


def _overlap(a, b, pad=0.0):
    return not (a.x1 <= b.x0 + pad or b.x1 <= a.x0 + pad
                or a.y1 <= b.y0 + pad or b.y1 <= a.y0 + pad)


def _text_checks(figs):
    report = {}
    all_texts = {}
    ok = True
    for key, fig in figs.items():
        texts = _text_objects(fig)
        all_texts[key] = texts
        hits = []
        for _t, s, _bb in texts:
            for bad in FORBIDDEN:
                if bad in s or bad in s.upper():
                    hits.append({"string": bad, "text": s[:160]})
        pairs = []
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                a = texts[i][2]
                b = texts[j][2]
                if _overlap(a, b):
                    pairs.append({
                        "a": texts[i][1][:80],
                        "b": texts[j][1][:80],
                    })
        canvas = fig.canvas
        width, height = canvas.get_width_height()
        outside = []
        for _t, s, bb in texts:
            if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > width + 1 \
                    or bb.y1 > height + 1:
                outside.append({"text": s[:80], "bbox": [bb.x0, bb.y0,
                                                        bb.x1, bb.y1]})
        extra_hits = []
        for _t, s, _bb in texts:
            for bad in EXTRA_INTERNAL:
                if bad in s:
                    extra_hits.append({"string": bad, "text": s[:160]})
        report[key] = {
            "n_text_objects": len(texts),
            "forbidden_hits": hits,
            "extra_internal_hits": extra_hits,
            "text_overlaps": pairs,
            "text_outside_canvas": outside,
        }
        if hits or pairs or outside or extra_hits:
            ok = False
    return ok, report, all_texts


# --------------------------------------------------------------------------- #
# 2. PDF text checks
# --------------------------------------------------------------------------- #
def _pdf_checks(manifest):
    report = {}
    ok = True
    for key in FIG_KEYS:
        entry = manifest["outputs"][key]
        pdf = _resolve(entry["files"]["pdf"]["path"])
        raw = pdf.read_bytes()
        if not raw.startswith(b"%PDF"):
            _fail("not a PDF: %s" % pdf)
        if b"/Subtype /Image" in raw:
            _fail("PDF contains raster image: %s" % pdf)
        proc = subprocess.run(["pdftotext", str(pdf), "-"], text=True,
                              capture_output=True, timeout=60)
        if proc.returncode != 0:
            _fail("pdftotext failed for %s: %s" % (pdf, proc.stderr))
        txt = proc.stdout
        txt_upper = txt.upper()
        hits = [b for b in FORBIDDEN if b in txt or b in txt_upper
                or b.encode() in raw]
        extra = [b for b in EXTRA_INTERNAL
                 if b in txt or b.upper() in txt_upper]
        report[key] = {
            "pdf": entry["files"]["pdf"]["path"],
            "sha256": _sha(pdf),
            "bytes": len(raw),
            "forbidden_hits": hits,
            "extra_internal_hits": extra,
            "text_chars": len(txt),
            "has_seen_before_protocol_freeze":
                "seen before protocol freeze" in txt,
        }
        if hits or extra:
            ok = False
    return ok, report


# --------------------------------------------------------------------------- #
# 3. Geometry / overlap checks against plotted data
# --------------------------------------------------------------------------- #
def _rect(x0, y0, x1, y1):
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _rect_overlap(r1, r2, tol=0.0):
    return not (r1[2] <= r2[0] + tol or r2[2] <= r1[0] + tol
                or r1[3] <= r2[1] + tol or r2[3] <= r1[1] + tol)


def _bbox_rect(bb):
    return (bb.x0, bb.y0, bb.x1, bb.y1)


def _pt(fig, n):
    return n * fig.dpi / 72.0


def _marker_rect(px, py, r):
    return (px - r, py - r, px + r, py + r)


def _check_texts_clear(texts, data_rects, label, renderer):
    hits = []
    for t in texts:
        s = t.get_text()
        if not s or not s.strip() or not t.get_visible():
            continue
        bb = t.get_window_extent(renderer=renderer)
        tr = _bbox_rect(bb)
        for dr in data_rects:
            if _rect_overlap(tr, dr):
                hits.append({"text": s[:90], "rect": [round(v, 1) for v in dr]})
                break
    live = sum(1 for t in texts
               if t.get_visible() and t.get_text().strip())
    return {"label": label, "n_texts": live,
            "n_data_rects": len(data_rects), "overlaps": hits}


def _geometry_checks(figs, payloads):
    report = {}
    ok = True
    for key, fig in figs.items():
        fig.canvas.draw()
        ren = fig.canvas.get_renderer()
        p = payloads[key]
        if key == "fig1":
            ax1, ax2 = fig.axes
            ests = list(FC.T10.DELTA_ESTIMANDS)
            x = list(range(len(ests)))
            y = [p["estimands"][e]["point"] for e in ests]
            lo = [p["estimands"][e]["ci"][0] for e in ests]
            hi = [p["estimands"][e]["ci"][1] for e in ests]
            rects = []
            for xi, yi, lo_i, hi_i in zip(x, y, lo, hi):
                cx, cy = ax1.transData.transform((xi, yi))
                _, plo = ax1.transData.transform((xi, lo_i))
                _, phi = ax1.transData.transform((xi, hi_i))
                rects.append(_rect(cx - 1.5 * _pt(fig, 1),
                                   plo, cx + 1.5 * _pt(fig, 1), phi))
                capw = _pt(fig, 5)
                for capy in (plo, phi):
                    rects.append(_rect(cx - capw, capy - _pt(fig, 1),
                                       cx + capw, capy + _pt(fig, 1)))
                r = _pt(fig, 8) / 2.0
                rects.append(_marker_rect(cx, cy, r))
            # zero reference line band
            xlim = ax1.get_xlim()
            _, py0 = ax1.transData.transform((xlim[0], 0.0))
            x0p, _ = ax1.transData.transform((xlim[0], 0.0))
            x1p, _ = ax1.transData.transform((xlim[1], 0.0))
            rects.append(_rect(x0p, py0 - _pt(fig, 1.0), x1p,
                               py0 + _pt(fig, 1.0)))
            r1 = _check_texts_clear(list(ax1.texts), rects,
                                    "fig1A texts vs error bars/markers/zero",
                                    ren)
            # fig1B: markers and legend vs texts
            xs = list(range(len(p["partitions"])))
            pts = [q["point"] for q in p["partitions"]]
            rects2 = []
            for xi, yi in zip(xs, pts):
                cx, cy = ax2.transData.transform((xi, yi))
                r = _pt(fig, 8 if p["partitions"][xi]["label"]
                        == FC.T10.SEEN_LABEL else 7) / 2.0
                rects2.append(_marker_rect(cx, cy, r))
            r2 = _check_texts_clear(list(ax2.texts), rects2,
                                    "fig1B texts vs point markers", ren)
            leg = ax2.get_legend()
            leg_bb = leg.get_window_extent(ren)
            leg_hits = [i for i, dr in enumerate(rects2)
                        if _rect_overlap(_bbox_rect(leg_bb), dr)]
            r3 = {"label": "fig1B legend vs point markers",
                  "legend_bbox": [round(v, 1) for v in _bbox_rect(leg_bb)],
                  "overlaps": leg_hits}
            report[key] = {"fig1A": r1, "fig1B_texts": r2, "fig1B_legend": r3}
            if r1["overlaps"] or r2["overlaps"] or leg_hits:
                ok = False
        elif key == "fig2":
            ax = fig.axes[0]
            rows = p["rows"]
            n = len(rows)
            ys = [n - 1 - i for i in range(n)]
            rects = []
            for y, r in zip(ys, rows):
                cx, cy = ax.transData.transform((r["point"], y))
                xlo, _ = ax.transData.transform((r["ci"][0], y))
                xhi, _ = ax.transData.transform((r["ci"][1], y))
                rects.append(_rect(xlo, cy - _pt(fig, 1.5),
                                   xhi, cy + _pt(fig, 1.5)))
                capw = _pt(fig, 4.5)
                for capx in (xlo, xhi):
                    rects.append(_rect(capx - _pt(fig, 1), cy - capw,
                                       capx + _pt(fig, 1), cy + capw))
                r_px = _pt(fig, 7) / 2.0
                rects.append(_marker_rect(cx, cy, r_px))
            rd = _check_texts_clear(list(ax.texts), rects,
                                    "fig2 texts vs error bars/markers", ren)
            report[key] = {"fig2": rd}
            if rd["overlaps"]:
                ok = False
        elif key == "fig3":
            axes = fig.axes
            checks = {}
            pool_offsets = {"max": 0.16, "mean": -0.16}
            for ax_i, ax in enumerate(axes):
                rects = []
                analysis = FC.T10.DUP_ANALYSES[ax_i]
                groups = [(bb, thr) for bb in FC.T10.DUP_BACKBONES
                          for thr in FC.T10.DUP_THRESHOLDS]
                ys_rev = list(range(len(groups)))[::-1]
                for y, (bb, thr) in zip(ys_rev, groups):
                    for pooling in FC.T10.POOLINGS:
                        cell = [c for c in p["cells"]
                                if c["analysis"] == analysis
                                and c["backbone"] == bb
                                and c["threshold"] == thr
                                and c["pooling"] == pooling][0]
                        cx, cy = ax.transData.transform(
                            (cell["delta_select"],
                             y + pool_offsets[pooling]))
                        rects.append(_marker_rect(
                            cx, cy, _pt(fig, 6.5) / 2.0))
                checks["panel%d" % ax_i] = {"n_markers": len(rects)}
                leg = ax.get_legend()
                if leg is not None:
                    leg_bb = _bbox_rect(leg.get_window_extent(ren))
                    hits = [i for i, dr in enumerate(rects)
                            if _rect_overlap(leg_bb, dr)]
                    checks["panel%d_legend" % ax_i] = {
                        "n_markers": len(rects), "overlaps": hits,
                        "legend_bbox": [round(v, 1) for v in leg_bb]}
                    if hits:
                        ok = False
            report[key] = checks
        elif key == "fig4":
            ax1, ax2 = fig.axes
            rows = p["rows"]
            rects = []
            for r in rows:
                x = r["retained"]["mean"]
                y = r["removed"]["mean"]
                cx, cy = ax1.transData.transform((x, y))
                px_lo, _ = ax1.transData.transform((r["retained"]["min"], y))
                px_hi, _ = ax1.transData.transform((r["retained"]["max"], y))
                _, py_lo = ax1.transData.transform(
                    (x, r["removed"]["min"]))
                _, py_hi = ax1.transData.transform(
                    (x, r["removed"]["max"]))
                t1 = _pt(fig, 1.5)
                rects.append(_rect(px_lo, cy - t1, px_hi, cy + t1))
                rects.append(_rect(cx - t1, py_lo, cx + t1, py_hi))
                capw = _pt(fig, 3.5)
                for capx in (px_lo, px_hi):
                    rects.append(_rect(capx - _pt(fig, 1), cy - capw,
                                       capx + _pt(fig, 1), cy + capw))
                for capy in (py_lo, py_hi):
                    rects.append(_rect(cx - capw, capy - _pt(fig, 1),
                                       cx + capw, capy + _pt(fig, 1)))
                rects.append(_marker_rect(cx, cy, _pt(fig, 9) / 2.0))
            leg1 = ax1.get_legend()
            leg1_bb = _bbox_rect(leg1.get_window_extent(ren))
            hits1 = [i for i, dr in enumerate(rects)
                     if _rect_overlap(leg1_bb, dr)]
            # panel B markers vs dx legend
            groups = [(r["backbone"], r["pooling"]) for r in rows]
            n = len(groups)
            ys = [n - 1 - i for i in range(n)]
            y_of = {g: y for g, y in zip(groups, ys)}
            offsets = {"ACK": -0.18, "NEV": 0.0, "SEK": 0.18}
            rects2 = []
            for r in p["by_diagnosis"]:
                g = (r["backbone"], r["pooling"])
                cx, cy = ax2.transData.transform(
                    (r["contrast"], y_of[g] + offsets[r["diagnosis"]]))
                rects2.append(_marker_rect(cx, cy, _pt(fig, 6.5) / 2.0))
            dxleg = fig.legends[0]
            dx_bb = _bbox_rect(dxleg.get_window_extent(ren))
            hits2 = [i for i, dr in enumerate(rects2)
                     if _rect_overlap(dx_bb, dr)]
            report[key] = {
                "fig4A_legend_vs_data": {
                    "legend_bbox": [round(v, 1) for v in leg1_bb],
                    "overlaps": hits1},
                "fig4B_legend_vs_markers": {
                    "legend_bbox": [round(v, 1) for v in dx_bb],
                    "overlaps": hits2},
            }
            if hits1 or hits2:
                ok = False
    return ok, report


# --------------------------------------------------------------------------- #
# 4. Source equivalence
# --------------------------------------------------------------------------- #
def _dig(obj, dotted):
    if dotted == "":
        return obj
    cur = obj
    import re
    for key in dotted.split("."):
        m = re.fullmatch(r"([A-Za-z0-9_]+)\[(\d+)\]", key)
        if m:
            cur = cur[m.group(1)][int(m.group(2))]
        elif isinstance(cur, dict):
            cur = cur[key]
        elif isinstance(cur, (list, tuple)):
            cur = cur[int(key)]
        else:
            cur = cur[key]
    return cur


def _equivalence_checks(manifest):
    fix4 = json.loads(FIX4_MANIFEST.read_text(encoding="utf-8"))
    report = {"fix4_manifest": C.display_path(FIX4_MANIFEST),
              "fix4_manifest_sha256": _sha(FIX4_MANIFEST),
              "fix4_equivalence": manifest.get("fix4_equivalence"),
              "figures": {}, "source_trace": {}}
    ok = True
    for key in FIG_KEYS:
        f4 = fix4["outputs"][key]
        ours = manifest["outputs"][key]
        f4_trace = {(t["label"], t["json_path"]): t for t in f4["trace"]}
        our_trace = {(t["label"], t["json_path"]): t for t in ours["trace"]}
        trace_ok = len(f4_trace) == len(our_trace) \
            and set(f4_trace) == set(our_trace)
        if trace_ok:
            for k, t in our_trace.items():
                u = f4_trace[k]
                if not (t["value"] == u["value"]
                        and t["source_path"] == u["source_path"]
                        and t["source_sha256"] == u["source_sha256"]):
                    trace_ok = False
                    break
        f4_der = f4.get("derived", [])
        our_der = ours.get("derived", [])
        der_ok = len(f4_der) == len(our_der)
        if der_ok:
            for a, b in zip(f4_der, our_der):
                if a.get("value") != b.get("value") \
                        or a.get("sources") != b.get("sources"):
                    der_ok = False
                    break
        report["figures"][key] = {
            "n_trace": len(our_trace), "trace_equal_fix4": bool(trace_ok),
            "n_derived": len(our_der), "derived_equal_fix4": bool(der_ok)}
        if not (trace_ok and der_ok):
            ok = False

        # Every trace value equals the value read from its source JSON, and
        # every source file sha256 matches.
        src_ok = True
        n_values = 0
        for t in ours["trace"]:
            sp = _resolve(t["source_path"])
            if not sp.is_file() or _sha(sp) != t["source_sha256"]:
                src_ok = False
                break
            obj = json.loads(sp.read_text(encoding="utf-8"))
            val = _dig(obj, t["json_path"])
            if val != t["value"]:
                src_ok = False
                break
            n_values += 1
            for us in t.get("underlying_sources", []):
                up = _resolve(us["path"])
                if not up.is_file() or _sha(up) != us["sha256"]:
                    src_ok = False
                    break
        der_src_ok = True
        for d in ours["derived"]:
            # counts of source values > 0
            n_pos = sum(1 for s in d["sources"] if s["value"] > 0)
            if n_pos != d["value"]:
                der_src_ok = False
                break
            for s in d["sources"]:
                sp = _resolve(s["source_path"])
                if not sp.is_file() or _sha(sp) != s["source_sha256"]:
                    der_src_ok = False
                    break
                obj = json.loads(sp.read_text(encoding="utf-8"))
                if _dig(obj, s["json_path"]) != s["value"]:
                    der_src_ok = False
                    break
        report["source_trace"][key] = {
            "trace_values_match_source_json": bool(src_ok),
            "n_trace_values_checked": n_values,
            "derived_counts_and_sources_match": bool(der_src_ok)}
        if not (src_ok and der_src_ok):
            ok = False
    return ok, report


# --------------------------------------------------------------------------- #
# 5. Captions / manifest file integrity
# --------------------------------------------------------------------------- #
def _caption_checks(manifest):
    cap_path = _resolve(manifest["captions"]["path"])
    text = cap_path.read_text(encoding="utf-8")
    cap_extra = ("RESEARCH ONLY", "Protocol:", "Stamp:", "pre-specified")
    hits = [b for b in FORBIDDEN if b in text or b in text.upper()]
    extra = [b for b in cap_extra if b in text or b in text.upper()]
    shas_ok = True
    for key in FIG_KEYS:
        e = manifest["outputs"][key]
        for kind in ("pdf", "png"):
            rec = e["files"][kind]
            p = _resolve(rec["path"])
            if not p.is_file() or _sha(p) != rec["sha256"]:
                shas_ok = False
            if rec["path"] not in text or rec["sha256"] not in text:
                shas_ok = False
        if e["stem"] not in text:
            shas_ok = False
    need = ("n = 1,373", "n = 783", "seed 20261220", "5,000 draws",
            "95% percentile interval", "seen before protocol freeze",
            "Source", "runs/paper0/fix1-t3/", "runs/paper0/fix1-t7/",
            "runs/paper0/fix2/tables.json")
    missing = [w for w in need if w not in text]
    ok = not hits and not extra and shas_ok and not missing
    return ok, {
        "captions_path": manifest["captions"]["path"],
        "captions_sha256": _sha(cap_path),
        "forbidden_hits": hits,
        "extra_internal_hits": extra,
        "figure_paths_and_sha256_in_captions": bool(shas_ok),
        "missing_expected_phrases": missing,
        "chars": len(text),
    }


def _figure_file_checks(manifest):
    ok = True
    out = {}
    for key in FIG_KEYS:
        e = manifest["outputs"][key]
        recs = {}
        for kind in ("pdf", "png"):
            r = e["files"][kind]
            p = _resolve(r["path"])
            good = p.is_file() and _sha(p) == r["sha256"] \
                and p.stat().st_size == r["bytes"]
            recs[kind] = {"path": r["path"], "sha256": r["sha256"],
                          "exists_and_sha_matches": bool(good)}
            if not good:
                ok = False
        out[key] = recs
    return ok, out


# --------------------------------------------------------------------------- #
# 6. Contact sheet
# --------------------------------------------------------------------------- #
def _contact_sheet(manifest, out_path):
    gap = 40
    label_h = 70
    cell_w = 1200
    panels = []
    labels = {
        "fig1": "Figure 1 - primary Delta_select and per-partition split",
        "fig2": "Figure 2 - Delta_select across backbones and poolings",
        "fig3": "Figure 3 - duplicate sensitivity analyses",
        "fig4": "Figure 4 - mechanism (zoomed AUROC panel A)",
    }
    for key in FIG_KEYS:
        png = _resolve(manifest["outputs"][key]["files"]["png"]["path"])
        with Image.open(png) as im:
            im = im.convert("RGB")
            scale = cell_w / im.width
            new_h = int(round(im.height * scale))
            im = im.resize((cell_w, new_h), Image.LANCZOS)
        panels.append((key, im, new_h))
    max_h = max(p[2] for p in panels)
    sheet_w = 2 * cell_w + 3 * gap
    sheet_h = 2 * (label_h + max_h) + 3 * gap
    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)
    font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / \
        "DejaVuSans-Bold.ttf"
    font = ImageFont.truetype(str(font_path), 28)
    for idx, (key, im, h) in enumerate(panels):
        row, col = divmod(idx, 2)
        x = gap + col * (cell_w + gap)
        y = gap + row * (label_h + max_h + gap)
        draw.text((x, y + 10), labels[key], fill="black", font=font)
        sheet.paste(im, (x, y + label_h))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG")
    return {
        "path": C.display_path(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": _sha(out_path),
        "width": sheet_w,
        "height": sheet_h,
        "panels": list(FIG_KEYS),
    }


# --------------------------------------------------------------------------- #
# 7. Shape-only token scan (reuses fix4 pattern; no token files opened)
# --------------------------------------------------------------------------- #
def _token_scan(paths, out_dir):
    files = []
    for p in paths:
        p = Path(p)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for q in sorted(p.rglob("*")):
                if q.is_file() and q.suffix in C.SCAN_SUFFIXES:
                    files.append(q)
    seen = set()
    hits = []
    scanned = 0
    for p in files:
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        if p.name in C.SKIP_NAMES:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        scanned += 1
        for m in C.TOKEN_RE.finditer(text):
            hits.append({
                "path": C.display_path(p),
                "match": m.group(0)[:8] + "...",
                "span_len": len(m.group(0)),
            })
    report = {
        "header": FC.LABEL_HEADER,
        "task": FC.TASK_ID,
        "scanned_utc": C.utc_now(),
        "files_scanned": scanned,
        "token_files_opened": False,
        "credential_hits": len(hits),
        "hits": hits,
    }
    C.write_json_atomic(Path(out_dir) / "token_scan.json", report)
    return report


# --------------------------------------------------------------------------- #
def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    payloads = FC.load_payloads("runs/paper0")["payloads"]
    figs = {}
    for key in FIG_KEYS:
        figs[key] = FC.DRAWERS[key](payloads[key])

    text_ok, text_rep, _ = _text_checks(figs)
    pdf_ok, pdf_rep = _pdf_checks(manifest)
    geo_ok, geo_rep = _geometry_checks(figs, payloads)
    eq_ok, eq_rep = _equivalence_checks(manifest)
    cap_ok, cap_rep = _caption_checks(manifest)
    file_ok, file_rep = _figure_file_checks(manifest)
    for fig in figs.values():
        plt.close(fig)

    contact = _contact_sheet(
        manifest, FIGDIR / "contact_sheet.png")

    checks = {
        "forbidden_absent_matplotlib_text": text_ok,
        "forbidden_absent_pdf_text_and_bytes": pdf_ok,
        "no_text_or_data_overlaps": geo_ok,
        "plotted_arrays_identical_to_fix4_sources": eq_ok,
        "captions_complete_clean": cap_ok,
        "figure_files_match_manifest": file_ok,
        "contact_sheet_written": Path(
            _resolve(contact["path"])).is_file(),
    }
    report = {
        "header": FC.LABEL_HEADER,
        "task": FC.TASK_ID,
        "checked_utc": C.utc_now(),
        "forbidden_strings_checked": list(FORBIDDEN),
        "all_pass": bool(all(checks.values())),
        "checks": checks,
        "matplotlib_text": text_rep,
        "pdf_text": pdf_rep,
        "geometry_overlaps": geo_rep,
        "fix4_and_source_equivalence": eq_rep,
        "captions": cap_rep,
        "figure_files": file_rep,
        "contact_sheet": contact,
    }
    C.write_json_atomic(OUT / "check_report.json", report)

    scan = _token_scan([HERE, OUT], OUT)
    report["token_scan"] = {
        "path": "runs/paper0/fix5b/token_scan.json",
        "credential_hits": scan["credential_hits"],
        "files_scanned": scan["files_scanned"],
    }
    report["all_pass"] = bool(all(checks.values())
                              and scan["credential_hits"] == 0)
    C.write_json_atomic(OUT / "check_report.json", report)

    print("check all_pass=%s checks=%s"
          % (report["all_pass"], checks))
    print("token_scan files_scanned=%d credential_hits=%d"
          % (scan["files_scanned"], scan["credential_hits"]))
    if not report["all_pass"]:
        # print diagnostics for failing checks
        if not text_ok:
            for k, v in text_rep.items():
                if v["forbidden_hits"] or v["text_overlaps"] \
                        or v["text_outside_canvas"] or v["extra_internal_hits"]:
                    print("TEXT", k, json.dumps(v, indent=1)[:1200])
        if not pdf_ok:
            print("PDF", json.dumps(pdf_rep, indent=1)[:1200])
        if not geo_ok:
            print("GEO", json.dumps(geo_rep, indent=1)[:2000])
        if not eq_ok:
            print("EQ", json.dumps(eq_rep, indent=1)[:1500])
        if not cap_ok:
            print("CAP", json.dumps(cap_rep, indent=1)[:800])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
