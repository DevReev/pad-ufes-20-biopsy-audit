#!/usr/bin/env python3
"""build_fig4.py -- Paper 0 p0-r1d Figure 4.

Gap in AUROC with 95% CI for Arms A, S, S-img and C in six cells (three
encoders x two poolings), PAD-UFES-20 panel (A) beside ISIC 2020 panel (B),
same x axis, arm colours of Figure 2 (blue Arm A, green Arm S, orange Arm
S-img, vermilion Arm C). No figure titles, internal names or paths; legends
outside the axes. PAD values come from the p0-fix6a results; ISIC 2020
values from the p0-r1 results file.

Stage 1b: x ticks every 0.05, shared x range follows the data, panel labels
above the axes, compact layout, extended layout check that also covers tick
labels (tick-tick, tick-text, tick-legend, tick-marker, tick inside canvas).

CLI:
  python3 scripts/paper0/p0-r1d/build_fig4.py \
      [--results PATH] [--pad PATH] [--outdir DIR]
Defaults are the stage-1 synthetic locations (SYNTHETIC watermark on).
"""
from __future__ import annotations

import argparse
import importlib
import math
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r1d_util as U  # noqa: E402

if str(U._FIX6C) not in sys.path:
    sys.path.insert(0, str(U._FIX6C))
F6B = importlib.import_module("build_figures")

WIDTH_IN = 170.0 / 25.4
DPI = 300
TICK_STEP = 0.05

BLUE = "#0072B2"
GREEN = "#009E73"
VERMILLION = "#D55E00"
ORANGE = "#E69F00"
GREY = "#595959"

ARM_COLOR = {"A": BLUE, "S": GREEN, "Simg": ORANGE, "C": VERMILLION}
ARM_MARKER = {"A": "o", "S": "D", "Simg": "^", "C": "s"}
ARM_SIZE = {"A": 4.0, "S": 3.5, "Simg": 4.0, "C": 4.0}
ARM_OFF_ISIC = {"A": 0.27, "S": 0.09, "Simg": -0.09, "C": -0.27}
ARM_OFF_PAD = {"A": 0.21, "S": 0.0, "C": -0.21}

ARM_LEGEND = {
    "A": "Arm A: trained on everyone",
    "S": "Arm S: same number of negative patients as C, drawn from everyone",
    "Simg": ("Arm S-img: as S, also approximately matched on images from "
             "negative patients"),
    "C": "Arm C: trained on biopsied images only",
}

PAD_CELL = {"dinov2": "dinov2ref", "clip": "clip", "convnext": "convnext"}

PLOT_VALUES: list[dict] = []


def _log(label, value, relpath, key):
    s = U.S(relpath)
    PLOT_VALUES.append({"label": label, "value": float(value),
                        "file": relpath, "key": key, "sha256": s.sha256})
    return float(value)


def isic_data(results_rel: str):
    res = U.S(results_rel)
    data = res.json()
    rows = []
    for cid in U.CELLS:
        bb, pl = U.cell_parts(cid)
        d = {}
        for arm in ("A", "S", "Simg", "C"):
            base = f"cells.{cid}.gap_{arm}"
            d[arm] = {
                "point": _log(f"fig4.isic.{cid}.{arm}.point",
                              U.jget(data, base + ".point"), results_rel,
                              base + ".point"),
                "ci": [
                    _log(f"fig4.isic.{cid}.{arm}.ci_lo",
                         U.jget(data, base + ".ci_lo"), results_rel,
                         base + ".ci_lo"),
                    _log(f"fig4.isic.{cid}.{arm}.ci_hi",
                         U.jget(data, base + ".ci_hi"), results_rel,
                         base + ".ci_hi"),
                ],
            }
        rows.append({"backbone": bb, "pooling": pl, "arms": d})
    return rows


def pad_data(pad_rel: str):
    data = U.S(pad_rel).json()
    rows = []
    for cid in U.CELLS:
        bb, pl = U.cell_parts(cid)
        pad_cid = f"{PAD_CELL[bb]}__{pl}"
        est = f"item2_estimates.cells.{pad_cid}.estimands"
        d = {}
        for arm in ("A", "S", "C"):
            base = f"{est}.gap_{arm}"
            d[arm] = {
                "point": _log(f"fig4.pad.{cid}.{arm}.point",
                              U.jget(data, base + ".point"), pad_rel,
                              base + ".point"),
                "ci": [
                    _log(f"fig4.pad.{cid}.{arm}.ci_lo",
                         U.jget(data, base + ".ci.0"), pad_rel,
                         base + ".ci.0"),
                    _log(f"fig4.pad.{cid}.{arm}.ci_hi",
                         U.jget(data, base + ".ci.1"), pad_rel,
                         base + ".ci.1"),
                ],
            }
        rows.append({"backbone": bb, "pooling": pl, "arms": d})
    return rows


def shared_xlim(isic_rows, pad_rows):
    vals = [r["arms"][a]["ci"][i] for r in isic_rows
            for a in ("A", "S", "Simg", "C") for i in (0, 1)]
    vals += [r["arms"][a]["ci"][i] for r in pad_rows
             for a in ("A", "S", "C") for i in (0, 1)]
    lo, hi = min(vals), max(vals)
    x0 = math.floor(lo / TICK_STEP) * TICK_STEP
    x1 = math.ceil(hi / TICK_STEP) * TICK_STEP
    if x1 <= x0:
        x1 = x0 + TICK_STEP
    # keep one tick-width margins only if the data reach an edge tick
    if lo <= x0 + 1e-12:
        x0 -= TICK_STEP / 2.0
    if hi >= x1 - 1e-12:
        x1 += TICK_STEP / 2.0
    return (round(x0, 10), round(x1, 10))


def figure(isic_rows, pad_rows, synthetic: bool):
    F6B.rcparams()
    fig = plt.figure(figsize=(WIDTH_IN, 3.95), layout="constrained")
    gs = fig.add_gridspec(1, 2, wspace=0.04)
    ax_pad = fig.add_subplot(gs[0, 0])
    ax_isic = fig.add_subplot(gs[0, 1], sharey=ax_pad)

    n = len(isic_rows)
    ys = [n - 1 - i for i in range(n)]
    xlim = shared_xlim(isic_rows, pad_rows)

    for ax in (ax_pad, ax_isic):
        ax.axvline(0.0, color=GREY, linewidth=0.7, linestyle="--", zorder=1)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.62, n - 0.38)
        ax.xaxis.set_major_locator(MultipleLocator(TICK_STEP))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda x, pos: U.fmt_float(x, 2)))
        ax.grid(axis="x")
        ax.set_xlabel("Gap in AUROC (95% CI)", fontsize=6.9)

    ax_pad.set_title("A  PAD-UFES-20", loc="left", fontsize=7.4)
    ax_isic.set_title("B  ISIC 2020", loc="left", fontsize=7.4)

    for y, r in zip(ys, pad_rows):
        for arm in ("A", "S", "C"):
            d = r["arms"][arm]
            x = d["point"]
            xerr = [[x - d["ci"][0]], [d["ci"][1] - x]]
            ax_pad.errorbar([x], [y + ARM_OFF_PAD[arm]], xerr=xerr,
                            fmt=ARM_MARKER[arm], color=ARM_COLOR[arm],
                            ecolor=ARM_COLOR[arm], elinewidth=1.0,
                            capsize=2.2, markersize=ARM_SIZE[arm], zorder=4)

    for y, r in zip(ys, isic_rows):
        for arm in ("A", "S", "Simg", "C"):
            d = r["arms"][arm]
            x = d["point"]
            xerr = [[x - d["ci"][0]], [d["ci"][1] - x]]
            ax_isic.errorbar([x], [y + ARM_OFF_ISIC[arm]], xerr=xerr,
                             fmt=ARM_MARKER[arm], color=ARM_COLOR[arm],
                             ecolor=ARM_COLOR[arm], elinewidth=1.0,
                             capsize=2.2, markersize=ARM_SIZE[arm], zorder=4)

    ax_pad.set_yticks(ys)
    ax_pad.set_yticklabels(
        [f"{U.BB_NAME[r['backbone']]}, {U.POOL_LABEL[r['pooling']]}"
         for r in pad_rows], fontsize=6.6)
    ax_pad.set_ylabel("Encoder and pooling", fontsize=7.0)
    plt.setp(ax_isic.get_yticklabels(), visible=False)
    ax_isic.tick_params(labelleft=False)

    handles = [
        plt.Line2D([], [], marker=ARM_MARKER[a], linestyle="",
                   color=ARM_COLOR[a], markersize=ARM_SIZE[a],
                   label=ARM_LEGEND[a])
        for a in ("A", "S", "Simg", "C")
    ]
    legend_title = U.SYNTH_BANNER if synthetic else None
    fig.legend(handles=handles, loc="outside upper center", ncol=2,
               frameon=False, fontsize=5.5, handletextpad=0.4,
               columnspacing=1.0, title=legend_title,
               title_fontsize=5.6 if synthetic else 5.5)
    return fig, ax_pad, ax_isic


# --------------------------------------------------------------------------- #
# Extended layout check: the p0-fix6c check plus tick labels
# --------------------------------------------------------------------------- #
def _inter(a, b) -> bool:
    return (min(a.x1, b.x1) - max(a.x0, b.x0) > 1.0 and
            min(a.y1, b.y1) - max(a.y0, b.y0) > 1.0)


def extended_layout_report(fig) -> dict:
    base = F6B.layout_report(fig)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    tol = 1.0
    ticks = []
    tick_ids = set()
    all_tick_ids = set()  # every tick label, including ticks outside the view
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in list(axis.get_major_ticks()) + \
                    list(axis.get_minor_ticks()):
                for lab in (tick.label1, tick.label2):
                    all_tick_ids.add(id(lab))
                loc = tick.get_loc()
                if loc is None or loc < lo - 1e-12 or loc > hi + 1e-12:
                    continue
                for lab in (tick.label1, tick.label2):
                    if lab.get_visible() and lab.get_text().strip():
                        ticks.append((lab.get_text(), lab.get_window_extent(r)))
                        tick_ids.add(id(lab))
    viol = list(base["violations"])
    for i, (ti, bi) in enumerate(ticks):
        if not (bi.x0 >= -tol and bi.y0 >= -tol and
                bi.x1 <= W + tol and bi.y1 <= H + tol):
            viol.append({"kind": "tick_outside_figure", "text": ti,
                         "bbox": [round(v, 1) for v in bi.extents]})
        for j in range(i + 1, len(ticks)):
            if _inter(bi, ticks[j][1]):
                viol.append({"kind": "tick_over_tick", "a": ti,
                             "b": ticks[j][0]})
    legends = list(fig.legends)
    for ax in fig.axes:
        if ax.get_legend() is not None:
            legends.append(ax.get_legend())
    legend_ids = set()
    for lg in legends:
        lb = lg.get_window_extent(r)
        for t in list(lg.get_texts()):
            legend_ids.add(id(t))
        if lg.get_title() is not None:
            legend_ids.add(id(lg.get_title()))
        for ti, bi in ticks:
            if _inter(lb, bi):
                viol.append({"kind": "legend_over_tick", "text": ti})
    for t in fig.findobj(Text):
        if id(t) in tick_ids or id(t) in legend_ids or id(t) in all_tick_ids:
            continue
        if not t.get_visible() or not t.get_text().strip():
            continue
        tb = t.get_window_extent(r)
        for ti, bi in ticks:
            if _inter(tb, bi):
                viol.append({"kind": "text_over_tick",
                             "text": t.get_text().replace("\n", " ")[:44],
                             "tick": ti})
    return {"ok": not viol, "violations": viol[:25],
            "n_markers": base["n_markers"], "n_texts": base["n_texts"],
            "n_legends": base["n_legends"], "n_tick_labels": len(ticks),
            "base_ok": base["ok"]}


def save_fig(fig, outdir: Path, stem: str, title: str):
    report = extended_layout_report(fig)
    if not report["ok"]:
        plt.close(fig)
        raise RuntimeError(f"layout check failed for {stem}: "
                           f"{report['violations']}")
    outdir.mkdir(parents=True, exist_ok=True)
    pdf_path = outdir / f"{stem}.pdf"
    png_path = outdir / f"{stem}.png"
    metadata = {
        "Title": title,
        "Author": "ISIC 2020 replication",
        "Subject": "Gap in AUROC on PAD-UFES-20 and ISIC 2020",
        "Keywords": "patient-level bootstrap; gap in AUROC",
        "Creator": "Replication build",
    }
    txt = F6B.collect_text(fig)
    fig.savefig(pdf_path, format="pdf", metadata=metadata)
    fig.savefig(png_path, format="png", dpi=DPI)
    plt.close(fig)
    out = {}
    for kind, p in (("pdf", pdf_path), ("png", png_path)):
        raw = p.read_bytes()
        out[kind] = {"path": U.rel(p), "bytes": len(raw),
                     "sha256": U.sha256_bytes(raw)}
    return {"stem": stem, "title": title, "files": out, "text": txt,
            "layout_check": report}


def build_caption(synthetic: bool) -> str:
    text = (
        "**Figure 4. ISIC 2020 replication: gap in AUROC on PAD-UFES-20 and "
        "ISIC 2020.** Panel A: PAD-UFES-20; panel B: ISIC 2020. Points: gap "
        "in AUROC (all patients minus biopsied patients, those with at "
        "least one biopsied image), mean over ten patient-level partitions, "
        "95% confidence intervals; DINOv2, CLIP and ConvNeXt, maximum or "
        "mean pooling. Arm A (blue circles): trained on everyone. Arm S "
        "(green diamonds): same number of negative patients as C, drawn "
        "from everyone. Arm S-img (orange triangles): as S, also "
        "approximately matched on images from negative patients. Arm C "
        "(vermilion squares): trained on biopsied images only. Arm S-img: "
        "ISIC 2020 only.")
    lines = ["# Figure 4 caption", "", text]
    if synthetic:
        lines += ["", "SYNTHETIC DATA - NOT A RESULT: stage 1 build on "
                  "synthetic ISIC 2020 values."]
    return "\n".join(lines) + "\n"


def build(results_rel: str, pad_rel: str, outdir: Path):
    t0 = time.time()
    synthetic = bool(U.S(results_rel).json().get("synthetic", False))
    PLOT_VALUES.clear()
    isic_rows = isic_data(results_rel)
    pad_rows = pad_data(pad_rel)
    fig, _, _ = figure(isic_rows, pad_rows, synthetic)
    stem = "fig4_gap_pad_and_isic"
    meta = save_fig(fig, outdir, stem, "Gap in AUROC on PAD-UFES-20 and ISIC 2020")
    cap_text = build_caption(synthetic)
    cap_path = outdir / "fig4_caption.md"
    cap_path.write_text(cap_text, encoding="utf-8")
    files = {}
    for v in PLOT_VALUES:
        files[v["file"]] = v["sha256"]
    manifest = {
        "task": "p0-r1d",
        "synthetic": synthetic,
        "header": U.HEADER,
        "stamp": U.STAMP,
        "generated_utc": U.now_utc(),
        "design": {
            "width_mm": 170.0, "width_in": WIDTH_IN, "png_dpi": DPI,
            "font": "DejaVu Sans",
            "palette": "Okabe-Ito colour-blind-safe",
            "colours": {"A": BLUE, "S": GREEN, "Simg": ORANGE,
                        "C": VERMILLION, "grey": GREY},
            "arm_colours_as_figure2": {"A": BLUE, "S": GREEN,
                                       "C": VERMILLION},
            "tick_step": TICK_STEP,
            "no_figure_number_titles": True,
            "minus_sign": "U+2212 true minus",
        },
        "figures": {"fig4": meta},
        "captions": {"path": U.rel(cap_path),
                     "bytes": len(cap_text.encode("utf-8")),
                     "sha256": U.sha256_bytes(cap_text.encode("utf-8"))},
        "plotted_values": list(PLOT_VALUES),
        "source_files": [{"path": p, "sha256": h}
                         for p, h in sorted(files.items())],
        "tool_versions": {"python": platform.python_version(),
                          "matplotlib": matplotlib.__version__,
                          "numpy": np.__version__},
        "elapsed_s": round(time.time() - t0, 3),
    }
    U.write_json(outdir / "figures_manifest.json", manifest)
    print("built fig4 layout_ok", meta["layout_check"]["ok"],
          "markers", meta["layout_check"]["n_markers"],
          "texts", meta["layout_check"]["n_texts"],
          "ticks", meta["layout_check"]["n_tick_labels"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=U.REAL_RESULTS)
    ap.add_argument("--pad", default=U.F6A_PATH)
    ap.add_argument("--outdir", default=str(U.OUT2_DIR))
    args = ap.parse_args()
    build(args.results, args.pad, Path(args.outdir))


if __name__ == "__main__":
    main()
