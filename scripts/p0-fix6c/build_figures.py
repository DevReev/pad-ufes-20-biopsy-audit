#!/usr/bin/env python3
"""build_figures.py -- Paper 0 p0-fix6c publication figures (Stage 1 + 1b).

Reads aggregate JSON/markdown sources only (no labels, features, images or
per-patient rows). Writes PDF (vector) and 300-dpi PNG at 170 mm design
width to runs/paper0/p0-fix6c/figures/, figures/CAPTIONS.md and
figures_manifest.json.

Stage 1b changes (coordinator figure check, 2026-12-29):
  * Fig 1: panel B shows Arm A only, no per-point labels, legend below;
  * Fig 2: colour encodes the arm only (Arm A blue, Arm C vermilion), the
    earlier-pipeline rows are dropped, the x axis is extended left so no
    interval is cut; series offsets leave the row centre free for Arm S;
  * Fig S1: left route inset (not clipped), dashed post-protocol box;
  * Fig S2: right panel titled "Duplicate-collapsed data", grey note moved
    to CAPTIONS.md;
  * Fig S3: both legends outside the axes, panel A wider, diagnoses in full;
  * all: mathtext subscripts for delta labels, true minus signs, half-up
    rounding from the full-precision value;
  * automated layout check: no legend or text box overlaps a plotted marker
    and none leaves the figure canvas.

CLI: python3 scripts/paper0/p0-fix6c/build_figures.py
"""
from __future__ import annotations

import json
import platform
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

import sources_util as U  # noqa: E402
from sources_util import S, jget  # noqa: E402

OUT = U.OUT_DIR
FIGDIR = U.FIG_DIR
WIDTH_IN = 170.0 / 25.4  # 170 mm design width
DPI = 300

# Okabe-Ito colour-blind-safe palette
BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREEN = "#009E73"
ORANGE = "#E69F00"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
GREY = "#595959"
LIGHT_GREY = "#E6E6E6"
BLACK = "#000000"

# mathtext delta labels (real subscripts, Greek delta glyph)
DSEL = r"$\Delta_{\mathrm{select}}$"
DIMG = r"$\Delta_{\mathrm{images}}$"
DTRN = r"$\Delta_{\mathrm{train}}$"

BACKBONE_SHORT = {
    "dinov2ref": "DINOv2-B/14 ref.",
    "clip": "CLIP ViT-B/16",
    "convnext": "ConvNeXt-Base",
    "dinov2cx11": "DINOv2-B/14 earlier pipeline",
}
BACKBONE_LONG = {
    "dinov2ref": "DINOv2-B/14 reference",
    "clip": "CLIP ViT-B/16",
    "convnext": "ConvNeXt-Base",
    "dinov2cx11": "DINOv2-B/14 earlier pipeline",
}
BB_ORDER = ["dinov2ref", "clip", "convnext", "dinov2cx11"]
BB_PROTOCOL = ["dinov2ref", "clip", "convnext"]
BB_COLOR = {
    "dinov2ref": BLUE,
    "clip": VERMILLION,
    "convnext": GREEN,
    "dinov2cx11": PURPLE,
}
ARM_COLOR = {"A": BLUE, "C": VERMILLION, "S": GREEN}
POOL_MARKER = {"max": "o", "mean": "s"}
DIAG_FULL = {
    "ACK": "Actinic keratosis",
    "NEV": "Melanocytic naevus",
    "SEK": "Seborrhoeic keratosis",
}
DIAG_COLOR = {"ACK": BLUE, "NEV": VERMILLION, "SEK": GREEN}
DIAG_MARKER = {"ACK": "o", "NEV": "s", "SEK": "^"}

PLOT_VALUES: list[dict] = []


def fnum(v, nd: int) -> str:
    """Half-up rounding from the full-precision value; true minus sign."""
    return U.fmt_float(v, nd)


def _log(label, value, relpath, key):
    s = S(relpath)
    PLOT_VALUES.append({"label": label, "value": value,
                        "file": relpath, "key": key, "sha256": s.sha256})
    return value


def rcparams():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 7.4,
        "axes.labelsize": 7.4,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.9,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.35,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.autolayout": False,
    })


def collect_text(fig) -> list[str]:
    out = []
    for t in fig.findobj(Text):
        s = t.get_text()
        if s:
            out.append(str(s))
    return out


# --------------------------------------------------------------------------- #
# Automated layout check: no legend/text overlaps a plotted marker; nothing
# leaves the figure canvas.
# --------------------------------------------------------------------------- #
def _marker_boxes(fig):
    """Display-space boxes of every plotted marker (not error-bar caps)."""
    r = None
    boxes = []
    for ax in fig.axes:
        for line in ax.lines:
            mk = line.get_marker()
            if mk in (None, "None", "", " ", "_", "|"):
                continue
            if not line.get_visible():
                continue
            ms = float(line.get_markersize())
            if ms <= 0:
                continue
            xy = line.get_xydata()
            if len(xy) == 0:
                continue
            pts = line.get_transform().transform(xy)
            half = (ms / 2.0 + line.get_markeredgewidth() / 2.0) * fig.dpi / 72.0
            for (x, y) in pts:
                if not (np.isfinite(x) and np.isfinite(y)):
                    continue
                boxes.append(Bbox.from_extents(x - half, y - half,
                                               x + half, y + half))
    return boxes


def layout_report(fig) -> dict:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    tol = 1.0
    markers = _marker_boxes(fig)

    legends = list(fig.legends)
    for ax in fig.axes:
        if ax.get_legend() is not None:
            legends.append(ax.get_legend())
    legend_text_ids = set()
    for lg in legends:
        for t in lg.get_texts():
            legend_text_ids.add(id(t))
        tt = lg.get_title()
        if tt is not None:
            legend_text_ids.add(id(tt))

    # tick labels whose tick location is outside the axis view are never drawn
    hidden_tick_text = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in list(axis.get_major_ticks()) + list(axis.get_minor_ticks()):
                loc = tick.get_loc()
                if loc is None or loc < lo - 1e-12 or loc > hi + 1e-12:
                    hidden_tick_text.add(id(tick.label1))
                    hidden_tick_text.add(id(tick.label2))

    texts = []
    for t in fig.findobj(Text):
        if id(t) in legend_text_ids or id(t) in hidden_tick_text:
            continue
        if not t.get_visible() or not t.get_text().strip():
            continue
        texts.append((t.get_text().replace("\n", " ")[:44],
                      t.get_window_extent(renderer)))

    def intersects(a, b):
        return (min(a.x1, b.x1) - max(a.x0, b.x0) > 1.0 and
                min(a.y1, b.y1) - max(a.y0, b.y0) > 1.0)

    violations = []
    for i, lg in enumerate(legends):
        bb = lg.get_window_extent(renderer)
        if not (bb.x0 >= -tol and bb.y0 >= -tol and
                bb.x1 <= W + tol and bb.y1 <= H + tol):
            violations.append({"kind": "legend_outside_figure", "which": i,
                               "bbox": [round(v, 1) for v in bb.extents]})
        for j, mb in enumerate(markers):
            if intersects(bb, mb):
                violations.append({"kind": "legend_over_marker",
                                   "legend": i, "marker": j})
    for txt, bb in texts:
        if not (bb.x0 >= -tol and bb.y0 >= -tol and
                bb.x1 <= W + tol and bb.y1 <= H + tol):
            violations.append({"kind": "text_outside_figure", "text": txt,
                               "bbox": [round(v, 1) for v in bb.extents]})
        for j, mb in enumerate(markers):
            if intersects(bb, mb):
                violations.append({"kind": "text_over_marker", "text": txt,
                                   "marker": j})
    return {"ok": not violations, "violations": violations[:25],
            "n_markers": len(markers), "n_texts": len(texts),
            "n_legends": len(legends)}


def save_fig(fig, stem: str, title: str) -> dict:
    report = layout_report(fig)
    if not report["ok"]:
        plt.close(fig)
        raise RuntimeError(f"layout check failed for {stem}: "
                           f"{report['violations']}")
    FIGDIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGDIR / f"{stem}.pdf"
    png_path = FIGDIR / f"{stem}.png"
    metadata = {
        "Title": title,
        "Author": "Paper 0",
        "Subject": "PAD-UFES-20 patient-level evaluation; frozen protocol v1.0",
        "Keywords": "PAD-UFES-20; patient-level bootstrap; supplementary figure",
        "Creator": "p0-fix6c build_figures",
    }
    txt = collect_text(fig)
    fig.savefig(pdf_path, format="pdf", metadata=metadata)
    fig.savefig(png_path, format="png", dpi=DPI)
    plt.close(fig)
    out = {}
    for kind, p in (("pdf", pdf_path), ("png", png_path)):
        raw = p.read_bytes()
        rel = (str(p.relative_to(U.MEDCV)) if p.is_relative_to(U.MEDCV)
               else str(p))
        out[kind] = {"path": rel, "bytes": len(raw),
                     "sha256": U.sha256_bytes(raw)}
    return {"stem": stem, "title": title, "files": out, "text": txt,
            "layout_check": report}


# --------------------------------------------------------------------------- #
# Fig 1: primary estimates and per-partition Arm A gap
# --------------------------------------------------------------------------- #
def build_fig1() -> dict:
    pb_path = "runs/paper0/fix1-t3/out/protocol_bootstrap__dinov2ref__max.json"
    pb = S(pb_path).json()
    est_names = ["delta_select", "delta_images", "delta_train"]
    ests = {}
    for e in est_names:
        v = pb["estimands"][e]
        ests[e] = {
            "point": _log(f"fig1.panelA.{e}.point", v["point"], pb_path,
                          f"estimands.{e}.point"),
            "ci": [_log(f"fig1.panelA.{e}.ci_lo", v["ci"][0], pb_path,
                        f"estimands.{e}.ci.0"),
                   _log(f"fig1.panelA.{e}.ci_hi", v["ci"][1], pb_path,
                        f"estimands.{e}.ci.1")],
        }
    salts = list(pb["partition_salts"])
    assert len(salts) == 10
    arm_a = [_log(f"fig1.panelB.A.{s}",
                  pb["estimands"]["delta_select"]["per_partition_point"][s],
                  pb_path, f"estimands.delta_select.per_partition_point.{s}")
             for s in salts]
    exp_path = "runs/paper0/fix1-t3/out/dinov2ref__b3-fold__max.json"
    exp_val = _log("fig1.panelB.exploratory.A",
                   S(exp_path).json()["primary_delta_select"]["point"],
                   exp_path, "primary_delta_select.point")

    fig = plt.figure(figsize=(WIDTH_IN, 3.35), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.40], wspace=0.10)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # ---- Panel A ----
    labels_a = [f"{DSEL}\n(A − A-restricted)",
                f"{DIMG}\n(A-restricted − B)",
                f"{DTRN}\n(B − C)"]
    ypos = np.arange(len(est_names))[::-1].astype(float)
    xv = [ests[e]["point"] for e in est_names]
    lo = [ests[e]["ci"][0] for e in est_names]
    hi = [ests[e]["ci"][1] for e in est_names]
    ax1.axvline(0.0, color=GREY, linewidth=0.7, linestyle="--", zorder=1)
    ax1.errorbar(xv, ypos,
                 xerr=[np.array(xv) - np.array(lo), np.array(hi) - np.array(xv)],
                 fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.1,
                 capsize=2.5, markersize=4.2, zorder=3)
    for yi, xi, li, hi_ in zip(ypos, xv, lo, hi):
        ax1.annotate(f"{fnum(xi, 3)}\n[{fnum(li, 3)}, {fnum(hi_, 3)}]",
                     (hi_, yi), textcoords="offset points", xytext=(6, 0),
                     ha="left", va="center", fontsize=5.9, color=BLACK)
    ax1.set_xlim(-0.05, 0.235)
    ax1.set_ylim(-0.6, 2.6)
    ax1.set_yticks(ypos)
    ax1.set_yticklabels(labels_a, fontsize=6.2)
    ax1.set_xlabel("Estimate (95% CI), mean over 10 partitions")
    ax1.set_title("A. Protocol estimates", loc="left", fontweight="bold")
    ax1.grid(axis="x")

    # ---- Panel B (Arm A only; no per-point labels; legend below) ----
    xs = np.arange(len(salts))
    ax2.axhline(0.0, color=GREY, linewidth=0.7, linestyle="--", zorder=1)
    ax2.plot(xs, arm_a, "o", color=BLUE, markersize=4.0, zorder=4,
             label="Arm A gap (A − A-restricted)")
    ax2.axvline(10.9, color=GREY, linewidth=0.6, linestyle=":", zorder=1)
    ax2.plot([11.9], [exp_val], "o", markerfacecolor="white",
             markeredgecolor=BLUE, markeredgewidth=1.0, markersize=4.0,
             zorder=4, label="exploratory partition (Arm A; excluded)")
    ax2.set_xticks(list(xs) + [11.9])
    ax2.set_xticklabels([str(i + 1) for i in range(10)] +
                        ["exploratory"], fontsize=6.1, rotation=0)
    ax2.set_xlabel("Patient-level partition")
    ax2.set_ylabel(f"{DSEL} (single partition, point estimate)")
    ax2.set_title("B. Per-partition gaps", loc="left", fontweight="bold")
    ax2.set_xlim(-0.6, 13.4)
    ymin = min(min(arm_a), 0.0)
    ymax = max(max(arm_a), exp_val)
    span = ymax - ymin
    ax2.set_ylim(ymin - 0.14 * span, ymax + 0.16 * span)
    ax2.grid(axis="y")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2,
               frameon=False, fontsize=5.7, handletextpad=0.35,
               columnspacing=0.9, borderaxespad=0.0)

    return save_fig(fig, "fig1_primary_estimates",
                    "Primary estimates and per-partition gaps")


# --------------------------------------------------------------------------- #
# Fig 2: gap by encoder and pooling (colour encodes the arm)
# --------------------------------------------------------------------------- #
def _fig2_data():
    f5_path = "runs/paper0/p0-fix5a/out/fix5a_results.json"
    f5 = S(f5_path).json()
    f6a_path = "runs/paper0/p0-fix6a/out/fix6a_results.json"
    f6a = S(f6a_path).json()
    rows = []
    for bb in BB_PROTOCOL:
        for pl in ("max", "mean"):
            task = {"dinov2ref": "fix1-t3", "clip": "fix1-t4",
                    "convnext": "fix1-t5"}[bb]
            p = f"runs/paper0/{task}/out/protocol_bootstrap__{bb}__{pl}.json"
            d = S(p).json()["estimands"]["delta_select"]
            a = {"point": _log(f"fig2.{bb}.{pl}.A.point", d["point"], p,
                               "estimands.delta_select.point"),
                 "ci": [_log(f"fig2.{bb}.{pl}.A.ci_lo", d["ci"][0], p,
                             "estimands.delta_select.ci.0"),
                        _log(f"fig2.{bb}.{pl}.A.ci_hi", d["ci"][1], p,
                             "estimands.delta_select.ci.1")]}
            k = f"item1_c_on_all.{bb}__{pl}.estimands.delta_select_C_all_restricted"
            cd = f5["item1_c_on_all"][f"{bb}__{pl}"]["estimands"][
                "delta_select_C_all_restricted"]
            c = {"point": _log(f"fig2.{bb}.{pl}.C.point", cd["point"],
                               f5_path, k + ".point"),
                 "ci": [_log(f"fig2.{bb}.{pl}.C.ci_lo", cd["ci"][0], f5_path,
                             k + ".ci.0"),
                        _log(f"fig2.{bb}.{pl}.C.ci_hi", cd["ci"][1], f5_path,
                             k + ".ci.1")]}
            sk = f"item2_estimates.cells.{bb}__{pl}.estimands.gap_S"
            sd = f6a["item2_estimates"]["cells"][f"{bb}__{pl}"]["estimands"]["gap_S"]
            s_ = {"point": _log(f"fig2.{bb}.{pl}.S.point", sd["point"],
                                f6a_path, sk + ".point"),
                  "ci": [_log(f"fig2.{bb}.{pl}.S.ci_lo", sd["ci"][0], f6a_path,
                              sk + ".ci.0"),
                         _log(f"fig2.{bb}.{pl}.S.ci_hi", sd["ci"][1], f6a_path,
                              sk + ".ci.1")]}
            rows.append({"backbone": bb, "pooling": pl, "A": a, "S": s_,
                         "C": c})
    return rows


def _fig2_figure(rows):
    fig = plt.figure(figsize=(WIDTH_IN, 3.85), layout="constrained")
    ax = fig.add_subplot(111)
    n = len(rows)
    ys = [n - 1 - i for i in range(n)]
    # Series offsets: Arm A above the row centre, Arm S at the centre, Arm C
    # below it; colour encodes the arm only.
    off = {"A": 0.22, "S": 0.0, "C": -0.22}
    markers = {"A": "o", "S": "D", "C": "s"}
    ax.axvline(0.0, color=GREY, linewidth=0.7, linestyle="--", zorder=1)
    all_lo = min(r[s]["ci"][0] for r in rows for s in ("A", "S", "C"))
    all_hi = max(r[s]["ci"][1] for r in rows for s in ("A", "S", "C"))
    for y, r in zip(ys, rows):
        for series in ("A", "S", "C"):
            d = r[series]
            col = ARM_COLOR[series]
            x = d["point"]
            xerr = [[x - d["ci"][0]], [d["ci"][1] - x]]
            ax.errorbar([x], [y + off[series]], xerr=xerr, fmt=markers[series],
                        color=col, ecolor=col, elinewidth=1.0, capsize=2.2,
                        markersize=(4.0 if series != "S" else 3.5), zorder=4)
            ax.annotate(
                f"{fnum(d['point'], 3)} [{fnum(d['ci'][0], 3)}, "
                f"{fnum(d['ci'][1], 3)}]",
                xy=(d["ci"][1], y + off[series]), xytext=(3, 0),
                textcoords="offset points", ha="left", va="center",
                fontsize=5.6, color=col)
    ax.set_yticks(ys)
    ax.set_yticklabels(
        [f"{BACKBONE_SHORT[r['backbone']]} · {r['pooling']}" for r in rows],
        fontsize=6.6)
    ax.set_xlim(all_lo - 0.025, all_hi + 0.145)
    ax.set_ylim(-0.62, n - 0.38)
    ax.set_xlabel(f"{DSEL} gap estimate, mean over 10 patient-level "
                  "partitions (95% CI)")
    ax.grid(axis="x")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=ARM_COLOR["A"],
                   markersize=4.2,
                   label=f"Arm A: {DSEL} = A − A-restricted"),
        plt.Line2D([], [], marker="D", linestyle="", color=ARM_COLOR["S"],
                   markersize=3.6,
                   label="Arm S: size-matched training control"),
        plt.Line2D([], [], marker="s", linestyle="", color=ARM_COLOR["C"],
                   markersize=4.0,
                   label=f"Arm C: {DSEL} like-for-like, all − biopsied patients"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3,
               frameon=False, fontsize=5.4, handletextpad=0.35,
               columnspacing=0.9)
    return fig, ax


def build_fig2() -> dict:
    rows = _fig2_data()
    fig, ax = _fig2_figure(rows)
    return save_fig(fig, "fig2_gap_by_encoder_and_pooling",
                    "Gap by encoder and pooling")


def _debug_build_fig2_colors():
    """Test helper: rebuild Fig 2 in memory and report marker colours."""
    rows = _fig2_data()
    fig, ax = _fig2_figure(rows)
    cols = [l.get_color() for l in ax.lines
            if l.get_marker() not in (None, "None", "", " ", "_", "|")
            and l.get_markersize() > 0]
    return fig, {"marker_colors": cols}


# --------------------------------------------------------------------------- #
# Fig 3: positives vs removed and vs retained negatives, Arms A, S, C
# --------------------------------------------------------------------------- #
F6A_PATH = "runs/paper0/p0-fix6a/out/fix6a_results.json"


def _fig3_data():
    f6a = S(F6A_PATH).json()
    cells = []
    for pl in ("max", "mean"):
        for bb in BB_PROTOCOL:
            cid = f"{bb}__{pl}"
            est = f"item2_estimates.cells.{cid}.estimands"
            vals = {}
            for arm, restr_key in (("A", "auroc_A_restricted"),
                                   ("S", "auroc_S_restricted"),
                                   ("C", "auroc_C_restricted")):
                for q, key in (("removed", f"auc_pos_vs_removed_{arm}"),
                               ("retained", restr_key)):
                    k = f"{est}.{key}.point"
                    vals[(arm, q)] = _log(f"fig3.{cid}.{arm}.{q}",
                                          jget(f6a, k), F6A_PATH, k)
            cells.append({"backbone": bb, "pooling": pl, "vals": vals})
    return cells


def _fig3_figure(cells):
    fig = plt.figure(figsize=(WIDTH_IN, 4.55), layout="constrained")
    gs = fig.add_gridspec(2, 3, wspace=0.10, hspace=0.22)
    axes = {}
    shared = None
    vals_all = [v for c in cells for v in c["vals"].values()]
    vmin, vmax = min(vals_all), max(vals_all)
    pad = (vmax - vmin) * 0.06
    for r, pl in enumerate(("max", "mean")):
        for cidx, bb in enumerate(BB_PROTOCOL):
            ax = fig.add_subplot(gs[r, cidx], sharey=shared)
            if shared is None:
                shared = ax
            axes[(pl, bb)] = ax
            cell = [c for c in cells
                    if c["backbone"] == bb and c["pooling"] == pl][0]
            for arm in ("A", "S", "C"):
                rem = cell["vals"][(arm, "removed")]
                ret = cell["vals"][(arm, "retained")]
                ax.plot([0, 1], [rem, ret], marker=("o" if arm == "A" else
                                                    "D" if arm == "S" else "s"),
                        linestyle="-", linewidth=0.9, color=ARM_COLOR[arm],
                        markersize=(3.6 if arm == "S" else 4.0), zorder=4)
            ax.set_xlim(-0.25, 1.25)
            ax.set_ylim(vmin - pad, vmax + pad)
            ax.set_xticks([0, 1])
            if r == 1:
                ax.set_xticklabels(["positives vs\nremoved", "positives vs\nretained"],
                                   fontsize=6.0)
            else:
                ax.tick_params(labelbottom=False)
            ax.set_title(f"{BACKBONE_SHORT[bb]} · {pl}", fontsize=6.4,
                         loc="center")
            ax.grid(axis="y")
            if cidx == 0:
                ax.set_ylabel("AUROC (mean over 10 partitions)", fontsize=6.3)
            else:
                ax.tick_params(labelleft=False)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="-", color=ARM_COLOR["A"],
                   markersize=3.8, label="Arm A"),
        plt.Line2D([], [], marker="D", linestyle="-", color=ARM_COLOR["S"],
                   markersize=3.4, label="Arm S (size-matched training control)"),
        plt.Line2D([], [], marker="s", linestyle="-", color=ARM_COLOR["C"],
                   markersize=3.8, label="Arm C (like-for-like)"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3,
               frameon=False, fontsize=5.7, handletextpad=0.4,
               columnspacing=1.0)
    return fig, axes


def build_fig3() -> dict:
    cells = _fig3_data()
    fig, axes = _fig3_figure(cells)
    return save_fig(fig, "fig3_removed_vs_retained",
                    "Removed vs retained negatives for Arms A, S and C")


def _debug_build_fig3_colors():
    """Test helper: rebuild Fig 3 in memory and report line colours."""
    cells = _fig3_data()
    fig, axes = _fig3_figure(cells)
    cols = []
    for ax in axes.values():
        for l in ax.lines:
            if l.get_marker() not in (None, "None", "", " ", "_", "|"):
                cols.append(l.get_color())
    return fig, {"line_colors": cols}


# --------------------------------------------------------------------------- #
# Fig S1: patient flow (with post-protocol box)
# --------------------------------------------------------------------------- #
def build_figS1() -> dict:
    p0_path = "runs/paper0/fix1-t8/out/p0r8_result.json"
    p0 = S(p0_path).json()

    def cval(pathend, label):
        k = "cohort." + pathend
        return _log(f"figS1.{label}", jget(p0, k), p0_path, k)

    n_pat = cval("n_patients", "n_patients")
    n_pos = cval("n_positive_patients", "n_positive")
    n_neg = cval("n_negative_patients", "n_negative")
    n_img = cval("n_images", "n_images")
    n_bpat = cval("n_biopsied_patients", "n_biopsied_patients")
    n_bpos = cval("n_biopsied_positive_patients", "n_biopsied_positive")
    n_bneg = cval("n_biopsied_negative_patients", "n_biopsied_negative")
    n_bimg = cval("n_biopsied_images", "n_biopsied_images")
    n_rem = cval("n_removed_negative_patients", "n_removed_negatives")
    cfg_path = "runs/paper0/fix1-t3/out/dinov2ref__p0-split-01__max.json"
    cfg = S(cfg_path).json()
    arm_counts = cfg["arm_counts"]
    ar_img_path = "arm_counts.A_restricted.n_images"
    n_ar_img = _log("figS1.A_restricted_images", jget(cfg, ar_img_path),
                    cfg_path, ar_img_path)
    rem_img_path = "tables.images_per_patient.groups.removed.n_images_total"
    n_rem_img = _log("figS1.removed_images", jget(p0, rem_img_path),
                     p0_path, rem_img_path)
    n_b_nonb = n_ar_img - n_bimg

    assert n_bpat + n_rem == n_pat and n_bpos == n_pos and n_bneg == n_neg - n_rem
    assert arm_counts["A"]["n_images"] == n_img
    assert arm_counts["A_restricted"]["n_images"] == n_ar_img
    assert arm_counts["B"]["n_images"] == n_bimg == arm_counts["C"]["n_images"]
    assert n_ar_img == n_bimg + n_b_nonb
    assert arm_counts["A"]["n_patients"] == n_pat
    assert arm_counts["A_restricted"]["n_patients"] == n_bpat

    fig = plt.figure(figsize=(WIDTH_IN, 4.05))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(-1.5, 102)
    ax.set_ylim(-1, 101)
    ax.axis("off")

    def box(x0, y0, x1, y1, lines, edge=GREY, lw=0.8, fs=6.8, lh=2.9,
            linestyle="-"):
        patch = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                               boxstyle="round,pad=0,rounding_size=1.2",
                               linewidth=lw, edgecolor=edge, facecolor="white",
                               linestyle=linestyle, zorder=2)
        ax.add_patch(patch)
        n = len(lines)
        total_h = (n - 1) * lh
        top = (y0 + y1) / 2.0 + total_h / 2.0
        for i, line in enumerate(lines):
            ax.text((x0 + x1) / 2.0, top - i * lh, line, ha="center",
                    va="center", fontsize=fs, zorder=3,
                    fontweight=("bold" if i == 0 else "normal"))

    def arrow(p0_, p1_):
        a = FancyArrowPatch(p0_, p1_, arrowstyle="-|>", mutation_scale=7,
                            linewidth=0.8, color=GREY, zorder=1,
                            shrinkA=0, shrinkB=0, clip_on=False)
        ax.add_patch(a)

    # Total box
    box(24, 76, 76, 97, [
        "PAD-UFES-20 patient-level cohort",
        f"{n_pat:,} patients ({n_pos} positive / {n_neg} negative)",
        f"{n_img:,} images",
    ], edge=BLUE, lw=1.0, fs=7.0, lh=3.1)
    # Biopsied / removed
    box(5, 47, 51, 68, [
        "Biopsied",
        f"{n_bpat} patients ({n_bpos} positive / {n_bneg} negative)",
        f"{n_ar_img:,} images of these patients:",
        f"{n_bimg:,} biopsied, {n_b_nonb} not biopsied",
    ], edge=GREEN, lw=1.0, fs=6.8, lh=2.9)
    box(59, 47, 97, 65, [
        "Not biopsied (removed negatives)",
        f"{n_rem} negative patients",
        f"{n_rem_img:,} images",
    ], edge=VERMILLION, lw=1.0, fs=6.8, lh=2.9)

    # Arms
    arm_y0, arm_y1 = 21, 41
    xs = [(4.0, 26.5), (28.2, 50.7), (52.4, 74.9), (76.6, 99.0)]
    arm_specs = [
        ["Arm A", "Trained and evaluated", "on all images of all",
         f"patients; {n_pat:,} patients",
         f"({n_pos} / {n_neg}), {n_img:,} images"],
        ["Arm A-restricted", "Arm A's fitted models, all",
         "images of the biopsied patients;",
         f"{n_bpat} patients ({n_bpos} / {n_bneg}),",
         f"{n_ar_img:,} images"],
        ["Arm B", "Arm A's fitted models,",
         "biopsied images only;",
         f"{n_bpat} patients ({n_bpos} / {n_bneg}),",
         f"{n_bimg:,} images"],
        ["Arm C", "Trained and evaluated on",
         "biopsied images only;",
         f"{n_bpat} patients ({n_bpos} / {n_bneg}),",
         f"{n_bimg:,} images"],
    ]
    for (x0, x1), lines_ in zip(xs, arm_specs):
        box(x0, arm_y0, x1, arm_y1, lines_, edge=BLUE, lw=0.9,
            fs=6.3, lh=3.0)

    # Dashed post-protocol box
    box(4, 2, 99, 15.5, [
        "Post-protocol",
        f"Arm C's models also tested on all {n_pat:,} patients; "
        "Arm S (size-matched training control) tested on all patients",
    ], edge=GREY, lw=0.9, fs=6.3, lh=3.4, linestyle=(0, (4, 2)))

    # Connectors
    ax.plot([50, 50], [76, 73.5], color=GREY, lw=0.8, zorder=1, clip_on=False)
    ax.plot([26, 77], [73.5, 73.5], color=GREY, lw=0.8, zorder=1, clip_on=False)
    arrow((26, 73.5), (26, 68))
    arrow((77, 73.5), (77, 65))
    # total -> Arm A along the left margin (inset from the figure edge)
    ax.plot([24, 1.2, 1.2], [86, 86, 31], color=GREY, lw=0.8, zorder=1,
            clip_on=False)
    arrow((1.2, 31), (4.0, 31))
    ax.text(2.5, 57.0, "all patients", rotation=90, fontsize=5.8,
            ha="center", va="center", color=GREY, zorder=3)
    # biopsied -> three arms (bus above the arm boxes)
    ax.plot([28, 28], [47, 43.5], color=GREY, lw=0.8, zorder=1)
    ax.plot([28, 87.8], [43.5, 43.5], color=GREY, lw=0.8, zorder=1)
    for cx in [(xs[1][0] + xs[1][1]) / 2.0,
               (xs[2][0] + xs[2][1]) / 2.0,
               (xs[3][0] + xs[3][1]) / 2.0]:
        arrow((cx, 43.5), (cx, arm_y1))

    return save_fig(fig, "figS1_patient_flow",
                    "Patient flow and analysis arms")


# --------------------------------------------------------------------------- #
# Fig S2: duplicate analyses
# --------------------------------------------------------------------------- #
def build_figS2() -> dict:
    cells = {}
    import glob
    cell_files = sorted(glob.glob(str(
        U.MEDCV / "runs/paper0/fix1-t7/out/cells/*.json")))
    assert len(cell_files) == 36
    for cf in cell_files:
        rel = str(Path(cf).relative_to(U.MEDCV))
        d = S(rel).json()
        key = (d["analysis"], d["backbone"], int(d["threshold"]), d["pooling"])
        cells[key] = {
            "value": _log(f"figS2.fix1.{key}",
                          d["primary_delta_select"]["point"], rel,
                          "primary_delta_select.point"),
            "file": rel,
        }
    g_path = "runs/paper0/p0-fix5c/out/dup_inner_grouped.json"
    g = S(g_path).json()
    grouped = {}
    for i, r in enumerate(g["rows"]):
        key = ("group_aware", r["backbone"], int(r["threshold"]), r["pooling"])
        grouped[key] = _log(
            f"figS2.grouped_inner.{key}", r["new"]["delta_select"], g_path,
            f"rows.{i}.new.delta_select")
    assert len(grouped) == 12
    assert sorted({k[2] for k in grouped}) == [8, 10]

    analyses = ["group_aware", "duplicate_collapsed"]
    titles = {"group_aware": "Group-aware folds",
              "duplicate_collapsed": "Duplicate-collapsed data"}
    thresholds = [6, 8, 10]
    groups = [(bb, t) for bb in BB_PROTOCOL for t in thresholds]

    fig = plt.figure(figsize=(WIDTH_IN, 3.95), layout="constrained")
    gs = fig.add_gridspec(1, 2, wspace=0.05)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    axes[1].sharey(axes[0])
    axes[1].tick_params(labelleft=False)
    all_vals = [v["value"] for v in cells.values()] + list(grouped.values())
    xlo, xhi = min(all_vals), max(all_vals)
    pad = (xhi - xlo) * 0.08
    ys = list(range(len(groups)))[::-1]
    pool_off = {"max": 0.15, "mean": -0.15}

    for ax, analysis in zip(axes, analyses):
        for y, (bb, t) in zip(ys, groups):
            for pl in ("max", "mean"):
                key = (analysis, bb, t, pl)
                col = BLUE if pl == "max" else VERMILLION
                marker = POOL_MARKER[pl]
                if analysis == "group_aware" and t in (8, 10):
                    val = grouped[key]
                    ax.plot([val], [y + pool_off[pl]], marker, color=col,
                            markersize=3.8, zorder=4,
                            markerfacecolor=col, markeredgecolor=col)
                else:
                    val = cells[key]["value"]
                    ax.plot([val], [y + pool_off[pl]], marker, color=col,
                            markersize=3.6, zorder=4,
                            markerfacecolor="white", markeredgecolor=col,
                            markeredgewidth=0.9)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{BACKBONE_SHORT[bb].replace(' ref.', ' ref')} · T = {t}"
                            for bb, t in groups], fontsize=6.0)
        ax.set_xlim(xlo - pad, xhi + pad)
        ax.set_xlabel(f"{DSEL} (point estimate only)", fontsize=6.5)
        ax.set_title(titles[analysis], loc="left", fontsize=7.2,
                     fontweight="bold")
        ax.grid(axis="x")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=BLUE, markersize=3.8,
                   label="max pooling — grouped inner folds"),
        plt.Line2D([], [], marker="s", linestyle="", color=VERMILLION,
                   markersize=3.8, label="mean pooling — grouped inner folds"),
        plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
                   markeredgecolor=BLUE, markersize=3.8,
                   label="max pooling — original values"),
        plt.Line2D([], [], marker="s", linestyle="", markerfacecolor="white",
                   markeredgecolor=VERMILLION, markersize=3.8,
                   label="mean pooling — original values"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2,
               frameon=False, fontsize=5.7, handletextpad=0.3,
               columnspacing=1.0)
    return save_fig(fig, "figS2_duplicate_analyses",
                    "Duplicate sensitivity analyses")


# --------------------------------------------------------------------------- #
# Fig S3: mechanism (Arm A scores)
# --------------------------------------------------------------------------- #
def build_figS3() -> dict:
    p = "runs/paper0/fix2/tables.json"
    t = S(p).json()
    rows = []
    for i, r in enumerate(t["mechanism"]["rows"]):
        bb, pl = r["backbone"], r["pooling"]
        rec = {"backbone": bb, "pooling": pl}
        for name, field in [
                ("removed_mean", "auc_pos_vs_removed_neg_mean"),
                ("removed_min", "auc_pos_vs_removed_neg_min"),
                ("removed_max", "auc_pos_vs_removed_neg_max"),
                ("retained_mean", "auc_pos_vs_retained_neg_mean"),
                ("retained_min", "auc_pos_vs_retained_neg_min"),
                ("retained_max", "auc_pos_vs_retained_neg_max")]:
            rec[name] = _log(f"figS3.A.{bb}.{pl}.{name}",
                             r[field]["value"], p,
                             f"mechanism.rows.{i}.{field}.value")
        rows.append(rec)
    diag_rows = []
    for i, r in enumerate(t["mechanism_by_negative_diagnosis"]["rows"]):
        k = f"mechanism_by_negative_diagnosis.rows.{i}"
        diag_rows.append({
            "backbone": r["backbone"], "pooling": r["pooling"],
            "diagnosis": r["diagnosis"],
            "contrast": _log(f"figS3.B.{r['backbone']}.{r['pooling']}.{r['diagnosis']}",
                             r["auc_contrast_mean_per_split"]["value"], p,
                             k + ".auc_contrast_mean_per_split.value"),
        })

    fig = plt.figure(figsize=(WIDTH_IN, 4.7), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.28, 1.0], wspace=0.10)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # ---- Panel A ----
    xmin = min(r["retained_min"] for r in rows)
    xmax = max(r["retained_max"] for r in rows)
    ymin = min(r["removed_min"] for r in rows)
    ymax = max(r["removed_max"] for r in rows)
    padx = (xmax - xmin) * 0.08
    pady = (ymax - ymin) * 0.08
    for r in rows:
        bb, pl = r["backbone"], r["pooling"]
        col = BB_COLOR[bb]
        supp = bb == "dinov2cx11"
        x, y = r["retained_mean"], r["removed_mean"]
        ax1.errorbar([x], [y],
                     xerr=[[x - r["retained_min"]], [r["retained_max"] - x]],
                     yerr=[[y - r["removed_min"]], [r["removed_max"] - y]],
                     fmt=POOL_MARKER[pl], color=col, ecolor=col, elinewidth=0.8,
                     capsize=2.0, markersize=4.4,
                     markerfacecolor=("white" if supp else col),
                     markeredgecolor=col,
                     markeredgewidth=(1.2 if supp else 0.6), zorder=4)
    ax1.set_xlim(xmin - padx, xmax + padx)
    ax1.set_ylim(ymin - pady, ymax + pady)
    ax1.set_xlabel("AUROC positives vs retained negatives\n"
                   "(mean; bars: min–max)", fontsize=6.6)
    ax1.set_ylabel("AUROC positives vs removed negatives\n"
                   "(mean; bars: min–max)", fontsize=6.6)
    ax1.set_title("A. Arm A scores: removed vs retained negatives",
                  loc="left", fontsize=7.0, fontweight="bold")
    ax1.grid(True)
    bb_handles = []
    for bb in BB_ORDER:
        col = BB_COLOR[bb]
        supp = bb == "dinov2cx11"
        lab = BACKBONE_LONG[bb] + (" (supplementary)" if supp else "")
        bb_handles.append(plt.Line2D(
            [], [], marker="o", linestyle="", color=col,
            markerfacecolor=("white" if supp else col),
            markeredgecolor=col, markersize=4.2, label=lab))
    pl_handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=GREY, markersize=4.2,
                   label="max pooling"),
        plt.Line2D([], [], marker="s", linestyle="", color=GREY, markersize=4.2,
                   label="mean pooling"),
    ]
    leg_a = fig.legend(handles=bb_handles + pl_handles,
                       loc="outside upper left", ncol=2, frameon=False,
                       fontsize=5.3, handletextpad=0.3, labelspacing=0.25,
                       columnspacing=0.9)

    # ---- Panel B ----
    group_pairs = [(bb, pl) for bb in BB_ORDER for pl in ("max", "mean")]
    n = len(group_pairs)
    ys = {g: n - 1 - i for i, g in enumerate(group_pairs)}
    ax2.axvspan(ys[("dinov2cx11", "max")] - 0.42,
                ys[("dinov2cx11", "mean")] + 0.42,
                color=LIGHT_GREY, zorder=0)
    ax2.axvline(0.0, color=GREY, lw=0.7, linestyle="--", zorder=1)
    diag_off = {"ACK": -0.18, "NEV": 0.0, "SEK": 0.18}
    for r in diag_rows:
        g = (r["backbone"], r["pooling"])
        d = r["diagnosis"]
        ax2.plot([r["contrast"]], [ys[g] + diag_off[d]],
                 DIAG_MARKER[d], color=DIAG_COLOR[d], markersize=3.9, zorder=4)
    ax2.set_yticks([ys[g] for g in group_pairs])
    ax2.set_yticklabels([
        f"{BACKBONE_SHORT[bb].replace(' ref.', ' ref')} · {pl}"
        + (" (suppl.)" if bb == "dinov2cx11" else "")
        for bb, pl in group_pairs], fontsize=5.9)
    ax2.set_xlabel("Contrast: positives vs removed\n"
                   "minus positives vs retained", fontsize=6.1)
    ax2.set_title("B. Contrast by diagnosis (Arm A)",
                  loc="left", fontsize=6.4, fontweight="bold")
    vals = [r["contrast"] for r in diag_rows]
    lo, hi = min(min(vals), 0.0), max(max(vals), 0.0)
    pad = (hi - lo) * 0.10
    ax2.set_xlim(lo - pad, hi + pad)
    ax2.set_ylim(-0.55, n - 0.45)
    ax2.grid(axis="x")
    d_handles = [plt.Line2D([], [], marker=DIAG_MARKER[d], linestyle="",
                            color=DIAG_COLOR[d], markersize=3.9,
                            label=DIAG_FULL[d])
                 for d in ("ACK", "NEV", "SEK")]
    fig.legend(handles=d_handles, loc="outside upper right", ncol=1,
               frameon=False, fontsize=5.4, handletextpad=0.3,
               labelspacing=0.25)
    return save_fig(fig, "figS3_mechanism",
                    "Mechanism: Arm A scores by negative class")


# --------------------------------------------------------------------------- #
# Captions (plain, self-contained, arms defined, no paths)
# --------------------------------------------------------------------------- #
def build_captions() -> tuple[str, str]:
    p0 = S("runs/paper0/fix1-t8/out/p0r8_result.json").json()
    c = p0["cohort"]
    cfg = S("runs/paper0/fix1-t3/out/dinov2ref__p0-split-01__max.json").json()
    pb = S("runs/paper0/fix1-t3/out/protocol_bootstrap__dinov2ref__max.json").json()
    n_pat = c["n_patients"]
    n_pos = c["n_positive_patients"]
    n_neg = c["n_negative_patients"]
    n_img = c["n_images"]
    n_bpat = c["n_biopsied_patients"]
    n_bpos = c["n_biopsied_positive_patients"]
    n_bneg = c["n_biopsied_negative_patients"]
    n_bimg = c["n_biopsied_images"]
    n_rem = c["n_removed_negative_patients"]
    n_rem_img = p0["tables"]["images_per_patient"]["groups"]["removed"]["n_images_total"]
    n_ar_img = cfg["arm_counts"]["A_restricted"]["n_images"]
    seed = pb["seed"]
    ndraws = pb["n_draws"]
    n_rem_neg = c["n_removed_negative_patients"]
    n_ret_neg = c["n_biopsied_negative_patients"]
    n_tot_neg = c["n_negative_patients"]
    b3_ref = S("runs/paper0/fix1-t3/out/dinov2ref__b3-fold__max.json").json()[
        "primary_delta_select"]["point"]
    b3_ear = S("runs/paper0/fix1-t6/out/dinov2cx11__b3-fold__max.json").json()[
        "primary_delta_select"]["point"]
    b3_ref_s = U.fmt_float(b3_ref, 3)
    b3_ear_s = U.fmt_float(b3_ear, 3)

    lines = [
        "# Paper 0 — figure captions",
        "",
        "**Dataset and cohorts (Figures 1–3, S1–S3).** PAD-UFES-20 (public "
        "dataset of smartphone skin-lesion photographs with clinical metadata; "
        "Mendeley Data DOI 10.17632/zr7vgbcyr2.1, CC BY 4.0). The unit of "
        "analysis is the patient; all images of a patient stay in one fold. "
        f"Full cohort: {n_pat:,} patients ({n_pos} positive, {n_neg} negative; "
        f"{n_img:,} images). Biopsy-restricted cohort: {n_bpat} patients "
        f"({n_bpos} positive, {n_bneg} negative; {n_ar_img:,} images of these "
        f"patients, of which {n_bimg:,} were biopsied). Removed (not biopsied) "
        f"negatives: {n_rem} patients ({n_rem_img:,} images).",
        "",
        "**Arms.** Arm A: classifier trained and evaluated on all images of "
        "all patients. Arm A-restricted: Arm A's fitted models evaluated on "
        "all images of the biopsied patients. Arm B: Arm A's fitted models "
        "evaluated on the biopsied images only of those patients. Arm C: "
        "classifier trained and evaluated on the biopsied images only. Arm S "
        "(post-protocol analysis, named in Figures 2, 3 and S1): size-matched "
        "training control whose training rows are Arm C's except that the "
        "biopsied-negative patients are replaced by the same number of "
        "negative patients drawn at random from all negative training "
        "patients; tested on all patients.",
        "",
        "**Gaps.** Δ<sub>select</sub> = AUROC(Arm A) − AUROC(Arm A-restricted); "
        "Δ<sub>images</sub> = AUROC(Arm A-restricted) − AUROC(Arm B); "
        "Δ<sub>train</sub> = AUROC(Arm B) − AUROC(Arm C). The gap for Arm S is "
        "the same form as the Arm C like-for-like gap: AUROC on all patients − "
        "AUROC on the biopsied patients. The Arm C like-for-like gap is "
        "AUROC(Arm C on all patients) − AUROC(Arm C on the biopsied patients); "
        "Table S11.4 gives the other Arm C form.",
        "",
        "**Confidence intervals (Figures 1 and 2).** 95% percentile patient "
        f"bootstrap: seed {seed}, {ndraws:,} draws; one patient resample per "
        "draw applied across all 10 patient-level partitions, then averaged; "
        "conditional on the fitted out-of-fold scores (no refitting). No "
        "confidence interval is defined for single-partition cells (Figure "
        "S2). The bars in Figure S3 are the minimum and maximum over the 10 "
        "partitions, not confidence intervals.",
        "",
        "**Figure 1. Primary selection estimand and per-partition gaps.** "
        "Panel A shows the three protocol estimates for the DINOv2-B/14 "
        "reference encoder with max pooling, mean over 10 patient-level "
        "partitions, with 95% CI: Δ<sub>select</sub>, Δ<sub>images</sub> and "
        "Δ<sub>train</sub> as defined above. Panel B shows Arm A's "
        "Δ<sub>select</sub> in each of the 10 protocol patient-level "
        "partitions (splits 1–10) and, to the right of the dotted line, on "
        "the partition used before the protocol (open marker; excluded from "
        "the mean and CI). The open marker shows the final model rerun on the "
        f"partition used before the protocol (gap {b3_ref_s}); the earlier "
        f"model gave about {b3_ear_s} on it. Neither contributes to the "
        "ten-partition estimate. Panel B shows Arm A only; Arm C is shown in "
        "Figure 2.",
        "",
        "**Figure 2. Gap by encoder and pooling.** Δ<sub>select</sub> "
        "(mean over the 10 patient-level partitions, 95% CI) for each encoder "
        "and pooling combination: DINOv2-B/14 reference, CLIP ViT-B/16 and "
        "ConvNeXt-Base with max and mean patient pooling, for the three arms "
        "Arm A, Arm S and Arm C. Colour encodes the arm: blue, Arm A gap "
        "(A − A-restricted); green, Arm S gap (size-matched training control); "
        "vermilion, Arm C gap in its like-for-like form (Arm C on all patients "
        "− Arm C on the biopsied patients). The earlier-pipeline encoder is "
        "supplementary: that pipeline had been used before the protocol on the "
        "previously used partition, and its results on the ten new partitions "
        "were obtained after the protocol was locked. It is not plotted; its "
        "values are in Supplementary Table S1. Both the Arm S and Arm C "
        "like-for-like gaps are post-protocol analyses.",
        "",
        "**Figure 3. Removed-versus-retained negatives for Arms A, S and C.** "
        "Six panels, one per encoder and pooling combination (DINOv2-B/14 "
        "reference, CLIP ViT-B/16 and ConvNeXt-Base; max and mean patient "
        "pooling). In each panel, for each arm, two points are joined by a "
        "line: the mean AUROC of positives against removed (not biopsied) "
        f"negatives ({n_rem_neg} patients) and the mean AUROC of positives "
        "against retained (biopsied) negatives "
        f"({n_ret_neg} patients), over the 10 patient-level partitions and "
        "over the Arm S draws (Arm S only). No confidence interval is drawn; "
        "values and confidence intervals are in Supplementary Table S11.2. "
        "Colours are the arm colours of Figure 2: blue, Arm A; green, Arm S; "
        "vermilion, Arm C (like-for-like). All scores are all-image patient "
        "scores; retained-negative AUROCs equal the restricted-cohort AUROCs.",
        "",
        "**Figure S1. Patient flow and analysis arms.** The full cohort of "
        f"{n_pat:,} patients ({n_pos} positive, {n_neg} negative; {n_img:,} "
        f"images) divides into {n_bpat} biopsied patients ({n_bpos} positive, "
        f"{n_bneg} negative; {n_ar_img:,} images of these patients, of which "
        f"{n_bimg:,} were biopsied) and {n_rem} not biopsied negative "
        f"patients ({n_rem_img:,} images). The four boxes below give the "
        "patients and images used by Arms A, A-restricted, B and C (arm "
        "definitions above). The dashed box lists the post-protocol "
        f"analyses: Arm C's models are also tested on all {n_pat:,} patients, "
        "and Arm S (size-matched training control) is tested on all patients.",
        "",
        "**Figure S2. Duplicate sensitivity analyses.** Δ<sub>select</sub> "
        "point estimates for group-aware folds (left) and duplicate-collapsed "
        "data (right) at pHash Hamming thresholds 6, 8 and 10, for the three "
        "protocol encoders and both poolings, on a single patient-level "
        "partition. Filled markers: grouped inner folds (group-aware panel, "
        "thresholds 8 and 10; rerun with inner cross-validation folds grouped "
        "by duplicate component). Open markers: original values with inner "
        "folds not grouped (threshold 6 in the group-aware panel, and the "
        "whole duplicate-collapsed panel, which was not rerun). No confidence "
        "interval is defined for single-partition cells.",
        "",
        "**Figure S3. Mechanism (Arm A scores).** All values use Arm A "
        "patient scores. Panel A: mean AUROC of positives against removed "
        "negatives (y axis) against mean AUROC of positives against retained "
        "negatives (x axis) over the 10 patient-level partitions, with "
        "min–max bars across partitions (the bars are the minimum and maximum "
        "over partitions, not confidence intervals), for each encoder and "
        "pooling; open markers: DINOv2-B/14 earlier pipeline (supplementary: "
        "that pipeline had been used before the protocol on the previously "
        "used partition, and its results on the ten new partitions were "
        "obtained after the protocol was locked). The identity "
        "Δ<sub>select</sub> = "
        f"({n_rem_neg}/{n_tot_neg}) × (difference between the two AUROCs) "
        f"relates the axes ({n_rem_neg} removed and {n_ret_neg} retained "
        f"negatives, {n_pos} positives). Panel B: mean removed-versus-retained "
        "AUROC contrast (positives vs removed negatives minus positives vs "
        "retained negatives) by negative diagnosis — Actinic keratosis (ACK), "
        "Melanocytic naevus (NEV) and Seborrhoeic keratosis (SEK) — for each "
        "encoder and pooling.",
        "",
    ]
    text = "\n".join(lines)
    return text, U.sha256_bytes(text.encode("utf-8"))


def main():
    t0 = time.time()
    rcparams()
    OUT.mkdir(parents=True, exist_ok=True)
    builders = [("fig1", build_fig1), ("fig2", build_fig2),
                ("fig3", build_fig3),
                ("figS1", build_figS1), ("figS2", build_figS2),
                ("figS3", build_figS3)]
    figs = {}
    for key, fn in builders:
        figs[key] = fn()
        print("built", key, figs[key]["stem"],
              "layout_ok", figs[key]["layout_check"]["ok"],
              "markers", figs[key]["layout_check"]["n_markers"])
    captions_text, captions_sha = build_captions()
    cap_path = FIGDIR / "CAPTIONS.md"
    cap_path.write_text(captions_text, encoding="utf-8")
    files = {}
    for v in PLOT_VALUES:
        files[v["file"]] = v["sha256"]
    manifest = {
        "task": "p0-fix6c",
        "stage": "4",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "design": {
            "width_mm": 170.0,
            "width_in": WIDTH_IN,
            "png_dpi": DPI,
            "font": "DejaVu Sans",
            "palette": "Okabe-Ito colour-blind-safe",
            "colours": {"blue": BLUE, "vermillion": VERMILLION,
                        "green": GREEN, "purple": PURPLE, "grey": GREY},
            "no_figure_number_titles": True,
            "delta_labels": "mathtext subscripts (real Greek delta)",
            "minus_sign": "U+2212 true minus",
            "rounding": "decimal half-up from the full-precision value",
        },
        "figures": figs,
        "captions": {
            "path": str(cap_path.relative_to(U.MEDCV)),
            "bytes": cap_path.stat().st_size,
            "sha256": captions_sha,
        },
        "plotted_values": PLOT_VALUES,
        "source_files": [{"path": p, "sha256": h}
                         for p, h in sorted(files.items())],
        "tool_versions": {
            "python": platform.python_version(),
            "matplotlib": matplotlib.__version__,
            "numpy": np.__version__,
        },
        "elapsed_s": round(time.time() - t0, 3),
    }
    path = OUT / "figures_manifest.json"
    path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print("wrote", path.relative_to(U.MEDCV), "figures=", len(figs),
          "values=", len(PLOT_VALUES), "captions=", cap_path.name,
          "elapsed_s=", manifest["elapsed_s"])


if __name__ == "__main__":
    main()
