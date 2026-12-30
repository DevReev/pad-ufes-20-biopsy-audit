#!/usr/bin/env python3
"""figures_clean.py -- Paper 0 fix5b clean publication figures.

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen;
DEVIATIONS rows 7-8)

Re-renders Figures 1-4 of Paper 0 to runs/paper0/fix5b/figures/ as PDF and
300-dpi PNG. The plotted arrays are identical to fix4: the payloads are loaded
through the fix4 verified-input chain (same pins, same sha256 checks, same
t10_figures payload builders and fix2 mechanism loader) and every value is
compared bitwise with runs/paper0/fix4/figures_manifest.json before writing.

Changes relative to fix4 (no number changes):
  * no internal stamp ("RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED");
  * no internal footers (protocol banner / status labels), no protocol hash
    lines;
  * no subtitles naming internal tasks or labels not plotted in that figure;
  * overlaps fixed (fig1 value labels clear of error bars and zero line,
    b3-fold value label shown, fig3 legend moved clear of the ConvNeXt
    t=10 points, fig4A zoomed to the plotted AUROC range);
  * wording "seen before protocol freeze" kept for b3-fold and cx-11.

CLI:
  python3 scripts/paper0/fix5b/figures_clean.py \
      --inputs-root runs/paper0 --out-dir runs/paper0/fix5b
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
MEDCV_ROOT = HERE.parents[2]
FIX4_DIR = HERE.parent / "fix4"
if str(FIX4_DIR) not in sys.path:
    sys.path.insert(0, str(FIX4_DIR))

import fix4_common as C  # noqa: E402
import figures_publication as F  # noqa: E402

T10 = F.T10
SEEN_BEFORE = C.SEEN_BEFORE
LABEL_HEADER = (
    "POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; "
    "results seen; DEVIATIONS rows 7-8)"
)
TASK_ID = "p0-fix5b"

FORBIDDEN_TEXT = ("NON-COMMERCIAL", "NEVER SHIPPED", "EXPLORATORY", "DEV DATA")

FIGURE_STEMS = {
    "fig1": "fig1_primary_delta_select",
    "fig2": "fig2_delta_select_backbones_poolings",
    "fig3": "fig3_duplicate_analyses",
    "fig4": "fig4_mechanism_auc_contrast",
}
FIGURE_TITLES = {
    "fig1": "Figure 1. Primary Delta_select and per-partition split "
            "(mean over 10 patient-level partitions)",
    "fig2": "Figure 2. Delta_select across backbones and poolings "
            "(95% CI, mean over 10 patient-level partitions)",
    "fig3": "Figure 3. Duplicate analyses: Delta_select across analyses, "
            "backbones, pHash thresholds and poolings",
    "fig4": "Figure 4. Mechanism: AUROC positives vs removed negatives "
            "against positives vs retained negatives, and contrast by "
            "negative diagnosis",
}


class CleanError(RuntimeError):
    """Fail-closed error."""


def _require(cond, msg):
    if not cond:
        raise CleanError(msg)


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Payloads (identical to fix4: same verified-input chain)
# --------------------------------------------------------------------------- #
def load_payloads(inputs_root="runs/paper0"):
    pins = T10.load_pins(None)
    data, fix1_records = T10.load_verified_inputs(inputs_root, pins)
    fig_data = T10.build_figure_data(data)
    fix2_path = Path(inputs_root) / "fix2" / "tables.json"
    mech = F.load_fix2_mechanism(fix2_path, data["grid"])
    fig4_payload, fig4_trace = F.build_fig4_payload_and_trace(mech)
    traces = {
        "fig1": fig_data["fig1"]["trace"],
        "fig2": fig_data["fig2"]["trace"],
        "fig3": fig_data["fig3"]["trace"],
        "fig4": fig4_trace,
    }
    derived = {
        "fig1": fig_data["fig1"]["derived"],
        "fig2": fig_data["fig2"]["derived"],
        "fig3": fig_data["fig3"]["derived"],
        "fig4": [],
    }
    payloads = {
        "fig1": fig_data["fig1"]["payload"],
        "fig2": fig_data["fig2"]["payload"],
        "fig3": fig_data["fig3"]["payload"],
        "fig4": fig4_payload,
    }
    return {
        "pins": pins,
        "fix1_records": fix1_records,
        "payloads": payloads,
        "traces": traces,
        "derived": derived,
        "mech": mech,
        "fix2_path": fix2_path,
    }


# --------------------------------------------------------------------------- #
# Clean drawing functions
# --------------------------------------------------------------------------- #
def _no_forbidden_metadata(meta):
    for k, v in meta.items():
        s = str(v).upper()
        for bad in FORBIDDEN_TEXT:
            _require(bad not in s,
                     "internal text %r leaked into PDF metadata %s" % (bad, k))


def _clean_metadata(title):
    meta = {
        "Title": title,
        "Author": "Paper 0",
        "Subject": "PAD-UFES-20 patient-level evaluation; frozen protocol v1.0",
        "Keywords": "PAD-UFES-20; AUROC; patient-level bootstrap; Delta_select",
        "Creator": "scripts/paper0/fix5b/figures_clean.py",
    }
    _no_forbidden_metadata(meta)
    return meta


def _save_clean(fig, stem, figures_dir, title):
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figures_dir / ("%s.pdf" % stem)
    png_path = figures_dir / ("%s.png" % stem)
    fig.savefig(pdf_path, format="pdf", metadata=_clean_metadata(title))
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    out = {}
    for key, p in (("pdf", pdf_path), ("png", png_path)):
        b = p.read_bytes()
        _require(len(b) > 0, "empty figure output %s" % C.display_path(p))
        if key == "pdf":
            for bad in FORBIDDEN_TEXT:
                _require(bad.encode() not in b,
                         "internal text %r found in %s"
                         % (bad, C.display_path(p)))
        out[key] = {
            "path": C.display_path(p),
            "bytes": len(b),
            "sha256": hashlib.sha256(b).hexdigest(),
        }
    return out


def draw_fig1(payload):
    p = payload
    fig = plt.figure(figsize=(13.5, 8.2))
    ax1 = fig.add_axes([0.075, 0.13, 0.37, 0.63])
    ax2 = fig.add_axes([0.545, 0.13, 0.43, 0.63])

    est_labels = {
        "delta_select": "Delta_select\n(A - A-restricted)",
        "delta_images": "Delta_images\n(A-restricted - B)",
        "delta_train": "Delta_train\n(B - C)",
    }
    ests = list(T10.DELTA_ESTIMANDS)
    x = np.arange(len(ests), dtype=float)
    y = [p["estimands"][e]["point"] for e in ests]
    lo = [p["estimands"][e]["ci"][0] for e in ests]
    hi = [p["estimands"][e]["ci"][1] for e in ests]
    yerr = [[y[i] - lo[i] for i in range(len(ests))],
            [hi[i] - y[i] for i in range(len(ests))]]
    ax1.axhline(0.0, color="#444444", linewidth=1.0, linestyle="--", zorder=1)
    ax1.errorbar(x, y, yerr=yerr, fmt="o", color="#1f4e79",
                 ecolor="#1f4e79", elinewidth=1.8, capsize=5,
                 markersize=8, zorder=3)
    for xi, yi in zip(x, y):
        ax1.annotate("%.3f" % yi, (xi, yi), textcoords="offset points",
                     xytext=(11, 0), ha="left", va="center", fontsize=8.8)
    ax1.set_xlim(-0.45, 2.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([est_labels[e] for e in ests], fontsize=9.0)
    ax1.set_ylabel("Protocol estimate (95% CI), mean over 10 partitions",
                   fontsize=9.0)
    ax1.set_title("A. Primary protocol estimates "
                  "(DINOv2-B/14 reference, max pooling)", fontsize=10)
    all_lo = min(lo)
    all_hi = max(hi)
    pad = max(0.008, (all_hi - all_lo) * 0.18)
    ax1.set_ylim(all_lo - pad, all_hi + pad)
    ax1.grid(axis="y", alpha=0.25)

    parts = p["partitions"]
    xs = np.arange(len(parts), dtype=float)
    pts = [q["point"] for q in parts]
    seen_label = T10.SEEN_LABEL
    pre_idx = [i for i, q in enumerate(parts) if q["label"] != seen_label]
    seen_idx = [i for i, q in enumerate(parts) if q["label"] == seen_label]
    if seen_idx:
        s = seen_idx[0]
        ax2.axvspan(s - 0.5, s + 0.5, color="#d9d9d9", alpha=0.65, zorder=0)
        ax2.axvline(s - 0.5, color="#666666", linewidth=1.0,
                    linestyle=":", zorder=1)
    ax2.plot([xs[i] for i in pre_idx], [pts[i] for i in pre_idx],
             "o", color="#1f4e79", markersize=7, zorder=3,
             label="patient-level partitions")
    if seen_idx:
        ax2.plot([xs[i] for i in seen_idx], [pts[i] for i in seen_idx],
                 "s", color="#8c1c13", markersize=8, zorder=3,
                 label="b3-fold (%s; excluded from primary)" % SEEN_BEFORE)
    for i in pre_idx + seen_idx:
        ax2.annotate("%.3f" % pts[i], (xs[i], pts[i]),
                     textcoords="offset points", xytext=(0, 10),
                     ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(xs)
    xtl = []
    for i, q in enumerate(parts):
        if q["label"] == seen_label:
            xtl.append(q["salt"])
        else:
            xtl.append("Split %d" % (i + 1))
    ax2.set_xticklabels(xtl, fontsize=8.4, rotation=35, ha="right")
    ax2.set_ylabel("Delta_select (point estimate; single partition)", fontsize=9.0)
    ax2.set_title("B. Per-partition Delta_select "
                  "(DINOv2-B/14 reference, max pooling)", fontsize=10)
    span_lo = min(pts)
    span_hi = max(pts)
    pad2 = max(0.0015, (span_hi - span_lo) * 0.55)
    ax2.set_ylim(span_lo - pad2 * 2.6, span_hi + pad2 * 1.8)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.8, loc="lower left", frameon=False)

    fig.suptitle(
        "Figure 1. Primary Delta_select (mean over 10 patient-level "
        "partitions) and per-partition split",
        fontsize=12.8, fontweight="bold", y=0.975)
    header = (
        "Primary: DINOv2-B/14 reference, max pooling; mean over 10 "
        "patient-level partitions.\n"
        "Delta_select = %.4f (95%% CI %.4f to %.4f); positive in %d/10 "
        "partitions.\n"
        "Protocol backbones with positive mean Delta_select (max pooling): "
        "%d/3.  b3-fold: %s, excluded from the primary estimate."
        % (p["estimands"]["delta_select"]["point"],
           p["estimands"]["delta_select"]["ci"][0],
           p["estimands"]["delta_select"]["ci"][1],
           p["sign_pos_10"], p["three_backbone"]["max"]["n_pos"],
           SEEN_BEFORE)
    )
    fig.text(0.005, 0.915, header, fontsize=8.8, ha="left", va="top",
             linespacing=1.35)
    return fig


def draw_fig2(payload):
    p = payload
    rows = p["rows"]
    fig, ax = plt.subplots(figsize=(13.5, 8.0))
    fig.subplots_adjust(left=0.36, right=0.965, top=0.79, bottom=0.13)

    n = len(rows)
    ys = [n - 1 - i for i in range(n)]
    supp_ys = [ys[i] for i, r in enumerate(rows) if r["supplementary"]]
    if supp_ys:
        ax.axhspan(min(supp_ys) - 0.45, max(supp_ys) + 0.45, color="#e6e6e6",
                   alpha=0.7, zorder=0)
        ax.text(0.985, (min(supp_ys) + max(supp_ys)) / 2.0,
                "supplementary\n(seen before\nprotocol freeze)",
                transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8.0, fontweight="bold",
                color="#555555")
    markers = {"max": "o", "mean": "s"}
    colors = {"max": "#1f4e79", "mean": "#b35c00"}
    ax.axvline(0.0, color="#444444", linewidth=1.0, linestyle="--", zorder=1)
    for y, r in zip(ys, rows):
        pt = r["point"]
        lo, hi = r["ci"]
        c = colors[r["pooling"]]
        ax.errorbar([pt], [y], xerr=[[pt - lo], [hi - pt]],
                    fmt=markers[r["pooling"]], color=c, ecolor=c,
                    elinewidth=1.6, capsize=4.5, markersize=7, zorder=3)
        ax.annotate("%.4f [%.4f, %.4f]" % (pt, lo, hi), (pt, y),
                    textcoords="offset points", xytext=(0, 10),
                    ha="center", va="bottom", fontsize=8)
    ylabels = []
    for r in rows:
        suffix = ("  [supplementary; %s]" % SEEN_BEFORE
                  if r["supplementary"] else "")
        ylabels.append("%s | %s%s" % (r["label"], r["pooling"], suffix))
    ax.set_yticks(ys)
    ax.set_yticklabels(ylabels, fontsize=8.0)
    all_lo = min(min(r["ci"]) for r in rows)
    all_hi = max(max(r["ci"]) for r in rows)
    pad = max(0.005, (all_hi - all_lo) * 0.15)
    ax.set_xlim(min(0.0, all_lo) - pad, max(0.0, all_hi) + pad)
    ax.set_ylim(-0.45, n - 0.25)
    ax.set_xlabel("Delta_select: mean over 10 patient-level partitions "
                  "(95% CI)", fontsize=9.5)
    ax.grid(axis="x", alpha=0.25)
    s_max = p["signs"]["max"]
    s_mean = p["signs"]["mean"]
    label_of = {r["backbone"]: r["label"] for r in rows}
    sub = (
        "Protocol backbones (max pooling): mean Delta_select positive for "
        "%d/3 (%s %s, %s %s, %s %s); mean pooling: %d/3 positive.\n"
        "Supplementary %s row: %s; excluded from the 3-backbone sign summary."
        % (s_max["n_pos"],
           label_of["dinov2ref"], s_max["signs"]["dinov2ref"],
           label_of["clip"], s_max["signs"]["clip"],
           label_of["convnext"], s_max["signs"]["convnext"],
           s_mean["n_pos"],
           label_of[T10.SUPPLEMENTARY_BACKBONE], SEEN_BEFORE)
    )
    fig.text(0.005, 0.915, sub, fontsize=8.5, ha="left", va="top",
             linespacing=1.35)
    fig.suptitle(
        "Figure 2. Delta_select across backbones and poolings "
        "(95% CI, mean over 10 patient-level partitions)",
        fontsize=13, fontweight="bold", y=0.975)
    return fig


def draw_fig3(payload):
    p = payload
    cells = p["cells"]
    analyses = list(T10.DUP_ANALYSES)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 8.2), sharey=True)
    fig.subplots_adjust(left=0.21, right=0.98, top=0.78, bottom=0.14,
                        wspace=0.10)
    markers = {"max": "o", "mean": "s"}
    colors = {"max": "#1f4e79", "mean": "#b35c00"}
    xlo = min(cell["delta_select"] for cell in cells)
    xhi = max(cell["delta_select"] for cell in cells)
    pad = max(0.005, (xhi - xlo) * 0.15)
    groups = []
    for bb in T10.DUP_BACKBONES:
        for thr in T10.DUP_THRESHOLDS:
            groups.append((bb, thr))
    ys = list(range(len(groups)))[::-1]
    titles = {
        "group_aware": "Group-aware folds (single partition)",
        "duplicate_collapsed": "Duplicate-collapsed data (single partition)",
    }
    pool_offsets = {"max": 0.16, "mean": -0.16}
    for ax, analysis in zip(axes, analyses):
        sub = [c for c in cells if c["analysis"] == analysis]
        ax.axvline(0.0, color="#444444", linewidth=1.0, linestyle="--",
                   zorder=1)
        for y, (bb, thr) in zip(ys, groups):
            for pooling in T10.POOLINGS:
                match = [c for c in sub if c["backbone"] == bb
                         and c["threshold"] == thr and c["pooling"] == pooling]
                _require(len(match) == 1,
                         "fig3 missing cell for %s %s %s %s"
                         % (analysis, bb, thr, pooling))
                val = match[0]["delta_select"]
                ax.plot([val], [y + pool_offsets[pooling]],
                        markers[pooling], color=colors[pooling],
                        markersize=6.5, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels(["%s | t=%d" % (T10.BACKBONE_LABELS[bb], thr)
                            for bb, thr in groups], fontsize=8.5)
        ax.set_xlim(min(0.0, xlo) - pad, max(0.0, xhi) + pad)
        ax.set_xlabel("Delta_select (point estimate only; single partition)",
                      fontsize=9.2)
        ax.set_title(titles[analysis], fontsize=10)
        ax.grid(axis="x", alpha=0.25)
    handles = [plt.Line2D([], [], marker=markers[pl], linestyle="",
                          color=colors[pl], markersize=7, label=pl)
               for pl in T10.POOLINGS]
    axes[0].legend(handles=handles, fontsize=8.5, loc="lower left",
                   frameon=False, title="Pooling", title_fontsize=8.5)
    fig.suptitle(
        "Figure 3. Duplicate analyses: Delta_select across analyses, "
        "backbones, pHash thresholds and poolings",
        fontsize=13, fontweight="bold", y=0.975)
    header = (
        "Supplementary robustness: group-aware folds and duplicate-collapsed "
        "data at pHash Hamming thresholds 6, 8 and 10,\n"
        "for the three protocol backbones and both poolings, on a single "
        "patient-level partition. No confidence interval is defined for "
        "single-partition cells."
    )
    fig.text(0.005, 0.915, header, fontsize=8.5, ha="left", va="top",
             linespacing=1.35)
    return fig


def draw_fig4(payload):
    p = payload
    rows = p["rows"]
    dx_rows = p["by_diagnosis"]
    colors = {
        "dinov2ref": "#1f4e79",
        "clip": "#b35c00",
        "convnext": "#2e7d32",
        "dinov2cx11": "#7b5aa6",
    }
    markers = {"max": "o", "mean": "s"}
    short_name = {
        "dinov2ref": "DINOv2-B/14 ref",
        "clip": "CLIP ViT-B/16",
        "convnext": "ConvNeXt-Base",
        "dinov2cx11": "DINOv2-B/14 cx-11",
    }

    fig = plt.figure(figsize=(15.0, 8.8))
    ax1 = fig.add_axes([0.06, 0.13, 0.35, 0.60])
    ax2 = fig.add_axes([0.63, 0.13, 0.28, 0.60])

    # Panel A: zoomed AUROC scatter (min-max bars).
    x_min = min(r["retained"]["min"] for r in rows)
    x_max = max(r["retained"]["max"] for r in rows)
    y_min = min(r["removed"]["min"] for r in rows)
    y_max = max(r["removed"]["max"] for r in rows)
    xpad = (x_max - x_min) * 0.10
    ypad = (y_max - y_min) * 0.10
    for r in rows:
        bb = r["backbone"]
        c = colors[bb]
        m = markers[r["pooling"]]
        x = r["retained"]["mean"]
        y = r["removed"]["mean"]
        xerr = [[x - r["retained"]["min"]], [r["retained"]["max"] - x]]
        yerr = [[y - r["removed"]["min"]], [r["removed"]["max"] - y]]
        filled = bb != T10.SUPPLEMENTARY_BACKBONE
        ax1.errorbar([x], [y], xerr=xerr, yerr=yerr, fmt=m, color=c,
                     ecolor=c, elinewidth=1.4, capsize=3.5, markersize=9,
                     markerfacecolor=c if filled else "white",
                     markeredgecolor=c, markeredgewidth=1.8, zorder=3)
    ax1.set_xlim(x_min - xpad, x_max + xpad)
    ax1.set_ylim(y_min - ypad, y_max + ypad)
    ax1.set_xlabel("AUROC: positives vs retained negatives\n"
                   "(mean over 10 patient-level partitions; min-max bars)",
                   fontsize=8.8)
    ax1.set_ylabel("AUROC: positives vs removed negatives\n"
                   "(mean over 10 patient-level partitions; min-max bars)",
                   fontsize=8.8)
    ax1.set_title("A. Positives vs removed and vs retained negatives (zoom)",
                  fontsize=10)
    ax1.grid(alpha=0.25)
    bb_handles = [plt.Line2D([], [], marker="o", linestyle="",
                             markerfacecolor=colors[bb],
                             markeredgecolor=colors[bb],
                             markersize=7,
                             label=T10.BACKBONE_LABELS[bb]
                             + (" (suppl.)"
                                if bb == T10.SUPPLEMENTARY_BACKBONE else ""))
                  for bb in T10.BACKBONES]
    pl_handles = [plt.Line2D([], [], marker=markers[pl], linestyle="",
                             color="#333333", markersize=7,
                             markerfacecolor="white", label=pl)
                  for pl in T10.POOLINGS]
    ax1.legend(handles=bb_handles + pl_handles, fontsize=7.2,
               loc="lower right", frameon=False)

    # Panel B: removed-vs-retained AUC contrast by negative diagnosis.
    groups = [(r["backbone"], r["pooling"]) for r in rows]
    n = len(groups)
    ys = [n - 1 - i for i in range(n)]
    y_of = {g: y for g, y in zip(groups, ys)}
    dx_colors = {"ACK": "#1f4e79", "NEV": "#b35c00", "SEK": "#2e7d32"}
    dx_markers = {"ACK": "o", "NEV": "s", "SEK": "^"}
    offsets = {"ACK": -0.18, "NEV": 0.0, "SEK": 0.18}
    ax2.axvline(0.0, color="#444444", linewidth=1.0, linestyle="--",
                zorder=1)
    for r in dx_rows:
        g = (r["backbone"], r["pooling"])
        y = y_of[g] + offsets[r["diagnosis"]]
        ax2.plot([r["contrast"]], [y], dx_markers[r["diagnosis"]],
                 color=dx_colors[r["diagnosis"]], markersize=6.5, zorder=3)
    ax2.set_yticks(ys)
    ylabels = []
    for bb, pooling in groups:
        suff = " (suppl.)" if bb == T10.SUPPLEMENTARY_BACKBONE else ""
        ylabels.append("%s | %s%s" % (short_name[bb], pooling, suff))
    ax2.set_yticklabels(ylabels, fontsize=8.3)
    ax2.set_xlabel("AUROC contrast: positives vs removed negatives minus\n"
                   "positives vs retained negatives\n"
                   "(mean over 10 patient-level partitions, by diagnosis)",
                   fontsize=8.3)
    ax2.set_title("B. Removed-vs-retained AUROC contrast by negative diagnosis",
                  fontsize=10)
    all_c = [r["contrast"] for r in dx_rows]
    lo = min(min(all_c), 0.0)
    hi = max(max(all_c), 0.0)
    pad = max(0.01, (hi - lo) * 0.15)
    ax2.set_xlim(lo - pad, hi + pad)
    ax2.grid(axis="x", alpha=0.25)
    dx_handles = [plt.Line2D([], [], marker=dx_markers[d], linestyle="",
                             color=dx_colors[d], markersize=7, label=d)
                  for d in ("ACK", "NEV", "SEK")]
    fig.legend(handles=dx_handles, fontsize=8.2, loc="center left",
               bbox_to_anchor=(0.92, 0.43), frameon=False,
               title="negative diagnosis", title_fontsize=8.2)

    fig.suptitle(
        "Figure 4. Mechanism: AUROC positives vs removed negatives against "
        "positives vs retained negatives,\nand contrast by negative diagnosis",
        fontsize=12.5, fontweight="bold", y=0.975)
    header = (
        "Mechanism identity: Delta_select = (590/730) x (AUROC positives vs "
        "removed negatives - AUROC positives vs retained negatives).\n"
        "Values are means over 10 patient-level partitions; bars in A are "
        "min-max across partitions. (suppl.) = supplementary backbone "
        "DINOv2-B/14 cx-11, %s." % SEEN_BEFORE
    )
    fig.text(0.005, 0.925, header, fontsize=8.5, ha="left", va="top",
             linespacing=1.35)
    return fig


DRAWERS = {"fig1": draw_fig1, "fig2": draw_fig2,
           "fig3": draw_fig3, "fig4": draw_fig4}


# --------------------------------------------------------------------------- #
# Plotted values recorded for the fix4-equivalence test
# --------------------------------------------------------------------------- #
def extract_plotted(payloads):
    f1 = payloads["fig1"]
    f2 = payloads["fig2"]
    f3 = payloads["fig3"]
    f4 = payloads["fig4"]
    fig1 = {
        "estimands": {
            k: {"point": v["point"], "ci": list(v["ci"])}
            for k, v in f1["estimands"].items()
        },
        "partitions": [
            {"salt": q["salt"], "point": q["point"],
             "is_seen": q["label"] == T10.SEEN_LABEL}
            for q in f1["partitions"]
        ],
        "sign_pos_10": f1["sign_pos_10"],
        "three_backbone": {
            pl: {
                "n_pos": f1["three_backbone"][pl]["n_pos"],
                "signs": {
                    bb: {"point": s["point"], "sign": s["sign"]}
                    for bb, s in f1["three_backbone"][pl]["signs"].items()
                },
            }
            for pl in f1["three_backbone"]
        },
    }
    fig2 = {
        "rows": [
            {"backbone": r["backbone"], "pooling": r["pooling"],
             "label": r["label"], "supplementary": r["supplementary"],
             "point": r["point"], "ci": list(r["ci"])}
            for r in f2["rows"]
        ],
        "signs": f2["signs"],
    }
    fig3 = {
        "ci_note": f3["ci_note"],
        "cells": [
            {"cell_id": c["cell_id"], "analysis": c["analysis"],
             "backbone": c["backbone"], "threshold": c["threshold"],
             "pooling": c["pooling"], "delta_select": c["delta_select"]}
            for c in f3["cells"]
        ],
    }
    fig4 = {
        "rows": [
            {
                "backbone": r["backbone"], "backbone_label": r["backbone_label"],
                "pooling": r["pooling"], "supplementary": r["supplementary"],
                "removed": dict(r["removed"]), "retained": dict(r["retained"]),
                "contrast": r["contrast"], "delta_select": r["delta_select"],
                "fraction_removed": r["fraction_removed"],
                "n_positives": r["n_positives"],
                "n_removed_negatives": r["n_removed_negatives"],
                "n_retained_negatives": r["n_retained_negatives"],
            }
            for r in f4["rows"]
        ],
        "by_diagnosis": [
            {
                "backbone": r["backbone"], "backbone_label": r["backbone_label"],
                "pooling": r["pooling"], "diagnosis": r["diagnosis"],
                "supplementary": r["supplementary"],
                "auc_pos_vs_removed": r["auc_pos_vs_removed"],
                "auc_pos_vs_retained": r["auc_pos_vs_retained"],
                "contrast": r["contrast"],
                "n_removed": r["n_removed"], "n_retained": r["n_retained"],
            }
            for r in f4["by_diagnosis"]
        ],
    }
    return {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4}


def _sanitize_derived(derived_list):
    out = []
    for d in derived_list:
        item = dict(d)
        item["label"] = str(d.get("label", "")).replace(
            "pre-specified", "protocol")
        item["formula"] = str(d.get("formula", ""))
        out.append(item)
    return out


# --------------------------------------------------------------------------- #
# Captions (journal-style plain text)
# --------------------------------------------------------------------------- #
def build_captions(outputs):
    lines = [
        "Paper 0 - figure captions",
        "",
        "Dataset: PAD-UFES-20 (public, de-identified smartphone skin-lesion "
        "images; Mendeley Data DOI 10.17632/zr7vgbcyr2.1, CC BY 4.0). "
        "Cohorts: full cohort n = 1,373 patients (643 positive, 730 "
        "negative; 2,298 images); biopsy-restricted cohort n = 783 patients "
        "(643 positive, 140 negative; 1,342 biopsied images; 1,478 images of "
        "these patients in the A-restricted arm). Unit of analysis: patient; "
        "all images of a patient stay in one fold.",
        "",
        "Confidence intervals (Figures 1-2): patient bootstrap, seed "
        "20261220, 5,000 draws; each draw resamples the 1,373 patients once "
        "with replacement and is applied across all 10 patient-level "
        "partitions, then averaged; 95% percentile interval, conditional on "
        "the fitted out-of-fold scores (no refitting). No confidence "
        "interval is defined for single-partition cells (Figure 3). Figure 4 "
        "shows means over the 10 partitions with min-max bars in panel A.",
        "",
        "The b3-fold partition and the DINOv2-B/14 cx-11 (cx-11 pipeline) "
        "backbone are seen before protocol freeze. All other values come "
        "from the frozen protocol v1.0.",
        "",
        "Values are unchanged from the previous figure release "
        "(runs/paper0/fix4/figures/); the full per-value trace and source "
        "sha256 are in runs/paper0/fix5b/figures_manifest.json.",
        "",
    ]
    caps = {
        "fig1": (
            "Figure 1. Primary selection estimand and per-partition split. "
            "(A) Protocol estimates with 95% CI for Delta_select = AUROC(A) "
            "- AUROC(A-restricted), Delta_images = AUROC(A-restricted) - "
            "AUROC(B), and Delta_train = AUROC(B) - AUROC(C) for the "
            "DINOv2-B/14 reference encoder with max pooling (mean over 10 "
            "patient-level partitions; full cohort n = 1,373 patients, "
            "biopsy-restricted cohort n = 783). (B) Per-partition "
            "Delta_select point estimates for the 10 partitions (splits 1-10) "
            "and the b3-fold partition (red square; seen before protocol "
            "freeze, excluded from the primary estimate and from the mean "
            "and CI). Source: runs/paper0/fix1-t3/out/"
            "protocol_bootstrap__dinov2ref__max.json (panel A and splits "
            "1-10) and runs/paper0/fix1-t3/out/dinov2ref__b3-fold__max.json "
            "(b3-fold)."
        ),
        "fig2": (
            "Figure 2. Delta_select across backbones and poolings. Mean "
            "Delta_select over 10 patient-level partitions with protocol 95% "
            "CI for each backbone x pooling combination: DINOv2-B/14 "
            "reference, CLIP ViT-B/16 and ConvNeXt-Base (protocol backbones), "
            "and DINOv2-B/14 cx-11 (supplementary; seen before protocol "
            "freeze; excluded from the 3-backbone sign summary), with max "
            "(circles) and mean (squares) patient pooling. Cohorts as in "
            "Figure 1. Source files: runs/paper0/fix1-t3/out/"
            "protocol_bootstrap__dinov2ref__{max,mean}.json, "
            "runs/paper0/fix1-t4/out/protocol_bootstrap__clip__{max,mean}.json, "
            "runs/paper0/fix1-t5/out/protocol_bootstrap__convnext__{max,mean}.json, "
            "runs/paper0/fix1-t6/out/protocol_bootstrap__dinov2cx11__{max,mean}.json."
        ),
        "fig3": (
            "Figure 3. Duplicate sensitivity analyses. Delta_select point "
            "estimates for group-aware folds (left) and duplicate-collapsed "
            "data (right) at pHash Hamming thresholds 6, 8 and 10, for the "
            "three protocol backbones and both poolings (max, circles; mean, "
            "squares), on a single patient-level partition. There are 36 "
            "cells (2 analyses x 3 backbones x 3 thresholds x 2 poolings); "
            "no confidence interval is defined for single-partition cells. "
            "Cohorts as in Figure 1; duplicate-collapsed counts are reported "
            "in runs/paper0/fix1-t7/. Source: runs/paper0/fix1-t7/out/"
            "cells/*.json (one JSON per cell)."
        ),
        "fig4": (
            "Figure 4. Mechanism: negative case-mix separation. Panel A: "
            "mean AUROC of positives against removed negatives (y-axis) "
            "against mean AUROC of positives against retained negatives "
            "(x-axis) over 10 patient-level partitions, with min-max bars, "
            "for each backbone x pooling (open markers: DINOv2-B/14 cx-11, "
            "supplementary, seen before protocol freeze). The "
            "identity Delta_select = (590/730) x (y - x) relates the two "
            "axes (590 removed and 140 retained negatives, 643 positives). "
            "Panel B: mean removed-vs-retained AUROC contrast (positives vs "
            "removed negatives minus positives vs retained negatives) by "
            "negative diagnosis ACK / NEV / SEK over the 10 partitions, for "
            "each backbone x pooling (8 rows x 3 diagnoses = 24 points). "
            "Source: runs/paper0/fix2/tables.json, which aggregates the 10 "
            "per-partition fix1-t3..t6 configuration JSONs; the underlying "
            "config files and their sha256 are listed in "
            "runs/paper0/fix5b/figures_manifest.json."
        ),
    }
    for key in ("fig1", "fig2", "fig3", "fig4"):
        o = outputs[key]
        lines += [caps[key], ""]
        lines.append(
            "Files: PDF %s (sha256 %s); PNG %s (sha256 %s)."
            % (o["files"]["pdf"]["path"], o["files"]["pdf"]["sha256"],
               o["files"]["png"]["path"], o["files"]["png"]["sha256"])
        )
        lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Equivalence with fix4
# --------------------------------------------------------------------------- #
def compare_with_fix4(outputs, fix4_manifest_path=None):
    if fix4_manifest_path is None:
        fix4_manifest_path = MEDCV_ROOT / "runs" / "paper0" / "fix4" / \
            "figures_manifest.json"
    fix4 = json.loads(Path(fix4_manifest_path).read_text(encoding="utf-8"))
    report = {"fix4_manifest": C.display_path(fix4_manifest_path),
              "fix4_manifest_sha256": _sha256_file(fix4_manifest_path),
              "checks": {}, "all_equal": True}
    for key in ("fig1", "fig2", "fig3", "fig4"):
        f4_out = fix4["outputs"][key]
        ours = outputs[key]
        # Trace items: compare every label's value, source path, sha and path.
        f4_trace = {(t["label"], t["json_path"]): t for t in f4_out["trace"]}
        our_trace = {(t["label"], t["json_path"]): t for t in ours["trace"]}
        trace_equal = (len(f4_trace) == len(our_trace)
                       and set(f4_trace) == set(our_trace))
        n_trace = 0
        if trace_equal:
            for k, t in our_trace.items():
                u = f4_trace[k]
                if not (t["value"] == u["value"]
                        and t["source_path"] == u["source_path"]
                        and t["source_sha256"] == u["source_sha256"]):
                    trace_equal = False
                    break
                n_trace += 1
        # Derived values: compare numeric values and sources in order.
        f4_der = f4_out.get("derived", [])
        our_der = ours.get("derived", [])
        derived_equal = (len(f4_der) == len(our_der))
        if derived_equal:
            for a, b in zip(f4_der, our_der):
                if a.get("value") != b.get("value"):
                    derived_equal = False
                    break
                if a.get("sources") != b.get("sources"):
                    derived_equal = False
                    break
        report["checks"][key] = {
            "n_trace": len(our_trace),
            "trace_values_sources_equal_fix4": bool(trace_equal),
            "n_derived": len(our_der),
            "derived_values_sources_equal_fix4": bool(derived_equal),
        }
        if not (trace_equal and derived_equal):
            report["all_equal"] = False
    _require(report["all_equal"], "plotted values differ from fix4 manifest")
    return report


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
def run(inputs_root="runs/paper0", out_dir="runs/paper0/fix5b"):
    t0 = time.time()
    loaded = load_payloads(inputs_root)
    payloads = loaded["payloads"]

    out_dir = Path(out_dir)
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = {}
    for key in ("fig1", "fig2", "fig3", "fig4"):
        fig = DRAWERS[key](payloads[key])
        files = _save_clean(fig, FIGURE_STEMS[key], figures_dir,
                            FIGURE_TITLES[key])
        outputs[key] = {
            "stem": FIGURE_STEMS[key],
            "title": FIGURE_TITLES[key],
            "files": files,
            "trace": loaded["traces"][key],
            "derived": _sanitize_derived(loaded["derived"][key]),
        }

    eq = compare_with_fix4(outputs)

    generated = C.utc_now()
    captions_text = build_captions(outputs)
    captions_path = figures_dir / "CAPTIONS.md"
    C.write_text_atomic(captions_path, captions_text)

    plotted = extract_plotted(payloads)
    manifest = {
        "header": LABEL_HEADER,
        "task": TASK_ID,
        "slug": TASK_ID,
        "generated_utc": generated,
        "publication_figures": True,
        "internal_banner_in_figures": False,
        "protocol_sha256": C.PROTOCOL_SHA256,
        "figures_dir": C.display_path(figures_dir),
        "n_fix1_input_files": len(loaded["fix1_records"]),
        "fix2_tables": loaded["mech"]["fix2_tables"],
        "fix2_checked_source_files":
            len(loaded["mech"]["checked_source_files"]),
        "captions": {
            "path": C.display_path(captions_path),
            "bytes": int(captions_path.stat().st_size),
            "sha256": _sha256_file(captions_path),
        },
        "outputs": outputs,
        "plotted": plotted,
        "fix4_equivalence": eq,
        "checks": {
            "all_fix1_inputs_sha256_verified": True,
            "fix2_sources_sha256_verified": True,
            "fix2_values_cross_checked_against_fix1_grids": True,
            "all_plots_read_from_json": True,
            "every_plotted_value_has_source": True,
            "internal_stamp_absent": True,
            "internal_footer_absent": True,
            "exploratory_banner_absent": True,
            "protocol_banner_absent": True,
            "protocol_hash_absent_from_figures": True,
            "seen_wording_b3_fold_and_cx11": SEEN_BEFORE,
            "data_identical_to_fix4": bool(eq["all_equal"]),
            "n_trace_values": {k: len(loaded["traces"][k])
                               for k in ("fig1", "fig2", "fig3", "fig4")},
        },
        "tool_versions": {
            "python": platform.python_version(),
            "matplotlib": matplotlib.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    probs = T10.assert_aggregate_only(manifest, max_list=5000)
    _require(not probs, "manifest not aggregate-only: %s" % probs[:3])
    manifest_path = out_dir / "figures_manifest.json"
    C.write_json_atomic(manifest_path, manifest)
    print("clean publication figures OK: figures=4 traces=%s elapsed_s=%.3f"
          % (manifest["checks"]["n_trace_values"],
             round(time.time() - t0, 3)))
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Paper 0 fix5b clean publication figures (JSON only)")
    ap.add_argument("--inputs-root", default="runs/paper0")
    ap.add_argument("--out-dir", default="runs/paper0/fix5b")
    args = ap.parse_args(argv)
    try:
        run(args.inputs_root, args.out_dir)
        return 0
    except CleanError as exc:
        print("FIX5B_ERROR: %s" % exc, file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print("FIX5B_ERROR: %s: %s" % (type(exc).__name__, exc),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
