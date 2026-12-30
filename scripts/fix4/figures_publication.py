#!/usr/bin/env python3
"""figures_publication.py -- Paper 0 fix4 publication figures (Mac, JSON only).

Paper 0, frozen protocol v1.0; pre-specified analysis
Internal banner (not printed on these publication figures):
  EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp: RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Re-renders the fix4 publication figures to <out-dir>/figures/ as PDF and
PNG, with the internal "EXPLORATORY - DEV DATA" banner removed. The internal
fix1-t10 and fix3 figures are left unchanged. adapts the fix3 code (which in
turn wraps scripts/paper0/rob/t10_figures.py):
  * fig1 overlaps fixed (header line 3 vs left-panel title; seen annotation
    vs the 0.102 point label);
  * one consistent wording for seen items inside the plots and in the
    footers: "seen before protocol freeze" for b3-fold and the cx-11 pipeline.

Writes <out-dir>/figures/CAPTIONS.md with captions (pre-specified analysis
under the frozen protocol v1.0) and the source file(s) for every plotted
value.

CLI:
  python3 scripts/paper0/fix4/figures_publication.py \
      --inputs-root runs/paper0 --out-dir runs/paper0/fix4 \
      [--pins-json PATH]
  python3 scripts/paper0/fix4/figures_publication.py --token-scan \
      --out-dir runs/paper0/fix4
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
matplotlib.rcParams["pdf.compression"] = 0
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import fix4_common as C  # noqa: E402

T10 = C.load_t10()

BACKBONES = T10.BACKBONES
PROTOCOL_BACKBONES = T10.PROTOCOL_BACKBONES
SUPPLEMENTARY_BACKBONE = T10.SUPPLEMENTARY_BACKBONE
BACKBONE_LABELS = T10.BACKBONE_LABELS
POOLINGS = T10.POOLINGS
PARTITIONS = T10.PRESPECIFIED_SALTS
STAMP = C.STAMP
BANNER = C.BANNER
PROTOCOL_BANNER = C.PROTOCOL_BANNER
PROTOCOL_SHA256 = C.PROTOCOL_SHA256
SUPP_LABEL = T10.SUPP_LABEL
SEEN_BEFORE = C.SEEN_BEFORE

DIAGNOSES = ("ACK", "NEV", "SEK")
FIG4_STEM = "fig4_mechanism_auc_contrast"
FIG4_TITLE = (
    "Figure 4. Mechanism: AUROC positives vs removed negatives against "
    "positives vs retained negatives, and removed-vs-retained AUC contrast "
    "by negative diagnosis"
)


class Fix4Error(RuntimeError):
    """Fail-closed error."""


def _require(cond, msg):
    if not cond:
        raise Fix4Error(msg)


def _number(value, what):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool),
             "%s is not numeric" % what)
    v = float(value)
    _require(math.isfinite(v), "%s is not finite" % what)
    return v


def _read_json(path, label):
    p = Path(path)
    _require(p.is_file(), "missing input %s (%s)" % (label, C.display_path(p)))
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Fix4Error("unparseable input %s: %s" % (label, exc))
    _require(isinstance(obj, dict), "input %s is not a JSON object" % label)
    probs = T10.assert_aggregate_only(obj, max_list=5000)
    _require(not probs, "%s is not aggregate-only: %s" % (label, probs[:3]))
    return obj


def _tagged_value(node, what):
    _require(isinstance(node, dict) and "value" in node,
             "%s is not a tagged value" % what)
    return _number(node["value"], what)


def _tagged_sources(node, what):
    _require(isinstance(node, dict) and isinstance(node.get("sources"), list),
             "%s has no sources list" % what)
    out = []
    for s in node["sources"]:
        _require(isinstance(s, dict) and isinstance(s.get("path"), str)
                 and isinstance(s.get("sha256"), str),
                 "%s source entry malformed" % what)
        out.append({
            "path": s["path"],
            "sha256": s["sha256"],
            "json_path": s.get("json_path", ""),
            "value": s.get("value"),
        })
    return out


def _resolve_project_path(path_str):
    p = Path(path_str)
    if p.is_absolute():
        return p
    return C.MEDCV_ROOT / p


# --------------------------------------------------------------------------- #
# Public footer / metadata (no internal EXPLORATORY banner)
# --------------------------------------------------------------------------- #
def publication_footer(fig, y=0.006):
    fig.text(0.005, y + 0.030, "Protocol: " + PROTOCOL_BANNER, fontsize=8.5,
             fontweight="bold", ha="left", va="bottom", color="#1f3b5c")
    fig.text(0.995, y + 0.030, "Stamp: " + STAMP, fontsize=8.5,
             fontweight="bold", ha="right", va="bottom", color="#7a1f1f")
    fig.text(0.005, y + 0.012,
             "Status labels: b3-fold = %s, excluded from primary  |  "
             "dinov2cx11 = %s (supplementary, cx-11 pipeline)"
             % (SEEN_BEFORE, SEEN_BEFORE),
             fontsize=8.0, ha="left", va="bottom", color="#444444")

def publication_pdf_metadata(title, creator):
    meta = {
        "Title": title,
        "Subject": "Protocol: %s | Stamp: %s" % (PROTOCOL_BANNER, STAMP),
        "Author": "medcv Paper 0 (p0-fix4 publication figure)",
        "Creator": creator,
        "Keywords": "pre-specified analysis; frozen protocol v1.0; "
                    "seen before protocol freeze; "
                    "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED",
    }
    for k, v in meta.items():
        _require("EXPLORATORY" not in str(v) and "DEV DATA" not in str(v),
                 "internal banner leaked into PDF metadata field %s" % k)
    return meta


def draw_t10_figure(draw_fn, payload, title):
    """Draw a fix1-t10 figure with the publication footer swapped in."""
    orig = T10._footer
    T10._footer = publication_footer
    try:
        fig = draw_fn(payload, title)
    finally:
        T10._footer = orig
    return fig


def save_publication_figure(fig, stem, figures_dir, title, creator):
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figures_dir / ("%s.pdf" % stem)
    png_path = figures_dir / ("%s.png" % stem)
    meta = publication_pdf_metadata(title, creator)
    fig.savefig(pdf_path, format="pdf", metadata=meta)
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    out = {}
    for key, p in (("pdf", pdf_path), ("png", png_path)):
        b = p.read_bytes()
        _require(len(b) > 0, "empty figure output %s" % C.display_path(p))
        if key == "pdf":
            _require(b"EXPLORATORY" not in b,
                     "internal banner text found in %s" % C.display_path(p))
            _require(b"DEV DATA" not in b,
                     "internal banner text found in %s" % C.display_path(p))
        out[key] = {
            "path": C.display_path(p),
            "bytes": len(b),
            "sha256": hashlib.sha256(b).hexdigest(),
        }
    return out


# --------------------------------------------------------------------------- #
# Figure 4: mechanism from fix2 tables (verified + cross-checked)
# --------------------------------------------------------------------------- #
def load_fix2_mechanism(fix2_path, grid):
    fix2_path = Path(fix2_path)
    obj = _read_json(fix2_path, "fix2 tables")
    fix2_sha = C.sha256_file(fix2_path)
    _require(obj.get("protocol_sha256") == PROTOCOL_SHA256,
             "fix2 tables protocol_sha256 mismatch")
    _require(obj.get("banner") == BANNER, "fix2 tables banner mismatch")
    _require(obj.get("stamp") == STAMP, "fix2 tables stamp mismatch")
    _require(obj.get("protocol_banner") == PROTOCOL_BANNER,
             "fix2 tables protocol_banner mismatch")
    mech = obj.get("mechanism")
    by_dx = obj.get("mechanism_by_negative_diagnosis")
    _require(isinstance(mech, dict) and isinstance(by_dx, dict),
             "fix2 tables missing mechanism tables")
    rows = mech.get("rows")
    dx_rows = by_dx.get("rows")
    _require(isinstance(rows, list) and len(rows) == len(BACKBONES)
             * len(POOLINGS),
             "fix2 mechanism rows not 4 backbones x 2 poolings")
    _require(isinstance(dx_rows, list)
             and len(dx_rows) == len(BACKBONES) * len(POOLINGS)
             * len(DIAGNOSES),
             "fix2 mechanism_by_negative_diagnosis rows not 8 x 3")

    # Verify every source sha256 recorded in the fix2 mechanism tables.
    hashed = {}
    checked_files = set()

    def check_sources(sources, label):
        for s in sources:
            p = _resolve_project_path(s["path"])
            _require(p.is_file(), "fix2 source missing: %s" % s["path"])
            if s["path"] not in hashed:
                hashed[s["path"]] = C.sha256_file(p)
            _require(hashed[s["path"]] == s["sha256"],
                     "%s source sha256 mismatch for %s"
                     % (label, s["path"]))
            checked_files.add(s["path"])

    # Index fix2 rows and cross-check against the verified fix1 grid.
    def grid_mean(bb, pooling, extractor):
        vals = [extractor(grid[bb][salt][pooling]["obj"])
                for salt in PARTITIONS]
        return (sum(vals) / len(vals), min(vals), max(vals))

    tol = 1e-9
    out_rows = []
    for r in rows:
        bb = r.get("backbone")
        pooling = r.get("pooling")
        _require(bb in BACKBONES and pooling in POOLINGS,
                 "fix2 mechanism row has bad backbone/pooling")
        what = "fix2 mechanism %s %s" % (bb, pooling)
        rem_node = r.get("auc_pos_vs_removed_neg_mean")
        ret_node = r.get("auc_pos_vs_retained_neg_mean")
        src_rem = _tagged_sources(rem_node, what)
        src_ret = _tagged_sources(ret_node, what)
        check_sources(src_rem, what)
        check_sources(src_ret, what)
        rem_mean = _tagged_value(rem_node, what + " removed mean")
        ret_mean = _tagged_value(ret_node, what + " retained mean")
        rem_min = _tagged_value(r.get("auc_pos_vs_removed_neg_min"),
                                what + " removed min")
        rem_max = _tagged_value(r.get("auc_pos_vs_removed_neg_max"),
                                what + " removed max")
        ret_min = _tagged_value(r.get("auc_pos_vs_retained_neg_min"),
                                what + " retained min")
        ret_max = _tagged_value(r.get("auc_pos_vs_retained_neg_max"),
                                what + " retained max")
        contrast_node = r.get("auc_difference_mean_per_split")
        src_contrast = _tagged_sources(contrast_node, what)
        check_sources(src_contrast, what)
        contrast = _tagged_value(contrast_node, what + " contrast")
        delta_node = r.get("delta_select_mean")
        src_delta = _tagged_sources(delta_node, what)
        check_sources(src_delta, what)
        delta_sel = _tagged_value(delta_node, what + " delta_select")

        # Cross-check against the verified per-config JSONs.
        gm_rem = grid_mean(bb, pooling,
                           lambda o: _number(
                               o["mechanism"]["auc_pos_vs_removed_neg"],
                               "auc_pos_vs_removed_neg"))
        gm_ret = grid_mean(bb, pooling,
                           lambda o: _number(
                               o["mechanism"]["auc_pos_vs_retained_neg"],
                               "auc_pos_vs_retained_neg"))
        gm_contrast = grid_mean(
            bb, pooling,
            lambda o: _number(o["mechanism"]["auc_pos_vs_removed_neg"],
                              "auc_pos_vs_removed_neg")
            - _number(o["mechanism"]["auc_pos_vs_retained_neg"],
                      "auc_pos_vs_retained_neg"))
        for name, pointer, from_grid in (
                ("removed mean", rem_mean, gm_rem[0]),
                ("removed min", rem_min, gm_rem[1]),
                ("removed max", rem_max, gm_rem[2]),
                ("retained mean", ret_mean, gm_ret[0]),
                ("retained min", ret_min, gm_ret[1]),
                ("retained max", ret_max, gm_ret[2]),
                ("contrast", contrast, gm_contrast[0])):
            _require(abs(pointer - from_grid) <= tol,
                     "%s %s %r != grid %r" % (what, name, pointer,
                                              from_grid))
        _require(abs((rem_mean - ret_mean) - contrast) <= tol,
                 "%s contrast != removed mean - retained mean" % what)
        out_rows.append({
            "backbone": bb,
            "backbone_label": BACKBONE_LABELS[bb],
            "pooling": pooling,
            "supplementary": bb == SUPPLEMENTARY_BACKBONE,
            "labels": r.get("labels", []),
            "registry_key": r.get("registry_key"),
            "removed": {"mean": rem_mean, "min": rem_min, "max": rem_max},
            "retained": {"mean": ret_mean, "min": ret_min, "max": ret_max},
            "contrast": contrast,
            "delta_select": delta_sel,
            "fraction_removed": _tagged_value(
                r.get("fraction_removed_590_of_730"),
                what + " fraction_removed"),
            "n_positives": int(_tagged_value(r.get("n_positives"),
                                             what + " n_positives")),
            "n_removed_negatives": int(_tagged_value(
                r.get("n_removed_negatives"), what + " n_removed")),
            "n_retained_negatives": int(_tagged_value(
                r.get("n_retained_negatives"), what + " n_retained")),
            "sources": {
                "removed": src_rem,
                "retained": src_ret,
                "contrast": src_contrast,
                "delta_select": src_delta,
            },
        })

    out_dx = []
    for r in dx_rows:
        bb = r.get("backbone")
        pooling = r.get("pooling")
        dx = r.get("diagnosis")
        _require(bb in BACKBONES and pooling in POOLINGS
                 and dx in DIAGNOSES,
                 "fix2 by-diagnosis row has bad coordinates")
        what = "fix2 mechanism_by_negative_diagnosis %s %s %s" % (
            bb, pooling, dx)
        con_node = r.get("auc_contrast_mean_per_split")
        src_con = _tagged_sources(con_node, what)
        check_sources(src_con, what)
        contrast = _tagged_value(con_node, what + " contrast")
        rem_node = r.get("auc_pos_vs_removed_mean")
        ret_node = r.get("auc_pos_vs_retained_mean")
        src_rem = _tagged_sources(rem_node, what)
        src_ret = _tagged_sources(ret_node, what)
        check_sources(src_rem, what)
        check_sources(src_ret, what)
        rem_mean = _tagged_value(rem_node, what + " removed mean")
        ret_mean = _tagged_value(ret_node, what + " retained mean")

        gm_rem = grid_mean(
            bb, pooling,
            lambda o: _number(
                o["mechanism"]["by_negative_diagnosis"][dx]
                ["auc_pos_vs_removed"],
                "by_negative_diagnosis.%s.auc_pos_vs_removed" % dx))
        gm_ret = grid_mean(
            bb, pooling,
            lambda o: _number(
                o["mechanism"]["by_negative_diagnosis"][dx]
                ["auc_pos_vs_retained"],
                "by_negative_diagnosis.%s.auc_pos_vs_retained" % dx))
        gm_con = grid_mean(
            bb, pooling,
            lambda o: _number(
                o["mechanism"]["by_negative_diagnosis"][dx]
                ["auc_pos_vs_removed"],
                "by_negative_diagnosis.%s.auc_pos_vs_removed" % dx)
            - _number(
                o["mechanism"]["by_negative_diagnosis"][dx]
                ["auc_pos_vs_retained"],
                "by_negative_diagnosis.%s.auc_pos_vs_retained" % dx))
        for name, pointer, from_grid in (
                ("removed mean", rem_mean, gm_rem[0]),
                ("retained mean", ret_mean, gm_ret[0]),
                ("contrast", contrast, gm_con[0])):
            _require(abs(pointer - from_grid) <= tol,
                     "%s %s %r != grid %r" % (what, name, pointer,
                                              from_grid))
        out_dx.append({
            "backbone": bb,
            "backbone_label": BACKBONE_LABELS[bb],
            "pooling": pooling,
            "diagnosis": dx,
            "supplementary": bb == SUPPLEMENTARY_BACKBONE,
            "registry_key": r.get("registry_key"),
            "auc_pos_vs_removed": rem_mean,
            "auc_pos_vs_retained": ret_mean,
            "contrast": contrast,
            "n_removed": int(_tagged_value(r.get("n_removed"),
                                           what + " n_removed")),
            "n_retained": int(_tagged_value(r.get("n_retained"),
                                            what + " n_retained")),
            "sources": {
                "contrast": src_con,
                "auc_pos_vs_removed": src_rem,
                "auc_pos_vs_retained": src_ret,
            },
        })

    return {
        "fix2_tables": {"path": C.display_path(fix2_path),
                        "sha256": fix2_sha},
        "rows": out_rows,
        "by_diagnosis": out_dx,
        "checked_source_files": sorted(checked_files),
        "checked_source_hashes": {k: hashed[k] for k in sorted(hashed)},
    }


def build_fig4_payload_and_trace(mech):
    fix2_path = mech["fix2_tables"]["path"]
    fix2_sha = mech["fix2_tables"]["sha256"]
    trace = []

    def add_trace(label, value, json_path, sources=None):
        trace.append({
            "label": label,
            "value": float(value),
            "source_path": fix2_path,
            "source_sha256": fix2_sha,
            "json_path": json_path,
            "underlying_sources": sources or [],
        })

    for i, r in enumerate(mech["rows"]):
        tag = "%s__%s" % (r["backbone"], r["pooling"])
        base = "mechanism.rows[%d]" % i
        for key, field in (("removed", "auc_pos_vs_removed_neg"),
                           ("retained", "auc_pos_vs_retained_neg")):
            for stat, suffix in (("mean", "_mean"), ("min", "_min"),
                                 ("max", "_max")):
                add_trace("%s.%s.%s" % (tag, key, stat), r[key][stat],
                          "%s.%s%s.value" % (base, field, suffix),
                          r["sources"][key])
        add_trace("%s.contrast" % tag, r["contrast"],
                  "%s.auc_difference_mean_per_split.value" % base,
                  r["sources"]["contrast"])
        add_trace("%s.delta_select" % tag, r["delta_select"],
                  "%s.delta_select_mean.value" % base,
                  r["sources"]["delta_select"])
    for j, r in enumerate(mech["by_diagnosis"]):
        base = "mechanism_by_negative_diagnosis.rows[%d]" % j
        tag = "%s__%s__%s" % (r["backbone"], r["pooling"], r["diagnosis"])
        add_trace("%s.contrast" % tag, r["contrast"],
                  "%s.auc_contrast_mean_per_split.value" % base,
                  r["sources"]["contrast"])
        add_trace("%s.auc_pos_vs_removed" % tag, r["auc_pos_vs_removed"],
                  "%s.auc_pos_vs_removed_mean.value" % base,
                  r["sources"]["auc_pos_vs_removed"])
        add_trace("%s.auc_pos_vs_retained" % tag, r["auc_pos_vs_retained"],
                  "%s.auc_pos_vs_retained_mean.value" % base,
                  r["sources"]["auc_pos_vs_retained"])
    return {
        "rows": mech["rows"],
        "by_diagnosis": mech["by_diagnosis"],
        "fix2_tables": mech["fix2_tables"],
    }, trace


def draw_fig4(payload, title):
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

    fig = plt.figure(figsize=(14.0, 8.6))
    ax1 = fig.add_axes([0.065, 0.22, 0.365, 0.60])
    ax2 = fig.add_axes([0.585, 0.22, 0.315, 0.60])

    # Panel A: AUC positives vs removed vs retained negatives.
    ax1.plot([0.60, 1.0], [0.60, 1.0], "--", color="#777777", linewidth=1.0,
             zorder=1, label="y = x")
    for r in rows:
        bb = r["backbone"]
        c = colors[bb]
        m = markers[r["pooling"]]
        x = r["retained"]["mean"]
        y = r["removed"]["mean"]
        xerr = [[x - r["retained"]["min"]], [r["retained"]["max"] - x]]
        yerr = [[y - r["removed"]["min"]], [r["removed"]["max"] - y]]
        filled = bb != SUPPLEMENTARY_BACKBONE
        ax1.errorbar([x], [y], xerr=xerr, yerr=yerr, fmt=m, color=c,
                     ecolor=c, elinewidth=1.4, capsize=3.5, markersize=8,
                     markerfacecolor=c if filled else "white",
                     markeredgecolor=c, markeredgewidth=1.8, zorder=3)
    ax1.set_xlabel("AUROC: positives vs retained negatives\n"
                   "(mean over 10 pre-specified partitions; min-max bars)",
                   fontsize=8.8)
    ax1.set_ylabel("AUROC: positives vs removed negatives\n"
                   "(mean over 10 pre-specified partitions; min-max bars)",
                   fontsize=8.8)
    ax1.set_title("A. Positives vs removed and vs retained negatives",
                  fontsize=10)
    ax1.grid(alpha=0.25)
    bb_handles = [plt.Line2D([], [], marker="o", linestyle="",
                             markerfacecolor=colors[bb],
                             markeredgecolor=colors[bb],
                             markersize=7, label=BACKBONE_LABELS[bb])
                  for bb in BACKBONES]
    pl_handles = [plt.Line2D([], [], marker=markers[pl], linestyle="",
                             color="#333333", markersize=7,
                             markerfacecolor="white", label=pl)
                  for pl in POOLINGS]
    handles = bb_handles + pl_handles
    ax1.legend(handles=handles, fontsize=7.3, loc="upper left",
               frameon=False)
    ax1.text(0.98, 0.03,
             "Delta_select = (590/730) x (y - x)\n"
             "open marker: dinov2cx11, supplementary,\n"
             "seen before protocol freeze",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.6,
             color="#444444")

    # Panel B: removed-vs-retained AUC contrast by negative diagnosis.
    groups = []
    for r in rows:
        groups.append((r["backbone"], r["pooling"]))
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
        suff = " (suppl.)" if bb == SUPPLEMENTARY_BACKBONE else ""
        ylabels.append("%s | %s%s" % (short_name[bb], pooling, suff))
    ax2.set_yticklabels(ylabels, fontsize=8.3)
    ax2.set_xlabel("AUROC contrast: (positives vs removed negatives) - "
                   "(positives vs retained negatives)\nmean over 10 "
                   "pre-specified partitions, by negative diagnosis",
                   fontsize=8.8)
    ax2.set_title("B. Removed-vs-retained AUC contrast by negative "
                  "diagnosis (ACK / NEV / SEK)", fontsize=10)
    all_c = [r["contrast"] for r in dx_rows]
    lo = min(min(all_c), 0.0)
    hi = max(max(all_c), 0.0)
    pad = max(0.01, (hi - lo) * 0.15)
    ax2.set_xlim(lo - pad, hi + pad)
    ax2.grid(axis="x", alpha=0.25)
    dx_handles = [plt.Line2D([], [], marker=dx_markers[d], linestyle="",
                             color=dx_colors[d], markersize=7, label=d)
                  for d in DIAGNOSES]
    fig.legend(handles=dx_handles, fontsize=8.2, loc="center left",
               bbox_to_anchor=(0.905, 0.52), frameon=False,
               title="negative diagnosis", title_fontsize=8.2)
    # ax2 tick labels sit left of the axes; ax1 ends at 0.430, clear of them.

    fig.suptitle(
        "Figure 4. Mechanism: AUROC positives vs removed negatives against\n"
        "positives vs retained negatives, and contrast by negative diagnosis",
        fontsize=11.8, fontweight="bold", y=0.985)
    fig.text(0.005, 0.925,
             "Pre-specified mechanism identity: Delta_select = (590/730) x "
             "(AUROC positives vs removed negatives - AUROC positives vs "
             "retained negatives).  (suppl.) = supplementary backbone from "
             "the cx-11 pipeline, seen before protocol freeze.\n"
             "b3-fold: seen before protocol freeze, excluded from the primary "
             "estimate  |  dinov2cx11: seen before protocol freeze "
             "(supplementary, cx-11 pipeline).",
             fontsize=8.3, ha="left", va="top", linespacing=1.35)
    publication_footer(fig, y=0.006)
    return fig


# --------------------------------------------------------------------------- #
# Figures 1-3: fix1-t10 draw code with fix4 layout/wording
# --------------------------------------------------------------------------- #
def _fig1_headline(p):
    est_ds = p["estimands"]["delta_select"]
    return (
        "Primary: DINOv2-B/14 reference x max pooling, mean over the 10 "
        "pre-specified p0-split partitions.\n"
        "Delta_select = %.4f (protocol 95%% CI %.4f to %.4f); "
        "positive in %d/10 pre-specified partitions.\n"
        "3 protocol backbones with mean Delta_select > 0 (max pooling): "
        "%d/3.\n"
        "b3-fold: %s, excluded from primary; dinov2cx11: %s "
        "(supplementary, cx-11 pipeline)."
        % (est_ds["point"], est_ds["ci"][0], est_ds["ci"][1],
           p["sign_pos_10"], p["three_backbone"]["max"]["n_pos"],
           SEEN_BEFORE, SEEN_BEFORE)
    )


def draw_fig1(payload, title):
    p = payload
    fig = plt.figure(figsize=(13.5, 8.4))
    # Lower axes top (0.77) leaves clearance below the 4-line header block.
    ax1 = fig.add_axes([0.075, 0.15, 0.36, 0.62])
    ax2 = fig.add_axes([0.51, 0.15, 0.46, 0.62])

    est_labels = {"delta_select": "Delta_select\n(A - A-restricted)",
                  "delta_images": "Delta_images\n(A-restricted - B)",
                  "delta_train": "Delta_train\n(B - C)"}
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
                     xytext=(0, 10), ha="center", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([est_labels[e] for e in ests], fontsize=8.5)
    ax1.set_ylabel("Protocol estimate (95% CI), mean over 10 partitions")
    ax1.set_title("Primary (dinov2ref x max pooling): protocol estimates\n"
                  "mean over p0-split-01..10; b3-fold %s, excluded"
                  % SEEN_BEFORE,
                  fontsize=9.2)
    all_lo = min(lo)
    all_hi = max(hi)
    pad = max(0.005, (all_hi - all_lo) * 0.35)
    ax1.set_ylim(all_lo - pad, all_hi + pad)
    ax1.grid(axis="y", alpha=0.25)

    parts = p["partitions"]
    xs = np.arange(len(parts), dtype=float)
    pts = [q["point"] for q in parts]
    pre_idx = [i for i, q in enumerate(parts) if q["label"] != T10.SEEN_LABEL]
    seen_idx = [i for i, q in enumerate(parts)
                if q["label"] == T10.SEEN_LABEL]
    if seen_idx:
        s = seen_idx[0]
        ax2.axvspan(s - 0.5, s + 0.5, color="#d9d9d9", alpha=0.65, zorder=0)
        ax2.axvline(s - 0.5, color="#666666", linewidth=1.0,
                    linestyle=":", zorder=1)
    ax2.axhline(0.0, color="#444444", linewidth=1.0, linestyle="--", zorder=1)
    ax2.plot([xs[i] for i in pre_idx], [pts[i] for i in pre_idx],
             "o", color="#1f4e79", markersize=7, zorder=3,
             label="pre-specified partitions")
    if seen_idx:
        ax2.plot([xs[i] for i in seen_idx], [pts[i] for i in seen_idx],
                 "s", color="#8c1c13", markersize=8, zorder=3,
                 label="b3-fold (%s, excluded from primary)" % SEEN_BEFORE)
        for i in seen_idx:
            ax2.annotate("%s,\nexcluded from primary" % SEEN_BEFORE,
                         (xs[i], pts[i]),
                         textcoords="offset points", xytext=(10, 30),
                         ha="right", va="bottom",
                         fontsize=7.8, color="#8c1c13",
                         fontweight="bold")
    for i in pre_idx:
        ax2.annotate("%.3f" % pts[i], (xs[i], pts[i]),
                     textcoords="offset points", xytext=(0, 9),
                     ha="center", fontsize=7.5)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([q["salt"] for q in parts], fontsize=8.2,
                        rotation=35, ha="right")
    ax2.set_ylabel("Delta_select (point estimate; single partition)")
    ax2.set_title("Per-partition Delta_select (dinov2ref x max pooling)\n"
                  "positive pre-specified partitions: %d/10"
                  % p["sign_pos_10"], fontsize=10)
    span_lo = min(min(pts), 0.0)
    span_hi = max(max(pts), 0.0)
    pad2 = max(0.005, (span_hi - span_lo) * 0.35)
    ax2.set_ylim(span_lo - pad2, span_hi + pad2)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8, loc="lower right", frameon=False)

    fig.suptitle(
        "Figure 1. Primary Delta_select (mean over 10 pre-specified "
        "partitions) and per-partition split",
        fontsize=13, fontweight="bold", y=0.975)
    fig.text(0.005, 0.928, _fig1_headline(p), fontsize=7.9, ha="left",
             va="top", linespacing=1.30)
    publication_footer(fig, y=0.006)
    return fig


def draw_fig2(payload, title):
    p = payload
    rows = p["rows"]
    fig, ax = plt.subplots(figsize=(13.0, 8.4))
    fig.subplots_adjust(left=0.35, right=0.965, top=0.80, bottom=0.175)

    n = len(rows)
    ys = [n - 1 - i for i in range(n)]
    supp_ys = [ys[i] for i, r in enumerate(rows) if r["supplementary"]]
    if supp_ys:
        ax.axhspan(min(supp_ys) - 0.45, max(supp_ys) + 0.45, color="#e6e6e6",
                   alpha=0.7, zorder=0)
        ax.text(0.985, (min(supp_ys) + max(supp_ys)) / 2.0,
                "supplementary\n(seen before\nprotocol freeze)",
                transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8.2, fontweight="bold",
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
                    ha="center", fontsize=8)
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
    ax.set_xlabel("Delta_select: mean over 10 p0-split partitions "
                  "(protocol 95% CI)")
    ax.grid(axis="x", alpha=0.25)
    s_max = p["signs"]["max"]
    s_mean = p["signs"]["mean"]
    sub = ("3 protocol backbones (max pooling): mean Delta_select signs "
           "dinov2ref %s, clip %s, convnext %s (%d/3 > 0); "
           "mean pooling: %d/3 > 0.\n"
           "b3-fold: %s, excluded from primary; "
           "dinov2cx11: %s (supplementary, cx-11 pipeline)."
           % (s_max["signs"]["dinov2ref"], s_max["signs"]["clip"],
              s_max["signs"]["convnext"], s_max["n_pos"], s_mean["n_pos"],
              SEEN_BEFORE, SEEN_BEFORE))
    fig.text(0.005, 0.90, sub, fontsize=8.1, ha="left", va="top",
             linespacing=1.35)
    fig.suptitle(
        "Figure 2. Delta_select across backbones x poolings "
        "(protocol 95% CI, mean over p0-split-01..10)",
        fontsize=13, fontweight="bold", y=0.975)
    publication_footer(fig, y=0.006)
    return fig


def draw_fig3(payload, title):
    p = payload
    cells = p["cells"]
    analyses = list(T10.DUP_ANALYSES)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 8.6), sharey=True)
    fig.subplots_adjust(left=0.22, right=0.985, top=0.80, bottom=0.17,
                        wspace=0.12)
    markers = {"max": "o", "mean": "s"}
    colors = {"max": "#1f4e79", "mean": "#b35c00"}
    xlo = min(cell["delta_select"] for cell in cells)
    xhi = max(cell["delta_select"] for cell in cells)
    pad = max(0.005, (xhi - xlo) * 0.15)
    for ax, analysis in zip(axes, analyses):
        sub = [c for c in cells if c["analysis"] == analysis]
        groups = []
        for bb in T10.DUP_BACKBONES:
            for thr in T10.DUP_THRESHOLDS:
                groups.append((bb, thr))
        ys = list(range(len(groups)))[::-1]
        ax.axvline(0.0, color="#444444", linewidth=1.0, linestyle="--",
                   zorder=1)
        for y, (bb, thr) in zip(ys, groups):
            for pooling in POOLINGS:
                match = [c for c in sub if c["backbone"] == bb
                         and c["threshold"] == thr and c["pooling"] == pooling]
                _require(len(match) == 1,
                         "fig3 missing cell for %s %s %s %s"
                         % (analysis, bb, thr, pooling))
                val = match[0]["delta_select"]
                ax.plot([val], [y], markers[pooling], color=colors[pooling],
                        markersize=7, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels(["%s | t=%d" % (BACKBONE_LABELS[bb], thr)
                            for bb, thr in groups], fontsize=8.5)
        ax.set_xlim(min(0.0, xlo) - pad, max(0.0, xhi) + pad)
        ax.set_xlabel("Delta_select (point estimate only; %s)" % p["ci_note"])
        ax.set_title("%s (p0-split-01)" % analysis.replace("_", " "),
                     fontsize=10)
        ax.grid(axis="x", alpha=0.25)
    handles = [plt.Line2D([], [], marker=markers[pl], linestyle="",
                          color=colors[pl], markersize=7, label=pl)
               for pl in POOLINGS]
    axes[-1].legend(handles=handles, fontsize=8.5, loc="lower right",
                    frameon=False)
    fig.suptitle(
        "Figure 3. Duplicate analyses: Delta_select across analyses, "
        "backbones, pHash thresholds and poolings",
        fontsize=13, fontweight="bold", y=0.975)
    fig.text(0.005, 0.925,
             "Supplementary robustness (duplicate analyses, single partition "
             "p0-split-01; CI %s). Not part of the primary estimate.\n"
             "b3-fold: %s, excluded from primary  |  "
             "dinov2cx11: %s (supplementary, cx-11 pipeline)"
             % (p["ci_note"], SEEN_BEFORE, SEEN_BEFORE),
             fontsize=8.3, ha="left", va="top", linespacing=1.35)
    publication_footer(fig, y=0.006)
    return fig


# --------------------------------------------------------------------------- #
# Captions
# --------------------------------------------------------------------------- #
def _md_esc(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def _trace_table_lines(trace, derived=None):
    lines = [
        "| value label | value | source file | sha256 | JSON path |",
        "|---|---|---|---|---|",
    ]
    for t in trace:
        lines.append("| `%s` | %.6f | `%s` | `%s` | `%s` |"
                     % (_md_esc(t["label"]), t["value"],
                        t["source_path"], t["source_sha256"],
                        t["json_path"]))
    if derived:
        lines += ["", "Derived counts shown on the figure:", "",
                  "| label | value | formula | sources |",
                  "|---|---|---|---|"]
        for d in derived:
            srcs = "; ".join(
                "%s (%s)" % (s.get("source_path"), s.get("json_path"))
                for s in d.get("sources", []))
            lines.append("| %s | %s | %s | %s |"
                         % (_md_esc(d["label"]), d["value"],
                            _md_esc(d["formula"]), _md_esc(srcs)))
    return lines


def build_captions(fig_outputs, mech):
    L = [
        "# Paper 0 -- publication figure captions (p0-fix4)",
        "",
        "All four figures are a pre-specified analysis under the frozen "
        "Paper 0 protocol v1.0 (sha256 `%s`, frozen 2026-12-20T13:44:44Z; "
        "changes recorded in `paper0/DEVIATIONS.md`). They are aggregate "
        "outputs only. `b3-fold` and the `dinov2cx11` (cx-11 pipeline) "
        "backbone are seen before protocol freeze." % PROTOCOL_SHA256,
        "",
        "Stamp on every figure: `%s`." % STAMP,
        "",
    ]
    caps = {
        "fig1": (
            "**Figure 1. Primary Delta_select and per-partition split.** "
            "Pre-specified analysis under the frozen protocol v1.0. Left: "
            "protocol estimates with 95% patient-bootstrap CI (seed 20261220, "
            "5000 draws) for Delta_select = AUROC(A) - AUROC(A-restricted), "
            "Delta_images = AUROC(A-restricted) - AUROC(B) and "
            "Delta_train = AUROC(B) - AUROC(C), primary DINOv2-B/14 reference "
            "encoder with max pooling, mean over the 10 pre-specified "
            "patient-level partitions p0-split-01..10. Right: per-partition "
            "Delta_select point estimates for p0-split-01..10. The b3-fold "
            "partition is seen before protocol freeze and is excluded from the "
            "primary estimate (shaded and labelled); it is shown for "
            "transparency only. The dinov2cx11 (cx-11 pipeline) backbone is "
            "seen before protocol freeze and is supplementary only."
        ),
        "fig2": (
            "**Figure 2. Delta_select across backbones and poolings.** "
            "Pre-specified analysis under the frozen protocol v1.0. Mean "
            "Delta_select over p0-split-01..10 with protocol 95% CI for every "
            "backbone x pooling (protocol backbones: DINOv2-B/14 reference, "
            "CLIP ViT-B/16, ConvNeXt-Base; max and mean patient pooling). "
            "The dinov2cx11 row is the DINOv2-B/14 cx-11 pipeline, which is "
            "seen before protocol freeze; it is plotted as a supplementary "
            "backbone only and is excluded from the 3-backbone sign summary. "
            "b3-fold is seen before protocol freeze and is excluded from the "
            "primary estimate."
        ),
        "fig3": (
            "**Figure 3. Duplicate sensitivity analyses.** Pre-specified "
            "robustness analysis under the frozen protocol v1.0 (protocol "
            "§4.2 item 5): Delta_select point estimates for group-aware folds "
            "and duplicate-collapsed data at pHash thresholds 6, 8 and 10, "
            "for the three protocol backbones and both poolings, on the "
            "single partition p0-split-01. No confidence interval is defined "
            "for single-partition cells. b3-fold and the dinov2cx11 (cx-11 "
            "pipeline) backbone are seen before protocol freeze; dinov2cx11 is "
            "not part of this duplicate analysis."
        ),
        "fig4": (
            "**Figure 4. Mechanism: negative case-mix separation.** "
            "Pre-specified mechanism analysis under the frozen protocol v1.0. "
            "Panel A: mean AUROC of positives against removed negatives "
            "(y-axis) against mean AUROC of positives against retained "
            "negatives (x-axis), over p0-split-01..10 with min-max bars, for "
            "each backbone x pooling (open markers: dinov2cx11, which is "
            "seen before protocol freeze and supplementary only). The dashed "
            "line is "
            "y = x; Delta_select = (590/730) x (y - x). Panel B: mean "
            "removed-vs-retained AUROC contrast (AUROC positives vs removed "
            "negatives minus AUROC positives vs retained negatives) by "
            "negative diagnosis ACK / NEV / SEK, over p0-split-01..10, per "
            "backbone x pooling. b3-fold is seen before protocol freeze and is "
            "excluded from these tables."
        ),
    }
    for key in ("fig1", "fig2", "fig3", "fig4"):
        o = fig_outputs[key]
        L += ["## %s (`%s`)" % (key.upper(), o["stem"]), "",
              caps[key], "",
              "- PDF: `%s` (sha256 `%s`)"
              % (o["files"]["pdf"]["path"], o["files"]["pdf"]["sha256"]),
              "- PNG: `%s` (sha256 `%s`)"
              % (o["files"]["png"]["path"], o["files"]["png"]["sha256"]),
              ""]
        if key in ("fig1", "fig2", "fig3"):
            L += ["### Plotted values and source files", ""]
            L += _trace_table_lines(o["trace"], o.get("derived"))
            L += [""]
        else:
            ft = mech["fix2_tables"]
            L += [
                "### Plotted values and source files", "",
                "All values on this figure are read from `%s` (sha256 `%s`), "
                "which aggregates the 10 verified per-config JSONs "
                "p0-split-01..10 per backbone and pooling. Every value is a "
                "mean over those 10 partitions; the min-max bars are the min "
                "and max across them." % (ft["path"], ft["sha256"]),
                "",
                "| value label | value | source file | sha256 | JSON path "
                "in fix2 tables | underlying config sources |",
                "|---|---|---|---|---|---|",
            ]
            for t in o["trace"]:
                # label starts with backbone__pooling...
                parts = t["label"].split(".")
                reg = "reg:" + parts[0]
                L.append("| `%s` | %.6f | `%s` | `%s` | `%s` | `%s` |"
                         % (_md_esc(t["label"]), t["value"],
                            t["source_path"], t["source_sha256"],
                            t["json_path"], reg))
            L += ["", "### Underlying per-config source files (fix1 grid, "
                  "p0-split-01..10)", ""]
            grouped = {}
            for pth in mech["checked_source_files"]:
                sha = mech["checked_source_hashes"][pth]
                # derive reg key from filename <bb>__p0-split-XX__<pooling>
                fn = Path(pth).stem
                parts = fn.split("__")
                if len(parts) == 3:
                    reg = "reg:%s__%s" % (parts[0], parts[2])
                else:
                    reg = "reg:?"
                grouped.setdefault(reg, []).append((fn, pth, sha))
            for reg in sorted(grouped):
                L += ["#### `%s`" % reg, ""]
                for fn, pth, sha in grouped[reg]:
                    L.append("- `%s`: `%s` sha256 `%s`" % (fn, pth, sha))
                L.append("")
    return "\n".join(L) + "\n"


def _build_notes(manifest):
    return "\n".join([
        "# p0-fix4 -- publication figures (fix1-t10 figures + mechanism figure, "
        "fixed fig1 and consistent seen wording)",
        "",
        "_Protocol: %s_" % PROTOCOL_BANNER,
        "",
        "_Stamp: %s_" % STAMP,
        "",
        "Task: `%s` | generated_utc: `%s` | protocol sha256: `%s`"
        % (C.TASK_ID, manifest["generated_utc"], PROTOCOL_SHA256),
        "",
        "Figures under `figures/` are publication versions (PDF and PNG, "
        "300 dpi): the internal \"EXPLORATORY - DEV DATA\" banner is removed "
        "from the figure footer and PDF metadata. All numbers are unchanged "
        "from fix3; the internal fix1-t10 and fix3 figures are unchanged.",
        "",
        "- fig1: header line 3 no longer overlaps the panel titles (header "
        "split into 4 lines and axes lowered); the seen annotation is moved "
        "clear of the 0.102 point label.",
        "- Seen wording inside plots and footers: \"seen before protocol "
        "freeze\" for both b3-fold and the cx-11 pipeline (dinov2cx11).",
        "- fig4: mechanism figure from `runs/paper0/fix2/tables.json` "
        "(sha256 `%s`), every value cross-checked against the verified fix1 "
        "grid configs." % manifest["fix2_tables"]["sha256"],
        "- Captions and the source file(s) for every plotted value: "
        "`figures/CAPTIONS.md`.",
        "- Verification: %d fix1 inputs verified through the fix1-t10 pin "
        "chain (same pins, same sha256 checks)."
        % manifest["n_fix1_input_files"],
        "",
    ])


def run(inputs_root, out_dir, pins_json=None):
    pins = T10.load_pins(pins_json)
    data, fix1_records = T10.load_verified_inputs(inputs_root, pins)
    fig_data = T10.build_figure_data(data)

    root = Path(inputs_root)
    fix2_path = root / "fix2" / "tables.json"
    mech = load_fix2_mechanism(fix2_path, data["grid"])
    fig4_payload, fig4_trace = build_fig4_payload_and_trace(mech)

    out_dir = Path(out_dir)
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    titles = {
        "fig1": "Figure 1. Primary Delta_select (mean over 10 pre-specified "
                "partitions) and per-partition split",
        "fig2": "Figure 2. Delta_select across backbones x poolings "
                "(protocol 95% CI, mean over p0-split-01..10)",
        "fig3": "Figure 3. Duplicate analyses: Delta_select across analyses, "
                "backbones, pHash thresholds and poolings",
        "fig4": FIG4_TITLE,
    }
    creators = {
        "fig1": "scripts/paper0/fix4/figures_publication.py "
                "(adapted from fix1-t10/fix3 draw code)",
        "fig2": "scripts/paper0/fix4/figures_publication.py "
                "(adapted from fix1-t10/fix3 draw code)",
        "fig3": "scripts/paper0/fix4/figures_publication.py "
                "(adapted from fix1-t10/fix3 draw code)",
        "fig4": "scripts/paper0/fix4/figures_publication.py",
    }
    fig_objs = {
        "fig1": draw_fig1(fig_data["fig1"]["payload"], titles["fig1"]),
        "fig2": draw_fig2(fig_data["fig2"]["payload"], titles["fig2"]),
        "fig3": draw_fig3(fig_data["fig3"]["payload"], titles["fig3"]),
        "fig4": draw_fig4(fig4_payload, titles["fig4"]),
    }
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
    }
    stems = dict(T10.FIGURE_STEMS)
    stems["fig4"] = FIG4_STEM
    outputs = {}
    for key in ("fig1", "fig2", "fig3", "fig4"):
        files = save_publication_figure(fig_objs[key], stems[key],
                                        figures_dir, titles[key],
                                        creators[key])
        outputs[key] = {
            "stem": stems[key],
            "title": titles[key],
            "files": files,
            "trace": traces[key],
            "derived": derived.get(key, []),
        }

    generated = C.utc_now()
    captions_text = build_captions(outputs, mech)
    captions_path = figures_dir / "CAPTIONS.md"
    C.write_text_atomic(captions_path, captions_text)

    inputs_manifest = {
        "protocol_banner": PROTOCOL_BANNER,
        "stamp": STAMP,
        "task": C.TASK_ID,
        "generated_utc": generated,
        "pins": {k: pins[k] for k in sorted(pins)},
        "n_fix1_input_files": len(fix1_records),
        "fix1_inputs": fix1_records,
        "fix2_tables": {
            "path": C.display_path(fix2_path),
            "bytes": int(fix2_path.stat().st_size),
            "sha256": mech["fix2_tables"]["sha256"],
            "verified_source_files": len(mech["checked_source_files"]),
        },
        "all_verified": True,
    }
    probs = T10.assert_aggregate_only(inputs_manifest, max_list=5000)
    _require(not probs, "inputs_manifest not aggregate-only: %s"
             % probs[:3])
    im_path = out_dir / "inputs_manifest.json"
    C.write_json_atomic(im_path, inputs_manifest)

    manifest = {
        "protocol_banner": PROTOCOL_BANNER,
        "stamp": STAMP,
        "publication_figures": True,
        "exploratory_banner_in_figures": False,
        "task": C.TASK_ID,
        "generated_utc": generated,
        "protocol_sha256": PROTOCOL_SHA256,
        "pins": {k: pins[k] for k in sorted(pins)},
        "n_fix1_input_files": len(fix1_records),
        "fix2_tables": mech["fix2_tables"],
        "fix2_checked_source_files": len(mech["checked_source_files"]),
        "inputs_manifest": {
            "path": C.display_path(im_path),
            "bytes": int(im_path.stat().st_size),
            "sha256": C.sha256_file(im_path),
        },
        "captions": {
            "path": C.display_path(captions_path),
            "bytes": int(captions_path.stat().st_size),
            "sha256": C.sha256_file(captions_path),
        },
        "figures_dir": C.display_path(figures_dir),
        "outputs": outputs,
        "checks": {
            "all_fix1_inputs_sha256_verified": True,
            "fix2_sources_sha256_verified": True,
            "fix2_values_cross_checked_against_fix1_grids": True,
            "all_plots_read_from_json": True,
            "every_plotted_value_has_source": True,
            "exploratory_banner_absent": True,
            "b3_fold_labelled_seen_before_protocol_freeze": SEEN_BEFORE,
            "cx11_labelled_seen_before_protocol_freeze": SEEN_BEFORE,
            "n_trace_values": {k: len(traces[k]) for k in
                               ("fig1", "fig2", "fig3", "fig4")},
        },
        "tool_versions": {
            "python": platform.python_version(),
            "matplotlib": matplotlib.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    probs = T10.assert_aggregate_only(manifest, max_list=5000)
    _require(not probs, "figures_manifest not aggregate-only: %s"
             % probs[:3])
    manifest_path = out_dir / "figures_manifest.json"
    C.write_json_atomic(manifest_path, manifest)
    C.write_text_atomic(out_dir / "NOTES.md", _build_notes(manifest))
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Paper 0 fix4 publication figures (JSON only)")
    ap.add_argument("--inputs-root", default="runs/paper0")
    ap.add_argument("--out-dir", default="runs/paper0/fix4")
    ap.add_argument("--pins-json", default=None)
    ap.add_argument("--token-scan", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    try:
        if args.token_scan:
            rep = C.token_scan([C.HERE, Path(args.out_dir)], args.out_dir)
            print("token_scan files_scanned=%d credential_hits=%d"
                  % (rep["files_scanned"], rep["credential_hits"]))
            return 0 if rep["credential_hits"] == 0 else 1
        manifest = run(args.inputs_root, args.out_dir, args.pins_json)
        print("publication figures OK: figures=%d traces=%s elapsed_s=%.3f"
              % (len(manifest["outputs"]),
                 manifest["checks"]["n_trace_values"],
                 round(time.time() - t0, 3)))
        return 0
    except Fix4Error as exc:
        print("FIX4_ERROR: %s" % exc, file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print("FIX4_ERROR: %s: %s" % (type(exc).__name__, exc),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
