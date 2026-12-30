#!/usr/bin/env python3
"""synth_data.py -- deterministic SYNTHETIC r1_results.json for p0-r1d stage 1.

Produces a file in the p0-r1 schema format (`runs/tasks/p0-r1-schema.md`),
clearly watermarked SYNTHETIC. It is a stand-in for the real analysis output
so that the table, figure and supplement builders and their tests can be
built and checked before the real ISIC 2020 analysis exists. No value in it
is a result.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r1d_util as U  # noqa: E402

OUT = U.SYNTH_DIR / "r1_results.json"

SEED = 20261230
N_PART = 10

# Base plausible values per cell (order: dinov2 max/mean, clip max/mean,
# convnext max/mean). Synthetic only.
GAP_A = [0.100, 0.104, 0.112, 0.115, 0.111, 0.118]
GAP_C = [0.033, 0.015, 0.045, 0.037, 0.060, 0.051]
GAP_S = [0.096, 0.091, 0.113, 0.112, 0.112, 0.113]
GAP_SIMG = [0.089, 0.085, 0.104, 0.101, 0.103, 0.106]
ALL_A = [0.910, 0.901, 0.917, 0.907, 0.913, 0.902]
RET_A = [0.810, 0.797, 0.805, 0.792, 0.802, 0.784]
ALL_C = [0.824, 0.807, 0.844, 0.819, 0.857, 0.833]
REM_A = [0.936, 0.927, 0.945, 0.935, 0.942, 0.931]
REM_C = [0.832, 0.810, 0.853, 0.826, 0.868, 0.844]
REM_S = [0.903, 0.882, 0.926, 0.908, 0.925, 0.907]
REM_SIMG = [0.899, 0.878, 0.921, 0.903, 0.920, 0.902]


def _est(per_part: list[float], half: float) -> dict:
    pt = sum(per_part) / len(per_part)
    return {"point": pt, "ci_lo": pt - half, "ci_hi": pt + half,
            "per_partition": [float(x) for x in per_part]}


def _series(rng, base: float, sd: float) -> list[float]:
    out = []
    for i in range(N_PART):
        out.append(base + 0.0012 * math.sin(1.7 * i + base * 31.0)
                   + rng.uniform(-sd, sd))
    return out


def build() -> dict:
    rng = random.Random(SEED)
    cells: dict[str, dict] = {}
    half = {"gap": 0.028, "paired": 0.020, "auc": 0.014, "src": 0.027}
    for idx, cid in enumerate(U.CELLS):
        prim = {}
        prim["auc_all_A"] = _series(rng, ALL_A[idx], 0.0015)
        g_a = _series(rng, GAP_A[idx], 0.002)
        prim["auc_retained_A"] = [a - g for a, g in
                                   zip(prim["auc_all_A"], g_a)]
        prim["auc_removed_A"] = _series(rng, REM_A[idx], 0.0015)
        prim["auc_all_C"] = _series(rng, ALL_C[idx], 0.0015)
        g_c = _series(rng, GAP_C[idx], 0.002)
        prim["auc_retained_C"] = [c - g for c, g in
                                   zip(prim["auc_all_C"], g_c)]
        prim["auc_removed_C"] = _series(rng, REM_C[idx], 0.0015)
        prim["auc_all_S"] = _series(rng, ALL_A[idx] - 0.028, 0.0015)
        g_s = _series(rng, GAP_S[idx], 0.002)
        prim["auc_retained_S"] = [s - g for s, g in
                                   zip(prim["auc_all_S"], g_s)]
        prim["auc_removed_S"] = _series(rng, REM_S[idx], 0.0015)
        prim["auc_all_Simg"] = _series(rng, ALL_A[idx] - 0.031, 0.0015)
        g_si = _series(rng, GAP_SIMG[idx], 0.002)
        prim["auc_retained_Simg"] = [s - g for s, g in
                                      zip(prim["auc_all_Simg"], g_si)]
        prim["auc_removed_Simg"] = _series(rng, REM_SIMG[idx], 0.0015)
        prim["auc_B"] = [r + 0.012 + rng.uniform(-0.002, 0.002)
                         for r in prim["auc_retained_A"]]
        prim["auc_Cbio"] = [r + 0.004 + rng.uniform(-0.002, 0.002)
                            for r in prim["auc_retained_C"]]

        d = {}
        for x in ("A", "C", "S", "Simg"):
            d[f"auc_all_{x}"] = _est(prim[f"auc_all_{x}"], half["auc"])
            d[f"auc_retained_{x}"] = _est(prim[f"auc_retained_{x}"], half["auc"])
            d[f"auc_removed_{x}"] = _est(prim[f"auc_removed_{x}"], half["auc"])
            d[f"gap_{x}"] = _est(
                [a - b for a, b in zip(prim[f"auc_all_{x}"],
                                       prim[f"auc_retained_{x}"])], half["gap"])
        d["auc_B"] = _est(prim["auc_B"], half["auc"])
        d["auc_Cbio"] = _est(prim["auc_Cbio"], half["auc"])
        d["delta_images"] = _est(
            [a - b for a, b in zip(prim["auc_retained_A"], prim["auc_B"])],
            half["paired"])
        d["delta_train"] = _est(
            [a - b for a, b in zip(prim["auc_B"], prim["auc_Cbio"])],
            half["paired"])
        for name, x, y in (("gap_A_minus_C", "A", "C"),
                           ("gap_A_minus_S", "A", "S"),
                           ("gap_S_minus_C", "S", "C"),
                           ("gap_Simg_minus_C", "Simg", "C"),
                           ("gap_A_minus_Simg", "A", "Simg")):
            d[name] = _est(
                [a - b for a, b in zip(d[f"gap_{x}"]["per_partition"],
                                       d[f"gap_{y}"]["per_partition"])],
                half["paired"])
        # same-source analysis (all pairs pooled)
        src = {}
        for x in ("A", "C", "S", "Simg"):
            src[f"src_auc_all_{x}"] = [v - 0.003 + rng.uniform(-0.0015, 0.0015)
                                       for v in prim[f"auc_all_{x}"]]
            src[f"src_auc_retained_{x}"] = [
                v - 0.004 + rng.uniform(-0.0015, 0.0015)
                for v in prim[f"auc_retained_{x}"]]
            d[f"src_auc_all_{x}"] = _est(src[f"src_auc_all_{x}"], half["auc"])
            d[f"src_auc_retained_{x}"] = _est(
                src[f"src_auc_retained_{x}"], half["auc"])
            g = [a - b for a, b in zip(src[f"src_auc_all_{x}"],
                                       src[f"src_auc_retained_{x}"])]
            src[f"src_gap_{x}"] = g
            d[f"src_gap_{x}"] = _est(g, half["src"])
        d["src_gap_Simg_minus_C"] = _est(
            [a - b for a, b in zip(src["src_gap_Simg"], src["src_gap_C"])],
            half["paired"])
        # amendment 1: same image-count band, and same band and source
        for prefix, shift in (("cnt_", 0.003), ("cntsrc_", 0.005)):
            m = {}
            for x in ("A", "C", "S", "Simg"):
                m[f"{prefix}auc_all_{x}"] = [
                    v - shift + rng.uniform(-0.0015, 0.0015)
                    for v in prim[f"auc_all_{x}"]]
                m[f"{prefix}auc_retained_{x}"] = [
                    v - shift - 0.001 + rng.uniform(-0.0015, 0.0015)
                    for v in prim[f"auc_retained_{x}"]]
                d[f"{prefix}auc_all_{x}"] = _est(
                    m[f"{prefix}auc_all_{x}"], half["auc"])
                d[f"{prefix}auc_retained_{x}"] = _est(
                    m[f"{prefix}auc_retained_{x}"], half["auc"])
                g = [a - b for a, b in zip(m[f"{prefix}auc_all_{x}"],
                                           m[f"{prefix}auc_retained_{x}"])]
                m[f"{prefix}gap_{x}"] = g
                d[f"{prefix}gap_{x}"] = _est(g, half["src"])
            d[f"{prefix}gap_Simg_minus_C"] = _est(
                [a - b for a, b in zip(m[f"{prefix}gap_Simg"],
                                       m[f"{prefix}gap_C"])],
                half["paired"])
        cells[cid] = d

    counts = {
        "n_patients": 560, "n_images": 9000, "n_biopsied_patients": 380,
        "n_biopsied_images": 6100, "n_indeterminate_images": 3,
        "groups": {
            "positive": {"n_patients": 260, "n_images": 4200,
                         "n_biopsied_patients": 260,
                         "n_biopsied_images": 4200},
            "retained_negative": {"n_patients": 120, "n_images": 1900,
                                  "n_biopsied_patients": 120,
                                  "n_biopsied_images": 1900},
            "removed_negative": {"n_patients": 180, "n_images": 2900,
                                 "n_biopsied_patients": 0,
                                 "n_biopsied_images": 0},
        },
        "by_source": {
            "Source 1": {
                "n_patients": 300, "n_images": 4800,
                "positive": {"n_patients": 140, "n_images": 2200},
                "retained_negative": {"n_patients": 60, "n_images": 1000},
                "removed_negative": {"n_patients": 100, "n_images": 1600},
            },
            "Source 2": {
                "n_patients": 170, "n_images": 2800,
                "positive": {"n_patients": 80, "n_images": 1300},
                "retained_negative": {"n_patients": 40, "n_images": 600},
                "removed_negative": {"n_patients": 50, "n_images": 900},
            },
            "Source 3": {
                "n_patients": 90, "n_images": 1400,
                "positive": {"n_patients": 40, "n_images": 700},
                "retained_negative": {"n_patients": 20, "n_images": 300},
                "removed_negative": {"n_patients": 30, "n_images": 400},
            },
        },
    }

    def ipp(group: str, n_pat: int, n_img: int, med: float, mn: int,
            mx: int) -> dict:
        return {"n_patients": n_pat, "n_images": n_img,
                "mean": n_img / n_pat, "median": med, "min": mn, "max": mx}

    bag = {
        "auc_all": _est(_series(rng, 0.548, 0.004), 0.022),
        "auc_retained": _est(_series(rng, 0.571, 0.004), 0.024),
        "images_per_patient": {
            "positive": ipp("positive", 260, 4200, 15.0, 3, 72),
            "retained_negative": ipp("retained_negative", 120, 1900, 15.0,
                                     4, 58),
            "removed_negative": ipp("removed_negative", 180, 2900, 16.0,
                                    4, 61),
            "all": ipp("all", 560, 9000, 15.5, 3, 72),
        },
    }

    fixed = {}
    base_sens = [0.842, 0.838, 0.851, 0.847, 0.855, 0.849]
    base_spec = [0.804, 0.798, 0.812, 0.806, 0.819, 0.811]
    base_rets = [0.731, 0.722, 0.742, 0.735, 0.751, 0.740]
    base_cut = [0.612, 0.607, 0.629, 0.621, 0.634, 0.625]
    for idx, cid in enumerate(U.CELLS):
        fixed[cid] = {
            "sensitivity": base_sens[idx],
            "specificity_all": base_spec[idx],
            "specificity_retained": base_rets[idx],
            "mean_cutoff": base_cut[idx],
            "per_partition_cutoffs": [
                [round(base_cut[idx] + rng.uniform(-0.02, 0.02), 6)
                 for _ in range(5)]
                for _ in range(N_PART)
            ],
        }

    training = {
        "A": {"patients": 420.4, "negative_patients": 230.2,
              "negative_images": 4020.0, "share_not_biopsied": 0.704},
        "C": {"patients": 300.6, "negative_patients": 90.4,
              "negative_images": 1410.0, "share_not_biopsied": 0.0},
        "S": {"patients": 300.6, "negative_patients": 90.4,
              "negative_images": 2910.0, "share_not_biopsied": 0.781},
        "Simg": {"patients": 300.6, "negative_patients": 90.4,
                 "negative_images": 1412.0, "share_not_biopsied": 0.781},
    }

    bands = ["2-5", "6-10", "11-20", "21-40", "41 or more"]
    grp_order = ("positive", "retained_negative", "removed_negative")
    band_tot = {
        "positive": [60, 80, 60, 40, 20],
        "retained_negative": [10, 20, 40, 30, 20],
        "removed_negative": [50, 60, 40, 20, 10],
    }
    by_group = {b: {g: band_tot[g][i] for g in grp_order}
                for i, b in enumerate(bands)}
    src_names = sorted(counts["by_source"])
    by_band_source_group = {b: {} for b in bands}
    for g in grp_order:
        row_rem = list(band_tot[g])
        col_rem = [counts["by_source"][sn][g]["n_patients"]
                   for sn in src_names]
        alloc = [[0] * len(src_names) for _ in bands]
        for i in range(len(bands)):
            for j in range(len(src_names)):
                take = min(row_rem[i], col_rem[j])
                alloc[i][j] = take
                row_rem[i] -= take
                col_rem[j] -= take
        assert not any(row_rem) and not any(col_rem)
        for i, b in enumerate(bands):
            for j, sn in enumerate(src_names):
                by_band_source_group[b].setdefault(sn, {})[g] = alloc[i][j]
    for i, b in enumerate(bands):
        for sn in src_names:
            for g in grp_order:
                by_band_source_group[b][sn].setdefault(g, 0)
    counts["count_bands"] = {
        "bands": bands,
        "by_group": by_group,
        "by_band_source_group": by_band_source_group,
    }
    assert sum(sum(v[g] for v in by_group.values()) for g in grp_order) == \
        counts["n_patients"]

    return {
        "synthetic": True,
        "banner": U.SYNTH_BANNER,
        "header": U.HEADER,
        "stamp": U.STAMP,
        "note": ("SYNTHETIC stand-in in the p0-r1 schema format for the "
                 "stage 1 build of tables 4 and 5, Figure 4 and supplement "
                 "v9. No value is a result."),
        "counts": counts,
        "n_draws": 10,
        "bootstrap": {"seed": 20261220, "n_draws": 5000,
                      "n_partitions": 10, "alpha": 0.05,
                      "rng": "numpy.random.default_rng(20261220)",
                      "note": "percentile patient bootstrap, one resample "
                              "for every arm, cell, partition and draw"},
        "reading_rules": {
            "selection_gap": {
                "rule": "lower limit of the primary gap at least 0.02, same "
                        "sign in at least 8 of 10 partitions and in all "
                        "three encoders",
                "met": True},
            "training_dependence": {
                "rule": "interval for gap S-img minus gap C above 0 in the "
                        "primary cell and the estimate positive in all six "
                        "cells",
                "met": True},
        },
        "sources": {
            "dataset": "ISIC 2020 training set (synthetic stand-in)",
            "protocol": "PROTOCOL-R1",
            "note": "no real scores; aggregate counts are synthetic",
        },
        "cells": cells,
        "bag_size": bag,
        "fixed_cutoff": fixed,
        "training_counts": training,
    }


def main():
    obj = build()
    U.write_json(OUT, obj)
    print("wrote synthetic results", U.rel(OUT))


if __name__ == "__main__":
    main()
