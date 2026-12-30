#!/usr/bin/env python3
"""Synthetic fixture generator for p0-r1c, in the p0-r1 schema format.

All content is SYNTHETIC (random scores and fake ids/labels).  This is used only to
test the recheck code and to plant errors for detection; it is not dataset content.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recheck_core as rc


def _make_metadata(n_pos=16, n_ret=16, n_rem=28, seed=7):
    rng = np.random.default_rng(seed)
    n_pat = n_pos + n_ret + n_rem
    patient_ids = [f"SYN_P{p:04d}" for p in range(n_pat)]
    rng.shuffle(patient_ids)
    groups = (["positive"] * n_pos + ["retained"] * n_ret + ["removed"] * n_rem)
    rng.shuffle(groups)
    sources = ["srcA", "srcB", "srcC"]
    image_rows = []
    for pid, grp in zip(patient_ids, groups):
        n_img = int(rng.integers(1, 6))
        pat_source = str(rng.choice(sources))
        for k in range(n_img):
            img_id = f"SYN_IMG_{len(image_rows):05d}"
            # occasional mixed-source image to exercise most-frequent patient source
            src = pat_source
            if k == 0 and rng.random() < 0.08:
                src = str(rng.choice(sources))
            if grp == "positive":
                target = 1 if k == 0 else int(rng.random() < 0.25)
                if target == 1:
                    bio = True
                    conf = "histopathology"
                else:
                    bio = bool(rng.random() < 0.5)
                    conf = "histopathology" if bio else str(rng.choice(
                        ["serial imaging", "expert consensus", ""]))
            elif grp == "retained":
                target = 0
                if k == 0:
                    bio = True
                    conf = "histopathology"
                else:
                    bio = bool(rng.random() < 0.5)
                    conf = "histopathology" if bio else str(rng.choice(
                        ["serial imaging", "expert consensus", ""]))
            else:
                target = 0
                bio = False
                conf = str(rng.choice(["serial imaging", "expert consensus", "serial imaging", ""]))
            image_rows.append((img_id, pid, target, bio, conf, src))
    cols = {
        "image_id": np.array([r[0] for r in image_rows], dtype=object),
        "patient_id": np.array([r[1] for r in image_rows], dtype=object),
        "target": np.array([r[2] for r in image_rows], dtype=np.int64),
        "biopsied": np.array([r[3] for r in image_rows], dtype=bool),
        "confirm_type": np.array([r[4] for r in image_rows], dtype=object),
        "source": np.array([r[5] for r in image_rows], dtype=object),
    }
    return cols


def _make_scores(state, cells, partitions, n_draws, seed=11):
    rng = np.random.default_rng(seed)
    n = len(state["patients"])
    pos = state["pos"].astype(np.float64)
    bio = state["any_bio"]
    nC = len(cells)
    nP = len(partitions)
    scores_A = np.zeros((nC, nP, n), dtype=np.float64)
    scores_C = np.zeros((nC, nP, n), dtype=np.float64)
    scores_B = np.zeros((nC, nP, n), dtype=np.float64)
    scores_Cbio = np.zeros((nC, nP, n), dtype=np.float64)
    scores_S = np.zeros((nC, nP, n_draws, n), dtype=np.float64)
    scores_Simg = np.zeros((nC, nP, n_draws, n), dtype=np.float64)
    for ci in range(nC):
        cell_strength = 1.0 + 0.08 * ci
        for pi in range(nP):
            base = rng.normal(0, 1.0, n)
            # A strong signal, C weaker (so gap_A > gap_C),
            # S/Simg between; draws vary
            a = base + cell_strength * (1.6 + 0.02 * pi) * pos + rng.normal(0, 0.4, n)
            c = base + cell_strength * 0.55 * pos + rng.normal(0, 0.6, n)
            b = a + rng.normal(0, 0.15, n)
            cb = c + rng.normal(0, 0.15, n)
            scores_A[ci, pi] = np.round(a, 3)
            scores_C[ci, pi] = np.round(c, 3)
            scores_B[ci, pi] = np.where(bio, np.round(b, 3), np.nan)
            scores_Cbio[ci, pi] = np.where(bio, np.round(cb, 3), np.nan)
            s_draws = []
            simg_draws = []
            for d in range(n_draws):
                s = base + cell_strength * (1.15 + 0.05 * rng.normal()) * pos \
                    + rng.normal(0, 0.35, n)
                si = base + cell_strength * (0.95 + 0.05 * rng.normal()) * pos \
                    + rng.normal(0, 0.40, n)
                s_draws.append(np.round(s, 3))
                simg_draws.append(np.round(si, 3))
            scores_S[ci, pi] = np.stack(s_draws, axis=0)
            scores_Simg[ci, pi] = np.stack(simg_draws, axis=0)
    return {
        "scores_A": scores_A, "scores_C": scores_C,
        "scores_B": scores_B, "scores_Cbio": scores_Cbio,
        "scores_S": scores_S, "scores_Simg": scores_Simg,
    }


def _fixture_cutoffs(state, scores_A, base_quantile=0.85):
    """Planted fixed cutoffs per cell/partition/fold (amendment-1 schema [10][5])."""
    nC = scores_A.shape[0]
    nP = scores_A.shape[1]
    cuts = np.zeros((nC, nP, 5), dtype=np.float64)
    neg = state["neg"]
    for ci in range(nC):
        for pi in range(nP):
            vals = scores_A[ci, pi][neg]
            q = float(np.quantile(vals, base_quantile))
            for f in range(5):
                cuts[ci, pi, f] = q + 0.01 * f
    return cuts


def _recompute_expected(meta, scores, cells, partitions, n_draws,
                        cutoffs_per_cell=None, same_source=True,
                        boot_draws=rc.BOOT_DRAWS):
    state = rc.build_cohort(meta)
    # align state patient order to sorted patient ids (metadata loader uses sorted)
    n = len(state["patients"])
    auth = np.array(["p0-r1c-fixture"], dtype=object)
    arrays = {
        "A": scores["scores_A"], "C": scores["scores_C"],
        "B": scores["scores_B"], "Cbio": scores["scores_Cbio"],
        "S": scores["scores_S"], "Simg": scores["scores_Simg"],
    }
    W = rc.build_bootstrap_weights(n, draws=boot_draws)
    cells_res = {}
    for ci, cell in enumerate(cells):
        carr = {k: (v[ci] if v.ndim >= 3 else v) for k, v in arrays.items()}
        res = rc.compute_cell(cell, ci, carr, state, W, n_draws)
        cells_res[cell] = {
            e: {"point": r["point"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                "per_partition": r["per_partition"],
                "n_used": r["n_used"], "n_dropped": r["n_dropped"]}
            for e, r in res.items()
        }
    train_summary, train_records, fold_membership = rc.rebuild_training_counts(state, n_draws)
    bag = rc.compute_bag_size(state, W=W)
    fixed = {}
    if cutoffs_per_cell is not None:
        for ci, cell in enumerate(cells):
            cuts = [[float(x) for x in row] for row in np.asarray(cutoffs_per_cell[ci])]
            rcf = rc.recompute_fixed_cutoff(scores["scores_A"][ci], cuts, state)
            fixed[cell] = {
                "sensitivity": rcf["sensitivity"],
                "specificity_all": rcf["specificity_all"],
                "specificity_retained": rcf["specificity_retained"],
                "mean_cutoff": rcf["mean_cutoff"],
                "per_partition_cutoffs": cuts,
                "per_partition": {
                    "sensitivity": rcf["per_partition"]["sensitivity"],
                    "specificity_all": rcf["per_partition"]["specificity_all"],
                    "specificity_retained": rcf["per_partition"]["specificity_retained"],
                },
            }
    reading = rc.compute_reading_rules(cells_res, state["counts"], state)
    results = {
        "header": rc.HEADER,
        "stamp": rc.STAMP,
        "n_draws": n_draws,
        "counts": state["counts"],
        "bootstrap": {
            "seed": rc.BOOT_SEED, "draws": boot_draws, "n_patients": n,
            "rng": "numpy.random.default_rng",
            "index_call": "rng.integers(0, n, n)",
            "patient_order": "sorted patient_ids ascending",
        },
        "cells": cells_res,
        "bag_size": bag,
        "fixed_cutoff": fixed,
        "training_counts": {
            arm: {"mean_over_partitions": train_summary[arm]["mean_over_partitions"],
                  "per_partition": train_summary[arm]["per_partition"]}
            for arm in ["A", "C", "S", "Simg"]
        },
        "reading_rules": {
            "primary_cell": reading["primary_cell"],
            "selection_gap_replicates": reading["selection_gap_replicates"],
            "training_dependence_replicates": reading["training_dependence_replicates"],
            "feasibility_gate_passed": reading["feasibility_gate_passed"],
            "selection_primary_ci_lo": reading["selection_primary_ci_lo"],
            "training_simg_minus_c_ci_lo": reading["training_simg_minus_c_ci_lo"],
            "count_may_explain_primary_A": reading["count_checks"]["band"]["A"][rc.PRIMARY_CELL]["count_may_explain"],
        },
        "sources": {"note": "SYNTHETIC fixture p0-r1c", "protocol_r1_sha256": rc.PROTOCOL_R1_SHA256},
    }
    return results, state


def make_fixture(out_dir, n_pos=16, n_ret=16, n_rem=28, seed=7, n_draws=10,
                 scores_seed=11, boot_draws=rc.BOOT_DRAWS):
    os.makedirs(out_dir, exist_ok=True)
    meta = _make_metadata(n_pos=n_pos, n_ret=n_ret, n_rem=n_rem, seed=seed)
    state = rc.build_cohort({
        "image_id": meta["image_id"], "patient_id": meta["patient_id"],
        "target": meta["target"], "biopsied": meta["biopsied"],
        "confirm_type": meta["confirm_type"], "source": meta["source"],
        "n_missing_target": 0, "n_missing_biopsied": 0,
        "path": "synthetic", "columns": {},
    })
    cells = rc.CELLS
    partitions = rc.PARTITIONS
    scores = _make_scores(state, cells, partitions, n_draws, seed=scores_seed)
    cut = _fixture_cutoffs(state, scores["scores_A"])
    results, state = _recompute_expected(meta, scores, cells, partitions, n_draws,
                                         cutoffs_per_cell=cut, boot_draws=boot_draws)
    # save metadata npz (p0-r1a style) and csv copy for loader tests
    meta_path = os.path.join(out_dir, "synthetic_cohort.npz")
    meta_np = {k: np.array([str(x) for x in v], dtype=str) if v.dtype == object else v
               for k, v in meta.items()}
    np.savez(meta_path, **meta_np)
    csv_path = os.path.join(out_dir, "synthetic_cohort.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        cols = ["image_id", "patient_id", "target", "biopsied", "confirm_type", "source"]
        f.write(",".join(cols) + "\n")
        for i in range(len(meta["image_id"])):
            f.write(",".join(str(meta[c][i]) for c in cols) + "\n")
    scores_path = os.path.join(out_dir, "r1_scores.npz")
    np.savez(
        scores_path,
        patient_ids=np.array(state["patients"], dtype=str),
        cells=np.array(cells, dtype=str),
        partitions=np.array(partitions, dtype=str),
        **scores,
    )
    results_path = os.path.join(out_dir, "r1_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    return {
        "out_dir": out_dir, "meta": meta_path, "meta_csv": csv_path,
        "scores": scores_path, "results": results_path,
        "results_obj": results, "scores_obj": scores, "meta_obj": meta,
    }


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/p0-r1c-fixture"
    info = make_fixture(out)
    print("synthetic fixture written to", out)
    for k in ("meta", "scores", "results"):
        print(k, info[k])
