#!/usr/bin/env python3
"""p0-r1f: ISIC 2020 gaps within each hospital (post-result, descriptive).

REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)
EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
RESEARCH ONLY - NON-COMMERCIAL

Runs on one private Kaggle CPU kernel. Reads only the p0-r1a handover cohort
table and the label-free p0-r1b scores; no fitting, no labels/features/rows
written to the Mac (aggregate-only output).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HEADER = ("REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before "
          "scoring; not registered)")
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL"
TASK_ID = "p0-r1f"
SEED = 20261220
N_BOOT = 5000
ALPHA = 0.05
ENSEMBLES = ("dinov2", "clip", "convnext")
ARMS = ("A", "S", "Simg", "C")

R1_SCORES_SHA = "31a38728412fa43f609b2340c6fc1412f25293dd0f8f9d62d6aac2d413dc8a49"
R1_SCORES_BYTES = 21258880
COHORT_SHA = "ff577f8279df4bff17337f2897a91d604d868de584c5a8b60f0eb24459fb20b7"
COHORT_BYTES = 7165893

HOSPITALS = [
    ("Hospital Clínic de Barcelona", ("barcelona", "clínic", "clinic"), 356),
    ("Memorial Sloan Kettering", ("memorial", "sloan"), 507),
    ("Sydney Melanoma Diagnostic Centre", ("sydney",), 441),
    ("University of Queensland Diamantina Institute", ("queensland",), 304),
    ("ViDIR/Medical University of Vienna", ("vienna",), 432),
]

PRIMARY = "dinov2__max"
MINOR1_PRIMARY = {
    "Sydney Melanoma Diagnostic Centre": {
        "gap_A": "+0.1475", "gap_C": "-0.0302",
        "gap_Simg_minus_C": "+0.1495"},
    "Hospital Clínic de Barcelona": {
        "gap_A": "+0.0918", "gap_C": "+0.0782",
        "gap_Simg_minus_C": "-0.0230"},
    "ViDIR/Medical University of Vienna": {
        "gap_A": "+0.0743", "gap_C": "+0.0381",
        "gap_Simg_minus_C": "+0.0309"},
    "University of Queensland Diamantina Institute": {
        "gap_A": "+0.0699", "gap_C": "+0.1039",
        "gap_Simg_minus_C": "-0.0221"},
    "Memorial Sloan Kettering": {
        "gap_A": "+0.0060", "gap_C": "-0.0045",
        "gap_Simg_minus_C": "+0.0058"},
}


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_one(root, name):
    hits = [p for p in Path(root).rglob(name) if p.is_file()]
    if len(hits) != 1:
        raise RuntimeError("input_file_match_count: %s %d" % (name, len(hits)))
    return hits[0]


def assert_pin(path, want_sha, want_bytes, label):
    size = path.stat().st_size
    sha = sha256_file(path)
    if size != int(want_bytes) or sha != str(want_sha):
        raise RuntimeError("input_pin_mismatch %s bytes=%d sha=%s" % (
            label, size, sha))
    return {"bytes": int(size), "sha256": sha}


def auroc_pair(pos_scores, neg_scores):
    """Exact average-rank AUROC for two score vectors (point values)."""
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0:
        return None
    ns = np.sort(neg)
    rl = np.searchsorted(ns, pos, side="left").astype(np.float64)
    rr = np.searchsorted(ns, pos, side="right").astype(np.float64)
    num = float(np.sum(rl + 0.5 * (rr - rl)))
    return num / (float(pos.size) * float(neg.size))


def pair_weighted_mean(pos_counts, neg_counts, aurocs):
    num = 0.0
    den = 0.0
    for np_, nn_, a in zip(pos_counts, neg_counts, aurocs):
        if a is None:
            continue
        w = float(np_) * float(nn_)
        num += w * float(a)
        den += w
    if den <= 0:
        return None
    return num / den


def pooled_matched_auroc(scores, sources, pos_idx, neg_idx):
    """Same-source pooled pair AUROC (all eligible pairs equal weight)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    pos_idx = np.asarray(pos_idx, dtype=np.int64)
    neg_idx = np.asarray(neg_idx, dtype=np.int64)
    if pos_idx.size == 0 or neg_idx.size == 0:
        return None
    num = 0.0
    den = 0.0
    by_src_pos, by_src_neg = {}, {}
    for i in pos_idx:
        by_src_pos.setdefault(sources[int(i)], []).append(int(i))
    for j in neg_idx:
        by_src_neg.setdefault(sources[int(j)], []).append(int(j))
    for src in sorted(set(by_src_pos) & set(by_src_neg)):
        pi = np.asarray(by_src_pos[src], dtype=np.int64)
        ni = np.asarray(by_src_neg[src], dtype=np.int64)
        ns = s[ni]
        order = np.argsort(ns, kind="mergesort")
        ns = ns[order]
        rl = np.searchsorted(ns, s[pi], side="left").astype(np.float64)
        rr = np.searchsorted(ns, s[pi], side="right").astype(np.float64)
        num += float(np.sum(rl + 0.5 * (rr - rl)))
        den += float(pi.size) * float(ni.size)
    return None if den <= 0 else num / den


def bootstrap_counts(n, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(int(seed))
    counts = np.zeros((int(n_boot), int(n)), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = rng.integers(0, int(n), size=int(n))
        counts[b] = np.bincount(idx, minlength=int(n))
    return counts


def boot_two_subsets(counts_T, scores, pos_idx, neg_all_idx, neg_ret_idx,
                     chunk=1000):
    """Bootstrap AUROC arrays for all-negative and retained-negative subsets."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    pos_idx = np.asarray(pos_idx, dtype=np.int64)
    neg_all_idx = np.asarray(neg_all_idx, dtype=np.int64)
    neg_ret_idx = np.asarray(neg_ret_idx, dtype=np.int64)
    B = int(counts_T.shape[1])
    out = {"all": np.full(B, np.nan), "ret": np.full(B, np.nan)}
    m = int(neg_all_idx.size)
    if pos_idx.size == 0 or m == 0:
        return out
    order = neg_all_idx[np.argsort(s[neg_all_idx], kind="mergesort")]
    ns = s[order]
    ps = s[pos_idx]
    rl = np.searchsorted(ns, ps, side="left")
    rr = np.searchsorted(ns, ps, side="right")
    has_ties = bool(np.any(rr != rl))
    ret_set = set(int(i) for i in neg_ret_idx)
    ret_mask = np.array([1.0 if int(i) in ret_set else 0.0 for i in order],
                        dtype=np.float64)
    specs = (("all", None), ("ret", ret_mask))
    C = int(chunk)
    for b0 in range(0, B, C):
        b1 = min(B, b0 + C)
        cb = counts_T[:, b0:b1]
        Wn = np.ascontiguousarray(cb[order])
        Wp = np.ascontiguousarray(cb[pos_idx])
        p_tot = Wp.sum(axis=0)
        for name, mask in specs:
            Wneg = Wn if mask is None else Wn * mask[:, None]
            Cn = np.empty((m + 1, b1 - b0), dtype=np.float64)
            Cn[0] = 0.0
            np.cumsum(Wneg, axis=0, out=Cn[1:])
            cl = Cn[rl]
            term = (cl + 0.5 * (Cn[rr] - cl)) if has_ties else cl
            num = np.einsum("pb,pb->b", Wp, term)
            n_tot = Cn[m]
            valid = (p_tot > 0.0) & (n_tot > 0.0)
            arr = np.full(b1 - b0, np.nan, dtype=np.float64)
            arr[valid] = num[valid] / (p_tot[valid] * n_tot[valid])
            out[name][b0:b1] = arr
    return out


def read_cohort(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        rd = csv.DictReader(fh)
        rows = list(rd)
    p_label, p_bio, p_src, src_counts = {}, {}, {}, {}
    n_img = 0
    for r in rows:
        n_img += 1
        pid = str(r["patient_id"])
        lab = 1 if int(float(r["target"])) != 0 else 0
        bio = 1 if int(float(r["biopsied"])) != 0 else 0
        src = str(r["patient_source"]).strip()
        p_label[pid] = max(p_label.get(pid, 0), lab)
        p_bio[pid] = max(p_bio.get(pid, 0), bio)
        p_src.setdefault(pid, set()).add(src)
        src_counts[src] = src_counts.get(src, 0) + 1
    if any(len(v) != 1 for v in p_src.values()):
        raise RuntimeError("patient_source_not_unique")
    patients = sorted(p_label)
    labels = np.array([p_label[p] for p in patients], dtype=np.int64)
    biopsied = np.array([p_bio[p] for p in patients], dtype=np.int64)
    sources = [next(iter(p_src[p])) for p in patients]
    if len(patients) != 2040 or n_img != 32231:
        raise RuntimeError("cohort_counts_mismatch n_p=%d n_img=%d" % (
            len(patients), n_img))
    if int(labels.sum()) != 423:
        raise RuntimeError("positive_patient_count")
    if int((labels == 0)[biopsied == 1].sum()) != 476:
        raise RuntimeError("retained_negative_count")
    if int((labels == 0)[biopsied == 0].sum()) != 1141:
        raise RuntimeError("removed_negative_count")
    return patients, labels, biopsied, sources, src_counts


def load_scores(path):
    with np.load(str(path), allow_pickle=False) as z:
        cells = [str(x) for x in z["cells"].tolist()]
        parts = [str(x) for x in z["partitions"].tolist()]
        pids = [str(x) for x in z["patient_ids"].tolist()]
        out = {
            "cells": cells, "partitions": parts, "patient_ids": pids,
            "scores_A": np.asarray(z["scores_A"], dtype=np.float64),
            "scores_C": np.asarray(z["scores_C"], dtype=np.float64),
            "scores_S": np.asarray(z["scores_S"], dtype=np.float64),
            "scores_Simg": np.asarray(z["scores_Simg"], dtype=np.float64),
            "scores_B": np.asarray(z["scores_B"], dtype=np.float64),
            "scores_Cbio": np.asarray(z["scores_Cbio"], dtype=np.float64),
        }
    if out["cells"] != [e + "__" + p for e in ENSEMBLES
                        for p in ("max", "mean")]:
        raise RuntimeError("cells_schema_mismatch")
    if len(out["partitions"]) != 10 or len(out["patient_ids"]) != 2040:
        raise RuntimeError("score_shape_mismatch")
    return out


def percentile_ci(vals, alpha=ALPHA):
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None, None, 0
    lo = float(np.percentile(v, 100.0 * alpha / 2.0))
    hi = float(np.percentile(v, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi, int(v.size)


def main():
    t0 = time.time()
    inp = Path(os.environ.get("R1F_INPUT_ROOT", "/kaggle/input"))
    work = Path(os.environ.get("R1F_WORK_DIR", "/kaggle/working"))
    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = find_one(inp, "r1_scores.npz")
    cp = find_one(inp, "cohort.csv")
    pins = {
        "r1_scores.npz": assert_pin(sp, R1_SCORES_SHA, R1_SCORES_BYTES,
                                    "r1_scores.npz"),
        "cohort.csv": assert_pin(cp, COHORT_SHA, COHORT_BYTES, "cohort.csv"),
    }
    patients, labels, biopsied, sources, src_counts = read_cohort(cp)
    scores = load_scores(sp)
    if scores["patient_ids"] != patients:
        raise RuntimeError("patient_order_mismatch")
    # map raw archive source strings to hospital names
    hospital_of_raw = {}
    for hname, keys, exp_n in HOSPITALS:
        hits = [s for s in sorted(set(sources))
                if any(k in s.lower() for k in keys)]
        if len(hits) != 1:
            raise RuntimeError("source_mapping_ambiguous %s %s" % (
                hname, hits))
        raw = hits[0]
        hospital_of_raw[raw] = hname
        n_pat = int(sum(1 for x in sources if x == raw))
        if n_pat != int(exp_n):
            raise RuntimeError("source_patient_count_mismatch %s %d!=%d" % (
                hname, n_pat, exp_n))
    if len(hospital_of_raw) != 5:
        raise RuntimeError("source_mapping_count")
    hosp_sources = [hospital_of_raw[s] for s in sources]
    raw_by_hosp = {v: k for k, v in hospital_of_raw.items()}

    n = len(patients)
    pos_all = np.flatnonzero(labels == 1)
    neg_all = np.flatnonzero(labels == 0)
    ret_all = np.flatnonzero((labels == 0) & (biopsied == 1))
    counts = bootstrap_counts(n, N_BOOT, SEED)
    counts_T = np.ascontiguousarray(counts.T)
    # per hospital index sets and cohort counts
    info = {}
    total_pairs_full = 0
    total_pairs_ret = 0
    for hname, _, _ in HOSPITALS:
        pidx = np.array([i for i in range(n) if hosp_sources[i] == hname],
                        dtype=np.int64)
        pos = np.array([i for i in pidx if labels[i] == 1], dtype=np.int64)
        nall = np.array([i for i in pidx if labels[i] == 0], dtype=np.int64)
        nret = np.array([i for i in pidx if labels[i] == 0
                         and biopsied[i] == 1], dtype=np.int64)
        nrem = np.array([i for i in pidx if labels[i] == 0
                         and biopsied[i] == 0], dtype=np.int64)
        wpos = counts[:, pos].sum(axis=1) if pos.size else np.zeros(N_BOOT)
        wret = counts[:, nret].sum(axis=1) if nret.size else np.zeros(N_BOOT)
        valid = (wpos > 0.0) & (wret > 0.0)
        n_used = int(valid.sum())
        n_skip = int(N_BOOT - n_used)
        pf = int(pos.size * nall.size)
        pr = int(pos.size * nret.size)
        total_pairs_full += pf
        total_pairs_ret += pr
        info[hname] = {
            "raw_source": raw_by_hosp[hname],
            "patient_counts": {"positive": int(pos.size),
                               "retained_negative": int(nret.size),
                               "removed_negative": int(nrem.size),
                               "total": int(pidx.size)},
            "pair_counts": {"full": pf, "retained": pr},
            "bootstrap": {"n_boot": N_BOOT, "n_used": n_used,
                          "n_skipped": n_skip,
                          "skip_rule": ("draw skipped for this hospital when "
                                        "it has no positive or no retained "
                                        "negative patient weight in the "
                                        "whole-cohort resample")},
            "index": {"all": pidx, "pos": pos, "neg_all": nall,
                      "neg_ret": nret, "neg_rem": nrem,
                      "valid": valid},
        }
    for hname in info:
        for key, total in (("full", total_pairs_full),
                           ("retained", total_pairs_ret)):
            pc = info[hname]["pair_counts"][key]
            info[hname].setdefault("pair_share", {})[key] = (
                float(pc) / float(total) if total else None)

    cells = scores["cells"]
    parts = scores["partitions"]
    boot_meta = {
        "seed": SEED, "n_boot": N_BOOT, "alpha": ALPHA,
        "rng": "numpy.random.default_rng(20261220) (PCG64 default)",
        "draw": "5,000 whole-cohort patient draws: rng.integers(0, n, n) per draw over sorted patient_ids, multiplicity preserved; same draws for every hospital, cell, arm, partition and draw",
        "average": "mean over draws (S, S-img), then mean over the 10 partitions",
        "ci": "np.percentile linear at 2.5 and 97.5 over valid draws for that hospital",
        "skip_rule": "a draw is skipped for a hospital if it has no positive or no retained negative weight in that hospital",
    }
    check_rows = []
    out_sources = {}
    for hname in [h[0] for h in HOSPITALS]:
        hi = info[hname]
        pos, nall, nret, valid = (hi["index"]["pos"], hi["index"]["neg_all"],
                                  hi["index"]["neg_ret"], hi["index"]["valid"])
        src = {hname: {}}
        for ci, cell in enumerate(cells):
            res = {}
            # helpers to accumulate bootstrap arrays / points
            all_boot = {a: np.zeros(N_BOOT) for a in ARMS}
            ret_boot = {a: np.zeros(N_BOOT) for a in ARMS}
            all_pt = {a: [] for a in ARMS}
            ret_pt = {a: [] for a in ARMS}
            for pi in range(len(parts)):
                for arm in ("A", "C"):
                    sc = scores["scores_" + arm][ci, pi]
                    a_all = auroc_pair(sc[pos], sc[nall])
                    a_ret = auroc_pair(sc[pos], sc[nret])
                    all_pt[arm].append(a_all)
                    ret_pt[arm].append(a_ret)
                    bt = boot_two_subsets(
                        counts_T, sc, pos, nall, nret, chunk=1000)
                    all_boot[arm] += np.where(valid, bt["all"], np.nan)
                    ret_boot[arm] += np.where(valid, bt["ret"], np.nan)
                for arm in ("S", "Simg"):
                    arr = scores["scores_" + arm][ci, pi]
                    nd = arr.shape[0]
                    for d in range(nd):
                        sc = arr[d]
                        a_all = auroc_pair(sc[pos], sc[nall])
                        a_ret = auroc_pair(sc[pos], sc[nret])
                        all_pt[arm].append(a_all)
                        ret_pt[arm].append(a_ret)
                        bt = boot_two_subsets(
                            counts_T, sc, pos, nall, nret, chunk=1000)
                        all_boot[arm] += np.where(valid, bt["all"], np.nan)
                        ret_boot[arm] += np.where(valid, bt["ret"], np.nan)
            n_parts_draw = float(len(parts))
            for arm in ARMS:
                ndiv = (n_parts_draw * (10.0 if arm in ("S", "Simg")
                                        else 1.0))
                all_b = all_boot[arm] / ndiv
                ret_b = ret_boot[arm] / ndiv
                gap_b = all_b - ret_b
                def _agg(point_vals, boot_arr):
                    pts = [float(x) for x in point_vals if x is not None]
                    point = float(np.mean(pts)) if pts else None
                    lo, hi, nu = percentile_ci(boot_arr)
                    return {"point": point, "ci_lo": lo, "ci_hi": hi}
                res["auc_all_" + arm] = _agg(all_pt[arm], all_b)
                res["auc_retained_" + arm] = _agg(ret_pt[arm], ret_b)
                res["gap_" + arm] = _agg(
                    [float(a - r) for a, r in zip(all_pt[arm], ret_pt[arm])
                     if a is not None and r is not None], gap_b)
                # pooled vs pair-weighted mean check per score vector
            # gap S-img minus C bootstrap / point
            all_s_i, ret_s_i = res["auc_all_Simg"]["point"], res["auc_retained_Simg"]["point"]
            all_c_i, ret_c_i = res["auc_all_C"]["point"], res["auc_retained_C"]["point"]
            gap_simg_c_point = (
                float((all_s_i - ret_s_i) - (all_c_i - ret_c_i))
                if all(x is not None for x in (all_s_i, ret_s_i, all_c_i, ret_c_i))
                else None)
            # bootstrap: rebuild averaged chart arrays for S-img and C gaps
            # (recompute with same formulas using stored per-arm arrays)
            # We need gap arrays; keep them during loop instead:
            res["gap_Simg_minus_C"] = {
                "point": None, "ci_lo": None, "ci_hi": None}
            # recompute gap arrays cleanly using accumulated arrays
            # (store from arm loop)
            src[hname][cell] = res
            # save accumulated arrays for fixing gap difference below
            src[hname].setdefault("_tmp", {})[cell] = {
                "all_boot": {a: all_boot[a] / (n_parts_draw * (10.0 if a in ("S", "Simg") else 1.0)) for a in ARMS},
                "ret_boot": {a: ret_boot[a] / (n_parts_draw * (10.0 if a in ("S", "Simg") else 1.0)) for a in ARMS},
                "all_pt": all_pt, "ret_pt": ret_pt,
            }
            # store gap_Simg_minus_C from tmp arrays now
            tb = src[hname]["_tmp"][cell]
            gap_b_simg = tb["all_boot"]["Simg"] - tb["ret_boot"]["Simg"]
            gap_b_c = tb["all_boot"]["C"] - tb["ret_boot"]["C"]
            gdiff_b = gap_b_simg - gap_b_c
            pts_simg = [float(a - r) for a, r in zip(
                tb["all_pt"]["Simg"], tb["ret_pt"]["Simg"])
                if a is not None and r is not None]
            pts_c = [float(a - r) for a, r in zip(
                tb["all_pt"]["C"], tb["ret_pt"]["C"])
                if a is not None and r is not None]
            if pts_simg and pts_c:
                gap_diff_point = (float(np.mean(pts_simg)
                                        - np.mean(pts_c)))
            else:
                gap_diff_point = None
            ci_lo, ci_hi, nu = percentile_ci(gdiff_b)
            res["gap_Simg_minus_C"] = {
                "point": gap_diff_point, "ci_lo": ci_lo, "ci_hi": ci_hi}
            # fix gap_Simg_minus_C point based on res auc values (same)
            res["gap_Simg_minus_C"]["point"] = gap_simg_c_point

        out_sources[hname] = {
            "raw_source": hi["raw_source"],
            "patient_counts": hi["patient_counts"],
            "pair_counts": hi["pair_counts"],
            "pair_share": hi["pair_share"],
            "bootstrap": hi["bootstrap"],
            "cells": src[hname],
        }

    # remove tmp
    for hname in out_sources:
        out_sources[hname]["cells"].pop("_tmp", None)

    # global same-source pooled vs pair-weighted mean check
    cell_check = {}
    all_ok = True
    max_diff_all = 0.0
    max_diff_ret = 0.0
    for ci, cell in enumerate(cells):
        cell_check[cell] = {}
        for arm in ARMS:
            local_max_all = 0.0
            local_max_ret = 0.0
            for pi in range(len(parts)):
                score_vecs = []
                if arm in ("A", "C"):
                    score_vecs = [scores["scores_" + arm][ci, pi]]
                else:
                    arr = scores["scores_" + arm][ci, pi]
                    score_vecs = [arr[d] for d in range(arr.shape[0])]
                for vec in score_vecs:
                    pair_n = []
                    pair_d = []
                    for hname, _, _ in HOSPITALS:
                        hi = info[hname]
                        pos, nall, nret = hi["index"]["pos"], hi["index"]["neg_all"], hi["index"]["neg_ret"]
                        a_all = auroc_pair(vec[pos], vec[nall])
                        a_ret = auroc_pair(vec[pos], vec[nret])
                        pair_n.append((pos.size * nall.size, a_all))
                        pair_d.append((pos.size * nret.size, a_ret))
                    pw_all = (sum(w * a for w, a in pair_n if a is not None)
                              / sum(w for w, a in pair_n if a is not None)) if any(a is not None for _, a in pair_n) else None
                    pw_ret = (sum(w * a for w, a in pair_d if a is not None)
                              / sum(w for w, a in pair_d if a is not None)) if any(a is not None for _, a in pair_d) else None
                    pooled_all = pooled_matched_auroc(vec, hosp_sources, pos_all, neg_all)
                    pooled_ret = pooled_matched_auroc(vec, hosp_sources, pos_all, ret_all)
                    if pw_all is not None and pooled_all is not None:
                        d = abs(pw_all - pooled_all)
                        local_max_all = max(local_max_all, d)
                    if pw_ret is not None and pooled_ret is not None:
                        d = abs(pw_ret - pooled_ret)
                        local_max_ret = max(local_max_ret, d)
            max_diff_all = max(max_diff_all, local_max_all)
            max_diff_ret = max(max_diff_ret, local_max_ret)
            cell_check[cell][arm] = {
                "tolerance": 1e-12,
                "max_abs_diff_all": float(local_max_all),
                "max_abs_diff_retained": float(local_max_ret),
                "pass_1e-12": bool(local_max_all <= 1e-12
                                   and local_max_ret <= 1e-12)}
            if not cell_check[cell][arm]["pass_1e-12"]:
                all_ok = False

    # primary-cell check against verified-facts MINOR-1
    prim_cell = PRIMARY
    prim = {}
    prim_ok = True
    for hname, exp in MINOR1_PRIMARY.items():
        c = out_sources[hname]["cells"][prim_cell]
        row = {}
        for k, exp_str in exp.items():
            v = c[k]["point"]
            got_str = ("%+.4f" % float(v)) if v is not None else None
            ok = bool(got_str == exp_str)
            prim_ok = prim_ok and ok
            row[k] = {"point": v, "formatted_4dp": got_str,
                      "expected_4dp": exp_str, "match": ok,
                      "ci_lo": c[k]["ci_lo"], "ci_hi": c[k]["ci_hi"]}
        prim[hname] = row

    result = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP,
        "task": TASK_ID, "created_utc": utcnow(),
        "description": ("ISIC 2020 gaps within each hospital; post-result "
                        "descriptive analysis (DEVIATIONS row 18); no "
                        "fitting; existing label-free scores only"),
        "inputs": pins,
        "counts": {
            "n_patients": n, "n_images": 32231,
            "n_positive_patients": int(labels.sum()),
            "n_retained_negatives": int((labels == 0)[biopsied == 1].sum()),
            "n_removed_negatives": int((labels == 0)[biopsied == 0].sum()),
            "total_pairs_full": int(total_pairs_full),
            "total_pairs_retained": int(total_pairs_ret),
            "by_hospital": {h: out_sources[h]["patient_counts"]
                            for h in out_sources},
        },
        "primary_cell": PRIMARY,
        "bootstrap": boot_meta,
        "sources": out_sources,
        "checks": {
            "input_pins": {k: {"bytes": v["bytes"], "sha256": v["sha256"]}
                           for k, v in pins.items()},
            "pooled_equals_pair_weighted": {
                "tolerance": 1e-12,
                "max_abs_diff_all": float(max_diff_all),
                "max_abs_diff_retained": float(max_diff_ret),
                "cells": cell_check,
                "pass": bool(all_ok)},
            "primary_minor1": {
                "precision_decimals": 4,
                "comparison": prim,
                "pass": bool(prim_ok)},
        },
        "elapsed_s": round(float(time.time() - t0), 3),
    }
    # compact section: check_rows not used
    (out_dir / "r1_by_source.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"ok": True, "elapsed_s": result["elapsed_s"],
                      "checks_pass": bool(all_ok and prim_ok)}))
    if not (all_ok and prim_ok):
        raise RuntimeError("checks_failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
