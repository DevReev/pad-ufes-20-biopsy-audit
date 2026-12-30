"""p0-fix6b STAGE 2: independent recheck of p0-fix6a estimates (Paper 0).

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen;
DEVIATIONS rows 7-10).  Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp: RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Independent implementation written for the recheck task (p0-fix6b stage 2).
Imports no module from scripts/paper0/rob, p0-fix5a, p0-fix5c or p0-fix6a;
only the standard library and numpy.  Recomputes every fix6a estimate and CI
from fix6a's saved per-draw label-free patient scores (fix6a_scores.npz)
plus labels read only on the VM, and independently rebuilds the Arm S draw
sets and training counts from the labels, the fold rule and the published
seed/sampler definition.  Only aggregate numbers are written.
"""

import csv
import gzip
import hashlib
import json
import os
import sys
import time

import numpy as np

HEADER = ("POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; "
          "results seen; DEVIATIONS rows 7-10)")
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK = "p0-fix6b"

ESTIMAND_NAMES = [
    "auc_pos_vs_removed_A", "auc_pos_vs_removed_C", "auc_pos_vs_removed_S",
    "auroc_A_full", "auroc_A_restricted", "auroc_C_all",
    "auroc_C_restricted", "auroc_S_all", "auroc_S_restricted",
    "gap_A", "gap_C", "gap_S",
    "paired_A_minus_C", "paired_A_minus_S", "paired_S_minus_C",
]
S_ESTIMANDS = ["auc_pos_vs_removed_S", "auroc_S_all", "auroc_S_restricted",
               "gap_S"]
COUNT_KEYS = [
    "n_train_patients", "n_positive_patients", "n_negative_patients",
    "n_negative_images", "n_negative_images_non_biopsied",
    "n_negative_patients_non_biopsied",
    "share_negative_images_non_biopsied",
    "share_negative_patients_non_biopsied",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# metadata / cohorts (VM only) - stage 2 needs only the 4 columns fix6a read
# --------------------------------------------------------------------------

def _parse_bool(raw):
    v = raw.strip().lower()
    if v in ("true", "1", "1.0", "yes", "y", "t"):
        return True
    if v in ("false", "0", "0.0", "no", "n", "f"):
        return False
    raise RuntimeError("unknown biopsed value")


def load_metadata2(path, pins):
    if os.path.getsize(path) != pins["metadata_bytes"]:
        raise RuntimeError("metadata bytes mismatch")
    if sha256_file(path) != pins["metadata_sha256"]:
        raise RuntimeError("metadata sha256 mismatch")
    need = ["patient_id", "img_id", "diagnostic", "biopsed"]
    pat = {}
    n_rows = 0
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        header = list(rd.fieldnames or [])
        miss = [c for c in need if c not in header]
        if miss:
            raise RuntimeError("metadata missing columns %s" % (miss,))
        for row in rd:
            n_rows += 1
            pid = row["patient_id"].strip()
            diag = row["diagnostic"].strip().upper()
            if diag in ("BCC", "SCC", "MEL"):
                ipos = True
            elif diag in ("ACK", "NEV", "SEK"):
                ipos = False
            else:
                raise RuntimeError("unknown diagnostic class")
            biop = _parse_bool(row["biopsed"])
            p = pat.get(pid)
            if p is None:
                p = {"pos_all": False, "pos_biop": False, "has_biop": False,
                     "n_img": 0, "n_biop_img": 0}
                pat[pid] = p
            p["n_img"] += 1
            if biop:
                p["has_biop"] = True
                p["n_biop_img"] += 1
                if ipos:
                    p["pos_biop"] = True
            if ipos:
                p["pos_all"] = True
    pids = sorted(pat)
    n = len(pids)
    label = np.array([pat[p]["pos_all"] for p in pids], dtype=bool)
    biopsied = np.array([pat[p]["has_biop"] for p in pids], dtype=bool)
    n_img = np.array([pat[p]["n_img"] for p in pids], dtype=np.int64)
    n_biop_img = np.array([pat[p]["n_biop_img"] for p in pids],
                          dtype=np.int64)
    counts = {
        "n_images": n_rows, "n_patients": n,
        "n_positive_patients": int(label.sum()),
        "n_negative_patients": int((~label).sum()),
        "n_biopsied_patients": int(biopsied.sum()),
        "n_removed_negatives": int(((~biopsied) & (~label)).sum()),
        "n_retained_negatives": int((biopsied & (~label)).sum()),
    }
    n_dis = 0
    for p in pids:
        d = pat[p]
        if d["has_biop"] and bool(d["pos_biop"]) != bool(d["pos_all"]):
            n_dis += 1
    counts["n_label_disagreements_biopsied_vs_all"] = n_dis
    problems = []
    if n_rows != 2298:
        problems.append("n_images")
    if n != 1373:
        problems.append("n_patients")
    if counts["n_positive_patients"] != 643:
        problems.append("n_positive")
    if counts["n_negative_patients"] != 730:
        problems.append("n_negative")
    if counts["n_biopsied_patients"] != 783:
        problems.append("n_biopsied")
    if counts["n_removed_negatives"] != 590:
        problems.append("n_removed")
    if counts["n_retained_negatives"] != 140:
        problems.append("n_retained")
    if n_dis != 0:
        problems.append("label_disagreements")
    if (label & (~biopsied)).any():
        problems.append("positive_not_biopsied")
    if problems:
        raise RuntimeError("cohort assertion failed: %s" % (problems,))
    return {
        "pids": pids, "label": label, "biopsied": biopsied,
        "n_img": n_img, "n_biop_img": n_biop_img,
        "biop_idx": np.flatnonzero(biopsied), "counts": counts,
    }


def discover_inputs(pins):
    meta = []
    npz = []
    bins = {}
    for dp, _dn, fns in os.walk("/kaggle/input"):
        for fn in fns:
            p = os.path.join(dp, fn)
            if fn == "metadata.csv":
                if (os.path.getsize(p) == pins["metadata_bytes"] and
                        sha256_file(p) == pins["metadata_sha256"]):
                    meta.append(p)
            elif fn == pins["fix6a_npz"]["name"]:
                if (os.path.getsize(p) == pins["fix6a_npz"]["bytes"] and
                        sha256_file(p) == pins["fix6a_npz"]["sha256"]):
                    npz.append(p)
            elif fn.endswith(".bin"):
                if fn in bins:
                    raise RuntimeError("duplicate bin name " + fn)
                bins[fn] = p
    if len(meta) != 1:
        raise RuntimeError("metadata.csv match count %d" % len(meta))
    if len(npz) != 1:
        raise RuntimeError("fix6a_scores.npz match count %d" % len(npz))
    return meta[0], npz[0], bins


def read_score_arm(path, arm, expect_bb, expect_salt, expect_pool):
    out = {}
    with gzip.open(path, "rt", newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        hdr = list(rd.fieldnames or [])
        if hdr != ["patient_id", "arm", "partition", "pooling", "backbone",
                   "score"]:
            raise RuntimeError("score header mismatch " + path)
        for row in rd:
            if (row["partition"] != expect_salt
                    or row["pooling"] != expect_pool
                    or row["backbone"] != expect_bb):
                raise RuntimeError("score coordinate mismatch " + path)
            if row["arm"] != arm:
                continue
            v = float(row["score"])
            if not np.isfinite(v) or v < 0.0 or v > 1.0:
                raise RuntimeError("score out of range " + path)
            out[row["patient_id"]] = v
    return out


# --------------------------------------------------------------------------
# AUROC / bootstrap (same independent primitives as stage 1, own code)
# --------------------------------------------------------------------------

def auroc_rank(scores, labels):
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    npos = int(y.sum())
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(s, kind="stable")
    ss = s[order]
    yy = y[order]
    is_new = np.ones(len(ss), dtype=bool)
    is_new[1:] = ss[1:] != ss[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.r_[starts[1:], len(ss)]
    avg_rank = (starts + 1 + ends) / 2.0
    ranks = np.repeat(avg_rank, ends - starts)
    sum_pos = ranks[yy].sum()
    return float((sum_pos - npos * (npos + 1) / 2.0) / (npos * nneg))


def build_bootstrap_counts(n_full, n_boot, seed):
    rng = np.random.default_rng(seed)
    idx = np.empty((n_boot, n_full), dtype=np.int32)
    for d in range(n_boot):
        idx[d] = rng.integers(0, n_full, size=n_full)
    flat = (np.arange(n_boot, dtype=np.int64)[:, None] * n_full
            + idx).ravel()
    C = np.bincount(flat, minlength=n_boot * n_full).reshape(
        n_boot, n_full).astype(np.float64)
    return C


def prep_scores(s):
    s = np.asarray(s, dtype=np.float64)
    perm = np.argsort(s, kind="stable")
    ss = s[perm]
    is_new = np.ones(len(s), dtype=bool)
    is_new[1:] = ss[1:] != ss[:-1]
    gid = np.cumsum(is_new) - 1
    starts = np.flatnonzero(is_new)
    return perm, gid, starts


def draws_auc(prep, C, pos_mask, neg_mask):
    perm, gid, starts = prep
    Cs = C[:, perm]
    posC = Cs * pos_mask[perm]
    negC = Cs * neg_mask[perm]
    del Cs
    P = posC.sum(axis=1)
    N = negC.sum(axis=1)
    gn = np.add.reduceat(negC, starts, axis=1)
    del negC
    cum = np.cumsum(gn, axis=1)
    lower = cum - gn
    del cum
    lg = lower[:, gid]
    del lower
    gg = gn[:, gid]
    del gn
    num = (posC * (lg + 0.5 * gg)).sum(axis=1)
    del posC, lg, gg
    out = np.full(C.shape[0], np.nan, dtype=np.float64)
    ok = (P > 0) & (N > 0)
    out[ok] = num[ok] / (P[ok] * N[ok])
    return out


# --------------------------------------------------------------------------
# fix6a score file + seeds + cross-check
# --------------------------------------------------------------------------

def load_fix6a(npz_path, pins, meta, embedded):
    z = np.load(npz_path, allow_pickle=False)
    keys = set(z.files)
    need = {"patient_ids", "cells", "partitions", "scores_S", "scores_A",
            "scores_C", "draw_seeds", "n_draws"}
    if not need.issubset(keys):
        raise RuntimeError("npz missing keys %s" % sorted(need - keys))
    salts = list(embedded["constants"]["salts"])
    cells = ["%s__%s" % (bb, pool)
             for bb in embedded["constants"]["backbones"]
             for pool in embedded["constants"]["poolings"]]
    if [str(x) for x in z["patient_ids"]] != list(meta["pids"]):
        raise RuntimeError("npz patient_ids differ from canonical sorted ids")
    zcells = [str(x) for x in z["cells"]]
    zparts = [str(x) for x in z["partitions"]]
    if sorted(zcells) != sorted(cells):
        raise RuntimeError("npz cells unexpected")
    if zparts != salts:
        raise RuntimeError("npz partitions unexpected")
    n_draws = int(z["n_draws"])
    if n_draws != int(embedded["constants"]["n_draws"]):
        raise RuntimeError("npz n_draws unexpected")
    n = len(meta["pids"])
    ci = [zcells.index(c) for c in cells]
    pi = [zparts.index(s) for s in salts]
    sS = z["scores_S"][ci][:, pi]
    sA = z["scores_A"][ci][:, pi]
    sC = z["scores_C"][ci][:, pi]
    if sS.shape != (len(cells), len(salts), n_draws, n):
        raise RuntimeError("scores_S shape %s" % (sS.shape,))
    if sA.shape != (len(cells), len(salts), n):
        raise RuntimeError("scores_A shape %s" % (sA.shape,))
    if sC.shape != (len(cells), len(salts), n):
        raise RuntimeError("scores_C shape %s" % (sC.shape,))
    for arr in (sS, sA, sC):
        if not np.isfinite(arr).all():
            raise RuntimeError("non-finite scores in npz")
        if arr.min() < 0.0 or arr.max() > 1.0:
            raise RuntimeError("scores out of [0,1]")
    # draw_seeds against the published seed rule
    seeds = np.asarray(z["draw_seeds"], dtype=np.int64)
    if seeds.shape != (len(salts), 5, n_draws):
        raise RuntimeError("draw_seeds shape %s" % (seeds.shape,))
    mism = 0
    checked = 0
    for p_idx, salt in enumerate(salts):
        for fold in range(5):
            for k in range(n_draws):
                exp = int(hashlib.sha256(
                    ("p0-fix6a|%s|%d|%d" % (salt, fold, k)).encode()
                ).hexdigest()[:8], 16)
                checked += 1
                if int(seeds[p_idx, fold, k]) != exp:
                    mism += 1
    return {"scores_S": sS, "scores_A": sA, "scores_C": sC,
            "cells": cells, "salts": salts, "n_draws": n_draws,
            "seeds_checked": checked, "seeds_mismatches": mism,
            "header": str(z["header"][()]) if z["header"].shape == () else ""}


def crosscheck_score_files(sc, meta, bins, embedded, salts, cells):
    pids = meta["pids"]
    pins = embedded["pins"]["score_files"]
    verified = 0
    for name, sha in pins.items():
        if name not in bins:
            raise RuntimeError("missing score file " + name)
        if sha256_file(bins[name]) != sha:
            raise RuntimeError("score file sha mismatch " + name)
        verified += 1
    max_a = 0.0
    max_c = 0.0
    n_a = 0
    n_c = 0
    for cc, cell in enumerate(cells):
        bb, pool = cell.split("__")
        for pi, salt in enumerate(salts):
            fn = "%s__%s__%s.bin" % (bb, salt, pool)
            arms = read_score_arm(bins[fn], "A", bb, salt, pool)
            if set(arms) != set(pids):
                raise RuntimeError("fix1 A patient set " + fn)
            v = np.array([arms[p] for p in pids], dtype=np.float64)
            max_a = max(max_a, float(np.max(np.abs(v - sc["scores_A"][cc,
                                                                pi]))))
            n_a += 1
            fn = "call__%s__%s__%s.bin" % (bb, salt, pool)
            ca = read_score_arm(bins[fn], "C_all", bb, salt, pool)
            if set(ca) != set(pids):
                raise RuntimeError("C_all patient set " + fn)
            v = np.array([ca[p] for p in pids], dtype=np.float64)
            max_c = max(max_c, float(np.max(np.abs(v - sc["scores_C"][cc,
                                                                pi]))))
            n_c += 1
    return {"score_files_verified": verified, "n_A_configs": n_a,
            "n_C_configs": n_c, "score_A_max_abs_diff": max_a,
            "score_C_max_abs_diff": max_c}


# --------------------------------------------------------------------------
# Arm S sampler rebuild + training counts (definition from the task/report)
# --------------------------------------------------------------------------

def _fold_of(salt, pids):
    return np.array([int(hashlib.sha256((salt + "|" + p).encode()).hexdigest(),
                         16) % 5 for p in pids], dtype=np.int64)


def _draw_negative_patients(salt, fold, draw, candidates, k):
    """Partial Fisher-Yates over ascending candidates with the published
    seed rule; returns the drawn list and the seed."""
    seed = int(hashlib.sha256(
        ("p0-fix6a|%s|%d|%d" % (salt, fold, draw)).encode()
    ).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    arr = list(candidates)
    m = len(arr)
    for i in range(k):
        j = int(rng.integers(i, m))
        arr[i], arr[j] = arr[j], arr[i]
    return arr[:k], seed


def _shares(blk):
    blk = dict(blk)
    nimg = blk["n_negative_images"]
    npat = blk["n_negative_patients"]
    blk["share_negative_images_non_biopsied"] = (
        blk["n_negative_images_non_biopsied"] / nimg if nimg else 0.0)
    blk["share_negative_patients_non_biopsied"] = (
        blk["n_negative_patients_non_biopsied"] / npat if npat else 0.0)
    return blk


def rebuild_training_counts(meta, salts, embedded):
    pids = meta["pids"]
    label = meta["label"]
    biopsied = meta["biopsied"]
    n_img = meta["n_img"]
    n_biop_img = meta["n_biop_img"]
    POS = label
    NEG = ~label
    n_img_nonbiop = n_img - n_biop_img
    out = {"by_fold": {}, "draws_counted": {"10": True, "20_for_split01": True}}
    rebuild_checks = {"n_salt_fold": 0,
                      "drawn_size_equals_k": 0,
                      "drawn_distinct": 0,
                      "drawn_all_training_negatives": 0,
                      "drawn_all_in_training_folds": 0,
                      "drawn_k_equals_biopsied_negatives_in_training": 0,
                      "s_negative_count_equals_C": 0,
                      "s_train_patients_equals_C": 0}
    for salt in salts:
        folds = _fold_of(salt, pids)
        out["by_fold"][salt] = {}
        for f in range(5):
            tr = folds != f
            pos_tr = POS & tr
            neg_tr = NEG & tr
            biop_neg_tr = neg_tr & biopsied
            k = int(biop_neg_tr.sum())
            n_pos = int(pos_tr.sum())
            # Arm A
            # "non-biopsied" negative patients are negative patients with no
            # biopsied image; their images are all non-biopsied images.
            a_blk = _shares({
                "n_train_patients": n_pos + int(neg_tr.sum()),
                "n_positive_patients": n_pos,
                "n_negative_patients": int(neg_tr.sum()),
                "n_negative_images": int(n_img[neg_tr].sum()),
                "n_negative_images_non_biopsied":
                    int(n_img[neg_tr & ~biopsied].sum()),
                "n_negative_patients_non_biopsied":
                    int((neg_tr & ~biopsied).sum()),
            })
            # Arm C
            c_blk = _shares({
                "n_train_patients": n_pos + k,
                "n_positive_patients": n_pos,
                "n_negative_patients": k,
                "n_negative_images": int(n_biop_img[biop_neg_tr].sum()),
                "n_negative_images_non_biopsied": 0,
                "n_negative_patients_non_biopsied": 0,
            })
            # candidates = all negative patients in training folds, ascending
            cand_idx = np.flatnonzero(neg_tr)
            candidates = [pids[i] for i in cand_idx]
            idx_of = {p: i for i, p in enumerate(pids)}
            per_draw = {10: [], 20: []}
            for draw in range(20):
                drawn, _seed = _draw_negative_patients(
                    salt, f, draw, candidates, k)
                di = np.array([idx_of[p] for p in drawn], dtype=np.int64)
                nb = di[~biopsied[di]]
                blk = {
                    "n_train_patients": n_pos + k,
                    "n_positive_patients": n_pos,
                    "n_negative_patients": k,
                    "n_negative_images": int(n_img[di].sum()),
                    "n_negative_images_non_biopsied":
                        int(n_img[nb].sum()),
                    "n_negative_patients_non_biopsied":
                        int((~biopsied[di]).sum()),
                }
                blk = _shares(blk)
                if "share_negative_images_non_biopsied" in blk:
                    pass
                if draw < 10:
                    per_draw[10].append(blk)
                per_draw[20].append(blk)
                # independent rebuild checks (counted for stored draws 0..9)
                if draw < 10:
                    rebuild_checks["drawn_size_equals_k"] += int(
                        len(drawn) == k)
                    rebuild_checks["drawn_distinct"] += int(
                        len(set(drawn)) == k)
                    rebuild_checks["drawn_all_training_negatives"] += int(
                        all(NEG[idx_of[p]] for p in drawn))
                    rebuild_checks["drawn_all_in_training_folds"] += int(
                        all(folds[idx_of[p]] != f for p in drawn))
                    rebuild_checks["drawn_k_equals_biopsied_negatives_in_training"] += int(
                        k == int((NEG & biopsied & tr).sum()))
            rebuild_checks["n_salt_fold"] += 1
            s10 = {}
            s20 = {}
            for key in COUNT_KEYS:
                if key.startswith("share_"):
                    s10[key] = float(np.mean([d[key] for d in per_draw[10]]))
                    s20[key] = float(np.mean([d[key] for d in per_draw[20]]))
                else:
                    s10[key] = float(np.mean([d[key] for d in per_draw[10]]))
                    s20[key] = float(np.mean([d[key] for d in per_draw[20]]))
            # counts that should match Arm C
            rebuild_checks["s_negative_count_equals_C"] += int(
                s10["n_negative_patients"] == c_blk["n_negative_patients"])
            rebuild_checks["s_train_patients_equals_C"] += int(
                s10["n_train_patients"] == c_blk["n_train_patients"])
            out["by_fold"][salt][str(f)] = {
                "A": a_blk, "C": c_blk,
                "S_mean_over_draws_10": s10,
                "S_mean_over_draws_20": s20,
            }
    # mean over partitions (mean over folds per partition; over draws for S)
    mo = {"A": {}, "C": {}, "S_10": {}, "S_20_split01": {}}
    for key in COUNT_KEYS:
        mo["A"][key] = float(np.mean([
            np.mean([out["by_fold"][s][str(f)]["A"][key]
                     for f in range(5)]) for s in salts]))
        mo["C"][key] = float(np.mean([
            np.mean([out["by_fold"][s][str(f)]["C"][key]
                     for f in range(5)]) for s in salts]))
        mo["S_10"][key] = float(np.mean([
            np.mean([out["by_fold"][s][str(f)]["S_mean_over_draws_10"][key]
                     for f in range(5)]) for s in salts]))
        mo["S_20_split01"][key] = float(np.mean([
            np.mean([out["by_fold"][s][str(f)][
                "S_mean_over_draws_20" if s == salts[0]
                else "S_mean_over_draws_10"][key] for f in range(5)])
            for s in salts]))
    out["mean_over_partitions"] = mo
    out["rebuild_checks"] = rebuild_checks
    out["definitions"] = {
        "n_negative_images_non_biopsied":
            "images of negative training patients that have no biopsied "
            "image (all images of non-biopsied negative patients)",
        "n_negative_patients_non_biopsied":
            "negative training patients with no biopsied image",
        "share_negative_images_non_biopsied":
            "per draw: non-biopsied-negative-patient images / all negative "
            "training images; mean over draws (single ratio for A and C)",
        "share_negative_patients_non_biopsied":
            "non-biopsied negative training patients / negative training "
            "patients; mean over draws",
        "S_mean_over_draws":
            "mean over draws of per-draw counts/shares; draws 0..9 stored "
            "(20 also reported for the timed p0-split-01 run)",
    }
    return out


# --------------------------------------------------------------------------
# item 2 recomputation
# --------------------------------------------------------------------------

def compute_estimates(meta, sc, embedded, C):
    salts = list(embedded["constants"]["salts"])
    cells = sc["cells"]
    label = meta["label"]
    biop_idx = meta["biop_idx"]
    POS = label
    NEG = ~label
    RETAINED = (~label) & meta["biopsied"]
    REMOVED = (~label) & (~meta["biopsied"])
    n_draws = sc["n_draws"]
    n_boot = C.shape[0]
    out = {"cells": {}}
    for cc, cell in enumerate(cells):
        print("  item2 %s start" % cell, flush=True)
        # ---- point values ----
        pp = {name: {} for name in ESTIMAND_NAMES}
        ppd = {s: {name: {} for name in S_ESTIMANDS} for s in salts}
        idx_pr = np.flatnonzero(POS | REMOVED)
        idx_pt = np.flatnonzero(POS | RETAINED)
        y_pr = POS[idx_pr]
        y_pt = POS[idx_pt]
        for pi, salt in enumerate(salts):
            # Arm S per draw
            s_vals = {name: [] for name in S_ESTIMANDS}
            for k in range(n_draws):
                sv = sc["scores_S"][cc, pi, k]
                full = auroc_rank(sv, label)
                rest = auroc_rank(sv[biop_idx], label[biop_idx])
                rem = auroc_rank(sv[idx_pr], y_pr)
                if full is None or rest is None or rem is None:
                    raise RuntimeError("S AUROC undefined in a draw")
                vals = {"auc_pos_vs_removed_S": rem, "auroc_S_all": full,
                        "auroc_S_restricted": rest, "gap_S": full - rest}
                for name in S_ESTIMANDS:
                    s_vals[name].append(vals[name])
                    ppd[salt][name][str(k)] = vals[name]
            for name in S_ESTIMANDS:
                pp[name][salt] = float(np.mean(s_vals[name]))
            # Arm A / C
            av = sc["scores_A"][cc, pi]
            cv = sc["scores_C"][cc, pi]
            pp["auroc_A_full"][salt] = auroc_rank(av, label)
            pp["auroc_A_restricted"][salt] = auroc_rank(
                av[biop_idx], label[biop_idx])
            pp["auc_pos_vs_removed_A"][salt] = auroc_rank(av[idx_pr], y_pr)
            pp["auroc_C_all"][salt] = auroc_rank(cv, label)
            pp["auroc_C_restricted"][salt] = auroc_rank(
                cv[biop_idx], label[biop_idx])
            pp["auc_pos_vs_removed_C"][salt] = auroc_rank(cv[idx_pr], y_pr)
            pp["gap_A"][salt] = (pp["auroc_A_full"][salt]
                                 - pp["auroc_A_restricted"][salt])
            pp["gap_C"][salt] = (pp["auroc_C_all"][salt]
                                 - pp["auroc_C_restricted"][salt])
            pp["paired_A_minus_C"][salt] = (pp["gap_A"][salt]
                                            - pp["gap_C"][salt])
            pp["paired_A_minus_S"][salt] = (pp["gap_A"][salt]
                                            - pp["gap_S"][salt])
            pp["paired_S_minus_C"][salt] = (pp["gap_S"][salt]
                                            - pp["gap_C"][salt])
        points = {name: float(np.mean([pp[name][s] for s in salts]))
                  for name in ESTIMAND_NAMES}

        # ---- bootstrap ----
        lists = {k: [] for k in
                 ("A_full", "A_res", "A_rem", "C_all", "C_res", "C_rem",
                  "S_all", "S_res", "S_rem")}
        for pi, salt in enumerate(salts):
            av = sc["scores_A"][cc, pi]
            prepA = prep_scores(av)
            lists["A_full"].append(draws_auc(prepA, C, POS, NEG))
            lists["A_res"].append(draws_auc(prepA, C, POS, RETAINED))
            lists["A_rem"].append(draws_auc(prepA, C, POS, REMOVED))
            cv = sc["scores_C"][cc, pi]
            prepC = prep_scores(cv)
            lists["C_all"].append(draws_auc(prepC, C, POS, NEG))
            lists["C_res"].append(draws_auc(prepC, C, POS, RETAINED))
            lists["C_rem"].append(draws_auc(prepC, C, POS, REMOVED))
            for k in range(n_draws):
                sv = sc["scores_S"][cc, pi, k]
                prepS = prep_scores(sv)
                lists["S_all"].append(draws_auc(prepS, C, POS, NEG))
                lists["S_res"].append(draws_auc(prepS, C, POS, RETAINED))
                lists["S_rem"].append(draws_auc(prepS, C, POS, REMOVED))
            print("  item2 %s %s boot done" % (cell, salt), flush=True)
        base = {}
        for k, arrs in lists.items():
            M = np.vstack(arrs)
            ok = ~np.isnan(M).any(axis=0)
            series = np.full(n_boot, np.nan, dtype=np.float64)
            series[ok] = M[:, ok].mean(axis=0)
            base[k] = series
            del M
        series = {
            "auc_pos_vs_removed_A": base["A_rem"],
            "auc_pos_vs_removed_C": base["C_rem"],
            "auc_pos_vs_removed_S": base["S_rem"],
            "auroc_A_full": base["A_full"],
            "auroc_A_restricted": base["A_res"],
            "auroc_C_all": base["C_all"],
            "auroc_C_restricted": base["C_res"],
            "auroc_S_all": base["S_all"],
            "auroc_S_restricted": base["S_res"],
            "gap_A": base["A_full"] - base["A_res"],
            "gap_C": base["C_all"] - base["C_res"],
            "gap_S": base["S_all"] - base["S_res"],
        }
        series["paired_A_minus_C"] = series["gap_A"] - series["gap_C"]
        series["paired_A_minus_S"] = series["gap_A"] - series["gap_S"]
        series["paired_S_minus_C"] = series["gap_S"] - series["gap_C"]
        cells_out = {"estimands": {}, "per_partition_per_draw_point": ppd}
        for name in ESTIMAND_NAMES:
            v = series[name]
            ok = ~np.isnan(v)
            n_used = int(ok.sum())
            vals = v[ok]
            ci = [float(np.percentile(vals, 2.5)),
                  float(np.percentile(vals, 97.5))]
            cells_out["estimands"][name] = {
                "point": points[name],
                "ci": ci,
                "per_partition_point": pp[name],
                "n_used": n_used,
                "n_dropped": int(n_boot - n_used),
            }
        out["cells"][cell] = cells_out
    return out


def run(embedded):
    t0 = time.time()
    pins = embedded["pins"]
    const = embedded["constants"]
    salts = list(const["salts"])
    n_boot = int(const["n_boot"])
    print("p0-fix6b stage 2 VM recheck start", flush=True)
    meta_path, npz_path, bins = discover_inputs(pins)
    meta = load_metadata2(meta_path, pins)
    print("cohort asserted:", meta["counts"], flush=True)
    sc = load_fix6a(npz_path, pins, meta, embedded)
    print("npz loaded: scores_S %s scores_A %s scores_C %s; seeds mismatches %d"
          % (sc["scores_S"].shape, sc["scores_A"].shape,
             sc["scores_C"].shape, sc["seeds_mismatches"]), flush=True)
    if sc["seeds_mismatches"] != 0:
        raise RuntimeError("draw_seeds do not follow the published seed rule")
    xcheck = crosscheck_score_files(sc, meta, bins, embedded, salts,
                                    sc["cells"])
    print("score file cross-check:", json.dumps(xcheck), flush=True)
    if xcheck["score_A_max_abs_diff"] > 1e-9 or \
            xcheck["score_C_max_abs_diff"] > 1e-9:
        raise RuntimeError("fix6a scores differ from source score files")
    # scores_S distinct across draws (refits, not copies)
    distinct = {}
    for cc, cell in enumerate(sc["cells"]):
        ok = True
        for pi in range(len(salts)):
            vecs = sc["scores_S"][cc, pi]
            for a in range(sc["n_draws"]):
                for b in range(a + 1, sc["n_draws"]):
                    if np.array_equal(vecs[a], vecs[b]):
                        ok = False
        distinct[cell] = bool(ok)
    tc = rebuild_training_counts(meta, salts, embedded)
    print("training counts rebuilt; checks %s"
          % tc["rebuild_checks"], flush=True)
    C = build_bootstrap_counts(len(meta["pids"]), n_boot,
                               int(const["seed"]))
    est = compute_estimates(meta, sc, embedded, C)
    result = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP, "task": TASK,
        "stage": 2, "status": "OK",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cohort": meta["counts"],
        "inputs": {
            "metadata_sha256": pins["metadata_sha256"],
            "metadata_bytes": pins["metadata_bytes"],
            "fix6a_npz_sha256": pins["fix6a_npz"]["sha256"],
            "fix6a_npz_bytes": pins["fix6a_npz"]["bytes"],
            "score_files_verified": xcheck["score_files_verified"],
            "score_files_sha256": dict(pins["score_files"]),
        },
        "checks": {
            "metadata_sha256_verified": True,
            "cohort_counts_asserted": True,
            "npz_schema_ok": True,
            "npz_patient_order_equals_canonical": True,
            "draw_seeds_checked": sc["seeds_checked"],
            "draw_seeds_rule_mismatches": sc["seeds_mismatches"],
            "score_A_crosscheck": {
                "n_configs": xcheck["n_A_configs"],
                "max_abs_diff": xcheck["score_A_max_abs_diff"]},
            "score_C_crosscheck": {
                "n_configs": xcheck["n_C_configs"],
                "max_abs_diff": xcheck["score_C_max_abs_diff"]},
            "scores_finite_in_0_1": True,
            "s_scores_distinct_across_draws": distinct,
            "npz_header": sc["header"],
        },
        "item2": est,
        "training_counts_rebuilt": tc,
        "elapsed_s": round(time.time() - t0, 3),
    }
    return result


def main(embedded):
    t0 = time.time()
    out_dir = "/kaggle/working/out"
    os.makedirs(out_dir, exist_ok=True)
    try:
        res = run(embedded)
        rc = 0
    except Exception as exc:  # noqa: BLE001
        res = {"header": HEADER, "banner": BANNER, "stamp": STAMP,
               "task": TASK, "stage": 2, "status": "ERROR",
               "error": "%s: %s" % (type(exc).__name__, str(exc)[:1500]),
               "elapsed_s": round(time.time() - t0, 3)}
        rc = 1
    path = os.path.join(out_dir, "vm_result_stage2.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)
    print("p0-fix6b stage2 vm_result status=%s elapsed=%.1fs path=%s"
          % (res.get("status"), time.time() - t0, path), flush=True)
    return rc


if __name__ == "__main__":
    emb = globals().get("EMBEDDED")
    if emb is None:
        print("EMBEDDED not injected", flush=True)
        sys.exit(2)
    sys.exit(main(emb))
