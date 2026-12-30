"""p0-fix6b STAGE 1: independent recheck of fix5a / fix5c numbers (Paper 0).

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen; DEVIATIONS rows 7-8)
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp: RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Independent implementation written for the recheck task (p0-fix6b).  It imports
no module from scripts/paper0/rob, p0-fix5a, p0-fix5c or p0-fix6a: only the
Python standard library and numpy.  Rank-based Mann-Whitney AUROC with average
ranks for ties (verified against brute-force pairwise counting in the tests).

Runs on the Kaggle CPU VM.  Labels / metadata are read only there, from the
private mirror dataset metadata.csv (pinned sha256).  Score files are the
label-free per-patient score files from fix1 and fix5a.  Only aggregate
numbers are written (no patient ids, no per-patient rows).

The EMBEDDED dict is injected at the top of the generated kernel main.py by
scripts/paper0/p0-fix6b/p0_fix6b.py.  When this file is imported as a module
EMBEDDED is None.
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
          "results seen; DEVIATIONS rows 7-8)")
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK = "p0-fix6b"

ESTIMAND_NAMES = [
    "auroc_A_full", "auroc_A_restricted", "delta_select_A",
    "auroc_C_biopsied", "auroc_C_all", "auroc_C_all_on_biopsied_patients",
    "delta_select_C", "delta_select_C_all_restricted",
    "paired_diff_A_minus_C", "paired_diff_A_minus_C_like_for_like",
]
OP_NAMES = [
    "mean_threshold_A", "mean_threshold_A_restricted",
    "arm_A_sensitivity_at_A_threshold", "arm_A_specificity_at_A_threshold",
    "arm_A_restricted_sensitivity_at_A_threshold",
    "arm_A_restricted_specificity_at_A_threshold",
    "retained_negatives_specificity_at_A_threshold",
    "arm_A_restricted_sensitivity_at_own_threshold",
    "arm_A_restricted_specificity_at_own_threshold",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# metadata / cohorts (VM only)
# --------------------------------------------------------------------------

def _parse_bool(raw):
    v = raw.strip().lower()
    if v in ("true", "1", "1.0", "yes", "y", "t"):
        return True
    if v in ("false", "0", "0.0", "no", "n", "f"):
        return False
    raise RuntimeError("unknown biopsed value")


_ROMAN = ("I", "II", "III", "IV", "V", "VI")


def _map_fitz(raw):
    v = raw.strip()
    if v == "":
        return "missing"
    up = v.upper()
    if up in _ROMAN:
        return up
    try:
        x = float(v)
    except ValueError:
        return "missing"
    if x.is_integer() and 1 <= int(x) <= 6:
        return _ROMAN[int(x) - 1]
    return "missing"


def load_metadata(path, pins):
    if os.path.getsize(path) != pins["metadata_bytes"]:
        raise RuntimeError("metadata bytes mismatch")
    if sha256_file(path) != pins["metadata_sha256"]:
        raise RuntimeError("metadata sha256 mismatch")
    need = ["patient_id", "img_id", "diagnostic", "biopsed", "region",
            "fitspatrick"]
    patients = {}
    n_rows = 0
    img_ids = set()
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        header = list(rd.fieldnames or [])
        miss = [c for c in need if c not in header]
        if miss:
            raise RuntimeError("metadata missing columns: %s; header=%s"
                               % (miss, header))
        for row in rd:
            n_rows += 1
            pid = row["patient_id"].strip()
            iid = row["img_id"].strip()
            diag = row["diagnostic"].strip().upper()
            if not pid or not iid:
                raise RuntimeError("empty patient_id or img_id")
            if iid in img_ids:
                raise RuntimeError("duplicate img_id")
            img_ids.add(iid)
            if diag in ("BCC", "SCC", "MEL"):
                ipos = True
            elif diag in ("ACK", "NEV", "SEK"):
                ipos = False
            else:
                raise RuntimeError("unknown diagnostic class")
            biop = _parse_bool(row["biopsed"])
            reg = row["region"].strip()
            fitz = _map_fitz(row["fitspatrick"])
            p = patients.get(pid)
            if p is None:
                p = {"pos_all": False, "pos_biop": False, "has_biop": False,
                     "has_nonbiop": False, "has_pos": False, "has_neg": False,
                     "regions": set(), "fitz": set(), "benign_dx": {}}
                patients[pid] = p
            if ipos:
                p["pos_all"] = True
                p["has_pos"] = True
                if biop:
                    p["pos_biop"] = True
            else:
                p["has_neg"] = True
                p["benign_dx"][diag] = p["benign_dx"].get(diag, 0) + 1
            if biop:
                p["has_biop"] = True
            else:
                p["has_nonbiop"] = True
            p["regions"].add(reg)
            p["fitz"].add(fitz)

    pids = sorted(patients)
    n = len(pids)
    label = np.array([patients[p]["pos_all"] for p in pids], dtype=bool)
    biopsied = np.array([patients[p]["has_biop"] for p in pids], dtype=bool)

    # cohort assertions (fail closed)
    counts = {
        "n_images": n_rows,
        "n_patients": n,
        "n_positive_patients": int(label.sum()),
        "n_negative_patients": int((~label).sum()),
        "n_biopsied_patients": int(biopsied.sum()),
        "n_biopsied_images": None,
        "n_removed_negatives": int(((~biopsied) & (~label)).sum()),
        "n_retained_negatives": int((biopsied & (~label)).sum()),
        "n_biopsied_positive_patients": int((biopsied & label).sum()),
    }
    problems = []
    if n_rows != 2298:
        problems.append("n_images")
    if n != 1373:
        problems.append("n_patients")
    if counts["n_positive_patients"] != 643:
        problems.append("n_positive_patients")
    if counts["n_negative_patients"] != 730:
        problems.append("n_negative_patients")
    if counts["n_biopsied_patients"] != 783:
        problems.append("n_biopsied_patients")
    if counts["n_removed_negatives"] != 590:
        problems.append("n_removed_negatives")
    if counts["n_retained_negatives"] != 140:
        problems.append("n_retained_negatives")
    if counts["n_biopsied_positive_patients"] != 643:
        problems.append("n_biopsied_positive_patients")
    if (label & (~biopsied)).any():
        problems.append("positive_not_biopsied")
    # label disagreements between all-image and biopsied-image labels
    n_disagree = 0
    n_biop_images = 0
    n_mix_posneg = 0
    n_mix_biop = 0
    for p in pids:
        d = patients[p]
        if d["has_biop"]:
            if bool(d["pos_biop"]) != bool(d["pos_all"]):
                n_disagree += 1
        if d["has_pos"] and d["has_neg"]:
            n_mix_posneg += 1
        if d["has_biop"] and d["has_nonbiop"]:
            n_mix_biop += 1
    counts["n_label_disagreements_biopsied_vs_all"] = n_disagree
    counts["n_patients_mixed_pos_neg_images"] = n_mix_posneg
    counts["n_patients_mixed_biopsied_images"] = n_mix_biop
    if n_disagree != 0:
        problems.append("label_disagreements")
    if n_mix_posneg != 110:
        problems.append("mixed_pos_neg_110")
    if n_mix_biop != 96:
        problems.append("mixed_biop_96")
    if problems:
        raise RuntimeError("cohort assertion failed: %s" % (problems,))

    region = []
    fitz = []
    neg_dx = []
    for p in pids:
        d = patients[p]
        regs = set(r for r in d["regions"])
        if len(regs) == 1:
            r = next(iter(regs))
            region.append(r if r != "" else "missing")
        else:
            region.append("mixed")
        fs = set(d["fitz"])
        if len(fs) == 1:
            fitz.append(next(iter(fs)))
        else:
            fitz.append("inconsistent")
        if d["benign_dx"]:
            best = sorted(d["benign_dx"].items(), key=lambda kv: (-kv[1], kv[0]))
            neg_dx.append(best[0][0])
        else:
            neg_dx.append(None)
    region = np.array(region, dtype=object)
    fitz = np.array(fitz, dtype=object)

    biop_idx = np.flatnonzero(biopsied)
    meta = {
        "pids": pids,
        "label": label,
        "biopsied": biopsied,
        "biop_idx": biop_idx,
        "region": region,
        "fitz": fitz,
        "neg_dx": neg_dx,
        "counts": counts,
    }
    return meta


def negative_diagnosis_counts(meta):
    out = {"removed": {}, "retained": {}}
    lbl = meta["label"]
    biop = meta["biopsied"]
    for i in np.flatnonzero(~lbl):
        g = "retained" if biop[i] else "removed"
        dx = meta["neg_dx"][i]
        out[g][dx] = out[g].get(dx, 0) + 1
    return out


# --------------------------------------------------------------------------
# score files
# --------------------------------------------------------------------------

def discover_bin_files(root="/kaggle/input"):
    out = {}
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            if fn.endswith(".bin"):
                if fn in out:
                    raise RuntimeError("duplicate score file name " + fn)
                out[fn] = os.path.join(dirpath, fn)
    return out


def discover_metadata(root="/kaggle/input", pins=None):
    found = []
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            if fn == "metadata.csv":
                p = os.path.join(dirpath, fn)
                if (pins is None or
                        (os.path.getsize(p) == pins["metadata_bytes"] and
                         sha256_file(p) == pins["metadata_sha256"])):
                    found.append(p)
    if len(found) != 1:
        raise RuntimeError("metadata.csv match count %d" % len(found))
    return found[0]


def read_score_file(path, expect_arm, expect_bb, expect_salt, expect_pool):
    """Return dict patient_id -> float for the one arm in this file."""
    with gzip.open(path, "rt", newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        hdr = list(rd.fieldnames or [])
        exp = ["patient_id", "arm", "partition", "pooling", "backbone",
               "score"]
        if hdr != exp:
            raise RuntimeError("score header mismatch in %s: %s"
                               % (os.path.basename(path), hdr))
        out = {}
        for row in rd:
            if (row["arm"] != expect_arm or row["partition"] != expect_salt
                    or row["pooling"] != expect_pool
                    or row["backbone"] != expect_bb):
                raise RuntimeError("score coordinate mismatch in %s"
                                   % os.path.basename(path))
            pid = row["patient_id"]
            if pid in out:
                raise RuntimeError("duplicate patient in score file")
            v = float(row["score"])
            if not np.isfinite(v) or v < 0.0 or v > 1.0:
                raise RuntimeError("score out of range")
            out[pid] = v
    return out


def load_scores(meta, pins, salts, backbones, poolings):
    files = discover_bin_files()
    score_pins = pins["score_files"]
    for name in score_pins:
        if name not in files:
            raise RuntimeError("missing score file " + name)
        if sha256_file(files[name]) != score_pins[name]:
            raise RuntimeError("score sha256 mismatch " + name)
    pids = meta["pids"]
    biop_idx = meta["biop_idx"]
    biop_pids = [pids[i] for i in biop_idx]
    all_set = set(pids)
    biop_set = set(biop_pids)
    scores = {}
    for bb in backbones:
        for pool in poolings:
            for salt in salts:
                key = (bb, pool, salt)
                rec = {}
                # fix1: A and A_restricted
                fn = "%s__%s__%s.bin" % (bb, salt, pool)
                with gzip.open(files[fn], "rt", newline="",
                               encoding="utf-8") as fh:
                    rd = csv.DictReader(fh)
                    hdr = list(rd.fieldnames or [])
                    exp = ["patient_id", "arm", "partition", "pooling",
                           "backbone", "score"]
                    if hdr != exp:
                        raise RuntimeError("score header mismatch " + fn)
                    arms = {}
                    for row in rd:
                        if (row["partition"] != salt
                                or row["pooling"] != pool
                                or row["backbone"] != bb):
                            raise RuntimeError("score coordinate mismatch " + fn)
                        arms.setdefault(row["arm"], {})[row["patient_id"]] = \
                            float(row["score"])
                if "A" not in arms or "A_restricted" not in arms:
                    raise RuntimeError("fix1 arms missing " + fn)
                a_all = arms["A"]
                a_res = arms["A_restricted"]
                if set(a_all) != all_set or len(a_all) != 1373:
                    raise RuntimeError("fix1 A patient set " + fn)
                if set(a_res) != biop_set or len(a_res) != 783:
                    raise RuntimeError("fix1 A_restricted patient set " + fn)
                va = np.array([a_all[p] for p in pids], dtype=np.float64)
                var = np.array([a_res[p] for p in biop_pids],
                               dtype=np.float64)
                if not np.isfinite(va).all() or not np.isfinite(var).all():
                    raise RuntimeError("non-finite fix1 score " + fn)
                if np.max(np.abs(va[biop_idx] - var)) > 1e-12:
                    raise RuntimeError("A vs A_restricted score mismatch " + fn)
                rec["A"] = va
                rec["A_restricted"] = var
                # fix5a call (C_all)
                fn = "call__%s__%s__%s.bin" % (bb, salt, pool)
                c_all = read_score_file(files[fn], "C_all", bb, salt, pool)
                if set(c_all) != all_set or len(c_all) != 1373:
                    raise RuntimeError("C_all patient set " + fn)
                rec["C_all"] = np.array([c_all[p] for p in pids],
                                        dtype=np.float64)
                # fix5a cbiop (C_biopsied)
                fn = "cbiop__%s__%s__%s.bin" % (bb, salt, pool)
                c_bio = read_score_file(files[fn], "C_biopsied", bb, salt,
                                        pool)
                if set(c_bio) != biop_set or len(c_bio) != 783:
                    raise RuntimeError("C_biopsied patient set " + fn)
                rec["C_biopsied"] = np.array([c_bio[p] for p in biop_pids],
                                             dtype=np.float64)
                scores[key] = rec
    return scores, files


# --------------------------------------------------------------------------
# AUROC and bootstrap machinery (independent)
# --------------------------------------------------------------------------

def auroc_rank(scores, labels):
    """Tie-aware Mann-Whitney AUROC via average ranks.  None if one class."""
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
    """Protocol bootstrap draws: one rng.integers(0, n_full, size=n_full)
    per draw from numpy.random.default_rng(seed); returns the draw-count
    matrix C[d, i] = multiplicity of patient i (canonical sorted order)."""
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
    """Per-draw tie-aware AUROC from resample multiplicities C (D x n).

    pos_mask / neg_mask are boolean arrays over the n canonical patients.
    Returns (auc array with NaN where a class is missing, P, N).
    """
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
    return out, P, N


def combine_draws(per_partition, n_boot):
    """per_partition: dict salt -> 1-D array (n_boot,) (NaN where missing).
    Drop a draw if any partition lacks a class; per-draw mean over partitions."""
    salts = sorted(per_partition)
    M = np.vstack([per_partition[s] for s in salts])
    valid = ~np.isnan(M).any(axis=0)
    n_used = int(valid.sum())
    if n_used == 0:
        return None, None, 0, n_boot
    vals = M[:, valid].mean(axis=0)
    ci = [float(np.percentile(vals, 2.5)),
          float(np.percentile(vals, 97.5))]
    return vals, ci, n_used, n_boot - n_used


# --------------------------------------------------------------------------
# stage 1 computations
# --------------------------------------------------------------------------

def _fold_of(salt, pids):
    return np.array([int(hashlib.sha256((salt + "|" + p).encode()).hexdigest(),
                         16) % 5 for p in pids], dtype=np.int64)


def compute_item41(meta, scores, salts, backbones, poolings, C, n_boot):
    label = meta["label"]
    biop = meta["biopsied"]
    POS = label
    NEG = ~label
    RETAINED = (~label) & biop
    REMOVED = (~label) & (~biop)
    out = {"cells": {}}
    for bb in backbones:
        for pool in poolings:
            cell = "%s__%s" % (bb, pool)
            est_point = {name: {} for name in ESTIMAND_NAMES[:9]}
            est_point["paired_diff_A_minus_C_like_for_like"] = {}
            draw_series = {name: {} for name in ESTIMAND_NAMES}
            mech = {k: {} for k in ("auc_pos_vs_removed_neg",
                                    "auc_pos_vs_retained_neg",
                                    "auc_A_pos_vs_removed_neg",
                                    "auc_A_pos_vs_retained_neg")}
            mech_dx = {}
            for salt in salts:
                rec = scores[(bb, pool, salt)]
                A = rec["A"]
                Ca = rec["C_all"]
                # full vector for C_biopsied (zeros outside biopsied; masked)
                Cb_full = np.zeros(len(label), dtype=np.float64)
                Cb_full[meta["biop_idx"]] = rec["C_biopsied"]
                # point values (rank AUROC, unresampled)
                p_af = auroc_rank(A, label)
                p_ar = auroc_rank(A[meta["biop_idx"]], label[meta["biop_idx"]])
                p_ca = auroc_rank(Ca, label)
                p_cr = auroc_rank(Ca[meta["biop_idx"]],
                                  label[meta["biop_idx"]])
                p_cb = auroc_rank(rec["C_biopsied"],
                                  label[meta["biop_idx"]])
                est_point["auroc_A_full"][salt] = p_af
                est_point["auroc_A_restricted"][salt] = p_ar
                est_point["delta_select_A"][salt] = p_af - p_ar
                est_point["auroc_C_biopsied"][salt] = p_cb
                est_point["auroc_C_all"][salt] = p_ca
                est_point["auroc_C_all_on_biopsied_patients"][salt] = p_cr
                est_point["delta_select_C"][salt] = p_ca - p_cb
                est_point["delta_select_C_all_restricted"][salt] = p_ca - p_cr
                est_point["paired_diff_A_minus_C"][salt] = \
                    (p_af - p_ar) - (p_ca - p_cb)
                est_point["paired_diff_A_minus_C_like_for_like"][salt] = \
                    (p_af - p_ar) - (p_ca - p_cr)
                # bootstrap draw arrays
                prepA = prep_scores(A)
                prepCa = prep_scores(Ca)
                prepCb = prep_scores(Cb_full)
                Af = draws_auc(prepA, C, POS, NEG)[0]
                Ar = draws_auc(prepA, C, POS, RETAINED)[0]
                Ca_d = draws_auc(prepCa, C, POS, NEG)[0]
                Cr = draws_auc(prepCa, C, POS, RETAINED)[0]
                Cb = draws_auc(prepCb, C, POS, RETAINED)[0]
                draw_series["auroc_A_full"][salt] = Af
                draw_series["auroc_A_restricted"][salt] = Ar
                draw_series["auroc_C_all"][salt] = Ca_d
                draw_series["auroc_C_all_on_biopsied_patients"][salt] = Cr
                draw_series["auroc_C_biopsied"][salt] = Cb
                draw_series["delta_select_A"][salt] = Af - Ar
                draw_series["delta_select_C"][salt] = Ca_d - Cb
                draw_series["delta_select_C_all_restricted"][salt] = Ca_d - Cr
                draw_series["paired_diff_A_minus_C"][salt] = \
                    (Af - Ar) - (Ca_d - Cb)
                draw_series["paired_diff_A_minus_C_like_for_like"][salt] = \
                    (Af - Ar) - (Ca_d - Cr)
                # mechanism split points (means over partitions later)
                idx_pr = np.flatnonzero(POS | REMOVED)
                idx_pt = np.flatnonzero(POS | RETAINED)
                mech["auc_pos_vs_removed_neg"][salt] = auroc_rank(
                    Ca[idx_pr], POS[idx_pr])
                mech["auc_pos_vs_retained_neg"][salt] = auroc_rank(
                    Ca[idx_pt], POS[idx_pt])
                mech["auc_A_pos_vs_removed_neg"][salt] = auroc_rank(
                    A[idx_pr], POS[idx_pr])
                mech["auc_A_pos_vs_retained_neg"][salt] = auroc_rank(
                    A[idx_pt], POS[idx_pt])
                # by negative diagnosis (C_all scores)
                for dx in sorted(set(x for x in meta["neg_dx"] if x)):
                    rem_dx = REMOVED & _dx_mask(meta, dx)
                    ret_dx = RETAINED & _dx_mask(meta, dx)
                    d = mech_dx.setdefault(dx, {
                        "auc_pos_vs_removed": {}, "auc_pos_vs_retained": {},
                        "mean_score_removed": {}, "mean_score_retained": {},
                        "n_removed": int(rem_dx.sum()),
                        "n_retained": int(ret_dx.sum())})
                    i1 = np.flatnonzero(POS | rem_dx)
                    i2 = np.flatnonzero(POS | ret_dx)
                    d["auc_pos_vs_removed"][salt] = auroc_rank(
                        Ca[i1], POS[i1])
                    d["auc_pos_vs_retained"][salt] = auroc_rank(
                        Ca[i2], POS[i2])
                    d["mean_score_removed"][salt] = (
                        float(Ca[rem_dx].mean()) if rem_dx.any() else None)
                    d["mean_score_retained"][salt] = (
                        float(Ca[ret_dx].mean()) if ret_dx.any() else None)
                print("  item41 %s %s done" % (cell, salt), flush=True)

            cells_est = {}
            for name in ESTIMAND_NAMES:
                pts = est_point[name]
                per_salt = {s: pts[s] for s in salts}
                point = float(np.mean([per_salt[s] for s in salts]))
                vals, ci, n_used, n_dropped = combine_draws(
                    draw_series[name], n_boot)
                cells_est[name] = {
                    "point": point,
                    "per_partition_point": per_salt,
                    "ci": ci,
                    "n_used": n_used,
                    "n_dropped": n_dropped,
                }
            cells_mech = {}
            for k, v in mech.items():
                per_salt = {s: v[s] for s in salts}
                cells_mech[k] = {
                    "point": float(np.mean([per_salt[s] for s in salts])),
                    "per_partition": per_salt,
                }
            cells_dx = {}
            for dx, d in mech_dx.items():
                nd = {}
                for k in ("auc_pos_vs_removed", "auc_pos_vs_retained",
                          "mean_score_removed", "mean_score_retained"):
                    per_salt = {s: d[k][s] for s in salts}
                    vals = [per_salt[s] for s in salts
                            if per_salt[s] is not None]
                    nd[k] = (per_salt if k.startswith("auc")
                             else (float(np.mean(vals)) if vals else None))
                    if k.startswith("auc"):
                        nd[k] = {
                            "per_partition": per_salt,
                            "mean_over_partitions": (
                                float(np.mean([per_salt[s] for s in salts]))
                                if all(per_salt[s] is not None for s in salts)
                                else None),
                        }
                nd["n_removed"] = d["n_removed"]
                nd["n_retained"] = d["n_retained"]
                cells_dx[dx] = nd
            out["cells"][cell] = {
                "estimands": cells_est,
                "mechanism": dict(cells_mech,
                                  by_negative_diagnosis=cells_dx),
            }
    return out


def _dx_mask(meta, dx):
    return np.array([x == dx for x in meta["neg_dx"]], dtype=bool)


def compute_item43(meta, scores, embedded, salts, backbones, poolings):
    thresholds = embedded["thresholds"]
    label = meta["label"]
    biop = meta["biopsied"]
    pids = meta["pids"]
    biop_idx = meta["biop_idx"]
    POS = label
    NEG = ~label
    out = {"cells": {}}
    for bb in backbones:
        for pool in poolings:
            cell = "%s__%s" % (bb, pool)
            per_part = {name: {} for name in OP_NAMES}
            for salt in salts:
                rec = scores[(bb, pool, salt)]
                thrA = np.asarray(thresholds[cell][salt]["A"],
                                  dtype=np.float64)
                thrAR = np.asarray(thresholds[cell][salt]["A_restricted"],
                                   dtype=np.float64)
                if thrA.shape != (5,) or thrAR.shape != (5,):
                    raise RuntimeError("threshold shape " + cell + " " + salt)
                folds = _fold_of(salt, pids)
                # Arm A
                pred = rec["A"] >= thrA[folds]
                tp = int((pred & POS).sum())
                tn = int(((~pred) & NEG).sum())
                per_part["arm_A_sensitivity_at_A_threshold"][salt] = \
                    tp / int(POS.sum())
                per_part["arm_A_specificity_at_A_threshold"][salt] = \
                    tn / int(NEG.sum())
                # Arm A-restricted at Arm A's thresholds (783 patients)
                fb = folds[biop_idx]
                predb = rec["A_restricted"] >= thrA[fb]
                lbl_b = label[biop_idx]
                pos_b = lbl_b
                neg_b = ~lbl_b
                tp_b = int((predb & pos_b).sum())
                tn_b = int(((~predb) & neg_b).sum())
                sens_b = tp_b / int(pos_b.sum())
                spec_b = tn_b / int(neg_b.sum())
                per_part["arm_A_restricted_sensitivity_at_A_threshold"][salt] \
                    = sens_b
                per_part["arm_A_restricted_specificity_at_A_threshold"][salt] \
                    = spec_b
                per_part["retained_negatives_specificity_at_A_threshold"][salt]\
                    = spec_b
                # Arm A-restricted at its own thresholds
                predb2 = rec["A_restricted"] >= thrAR[fb]
                per_part["arm_A_restricted_sensitivity_at_own_threshold"][
                    salt] = int((predb2 & pos_b).sum()) / int(pos_b.sum())
                per_part["arm_A_restricted_specificity_at_own_threshold"][
                    salt] = int(((~predb2) & neg_b).sum()) / int(neg_b.sum())
                per_part["mean_threshold_A"][salt] = float(thrA.mean())
                per_part["mean_threshold_A_restricted"][salt] = \
                    float(thrAR.mean())
            mean_over = {}
            for name in OP_NAMES:
                mean_over[name] = float(np.mean(
                    [per_part[name][s] for s in salts]))
            out["cells"][cell] = {
                "mean_over_partitions": mean_over,
                "per_partition": per_part,
            }
    return out


def _subgroup_cell(meta, scores_by_salt, C, salts, pos_mask, neg_mask,
                   n_boot):
    """Point per partition, mean over partitions and bootstrap CI for a cell
    defined by pos_mask / neg_mask over the canonical 1373 patients."""
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_pos == 0 or n_neg == 0:
        return {
            "n_pos": n_pos, "n_neg": n_neg,
            "auroc": None, "ci": None, "n_used": 0, "n_dropped": n_boot,
            "per_partition": {s: None for s in salts},
            "reason": "cell lacks a class",
        }
    incl = pos_mask | neg_mask
    idxs = np.flatnonzero(incl)
    y = pos_mask[idxs]
    ppoint = {}
    dseries = {}
    for salt in salts:
        vec = scores_by_salt[salt]
        pt = auroc_rank(vec[idxs], y)
        ppoint[salt] = pt
        prep = prep_scores(vec)
        dseries[salt] = draws_auc(prep, C, pos_mask, neg_mask)[0]
    vals, ci, n_used, n_dropped = combine_draws(dseries, n_boot)
    return {
        "n_pos": n_pos, "n_neg": n_neg,
        "auroc": float(np.mean([ppoint[s] for s in salts])),
        "ci": ci,
        "n_used": n_used,
        "n_dropped": n_dropped,
        "per_partition": ppoint,
    }


def _region_category_masks(meta, pos_pool, neg_pool, min_pos, min_neg):
    """Return dict cat -> (pos_mask, neg_mask) for kept categories plus
    'other' (union of non-kept categories)."""
    region = meta["region"]
    cats = sorted(set(region.tolist()))
    masks = {}
    kept = []
    others = []
    for c in cats:
        cm = np.array([r == c for r in region], dtype=bool)
        np_ = int((pos_pool & cm).sum())
        nn_ = int((neg_pool & cm).sum())
        if np_ >= min_pos and nn_ >= min_neg:
            kept.append(c)
            masks[c] = (pos_pool & cm, neg_pool & cm)
        else:
            others.append(c)
    if others:
        om = np.array([r in set(others) for r in region], dtype=bool)
        masks["other"] = (pos_pool & om, neg_pool & om)
    return masks, kept, others


def _fitz_category_masks(meta, pos_pool, neg_pool, cats):
    fitz = meta["fitz"]
    masks = {}
    for c in cats:
        cm = np.array([f == c for f in fitz], dtype=bool)
        masks[c] = (pos_pool & cm, neg_pool & cm)
    return masks


def compute_item44(meta, scores, salts, backbones, C, n_boot, min_pos,
                   min_neg):
    label = meta["label"]
    biop = meta["biopsied"]
    POS = label
    NEG = ~label
    RETAINED = (~label) & biop
    region = meta["region"]
    fitz = meta["fitz"]
    out = {"region": {}, "fitzpatrick_biopsied": {}}
    # ---- region (max pooling only) ----
    for arm, pos_pool, neg_pool in (("A", POS, NEG),
                                    ("A_restricted", POS, RETAINED)):
        masks, kept, others = _region_category_masks(
            meta, pos_pool, neg_pool, min_pos, min_neg)
        out["region"][arm] = {
            "cells": {},
            "kept_categories": kept,
            "collapsed_into_other": others,
            "category_counts_in_cohort": {
                c: [int((pos_pool & np.array([r == c for r in region],
                                             dtype=bool)).sum()),
                    int((neg_pool & np.array([r == c for r in region],
                                             dtype=bool)).sum())]
                for c in sorted(set(region.tolist()))
            },
        }
        for cat, (pm, nm) in masks.items():
            by_bb = {}
            for bb in backbones:
                sbs = {s: scores[(bb, "max", s)]["A"] for s in salts}
                by_bb[bb] = _subgroup_cell(meta, sbs, C, salts, pm, nm,
                                           n_boot)
                print("  item44 region %s %s %s done" % (arm, cat, bb),
                      flush=True)
            out["region"][arm]["cells"][cat] = by_bb
    # ---- Fitzpatrick, biopsied cohort ----
    cats = ["I", "II", "III", "IV", "V", "VI", "inconsistent", "missing"]
    masks = _fitz_category_masks(meta, POS, RETAINED, cats)
    for cat in cats:
        pm, nm = masks[cat]
        by_bb = {}
        for bb in backbones:
            sbs = {s: scores[(bb, "max", s)]["A"] for s in salts}
            by_bb[bb] = _subgroup_cell(meta, sbs, C, salts, pm, nm, n_boot)
            print("  item44 fitz %s %s done" % (cat, bb), flush=True)
        out["fitzpatrick_biopsied"][cat] = by_bb
    out["fitzpatrick_biopsied_categories"] = cats
    return out


def run(embedded):
    t_start = time.time()
    pins = embedded["pins"]
    const = embedded["constants"]
    salts = list(const["salts"])
    backbones = list(const["backbones"])
    poolings = list(const["poolings"])
    n_boot = int(const["n_boot"])
    seed = int(const["seed"])
    print("p0-fix6b stage 1 VM recheck start", flush=True)

    meta_path = discover_metadata(pins=pins)
    print("metadata:", os.path.basename(meta_path), flush=True)
    meta = load_metadata(meta_path, pins)
    print("cohort asserted:", meta["counts"], flush=True)

    scores, files = load_scores(meta, pins, salts, backbones, poolings)
    print("score files verified and loaded: %d configs"
          % len(scores), flush=True)
    input_pins = {name: pins["score_files"][name]
                  for name in sorted(pins["score_files"])}

    C = build_bootstrap_counts(len(meta["pids"]), n_boot, seed)
    print("bootstrap counts built (%.1f s)" % (time.time() - t_start),
          flush=True)

    item41 = compute_item41(meta, scores, salts, backbones, poolings, C,
                            n_boot)
    print("item41 done (%.1f s)" % (time.time() - t_start), flush=True)
    item43 = compute_item43(meta, scores, embedded, salts, backbones,
                            poolings)
    print("item43 done (%.1f s)" % (time.time() - t_start), flush=True)
    item44 = compute_item44(meta, scores, salts, backbones, C, n_boot,
                            int(const["region_min_pos"]),
                            int(const["region_min_neg"]))
    print("item44 done (%.1f s)" % (time.time() - t_start), flush=True)

    dx_counts = negative_diagnosis_counts(meta)
    result = {
        "header": HEADER,
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK,
        "stage": 1,
        "status": "OK",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cohort": dict(meta["counts"],
                       negative_diagnosis_counts=dx_counts),
        "inputs": {
            "metadata_sha256": pins["metadata_sha256"],
            "metadata_bytes": pins["metadata_bytes"],
            "score_files_sha256": input_pins,
            "n_score_files": len(input_pins),
            "thresholds_source": embedded.get("thresholds_source"),
        },
        "settings": {
            "seed": seed, "n_boot": n_boot, "salts": salts,
            "backbones": backbones, "poolings": poolings,
            "region_min_pos": int(const["region_min_pos"]),
            "region_min_neg": int(const["region_min_neg"]),
            "bootstrap": "patient resample over 1373 sorted patient ids, "
                         "one rng.integers(0,1373,1373) call per draw, shared "
                         "across partitions; per-draw mean over 10 partitions; "
                         "95% percentile linear; draws lacking a class in any "
                         "needed set dropped and counted",
            "auroc": "tie-aware Mann-Whitney (average ranks for ties)",
        },
        "checks": {
            "cohort_counts_asserted": True,
            "metadata_sha256_verified": True,
            "score_files_sha256_verified": len(input_pins),
            "A_equals_A_restricted_on_783": True,
        },
        "item41": item41,
        "item43": item43,
        "item44": item44,
        "item45": {
            "recheckable_from_saved_scores": False,
            "reason": "p0-fix5c duplicate rerun cells (dup_inner_grouped.json "
                      "and the 12 per-cell JSONs) saved aggregate results "
                      "only (single partition p0-split-01, no per-patient "
                      "scores); no score files exist for the T=8/T=10 "
                      "grouped-inner-fold rerun, so section 4.5 cannot be "
                      "recomputed from raw per-patient scores.",
        },
        "elapsed_s": round(time.time() - t_start, 3),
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
               "task": TASK, "stage": 1, "status": "ERROR",
               "error": "%s: %s" % (type(exc).__name__, str(exc)[:1500]),
               "elapsed_s": round(time.time() - t0, 3)}
        rc = 1
    path = os.path.join(out_dir, "vm_result.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)
    print("p0-fix6b vm_result status=%s elapsed=%.1fs path=%s"
          % (res.get("status"), time.time() - t0, path), flush=True)
    return rc


if __name__ == "__main__":
    emb = globals().get("EMBEDDED")
    if emb is None:
        print("EMBEDDED not injected", flush=True)
        sys.exit(2)
    sys.exit(main(emb))
