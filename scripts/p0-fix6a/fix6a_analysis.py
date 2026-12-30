#!/usr/bin/env python3
"""fix6a_analysis.py -- Paper 0 p0-fix6a size-matched training control (analysis core).

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen; DEVIATIONS rows 7-10)
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

This module holds the pure analysis code for DEVIATIONS row 9(b), Arm S:
  * deterministic per-(partition, fold, draw) negative-patient sampler;
  * Arm S training-row construction and per-fold refit (same lambda grid and
    inner patient-grouped stratified CV as fix1's engine);
  * all-image patient scoring and the item-2 estimates with the protocol
    bootstrap (seed 20261220, 5000 draws, one patient resample per draw
    applied to every arm, partition and draw);
  * full-precision verification helpers and table rendering.

No labels, metadata, features or images are ever written by this module;
it returns aggregate results plus label-free score vectors in memory.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

import rob_engine as E

TASK_ID = "p0-fix6a"
POST_PROTOCOL_HEADER = (
    "POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; "
    "results seen; DEVIATIONS rows 7-10)")
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"

REFERENCE_BACKBONES = ("dinov2ref", "clip", "convnext")
POOLINGS = ("max", "mean")
P0_SALTS = tuple("p0-split-%02d" % i for i in range(1, 11))
CELLS = tuple("%s__%s" % (b, p) for b in REFERENCE_BACKBONES for p in POOLINGS)
BACKBONE_DIM = {"dinov2ref": 768, "clip": 768, "convnext": 1024}

N_DRAWS_PLANNED = 20
N_DRAWS_REDUCED = 10
BOOT_N = 5000
BOOT_SEED = 20261220
ALPHA = 0.05
DRAW_SEED_PREFIX = "p0-fix6a"

ESTIMAND_KEYS = (
    "auroc_A_full", "auroc_A_restricted", "gap_A",
    "auroc_C_all", "auroc_C_restricted", "gap_C",
    "auroc_S_all", "auroc_S_restricted", "gap_S",
    "paired_A_minus_C", "paired_A_minus_S", "paired_S_minus_C",
    "auc_pos_vs_removed_A", "auc_pos_vs_removed_C",
    "auc_pos_vs_removed_S",
)

CELL_DRAW_KEYS = ("gap_S", "auroc_S_all", "auroc_S_restricted",
                  "auc_pos_vs_removed_S")


# --------------------------------------------------------------------------- #
# Small io / json helpers
# --------------------------------------------------------------------------- #
def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def py(value):
    """Recursively convert numpy types to plain JSON-serialisable python."""
    if isinstance(value, dict):
        return {str(k): py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [py(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        v = float(value)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return py(value.tolist())
    if isinstance(value, float):
        if np.isnan(value) or np.isinf(value):
            return None
        return value
    return value


def write_json_atomic(path, obj) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(py(obj), fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, str(path))
    return sha256_file(path)


def write_text_atomic(path, text: str) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, str(path))
    return sha256_file(path)


def _percentile_ci(values, alpha: float):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    lo_q = 100.0 * float(alpha) / 2.0
    hi_q = 100.0 * (1.0 - float(alpha) / 2.0)
    return [float(np.percentile(v, lo_q)), float(np.percentile(v, hi_q))]


# --------------------------------------------------------------------------- #
# Sampler: DEVIATIONS row 9(b), task p0-fix6a item 1
# --------------------------------------------------------------------------- #
def draw_seed_hex(partition, fold, draw) -> str:
    """First 8 hex characters of sha256('p0-fix6a|<partition>|<fold>|<draw>')."""
    key = "%s|%s|%d|%d" % (DRAW_SEED_PREFIX, str(partition), int(fold),
                           int(draw))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def draw_seed(partition, fold, draw) -> int:
    return int(draw_seed_hex(partition, fold, draw), 16)


def draw_negative_patients(partition, fold, draw, candidates, k) -> list:
    """Draw k negative patients without replacement from `candidates`.

    Deterministic partial Fisher-Yates over the ascending-sorted candidate
    list using numpy.random.default_rng(int(sha256(...).hexdigest()[:8],16)):
    at step i = 0..k-1, j = rng.integers(i, len(candidates)) and entries i, j
    are swapped; the first k entries are the drawn set.  Returned in ascending
    string order.  Independent of encoder, pooling and any score or label
    value beyond membership of the candidate list.
    """
    cands = sorted(str(p) for p in candidates)
    if len(set(cands)) != len(cands):
        raise E.EvalError("draw_candidates_not_unique",
                          {"partition": str(partition), "fold": int(fold)})
    k = int(k)
    if k < 0 or k > len(cands):
        raise E.EvalError("draw_k_out_of_range", {
            "k": k, "n_candidates": len(cands)})
    if k == 0:
        return []
    rng = np.random.default_rng(draw_seed(partition, fold, draw))
    pool = list(range(len(cands)))
    picked = []
    for i in range(k):
        j = int(rng.integers(i, len(cands)))
        pool[i], pool[j] = pool[j], pool[i]
        picked.append(cands[pool[i]])
    return sorted(picked)


def build_partition_plan(records, salt, n_draws, *, n_folds=None):
    """Per-(partition, fold, draw) Arm S training plan (no image arrays).

    Returns a dict with, for each outer fold f in 0..n_folds-1:
      * pos_train_pids: positive training-fold patients (all biopsied);
      * biop_neg_train_pids: biopsied-negative training-fold patients (k);
      * removed_neg_train_pids: non-biopsied negative training-fold patients;
      * neg_candidates: all negative training-fold patients, sorted;
      * k_draw: k = len(biop_neg_train_pids);
      * draws: [sorted list of k drawn negative patients] for d=0..n_draws-1;
      * counts: per-arm training count record (A, C, S over draws).
    """
    n_folds = int(E.N_FOLDS if n_folds is None else n_folds)
    if str(salt) not in E.SALTS:
        raise E.EvalError("salt_not_allowed", {"salt": str(salt)})
    pids_img = [str(r["patient_id"]) for r in records]
    y_img = np.array([int(r["label"]) for r in records], dtype=np.int64)
    bio_img = np.array([int(r["biopsied"]) for r in records], dtype=np.int64)
    pat_label = {}
    pat_images = {}
    pat_biop = {}
    for p, y, b in zip(pids_img, y_img, bio_img):
        pat_label[p] = max(pat_label.get(p, 0), int(y))
        pat_images[p] = pat_images.get(p, 0) + 1
        pat_biop[p] = pat_biop.get(p, 0) or int(b)
    patients = sorted(pat_label)
    pf = {p: int(E.fold_of_patient(p, salt)) for p in patients}
    n_mixed_label_patients = int(sum(
        1 for p in patients
        if len(set(int(y) for q, y in zip(pids_img, y_img) if q == p)) > 1))
    img_count_by_pat = {p: int(sum(1 for q in pids_img if q == p))
                        for p in patients}
    biop_img_count_by_pat = {
        p: int(sum(1 for q, b in zip(pids_img, bio_img) if q == p and b == 1))
        for p in patients}
    folds = {}
    for f in range(n_folds):
        train = [p for p in patients if pf[p] != f]
        test = [p for p in patients if pf[p] == f]
        pos_train = sorted(p for p in train if pat_label[p] == 1)
        neg_train = sorted(p for p in train if pat_label[p] == 0)
        biop_neg_train = sorted(p for p in neg_train if pat_biop[p])
        removed_neg_train = sorted(p for p in neg_train if not pat_biop[p])
        k = len(biop_neg_train)
        draws = [draw_negative_patients(salt, f, d, neg_train, k)
                 for d in range(int(n_draws))]
        # ---- realised counts ----
        n_img = lambda plist: int(sum(img_count_by_pat[p] for p in plist))
        n_bio_img = lambda plist: int(sum(biop_img_count_by_pat[p] for p in plist))
        counts_A = {
            "n_train_patients": len(train),
            "n_positive_patients": len(pos_train),
            "n_negative_patients": len(neg_train),
            "n_negative_images": n_img(neg_train),
            "n_negative_patients_non_biopsied": len(removed_neg_train),
            "n_negative_images_non_biopsied": n_img(removed_neg_train),
            "share_negative_patients_non_biopsied": (
                float(len(removed_neg_train)) / len(neg_train)
                if neg_train else None),
            "share_negative_images_non_biopsied": (
                float(n_img(removed_neg_train)) / n_img(neg_train)
                if n_img(neg_train) else None),
        }
        counts_C = {
            "n_train_patients": len(pos_train) + len(biop_neg_train),
            "n_positive_patients": len(pos_train),
            "n_negative_patients": len(biop_neg_train),
            "n_negative_images": n_bio_img(biop_neg_train),
            "n_negative_patients_non_biopsied": 0,
            "n_negative_images_non_biopsied": 0,
            "share_negative_patients_non_biopsied": 0.0,
            "share_negative_images_non_biopsied": 0.0,
        }
        s_rows = []
        for d in range(int(n_draws)):
            drawn = draws[d]
            nb_images = n_img(drawn)
            nb_removed = len([p for p in drawn if not pat_biop[p]])
            nb_removed_images = n_img([p for p in drawn if not pat_biop[p]])
            s_rows.append({
                "n_train_patients": len(pos_train) + len(drawn),
                "n_positive_patients": len(pos_train),
                "n_negative_patients": len(drawn),
                "n_negative_images": nb_images,
                "n_negative_patients_non_biopsied": nb_removed,
                "n_negative_images_non_biopsied": nb_removed_images,
                "share_negative_patients_non_biopsied": (
                    float(nb_removed) / len(drawn) if drawn else None),
                "share_negative_images_non_biopsied": (
                    float(nb_removed_images) / nb_images if nb_images else None),
            })
        fields = sorted(counts_A)

        def _mean_field(vals):
            vals = [float(x) for x in vals if x is not None]
            return float(np.mean(vals)) if vals else None

        counts_S_mean = {kk: _mean_field([r[kk] for r in s_rows])
                         for kk in fields}
        folds[int(f)] = {
            "fold": int(f),
            "n_test_patients": len(test),
            "n_train_images_armC": int(((bio_img == 1)
                                        & (np.array([pf[p] for p in pids_img])
                                           != f)).sum()),
            "pos_train_pids": pos_train,
            "biop_neg_train_pids": biop_neg_train,
            "removed_neg_train_pids": removed_neg_train,
            "neg_candidates": neg_train,
            "k_draw": int(k),
            "draws": draws,
            "counts_A": counts_A,
            "counts_C": counts_C,
            "counts_S_per_draw": s_rows,
            "counts_S_mean": counts_S_mean,
        }
    return {
        "salt": str(salt),
        "n_folds": int(n_folds),
        "n_draws": int(n_draws),
        "n_patients": int(len(patients)),
        "n_mixed_label_patients": int(n_mixed_label_patients),
        "patients": patients,
        "folds": folds,
    }


def summarize_training_counts(plans):
    """Mean over partitions of the per-partition mean over folds/draws."""
    plans = [plans[s] for s in sorted(plans)]
    out = {}
    key_of = {"A": "counts_A", "C": "counts_C", "S": "counts_S_mean"}
    for arm in ("A", "C", "S"):
        fields = None
        per_part = {}
        for plan in plans:
            fold_vals = [plan["folds"][f][key_of[arm]]
                         for f in sorted(plan["folds"])]
            fields = sorted(fold_vals[0])
            per_part[plan["salt"]] = {
                kk: float(np.mean([v[kk] for v in fold_vals
                                   if v.get(kk) is not None]))
                if any(v.get(kk) is not None for v in fold_vals) else None
                for kk in fields}
        out[arm] = {
            "mean_over_partitions": {
                kk: float(np.mean([per_part[s][kk] for s in sorted(per_part)
                                   if per_part[s][kk] is not None]))
                for kk in fields},
            "per_partition": per_part,
            "definition": (
                "mean over the 10 p0-split partitions of the per-partition "
                "mean over the 5 outer folds (over the draws too for S) of "
                "the realised training negative counts"),
        }
    return out


# --------------------------------------------------------------------------- #
# Arm S training rows and per-fold refit
# --------------------------------------------------------------------------- #
def build_s_row_masks(records, salt, plan, n_draws):
    """Boolean row masks over the metadata rows for Arm C and Arm S.

    Arm C training rows for fold f = biopsied images of patients with
    fold != f (identical to fix5a's Arm C loop).  Arm S rows for (f, draw) =
    Arm C rows whose patient is positive  +  all images of each drawn
    negative patient.  Positive patients' rows are untouched.
    """
    pids_img = [str(r["patient_id"]) for r in records]
    y_img = np.array([int(r["label"]) for r in records], dtype=np.int64)
    bio_img = np.array([int(r["biopsied"]) for r in records], dtype=np.int64)
    pat_label = {}
    for p, y in zip(pids_img, y_img):
        pat_label[p] = max(pat_label.get(p, 0), int(y))
    folds_img = np.array([int(E.fold_of_patient(p, salt)) for p in pids_img],
                         dtype=np.int64)
    pl_img = np.array([pat_label[p] for p in pids_img], dtype=np.int64)
    out = {}
    for f in sorted(plan["folds"]):
        foldrec = plan["folds"][f]
        armc = (bio_img == 1) & (folds_img != int(f))
        pos_rows = armc & (pl_img == 1)
        biopneg_rows = armc & (pl_img == 0)
        # Arm C training-row patient sets
        armc_pat = sorted(set(pids_img[i] for i in np.flatnonzero(armc)))
        if armc_pat != sorted(set(foldrec["pos_train_pids"])
                              | set(foldrec["biop_neg_train_pids"])):
            raise E.EvalError("armC_rows_patient_mismatch", {"fold": int(f)})
        s_masks = []
        for d in range(int(n_draws)):
            drawn = set(str(p) for p in foldrec["draws"][d])
            row_drawn = np.array([p in drawn for p in pids_img], dtype=bool)
            mask = pos_rows | row_drawn
            s_masks.append(mask)
        out[int(f)] = {
            "armc_rows": armc,
            "pos_rows": pos_rows,
            "biopneg_rows": biopneg_rows,
            "s_rows": s_masks,
            "biop_img": bio_img,
            "positives_rows_kept": bool(np.array_equal(
                pos_rows, armc & (pl_img == 1))),
        }
    return {
        "salt": str(salt),
        "pids_img": pids_img,
        "y_img": y_img,
        "bio_img": bio_img,
        "folds_img": folds_img,
        "pl_img": pl_img,
        "folds": out,
    }


def check_s_masks(plan, masks):
    """Item-3 checks on the training-row construction (per partition)."""
    res = {}
    for f in sorted(plan["folds"]):
        foldrec = plan["folds"][f]
        m = masks["folds"][f]
        armc = m["armc_rows"]
        pids_img = masks["pids_img"]
        folds_img = masks["folds_img"]
        test_rows = np.flatnonzero(folds_img == int(f))
        test_patients = set(pids_img[i] for i in test_rows)
        armc_pat = set(pids_img[i] for i in np.flatnonzero(armc))
        armc_neg_pat = set(pids_img[i] for i in np.flatnonzero(m["biopneg_rows"]))
        armc_pos_pat = set(pids_img[i] for i in np.flatnonzero(m["pos_rows"]))
        if len(armc_neg_pat) != foldrec["k_draw"]:
            raise E.EvalError("k_draw_vs_rows_mismatch", {
                "fold": int(f), "rows": len(armc_neg_pat),
                "k": int(foldrec["k_draw"])})
        eq_patient_counts = []
        neg_counts_equal = []
        no_test_patient = []
        pos_rows_equal = []
        drawn_neg_ok = []
        without_replacement = []
        neg_only = []
        for d in range(int(plan["n_draws"])):
            drawn = [str(p) for p in foldrec["draws"][d]]
            mask = m["s_rows"][d]
            idx = np.flatnonzero(mask)
            s_pat = set(pids_img[i] for i in idx)
            s_neg = s_pat - armc_pos_pat
            eq_patient_counts.append(len(s_pat) == len(armc_pat))
            neg_counts_equal.append(len(s_neg) == len(armc_neg_pat))
            no_test_patient.append(len(s_pat & test_patients) == 0)
            pos_rows_equal.append(bool(np.array_equal(
                mask & (masks["pl_img"] == 1), m["pos_rows"])))
            cands = set(foldrec["neg_candidates"])
            drawn_neg_ok.append(
                len(set(drawn)) == len(drawn) == len(s_neg)
                and all(p in cands for p in drawn))
            without_replacement.append(len(set(drawn)) == len(drawn))
            neg_only.append(bool(np.all(masks["pl_img"][np.flatnonzero(
                mask & ~m["pos_rows"])] == 0)))
        res[str(f)] = {
            "s_patient_count_equals_armC": bool(all(eq_patient_counts)),
            "s_negative_count_equals_armC": bool(all(neg_counts_equal)),
            "no_test_patient_in_training": bool(all(no_test_patient)),
            "positive_rows_equal_armC": bool(all(pos_rows_equal)),
            "drawn_from_training_negatives": bool(all(drawn_neg_ok)),
            "drawn_without_replacement": bool(all(without_replacement)),
            "added_rows_are_negative_patients": bool(all(neg_only)),
            "armC_n_train_patients": int(len(armc_pat)),
            "armC_k_biopsied_negatives": int(len(armc_neg_pat)),
            "n_draws": int(plan["n_draws"]),
        }
    return res


def s_inner_structure(X_tr, y_tr, pids_tr, *, inner_seed=None, n_inner=None):
    """Inner patient-grouped stratified fold structure over all training rows.

    Mirrors rob_engine._prepare_inner_structure's inner-fold construction
    (same k rule, same assign_inner_folds seed) but applied to the Arm S
    training rows themselves (training folds only).
    """
    inner_seed = E.INNER_SEED if inner_seed is None else int(inner_seed)
    n_inner = E.INNER_FOLDS if n_inner is None else int(n_inner)
    plabel = {}
    for p, l in zip(pids_tr, y_tr):
        p = str(p)
        plabel[p] = max(plabel.get(p, 0), int(l))
    uniq = sorted(plabel)
    if len(uniq) < 2:
        raise E.EvalError("too_few_patients_inner_s", {"n": len(uniq)})
    n_pos = int(sum(1 for v in plabel.values() if v == 1))
    n_neg = int(len(uniq) - n_pos)
    if n_pos and n_neg:
        k = min(int(n_inner), n_pos, n_neg)
    else:
        k = min(int(n_inner), len(uniq))
    k = max(2, min(int(k), len(uniq)))
    inner = E.assign_inner_folds(pids_tr, [plabel[p] for p in pids_tr],
                                 n_folds=k, seed=int(inner_seed))
    return {
        "tr_idx": np.arange(len(pids_tr), dtype=np.int64),
        "inner": inner,
        "k": int(k),
        "n_train_images": int(len(pids_tr)),
        "n_train_patients": int(len(uniq)),
    }


def fit_s_outer_fold(X, y_img, pids_img, folds_img, rows_mask, f, pooling, *,
                     lambda_grid=None, inner_seed=None, max_iter=None,
                     gtol=None, ftol=None) -> dict:
    """Select lambda by inner CV on the Arm S training rows of fold f, then
    fit the outer model once on those rows and predict ALL images of all
    test-fold patients (fold == f)."""
    lambda_grid = E.LAMBDA_GRID if lambda_grid is None else lambda_grid
    inner_seed = E.INNER_SEED if inner_seed is None else int(inner_seed)
    max_iter = E.MAX_ITER if max_iter is None else int(max_iter)
    gtol = E.GTOL if gtol is None else float(gtol)
    ftol = E.FTOL if ftol is None else float(ftol)
    idx = np.flatnonzero(rows_mask)
    if idx.size == 0:
        raise E.EvalError("s_training_rows_empty", {"fold": int(f)})
    X_tr = np.asarray(X[idx], dtype=np.float64)
    y_tr = np.asarray(y_img[idx], dtype=np.int64)
    pids_tr = [str(pids_img[int(i)]) for i in idx]
    fmap = np.asarray(folds_img[idx], dtype=np.int64)
    if np.any(fmap == int(f)):
        raise E.EvalError("s_test_row_in_training", {"fold": int(f)})
    outer_info = s_inner_structure(X_tr, y_tr, pids_tr,
                                   inner_seed=inner_seed,
                                   n_inner=E.INNER_FOLDS)
    scores = []
    for lam in lambda_grid:
        sc, _val_idx, _probs = E.inner_cv_auroc_and_probs(
            X_tr, y_tr, pids_tr, outer_info, float(lam), pooling=str(pooling),
            max_iter=max_iter, gtol=gtol, ftol=ftol)
        scores.append(float(sc))
    entry = E.select_lambda_from_scores(scores, int(f), lambda_grid,
                                        n_train_images=outer_info[
                                            "n_train_images"])
    lam = float(entry["lambda"])
    va_all = np.flatnonzero(folds_img == int(f))
    if va_all.size == 0:
        raise E.EvalError("empty_s_test_fold", {"fold": int(f)})
    prob = E.fit_predict_proba(X_tr, y_tr, X[va_all], lam, max_iter=max_iter,
                               gtol=gtol, ftol=ftol)
    return {
        "fold": int(f),
        "lambda": lam,
        "lambda_index": int(entry["lambda_index"]),
        "edge": bool(entry["edge"]),
        "inner_auroc": float(entry["inner_auroc"]),
        "inner_scores": [float(x) for x in scores],
        "va_idx": va_all,
        "prob": np.asarray(prob, dtype=np.float64),
        "n_train_images": int(idx.size),
        "n_train_patients": int(outer_info["n_train_patients"]),
        "k_inner": int(outer_info["k"]),
    }


def run_s_config(X, y_img, pids_img, folds_img, masks, plan, salt, draw, *,
                 pooling, **kw) -> dict:
    """Full Arm S config: all five outer folds, all-image patient scores."""
    n_images = int(len(y_img))
    prob_all = np.full(n_images, np.nan, dtype=np.float64)
    lambdas = []
    fold_info = []
    for f in sorted(plan["folds"]):
        rows_mask = masks["folds"][f]["s_rows"][int(draw)]
        r = fit_s_outer_fold(X, y_img, pids_img, folds_img, rows_mask, f,
                             pooling=pooling, **kw)
        prob_all[r["va_idx"]] = r["prob"]
        lambdas.append(float(r["lambda"]))
        fold_info.append({"fold": int(f), "lambda": float(r["lambda"]),
                          "lambda_index": int(r["lambda_index"]),
                          "edge": bool(r["edge"]),
                          "inner_auroc": float(r["inner_auroc"]),
                          "n_train_images": int(r["n_train_images"]),
                          "n_train_patients": int(r["n_train_patients"])})
    if not np.all(np.isfinite(prob_all)):
        raise E.EvalError("s_probabilities_non_finite",
                          {"salt": str(salt), "draw": int(draw)})
    pids, scores, labels = E.patient_aggregate(
        [str(p) for p in pids_img], y_img, prob_all, pooling=str(pooling))
    return {
        "salt": str(salt),
        "draw": int(draw),
        "pooling": str(pooling),
        "lambdas": lambdas,
        "fold_info": fold_info,
        "pids": [str(p) for p in pids],
        "scores": np.asarray(scores, dtype=np.float64),
        "labels": np.asarray(labels, dtype=np.int64),
    }


# --------------------------------------------------------------------------- #
# Protocol bootstrap: fast exact tie-aware weighted AUROC
# --------------------------------------------------------------------------- #
def bootstrap_counts(n_full: int, n_boot: int = BOOT_N,
                     seed: int = BOOT_SEED) -> np.ndarray:
    """(n_boot, n_full) multiplicity matrix of one patient resample per draw.

    Exactly the fix1 draw spec: rng = numpy.random.default_rng(seed);
    sequential draws d=1..n_boot, one rng.integers(0, n_full, size=n_full)
    per draw on the canonical (sorted patient_id) full order; multiplicity
    preserved.
    """
    rng = np.random.default_rng(int(seed))
    counts = np.zeros((int(n_boot), int(n_full)), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = rng.integers(0, int(n_full), size=int(n_full))
        counts[b] = np.bincount(idx, minlength=int(n_full))
    return counts


def auroc_prepare_subsets(scores, pos_idx, subsets) -> dict:
    """Rank structures for the full patient score vector.

    `subsets` maps name -> np.array of indices of the negatives in the subset
    (e.g. all negatives, retained negatives, removed negatives).  For each
    subset the negatives are sorted by score (stable) and each positive's
    left/right insertion ranks among them are stored, so a bootstrap draw's
    tie-aware AUROC is
        sum_pos w_p * (C[rankL] + 0.5 * (C[rankR] - C[rankL])) / (P * N)
    where C is the cumulative negative weight of the sorted subset.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    if not np.all(np.isfinite(s)):
        raise E.EvalError("auroc_prepare_non_finite", {})
    pos_idx = np.asarray(pos_idx, dtype=np.int64)
    pos_scores = s[pos_idx]
    out = {"pos_idx": pos_idx, "subsets": {}}
    for name, neg_idx in subsets.items():
        neg_idx = np.asarray(neg_idx, dtype=np.int64)
        order = neg_idx[np.argsort(s[neg_idx], kind="mergesort")]
        neg_scores = s[order]
        rl = np.searchsorted(neg_scores, pos_scores, side="left")
        rr = np.searchsorted(neg_scores, pos_scores, side="right")
        out["subsets"][str(name)] = {
            "neg_order": order, "rankL": rl, "rankR": rr}
    return out


def boot_auc_subset(counts, prep, name):
    """Exact bootstrap AUROC array (n_boot,) for one negative subset."""
    sub = prep["subsets"][str(name)]
    order = sub["neg_order"]
    rl = sub["rankL"]
    rr = sub["rankR"]
    pos_idx = prep["pos_idx"]
    B = int(counts.shape[0])
    if order.size == 0 or pos_idx.size == 0:
        return np.full(B, np.nan, dtype=np.float64)
    Wn = np.ascontiguousarray(counts[:, order])
    Cn = np.empty((B, order.size + 1), dtype=np.float64)
    Cn[:, 0] = 0.0
    np.cumsum(Wn, axis=1, out=Cn[:, 1:])
    Wp = np.ascontiguousarray(counts[:, pos_idx])
    term = Cn[:, rl] + 0.5 * (Cn[:, rr] - Cn[:, rl])
    num = (Wp * term).sum(axis=1)
    p_tot = Wp.sum(axis=1)
    n_tot = Cn[:, order.size]
    valid = (p_tot > 0.0) & (n_tot > 0.0)
    auc = np.full(B, np.nan, dtype=np.float64)
    auc[valid] = num[valid] / (p_tot[valid] * n_tot[valid])
    return auc


def boot_auc_all_subsets(counts_T, scores, pos_idx, neg_all_idx,
                         neg_ret_idx, neg_rem_idx, chunk: int = 250):
    """Exact bootstrap AUROC for all three negative subsets in one pass.

    `counts_T` is the (n_patients, n_boot) C-contiguous transpose of the
    bootstrap multiplicity matrix.  For each subset the tie-aware AUROC is
    computed over all n_boot resamples from the cumulative negative weight.
    Ranks are taken over the sorted ALL-negative order; prefixes of that order
    are exactly the negatives with a lower score, so masking subset weights
    (zero for negatives outside the subset) gives the subset AUROC.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    pos_idx = np.asarray(pos_idx, dtype=np.int64)
    neg_all_idx = np.asarray(neg_all_idx, dtype=np.int64)
    m = int(neg_all_idx.size)
    B = int(counts_T.shape[1])
    out = {k: np.full(B, np.nan, dtype=np.float64)
           for k in ("all_neg", "retained_neg", "removed_neg")}
    if m == 0 or pos_idx.size == 0:
        return out
    order = neg_all_idx[np.argsort(s[neg_all_idx], kind="mergesort")]
    pos_scores = s[pos_idx]
    neg_scores = s[order]
    rl = np.searchsorted(neg_scores, pos_scores, side="left")
    rr = np.searchsorted(neg_scores, pos_scores, side="right")
    has_cross_ties = bool(np.any(rr != rl))
    ret_set = set(int(i) for i in np.asarray(neg_ret_idx, dtype=np.int64))
    rem_set = set(int(i) for i in np.asarray(neg_rem_idx, dtype=np.int64))
    ret_mask = np.array([1.0 if int(i) in ret_set else 0.0 for i in order],
                        dtype=np.float64)
    rem_mask = np.array([1.0 if int(i) in rem_set else 0.0 for i in order],
                        dtype=np.float64)
    specs = (("all_neg", None), ("retained_neg", ret_mask),
             ("removed_neg", rem_mask))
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
            if has_cross_ties:
                cr = Cn[rr]
                term = cl + 0.5 * (cr - cl)
            else:
                term = cl
            num = np.einsum("pb,pb->b", Wp, term)
            n_tot = Cn[m]
            valid = (p_tot > 0.0) & (n_tot > 0.0)
            arr = np.full(b1 - b0, np.nan, dtype=np.float64)
            arr[valid] = num[valid] / (p_tot[valid] * n_tot[valid])
            out[name][b0:b1] = arr
    return out


def auroc_from_counts_bruteforce(y, scores, counts_row):
    """Reference tie-aware AUROC for one resampled multiset (for tests)."""
    y = np.asarray(y).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    w = np.asarray(counts_row, dtype=np.float64).ravel()
    pos = (y == 1)
    neg = (y == 0)
    if w[pos].sum() <= 0 or w[neg].sum() <= 0:
        return None
    sp = s[pos]
    swp = w[pos]
    sn = s[neg]
    swn = w[neg]
    num = 0.0
    for i in range(sp.size):
        if swp[i] <= 0:
            continue
        less = float(swn[sn < sp[i]].sum())
        eq = float(swn[sn == sp[i]].sum())
        num += swp[i] * (less + 0.5 * eq)
    return num / (float(swp.sum()) * float(swn.sum()))


# --------------------------------------------------------------------------- #
# Item 2: estimates over all-image patient scores + protocol bootstrap
# --------------------------------------------------------------------------- #
def _mean_or_none(vals):
    vals = [float(v) for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


_BOOT_STATE = {}


def bootstrap_cell(cell, per_partition, salts, n_draws, counts, pos_idx,
                   subsets, n_boot, alpha, valid_masks):
    """Protocol bootstrap replicate arrays and CIs for one cell."""
    rep = {k: {} for k in ESTIMAND_KEYS}
    counts_T = np.ascontiguousarray(counts.T)
    pos_idx_np = np.asarray(pos_idx, dtype=np.int64)
    neg_all_idx = np.asarray(subsets["all_neg"], dtype=np.int64)
    neg_ret_idx = np.asarray(subsets["retained_neg"], dtype=np.int64)
    neg_rem_idx = np.asarray(subsets["removed_neg"], dtype=np.int64)
    for s in salts:
        rec = per_partition[s]
        for arm, k_full, k_ret in (("A", "auroc_A_full", "auroc_A_restricted"),
                                   ("C", "auroc_C_all",
                                    "auroc_C_restricted")):
            bs = boot_auc_all_subsets(
                counts_T, rec["scores_%s" % arm][cell], pos_idx_np,
                neg_all_idx, neg_ret_idx, neg_rem_idx)
            a_full = bs["all_neg"]
            a_ret = bs["retained_neg"]
            a_rem = bs["removed_neg"]
            rep[k_full][s] = a_full
            rep[k_ret][s] = a_ret
            rep["gap_%s" % arm][s] = a_full - a_ret
            rep["auc_pos_vs_removed_%s" % arm][s] = a_rem
        ss = np.asarray(rec["scores_S"][cell], dtype=np.float64)
        acc = {k: np.zeros(int(n_boot), dtype=np.float64)
               for k in ("full", "ret", "rem")}
        for d in range(int(n_draws)):
            bs = boot_auc_all_subsets(
                counts_T, ss[d], pos_idx_np, neg_all_idx, neg_ret_idx,
                neg_rem_idx)
            acc["full"] += bs["all_neg"]
            acc["ret"] += bs["retained_neg"]
            acc["rem"] += bs["removed_neg"]
        for k in ("full", "ret", "rem"):
            acc[k] = acc[k] / float(n_draws)
        rep["auroc_S_all"][s] = acc["full"]
        rep["auroc_S_restricted"][s] = acc["ret"]
        rep["gap_S"][s] = acc["full"] - acc["ret"]
        rep["auc_pos_vs_removed_S"][s] = acc["rem"]

    def mean_over_parts(dct):
        arr = np.zeros(int(n_boot), dtype=np.float64)
        for s in salts:
            arr = arr + dct[s]
        return arr / float(len(salts))

    pooled = {}
    for k in ("auroc_A_full", "auroc_A_restricted", "gap_A",
              "auroc_C_all", "auroc_C_restricted", "gap_C",
              "auroc_S_all", "auroc_S_restricted", "gap_S",
              "auc_pos_vs_removed_A", "auc_pos_vs_removed_C",
              "auc_pos_vs_removed_S"):
        pooled[k] = mean_over_parts(rep[k])
    pooled["paired_A_minus_C"] = pooled["gap_A"] - pooled["gap_C"]
    pooled["paired_A_minus_S"] = pooled["gap_A"] - pooled["gap_S"]
    pooled["paired_S_minus_C"] = pooled["gap_S"] - pooled["gap_C"]
    valid_map = {
        "auroc_A_full": valid_masks["full"],
        "auroc_C_all": valid_masks["full"],
        "auroc_S_all": valid_masks["full"],
        "auroc_A_restricted": valid_masks["rest"],
        "auroc_C_restricted": valid_masks["rest"],
        "auroc_S_restricted": valid_masks["rest"],
        "gap_A": valid_masks["both"], "gap_C": valid_masks["both"],
        "gap_S": valid_masks["both"],
        "paired_A_minus_C": valid_masks["both"],
        "paired_A_minus_S": valid_masks["both"],
        "paired_S_minus_C": valid_masks["both"],
        "auc_pos_vs_removed_A": valid_masks["rem"],
        "auc_pos_vs_removed_C": valid_masks["rem"],
        "auc_pos_vs_removed_S": valid_masks["rem"],
    }
    ci_out = {}
    for k in ESTIMAND_KEYS:
        v = pooled[k]
        ok = valid_map[k] & np.isfinite(v)
        ci_out[k] = {
            "ci": _percentile_ci(v[ok], alpha) if ok.any() else None,
            "n_used": int(ok.sum()),
            "n_dropped": int(int(n_boot) - int(ok.sum())),
        }
    return {"ci": ci_out}


def _bootstrap_cell_worker(cell):
    st = _BOOT_STATE
    return bootstrap_cell(cell, st["per_partition"], st["salts"],
                          st["n_draws"], st["counts"], st["pos_idx"],
                          st["subsets"], st["n_boot"], st["alpha"],
                          st["valid_masks"])


def assemble_estimates(per_partition, *, n_draws, n_boot=BOOT_N,
                       seed=BOOT_SEED, alpha=ALPHA, enforce_counts=True,
                       expected=None, workers: int = 1):
    """Item 2 estimates for all six cells.

    `per_partition` maps salt -> {
        "pids": canonical sorted 1373 patient ids,
        "labels": labels (1373,), "biopsied": bool (1373,),
        "scores_A": {cell: (1373,)}, "scores_C": {cell: (1373,)},
        "scores_S": {cell: (n_draws, 1373)},
    }
    All scores are all-image patient scores.  Returns an aggregate dict.
    """
    salts = list(P0_SALTS)
    keys = sorted(str(k) for k in per_partition)
    if keys != sorted(salts):
        raise E.EvalError("estimates_partitions_mismatch", {
            "missing": sorted(set(salts) - set(keys)),
            "extra": sorted(set(keys) - set(salts))})
    ref = per_partition[salts[0]]
    pids = [str(p) for p in ref["pids"]]
    if pids != sorted(pids):
        raise E.EvalError("estimates_pids_not_canonical", {})
    labels = np.asarray(ref["labels"], dtype=np.int64)
    biopsied = np.asarray(ref["biopsied"], dtype=bool)
    for s in salts:
        rec = per_partition[s]
        if [str(p) for p in rec["pids"]] != pids:
            raise E.EvalError("estimates_pids_mismatch", {"salt": s})
        if not np.array_equal(np.asarray(rec["labels"], dtype=np.int64),
                              labels):
            raise E.EvalError("estimates_labels_inconsistent", {"salt": s})
        if not np.array_equal(np.asarray(rec["biopsied"], dtype=bool),
                              biopsied):
            raise E.EvalError("estimates_biopsied_inconsistent", {"salt": s})
    n_full = int(len(pids))
    if enforce_counts:
        if n_full != E.N_PATIENTS:
            raise E.EvalError("estimates_n_full", {"observed": n_full})
        if int(labels.sum()) != E.N_POSITIVE_PATIENTS:
            raise E.EvalError("estimates_n_positive", {})
        if int(biopsied.sum()) != E.N_BIOPSIED_PATIENTS:
            raise E.EvalError("estimates_n_biopsied", {})
    pos_idx = np.flatnonzero(labels == 1)
    neg_all_idx = np.flatnonzero(labels == 0)
    retained_idx = np.flatnonzero((labels == 0) & biopsied)
    removed_idx = np.flatnonzero((labels == 0) & (~biopsied))
    if int((labels == 1).sum() - int((labels[biopsied] == 1).sum())) != 0:
        raise E.EvalError("estimates_positive_not_all_biopsied", {})
    n_ret = int(retained_idx.size)
    n_rem = int(removed_idx.size)
    n_pos = int(pos_idx.size)
    subsets = {"all_neg": neg_all_idx, "retained_neg": retained_idx,
               "removed_neg": removed_idx}
    labels_panel = labels[biopsied]
    if int((labels_panel == 1).sum()) != n_pos:
        raise E.EvalError("estimates_panel_positive_count", {})

    # ---------- point values (sklearn average-rank AUROC) ----------
    def point_aucs(scores):
        s = np.asarray(scores, dtype=np.float64)
        full = float(E.auroc(labels, s))
        ret = float(E.auroc(labels_panel, s[biopsied]))
        rem = E._binary_contrast_auc(s[pos_idx], s[removed_idx])
        return full, ret, (None if rem is None else float(rem))

    points = {}
    per_partition_point = {}
    per_partition_per_draw = {}
    for cell in CELLS:
        pp = {}
        ppd = {}
        for s in salts:
            rec = per_partition[s]
            a_full, a_ret, a_rem = point_aucs(rec["scores_A"][cell])
            c_full, c_ret, c_rem = point_aucs(rec["scores_C"][cell])
            ss = np.asarray(rec["scores_S"][cell], dtype=np.float64)
            if ss.shape != (int(n_draws), n_full):
                raise E.EvalError("estimates_scores_S_shape", {
                    "salt": s, "shape": list(ss.shape)})
            s_full = []
            s_ret = []
            s_rem = []
            for d in range(int(n_draws)):
                f_, r_, m_ = point_aucs(ss[d])
                s_full.append(f_)
                s_ret.append(r_)
                s_rem.append(None if m_ is None else m_)
            mean_s_full = float(np.mean(s_full))
            mean_s_ret = float(np.mean(s_ret))
            mean_s_rem = _mean_or_none(s_rem)
            gap_a = float(a_full - a_ret)
            gap_c = float(c_full - c_ret)
            gap_s = float(mean_s_full - mean_s_ret)
            pp[s] = {
                "auroc_A_full": float(a_full),
                "auroc_A_restricted": float(a_ret),
                "gap_A": gap_a,
                "auroc_C_all": float(c_full),
                "auroc_C_restricted": float(c_ret),
                "gap_C": gap_c,
                "auroc_S_all": mean_s_full,
                "auroc_S_restricted": mean_s_ret,
                "gap_S": gap_s,
                "paired_A_minus_C": float(gap_a - gap_c),
                "paired_A_minus_S": float(gap_a - gap_s),
                "paired_S_minus_C": float(gap_s - gap_c),
                "auc_pos_vs_removed_A": (None if a_rem is None else float(a_rem)),
                "auc_pos_vs_removed_C": (None if c_rem is None else float(c_rem)),
                "auc_pos_vs_removed_S": mean_s_rem,
            }
            ppd[s] = {
                "gap_S": {str(d): float(s_full[d] - s_ret[d])
                          for d in range(int(n_draws))},
                "auroc_S_all": {str(d): float(s_full[d])
                                for d in range(int(n_draws))},
                "auroc_S_restricted": {str(d): float(s_ret[d])
                                       for d in range(int(n_draws))},
                "auc_pos_vs_removed_S": {str(d): (None if s_rem[d] is None
                                                  else float(s_rem[d]))
                                         for d in range(int(n_draws))},
            }
        points[cell] = {
            k: _mean_or_none([pp[s][k] for s in salts])
            for k in pp[salts[0]]}
        per_partition_point[cell] = pp
        per_partition_per_draw[cell] = ppd

    # ---------- bootstrap replicates ----------
    counts = bootstrap_counts(n_full, n_boot=n_boot, seed=seed)
    w_pos = counts[:, pos_idx].sum(axis=1)
    w_all_neg = counts[:, neg_all_idx].sum(axis=1)
    w_ret = counts[:, retained_idx].sum(axis=1)
    w_rem = counts[:, removed_idx].sum(axis=1)
    full_ok = (w_pos > 0) & (w_all_neg > 0)
    rest_ok = (w_pos > 0) & (w_ret > 0)
    rem_ok = (w_pos > 0) & (w_rem > 0)
    both_ok = full_ok & rest_ok

    valid_masks = {"full": full_ok, "rest": rest_ok, "both": both_ok,
                   "rem": rem_ok}
    _BOOT_STATE.clear()
    _BOOT_STATE.update({"per_partition": per_partition, "salts": salts,
                        "n_draws": int(n_draws), "counts": counts,
                        "pos_idx": pos_idx, "subsets": subsets,
                        "n_boot": int(n_boot), "alpha": float(alpha),
                        "valid_masks": valid_masks})
    if int(workers) > 1:
        import concurrent.futures
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        ex = concurrent.futures.ProcessPoolExecutor(
            max_workers=int(workers), mp_context=ctx)
        try:
            ci_by_cell = dict(zip(CELLS, ex.map(_bootstrap_cell_worker,
                                                list(CELLS))))
        finally:
            ex.shutdown(wait=True, cancel_futures=True)
    else:
        ci_by_cell = {}
        for cell in CELLS:
            ci_by_cell[cell] = _bootstrap_cell_worker(cell)
    _BOOT_STATE.clear()
    boot = {}
    for cell in CELLS:
        est = {}
        for k in ESTIMAND_KEYS:
            est[k] = {
                "point": points[cell][k],
                "ci": ci_by_cell[cell]["ci"][k]["ci"],
                "n_used": ci_by_cell[cell]["ci"][k]["n_used"],
                "n_dropped": ci_by_cell[cell]["ci"][k]["n_dropped"],
                "per_partition_point": {
                    s: per_partition_point[cell][s][k] for s in salts},
            }
        boot[cell] = {
            "estimands": est,
            "per_partition_per_draw_point": per_partition_per_draw[cell],
        }

    # ---------- checks ----------
    checks = {}
    drop = {
        "n_draws": int(n_boot),
        "n_full_ok": int(full_ok.sum()),
        "n_rest_ok": int(rest_ok.sum()),
        "n_both_ok": int(both_ok.sum()),
        "n_rem_ok": int(rem_ok.sum()),
        "n_full_dropped": int(int(n_boot) - int(full_ok.sum())),
        "n_rest_dropped": int(int(n_boot) - int(rest_ok.sum())),
        "n_both_dropped": int(int(n_boot) - int(both_ok.sum())),
        "n_rem_dropped": int(int(n_boot) - int(rem_ok.sum())),
    }
    checks["bootstrap_drop_counts"] = drop
    if expected is not None:
        exp_checks = {}
        for cell in CELLS:
            e = expected.get(cell) or {}
            got = boot[cell]["estimands"]
            one = {}
            for name, mixer in (("gap_A", "delta_select_A"),
                                ("gap_C", "delta_select_C_all_restricted")):
                if mixer not in e:
                    continue
                exp_pt = float(e[mixer]["point"])
                got_pt = float(got[name]["point"])
                exp_ci = e[mixer].get("ci")
                got_ci = got[name]["ci"]
                ci_diff = None
                if exp_ci is not None and got_ci is not None:
                    ci_diff = float(max(abs(float(exp_ci[i]) - float(got_ci[i]))
                                        for i in range(2)))
                one[name] = {
                    "fix5a_source_key": mixer,
                    "expected_point": exp_pt,
                    "recomputed_point": got_pt,
                    "point_abs_diff": float(abs(got_pt - exp_pt)),
                    "expected_ci": exp_ci,
                    "recomputed_ci": got_ci,
                    "ci_max_abs_diff": ci_diff,
                    "n_used_equal": (
                        "n_used" not in e[mixer]
                        or int(e[mixer]["n_used"]) == int(got[name]["n_used"])),
                    "pass_1e_9": bool(abs(got_pt - exp_pt) <= 1e-9),
                }
            exp_checks[cell] = one
        checks["fix5a_equality"] = exp_checks
    return {
        "cells": boot,
        "points": points,
        "checks": checks,
        "bootstrap_draw_spec": {
            "n_draws": int(n_boot),
            "seed": int(seed),
            "alpha": float(alpha),
            "rng": "numpy.random.default_rng(%d) (PCG64 default)" % int(seed),
            "index_call": ("rng.integers(0, %d, size=%d) per draw, sequential "
                           "draws d=1..n_draws" % (n_full, n_full)),
            "patient_order": "patient_id strings sorted ascending (canonical)",
            "shared_index": ("one patient resample per bootstrap draw applied "
                             "to every arm (A, C, S), every partition and "
                             "every Arm S draw; multiplicity preserved"),
            "restricted_subset": ("drawn copies whose patient belongs to the "
                                  "783 biopsied patients, same relative order"),
            "per_draw_estimate": ("mean over the 10 p0-split partitions "
                                  "(and over the Arm S draws for gap_S)"),
            "drop_rule": ("drop and count a bootstrap draw for an estimand "
                          "if any AUROC it needs lacks a class in the "
                          "resampled set"),
            "ci": "np.percentile linear at 2.5 and 97.5",
            "auroc": ("point values: sklearn.metrics.roc_auc_score via "
                      "rob_engine.auroc; bootstrap draws: exact tie-aware "
                      "rank formula from bootstrap counts (identical to "
                      "average-rank roc_auc_score)"),
        },
        "estimand_definitions": {
            "gap_A": ("AUROC(A, all images, 1,373 patients) - AUROC(A, all "
                      "images restricted to the 783 biopsied patients); "
                      "equals fix5a delta_select_A"),
            "gap_C": ("AUROC(C, all images, 1,373) - AUROC(C, all images "
                      "restricted to the 783); equals fix5a "
                      "delta_select_C_all_restricted (like-for-like)"),
            "gap_S": ("AUROC(S, all images, 1,373) - AUROC(S, all images "
                      "restricted to the 783); mean over partitions of the "
                      "mean over the Arm S draws (never scores across draws)"),
            "paired_A_minus_C": "gap_A - gap_C within each bootstrap draw",
            "paired_A_minus_S": "gap_A - gap_S within each bootstrap draw",
            "paired_S_minus_C": "gap_S - gap_C within each bootstrap draw",
            "auc_pos_vs_removed_X": ("AUROC of the 643 positive patients vs "
                                     "the 590 removed (not biopsied) "
                                     "negatives, all-image patient scores"),
            "auc_pos_vs_retained_X": ("equals auroc_X_restricted: AUROC of "
                                      "the 643 positives vs the 140 retained "
                                      "(biopsied) negatives = the 783"),
        },
        "cohort": {
            "n_patients": n_full, "n_positive_patients": n_pos,
            "n_negative_patients": int(neg_all_idx.size),
            "n_biopsied_patients": int(biopsied.sum()),
            "n_retained_negatives": n_ret, "n_removed_negatives": n_rem,
            "n_draws": int(n_draws),
        },
    }


# --------------------------------------------------------------------------- #
# Table rendering (markdown from the results document; no numbers typed here)
# --------------------------------------------------------------------------- #
def _f(x, nd=6):
    if x is None:
        return "n/a"
    return ("%." + str(int(nd)) + "f") % float(x)


def _ci(ci, nd=6):
    if ci is None:
        return "n/a"
    return "[%s, %s]" % (_f(ci[0], nd), _f(ci[1], nd))


def render_tables_md(results, results_rel="out/fix6a_results.json",
                     results_sha256=None) -> str:
    """Markdown tables rendered from the results document at full precision."""
    L = []
    L.append("# p0-fix6a tables -- size-matched training control (Arm S)")
    L.append("")
    L.append("**%s**" % POST_PROTOCOL_HEADER)
    L.append("**Tier X: %s**" % BANNER)
    L.append("**Stamp: %s**" % STAMP)
    L.append("")
    L.append("Every number below is rendered from `%s`%s at Python repr "
             "precision by `fix6a_analysis.render_tables_md`."
             % (results_rel, "" if not results_sha256
                else " (sha256 `%s`)" % results_sha256))
    L.append("")
    draws = results["draws"]
    L.append("- n_draws used: **%d** (planned %d; reduced=%s)"
             % (draws["n_draws"], draws["n_draws_planned"],
                str(draws["reduced"]).lower()))
    L.append("")
    L.append("## 1. Estimates (all-image patient scores; mean over "
             "p0-split-01..10; Arm S: mean over partitions of the mean over "
             "draws)")
    L.append("")
    L.append("| cell | gap^A [95% CI] | gap^C [95% CI] | gap^S [95% CI] | "
             "gap^A - gap^C [95% CI] | gap^A - gap^S [95% CI] | "
             "gap^S - gap^C [95% CI] |")
    L.append("|---|---|---|---|---|---|---|")
    for cell in CELLS:
        e = results["item2_estimates"]["cells"][cell]["estimands"]
        L.append("| %s | %s %s | %s %s | %s %s | %s %s | %s %s | %s %s |" % (
            cell,
            _f(e["gap_A"]["point"]), _ci(e["gap_A"]["ci"]),
            _f(e["gap_C"]["point"]), _ci(e["gap_C"]["ci"]),
            _f(e["gap_S"]["point"]), _ci(e["gap_S"]["ci"]),
            _f(e["paired_A_minus_C"]["point"]),
            _ci(e["paired_A_minus_C"]["ci"]),
            _f(e["paired_A_minus_S"]["point"]),
            _ci(e["paired_A_minus_S"]["ci"]),
            _f(e["paired_S_minus_C"]["point"]),
            _ci(e["paired_S_minus_C"]["ci"])))
    L.append("")
    L.append("## 2. AUROCs and mechanism contrast (all-image patient scores)")
    L.append("")
    L.append("| cell | AUROC A all | AUROC A restr | AUROC C all | "
             "AUROC C restr | AUROC S all | AUROC S restr | "
             "AUC pos vs removed A | C | S |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for cell in CELLS:
        e = results["item2_estimates"]["cells"][cell]["estimands"]
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            cell,
            _f(e["auroc_A_full"]["point"]),
            _f(e["auroc_A_restricted"]["point"]),
            _f(e["auroc_C_all"]["point"]),
            _f(e["auroc_C_restricted"]["point"]),
            _f(e["auroc_S_all"]["point"]),
            _f(e["auroc_S_restricted"]["point"]),
            _f(e["auc_pos_vs_removed_A"]["point"]),
            _f(e["auc_pos_vs_removed_C"]["point"]),
            _f(e["auc_pos_vs_removed_S"]["point"])))
    L.append("")
    L.append("## 3. Realised training counts (mean over partitions of the "
             "per-partition mean over folds; over draws for S)")
    L.append("")
    L.append("| arm | training patients | training negatives | "
             "negative images | share non-biopsied (patients) | "
             "share non-biopsied (images) |")
    L.append("|---|---|---|---|---|---|")
    tc = results["training_counts"]
    for arm in ("A", "C", "S"):
        m = tc[arm]["mean_over_partitions"]
        L.append("| %s | %s | %s | %s | %s | %s |" % (
            arm, _f(m["n_train_patients"], 4), _f(m["n_negative_patients"], 4),
            _f(m["n_negative_images"], 4),
            _f(m["share_negative_patients_non_biopsied"], 6),
            _f(m["share_negative_images_non_biopsied"], 6)))
    L.append("")
    L.append("## 4. Draw counts and checks")
    L.append("")
    c = results["checks"]
    L.append("- n_draws: %d (planned %d, reduced=%s)"
             % (draws["n_draws"], draws["n_draws_planned"],
                str(draws["reduced"]).lower()))
    L.append("- all Arm S mask checks pass: %s"
             % str(c["arm_s_mask_checks_all_pass"]).lower())
    L.append("- all S patient-count == Arm C patient-count checks pass: %s"
             % str(c["s_counts_equal_armc_all_pass"]).lower())
    L.append("- no test patient in training (all partitions/folds/draws): %s"
             % str(c["no_test_patient_all_pass"]).lower())
    L.append("- fix5a equality (gap^A, gap^C <= 1e-9): %s"
             % str(c["fix5a_equality_all_pass"]).lower())
    if "fix5a_equality" in c:
        for cell in CELLS:
            fx = c["fix5a_equality"][cell]
            L.append("  - %s: gap_A point_abs_diff = %s; gap_C point_abs_diff = "
                     "%s" % (cell,
                             repr(fx["gap_A"]["point_abs_diff"]),
                             repr(fx["gap_C"]["point_abs_diff"])))
    L.append("")
    L.append("## 5. Per-partition gap^S (mean over draws) and n_draws")
    L.append("")
    L.append("| cell | " + " | ".join(P0_SALTS) + " |")
    L.append("|---|" + "---|" * len(P0_SALTS))
    for cell in CELLS:
        e = results["item2_estimates"]["cells"][cell]["estimands"]["gap_S"]
        L.append("| %s | " % cell + " | ".join(
            _f(e["per_partition_point"][s]) for s in P0_SALTS) + " |")
    L.append("")
    L.append("## 6. Per-partition gaps for A and C")
    L.append("")
    L.append("| cell | quantity | " + " | ".join(P0_SALTS) + " |")
    L.append("|---|---|" + "---|" * len(P0_SALTS))
    for cell in CELLS:
        est = results["item2_estimates"]["cells"][cell]["estimands"]
        for k in ("gap_A", "gap_C"):
            L.append("| %s | %s | " % (cell, k) + " | ".join(
                _f(est[k]["per_partition_point"][s]) for s in P0_SALTS)
                + " |")
    L.append("")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- #
# Full-precision verification helpers
# --------------------------------------------------------------------------- #
def compare_numeric_leaves(actual, recomputed, path="root", acc=None,
                           tol=0.0):
    """Compare every numeric leaf of two structures; returns mismatch list."""
    if acc is None:
        acc = {"n_numeric": 0, "n_compared": 0, "mismatches": [],
               "max_abs_diff": 0.0, "n_none": 0}
    if isinstance(actual, dict) and isinstance(recomputed, dict):
        keys = sorted(set(actual) | set(recomputed))
        for k in keys:
            if k not in actual or k not in recomputed:
                acc["mismatches"].append(
                    {"path": path + "." + str(k), "reason": "key_missing"})
                continue
            compare_numeric_leaves(actual[k], recomputed[k],
                                   path + "." + str(k), acc, tol=tol)
        return acc
    if isinstance(actual, (list, tuple)) and isinstance(
            recomputed, (list, tuple)):
        if len(actual) != len(recomputed):
            acc["mismatches"].append(
                {"path": path, "reason": "length_mismatch",
                 "a": len(actual), "b": len(recomputed)})
            return acc
        for i, (a, b) in enumerate(zip(actual, recomputed)):
            compare_numeric_leaves(a, b, "%s[%d]" % (path, i), acc, tol=tol)
        return acc
    if isinstance(actual, bool) or isinstance(recomputed, bool):
        if bool(actual) != bool(recomputed):
            acc["mismatches"].append({"path": path, "reason": "bool_diff",
                                      "a": actual, "b": recomputed})
        return acc
    if isinstance(actual, (int, float, np.integer, np.floating)) and \
            isinstance(recomputed, (int, float, np.integer, np.floating)):
        acc["n_numeric"] += 1
        acc["n_compared"] += 1
        a = float(actual)
        b = float(recomputed)
        d = abs(a - b)
        acc["max_abs_diff"] = max(acc["max_abs_diff"], d)
        if not (d <= tol):
            acc["mismatches"].append({"path": path, "a": a, "b": b,
                                      "abs_diff": d})
        return acc
    if actual is None and recomputed is None:
        acc["n_none"] += 1
        return acc
    if actual != recomputed:
        acc["mismatches"].append({"path": path, "reason": "value_diff",
                                  "a": str(actual)[:80],
                                  "b": str(recomputed)[:80]})
    return acc
