#!/usr/bin/env python3
"""rob_engine.py -- Paper 0 robustness analysis engine (one config = backbone x salt x pooling).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Fresh implementation adapted from the audit recheck design; no prior evaluation
module is imported or executed. One config runs arms A, B, C and A-restricted
on patient folds from a salt, with max or mean patient pooling, a nested
bootstrap for Delta_select, paired-bootstrap secondary deltas, AUPRC,
sensitivity at specificity 0.90, calibration slope/intercept, and an
aggregate-only JSON result. Per-patient scores are written only to a
VM-private npz and never enter the aggregate JSON.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import csv
import gzip
import hashlib
import io
import json
import re
import time
from pathlib import Path

import numpy as np

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-rob-t4"

N_IMAGES = 2298
N_PATIENTS = 1373
N_POSITIVE_PATIENTS = 643
N_NEGATIVE_PATIENTS = 730
N_BIOPSIED_IMAGES = 1342
N_BIOPSIED_PATIENTS = 783
N_BIOPSIED_POSITIVE_PATIENTS = 643
N_BIOPSIED_NEGATIVE_PATIENTS = 140
N_A_RESTRICTED_IMAGES = 1478
FEATURE_DIM = 768

EXPECTED_CLASS_COUNTS = {"ACK": 730, "BCC": 845, "MEL": 52, "NEV": 244,
                         "SCC": 192, "SEK": 235}
MALIGNANT_CLASSES = ("BCC", "SCC", "MEL")
BENIGN_CLASSES = ("ACK", "NEV", "SEK")
REQUIRED_COLUMNS = ("patient_id", "img_id", "diagnostic", "biopsed")
TRUE_STRINGS = {"true", "1", "1.0", "yes", "y", "t"}
FALSE_STRINGS = {"false", "0", "0.0", "no", "n", "f"}

N_FOLDS = 5
INNER_FOLDS = 4
INNER_SEED = 1
LAMBDA_GRID = tuple(10.0 ** k for k in range(-6, 5))
N_BOOT = 2000
BOOT_SEED = 0
ALPHA = 0.05
MAX_ITER = 500
GTOL = 1e-6
FTOL = 1e-12
SD_FLOOR = 1e-8
TARGET_SPECIFICITY = 0.90
DECOMPOSITION_TOL = 1e-12
SCORE_CLIP_LO = 1e-6
DEFAULT_SALT = "b3-fold"
SALTS = (DEFAULT_SALT,) + tuple("p0-split-%02d" % i for i in range(1, 11))
POOLINGS = ("max", "mean")
DEFAULT_POOLING = "max"

# Fix (a): sensitivity threshold = 90th percentile of training-fold negatives'
# inner-CV out-of-fold patient scores (DEVIATIONS #1).
THRESHOLD_PERCENTILE = 90.0
# Fix (c): mechanism identity tolerance (protocol section 4.2).
MECHANISM_TOL = 1e-9
# Fix (b): protocol bootstrap over the 10 p0-split partitions only.
PROTOCOL_BOOT_SEED = 20261220
PROTOCOL_BOOT_N = 5000
PROTOCOL_BOOT_SALTS = tuple("p0-split-%02d" % i for i in range(1, 11))
# Fix (d): label-free per-config per-patient OOF score file schema.
SCORE_COLUMNS = ("patient_id", "arm", "partition", "pooling", "backbone",
                 "score")
SCORE_ARMS = ("A", "A_restricted", "B", "C")
FORBIDDEN_SCORE_COLUMNS = frozenset({
    "label", "labels", "diagnostic", "target", "y", "biopsied", "biopsed",
    "diagnosis", "malignant"})

EXPECTED_PINS = {
    "n_images": N_IMAGES,
    "n_patients": N_PATIENTS,
    "n_positive_patients": N_POSITIVE_PATIENTS,
    "n_negative_patients": N_NEGATIVE_PATIENTS,
    "n_biopsied_images": N_BIOPSIED_IMAGES,
    "n_biopsied_patients": N_BIOPSIED_PATIENTS,
    "n_biopsied_positive_patients": N_BIOPSIED_POSITIVE_PATIENTS,
    "n_biopsied_negative_patients": N_BIOPSIED_NEGATIVE_PATIENTS,
    "n_images_A_restricted": N_A_RESTRICTED_IMAGES,
    "patients_crossing_outer_folds": 0,
}

EXPECTED_ARM_COUNTS = {
    "A": {"n_patients": 1373, "n_positive_patients": 643,
          "n_negative_patients": 730, "n_images": 2298},
    "B": {"n_patients": 783, "n_positive_patients": 643,
          "n_negative_patients": 140, "n_images": 1342},
    "C": {"n_patients": 783, "n_positive_patients": 643,
          "n_negative_patients": 140, "n_images": 1342},
    "A_restricted": {"n_patients": 783, "n_positive_patients": 643,
                     "n_negative_patients": 140, "n_images": 1478},
}

FORBIDDEN_KEYS = {
    "patient_id", "patient_ids", "patient_key", "patient_keys", "unit_id",
    "unit_ids", "unit_hash", "case_id", "image_id", "image_ids",
    "image_key", "img_key", "img_id", "img_ids", "lesion_id", "slide_id",
    "instance_id", "score_rows", "scores_rows", "row_scores", "oof_rows",
    "patient_clusters", "per_patient_scores", "patient_scores",
    "patient_labels",
}

HEX64_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])")


class EvalError(RuntimeError):
    """Fail-closed error with a short aggregate-only code/detail."""

    def __init__(self, code: str, detail=None):
        self.code = str(code)
        self.detail = detail
        super().__init__("%s: %s" % (self.code, detail))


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


def _safe_progress(progress, event, **kw):
    if progress is not None:
        try:
            progress(event, **kw)
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------- #
# Freeze gate
# --------------------------------------------------------------------------- #
def verify_freeze(freeze_path="paper0/FREEZE.txt",
                  protocol_path="paper0/PROTOCOL.md") -> dict:
    """Require FREEZE.txt to exist and agree with sha256(PROTOCOL.md bytes)."""
    freeze_path = Path(freeze_path)
    protocol_path = Path(protocol_path)
    if not protocol_path.is_file():
        raise EvalError("freeze_protocol_missing", {"protocol_present": False})
    if not freeze_path.is_file():
        raise EvalError("freeze_missing", {"freeze_present": False})
    protocol_sha = sha256_bytes(protocol_path.read_bytes())
    text = freeze_path.read_text(encoding="utf-8", errors="replace")
    recorded = [m.group(0).lower() for m in HEX64_RE.finditer(text)]
    if not recorded:
        raise EvalError("freeze_no_recorded_sha256", {"n_recorded": 0})
    mismatched = sorted({h for h in recorded if h != protocol_sha})
    if mismatched:
        raise EvalError("freeze_sha256_mismatch",
                        {"protocol_sha256": protocol_sha,
                         "n_recorded": len(recorded),
                         "n_mismatched": len(mismatched)})
    return {
        "ok": True,
        "protocol_path": str(protocol_path),
        "freeze_path": str(freeze_path),
        "protocol_sha256": protocol_sha,
        "freeze_sha256": protocol_sha,
        "n_recorded_hashes": len(recorded),
        "all_recorded_match": True,
    }


# --------------------------------------------------------------------------- #
# Metadata parsing (fresh parser; strict pins)
# --------------------------------------------------------------------------- #
def parse_metadata(csv_text: str) -> dict:
    """Parse PAD metadata.csv rows into records and aggregate counts."""
    if csv_text.startswith("\ufeff"):
        csv_text = csv_text[1:]
    reader = csv.reader(io.StringIO(csv_text))
    try:
        header = [h.strip() for h in next(reader)]
    except StopIteration:
        raise EvalError("metadata_empty", {})
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise EvalError("metadata_columns_missing", {"missing": missing})
    idx = {c: header.index(c) for c in REQUIRED_COLUMNS}
    records = []
    seen = set()
    class_counts = {}
    n_biopsied = 0
    for row in reader:
        if not row or all(not str(x).strip() for x in row):
            continue
        if len(row) != len(header):
            raise EvalError("metadata_ragged_row", {})
        vals = {c: row[idx[c]].strip() for c in REQUIRED_COLUMNS}
        if any(not vals[c] for c in REQUIRED_COLUMNS):
            raise EvalError("metadata_missing_value", {})
        diag = vals["diagnostic"].upper()
        bio_raw = vals["biopsed"].strip().lower()
        if bio_raw in TRUE_STRINGS:
            bio = 1
        elif bio_raw in FALSE_STRINGS:
            bio = 0
        else:
            raise EvalError("metadata_bad_biopsed", {})
        img_id = vals["img_id"]
        if img_id in seen:
            raise EvalError("metadata_duplicate_img_id", {})
        seen.add(img_id)
        if diag not in EXPECTED_CLASS_COUNTS:
            raise EvalError("metadata_unknown_diagnostic", {})
        label = 1 if diag in MALIGNANT_CLASSES else 0
        class_counts[diag] = class_counts.get(diag, 0) + 1
        n_biopsied += bio
        records.append({
            "img_id": img_id,
            "patient_id": vals["patient_id"],
            "diagnostic": diag,
            "label": int(label),
            "biopsied": int(bio),
        })
    plabel = {}
    for r in records:
        p = r["patient_id"]
        plabel[p] = max(plabel.get(p, 0), int(r["label"]))
    n_pos = int(sum(plabel.values()))
    summary = {
        "n_images": int(len(records)),
        "n_patients": int(len(plabel)),
        "n_positive_patients": n_pos,
        "n_negative_patients": int(len(plabel) - n_pos),
        "n_biopsied_images": int(n_biopsied),
        "class_counts": class_counts,
    }
    return {"records": records, "summary": summary}


def verify_frozen_metadata(summary: dict) -> None:
    """Fail closed unless the metadata summary equals the frozen counts."""
    failures = []
    want = {
        "n_images": N_IMAGES,
        "n_patients": N_PATIENTS,
        "n_positive_patients": N_POSITIVE_PATIENTS,
        "n_negative_patients": N_NEGATIVE_PATIENTS,
        "n_biopsied_images": N_BIOPSIED_IMAGES,
    }
    for k, v in want.items():
        if int(summary.get(k, -1)) != int(v):
            failures.append(k)
    if dict(summary.get("class_counts", {})) != EXPECTED_CLASS_COUNTS:
        failures.append("class_counts")
    if failures:
        raise EvalError("metadata_frozen_counts_mismatch", {"failures": failures})


# --------------------------------------------------------------------------- #
# Folds and dataset preparation
# --------------------------------------------------------------------------- #
def fold_of_patient(patient_id, salt=DEFAULT_SALT, n_folds=N_FOLDS) -> int:
    digest = hashlib.sha256(
        (str(salt) + "|" + str(patient_id)).encode("utf-8")).hexdigest()
    return int(digest, 16) % int(n_folds)


def prepare_dataset(features, records, *, salt=DEFAULT_SALT,
                    expected_n=N_IMAGES, expected_dim=None,
                    enforce_pins=True) -> dict:
    """Align features to metadata rows; verify shape, pins, folds."""
    X = np.asarray(features, dtype=np.float64)
    n = len(records)
    if X.ndim != 2:
        raise EvalError("features_not_2d", {"shape": [int(x) for x in X.shape]})
    if X.shape[0] != n:
        raise EvalError("features_records_shape",
                        {"shape": [int(x) for x in X.shape], "n": int(n)})
    dim = int(X.shape[1])
    if expected_dim is not None and dim != int(expected_dim):
        raise EvalError("feature_dim_mismatch",
                        {"observed": dim, "expected": int(expected_dim)})
    if enforce_pins and n != int(expected_n):
        raise EvalError("n_images_mismatch", {"observed": int(n)})
    if not np.all(np.isfinite(X)):
        raise EvalError("non_finite_features", {})
    pids = [str(r["patient_id"]) for r in records]
    img_ids = [str(r.get("img_id", "")) for r in records]
    if all(img_ids):
        n_unique_img = len(set(img_ids))
        if n_unique_img != n:
            raise EvalError("duplicate_img_id",
                            {"n_rows": int(n), "n_unique": int(n_unique_img)})
    else:
        n_unique_img = None
    y = np.array([int(r["label"]) for r in records], dtype=np.int64)
    if not set(int(v) for v in y).issubset({0, 1}):
        raise EvalError("image_label_not_binary", {})
    bio = np.array([int(r["biopsied"]) for r in records], dtype=np.int64)
    if not set(int(v) for v in bio).issubset({0, 1}):
        raise EvalError("biopsied_not_binary", {})
    folds = np.array([fold_of_patient(p, salt) for p in pids], dtype=np.int64)
    seen = {}
    for p, f in zip(pids, folds):
        seen.setdefault(p, set()).add(int(f))
    crossing = int(sum(1 for v in seen.values() if len(v) > 1))
    if crossing != 0:
        raise EvalError("patient_crosses_outer_folds", {"n": crossing})
    plabel = {}
    for p, l in zip(pids, y):
        plabel[p] = max(plabel.get(p, 0), int(l))
    n_pos = int(sum(plabel.values()))
    n_pat = int(len(plabel))
    bio_idx = np.flatnonzero(bio == 1)
    pids_bio = [pids[int(i)] for i in bio_idx]
    bio_patients = sorted(set(pids_bio))
    bio_pos = int(sum(plabel[p] for p in bio_patients))
    panel_set = set(bio_patients)
    panel_idx = np.array([i for i, p in enumerate(pids) if p in panel_set],
                         dtype=np.int64)
    summary = {
        "n_images": int(n),
        "n_patients": n_pat,
        "n_positive_patients": n_pos,
        "n_negative_patients": int(n_pat - n_pos),
        "n_biopsied_images": int(bio_idx.size),
        "n_biopsied_patients": int(len(bio_patients)),
        "n_biopsied_positive_patients": bio_pos,
        "n_biopsied_negative_patients": int(len(bio_patients) - bio_pos),
        "n_images_A_restricted": int(panel_idx.size),
        "patients_crossing_outer_folds": crossing,
        "fold_sizes": [int((folds == f).sum()) for f in range(N_FOLDS)],
        "fold_sizes_biopsied": [int((folds[bio_idx] == f).sum())
                                for f in range(N_FOLDS)],
    }
    if all("diagnostic" in r for r in records):
        cc = {}
        for r in records:
            d = str(r["diagnostic"]).upper()
            cc[d] = cc.get(d, 0) + 1
        summary["class_counts"] = cc
    if enforce_pins:
        failures = []
        for k, v in EXPECTED_PINS.items():
            if summary.get(k) != v:
                failures.append(k)
        if failures:
            raise EvalError("frozen_counts_mismatch",
                            {"failures": failures, "observed": summary})
    return {
        "X": X,
        "y": y,
        "pids": pids,
        "img_ids": img_ids,
        "folds": folds,
        "bio_mask": bio,
        "bio_idx": bio_idx,
        "panel_idx": panel_idx,
        "summary": summary,
        "n_unique_img_id": n_unique_img,
    }


# --------------------------------------------------------------------------- #
# Head: standardisation, L2 logistic regression, AUROC, pooling
# --------------------------------------------------------------------------- #
def assign_inner_folds(patient_ids, patient_labels, n_folds: int,
                       seed: int = INNER_SEED) -> dict:
    labels = {}
    for pid, lab in zip(patient_ids, patient_labels):
        pid = str(pid)
        lab = int(lab)
        if pid in labels and labels[pid] != lab:
            raise EvalError("patient_label_inconsistent", {})
        labels[pid] = lab
    if int(n_folds) < 2:
        raise EvalError("n_folds_invalid", {"n_folds": int(n_folds)})
    uniq = sorted(labels)
    if len(uniq) < int(n_folds):
        raise EvalError("too_few_patients",
                        {"n_patients": len(uniq), "n_folds": int(n_folds)})
    out = {}
    for cls in sorted(set(labels.values())):
        group = sorted(
            (p for p in uniq if labels[p] == cls),
            key=lambda p: hashlib.sha256(
                ("%s:%s" % (seed, p)).encode("utf-8")).hexdigest())
        counts = [0] * int(n_folds)
        for p in group:
            f = int(np.argmin(counts))
            out[p] = f
            counts[f] += 1
    return out


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logistic_objective(theta, Z, y, lam):
    Z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    theta = np.asarray(theta, dtype=np.float64).ravel()
    n, d = Z.shape
    w = theta[:d]
    b = theta[d]
    z = Z @ w + b
    loss = float(np.mean(np.logaddexp(0.0, z) - y * z)
                 + 0.5 * float(lam) * float(np.dot(w, w)))
    p = sigmoid(z)
    gz = (p - y) / float(n)
    gw = Z.T @ gz + float(lam) * w
    gb = float(np.sum(gz))
    grad = np.empty(d + 1, dtype=np.float64)
    grad[:d] = gw
    grad[d] = gb
    return loss, grad


def fit_l2_logistic(Z, y, lam, *, max_iter: int = MAX_ITER,
                    gtol: float = GTOL, ftol: float = FTOL):
    from scipy.optimize import minimize

    Z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n, d = Z.shape
    if n == 0 or d == 0:
        raise EvalError("empty_train_matrix", {"n": int(n), "d": int(d)})
    lam = float(lam)

    def objective(theta):
        return logistic_objective(theta, Z, y, lam)

    res = minimize(objective, np.zeros(d + 1, dtype=np.float64), jac=True,
                   method="L-BFGS-B",
                   options={"maxiter": int(max_iter), "gtol": float(gtol),
                            "ftol": float(ftol)})
    if not np.all(np.isfinite(res.x)):
        raise EvalError("logistic_non_finite", {"lambda": lam})
    return res.x[:d].copy(), float(res.x[d])


def standardise_train_eval(X_train, X_eval):
    X_train = np.asarray(X_train, dtype=np.float64)
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd = np.where(sd < SD_FLOOR, 1.0, sd)
    Z_train = (X_train - mu) / sd
    Z_eval = (np.asarray(X_eval, dtype=np.float64) - mu) / sd
    return Z_train, Z_eval


def fit_predict_proba(X_train, y_train, X_eval, lam, *, max_iter: int = MAX_ITER,
                      gtol: float = GTOL, ftol: float = FTOL):
    Z_train, Z_eval = standardise_train_eval(X_train, X_eval)
    w, b = fit_l2_logistic(Z_train, y_train, lam, max_iter=max_iter,
                           gtol=gtol, ftol=ftol)
    return sigmoid(Z_eval @ w + b)


def auroc(y, score) -> float:
    y = np.asarray(y).ravel()
    score = np.asarray(score, dtype=np.float64).ravel()
    if y.size != score.size:
        raise EvalError("auroc_length_mismatch", {})
    if not np.all(np.isfinite(score)):
        raise EvalError("auroc_non_finite", {})
    if len(set(int(v) for v in y)) < 2:
        return 0.5
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score))


def average_precision(y, score) -> float:
    y = np.asarray(y).ravel()
    score = np.asarray(score, dtype=np.float64).ravel()
    if y.size != score.size:
        raise EvalError("auprc_length_mismatch", {})
    if not np.all(np.isfinite(score)):
        raise EvalError("auprc_non_finite", {})
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, score))


def patient_aggregate(patient_ids, image_labels, image_scores, pooling="max"):
    """Patient score = max or mean image score; label = any positive image."""
    if pooling not in POOLINGS:
        raise EvalError("pooling_invalid", {"pooling": str(pooling)})
    scores = {}
    labels = {}
    counts = {}
    order = []
    for pid, y, s in zip(patient_ids, image_labels, image_scores):
        pid = str(pid)
        sv = float(s)
        if pid not in scores:
            scores[pid] = sv if pooling == "max" else 0.0
            labels[pid] = 0
            counts[pid] = 0
            order.append(pid)
        if pooling == "max":
            scores[pid] = max(scores[pid], sv)
        else:
            scores[pid] += sv
            counts[pid] += 1
        labels[pid] = max(labels[pid], int(y))
    pids = sorted(set(order))
    if pooling == "mean":
        sc = np.array([scores[p] / counts[p] for p in pids], dtype=np.float64)
    else:
        sc = np.array([scores[p] for p in pids], dtype=np.float64)
    lab = np.array([labels[p] for p in pids], dtype=np.int64)
    return pids, sc, lab


def _arm_counts(pids, labels, n_images) -> dict:
    n = int(len(pids))
    pos = int(np.asarray(labels, dtype=np.int64).sum())
    return {
        "n_patients": n,
        "n_positive_patients": pos,
        "n_negative_patients": int(n - pos),
        "n_images": int(n_images),
    }


# --------------------------------------------------------------------------- #
# Lambda selection by inner patient-grouped stratified CV
# --------------------------------------------------------------------------- #
def select_lambda_from_scores(scores, fold: int, lambda_grid=LAMBDA_GRID,
                              n_train_images=None, n_val_images=None) -> dict:
    arr = np.asarray([float(s) for s in scores], dtype=np.float64)
    if arr.size != len(lambda_grid):
        raise EvalError("lambda_scores_length", {"n_scores": int(arr.size)})
    idx = int(np.argmax(arr))
    edge = bool(idx == 0 or idx == len(lambda_grid) - 1)
    entry = {
        "fold": int(fold),
        "lambda": float(lambda_grid[idx]),
        "lambda_index": idx,
        "edge": edge,
        "inner_auroc": float(arr[idx]),
        "inner_scores": [float(x) for x in arr],
    }
    if n_train_images is not None:
        entry["n_train_images"] = int(n_train_images)
    if n_val_images is not None:
        entry["n_val_images"] = int(n_val_images)
    return entry


def _prepare_inner_structure(X, y, pids, folds, lambda_grid=LAMBDA_GRID,
                             inner_seed=INNER_SEED, n_inner=INNER_FOLDS) -> dict:
    out = {}
    for f in sorted(set(int(v) for v in folds)):
        tr = folds != f
        va = ~tr
        if not tr.any() or not va.any():
            raise EvalError("empty_outer_fold", {"fold": int(f)})
        pids_tr = [str(p) for p, m in zip(pids, tr) if m]
        y_tr = np.asarray(y, dtype=np.int64)[tr]
        plabel = {}
        for p, l in zip(pids_tr, y_tr):
            plabel[p] = max(plabel.get(p, 0), int(l))
        uniq = sorted(plabel)
        if len(uniq) < 2:
            raise EvalError("too_few_patients_inner", {"fold": int(f),
                                                       "n_patients": len(uniq)})
        n_pos = int(sum(1 for v in plabel.values() if v == 1))
        n_neg = int(len(uniq) - n_pos)
        if n_pos and n_neg:
            k = min(int(n_inner), n_pos, n_neg)
        else:
            k = min(int(n_inner), len(uniq))
        k = max(2, min(int(k), len(uniq)))
        inner = assign_inner_folds(pids_tr, [plabel[p] for p in pids_tr],
                                   n_folds=k, seed=inner_seed)
        out[int(f)] = {
            "tr_idx": np.flatnonzero(tr),
            "va_idx": np.flatnonzero(va),
            "inner": inner,
            "k": int(k),
            "n_train_images": int(tr.sum()),
            "n_val_images": int(va.sum()),
        }
    return out


def inner_cv_auroc_and_probs(X_train, y_train, pids_train, outer_info, lam,
                             pooling="max", *, max_iter=MAX_ITER,
                             gtol=GTOL, ftol=FTOL):
    """Inner-CV mean validation patient AUROC plus inner-val image probs."""
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int64)
    pids = [str(p) for p in pids_train]
    tr_idx = np.asarray(outer_info["tr_idx"], dtype=np.int64)
    inner = outer_info["inner"]
    fmap = np.array([int(inner[pids[int(i)]]) for i in tr_idx], dtype=np.int64)
    fold_aurocs = []
    val_indices = []
    val_probs = []
    for j in sorted(set(int(v) for v in fmap)):
        va_mask = fmap == j
        tr_mask = ~va_mask
        if not tr_mask.any() or not va_mask.any():
            continue
        gtr = tr_idx[tr_mask]
        gva = tr_idx[va_mask]
        ytr = y_train[gtr]
        prob = fit_predict_proba(X_train[gtr], ytr, X_train[gva], float(lam),
                                 max_iter=max_iter, gtol=gtol, ftol=ftol)
        val_indices.append(gva)
        val_probs.append(np.asarray(prob, dtype=np.float64))
        if len(set(int(v) for v in ytr)) < 2:
            continue
        pids_va = [pids[int(i)] for i in gva]
        _, sc, yl = patient_aggregate(pids_va, y_train[gva], prob,
                                      pooling=pooling)
        fold_aurocs.append(auroc(yl, sc))
    if not fold_aurocs:
        raise EvalError("inner_cv_no_valid_fold", {"lambda": float(lam)})
    val_idx = (np.concatenate(val_indices) if val_indices
               else np.zeros(0, dtype=np.int64))
    probs = (np.concatenate(val_probs) if val_probs
             else np.zeros(0, dtype=np.float64))
    return float(np.mean(fold_aurocs)), val_idx, probs


_WORKER_STATE = {}


def _worker_inner_task(task):
    loop_name, f, li, lam = task
    st = _WORKER_STATE.get(loop_name)
    if st is None:
        return {"loop": loop_name, "fold": int(f), "lambda_index": int(li),
                "status": "error", "code": "worker_state_missing", "detail": None}
    deadline = st.get("deadline_ts")
    if deadline is not None and time.time() > float(deadline):
        return {"loop": loop_name, "fold": int(f), "lambda_index": int(li),
                "status": "error", "code": "wall_clock_guard", "detail": None}
    t0 = time.time()
    try:
        score, val_idx, probs = inner_cv_auroc_and_probs(
            st["X"], st["y"], st["pids"], st["outer"][int(f)], float(lam),
            pooling=st["pooling"], max_iter=st.get("max_iter", MAX_ITER),
            gtol=st.get("gtol", GTOL), ftol=st.get("ftol", FTOL))
        return {"loop": loop_name, "fold": int(f), "lambda_index": int(li),
                "status": "ok", "score": float(score),
                "val_idx": np.asarray(val_idx, dtype=np.int32),
                "probs": np.asarray(probs, dtype=np.float64),
                "dt": float(time.time() - t0)}
    except EvalError as exc:
        return {"loop": loop_name, "fold": int(f), "lambda_index": int(li),
                "status": "error", "code": exc.code, "detail": exc.detail,
                "dt": float(time.time() - t0)}


def _run_inner_tasks(tasks, *, workers=1, deadline_ts=None):
    results = []
    if int(workers) <= 1 or len(tasks) <= 1:
        for i, task in enumerate(tasks):
            if deadline_ts is not None and time.time() > float(deadline_ts):
                raise EvalError("wall_clock_guard",
                                {"stage": "inner_cv", "task_index": int(i)})
            rec = _worker_inner_task(task)
            if rec["status"] == "error":
                raise EvalError(rec.get("code") or "worker_error",
                                rec.get("detail"))
            results.append(rec)
        return results
    import concurrent.futures
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    ex = concurrent.futures.ProcessPoolExecutor(max_workers=int(workers),
                                                mp_context=ctx)
    try:
        futs = [ex.submit(_worker_inner_task, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            try:
                rec = fut.result()
            except Exception as exc:  # noqa: BLE001
                for other in futs:
                    other.cancel()
                raise EvalError("worker_exception",
                                {"type": type(exc).__name__,
                                 "message": str(exc)[:200]})
            if rec["status"] == "error":
                for other in futs:
                    other.cancel()
                raise EvalError(rec.get("code") or "worker_error",
                                rec.get("detail"))
            results.append(rec)
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
    return results


def _fit_outer_loop(X, y, folds, lambda_entries, *, deadline_ts=None,
                    max_iter=MAX_ITER, gtol=GTOL, ftol=FTOL):
    prob = np.full(len(y), np.nan, dtype=np.float64)
    for e in lambda_entries:
        f = int(e["fold"])
        tr = folds != f
        va = ~tr
        if deadline_ts is not None and time.time() > float(deadline_ts):
            raise EvalError("wall_clock_guard",
                            {"stage": "outer_fit", "fold": int(f)})
        p = fit_predict_proba(X[tr], y[tr], X[va], float(e["lambda"]),
                              max_iter=max_iter, gtol=gtol, ftol=ftol)
        prob[np.flatnonzero(va)] = p
    if not np.all(np.isfinite(prob)):
        raise EvalError("oof_probabilities_non_finite", {})
    return prob


def run_outer_loops(loops, *, pooling, workers: int = 1, deadline_ts=None,
                    progress=None, lambda_grid=LAMBDA_GRID,
                    inner_seed: int = INNER_SEED, max_iter: int = MAX_ITER,
                    gtol: float = GTOL, ftol: float = FTOL) -> dict:
    prepared = {}
    tasks = []
    _WORKER_STATE.clear()
    try:
        for name in sorted(loops):
            lp = loops[name]
            X = np.asarray(lp["X"], dtype=np.float64)
            y = np.asarray(lp["y"], dtype=np.int64)
            pids = [str(p) for p in lp["pids"]]
            folds = np.asarray(lp["folds"], dtype=np.int64)
            outer = _prepare_inner_structure(X, y, pids, folds,
                                             lambda_grid=lambda_grid,
                                             inner_seed=inner_seed)
            prepared[name] = outer
            _WORKER_STATE[name] = {
                "X": X, "y": y, "pids": pids, "outer": outer,
                "deadline_ts": deadline_ts, "pooling": str(pooling),
                "max_iter": int(max_iter), "gtol": float(gtol),
                "ftol": float(ftol),
            }
            for f in sorted(outer):
                for li in range(len(lambda_grid)):
                    tasks.append((name, int(f), int(li), float(lambda_grid[li])))
        _safe_progress(progress, "inner_cv_dispatch", n_loops=len(prepared),
                       n_tasks=len(tasks), workers=int(workers),
                       pooling=str(pooling))
        recs = _run_inner_tasks(tasks, workers=int(workers),
                                deadline_ts=deadline_ts)
        scores = {name: {f: [None] * len(lambda_grid) for f in prepared[name]}
                  for name in prepared}
        inner_raw = {name: {f: [None] * len(lambda_grid)
                            for f in prepared[name]} for name in prepared}
        for rec in recs:
            scores[rec["loop"]][int(rec["fold"])][int(rec["lambda_index"])] = \
                float(rec["score"])
            inner_raw[rec["loop"]][int(rec["fold"])][int(rec["lambda_index"])]\
                = (np.asarray(rec["val_idx"], dtype=np.int64),
                   np.asarray(rec["probs"], dtype=np.float64))
        out = {}
        for name in sorted(prepared):
            entries = []
            edge_warnings = 0
            inner_oof = {}
            y_len = int(np.asarray(loops[name]["y"]).size)
            for f in sorted(prepared[name]):
                vals = scores[name][f]
                if any(v is None for v in vals):
                    raise EvalError("inner_cv_incomplete",
                                    {"loop": name, "fold": int(f)})
                info = prepared[name][f]
                entry = select_lambda_from_scores(
                    vals, f, lambda_grid,
                    n_train_images=info["n_train_images"],
                    n_val_images=info["n_val_images"])
                entries.append(entry)
                edge_warnings += int(entry["edge"])
                raw = inner_raw[name][f][int(entry["lambda_index"])]
                if raw is None:
                    raise EvalError("inner_oof_missing",
                                    {"loop": name, "fold": int(f)})
                val_idx, probs = raw
                arr = np.full(y_len, np.nan, dtype=np.float64)
                arr[val_idx] = probs
                tr_idx = info["tr_idx"]
                if val_idx.size != tr_idx.size \
                        or not np.array_equal(np.sort(val_idx), tr_idx):
                    raise EvalError("inner_oof_coverage_mismatch",
                                    {"loop": name, "fold": int(f)})
                if not np.all(np.isfinite(arr[tr_idx])):
                    raise EvalError("inner_oof_non_finite",
                                    {"loop": name, "fold": int(f)})
                inner_oof[int(f)] = arr
            _safe_progress(progress, "lambda_selected", loop=name,
                           lambdas=[e["lambda"] for e in entries],
                           edge_lambda_warnings=int(edge_warnings))
            out[name] = {"lambda_by_fold": entries,
                         "edge_lambda_warnings": int(edge_warnings),
                         "inner_oof_by_fold": inner_oof}
        for name in sorted(loops):
            lp = loops[name]
            out[name]["image_prob"] = _fit_outer_loop(
                np.asarray(lp["X"], dtype=np.float64),
                np.asarray(lp["y"], dtype=np.int64),
                np.asarray(lp["folds"], dtype=np.int64),
                out[name]["lambda_by_fold"], deadline_ts=deadline_ts,
                max_iter=max_iter, gtol=gtol, ftol=ftol)
        return out
    finally:
        _WORKER_STATE.clear()


# --------------------------------------------------------------------------- #
# Bootstraps
# --------------------------------------------------------------------------- #
def _percentile_ci(values, alpha):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    lo_q = 100.0 * float(alpha) / 2.0
    hi_q = 100.0 * (1.0 - float(alpha) / 2.0)
    return [float(np.percentile(v, lo_q)), float(np.percentile(v, hi_q))]


def nested_bootstrap_select(labels_full, scores_full, pids_full,
                            labels_ar, scores_ar, pids_ar, *,
                            n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                            alpha: float = ALPHA, keep_draws: bool = False) -> dict:
    """Full-cohort patient bootstrap recomputing both terms on the same draw."""
    lf = np.asarray(labels_full).ravel()
    sf = np.asarray(scores_full, dtype=np.float64).ravel()
    la = np.asarray(labels_ar).ravel()
    sa = np.asarray(scores_ar, dtype=np.float64).ravel()
    if not (lf.size == sf.size == len(pids_full)):
        raise EvalError("nested_length_full", {})
    if not (la.size == sa.size == len(pids_ar)):
        raise EvalError("nested_length_restricted", {})
    if not np.all(np.isfinite(sf)) or not np.all(np.isfinite(sa)):
        raise EvalError("nested_non_finite_scores", {})
    full_index = {str(p): i for i, p in enumerate(pids_full)}
    if len(full_index) != len(pids_full):
        raise EvalError("nested_duplicate_full_pid", {})
    ar_to_full = []
    for p in pids_ar:
        if str(p) not in full_index:
            raise EvalError("nested_restricted_not_in_full", {})
        ar_to_full.append(full_index[str(p)])
    ar_to_full = np.asarray(ar_to_full, dtype=np.int64)
    if len(set(ar_to_full.tolist())) != len(ar_to_full):
        raise EvalError("nested_duplicate_restricted_pid", {})
    n_full = int(lf.size)
    n_ar = int(la.size)
    full_to_ar = np.full(n_full, -1, dtype=np.int64)
    full_to_ar[ar_to_full] = np.arange(n_ar, dtype=np.int64)

    point_full = auroc(lf, sf)
    point_ar = auroc(la, sa)
    point_delta = float(point_full - point_ar)

    boot_full = np.full(int(n_boot), np.nan, dtype=np.float64)
    boot_ar = np.full(int(n_boot), np.nan, dtype=np.float64)
    boot_delta = np.full(int(n_boot), np.nan, dtype=np.float64)
    rest_size = np.zeros(int(n_boot), dtype=np.int64)
    full_idx_draws = [] if keep_draws else None
    ar_idx_draws = [] if keep_draws else None
    rng = np.random.default_rng(int(seed))
    for b in range(int(n_boot)):
        pick = rng.integers(0, n_full, size=n_full)
        yb = lf[pick]
        full_ok = (yb.min() != yb.max())
        ar_sel = full_to_ar[pick]
        ar_sel = ar_sel[ar_sel >= 0]
        rest_size[b] = int(ar_sel.size)
        ar_ok = (ar_sel.size > 0
                 and la[ar_sel].min() != la[ar_sel].max())
        if keep_draws:
            full_idx_draws.append(pick.copy())
            ar_idx_draws.append(ar_sel.copy())
        if full_ok:
            boot_full[b] = auroc(yb, sf[pick])
        if ar_ok:
            boot_ar[b] = auroc(la[ar_sel], sa[ar_sel])
        if full_ok and ar_ok:
            boot_delta[b] = boot_full[b] - boot_ar[b]

    n_valid_full = int(np.sum(np.isfinite(boot_full)))
    n_valid_ar = int(np.sum(np.isfinite(boot_ar)))
    n_valid_delta = int(np.sum(np.isfinite(boot_delta)))
    out = {
        "delta_select": {
            "point": point_delta,
            "ci": _percentile_ci(boot_delta, alpha) if n_valid_delta else None,
            "n_valid_boot": n_valid_delta,
        },
        "arm_full": {
            "point": point_full,
            "ci": _percentile_ci(boot_full, alpha) if n_valid_full else None,
            "n_valid_boot": n_valid_full,
        },
        "arm_restricted": {
            "point": point_ar,
            "ci": _percentile_ci(boot_ar, alpha) if n_valid_ar else None,
            "n_valid_boot": n_valid_ar,
        },
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
        "n_full_patients": n_full,
        "n_restricted_patients": n_ar,
    }
    if keep_draws:
        out["draws"] = {
            "full_index": full_idx_draws,
            "restricted_index": ar_idx_draws,
            "restricted_size": rest_size,
            "a_full": boot_full,
            "a_restricted": boot_ar,
            "delta": boot_delta,
        }
    return out


def paired_panel_bootstrap(labels, scores_by_arm, pids_panel, *,
                           n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                           alpha: float = ALPHA,
                           deltas=(("delta_images", "A_restricted", "B"),
                                   ("delta_train", "B", "C")),
                           keep_draws: bool = False) -> dict:
    """Paired same-draw bootstrap on the common panel (same patient cluster)."""
    y = np.asarray(labels).ravel()
    if y.size != len(pids_panel):
        raise EvalError("panel_length_labels", {})
    names = list(scores_by_arm)
    mats = {}
    for n in names:
        v = np.asarray(scores_by_arm[n], dtype=np.float64).ravel()
        if v.size != y.size:
            raise EvalError("panel_length_scores", {"arm": n})
        if not np.all(np.isfinite(v)):
            raise EvalError("panel_non_finite_scores", {"arm": n})
        mats[n] = v
    n_panel = int(y.size)
    if n_panel < 2:
        raise EvalError("panel_too_small", {"n_panel": n_panel})
    point = {n: auroc(y, mats[n]) for n in names}
    boot = {n: np.full(int(n_boot), np.nan, dtype=np.float64) for n in names}
    rng = np.random.default_rng(int(seed))
    picks = [] if keep_draws else None
    n_valid = 0
    for b in range(int(n_boot)):
        pick = rng.integers(0, n_panel, size=n_panel)
        yb = y[pick]
        if yb.min() == yb.max():
            continue
        n_valid += 1
        for n in names:
            boot[n][b] = auroc(yb, mats[n][pick])
        if keep_draws:
            picks.append(pick.copy())
    arm_stats = {}
    for n in names:
        k = int(np.sum(np.isfinite(boot[n])))
        arm_stats[n] = {
            "point": float(point[n]),
            "ci": _percentile_ci(boot[n], alpha) if k else None,
            "n_valid_boot": k,
        }
    delta_stats = {}
    for key, a, b_ in deltas:
        if a not in boot or b_ not in boot:
            raise EvalError("panel_delta_arm_missing", {"delta": key})
        d = boot[a] - boot[b_]
        k = int(np.sum(np.isfinite(d)))
        delta_stats[key] = {
            "point": float(point[a] - point[b_]),
            "ci": _percentile_ci(d, alpha) if k else None,
            "n_valid_boot": k,
            "formula": "AUROC(%s) - AUROC(%s) on the same patient-panel "
                       "bootstrap draws" % (a, b_),
        }
    out = {
        "arms": arm_stats,
        "deltas": delta_stats,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
        "n_valid_boot": int(n_valid),
        "n_patients": n_panel,
        "n_positive_patients": int(y.sum()),
        "n_negative_patients": int(n_panel - y.sum()),
        "cluster": "patient",
    }
    if keep_draws:
        out["draws"] = {"index": picks,
                        "a": {n: boot[n][np.isfinite(boot[n])].tolist()
                              for n in names}}
    return out


# --------------------------------------------------------------------------- #
# Secondary metrics: calibration, sensitivity at fixed specificity
# --------------------------------------------------------------------------- #
def calibration_intercept_slope(labels, scores, *,
                                max_iter: int = MAX_ITER, gtol: float = GTOL,
                                ftol: float = FTOL) -> dict:
    y = np.asarray(labels, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.size != s.size or y.size == 0:
        raise EvalError("calibration_length", {})
    p = np.clip(s, SCORE_CLIP_LO, 1.0 - SCORE_CLIP_LO)
    z = np.log(p / (1.0 - p))
    Z = z.reshape(-1, 1)
    w, b = fit_l2_logistic(Z, y, 0.0, max_iter=max_iter, gtol=gtol, ftol=ftol)
    return {
        "slope": float(w[0]),
        "intercept": float(b),
        "method": ("logistic regression of patient label on "
                   "logit(clip(score, 1e-6, 1-1e-6)); unpenalised intercept"),
        "n_patients": int(y.size),
    }


def percentile_threshold(scores, target_specificity=TARGET_SPECIFICITY) -> float:
    """Threshold = target_specificity-th percentile (linear) of negative scores.

    With a predictive rule `positive iff score >= threshold`, a
    target_specificity-th percentile threshold yields achieved specificity
    close to target_specificity on the threshold set. Fix (a) / DEVIATIONS #1:
    the percentile is the target specificity itself (90th for 0.90), not
    `100*(1-target)`.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    if s.size == 0:
        raise EvalError("threshold_no_scores", {})
    q = round(100.0 * float(target_specificity), 9)
    return float(np.percentile(s, q))


def evaluate_operating_point(labels, scores, pids, thresholds_by_fold, salt,
                             target_specificity=TARGET_SPECIFICITY) -> dict:
    y = np.asarray(labels, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.size != s.size or len(pids) != y.size:
        raise EvalError("operating_point_length", {})
    folds = [fold_of_patient(p, salt) for p in pids]
    preds = np.zeros(y.size, dtype=bool)
    for i, f in enumerate(folds):
        if int(f) not in thresholds_by_fold:
            raise EvalError("threshold_missing_for_fold", {"fold": int(f)})
        preds[i] = bool(s[i] >= float(thresholds_by_fold[int(f)]))
    pos = y == 1
    neg = ~pos
    tp = int(np.sum(preds & pos))
    fn = int(np.sum(~preds & pos))
    tn = int(np.sum(~preds & neg))
    fp = int(np.sum(preds & neg))
    sensitivity = float(tp) / float(tp + fn) if (tp + fn) > 0 else None
    specificity = float(tn) / float(tn + fp) if (tn + fp) > 0 else None
    return {
        "target_specificity": float(target_specificity),
        "sensitivity": sensitivity,
        "achieved_specificity": specificity,
        "threshold_percentile": float(
            round(100.0 * float(target_specificity), 9)),
        "threshold_by_fold": [
            {"fold": int(f), "threshold": float(thresholds_by_fold[int(f)])}
            for f in sorted(thresholds_by_fold)],
        "threshold_rule": (
            "per outer fold: 90th percentile (np.percentile linear) of "
            "negative training-fold patients' inner-CV out-of-fold patient "
            "scores under the same arm and pooling; predict positive iff "
            "score >= threshold; pooled OOF sensitivity and achieved "
            "specificity over all validation patients"),
        "n_pos_patients": int(pos.sum()),
        "n_neg_patients": int(neg.sum()),
        "n_predicted_positive": int(preds.sum()),
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
    }


def compute_thresholds(inner_oof_A, inner_oof_C, pids_img, y_img, folds_img,
                       bio_idx, pids_bio, y_bio, folds_bio, pooling,
                       target_specificity=TARGET_SPECIFICITY) -> dict:
    thr = {"A": {}, "B": {}, "C": {}, "A_restricted": {}}
    pids_img = [str(p) for p in pids_img]
    pids_bio = [str(p) for p in pids_bio]
    bio_idx = np.asarray(bio_idx, dtype=np.int64)

    for f in sorted(set(int(v) for v in folds_img)):
        tr = folds_img != f
        if not tr.any():
            raise EvalError("empty_training_fold", {"arm": "A", "fold": f})
        rows = np.flatnonzero(tr)
        _, sc, lab = patient_aggregate(
            [pids_img[int(i)] for i in rows], y_img[rows],
            np.asarray(inner_oof_A[int(f)], dtype=np.float64)[rows],
            pooling=pooling)
        neg = sc[lab == 0]
        if neg.size == 0:
            raise EvalError("no_negative_training_patients",
                            {"arm": "A", "fold": int(f)})
        thr["A"][int(f)] = percentile_threshold(neg, target_specificity)

    for f in sorted(set(int(v) for v in folds_bio)):
        tr = folds_bio != f
        if not tr.any():
            raise EvalError("empty_training_fold", {"arm": "C", "fold": f})
        rows = np.flatnonzero(tr)
        _, sc, lab = patient_aggregate(
            [pids_bio[int(i)] for i in rows], y_bio[rows],
            np.asarray(inner_oof_C[int(f)], dtype=np.float64)[rows],
            pooling=pooling)
        neg = sc[lab == 0]
        if neg.size == 0:
            raise EvalError("no_negative_training_patients",
                            {"arm": "C", "fold": int(f)})
        thr["C"][int(f)] = percentile_threshold(neg, target_specificity)

    panel_set = set(pids_bio)
    panel_mask = np.array([p in panel_set for p in pids_img], dtype=bool)
    for f in sorted(set(int(v) for v in folds_img[panel_mask])):
        tr_panel = panel_mask & (folds_img != f)
        rows = np.flatnonzero(tr_panel)
        _, sc, lab = patient_aggregate(
            [pids_img[int(i)] for i in rows], y_img[rows],
            np.asarray(inner_oof_A[int(f)], dtype=np.float64)[rows],
            pooling=pooling)
        neg = sc[lab == 0]
        if neg.size == 0:
            raise EvalError("no_negative_training_patients",
                            {"arm": "A_restricted", "fold": int(f)})
        thr["A_restricted"][int(f)] = percentile_threshold(
            neg, target_specificity)
        tr_b = folds_bio != f
        rows_b = np.flatnonzero(tr_b)
        _, sc_b, lab_b = patient_aggregate(
            [pids_bio[int(i)] for i in rows_b], y_bio[rows_b],
            np.asarray(inner_oof_A[int(f)], dtype=np.float64)[bio_idx[rows_b]],
            pooling=pooling)
        neg_b = sc_b[lab_b == 0]
        if neg_b.size == 0:
            raise EvalError("no_negative_training_patients",
                            {"arm": "B", "fold": int(f)})
        thr["B"][int(f)] = percentile_threshold(neg_b, target_specificity)
    return thr


# --------------------------------------------------------------------------- #
# Fix (c): mechanism outputs and identity assertion (protocol 4.2)
# --------------------------------------------------------------------------- #
def negative_diagnosis_map(records) -> dict:
    """Deterministic negative-patient diagnosis: mode over the patient's images.

    Only patients with label 0 are mapped. Ties are broken by the
    lexicographically smallest diagnosis string.
    """
    from collections import Counter
    counts = {}
    plabel = {}
    for r in records:
        pid = str(r["patient_id"])
        d = str(r.get("diagnostic", "")).upper()
        counts.setdefault(pid, Counter())[d] += 1
        plabel[pid] = max(plabel.get(pid, 0), int(r["label"]))
    out = {}
    for pid, lab in plabel.items():
        if int(lab) == 0:
            c = counts.get(pid, Counter())
            if c:
                best = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                out[pid] = best
    return out


def _binary_contrast_auc(pos_scores, neg_scores):
    """AUROC of positives vs negatives; None where either side is empty."""
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0:
        return None
    y = np.concatenate([np.ones(pos.size, dtype=np.int64),
                        np.zeros(neg.size, dtype=np.int64)])
    s = np.concatenate([pos, neg])
    return float(auroc(y, s))


def mechanism_analysis(pids_A, labels_A, scores_A, retained_pids,
                       neg_diag_by_patient, *, tol=MECHANISM_TOL) -> dict:
    """Positive-vs-removed/retained AUCs and the by-diagnosis contrast.

    All 643 positives are compared with removed negatives (A negatives not in
    the retained/panel set) and retained negatives (A negatives in the panel).
    The identity `Delta_select = (n_removed/n_total_neg) * (AUC_removed -
    AUC_retained)` is algebraically exact when every positive is retained.
    """
    pids_A = [str(p) for p in pids_A]
    y = np.asarray(labels_A, dtype=np.int64).ravel()
    s = np.asarray(scores_A, dtype=np.float64).ravel()
    if not (len(pids_A) == y.size == s.size):
        raise EvalError("mechanism_length_mismatch", {})
    retained = set(str(p) for p in retained_pids)
    pos_idx = [i for i in range(len(pids_A)) if int(y[i]) == 1]
    neg_idx = [i for i in range(len(pids_A)) if int(y[i]) == 0]
    retained_neg_idx = [i for i in neg_idx if pids_A[i] in retained]
    removed_neg_idx = [i for i in neg_idx if pids_A[i] not in retained]
    pos_scores = s[pos_idx]
    n_removed = len(removed_neg_idx)
    n_retained = len(retained_neg_idx)
    n_total_neg = n_removed + n_retained
    n_pos = len(pos_idx)
    pos_in_retained = sum(1 for i in pos_idx if pids_A[i] in retained)
    auc_removed = _binary_contrast_auc(pos_scores, s[removed_neg_idx])
    auc_retained = _binary_contrast_auc(pos_scores, s[retained_neg_idx])
    auc_full = _binary_contrast_auc(pos_scores, s[neg_idx])
    applicable = bool(n_pos > 0 and pos_in_retained == n_pos
                      and n_total_neg > 0)
    identity_estimate = None
    identity_residual = None
    delta_from_A = None
    if auc_removed is not None and auc_retained is not None \
            and n_total_neg > 0:
        frac = float(n_removed) / float(n_total_neg)
        identity_estimate = float(frac * (auc_removed - auc_retained))
        if applicable and auc_full is not None:
            delta_from_A = float(auc_full - auc_retained)
            identity_residual = float(abs(delta_from_A - identity_estimate))
    by_diag = {}
    for cls in BENIGN_CLASSES:
        ret_cls = [i for i in retained_neg_idx
                   if str(neg_diag_by_patient.get(pids_A[i], "")).upper()
                   == cls]
        rem_cls = [i for i in removed_neg_idx
                   if str(neg_diag_by_patient.get(pids_A[i], "")).upper()
                   == cls]
        by_diag[cls] = {
            "n_retained": int(len(ret_cls)),
            "n_removed": int(len(rem_cls)),
            "mean_score_retained": (float(np.mean(s[ret_cls]))
                                    if ret_cls else None),
            "mean_score_removed": (float(np.mean(s[rem_cls]))
                                   if rem_cls else None),
            "auc_pos_vs_retained": _binary_contrast_auc(pos_scores,
                                                        s[ret_cls]),
            "auc_pos_vs_removed": _binary_contrast_auc(pos_scores, s[rem_cls]),
        }
    return {
        "auc_pos_vs_removed_neg": auc_removed,
        "auc_pos_vs_retained_neg": auc_retained,
        "auc_pos_vs_all_neg": auc_full,
        "n_positives": int(n_pos),
        "n_removed_negatives": int(n_removed),
        "n_retained_negatives": int(n_retained),
        "n_total_negatives": int(n_total_neg),
        "n_positives_retained": int(pos_in_retained),
        "fraction_removed": (float(n_removed) / float(n_total_neg)
                             if n_total_neg else None),
        "delta_select_estimate": identity_estimate,
        "delta_select_from_A_scores": delta_from_A,
        "identity_applicable": applicable,
        "identity_residual": identity_residual,
        "identity_tolerance": float(tol),
        "by_negative_diagnosis": by_diag,
        "negative_patient_diagnosis_rule": (
            "negative patient diagnosis = most frequent benign diagnostic "
            "among that patient's images; ties broken by lexicographically "
            "smallest diagnosis string"),
    }


def assert_mechanism_identity(delta_select, auc_removed, auc_retained,
                              n_removed, n_total_neg, *,
                              tol=MECHANISM_TOL) -> dict:
    """Raise unless Delta_select == (n_removed/n_total_neg)*(AUCr - AUCt)."""
    if auc_removed is None or auc_retained is None or int(n_total_neg) == 0:
        return {"applicable": False, "residual": None, "estimate": None}
    frac = float(n_removed) / float(n_total_neg)
    estimate = float(frac * (float(auc_removed) - float(auc_retained)))
    residual = float(abs(float(delta_select) - estimate))
    if residual > float(tol):
        raise EvalError("mechanism_identity_violation",
                        {"abs_error": residual, "tolerance": float(tol)})
    return {"applicable": True, "residual": residual, "estimate": estimate,
            "fraction_removed": frac}


# --------------------------------------------------------------------------- #
# Fix (d): label-free per-config per-patient OOF score file
# --------------------------------------------------------------------------- #
def build_score_rows(backbone, salt, pooling, pids_A, scores_A,
                     pids_panel, scores_ar, scores_b, scores_c) -> list:
    rows = []
    for pid, sc in zip(pids_A, scores_A):
        rows.append((str(pid), "A", str(salt), str(pooling), str(backbone),
                     float(sc)))
    for arm, pids, scs in (("A_restricted", pids_panel, scores_ar),
                           ("B", pids_panel, scores_b),
                           ("C", pids_panel, scores_c)):
        for pid, sc in zip(pids, scs):
            rows.append((str(pid), arm, str(salt), str(pooling),
                         str(backbone), float(sc)))
    return rows


def write_scores_csv_gz(path, rows, *, columns=SCORE_COLUMNS) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(columns))
        for r in rows:
            w.writerow([r[0], r[1], r[2], r[3], r[4], "%.17g" % float(r[5])])
    os.replace(tmp, str(path))
    return {"path_present": True, "sha256": sha256_file(path),
            "bytes": int(path.stat().st_size), "n_rows": int(len(rows))}


def read_scores_csv_gz(path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise EvalError("score_file_missing", {"path_present": False})
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            raise EvalError("score_file_empty", {})
        if tuple(header) != SCORE_COLUMNS:
            raise EvalError("score_header_mismatch", {"header": list(header)})
        arms = {a: ([], []) for a in SCORE_ARMS}
        partitions = set()
        poolings = set()
        backbones = set()
        n_rows = 0
        for row in reader:
            if not row or all(not str(x).strip() for x in row):
                continue
            if len(row) != len(SCORE_COLUMNS):
                raise EvalError("score_row_ragged", {})
            pid, arm, part, pool, bb, sc = row
            if arm not in arms:
                raise EvalError("score_arm_unknown", {"arm": arm})
            try:
                val = float(sc)
            except ValueError:
                raise EvalError("score_value_invalid", {})
            arms[arm][0].append(pid)
            arms[arm][1].append(val)
            partitions.add(part)
            poolings.add(pool)
            backbones.add(bb)
            n_rows += 1
    out = {
        "header": list(header),
        "n_rows": int(n_rows),
        "arms": {},
        "partitions": sorted(partitions),
        "poolings": sorted(poolings),
        "backbones": sorted(backbones),
    }
    for a in SCORE_ARMS:
        pids, scs = arms[a]
        out["arms"][a] = (pids, np.asarray(scs, dtype=np.float64))
    return out


def verify_score_file(path, *, expected_counts=None, expected_backbone=None,
                      expected_pooling=None, expected_salt=None) -> dict:
    """Validate header/row-counts/no-label schema of a label-free score file."""
    parsed = read_scores_csv_gz(path)
    problems = []
    if len(parsed["partitions"]) != 1:
        problems.append("partition_not_constant")
    if len(parsed["poolings"]) != 1:
        problems.append("pooling_not_constant")
    if len(parsed["backbones"]) != 1:
        problems.append("backbone_not_constant")
    if expected_salt is not None \
            and parsed["partitions"] != [str(expected_salt)]:
        problems.append("partition_mismatch")
    if expected_pooling is not None \
            and parsed["poolings"] != [str(expected_pooling)]:
        problems.append("pooling_mismatch")
    if expected_backbone is not None \
            and parsed["backbones"] != [str(expected_backbone)]:
        problems.append("backbone_mismatch")
    counts = {a: len(parsed["arms"][a][0]) for a in SCORE_ARMS}
    if expected_counts is not None:
        for a in SCORE_ARMS:
            if int(expected_counts.get(a, -1)) != counts[a]:
                problems.append("arm_count_" + a)
    for a in SCORE_ARMS:
        pids = parsed["arms"][a][0]
        if len(set(pids)) != len(pids):
            problems.append("duplicate_patient_" + a)
    if problems:
        raise EvalError("score_file_verify_failed",
                        {"problems": problems[:10]})
    return {
        "ok": True,
        "n_rows": int(parsed["n_rows"]),
        "arm_counts": counts,
        "partitions": parsed["partitions"],
        "poolings": parsed["poolings"],
        "backbones": parsed["backbones"],
        "sha256": sha256_file(path),
        "bytes": int(Path(path).stat().st_size),
    }


# --------------------------------------------------------------------------- #
# Fix (b): protocol bootstrap over the 10 p0-split partitions
# --------------------------------------------------------------------------- #
def protocol_bootstrap(per_partition, *, backbone=None, pooling=None,
                       n_boot=PROTOCOL_BOOT_N, seed=PROTOCOL_BOOT_SEED,
                       alpha=ALPHA, task_id=TASK_ID,
                       enforce_counts=True) -> dict:
    """Protocol CI for Delta_select/Delta_images/Delta_train (section 4.2).

    `per_partition` maps each of the 10 `p0-split-01..10` salts to a record
    with keys: `pids_full`, `labels_full`, `scores_full` (arm A full cohort),
    and `pids_panel`, `labels_panel`, `scores_ar`, `scores_b`, `scores_c`
    (the 783-patient panel). One index vector is drawn per draw over the
    canonical (sorted patient_id) full order and applied to every partition
    and estimand. `b3-fold` is never used.
    """
    salts = list(PROTOCOL_BOOT_SALTS)
    keys = sorted(str(k) for k in per_partition)
    if keys != sorted(salts):
        raise EvalError("protocol_bootstrap_partitions",
                        {"missing": sorted(set(salts) - set(keys)),
                         "extra": sorted(set(keys) - set(salts))})
    full_sets = [set(str(p) for p in per_partition[s]["pids_full"])
                 for s in salts]
    base = full_sets[0]
    if any(fs != base for fs in full_sets):
        raise EvalError("protocol_bootstrap_full_patient_set_mismatch", {})
    canon = sorted(base)
    n_full = len(canon)
    if enforce_counts and n_full != N_PATIENTS:
        raise EvalError("protocol_bootstrap_n_full", {"observed": n_full})
    panel_sets = [set(str(p) for p in per_partition[s]["pids_panel"])
                  for s in salts]
    panel_base = panel_sets[0]
    if any(ps != panel_base for ps in panel_sets):
        raise EvalError("protocol_bootstrap_panel_set_mismatch", {})
    if not panel_base.issubset(base):
        raise EvalError("protocol_bootstrap_panel_not_subset", {})
    n_panel = len(panel_base)
    if enforce_counts and n_panel != N_BIOPSIED_PATIENTS:
        raise EvalError("protocol_bootstrap_n_panel", {"observed": n_panel})
    idx_of = {p: i for i, p in enumerate(canon)}
    panel_canon = [p for p in canon if p in panel_base]
    full_to_panel = np.full(n_full, -1, dtype=np.int64)
    for j, p in enumerate(panel_canon):
        full_to_panel[idx_of[p]] = j
    labels_full_ref = None
    labels_panel_ref = None
    scores_full = {}
    scores_ar = {}
    scores_b = {}
    scores_c = {}
    for s in salts:
        rec = per_partition[s]
        fmap = {str(p): float(sc)
                for p, sc in zip(rec["pids_full"], rec["scores_full"])}
        lmap = {str(p): int(l)
                for p, l in zip(rec["pids_full"], rec["labels_full"])}
        pmap = {str(p): float(sc)
                for p, sc in zip(rec["pids_panel"], rec["scores_ar"])}
        plmap = {str(p): int(l)
                 for p, l in zip(rec["pids_panel"], rec["labels_panel"])}
        bmap = {str(p): float(sc)
                for p, sc in zip(rec["pids_panel"], rec["scores_b"])}
        cmap = {str(p): float(sc)
                for p, sc in zip(rec["pids_panel"], rec["scores_c"])}
        if any(len(m) != n_full for m in (fmap, lmap)):
            raise EvalError("protocol_bootstrap_dup_full_pid", {"salt": s})
        if any(len(m) != n_panel for m in (pmap, plmap, bmap, cmap)):
            raise EvalError("protocol_bootstrap_dup_panel_pid", {"salt": s})
        sf = np.array([fmap[p] for p in canon], dtype=np.float64)
        lf = np.array([lmap[p] for p in canon], dtype=np.int64)
        sar = np.array([pmap[p] for p in panel_canon], dtype=np.float64)
        sb = np.array([bmap[p] for p in panel_canon], dtype=np.float64)
        sc_ = np.array([cmap[p] for p in panel_canon], dtype=np.float64)
        lp = np.array([plmap[p] for p in panel_canon], dtype=np.int64)
        for arr in (sf, sar, sb, sc_):
            if not np.all(np.isfinite(arr)):
                raise EvalError("protocol_bootstrap_non_finite", {"salt": s})
        labels_full_ref = lf if labels_full_ref is None else labels_full_ref
        labels_panel_ref = lp if labels_panel_ref is None else labels_panel_ref
        if not np.array_equal(labels_full_ref, lf):
            raise EvalError("protocol_bootstrap_full_labels_inconsistent",
                            {"salt": s})
        if not np.array_equal(labels_panel_ref, lp):
            raise EvalError("protocol_bootstrap_panel_labels_inconsistent",
                            {"salt": s})
        scores_full[s] = sf
        scores_ar[s] = sar
        scores_b[s] = sb
        scores_c[s] = sc_
    per_partition_point = {"delta_select": {}, "delta_images": {},
                           "delta_train": {}}
    for s in salts:
        a_a = auroc(labels_full_ref, scores_full[s])
        a_ar = auroc(labels_panel_ref, scores_ar[s])
        a_b = auroc(labels_panel_ref, scores_b[s])
        a_c = auroc(labels_panel_ref, scores_c[s])
        per_partition_point["delta_select"][s] = float(a_a - a_ar)
        per_partition_point["delta_images"][s] = float(a_ar - a_b)
        per_partition_point["delta_train"][s] = float(a_b - a_c)
    point = {e: float(np.mean([per_partition_point[e][s] for s in salts]))
             for e in per_partition_point}
    vals = {"delta_select": [], "delta_images": [], "delta_train": []}
    n_dropped = {"delta_select": 0, "delta_images": 0, "delta_train": 0}
    rng = np.random.default_rng(int(seed))
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n_full, size=n_full)
        yf = labels_full_ref[idx]
        full_ok = bool(yf.size > 0 and yf.min() != yf.max())
        sel = idx[full_to_panel[idx] >= 0]
        pidx = full_to_panel[sel]
        yp = labels_panel_ref[pidx]
        rest_ok = bool(yp.size > 0 and yp.min() != yp.max())
        dimg_parts = []
        dtrn_parts = []
        dsel_parts = []
        for s in salts:
            if rest_ok:
                a_ar = auroc(yp, scores_ar[s][pidx])
                a_b = auroc(yp, scores_b[s][pidx])
                a_c = auroc(yp, scores_c[s][pidx])
                dimg_parts.append(a_ar - a_b)
                dtrn_parts.append(a_b - a_c)
                if full_ok:
                    a_a = auroc(yf, scores_full[s][idx])
                    dsel_parts.append(a_a - a_ar)
        if rest_ok:
            vals["delta_images"].append(float(np.mean(dimg_parts)))
            vals["delta_train"].append(float(np.mean(dtrn_parts)))
        else:
            n_dropped["delta_images"] += 1
            n_dropped["delta_train"] += 1
        if full_ok and rest_ok:
            vals["delta_select"].append(float(np.mean(dsel_parts)))
        else:
            n_dropped["delta_select"] += 1
    estimands = {}
    for e in ("delta_select", "delta_images", "delta_train"):
        v = vals[e]
        ci = _percentile_ci(v, alpha) if len(v) else None
        estimands[e] = {
            "point": point[e],
            "ci": ci,
            "n_used": int(len(v)),
            "n_dropped": int(n_dropped[e]),
            "per_partition_point": dict(per_partition_point[e]),
        }
    out = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": str(task_id),
        "backbone": None if backbone is None else str(backbone),
        "pooling": None if pooling is None else str(pooling),
        "estimands": estimands,
        "n_draws": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
        "partition_salts": salts,
        "n_patients_full": int(n_full),
        "n_patients_restricted": int(n_panel),
        "point_definition": (
            "mean over the 10 p0-split partitions of the unresampled "
            "per-partition delta"),
        "supersedes": (
            "per-config nested/paired bootstrap is superseded; this file is "
            "the only protocol CI"),
        "draw_spec": {
            "n_draws": int(n_boot),
            "seed": int(seed),
            "rng": "numpy.random.default_rng(%d) (PCG64 default)" % int(seed),
            "draw_order": "sequential d=1..n_draws",
            "index_call": "rng.integers(0, n_patients_full, size=n_patients_full)",
            "patient_order": (
                "canonical: patient_id strings sorted ascending; the "
                "restricted subset in the same relative order"),
            "shared_index": (
                "one index vector per draw applied to every partition and "
                "every estimand; multiplicity preserved"),
            "per_draw_estimate": "mean over the 10 p0-split partitions",
            "estimand_defs": (
                "delta_select=AUROC_A_full-AUROC_A_restricted; "
                "delta_images=AUROC_A_restricted-AUROC_B; "
                "delta_train=AUROC_B-AUROC_C"),
            "drop_rule": (
                "per estimand: drop and count a draw if any AUROC it needs "
                "lacks a class in the resampled set; never substitute"),
            "auroc": (
                "existing auroc (average ranks; "
                "sklearn.metrics.roc_auc_score)"),
            "ci": "np.percentile linear at 2.5 and 97.5",
            "partitions": salts,
        },
    }
    problems = assert_aggregate_only(out)
    if problems:
        raise EvalError("protocol_bootstrap_not_aggregate_only",
                        {"problems": problems[:5]})
    return out


# --------------------------------------------------------------------------- #
# Aggregate-only guard
# --------------------------------------------------------------------------- #
def assert_aggregate_only(obj, path: str = "root", max_list: int = 100) -> list:
    problems = []

    def walk(node, where, depth):
        if depth > 14:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if str(k).lower() in FORBIDDEN_KEYS:
                    problems.append("forbidden key %r at %s" % (str(k), where))
                walk(v, where + "." + str(k), depth + 1)
        elif isinstance(node, (list, tuple)):
            if len(node) > int(max_list):
                problems.append("long list (%d) at %s" % (len(node), where))
            for i, v in enumerate(node[:int(max_list)]):
                walk(v, "%s[%d]" % (where, i), depth + 1)

    walk(obj, path, 0)
    return problems


# --------------------------------------------------------------------------- #
# Private per-patient scores (VM-private npz; never pulled)
# --------------------------------------------------------------------------- #
def write_private_scores(path, *, pids_A, labels_A, scores_A,
                         pids_panel, labels_panel, scores_a_restricted,
                         scores_b, scores_c, pins) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nA = len(pids_A)
    nP = len(pids_panel)
    if not (len(labels_A) == len(scores_A) == nA):
        raise EvalError("private_scores_length_A", {})
    if not (len(labels_panel) == len(scores_a_restricted) == len(scores_b)
            == len(scores_c) == nP):
        raise EvalError("private_scores_length_panel", {})
    pins_json = json.dumps(pins, sort_keys=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez_compressed(
            fh,
            patient_id=np.asarray([str(p) for p in pids_A], dtype=str),
            label=np.asarray(labels_A, dtype=np.int64),
            score_A=np.asarray(scores_A, dtype=np.float64),
            panel_patient_id=np.asarray([str(p) for p in pids_panel],
                                        dtype=str),
            panel_label=np.asarray(labels_panel, dtype=np.int64),
            score_A_restricted=np.asarray(scores_a_restricted,
                                          dtype=np.float64),
            score_B=np.asarray(scores_b, dtype=np.float64),
            score_C=np.asarray(scores_c, dtype=np.float64),
            pins=np.array(pins_json),
        )
    os.replace(tmp, str(path))
    return {"path_present": True, "sha256": sha256_file(path),
            "bytes": int(path.stat().st_size), "n_full": int(nA),
            "n_panel": int(nP)}


# --------------------------------------------------------------------------- #
# One config: arms A/B/C/A-restricted, bootstraps, metrics, aggregate JSON
# --------------------------------------------------------------------------- #
def config_id_of(backbone, salt, pooling) -> str:
    return "%s__%s__%s" % (str(backbone), str(salt), str(pooling))


def run_config(features, records, *, backbone="dinov2", salt=DEFAULT_SALT,
               pooling=DEFAULT_POOLING,
               metadata_sha256=None, features_sha256=None,
               protocol_sha256=None, freeze_sha256=None,
               n_boot: int = N_BOOT, seed: int = BOOT_SEED,
               alpha: float = ALPHA, workers: int = 1, deadline_ts=None,
               progress=None, enforce_pins: bool = True, expected_dim=None,
               private_scores_path=None, score_path=None,
               per_config_bootstrap: bool = True,
               task_id: str = TASK_ID,
               lambda_grid=LAMBDA_GRID, inner_seed: int = INNER_SEED,
               max_iter: int = MAX_ITER, gtol: float = GTOL,
               ftol: float = FTOL, t0=None) -> dict:
    t_start = time.time() if t0 is None else float(t0)

    def log(event, **kw):
        _safe_progress(progress, event, **kw)

    if pooling not in POOLINGS:
        raise EvalError("pooling_invalid", {"pooling": str(pooling)})
    if salt not in SALTS:
        raise EvalError("salt_not_allowed", {"salt": str(salt)})
    if not (0.0 < float(alpha) < 1.0):
        raise EvalError("alpha_invalid", {"alpha": alpha})
    if int(n_boot) < 1:
        raise EvalError("n_boot_invalid", {"n_boot": n_boot})

    prep = prepare_dataset(features, records, salt=salt,
                           expected_dim=expected_dim,
                           enforce_pins=bool(enforce_pins))
    X = prep["X"]
    y_img = prep["y"]
    pids_img = prep["pids"]
    folds_img = prep["folds"]
    bio_idx = prep["bio_idx"]
    y_bio = y_img[bio_idx]
    pids_bio = [pids_img[int(i)] for i in bio_idx]
    folds_bio = folds_img[bio_idx]
    panel_idx = prep["panel_idx"]
    summary = prep["summary"]

    if enforce_pins and prep["n_unique_img_id"] not in (None, len(records)):
        raise EvalError("alignment_not_provable", {})
    log("inputs_ready", n_images=int(X.shape[0]),
        n_patients=int(summary["n_patients"]),
        n_biopsied_images=int(bio_idx.size),
        n_biopsied_patients=int(summary["n_biopsied_patients"]),
        n_images_A_restricted=int(panel_idx.size),
        patients_crossing_outer_folds=int(
            summary["patients_crossing_outer_folds"]),
        pooling=str(pooling), salt=str(salt))

    loops = {
        "A": {"X": X, "y": y_img, "pids": pids_img, "folds": folds_img},
        "C": {"X": X[bio_idx], "y": y_bio, "pids": pids_bio,
              "folds": folds_bio},
    }
    outer = run_outer_loops(
        loops, pooling=str(pooling), workers=int(workers),
        deadline_ts=deadline_ts, progress=progress,
        lambda_grid=lambda_grid, inner_seed=int(inner_seed),
        max_iter=int(max_iter), gtol=float(gtol), ftol=float(ftol))
    A_prob = outer["A"]["image_prob"]
    C_prob = outer["C"]["image_prob"]

    pids_A, scores_A, labels_A = patient_aggregate(
        pids_img, y_img, A_prob, pooling=pooling)
    pids_B, scores_B, labels_B = patient_aggregate(
        pids_bio, y_bio, A_prob[bio_idx], pooling=pooling)
    pids_C, scores_C, labels_C = patient_aggregate(
        pids_bio, y_bio, C_prob, pooling=pooling)
    pids_AR, scores_AR, labels_AR = patient_aggregate(
        [pids_img[int(i)] for i in panel_idx], y_img[panel_idx],
        A_prob[panel_idx], pooling=pooling)

    if not (pids_B == pids_C == pids_AR):
        raise EvalError("common_patient_panel_mismatch",
                        {"n_B": len(pids_B), "n_C": len(pids_C),
                         "n_A_restricted": len(pids_AR)})
    if not (np.array_equal(labels_B, labels_C)
            and np.array_equal(labels_B, labels_AR)):
        raise EvalError("biopsied_patient_label_mismatch", {})
    label_A_map = {str(p): int(l) for p, l in zip(pids_A, labels_A)}
    n_label_changes = int(sum(
        int(l) != label_A_map[str(p)] for p, l in zip(pids_B, labels_B)))

    counts = {
        "A": _arm_counts(pids_A, labels_A, len(y_img)),
        "B": _arm_counts(pids_B, labels_B, int(bio_idx.size)),
        "C": _arm_counts(pids_C, labels_C, int(bio_idx.size)),
        "A_restricted": _arm_counts(pids_AR, labels_AR, int(panel_idx.size)),
    }
    if enforce_pins:
        failures = []
        for arm_name, want in EXPECTED_ARM_COUNTS.items():
            for k, v in want.items():
                if int(counts[arm_name].get(k, -1)) != int(v):
                    failures.append(arm_name + "." + k)
        if failures:
            raise EvalError("arm_counts_mismatch",
                            {"failures": failures, "observed": counts})
    log("arms_aggregated", counts=counts, n_label_changes=int(n_label_changes))

    auroc_A = auroc(labels_A, scores_A)
    auroc_B = auroc(labels_B, scores_B)
    auroc_C = auroc(labels_C, scores_C)
    auroc_AR = auroc(labels_AR, scores_AR)
    primary_point = float(auroc_A - auroc_AR)
    delta_images_point = float(auroc_AR - auroc_B)
    delta_train_point = float(auroc_B - auroc_C)

    # Fix (b): the per-config nested/paired bootstrap is superseded by the
    # protocol bootstrap (10 p0-split partitions). Fix1 runs set
    # per_config_bootstrap=False to skip it, and every CI field is tagged
    # superseded_not_protocol_ci.
    have_boot = bool(per_config_bootstrap) and int(n_boot) > 0
    log("bootstrap_start", n_boot=int(n_boot), seed=int(seed),
        per_config_bootstrap=bool(per_config_bootstrap),
        skipped=not have_boot)
    if have_boot:
        nested = nested_bootstrap_select(
            labels_A, scores_A, pids_A, labels_AR, scores_AR, pids_AR,
            n_boot=int(n_boot), seed=int(seed), alpha=float(alpha))
        panel = paired_panel_bootstrap(
            labels_AR,
            {"A_restricted": scores_AR, "B": scores_B, "C": scores_C},
            pids_AR, n_boot=int(n_boot), seed=int(seed), alpha=float(alpha))
        if abs(primary_point - float(nested["delta_select"]["point"])) > 1e-12:
            raise EvalError("primary_point_mismatch", {})
        stat_A = nested["arm_full"]
        stat_AR = panel["arms"]["A_restricted"]
        stat_B = panel["arms"]["B"]
        stat_C = panel["arms"]["C"]
        stat_dsel = nested["delta_select"]
        stat_dimg = panel["deltas"]["delta_images"]
        stat_dtrn = panel["deltas"]["delta_train"]
    else:
        nested = None
        panel = None
        stat_A = {"point": auroc_A, "ci": None, "n_valid_boot": 0}
        stat_AR = {"point": auroc_AR, "ci": None, "n_valid_boot": 0}
        stat_B = {"point": auroc_B, "ci": None, "n_valid_boot": 0}
        stat_C = {"point": auroc_C, "ci": None, "n_valid_boot": 0}
        stat_dsel = {"point": primary_point, "ci": None, "n_valid_boot": 0}
        stat_dimg = {"point": delta_images_point, "ci": None,
                     "n_valid_boot": 0}
        stat_dtrn = {"point": delta_train_point, "ci": None,
                     "n_valid_boot": 0}

    decomp_a_minus_b = float(auroc_A - auroc_B)
    decomp_sum = float(primary_point + delta_images_point)
    decomp_err = abs(decomp_a_minus_b - decomp_sum)
    if decomp_err > DECOMPOSITION_TOL:
        raise EvalError("decomposition_mismatch",
                        {"abs_error": decomp_err, "tolerance":
                         DECOMPOSITION_TOL})

    thresholds = compute_thresholds(
        outer["A"]["inner_oof_by_fold"], outer["C"]["inner_oof_by_fold"],
        pids_img, y_img, folds_img, bio_idx, pids_bio, y_bio, folds_bio,
        pooling=str(pooling), target_specificity=TARGET_SPECIFICITY)

    def _operating(arm_name, arm_pids, arm_labels, arm_scores):
        return evaluate_operating_point(
            arm_labels, arm_scores, arm_pids, thresholds[arm_name], salt,
            target_specificity=TARGET_SPECIFICITY)

    operating = {
        "A": _operating("A", pids_A, labels_A, scores_A),
        "B": _operating("B", pids_B, labels_B, scores_B),
        "C": _operating("C", pids_C, labels_C, scores_C),
        "A_restricted": _operating("A_restricted", pids_AR, labels_AR,
                                   scores_AR),
    }

    A_lambdas = outer["A"]["lambda_by_fold"]
    A_edge = int(outer["A"]["edge_lambda_warnings"])
    C_lambdas = outer["C"]["lambda_by_fold"]
    C_edge = int(outer["C"]["edge_lambda_warnings"])

    def _arm_entry(arm_name, count, scores, labels, ci_stat, ci_source,
                   lambdas, edge, uses_a_fitted):
        n_pos = int(np.sum(labels == 1))
        n_tot = int(len(labels))
        prevalence = float(n_pos) / float(n_tot) if n_tot else None
        return {
            "auroc": float(ci_stat["point"]),
            "ci": [float(v) for v in ci_stat["ci"]] if ci_stat["ci"] else None,
            "n_valid_boot": int(ci_stat["n_valid_boot"]),
            "ci_source": str(ci_source),
            "auprc": float(average_precision(labels, scores)),
            "prevalence": prevalence,
            "auprc_prevalence_baseline": prevalence,
            "n_positive_patients": n_pos,
            "n_negative_patients": int(n_tot - n_pos),
            "n_patients": int(count["n_patients"]),
            "n_images": int(count["n_images"]),
            "sensitivity_at_spec_0_90": operating[arm_name],
            "calibration": calibration_intercept_slope(
                labels, scores, max_iter=int(max_iter), gtol=float(gtol),
                ftol=float(ftol)),
            "lambda_by_fold": [dict(e) for e in lambdas],
            "edge_lambda_warnings": int(edge),
            "uses_A_fitted_models": bool(uses_a_fitted),
        }

    arms = {
        "A": _arm_entry("A", counts["A"], scores_A, labels_A,
                        stat_A,
                        "nested_full_cohort_bootstrap (superseded)", A_lambdas,
                        A_edge, False),
        "B": _arm_entry("B", counts["B"], scores_B, labels_B,
                        stat_B, "paired_783_panel_bootstrap (superseded)",
                        A_lambdas, A_edge, True),
        "C": _arm_entry("C", counts["C"], scores_C, labels_C,
                        stat_C, "paired_783_panel_bootstrap (superseded)",
                        C_lambdas, C_edge, False),
        "A_restricted": _arm_entry("A_restricted", counts["A_restricted"],
                                   scores_AR, labels_AR,
                                   stat_AR,
                                   "paired_783_panel_bootstrap (superseded)",
                                   A_lambdas, A_edge, True),
    }
    for arm_name, target_auroc in (("A", auroc_A), ("B", auroc_B),
                                   ("C", auroc_C),
                                   ("A_restricted", auroc_AR)):
        if abs(float(arms[arm_name]["auroc"]) - float(target_auroc)) > 1e-12:
            raise EvalError("arm_auroc_point_mismatch", {"arm": arm_name})

    # Fix (c): mechanism outputs + identity assertion on A scores.
    neg_diag = negative_diagnosis_map(records)
    mechanism = mechanism_analysis(
        pids_A, labels_A, scores_A, set(pids_AR), neg_diag)
    if mechanism["identity_applicable"]:
        ident = assert_mechanism_identity(
            primary_point, mechanism["auc_pos_vs_removed_neg"],
            mechanism["auc_pos_vs_retained_neg"],
            mechanism["n_removed_negatives"],
            mechanism["n_total_negatives"])
        mechanism["identity_residual"] = ident["residual"]
        mechanism["identity_estimate"] = ident["estimate"]
    log("mechanism_done", applicable=bool(mechanism["identity_applicable"]),
        residual=mechanism["identity_residual"],
        auc_removed=mechanism["auc_pos_vs_removed_neg"],
        auc_retained=mechanism["auc_pos_vs_retained_neg"])

    # Fix (d): label-free per-config per-patient OOF score file (VM output).
    score_info = None
    if score_path is not None:
        score_rows = build_score_rows(
            backbone, salt, pooling, pids_A, scores_A, pids_AR, scores_AR,
            scores_B, scores_C)
        score_info = write_scores_csv_gz(score_path, score_rows)
        verify_score_file(
            score_path,
            expected_counts={"A": len(pids_A), "A_restricted": len(pids_AR),
                             "B": len(pids_B), "C": len(pids_C)},
            expected_backbone=str(backbone), expected_pooling=str(pooling),
            expected_salt=str(salt))
        log("score_file_written", n_rows=int(score_info["n_rows"]),
            sha256=score_info["sha256"])

    d_img = stat_dimg
    d_trn = stat_dtrn
    cid = config_id_of(backbone, salt, pooling)
    elapsed = round(float(time.time() - t_start), 2)

    result = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": str(task_id),
        "config_id": cid,
        "backbone": str(backbone),
        "salt": str(salt),
        "pooling": str(pooling),
        "n_boot": int(n_boot),
        "per_config_bootstrap": bool(per_config_bootstrap),
        "seed": int(seed),
        "alpha": float(alpha),
        "protocol_sha256": protocol_sha256,
        "freeze_sha256": freeze_sha256,
        "metadata_sha256": metadata_sha256,
        "features_sha256": features_sha256,
        "feature_dim": int(X.shape[1]),
        "arm_counts": counts,
        "arms": arms,
        "mechanism": mechanism,
        "primary_delta_select": {
            "point": primary_point,
            "ci": [float(v) for v in stat_dsel["ci"]]
            if stat_dsel["ci"] else None,
            "n_valid_boot": int(stat_dsel["n_valid_boot"]),
            "superseded_not_protocol_ci": True,
            "protocol_ci_source": (
                "protocol_bootstrap__<backbone>__<pooling>.json"),
        },
        "secondary_deltas": {
            "delta_images": {
                "point": delta_images_point,
                "ci": [float(v) for v in d_img["ci"]] if d_img["ci"] else None,
                "n_valid_boot": int(d_img["n_valid_boot"]),
                "superseded_not_protocol_ci": True,
            },
            "delta_train": {
                "point": delta_train_point,
                "ci": [float(v) for v in d_trn["ci"]] if d_trn["ci"] else None,
                "n_valid_boot": int(d_trn["n_valid_boot"]),
                "superseded_not_protocol_ci": True,
            },
            "decomposition": {
                "A_minus_B": decomp_a_minus_b,
                "delta_select_plus_delta_images": decomp_sum,
                "abs_error": float(decomp_err),
                "tolerance": float(DECOMPOSITION_TOL),
                "within_tolerance": bool(decomp_err <= DECOMPOSITION_TOL),
            },
        },
        "n_valid_boot": int(stat_dsel["n_valid_boot"]),
        "n_valid_boot_panel": (int(panel["n_valid_boot"]) if have_boot else 0),
        "data": {
            "n_images": int(summary["n_images"]),
            "n_patients": int(summary["n_patients"]),
            "n_positive_patients": int(summary["n_positive_patients"]),
            "n_negative_patients": int(summary["n_negative_patients"]),
            "n_biopsied_images": int(summary["n_biopsied_images"]),
            "n_biopsied_patients": int(summary["n_biopsied_patients"]),
            "n_images_A_restricted": int(summary["n_images_A_restricted"]),
            "patients_crossing_outer_folds": int(
                summary["patients_crossing_outer_folds"]),
            "fold_sizes": [int(v) for v in summary["fold_sizes"]],
            "fold_sizes_biopsied": [int(v) for v in
                                    summary["fold_sizes_biopsied"]],
            "n_patient_label_changes_vs_all_images": n_label_changes,
        },
        "method": {
            "unit": "patient",
            "image_positive_rule": "diagnostic in {BCC,SCC,MEL}",
            "patient_positive_rule": "any included image positive",
            "patient_score_rule": (
                "max image probability among the arm's included images"
                if pooling == "max" else
                "mean image probability among the arm's included images"),
            "pooling": str(pooling),
            "outer_fold_rule": (
                "int(sha256('%s|'+patient_id).hexdigest(), 16) %% 5"
                % str(salt)),
            "n_folds": N_FOLDS,
            "inner_folds_max": INNER_FOLDS,
            "inner_fold_seed": int(inner_seed),
            "inner_fold_rule": (
                "patient-grouped stratified, k=max(2,min(4,min(n_pos,n_neg))); "
                "within class order sha256('1:'+patient_id), round-robin to "
                "least-loaded fold"),
            "lambda_grid": [float(x) for x in lambda_grid],
            "lambda_selection": (
                "per outer fold inner-CV mean validation patient AUROC under "
                "the config pooling; argmax, first on ties; edge flag at "
                "index 0 or 10"),
            "standardisation": (
                "per fit on training rows; mu=mean; sd=std (ddof=0), "
                "1 where sd < 1e-8"),
            "fit": ("L2 logistic regression, unpenalised intercept, "
                    "mean(log(1+exp(z)) - y*z) + 0.5*lambda*||w||^2, "
                    "L-BFGS-B maxiter=%d gtol=%g ftol=%g"
                    % (int(max_iter), float(gtol), float(ftol))),
            "arms": {
                "A": "train all images, evaluate all images, all patients",
                "B": ("A's fitted models, biopsied images only, the 783 "
                      "biopsied-image patients"),
                "C": ("refit on biopsied images only, evaluated on biopsied "
                      "images of the 783 patients"),
                "A_restricted": ("A's fitted models, all images of the 783 "
                                 "biopsied-image patients"),
            },
            "primary_delta_select_bootstrap": {
                "cluster": "patient",
                "scheme": ("nested: draw the full cohort with replacement "
                           "(multiplicity preserved); A term over all drawn "
                           "copies, A-restricted term over drawn copies "
                           "belonging to the 783-patient panel; both terms "
                           "on the same draw"),
                "n_boot": int(n_boot),
                "seed": int(seed),
                "alpha": float(alpha),
                "ci": "np.percentile linear at alpha/2 and 1-alpha/2",
                "one_class_rule": ("draw dropped when the full draw or the "
                                   "restricted draw lacks a class"),
            },
            "secondary_bootstrap": {
                "cluster": "patient",
                "scheme": ("paired same-draw bootstrap on the 783-patient "
                           "panel; A_restricted, B and C on the same draw"),
                "n_boot": int(n_boot),
                "seed": int(seed),
                "alpha": float(alpha),
            },
            "auroc": ("sklearn.metrics.roc_auc_score on pooled OOF patient "
                      "scores; 0.5 for one class"),
            "auprc": ("sklearn.metrics.average_precision_score on pooled OOF "
                      "patient scores; prevalence stated as baseline"),
            "sensitivity": (
                "target specificity 0.90 fixed in code; threshold per outer "
                "fold = 90th percentile (np.percentile linear) of negative "
                "training-fold patients' inner-CV out-of-fold patient scores "
                "within the same arm and pooling; predict positive iff "
                "score >= threshold; pooled OOF sensitivity and achieved "
                "specificity reported"),
            "calibration": (
                "logistic regression of patient label on "
                "logit(clip(score, 1e-6, 1-1e-6)); slope primary, "
                "intercept descriptive"),
            "protocol_ci": (
                "the only protocol CI is protocol_bootstrap over the 10 "
                "p0-split partitions (seed 20261220, 5000 draws); the "
                "per-config nested/paired bootstrap is superseded and tagged "
                "superseded_not_protocol_ci"),
            "decomposition": ("A - B = Delta_select + Delta_images checked to "
                              "float tolerance %g" % DECOMPOSITION_TOL),
            "freeze_gate": ("real-data runs require paper0/FREEZE.txt whose "
                            "recorded sha256 equals sha256(PROTOCOL.md at run "
                            "time); verified before kernel emit"),
            "ci_sources": {
                "A": "nested full-cohort bootstrap",
                "B": "paired 783-patient panel bootstrap",
                "C": "paired 783-patient panel bootstrap",
                "A_restricted": "paired 783-patient panel bootstrap",
            },
        },
        "elapsed_s": elapsed,
        "status": "OK",
    }
    problems = assert_aggregate_only(result)
    if problems:
        raise EvalError("result_not_aggregate_only", {"problems": problems[:5]})

    if private_scores_path is not None:
        pins = {
            "config_id": cid,
            "backbone": str(backbone),
            "salt": str(salt),
            "pooling": str(pooling),
            "protocol_sha256": protocol_sha256,
            "freeze_sha256": freeze_sha256,
            "metadata_sha256": metadata_sha256,
            "features_sha256": features_sha256,
            "n_boot": int(n_boot),
            "seed": int(seed),
            "alpha": float(alpha),
            "banner": BANNER,
            "stamp": STAMP,
        }
        write_private_scores(
            private_scores_path, pids_A=pids_A, labels_A=labels_A,
            scores_A=scores_A, pids_panel=pids_AR, labels_panel=labels_AR,
            scores_a_restricted=scores_AR, scores_b=scores_B,
            scores_c=scores_C, pins=pins)
    log("config_done", config_id=cid, elapsed_s=elapsed,
        auroc_A=float(arms["A"]["auroc"]), auroc_B=float(arms["B"]["auroc"]),
        auroc_C=float(arms["C"]["auroc"]),
        auroc_A_restricted=float(arms["A_restricted"]["auroc"]),
        delta_select=primary_point,
        n_valid_boot=int(stat_dsel["n_valid_boot"]))
    return result
