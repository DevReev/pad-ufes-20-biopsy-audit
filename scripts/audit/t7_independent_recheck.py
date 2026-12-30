#!/usr/bin/env python3
"""t7_independent_recheck.py -- independent recheck of the four cx-11 arms (fresh code).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Written fresh from paper0/PROTOCOL.md section 3 and the cx-11 report section 1.
No prior evaluation module is imported or executed; numpy, scipy and sklearn
only.  Refits arms A, B, C and A-restricted on identical patient folds from
metadata.csv and the clean feature checkpoint, recomputes patient AUROC,
95% patient-clustered bootstrap CIs (2,000 draws, seed 0) and paired deltas,
and writes an aggregate-only result JSON.  A Mac-side comparison step checks
the result against the recorded cx-11 result JSON (tolerance 0.001 on AUROC).

Commands (Mac, from medcv/):
    python t7_independent_recheck.py --dry-run --out runs/paper0/audit/t7 \
        --kernel-slug <idle-private-cpu-slug>
    python t7_independent_recheck.py --emit --out runs/paper0/audit/t7/kernel \
        --kernel-slug <idle-private-cpu-slug>
    python t7_independent_recheck.py --finalize --pulled <pulled.json> \
        --out runs/paper0/audit/t7/out/p0t7_result.json \
        --kernel-slug <slug> --kernel-version <N>
    python t7_independent_recheck.py --compare \
        --fresh runs/paper0/audit/t7/out/p0t7_result.json \
        --reference runs/sandbox/cx-11/out/out/cx11_result.json \
        --out runs/paper0/audit/t7/comparison.json
    python t7_independent_recheck.py --token-scan --paths <paths...> \
        --out runs/paper0/audit/t7/token_scan.json
"""
from __future__ import annotations

import os

# Single-thread BLAS inside each worker process (set before numpy import).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import ast
import base64
import csv
import hashlib
import io
import json
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-audit-t7"
EXPERIMENT = "p0-audit-t7 independent recheck of the four cx-11 arms (fresh code)"

USER = "p0author"
KERNEL_SLUG_DEFAULT = "vi-verdict-bed1-diag"
MIRROR_DATASET_REF = USER + "/wed4-b3-pad20-mirror"
FEATURE_KERNEL_REF = USER + "/wed4-b3-eval"
SESSION_TIMEOUT_S = 1800

METADATA_BYTES = 316209
METADATA_SHA256 = (
    "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
)
CHECKPOINT_BYTES = 13274198
CHECKPOINT_SHA256 = (
    "cc043d78eb651729090de63e52a1074d996620fa513e1035838f6d1ee215383c"
)
REFERENCE_REL = "runs/sandbox/cx-11/out/out/cx11_result.json"
REFERENCE_SHA256 = (
    "154bfafca32215a5659c7a2026e41699dbbb0dc9866dfeac115bedbd9b7806e8"
)
TOLERANCE_AUROC = 0.001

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
LAMBDA_GRID = tuple(10.0 ** k for k in range(-6, 5))  # 1e-6 .. 1e4 (11 values)
N_BOOT = 2000
BOOT_SEED = 0
ALPHA = 0.05
MAX_ITER = 500
GTOL = 1e-6
FTOL = 1e-12
SD_FLOOR = 1e-8
MAX_UNIT_S = 756.0  # 0.21 CPU-h in-kernel wall cap

EXPECTED_FROZEN_COUNTS = {
    "n_images": N_IMAGES,
    "n_patients": N_PATIENTS,
    "n_positive_patients": N_POSITIVE_PATIENTS,
    "n_negative_patients": N_NEGATIVE_PATIENTS,
    "n_biopsied_images": N_BIOPSIED_IMAGES,
    "n_biopsied_patients": N_BIOPSIED_PATIENTS,
    "n_biopsied_positive_patients": N_BIOPSIED_POSITIVE_PATIENTS,
    "n_biopsied_negative_patients": N_BIOPSIED_NEGATIVE_PATIENTS,
    "fold_sizes": [462, 434, 400, 501, 501],
    "fold_sizes_biopsied": [281, 270, 223, 281, 287],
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
    "instance_id", "score_rows", "oof_rows", "patient_clusters",
}

TOKEN_PATTERNS = {
    "hf_prefix": re.compile(r"hf_[A-Za-z0-9]{16,}"),
    "kgat_prefix": re.compile(r"KGAT_[A-Za-z0-9_\-]{10,}"),
    "sk_prefix": re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    "ghp_prefix": re.compile(r"\bghp_[A-Za-z0-9]{16,}"),
    "pem_header": re.compile(r"-----BEGIN [A-Z ]+-----"),
    "bearer_header": re.compile(r"(?i)Bearer\s+[A-Za-z0-9\-_\.]{16,}"),
    "hex40": re.compile(r"\b[0-9a-fA-F]{40}\b"),
    "token_assignment_literal_only": re.compile(
        r"(?i)(?:KAGGLE_API_TOKEN|KAGGLE_KEY|KAGGLE_USER_SECRETS_TOKEN|"
        r"KAGGLE_API_V1_TOKEN|HF_TOKEN|WANDB_API_KEY)\s*=\s*[\"'](?!\$[\(\{])"
        r"([^\"']{8,})[\"']"),
}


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


# --------------------------------------------------------------------------- #
# Data loading (fresh parsers; strict pins)
# --------------------------------------------------------------------------- #
def parse_metadata(csv_text: str) -> dict:
    """Parse PAD metadata.csv rows into records and aggregate counts (no ids out)."""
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


def load_checkpoint(path, *, expected_bytes=CHECKPOINT_BYTES,
                    expected_sha256=CHECKPOINT_SHA256, expected_n=N_IMAGES,
                    expected_dim=FEATURE_DIM):
    """Load clean_embed from the npz checkpoint; verify pins/shape/finiteness."""
    if not os.path.isfile(path):
        raise EvalError("checkpoint_missing", {"path_present": False})
    size = int(os.path.getsize(path))
    sha = sha256_file(path)
    if expected_bytes is not None and size != int(expected_bytes):
        raise EvalError("checkpoint_bytes_mismatch", {"observed": size})
    if expected_sha256 is not None and sha != expected_sha256:
        raise EvalError("checkpoint_sha256_mismatch", {"observed": sha})
    with np.load(path, allow_pickle=False) as z:
        keys = sorted(str(k) for k in z.files)
        if "clean_embed" not in z.files or "n_done" not in z.files:
            raise EvalError("checkpoint_keys_missing", {"keys": keys})
        n_done = int(np.asarray(z["n_done"]).ravel()[0])
        clean = np.asarray(z["clean_embed"], dtype=np.float64)
    if n_done != int(expected_n):
        raise EvalError("checkpoint_n_done_mismatch", {"observed": n_done})
    if clean.shape != (int(expected_n), int(expected_dim)):
        raise EvalError("checkpoint_clean_shape",
                        {"shape": [int(x) for x in clean.shape]})
    if not np.all(np.isfinite(clean)):
        raise EvalError("checkpoint_clean_non_finite", {})
    info = {
        "bytes": size,
        "sha256": sha,
        "n_done": n_done,
        "clean_embed_shape": [int(x) for x in clean.shape],
        "keys": keys,
    }
    return clean, info


def prepare_dataset(features, records, *, expected_n=N_IMAGES,
                    expected_dim=FEATURE_DIM, enforce_frozen=True):
    """Align features to metadata rows; verify counts, ids, labels, folds."""
    X = np.asarray(features, dtype=np.float64)
    n = len(records)
    if X.shape != (n, int(expected_dim)):
        raise EvalError("features_records_shape",
                        {"shape": [int(x) for x in X.shape], "n": int(n)})
    if not np.all(np.isfinite(X)):
        raise EvalError("non_finite_features", {})
    img_ids = [str(r["img_id"]) for r in records]
    n_unique_img = len(set(img_ids))
    if n_unique_img != n:
        raise EvalError("duplicate_img_id", {"n_rows": int(n),
                                             "n_unique": int(n_unique_img)})
    pids = [str(r["patient_id"]) for r in records]
    y = np.array([int(r["label"]) for r in records], dtype=np.int64)
    if not set(int(v) for v in y).issubset({0, 1}):
        raise EvalError("image_label_not_binary", {})
    bio = np.array([int(r["biopsied"]) for r in records], dtype=np.int64)
    if not set(int(v) for v in bio).issubset({0, 1}):
        raise EvalError("biopsied_not_binary", {})
    folds = np.array([fold_of_patient(p) for p in pids], dtype=np.int64)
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
    summary = {
        "n_images": int(n),
        "n_patients": n_pat,
        "n_positive_patients": n_pos,
        "n_negative_patients": int(n_pat - n_pos),
        "n_biopsied_images": int(bio_idx.size),
        "n_biopsied_patients": int(len(bio_patients)),
        "n_biopsied_positive_patients": bio_pos,
        "n_biopsied_negative_patients": int(len(bio_patients) - bio_pos),
        "patients_crossing_outer_folds": crossing,
        "fold_sizes": [int((folds == f).sum()) for f in range(N_FOLDS)],
        "fold_sizes_biopsied": [int((folds[bio_idx] == f).sum())
                                for f in range(N_FOLDS)],
    }
    if enforce_frozen:
        if int(n) != int(expected_n):
            raise EvalError("n_images_mismatch", {"observed": int(n)})
        failures = []
        for k, v in EXPECTED_FROZEN_COUNTS.items():
            if summary.get(k) != v:
                failures.append(k)
        if failures:
            raise EvalError("frozen_counts_mismatch",
                            {"failures": failures, "observed": summary})
    return {
        "X": X,
        "y": y,
        "pids": pids,
        "folds": folds,
        "bio_idx": bio_idx,
        "pids_bio": pids_bio,
        "summary": summary,
        "n_unique_img_id": int(n_unique_img),
    }


# --------------------------------------------------------------------------- #
# Folds, model, aggregation, AUROC
# --------------------------------------------------------------------------- #
def fold_of_patient(patient_id) -> int:
    digest = hashlib.sha256(
        ("b3-fold|" + str(patient_id)).encode("utf-8")).hexdigest()
    return int(digest, 16) % N_FOLDS


def assign_inner_folds(patient_ids, patient_labels, n_folds: int,
                       seed: int = INNER_SEED) -> dict:
    """Stratified inner patient folds: sort each class by sha256('seed:pid')."""
    labels = {}
    for pid, lab in zip(patient_ids, patient_labels):
        pid = str(pid)
        lab = int(lab)
        if pid in labels and labels[pid] != lab:
            raise EvalError("patient_label_inconsistent", {})
        labels[pid] = lab
    if n_folds < 2:
        raise EvalError("n_folds_invalid", {"n_folds": int(n_folds)})
    uniq = sorted(labels)
    if len(uniq) < n_folds:
        raise EvalError("too_few_patients", {"n_patients": len(uniq),
                                             "n_folds": int(n_folds)})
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
    """Mean log-loss + 0.5*lam*||w||^2 and its gradient (bias unpenalised)."""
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
    """Fit L2 logistic regression (unpenalised intercept) with L-BFGS-B."""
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
    """Standardise on training rows: mu = mean, sd = std; sd = 1 where sd < 1e-8."""
    X_train = np.asarray(X_train, dtype=np.float64)
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd = np.where(sd < SD_FLOOR, 1.0, sd)
    Z_train = (X_train - mu) / sd
    Z_eval = (np.asarray(X_eval, dtype=np.float64) - mu) / sd
    return Z_train, Z_eval


def fit_predict_proba(X_train, y_train, X_eval, lam):
    """Standardise on train rows, fit L2 logistic, return P(y=1) for X_eval."""
    Z_train, Z_eval = standardise_train_eval(X_train, X_eval)
    w, b = fit_l2_logistic(Z_train, y_train, lam)
    return sigmoid(Z_eval @ w + b)


def auroc(y, score) -> float:
    """Patient AUROC via sklearn.metrics.roc_auc_score; 0.5 for one class."""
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


def patient_aggregate_max(patient_ids, image_labels, image_scores):
    """Patient score = max image score; patient label = any positive image."""
    scores, labels, order = {}, {}, []
    for pid, y, s in zip(patient_ids, image_labels, image_scores):
        pid = str(pid)
        if pid not in scores:
            scores[pid] = -np.inf
            labels[pid] = 0
            order.append(pid)
        scores[pid] = max(scores[pid], float(s))
        labels[pid] = max(labels[pid], int(y))
    pids = sorted(set(order))
    sc = np.array([float(scores[p]) for p in pids], dtype=np.float64)
    lab = np.array([int(labels[p]) for p in pids], dtype=np.int64)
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
# Inner CV and lambda selection (max pooling per patient)
# --------------------------------------------------------------------------- #
def inner_max_auroc(X_train, y_train, pids_train, inner_folds_map,
                    lam: float) -> float:
    """Mean inner-VAL patient AUROC (patient score = max image probability)."""
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int64)
    pids = [str(p) for p in pids_train]
    fmap = np.array([int(inner_folds_map[p]) for p in pids], dtype=np.int64)
    fold_aurocs = []
    for f in sorted(set(int(v) for v in fmap)):
        tr = fmap != f
        va = ~tr
        if not tr.any() or not va.any():
            continue
        ytr = y_train[tr]
        if len(set(int(v) for v in ytr)) < 2:
            continue
        prob = fit_predict_proba(X_train[tr], ytr, X_train[va], float(lam))
        pids_va = [pids[int(i)] for i in np.flatnonzero(va)]
        _, sc, yl = patient_aggregate_max(pids_va, y_train[va], prob)
        fold_aurocs.append(auroc(yl, sc))
    if not fold_aurocs:
        raise EvalError("inner_cv_no_valid_fold", {"lambda": float(lam)})
    return float(np.mean(fold_aurocs))


def select_lambda_from_scores(scores, fold: int, lambda_grid=LAMBDA_GRID,
                              n_train_images=None, n_val_images=None) -> dict:
    """Argmax over the grid (first on ties); edge warning at index 0 or last."""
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
                             inner_seed: int = INNER_SEED,
                             n_inner: int = INNER_FOLDS) -> dict:
    """Per outer fold: train/val indices and stratified inner patient folds."""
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
        n_pos = int(sum(1 for v in plabel.values() if v == 1))
        n_neg = int(len(uniq) - n_pos)
        k = int(min(n_inner, n_pos, n_neg)) if (n_pos and n_neg) \
            else int(min(n_inner, len(uniq)))
        k = max(2, k)
        if len(uniq) < k:
            raise EvalError("too_few_patients_inner",
                            {"fold": int(f), "n_patients": len(uniq), "k": k})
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


# --------------------------------------------------------------------------- #
# Parallel inner-CV driver (processes; fork shares read-only arrays)
# --------------------------------------------------------------------------- #
_WORKER_STATE = {}


def _inner_cv_lambda(X, y, pids, outer, lam: float) -> float:
    tr_idx = outer["tr_idx"]
    Xtr = X[tr_idx]
    ytr = y[tr_idx]
    pids_tr = [pids[int(i)] for i in tr_idx]
    return inner_max_auroc(Xtr, ytr, pids_tr, outer["inner"], float(lam))


def _worker_inner_task(task):
    """One (loop, outer fold, lambda index) inner-CV task (module-level for pickling)."""
    loop_name, f, li, lam = task
    st = _WORKER_STATE[loop_name]
    t0 = time.time()
    deadline = st.get("deadline_ts")
    if deadline is not None and time.time() > float(deadline):
        return {"loop": loop_name, "fold": int(f), "lambda_index": int(li),
                "status": "error", "code": "wall_clock_guard", "detail": None,
                "dt": 0.0}
    try:
        outer = st["outer"][int(f)]
        score = _inner_cv_lambda(st["X"], st["y"], st["pids"], outer,
                                 float(lam))
        return {"loop": loop_name, "fold": int(f), "lambda_index": int(li),
                "status": "ok", "score": float(score),
                "dt": float(time.time() - t0)}
    except EvalError as exc:
        return {"loop": loop_name, "fold": int(f), "lambda_index": int(li),
                "status": "error", "code": exc.code, "detail": exc.detail,
                "dt": float(time.time() - t0)}


def _cap_projection(rec, tasks, workers, max_unit_s) -> dict:
    name = rec["loop"]
    f = int(rec["fold"])
    k = int(_WORKER_STATE[name]["outer"][f]["k"])
    total_fits = 0
    for (nm, ff, li, lam) in tasks:
        total_fits += int(_WORKER_STATE[nm]["outer"][int(ff)]["k"])
    per_fit = float(rec["dt"]) / max(1, k)
    projected = per_fit * float(total_fits) / max(1, int(workers)) * 1.10
    return {
        "first_task": {"loop": name, "fold": f,
                       "lambda_index": int(rec["lambda_index"]),
                       "seconds": round(float(rec["dt"]), 4), "fits": k},
        "per_fit_s": round(per_fit, 4),
        "total_inner_fits": int(total_fits),
        "workers": int(workers),
        "projected_total_s": round(float(projected), 2),
        "cap_s": float(max_unit_s),
        "would_exceed": bool(projected > float(max_unit_s)),
    }


def _run_inner_tasks(tasks, *, workers, deadline_ts, max_unit_s, progress):
    """Run all inner-CV tasks; stop early if the first measurement projects over cap."""
    total_fits = 0
    for (nm, ff, li, lam) in tasks:
        total_fits += int(_WORKER_STATE[nm]["outer"][int(ff)]["k"])
    results = []
    projection = None
    if int(workers) <= 1 or len(tasks) <= 1:
        for i, task in enumerate(tasks):
            if deadline_ts is not None and time.time() > float(deadline_ts):
                raise EvalError("wall_clock_guard", {"task_index": int(i)})
            rec = _worker_inner_task(task)
            if rec["status"] == "error":
                raise EvalError(rec.get("code") or "worker_error",
                                rec.get("detail"))
            results.append(rec)
            if projection is None and rec["dt"] > 0:
                projection = _cap_projection(rec, tasks, workers, max_unit_s)
                if progress is not None:
                    progress("cap_projection", **projection)
                if projection["would_exceed"]:
                    raise EvalError("projected_over_cap", projection)
        return results, projection

    import concurrent.futures
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    ex = concurrent.futures.ProcessPoolExecutor(max_workers=int(workers),
                                                mp_context=ctx)
    try:
        futs = {ex.submit(_worker_inner_task, t): t for t in tasks}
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
            if projection is None and rec["dt"] > 0:
                projection = _cap_projection(rec, tasks, workers, max_unit_s)
                if progress is not None:
                    progress("cap_projection", **projection)
                if projection["would_exceed"]:
                    for other in futs:
                        other.cancel()
                    raise EvalError("projected_over_cap", projection)
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
    return results, projection


def _fit_outer_loop(X, y, pids, folds, lambda_entries):
    prob = np.full(len(y), np.nan, dtype=np.float64)
    for e in lambda_entries:
        f = int(e["fold"])
        tr = folds != f
        va = ~tr
        p = fit_predict_proba(X[tr], y[tr], X[va], float(e["lambda"]))
        prob[np.flatnonzero(va)] = p
    if not np.all(np.isfinite(prob)):
        raise EvalError("oof_probabilities_non_finite", {})
    return prob


def run_outer_loops(loops, *, workers: int = 4, deadline_ts=None,
                    progress=None, lambda_grid=LAMBDA_GRID,
                    inner_seed: int = INNER_SEED,
                    max_unit_s: float = MAX_UNIT_S):
    """5-fold outer loops for each named loop; returns OOF image probs and selections."""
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
            outer = _prepare_inner_structure(X, y, pids, folds, lambda_grid,
                                             inner_seed=inner_seed)
            prepared[name] = outer
            _WORKER_STATE[name] = {"X": X, "y": y, "pids": pids,
                                   "outer": outer, "deadline_ts": deadline_ts}
            for f in sorted(outer):
                for li, lam in enumerate(lambda_grid):
                    tasks.append((name, int(f), int(li), float(lam)))
        if progress is not None:
            progress("inner_cv_dispatch", n_loops=len(prepared),
                     n_tasks=len(tasks), workers=int(workers))
        recs, projection = _run_inner_tasks(tasks, workers=workers,
                                            deadline_ts=deadline_ts,
                                            max_unit_s=max_unit_s,
                                            progress=progress)
        scores = {name: {f: [None] * len(lambda_grid) for f in prepared[name]}
                  for name in prepared}
        for rec in recs:
            scores[rec["loop"]][int(rec["fold"])][int(rec["lambda_index"])] = \
                float(rec["score"])
        out = {}
        for name in sorted(prepared):
            entries = []
            edge_warnings = 0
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
            if progress is not None:
                progress("lambda_selected", loop=name,
                         lambdas=[e["lambda"] for e in entries],
                         edge_lambda_warnings=int(edge_warnings))
            out[name] = {"lambda_by_fold": entries,
                         "edge_lambda_warnings": int(edge_warnings)}
        for name in sorted(loops):
            lp = loops[name]
            out[name]["image_prob"] = _fit_outer_loop(
                np.asarray(lp["X"], dtype=np.float64),
                np.asarray(lp["y"], dtype=np.int64),
                [str(p) for p in lp["pids"]],
                np.asarray(lp["folds"], dtype=np.int64),
                out[name]["lambda_by_fold"])
        return out, projection
    finally:
        _WORKER_STATE.clear()


# --------------------------------------------------------------------------- #
# Patient-clustered bootstrap
# --------------------------------------------------------------------------- #
def cluster_bootstrap(y, scores, clusters, *, n_boot: int = N_BOOT,
                      seed: int = BOOT_SEED, alpha: float = ALPHA) -> dict:
    """Patient-clustered percentile bootstrap, same draws for every named score.

    Draws unique clusters with replacement preserving multiplicity, skips
    one-class draws, uses sklearn roc_auc_score (0.5 for one class) and
    np.percentile default linear interpolation at alpha/2 and 1-alpha/2.
    """
    y = np.asarray(y).ravel()
    cl = np.asarray([str(c) for c in clusters])
    if cl.size != y.size:
        raise EvalError("bootstrap_cluster_length", {})
    names = list(scores)
    mats = {}
    for n in names:
        v = np.asarray(scores[n], dtype=np.float64).ravel()
        if v.size != y.size:
            raise EvalError("bootstrap_score_length", {"arm": n})
        if not np.all(np.isfinite(v)):
            raise EvalError("bootstrap_score_non_finite", {"arm": n})
        mats[n] = v
    uniq = np.unique(cl)
    if uniq.size < 2:
        raise EvalError("bootstrap_too_few_clusters",
                        {"n_clusters": int(uniq.size)})
    rows_of = {c: np.flatnonzero(cl == c) for c in uniq}
    point = {n: auroc(y, mats[n]) for n in names}
    boot = {n: np.full(int(n_boot), np.nan, dtype=np.float64) for n in names}
    rng = np.random.default_rng(int(seed))
    n_valid = 0
    for b in range(int(n_boot)):
        pick = rng.integers(0, uniq.size, size=uniq.size)
        mult = np.bincount(pick, minlength=uniq.size)
        idx = np.concatenate([rows_of[c] for c, m in zip(uniq, mult)
                              for _ in range(int(m))])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        n_valid += 1
        for n in names:
            boot[n][b] = auroc(yb, mats[n][idx])
    lo_q = 100.0 * float(alpha) / 2.0
    hi_q = 100.0 * (1.0 - float(alpha) / 2.0)
    metrics = {}
    for n in names:
        v = boot[n][np.isfinite(boot[n])]
        metrics[n] = {
            "point": float(point[n]),
            "ci": [float(np.percentile(v, lo_q)),
                   float(np.percentile(v, hi_q))],
            "n_valid_boot": int(v.size),
        }
    deltas = {}
    for i, a in enumerate(names):
        for bn in names[i + 1:]:
            d = boot[a] - boot[bn]
            d = d[np.isfinite(d)]
            deltas["%s-%s" % (a, bn)] = {
                "point": float(point[a] - point[bn]),
                "ci": [float(np.percentile(d, lo_q)),
                       float(np.percentile(d, hi_q))],
                "n_valid_boot": int(d.size),
            }
    return {
        "metrics": metrics,
        "deltas": deltas,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
        "n_valid_boot": int(n_valid),
        "n_clusters": int(uniq.size),
        "cluster": "patient",
    }


# --------------------------------------------------------------------------- #
# Aggregate-only guard
# --------------------------------------------------------------------------- #
def assert_aggregate_only(obj, path: str = "root") -> list:
    """Return a list of forbidden per-unit keys/rows found in a metrics object."""
    problems = []

    def walk(node, where, depth):
        if depth > 12:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if str(k).lower() in FORBIDDEN_KEYS:
                    problems.append("forbidden key %r at %s" % (str(k), where))
                walk(v, where + "." + str(k), depth + 1)
        elif isinstance(node, (list, tuple)):
            if len(node) > 100:
                problems.append("long list (%d) at %s" % (len(node), where))
            for i, v in enumerate(node[:100]):
                walk(v, "%s[%d]" % (where, i), depth + 1)

    walk(obj, path, 0)
    return problems


# --------------------------------------------------------------------------- #
# Full analysis
# --------------------------------------------------------------------------- #
def run_analysis(features, records, *, metadata_sha256=None,
                 checkpoint_sha256=None, workers: int = 4, deadline_ts=None,
                 t0=None, n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                 alpha: float = ALPHA, inner_seed: int = INNER_SEED,
                 lambda_grid=LAMBDA_GRID, expected_n: int = N_IMAGES,
                 expected_dim: int = FEATURE_DIM, enforce_frozen: bool = True,
                 progress=None, kernel_slug=None,
                 max_unit_s: float = MAX_UNIT_S) -> dict:
    """Run arms A, B, C and A-restricted and return the aggregate-only result."""
    t_start = time.time() if t0 is None else float(t0)

    def _log(event, **kw):
        if progress is not None:
            try:
                progress(event, **kw)
            except Exception:  # noqa: BLE001
                pass

    prep = prepare_dataset(features, records, expected_n=expected_n,
                           expected_dim=expected_dim,
                           enforce_frozen=enforce_frozen)
    X = prep["X"]
    y_img = prep["y"]
    pids_img = prep["pids"]
    folds_img = prep["folds"]
    bio_idx = prep["bio_idx"]
    y_bio = y_img[bio_idx]
    pids_bio = prep["pids_bio"]
    folds_bio = folds_img[bio_idx]
    summary = prep["summary"]
    alignment = {
        "n_metadata_records": int(len(records)),
        "n_feature_rows": int(X.shape[0]),
        "n_unique_img_id": int(prep["n_unique_img_id"]),
        "n_unique_patient_id": int(summary["n_patients"]),
        "alignment_provable": bool(len(records) == X.shape[0]
                                   == prep["n_unique_img_id"]),
    }
    if not alignment["alignment_provable"]:
        raise EvalError("alignment_not_provable", alignment)
    _log("inputs_ready", n_images=int(X.shape[0]),
         n_patients=int(summary["n_patients"]),
         n_biopsied_images=int(bio_idx.size),
         n_biopsied_patients=int(summary["n_biopsied_patients"]),
         patients_crossing_outer_folds=int(
             summary["patients_crossing_outer_folds"]))

    loops = {
        "A": {"X": X, "y": y_img, "pids": pids_img, "folds": folds_img},
        "C": {"X": X[bio_idx], "y": y_bio, "pids": pids_bio,
              "folds": folds_bio},
    }
    outer, cap_projection = run_outer_loops(
        loops, workers=int(workers), deadline_ts=deadline_ts, progress=_log,
        lambda_grid=lambda_grid, inner_seed=int(inner_seed),
        max_unit_s=float(max_unit_s))
    A_prob = outer["A"]["image_prob"]
    C_prob = outer["C"]["image_prob"]

    pids_A, scores_A, labels_A = patient_aggregate_max(pids_img, y_img, A_prob)
    pids_B, scores_B, labels_B = patient_aggregate_max(
        pids_bio, y_bio, A_prob[bio_idx])
    pids_C, scores_C, labels_C = patient_aggregate_max(
        pids_bio, y_bio, C_prob)
    bio_pid_set = set(pids_bio)
    idx_ar = np.array([i for i, p in enumerate(pids_img) if p in bio_pid_set],
                      dtype=np.int64)
    pids_AR, scores_AR, labels_AR = patient_aggregate_max(
        [pids_img[int(i)] for i in idx_ar], y_img[idx_ar], A_prob[idx_ar])

    if not (pids_B == pids_C == pids_AR):
        raise EvalError("common_patient_panel_mismatch",
                        {"n_B": len(pids_B), "n_C": len(pids_C),
                         "n_A_restricted": len(pids_AR)})
    if not np.array_equal(np.asarray(labels_B), np.asarray(labels_C)):
        raise EvalError("biopsied_patient_label_mismatch", {})
    n_target_disagree = int(np.sum(
        np.asarray(labels_B) != np.asarray(labels_AR)))
    if n_target_disagree:
        raise EvalError("patient_target_disagreement",
                        {"n_disagree": n_target_disagree})
    label_A_map = {str(p): int(l) for p, l in zip(pids_A, labels_A)}
    n_label_changes = int(sum(
        int(l) != label_A_map[str(p)] for p, l in zip(pids_B, labels_B)))

    counts = {
        "A": _arm_counts(pids_A, labels_A, len(y_img)),
        "B": _arm_counts(pids_B, labels_B, int(bio_idx.size)),
        "C": _arm_counts(pids_C, labels_C, int(bio_idx.size)),
        "A_restricted": _arm_counts(pids_AR, labels_AR, int(idx_ar.size)),
    }
    if enforce_frozen:
        failures = []
        for arm_name, want in EXPECTED_ARM_COUNTS.items():
            for k, v in want.items():
                if int(counts[arm_name].get(k, -1)) != int(v):
                    failures.append(arm_name + "." + k)
        if failures:
            raise EvalError("arm_counts_mismatch",
                            {"failures": failures, "observed": counts})
    _log("arms_aggregated", counts=counts,
         n_label_changes=int(n_label_changes))

    _log("bootstrap_start", n_boot=int(n_boot), seed=int(seed))
    boot_A = cluster_bootstrap(labels_A, {"A": scores_A}, pids_A,
                               n_boot=int(n_boot), seed=int(seed),
                               alpha=float(alpha))
    boot_common = cluster_bootstrap(
        labels_B,
        {"A_restricted": scores_AR, "B": scores_B, "C": scores_C},
        pids_B, n_boot=int(n_boot), seed=int(seed), alpha=float(alpha))
    m_A = boot_A["metrics"]["A"]
    m_common = boot_common["metrics"]
    d_common = boot_common["deltas"]

    def _delta(src_key):
        d = d_common[src_key]
        return {"point": float(d["point"]),
                "ci": [float(v) for v in d["ci"]],
                "n_valid_boot": int(d["n_valid_boot"])}

    paired = {
        "B_minus_C": _delta("B-C"),
        "A_restricted_minus_B": _delta("A_restricted-B"),
        "A_restricted_minus_C": _delta("A_restricted-C"),
    }
    a_minus_b = float(m_A["point"]) - float(m_common["B"]["point"])

    A_lambdas = outer["A"]["lambda_by_fold"]
    A_edge = int(outer["A"]["edge_lambda_warnings"])
    C_lambdas = outer["C"]["lambda_by_fold"]
    C_edge = int(outer["C"]["edge_lambda_warnings"])

    def _arm_entry(metric, count, lambdas, edge, uses_a_fitted):
        return {
            "auroc": float(metric["point"]),
            "ci": [float(v) for v in metric["ci"]],
            "n_valid_boot": int(metric["n_valid_boot"]),
            "n_patients": int(count["n_patients"]),
            "n_positive_patients": int(count["n_positive_patients"]),
            "n_negative_patients": int(count["n_negative_patients"]),
            "n_images": int(count["n_images"]),
            "lambda_by_fold": [dict(e) for e in lambdas],
            "edge_lambda_warnings": int(edge),
            "uses_A_fitted_models": bool(uses_a_fitted),
        }

    arms = {
        "A": _arm_entry(m_A, counts["A"], A_lambdas, A_edge, False),
        "B": _arm_entry(m_common["B"], counts["B"], A_lambdas, A_edge, True),
        "C": _arm_entry(m_common["C"], counts["C"], C_lambdas, C_edge, False),
        "A_restricted": _arm_entry(m_common["A_restricted"],
                                   counts["A_restricted"], A_lambdas,
                                   A_edge, True),
    }
    n_valid_boot = int(min(boot_A["n_valid_boot"],
                           boot_common["n_valid_boot"]))
    elapsed = float(time.time() - t_start)
    result = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "experiment": EXPERIMENT,
        "metadata_sha256": metadata_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "data_alignment": alignment,
        "data": {
            "n_images": int(X.shape[0]),
            "n_patients": int(summary["n_patients"]),
            "n_positive_patients": int(summary["n_positive_patients"]),
            "n_negative_patients": int(summary["n_negative_patients"]),
            "n_biopsied_images": int(bio_idx.size),
            "n_biopsied_patients": int(summary["n_biopsied_patients"]),
            "n_biopsied_positive_patients": int(
                summary["n_biopsied_positive_patients"]),
            "n_biopsied_negative_patients": int(
                summary["n_biopsied_negative_patients"]),
            "n_images_A_restricted": int(idx_ar.size),
            "patients_crossing_outer_folds": int(
                summary["patients_crossing_outer_folds"]),
            "fold_sizes": summary["fold_sizes"],
            "fold_sizes_biopsied": summary["fold_sizes_biopsied"],
        },
        "arms": arms,
        "arm_counts": counts,
        "paired_bootstrap_common_patients": {
            "cluster": "patient",
            "n_patients": int(len(pids_B)),
            "n_positive_patients": int(np.sum(labels_B)),
            "n_negative_patients": int(len(pids_B) - np.sum(labels_B)),
            "n_boot": int(n_boot),
            "seed": int(seed),
            "alpha": float(alpha),
            "n_valid_boot": int(boot_common["n_valid_boot"]),
            "deltas": paired,
            "formula": ("AUROC(a) - AUROC(b) from the same patient-cluster "
                        "draws on the common 783-patient panel"),
        },
        "unpaired_point_differences": {
            "A_minus_B": {
                "point": float(a_minus_b),
                "paired_ci": None,
                "patient_sets_differ": True,
                "note": ("A has all 1373 patients; B has the 783 "
                         "biopsied-image patients; point difference only"),
            },
        },
        "bootstrap": {
            "cluster": "patient",
            "n_boot": int(n_boot),
            "seed": int(seed),
            "alpha": float(alpha),
            "n_valid_boot": n_valid_boot,
            "n_valid_boot_A": int(boot_A["n_valid_boot"]),
            "n_valid_boot_common": int(boot_common["n_valid_boot"]),
            "ci_percentiles": [float(100.0 * float(alpha) / 2.0),
                               float(100.0 * (1.0 - float(alpha) / 2.0))],
        },
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
        "n_valid_boot": n_valid_boot,
        "metric_choices": {
            "auroc": ("sklearn.metrics.roc_auc_score; 0.5 when only one "
                      "class is present"),
            "ci": ("np.percentile default linear interpolation at the 2.5% "
                   "and 97.5% percentiles"),
        },
        "method": {
            "unit": "patient",
            "image_positive_rule": "diagnostic in {BCC,SCC,MEL}",
            "patient_positive_rule": "any included image positive",
            "patient_score_rule": "max image probability among included images",
            "outer_fold_rule": (
                "int(sha256('b3-fold|'+patient_id).hexdigest(), 16) % 5"),
            "n_folds": N_FOLDS,
            "inner_folds": INNER_FOLDS,
            "inner_fold_seed": int(inner_seed),
            "lambda_grid": [float(x) for x in lambda_grid],
            "standardisation": (
                "per fit on training rows; mu = mean; sd = std (ddof=0), "
                "1 where sd < 1e-8"),
            "fit": ("L2 logistic regression, unpenalised intercept, "
                    "mean(log(1+exp(z)) - y*z) + 0.5*lambda*||w||^2, "
                    "L-BFGS-B maxiter=500 gtol=1e-6"),
            "arms": {
                "A": "all images / all patients",
                "B": ("A's image probabilities on biopsied images of "
                      "biopsied-image patients"),
                "C": "biopsied images only, refit on biopsied images",
                "A_restricted": ("A's image probabilities on all images of "
                                 "biopsied-image patients"),
            },
        },
        "patient_targets": {
            "B_rebuilt_from_biopsied_images": True,
            "n_patient_label_changes_vs_all_images": int(n_label_changes),
            "n_patient_label_disagreements_B_vs_A_restricted":
                int(n_target_disagree),
            "n_images_A_restricted": int(idx_ar.size),
        },
        "cap_projection": cap_projection,
        "elapsed_s": round(elapsed, 2),
        "wall_cap_s": float(max_unit_s),
        "wall_over_cap": bool(elapsed > float(max_unit_s)),
        "kernel_slug": kernel_slug,
        "kernel_version": None,
    }
    _log("analysis_done", elapsed_s=result["elapsed_s"],
         a_auroc=arms["A"]["auroc"], b_auroc=arms["B"]["auroc"],
         c_auroc=arms["C"]["auroc"],
         a_restricted_auroc=arms["A_restricted"]["auroc"],
         n_valid_boot=n_valid_boot)
    return result


# --------------------------------------------------------------------------- #
# Mac-side comparison against the recorded cx-11 result
# --------------------------------------------------------------------------- #
def _float_cause(loc, fresh_v, ref_v, absd, tol):
    if absd == 0.0:
        return None
    if tol is not None and absd <= float(tol) + 1e-12:
        return ("%s differs by %.3g (fresh %.17g vs reference %.17g); within the "
                "%.3g tolerance and attributable to last-digit floating-point "
                "rounding / optimizer and BLAS reduction order in an "
                "independent fresh implementation of the same method"
                % (loc, absd, fresh_v, ref_v, float(tol)))
    return ("%s differs by %.3g (fresh %.17g vs reference %.17g); EXCEEDS the "
            "%.3g tolerance, indicating a real divergence in fold, "
            "standardisation, optimizer or aggregation"
            % (loc, absd, fresh_v, ref_v,
               float(tol) if tol is not None else float("nan")))


def compare_results(fresh: dict, reference: dict, *,
                    tolerance: float = TOLERANCE_AUROC,
                    reference_sha256=None,
                    fresh_sha256=None) -> dict:
    """Compare fresh result to the recorded cx-11 result; report every difference."""
    diffs = []
    causes = {}

    def add_float(loc, fv, rv, tol=None):
        fv = float(fv)
        rv = float(rv)
        absd = abs(fv - rv)
        if absd == 0.0:
            return absd
        cause = _float_cause(loc, fv, rv, absd, tol)
        diffs.append({"location": loc, "kind": "float", "fresh": fv,
                      "reference": rv, "abs_diff": absd, "cause": cause})
        causes[loc] = cause
        return absd

    def add_value(loc, fv, rv):
        if fv == rv:
            return True
        cause = ("%s differs structurally (fresh %r vs reference %r); a "
                 "structural mismatch indicates a real specification "
                 "divergence (lambda selection, counts or settings)"
                 % (loc, fv, rv))
        diffs.append({"location": loc, "kind": "structural", "fresh": fv,
                      "reference": rv, "abs_diff": None, "cause": cause})
        causes[loc] = cause
        return False

    arm_report = {}
    for arm in ("A", "B", "C", "A_restricted"):
        fr = fresh["arms"][arm]
        rf = reference["arms"][arm]
        loc = "arms." + arm
        abs_auroc = add_float(loc + ".auroc", fr["auroc"], rf["auroc"],
                              tol=tolerance)
        ci_fresh = [float(v) for v in fr["ci"]]
        ci_ref = [float(v) for v in rf["ci"]]
        ci_d = [add_float("%s.ci[%d]" % (loc, i), ci_fresh[i], ci_ref[i],
                          tol=tolerance) for i in range(2)]
        lam_fresh = [float(e["lambda"]) for e in fr["lambda_by_fold"]]
        lam_ref = [float(e["lambda"]) for e in rf["lambda_by_fold"]]
        idx_fresh = [int(e["lambda_index"]) for e in fr["lambda_by_fold"]]
        idx_ref = [int(e["lambda_index"]) for e in rf["lambda_by_fold"]]
        edge_fresh = [bool(e["edge"]) for e in fr["lambda_by_fold"]]
        edge_ref = [bool(e["edge"]) for e in rf["lambda_by_fold"]]
        add_value(loc + ".lambda_by_fold", lam_fresh, lam_ref)
        add_value(loc + ".lambda_index_by_fold", idx_fresh, idx_ref)
        add_value(loc + ".edge_by_fold", edge_fresh, edge_ref)
        for i in range(len(fr["lambda_by_fold"])):
            ef = fr["lambda_by_fold"][i]
            er = rf["lambda_by_fold"][i]
            add_float("%s.lambda_by_fold[%d].inner_auroc" % (loc, i),
                      ef.get("inner_auroc"), er.get("inner_auroc"),
                      tol=tolerance)
            add_value("%s.lambda_by_fold[%d].n_train_images" % (loc, i),
                      int(ef.get("n_train_images", -1)),
                      int(er.get("n_train_images", -1)))
            add_value("%s.lambda_by_fold[%d].n_val_images" % (loc, i),
                      int(ef.get("n_val_images", -1)),
                      int(er.get("n_val_images", -1)))
        add_value(loc + ".edge_lambda_warnings",
                  int(fr["edge_lambda_warnings"]),
                  int(rf["edge_lambda_warnings"]))
        cf = {k: int(fresh["arm_counts"][arm][k]) for k in
              ("n_patients", "n_positive_patients", "n_negative_patients",
               "n_images")}
        cr = {k: int(reference["arm_counts"][arm][k]) for k in
              ("n_patients", "n_positive_patients", "n_negative_patients",
               "n_images")}
        add_value(loc + ".counts", cf, cr)
        add_value(loc + ".n_valid_boot", int(fr["n_valid_boot"]),
                  int(rf["n_valid_boot"]))
        arm_report[arm] = {
            "auroc_fresh": float(fr["auroc"]),
            "auroc_reference": float(rf["auroc"]),
            "abs_diff_auroc": float(abs_auroc),
            "within_tol": bool(abs_auroc <= float(tolerance) + 1e-12),
            "ci_fresh": ci_fresh,
            "ci_reference": ci_ref,
            "abs_diff_ci": ci_d,
            "ci_exact": bool(ci_fresh == ci_ref),
            "lambda_by_fold_fresh": lam_fresh,
            "lambda_by_fold_reference": lam_ref,
            "lambda_by_fold_match": bool(lam_fresh == lam_ref
                                         and idx_fresh == idx_ref
                                         and edge_fresh == edge_ref),
            "edge_lambda_warnings_fresh": int(fr["edge_lambda_warnings"]),
            "edge_lambda_warnings_reference": int(rf["edge_lambda_warnings"]),
            "edge_lambda_warnings_match": bool(
                int(fr["edge_lambda_warnings"])
                == int(rf["edge_lambda_warnings"])),
            "counts_fresh": cf,
            "counts_reference": cr,
            "counts_match": bool(cf == cr),
            "n_valid_boot_fresh": int(fr["n_valid_boot"]),
            "n_valid_boot_reference": int(rf["n_valid_boot"]),
        }

    delta_report = {}
    d_fresh = fresh["paired_bootstrap_common_patients"]["deltas"]
    d_ref = reference["paired_bootstrap_common_patients"]["deltas"]
    for key in ("B_minus_C", "A_restricted_minus_B",
                "A_restricted_minus_C"):
        df = d_fresh[key]
        dr = d_ref[key]
        loc = "paired_deltas." + key
        abs_pt = add_float(loc + ".point", df["point"], dr["point"],
                           tol=tolerance)
        ci_f = [float(v) for v in df["ci"]]
        ci_r = [float(v) for v in dr["ci"]]
        ci_d = [add_float("%s.ci[%d]" % (loc, i), ci_f[i], ci_r[i],
                          tol=tolerance) for i in range(2)]
        add_value(loc + ".n_valid_boot", int(df["n_valid_boot"]),
                  int(dr["n_valid_boot"]))
        delta_report[key] = {
            "point_fresh": float(df["point"]),
            "point_reference": float(dr["point"]),
            "abs_diff_point": float(abs_pt),
            "ci_fresh": ci_f,
            "ci_reference": ci_r,
            "abs_diff_ci": ci_d,
            "ci_exact": bool(ci_f == ci_r),
            "n_valid_boot_fresh": int(df["n_valid_boot"]),
            "n_valid_boot_reference": int(dr["n_valid_boot"]),
            "n_valid_boot_match": bool(int(df["n_valid_boot"])
                                      == int(dr["n_valid_boot"])),
        }

    uf = fresh["unpaired_point_differences"]["A_minus_B"]["point"]
    ur = reference["unpaired_point_differences"]["A_minus_B"]["point"]
    abs_ab = add_float("unpaired.A_minus_B.point", uf, ur, tol=tolerance)
    unpaired_report = {
        "A_minus_B": {
            "point_fresh": float(uf),
            "point_reference": float(ur),
            "abs_diff_point": float(abs_ab),
        }
    }

    pb_f = fresh["paired_bootstrap_common_patients"]
    pb_r = reference["paired_bootstrap_common_patients"]
    add_value("bootstrap.n_boot", int(pb_f["n_boot"]), int(pb_r["n_boot"]))
    add_value("bootstrap.seed", int(pb_f["seed"]), int(pb_r["seed"]))
    add_value("bootstrap.alpha", float(pb_f["alpha"]), float(pb_r["alpha"]))

    all_auroc_ok = bool(all(arm_report[a]["abs_diff_auroc"]
                            <= float(tolerance) + 1e-12
                            for a in arm_report))
    all_counts_exact = bool(all(arm_report[a]["counts_match"]
                                for a in arm_report))
    all_lambdas_match = bool(all(arm_report[a]["lambda_by_fold_match"]
                                 for a in arm_report))
    all_edges_match = bool(all(arm_report[a]["edge_lambda_warnings_match"]
                               for a in arm_report))
    n_valid_boot_fresh = int(fresh.get("n_valid_boot", -1))
    if "n_valid_boot" in pb_r:
        n_valid_boot_ref = int(pb_r["n_valid_boot"])
    else:
        ref_vbs = [int(reference["arms"][a].get("n_valid_boot", -1))
                   for a in arm_report]
        ref_vbs += [int(dr.get("n_valid_boot", -1))
                    for dr in reference["paired_bootstrap_common_patients"]
                    .get("deltas", {}).values()]
        n_valid_boot_ref = int(min(ref_vbs)) if ref_vbs else -1
    arm_vb_ok = bool(all(int(fresh["arms"][a]["n_valid_boot"]) == 2000
                         and int(reference["arms"][a]["n_valid_boot"]) == 2000
                         for a in arm_report))
    delta_vb_ok = bool(all(int(delta_report[k]["n_valid_boot_fresh"]) == 2000
                           and int(delta_report[k]["n_valid_boot_reference"])
                           == 2000 for k in delta_report))
    n_valid_boot_exact = bool(n_valid_boot_fresh == 2000
                              and n_valid_boot_ref == 2000
                              and arm_vb_ok and delta_vb_ok)

    report = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "reference": {
            "path": REFERENCE_REL,
            "sha256": reference_sha256,
            "sha256_expected": REFERENCE_SHA256,
            "sha256_matches": bool(reference_sha256 == REFERENCE_SHA256)
            if reference_sha256 is not None else None,
        },
        "fresh": {"path": None, "sha256": fresh_sha256},
        "tolerance_auroc": float(tolerance),
        "arms": arm_report,
        "paired_deltas": delta_report,
        "unpaired_point_differences": unpaired_report,
        "bootstrap_fields": {
            "n_boot_fresh": int(pb_f["n_boot"]),
            "n_boot_reference": int(pb_r["n_boot"]),
            "seed_fresh": int(pb_f["seed"]),
            "seed_reference": int(pb_r["seed"]),
            "alpha_fresh": float(pb_f["alpha"]),
            "alpha_reference": float(pb_r["alpha"]),
            "n_valid_boot_fresh": n_valid_boot_fresh,
            "n_valid_boot_reference": n_valid_boot_ref,
        },
        "all_auroc_within_0.001": all_auroc_ok,
        "all_auroc_within_tolerance": all_auroc_ok,
        "all_counts_exact": all_counts_exact,
        "all_lambdas_match": all_lambdas_match,
        "all_edge_warnings_match": all_edges_match,
        "n_valid_boot_exact": n_valid_boot_exact,
        "n_valid_boot_fresh": n_valid_boot_fresh,
        "n_valid_boot_reference": n_valid_boot_ref,
        "cause_of_every_difference": {
            "n_differences": len(diffs),
            "by_location": causes,
            "differences": diffs,
            "note": ("no numeric or structural differences: every compared "
                     "field is exactly equal" if not diffs else
                     "every differing field is listed with its cause"),
        },
    }
    return report


# --------------------------------------------------------------------------- #
# Kernel emit / dry-run, finalize, token scan
# --------------------------------------------------------------------------- #
KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""p0-audit-t7 independent recheck: private Kaggle CPU kernel (emitted).

Banner: __BANNER__
Stamp:  __STAMP__

Boots a sha256-pinned payload of the fresh independent implementation, verifies
metadata.csv and the recorded feature checkpoint (sha256 pinned; metadata only,
no image opened), runs the four cx-11 arms and writes aggregate-only
p0t7_result.json.  Never downloads data to the Mac; never reads PAD pixels.
"""
from __future__ import annotations

import base64
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
import zlib

BANNER = __BANNER__
STAMP = __STAMP__
TASK_ID = "p0-audit-t7"
KERNEL_SLUG = __KERNEL_SLUG__
WALL_CAP_S = __WALL_CAP_S__
PAYLOAD = json.loads(__PAYLOAD__)


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _redact(text):
    s = str(text)
    return re.sub(r"(hf_|KGAT_|sk-|ghp_)[A-Za-z0-9_\-]{6,}", "<redacted>", s)


def _log(event, **kw):
    rec = {"event": event, "ts": _utc(), "task": TASK_ID, "banner": BANNER}
    rec.update(kw)
    print(json.dumps(rec, sort_keys=True, default=str), flush=True)


def _boot_payload():
    root = tempfile.mkdtemp(prefix="t7_payload_")
    for rel, meta in PAYLOAD.items():
        blob = zlib.decompress(base64.b64decode(meta["b64"]))
        got = hashlib.sha256(blob).hexdigest()
        if got != meta["sha256"]:
            raise RuntimeError("payload_sha256_mismatch: " + rel)
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(blob)
    return root


def _find_mirror(input_root):
    cands = [os.path.join(input_root, "wed4-b3-pad20-mirror"),
             os.path.join(input_root, "datasets", "wed4-b3-pad20-mirror"),
             os.path.join(input_root, "datasets", "p0author",
                          "wed4-b3-pad20-mirror")]
    for pat in ("datasets/*/wed4-b3-pad20-mirror", "*/wed4-b3-pad20-mirror"):
        cands.extend(glob.glob(os.path.join(input_root, pat)))
    uniq = []
    seen = set()
    for c in cands:
        rc = os.path.realpath(c)
        if os.path.isdir(rc) and rc not in seen:
            seen.add(rc)
            uniq.append(c)
    if len(uniq) != 1:
        raise RuntimeError("mirror_mount_count_%d" % len(uniq))
    return uniq[0]


def _find_metadata(mirror_dir):
    found = []
    for pat in ("metadata.csv", "*/metadata.csv", "*/*/metadata.csv"):
        found.extend(glob.glob(os.path.join(mirror_dir, pat)))
    uniq = sorted({os.path.realpath(p) for p in found if os.path.isfile(p)})
    if len(uniq) != 1:
        raise RuntimeError("metadata_file_count_%d" % len(uniq))
    return uniq[0]


def _find_features(input_root):
    pats = ("wed4-b3-eval/features_checkpoint.npz",
            "*/features_checkpoint.npz", "*/*/features_checkpoint.npz")
    found = []
    for pat in pats:
        found.extend(glob.glob(os.path.join(input_root, pat)))
    uniq = sorted({os.path.realpath(p) for p in found if os.path.isfile(p)})
    if len(uniq) != 1:
        raise RuntimeError("features_checkpoint_count_%d" % len(uniq))
    return uniq[0]


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    t0 = time.time()
    out_dir = os.environ.get("T7_OUT_DIR", "/kaggle/working/out")
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, "p0t7_result.json")
    report = {"banner": BANNER, "stamp": STAMP, "task": TASK_ID,
              "kernel_slug": KERNEL_SLUG, "started_utc": _utc()}
    root = None
    try:
        if os.environ.get("T7_ALLOW_LOCAL") != "1":
            if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE") \
                    and not os.path.isdir("/kaggle/input"):
                raise RuntimeError("VM_REQUIRED")
        root = _boot_payload()
        sys.path.insert(0, root)
        import t7_independent_recheck as t7
        import numpy as np
        report["payload_sha256"] = {
            rel: PAYLOAD[rel]["sha256"] for rel in PAYLOAD}
        report["versions"] = {"python": sys.version.split()[0],
                              "numpy": np.__version__,
                              "scipy": __import__("scipy").__version__,
                              "sklearn": __import__("sklearn").__version__}
        _log("payload_verified", payload_sha256=report["payload_sha256"])
        input_root = os.environ.get("T7_INPUT_ROOT", "/kaggle/input")
        mirror_dir = _find_mirror(input_root)
        metadata_path = _find_metadata(mirror_dir)
        with open(metadata_path, "rb") as fh:
            csv_bytes = fh.read()
        got_meta_sha = hashlib.sha256(csv_bytes).hexdigest()
        if got_meta_sha != t7.METADATA_SHA256:
            raise RuntimeError("metadata_sha256_mismatch: %s" % got_meta_sha)
        if len(csv_bytes) != t7.METADATA_BYTES:
            raise RuntimeError("metadata_bytes_mismatch: %d" % len(csv_bytes))
        parsed = t7.parse_metadata(csv_bytes.decode("utf-8-sig"))
        t7.verify_frozen_metadata(parsed["summary"])
        _log("metadata_verified", metadata_bytes=len(csv_bytes),
             metadata_sha256=got_meta_sha,
             n_images=parsed["summary"]["n_images"],
             n_patients=parsed["summary"]["n_patients"],
             n_biopsied_images=parsed["summary"]["n_biopsied_images"],
             pixels_read=0)
        ckpt_path = _find_features(input_root)
        features, finfo = t7.load_checkpoint(ckpt_path)
        report["features"] = finfo
        _log("features_verified", bytes=finfo["bytes"],
             sha256=finfo["sha256"], shape=finfo["clean_embed_shape"],
             n_done=finfo["n_done"])
        workers = int(os.environ.get(
            "T7_WORKERS", str(min(4, os.cpu_count() or 1))))
        result = t7.run_analysis(
            features, parsed["records"],
            metadata_sha256=got_meta_sha, checkpoint_sha256=finfo["sha256"],
            workers=workers, deadline_ts=t0 + WALL_CAP_S, t0=t0,
            progress=_log, kernel_slug=KERNEL_SLUG)
        elapsed = round(time.time() - t0, 2)
        report["kernel_version"] = None
        report["elapsed_s"] = elapsed
        report["wall_cap_s"] = float(WALL_CAP_S)
        report["wall_over_cap"] = bool(time.time() - t0 > WALL_CAP_S)
        result["kernel"] = dict(report)
        result["elapsed_s"] = elapsed
        result["wall_cap_s"] = float(WALL_CAP_S)
        result["wall_over_cap"] = bool(time.time() - t0 > WALL_CAP_S)
        problems = t7.assert_aggregate_only(result)
        if problems:
            raise RuntimeError("result_not_aggregate_only")
        sha = _write_json(result_path, result)
        _log("result_written", path="p0t7_result.json", sha256=sha,
             elapsed_s=elapsed, wall_over_cap=result["wall_over_cap"])
        return 0
    except Exception as exc:
        tb = _redact(traceback.format_exc())
        report["error"] = {"type": type(exc).__name__,
                           "message": _redact(str(exc))[:400]}
        report["traceback_tail"] = tb[-2000:]
        report["elapsed_s"] = round(time.time() - t0, 2)
        report["kernel_version"] = None
        try:
            _write_json(result_path, report)
        except OSError:
            pass
        _log("error", error_type=type(exc).__name__,
             message=_redact(str(exc))[:300], traceback=tb[-1500:])
        return 1
    finally:
        if root:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
'''


def kernel_metadata(kernel_slug: str) -> dict:
    slug = str(kernel_slug)
    return {
        "code_file": "main.py",
        "competition_sources": [],
        "dataset_sources": [MIRROR_DATASET_REF],
        "enable_gpu": False,
        "enable_internet": False,
        "enable_tpu": False,
        "id": USER + "/" + slug,
        "is_private": True,
        "kernel_sources": [FEATURE_KERNEL_REF],
        "kernel_type": "script",
        "language": "python",
        "session_timeout_seconds": SESSION_TIMEOUT_S,
        "title": slug,
    }


def _b64_zlib(blob: bytes) -> str:
    return base64.b64encode(zlib.compress(blob, 9)).decode("ascii")


def emit_kernel(out_dir, *, kernel_slug: str, module_path=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    module_path = Path(module_path or __file__).resolve()
    blob = module_path.read_bytes()
    payload = {
        "t7_independent_recheck.py": {
            "sha256": sha256_bytes(blob),
            "bytes": len(blob),
            "b64": _b64_zlib(blob),
        }
    }
    text = (KERNEL_TEMPLATE
            .replace("__BANNER__", repr(BANNER))
            .replace("__STAMP__", repr(STAMP))
            .replace("__KERNEL_SLUG__", repr(str(kernel_slug)))
            .replace("__WALL_CAP_S__", repr(float(MAX_UNIT_S)))
            .replace("__PAYLOAD__", repr(json.dumps(payload, sort_keys=True))))
    main_path = out_dir / "main.py"
    main_path.write_text(text, encoding="utf-8")
    meta = kernel_metadata(kernel_slug)
    meta_path = out_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    return {
        "dir": str(out_dir),
        "kernel_slug": str(kernel_slug),
        "main_sha256": sha256_file(main_path),
        "metadata_sha256": sha256_file(meta_path),
        "payload_pins": {rel: {"sha256": m["sha256"], "bytes": m["bytes"]}
                         for rel, m in payload.items()},
        "metadata": meta,
    }


def payload_roundtrip_check(rec: dict, module_path=None) -> dict:
    main_path = Path(rec["dir"]) / "main.py"
    text = main_path.read_text(encoding="utf-8")
    m = re.search(r"^PAYLOAD = json\.loads\((.*)\)$", text, flags=re.M)
    if not m:
        return {"ok": False, "reason": "payload_not_found"}
    payload = json.loads(ast.literal_eval(m.group(1)))
    module_path = Path(module_path or __file__).resolve()
    src = sha256_file(module_path)
    details = {}
    ok = True
    for rel, meta in payload.items():
        blob = zlib.decompress(base64.b64decode(meta["b64"]))
        got = sha256_bytes(blob)
        good = bool(got == meta["sha256"] == src)
        ok = ok and good
        details[rel] = {"ok": good, "bytes": len(blob), "sha256": got}
    return {"ok": bool(ok), "files": details}


def token_shape_scan_texts(texts: dict) -> dict:
    hits = []
    n_checked = 0
    for name, text in texts.items():
        n_checked += 1
        for pat_name, pat in TOKEN_PATTERNS.items():
            for mm in pat.finditer(text):
                hits.append({"file": name, "pattern": pat_name,
                             "span_len": len(mm.group(0))})
    return {"files_scanned": n_checked, "credential_hits": len(hits),
            "hits": hits[:20], "token_files_opened": False}


def token_shape_scan_paths(paths) -> dict:
    texts = {}
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix in (".py", ".json", ".md",
                                                ".txt", ".log", ".jsonl"):
                    try:
                        texts[str(f)] = f.read_text(encoding="utf-8",
                                                    errors="replace")
                    except OSError:
                        pass
        elif p.is_file():
            texts[str(p)] = p.read_text(encoding="utf-8", errors="replace")
    return token_shape_scan_texts(texts)


def dry_run(out_root, *, kernel_slug: str) -> dict:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    kdir = out_root / "kernel"
    rec = emit_kernel(kdir, kernel_slug=kernel_slug)
    import py_compile
    py_compile.compile(str(kdir / "main.py"), doraise=True)
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    rt = payload_roundtrip_check(rec)
    scan = token_shape_scan_paths([kdir, Path(__file__).resolve()])
    checks = {
        "compiles": True,
        "is_private": meta.get("is_private") is True,
        "enable_gpu": meta.get("enable_gpu"),
        "enable_tpu": meta.get("enable_tpu"),
        "enable_internet": meta.get("enable_internet"),
        "kernel_type": meta.get("kernel_type"),
        "id": meta.get("id"),
        "title": meta.get("title"),
        "dataset_sources": meta.get("dataset_sources"),
        "kernel_sources": meta.get("kernel_sources"),
        "competition_sources": meta.get("competition_sources"),
        "payload_roundtrip": rt,
        "token_scan": scan,
    }
    ok = (checks["compiles"] and checks["is_private"]
          and checks["enable_gpu"] is False
          and checks["enable_tpu"] is False
          and checks["enable_internet"] is False
          and checks["kernel_type"] == "script"
          and checks["id"] == USER + "/" + str(kernel_slug)
          and checks["title"] == str(kernel_slug)
          and checks["dataset_sources"] == [MIRROR_DATASET_REF]
          and checks["kernel_sources"] == [FEATURE_KERNEL_REF]
          and checks["competition_sources"] == []
          and rt.get("ok") and scan.get("credential_hits") == 0)
    checks["ok"] = bool(ok)
    record = {"banner": BANNER, "stamp": STAMP, "task": TASK_ID,
              "kernel_slug": str(kernel_slug), "dry_run": True,
              "max_unit_s": float(MAX_UNIT_S), "kernel": rec,
              "checks": checks}
    (out_root / "build_record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def finalize_result(pulled: dict, *, kernel_slug: str, kernel_version: int) -> dict:
    """Return a copy of the pulled result with kernel slug/version filled in."""
    out = json.loads(json.dumps(pulled))
    out["kernel_slug"] = str(kernel_slug)
    out["kernel_version"] = int(kernel_version)
    kern = out.get("kernel")
    if isinstance(kern, dict):
        kern["kernel_slug"] = str(kernel_slug)
        kern["kernel_version"] = int(kernel_version)
    return out


def _read_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_json_file(path, obj) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, str(path))
    return sha256_file(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--kernel-slug", default=KERNEL_SLUG_DEFAULT)
    ap.add_argument("--kernel-version", type=int, default=None)
    ap.add_argument("--pulled", default=None)
    ap.add_argument("--fresh", default=None)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--paths", nargs="*", default=[])
    args = ap.parse_args(argv)
    if args.emit:
        rec = emit_kernel(args.out, kernel_slug=args.kernel_slug)
        print(json.dumps({"ok": True, "dir": rec["dir"],
                          "kernel_slug": rec["kernel_slug"],
                          "main_sha256": rec["main_sha256"],
                          "payload_pins": rec["payload_pins"]},
                         sort_keys=True))
        return 0
    if args.dry_run:
        rec = dry_run(args.out, kernel_slug=args.kernel_slug)
        print(json.dumps({
            "ok": rec["checks"]["ok"],
            "main_sha256": rec["kernel"]["main_sha256"],
            "payload_roundtrip": rec["checks"]["payload_roundtrip"]["ok"],
            "credential_hits": rec["checks"]["token_scan"]["credential_hits"],
            "metadata": rec["kernel"]["metadata"]}, sort_keys=True))
        return 0 if rec["checks"]["ok"] else 1
    if args.finalize:
        pulled = _read_json(args.pulled)
        out = finalize_result(pulled, kernel_slug=args.kernel_slug,
                              kernel_version=int(args.kernel_version))
        sha = _write_json_file(args.out, out)
        print(json.dumps({"ok": True, "out": str(args.out), "sha256": sha,
                          "pulled_sha256": sha256_file(args.pulled),
                          "kernel_slug": out["kernel_slug"],
                          "kernel_version": out["kernel_version"]},
                         sort_keys=True))
        return 0
    if args.compare:
        fresh = _read_json(args.fresh)
        reference = _read_json(args.reference)
        fresh_sha = sha256_file(args.fresh)
        ref_sha = sha256_file(args.reference)
        report = compare_results(fresh, reference, tolerance=TOLERANCE_AUROC,
                                 reference_sha256=ref_sha,
                                 fresh_sha256=fresh_sha)
        report["fresh"]["path"] = str(args.fresh)
        report["reference"]["path"] = str(args.reference)
        sha = _write_json_file(args.out, report)
        print(json.dumps({"ok": bool(report["all_auroc_within_0.001"]
                                     and report["all_counts_exact"]
                                     and report["n_valid_boot_exact"]),
                          "out": str(args.out), "sha256": sha,
                          "all_auroc_within_0.001":
                              report["all_auroc_within_0.001"],
                          "all_counts_exact": report["all_counts_exact"],
                          "n_valid_boot_exact": report["n_valid_boot_exact"],
                          "n_differences":
                              report["cause_of_every_difference"]
                              ["n_differences"]},
                         sort_keys=True))
        return 0
    if args.token_scan:
        scan = token_shape_scan_paths(args.paths)
        scan["note"] = ("the prescribed command form uses a shell substitution "
                        "for the token and is not treated as a literal "
                        "credential; no secret file was opened")
        scan["patterns"] = sorted(TOKEN_PATTERNS)
        sha = _write_json_file(args.out, scan)
        print(json.dumps({"ok": scan["credential_hits"] == 0,
                          "out": str(args.out), "sha256": sha,
                          "credential_hits": scan["credential_hits"],
                          "files_scanned": scan["files_scanned"]},
                         sort_keys=True))
        return 0 if scan["credential_hits"] == 0 else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
