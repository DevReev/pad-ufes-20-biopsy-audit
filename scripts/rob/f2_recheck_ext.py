#!/usr/bin/env python3
"""p0-fix2: extended independent recheck of Paper 0 protocol headline numbers from raw per-patient scores.

Paper 0, frozen protocol v1.0; pre-specified analysis
EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

This is the p0-fix1-t9 standalone recheck code reused as is (stdlib + numpy only;
it does NOT import rob_engine.py, rob_grid_kernel.py or any scripts/paper0/rob
analysis module), extended to:
  * mean pooling for the 3 protocol backbones (dinov2ref, clip, convnext);
  * the dinov2cx11 supplementary backbone (seen-pipeline), max and mean pooling.

What it does on the private Kaggle CPU VM:
  * reads ``metadata.csv`` from the private mirror dataset (pinned bytes + sha256),
    rebuilds patient labels and the biopsied mask independently, and asserts the
    protocol §2 cohort counts before computing anything;
  * reads the label-free per-patient OOF score files (88 files: 4 backbones x
    11 partitions x 2 poolings) from the private score datasets
    (p0-fix1-scores: 66 files; p0-fix1-scores-cx11: 22 files), checks schema,
    coordinate consistency and exact arm/patient-set counts;
  * recomputes, with an independent rank-based Mann-Whitney AUROC (average ranks
    for ties):
      - per-partition delta_select (A - A_restricted), delta_images, delta_train
        for the 80 configs (4 backbones x 2 poolings x 10 p0-split partitions);
      - the §4.2 protocol patient bootstrap (seed 20261220, 5,000 draws, one
        rng.integers(0, 1373, size=1373) per draw on the canonical sorted patient
        order, shared across partitions and estimands, per-draw mean over the 10
        p0-split partitions, drop+count class-missing draws per estimand, 95%
        percentile linear CI) for all 4 backbones x 2 poolings;
      - the mechanism identity (AUC positives vs removed/retained negatives, the
        removed-vs-retained contrast by negative diagnosis ACK/NEV/SEK, and the
        identity residual <= 1e-9 assertion);
      - A vs A_restricted score equality for the 783 biopsied-image patients.
  * writes ONLY aggregate results (no patient ids, no labels, no per-patient rows).

On the Mac (CLI): emits the private Kaggle kernel and metadata, runs a dry-run
compile/metadata check, and (after the VM run and pull) compares the VM recheck
aggregates against the engine aggregate JSONs into a PASS/FAIL comparison table
with the 1e-6 pass criterion.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform as _platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Banner / stamp / task identity
# --------------------------------------------------------------------------- #
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
PROTOCOL_BANNER = "Paper 0, frozen protocol v1.0; pre-specified analysis"
TASK_ID = "p0-fix2"

PROTOCOL_SHA256 = "8cbe80aed184fbd8f96a51e520796d45076b5bcbf647dad98075d008c9a9f7aa"

# --------------------------------------------------------------------------- #
# Frozen data anchors / cohort expectations (protocol §2)
# --------------------------------------------------------------------------- #
KAGGLE_USER = "p0author"
MIRROR_DATASET = "p0author/wed4-b3-pad20-mirror"
SCORES_DATASET = "p0author/p0-fix1-scores"
SCORES_DATASET_CX11 = "p0author/p0-fix1-scores-cx11"
DATASET_SOURCES = [MIRROR_DATASET, SCORES_DATASET, SCORES_DATASET_CX11]
METADATA_MEMBER = "metadata.csv"
METADATA_SHA256 = "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
METADATA_BYTES = 316209

ALL_DIAGNOSTICS = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")
POSITIVE_DIAGNOSTICS = ("BCC", "SCC", "MEL")
NEGATIVE_DIAGNOSTICS = ("ACK", "NEV", "SEK")
REQUIRED_METADATA_COLUMNS = ("patient_id", "img_id", "diagnostic", "biopsed")
TRUE_STRINGS = {"true", "1", "1.0", "yes", "y", "t"}
FALSE_STRINGS = {"false", "0", "0.0", "no", "n", "f"}

EXPECTED_COUNTS = {
    "n_patients": 1373,
    "n_images": 2298,
    "n_positive_patients": 643,
    "n_negative_patients": 730,
    "n_biopsied_images": 1342,
    "n_biopsied_patients": 783,
    "n_biopsied_positive_patients": 643,
    "n_biopsied_negative_patients": 140,
    "n_removed_negatives": 590,
    "n_retained_negatives": 140,
    "n_images_a_restricted": 1478,
    "n_label_disagreements_biopsied_vs_all": 0,
    "n_mixed_malignant_benign_patients": 110,
    "n_mixed_biopsied_patients": 96,
}

PROTOCOL_BACKBONES = ("dinov2ref", "clip", "convnext")
SUPPLEMENTARY_BACKBONE = "dinov2cx11"
BACKBONES = PROTOCOL_BACKBONES + (SUPPLEMENTARY_BACKBONE,)
P0_PARTITIONS = tuple(f"p0-split-{i:02d}" for i in range(1, 11))
SEEN_PARTITION = "b3-fold"
ALL_PARTITIONS = P0_PARTITIONS + (SEEN_PARTITION,)
POOLINGS = ("max", "mean")
ARMS = ("A", "A_restricted", "B", "C")
SCORE_HEADER = ["patient_id", "arm", "partition", "pooling", "backbone", "score"]
EXPECTED_ARM_ROWS = {"A": 1373, "A_restricted": 783, "B": 783, "C": 783}
EXPECTED_SCORE_ROWS = 3722
EXPECTED_N_SCORE_FILES = len(BACKBONES) * len(ALL_PARTITIONS) * len(POOLINGS)
ENGINE_TASK_OF_BACKBONE = {"dinov2ref": "p0-fix1-t3", "clip": "p0-fix1-t4", "convnext": "p0-fix1-t5", "dinov2cx11": "p0-fix1-t6"}

BOOTSTRAP_SEED = 20261220
BOOTSTRAP_DRAWS = 5000
N_PATIENTS_FULL = 1373
N_PATIENTS_RESTRICTED = 783
ESTIMANDS = ("delta_select", "delta_images", "delta_train")

TOL_POINT = 1e-6
TOL_IDENTITY = 1e-9
TOL_A_RESTRICTED_EQ = 1e-12
TOL_BRUTE = 1e-12

# Compute budget (ticket p0-fix2): estimate 0.25 CPU-h, cap 0.75 CPU-h in-kernel wall.
EST_SECONDS = 0.25 * 3600.0     # 900 s
WALL_CAP_S = 0.75 * 3600.0      # 2700 s
KERNEL_TIMEOUT_S = 2700

# --------------------------------------------------------------------------- #
# Aggregate-only guard (never emit patient ids / per-case rows)
# --------------------------------------------------------------------------- #
BANNED_KEYS = {
    "patient_id",
    "patient_ids",
    "img_id",
    "img_ids",
    "lesion_id",
    "lesion_ids",
    "per_patient",
    "per_patient_rows",
    "rows",
    "labels",
    "y_true",
    "y_score",
    "y_scores",
    "patient_scores",
}
PATIENT_ID_RE = re.compile(r"PAT_\d+")
IMAGE_ID_RE = re.compile(r"\bIMG[_-]?\d+\b")


class RecheckError(Exception):
    """Fail-closed error with a machine-readable code."""

    def __init__(self, code, detail=None, exit_code=2):
        super().__init__(code)
        self.code = code
        self.detail = detail if detail is not None else {}
        self.exit_code = int(exit_code)

    def to_dict(self):
        return {"code": self.code, "detail": self.detail}


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj):
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def write_json_atomic(path, obj, *, guard=True):
    if guard:
        assert_aggregate_only(obj)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = canonical_json(obj)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)
    data = text.encode("utf-8")
    return {"path": str(p), "bytes": len(data), "sha256": sha256_bytes(data)}


def append_event(path, event, *, extra=None):
    rec = {
        "task": TASK_ID,
        "banner": BANNER,
        "stamp": STAMP,
        "protocol_banner": PROTOCOL_BANNER,
        "event": event,
        "ts": utc_now(),
    }
    if extra:
        rec.update(extra)
    assert_aggregate_only(rec)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, sort_keys=True, ensure_ascii=True) + "\n"
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
    print(line.rstrip("\n"), flush=True)
    return rec


def assert_aggregate_only(obj, _path="$"):
    """Reject anything that looks like per-patient rows/ids or label arrays."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            lk = str(k).lower()
            if lk in BANNED_KEYS:
                raise RecheckError("aggregate_only_violation", {"key": lk, "at": _path})
            assert_aggregate_only(v, _path + "." + str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_aggregate_only(v, _path + f"[{i}]")
    elif isinstance(obj, str):
        if PATIENT_ID_RE.search(obj):
            raise RecheckError("aggregate_only_violation", {"pattern": "patient_id", "at": _path})
        if IMAGE_ID_RE.search(obj):
            raise RecheckError("aggregate_only_violation", {"pattern": "image_id", "at": _path})
    elif isinstance(obj, (np.integer,)):
        return
    elif isinstance(obj, (np.floating,)):
        return
    elif isinstance(obj, (bool, int, float)) or obj is None:
        return


# --------------------------------------------------------------------------- #
# AUROC: independent rank-based Mann-Whitney (average ranks for ties)
# --------------------------------------------------------------------------- #
def auroc_rank(y, s):
    """Rank-based Mann-Whitney AUROC with average ranks for ties.

    Ties count one-half. Returns 0.5 when one class is absent (documented rule).
    """
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or y.shape != s.shape:
        raise RecheckError("auroc_shape_mismatch", {"y_shape": list(y.shape), "s_shape": list(s.shape)})
    n = int(s.size)
    if n == 0:
        raise RecheckError("auroc_empty", {})
    if not np.all(np.isfinite(s)):
        raise RecheckError("auroc_nonfinite_score", {})
    if np.any((y != 0) & (y != 1)):
        raise RecheckError("auroc_nonbinary_label", {})
    n1 = int(y.sum())
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    change = np.empty(n, dtype=bool)
    change[0] = True
    if n > 1:
        change[1:] = ss[1:] != ss[:-1]
    gid = np.cumsum(change) - 1
    counts = np.bincount(gid)
    starts = np.zeros(counts.size, dtype=np.int64)
    starts[1:] = np.cumsum(counts)[:-1]
    # 1-based average rank within each tie group: start + (count + 1) / 2
    ranks = starts[gid].astype(np.float64) + (counts[gid].astype(np.float64) + 1.0) / 2.0
    sum_pos = float(ranks[ys == 1].sum())
    return float((sum_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auroc_empirical_trapezoid(y, s):
    """Independent empirical-ROC trapezoid AUROC (diagnostic arithmetic emulation).

    This is NOT the rank-based estimator; it is a secondary, self-contained
    reimplementation of the classic ROC-curve trapezoid arithmetic used only to
    diagnose whether any last-ulp difference in bootstrap endpoints comes from
    floating-point association order. It never imports sklearn.
    """
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or y.shape != s.shape:
        raise RecheckError("auroc_shape_mismatch", {})
    n = int(s.size)
    if n == 0:
        raise RecheckError("auroc_empty", {})
    if not np.all(np.isfinite(s)):
        raise RecheckError("auroc_nonfinite_score", {})
    if np.any((y != 0) & (y != 1)):
        raise RecheckError("auroc_nonbinary_label", {})
    n1 = int(y.sum())
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    ss = s[order]
    distinct = np.nonzero(np.diff(ss))[0]
    threshold_idxs = np.concatenate([distinct, np.asarray([n - 1], dtype=np.int64)]).astype(np.float64)
    yf = ys.astype(np.float64)
    tps = np.cumsum(yf)[threshold_idxs.astype(np.int64)]
    fps = 1.0 + threshold_idxs - tps
    if fps.shape[0] > 2:
        opt = np.where(
            np.concatenate(
                [
                    np.asarray([True]),
                    np.logical_or(np.diff(fps, 2), np.diff(tps, 2)),
                    np.asarray([True]),
                ]
            )
        )[0]
        fps = fps[opt]
        tps = tps[opt]
    tps = np.concatenate([np.asarray([0.0]), tps])
    fps = np.concatenate([np.asarray([0.0]), fps])
    fpr = fps / fps[-1]
    tpr = tps / tps[-1]
    direction = 1.0 if fpr[-1] >= fpr[0] else -1.0
    return float(direction * np.trapezoid(tpr, fpr))


# --------------------------------------------------------------------------- #
# Metadata parser (independent label and cohort reconstruction; fail-closed)
# --------------------------------------------------------------------------- #
def parse_metadata_csv(raw, *, expected_bytes=METADATA_BYTES, expected_sha256=METADATA_SHA256,
                       expected_counts=None):
    """Parse metadata.csv bytes, rebuild patient labels/cohort, assert counts."""
    if expected_bytes is not None and len(raw) != int(expected_bytes):
        raise RecheckError("metadata_bytes_mismatch",
                           {"expected": int(expected_bytes), "observed": len(raw)})
    got_sha = sha256_bytes(raw)
    if expected_sha256 is not None and got_sha != expected_sha256:
        raise RecheckError("metadata_sha256_mismatch",
                           {"expected": expected_sha256, "observed": got_sha})
    try:
        text = raw.decode("utf-8-sig")
    except Exception:
        raise RecheckError("metadata_not_utf8", {})
    rd = csv.reader(io.StringIO(text))
    all_rows = list(rd)
    if not all_rows:
        raise RecheckError("metadata_empty", {})
    header = [h.strip() for h in all_rows[0]]
    col = {}
    for i, name in enumerate(header):
        col.setdefault(name, i)
    missing = [c for c in REQUIRED_METADATA_COLUMNS if c not in col]
    if missing:
        raise RecheckError("metadata_columns_missing", {"missing": missing})

    seen_img = set()
    images = []
    for line_no, row in enumerate(all_rows[1:], start=2):
        if len(row) == 0:
            continue
        if len(row) != len(header):
            raise RecheckError("metadata_ragged_row", {"line": line_no})
        pid = row[col["patient_id"]].strip()
        iid = row[col["img_id"]].strip()
        diag = row[col["diagnostic"]].strip().upper()
        bio_raw = row[col["biopsed"]].strip().lower()
        if not pid or not iid or not diag or not bio_raw:
            raise RecheckError("metadata_missing_value", {"line": line_no})
        if diag not in ALL_DIAGNOSTICS:
            raise RecheckError("unknown_diagnostic_class", {"line": line_no})
        if bio_raw in TRUE_STRINGS:
            bio = True
        elif bio_raw in FALSE_STRINGS:
            bio = False
        else:
            raise RecheckError("metadata_bad_biopsed_value", {"line": line_no})
        if iid in seen_img:
            raise RecheckError("metadata_duplicate_image_key", {"line": line_no})
        seen_img.add(iid)
        images.append((pid, diag, bio))

    if not images:
        raise RecheckError("metadata_no_rows", {})

    per_patient = {}
    for pid, diag, bio in images:
        per_patient.setdefault(pid, []).append((diag, bio))

    full_ids = sorted(per_patient.keys())
    n_patients = len(full_ids)
    label_full = {}
    biopsied_patient = {}
    label_bio = {}
    mixed_mal_ben = 0
    mixed_bio = 0
    neg_diag = {}
    for pid in full_ids:
        imgs = per_patient[pid]
        has_pos = any(d in POSITIVE_DIAGNOSTICS for d, _ in imgs)
        has_neg = any(d in NEGATIVE_DIAGNOSTICS for d, _ in imgs)
        label_full[pid] = 1 if has_pos else 0
        is_bio = any(b for _, b in imgs)
        biopsied_patient[pid] = is_bio
        bio_imgs = [(d, b) for d, b in imgs if b]
        label_bio[pid] = 1 if any(d in POSITIVE_DIAGNOSTICS for d, _ in bio_imgs) else 0
        if has_pos and has_neg:
            mixed_mal_ben += 1
        has_bio = any(b for _, b in imgs)
        has_nonbio = any(not b for _, b in imgs)
        if has_bio and has_nonbio:
            mixed_bio += 1
        if label_full[pid] == 0:
            ben_counts = {}
            for d, _ in imgs:
                if d not in NEGATIVE_DIAGNOSTICS:
                    raise RecheckError("negative_patient_has_malignant_diagnostic", {})
                ben_counts[d] = ben_counts.get(d, 0) + 1
            max_n = max(ben_counts.values())
            candidates = sorted(d for d, n in ben_counts.items() if n == max_n)
            neg_diag[pid] = candidates[0]

    restricted_ids = [pid for pid in full_ids if biopsied_patient[pid]]
    restricted_set = set(restricted_ids)

    n_images = len(images)
    n_biopsied_images = int(sum(1 for _, _, b in images if b))
    n_pos = int(sum(label_full[p] for p in full_ids))
    n_neg = n_patients - n_pos
    n_bio_patients = len(restricted_ids)
    n_bio_pos = int(sum(label_full[p] for p in restricted_ids))
    n_bio_neg = n_bio_patients - n_bio_pos
    n_removed = n_neg - n_bio_neg
    n_retained = n_bio_neg
    n_images_a_restricted = int(sum(len(per_patient[p]) for p in restricted_ids))
    disagreements = int(sum(1 for p in restricted_ids if label_bio[p] != label_full[p]))

    counts = {
        "n_patients": int(n_patients),
        "n_images": int(n_images),
        "n_positive_patients": int(n_pos),
        "n_negative_patients": int(n_neg),
        "n_biopsied_images": int(n_biopsied_images),
        "n_biopsied_patients": int(n_bio_patients),
        "n_biopsied_positive_patients": int(n_bio_pos),
        "n_biopsied_negative_patients": int(n_bio_neg),
        "n_removed_negatives": int(n_removed),
        "n_retained_negatives": int(n_retained),
        "n_images_a_restricted": int(n_images_a_restricted),
        "n_label_disagreements_biopsied_vs_all": int(disagreements),
        "n_mixed_malignant_benign_patients": int(mixed_mal_ben),
        "n_mixed_biopsied_patients": int(mixed_bio),
    }
    checks = {}
    if expected_counts is not None:
        for k, v in expected_counts.items():
            if k not in counts:
                raise RecheckError("cohort_expected_key_unknown", {"key": k})
            ok = counts[k] == int(v)
            checks[k] = {"expected": int(v), "observed": int(counts[k]), "ok": bool(ok)}
            if not ok:
                raise RecheckError("cohort_count_mismatch",
                                   {"field": k, "expected": int(v), "observed": int(counts[k])})

    labels_full = np.asarray([label_full[p] for p in full_ids], dtype=np.int64)
    labels_restricted = np.asarray([label_full[p] for p in restricted_ids], dtype=np.int64)
    biopsied_mask_full = np.asarray([biopsied_patient[p] for p in full_ids], dtype=bool)
    full_to_res = np.full(len(full_ids), -1, dtype=np.int64)
    res_index = {pid: i for i, pid in enumerate(restricted_ids)}
    for i, pid in enumerate(full_ids):
        if pid in res_index:
            full_to_res[i] = res_index[pid]
    neg_diag_full = [neg_diag.get(pid) for pid in full_ids]

    return {
        "metadata_sha256": got_sha,
        "metadata_bytes": len(raw),
        "metadata_header_columns": header,
        "metadata_columns_read": list(REQUIRED_METADATA_COLUMNS),
        "counts": counts,
        "expected_counts": dict(expected_counts) if expected_counts is not None else None,
        "counts_checks": checks,
        "canonical_full": full_ids,
        "canonical_restricted": restricted_ids,
        "labels_full": labels_full,
        "labels_restricted": labels_restricted,
        "biopsied_mask_full": biopsied_mask_full,
        "full_to_res": full_to_res,
        "negative_diagnosis_full": neg_diag_full,
        "rules": {
            "unit": "patient",
            "image_positive_rule": "diagnostic in {BCC,SCC,MEL}",
            "image_negative_rule": "diagnostic in {ACK,NEV,SEK}",
            "patient_positive_rule": "any included image positive",
            "biopsied_mask_rule": "biopsed column parsed as bool (true/1/1.0/yes/y/t vs false/0/0.0/no/n/f); fail-closed on unknown",
            "patient_label_rebuilt_from_biopsied_images": "any biopsied image positive (asserted 0 disagreements vs all-image label)",
            "negative_patient_diagnosis_rule": "most frequent benign diagnostic among that patient's images; ties broken by lexicographically smallest diagnostic string",
            "canonical_order": "patient_id strings sorted ascending; restricted subset in the same relative order",
        },
    }


# --------------------------------------------------------------------------- #
# Score-file parser (label-free per-patient scores; fail-closed)
# --------------------------------------------------------------------------- #
def parse_score_gz(path, *, backbone, salt, pooling, full_ids_set, restricted_ids_set,
                   expected_arm_counts=None, expected_rows=EXPECTED_SCORE_ROWS):
    """Parse and validate one label-free score file; return arm -> {patient_id: score}."""
    expected_arm_counts = EXPECTED_ARM_ROWS if expected_arm_counts is None else expected_arm_counts
    p = Path(path)
    raw = p.read_bytes()
    sha = sha256_bytes(raw)
    try:
        with gzip.open(io.BytesIO(raw), "rt", encoding="utf-8", newline="") as fh:
            rd = csv.reader(fh)
            header = next(rd, None)
            if header is None:
                raise RecheckError("score_file_empty", {"file": p.name})
            header = [h.strip() for h in header]
            if header != SCORE_HEADER:
                raise RecheckError("score_header_mismatch", {"file": p.name, "header": header})
            arm_maps = {arm: {} for arm in ARMS}
            n_rows = 0
            for line_no, row in enumerate(rd, start=2):
                if len(row) == 0:
                    continue
                if len(row) != len(SCORE_HEADER):
                    raise RecheckError("score_ragged_row", {"file": p.name, "line": line_no})
                pid = row[0].strip()
                arm = row[1].strip()
                part = row[2].strip()
                pool = row[3].strip()
                bb = row[4].strip()
                score_s = row[5].strip()
                if not pid:
                    raise RecheckError("score_missing_patient_key", {"file": p.name, "line": line_no})
                if arm not in ARMS:
                    raise RecheckError("score_unknown_arm", {"file": p.name, "line": line_no, "arm": arm})
                if part != salt or pool != pooling or bb != backbone:
                    raise RecheckError("score_coordinate_mismatch",
                                       {"file": p.name, "line": line_no,
                                        "expected": [backbone, salt, pooling],
                                        "observed": [bb, part, pool]})
                try:
                    val = float(score_s)
                except Exception:
                    raise RecheckError("score_not_numeric", {"file": p.name, "line": line_no})
                if not math.isfinite(val):
                    raise RecheckError("score_nonfinite", {"file": p.name, "line": line_no})
                if pid in arm_maps[arm]:
                    raise RecheckError("score_duplicate_patient_in_arm",
                                       {"file": p.name, "line": line_no, "arm": arm})
                arm_maps[arm][pid] = val
                n_rows += 1
    except RecheckError:
        raise
    except Exception:
        raise RecheckError("score_gzip_or_parse_error", {"file": p.name})

    if expected_rows is not None and n_rows != int(expected_rows):
        raise RecheckError("score_row_count_mismatch",
                           {"file": p.name, "expected": int(expected_rows), "observed": n_rows})
    arm_counts = {arm: len(arm_maps[arm]) for arm in ARMS}
    for arm in ARMS:
        if arm_counts[arm] != int(expected_arm_counts[arm]):
            raise RecheckError("score_arm_count_mismatch",
                               {"file": p.name, "arm": arm,
                                "expected": int(expected_arm_counts[arm]),
                                "observed": arm_counts[arm]})
    if set(arm_maps["A"]) != set(full_ids_set):
        raise RecheckError("score_A_patient_set_mismatch", {"file": p.name})
    for arm in ("A_restricted", "B", "C"):
        if set(arm_maps[arm]) != set(restricted_ids_set):
            raise RecheckError("score_restricted_patient_set_mismatch", {"file": p.name, "arm": arm})
    return {
        "name": p.name,
        "path": str(p),
        "backbone": backbone,
        "salt": salt,
        "pooling": pooling,
        "sha256": sha,
        "bytes": len(raw),
        "n_rows": int(n_rows),
        "arm_counts": arm_counts,
        "arms": arm_maps,
    }


# --------------------------------------------------------------------------- #
# Mechanism identity (pre-specified)
# --------------------------------------------------------------------------- #
def compute_mechanism(cohort, A_scores_full, delta_select, *, tol=TOL_IDENTITY):
    """Compute AUC(pos vs removed neg), AUC(pos vs retained neg), diagnosis contrast, identity check.

    Raises RecheckError('mechanism_identity_violation') when the residual exceeds tol.
    """
    A = np.asarray(A_scores_full, dtype=np.float64)
    y = cohort["labels_full"]
    bio = cohort["biopsied_mask_full"]
    neg_diag = cohort["negative_diagnosis_full"]
    n_pos = int((y == 1).sum())
    n_rem = int(((y == 0) & (~bio)).sum())
    n_ret = int(((y == 0) & bio).sum())
    n_pos_ret = int(((y == 1) & bio).sum())
    if n_pos_ret != n_pos:
        raise RecheckError("mechanism_identity_not_applicable",
                           {"n_positives": n_pos, "n_positives_retained": n_pos_ret})
    pos_mask = y == 1
    rem_mask = (y == 0) & (~bio)
    ret_mask = (y == 0) & bio
    auc_all = auroc_rank(y, A)
    y_rem = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_rem, dtype=np.int64)])
    s_rem = np.concatenate([A[pos_mask], A[rem_mask]])
    y_ret = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_ret, dtype=np.int64)])
    s_ret = np.concatenate([A[pos_mask], A[ret_mask]])
    auc_removed = auroc_rank(y_rem, s_rem)
    auc_retained = auroc_rank(y_ret, s_ret)
    frac_removed = float(n_rem) / float(n_rem + n_ret)
    identity_estimate = float(frac_removed * (auc_removed - auc_retained))
    residual = float(delta_select - identity_estimate)
    if not math.isfinite(residual) or abs(residual) > tol:
        raise RecheckError("mechanism_identity_violation",
                           {"residual": residual, "tolerance": float(tol),
                            "delta_select": float(delta_select),
                            "identity_estimate": identity_estimate})

    by_diag = {}
    for d in NEGATIVE_DIAGNOSTICS:
        rem_d = np.asarray([bool(rem_mask[i] and neg_diag[i] == d) for i in range(len(y))], dtype=bool)
        ret_d = np.asarray([bool(ret_mask[i] and neg_diag[i] == d) for i in range(len(y))], dtype=bool)
        n_rd = int(rem_d.sum())
        n_td = int(ret_d.sum())
        mean_rem = float(A[rem_d].mean()) if n_rd > 0 else None
        mean_ret = float(A[ret_d].mean()) if n_td > 0 else None
        if n_rd > 0 and n_pos > 0:
            y_r = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_rd, dtype=np.int64)])
            s_r = np.concatenate([A[pos_mask], A[rem_d]])
            auc_r = auroc_rank(y_r, s_r)
        else:
            auc_r = None
        if n_td > 0 and n_pos > 0:
            y_t = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_td, dtype=np.int64)])
            s_t = np.concatenate([A[pos_mask], A[ret_d]])
            auc_t = auroc_rank(y_t, s_t)
        else:
            auc_t = None
        by_diag[d] = {
            "n_removed": n_rd,
            "n_retained": n_td,
            "mean_score_removed": mean_rem,
            "mean_score_retained": mean_ret,
            "auc_pos_vs_removed": auc_r,
            "auc_pos_vs_retained": auc_t,
        }
    return {
        "auc_pos_vs_all_neg": float(auc_all),
        "auc_pos_vs_removed_neg": float(auc_removed),
        "auc_pos_vs_retained_neg": float(auc_retained),
        "fraction_removed": frac_removed,
        "identity_estimate": identity_estimate,
        "identity_residual": residual,
        "identity_tolerance": float(tol),
        "identity_applicable": True,
        "n_positives": n_pos,
        "n_positives_retained": n_pos_ret,
        "n_removed_negatives": n_rem,
        "n_retained_negatives": n_ret,
        "n_total_negatives": n_rem + n_ret,
        "by_negative_diagnosis": by_diag,
        "negative_patient_diagnosis_rule": cohort["rules"]["negative_patient_diagnosis_rule"],
    }


def _scores_aligned(score_map, ids):
    return np.asarray([score_map[pid] for pid in ids], dtype=np.float64)


def compute_config_metrics(cohort, arms_scores, backbone, salt, pooling="max", *,
                           tol_identity=TOL_IDENTITY, tol_ar_eq=TOL_A_RESTRICTED_EQ):
    """Recompute all aggregate metrics for one max-pooling config from raw scores."""
    full_ids = cohort["canonical_full"]
    res_ids = cohort["canonical_restricted"]
    y = cohort["labels_full"]
    yr = cohort["labels_restricted"]
    A = _scores_aligned(arms_scores["A"], full_ids)
    AR = _scores_aligned(arms_scores["A_restricted"], res_ids)
    B = _scores_aligned(arms_scores["B"], res_ids)
    C = _scores_aligned(arms_scores["C"], res_ids)
    auroc_A = auroc_rank(y, A)
    auroc_AR = auroc_rank(yr, AR)
    auroc_B = auroc_rank(yr, B)
    auroc_C = auroc_rank(yr, C)
    delta_select = float(auroc_A - auroc_AR)
    delta_images = float(auroc_AR - auroc_B)
    delta_train = float(auroc_B - auroc_C)

    max_ar_diff = 0.0
    A_map = arms_scores["A"]
    AR_map = arms_scores["A_restricted"]
    for pid in res_ids:
        d = abs(float(A_map[pid]) - float(AR_map[pid]))
        if d > max_ar_diff:
            max_ar_diff = d
    if max_ar_diff > tol_ar_eq:
        raise RecheckError("a_restricted_score_mismatch",
                           {"config": f"{backbone}__{salt}__{pooling}", "max_abs_diff": max_ar_diff,
                            "tolerance": float(tol_ar_eq)})

    mech = compute_mechanism(cohort, A, delta_select, tol=tol_identity)
    A_restricted_scores_from_A = _scores_aligned(A_map, res_ids)
    delta_select_from_A_scores = float(auroc_rank(y, A) - auroc_rank(yr, A_restricted_scores_from_A))
    return {
        "config_id": f"{backbone}__{salt}__{pooling}",
        "backbone": backbone,
        "salt": salt,
        "pooling": pooling,
        "auroc_A": float(auroc_A),
        "auroc_A_restricted": float(auroc_AR),
        "auroc_B": float(auroc_B),
        "auroc_C": float(auroc_C),
        "delta_select": delta_select,
        "delta_images": delta_images,
        "delta_train": delta_train,
        "delta_select_from_A_scores": delta_select_from_A_scores,
        "a_vs_a_restricted_max_abs_diff": float(max_ar_diff),
        "mechanism": mech,
    }


# --------------------------------------------------------------------------- #
# Protocol bootstrap (§4.2 CI)
# --------------------------------------------------------------------------- #
def protocol_bootstrap(cohort, per_partition_arms, *, metric_fn=auroc_rank,
                       estimands=ESTIMANDS, n_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED,
                       partitions=None):
    """Independent implementation of the §4.2 protocol patient bootstrap.

    Draw spec (documented in the engine's bootstrap JSON):
      seed 20261220; 5,000 draws; canonical patient order = 1,373 patients sorted
      ascending by patient_id string, restricted subset in same relative order;
      np.random.default_rng(seed); per draw idx = rng.integers(0, n_patients_full,
      size=n_patients_full); same idx across all partitions and estimands;
      restricted = resampled patients belonging to the 783 (multiplicity preserved);
      per-draw estimate = mean over the 10 partitions; draws lacking a class in a
      needed resampled set are dropped and counted per estimand; 95% percentile
      [np.percentile(vals, 2.5), np.percentile(vals, 97.5)] (linear).
    """
    if partitions is None:
        partitions = list(per_partition_arms.keys())
    partitions = list(partitions)
    full_ids = cohort["canonical_full"]
    res_ids = cohort["canonical_restricted"]
    n_full = len(full_ids)
    n_res = len(res_ids)
    y = cohort["labels_full"].astype(np.int64)
    yr = cohort["labels_restricted"].astype(np.int64)
    full_to_res = cohort["full_to_res"].astype(np.int64)
    if full_to_res.shape[0] != n_full:
        raise RecheckError("bootstrap_mapping_shape", {})
    if int((full_to_res >= 0).sum()) != n_res:
        raise RecheckError("bootstrap_mapping_count", {})
    # sanity: restricted labels must equal full labels on restricted positions
    if not np.array_equal(y[full_to_res >= 0], yr):
        raise RecheckError("bootstrap_label_mismatch", {})

    estimands = tuple(estimands)
    for e in estimands:
        if e not in ESTIMANDS:
            raise RecheckError("bootstrap_unknown_estimand", {"estimand": e})

    def _arm_arrays(salt):
        arms = per_partition_arms[salt]
        return arms["A"], arms["A_restricted"], arms["B"], arms["C"]

    # points on the unresampled data
    per_partition_point = {e: {} for e in estimands}
    for salt in partitions:
        Aa, ARa, Ba, Ca = _arm_arrays(salt)
        if "delta_select" in estimands:
            per_partition_point["delta_select"][salt] = float(metric_fn(y, Aa) - metric_fn(yr, ARa))
        if "delta_images" in estimands:
            per_partition_point["delta_images"][salt] = float(metric_fn(yr, ARa) - metric_fn(yr, Ba))
        if "delta_train" in estimands:
            per_partition_point["delta_train"][salt] = float(metric_fn(yr, Ba) - metric_fn(yr, Ca))
    point = {}
    for e in estimands:
        vals_p = [per_partition_point[e][s] for s in partitions]
        point[e] = float(np.mean(vals_p)) if vals_p else None

    A_parts = [per_partition_arms[s]["A"] for s in partitions]
    AR_parts = [per_partition_arms[s]["A_restricted"] for s in partitions]
    B_parts = [per_partition_arms[s]["B"] for s in partitions]
    C_parts = [per_partition_arms[s]["C"] for s in partitions]

    rng = np.random.default_rng(int(seed))
    vals = {e: [] for e in estimands}
    dropped = {e: 0 for e in estimands}
    need_sel = "delta_select" in estimands
    need_img = "delta_images" in estimands
    need_tr = "delta_train" in estimands

    for _ in range(int(n_draws)):
        idx = rng.integers(0, n_full, size=n_full)
        yf_draw = y[idx]
        res_pos_all = full_to_res[idx]
        member = res_pos_all >= 0
        pos_r = res_pos_all[member]
        yr_draw = yr[pos_r] if pos_r.size else np.zeros(0, dtype=np.int64)
        full_both = int(yf_draw.min()) != int(yf_draw.max())
        res_both = bool(pos_r.size > 0 and int(yr_draw.min()) != int(yr_draw.max()))
        if not res_both:
            for e in estimands:
                dropped[e] += 1
            continue
        d_sel = []
        d_img = []
        d_tr = []
        for p_i in range(len(partitions)):
            sf_draw = A_parts[p_i][idx]
            sr_ar = AR_parts[p_i][pos_r]
            sr_b = B_parts[p_i][pos_r]
            m_ar = float(metric_fn(yr_draw, sr_ar))
            m_b = float(metric_fn(yr_draw, sr_b))
            if need_sel and full_both:
                m_af = float(metric_fn(yf_draw, sf_draw))
                d_sel.append(m_af - m_ar)
            if need_img:
                d_img.append(m_ar - m_b)
            if need_tr:
                m_c = float(metric_fn(yr_draw, C_parts[p_i][pos_r]))
                d_tr.append(m_b - m_c)
        for e in estimands:
            if e == "delta_select":
                if not full_both:
                    dropped[e] += 1
                    continue
                arr_d = d_sel
            elif e == "delta_images":
                arr_d = d_img
            else:
                arr_d = d_tr
            if len(arr_d) != len(partitions):
                raise RecheckError("bootstrap_internal_length", {"estimand": e})
            vals[e].append(float(np.mean(arr_d)))

    out = {}
    for e in estimands:
        arr = np.asarray(vals[e], dtype=np.float64)
        if arr.size > 0:
            lo = float(np.percentile(arr, 2.5))
            hi = float(np.percentile(arr, 97.5))
            ci = [lo, hi]
        else:
            ci = None
        out[e] = {
            "ci": ci,
            "n_used": int(arr.size),
            "n_dropped": int(dropped[e]),
            "n_draws": int(n_draws),
            "seed": int(seed),
            "point": point[e],
            "per_partition_point": {s: float(per_partition_point[e][s]) for s in partitions},
        }
    return out


# --------------------------------------------------------------------------- #
# Sign summaries
# --------------------------------------------------------------------------- #
def sign_summary(per_partition_values, partitions=None):
    if partitions is None:
        partitions = list(per_partition_values.keys())
    vals = [float(per_partition_values[s]) for s in partitions]
    pos = int(sum(1 for v in vals if v > 0))
    neg = int(sum(1 for v in vals if v < 0))
    zero = int(sum(1 for v in vals if v == 0))
    mean_v = float(np.mean(vals)) if vals else None
    sign = 1 if (mean_v is not None and mean_v > 0) else (-1 if (mean_v is not None and mean_v < 0) else 0)
    return {
        "mean_delta_select": mean_v,
        "sign": int(sign),
        "n_positive": pos,
        "n_negative": neg,
        "n_zero": zero,
        "n_partitions": len(vals),
        "at_least_8_of_10_positive": bool(pos >= 8),
        "per_partition": {s: float(per_partition_values[s]) for s in partitions},
    }


# --------------------------------------------------------------------------- #
# VM-side run (private Kaggle CPU kernel)
# --------------------------------------------------------------------------- #
def _find_metadata_file(input_root):
    root = Path(input_root)
    cands = []
    direct = root / METADATA_MEMBER
    if direct.is_file():
        cands.append(direct)
    for p in root.rglob(METADATA_MEMBER):
        if p.is_file() and p not in cands:
            cands.append(p)
    if len(cands) != 1:
        raise RecheckError("metadata_file_count", {"n": len(cands)})
    return cands[0]


def _find_score_files(input_root, backbones=None, partitions=None, poolings=None):
    backbones = tuple(BACKBONES if backbones is None else backbones)
    partitions = tuple(ALL_PARTITIONS if partitions is None else partitions)
    poolings = tuple(POOLINGS if poolings is None else poolings)
    root = Path(input_root)
    pattern = re.compile(
        r"^(?P<bb>" + "|".join(re.escape(b) for b in backbones) + r")"
        r"__(?P<salt>" + "|".join(re.escape(s) for s in partitions) + r")"
        r"__(?P<pool>" + "|".join(re.escape(p) for p in poolings) + r")"
        r"(?:\.csv\.gz|\.bin|\.csv\.gz\.bin)$")
    found = {}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        m = pattern.match(p.name)
        if not m:
            continue
        key = (m.group("bb"), m.group("salt"), m.group("pool"))
        if key in found:
            raise RecheckError("score_file_duplicate", {"name": p.name})
        found[key] = p
    expected = {(b, s, p) for b in backbones for s in partitions for p in poolings}
    missing = sorted(f"{b}__{s}__{p}" for (b, s, p) in expected - set(found.keys()))
    extra = sorted(str(v.name) for k, v in found.items() if k not in expected)
    if missing or extra:
        raise RecheckError("score_file_set_mismatch", {"missing": missing, "extra": extra})
    return found


def default_kernel_config():
    return {
        "metadata_bytes": METADATA_BYTES,
        "metadata_sha256": METADATA_SHA256,
        "expected_counts": dict(EXPECTED_COUNTS),
        "backbones": list(BACKBONES),
        "partitions": list(P0_PARTITIONS),
        "all_partitions": list(ALL_PARTITIONS),
        "poolings": list(POOLINGS),
        "expected_arm_rows": dict(EXPECTED_ARM_ROWS),
        "expected_rows": EXPECTED_SCORE_ROWS,
        "n_expected_score_files": EXPECTED_N_SCORE_FILES,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }


def kernel_run(input_root=None, workdir=None, out_root=None, config=None):
    """Run the independent recheck on the VM. Writes aggregate outputs only."""
    cfg = default_kernel_config()
    if config:
        cfg.update(config)
    backbones = list(cfg["backbones"])
    partitions = list(cfg["partitions"])
    all_parts = list(cfg["all_partitions"])
    poolings = list(cfg["poolings"])
    exp_arm_rows = dict(cfg["expected_arm_rows"])
    exp_rows = int(cfg["expected_rows"])
    n_expected_score_files = int(cfg["n_expected_score_files"])
    nb_draws = int(cfg["bootstrap_draws"])
    nb_seed = int(cfg["bootstrap_seed"])
    started = time.time()
    started_utc = utc_now()
    if input_root is None:
        input_root = "/kaggle/input" if Path("/kaggle/input").is_dir() else os.environ.get("K9_INPUT_ROOT")
    if workdir is None:
        workdir = "/kaggle/working" if Path("/kaggle/working").is_dir() else os.environ.get("K9_WORKDIR", ".")
    if out_root is None:
        out_dir = Path(workdir) / "out"
    else:
        out_dir = Path(out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "events.jsonl"
    if events_path.exists():
        events_path.unlink()
    append_event(events_path, "start", extra={
        "input_root_present": bool(input_root and Path(input_root).is_dir()),
        "wall_cap_s": float(WALL_CAP_S),
        "estimate_s": float(EST_SECONDS),
    })
    result = None
    try:
        if not input_root or not Path(input_root).is_dir():
            raise RecheckError("input_root_missing", {"input_root": str(input_root)})
        # 1. metadata + cohort
        mpath = _find_metadata_file(input_root)
        raw = mpath.read_bytes()
        cohort = parse_metadata_csv(raw, expected_bytes=cfg["metadata_bytes"],
                                    expected_sha256=cfg["metadata_sha256"],
                                    expected_counts=cfg["expected_counts"])
        append_event(events_path, "metadata_verified", extra={
            "metadata_sha256": cohort["metadata_sha256"],
            "metadata_bytes": cohort["metadata_bytes"],
        })
        append_event(events_path, "cohort_verified", extra=dict(cohort["counts"]))
        full_ids_set = set(cohort["canonical_full"])
        restricted_ids_set = set(cohort["canonical_restricted"])

        # 2. score files (all validated; max + mean poolings, all 4 backbones)
        found = _find_score_files(input_root, backbones=backbones, partitions=all_parts,
                                  poolings=poolings)
        parsed_all = {}
        score_records = []
        for (bb, salt, pool) in sorted(found.keys()):
            parsed = parse_score_gz(found[(bb, salt, pool)], backbone=bb, salt=salt, pooling=pool,
                                    full_ids_set=full_ids_set, restricted_ids_set=restricted_ids_set,
                                    expected_arm_counts=exp_arm_rows, expected_rows=exp_rows)
            parsed_all[(bb, salt, pool)] = parsed
            score_records.append({
                "name": f"{bb}__{salt}__{pool}.csv.gz",
                "stored_filename": parsed["name"],
                "backbone": bb,
                "salt": salt,
                "pooling": pool,
                "sha256": parsed["sha256"],
                "bytes": parsed["bytes"],
                "n_rows": parsed["n_rows"],
                "arm_counts": parsed["arm_counts"],
            })
        append_event(events_path, "score_files_loaded", extra={
            "n_score_files": len(score_records),
            "n_max_files": int(sum(1 for r in score_records if r["pooling"] == "max")),
            "n_mean_files": int(sum(1 for r in score_records if r["pooling"] == "mean")),
            "n_rows_each": exp_rows,
        })

        # 3. per-config metrics for backbones x p0-split partitions x poolings
        per_config = {}
        for bb in backbones:
            for salt in partitions:
                for pooling in poolings:
                    cid = f"{bb}__{salt}__{pooling}"
                    arms = parsed_all[(bb, salt, pooling)]["arms"]
                    per_config[cid] = compute_config_metrics(cohort, arms, bb, salt, pooling)
        append_event(events_path, "metrics_done", extra={
            "n_configs": len(per_config),
            "max_identity_residual": float(max(abs(c["mechanism"]["identity_residual"])
                                               for c in per_config.values())),
        })

        # 4. sign summaries (primary + every backbone x pooling)
        primary_bb = backbones[0]
        primary_pooling = "max"
        summaries = {}
        for bb in backbones:
            for pooling in poolings:
                key = f"{bb}__{pooling}"
                per_part = {s: per_config[f"{bb}__{s}__{pooling}"]["delta_select"]
                            for s in partitions}
                summ = sign_summary(per_part, partitions)
                summ["delta_images_mean"] = float(np.mean(
                    [per_config[f"{bb}__{s}__{pooling}"]["delta_images"] for s in partitions]))
                summ["delta_train_mean"] = float(np.mean(
                    [per_config[f"{bb}__{s}__{pooling}"]["delta_train"] for s in partitions]))
                summaries[key] = summ
        primary_summary = summaries[f"{primary_bb}__{primary_pooling}"]

        # 5. protocol bootstrap: rank metric for all backbones x poolings;
        #    trapezoid arithmetic emulation diagnostic for the primary only.
        boot = {}
        full_ids = cohort["canonical_full"]
        res_ids = cohort["canonical_restricted"]

        def _arms_arrays(bb, salt, pooling):
            sm = parsed_all[(bb, salt, pooling)]["arms"]
            return {
                "A": _scores_aligned(sm["A"], full_ids),
                "A_restricted": _scores_aligned(sm["A_restricted"], res_ids),
                "B": _scores_aligned(sm["B"], res_ids),
                "C": _scores_aligned(sm["C"], res_ids),
            }

        for bb in backbones:
            for pooling in poolings:
                key = f"{bb}__{pooling}"
                per_partition_arms = {salt: _arms_arrays(bb, salt, pooling)
                                      for salt in partitions}
                boot[key] = protocol_bootstrap(cohort, per_partition_arms,
                                               metric_fn=auroc_rank,
                                               estimands=ESTIMANDS, n_draws=nb_draws,
                                               seed=nb_seed, partitions=partitions)
                append_event(events_path, "bootstrap_rank_done", extra={
                    "key": key,
                    "delta_select_ci": boot[key]["delta_select"]["ci"],
                    "n_used": boot[key]["delta_select"]["n_used"],
                    "n_dropped": boot[key]["delta_select"]["n_dropped"],
                })
        per_partition_arms_primary = {
            salt: _arms_arrays(primary_bb, salt, primary_pooling)
            for salt in partitions}
        boot_diag = protocol_bootstrap(cohort, per_partition_arms_primary,
                                       metric_fn=auroc_empirical_trapezoid,
                                       estimands=ESTIMANDS, n_draws=nb_draws,
                                       seed=nb_seed, partitions=partitions)
        append_event(events_path, "bootstrap_diagnostic_done", extra={
            "key": f"{primary_bb}__{primary_pooling}",
            "metric": "empirical_trapezoid_emulation",
            "delta_select_ci": boot_diag["delta_select"]["ci"],
        })

        finished = time.time()
        elapsed = float(finished - started)
        result = {
            "task": TASK_ID,
            "banner": BANNER,
            "stamp": STAMP,
            "protocol_banner": PROTOCOL_BANNER,
            "protocol_sha256": PROTOCOL_SHA256,
            "metadata_sha256": cohort["metadata_sha256"],
            "metadata_bytes": cohort["metadata_bytes"],
            "metadata_header_columns": cohort["metadata_header_columns"],
            "metadata_columns_read": cohort["metadata_columns_read"],
            "cohort": cohort["counts"],
            "cohort_expected": dict(cfg["expected_counts"]),
            "cohort_checks": cohort["counts_checks"],
            "cohort_rules": cohort["rules"],
            "score_files": {
                "n_files": len(score_records),
                "n_expected": n_expected_score_files,
                "expected_arm_rows": exp_arm_rows,
                "expected_rows": exp_rows,
                "files": score_records,
            },
            "per_config": per_config,
            "protocol_backbones": list(backbones[:3]),
            "supplementary_backbone": backbones[3] if len(backbones) > 3 else None,
            "primary": {
                "backbone": primary_bb,
                "pooling": primary_pooling,
                "mean_delta_select": primary_summary["mean_delta_select"],
                "sign": primary_summary["sign"],
                "n_positive": primary_summary["n_positive"],
                "n_negative": primary_summary["n_negative"],
                "n_zero": primary_summary["n_zero"],
                "at_least_8_of_10_positive": primary_summary["at_least_8_of_10_positive"],
                "per_partition_delta_select": primary_summary["per_partition"],
                "delta_images_mean": primary_summary["delta_images_mean"],
                "delta_train_mean": primary_summary["delta_train_mean"],
            },
            "summaries": summaries,
            "bootstrap": boot,
            "bootstrap_diagnostic": {
                f"{primary_bb}__{primary_pooling}": {
                    "metric": "empirical_trapezoid_emulation",
                    "estimands": boot_diag,
                },
            },
            "tolerances": {
                "point": TOL_POINT,
                "identity": TOL_IDENTITY,
                "a_restricted_eq": TOL_A_RESTRICTED_EQ,
            },
            "bootstrap_spec": {
                "seed": nb_seed,
                "n_draws": nb_draws,
                "n_patients_full": len(cohort["canonical_full"]),
                "n_patients_restricted": len(cohort["canonical_restricted"]),
                "partitions": list(partitions),
                "rng": "numpy.random.default_rng(20261220) (PCG64 default)",
                "index_call": "rng.integers(0, 1373, size=1373)",
                "patient_order": "patient_id strings sorted ascending; restricted subset in the same relative order",
                "shared_index": "one index vector per draw applied to every partition and every estimand; multiplicity preserved",
                "per_draw_estimate": "mean over the 10 p0-split partitions",
                "drop_rule": "per estimand: drop and count a draw if any AUROC it needs lacks a class in the resampled set; never substitute",
                "ci": "np.percentile linear at 2.5 and 97.5",
                "auroc_primary": "independent rank-based Mann-Whitney with average ranks for ties",
            },
            "environment": {
                "python": _platform.python_version(),
                "numpy": np.__version__,
                "platform": _platform.platform(),
            },
            "kernel_context": {
                "kaggle_kernel_run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
            },
            "timing": {
                "started_utc": started_utc,
                "finished_utc": utc_now(),
                "elapsed_s": elapsed,
                "estimate_s": float(EST_SECONDS),
                "wall_cap_s": float(WALL_CAP_S),
                "wall_over_cap": bool(elapsed > WALL_CAP_S),
                "estimate_ratio": float(elapsed / EST_SECONDS) if EST_SECONDS else None,
            },
            "aggregate_only_assertion": "passed",
            "status": "OK",
        }
        assert_aggregate_only(result)
        rec = write_json_atomic(out_dir / "recheck_result.json", result)
        append_event(events_path, "result_written", extra={
            "sha256": rec["sha256"], "bytes": rec["bytes"], "status": "OK"})
        manifest = {
            "task": TASK_ID,
            "banner": BANNER,
            "stamp": STAMP,
            "protocol_banner": PROTOCOL_BANNER,
            "protocol_sha256": PROTOCOL_SHA256,
            "files": {
                "recheck_result.json": {"bytes": rec["bytes"], "sha256": rec["sha256"]},
                "events.jsonl": {"bytes": (out_dir / "events.jsonl").stat().st_size,
                                 "sha256": sha256_file(out_dir / "events.jsonl")},
            },
            "kernel_context": result["kernel_context"],
            "environment": result["environment"],
            "timing": result["timing"],
            "aggregate_only_assertion": "passed",
            "written_utc": utc_now(),
        }
        assert_aggregate_only(manifest)
        write_json_atomic(out_dir / "manifest.json", manifest)
        append_event(events_path, "done", extra={"status": "OK", "elapsed_s": elapsed})
        return 0
    except RecheckError as exc:
        elapsed = float(time.time() - started)
        fail = {
            "task": TASK_ID,
            "banner": BANNER,
            "stamp": STAMP,
            "protocol_banner": PROTOCOL_BANNER,
            "protocol_sha256": PROTOCOL_SHA256,
            "status": "FAILED",
            "error": exc.to_dict(),
            "timing": {
                "started_utc": started_utc,
                "finished_utc": utc_now(),
                "elapsed_s": elapsed,
                "wall_cap_s": float(WALL_CAP_S),
                "wall_over_cap": bool(elapsed > WALL_CAP_S),
            },
            "aggregate_only_assertion": "passed",
        }
        try:
            write_json_atomic(out_dir / "recheck_result.json", fail)
            append_event(events_path, "failed", extra={"error": exc.to_dict()})
        except Exception:
            pass
        print(f"RECHECK_FAILED {json.dumps(exc.to_dict(), sort_keys=True)}", flush=True)
        return exc.exit_code
    except Exception as exc:  # unexpected
        elapsed = float(time.time() - started)
        fail = {
            "task": TASK_ID,
            "banner": BANNER,
            "stamp": STAMP,
            "protocol_banner": PROTOCOL_BANNER,
            "protocol_sha256": PROTOCOL_SHA256,
            "status": "FAILED",
            "error": {"code": "unexpected_exception", "detail": {"type": type(exc).__name__}},
            "timing": {"started_utc": started_utc, "finished_utc": utc_now(),
                       "elapsed_s": elapsed, "wall_over_cap": bool(elapsed > WALL_CAP_S)},
            "aggregate_only_assertion": "passed",
        }
        try:
            write_json_atomic(out_dir / "recheck_result.json", fail)
        except Exception:
            pass
        print(f"RECHECK_UNEXPECTED {type(exc).__name__}: {exc}", flush=True)
        return 3


# --------------------------------------------------------------------------- #
# Mac-side helpers: freeze gate, kernel emit, token scan, finalize comparison
# --------------------------------------------------------------------------- #
def _medcv_root():
    here = Path(__file__).resolve()
    for anc in here.parents:
        if (anc / "paper0" / "PROTOCOL.md").is_file() and (anc / "scripts").is_dir():
            return anc
    return None


def verify_freeze_gate(medcv_root=None):
    root = Path(medcv_root) if medcv_root is not None else _medcv_root()
    if root is None:
        raise RecheckError("freeze_root_not_found", {})
    proto = root / "paper0" / "PROTOCOL.md"
    freeze = root / "paper0" / "FREEZE.txt"
    if not proto.is_file():
        raise RecheckError("freeze_protocol_missing", {})
    live_sha = sha256_file(proto)
    if live_sha != PROTOCOL_SHA256:
        raise RecheckError("freeze_protocol_sha_mismatch",
                           {"expected": PROTOCOL_SHA256, "observed": live_sha})
    if not freeze.is_file():
        raise RecheckError("freeze_file_missing", {})
    recorded = []
    for line in freeze.read_text(encoding="utf-8").splitlines():
        if line.lower().startswith("sha256:"):
            recorded.append(line.split(":", 1)[1].strip())
    if not recorded or any(s != PROTOCOL_SHA256 for s in recorded):
        raise RecheckError("freeze_recorded_sha_mismatch",
                           {"recorded": recorded, "expected": PROTOCOL_SHA256})
    return {
        "protocol_path": "paper0/PROTOCOL.md",
        "protocol_sha256": live_sha,
        "freeze_path": "paper0/FREEZE.txt",
        "freeze_recorded_sha256": recorded,
        "ok": True,
    }


def kernel_metadata_dict(slug):
    ref = f"{KAGGLE_USER}/{slug}"
    return {
        "code_file": "main.py",
        "competition_sources": [],
        "dataset_sources": list(DATASET_SOURCES),
        "enable_gpu": False,
        "enable_internet": False,
        "enable_tpu": False,
        "id": ref,
        "is_private": True,
        "kernel_sources": [],
        "kernel_type": "script",
        "language": "python",
        "session_timeout_seconds": int(KERNEL_TIMEOUT_S),
        "title": slug,
    }


def validate_kernel_metadata(meta):
    problems = []
    if meta.get("is_private") is not True:
        problems.append("not_private")
    if meta.get("enable_gpu") is not False:
        problems.append("gpu_enabled")
    if meta.get("enable_tpu") is not False:
        problems.append("tpu_enabled")
    if meta.get("enable_internet") is not False:
        problems.append("internet_enabled")
    if meta.get("kernel_type") != "script":
        problems.append("not_script")
    if meta.get("language") != "python":
        problems.append("not_python")
    if meta.get("dataset_sources") != list(DATASET_SOURCES):
        problems.append("dataset_sources_mismatch")
    if meta.get("kernel_sources") != []:
        problems.append("kernel_sources_not_empty")
    if meta.get("competition_sources") != []:
        problems.append("competition_sources_not_empty")
    if meta.get("code_file") != "main.py":
        problems.append("code_file_mismatch")
    if problems:
        raise RecheckError("kernel_metadata_invalid", {"problems": problems})
    return True


def emit_kernel(kernel_dir, slug, token_scan_before_emit=True):
    """Write the standalone private CPU script kernel (main.py + kernel-metadata.json)."""
    kdir = Path(kernel_dir)
    kdir.mkdir(parents=True, exist_ok=True)
    src_path = Path(__file__).resolve()
    source = src_path.read_text(encoding="utf-8")
    try:
        compile(source, "main.py", "exec")
        compiles = True
    except SyntaxError as exc:
        raise RecheckError("kernel_compile_failed", {"msg": str(exc)})
    meta = kernel_metadata_dict(slug)
    validate_kernel_metadata(meta)
    (kdir / "main.py").write_text(source, encoding="utf-8")
    meta_path = kdir / "kernel-metadata.json"
    meta_text = canonical_json(meta)
    meta_path.write_text(meta_text, encoding="utf-8")
    g = verify_freeze_gate()
    main_bytes = (kdir / "main.py").read_bytes()
    meta_bytes = meta_path.read_bytes()
    return {
        "task": TASK_ID,
        "banner": BANNER,
        "stamp": STAMP,
        "protocol_banner": PROTOCOL_BANNER,
        "created_utc": utc_now(),
        "ok": True,
        "compiles": compiles,
        "kernel_slug_ref": f"{KAGGLE_USER}/{slug}",
        "kernel_slug": slug,
        "is_private": meta["is_private"],
        "enable_gpu": meta["enable_gpu"],
        "enable_tpu": meta["enable_tpu"],
        "enable_internet": meta["enable_internet"],
        "kernel_type": meta["kernel_type"],
        "language": meta["language"],
        "dataset_sources": meta["dataset_sources"],
        "kernel_sources": meta["kernel_sources"],
        "competition_sources": meta["competition_sources"],
        "session_timeout_seconds": meta["session_timeout_seconds"],
        "main": {"bytes": len(main_bytes), "sha256": sha256_bytes(main_bytes)},
        "kernel_metadata": {"bytes": len(meta_bytes), "sha256": sha256_bytes(meta_bytes)},
        "payload_roundtrip": sha256_bytes(main_bytes) == sha256_bytes(source.encode("utf-8")),
        "source_path": str(src_path.name),
        "freeze_gate": g,
        "protocol_sha256": PROTOCOL_SHA256,
    }


# --------------------------------------------------------------------------- #
# Token-shape scan (shape only; token files are never opened)
# --------------------------------------------------------------------------- #
TOKEN_PATTERNS = {
    "hf_prefix": re.compile(r"hf_[A-Za-z0-9]{16,}"),
    "kgat_prefix": re.compile(r"KGAT_[A-Za-z0-9_\-]{10,}"),
    "sk_prefix": re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_\-]{16,}"),
    "ghp_prefix": re.compile(r"ghp_[A-Za-z0-9]{16,}"),
    "pem_header": re.compile(r"-----BEGIN [A-Z ]+-----"),
    "bearer_header": re.compile(r"(?i)Bearer\s+[A-Za-z0-9\-_\.]{16,}"),
    "hex40": re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{40}(?![0-9a-fA-F])"),
}


def token_scan(paths, allow_hex40=()):
    allow = set(a.lower() for a in (allow_hex40 or ()))
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for q in sorted(p.rglob("*")):
                if q.is_file():
                    files.append(q)
        elif p.is_file():
            files.append(p)
        else:
            raise RecheckError("token_scan_path_missing", {"path": str(p)})
    hits = []
    for f in files:
        try:
            data = f.read_bytes()
        except Exception:
            continue
        text = data.decode("utf-8", errors="ignore")
        for name, rx in TOKEN_PATTERNS.items():
            for m in rx.finditer(text):
                matched = m.group(0)
                if name == "hex40" and matched.lower() in allow:
                    continue
                hits.append({"path": str(f), "pattern": name,
                             "line": int(text.count("\n", 0, m.start())) + 1})
    return {
        "task": TASK_ID,
        "banner": BANNER,
        "stamp": STAMP,
        "protocol_banner": PROTOCOL_BANNER,
        "created_utc": utc_now(),
        "files_scanned": len(files),
        "file_list": [str(f) for f in files],
        "hits": hits,
        "credential_hits": len(hits),
        "token_files_opened": False,
        "patterns": sorted(TOKEN_PATTERNS.keys()),
        "allow_hex40": sorted(allow),
    }


# --------------------------------------------------------------------------- #
# Finalize: compare VM recheck aggregates against engine aggregate outputs
# --------------------------------------------------------------------------- #
def _engine_out_dir_map(t3, t4, t5, t6):
    return {"dinov2ref": Path(t3), "clip": Path(t4), "convnext": Path(t5),
            "dinov2cx11": Path(t6)}


def _load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _check_json_banner(d, label):
    if d.get("banner") not in (BANNER, PROTOCOL_BANNER):
        raise RecheckError("engine_json_banner_mismatch", {"file": label, "key": "banner"})
    if d.get("stamp") != STAMP:
        raise RecheckError("engine_json_banner_mismatch", {"file": label, "key": "stamp"})
    return True


def _collect_local_score_hashes(score_dirs):
    files = {}
    names_expected = {(b, s, p) for b in BACKBONES for s in ALL_PARTITIONS for p in POOLINGS}
    seen_keys = set()
    for bb, d in score_dirs.items():
        d = Path(d)
        if not d.is_dir():
            raise RecheckError("scores_dir_missing", {"dir": str(d)})
        for p in sorted(d.glob("*.csv.gz")):
            m = re.match(r"^(?P<bb>" + "|".join(BACKBONES) + r")__(?P<salt>p0-split-\d\d|b3-fold)__(?P<pool>max|mean)\.csv\.gz$", p.name)
            if not m:
                raise RecheckError("scores_file_unknown_name", {"file": p.name})
            if m.group("bb") != bb:
                raise RecheckError("scores_file_wrong_dir", {"file": p.name, "dir": str(d)})
            key = (m.group("bb"), m.group("salt"), m.group("pool"))
            if key in seen_keys:
                raise RecheckError("scores_file_duplicate", {"file": p.name})
            seen_keys.add(key)
            files[f"{bb}__{m.group('salt')}__{m.group('pool')}.csv.gz"] = {
                "sha256": sha256_file(p), "bytes": p.stat().st_size,
            }
    missing = sorted(f"{b}__{s}__{p}.csv.gz" for (b, s, p) in names_expected - seen_keys)
    if missing:
        raise RecheckError("scores_files_missing", {"missing": missing})
    return files


def _num_or_none(x):
    return None if x is None else float(x)


def _max_abs_diff_pairs(pairs):
    diffs = []
    for e, r in pairs:
        if e is None and r is None:
            continue
        if e is None or r is None:
            return None  # presence pattern mismatch
        diffs.append(abs(float(e) - float(r)))
    return max(diffs) if diffs else 0.0


def finalize(pulled_path, out_dir, *, t3_out, t4_out, t5_out, t6_out,
             t3_scores, t4_scores, t5_scores, t6_scores,
             kernel_slug=None, kernel_version=None):
    """Compare pulled VM recheck aggregates with engine aggregates; write outputs."""
    pulled_path = Path(pulled_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if pulled_path.is_file():
        vm_path = pulled_path
    else:
        cands = sorted(pulled_path.rglob("recheck_result.json"))
        if len(cands) != 1:
            raise RecheckError("pulled_vm_result_count", {"n": len(cands)})
        vm_path = cands[0]
    vm = _load_json(vm_path)
    assert_aggregate_only(vm)
    if vm.get("task") != TASK_ID:
        raise RecheckError("vm_result_task_mismatch", {"task": vm.get("task")})
    for k, v in (("banner", BANNER), ("stamp", STAMP), ("protocol_banner", PROTOCOL_BANNER)):
        if vm.get(k) != v:
            raise RecheckError("vm_result_banner_mismatch", {"key": k})
    if vm.get("protocol_sha256") != PROTOCOL_SHA256:
        raise RecheckError("vm_result_protocol_sha_mismatch", {})
    if vm.get("metadata_sha256") != METADATA_SHA256:
        raise RecheckError("vm_result_metadata_sha_mismatch", {})
    if vm.get("status") != "OK":
        raise RecheckError("vm_result_not_ok", {"status": vm.get("status"), "error": vm.get("error")})
    if vm.get("aggregate_only_assertion") != "passed":
        raise RecheckError("vm_result_aggregate_assertion_missing", {})
    freeze = verify_freeze_gate()

    # local score hashes vs VM score hashes
    score_dirs = {"dinov2ref": Path(t3_scores), "clip": Path(t4_scores),
                  "convnext": Path(t5_scores), "dinov2cx11": Path(t6_scores)}
    local_scores = _collect_local_score_hashes(score_dirs)
    vm_scores = {}
    for rec in vm["score_files"]["files"]:
        key = rec["name"]
        vm_scores[key] = {"sha256": rec["sha256"], "bytes": rec["bytes"]}
    if set(local_scores) != set(vm_scores):
        raise RecheckError("score_file_name_set_mismatch",
                           {"missing_on_vm": sorted(set(local_scores) - set(vm_scores)),
                            "extra_on_vm": sorted(set(vm_scores) - set(local_scores))})
    mismatch = [k for k in sorted(local_scores) if local_scores[k] != vm_scores[k]]
    if mismatch:
        raise RecheckError("score_file_sha_mismatch", {"files": mismatch})
    score_sha_match = True

    # engine outputs (read-only)
    engine_dirs = _engine_out_dir_map(t3_out, t4_out, t5_out, t6_out)
    engine_configs = {}
    engine_bootstraps = {}
    engine_input_hashes = {}
    for bb in BACKBONES:
        d = engine_dirs[bb]
        for pooling in POOLINGS:
            for salt in P0_PARTITIONS:
                cid = f"{bb}__{salt}__{pooling}"
                p = d / f"{cid}.json"
                if not p.is_file():
                    raise RecheckError("engine_config_missing", {"file": str(p)})
                cfg = _load_json(p)
                _check_json_banner(cfg, str(p))
                if cfg.get("protocol_sha256") != PROTOCOL_SHA256:
                    raise RecheckError("engine_config_protocol_sha_mismatch", {"file": str(p)})
                if (cfg.get("backbone") != bb or cfg.get("salt") != salt
                        or cfg.get("pooling") != pooling):
                    raise RecheckError("engine_config_identity_mismatch", {"file": str(p)})
                task_exp = ENGINE_TASK_OF_BACKBONE[bb]
                if cfg.get("task") != task_exp:
                    raise RecheckError("engine_config_task_mismatch",
                                       {"file": str(p), "expected": task_exp})
                engine_configs[cid] = cfg
                engine_input_hashes[str(p)] = sha256_file(p)
            pb = d / f"protocol_bootstrap__{bb}__{pooling}.json"
            if not pb.is_file():
                raise RecheckError("engine_bootstrap_missing", {"file": str(pb)})
            b = _load_json(pb)
            _check_json_banner(b, str(pb))
            if b.get("protocol_sha256") not in (None, PROTOCOL_SHA256):
                raise RecheckError("engine_bootstrap_protocol_sha_mismatch", {"file": str(pb)})
            if (b.get("backbone") != bb or b.get("pooling") != pooling
                    or b.get("seed") != BOOTSTRAP_SEED):
                raise RecheckError("engine_bootstrap_identity_mismatch", {"file": str(pb)})
            if (b.get("n_draws") != BOOTSTRAP_DRAWS
                    or list(b.get("partition_salts", [])) != list(P0_PARTITIONS)):
                raise RecheckError("engine_bootstrap_spec_mismatch", {"file": str(pb)})
            engine_bootstraps[(bb, pooling)] = b
            engine_input_hashes[str(pb)] = sha256_file(pb)

    required_items = []
    supplementary_items = []
    optional_items = []

    def _add(store, item, scope, engine_val, recheck_val, *, tol=None, exact=False,
             pass_override=None, extra=None):
        abs_diff = None
        if isinstance(engine_val, (int, float)) and isinstance(recheck_val, (int, float)) \
                and not isinstance(engine_val, bool) and not isinstance(recheck_val, bool):
            abs_diff = abs(float(engine_val) - float(recheck_val))
        if pass_override is not None:
            passed = bool(pass_override)
        elif exact:
            passed = (engine_val == recheck_val)
        elif tol is not None:
            if abs_diff is None:
                passed = False
            else:
                passed = bool(abs_diff <= float(tol))
        else:
            passed = (engine_val == recheck_val)
        row = {
            "item": item,
            "scope": scope,
            "engine": engine_val,
            "recheck": recheck_val,
            "abs_diff": abs_diff,
            "tolerance": ("exact" if exact else (float(tol) if tol is not None else None)),
            "pass": bool(passed),
        }
        if extra:
            row["extra"] = extra
        store.append(row)
        return row

    def _role(bb):
        return ("protocol backbone" if bb in PROTOCOL_BACKBONES
                else "supplementary backbone, seen-pipeline")

    # ---- 1. per backbone x pooling: bootstrap estimates, per-partition, signs
    for bb in BACKBONES:
        for pooling in POOLINGS:
            key = f"{bb}__{pooling}"
            role = _role(bb)
            base_scope = f"{bb} x {pooling} [{role}]"
            eb_all = engine_bootstraps[(bb, pooling)]["estimands"]
            eb = eb_all["delta_select"]
            rb = vm["bootstrap"][key]["delta_select"]
            bs = vm["summaries"][key]
            if abs(float(bs["mean_delta_select"]) - float(rb["point"])) > 1e-12:
                raise RecheckError("recheck_mean_inconsistent",
                                   {"key": key,
                                    "summary": float(bs["mean_delta_select"]),
                                    "bootstrap_point": rb["point"]})
            _add(required_items, "mean_delta_select",
                 f"{base_scope} x p0-split-01..10",
                 eb["point"], bs["mean_delta_select"], tol=TOL_POINT)
            eng_ci = eb["ci"]
            rec_ci = rb["ci"]
            _add(required_items, "ci_lower",
                 f"{base_scope} x 95% percentile (bootstrap)",
                 eng_ci[0], rec_ci[0], tol=TOL_POINT)
            _add(required_items, "ci_upper",
                 f"{base_scope} x 95% percentile (bootstrap)",
                 eng_ci[1], rec_ci[1], tol=TOL_POINT)
            _add(required_items, "n_used",
                 f"{base_scope} x delta_select bootstrap",
                 eb["n_used"], rb["n_used"], exact=True)
            _add(required_items, "n_dropped",
                 f"{base_scope} x delta_select bootstrap",
                 eb["n_dropped"], rb["n_dropped"], exact=True)
            eng_pp = eb["per_partition_point"]
            rec_pp = bs["per_partition"]
            sign_match = True
            for salt in P0_PARTITIONS:
                e = float(eng_pp[salt])
                r = float(rec_pp[salt])
                sign_ok = ((e > 0) == (r > 0)) and ((e < 0) == (r < 0)) and ((e == 0) == (r == 0))
                if not sign_ok:
                    sign_match = False
                _add(required_items, "per_partition_delta_select",
                     f"{base_scope} x {salt}",
                     e, r, tol=TOL_POINT,
                     pass_override=(abs(e - r) <= TOL_POINT and sign_ok),
                     extra={"sign_match": bool(sign_ok)})
            e_pos = int(sum(1 for s in P0_PARTITIONS if float(eng_pp[s]) > 0))
            e_neg = int(sum(1 for s in P0_PARTITIONS if float(eng_pp[s]) < 0))
            e_zero = int(sum(1 for s in P0_PARTITIONS if float(eng_pp[s]) == 0))
            r_pos = int(bs["n_positive"])
            r_neg = int(bs["n_negative"])
            r_zero = int(bs["n_zero"])
            _add(required_items, "sign_count_10_partitions",
                 f"{base_scope} x p0-split-01..10",
                 {"positive": e_pos, "negative": e_neg, "zero": e_zero},
                 {"positive": r_pos, "negative": r_neg, "zero": r_zero},
                 exact=True,
                 pass_override=((e_pos == r_pos) and (e_neg == r_neg)
                                and (e_zero == r_zero)),
                 extra={"signs_match_exactly": bool(sign_match),
                        "n_positive": r_pos, "n_negative": r_neg,
                        "at_least_8_of_10_positive": bool(bs["at_least_8_of_10_positive"])})

    # ---- 2. mechanism identity, AUCs, diagnosis contrast, A/AR equality (80 configs)
    per_config_rows = []
    auc_rem_diffs = []
    auc_ret_diffs = []
    ident_residuals_rec = []
    ident_residuals_eng = []
    diag_count_problems = []
    diag_presence_problems = []
    diag_mean_rem_diffs = []
    diag_mean_ret_diffs = []
    diag_auc_rem_diffs = []
    diag_auc_ret_diffs = []
    counts_match_all = True
    frac_diffs = []
    from_A_diffs = []
    ar_diffs = []
    diag_expected_counts = {"ACK": (339, 93), "NEV": (131, 35), "SEK": (120, 12)}
    for cid in sorted(engine_configs.keys()):
        ecfg = engine_configs[cid]
        rcfg = vm["per_config"][cid]
        em = ecfg["mechanism"]
        rm = rcfg["mechanism"]
        ident_residuals_rec.append(abs(float(rm["identity_residual"])))
        ident_residuals_eng.append(abs(float(em["identity_residual"])))
        auc_rem_diffs.append(abs(float(em["auc_pos_vs_removed_neg"]) - float(rm["auc_pos_vs_removed_neg"])))
        auc_ret_diffs.append(abs(float(em["auc_pos_vs_retained_neg"]) - float(rm["auc_pos_vs_retained_neg"])))
        frac_diffs.append(abs(float(em["fraction_removed"]) - float(rm["fraction_removed"])))
        from_A_diffs.append(abs(float(em.get("delta_select_from_A_scores", em["delta_select_estimate"]))
                                 - float(rcfg["delta_select_from_A_scores"])))
        ar_diffs.append(float(rcfg["a_vs_a_restricted_max_abs_diff"]))
        ec = {k: int(em[k]) for k in ("n_positives", "n_positives_retained", "n_removed_negatives",
                                      "n_retained_negatives", "n_total_negatives")}
        rc = {k: int(rm[k]) for k in ("n_positives", "n_positives_retained", "n_removed_negatives",
                                      "n_retained_negatives", "n_total_negatives")}
        if ec != rc:
            counts_match_all = False
        for d in NEGATIVE_DIAGNOSTICS:
            ed = em["by_negative_diagnosis"][d]
            rd = rm["by_negative_diagnosis"][d]
            if (int(ed["n_removed"]), int(ed["n_retained"])) != (int(rd["n_removed"]), int(rd["n_retained"])):
                diag_count_problems.append({"config": cid, "diag": d})
            if (int(rd["n_removed"]), int(rd["n_retained"])) != diag_expected_counts[d]:
                diag_count_problems.append({"config": cid, "diag": d, "expected_counts_mismatch": True})
            for field, bucket in (("mean_score_removed", diag_mean_rem_diffs),
                                  ("mean_score_retained", diag_mean_ret_diffs),
                                  ("auc_pos_vs_removed", diag_auc_rem_diffs),
                                  ("auc_pos_vs_retained", diag_auc_ret_diffs)):
                ev = ed.get(field)
                rv = rd.get(field)
                presence_ok = ((ev is None) == (rv is None))
                if not presence_ok:
                    diag_presence_problems.append({"config": cid, "diag": d, "field": field})
                    continue
                if ev is not None and rv is not None:
                    bucket.append(abs(float(ev) - float(rv)))
        per_config_rows.append({
            "config_id": cid,
            "delta_select_engine": float(ecfg["primary_delta_select"]["point"]),
            "delta_select_recheck": float(rcfg["delta_select"]),
            "delta_select_abs_diff": abs(float(ecfg["primary_delta_select"]["point"]) - float(rcfg["delta_select"])),
            "identity_residual_recheck": float(rm["identity_residual"]),
            "identity_residual_engine": float(em["identity_residual"]),
            "identity_pass": bool(abs(float(rm["identity_residual"])) <= TOL_IDENTITY),
            "auc_pos_vs_removed_engine": float(em["auc_pos_vs_removed_neg"]),
            "auc_pos_vs_removed_recheck": float(rm["auc_pos_vs_removed_neg"]),
            "auc_pos_vs_removed_abs_diff": abs(float(em["auc_pos_vs_removed_neg"])
                                               - float(rm["auc_pos_vs_removed_neg"])),
            "auc_pos_vs_retained_engine": float(em["auc_pos_vs_retained_neg"]),
            "auc_pos_vs_retained_recheck": float(rm["auc_pos_vs_retained_neg"]),
            "auc_pos_vs_retained_abs_diff": abs(float(em["auc_pos_vs_retained_neg"])
                                                - float(rm["auc_pos_vs_retained_neg"])),
            "auc_pass": bool(abs(float(em["auc_pos_vs_removed_neg"]) - float(rm["auc_pos_vs_removed_neg"])) <= TOL_POINT
                             and abs(float(em["auc_pos_vs_retained_neg"]) - float(rm["auc_pos_vs_retained_neg"])) <= TOL_POINT),
            "a_vs_a_restricted_max_abs_diff": float(rcfg["a_vs_a_restricted_max_abs_diff"]),
            "counts_exact_match": bool(ec == rc),
            "engine_says_identity_applicable": bool(em.get("identity_applicable", False)),
        })

    n_cfg = len(per_config_rows)
    scope_cfg = f"{n_cfg} configs (4 backbones x 2 poolings x 10 p0-split)"
    max_ident_rec = float(max(ident_residuals_rec)) if ident_residuals_rec else None
    max_ident_eng = float(max(ident_residuals_eng)) if ident_residuals_eng else None
    _add(required_items, "mechanism_identity_residual_max", scope_cfg,
         max_ident_eng, max_ident_rec, tol=TOL_IDENTITY,
         extra={"n_configs": n_cfg,
                "all_configs_residual_le_1e-9": bool(all(r["identity_pass"] for r in per_config_rows)),
                "note": "engine column = engine's own identity_residual max (reported); PASS on recheck residuals <= 1e-9"})
    _add(required_items, "mechanism_auc_pos_vs_removed_max_abs_diff", f"{n_cfg} configs",
         "per-config engine values", float(max(auc_rem_diffs)) if auc_rem_diffs else None,
         pass_override=(max(auc_rem_diffs) <= TOL_POINT if auc_rem_diffs else False),
         extra={"max_abs_diff": float(max(auc_rem_diffs)), "tolerance": TOL_POINT})
    _add(required_items, "mechanism_auc_pos_vs_retained_max_abs_diff", f"{n_cfg} configs",
         "per-config engine values", float(max(auc_ret_diffs)) if auc_ret_diffs else None,
         pass_override=(max(auc_ret_diffs) <= TOL_POINT if auc_ret_diffs else False),
         extra={"max_abs_diff": float(max(auc_ret_diffs)), "tolerance": TOL_POINT})
    _add(required_items, "mechanism_counts_exact", f"{n_cfg} configs x 5 counts",
         "all_equal", (max_ident_rec is not None and counts_match_all),
         exact=False, pass_override=bool(counts_match_all),
         extra={"counts_match_all": bool(counts_match_all),
                "fraction_removed_max_abs_diff": float(max(frac_diffs)) if frac_diffs else None})
    _add(required_items, "diagnosis_counts_exact", f"{n_cfg} configs x ACK/NEV/SEK",
         "engine counts", "recheck counts",
         pass_override=(len(diag_count_problems) == 0 and len(diag_presence_problems) == 0),
         extra={"problems": diag_count_problems[:20], "n_problems": len(diag_count_problems),
                "presence_problems": diag_presence_problems[:20],
                "n_presence_problems": len(diag_presence_problems),
                "expected_counts_recheck": {k: {"n_removed": v[0], "n_retained": v[1]}
                                            for k, v in diag_expected_counts.items()},
                "recheck_counts_example": vm["per_config"][sorted(vm["per_config"])[0]]["mechanism"]["by_negative_diagnosis"]})
    for name, bucket in (("diagnosis_mean_score_removed_max_abs_diff", diag_mean_rem_diffs),
                         ("diagnosis_mean_score_retained_max_abs_diff", diag_mean_ret_diffs),
                         ("diagnosis_auc_pos_vs_removed_max_abs_diff", diag_auc_rem_diffs),
                         ("diagnosis_auc_pos_vs_retained_max_abs_diff", diag_auc_ret_diffs)):
        val = float(max(bucket)) if bucket else None
        _add(required_items, name, f"{n_cfg} configs x ACK/NEV/SEK max",
             "per-config engine values", val, pass_override=(val is not None and val <= TOL_POINT),
             extra={"max_abs_diff": val, "tolerance": TOL_POINT,
                    "n_comparisons": len(bucket)})
    max_ar = float(max(ar_diffs)) if ar_diffs else None
    _add(required_items, "a_vs_a_restricted_equality_max_abs_diff", f"{n_cfg} configs x 783 patients",
         "per-config recheck A vs A_restricted scores", max_ar,
         pass_override=(max_ar is not None and max_ar <= TOL_A_RESTRICTED_EQ),
         extra={"max_abs_diff": max_ar, "tolerance": TOL_A_RESTRICTED_EQ})
    _add(required_items, "delta_select_from_A_scores_max_abs_diff", f"{n_cfg} configs",
         "per-config engine values", float(max(from_A_diffs)) if from_A_diffs else None,
         pass_override=(max(from_A_diffs) <= TOL_POINT if from_A_diffs else False),
         extra={"max_abs_diff": float(max(from_A_diffs)), "tolerance": TOL_POINT})

    # ---- 3. optional: delta_images / delta_train means for every backbone x pooling
    for bb in BACKBONES:
        for pooling in POOLINGS:
            key = f"{bb}__{pooling}"
            eb_all = engine_bootstraps[(bb, pooling)]["estimands"]
            bs = vm["summaries"][key]
            role = _role(bb)
            for est in ("delta_images", "delta_train"):
                _add(optional_items, f"delta_{est}_mean",
                     f"{bb} x {pooling} [{role}] x p0-split-01..10 (optional, not part of PASS)",
                     eb_all[est]["point"], float(bs[f"{est}_mean"]), tol=TOL_POINT)

    # ---- 4. supplementary: trapezoid arithmetic diagnostic for the primary only
    key_primary = f"{BACKBONES[0]}__max"
    eng_bs_sel_primary = engine_bootstraps[("dinov2ref", "max")]["estimands"]["delta_select"]
    eng_ci_primary = eng_bs_sel_primary["ci"]
    diag_vm = vm["bootstrap_diagnostic"][key_primary]["estimands"]["delta_select"]
    _add(supplementary_items, "diagnostic_trapezoid_ci_lower",
         "dinov2ref x max (empirical trapezoid arithmetic, diagnostic)",
         eng_ci_primary[0], diag_vm["ci"][0], tol=TOL_POINT)
    _add(supplementary_items, "diagnostic_trapezoid_ci_upper",
         "dinov2ref x max (empirical trapezoid arithmetic, diagnostic)",
         eng_ci_primary[1], diag_vm["ci"][1], tol=TOL_POINT)
    _add(supplementary_items, "diagnostic_trapezoid_n_used", "dinov2ref x max",
         eng_bs_sel_primary["n_used"], diag_vm["n_used"], exact=True)
    _add(supplementary_items, "diagnostic_trapezoid_n_dropped", "dinov2ref x max",
         eng_bs_sel_primary["n_dropped"], diag_vm["n_dropped"], exact=True)

    required_fail = [r for r in required_items if not r["pass"]]
    optional_fail = [r for r in optional_items if not r["pass"]]
    supplementary_fail = [r for r in supplementary_items if not r["pass"]]
    summary = {
        "required_items": len(required_items),
        "required_passed": len(required_items) - len(required_fail),
        "required_failed": len(required_fail),
        "required_failed_items": [f"{r['item']} [{r['scope']}]" for r in required_fail],
        "all_required_pass": bool(len(required_fail) == 0),
        "pass_criterion": "numeric items: abs diff <= 1e-6; count items: exact equality; identity residual <= 1e-9",
        "optional_items": len(optional_items),
        "optional_passed": len(optional_items) - len(optional_fail),
        "optional_failed": [f"{r['item']} [{r['scope']}]" for r in optional_fail],
        "supplementary_items": len(supplementary_items),
        "supplementary_passed": len(supplementary_items) - len(supplementary_fail),
        "supplementary_failed": [f"{r['item']} [{r['scope']}]" for r in supplementary_fail],
    }

    # ---- markdown table ---------------------------------------------------
    def fmt(v):
        if v is None:
            return "n/a"
        if isinstance(v, float):
            return f"{v:.12g}"
        if isinstance(v, (dict, list)):
            return json.dumps(v, sort_keys=True)
        return str(v)

    lines = []
    lines.append("# p0-fix2 — extended independent recheck comparison table")
    lines.append("")
    lines.append(f"**{PROTOCOL_BANNER}**")
    lines.append("")
    lines.append(f"**Tier X: {BANNER}.**")
    lines.append("")
    lines.append(f"**Stamp: {STAMP}.**")
    lines.append("")
    lines.append(f"VM result sha256: `{sha256_file(vm_path)}`; environment: "
                 f"python {vm.get('environment', {}).get('python')}, "
                 f"numpy {vm.get('environment', {}).get('numpy')}; "
                 f"in-kernel elapsed {vm.get('timing', {}).get('elapsed_s'):.3f} s. "
                 "Scope: 4 backbones (3 protocol + dinov2cx11 supplementary, "
                 "seen-pipeline) x 2 poolings x 10 pre-specified partitions = 80 "
                 "configs; pass criterion: absolute difference <= 1e-6 for numeric "
                 "items, exact equality for counts/sign counts.")
    lines.append("")
    lines.append("## Required comparison items (engine vs recheck)")
    lines.append("")
    lines.append("| item | scope | engine | recheck | abs diff | tolerance | PASS/FAIL |")
    lines.append("|---|---|---|---|---:|---|---|")
    for r in required_items + optional_items + supplementary_items:
        tag = ("required" if r in required_items
               else ("optional" if r in optional_items else "supplementary"))
        lines.append(f"| {r['item']} ({tag}) | {r['scope']} | {fmt(r['engine'])} | {fmt(r['recheck'])} "
                     f"| {fmt(r['abs_diff'])} | {fmt(r['tolerance'])} | {'PASS' if r['pass'] else 'FAIL'} |")
    lines.append("")
    lines.append("## Summary per backbone x pooling")
    lines.append("")
    lines.append("| backbone | pooling | role | engine mean delta_select | recheck mean delta_select | abs diff | engine CI | recheck CI | n_used / n_dropped (engine, recheck) | recheck positive/10 |")
    lines.append("|---|---|---|---:|---:|---:|---|---|---|---|")
    for bb in BACKBONES:
        for pooling in POOLINGS:
            key = f"{bb}__{pooling}"
            eb = engine_bootstraps[(bb, pooling)]["estimands"]["delta_select"]
            rb = vm["bootstrap"][key]["delta_select"]
            bs = vm["summaries"][key]
            lines.append(
                f"| {bb} | {pooling} | {_role(bb)} | {fmt(eb['point'])} | "
                f"{fmt(bs['mean_delta_select'])} | "
                f"{fmt(abs(float(eb['point']) - float(bs['mean_delta_select'])))} | "
                f"[{fmt(eb['ci'][0])}, {fmt(eb['ci'][1])}] | "
                f"[{fmt(rb['ci'][0])}, {fmt(rb['ci'][1])}] | "
                f"{eb['n_used']}/{eb['n_dropped']}, {rb['n_used']}/{rb['n_dropped']} | "
                f"{bs['n_positive']} |")
    lines.append("")
    lines.append(f"## Per-config mechanism identity ({n_cfg} configs)")
    lines.append("")
    lines.append("| config | delta_select diff | identity residual (recheck) | identity residual (engine) | AUC_removed diff | AUC_retained diff | A vs A_restricted max diff | identity PASS |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for r in per_config_rows:
        lines.append(f"| {r['config_id']} | {fmt(r['delta_select_abs_diff'])} | {fmt(r['identity_residual_recheck'])} "
                     f"| {fmt(r['identity_residual_engine'])} | {fmt(r['auc_pos_vs_removed_abs_diff'])} "
                     f"| {fmt(r['auc_pos_vs_retained_abs_diff'])} | {fmt(r['a_vs_a_restricted_max_abs_diff'])} "
                     f"| {'PASS' if r['identity_pass'] else 'FAIL'} |")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Required items: {summary['required_items']}; passed: {summary['required_passed']}; "
                 f"failed: {summary['required_failed']}")
    if summary["required_failed_items"]:
        lines.append("- Failed required items: " + "; ".join(summary["required_failed_items"]))
    lines.append(f"- Optional (not part of PASS) failed: {summary['optional_failed']}")
    lines.append(f"- Supplementary (not part of PASS) failed: {summary['supplementary_failed']}")
    lines.append(f"- **ALL REQUIRED ITEMS PASS (1e-6): {'PASS' if summary['all_required_pass'] else 'FAIL'}**")
    lines.append("")
    md = "\n".join(lines) + "\n"

    created = utc_now()
    comparison = {
        "task": TASK_ID,
        "banner": BANNER,
        "stamp": STAMP,
        "protocol_banner": PROTOCOL_BANNER,
        "protocol_sha256": PROTOCOL_SHA256,
        "metadata_sha256": METADATA_SHA256,
        "created_utc": created,
        "kernel_slug": kernel_slug,
        "kernel_version": kernel_version,
        "scope": {
            "protocol_backbones": list(PROTOCOL_BACKBONES),
            "supplementary_backbone": SUPPLEMENTARY_BACKBONE,
            "poolings": list(POOLINGS),
            "partitions": list(P0_PARTITIONS),
            "n_configs": n_cfg,
            "pass_criterion": "1e-6 on absolute difference; exact equality for counts",
        },
        "vm_result": {"path": str(vm_path), "sha256": sha256_file(vm_path),
                      "bytes": vm_path.stat().st_size,
                      "timing": vm.get("timing"), "environment": vm.get("environment")},
        "freeze_gate": freeze,
        "score_files_local_sha_match": score_sha_match,
        "score_files_count": len(local_scores),
        "engine_inputs": engine_input_hashes,
        "tolerances": {"point": TOL_POINT, "identity": TOL_IDENTITY,
                       "a_restricted_eq": TOL_A_RESTRICTED_EQ},
        "required_items": required_items,
        "optional_items": optional_items,
        "supplementary_items": supplementary_items,
        "mechanism_per_config": per_config_rows,
        "summary": summary,
        "aggregate_only_assertion": "passed",
    }
    assert_aggregate_only(comparison)

    # finalized recheck result (aggregate-only copy with finalize metadata)
    finalized_vm = dict(vm)
    finalized_vm["finalized_utc"] = created
    finalized_vm["kernel_slug"] = kernel_slug
    finalized_vm["kernel_version"] = kernel_version
    finalized_vm["engine_comparison_summary"] = {
        "required_items": summary["required_items"],
        "required_failed": summary["required_failed"],
        "all_required_pass": summary["all_required_pass"],
        "comparison_file": "comparison.json",
    }
    finalized_vm["aggregate_only_assertion"] = "passed"
    assert_aggregate_only(finalized_vm)

    files_record = {}
    r1 = write_json_atomic(out_dir / "recheck_result.json", finalized_vm)
    files_record["recheck_result.json"] = {"bytes": r1["bytes"], "sha256": r1["sha256"]}
    r2 = write_json_atomic(out_dir / "comparison.json", comparison)
    files_record["comparison.json"] = {"bytes": r2["bytes"], "sha256": r2["sha256"]}
    md_path = out_dir / "comparison_table.md"
    md_path.write_text(md, encoding="utf-8")
    md_bytes = md_path.read_bytes()
    files_record["comparison_table.md"] = {"bytes": len(md_bytes), "sha256": sha256_bytes(md_bytes)}

    manifest = {
        "task": TASK_ID,
        "banner": BANNER,
        "stamp": STAMP,
        "protocol_banner": PROTOCOL_BANNER,
        "protocol_sha256": PROTOCOL_SHA256,
        "metadata_sha256": METADATA_SHA256,
        "written_utc": created,
        "kernel_slug": kernel_slug,
        "kernel_version": kernel_version,
        "files": files_record,
        "vm_result_raw": {"path": str(vm_path), "sha256": sha256_file(vm_path)},
        "score_files_count": len(local_scores),
        "score_files_local_sha_match": score_sha_match,
        "score_files_local": local_scores,
        "engine_inputs": engine_input_hashes,
        "freeze_gate": freeze,
        "aggregate_only_assertion": "passed",
    }
    assert_aggregate_only(manifest)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(canonical_json(manifest), encoding="utf-8")
    manifest_bytes = manifest_path.read_bytes()

    problems = []
    if not summary["all_required_pass"]:
        problems.append("required_items_failed")
    verify = {
        "task": TASK_ID,
        "banner": BANNER,
        "stamp": STAMP,
        "protocol_banner": PROTOCOL_BANNER,
        "checked_utc": utc_now(),
        "ok": bool(summary["all_required_pass"]),
        "required_items": summary["required_items"],
        "required_passed": summary["required_passed"],
        "required_failed": summary["required_failed"],
        "required_failed_items": summary["required_failed_items"],
        "freeze_gate_ok": bool(freeze["ok"]),
        "protocol_sha256": PROTOCOL_SHA256,
        "metadata_sha256": METADATA_SHA256,
        "score_files_local_sha_match": score_sha_match,
        "score_files_count": len(local_scores),
        "vm_result_sha256": sha256_file(vm_path),
        "vm_result_status": vm.get("status"),
        "aggregate_only_assertion": "passed",
        "problems": problems,
        "files": {
            "recheck_result.json": files_record["recheck_result.json"],
            "comparison.json": files_record["comparison.json"],
            "comparison_table.md": files_record["comparison_table.md"],
            "manifest.json": {"bytes": len(manifest_bytes), "sha256": sha256_bytes(manifest_bytes)},
        },
    }
    assert_aggregate_only(verify)
    write_json_atomic(out_dir / "verify_record.json", verify)
    return {"ok": bool(summary["all_required_pass"]), "comparison": comparison,
            "verify": verify, "comparison_table_md": md}



# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _default_root():
    root = _medcv_root()
    return root if root is not None else Path.cwd()


def cli_main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description="p0-fix2 extended independent recheck (standalone, no engine imports)")
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--kernel-run", action="store_true")
    ap.add_argument("--kernel-slug", default="medcv-fovea-gate")
    ap.add_argument("--kernel-dir", default=None)
    ap.add_argument("--record-out", default=None)
    ap.add_argument("--pulled", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--t3-out", default=None)
    ap.add_argument("--t4-out", default=None)
    ap.add_argument("--t5-out", default=None)
    ap.add_argument("--t6-out", default=None)
    ap.add_argument("--t3-scores", default=None)
    ap.add_argument("--t4-scores", default=None)
    ap.add_argument("--t5-scores", default=None)
    ap.add_argument("--t6-scores", default=None)
    ap.add_argument("--kernel-version", type=int, default=None)
    ap.add_argument("--paths", nargs="*", default=None)
    ap.add_argument("--scan-out", default=None)
    ap.add_argument("--allow-hex40", nargs="*", default=None)
    ap.add_argument("--input-root", default=None)
    ap.add_argument("--workdir", default=None)
    args = ap.parse_args(argv)

    root = _default_root()

    if args.kernel_run:
        return kernel_run(input_root=args.input_root, workdir=args.workdir, out_root=args.out)
    if args.emit or args.dry_run:
        kdir = Path(args.kernel_dir) if args.kernel_dir else (root / "runs" / "paper0" / "fix2" / "recheck_ext" / "kernel")
        rec_out = Path(args.record_out) if args.record_out else (root / "runs" / "paper0" / "fix2" / "recheck_ext" / "build_record.json")
        rec = emit_kernel(kdir, args.kernel_slug)
        if args.dry_run:
            scan = token_scan([kdir], allow_hex40=args.allow_hex40)
            rec["token_scan_prepush"] = {"files_scanned": scan["files_scanned"],
                                          "credential_hits": scan["credential_hits"]}
            rec["ok"] = bool(rec["ok"] and rec["compiles"] and rec["payload_roundtrip"]
                             and scan["credential_hits"] == 0)
        assert_aggregate_only(rec)
        write_json_atomic(rec_out, rec, guard=False)
        print(canonical_json(rec), end="")
        return 0 if rec["ok"] else 1
    if args.finalize:
        pulled = Path(args.pulled) if args.pulled else (root / "runs" / "paper0" / "fix2" / "recheck_ext" / "pulled")
        out = Path(args.out) if args.out else (root / "runs" / "paper0" / "fix2" / "recheck_ext" / "out")
        t3_out = Path(args.t3_out) if args.t3_out else (root / "runs" / "paper0" / "fix1-t3" / "out")
        t4_out = Path(args.t4_out) if args.t4_out else (root / "runs" / "paper0" / "fix1-t4" / "out")
        t5_out = Path(args.t5_out) if args.t5_out else (root / "runs" / "paper0" / "fix1-t5" / "out")
        t6_out = Path(args.t6_out) if args.t6_out else (root / "runs" / "paper0" / "fix1-t6" / "out")
        t3_sc = Path(args.t3_scores) if args.t3_scores else (root / "runs" / "paper0" / "fix1-t3" / "scores")
        t4_sc = Path(args.t4_scores) if args.t4_scores else (root / "runs" / "paper0" / "fix1-t4" / "scores")
        t5_sc = Path(args.t5_scores) if args.t5_scores else (root / "runs" / "paper0" / "fix1-t5" / "scores")
        t6_sc = Path(args.t6_scores) if args.t6_scores else (root / "runs" / "paper0" / "fix1-t6" / "scores")
        try:
            res = finalize(pulled, out, t3_out=t3_out, t4_out=t4_out, t5_out=t5_out,
                           t6_out=t6_out,
                           t3_scores=t3_sc, t4_scores=t4_sc, t5_scores=t5_sc,
                           t6_scores=t6_sc,
                           kernel_slug=args.kernel_slug, kernel_version=args.kernel_version)
        except RecheckError as exc:
            print(canonical_json({"ok": False, "error": exc.to_dict()}), end="")
            return exc.exit_code
        print(canonical_json({"ok": res["ok"], "verify": res["verify"]}), end="")
        return 0 if res["ok"] else 1
    if args.token_scan:
        paths = args.paths if args.paths else [str(root / "runs" / "paper0" / "fix2" / "recheck_ext")]
        scan = token_scan(paths, allow_hex40=args.allow_hex40)
        if args.scan_out:
            write_json_atomic(args.scan_out, scan, guard=False)
        print(canonical_json(scan), end="")
        return 0 if scan["credential_hits"] == 0 else 1
    ap.print_help()
    return 1


def _dispatch():
    argv = sys.argv[1:]
    if len(argv) == 0 and Path("/kaggle/input").is_dir():
        return kernel_run()
    return cli_main(argv)


if __name__ == "__main__":
    sys.exit(_dispatch())
