#!/usr/bin/env python3
"""p0-audit-t5: fold leakage (outer patient crossing, inner grouping, duplicates).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.
Tier X, public PAD-UFES-20 only (CC BY 4.0).

Runs on a private Kaggle CPU VM with internet disabled. Mounts only the
private mirror dataset ``p0author/wed4-b3-pad20-mirror``. It reads
ONLY ``metadata.csv`` (no image is opened), verifies the pinned byte size and
sha256, and reimplements (never imports) the cx-11 fold rules:

  outer fold: int(sha256('b3-fold|' + patient_key).hexdigest(), 16) % 5
  inner folds: patient label = any malignant image {BCC,SCC,MEL}; k =
      max(2, min(4, n_pos, n_neg)); within each class sort patients by
      sha256('1:' + patient_key) hexdigest and assign each to argmin(counts).

It reports aggregate counts only: patients crossing outer folds, all-image
and biopsied-image fold sizes, per-fold patient counts, inner k/seed, inner
patient crossing, coverage, inner fold patient counts (all patients and within
each outer training split). t4's duplicate cross-fold counts are copied in
Mac-side by ``--finalize`` (the t4 result is never read on the VM).

``--emit`` writes the standalone private Kaggle CPU script kernel
(runs/paper0/audit/t5/kernel/{main.py,kernel-metadata.json}).
``--verify-t4`` sha-verifies the Mac-side t4 result before launch.
``--finalize`` fills the verified t4 duplicate fields and kernel slug/version
into the pulled result on the Mac (fail closed on missing or sha-mismatched
t4 result; never substitutes a guess).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path

# --------------------------------------------------------------------------- #
# Banner / stamp / task identity
# --------------------------------------------------------------------------- #
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-audit-t5"

# --------------------------------------------------------------------------- #
# Frozen data anchors and fold rules
# --------------------------------------------------------------------------- #
KAGGLE_USER = "p0author"
MIRROR_DATASET_REF = "p0author/wed4-b3-pad20-mirror"
METADATA_MEMBER = "metadata.csv"
METADATA_SHA256 = (
    "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
)
METADATA_BYTES = 316209

ALL_CLASSES = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")
MALIGNANT_CLASSES = ("BCC", "SCC", "MEL")
BENIGN_CLASSES = ("ACK", "NEV", "SEK")
REQUIRED_COLUMNS = ("patient_id", "img_id", "diagnostic", "biopsed")
TRUE_STRINGS = {"true", "1", "1.0", "yes", "y", "t"}
FALSE_STRINGS = {"false", "0", "0.0", "no", "n", "f"}
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

N_OUTER_FOLDS = 5
FOLD_SALT = "b3-fold|"
FOLD_RULE = "int(sha256('b3-fold|' + patient_key).hexdigest(), 16) % 5"
INNER_FOLDS = 4
INNER_SEED = 1
INNER_FOLD_RULE = (
    "patient label = any malignant image {BCC,SCC,MEL}; k = max(2, "
    "min(4, n_pos, n_neg)); within each class sort patients by "
    "sha256('1:' + patient_key) hexdigest; assign each to argmin(counts) "
    "(lowest index on ties)"
)

EXPECTED_N_IMAGES = 2298
EXPECTED_N_PATIENTS = 1373
EXPECTED_OUTER_FOLD_SIZES_ALL = [462, 434, 400, 501, 501]
EXPECTED_OUTER_FOLD_SIZES_BIOPSIED = [281, 270, 223, 281, 287]
EXPECTED_INNER_K = 4

# Mac-side t4 aggregate result pins (read only after pull; never on the VM).
T4_TASK_ID = "p0-audit-t4"
T4_RESULT_REL = "runs/paper0/audit/t4/out/p0t4_result.json"
T4_RESULT_SHA256 = (
    "d70a035c8330861d2817f12a636e1789e0d87ee726967fa75073836b70d7ef6d"
)
T4_PULLED_REL = "runs/paper0/audit/t4/pulled/out/p0t4_result.json"
T4_PULLED_SHA256 = (
    "9f238ff013b89ba717157f9bb82032f1686e7d7fa126d197a09e4ff323c14a3a"
)

# --------------------------------------------------------------------------- #
# Compute / kernel constants
# --------------------------------------------------------------------------- #
WALL_CAP_S = 0.02 * 3600.0            # 0.02 CPU-h in-kernel wall = 72 s
KERNEL_TIMEOUT_S = 600
KERNEL_SLUG_DEFAULT = "bx-step0"      # idle existing private CPU slug (decision 122)
KERNEL_SLUG = None
HERE = Path(__file__).resolve().parent
MEDCV_ROOT = HERE.parents[2] if len(HERE.parents) > 2 else HERE
DEFAULT_T5_DIR = MEDCV_ROOT / "runs" / "paper0" / "audit" / "t5"

# --------------------------------------------------------------------------- #
# Token-shape scan patterns (shape only; token files are never opened)
# --------------------------------------------------------------------------- #
TOKEN_PATTERNS = {
    "hf_prefix": re.compile(r"hf_[A-Za-z0-9]{16,}"),
    "kgat_prefix": re.compile(r"KGAT_[A-Za-z0-9_\-]{10,}"),
    "sk_prefix": re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    "ghp_prefix": re.compile(r"\bghp_[A-Za-z0-9]{16,}"),
    "pem_header": re.compile(r"-----BEGIN [A-Z ]+-----"),
    "bearer_header": re.compile(r"(?i)Bearer\s+[A-Za-z0-9\-_\.]{16,}"),
    "hex40": re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{40}(?![0-9a-fA-F])"),
    "token_assignment": re.compile(
        r"(?i)(?:KAGGLE_API_TOKEN|KAGGLE_KEY|KAGGLE_USER_SECRETS_TOKEN|"
        r"KAGGLE_API_V1_TOKEN|HF_TOKEN|WANDB_API_KEY)\s*=\s*[\"']?"
        r"[A-Za-z0-9_\-]{16,}[\"']?"
    ),
}

FORBIDDEN_KEYS = {
    "patient_id", "patient_ids", "patient_key", "unit_id", "unit_ids",
    "unit_hash", "case_id", "image_id", "image_ids", "image_key",
    "img_key", "img_id", "img_ids", "patient_keys", "lesion_id",
    "slide_id", "instance_id", "score_rows", "oof_rows",
    "patient_clusters", "image_paths", "per_image_rows",
}
BANNED_SUBSTRINGS = ("patient_id", "lesion_id", "img_id", "img_key", "PAT_")


class AuditError(RuntimeError):
    """Fixed-code error; its detail carries aggregate counts only."""

    def __init__(self, code, detail=None):
        self.code = str(code)
        self.detail = detail if detail is not None else {}
        super().__init__("%s: %s" % (self.code, self.detail))


def _utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def norm_img_key(value) -> str:
    s = str(value).strip().replace("\\", "/").split("/")[-1].lower()
    for ext in IMAGE_EXTS:
        if s.endswith(ext):
            return s[: -len(ext)]
    return s


def fold_of_patient(patient_key) -> int:
    """Outer fold rule: int(sha256('b3-fold|' + patient_key), 16) % 5."""
    return int(
        hashlib.sha256(
            (FOLD_SALT + str(patient_key)).encode("utf-8")
        ).hexdigest(),
        16,
    ) % N_OUTER_FOLDS


def _parse_bool(raw) -> bool:
    v = str(raw).strip().lower()
    if v in TRUE_STRINGS:
        return True
    if v in FALSE_STRINGS:
        return False
    raise AuditError("unexpected_bool_value", {})


# --------------------------------------------------------------------------- #
# Metadata parsing (metadata.csv only; no image is read)
# --------------------------------------------------------------------------- #
def parse_metadata_csv(raw: bytes, *, expected_bytes=METADATA_BYTES,
                       expected_sha256=METADATA_SHA256) -> dict:
    if expected_bytes is not None and len(raw) != int(expected_bytes):
        raise AuditError("metadata_bytes_mismatch",
                         {"observed": len(raw), "expected": int(expected_bytes)})
    got_sha = sha256_bytes(raw)
    if expected_sha256 is not None and got_sha != expected_sha256:
        raise AuditError("metadata_sha256_mismatch",
                         {"observed": got_sha[:16] + "...",
                          "expected": expected_sha256[:16] + "..."})
    text = raw.decode("utf-8-sig")
    reader = csv.reader(io.StringIO(text))
    try:
        header = [h.strip() for h in next(reader)]
    except StopIteration:
        raise AuditError("metadata_empty", {})
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise AuditError("metadata_columns_missing",
                         {"n_missing": len(missing)})
    idx = {c: header.index(c) for c in REQUIRED_COLUMNS}
    records = []
    seen = set()
    n_malignant = 0
    n_biopsied = 0
    for row in reader:
        if not row or all(not str(x).strip() for x in row):
            continue
        if len(row) != len(header):
            raise AuditError("metadata_ragged_row",
                             {"n_columns": len(row), "expected": len(header)})
        pid = row[idx["patient_id"]].strip()
        img = row[idx["img_id"]].strip()
        diag = row[idx["diagnostic"]].strip().upper()
        bio_raw = row[idx["biopsed"]].strip()
        if not pid or not img or not diag or not bio_raw:
            raise AuditError("metadata_missing_value", {})
        if diag not in MALIGNANT_CLASSES and diag not in BENIGN_CLASSES:
            raise AuditError("unknown_diagnostic_class", {})
        key = norm_img_key(img)
        if not key:
            raise AuditError("empty_image_key", {})
        if key in seen:
            raise AuditError("metadata_duplicate_image_key", {})
        seen.add(key)
        bio = 1 if _parse_bool(bio_raw) else 0
        label = 1 if diag in MALIGNANT_CLASSES else 0
        n_malignant += label
        n_biopsied += bio
        records.append({
            "patient": pid,
            "image_key": key,
            "diagnostic": diag,
            "label": label,
            "biopsied": bio,
        })
    if not records:
        raise AuditError("metadata_no_rows", {})
    return {
        "records": records,
        "metadata_sha256": got_sha,
        "metadata_bytes": len(raw),
        "n_images": len(records),
        "n_patients": len({r["patient"] for r in records}),
        "n_malignant_images": int(n_malignant),
        "n_biopsied_images": int(n_biopsied),
    }


def patient_label_map(records) -> dict:
    labels = {}
    for r in records:
        p = str(r["patient"])
        labels[p] = max(labels.get(p, 0), int(r["label"]))
    return labels


# --------------------------------------------------------------------------- #
# Outer fold statistics
# --------------------------------------------------------------------------- #
def count_patients_crossing(patient_keys, fold_values) -> int:
    seen = {}
    for p, f in zip(patient_keys, fold_values):
        seen.setdefault(str(p), set()).add(int(f))
    return int(sum(1 for s in seen.values() if len(s) > 1))


def compute_outer_block(records) -> dict:
    pids_img = [r["patient"] for r in records]
    folds_img = [fold_of_patient(p) for p in pids_img]
    patient_folds = {}
    for p, f in zip(pids_img, folds_img):
        patient_folds.setdefault(str(p), set()).add(int(f))
    sizes_all = [
        int(sum(1 for f in folds_img if f == k)) for k in range(N_OUTER_FOLDS)
    ]
    sizes_biopsied = [
        int(sum(1 for r, f in zip(records, folds_img)
                if f == k and int(r["biopsied"]) == 1))
        for k in range(N_OUTER_FOLDS)
    ]
    patient_counts = [
        int(sum(1 for s in patient_folds.values() if k in s))
        for k in range(N_OUTER_FOLDS)
    ]
    bio_patients = sorted({str(r["patient"]) for r in records
                           if int(r["biopsied"]) == 1})
    bio_patient_counts = [
        int(sum(1 for p in bio_patients if fold_of_patient(p) == k))
        for k in range(N_OUTER_FOLDS)
    ]
    return {
        "n_patients": int(len(patient_folds)),
        "n_images": int(len(records)),
        "n_patients_crossing_outer_folds":
            count_patients_crossing(pids_img, folds_img),
        "outer_fold_sizes_all": sizes_all,
        "outer_fold_sizes_biopsied": sizes_biopsied,
        "outer_fold_patient_counts": patient_counts,
        "outer_fold_biopsied_patient_counts": bio_patient_counts,
    }


# --------------------------------------------------------------------------- #
# Inner fold rule (reimplemented; deterministic stratified patient grouping)
# --------------------------------------------------------------------------- #
def inner_k_for(n_pos: int, n_neg: int, n_patients: int,
                n_inner: int = INNER_FOLDS) -> int:
    n_pos = int(n_pos)
    n_neg = int(n_neg)
    n_patients = int(n_patients)
    if n_inner < 2:
        raise AuditError("n_folds_invalid", {"n_folds": int(n_inner)})
    if n_pos and n_neg:
        k = int(min(n_inner, n_pos, n_neg))
    else:
        k = int(min(n_inner, n_patients))
    return max(2, k)


def assign_inner_folds(patient_labels, n_folds: int = INNER_FOLDS,
                       seed: int = INNER_SEED) -> dict:
    """patient_key -> inner fold; stratified by label, assigned argmin(counts)."""
    labels = {}
    for pid, lab in patient_labels.items():
        labels[str(pid)] = int(lab)
    if int(n_folds) < 2:
        raise AuditError("n_folds_invalid", {"n_folds": int(n_folds)})
    if len(labels) < int(n_folds):
        raise AuditError("too_few_patients", {"n_patients": len(labels),
                                             "n_folds": int(n_folds)})
    out = {}
    for cls in sorted(set(labels.values())):
        group = sorted(
            (p for p, v in labels.items() if v == cls),
            key=lambda p: hashlib.sha256(
                ("%s:%s" % (seed, p)).encode("utf-8")).hexdigest(),
        )
        counts = [0] * int(n_folds)
        for p in group:
            f = int(min(range(int(n_folds)), key=lambda i: counts[i]))
            out[p] = f
            counts[f] += 1
    return out


def compute_inner_block(records, *, seed: int = INNER_SEED,
                        n_inner: int = INNER_FOLDS) -> dict:
    plabel = patient_label_map(records)
    n_pos = int(sum(plabel.values()))
    n_neg = int(len(plabel) - n_pos)
    k = inner_k_for(n_pos, n_neg, len(plabel), n_inner)
    if len(plabel) < k:
        raise AuditError("too_few_patients_inner",
                         {"n_patients": len(plabel), "k": int(k)})
    inner = assign_inner_folds(plabel, k, seed)
    pids_img = [r["patient"] for r in records]
    missing = [p for p in pids_img if p not in inner]
    if missing:
        raise AuditError("inner_fold_patient_missing", {"n": len(missing)})
    folds_img = [inner[p] for p in pids_img]
    crossing = count_patients_crossing(pids_img, folds_img)
    coverage = bool(
        set(inner.keys()) == set(plabel.keys())
        and all(p in inner for p in pids_img)
    )
    counts = [
        int(sum(1 for v in inner.values() if v == f)) for f in range(k)
    ]
    by_class = {}
    for cls in sorted(set(plabel.values())):
        by_class[str(int(cls))] = [
            int(sum(1 for p, v in inner.items()
                    if v == f and plabel[p] == cls))
            for f in range(k)
        ]
    return {
        "k": int(k),
        "seed": int(seed),
        "n_patients": int(len(plabel)),
        "n_positive_patients": n_pos,
        "n_negative_patients": n_neg,
        "n_patients_crossing_inner_folds": int(crossing),
        "inner_fold_coverage": coverage,
        "inner_fold_patient_grouped": bool(crossing == 0),
        "inner_fold_patient_counts": counts,
        "inner_fold_patient_counts_by_class": by_class,
    }


def compute_inner_within_outer_training(records, *, seed: int = INNER_SEED,
                                        n_inner: int = INNER_FOLDS) -> list:
    """Inner folds formed within each outer fold's training rows only."""
    out = []
    for f in range(N_OUTER_FOLDS):
        train = [r for r in records if fold_of_patient(r["patient"]) != f]
        held_out = {r["patient"] for r in records
                    if fold_of_patient(r["patient"]) == f}
        train_patients = {r["patient"] for r in train}
        overlap = len(train_patients & held_out)
        if overlap != 0:
            raise AuditError("held_out_patient_in_training",
                             {"outer_fold": int(f), "n": int(overlap)})
        blk = compute_inner_block(train, seed=seed, n_inner=n_inner)
        out.append({
            "outer_fold_held_out": int(f),
            "n_train_images": int(len(train)),
            "n_train_patients": int(len(train_patients)),
            "n_train_positive_patients":
                int(blk["n_positive_patients"]),
            "n_train_negative_patients":
                int(blk["n_negative_patients"]),
            "inner_k": int(blk["k"]),
            "inner_seed": int(blk["seed"]),
            "n_patients_crossing_inner_folds":
                int(blk["n_patients_crossing_inner_folds"]),
            "inner_fold_coverage": bool(blk["inner_fold_coverage"]),
            "inner_fold_patient_counts": blk["inner_fold_patient_counts"],
            "held_out_patients_in_training_set": int(overlap),
        })
    return out


# --------------------------------------------------------------------------- #
# Aggregate-only assertion
# --------------------------------------------------------------------------- #
def aggregate_only_problems(obj, path="root"):
    problems = []

    def walk(node, where, depth):
        if depth > 12:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                ks = str(k)
                if ks.lower() in FORBIDDEN_KEYS:
                    problems.append("forbidden key %r at %s" % (ks, where))
                walk(v, where + "." + ks, depth + 1)
        elif isinstance(node, list):
            if len(node) > 100:
                problems.append("long list (%d) at %s" % (len(node), where))
            for i, v in enumerate(node[:100]):
                walk(v, "%s[%d]" % (where, i), depth + 1)
        elif isinstance(node, str):
            for bad in BANNED_SUBSTRINGS:
                if bad in node:
                    problems.append("banned substring %r at %s" % (bad, where))

    walk(obj, path, 0)
    return problems


# --------------------------------------------------------------------------- #
# Combined audit (metadata.csv only)
# --------------------------------------------------------------------------- #
def run_audit(metadata_path, *,
              kernel_slug=KERNEL_SLUG,
              metadata_bytes=METADATA_BYTES,
              metadata_sha256=METADATA_SHA256,
              expected_n_images=EXPECTED_N_IMAGES,
              expected_n_patients=EXPECTED_N_PATIENTS,
              expected_outer_fold_sizes_all=EXPECTED_OUTER_FOLD_SIZES_ALL,
              expected_outer_fold_sizes_biopsied=(
                  EXPECTED_OUTER_FOLD_SIZES_BIOPSIED),
              wall_cap_s=WALL_CAP_S,
              progress=None) -> dict:
    t0 = time.time()
    started_utc = _utcnow()
    if progress is None:
        progress = lambda name, **kw: None  # noqa: E731
    progress("start", kernel_slug=kernel_slug,
             expected_n_images=expected_n_images,
             expected_n_patients=expected_n_patients,
             wall_cap_s=float(wall_cap_s))

    raw = Path(metadata_path).read_bytes()
    parsed = parse_metadata_csv(raw, expected_bytes=metadata_bytes,
                                expected_sha256=metadata_sha256)
    records = parsed["records"]
    progress("metadata_verified", metadata_sha256=parsed["metadata_sha256"],
             metadata_bytes=parsed["metadata_bytes"],
             n_images=parsed["n_images"], n_patients=parsed["n_patients"])

    if (expected_n_images is not None
            and parsed["n_images"] != int(expected_n_images)):
        raise AuditError("n_images_mismatch",
                         {"observed": parsed["n_images"],
                          "expected": int(expected_n_images)})
    if (expected_n_patients is not None
            and parsed["n_patients"] != int(expected_n_patients)):
        raise AuditError("n_patients_mismatch",
                         {"observed": parsed["n_patients"],
                          "expected": int(expected_n_patients)})

    outer = compute_outer_block(records)
    if outer["n_patients_crossing_outer_folds"] != 0:
        raise AuditError("patient_crosses_outer_folds",
                         {"n": int(outer[
                             "n_patients_crossing_outer_folds"])})
    if (expected_outer_fold_sizes_all is not None
            and list(outer["outer_fold_sizes_all"])
            != list(expected_outer_fold_sizes_all)):
        raise AuditError("outer_fold_sizes_all_mismatch",
                         {"observed": outer["outer_fold_sizes_all"],
                          "expected": list(expected_outer_fold_sizes_all)})
    if (expected_outer_fold_sizes_biopsied is not None
            and list(outer["outer_fold_sizes_biopsied"])
            != list(expected_outer_fold_sizes_biopsied)):
        raise AuditError("outer_fold_sizes_biopsied_mismatch",
                         {"observed": outer["outer_fold_sizes_biopsied"],
                          "expected": list(
                              expected_outer_fold_sizes_biopsied)})
    progress("outer_block_done",
             n_patients_crossing_outer_folds=int(
                 outer["n_patients_crossing_outer_folds"]),
             outer_fold_sizes_all=outer["outer_fold_sizes_all"],
             outer_fold_sizes_biopsied=outer["outer_fold_sizes_biopsied"])

    inner = compute_inner_block(records)
    if inner["n_patients_crossing_inner_folds"] != 0:
        raise AuditError("patient_crosses_inner_folds",
                         {"n": int(inner[
                             "n_patients_crossing_inner_folds"])})
    if not inner["inner_fold_coverage"]:
        raise AuditError("inner_fold_coverage_failed", {})
    inner_train = compute_inner_within_outer_training(records)
    for entry in inner_train:
        if entry["n_patients_crossing_inner_folds"] != 0:
            raise AuditError("patient_crosses_inner_folds_train",
                             {"n": int(entry[
                                 "n_patients_crossing_inner_folds"])})
        if not entry["inner_fold_coverage"]:
            raise AuditError("inner_fold_coverage_failed_train", {})
    progress("inner_block_done", inner_k=int(inner["k"]),
             inner_seed=int(inner["seed"]),
             n_patients_crossing_inner_folds=int(
                 inner["n_patients_crossing_inner_folds"]),
             inner_fold_coverage=bool(inner["inner_fold_coverage"]),
             inner_fold_patient_counts=inner["inner_fold_patient_counts"])

    elapsed = round(time.time() - t0, 2)
    result = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "platform": "Kaggle CPU",
        "accelerator": "CPU",
        "kernel_slug": kernel_slug,
        "kernel_version": None,
        "metadata_sha256": parsed["metadata_sha256"],
        "metadata_bytes": parsed["metadata_bytes"],
        "n_patients": int(outer["n_patients"]),
        "n_images": int(outer["n_images"]),
        "n_positive_patients": int(inner["n_positive_patients"]),
        "n_negative_patients": int(inner["n_negative_patients"]),
        "n_malignant_images": int(parsed["n_malignant_images"]),
        "n_biopsied_images": int(parsed["n_biopsied_images"]),
        "fold_rule": FOLD_RULE,
        "fold_rule_salt": FOLD_SALT,
        "n_outer_folds": N_OUTER_FOLDS,
        "outer_fold_sizes_all": outer["outer_fold_sizes_all"],
        "outer_fold_sizes_biopsied": outer["outer_fold_sizes_biopsied"],
        "outer_fold_patient_counts": outer["outer_fold_patient_counts"],
        "outer_fold_biopsied_patient_counts":
            outer["outer_fold_biopsied_patient_counts"],
        "n_patients_crossing_outer_folds":
            int(outer["n_patients_crossing_outer_folds"]),
        "inner_folds": INNER_FOLDS,
        "inner_k": int(inner["k"]),
        "inner_seed": int(inner["seed"]),
        "inner_fold_rule": INNER_FOLD_RULE,
        "n_patients_crossing_inner_folds":
            int(inner["n_patients_crossing_inner_folds"]),
        "inner_fold_coverage": bool(inner["inner_fold_coverage"]),
        "inner_fold_patient_grouped":
            bool(inner["inner_fold_patient_grouped"]),
        "inner_fold_patient_counts": inner["inner_fold_patient_counts"],
        "inner_fold_patient_counts_by_class":
            inner["inner_fold_patient_counts_by_class"],
        "inner_folds_within_outer_training": inner_train,
        "elapsed_s": elapsed,
        "wall_cap_s": float(wall_cap_s),
        "wall_over_cap": bool(elapsed > float(wall_cap_s)),
        "started_utc": started_utc,
    }
    result["finished_utc"] = _utcnow()
    problems = aggregate_only_problems(result)
    if problems:
        raise AuditError("result_not_aggregate_only", {"n": len(problems)})
    result["aggregate_only_assertion"] = "passed"
    progress("audit_done", elapsed_s=elapsed,
             wall_over_cap=result["wall_over_cap"])
    return result


# --------------------------------------------------------------------------- #
# Mac-side: t4 verification + finalize (no VM, no data)
# --------------------------------------------------------------------------- #
def load_t4_result(medcv_root=None, path=None,
                   expected_sha256=T4_RESULT_SHA256) -> dict:
    root = Path(medcv_root) if medcv_root else MEDCV_ROOT
    p = Path(path) if path else (root / T4_RESULT_REL)
    if not p.is_file():
        raise AuditError("t4_result_missing", {"found": 0})
    raw = p.read_bytes()
    sha = sha256_bytes(raw)
    if expected_sha256 is not None and sha != expected_sha256:
        raise AuditError("t4_result_sha_mismatch",
                         {"observed": sha[:16] + "...",
                          "expected": expected_sha256[:16] + "..."})
    data = json.loads(raw.decode("utf-8"))
    if data.get("task") != T4_TASK_ID:
        raise AuditError("t4_result_task_mismatch", {"found_task": 0})
    for block_name, field in (
        ("exact", "n_groups_crossing_outer_folds"),
        ("exact", "n_images_in_cross_fold_groups"),
        ("near", "n_groups_crossing_outer_folds"),
        ("near", "n_images_in_cross_fold_groups"),
    ):
        block = data.get(block_name)
        if not isinstance(block, dict) or field not in block:
            raise AuditError("t4_result_field_missing",
                             {"field": "%s.%s" % (block_name, field)})
    return {"path": str(p), "sha256": sha, "result": data}


def t4_duplicate_fields(t4_result: dict, t4_sha256: str) -> dict:
    ex = t4_result["exact"]
    nr = t4_result["near"]
    exact_groups = int(ex["n_groups_crossing_outer_folds"])
    near_groups = int(nr["n_groups_crossing_outer_folds"])
    exact_images = int(ex["n_images_in_cross_fold_groups"])
    near_images = int(nr["n_images_in_cross_fold_groups"])
    clean = bool(exact_groups == 0 and near_groups == 0)
    return {
        "t4_result_sha256": str(t4_sha256),
        "t4_source_fields": [
            "exact.n_groups_crossing_outer_folds",
            "near.n_groups_crossing_outer_folds",
            "exact.n_images_in_cross_fold_groups",
            "near.n_images_in_cross_fold_groups",
        ],
        "duplicate_exact_groups_crossing_outer_folds": exact_groups,
        "duplicate_near_groups_crossing_outer_folds": near_groups,
        "duplicate_exact_images_in_cross_fold_groups": exact_images,
        "duplicate_near_images_in_cross_fold_groups": near_images,
        "duplicate_claimed_clean": clean,
        "duplicate_claimed_clean_definition": (
            "true iff duplicate_exact_groups_crossing_outer_folds == 0 AND "
            "duplicate_near_groups_crossing_outer_folds == 0"
        ),
        "duplicate_clean_requirement": (
            "exact.n_groups_crossing_outer_folds == 0 AND "
            "near.n_groups_crossing_outer_folds == 0"
        ),
        "duplicate_clean_requirement_pass": clean,
    }


def finalize_result(pulled: dict, t4_result: dict, *, t4_sha256: str,
                    kernel_slug: str, kernel_version: int) -> dict:
    out = json.loads(json.dumps(pulled))
    out.update(t4_duplicate_fields(t4_result, t4_sha256))
    out["kernel_slug"] = str(kernel_slug)
    out["kernel_version"] = int(kernel_version)
    out["finalized_utc"] = _utcnow()
    problems = aggregate_only_problems(out)
    if problems:
        raise AuditError("result_not_aggregate_only", {"n": len(problems)})
    return out


# --------------------------------------------------------------------------- #
# Kernel-side driver (emitted main.py runs this with no arguments)
# --------------------------------------------------------------------------- #
def find_mirror_mount(input_root: str, override=None) -> str:
    if override:
        cands = [override]
    else:
        import glob
        cands = [
            os.path.join(input_root, "wed4-b3-pad20-mirror"),
            os.path.join(input_root, "datasets", "wed4-b3-pad20-mirror"),
            os.path.join(input_root, "datasets", KAGGLE_USER,
                         "wed4-b3-pad20-mirror"),
        ]
        for pat in ("datasets/*/wed4-b3-pad20-mirror",
                    "*/wed4-b3-pad20-mirror"):
            cands.extend(glob.glob(os.path.join(input_root, pat)))
    uniq = []
    seen = set()
    for c in cands:
        rc = os.path.realpath(c)
        if os.path.isdir(rc) and rc not in seen:
            seen.add(rc)
            uniq.append(rc)
    if len(uniq) != 1:
        raise AuditError("mirror_mount_count", {"n": len(uniq)})
    return uniq[0]


def find_metadata_file(mirror_dir: str) -> str:
    cands = []
    for base, dirs, files in os.walk(str(mirror_dir)):
        rel = os.path.relpath(base, str(mirror_dir))
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth > 4:
            dirs[:] = []
            continue
        dirs.sort()
        for f in sorted(files):
            if f.lower() == METADATA_MEMBER:
                cands.append(os.path.join(base, f))
    uniq = sorted({os.path.realpath(p) for p in cands if os.path.isfile(p)})
    if len(uniq) != 1:
        raise AuditError("mirror_metadata_count", {"n": len(uniq)})
    return uniq[0]


def find_metadata_path(input_root=None, metadata_override=None) -> str:
    input_root = input_root or os.environ.get("T5_INPUT_ROOT", "/kaggle/input")
    override = metadata_override or os.environ.get("T5_METADATA_PATH")
    if override:
        if not os.path.isfile(override):
            raise AuditError("metadata_override_missing", {})
        return override
    return find_metadata_file(find_mirror_mount(input_root))


def _redact(text: str) -> str:
    s = str(text)
    return re.sub(r"(hf_|KGAT_|sk-|ghp_)[A-Za-z0-9_\-]{6,}", "<redacted>", s)


def run_kernel(input_root=None, out_dir=None, metadata_override=None) -> int:
    t_start = time.time()
    input_root = input_root or os.environ.get("T5_INPUT_ROOT", "/kaggle/input")
    out_dir = out_dir or os.environ.get("T5_OUT_DIR", "/kaggle/working/out")
    metadata_override = metadata_override or os.environ.get("T5_METADATA_PATH")
    os.makedirs(out_dir, exist_ok=True)
    events = []

    def log(name, **kw):
        rec = {"event": name, "ts": _utcnow(), "task": TASK_ID, "banner": BANNER}
        rec.update(kw)
        line = json.dumps(rec, sort_keys=True, default=str)
        events.append(line)
        print(line, flush=True)

    result_path = os.path.join(out_dir, "p0t5_result.json")
    events_path = os.path.join(out_dir, "p0t5_events.jsonl")
    try:
        if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE") \
                and not os.path.isdir(str(input_root)) and not metadata_override:
            raise AuditError("vm_required", {})
        log("kernel_start", kernel_slug=KERNEL_SLUG)
        mpath = find_metadata_path(input_root, metadata_override)
        log("metadata_located", resolved=True)
        result = run_audit(mpath, kernel_slug=KERNEL_SLUG,
                           wall_cap_s=WALL_CAP_S, progress=log)
        result["elapsed_s"] = round(time.time() - t_start, 2)
        result["wall_over_cap"] = bool(result["elapsed_s"] > WALL_CAP_S)
        result["finished_utc"] = _utcnow()
        problems = aggregate_only_problems(result)
        if problems:
            raise AuditError("result_not_aggregate_only", {"n": len(problems)})
        sha = write_json_atomic(result_path, result)
        log("result_written", path="p0t5_result.json", sha256=sha,
            elapsed_s=result["elapsed_s"],
            wall_over_cap=result["wall_over_cap"],
            n_patients=result["n_patients"], n_images=result["n_images"])
        rc = 0
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", type(exc).__name__)
        detail = getattr(exc, "detail", {})
        err = {
            "banner": BANNER,
            "stamp": STAMP,
            "task": TASK_ID,
            "platform": "Kaggle CPU",
            "accelerator": "CPU",
            "kernel_slug": KERNEL_SLUG,
            "kernel_version": None,
            "error": {"type": type(exc).__name__, "code": _redact(code),
                      "detail": detail},
            "elapsed_s": round(time.time() - t_start, 2),
            "wall_cap_s": WALL_CAP_S,
            "wall_over_cap": bool(time.time() - t_start > WALL_CAP_S),
            "started_utc": _utcnow(),
        }
        log("error", code=_redact(code), detail=detail)
        try:
            write_json_atomic(result_path, err)
        except OSError:
            pass
        rc = 1
    try:
        tmp = events_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for line in events:
                fh.write(line + "\n")
        os.replace(tmp, events_path)
    except OSError:
        pass
    return rc


def write_json_atomic(path, obj) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, str(path))
    return sha256_file(path)


# --------------------------------------------------------------------------- #
# Kernel emission (--emit), token scan
# --------------------------------------------------------------------------- #
def kernel_metadata(slug: str) -> dict:
    return {
        "id": "%s/%s" % (KAGGLE_USER, slug),
        "title": slug,
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "session_timeout_seconds": KERNEL_TIMEOUT_S,
        "dataset_sources": [MIRROR_DATASET_REF],
        "competition_sources": [],
        "kernel_sources": [],
    }


def build_kernel_source(slug: str) -> str:
    src = Path(__file__).resolve().read_text(encoding="utf-8")
    new, n = re.subn(r"(?m)^KERNEL_SLUG = None$",
                     "KERNEL_SLUG = %r" % str(slug), src, count=1)
    if n != 1:
        raise AuditError("emit_slug_placeholder", {"substitutions": n})
    compile(new, "main.py", "exec")
    return new


def emit_kernel(emit_dir=None, slug: str = None) -> dict:
    slug = slug or KERNEL_SLUG_DEFAULT
    out = Path(emit_dir) if emit_dir else DEFAULT_T5_DIR / "kernel"
    out.mkdir(parents=True, exist_ok=True)
    src = build_kernel_source(slug)
    main_path = out / "main.py"
    main_path.write_text(src, encoding="utf-8")
    meta = kernel_metadata(slug)
    meta_path = out / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    return {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "emit_dir": str(out),
        "slug": slug,
        "kernel_slug": "%s/%s" % (KAGGLE_USER, slug),
        "main_sha256": sha256_bytes(src.encode("utf-8")),
        "main_bytes": len(src.encode("utf-8")),
        "metadata_sha256": sha256_bytes(meta_path.read_bytes()),
        "compile_ok": True,
        "metadata": meta,
    }


def token_shape_scan_texts(texts: dict) -> dict:
    hits = []
    n_checked = 0
    for name, text in texts.items():
        n_checked += 1
        for pat_name, pat in TOKEN_PATTERNS.items():
            for m in pat.finditer(text):
                hits.append({"file": str(name), "pattern": pat_name,
                             "span_len": len(m.group(0))})
    return {
        "files_scanned": n_checked,
        "credential_hits": len(hits),
        "hits": hits[:20],
        "token_files_opened": False,
    }


def token_shape_scan_paths(paths) -> dict:
    texts = {}
    suffixes = (".py", ".json", ".md", ".txt", ".log", ".jsonl")
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if (f.is_file() and f.suffix in suffixes
                        and f.name != "token_scan.json"):
                    try:
                        texts[str(f)] = f.read_text(encoding="utf-8",
                                                  errors="replace")
                    except OSError:
                        pass
        elif p.is_file():
            if p.name != "token_scan.json":
                try:
                    texts[str(p)] = p.read_text(encoding="utf-8",
                                              errors="replace")
                except OSError:
                    pass
    return token_shape_scan_texts(texts)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="p0-audit-t5 fold leakage audit")
    ap.add_argument("--emit", action="store_true",
                    help="write the standalone private Kaggle CPU kernel")
    ap.add_argument("--emit-dir", default=None)
    ap.add_argument("--slug", default=KERNEL_SLUG_DEFAULT)
    ap.add_argument("--verify-t4", action="store_true",
                    help="sha-verify the Mac-side t4 result before launch")
    ap.add_argument("--t4-result", default=None)
    ap.add_argument("--finalize", action="store_true",
                    help="copy verified t4 duplicate fields; fill slug/version")
    ap.add_argument("--pulled", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--kernel-slug", default=KERNEL_SLUG_DEFAULT)
    ap.add_argument("--kernel-version", type=int, default=None)
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--scan-paths", nargs="*", default=[])
    ap.add_argument("--scan-out", default=None)
    args = ap.parse_args(argv)

    if args.emit:
        info = emit_kernel(args.emit_dir, slug=args.slug)
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0
    if args.verify_t4:
        try:
            loaded = load_t4_result(path=args.t4_result)
        except AuditError as exc:
            print(json.dumps({"ok": False, "error": exc.code,
                              "detail": exc.detail}, sort_keys=True))
            return 1
        r = loaded["result"]
        out = {
            "ok": True,
            "t4_result_sha256": loaded["sha256"],
            "exact_n_groups_crossing_outer_folds":
                int(r["exact"]["n_groups_crossing_outer_folds"]),
            "near_n_groups_crossing_outer_folds":
                int(r["near"]["n_groups_crossing_outer_folds"]),
            "exact_n_images_in_cross_fold_groups":
                int(r["exact"]["n_images_in_cross_fold_groups"]),
            "near_n_images_in_cross_fold_groups":
                int(r["near"]["n_images_in_cross_fold_groups"]),
            "duplicate_claimed_clean":
                bool(int(r["exact"]["n_groups_crossing_outer_folds"]) == 0
                     and int(r["near"]["n_groups_crossing_outer_folds"]) == 0),
        }
        print(json.dumps(out, sort_keys=True))
        return 0
    if args.finalize:
        if not args.pulled or not args.out:
            ap.error("--finalize requires --pulled and --out")
        if args.kernel_version is None:
            ap.error("--finalize requires --kernel-version")
        loaded = load_t4_result(path=args.t4_result)
        pulled = json.loads(Path(args.pulled).read_text(encoding="utf-8"))
        out = finalize_result(pulled, loaded["result"],
                              t4_sha256=loaded["sha256"],
                              kernel_slug=args.kernel_slug,
                              kernel_version=int(args.kernel_version))
        sha = write_json_atomic(args.out, out)
        print(json.dumps({
            "ok": True, "out": str(args.out), "sha256": sha,
            "pulled_sha256": sha256_file(args.pulled),
            "t4_result_sha256": out["t4_result_sha256"],
            "kernel_slug": out["kernel_slug"],
            "kernel_version": out["kernel_version"],
            "duplicate_exact_groups_crossing_outer_folds":
                out["duplicate_exact_groups_crossing_outer_folds"],
            "duplicate_near_groups_crossing_outer_folds":
                out["duplicate_near_groups_crossing_outer_folds"],
            "duplicate_claimed_clean": out["duplicate_claimed_clean"],
        }, sort_keys=True))
        return 0
    if args.token_scan:
        scan = token_shape_scan_paths(args.scan_paths)
        scan["scanned_utc"] = _utcnow()
        scan["banner"] = BANNER
        scan["stamp"] = STAMP
        out_path = args.scan_out or str(DEFAULT_T5_DIR / "token_scan.json")
        write_json_atomic(out_path, scan)
        print(json.dumps(scan, sort_keys=True))
        return 0 if scan["credential_hits"] == 0 else 1
    return run_kernel()


if __name__ == "__main__":
    raise SystemExit(main())
