#!/usr/bin/env python3
"""t2_target_cohort.py -- p0-audit-t2: target and cohort definition.

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Reads only the PAD-UFES-20 mirror ``metadata.csv`` on the Kaggle CPU VM
(316,209 B, sha256 pinned, fail closed otherwise), verifies the frozen totals,
builds the diagnostic x biopsied aggregate tables (images and patients), cites
the cx-11 positive/negative mapping (file + line range + file sha256), and
recomputes the four cx-11 arm counts (A / B / C / A-restricted).  Emits only
aggregates: never a row, patient key, lesion key or image key.

Mac-side CLI:
    python3 scripts/paper0/audit/t2_target_cohort.py --emit \
        --slug <idle-existing-private-cpu-slug> --version <N> [--out DIR]
    python3 scripts/paper0/audit/t2_target_cohort.py --token-scan [--out DIR]

``--emit`` writes ``<out>/kernel/{main.py,kernel-metadata.json}`` (default
``out`` = ``runs/paper0/audit/t2``), verifies citations against the read-only
source files, compiles the emitted kernel, checks the payload round trip and
writes the token-shape scan + emit record.  No dataset or metadata is read on
the Mac; tests use synthetic CSV fixtures only.
"""
from __future__ import annotations

import argparse
import base64
import copy
import csv
import glob
import hashlib
import io
import json
import os
import py_compile
import re
import shutil
import sys
import tempfile
import time
import traceback
import zlib
from pathlib import Path

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-audit-t2"

KAGGLE_USER = "p0author"
MIRROR_DATASET_REF = KAGGLE_USER + "/wed4-b3-pad20-mirror"
MIRROR_DATASET_NAME = "wed4-b3-pad20-mirror"

METADATA_MEMBER = "metadata.csv"
METADATA_BYTES = 316209
METADATA_SHA256 = (
    "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
)

ALL_CLASSES = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")
EXPECTED_CLASS_COUNTS = {"ACK": 730, "BCC": 845, "MEL": 52, "NEV": 244,
                         "SCC": 192, "SEK": 235}
MALIGNANT_CLASSES = ("BCC", "SCC", "MEL")
BENIGN_CLASSES = ("ACK", "NEV", "SEK")
REQUIRED_COLUMNS = ("patient_id", "lesion_id", "img_id", "diagnostic",
                    "biopsed")
TRUE_STRINGS = {"true", "1", "1.0", "yes", "y", "t"}
FALSE_STRINGS = {"false", "0", "0.0", "no", "n", "f"}

EXPECTED_TOTALS = {
    "n_images": 2298,
    "n_patients": 1373,
    "n_biopsied_images": 1342,
    "n_positive_patients": 643,
    "n_negative_patients": 730,
    "n_mixed_patients": 110,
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

# Mac-side read-only source citations (verified against disk on emit + tests).
CX10_REL = "scripts/sandbox/cx/cx10_b3_pooling.py"
CX10_SHA256 = (
    "fa549ab9763ca88aa31994e6a6f0ae0c851179ccb0d396c8ad56a9127f3932b1"
)
CX10_BYTES = 57921
CX11_REL = "scripts/sandbox/cx/cx11_biopsy_arms.py"
CX11_SHA256 = (
    "7c695a595c7c50971967682ae91a70624bb7865a809da75ce4d82569d2d19687"
)
CX11_BYTES = 29880

PATIENT_RULE = (
    "score = max image probability; label positive iff any included image is "
    "malignant {BCC,SCC,MEL}"
)
IMAGE_LABEL_RULE = "label = 1 if diagnostic in {BCC, SCC, MEL} else 0"
PATIENT_CLASS_OVERLAP_RULE = (
    "Counts may overlap across classes and do not sum to n_patients: a "
    "patient is counted in class c when the patient has at least one image "
    "of class c; the biopsied count requires at least one class-c image with "
    "biopsied true."
)

# Per-ticket cap: 0.02 CPU-h in-kernel wall = 72 s.
MAX_UNIT_S = 72.0
SESSION_TIMEOUT_S = 600

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
DEFAULT_OUT = MEDCV / "runs" / "paper0" / "audit" / "t2"
MODULE_REL = "scripts/paper0/audit/t2_target_cohort.py"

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
        r"KAGGLE_API_V1_TOKEN|HF_TOKEN|WANDB_API_KEY)\s*=\s*[\"'][^\"']{8,}[\"']"),
}

FORBIDDEN_KEYS = {
    "patient_id", "patient_ids", "patient_key", "unit_id", "unit_ids",
    "unit_hash", "case_id", "image_id", "image_ids", "image_key", "img_key",
    "img_id", "img_ids", "patient_keys", "lesion_id", "lesion_key",
    "slide_id", "instance_id", "score_rows", "oof_rows", "patient_clusters",
}
BANNED_SUBSTRINGS = ("patient_id", "lesion_id", "img_id", "img_key", "PAT_")


class T2Error(Exception):
    """Fail-closed error carrying a short code and aggregate-only detail."""

    def __init__(self, code, detail=None):
        super().__init__(code)
        self.code = code
        self.detail = detail or {}


def sha256_bytes(blob):
    return hashlib.sha256(bytes(blob)).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _redact(text):
    s = str(text)
    return re.sub(r"(hf_|KGAT_|sk-|ghp_)[A-Za-z0-9_\-]{6,}", "<redacted>", s)


# --------------------------------------------------------------------------- #
# Metadata parsing (self-contained; mirrors the frozen cx-10 semantics)
# --------------------------------------------------------------------------- #
def norm_img_key(value):
    """Image key normalisation: basename, lowercase, strip image extension."""
    s = str(value).strip().replace("\\", "/").split("/")[-1].lower()
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        if s.endswith(ext):
            s = s[:-len(ext)]
            break
    return s


def _parse_bool(raw):
    v = str(raw).strip().lower()
    if v in TRUE_STRINGS:
        return True
    if v in FALSE_STRINGS:
        return False
    if v == "":
        return None
    raise T2Error("unexpected_bool_value", {})


def parse_metadata_csv(csv_text, *, enforce_frozen=True):
    """Parse metadata.csv; return records (internal) and aggregate totals.

    Records keep patient/img keys only inside the VM process; nothing here is
    written to the aggregate result.  ``enforce_frozen`` compares the totals
    with the pinned PAD-UFES-20 frozen counts and fails closed on mismatch.
    """
    if csv_text.startswith("\ufeff"):
        csv_text = csv_text[1:]
    reader = csv.reader(io.StringIO(csv_text))
    try:
        header = next(reader)
    except StopIteration:
        raise T2Error("metadata_empty", {})
    header = [h.strip() for h in header]
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise T2Error("metadata_columns_missing",
                      {"n_missing_columns": len(missing),
                       "n_columns": len(header)})
    idx = {c: header.index(c) for c in REQUIRED_COLUMNS}
    records = []
    seen = set()
    class_counts = {c: 0 for c in ALL_CLASSES}
    n_biopsied = 0
    n_missing = {c: 0 for c in REQUIRED_COLUMNS}
    for row in reader:
        if not row or all(not str(x).strip() for x in row):
            continue
        if len(row) != len(header):
            raise T2Error("metadata_ragged_row",
                          {"n_columns": len(row), "expected": len(header)})
        vals = {c: row[idx[c]].strip() for c in REQUIRED_COLUMNS}
        for c, v in vals.items():
            if not v:
                n_missing[c] += 1
        if any(not vals[c] for c in REQUIRED_COLUMNS):
            continue
        diag = vals["diagnostic"].upper()
        if diag not in MALIGNANT_CLASSES and diag not in BENIGN_CLASSES:
            raise T2Error("unknown_diagnostic_class",
                          {"n_unknown_values": 1})
        class_counts[diag] += 1
        bio = _parse_bool(vals["biopsed"])
        if bio is None:
            raise T2Error("biopsed_missing_value", {})
        img_key = norm_img_key(vals["img_id"])
        if not img_key:
            raise T2Error("empty_image_key", {})
        if img_key in seen:
            raise T2Error("duplicate_image_key_in_metadata", {})
        seen.add(img_key)
        label = 1 if diag in MALIGNANT_CLASSES else 0
        if bio:
            n_biopsied += 1
        records.append({
            "img_key": img_key,
            "patient_key": vals["patient_id"],
            "diagnostic": diag,
            "label": int(label),
            "biopsied": 1 if bio else 0,
        })
    if any(n_missing.values()):
        raise T2Error("metadata_missing_values",
                      {"n_missing_values": int(sum(n_missing.values()))})
    n = len(records)
    labels = {}
    has_benign = {}
    for r in records:
        p = r["patient_key"]
        labels[p] = max(labels.get(p, 0), int(r["label"]))
        if int(r["label"]) == 0:
            has_benign[p] = True
    n_patients = len(labels)
    n_pos = int(sum(labels.values()))
    n_mixed = int(sum(1 for p, lab in labels.items()
                      if lab == 1 and has_benign.get(p, False)))
    totals = {
        "n_images": n,
        "n_patients": n_patients,
        "n_biopsied_images": n_biopsied,
        "n_positive_patients": n_pos,
        "n_negative_patients": n_patients - n_pos,
        "n_mixed_patients": n_mixed,
        "class_counts": class_counts,
    }
    if enforce_frozen:
        failures = []
        if n != EXPECTED_TOTALS["n_images"]:
            failures.append("n_images")
        if n_patients != EXPECTED_TOTALS["n_patients"]:
            failures.append("n_patients")
        if class_counts != EXPECTED_CLASS_COUNTS:
            failures.append("class_counts")
        if n_biopsied != EXPECTED_TOTALS["n_biopsied_images"]:
            failures.append("n_biopsied_images")
        if n_pos != EXPECTED_TOTALS["n_positive_patients"]:
            failures.append("n_positive_patients")
        if (n_patients - n_pos) != EXPECTED_TOTALS["n_negative_patients"]:
            failures.append("n_negative_patients")
        if n_mixed != EXPECTED_TOTALS["n_mixed_patients"]:
            failures.append("n_mixed_patients")
        if failures:
            raise T2Error("metadata_count_mismatch",
                          {"failures": failures[:10],
                           "observed": copy.deepcopy(totals)})
    return {"records": records, "totals": totals}


def verify_metadata_file(path, *, expected_bytes=None, expected_sha256=None):
    """Read metadata.csv bytes; fail closed on size/sha256; decode UTF-8-sig."""
    if expected_bytes is None:
        expected_bytes = METADATA_BYTES
    if expected_sha256 is None:
        expected_sha256 = METADATA_SHA256
    raw = Path(path).read_bytes()
    if len(raw) != int(expected_bytes):
        raise T2Error("metadata_bytes_mismatch",
                      {"observed_bytes": len(raw),
                       "expected_bytes": int(expected_bytes)})
    got = sha256_bytes(raw)
    if got != expected_sha256:
        raise T2Error("metadata_sha256_mismatch",
                      {"observed_sha256": got,
                       "expected_sha256": expected_sha256})
    return raw.decode("utf-8-sig"), len(raw), got


# --------------------------------------------------------------------------- #
# Aggregate analysis
# --------------------------------------------------------------------------- #
def _patient_labels(records):
    labels = {}
    has_benign = {}
    for r in records:
        p = r["patient_key"]
        lab = int(r["label"])
        labels[p] = max(labels.get(p, 0), lab)
        if lab == 0:
            has_benign[p] = True
    return labels, has_benign


def compute_totals(records):
    labels, has_benign = _patient_labels(records)
    n_patients = len(labels)
    n_pos = int(sum(labels.values()))
    n_mixed = int(sum(1 for p, lab in labels.items()
                      if lab == 1 and has_benign.get(p, False)))
    bio_patients = {r["patient_key"] for r in records
                    if int(r["biopsied"]) == 1}
    class_counts = {c: 0 for c in ALL_CLASSES}
    for r in records:
        class_counts[r["diagnostic"]] += 1
    return {
        "n_images": int(len(records)),
        "n_patients": int(n_patients),
        "n_biopsied_images": int(sum(int(r["biopsied"]) for r in records)),
        "n_biopsied_patients": int(len(bio_patients)),
        "n_positive_patients": n_pos,
        "n_negative_patients": int(n_patients - n_pos),
        "n_mixed_patients": n_mixed,
        "n_malignant_images": int(sum(int(r["label"]) for r in records)),
        "n_benign_images": int(sum(1 for r in records if int(r["label"]) == 0)),
        "class_image_counts": class_counts,
    }


def diagnostic_biopsed_tables(records):
    """diagnostic x biopsied aggregate tables over images and over patients."""
    image_counts = {}
    for c in ALL_CLASSES:
        n = sum(1 for r in records if r["diagnostic"] == c)
        b1 = sum(1 for r in records
                 if r["diagnostic"] == c and int(r["biopsied"]) == 1)
        image_counts[c] = {
            "n_images": int(n),
            "n_images_biopsied_true": int(b1),
            "n_images_biopsied_false": int(n - b1),
        }
    any_pat = {c: set() for c in ALL_CLASSES}
    bio_pat = {c: set() for c in ALL_CLASSES}
    for r in records:
        c = r["diagnostic"]
        any_pat[c].add(r["patient_key"])
        if int(r["biopsied"]) == 1:
            bio_pat[c].add(r["patient_key"])
    patient_counts = {}
    for c in ALL_CLASSES:
        patient_counts[c] = {
            "n_patients_with_any_image_of_class": int(len(any_pat[c])),
            "n_patients_with_any_biopsied_image_of_class": int(len(bio_pat[c])),
        }
    return image_counts, patient_counts


def _arm_counts(patients, label_map, n_images):
    n = int(len(patients))
    pos = int(sum(int(label_map.get(p, 0)) for p in patients))
    return {
        "n_patients": n,
        "n_positive_patients": pos,
        "n_negative_patients": int(n - pos),
        "n_images": int(n_images),
    }


def compute_arm_counts(records):
    """cx-11 arm counts (counts only; identical definition to cx-11).

    A            all images / all patients.
    B            biopsied-image patients, targets rebuilt from biopsied
                 images, evaluated on biopsied images.
    C            biopsied images only (same patient set and targets as B).
    A_restricted all images of B's patient set (targets from all images).
    """
    all_labels, _ = _patient_labels(records)
    all_patients = sorted(all_labels)
    counts_A = _arm_counts(all_patients, all_labels, len(records))

    bio_records = [r for r in records if int(r["biopsied"]) == 1]
    bio_patients = sorted({r["patient_key"] for r in bio_records})
    bio_labels, _ = _patient_labels(bio_records)
    counts_B = _arm_counts(bio_patients, bio_labels, len(bio_records))
    counts_C = _arm_counts(bio_patients, bio_labels, len(bio_records))

    restricted_set = set(bio_patients)
    restricted_records = [r for r in records
                          if r["patient_key"] in restricted_set]
    counts_AR = _arm_counts(bio_patients, all_labels, len(restricted_records))
    n_disagree = int(sum(
        1 for p in bio_patients
        if int(bio_labels.get(p, 0)) != int(all_labels.get(p, 0))))
    return {
        "A": counts_A,
        "B": counts_B,
        "C": counts_C,
        "A_restricted": counts_AR,
    }, n_disagree


def check_cx11_counts(arm_counts, totals):
    mismatches = []
    for arm in ("A", "B", "C", "A_restricted"):
        exp = EXPECTED_ARM_COUNTS[arm]
        got = arm_counts.get(arm, {})
        for key in ("n_patients", "n_positive_patients",
                    "n_negative_patients", "n_images"):
            if got.get(key) != exp[key]:
                mismatches.append("arm_counts.%s.%s" % (arm, key))
    for key, want in EXPECTED_TOTALS.items():
        if totals.get(key) != want:
            mismatches.append(key)
    if totals.get("class_image_counts") != EXPECTED_CLASS_COUNTS:
        mismatches.append("class_image_counts")
    return (not mismatches), mismatches


def mapping_citation():
    return {
        "positive_classes": list(MALIGNANT_CLASSES),
        "negative_classes": list(BENIGN_CLASSES),
        "image_label_rule": IMAGE_LABEL_RULE,
        "patient_rule": PATIENT_RULE,
        "citations": [
            {"file": CX10_REL, "file_sha256": CX10_SHA256,
             "line_range": "65-68",
             "states": "EXPECTED_CLASS_COUNTS, MALIGNANT_CLASSES=(BCC,SCC,MEL), "
                       "BENIGN_CLASSES=(ACK,NEV,SEK)"},
            {"file": CX10_REL, "file_sha256": CX10_SHA256,
             "line_range": "74-75",
             "states": "REQUIRED_COLUMNS tuple (5 columns, including biopsed)"},
            {"file": CX10_REL, "file_sha256": CX10_SHA256,
             "line_range": "781",
             "states": "image label = 1 if diagnostic in MALIGNANT_CLASSES "
                       "else 0"},
            {"file": CX11_REL, "file_sha256": CX11_SHA256,
             "line_range": "129-145",
             "states": "stated arm sets EXPECTED_ALL and EXPECTED_BIOPSY "
                       "(stop line)"},
            {"file": CX11_REL, "file_sha256": CX11_SHA256,
             "line_range": "441",
             "states": "patient rule: " + PATIENT_RULE},
        ],
    }


def analyze_records(records):
    """Pure aggregate analysis of parsed records; no ids leave this function."""
    image_counts, patient_counts = diagnostic_biopsed_tables(records)
    totals = compute_totals(records)
    arm_counts, n_disagree = compute_arm_counts(records)
    match, mismatches = check_cx11_counts(arm_counts, totals)
    out = {
        "diagnostic_biopsed_image_counts": image_counts,
        "diagnostic_biopsed_patient_counts": patient_counts,
        "patient_class_overlap_rule": PATIENT_CLASS_OVERLAP_RULE,
        "positive_classes": list(MALIGNANT_CLASSES),
        "negative_classes": list(BENIGN_CLASSES),
        "patient_rule": PATIENT_RULE,
        "image_label_rule": IMAGE_LABEL_RULE,
        "mapping_citation": mapping_citation(),
        "arm_counts": arm_counts,
        "n_label_disagreements_B_vs_A_restricted": int(n_disagree),
        "cx11_counts_match": bool(match),
        "cx11_counts_mismatches": list(mismatches[:20]),
    }
    out.update(totals)
    return out


def assert_aggregate_only(obj, path="root"):
    """Return forbidden per-unit keys/rows/patterns found in an aggregate."""
    problems = []

    def walk(node, where, depth):
        if depth > 12:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                ks = str(k)
                if ks.lower() in FORBIDDEN_KEYS:
                    problems.append("forbidden key %r at %s" % (ks, where))
                for bad in BANNED_SUBSTRINGS:
                    if bad in ks:
                        problems.append("banned substring %r in key at %s"
                                        % (bad, where))
                walk(v, where + "." + ks, depth + 1)
        elif isinstance(node, list):
            if len(node) > 100:
                problems.append("long list (%d) at %s" % (len(node), where))
            for i, v in enumerate(node[:100]):
                walk(v, "%s[%d]" % (where, i), depth + 1)
        elif isinstance(node, str):
            for bad in BANNED_SUBSTRINGS:
                if bad in node:
                    problems.append("banned substring %r in value at %s"
                                    % (bad, where))

    walk(obj, path, 0)
    return problems


# --------------------------------------------------------------------------- #
# Token-shape scan (shape only; never opens token files)
# --------------------------------------------------------------------------- #
def token_shape_scan_texts(texts):
    hits = []
    n_checked = 0
    for name, text in texts.items():
        n_checked += 1
        for pat_name, pat in TOKEN_PATTERNS.items():
            for m in pat.finditer(text):
                hits.append({"file": name, "pattern": pat_name,
                             "span_len": len(m.group(0))})
    return {"files_scanned": n_checked, "credential_hits": len(hits),
            "hits": hits[:20], "token_files_opened": False}


def token_shape_scan_paths(paths):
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
                texts[str(p)] = p.read_text(encoding="utf-8", errors="replace")
    return token_shape_scan_texts(texts)


# --------------------------------------------------------------------------- #
# Citation verification (Mac side)
# --------------------------------------------------------------------------- #
def verify_source_citations(medcv_root=None):
    """Verify the cited cx-10/cx-11 files (bytes, sha256, line content)."""
    root = Path(medcv_root or MEDCV)
    checks = []
    cx10 = (root / CX10_REL).read_bytes()
    if len(cx10) != CX10_BYTES or sha256_bytes(cx10) != CX10_SHA256:
        raise T2Error("cx10_source_pin_mismatch",
                      {"file": CX10_REL, "bytes": len(cx10)})
    cx11 = (root / CX11_REL).read_bytes()
    if len(cx11) != CX11_BYTES or sha256_bytes(cx11) != CX11_SHA256:
        raise T2Error("cx11_source_pin_mismatch",
                      {"file": CX11_REL, "bytes": len(cx11)})
    l10 = cx10.decode("utf-8").splitlines()
    l11 = cx11.decode("utf-8").splitlines()

    def seg(lines, a, b):
        return "\n".join(lines[a - 1:b])

    s65 = seg(l10, 65, 68)
    s74 = seg(l10, 74, 75)
    s781 = seg(l10, 781, 781)
    s129 = seg(l11, 129, 145)
    s441 = seg(l11, 441, 441)
    ok_lines = [
        ("cx10:65-68 EXPECTED_CLASS_COUNTS",
         "EXPECTED_CLASS_COUNTS = " in s65),
        ("cx10:65-68 MALIGNANT_CLASSES",
         'MALIGNANT_CLASSES = ("BCC", "SCC", "MEL")' in s65),
        ("cx10:65-68 BENIGN_CLASSES",
         'BENIGN_CLASSES = ("ACK", "NEV", "SEK")' in s65),
        ("cx10:74-75 REQUIRED_COLUMNS", "REQUIRED_COLUMNS = " in s74
         and '"biopsed"' in s74),
        ("cx10:781 label rule",
         "label = 1 if diag in MALIGNANT_CLASSES else 0" in s781),
        ("cx11:129-145 EXPECTED_ALL", "EXPECTED_ALL = {" in s129
         and '"n_patients": 1373' in s129),
        ("cx11:129-145 EXPECTED_BIOPSY", "EXPECTED_BIOPSY = {" in s129
         and '"n_patients": 783' in s129),
        ("cx11:441 patient rule", PATIENT_RULE in s441),
    ]
    bad = [name for name, ok in ok_lines if not ok]
    if bad:
        raise T2Error("citation_line_check_failed",
                      {"failed": bad, "n_checked": len(ok_lines)})
    for name, ok in ok_lines:
        checks.append({"check": name, "ok": bool(ok)})
    return {
        "ok": True,
        "cx10": {"file": CX10_REL, "bytes": len(cx10),
                 "sha256": sha256_bytes(cx10)},
        "cx11": {"file": CX11_REL, "bytes": len(cx11),
                 "sha256": sha256_bytes(cx11)},
        "line_checks": checks,
    }


# --------------------------------------------------------------------------- #
# VM side: locate the mount, analyze, write aggregate result
# --------------------------------------------------------------------------- #
def resolve_mirror_dir(input_root=None, override=None):
    input_root = input_root or os.environ.get("P0T2_INPUT_ROOT", "/kaggle/input")
    if override:
        cands = [override]
    else:
        cands = [
            os.path.join(input_root, MIRROR_DATASET_NAME),
            os.path.join(input_root, "datasets", MIRROR_DATASET_NAME),
            os.path.join(input_root, "datasets", KAGGLE_USER,
                         MIRROR_DATASET_NAME),
        ]
        for pat in ("datasets/*/" + MIRROR_DATASET_NAME,
                    "*/" + MIRROR_DATASET_NAME):
            cands.extend(glob.glob(os.path.join(input_root, pat)))
    uniq = []
    seen = set()
    for c in cands:
        rc = os.path.realpath(c)
        if os.path.isdir(rc) and rc not in seen:
            seen.add(rc)
            uniq.append(c)
    if len(uniq) != 1:
        raise T2Error("mirror_mount_count", {"n_mounts": len(uniq)})
    return uniq[0]


def find_metadata_file(mirror_dir):
    cands = []
    for base, dirs, files in os.walk(mirror_dir):
        depth = os.path.relpath(base, mirror_dir).count(os.sep)
        if depth > 3:
            dirs[:] = []
            continue
        if METADATA_MEMBER in files:
            cands.append(os.path.join(base, METADATA_MEMBER))
    uniq = sorted({os.path.realpath(p) for p in cands if os.path.isfile(p)})
    if len(uniq) != 1:
        raise T2Error("metadata_file_count", {"n_files": len(uniq)})
    return uniq[0]


def resolve_metadata_path(input_root=None, metadata_override=None):
    override = metadata_override or os.environ.get("P0T2_METADATA_PATH")
    if override:
        if not os.path.isfile(override):
            raise T2Error("metadata_override_missing", {})
        return override
    mirror_dir = resolve_mirror_dir(input_root=input_root, override=None)
    return find_metadata_file(mirror_dir)


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)
    return sha256_file(path)


def _write_events(out_dir, events):
    path = os.path.join(out_dir, "p0t2_events.jsonl")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for line in events:
            fh.write(line + "\n")
    os.replace(tmp, path)
    return sha256_file(path)


def run_vm(out_dir, kernel_slug, kernel_version, *, kernel_title=None,
           metadata_override=None, input_root=None, started_ts=None,
           wall_cap_s=MAX_UNIT_S, enforce_pins=True):
    """Run the VM analysis on metadata.csv and write aggregate-only output."""
    t0 = time.time() if started_ts is None else float(started_ts)
    started_utc = _utc()
    out_dir = str(out_dir or "/kaggle/working/out")
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, "p0t2_result.json")
    events = []

    def log(event, **kw):
        rec = {"event": event, "ts": _utc(), "task": TASK_ID,
               "banner": BANNER}
        rec.update(kw)
        events.append(json.dumps(rec, sort_keys=True, default=str))
        print(events[-1], flush=True)

    log("start", kernel_slug=kernel_slug, kernel_title=kernel_title,
        kernel_version=kernel_version, wall_cap_s=wall_cap_s)
    metadata_path = resolve_metadata_path(input_root=input_root,
                                          metadata_override=metadata_override)
    if enforce_pins:
        csv_text, meta_bytes, meta_sha = verify_metadata_file(metadata_path)
    else:
        raw = Path(metadata_path).read_bytes()
        meta_bytes, meta_sha = len(raw), sha256_bytes(raw)
        csv_text = raw.decode("utf-8-sig")
    log("metadata_verified", metadata_bytes=meta_bytes,
        metadata_sha256=meta_sha, images_opened=0, pixels_read=0)
    parsed = parse_metadata_csv(csv_text, enforce_frozen=True)
    records = parsed["records"]
    log("metadata_parsed", n_images=len(records),
        n_patients=len({r["patient_key"] for r in records}))
    analysis = analyze_records(records)
    finished_utc = _utc()
    elapsed = round(time.time() - t0, 2)
    status = "OK" if analysis["cx11_counts_match"] else "CX11_COUNTS_MISMATCH"
    result = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "status": status,
        "platform": "kaggle_cpu",
        "accelerator": "CPU",
        "images_opened": 0,
        "pixels_read": 0,
        "metadata_bytes": int(meta_bytes),
        "metadata_sha256": meta_sha,
        "metadata_bytes_expected": int(METADATA_BYTES),
        "metadata_sha256_expected": METADATA_SHA256,
        "kernel_slug": kernel_slug,
        "kernel_title": kernel_title,
        "kernel_version": kernel_version,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "elapsed_s": elapsed,
        "wall_cap_s": float(wall_cap_s),
        "wall_over_cap": bool(elapsed > float(wall_cap_s)),
    }
    result.update(analysis)
    problems = assert_aggregate_only(result)
    if problems:
        raise T2Error("result_not_aggregate_only",
                      {"problems": problems[:5]})
    text_check = json.dumps(result, sort_keys=True)
    for bad in BANNED_SUBSTRINGS:
        if bad in text_check:
            raise T2Error("result_banned_substring", {"substring": bad})
    sha = _write_json(result_path, result)
    log("result_written", path="p0t2_result.json", sha256=sha,
        status=status, elapsed_s=elapsed, wall_over_cap=result["wall_over_cap"],
        cx11_counts_match=analysis["cx11_counts_match"],
        n_images=analysis["n_images"], n_patients=analysis["n_patients"],
        n_biopsied_images=analysis["n_biopsied_images"],
        n_positive_patients=analysis["n_positive_patients"],
        n_negative_patients=analysis["n_negative_patients"],
        n_mixed_patients=analysis["n_mixed_patients"])
    _write_events(out_dir, events)
    return result


# --------------------------------------------------------------------------- #
# Kernel emit (Mac side)
# --------------------------------------------------------------------------- #
def kernel_metadata(slug):
    return {
        "code_file": "main.py",
        "competition_sources": [],
        "dataset_sources": [MIRROR_DATASET_REF],
        "enable_gpu": False,
        "enable_internet": False,
        "enable_tpu": False,
        "id": KAGGLE_USER + "/" + slug,
        "is_private": True,
        "kernel_sources": [],
        "kernel_type": "script",
        "language": "python",
        "session_timeout_seconds": SESSION_TIMEOUT_S,
        "title": slug,
    }


def emit_main(payload, full_slug, slug, version):
    payload_json = json.dumps(payload, sort_keys=True)
    return '''#!/usr/bin/env python3
"""p0-audit-t2 target/cohort audit: private Kaggle CPU kernel (emitted).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Boots a sha256-pinned payload of t2_target_cohort.py, locates the mounted PAD
mirror metadata.csv, verifies its bytes and sha256 (fail closed), builds the
diagnostic x biopsied aggregate tables and the four cx-11 arm counts, and
writes aggregate-only p0t2_result.json (+ p0t2_events.jsonl).  No image is
opened; no per-row, patient key, lesion key or image key is emitted.
"""
from __future__ import annotations

import base64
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

BANNER = %r
STAMP = %r
TASK_ID = %r
KERNEL_SLUG = %r
KERNEL_TITLE = %r
KERNEL_VERSION = %r
MAX_UNIT_S = %r
PAYLOAD = json.loads(%r)


def _utc():
    return time.strftime("%%Y-%%m-%%dT%%H:%%M:%%SZ", time.gmtime())


def _redact(text):
    s = str(text)
    return re.sub(r"(hf_|KGAT_|sk-|ghp_)[A-Za-z0-9_\\-]{6,}", "<redacted>", s)


_EVENTS = []


def _log(event, **kw):
    rec = {"event": event, "ts": _utc(), "task": TASK_ID, "banner": BANNER}
    rec.update(kw)
    line = json.dumps(rec, sort_keys=True, default=str)
    _EVENTS.append(line)
    print(line, flush=True)


def _boot_payload():
    root = tempfile.mkdtemp(prefix="p0t2_payload_")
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


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\\n")
    os.replace(tmp, path)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _write_events(out_dir):
    path = os.path.join(out_dir, "p0t2_events.jsonl")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for line in _EVENTS:
            fh.write(line + "\\n")
    os.replace(tmp, path)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    t0 = time.time()
    out_dir = os.environ.get("P0T2_OUT_DIR", "/kaggle/working/out")
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, "p0t2_result.json")
    report = {"banner": BANNER, "stamp": STAMP, "task": TASK_ID,
              "kernel_slug": KERNEL_SLUG, "kernel_title": KERNEL_TITLE,
              "kernel_version": KERNEL_VERSION, "started_utc": _utc()}
    root = None
    try:
        if os.environ.get("P0T2_ALLOW_LOCAL") != "1":
            if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE") \\
                    and not os.path.isdir("/kaggle/input"):
                raise RuntimeError("VM_REQUIRED")
        root = _boot_payload()
        sys.path.insert(0, os.path.join(root, "scripts/paper0/audit"))
        import t2_target_cohort as mod
        res = mod.run_vm(out_dir, KERNEL_SLUG, KERNEL_VERSION,
                         kernel_title=KERNEL_TITLE, started_ts=t0)
        result_sha = hashlib.sha256(open(result_path, "rb").read()).hexdigest()
        _log("done", status=res.get("status"),
             elapsed_s=res.get("elapsed_s"),
             cx11_counts_match=res.get("cx11_counts_match"),
             result_sha256=result_sha)
        return 0 if res.get("status") == "OK" else 1
    except Exception as exc:
        tb = _redact(traceback.format_exc())
        report["error"] = {"type": type(exc).__name__,
                           "message": _redact(str(exc))[:400]}
        report["traceback_tail"] = tb[-2000:]
        report["elapsed_s"] = round(time.time() - t0, 2)
        report["wall_cap_s"] = MAX_UNIT_S
        report["wall_over_cap"] = bool(time.time() - t0 > MAX_UNIT_S)
        report["status"] = "ERROR"
        try:
            _write_json(result_path, report)
            _write_events(out_dir)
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
''' % (BANNER, STAMP, TASK_ID, full_slug, slug, int(version), MAX_UNIT_S,
       payload_json)


def collect_payload(module_path=None):
    module_path = Path(module_path or (MEDCV / MODULE_REL))
    blob = module_path.read_bytes()
    return {
        MODULE_REL: {
            "sha256": sha256_bytes(blob),
            "bytes": len(blob),
            "b64": base64.b64encode(zlib.compress(blob, 9)).decode("ascii"),
        }
    }


def payload_roundtrip_check(main_path, payload):
    text = Path(main_path).read_text(encoding="utf-8")
    m = re.search(r"PAYLOAD = json\.loads\((.*)\)\n", text)
    if not m:
        return {"ok": False, "reason": "payload_not_found"}
    loaded = json.loads(eval(m.group(1)))  # noqa: S307 - self-emitted literal
    ok = True
    details = {}
    for rel, meta in loaded.items():
        blob = zlib.decompress(base64.b64decode(meta["b64"]))
        got = sha256_bytes(blob)
        good = bool(got == meta["sha256"] == payload[rel]["sha256"])
        ok = ok and good
        details[rel] = {"ok": good, "bytes": len(blob), "sha256": got}
    return {"ok": bool(ok), "files": details}


def emit_kernel(out_dir, slug, version, module_path=None):
    out_dir = Path(out_dir)
    slug = str(slug).strip().strip("/")
    if "/" in slug:
        # accept full owner/slug input but keep the bare title
        owner, _, bare = slug.rpartition("/")
        if owner != KAGGLE_USER:
            raise T2Error("slug_owner_mismatch", {"owner": owner})
        slug = bare
    if not slug:
        raise T2Error("slug_required", {})
    if not isinstance(version, int) or version <= 0:
        raise T2Error("version_positive_int_required", {})
    cit = verify_source_citations(MEDCV)
    kdir = out_dir / "kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    payload = collect_payload(module_path=module_path)
    full_slug = KAGGLE_USER + "/" + slug
    text = emit_main(payload, full_slug, slug, version)
    main_path = kdir / "main.py"
    main_path.write_text(text, encoding="utf-8")
    meta = kernel_metadata(slug)
    meta_path = kdir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    py_compile.compile(str(main_path), doraise=True)
    rt = payload_roundtrip_check(main_path, payload)
    scan = token_shape_scan_paths([
        kdir, MEDCV / MODULE_REL,
        MEDCV / "scripts/paper0/audit/test_t2_target_cohort.py",
    ])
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
          and checks["enable_gpu"] is False and checks["enable_tpu"] is False
          and checks["enable_internet"] is False
          and checks["kernel_type"] == "script"
          and checks["id"] == full_slug and checks["title"] == slug
          and checks["dataset_sources"] == [MIRROR_DATASET_REF]
          and checks["kernel_sources"] == []
          and checks["competition_sources"] == []
          and rt.get("ok") and scan.get("credential_hits") == 0)
    checks["ok"] = bool(ok)
    record = {
        "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
        "slug": slug, "kernel_slug": full_slug, "kernel_version": version,
        "max_unit_s": MAX_UNIT_S,
        "payload_pins": {r: {"sha256": m["sha256"], "bytes": m["bytes"]}
                         for r, m in payload.items()},
        "main_sha256": sha256_file(main_path),
        "metadata_sha256": sha256_file(meta_path),
        "metadata": meta,
        "citations": cit,
        "checks": checks,
    }
    (out_dir / "emit_record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description="p0-audit-t2 target/cohort tool")
    ap.add_argument("--emit", action="store_true",
                    help="emit runs/paper0/audit/t2/kernel/{main.py,metadata}")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--slug", default=None,
                    help="bare idle existing private CPU Kaggle slug")
    ap.add_argument("--version", type=int, default=None,
                    help="expected new version number of the host slug")
    ap.add_argument("--token-scan", action="store_true",
                    help="scan out dir + module/test, write token_scan.json")
    args = ap.parse_args(argv)
    if args.token_scan:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        scan = token_shape_scan_paths([
            out, MEDCV / MODULE_REL,
            MEDCV / "scripts/paper0/audit/test_t2_target_cohort.py",
        ])
        scan["scanned_utc"] = _utc()
        scan["banner"] = BANNER
        scan["stamp"] = STAMP
        (out / "token_scan.json").write_text(
            json.dumps(scan, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        print(json.dumps(scan, sort_keys=True))
        return 0 if scan["credential_hits"] == 0 else 1
    if args.emit:
        if not args.slug or args.version is None:
            ap.error("--emit requires --slug and --version")
        rec = emit_kernel(args.out, args.slug, args.version)
        print(json.dumps({
            "ok": rec["checks"]["ok"],
            "kernel_slug": rec["kernel_slug"],
            "kernel_version": rec["kernel_version"],
            "main_sha256": rec["main_sha256"],
            "metadata_sha256": rec["metadata_sha256"],
            "payload_roundtrip": rec["checks"]["payload_roundtrip"]["ok"],
            "credential_hits": rec["checks"]["token_scan"]["credential_hits"],
        }, sort_keys=True))
        return 0 if rec["checks"]["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
