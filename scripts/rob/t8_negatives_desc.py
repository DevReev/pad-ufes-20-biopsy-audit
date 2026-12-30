#!/usr/bin/env python3
"""t8_negatives_desc.py -- p0-fix1-t8: negatives description (kept vs removed).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Reads only the PAD-UFES-20 mirror ``metadata.csv`` on the Kaggle CPU VM
(316,209 B, sha256 pinned, fail closed otherwise), verifies the frozen
counts, splits negative patients into kept (negative patients inside the
783-patient biopsied-image panel) and removed, and writes aggregate-only
descriptive tables (diagnosis mix, age band, Fitzpatrick, region, images per
patient, image size per patient, image size/device fields) with counts,
percentages and printed denominators.

Fix1 additions (protocol §4.2 item 4):
  * Fitzpatrick numeric mapping: integral codes 1..6 -> I..VI, roman I..VI
    accepted; blank/other -> unknown; conflicting rows -> inconsistent; raw
    code counts reported (aggregate only).
  * Age-inconsistency count reported separately per group without
    imputation.
  * Image size per patient: from width/height metadata columns if present,
    else from image headers read on the VM (no pixel decoding).  Per-patient
    distinct-size counts, one-size vs mixed-size patients, size distribution
    and common sizes.
  * Device fields: candidate device/size/camera columns listed with non-null
    counts; explicitly stated absent when none exist.

No pixel data is decoded; no row, patient key, lesion key or image key is
emitted.

Freeze gate (labels/outcomes are touched): the emitter and the kernel refuse
to emit/push/run the real job unless ``paper0/FREEZE.txt`` exists and its
recorded sha256 equals sha256(``paper0/PROTOCOL.md``) read at run time.  If
absent or mismatched the emitter exits non-zero and writes no pushable
kernel.  Workers never create or edit FREEZE.txt.

Mac-side CLI:
    python3 scripts/paper0/rob/t8_negatives_desc.py --dry-run [--out DIR]
    python3 scripts/paper0/rob/t8_negatives_desc.py --emit \
        --slug <idle-existing-private-cpu-slug> --version <N> [--out DIR]
    python3 scripts/paper0/rob/t8_negatives_desc.py --finalize [--out DIR]
    python3 scripts/paper0/rob/t8_negatives_desc.py --token-scan [--out DIR]

Tests use synthetic CSV fixtures only; no dataset or metadata is read on the
Mac.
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
import math
import os
import py_compile
import re
import shutil
import statistics
import sys
import tempfile
import time
import traceback
import zlib
from pathlib import Path

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-fix1-t8"

KAGGLE_USER = "p0author"
MIRROR_DATASET_REF = KAGGLE_USER + "/wed4-b3-pad20-mirror"
MIRROR_DATASET_NAME = "wed4-b3-pad20-mirror"

METADATA_MEMBER = "metadata.csv"
METADATA_BYTES = 316209
METADATA_SHA256 = (
    "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
)

ALL_CLASSES = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")
MALIGNANT_CLASSES = ("BCC", "SCC", "MEL")
BENIGN_CLASSES = ("ACK", "NEV", "SEK")
CORE_COLUMNS = ("patient_id", "lesion_id", "img_id", "diagnostic", "biopsed")
DEMO_COLUMNS = ("age", "fitspatrick", "region")
REQUIRED_COLUMNS = CORE_COLUMNS + DEMO_COLUMNS
TRUE_STRINGS = {"true", "1", "1.0", "yes", "y", "t"}
FALSE_STRINGS = {"false", "0", "0.0", "no", "n", "f"}

AGE_BANDS = ("<40", "40-49", "50-59", "60-69", "70-79", ">=80",
             "missing/invalid", "inconsistent")
FITZ_CATEGORIES = ("I", "II", "III", "IV", "V", "VI",
                   "unknown", "inconsistent")
FITZ_VALUES = ("I", "II", "III", "IV", "V", "VI")
FITZ_NUMERIC_MAP = {"1": "I", "2": "II", "3": "III", "4": "IV",
                    "5": "V", "6": "VI"}
IPP_BINS = ("1", "2", "3", "4", "5-9", ">=10")
GROUP_ORDER = ("kept", "removed", "all_negatives")
TABLE_KEYS = ("diagnosis_mix", "age_band", "fitzpatrick", "region",
              "images_per_patient", "image_size_per_patient",
              "image_size_device")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
COMMON_SIZES_TOP_K = 10
IMAGE_HEADER_MAX_BYTES_SMALL = 65536
IMAGE_HEADER_MAX_BYTES_MID = 1048576
IMAGE_HEADER_MAX_BYTES_LARGE = 16777216

EXPECTED_TOTALS = {
    "n_images": 2298,
    "n_patients": 1373,
    "n_positive_patients": 643,
    "n_negative_patients": 730,
    "n_biopsied_images": 1342,
    "n_non_biopsied_images": 956,
    "n_biopsied_patients": 783,
    "n_biopsied_positive_patients": 643,
    "n_biopsied_negative_patients": 140,
    "n_kept_negative_patients": 140,
    "n_removed_negative_patients": 590,
    "n_kept_positive_patients": 643,
    "n_negative_kept_plus_removed": 730,
}
EXPECTED_CLASS_COUNTS = {"ACK": 730, "BCC": 845, "MEL": 52, "NEV": 244,
                         "SCC": 192, "SEK": 235}

DEFINITIONS = {
    "negative_patient": (
        "Negative patient = patient with ≥1 image and no image with "
        "diagnostic ∈ {BCC,SCC,MEL}. Kept = negative patients in the "
        "783-patient biopsied-image panel (expected 140). Removed = "
        "negative patients in arm A not kept (expected 590). Report kept + "
        "removed = 730 check."
    ),
    "age_band": (
        "Age band (patient-level): age from `age`; bins `<40`, 40–49, "
        "50–59, 60–69, 70–79, >=80, plus `missing/invalid` (blank/"
        "unparseable) and `inconsistent` (values differ across the "
        "patient's rows). Rule: one value per patient if all rows agree, "
        "else `inconsistent`.  No imputation: inconsistent patients are "
        "never resolved to a single age and are counted separately in "
        "`inconsistent_count` (n, denominator patients, pct) per group."
    ),
    "fitzpatrick": (
        "Fitzpatrick (patient-level): metadata column `fitspatrick` "
        "(verbatim spelling). Accepted values: roman strings I–VI "
        "(case-insensitive); numeric integer/float-integral codes 1→I, "
        "2→II, 3→III, 4→IV, 5→V, 6→VI (e.g. `2.0`→II). Blank, "
        "non-integral or other codes → `unknown`; differing mapped values "
        "across a patient's rows → `inconsistent`.  Raw-code counts are "
        "reported in `raw_code_counts` (aggregate only)."
    ),
    "region": (
        "Region (image-level): metadata column `region`; counts by "
        "observed value for images of kept vs removed negative patients; "
        "blank → `missing`."
    ),
    "images_per_patient": (
        "Images per patient: exact min/median/mean/max and bins `1`, "
        "`2`, `3`, `4`, `5–9`, `>=10`."
    ),
    "image_size_per_patient": (
        "Image size per patient (kept vs removed negative patients): "
        "size is the (width, height) pixel pair in `WxH` form.  Derivation: "
        "if metadata.csv carries a numeric width and height column pair, "
        "the size comes from those columns; otherwise the image headers "
        "(PNG IHDR / JPEG SOF / BMP) are read on the VM (no pixel decoding, "
        "`images_opened` counts header-only file opens).  Reported per "
        "group: distribution of distinct-size counts per patient (1, 2, "
        "…), patients with one size vs mixed sizes, image size distribution "
        "(width, height, area px: min/median/mean/max) and the most common "
        "sizes (`common_sizes.top`)."
    ),
    "image_size_device": (
        "Image size/device fields: candidate device/size/camera metadata "
        "columns (existing schema detection tokens) are listed with names "
        "and non-null counts; if none exist this is stated explicitly "
        "(`device_fields.statement`)."
    ),
    "patient_class_overlap": (
        "Patient-level class presence uses the audit t2 overlap rule: "
        "counted per class if the patient has ≥1 image of that class; "
        "counts may overlap and do not sum to n_patients."
    ),
}

# Per-ticket cap: 0.10 CPU-h in-kernel wall = 360 s (estimate ~0.02 CPU-h).
MAX_UNIT_S = 360.0
SESSION_TIMEOUT_S = 600

# Image size / device metadata candidates (substring match on header names;
# the full metadata header is not echoed because it holds identifier column
# names).
IMAGE_SIZE_DEVICE_TOKENS = (
    "width", "height", "image_size", "img_size", "size", "filesize",
    "file_size", "resolution", "megapixel", "device", "camera", "make",
    "model", "format", "mime", "dpi", "pixel",
)

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
DEFAULT_OUT = MEDCV / "runs" / "paper0" / "fix1-t8"
MODULE_REL = "scripts/paper0/rob/t8_negatives_desc.py"
TEST_REL = "scripts/paper0/rob/test_t8_negatives_desc.py"
PROTOCOL_REL = "paper0/PROTOCOL.md"
FREEZE_REL = "paper0/FREEZE.txt"

HEX64_FIND = re.compile(r"(?<![0-9a-fA-F])([0-9a-fA-F]{64})(?![0-9a-fA-F])")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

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
    "rows", "records", "per_row", "per_image_rows", "per_patient_rows",
}
BANNED_SUBSTRINGS = ("patient_id", "lesion_id", "img_id", "img_key", "PAT_")


class T8Error(Exception):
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
# Freeze gate
# --------------------------------------------------------------------------- #
def verify_freeze(freeze_path=None, protocol_path=None):
    """FREEZE.txt must exist and every recorded 64-hex sha256 must equal the
    sha256 of PROTOCOL.md bytes read at run time; else raise (BLOCKED_FREEZE).
    """
    fp = (Path(freeze_path) if freeze_path is not None
          else MEDCV / FREEZE_REL)
    pp = (Path(protocol_path) if protocol_path is not None
          else MEDCV / PROTOCOL_REL)
    if not pp.is_file():
        raise T8Error("freeze_blocked",
                      {"status": "BLOCKED_FREEZE", "reason": "protocol_missing"})
    protocol_sha = sha256_bytes(pp.read_bytes())
    if not fp.is_file():
        raise T8Error("freeze_blocked",
                      {"status": "BLOCKED_FREEZE", "reason": "freeze_missing"})
    freeze_bytes = fp.read_bytes()
    freeze_file_sha = sha256_bytes(freeze_bytes)
    text = freeze_bytes.decode("utf-8", errors="replace")
    tokens = [m.group(1).lower() for m in HEX64_FIND.finditer(text)]
    if not tokens:
        raise T8Error("freeze_blocked",
                      {"status": "BLOCKED_FREEZE",
                       "reason": "freeze_no_sha256"})
    if any(t != protocol_sha for t in tokens):
        raise T8Error("freeze_blocked",
                      {"status": "BLOCKED_FREEZE",
                       "reason": "freeze_sha_mismatch",
                       "n_recorded": len(tokens)})
    return {
        "ok": True,
        "protocol_sha256": protocol_sha,
        "freeze_sha256": freeze_file_sha,
        "freeze_recorded_sha256": sorted(set(tokens)),
        "n_recorded_sha256": len(tokens),
        "freeze_verified_at_utc": _utc(),
    }


def validate_gate_record(gate):
    """Validate an emitted freeze-gate record (kernel side, run time)."""
    if not isinstance(gate, dict):
        raise T8Error("freeze_gate_invalid", {"reason": "not_dict"})
    if gate.get("ok") is not True:
        raise T8Error("freeze_gate_invalid", {"reason": "ok_not_true"})
    p = str(gate.get("protocol_sha256") or "").lower()
    f = str(gate.get("freeze_sha256") or "").lower()
    if not HEX64_RE.match(p):
        raise T8Error("freeze_gate_invalid", {"reason": "protocol_sha_format"})
    if not HEX64_RE.match(f):
        raise T8Error("freeze_gate_invalid", {"reason": "freeze_sha_format"})
    rec = gate.get("freeze_recorded_sha256")
    if rec is not None:
        if (not isinstance(rec, list) or not rec
                or any(str(x).lower() != p for x in rec)):
            raise T8Error("freeze_gate_invalid",
                          {"reason": "recorded_sha_mismatch"})
    return {"ok": True, "protocol_sha256": p, "freeze_sha256": f,
            "n_recorded_sha256": (len(rec) if isinstance(rec, list)
                                  else None)}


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
    raise T8Error("unexpected_bool_value", {})


def is_image_size_device_column(name):
    n = str(name).strip().lower()
    return any(tok in n for tok in IMAGE_SIZE_DEVICE_TOKENS)


def schema_check(header):
    matched = [h for h in header if is_image_size_device_column(h)]
    return {
        "n_metadata_columns": int(len(header)),
        "image_size_device_candidate_tokens": list(IMAGE_SIZE_DEVICE_TOKENS),
        "image_size_device_columns_matched": list(matched),
        "image_size_device_present": bool(matched),
    }


def parse_metadata_csv(csv_text, *, enforce_frozen=True,
                       expected_totals=None, expected_class_counts=None):
    """Parse metadata.csv; return records (internal), totals and schema.

    Records keep keys only inside the VM process; nothing here is written to
    the aggregate result.  ``enforce_frozen`` compares the totals with the
    pinned PAD-UFES-20 frozen counts and fails closed on mismatch.
    """
    if csv_text.startswith("\ufeff"):
        csv_text = csv_text[1:]
    reader = csv.reader(io.StringIO(csv_text))
    try:
        header = next(reader)
    except StopIteration:
        raise T8Error("metadata_empty", {})
    header = [h.strip() for h in header]
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise T8Error("metadata_columns_missing",
                      {"n_missing_columns": len(missing),
                       "n_columns": len(header)})
    idx = {c: header.index(c) for c in REQUIRED_COLUMNS}
    sd_cols = [h for h in header if is_image_size_device_column(h)]
    idx_sd = {h: header.index(h) for h in sd_cols}
    records = []
    seen = set()
    for row in reader:
        if not row or all(not str(x).strip() for x in row):
            continue
        if len(row) != len(header):
            raise T8Error("metadata_ragged_row",
                          {"n_columns": len(row), "expected": len(header)})
        vals = {c: row[idx[c]].strip() for c in REQUIRED_COLUMNS}
        if any(not vals[c] for c in CORE_COLUMNS):
            raise T8Error("metadata_missing_values", {})
        diag = vals["diagnostic"].upper()
        if diag not in ALL_CLASSES:
            raise T8Error("unknown_diagnostic_class", {})
        bio = _parse_bool(vals["biopsed"])
        if bio is None:
            raise T8Error("biopsed_missing_value", {})
        img_key = norm_img_key(vals["img_id"])
        if not img_key:
            raise T8Error("empty_image_key", {})
        if img_key in seen:
            raise T8Error("duplicate_image_key_in_metadata", {})
        seen.add(img_key)
        records.append({
            "img_key": img_key,
            "patient_key": vals["patient_id"],
            "diagnostic": diag,
            "label": 1 if diag in MALIGNANT_CLASSES else 0,
            "biopsied": 1 if bio else 0,
            "age_raw": vals["age"],
            "fitz_raw": vals["fitspatrick"],
            "region_raw": vals["region"],
            "size_device_raw": {h: row[idx_sd[h]].strip() for h in sd_cols},
        })
    totals = compute_totals(records)
    schema = schema_check(header)
    if enforce_frozen:
        exp = expected_totals if expected_totals is not None else EXPECTED_TOTALS
        exp_cls = (expected_class_counts if expected_class_counts is not None
                   else EXPECTED_CLASS_COUNTS)
        failures = check_totals(totals, exp, exp_cls)
        if failures:
            raise T8Error("metadata_count_mismatch",
                          {"failures": failures[:10],
                           "observed": copy.deepcopy(totals)})
    return {"records": records, "totals": totals, "schema": schema}


def compute_totals(records):
    labels = {}
    bio_flag = {}
    bio_labels = {}
    for r in records:
        p = r["patient_key"]
        lab = int(r["label"])
        labels[p] = max(labels.get(p, 0), lab)
        if int(r["biopsied"]) == 1:
            bio_flag[p] = True
            bio_labels[p] = max(bio_labels.get(p, 0), lab)
    n_patients = len(labels)
    n_pos = int(sum(labels.values()))
    n_neg = int(n_patients - n_pos)
    bio_patients = sorted(bio_flag)
    bio_pos = int(sum(int(bio_labels.get(p, 0)) for p in bio_patients))
    bio_neg = int(len(bio_patients) - bio_pos)
    kept = [p for p, lab in labels.items()
            if lab == 0 and bio_flag.get(p, False)]
    removed = [p for p, lab in labels.items()
               if lab == 0 and not bio_flag.get(p, False)]
    pos_kept = int(sum(1 for p, lab in labels.items()
                       if lab == 1 and bio_flag.get(p, False)))
    disagreements = int(sum(
        1 for p in bio_patients
        if int(bio_labels.get(p, 0)) != int(labels.get(p, 0))))
    class_counts = {c: 0 for c in ALL_CLASSES}
    for r in records:
        class_counts[r["diagnostic"]] += 1
    return {
        "n_images": int(len(records)),
        "n_patients": int(n_patients),
        "n_positive_patients": n_pos,
        "n_negative_patients": n_neg,
        "n_biopsied_images": int(sum(int(r["biopsied"]) for r in records)),
        "n_non_biopsied_images": int(sum(1 for r in records
                                         if int(r["biopsied"]) == 0)),
        "n_biopsied_patients": int(len(bio_patients)),
        "n_biopsied_positive_patients": bio_pos,
        "n_biopsied_negative_patients": bio_neg,
        "n_kept_negative_patients": int(len(kept)),
        "n_removed_negative_patients": int(len(removed)),
        "n_kept_positive_patients": pos_kept,
        "n_negative_kept_plus_removed": int(len(kept) + len(removed)),
        "n_label_disagreements_biopsied_vs_all": disagreements,
        "class_counts": class_counts,
    }


def check_totals(totals, expected_totals=None, expected_class_counts=None):
    exp = expected_totals if expected_totals is not None else EXPECTED_TOTALS
    exp_cls = (expected_class_counts if expected_class_counts is not None
               else EXPECTED_CLASS_COUNTS)
    failures = []
    for k, want in exp.items():
        if totals.get(k) != want:
            failures.append(k)
    if exp_cls is not None and totals.get("class_counts") != exp_cls:
        failures.append("class_counts")
    return failures


def verify_metadata_file(path, *, expected_bytes=None, expected_sha256=None):
    """Read metadata.csv bytes; fail closed on size/sha256; decode UTF-8-sig."""
    if expected_bytes is None:
        expected_bytes = METADATA_BYTES
    if expected_sha256 is None:
        expected_sha256 = METADATA_SHA256
    raw = Path(path).read_bytes()
    if len(raw) != int(expected_bytes):
        raise T8Error("metadata_bytes_mismatch",
                      {"observed_bytes": len(raw),
                       "expected_bytes": int(expected_bytes)})
    got = sha256_bytes(raw)
    if got != expected_sha256:
        raise T8Error("metadata_sha256_mismatch",
                      {"observed_sha256": got,
                       "expected_sha256": expected_sha256})
    return raw.decode("utf-8-sig"), len(raw), got


# --------------------------------------------------------------------------- #
# Patient-level binning rules
# --------------------------------------------------------------------------- #
def _parse_age_value(raw):
    s = str(raw).strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    return v


def age_band_of(value):
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "missing/invalid"
    if value < 40:
        return "<40"
    if value < 50:
        return "40-49"
    if value < 60:
        return "50-59"
    if value < 70:
        return "60-69"
    if value < 80:
        return "70-79"
    return ">=80"


def resolve_patient_age(raw_values):
    """Return (band, numeric_value_or_None) per the patient-level rule."""
    norm = [_parse_age_value(r) for r in raw_values]
    uniq = set(norm)
    if len(uniq) > 1:
        return "inconsistent", None
    v = norm[0] if norm else None
    if v is None:
        return "missing/invalid", None
    return age_band_of(v), v


def _norm_fitz(raw):
    """Map a raw fitspatrick cell to one of I..VI or `unknown`.

    Roman strings I..VI (case-insensitive) are accepted; numeric
    integer/float-integral codes 1..6 map to I..VI; blank, non-integral or
    other codes map to `unknown`.
    """
    s = str(raw).strip()
    if not s:
        return "unknown"
    up = s.upper()
    if up in FITZ_VALUES:
        return up
    try:
        v = float(s)
    except (TypeError, ValueError):
        return "unknown"
    if not math.isfinite(v) or v != int(v):
        return "unknown"
    code = str(int(v))
    return FITZ_NUMERIC_MAP.get(code, "unknown")


def _fitz_raw_code_key(raw):
    """Aggregate bucket for a raw fitspatrick code (never per-row data)."""
    s = str(raw).strip()
    if not s:
        return "blank"
    if len(s) <= 24 and all(32 <= ord(ch) < 127 for ch in s):
        for bad in BANNED_SUBSTRINGS:
            if bad in s:
                return "other"
        return s
    return "other"


def resolve_patient_fitz(raw_values):
    vals = {_norm_fitz(r) for r in raw_values}
    if len(vals) > 1:
        return "inconsistent"
    return next(iter(vals)) if vals else "unknown"


def fitzpatrick_raw_code_counts(records, groups, by_patient):
    """Aggregate raw-code counts of the `fitspatrick` column (image rows)."""
    def _counts(rows):
        counts = {}
        for r in rows:
            k = _fitz_raw_code_key(r["fitz_raw"])
            counts[k] = counts.get(k, 0) + 1
        den = len(rows)
        cats = sorted(counts)
        by_code, total = _dist(counts, den, cats)
        return {
            "denominator": int(den),
            "counts_sum": int(total),
            "pct_sum": round(sum(v["pct"] or 0.0
                                 for v in by_code.values()), 4),
            "counts": by_code,
        }

    group_rows = {g: [r for p in groups[g] for r in by_patient[p]]
                  for g in GROUP_ORDER}
    return {
        "rule": DEFINITIONS["fitzpatrick"],
        "all_images": _counts(records),
        "groups": {g: _counts(group_rows[g]) for g in GROUP_ORDER},
    }


def _norm_region(raw):
    s = str(raw).strip()
    return s if s else "missing"


def ipp_bin(n):
    n = int(n)
    if n in (1, 2, 3, 4):
        return str(n)
    if 5 <= n <= 9:
        return "5-9"
    if n >= 10:
        return ">=10"
    return None


# --------------------------------------------------------------------------- #
# Aggregate tables
# --------------------------------------------------------------------------- #
def _pct(n, den):
    if den <= 0:
        return None
    return round(100.0 * n / den, 4)


def _dist(counts, denominator, ordered_categories):
    out = {}
    total = 0
    for k in ordered_categories:
        n = int(counts.get(k, 0))
        total += n
        out[k] = {"n": n, "pct": _pct(n, denominator)}
    return out, int(total)


def _group_patients(records):
    by_patient = {}
    for r in records:
        by_patient.setdefault(r["patient_key"], []).append(r)
    label = {}
    bio = {}
    for p, rows in by_patient.items():
        label[p] = max(int(r["label"]) for r in rows)
        bio[p] = any(int(r["biopsied"]) == 1 for r in rows)
    negatives = [p for p in by_patient if label[p] == 0]
    kept = [p for p in negatives if bio[p]]
    removed = [p for p in negatives if not bio[p]]
    groups = {"kept": kept, "removed": removed, "all_negatives": negatives}
    return by_patient, groups


def _diag_image_split(rows):
    res = {}
    splits = (
        ("all", lambda r: True),
        ("biopsied", lambda r: int(r["biopsied"]) == 1),
        ("non_biopsied", lambda r: int(r["biopsied"]) == 0),
    )
    for split_name, sel in splits:
        sub = [r for r in rows if sel(r)]
        counts = {c: 0 for c in BENIGN_CLASSES}
        for r in sub:
            if r["diagnostic"] not in BENIGN_CLASSES:
                raise T8Error("malignant_diagnostic_in_negatives", {})
            counts[r["diagnostic"]] += 1
        den = len(sub)
        by_class, total = _dist(counts, den, BENIGN_CLASSES)
        res[split_name] = {
            "n_images": int(den),
            "denominator": int(den),
            "counts_sum": int(total),
            "pct_sum": round(sum(v["pct"] or 0.0 for v in by_class.values()), 4),
            "by_class": by_class,
        }
    return res


def _diag_patient_overlap(group_patients, by_patient):
    counts = {c: 0 for c in BENIGN_CLASSES}
    for p in group_patients:
        classes = {r["diagnostic"] for r in by_patient[p]}
        if not classes <= set(BENIGN_CLASSES):
            raise T8Error("malignant_diagnostic_in_negatives", {})
        for c in classes:
            counts[c] += 1
    den = len(group_patients)
    by_class, total = _dist(counts, den, BENIGN_CLASSES)
    return {
        "n_patients": int(den),
        "denominator": int(den),
        "counts_sum_may_overlap": int(total),
        "overlap_rule": DEFINITIONS["patient_class_overlap"],
        "by_class": by_class,
    }


def _age_band_table(group_patients, by_patient):
    counts = {b: 0 for b in AGE_BANDS}
    for p in group_patients:
        band, _ = resolve_patient_age([r["age_raw"] for r in by_patient[p]])
        counts[band] += 1
    den = len(group_patients)
    by_band, total = _dist(counts, den, AGE_BANDS)
    n_inconsistent = int(counts["inconsistent"])
    return {
        "n_patients": int(den),
        "denominator": int(den),
        "counts_sum": int(total),
        "pct_sum": round(sum(v["pct"] or 0.0 for v in by_band.values()), 4),
        "inconsistent_count": {
            "n": n_inconsistent,
            "denominator": int(den),
            "pct": _pct(n_inconsistent, den),
        },
        "by_band": by_band,
    }


def _fitz_table(group_patients, by_patient):
    counts = {c: 0 for c in FITZ_CATEGORIES}
    for p in group_patients:
        cat = resolve_patient_fitz([r["fitz_raw"] for r in by_patient[p]])
        counts[cat] += 1
    den = len(group_patients)
    by_cat, total = _dist(counts, den, FITZ_CATEGORIES)
    return {
        "n_patients": int(den),
        "denominator": int(den),
        "counts_sum": int(total),
        "pct_sum": round(sum(v["pct"] or 0.0 for v in by_cat.values()), 4),
        "mapping": {
            "rule": DEFINITIONS["fitzpatrick"],
            "numeric_integral_to_roman": dict(FITZ_NUMERIC_MAP),
            "roman_accepted": list(FITZ_VALUES),
            "blank_or_other": "unknown",
            "conflict_across_rows": "inconsistent",
        },
        "by_category": by_cat,
    }


def _region_split(rows):
    res = {}
    splits = (
        ("all", lambda r: True),
        ("biopsied", lambda r: int(r["biopsied"]) == 1),
        ("non_biopsied", lambda r: int(r["biopsied"]) == 0),
    )
    for split_name, sel in splits:
        sub = [r for r in rows if sel(r)]
        counts = {}
        for r in sub:
            v = _norm_region(r["region_raw"])
            counts[v] = counts.get(v, 0) + 1
        den = len(sub)
        cats = sorted(counts)
        by_region, total = _dist(counts, den, cats)
        res[split_name] = {
            "n_images": int(den),
            "denominator": int(den),
            "counts_sum": int(total),
            "pct_sum": round(sum(v["pct"] or 0.0 for v in by_region.values()), 4),
            "by_region": by_region,
        }
    return res


def _images_per_patient_table(group_patients, by_patient):
    counts = [len(by_patient[p]) for p in group_patients]
    n = len(counts)
    bin_counts = {b: 0 for b in IPP_BINS}
    for c in counts:
        bin_counts[ipp_bin(c)] += 1
    by_bin, total = _dist(bin_counts, n, IPP_BINS)
    rows = [r for p in group_patients for r in by_patient[p]]
    if n:
        stats_block = {
            "min": int(min(counts)),
            "median": float(statistics.median(counts)),
            "mean": round(float(sum(counts)) / n, 4),
            "max": int(max(counts)),
        }
    else:
        stats_block = {"min": None, "median": None, "mean": None, "max": None}
    out = {
        "n_patients": int(n),
        "denominator": int(n),
        "counts_sum": int(total),
        "pct_sum": round(sum(v["pct"] or 0.0 for v in by_bin.values()), 4),
        "n_images_total": int(len(rows)),
        "n_images_biopsied_total": int(sum(int(r["biopsied"]) for r in rows)),
        "n_images_non_biopsied_total": int(
            sum(1 for r in rows if int(r["biopsied"]) == 0)),
        "bins": by_bin,
    }
    out.update(stats_block)
    return out


# --------------------------------------------------------------------------- #
# Image size derivation (metadata width/height columns, else image headers)
# --------------------------------------------------------------------------- #
def detect_size_columns(schema):
    """Find width/height column names among schema-matched columns."""
    matched = list((schema or {}).get("image_size_device_columns_matched", []))
    width_col = None
    height_col = None
    for c in matched:
        cl = str(c).strip().lower()
        if width_col is None and "width" in cl:
            width_col = c
        if height_col is None and "height" in cl:
            height_col = c
    return {
        "width_column": width_col,
        "height_column": height_col,
        "pair_present": bool(width_col and height_col),
    }


def parse_png_size(blob):
    if len(blob) < 24 or blob[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    if blob[12:16] != b"IHDR":
        return None
    w = int.from_bytes(blob[16:20], "big")
    h = int.from_bytes(blob[20:24], "big")
    if w <= 0 or h <= 0:
        return None
    return w, h


_JPEG_SOF_MARKERS = (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                     0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF)


def parse_jpeg_size(blob):
    n = len(blob)
    if n < 4 or blob[0] != 0xFF or blob[1] != 0xD8:
        return None
    i = 2
    while i < n:
        if blob[i] != 0xFF:
            i += 1
            continue
        while i < n and blob[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = blob[i]
        i += 1
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        if marker in (0xD9, 0xDA):
            break
        if i + 2 > n:
            break
        seg_len = int.from_bytes(blob[i:i + 2], "big")
        if seg_len < 2:
            return None
        if marker in _JPEG_SOF_MARKERS:
            if i + 7 > n:
                return None
            h = int.from_bytes(blob[i + 3:i + 5], "big")
            w = int.from_bytes(blob[i + 5:i + 7], "big")
            if w <= 0 or h <= 0:
                return None
            return w, h
        i += seg_len
    return None


def parse_bmp_size(blob):
    if len(blob) < 26 or blob[:2] != b"BM":
        return None
    w = int.from_bytes(blob[18:22], "little", signed=True)
    h = int.from_bytes(blob[22:26], "little", signed=True)
    h = abs(h)
    if w <= 0 or h <= 0:
        return None
    return w, h


def _read_head(path, n_bytes):
    with open(str(path), "rb") as fh:
        return fh.read(int(n_bytes))


def read_image_size_header(path):
    """Return (width, height, n_bytes_read) from an image header only."""
    p = str(path)
    ext = os.path.splitext(p)[1].lower()
    small = 32 if ext in (".png", ".bmp") else IMAGE_HEADER_MAX_BYTES_SMALL
    blob = _read_head(p, small)
    wh = None
    if blob[:8] == b"\x89PNG\r\n\x1a\n" or ext == ".png":
        wh = parse_png_size(blob)
    elif blob[:2] == b"\xff\xd8" or ext in (".jpg", ".jpeg"):
        wh = parse_jpeg_size(blob)
        if wh is None and len(blob) < IMAGE_HEADER_MAX_BYTES_MID:
            blob = _read_head(p, IMAGE_HEADER_MAX_BYTES_MID)
            wh = parse_jpeg_size(blob)
        if wh is None and len(blob) < IMAGE_HEADER_MAX_BYTES_LARGE:
            blob = _read_head(p, IMAGE_HEADER_MAX_BYTES_LARGE)
            wh = parse_jpeg_size(blob)
    elif blob[:2] == b"BM" or ext == ".bmp":
        wh = parse_bmp_size(blob)
    elif blob[:8] == b"\x89PNG\r\n\x1a\n":
        wh = parse_png_size(blob)
    elif blob[:2] == b"\xff\xd8":
        wh = parse_jpeg_size(blob)
    elif blob[:2] == b"BM":
        wh = parse_bmp_size(blob)
    if wh is None or wh[0] <= 0 or wh[1] <= 0:
        raise T8Error("image_header_unreadable",
                      {"n_bytes_read": len(blob),
                       "ext": ext if len(ext) <= 8 else "other"})
    return int(wh[0]), int(wh[1]), int(len(blob))


def discover_image_files(root_dir, max_depth=8):
    if not root_dir or not os.path.isdir(str(root_dir)):
        raise T8Error("images_dir_missing", {})
    images = []
    root = str(root_dir)
    for base, dirs, files in os.walk(root):
        rel = os.path.relpath(base, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth > max_depth:
            dirs[:] = []
            continue
        dirs.sort()
        for f in sorted(files):
            if f.lower().endswith(IMAGE_EXTS):
                images.append(os.path.join(base, f))
    images.sort()
    return images


def index_images_by_key(paths):
    by_key = {}
    n_dup = 0
    for p in paths:
        k = norm_img_key(os.path.basename(str(p)))
        if k in by_key:
            n_dup += 1
            continue
        by_key[k] = str(p)
    return by_key, n_dup


def read_image_sizes_for_records(records, images_root):
    """Read header-only sizes for every metadata record (fail closed)."""
    paths = discover_image_files(images_root)
    if not paths:
        raise T8Error("images_missing", {"n_images": 0})
    by_key, n_dup = index_images_by_key(paths)
    n_missing = int(sum(1 for r in records if r["img_key"] not in by_key))
    if n_missing:
        raise T8Error("images_join_missing",
                      {"n_missing": n_missing, "n_images": len(paths)})
    sizes = {}
    bytes_read = 0
    for r in records:
        w, h, nb = read_image_size_header(by_key[r["img_key"]])
        sizes[r["img_key"]] = (w, h)
        bytes_read += int(nb)
    return {
        "sizes": sizes,
        "images_opened": int(len(records)),
        "image_header_bytes_read": int(bytes_read),
        "n_duplicate_image_keys": int(n_dup),
    }


def _parse_dimension(raw):
    s = str(raw).strip()
    if not s:
        return None
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or v != int(v) or int(v) <= 0:
        return None
    return int(v)


def _resolve_record_sizes(records, schema, image_sizes):
    cols = detect_size_columns(schema)
    if cols["pair_present"]:
        wc = cols["width_column"]
        hc = cols["height_column"]
        rec_sizes = {}
        for r in records:
            w = _parse_dimension(r["size_device_raw"].get(wc, ""))
            h = _parse_dimension(r["size_device_raw"].get(hc, ""))
            if w is None or h is None:
                raise T8Error("metadata_size_invalid",
                              {"width_column": str(wc),
                               "height_column": str(hc)})
            rec_sizes[r["img_key"]] = (w, h)
        derivation = {
            "source": "metadata_columns",
            "description": ("Size read from metadata.csv width/height "
                            "columns (%s, %s)." % (wc, hc)),
            "width_column": wc,
            "height_column": hc,
        }
        return rec_sizes, derivation
    if image_sizes is not None:
        rec_sizes = {}
        for r in records:
            k = r["img_key"]
            if k not in image_sizes:
                raise T8Error("image_size_missing_for_record", {})
            w, h = image_sizes[k]
            rec_sizes[k] = (int(w), int(h))
        derivation = {
            "source": "image_headers",
            "description": ("No width/height column pair in metadata.csv; "
                            "image size read from image headers on the VM "
                            "(PNG IHDR / JPEG SOF / BMP); no pixel data "
                            "decoded."),
            "width_column": None,
            "height_column": None,
        }
        return rec_sizes, derivation
    raise T8Error("image_size_source_unavailable", {})


def _size_stats(values):
    vals = list(values)
    if not vals:
        return {"n": 0, "min": None, "median": None, "mean": None,
                "max": None}
    ss = sorted(vals)
    return {
        "n": int(len(ss)),
        "min": ss[0],
        "median": float(statistics.median(ss)),
        "mean": round(float(sum(ss)) / len(ss), 4),
        "max": ss[-1],
    }


def _image_size_per_patient_table(groups, by_patient, rec_sizes, derivation):
    out_groups = {}
    for g in GROUP_ORDER:
        ps = groups[g]
        per_patient = []
        widths = []
        heights = []
        areas = []
        size_counts = {}
        n_images = 0
        for p in ps:
            sizes = set()
            for r in by_patient[p]:
                w, h = rec_sizes[r["img_key"]]
                w = int(w)
                h = int(h)
                sizes.add((w, h))
                n_images += 1
                widths.append(w)
                heights.append(h)
                areas.append(w * h)
                key = "%dx%d" % (w, h)
                size_counts[key] = size_counts.get(key, 0) + 1
            per_patient.append(len(sizes))
        den = len(ps)
        n_one = int(sum(1 for c in per_patient if c == 1))
        n_mixed = int(sum(1 for c in per_patient if c >= 2))
        hist = {}
        for c in per_patient:
            hist[c] = hist.get(c, 0) + 1
        by_distinct = {}
        for k in sorted(hist):
            by_distinct[str(k)] = {"n": int(hist[k]),
                                   "pct": _pct(hist[k], den)}
        ordered = sorted(size_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        top = []
        for key, n in ordered[:COMMON_SIZES_TOP_K]:
            ws, hs = key.split("x")
            top.append({"size": key, "width": int(ws), "height": int(hs),
                        "n": int(n), "pct": _pct(n, n_images)})
        rest = ordered[COMMON_SIZES_TOP_K:]
        out_groups[g] = {
            "n_patients": int(den),
            "denominator": int(den),
            "n_images": int(n_images),
            "denominator_images": int(n_images),
            "distinct_sizes_per_patient": {
                "min": min(per_patient) if per_patient else None,
                "median": (float(statistics.median(per_patient))
                           if per_patient else None),
                "mean": (round(float(sum(per_patient)) / den, 4)
                         if den else None),
                "max": max(per_patient) if per_patient else None,
                "n_patients": int(den),
                "counts_sum": int(sum(hist.values())),
                "pct_sum": round(sum(v["pct"] or 0.0
                                     for v in by_distinct.values()), 4),
                "by_distinct_count": by_distinct,
            },
            "patients_one_size": {"n": n_one, "pct": _pct(n_one, den)},
            "patients_mixed_sizes": {"n": n_mixed,
                                     "pct": _pct(n_mixed, den)},
            "size_distribution": {
                "width": _size_stats(widths),
                "height": _size_stats(heights),
                "area_px": _size_stats(areas),
            },
            "common_sizes": {
                "top_k": int(COMMON_SIZES_TOP_K),
                "top": top,
                "n_distinct_sizes": int(len(size_counts)),
                "n_other_sizes": int(len(rest)),
                "n_images_other_sizes": int(sum(n for _, n in rest)),
                "n_images_covered": int(n_images),
            },
        }
    return {
        "derivation": derivation,
        "groups_order": list(GROUP_ORDER),
        "groups": out_groups,
    }


def _column_nonnull_counts(rows, columns):
    den = len(rows)
    out = {}
    for col in columns:
        nonblank = int(sum(
            1 for r in rows
            if str(r["size_device_raw"].get(col, "")).strip() != ""))
        out[col] = {"n_non_null": nonblank,
                    "n_blank": int(den - nonblank),
                    "denominator": int(den)}
    return out


def _image_size_device_table(schema, neg_rows, all_rows=None):
    schema = schema or {"n_metadata_columns": 0,
                        "image_size_device_columns_matched": [],
                        "image_size_device_present": False,
                        "image_size_device_candidate_tokens":
                        list(IMAGE_SIZE_DEVICE_TOKENS)}
    matched = list(schema.get("image_size_device_columns_matched", []))
    all_rows = neg_rows if all_rows is None else all_rows
    present = bool(matched)
    if present:
        statement = (
            "Device/size/camera metadata columns exist in metadata.csv: "
            + ", ".join(str(c) for c in matched)
            + " (names, non-null counts in matched_column_non_null_counts)."
        )
    else:
        statement = (
            "No device/size/camera columns exist in metadata.csv: "
            "%d metadata columns checked against %d candidate tokens, "
            "0 matched." % (int(schema.get("n_metadata_columns", 0)),
                            len(schema.get("image_size_device_candidate_tokens",
                                           IMAGE_SIZE_DEVICE_TOKENS)))
        )
    base = {
        "status": "present" if matched else "absent",
        "present": present,
        "n_metadata_columns": int(schema.get("n_metadata_columns", 0)),
        "candidate_tokens_checked": list(
            schema.get("image_size_device_candidate_tokens",
                       IMAGE_SIZE_DEVICE_TOKENS)),
        "matched_columns": matched,
        "device_fields": {
            "present": present,
            "statement": statement,
            "n_matched_columns": int(len(matched)),
            "matched_columns": matched,
            "matched_column_non_null_counts": _column_nonnull_counts(
                all_rows, matched),
            "denominator_all_images": int(len(all_rows)),
        },
        "denominator": int(len(neg_rows)),
        "aggregates": None,
    }
    if not matched:
        return base
    den = len(neg_rows)
    agg = {}
    for col in matched:
        vals = [r["size_device_raw"].get(col, "") for r in neg_rows]
        nonblank = [v for v in vals if str(v).strip() != ""]
        nums = []
        all_numeric = True
        for v in nonblank:
            try:
                x = float(v)
                if not math.isfinite(x):
                    all_numeric = False
                    break
                nums.append(x)
            except ValueError:
                all_numeric = False
                break
        entry = {
            "n_non_blank": int(len(nonblank)),
            "n_missing": int(den - len(nonblank)),
            "denominator": int(den),
        }
        if nonblank and all_numeric:
            entry["numeric_summary"] = {
                "n": int(len(nums)),
                "min": float(min(nums)),
                "median": float(statistics.median(nums)),
                "mean": round(float(sum(nums)) / len(nums), 4),
                "max": float(max(nums)),
            }
        else:
            counts = {}
            for v in vals:
                k = _norm_region(v)
                counts[k] = counts.get(k, 0) + 1
            cats = sorted(counts)
            by_val, total = _dist(counts, den, cats)
            entry["category_counts"] = {
                "counts_sum": int(total),
                "by_value": by_val,
            }
        agg[col] = entry
    base["aggregates"] = agg
    return base


def analyze_records(records, schema=None, image_sizes=None,
                    image_header_stats=None):
    """Pure aggregate analysis of parsed records; no ids leave this function."""
    totals = compute_totals(records)
    by_patient, groups = _group_patients(records)
    group_rows = {
        g: [r for p in ps for r in by_patient[p]]
        for g, ps in groups.items()
    }
    diagnosis_mix = {
        "image_level": {
            "split_note": ("all / biopsied / non_biopsied image split; "
                           "percentages use the split's denominator"),
            "groups": {g: _diag_image_split(group_rows[g])
                       for g in GROUP_ORDER},
        },
        "patient_level": {
            "overlap_rule": DEFINITIONS["patient_class_overlap"],
            "groups": {g: _diag_patient_overlap(groups[g], by_patient)
                       for g in GROUP_ORDER},
        },
    }
    age_band = {"groups": {g: _age_band_table(groups[g], by_patient)
                           for g in GROUP_ORDER}}
    fitzpatrick = {"groups": {g: _fitz_table(groups[g], by_patient)
                              for g in GROUP_ORDER}}
    fitzpatrick["raw_code_counts"] = fitzpatrick_raw_code_counts(
        records, groups, by_patient)
    region = {
        "image_level": {
            "split_note": ("all / biopsied / non_biopsied image split; "
                           "percentages use the split's denominator"),
            "groups": {g: _region_split(group_rows[g]) for g in GROUP_ORDER},
        },
    }
    images_per_patient = {
        "groups": {g: _images_per_patient_table(groups[g], by_patient)
                   for g in GROUP_ORDER},
    }
    rec_sizes, derivation = _resolve_record_sizes(records, schema,
                                                  image_sizes)
    stats = image_header_stats or {}
    derivation["images_opened_for_headers"] = int(
        stats.get("images_opened", 0))
    derivation["image_header_bytes_read"] = int(
        stats.get("image_header_bytes_read", 0))
    derivation["n_duplicate_image_keys"] = int(
        stats.get("n_duplicate_image_keys", 0))
    image_size_per_patient = _image_size_per_patient_table(
        groups, by_patient, rec_sizes, derivation)
    image_size_device = _image_size_device_table(
        schema, group_rows["all_negatives"], all_rows=records)
    tables = {
        "diagnosis_mix": diagnosis_mix,
        "age_band": age_band,
        "fitzpatrick": fitzpatrick,
        "region": region,
        "images_per_patient": images_per_patient,
        "image_size_per_patient": image_size_per_patient,
        "image_size_device": image_size_device,
    }
    return {
        "cohort": totals,
        "tables": tables,
        "tables_present": list(TABLE_KEYS),
        "groups_order": list(GROUP_ORDER),
        "kept_plus_removed_equals_n_negative": bool(
            totals["n_negative_kept_plus_removed"]
            == totals["n_negative_patients"]),
    }


def check_tables_consistency(result):
    """Check that all six tables are present and percentages match stated
    denominators.  Returns a list of problems (empty = OK)."""
    problems = []
    tables = result.get("tables")
    if not isinstance(tables, dict):
        return ["tables_missing"]
    for key in TABLE_KEYS:
        if key not in tables:
            problems.append("table_missing:%s" % key)

    def chk_pct(where, by_key, den, check_sum=True):
        if den is None:
            problems.append("denominator_missing:%s" % where)
            return
        s = 0.0
        for k, v in (by_key or {}).items():
            n = v.get("n")
            p = v.get("pct")
            if not isinstance(n, int):
                problems.append("count_not_int:%s.%s" % (where, k))
                continue
            if den > 0:
                want = round(100.0 * n / den, 4)
                if p is None or abs(p - want) > 1e-6:
                    problems.append("pct_mismatch:%s.%s" % (where, k))
                s += float(p or 0.0)
            else:
                if p is not None:
                    problems.append("pct_nonzero_on_empty:%s.%s" % (where, k))
        if check_sum and den and by_key:
            if abs(s - 100.0) > 0.1:
                problems.append("pct_sum_not_100:%s(%.3f)" % (where, s))

    dm = tables.get("diagnosis_mix", {})
    for g in GROUP_ORDER:
        blk = dm.get("image_level", {}).get("groups", {}).get(g, {})
        for split in ("all", "biopsied", "non_biopsied"):
            sp = blk.get(split, {})
            den = sp.get("denominator")
            if den != sp.get("n_images"):
                problems.append("diag_image_den:%s.%s" % (g, split))
            if sp.get("counts_sum") != den:
                problems.append("diag_image_counts_sum:%s.%s" % (g, split))
            chk_pct("diag_image.%s.%s" % (g, split), sp.get("by_class"), den)
        pb = dm.get("patient_level", {}).get("groups", {}).get(g, {})
        den = pb.get("denominator")
        if den != pb.get("n_patients"):
            problems.append("diag_patient_den:%s" % g)
        # overlap rule: patient class counts may sum above n_patients
        chk_pct("diag_patient.%s" % g, pb.get("by_class"), den,
                check_sum=False)

    for tname, key in (("age_band", "by_band"), ("fitzpatrick", "by_category")):
        for g in GROUP_ORDER:
            blk = tables.get(tname, {}).get("groups", {}).get(g, {})
            den = blk.get("denominator")
            if den != blk.get("n_patients"):
                problems.append("%s_den:%s" % (tname, g))
            if blk.get("counts_sum") != den:
                problems.append("%s_counts_sum:%s" % (tname, g))
            chk_pct("%s.%s" % (tname, g), blk.get(key), den)
            if tname == "age_band":
                ic = blk.get("inconsistent_count")
                if not isinstance(ic, dict):
                    problems.append("age_inconsistent_count_missing:%s" % g)
                else:
                    want_n = int((blk.get(key) or {}).get(
                        "inconsistent", {}).get("n", 0))
                    if ic.get("n") != want_n:
                        problems.append("age_inconsistent_count_mismatch:%s" % g)
                    if ic.get("denominator") != den:
                        problems.append("age_inconsistent_count_den:%s" % g)
                    want_p = round(100.0 * want_n / den, 4) if den else None
                    if ic.get("pct") != want_p:
                        problems.append("age_inconsistent_count_pct:%s" % g)

    fitz_t = tables.get("fitzpatrick", {})
    rcc = fitz_t.get("raw_code_counts")
    if not isinstance(rcc, dict):
        problems.append("fitz_raw_code_counts_missing")
    else:
        blks = [("all_images", rcc.get("all_images", {}))]
        blks.extend((g, (rcc.get("groups") or {}).get(g, {}))
                    for g in GROUP_ORDER)
        for blk_name, blk in blks:
            den = blk.get("denominator")
            if blk.get("counts_sum") != den:
                problems.append("fitz_raw_code_counts_sum:%s" % blk_name)
            chk_pct("fitz_raw_code_counts.%s" % blk_name,
                    blk.get("counts"), den)
    for g in GROUP_ORDER:
        fg = (fitz_t.get("groups") or {}).get(g, {})
        if not isinstance(fg.get("mapping"), dict) or \
                not fg["mapping"].get("rule"):
            problems.append("fitz_mapping_rule_missing:%s" % g)
            break

    for g in GROUP_ORDER:
        blk = tables.get("region", {}).get("image_level", {}).get("groups", {}).get(g, {})
        for split in ("all", "biopsied", "non_biopsied"):
            sp = blk.get(split, {})
            den = sp.get("denominator")
            if den != sp.get("n_images"):
                problems.append("region_den:%s.%s" % (g, split))
            if sp.get("counts_sum") != den:
                problems.append("region_counts_sum:%s.%s" % (g, split))
            chk_pct("region.%s.%s" % (g, split), sp.get("by_region"), den)

    for g in GROUP_ORDER:
        blk = tables.get("images_per_patient", {}).get("groups", {}).get(g, {})
        den = blk.get("denominator")
        if den != blk.get("n_patients"):
            problems.append("ipp_den:%s" % g)
        if blk.get("counts_sum") != den:
            problems.append("ipp_counts_sum:%s" % g)
        chk_pct("ipp.%s" % g, blk.get("bins"), den)
        for stat in ("min", "median", "mean", "max"):
            if stat not in blk:
                problems.append("ipp_stat_missing:%s.%s" % (g, stat))
        if den and blk.get("min") is not None:
            if not (blk["min"] <= blk["median"] <= blk["max"]):
                problems.append("ipp_stat_order:%s" % g)

    ispp = tables.get("image_size_per_patient", {})
    deriv = ispp.get("derivation", {}) or {}
    if deriv.get("source") not in ("metadata_columns", "image_headers"):
        problems.append("image_size_per_patient_source")
    ipp_groups = tables.get("images_per_patient", {}).get("groups", {}) or {}
    for g in GROUP_ORDER:
        blk = ispp.get("groups", {}).get(g, {})
        den = blk.get("denominator")
        if den != blk.get("n_patients"):
            problems.append("ispp_den:%s" % g)
        img_den = blk.get("denominator_images")
        if img_den != blk.get("n_images"):
            problems.append("ispp_image_den:%s" % g)
        if blk.get("n_images") != (ipp_groups.get(g, {}) or {}).get(
                "n_images_total"):
            problems.append("ispp_images_vs_ipp:%s" % g)
        dsp = blk.get("distinct_sizes_per_patient", {}) or {}
        if dsp.get("n_patients") != den:
            problems.append("ispp_dsp_n:%s" % g)
        if dsp.get("counts_sum") != den:
            problems.append("ispp_dsp_sum:%s" % g)
        chk_pct("ispp.distinct.%s" % g, dsp.get("by_distinct_count"), den)
        one = blk.get("patients_one_size", {}) or {}
        mixed = blk.get("patients_mixed_sizes", {}) or {}
        if int(one.get("n", 0)) + int(mixed.get("n", 0)) != int(den or 0):
            problems.append("ispp_one_mixed_sum:%s" % g)
        if den:
            want_one = round(100.0 * int(one.get("n", 0)) / den, 4)
            if one.get("pct") is None or abs(one["pct"] - want_one) > 1e-6:
                problems.append("ispp_one_pct:%s" % g)
            want_mix = round(100.0 * int(mixed.get("n", 0)) / den, 4)
            if mixed.get("pct") is None or abs(mixed["pct"] - want_mix) > 1e-6:
                problems.append("ispp_mixed_pct:%s" % g)
        sd = blk.get("size_distribution", {}) or {}
        for dim in ("width", "height", "area_px"):
            st = sd.get(dim, {}) or {}
            if st.get("n") != img_den:
                problems.append("ispp_dist_n:%s.%s" % (g, dim))
            if img_den and st.get("min") is not None:
                if not (st["min"] <= st["median"] <= st["max"]):
                    problems.append("ispp_dist_order:%s.%s" % (g, dim))
        cs = blk.get("common_sizes", {}) or {}
        top = cs.get("top", [])
        if not isinstance(top, list) or len(top) > COMMON_SIZES_TOP_K:
            problems.append("ispp_top_len:%s" % g)
        else:
            chk_pct("ispp.common.%s" % g,
                    {str(i): {"n": it.get("n"), "pct": it.get("pct")}
                     for i, it in enumerate(top)},
                    img_den, check_sum=False)
            if (sum(int(it.get("n", 0)) for it in top)
                    + int(cs.get("n_images_other_sizes", 0))) != int(
                        img_den or 0):
                problems.append("ispp_common_sum:%s" % g)
            if cs.get("n_images_covered") != img_den:
                problems.append("ispp_covered:%s" % g)
            if int(cs.get("n_distinct_sizes", 0)) != (
                    len(top) + int(cs.get("n_other_sizes", 0))):
                problems.append("ispp_distinct_vs_top:%s" % g)

    isd = tables.get("image_size_device", {})
    if isd.get("status") not in ("present", "absent"):
        problems.append("image_size_device_status")
    if isd.get("status") == "absent" and isd.get("aggregates") is not None:
        problems.append("image_size_device_absent_has_aggregates")
    if isd.get("status") == "present" and not isd.get("aggregates"):
        problems.append("image_size_device_present_no_aggregates")
    df = isd.get("device_fields", {}) or {}
    if not isinstance(df.get("statement"), str) or not df.get("statement"):
        problems.append("device_fields_statement_missing")
    else:
        matched_cols = list(isd.get("matched_columns") or [])
        if bool(df.get("present")) != bool(matched_cols):
            problems.append("device_fields_present_mismatch")
        if int(df.get("n_matched_columns", 0)) != len(matched_cols):
            problems.append("device_fields_matched_count")
        nn = df.get("matched_column_non_null_counts") or {}
        if set(nn.keys()) != set(matched_cols):
            problems.append("device_fields_nonnull_keys")
    return problems


def assert_aggregate_only(obj, path="root"):
    """Return forbidden per-unit keys/rows/patterns found in an aggregate."""
    problems = []

    def walk(node, where, depth):
        if depth > 14:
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
# VM side: locate the mount, analyze, write aggregate result
# --------------------------------------------------------------------------- #
def resolve_mirror_dir(input_root=None, override=None):
    input_root = input_root or os.environ.get("P0T8_INPUT_ROOT", "/kaggle/input")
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
        raise T8Error("mirror_mount_count", {"n_mounts": len(uniq)})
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
        raise T8Error("metadata_file_count", {"n_files": len(uniq)})
    return uniq[0]


def resolve_metadata_path(input_root=None, metadata_override=None):
    override = metadata_override or os.environ.get("P0T8_METADATA_PATH")
    if override:
        if not os.path.isfile(override):
            raise T8Error("metadata_override_missing", {})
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
    path = os.path.join(out_dir, "p0r8_events.jsonl")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for line in events:
            fh.write(line + "\n")
    os.replace(tmp, path)
    return sha256_file(path)


def run_vm(out_dir, kernel_slug, kernel_version, *, kernel_title=None,
           metadata_override=None, images_dir=None, input_root=None,
           started_ts=None, wall_cap_s=MAX_UNIT_S, enforce_pins=True,
           gate=None, synthetic=False):
    """Run the VM analysis on metadata.csv (+ image headers when needed)
    and write aggregate-only output and manifest."""
    t0 = time.time() if started_ts is None else float(started_ts)
    started_utc = _utc()
    events = []

    def log(event, **kw):
        rec = {"event": event, "ts": _utc(), "task": TASK_ID,
               "banner": BANNER}
        rec.update(kw)
        events.append(json.dumps(rec, sort_keys=True, default=str))
        print(events[-1], flush=True)

    if synthetic:
        if isinstance(gate, dict) and gate.get("protocol_sha256") \
                and gate.get("freeze_sha256"):
            gate_info = {
                "ok": True,
                "protocol_sha256": str(gate["protocol_sha256"]).lower(),
                "freeze_sha256": str(gate["freeze_sha256"]).lower(),
                "synthetic": True,
            }
        else:
            gate_info = {
                "ok": True,
                "protocol_sha256": sha256_bytes(b"SYNTHETIC_PROTOCOL_ONLY"),
                "freeze_sha256": sha256_bytes(b"SYNTHETIC_FREEZE_ONLY"),
                "synthetic": True,
            }
    else:
        gate_info = validate_gate_record(gate)
        gate_info = dict(gate_info)
        gate_info["synthetic"] = False

    out_dir = str(out_dir or "/kaggle/working/out")
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, "p0r8_result.json")

    log("start", kernel_slug=kernel_slug, kernel_title=kernel_title,
        kernel_version=kernel_version, wall_cap_s=wall_cap_s,
        synthetic=bool(synthetic),
        protocol_sha256=gate_info["protocol_sha256"],
        freeze_sha256=gate_info["freeze_sha256"])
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
    parsed = parse_metadata_csv(csv_text, enforce_frozen=bool(enforce_pins))
    records = parsed["records"]
    schema = parsed["schema"]
    log("metadata_parsed", n_images=len(records),
        n_patients=len({r["patient_key"] for r in records}),
        n_metadata_columns=schema["n_metadata_columns"],
        image_size_device_present=schema["image_size_device_present"])
    size_cols = detect_size_columns(schema)
    image_sizes = None
    header_stats = None
    images_root = images_dir or os.environ.get("P0T8_IMAGES_DIR")
    if not size_cols["pair_present"]:
        if not images_root:
            if metadata_override:
                raise T8Error("images_dir_required_with_metadata_override", {})
            images_root = resolve_mirror_dir(input_root=input_root)
        header_stats = read_image_sizes_for_records(records, images_root)
        image_sizes = header_stats["sizes"]
        log("image_headers_read", source="image_headers",
            images_opened=header_stats["images_opened"],
            image_header_bytes_read=header_stats["image_header_bytes_read"],
            n_duplicate_image_keys=header_stats["n_duplicate_image_keys"],
            pixels_read=0, images_decoded=0)
    else:
        log("image_size_source", source="metadata_columns",
            width_column=size_cols["width_column"],
            height_column=size_cols["height_column"])
    analysis = analyze_records(records, schema=schema,
                               image_sizes=image_sizes,
                               image_header_stats=header_stats)
    images_opened = int((header_stats or {}).get("images_opened", 0))
    header_bytes_read = int(
        (header_stats or {}).get("image_header_bytes_read", 0))
    size_derivation = copy.deepcopy(
        analysis["tables"]["image_size_per_patient"]["derivation"])
    finished_utc = _utc()
    elapsed = round(time.time() - t0, 2)
    table_problems = check_tables_consistency(analysis)
    if synthetic:
        status = "SYNTHETIC_OK" if not table_problems else "SYNTHETIC_TABLE_ERROR"
    else:
        failures = check_totals(analysis["cohort"])
        status = ("OK" if (not failures and not table_problems)
                  else "COUNTS_MISMATCH")
    result = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "status": status,
        "platform": "kaggle_cpu",
        "accelerator": "CPU",
        "images_opened": int(images_opened),
        "pixels_read": 0,
        "images_decoded": 0,
        "image_header_bytes_read": int(header_bytes_read),
        "image_size_derivation_source": size_derivation.get("source"),
        "image_size_derivation": size_derivation,
        "protocol_sha256": gate_info["protocol_sha256"],
        "freeze_sha256": gate_info["freeze_sha256"],
        "freeze_gate": gate_info,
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
        "synthetic": bool(synthetic),
        "definitions": copy.deepcopy(DEFINITIONS),
        "schema_summary": schema,
        "verification": {
            "counts_match": bool(not check_totals(analysis["cohort"])),
            "counts_mismatches": check_totals(analysis["cohort"])[:20],
            "expected": copy.deepcopy(EXPECTED_TOTALS),
            "observed": {k: analysis["cohort"].get(k)
                         for k in sorted(EXPECTED_TOTALS)},
            "expected_class_counts": copy.deepcopy(EXPECTED_CLASS_COUNTS),
            "observed_class_counts": copy.deepcopy(
                analysis["cohort"]["class_counts"]),
            "class_counts_match": bool(
                analysis["cohort"]["class_counts"] == EXPECTED_CLASS_COUNTS),
            "kept_plus_removed_equals_730": bool(
                analysis["cohort"]["n_kept_negative_patients"]
                + analysis["cohort"]["n_removed_negative_patients"] == 730
                and analysis["cohort"]["n_kept_negative_patients"]
                + analysis["cohort"]["n_removed_negative_patients"]
                == analysis["cohort"]["n_negative_patients"]),
            "table_problems": table_problems[:20],
        },
        "cohort": analysis["cohort"],
        "tables": analysis["tables"],
        "tables_present": analysis["tables_present"],
        "groups_order": analysis["groups_order"],
        "kept_plus_removed_equals_n_negative":
            analysis["kept_plus_removed_equals_n_negative"],
    }
    problems = assert_aggregate_only(result)
    if problems:
        raise T8Error("result_not_aggregate_only",
                      {"problems": problems[:5]})
    text_check = json.dumps(result, sort_keys=True)
    for bad in BANNED_SUBSTRINGS:
        if bad in text_check:
            raise T8Error("result_banned_substring", {"substring": bad})
    sha = _write_json(result_path, result)
    log("result_written", path="p0r8_result.json", sha256=sha,
        status=status, elapsed_s=elapsed,
        wall_over_cap=result["wall_over_cap"],
        n_images=analysis["cohort"]["n_images"],
        n_patients=analysis["cohort"]["n_patients"],
        n_negative_patients=analysis["cohort"]["n_negative_patients"],
        n_kept_negative_patients=analysis["cohort"]["n_kept_negative_patients"],
        n_removed_negative_patients=analysis["cohort"]["n_removed_negative_patients"],
        n_biopsied_images=analysis["cohort"]["n_biopsied_images"],
        n_non_biopsied_images=analysis["cohort"]["n_non_biopsied_images"],
        images_opened=int(images_opened),
        image_size_derivation_source=size_derivation.get("source"))
    events_sha = _write_events(out_dir, events)
    events_path = os.path.join(out_dir, "p0r8_events.jsonl")
    manifest = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "status": status,
        "kernel_slug": kernel_slug,
        "kernel_title": kernel_title,
        "kernel_version": kernel_version,
        "protocol_sha256": gate_info["protocol_sha256"],
        "freeze_sha256": gate_info["freeze_sha256"],
        "metadata_bytes": int(meta_bytes),
        "metadata_sha256": meta_sha,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "elapsed_s": elapsed,
        "wall_cap_s": float(wall_cap_s),
        "wall_over_cap": result["wall_over_cap"],
        "files": {
            "p0r8_result.json": {
                "bytes": int(os.path.getsize(result_path)),
                "sha256": sha,
            },
            "p0r8_events.jsonl": {
                "bytes": int(os.path.getsize(events_path)),
                "sha256": events_sha,
            },
        },
        "tables_present": list(TABLE_KEYS),
        "groups_order": list(GROUP_ORDER),
        "n_images": int(analysis["cohort"]["n_images"]),
        "n_patients": int(analysis["cohort"]["n_patients"]),
        "images_opened": int(images_opened),
        "images_decoded": 0,
        "pixels_read": 0,
        "image_header_bytes_read": int(header_bytes_read),
        "image_size_derivation_source": size_derivation.get("source"),
        "aggregate_only": True,
    }
    manifest_problems = assert_aggregate_only(manifest)
    if manifest_problems:
        raise T8Error("manifest_not_aggregate_only",
                      {"problems": manifest_problems[:5]})
    manifest_sha = _write_json(
        os.path.join(out_dir, "p0r8_manifest.json"), manifest)
    print(json.dumps({"event": "manifest_written", "ts": _utc(),
                      "task": TASK_ID, "banner": BANNER,
                      "path": "p0r8_manifest.json",
                      "sha256": manifest_sha}, sort_keys=True), flush=True)
    return result


# --------------------------------------------------------------------------- #
# Kernel emit (Mac side; refuses unless the freeze gate passes)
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


def emit_main(payload, gate, full_slug, slug, version):
    payload_json = json.dumps(payload, sort_keys=True)
    gate_json = json.dumps(gate, sort_keys=True)
    return '''#!/usr/bin/env python3
"""p0-fix1-t8 negatives description: private Kaggle CPU kernel (emitted).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Boots a sha256-pinned payload of t8_negatives_desc.py, validates the freeze
gate record embedded only after paper0/FREEZE.txt matched paper0/PROTOCOL.md
at emit time, locates the mounted PAD mirror metadata.csv, verifies its bytes
and sha256 (fail closed), reads image headers on the VM for image size when
metadata.csv has no width/height columns (no pixel data decoded), and writes
aggregate-only p0r8_result.json (+ p0r8_events.jsonl, p0r8_manifest.json).
No per-row, patient key, lesion key or image key is emitted.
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
GATE = json.loads(%r)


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
    root = tempfile.mkdtemp(prefix="p0r8_payload_")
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
    path = os.path.join(out_dir, "p0r8_events.jsonl")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for line in _EVENTS:
            fh.write(line + "\\n")
    os.replace(tmp, path)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    t0 = time.time()
    out_dir = os.environ.get("P0T8_OUT_DIR", "/kaggle/working/out")
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, "p0r8_result.json")
    report = {"banner": BANNER, "stamp": STAMP, "task": TASK_ID,
              "kernel_slug": KERNEL_SLUG, "kernel_title": KERNEL_TITLE,
              "kernel_version": KERNEL_VERSION, "started_utc": _utc()}
    root = None
    try:
        if os.environ.get("P0T8_ALLOW_LOCAL") != "1":
            if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE") \\
                    and not os.path.isdir("/kaggle/input"):
                raise RuntimeError("VM_REQUIRED")
        root = _boot_payload()
        sys.path.insert(0, os.path.join(root, "scripts/paper0/rob"))
        import t8_negatives_desc as mod
        gate_ok = mod.validate_gate_record(GATE)
        res = mod.run_vm(out_dir, KERNEL_SLUG, KERNEL_VERSION,
                         kernel_title=KERNEL_TITLE, started_ts=t0,
                         gate=GATE, synthetic=False)
        result_sha = hashlib.sha256(open(result_path, "rb").read()).hexdigest()
        _log("done", status=res.get("status"),
             elapsed_s=res.get("elapsed_s"),
             protocol_sha256=gate_ok.get("protocol_sha256"),
             freeze_sha256=gate_ok.get("freeze_sha256"),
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
       payload_json, gate_json)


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


def gate_roundtrip_check(main_path):
    text = Path(main_path).read_text(encoding="utf-8")
    m = re.search(r"GATE = json\.loads\((.*)\)\n", text)
    if not m:
        return {"ok": False, "reason": "gate_not_found"}
    try:
        loaded = json.loads(eval(m.group(1)))  # noqa: S307
        validated = validate_gate_record(loaded)
    except Exception:
        return {"ok": False, "reason": "gate_invalid"}
    return {"ok": True, "protocol_sha256": validated["protocol_sha256"],
            "freeze_sha256": validated["freeze_sha256"]}


def emit_kernel(out_dir, slug, version, freeze_path=None, protocol_path=None,
                module_path=None):
    """Emit the private Kaggle CPU kernel; refuses unless the freeze gate
    passes (writes no pushable kernel and raises T8Error BLOCKED_FREEZE)."""
    out_dir = Path(out_dir)
    slug = str(slug).strip().strip("/")
    if "/" in slug:
        owner, _, bare = slug.rpartition("/")
        if owner != KAGGLE_USER:
            raise T8Error("slug_owner_mismatch", {"owner": owner})
        slug = bare
    if not slug:
        raise T8Error("slug_required", {})
    if not isinstance(version, int) or version <= 0:
        raise T8Error("version_positive_int_required", {})
    kdir = out_dir / "kernel"
    try:
        gate_full = verify_freeze(freeze_path=freeze_path,
                                  protocol_path=protocol_path)
    except T8Error:
        # emit no pushable kernel: remove any stale kernel files in this dir
        for name in ("main.py", "kernel-metadata.json"):
            p = kdir / name
            if p.is_file():
                p.unlink()
        raise
    gate = {
        "ok": True,
        "protocol_sha256": gate_full["protocol_sha256"],
        "freeze_sha256": gate_full["freeze_sha256"],
        "freeze_recorded_sha256": gate_full["freeze_recorded_sha256"],
    }
    kdir.mkdir(parents=True, exist_ok=True)
    payload = collect_payload(module_path=module_path)
    full_slug = KAGGLE_USER + "/" + slug
    text = emit_main(payload, gate, full_slug, slug, version)
    main_path = kdir / "main.py"
    main_path.write_text(text, encoding="utf-8")
    meta = kernel_metadata(slug)
    meta_path = kdir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    cfile = out_dir / "._main_compile_check.pyc"
    py_compile.compile(str(main_path), cfile=str(cfile), doraise=True)
    if cfile.exists():
        cfile.unlink()
    rt = payload_roundtrip_check(main_path, payload)
    gt = gate_roundtrip_check(main_path)
    scan = token_shape_scan_paths([
        kdir, MEDCV / MODULE_REL, MEDCV / TEST_REL,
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
        "session_timeout_seconds": meta.get("session_timeout_seconds"),
        "payload_roundtrip": rt,
        "gate_roundtrip": gt,
        "gate_ok": True,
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
          and checks["session_timeout_seconds"] == SESSION_TIMEOUT_S
          and rt.get("ok") and gt.get("ok") and scan.get("credential_hits") == 0)
    checks["ok"] = bool(ok)
    record = {
        "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
        "status": "EMITTED" if ok else "EMIT_CHECK_FAILED",
        "slug": slug, "kernel_slug": full_slug, "kernel_version": version,
        "max_unit_s": MAX_UNIT_S,
        "protocol_sha256": gate["protocol_sha256"],
        "freeze_sha256": gate["freeze_sha256"],
        "gate": gate,
        "payload_pins": {r: {"sha256": m["sha256"], "bytes": m["bytes"]}
                         for r, m in payload.items()},
        "main_sha256": sha256_file(main_path),
        "metadata_sha256": sha256_file(meta_path),
        "metadata": meta,
        "checks": checks,
    }
    (out_dir / "emit_record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


# --------------------------------------------------------------------------- #
# Synthetic dry-run fixture (small; local only)
# --------------------------------------------------------------------------- #
SYNTH_HEADER = ("patient_id,lesion_id,img_id,diagnostic,biopsed,"
                "age,fitspatrick,region")
SYNTH_ROWS = [
    # p1: negative kept; two images, agreeing age/fitz (case differs)
    ("SYN_P1", "SYN_L1", "syn_a1.png", "ACK", "True", "35", "II", "head/neck"),
    ("SYN_P1", "SYN_L1", "syn_a2.png", "NEV", "False", "35", "ii", "head/neck"),
    # p2: negative removed; no biopsied image
    ("SYN_P2", "SYN_L2", "syn_b1.png", "ACK", "False", "47", "III", "trunk"),
    ("SYN_P2", "SYN_L2", "syn_b2.png", "ACK", "False", "47", "III", "trunk"),
    # p3: negative kept; missing age/fitz/region
    ("SYN_P3", "SYN_L3", "syn_c1.png", "SEK", "True", "", "", ""),
    # p4: negative removed; inconsistent age/fitz across rows
    ("SYN_P4", "SYN_L4", "syn_d1.png", "ACK", "False", "60", "I", "lower extremity"),
    ("SYN_P4", "SYN_L4", "syn_d2.png", "ACK", "False", "61", "II", "lower extremity"),
    # p5: positive (BCC, biopsied) -> not a negative
    ("SYN_P5", "SYN_L5", "syn_e1.png", "BCC", "True", "80", "VI", "acral"),
]


def synthetic_csv():
    lines = [SYNTH_HEADER]
    lines.extend(",".join(str(x) for x in r) for r in SYNTH_ROWS)
    return "\n".join(lines) + "\n"


SYNTH_IMAGE_SIZES = {
    "syn_a1": (640, 480), "syn_a2": (640, 480),
    "syn_b1": (800, 600), "syn_b2": (800, 600),
    "syn_c1": (320, 240),
    "syn_d1": (800, 600), "syn_d2": (1024, 768),
    "syn_e1": (500, 500),
}
SYNTH_JPEG_KEYS = ("syn_e1",)


def png_header_bytes(width, height):
    """PNG signature + IHDR header bytes only (no pixel data)."""
    ihdr_body = (int(width).to_bytes(4, "big")
                 + int(height).to_bytes(4, "big")
                 + b"\x08\x02\x00\x00\x00")
    ihdr = b"IHDR" + ihdr_body
    return (b"\x89PNG\r\n\x1a\n" + len(ihdr).to_bytes(4, "big") + ihdr
            + b"\x00\x00\x00\x00")


def jpeg_header_bytes(width, height, marker=0xC0):
    """JPEG SOI + SOF segment header bytes only (no pixel data)."""
    payload = (b"\x08" + int(height).to_bytes(2, "big")
               + int(width).to_bytes(2, "big") + b"\x01\x01\x11\x00")
    seg = (b"\xff" + bytes([int(marker)])
           + (len(payload) + 2).to_bytes(2, "big") + payload)
    return b"\xff\xd8" + seg + b"\xff\xd9"


def write_synthetic_header_images(images_dir):
    """Write tiny header-only synthetic images for SYNTH_ROWS (test only)."""
    d = Path(images_dir)
    d.mkdir(parents=True, exist_ok=True)
    for key, (w, h) in SYNTH_IMAGE_SIZES.items():
        if key in SYNTH_JPEG_KEYS:
            (d / (key + ".jpg")).write_bytes(jpeg_header_bytes(w, h))
        else:
            (d / (key + ".png")).write_bytes(png_header_bytes(w, h))
    return d


def _frozen_synthetic_csv():
    """Synthetic 2,298-row CSV with the exact frozen aggregate totals."""
    rows = []  # (patient, img_idx, diag, biopsied)

    def add(pid, diag, bio):
        i = len(rows)
        rows.append((pid, "L%05d" % i, "im%05d.png" % i, diag, bio))

    for i in range(140):  # kept negative patients (biopsied ACK)
        add("SYNB%04d" % i, "ACK", "True")
    for i in range(590):  # removed negative patients (non-biopsied ACK)
        add("SYNB%04d" % (140 + i), "ACK", "False")
    pos = ["SYNP%04d" % i for i in range(643)]
    for i in range(52):
        add(pos[i], "MEL", "True")
    for i in range(192):
        add(pos[52 + i], "SCC", "True")
    for i in range(399):
        add(pos[244 + i], "BCC", "True")
    for i in range(446):
        add(pos[i], "BCC", "True")
    benign_biopsied_left = 113  # 1342 - 140 - 1089 = 113
    for j in range(244):
        b = "True" if benign_biopsied_left > 0 else "False"
        if b == "True":
            benign_biopsied_left -= 1
        add(pos[j % 110], "NEV", b)
    for j in range(235):
        b = "True" if benign_biopsied_left > 0 else "False"
        if b == "True":
            benign_biopsied_left -= 1
        add(pos[j % 110], "SEK", b)
    assert benign_biopsied_left == 0
    assert len(rows) == 2298
    ages = ["35", "45", "55", "65", "75", "85", "", "xx"]
    fitz = ["I", "II", "III", "IV", "V", "VI", "", "0"]
    regions = ["head/neck", "trunk", "upper extremity", "lower extremity",
               "acral", ""]
    lines = [SYNTH_HEADER]
    for i, (pid, les, img, diag, bio) in enumerate(rows):
        lines.append(",".join((
            pid, les, img, diag, bio,
            ages[i % len(ages)], fitz[i % len(fitz)],
            regions[i % len(regions)])))
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Dry-run / finalize
# --------------------------------------------------------------------------- #
def dry_run(out_dir, module_path=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = {}

    # 1. live freeze gate status (informational here; --emit enforces it)
    try:
        live_gate = verify_freeze()
        checks["live_freeze_gate_ok"] = True
        live_gate_status = {
            "ok": True,
            "protocol_sha256": live_gate["protocol_sha256"],
            "freeze_sha256": live_gate["freeze_sha256"],
        }
    except T8Error as exc:
        checks["live_freeze_gate_ok"] = False
        live_gate_status = {
            "ok": False,
            "status": "BLOCKED_FREEZE",
            "reason": exc.detail.get("reason"),
        }

    # 2. synthetic analysis end to end (no real data)
    tmp = Path(tempfile.mkdtemp(prefix="p0r8_dryrun_"))
    try:
        meta_path = tmp / "metadata.csv"
        meta_path.write_text(synthetic_csv(), encoding="utf-8")
        images_dir = write_synthetic_header_images(tmp / "images")
        run_res = run_vm(tmp / "run_out", KAGGLE_USER + "/dry-run-slug", 0,
                         kernel_title="dry-run-slug",
                         metadata_override=str(meta_path),
                         images_dir=str(images_dir), synthetic=True,
                         enforce_pins=False)
        res_path = tmp / "run_out" / "p0r8_result.json"
        ev_path = tmp / "run_out" / "p0r8_events.jsonl"
        man_path = tmp / "run_out" / "p0r8_manifest.json"
        res_text = res_path.read_text(encoding="utf-8")
        res_loaded = json.loads(res_text)
        checks["synthetic_run_status_ok"] = bool(
            run_res["status"] == "SYNTHETIC_OK")
        checks["synthetic_tables_present"] = bool(
            set(TABLE_KEYS) == set(res_loaded["tables"].keys()))
        checks["synthetic_tables_consistent"] = bool(
            check_tables_consistency(res_loaded) == [])
        checks["synthetic_aggregate_only"] = bool(
            assert_aggregate_only(res_loaded) == []
            and not any(b in res_text for b in BANNED_SUBSTRINGS)
            and "SYN_P" not in res_text and "syn_" not in res_text
            and "SYN_L" not in res_text)
        checks["synthetic_no_ids_in_events"] = bool(
            "SYN_P" not in ev_path.read_text(encoding="utf-8"))
        checks["synthetic_counts"] = {
            "n_images": res_loaded["cohort"]["n_images"],
            "n_patients": res_loaded["cohort"]["n_patients"],
            "kept": res_loaded["cohort"]["n_kept_negative_patients"],
            "removed": res_loaded["cohort"]["n_removed_negative_patients"],
            "images_opened": res_loaded["images_opened"],
        }
        checks["synthetic_expected_counts"] = bool(
            res_loaded["cohort"]["n_images"] == 8
            and res_loaded["cohort"]["n_patients"] == 5
            and res_loaded["cohort"]["n_kept_negative_patients"] == 2
            and res_loaded["cohort"]["n_removed_negative_patients"] == 2
            and res_loaded["images_opened"] == 8
            and res_loaded["images_decoded"] == 0
            and res_loaded["pixels_read"] == 0)
        checks["manifest_written"] = bool(man_path.is_file())
        if man_path.is_file():
            man = json.loads(man_path.read_text(encoding="utf-8"))
            checks["manifest_file_sha_matches"] = bool(
                man["files"]["p0r8_result.json"]["sha256"]
                == sha256_file(res_path)
                and man["files"]["p0r8_events.jsonl"]["sha256"]
                == sha256_file(ev_path)
                and man["tables_present"] == list(TABLE_KEYS))
        else:
            checks["manifest_file_sha_matches"] = False
        checks["fitz_numeric_mapping"] = bool(
            _norm_fitz("2.0") == "II" and _norm_fitz("1") == "I"
            and _norm_fitz("6.0") == "VI" and _norm_fitz("0") == "unknown"
            and _norm_fitz("VIII") == "unknown" and _norm_fitz("II") == "II"
            and _norm_fitz("2.5") == "unknown"
            and resolve_patient_fitz(["2.0", "II"]) == "II"
            and resolve_patient_fitz(["2.0", "3.0"]) == "inconsistent"
            and resolve_patient_fitz(["", "2.0"]) == "inconsistent")
        ftab = res_loaded["tables"]["fitzpatrick"]
        rcc = ftab.get("raw_code_counts", {})
        checks["fitz_raw_code_counts_present"] = bool(
            isinstance(rcc, dict)
            and rcc.get("all_images", {}).get("denominator") == 8
            and all(g in (rcc.get("groups") or {}) for g in GROUP_ORDER)
            and isinstance(ftab["groups"]["kept"].get("mapping", {}).get("rule"),
                           str)
            and ftab["groups"]["kept"]["mapping"]["numeric_integral_to_roman"]
            == FITZ_NUMERIC_MAP)
        age_g = res_loaded["tables"]["age_band"]["groups"]
        checks["age_inconsistent_count_ok"] = bool(
            age_g["removed"]["inconsistent_count"]["n"] == 1
            and age_g["removed"]["inconsistent_count"]["denominator"] == 2
            and age_g["removed"]["inconsistent_count"]["pct"] == 50.0
            and age_g["all_negatives"]["inconsistent_count"]["n"] == 1
            and age_g["all_negatives"]["inconsistent_count"]["pct"] == 25.0
            and age_g["kept"]["inconsistent_count"]["n"] == 0)
        ispp = res_loaded["tables"]["image_size_per_patient"]
        checks["image_size_per_patient_ok"] = bool(
            ispp["derivation"]["source"] == "image_headers"
            and ispp["groups"]["kept"]["n_images"] == 3
            and ispp["groups"]["kept"]["patients_one_size"]["n"] == 2
            and ispp["groups"]["kept"]["patients_mixed_sizes"]["n"] == 0
            and ispp["groups"]["removed"]["n_images"] == 4
            and ispp["groups"]["removed"]["patients_one_size"]["n"] == 1
            and ispp["groups"]["removed"]["patients_mixed_sizes"]["n"] == 1
            and ispp["groups"]["removed"]["distinct_sizes_per_patient"]["max"]
            == 2
            and ispp["groups"]["all_negatives"]["n_images"] == 7
            and ispp["groups"]["all_negatives"]["common_sizes"]["top"][0]["n"]
            == 3)
        isd = res_loaded["tables"]["image_size_device"]
        checks["device_fields_absent_stated"] = bool(
            isd["status"] == "absent" and isd["present"] is False
            and isd["device_fields"]["present"] is False
            and isinstance(isd["device_fields"]["statement"], str)
            and "No device/size/camera columns exist"
            in isd["device_fields"]["statement"]
            and isd["device_fields"]["matched_columns"] == [])
        checks["header_parser_png_jpeg"] = bool(
            read_image_size_header(images_dir / "syn_a1.png")[:2]
            == (640, 480)
            and read_image_size_header(images_dir / "syn_e1.jpg")[:2]
            == (500, 500))

        # 3. frozen-totals parser check on the 2,298-row synthetic fixture
        parsed = parse_metadata_csv(_frozen_synthetic_csv(),
                                    enforce_frozen=True)
        checks["frozen_fixture_counts_match"] = bool(
            check_totals(parsed["totals"]) == [])

        # 4. freeze gate refusal + synthetic ok emit (temp protocol/freeze)
        proto = tmp / "PROTOCOL.md"
        proto.write_text("dry-run protocol bytes\n", encoding="utf-8")
        psha = sha256_bytes(proto.read_bytes())
        good_freeze = tmp / "FREEZE.txt"
        good_freeze.write_text("protocol_sha256: %s\n" % psha,
                               encoding="utf-8")
        bad_freeze = tmp / "BAD_FREEZE.txt"
        bad_freeze.write_text("protocol_sha256: %s\n" % ("0" * 64),
                              encoding="utf-8")
        blocked_dir = tmp / "blocked_out"
        refusal_missing = False
        try:
            emit_kernel(blocked_dir, "dry-run-slug", 1,
                        freeze_path=tmp / "NO_FREEZE.txt",
                        protocol_path=proto, module_path=module_path)
        except T8Error as exc:
            refusal_missing = bool(
                exc.code == "freeze_blocked"
                and exc.detail.get("status") == "BLOCKED_FREEZE"
                and not (blocked_dir / "kernel" / "main.py").exists())
        refusal_wrong = False
        try:
            emit_kernel(blocked_dir, "dry-run-slug", 1,
                        freeze_path=bad_freeze, protocol_path=proto,
                        module_path=module_path)
        except T8Error as exc:
            refusal_wrong = bool(
                exc.code == "freeze_blocked"
                and not (blocked_dir / "kernel" / "main.py").exists())
        checks["freeze_refusal_missing"] = bool(refusal_missing)
        checks["freeze_refusal_wrong"] = bool(refusal_wrong)
        emit_dir = tmp / "emit_out"
        rec = emit_kernel(emit_dir, "dry-run-slug", 1,
                          freeze_path=good_freeze, protocol_path=proto,
                          module_path=module_path)
        checks["kernel_emit_checks_ok"] = bool(rec["checks"]["ok"])
        checks["kernel_compiles"] = bool(rec["checks"]["compiles"])
        checks["kernel_metadata_ok"] = bool(
            all(rec["checks"][k] for k in (
                "is_private", "compiles", "gate_ok", "gate_roundtrip",
                "payload_roundtrip"))
            and rec["checks"]["enable_gpu"] is False
            and rec["checks"]["enable_tpu"] is False
            and rec["checks"]["enable_internet"] is False
            and rec["checks"]["kernel_type"] == "script"
            and rec["checks"]["dataset_sources"] == [MIRROR_DATASET_REF]
            and rec["checks"]["kernel_sources"] == []
            and rec["checks"]["competition_sources"] == [])
        checks["kernel_payload_roundtrip"] = bool(
            rec["checks"]["payload_roundtrip"]["ok"])
        checks["kernel_gate_roundtrip"] = bool(
            rec["checks"]["gate_roundtrip"]["ok"])
        checks["kernel_token_scan_zero"] = bool(
            rec["checks"]["token_scan"]["credential_hits"] == 0)

        # 5. kernel gate validation refusal cases
        gate_refusals = True
        for bad_gate in (None, {},
                         {"ok": False, "protocol_sha256": "a" * 64,
                          "freeze_sha256": "b" * 64},
                         {"ok": True, "protocol_sha256": "xyz",
                          "freeze_sha256": "b" * 64},
                         {"ok": True, "protocol_sha256": "a" * 64,
                          "freeze_sha256": "b" * 64,
                          "freeze_recorded_sha256": ["c" * 64]}):
            try:
                validate_gate_record(bad_gate)
                gate_refusals = False
            except T8Error:
                pass
        try:
            validate_gate_record({
                "ok": True, "protocol_sha256": psha,
                "freeze_sha256": sha256_bytes(good_freeze.read_bytes()),
                "freeze_recorded_sha256": [psha]})
        except T8Error:
            gate_refusals = False
        checks["kernel_gate_refusals"] = bool(gate_refusals)

        scan = token_shape_scan_paths([
            out_dir, MEDCV / MODULE_REL, MEDCV / TEST_REL,
        ])
        checks["token_scan_zero"] = bool(scan["credential_hits"] == 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    bool_checks = {k: v for k, v in checks.items()
                   if isinstance(v, bool)}
    all_ok = bool(bool_checks) and all(bool_checks.values())
    record = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "checked_utc": _utc(),
        "status": "PASS" if all_ok else "FAIL",
        "freeze_gate_live": live_gate_status,
        "checks": checks,
        "ok": all_ok,
    }
    record_path = out_dir / "build_record.json"
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    return record


def finalize(out_dir, freeze_path=None, protocol_path=None):
    """Verify the pulled aggregate result for the real run."""
    out = Path(out_dir)
    record = {"banner": BANNER, "stamp": STAMP, "task": TASK_ID,
              "checked_utc": _utc(), "checks": {}, "ok": False}
    candidates = [out / "pulled" / "p0r8_result.json",
                  out / "out" / "p0r8_result.json"]
    result_path = next((p for p in candidates if p.is_file()), None)
    if result_path is None:
        fp = (Path(freeze_path) if freeze_path is not None
              else MEDCV / FREEZE_REL)
        record["status"] = ("WAITING_FOR_FREEZE" if not fp.is_file()
                            else "RESULT_MISSING")
        record["resolved_output"] = None
    else:
        checks = {}
        res = json.loads(result_path.read_text(encoding="utf-8"))
        res_text = result_path.read_text(encoding="utf-8")
        events_path = result_path.parent / "p0r8_events.jsonl"
        checks["results_sha256"] = sha256_file(result_path)
        checks["events_present"] = bool(events_path.is_file())
        checks["banner_ok"] = bool(res.get("banner") == BANNER)
        checks["stamp_ok"] = bool(res.get("stamp") == STAMP)
        checks["status_ok"] = bool(res.get("status") == "OK")
        checks["pixels_read_zero"] = bool(res.get("pixels_read") == 0)
        checks["images_decoded_zero"] = bool(res.get("images_decoded") == 0)
        coh = res.get("cohort", {})
        size_src = res.get("image_size_derivation_source")
        want_opened = (int(coh.get("n_images") or 0)
                       if size_src == "image_headers" else 0)
        checks["images_opened_matches_derivation"] = bool(
            size_src in ("metadata_columns", "image_headers")
            and res.get("images_opened") == want_opened)
        checks["counts_exact"] = bool(
            coh.get("n_negative_patients") == 730
            and coh.get("n_kept_negative_patients") == 140
            and coh.get("n_removed_negative_patients") == 590
            and coh.get("n_kept_positive_patients") == 643
            and coh.get("n_negative_kept_plus_removed") == 730
            and coh.get("n_images") == 2298
            and coh.get("n_patients") == 1373
            and coh.get("n_positive_patients") == 643
            and coh.get("n_biopsied_images") == 1342
            and coh.get("n_non_biopsied_images") == 956
            and coh.get("n_biopsied_patients") == 783
            and coh.get("n_biopsied_positive_patients") == 643
            and coh.get("n_biopsied_negative_patients") == 140)
        checks["all_tables_present"] = bool(
            isinstance(res.get("tables"), dict)
            and set(TABLE_KEYS) <= set(res["tables"].keys()))
        checks["tables_consistent"] = bool(
            check_tables_consistency(res) == [])
        checks["definitions_present"] = bool(
            isinstance(res.get("definitions"), dict)
            and all(k in res["definitions"] for k in (
                "negative_patient", "age_band", "fitzpatrick", "region",
                "images_per_patient", "image_size_per_patient",
                "image_size_device")))
        ft = (res.get("tables") or {}).get("fitzpatrick", {}) or {}
        try:
            mapped_total = sum(
                int(ft["groups"][g]["by_category"][cat]["n"])
                for g in GROUP_ORDER for cat in FITZ_VALUES)
        except (KeyError, TypeError, ValueError):
            mapped_total = 0
        checks["fitzpatrick_mapped_nonzero"] = bool(mapped_total > 0)
        checks["fitzpatrick_raw_code_counts"] = bool(
            isinstance(ft.get("raw_code_counts"), dict)
            and (ft["raw_code_counts"].get("all_images") or {}).get(
                "denominator") == coh.get("n_images")
            and all(g in (ft["raw_code_counts"].get("groups") or {})
                    for g in GROUP_ORDER))
        age_ok = True
        for g in GROUP_ORDER:
            blk = ((res.get("tables") or {}).get("age_band", {}) or {}).get(
                "groups", {}).get(g, {}) or {}
            ic = blk.get("inconsistent_count")
            band_inc = (blk.get("by_band", {}) or {}).get("inconsistent", {}) or {}
            if not isinstance(ic, dict) or ic.get("n") != band_inc.get("n") \
                    or ic.get("denominator") != blk.get("denominator"):
                age_ok = False
        checks["age_inconsistency_reported"] = bool(age_ok)
        ispp = (res.get("tables") or {}).get("image_size_per_patient", {}) or {}
        checks["image_size_per_patient_present"] = bool(
            isinstance(ispp, dict)
            and (ispp.get("derivation") or {}).get("source")
            in ("metadata_columns", "image_headers")
            and all(g in (ispp.get("groups") or {}) for g in GROUP_ORDER))
        isd = (res.get("tables") or {}).get("image_size_device", {}) or {}
        df = isd.get("device_fields") or {}
        checks["device_fields_stated"] = bool(
            isinstance(df.get("statement"), str) and df.get("statement")
            and df.get("present") == isd.get("present"))
        manifest_path = result_path.parent / "p0r8_manifest.json"
        checks["manifest_present"] = bool(manifest_path.is_file())
        if manifest_path.is_file():
            try:
                man = json.loads(manifest_path.read_text(encoding="utf-8"))
                man_ok = bool(
                    man.get("files", {}).get("p0r8_result.json", {}).get(
                        "sha256") == checks["results_sha256"]
                    and man.get("files", {}).get("p0r8_events.jsonl", {}).get(
                        "sha256") == sha256_file(events_path)
                    and set(TABLE_KEYS) <= set(man.get("tables_present") or [])
                    and assert_aggregate_only(man) == [])
            except (OSError, ValueError, TypeError):
                man_ok = False
            checks["manifest_matches_files"] = bool(man_ok)
        else:
            checks["manifest_matches_files"] = False
        checks["protocol_sha256_format"] = bool(
            HEX64_RE.match(str(res.get("protocol_sha256") or "").lower()))
        checks["freeze_sha256_format"] = bool(
            HEX64_RE.match(str(res.get("freeze_sha256") or "").lower()))
        checks["freeze_gate_ok"] = bool(
            isinstance(res.get("freeze_gate"), dict)
            and res["freeze_gate"].get("ok") is True)
        checks["aggregate_only"] = bool(
            assert_aggregate_only(res) == []
            and not any(b in res_text for b in BANNED_SUBSTRINGS))
        rel_events_ok = True
        if events_path.is_file():
            ev_text = events_path.read_text(encoding="utf-8",
                                            errors="replace")
            rel_events_ok = not any(b in ev_text for b in BANNED_SUBSTRINGS)
        checks["events_aggregate_only"] = bool(rel_events_ok)
        fp = (Path(freeze_path) if freeze_path is not None
              else MEDCV / FREEZE_REL)
        pp = (Path(protocol_path) if protocol_path is not None
              else MEDCV / PROTOCOL_REL)
        if fp.is_file():
            try:
                g = verify_freeze(freeze_path=fp, protocol_path=pp)
                checks["freeze_now_matches_result"] = bool(
                    g["protocol_sha256"]
                    == str(res.get("protocol_sha256") or "").lower())
            except T8Error as exc:
                checks["freeze_now_matches_result"] = False
                checks["freeze_now_error"] = exc.detail.get("reason")
        else:
            checks["freeze_now_matches_result"] = False
            checks["freeze_now_error"] = "freeze_missing"
        bool_checks = {k: v for k, v in checks.items()
                       if isinstance(v, bool)}
        ok = bool(bool_checks) and all(bool_checks.values())
        record["checks"] = checks
        record["ok"] = bool(ok)
        record["status"] = "PASS" if ok else "FAIL"
        record["resolved_output"] = str(result_path)
    (out / "finalize.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description="p0-fix1-t8 negatives description")
    ap.add_argument("--dry-run", action="store_true",
                    help="synthetic end-to-end checks + kernel emit compile")
    ap.add_argument("--emit", action="store_true",
                    help="emit kernel/{main.py,metadata} (requires freeze gate)")
    ap.add_argument("--finalize", action="store_true",
                    help="verify pulled aggregate result")
    ap.add_argument("--token-scan", action="store_true",
                    help="scan out dir + module/test; write token_scan.json")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--slug", default=None,
                    help="bare idle existing private CPU Kaggle slug")
    ap.add_argument("--version", type=int, default=None,
                    help="expected new version number of the host slug")
    args = ap.parse_args(argv)
    if args.token_scan:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        scan = token_shape_scan_paths([
            out, MEDCV / MODULE_REL, MEDCV / TEST_REL,
        ])
        scan["scanned_utc"] = _utc()
        scan["banner"] = BANNER
        scan["stamp"] = STAMP
        (out / "token_scan.json").write_text(
            json.dumps(scan, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        print(json.dumps(scan, sort_keys=True))
        return 0 if scan["credential_hits"] == 0 else 1
    if args.dry_run:
        rec = dry_run(args.out)
        print(json.dumps({
            "ok": rec["ok"],
            "status": rec["status"],
            "freeze_gate_live": rec["freeze_gate_live"],
            "failed_checks": sorted(
                k for k, v in rec["checks"].items()
                if isinstance(v, bool) and not v),
        }, sort_keys=True))
        return 0 if rec["ok"] else 1
    if args.emit:
        if not args.slug or args.version is None:
            ap.error("--emit requires --slug and --version")
        try:
            rec = emit_kernel(args.out, args.slug, args.version)
        except T8Error as exc:
            out = {
                "ok": False,
                "status": "BLOCKED_FREEZE" if exc.code == "freeze_blocked"
                else exc.code,
                "detail": {k: v for k, v in exc.detail.items()
                           if k != "observed"},
                "kernel_emitted": False,
            }
            print(json.dumps(out, sort_keys=True))
            return 2 if exc.code == "freeze_blocked" else 1
        print(json.dumps({
            "ok": rec["checks"]["ok"],
            "kernel_slug": rec["kernel_slug"],
            "kernel_version": rec["kernel_version"],
            "protocol_sha256": rec["protocol_sha256"],
            "freeze_sha256": rec["freeze_sha256"],
            "main_sha256": rec["main_sha256"],
            "metadata_sha256": rec["metadata_sha256"],
            "payload_roundtrip": rec["checks"]["payload_roundtrip"]["ok"],
            "gate_roundtrip": rec["checks"]["gate_roundtrip"]["ok"],
            "credential_hits": rec["checks"]["token_scan"]["credential_hits"],
        }, sort_keys=True))
        return 0 if rec["checks"]["ok"] else 1
    if args.finalize:
        rec = finalize(args.out)
        print(json.dumps({
            "ok": rec["ok"],
            "status": rec["status"],
            "failed_checks": sorted(
                k for k, v in rec["checks"].items()
                if isinstance(v, bool) and not v),
        }, sort_keys=True))
        return 0 if rec["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
