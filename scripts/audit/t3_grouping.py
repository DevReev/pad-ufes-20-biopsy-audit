#!/usr/bin/env python3
"""t3_grouping.py -- p0-audit-t3: grouping and repeated identifiers.

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Reads only the PAD-UFES-20 mirror ``metadata.csv`` on the Kaggle CPU VM
(316,209 B, sha256 pinned, fail closed otherwise), aggregates lesion/shared-id
grouping facts, distributions and mixed-flag patients, and compares each
number with the recorded tx-b3-1 comparator.  Empirically only aggregates are
emitted: never a row, patient key, lesion key or image key.

Mac-side CLI:
    python3 scripts/paper0/audit/t3_grouping.py --emit \
        --slug <idle-existing-private-cpu-slug> --version <N> [--out DIR]
    python3 scripts/paper0/audit/t3_grouping.py --token-scan [--out DIR]

``--emit`` writes ``<out>/kernel/{main.py,kernel-metadata.json}`` (default
``out`` = ``runs/paper0/audit/t3``), verifies payload round trip, compiles the
emitted kernel and writes ``emit_record.json``.  No dataset or metadata is
read on the Mac; tests use synthetic CSV fixtures only.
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
import statistics
import sys
import tempfile
import time
import traceback
import zlib
from collections import defaultdict
from pathlib import Path

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-audit-t3"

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
REQUIRED_COLUMNS = ("patient_id", "lesion_id", "img_id", "diagnostic",
                    "biopsed")
TRUE_STRINGS = {"true", "1", "1.0", "yes", "y", "t"}
FALSE_STRINGS = {"false", "0", "0.0", "no", "n", "f"}

BUCKET_KEYS = ("1", "2-3", "4-7", ">=8")

# Recorded comparator from runs/reports/tx-b3-1.md section 4.
COMPARATOR = {
    "source": "runs/reports/tx-b3-1.md section 4",
    "n_patients": 1373,
    "n_images": 2298,
    "n_unique_lesion_id_strings": 1641,
    "n_patient_lesion_pairs": 1891,
    "n_lesion_ids_under_multiple_patients": 250,
    "n_patients_referencing_shared_lesion_ids": 417,
    "n_img_ids_under_multiple_patients": 0,
    "n_img_ids_duplicated": 0,
    "n_unique_img_ids": 2298,
    "images_per_patient": {
        "min": 1, "median": 1.0, "max": 10, "n_units_ge2": 544,
    },
    "lesions_per_patient": {
        "min": 1, "median": 1.0, "max": 8, "n_units_ge2": 355,
    },
    "images_per_lesion": {
        "min": 1, "median": 1.0, "max": 8, "n_units_ge2": 512,
    },
    "n_patients_mixed_malignant_benign": 110,
}
FLAT_COMPARATOR_FIELDS = (
    "n_patients",
    "n_images",
    "n_unique_lesion_id_strings",
    "n_patient_lesion_pairs",
    "n_lesion_ids_under_multiple_patients",
    "n_patients_referencing_shared_lesion_ids",
    "n_img_ids_under_multiple_patients",
    "n_img_ids_duplicated",
    "n_unique_img_ids",
    "n_patients_mixed_malignant_benign",
)
DISTRIBUTION_FIELDS = (
    "images_per_patient",
    "lesions_per_patient",
    "images_per_lesion",
)
DISTRIBUTION_SUBKEYS = ("min", "median", "max", "n_units_ge2")

# Per-ticket cap: 0.02 CPU-h in-kernel wall = 72 s.
MAX_UNIT_S = 72.0
SESSION_TIMEOUT_S = 600

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
DEFAULT_OUT = MEDCV / "runs" / "paper0" / "audit" / "t3"
MODULE_REL = "scripts/paper0/audit/t3_grouping.py"
TEST_REL = "scripts/paper0/audit/test_t3_grouping.py"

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

EXACT_FORBIDDEN_KEYS = {
    "patient_id", "patient_ids", "patient_key", "patient_keys", "unit_id",
    "unit_ids", "unit_hash", "case_id", "case_ids", "image_id", "image_ids",
    "image_key", "img_key", "lesion_key", "slide_id", "score_rows",
    "oof_rows", "patient_clusters", "records", "rows",
}
RAW_ID_VALUE_RE = re.compile(r"PAT_[A-Za-z0-9_]+")
CSV_ROW_VALUE_RE = re.compile(r"(?:[^,\n]*,){4,}[^,\n]*")
BANNED_KEY_SUBSTRINGS = ("patient_id", "lesion_id", "img_id", "img_key",
                         "PAT_")

ALLOWED_AGGREGATE_KEYS = {
    "banner", "stamp", "task", "status", "platform", "accelerator",
    "images_opened", "pixels_read", "metadata_bytes", "metadata_sha256",
    "metadata_bytes_expected", "metadata_sha256_expected", "kernel_slug",
    "kernel_title", "kernel_version", "started_utc", "finished_utc",
    "elapsed_s", "wall_cap_s", "wall_over_cap", "n_rows_total",
    "n_rows_blank", "n_rows_parsed", "n_images", "n_patients",
    "n_unique_img_ids", "n_unique_lesion_id_strings",
    "n_patient_lesion_pairs", "n_lesion_ids_under_multiple_patients",
    "n_patients_referencing_shared_lesion_ids",
    "n_img_ids_under_multiple_patients", "n_img_ids_duplicated",
    "images_per_patient", "lesions_per_patient", "images_per_lesion",
    "n_patients_mixed_biopsied_nonbiopsied",
    "n_patients_mixed_malignant_benign", "comparator_source",
    "comparator_matches", "comparator_mismatches", "comparator_checks",
    "min", "median", "max", "n_units_ge2", "buckets", "1", "2-3", "4-7",
    ">=8", "field", "expected", "observed", "match", "error", "type",
    "message", "traceback_tail",
}


class T3Error(Exception):
    """Fail-closed error carrying a short code and aggregate-only detail."""

    def __init__(self, code, detail=None):
        self.code = str(code)
        self.detail = detail or {}
        super().__init__(self.code)

    def __str__(self):
        return self.code


def sha256_bytes(blob):
    return hashlib.sha256(bytes(blob)).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _redact(text):
    s = str(text)
    return re.sub(r"(hf_|KGAT_|sk-|ghp_)[A-Za-z0-9_\-]{6,}", "<redacted>", s)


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
    raise T3Error("unexpected_bool_value", {})


def parse_metadata_csv(csv_text):
    """Parse metadata.csv; return records and row counts.

    Required columns must be present; blank rows are counted and reported
    (``n_rows_blank``), never silently filtered; ragged rows and missing
    required values fail closed.  Duplicate image keys are allowed here so
    the audit can report them instead of stopping.
    """
    if csv_text.startswith("\ufeff"):
        csv_text = csv_text[1:]
    reader = csv.reader(io.StringIO(csv_text))
    try:
        header = next(reader)
    except StopIteration:
        raise T3Error("metadata_empty", {})
    header = [h.strip() for h in header]
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise T3Error("metadata_columns_missing",
                      {"n_missing_columns": len(missing),
                       "n_columns": len(header)})
    idx = {c: header.index(c) for c in REQUIRED_COLUMNS}
    records = []
    n_rows_total = 0
    n_rows_blank = 0
    n_rows_parsed = 0
    class_counts = {c: 0 for c in ALL_CLASSES}
    for row in reader:
        n_rows_total += 1
        if not row or all(not str(x).strip() for x in row):
            n_rows_blank += 1
            continue
        if len(row) != len(header):
            raise T3Error("metadata_ragged_row",
                          {"n_columns": len(row), "expected": len(header)})
        vals = {c: row[idx[c]].strip() for c in REQUIRED_COLUMNS}
        if any(not vals[c] for c in REQUIRED_COLUMNS):
            n_missing = sum(1 for c in REQUIRED_COLUMNS if not vals[c])
            raise T3Error("metadata_missing_values",
                          {"n_missing_values": int(n_missing)})
        diag = vals["diagnostic"].upper()
        if diag not in MALIGNANT_CLASSES and diag not in BENIGN_CLASSES:
            raise T3Error("unknown_diagnostic_class", {})
        class_counts[diag] += 1
        bio = _parse_bool(vals["biopsed"])
        if bio is None:
            raise T3Error("biopsed_missing_value", {})
        img_key = norm_img_key(vals["img_id"])
        if not img_key:
            raise T3Error("empty_image_key", {})
        label = 1 if diag in MALIGNANT_CLASSES else 0
        records.append({
            "img_key": img_key,
            "patient_key": vals["patient_id"],
            "lesion_key": vals["lesion_id"],
            "diagnostic": diag,
            "label": int(label),
            "biopsied": 1 if bio else 0,
        })
        n_rows_parsed += 1
    if n_rows_parsed == 0:
        raise T3Error("metadata_no_data_rows", {})
    return {
        "records": records,
        "row_counts": {
            "n_rows_total": int(n_rows_total),
            "n_rows_blank": int(n_rows_blank),
            "n_rows_parsed": int(n_rows_parsed),
        },
        "class_counts": class_counts,
    }


def verify_metadata_file(path, *, expected_bytes=None, expected_sha256=None):
    """Read metadata.csv bytes; fail closed on size/sha256; decode UTF-8-sig."""
    if expected_bytes is None:
        expected_bytes = METADATA_BYTES
    if expected_sha256 is None:
        expected_sha256 = METADATA_SHA256
    raw = Path(path).read_bytes()
    if len(raw) != int(expected_bytes):
        raise T3Error("metadata_bytes_mismatch",
                      {"observed_bytes": len(raw),
                       "expected_bytes": int(expected_bytes)})
    got = sha256_bytes(raw)
    if got != expected_sha256:
        raise T3Error("metadata_sha256_mismatch",
                      {"observed_sha256": got,
                       "expected_sha256": expected_sha256})
    return raw.decode("utf-8-sig"), len(raw), got


def _bucket_for(n):
    n = int(n)
    if n <= 0:
        raise T3Error("nonpositive_multiplicity", {"value": n})
    if n == 1:
        return "1"
    if n <= 3:
        return "2-3"
    if n <= 7:
        return "4-7"
    return ">=8"


def distribution(counts):
    """Distribution summary (min/median/max/n_units_ge2/buckets) of counts."""
    vals = [int(c) for c in counts]
    if not vals:
        raise T3Error("empty_distribution", {})
    buckets = {k: 0 for k in BUCKET_KEYS}
    for v in vals:
        buckets[_bucket_for(v)] += 1
    return {
        "min": int(min(vals)),
        "median": float(statistics.median(vals)),
        "max": int(max(vals)),
        "n_units_ge2": int(sum(1 for v in vals if v >= 2)),
        "buckets": buckets,
    }


def analyze_records(records, row_counts=None, comparator=None):
    """Pure aggregate analysis of parsed records; no ids leave this function."""
    if not records:
        raise T3Error("no_records", {})
    patient_images = defaultdict(int)
    patient_lesions = defaultdict(set)
    lesion_images = defaultdict(int)
    lesion_patients = defaultdict(set)
    img_patients = defaultdict(set)
    img_occurrences = defaultdict(int)
    patient_bio = defaultdict(set)
    patient_labels = defaultdict(set)
    pair_set = set()
    for r in records:
        p = r["patient_key"]
        l = r["lesion_key"]
        img = r["img_key"]
        patient_images[p] += 1
        patient_lesions[p].add(l)
        pair_set.add((p, l))
        lesion_images[l] += 1
        lesion_patients[l].add(p)
        img_patients[img].add(p)
        img_occurrences[img] += 1
        patient_bio[p].add(int(r["biopsied"]))
        patient_labels[p].add(int(r["label"]))

    shared_lesions = {l for l, ps in lesion_patients.items()
                      if len(ps) >= 2}
    n_patients_ref_shared = sum(
        1 for p, ls in patient_lesions.items() if ls & shared_lesions)
    n_mixed_bio = sum(1 for p, s in patient_bio.items() if len(s) == 2)
    n_mixed_mal = sum(1 for p, s in patient_labels.items() if len(s) == 2)

    rc = dict(row_counts or {
        "n_rows_total": len(records),
        "n_rows_blank": 0,
        "n_rows_parsed": len(records),
    })
    agg = {
        "n_rows_total": int(rc["n_rows_total"]),
        "n_rows_blank": int(rc["n_rows_blank"]),
        "n_rows_parsed": int(rc["n_rows_parsed"]),
        "n_images": int(len(records)),
        "n_patients": int(len(patient_images)),
        "n_unique_img_ids": int(len(img_occurrences)),
        "n_unique_lesion_id_strings": int(len(lesion_images)),
        "n_patient_lesion_pairs": int(len(pair_set)),
        "n_lesion_ids_under_multiple_patients": int(len(shared_lesions)),
        "n_patients_referencing_shared_lesion_ids": int(
            n_patients_ref_shared),
        "n_img_ids_under_multiple_patients": int(sum(
            1 for ps in img_patients.values() if len(ps) >= 2)),
        "n_img_ids_duplicated": int(sum(
            1 for occ in img_occurrences.values() if occ > 1)),
        "images_per_patient": distribution(patient_images.values()),
        "lesions_per_patient": distribution(
            len(ls) for ls in patient_lesions.values()),
        "images_per_lesion": distribution(lesion_images.values()),
        "n_patients_mixed_biopsied_nonbiopsied": int(n_mixed_bio),
        "n_patients_mixed_malignant_benign": int(n_mixed_mal),
    }
    comp = comparator or COMPARATOR
    comp_out = compare_to_comparator(agg, comp)
    agg.update(comp_out)
    return agg


def _num_equal(a, b):
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return a == b


def compare_to_comparator(agg, comparator=None):
    comp = comparator or COMPARATOR
    checks = []
    mismatches = []
    for key in FLAT_COMPARATOR_FIELDS:
        if key not in comp:
            continue
        exp = comp[key]
        obs = agg.get(key)
        ok = _num_equal(obs, exp)
        checks.append({"field": key, "expected": exp, "observed": obs,
                       "match": bool(ok)})
        if not ok:
            mismatches.append({"field": key, "expected": exp,
                               "observed": obs})
    for dkey in DISTRIBUTION_FIELDS:
        if dkey not in comp:
            continue
        exp_d = comp[dkey]
        obs_d = agg.get(dkey, {})
        for sub in DISTRIBUTION_SUBKEYS:
            if sub not in exp_d:
                continue
            exp = exp_d[sub]
            obs = obs_d.get(sub)
            ok = _num_equal(obs, exp)
            field = dkey + "." + sub
            checks.append({"field": field, "expected": exp,
                           "observed": obs, "match": bool(ok)})
            if not ok:
                mismatches.append({"field": field, "expected": exp,
                                   "observed": obs})
    return {
        "comparator_source": comp.get("source", "provided"),
        "comparator_matches": bool(not mismatches),
        "comparator_mismatches": mismatches,
        "comparator_checks": checks,
    }


def assert_aggregate_only(obj):
    """Return forbidden per-unit keys/rows/patterns found in aggregates."""
    problems = []

    def walk(node, where, depth):
        if depth > 12:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                ks = str(k)
                kl = ks.lower()
                if kl in EXACT_FORBIDDEN_KEYS:
                    problems.append("forbidden key %r at %s" % (ks, where))
                if kl not in ALLOWED_AGGREGATE_KEYS:
                    for bad in BANNED_KEY_SUBSTRINGS:
                        if bad in kl:
                            problems.append("banned substring %r in key at %s"
                                            % (bad, where))
                walk(v, where + "." + ks, depth + 1)
        elif isinstance(node, list):
            if len(node) > 100:
                problems.append("long list (%d) at %s" % (len(node), where))
            for i, v in enumerate(node[:100]):
                walk(v, "%s[%d]" % (where, i), depth + 1)
        elif isinstance(node, str):
            if RAW_ID_VALUE_RE.search(node):
                problems.append("raw id pattern in value at %s" % where)
            if CSV_ROW_VALUE_RE.search(node):
                problems.append("csv-row-like value at %s" % where)

    walk(obj, "root", 0)
    return problems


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


def resolve_mirror_dir(input_root=None, override=None):
    input_root = input_root or os.environ.get("P0T3_INPUT_ROOT",
                                              "/kaggle/input")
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
        raise T3Error("mirror_mount_count", {"n_mounts": len(uniq)})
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
        raise T3Error("metadata_file_count", {"n_files": len(uniq)})
    return uniq[0]


def resolve_metadata_path(input_root=None, metadata_override=None):
    override = metadata_override or os.environ.get("P0T3_METADATA_PATH")
    if override:
        if not os.path.isfile(override):
            raise T3Error("metadata_override_missing", {})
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
    path = os.path.join(out_dir, "p0t3_events.jsonl")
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
    result_path = os.path.join(out_dir, "p0t3_result.json")
    events = []

    def log(event, **kw):
        rec = {"event": event, "ts": _utc(), "task": TASK_ID,
               "banner": BANNER}
        rec.update(kw)
        line = json.dumps(rec, sort_keys=True, default=str)
        events.append(line)
        print(line, flush=True)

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
    parsed = parse_metadata_csv(csv_text)
    records = parsed["records"]
    row_counts = parsed["row_counts"]
    log("metadata_parsed", n_rows_total=row_counts["n_rows_total"],
        n_rows_blank=row_counts["n_rows_blank"],
        n_rows_parsed=row_counts["n_rows_parsed"])
    analysis = analyze_records(records, row_counts=row_counts)
    finished_utc = _utc()
    elapsed = round(time.time() - t0, 2)
    if elapsed > float(wall_cap_s):
        status = "WALL_OVER_CAP"
    elif analysis["comparator_matches"]:
        status = "OK"
    else:
        status = "COMPARATOR_MISMATCH"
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
        raise T3Error("result_not_aggregate_only",
                      {"problems": problems[:5]})
    text_check = json.dumps(result, sort_keys=True)
    if RAW_ID_VALUE_RE.search(text_check):
        raise T3Error("result_raw_id_pattern", {})
    sha = _write_json(result_path, result)
    log("result_written", path="p0t3_result.json", sha256=sha,
        status=status, elapsed_s=elapsed, wall_over_cap=result["wall_over_cap"],
        comparator_matches=analysis["comparator_matches"],
        n_images=analysis["n_images"], n_patients=analysis["n_patients"],
        n_unique_lesion_id_strings=analysis["n_unique_lesion_id_strings"],
        n_patient_lesion_pairs=analysis["n_patient_lesion_pairs"],
        n_patients_mixed_biopsied_nonbiopsied=analysis[
            "n_patients_mixed_biopsied_nonbiopsied"],
        n_patients_mixed_malignant_benign=analysis[
            "n_patients_mixed_malignant_benign"])
    _write_events(out_dir, events)
    return result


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
"""p0-audit-t3 grouping audit: private Kaggle CPU kernel (emitted).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Boots a sha256-pinned payload of t3_grouping.py, locates the mounted PAD
mirror metadata.csv, verifies its bytes and sha256 (fail closed), builds the
aggregate grouping, distribution and mixed-flag report, and writes
aggregate-only p0t3_result.json (+ p0t3_events.jsonl).  No image is opened;
no row, patient, lesion or image identifier is emitted.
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
    root = tempfile.mkdtemp(prefix="p0t3_payload_")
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
    path = os.path.join(out_dir, "p0t3_events.jsonl")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for line in _EVENTS:
            fh.write(line + "\\n")
    os.replace(tmp, path)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    t0 = time.time()
    out_dir = os.environ.get("P0T3_OUT_DIR", "/kaggle/working/out")
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, "p0t3_result.json")
    report = {"banner": BANNER, "stamp": STAMP, "task": TASK_ID,
              "kernel_slug": KERNEL_SLUG, "kernel_title": KERNEL_TITLE,
              "kernel_version": KERNEL_VERSION, "started_utc": _utc()}
    root = None
    try:
        if os.environ.get("P0T3_ALLOW_LOCAL") != "1":
            if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE") \\
                    and not os.path.isdir("/kaggle/input"):
                raise RuntimeError("VM_REQUIRED")
        root = _boot_payload()
        sys.path.insert(0, os.path.join(root, "scripts/paper0/audit"))
        import t3_grouping as mod
        res = mod.run_vm(out_dir, KERNEL_SLUG, KERNEL_VERSION,
                         kernel_title=KERNEL_TITLE, started_ts=t0)
        result_sha = hashlib.sha256(open(result_path, "rb").read()).hexdigest()
        _log("done", status=res.get("status"),
             elapsed_s=res.get("elapsed_s"),
             comparator_matches=res.get("comparator_matches"),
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
        owner, _, bare = slug.rpartition("/")
        if owner != KAGGLE_USER:
            raise T3Error("slug_owner_mismatch", {})
        slug = bare
    if not slug:
        raise T3Error("slug_required", {})
    if not isinstance(version, int) or version <= 0:
        raise T3Error("version_positive_int_required", {})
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
        "payload_roundtrip": rt,
        "token_scan": scan,
        "aggregate_only_self_check": assert_aggregate_only({
            "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
            "comparator_matches": True,
        }),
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
        "checks": checks,
    }
    (out_dir / "emit_record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description="p0-audit-t3 grouping tool")
    ap.add_argument("--emit", action="store_true",
                    help="emit runs/paper0/audit/t3/kernel/{main.py,metadata}")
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
