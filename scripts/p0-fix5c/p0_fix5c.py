#!/usr/bin/env python3
"""p0-fix5c: protocol subgroups, duplicate group-aware inner-CV repair, collapse audit.

Post-protocol analysis: POST-PROTOCOL ANALYSIS (added 2026-12-21 after external
review; results seen; DEVIATIONS rows 7-8).
Tier X banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.

Three items (runs/tasks/p0-fix5c.md):
  1. Protocol subgroups (review B5): patient-level AUROC by anatomical region
     (Arms A and A-restricted) and by Fitzpatrick type within the biopsied
     cohort, reference encoders (dinov2ref, clip, convnext), max pooling, mean
     over p0-split-01..10, with n positives/negatives per cell and protocol
     bootstrap CIs; plus a per-region table of removed vs retained negatives.
  2. Duplicate group-aware repair (review M8.1): rerun the group_aware duplicate
     sensitivity cells (T=8 and T=10, 3 encoders, max and mean = 12 cells) on
     p0-split-01 with the INNER CV folds also grouped by duplicate component.
  3. Collapse audit (review M8.2): from the fix1-t7 duplicate rule, per
     threshold (6/8/10) count patients whose label changed and the direction,
     and the largest component size; list the T=8 cross-patient groups by id
     only (group id, patient ids, image ids, Hamming distances; no images).

Runs on a private Kaggle CPU VM (no GPU, no internet). Labels, metadata,
features and images never leave the VM; only aggregate / id-only outputs return.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import base64
import copy
import csv
import gzip
import hashlib
import io
import json
import math
import py_compile
import re
import shutil
import sys
import tempfile
import time
import traceback
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from string import Template

import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent / "rob")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rob_engine as E  # noqa: E402
import t9_dup_collapse as T9  # noqa: E402

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
TASK_ID = "p0-fix5c"
POST_HEADER = (
    "POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; "
    "results seen; DEVIATIONS rows 7-8)"
)
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
CI_REASON = (
    "single partition p0-split-01; protocol CI is defined only for the "
    "10-partition primary grid"
)

KAGGLE_USER = "p0author"
SCORES_DATASET_REF = KAGGLE_USER + "/p0-fix1-scores"
DATASET_SOURCES = list(T9.DATASET_SOURCES) + [SCORES_DATASET_REF]

BACKBONES = ("dinov2ref", "clip", "convnext")
POOLINGS = ("max", "mean")
SUBGROUP_POOLING = "max"
PARTITIONS = tuple("p0-split-%02d" % i for i in range(1, 11))
SALT = "p0-split-01"
DUP_THRESHOLDS = (8, 10)
ALL_THRESHOLDS = (6, 8, 10)

BOOT_SEED = 20261220
BOOT_DRAWS = 5000
BOOT_ALPHA = 0.05
REGION_MIN_POS = 10
REGION_MIN_NEG = 10

SCORE_HEADER = ("patient_id", "arm", "partition", "pooling", "backbone",
                "score")
SCORE_ARMS = ("A", "A_restricted", "B", "C")
SCORE_FILE_SUFFIXES = (".csv.gz", ".bin", ".csv.gz.bin")

REQUIRED_METADATA_COLUMNS = ("patient_id", "img_id", "diagnostic", "biopsed")
EXTRA_METADATA_COLUMNS = ("region", "fitspatrick")
MALIGNANT = ("BCC", "SCC", "MEL")
EXPECTED_CLASS_COUNTS = {"ACK": 730, "BCC": 845, "MEL": 52, "NEV": 244,
                         "SCC": 192, "SEK": 235}
EXPECTED_REAL_COUNTS = {
    "n_images": 2298,
    "n_patients": 1373,
    "n_positive_patients": 643,
    "n_negative_patients": 730,
    "n_biopsied_images": 1342,
    "n_biopsied_patients": 783,
    "n_biopsied_positive_patients": 643,
    "n_biopsied_negative_patients": 140,
    "n_images_A_restricted": 1478,
}
EXPECTED_REAL_ARM_COUNTS = {"A": 1373, "A_restricted": 783, "B": 783,
                            "C": 783}
EXPECTED_REAL_SCORE_ROWS = 3722

FITZ_VALUES = {"I", "II", "III", "IV", "V", "VI"}
FITZ_NUMERIC_MAP = {"1": "I", "2": "II", "3": "III", "4": "IV", "5": "V",
                    "6": "VI"}
FITZ_ORDER = ["I", "II", "III", "IV", "V", "VI", "missing", "inconsistent"]

REGION_RULE = (
    "Patient-level region category = the single `region` value across all of "
    "the patient's metadata rows (images) if all are identical (stripped; "
    "empty -> 'missing'); if the values differ the patient's category is "
    "'mixed'. Region cells are evaluated at patient level. Collapse rule: "
    "within each arm's analysis cohort (Arm A: all 1,373 patients; Arm "
    "A-restricted: the 783 biopsied patients), every patient-level category "
    "(each anatomical region value, plus 'mixed' and 'missing' if present) is "
    "reported separately iff it has >= 10 positive and >= 10 negative patients "
    "in that arm; all remaining patients (categories below the threshold) are "
    "pooled into 'other'."
)
FITZ_RULE = (
    "Fitzpatrick patient-level mapping as fix1-t8: metadata column "
    "`fitspatrick`; roman I-VI case-insensitive or integral numeric 1-6 -> "
    "I-VI; blank/unparseable -> 'missing'; differing mapped values across a "
    "patient's rows -> 'inconsistent'. Fitzpatrick AUROCs are restricted to "
    "the biopsied cohort (783 patients). No collapse is applied to Fitzpatrick "
    "categories; a cell with no positive or no negative patient has AUROC null."
)
SUBGROUP_BOOT_RULE = (
    "Protocol bootstrap structure exactly as fix1 protocol_bootstrap(seed "
    "20261220, 5,000 draws): canonical full patient order = patient_id strings "
    "sorted ascending; one index vector per draw drawn by sequential "
    "rng.integers(0, n_full, size=n_full) calls from numpy.random.default_rng("
    "20261220); the same draw is applied to every p0-split-01..10 partition; "
    "Arm A cells use the drawn full-cohort patients in the cell; Arm "
    "A-restricted cells use the drawn patients that are biopsied (panel) and "
    "in the cell; the per-draw estimate is the mean over the 10 partitions of "
    "the cell AUROC (Mann-Whitney with ties = average ranks); draws lacking "
    "either class in the cell are dropped and counted; 95% percentile interval "
    "at 2.5/97.5 (numpy percentile, linear). Point estimate = mean over the 10 "
    "partitions of the unresampled cell AUROC."
)
NEG_TABLE_RULE = (
    "Negatives = negative patients (patient label 0). Removed = negative "
    "patient with no biopsied image; retained = negative patient with >= 1 "
    "biopsied image. Per patient, the Arm A score is the mean over "
    "p0-split-01..10 of the label-free per-patient max-pooling Arm A score "
    "from the fix1 score files; the cell mean is the arithmetic mean over the "
    "patients in that removed/retained group (null if n = 0). Region uses the "
    "patient-level region rule."
)

INNER_GROUP_RULE = (
    "Inner-CV folds grouped by duplicate component, keeping the engine's "
    "stratified inner assignment: connected components of the patient graph "
    "(patients sharing any duplicate group at threshold T are joined, the "
    "same components and the same component key = min patient_id in the "
    "component by Unicode code point as the fix1-t7 group-aware outer folds). "
    "For each outer fold's training patients, components with a single class "
    "are assigned whole to the inner fold with the fewest patients of that "
    "class so far, in ascending sha256('<inner_seed>:<component_key>') order "
    "(identical to rob_engine.assign_inner_folds when all components are "
    "singletons); mixed-class components are assigned whole, in the same hash "
    "order, to the inner fold with the fewest patients assigned so far "
    "(tie: lowest fold index). No duplicate component can span an inner fold."
)
GROUP_AWARE_OUTER_RULE = T9.GROUP_AWARE_FOLD_RULE

COLLAPSE_AUDIT_RULE = (
    "Same duplicate/collapse rule as fix1-t7: exact groups = equal file "
    "sha256; near pairs = 63-bit pHash Hamming <= T; collapse groups = "
    "connected components of the graph exact pairs union near pairs; per "
    "group keep one representative = lowest img_id in verbatim Unicode code "
    "point string order, drop the rest; patients left with no images are "
    "dropped; patient labels rebuilt any-positive from kept images. A label "
    "change is a remaining patient whose rebuilt label differs from the "
    "original cohort label; direction positive_to_negative (1->0) or "
    "negative_to_positive (0->1). Largest component = largest collapse group "
    "size at that threshold. Values are cross-checked against the fix1-t7 "
    "outputs."
)
T8_GROUP_RULE = (
    "T=8 cross-patient duplicate groups = collapse groups at pHash threshold "
    "T=8 (connected components of exact-pair union near-pair graph) that "
    "contain images from >= 2 distinct patient_ids. Group ids are assigned "
    "here by sorting groups by (min patient_id, min img_id) in string order: "
    "T8CP-01, T8CP-02, ... . Each group lists patient ids, image ids "
    "(img_id + patient_id) and Hamming distances for every unordered pair of "
    "images in the group; no images are included."
)

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
DEFAULT_OUT = MEDCV / "runs" / "paper0" / "p0-fix5c"
MODULE_REL = "scripts/paper0/p0-fix5c/p0_fix5c.py"
T9_REL = "scripts/paper0/rob/t9_dup_collapse.py"
ENGINE_REL = "scripts/paper0/rob/rob_engine.py"
TEST_REL = "scripts/paper0/p0-fix5c/test_p0_fix5c.py"
FIX1_T7_SUMMARY_REL = "runs/paper0/fix1-t7/out/dup_summary.json"
FIX1_T7_CELLS_REL = "runs/paper0/fix1-t7/out/cells"
SCORE_DIRS = {
    "dinov2ref": "runs/paper0/fix1-t3/scores",
    "clip": "runs/paper0/fix1-t4/scores",
    "convnext": "runs/paper0/fix1-t5/scores",
}
PROTO_BOOT_RELS = {
    "dinov2ref": "runs/paper0/fix1-t3/out/protocol_bootstrap__dinov2ref__max.json",
    "clip": "runs/paper0/fix1-t4/out/protocol_bootstrap__clip__max.json",
    "convnext": "runs/paper0/fix1-t5/out/protocol_bootstrap__convnext__max.json",
}
T9_EXPECTED_SHA256 = (
    "7879aab87213faa18fb76cb7d133d62566c11193c7d5447fb34c772b9bf0a193"
)
ENGINE_EXPECTED_SHA256 = (
    "ba69d8cdf5546273aa178cb8ce983d8e3d2afc24d2f5f4f00d8aecb24c9409de"
)

# VM caps / deadline (task budget: Kaggle CPU <= 1.5 h wall; expected <= 20 min).
CAP_TOTAL_S = 5400.0
WALL_DEADLINE_S = 3000.0
SESSION_TIMEOUT_S = 3600
DEFAULT_WORKERS = 4
MAX_PHASH_WORKERS = 4
MAX_LIST_LEN = 100

RESULT_NAME = "summary.json"
EVENTS_NAME = "events.jsonl"
MANIFEST_NAME = "manifest.json"
CELLS_DIRNAME = "dup_inner_grouped_cells"
SUBGROUPS_VM = "subgroups_vm.json"
DUP_VM = "dup_inner_grouped_vm.json"
COLLAPSE_VM = "collapse_audit_vm.json"
T8_VM = "t8_cross_patient_groups.json"

SYN_BOOT_DRAWS = 200

TOKEN_PATTERNS = dict(T9.TOKEN_PATTERNS)


class P0Error(Exception):
    """Fail-closed error carrying a short code and aggregate-only detail."""

    def __init__(self, code, detail=None):
        self.code = str(code)
        self.detail = detail or {}
        super().__init__("%s: %s" % (self.code, json.dumps(
            self.detail, sort_keys=True, default=str)[:400]))


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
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


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def redact(text):
    s = str(text)
    return re.sub(r"(hf_|KGAT_|sk-|ghp_)[A-Za-z0-9_\-]{6,}", "<redacted>", s)


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")
    os.replace(tmp, path)
    return sha256_file(path)


def append_event(events_path, rec):
    line = json.dumps(rec, sort_keys=True, default=str)
    with open(events_path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
    return line


def token_shape_scan_paths(paths):
    return T9.token_shape_scan_paths(paths)


# --------------------------------------------------------------------------- #
# Metadata parsing (extra region / fitspatrick columns) and patient tables
# --------------------------------------------------------------------------- #
def norm_fitz_raw(raw):
    """Map a raw fitspatrick cell to I..VI or 'missing' (fix1-t8 rule)."""
    s = str(raw).strip()
    if not s:
        return "missing"
    up = s.upper()
    if up in FITZ_VALUES:
        return up
    try:
        v = float(s)
    except (TypeError, ValueError):
        return "missing"
    if not math.isfinite(v) or v != int(v):
        return "missing"
    return FITZ_NUMERIC_MAP.get(str(int(v)), "missing")


def norm_region_raw(raw):
    s = str(raw).strip()
    return s if s else "missing"


def parse_metadata_full(csv_text):
    """Parse metadata.csv rows including region and fitspatrick."""
    if csv_text.startswith("\ufeff"):
        csv_text = csv_text[1:]
    reader = csv.reader(io.StringIO(csv_text))
    try:
        header = [h.strip() for h in next(reader)]
    except StopIteration:
        raise P0Error("metadata_empty", {})
    missing = [c for c in REQUIRED_METADATA_COLUMNS if c not in header]
    if missing:
        raise P0Error("metadata_columns_missing", {"missing": missing})
    idx = {c: header.index(c) for c in REQUIRED_METADATA_COLUMNS}
    idx_region = header.index("region") if "region" in header else None
    idx_fitz = header.index("fitspatrick") if "fitspatrick" in header else None
    records = []
    seen = set()
    class_counts = {}
    for row in reader:
        if not row or all(not str(x).strip() for x in row):
            continue
        if len(row) != len(header):
            raise P0Error("metadata_ragged_row", {})
        vals = {c: row[idx[c]].strip() for c in REQUIRED_METADATA_COLUMNS}
        if any(not vals[c] for c in REQUIRED_METADATA_COLUMNS):
            raise P0Error("metadata_missing_value", {})
        diag = vals["diagnostic"].upper()
        if diag not in EXPECTED_CLASS_COUNTS:
            raise P0Error("metadata_unknown_diagnostic", {"diagnostic": diag})
        bio_raw = vals["biopsed"].strip().lower()
        if bio_raw in E.TRUE_STRINGS:
            bio = 1
        elif bio_raw in E.FALSE_STRINGS:
            bio = 0
        else:
            raise P0Error("metadata_bad_biopsed", {})
        img_id = vals["img_id"]
        if img_id in seen:
            raise P0Error("metadata_duplicate_img_id", {})
        seen.add(img_id)
        label = 1 if diag in MALIGNANT else 0
        class_counts[diag] = class_counts.get(diag, 0) + 1
        region_raw = (row[idx_region].strip() if idx_region is not None
                      else "")
        fitz_raw = (row[idx_fitz].strip() if idx_fitz is not None else "")
        records.append({
            "img_id": img_id,
            "patient_id": vals["patient_id"],
            "diagnostic": diag,
            "label": int(label),
            "biopsied": int(bio),
            "region_raw": region_raw,
            "fitz_raw": fitz_raw,
        })
    if not records:
        raise P0Error("metadata_no_rows", {})
    plabel = {}
    bio_patients = set()
    for r in records:
        p = str(r["patient_id"])
        plabel[p] = max(plabel.get(p, 0), int(r["label"]))
        if int(r["biopsied"]) == 1:
            bio_patients.add(p)
    n_patients = len(plabel)
    n_pos = int(sum(plabel.values()))
    bio_pos = int(sum(int(plabel[p]) for p in bio_patients))
    panel_images = int(sum(1 for r in records
                           if str(r["patient_id"]) in bio_patients))
    summary = {
        "n_images": int(len(records)),
        "n_patients": int(n_patients),
        "n_positive_patients": int(n_pos),
        "n_negative_patients": int(n_patients - n_pos),
        "n_biopsied_images": int(sum(int(r["biopsied"]) for r in records)),
        "n_biopsied_patients": int(len(bio_patients)),
        "n_biopsied_positive_patients": int(bio_pos),
        "n_biopsied_negative_patients": int(len(bio_patients) - bio_pos),
        "n_images_A_restricted": int(panel_images),
        "class_counts": dict(class_counts),
    }
    return {"records": records, "summary": summary,
            "has_region_column": idx_region is not None,
            "has_fitz_column": idx_fitz is not None}


def verify_metadata_counts_real(summary):
    failures = []
    for k, want in EXPECTED_REAL_COUNTS.items():
        if int(summary.get(k, -1)) != int(want):
            failures.append(k)
    if dict(summary.get("class_counts", {})) != EXPECTED_CLASS_COUNTS:
        failures.append("class_counts")
    if failures:
        raise P0Error("metadata_real_count_mismatch",
                      {"failures": failures,
                       "observed": {k: summary.get(k) for k in failures}})
    E.verify_frozen_metadata({
        "n_images": summary["n_images"],
        "n_patients": summary["n_patients"],
        "n_positive_patients": summary["n_positive_patients"],
        "n_negative_patients": summary["n_negative_patients"],
        "n_biopsied_images": summary["n_biopsied_images"],
        "class_counts": summary["class_counts"],
    })
    return True


def patient_level_tables(records):
    """Patient-level labels, biopsied flag, region and Fitzpatrick."""
    by_patient = defaultdict(list)
    for r in records:
        by_patient[str(r["patient_id"])].append(r)
    patients = {}
    for p in sorted(by_patient):
        rows = by_patient[p]
        label = max(int(r["label"]) for r in rows)
        biopsied = 1 if any(int(r["biopsied"]) == 1 for r in rows) else 0
        reg_vals = {norm_region_raw(r["region_raw"]) for r in rows}
        if len(reg_vals) == 1:
            region = next(iter(reg_vals))
        else:
            region = "mixed"
        fitz_vals = {norm_fitz_raw(r["fitz_raw"]) for r in rows}
        if len(fitz_vals) == 1:
            fitz = next(iter(fitz_vals))
        else:
            fitz = "inconsistent"
        patients[p] = {
            "label": int(label),
            "biopsied": int(biopsied),
            "region": region,
            "fitz": fitz,
            "n_images": len(rows),
        }
    region_dist = Counter(v["region"] for v in patients.values())
    fitz_all = Counter(v["fitz"] for v in patients.values())
    fitz_bio = Counter(v["fitz"] for v in patients.values()
                       if v["biopsied"] == 1)
    return {
        "patients": patients,
        "region_distribution": {k: int(v) for k, v in sorted(
            region_dist.items())},
        "fitz_distribution_all": {k: int(v) for k, v in sorted(
            fitz_all.items())},
        "fitz_distribution_biopsied": {k: int(v) for k, v in sorted(
            fitz_bio.items())},
    }


# --------------------------------------------------------------------------- #
# Score files (label-free per-patient scores; fail-closed)
# --------------------------------------------------------------------------- #
def parse_score_file_bytes(raw, *, backbone, salt, pooling, full_ids,
                           restricted_ids, expected_arm_counts,
                           expected_rows):
    sha = sha256_bytes(raw)
    try:
        with gzip.open(io.BytesIO(raw), "rt", encoding="utf-8",
                       newline="") as fh:
            rd = csv.reader(fh)
            header = next(rd, None)
            if header is None:
                raise P0Error("score_file_empty", {})
            header = tuple(h.strip() for h in header)
            if header != SCORE_HEADER:
                raise P0Error("score_header_mismatch", {"header": list(header)})
            arm_maps = {arm: {} for arm in SCORE_ARMS}
            n_rows = 0
            for line_no, row in enumerate(rd, start=2):
                if len(row) == 0:
                    continue
                if len(row) != len(SCORE_HEADER):
                    raise P0Error("score_ragged_row", {"line": line_no})
                pid = row[0].strip()
                arm = row[1].strip()
                part = row[2].strip()
                pool = row[3].strip()
                bb = row[4].strip()
                score_s = row[5].strip()
                if not pid:
                    raise P0Error("score_missing_patient_key",
                                  {"line": line_no})
                if arm not in SCORE_ARMS:
                    raise P0Error("score_unknown_arm",
                                  {"line": line_no, "arm": arm})
                if part != salt or pool != pooling or bb != backbone:
                    raise P0Error("score_coordinate_mismatch",
                                  {"line": line_no})
                try:
                    val = float(score_s)
                except Exception:
                    raise P0Error("score_not_numeric", {"line": line_no})
                if not math.isfinite(val):
                    raise P0Error("score_nonfinite", {"line": line_no})
                if pid in arm_maps[arm]:
                    raise P0Error("score_duplicate_patient_in_arm",
                                  {"line": line_no, "arm": arm})
                arm_maps[arm][pid] = val
                n_rows += 1
    except P0Error:
        raise
    except Exception:
        raise P0Error("score_gzip_or_parse_error", {})
    if int(n_rows) != int(expected_rows):
        raise P0Error("score_row_count_mismatch",
                      {"expected": int(expected_rows), "observed": int(n_rows)})
    for arm in SCORE_ARMS:
        if len(arm_maps[arm]) != int(expected_arm_counts[arm]):
            raise P0Error("score_arm_count_mismatch",
                          {"arm": arm, "expected": int(expected_arm_counts[arm]),
                           "observed": len(arm_maps[arm])})
    if set(arm_maps["A"]) != set(full_ids):
        raise P0Error("score_A_patient_set_mismatch", {})
    for arm in ("A_restricted", "B", "C"):
        if set(arm_maps[arm]) != set(restricted_ids):
            raise P0Error("score_restricted_patient_set_mismatch", {"arm": arm})
    return {"arms": arm_maps, "sha256": sha, "bytes": len(raw),
            "n_rows": int(n_rows)}


def find_score_files(input_root, backbones=BACKBONES,
                     partitions=PARTITIONS, pooling=SUBGROUP_POOLING):
    root = Path(input_root)
    pat = re.compile(
        r"^(?P<bb>" + "|".join(re.escape(b) for b in backbones) + r")"
        r"__(?P<salt>" + "|".join(re.escape(s) for s in partitions) + r")"
        r"__(?P<pool>" + re.escape(str(pooling)) + r")"
        r"(?:\.csv\.gz|\.bin|\.csv\.gz\.bin)$")
    expected = {(b, s, pooling) for b in backbones for s in partitions}
    found = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        m = pat.match(p.name)
        if not m:
            continue
        key = (m.group("bb"), m.group("salt"), m.group("pool"))
        if key in found:
            raise P0Error("score_file_duplicate", {"name": p.name})
        found[key] = p
    missing = sorted("%s__%s__%s" % k for k in expected - set(found))
    if missing:
        raise P0Error("score_files_missing", {"missing": missing[:10],
                                              "n_missing": len(missing)})
    return found


def load_score_dataset(input_root, *, full_ids, restricted_ids,
                       expected_arm_counts, expected_rows, pins,
                       enforce_pins, backbones=BACKBONES,
                       partitions=PARTITIONS, pooling=SUBGROUP_POOLING):
    found = find_score_files(input_root, backbones=backbones,
                             partitions=partitions, pooling=pooling)
    parsed = {}
    files = []
    for key in sorted(found):
        bb, salt, pool = key
        p = found[key]
        raw = p.read_bytes()
        sha = sha256_bytes(raw)
        keyname = "%s__%s__%s" % (bb, salt, pool)
        if enforce_pins:
            if pins is None or keyname not in pins:
                raise P0Error("score_pin_missing", {"key": keyname})
            if sha != pins[keyname]:
                raise P0Error("score_sha256_mismatch",
                              {"key": keyname, "observed": sha,
                               "expected": pins[keyname]})
        rec = parse_score_file_bytes(
            raw, backbone=bb, salt=salt, pooling=pool, full_ids=full_ids,
            restricted_ids=restricted_ids,
            expected_arm_counts=expected_arm_counts,
            expected_rows=expected_rows)
        parsed[key] = {
            "arms": rec["arms"],
            "sha256": sha,
            "bytes": len(raw),
            "n_rows": rec["n_rows"],
            "dataset_file": p.name,
        }
        files.append({
            "key": keyname,
            "backbone": bb,
            "partition": salt,
            "pooling": pool,
            "dataset_file": p.name,
            "sha256": sha,
            "bytes": len(raw),
            "n_rows": rec["n_rows"],
        })
    return {"parsed": parsed, "files": files}


# --------------------------------------------------------------------------- #
# Item 1: protocol subgroups
# --------------------------------------------------------------------------- #
def compute_subgroup_analysis(records, tables, score_loaded, *,
                              meta_sha256, meta_bytes,
                              partitions=PARTITIONS, backbones=BACKBONES,
                              boot_seed=BOOT_SEED, boot_draws=BOOT_DRAWS,
                              alpha=BOOT_ALPHA, proto_expected=None,
                              enforce_counts=True):
    patients = tables["patients"]
    canon_full = sorted(patients)
    n_full = len(canon_full)
    pos_of = {p: i for i, p in enumerate(canon_full)}
    panel_mask = np.array([patients[p]["biopsied"] == 1 for p in canon_full],
                          dtype=bool)
    restricted_ids = {p for p in canon_full if patients[p]["biopsied"] == 1}
    labels = np.array([int(patients[p]["label"]) for p in canon_full],
                      dtype=np.int64)
    regions = [patients[p]["region"] for p in canon_full]
    fitzs = [patients[p]["fitz"] for p in canon_full]
    if enforce_counts:
        if n_full != T9.EXPECTED_N_PATIENTS:
            raise P0Error("n_full_mismatch", {"observed": n_full})
        if len(restricted_ids) != T9.EXPECTED_N_BIOPSIED_PATIENTS:
            raise P0Error("n_restricted_mismatch",
                          {"observed": len(restricted_ids)})
        n_p = int((labels == 1).sum())
        if n_p != T9.EXPECTED_N_POSITIVE_PATIENTS:
            raise P0Error("n_pos_mismatch", {"observed": n_p})

    # Score arrays over the canonical full order; AR is NaN outside the panel.
    A_scores = {}
    AR_scores = {}
    max_eq_diff = 0.0
    for bb in backbones:
        A_scores[bb] = {}
        AR_scores[bb] = {}
        for s in partitions:
            key = (bb, s, SUBGROUP_POOLING)
            if key not in score_loaded["parsed"]:
                raise P0Error("score_entry_missing", {"key": list(key)})
            arms = score_loaded["parsed"][key]["arms"]
            a_map = arms["A"]
            ar_map = arms["A_restricted"]
            a_arr = np.array([a_map[p] for p in canon_full], dtype=np.float64)
            ar_arr = np.full(n_full, np.nan, dtype=np.float64)
            for i, p in enumerate(canon_full):
                if p in restricted_ids:
                    ar_arr[i] = ar_map[p]
                    max_eq_diff = max(max_eq_diff, abs(a_arr[i] - ar_arr[i]))
            A_scores[bb][s] = a_arr
            AR_scores[bb][s] = ar_arr
    if max_eq_diff > 1e-12:
        raise P0Error("A_restricted_score_mismatch", {"max_abs_diff": max_eq_diff})

    # Protocol bootstrap draw counts (exactly the fix1 rng call sequence).
    rng = np.random.default_rng(int(boot_seed))
    counts_full = np.empty((int(boot_draws), n_full), dtype=np.int32)
    for d in range(int(boot_draws)):
        idx = rng.integers(0, n_full, size=n_full)
        counts_full[d] = np.bincount(idx, minlength=n_full).astype(np.int32)
    # Draw-sequence self-check on a stored sample.
    rng_chk = np.random.default_rng(int(boot_seed))
    n_sample = min(5, int(boot_draws))
    draws_explicit_match = True
    for d in range(n_sample):
        idx = rng_chk.integers(0, n_full, size=n_full)
        bc = np.bincount(idx, minlength=n_full).astype(np.int32)
        if not np.array_equal(bc, counts_full[d]):
            draws_explicit_match = False
    if not draws_explicit_match:
        raise P0Error("bootstrap_draw_sequence_mismatch", {})

    formula_diffs = []

    def _cell_auc(mask, scores_by_bb, bb):
        idx = np.flatnonzero(mask)
        y = labels[idx]
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        if n_pos == 0 or n_neg == 0:
            return {"n_pos": n_pos, "n_neg": n_neg,
                    "n_patients": int(idx.size), "auroc": None,
                    "per_partition": {s: None for s in partitions},
                    "auc_draw_parts": None, "valid": None,
                    "reason": "cell lacks a class"}
        cnt_cell = counts_full[:, idx].astype(np.float64)
        pos_idx_local = y == 1
        neg_idx_local = y == 0
        per_partition = {}
        auc_draw_parts = np.empty((len(partitions), int(boot_draws)),
                                  dtype=np.float64)
        valid_ref = None
        for pi, s in enumerate(partitions):
            arr = scores_by_bb[bb][s]
            sc = arr[idx]
            order = np.argsort(sc, kind="mergesort")
            sc_sorted = sc[order]
            cnt_sorted = cnt_cell[:, order]
            y_sorted = y[order]
            pos_cnt = cnt_sorted * (y_sorted == 1)[None, :]
            neg_cnt = cnt_sorted * (y_sorted == 0)[None, :]
            new_group = np.empty(sc_sorted.size, dtype=bool)
            new_group[0] = True
            new_group[1:] = sc_sorted[1:] != sc_sorted[:-1]
            starts = np.flatnonzero(new_group)
            P_g = np.add.reduceat(pos_cnt, starts, axis=1)
            N_g = np.add.reduceat(neg_cnt, starts, axis=1)
            cum_before = np.cumsum(N_g, axis=1) - N_g
            num = (P_g * (cum_before + 0.5 * N_g)).sum(axis=1)
            nP_d = pos_cnt.sum(axis=1)
            nN_d = neg_cnt.sum(axis=1)
            valid = (nP_d > 0) & (nN_d > 0)
            valid_ref = valid
            auc_d = np.full(int(boot_draws), np.nan, dtype=np.float64)
            auc_d[valid] = num[valid] / (nP_d[valid] * nN_d[valid])
            auc_draw_parts[pi] = auc_d
            point = float(E.auroc(y, sc))
            sp = sc[pos_idx_local]
            sn = sc[neg_idx_local]
            C = (sp[:, None] > sn[None, :]).astype(np.float64)
            C += 0.5 * (sp[:, None] == sn[None, :])
            f_point = float(C.sum() / float(n_pos * n_neg))
            formula_diffs.append(abs(point - f_point))
            per_partition[s] = point
        valid = valid_ref
        return {"n_pos": n_pos, "n_neg": n_neg, "n_patients": int(idx.size),
                "auroc": float(np.mean([per_partition[s]
                                        for s in partitions])),
                "per_partition": per_partition,
                "auc_draw_parts": auc_draw_parts, "valid": valid}

    def _block(mask, scores_by_bb):
        out = {"by_backbone": {}}
        first = None
        for bb in backbones:
            r = _cell_auc(mask, scores_by_bb, bb)
            if first is None:
                out["n_pos"] = r["n_pos"]
                out["n_neg"] = r["n_neg"]
                out["n_patients"] = r["n_patients"]
                first = r
            bb_entry = {
                "auroc": r["auroc"],
                "per_partition": r["per_partition"],
            }
            if r["auc_draw_parts"] is None:
                bb_entry.update({"ci": None, "n_used": 0,
                                 "n_dropped": int(boot_draws),
                                 "reason": r.get("reason")})
            else:
                mean_draws = np.mean(r["auc_draw_parts"], axis=0)
                vals = mean_draws[r["valid"]]
                if vals.size:
                    ci = [float(np.percentile(vals, 100.0 * alpha / 2.0)),
                          float(np.percentile(vals,
                                              100.0 * (1.0 - alpha / 2.0)))]
                else:
                    ci = None
                bb_entry.update({"ci": ci, "n_used": int(vals.size),
                                 "n_dropped": int(int(boot_draws) - vals.size)})
            out["by_backbone"][bb] = bb_entry
        return out

    def _region_cells(arm_mask):
        vals = sorted(set(regions[i] for i in range(n_full) if arm_mask[i]))
        stats = {}
        for r in vals:
            m = arm_mask & np.array([x == r for x in regions], dtype=bool)
            stats[r] = {"n_pos": int(((labels == 1) & m).sum()),
                        "n_neg": int(((labels == 0) & m).sum())}
        kept = [r for r in vals
                if stats[r]["n_pos"] >= REGION_MIN_POS
                and stats[r]["n_neg"] >= REGION_MIN_NEG]
        collapsed = [r for r in vals if r not in kept]
        masks = {}
        kept_union = np.zeros(n_full, dtype=bool)
        for r in kept:
            m = arm_mask & np.array([x == r for x in regions], dtype=bool)
            masks[r] = m
            kept_union |= m
        masks["other"] = arm_mask & ~kept_union
        return {"kept_regions": kept, "collapsed_regions": collapsed,
                "region_counts": stats, "masks": masks}

    arm_masks = {"A": np.ones(n_full, dtype=bool),
                 "A_restricted": panel_mask}
    arm_scores = {"A": A_scores, "A_restricted": AR_scores}
    region_tables = {}
    for arm_name in ("A", "A_restricted"):
        rc = _region_cells(arm_masks[arm_name])
        cells = {}
        for name in rc["kept_regions"] + ["other"]:
            cells[name] = _block(rc["masks"][name], arm_scores[arm_name])
        region_tables[arm_name] = {
            "kept_regions": rc["kept_regions"],
            "collapsed_regions": rc["collapsed_regions"],
            "region_counts_in_arm": rc["region_counts"],
            "cells": cells,
        }

    # Fitzpatrick within the biopsied cohort only (783 patients).
    fitz_present = [c for c in FITZ_ORDER
                    if any(panel_mask[i] and fitzs[i] == c
                           for i in range(n_full))]
    fitz_tables = {}
    for arm_name, sb in (("A_restricted", AR_scores),
                         ("A_biopsied_cohort", A_scores)):
        cells = {}
        for cat in FITZ_ORDER:
            m = panel_mask & np.array([x == cat for x in fitzs], dtype=bool)
            cells[cat] = _block(m, sb)
        fitz_tables[arm_name] = {"cells": cells}
    fitz_equal = True
    fitz_max_diff = 0.0
    for cat in FITZ_ORDER:
        for bb in backbones:
            a = fitz_tables["A_restricted"]["cells"][cat]["by_backbone"][bb]
            b = fitz_tables["A_biopsied_cohort"]["cells"][cat][
                "by_backbone"][bb]
            for fld in ("auroc",):
                va, vb = a.get(fld), b.get(fld)
                if (va is None) != (vb is None):
                    fitz_equal = False
                elif va is not None:
                    fitz_max_diff = max(fitz_max_diff, abs(va - vb))
                    fitz_equal = fitz_equal and abs(va - vb) <= 1e-12
            ca, cb = a.get("ci"), b.get("ci")
            if (ca is None) != (cb is None):
                fitz_equal = False
            elif ca is not None:
                for x, y in zip(ca, cb):
                    fitz_max_diff = max(fitz_max_diff, abs(x - y))
                    fitz_equal = fitz_equal and abs(x - y) <= 1e-12

    # Protocol bootstrap regression check (delta_select max pooling vs fix1).
    proto_check = None
    if proto_expected is not None:
        proto_check = {}
        for bb in backbones:
            blk_a = _cell_auc(arm_masks["A"], A_scores, bb)
            blk_ar = _cell_auc(arm_masks["A_restricted"], AR_scores, bb)
            point = float(blk_a["auroc"] - blk_ar["auroc"])
            valid = blk_a["valid"] & blk_ar["valid"]
            dsel_parts = blk_a["auc_draw_parts"] - blk_ar["auc_draw_parts"]
            dsel_draws = np.mean(dsel_parts, axis=0)
            vals = dsel_draws[valid]
            ci = ([float(np.percentile(vals, 100.0 * alpha / 2.0)),
                   float(np.percentile(vals, 100.0 * (1.0 - alpha / 2.0)))]
                  if vals.size else None)
            exp = proto_expected.get(bb) or {}
            diffs = {
                "point": (abs(point - float(exp["point"]))
                          if exp.get("point") is not None else None),
                "ci_lo": (abs(ci[0] - float(exp["ci"][0]))
                          if ci and exp.get("ci") else None),
                "ci_hi": (abs(ci[1] - float(exp["ci"][1]))
                          if ci and exp.get("ci") else None),
            }
            ok = (exp and exp.get("point") is not None and ci is not None
                  and diffs["point"] <= 1e-9 and diffs["ci_lo"] <= 1e-9
                  and diffs["ci_hi"] <= 1e-9
                  and int(vals.size) == int(exp.get("n_used", -1))
                  and int(int(boot_draws) - vals.size)
                  == int(exp.get("n_dropped", -1)))
            proto_check[bb] = {
                "point": point, "ci": ci, "n_used": int(vals.size),
                "n_dropped": int(int(boot_draws) - vals.size),
                "expected": exp, "abs_diffs": diffs, "ok": bool(ok),
            }

    # Per-region removed vs retained negatives (mean Arm A score).
    neg_patients = [p for p in canon_full if int(patients[p]["label"]) == 0]
    removed = [p for p in neg_patients if patients[p]["biopsied"] == 0]
    retained = [p for p in neg_patients if patients[p]["biopsied"] == 1]
    patient_mean = {
        bb: {p: float(np.mean([A_scores[bb][s][pos_of[p]]
                               for s in partitions]))
             for p in canon_full}
        for bb in backbones
    }

    def _neg_row(rem_p, ret_p):
        row = {"n_removed": len(rem_p), "n_retained": len(ret_p),
               "mean_arm_A_score": {}}
        for bb in backbones:
            row["mean_arm_A_score"][bb] = {
                "removed": (float(np.mean([patient_mean[bb][p]
                                           for p in rem_p]))
                            if rem_p else None),
                "retained": (float(np.mean([patient_mean[bb][p]
                                            for p in ret_p]))
                             if ret_p else None),
            }
        return row

    region_cats = sorted(set(regions))
    neg_table = {}
    for r in region_cats:
        neg_table[r] = _neg_row(
            [p for p in removed if patients[p]["region"] == r],
            [p for p in retained if patients[p]["region"] == r])
    neg_table["all"] = _neg_row(removed, retained)

    formula_max = max(formula_diffs) if formula_diffs else 0.0
    checks = {
        "formula_max_abs_diff": float(formula_max),
        "formula_ok": bool(formula_max <= 1e-12),
        "A_vs_A_restricted_scores_max_abs_diff": float(max_eq_diff),
        "A_vs_A_restricted_scores_ok": bool(max_eq_diff <= 1e-12),
        "fitz_arm_equivalence_ok": bool(fitz_equal),
        "fitz_arm_equivalence_max_abs_diff": float(fitz_max_diff),
        "bootstrap_draw_sequence_ok": bool(draws_explicit_match),
        "n_full": int(n_full),
        "n_restricted": int(len(restricted_ids)),
        "n_boot_draws": int(boot_draws),
        "boot_seed": int(boot_seed),
        "alpha": float(alpha),
        "protocol_bootstrap_regression_ok": (None if proto_check is None
                                             else all(v["ok"] for v in
                                                      proto_check.values())),
    }
    if proto_check is not None and not checks["protocol_bootstrap_regression_ok"]:
        raise P0Error("protocol_bootstrap_regression_failed",
                      {bb: v["abs_diffs"] for bb, v in proto_check.items()})

    return {
        "post_protocol_header": POST_HEADER,
        "banner": BANNER,
        "task": TASK_ID,
        "status": "OK",
        "settings": {
            "backbones": list(backbones),
            "pooling": SUBGROUP_POOLING,
            "partitions": list(partitions),
            "point_definition": ("mean over the 10 p0-split partitions of the "
                                 "unresampled patient-level AUROC of the cell"),
            "region_min_pos": REGION_MIN_POS,
            "region_min_neg": REGION_MIN_NEG,
            "fitz_cohort": "biopsied cohort only (783 patients)",
            "bootstrap_draws": int(boot_draws),
            "bootstrap_seed": int(boot_seed),
            "alpha": float(alpha),
        },
        "rules": {
            "patient_region_and_collapse": REGION_RULE,
            "fitzpatrick": FITZ_RULE,
            "bootstrap": SUBGROUP_BOOT_RULE,
            "negative_composition": NEG_TABLE_RULE,
        },
        "cohort": {
            "summary": dict(score_loaded.get("cohort_summary", {})),
            "region_distribution": tables["region_distribution"],
            "fitz_distribution_all": tables["fitz_distribution_all"],
            "fitz_distribution_biopsied":
                tables["fitz_distribution_biopsied"],
            "n_boot_draws": int(boot_draws),
            "boot_seed": int(boot_seed),
            "alpha": float(alpha),
        },
        "tables": {
            "region_auroc": region_tables,
            "fitzpatrick_auroc_biopsied_cohort": {
                "arms": fitz_tables,
                "arm_A_biopsied_cohort_equals_A_restricted": bool(fitz_equal),
                "max_abs_diff": float(fitz_max_diff),
                "categories_in_order": list(FITZ_ORDER),
                "categories_with_patients": fitz_present,
                "zero_count_categories": [c for c in FITZ_ORDER
                                          if c not in fitz_present],
            },
            "region_negative_composition": {
                "regions": neg_table,
                "region_rule_kept_arm_A": region_tables["A"]["kept_regions"],
                "region_rule_collapsed_arm_A":
                    region_tables["A"]["collapsed_regions"],
            },
        },
        "protocol_bootstrap_regression_check": proto_check,
        "checks": checks,
        "sources": {
            "metadata": {"dataset": "p0author/wed4-b3-pad20-mirror",
                         "dataset_file": "metadata.csv",
                         "sha256": meta_sha256, "bytes": int(meta_bytes)},
            "score_files": copy.deepcopy(score_loaded["files"]),
            "score_dataset": SCORES_DATASET_REF,
        },
        "formula_max_abs_diff": float(formula_max),
    }


# --------------------------------------------------------------------------- #
# Item 2: duplicate group-aware rerun with grouped inner CV folds
# --------------------------------------------------------------------------- #
def component_map_from_groups(records, groups, salt=SALT,
                              n_folds=E.N_FOLDS):
    """Duplicate-group connected components (patient graph) and outer folds."""
    pids = [str(r["patient_id"]) for r in records]
    uniq = sorted(set(pids))
    parent = {p: p for p in uniq}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    for g in groups:
        pats = sorted({pids[int(i)] for i in g})
        if len(pats) > 1:
            for p in pats[1:]:
                union(pats[0], p)
    comps = defaultdict(list)
    for p in uniq:
        comps[find(p)].append(p)
    comp_map = {}
    components = {}
    for comp in comps.values():
        cs = sorted(comp)
        key = cs[0]
        components[key] = cs
        for p in cs:
            comp_map[p] = key
    folds = {p: int(E.fold_of_patient(comp_map[p], salt, n_folds))
             for p in uniq}
    for g in groups:
        keys = {comp_map[pids[int(i)]] for i in g}
        if len(keys) > 1:
            raise P0Error("duplicate_group_spans_components", {})
    pat_folds = defaultdict(set)
    for p in uniq:
        pat_folds[p].add(folds[p])
    if any(len(v) > 1 for v in pat_folds.values()):
        raise P0Error("patient_crosses_outer_folds", {})
    return {"comp_map": comp_map, "components": components,
            "folds": folds, "n_components": len(components)}


def make_grouped_inner_assigner(comp_map, orig_inner, diag):
    """Stratified inner fold assignment over duplicate components."""

    def assign(patient_ids, patient_labels, n_folds=E.INNER_FOLDS,
               seed=E.INNER_SEED):
        labels = {}
        for pid, lab in zip(patient_ids, patient_labels):
            pid = str(pid)
            lab = int(lab)
            if pid in labels and labels[pid] != lab:
                raise E.EvalError("patient_label_inconsistent", {})
            labels[pid] = lab
        if int(n_folds) < 2:
            raise E.EvalError("n_folds_invalid",
                              {"n_folds": int(n_folds)})
        uniq = sorted(labels)
        if len(uniq) < int(n_folds):
            raise E.EvalError("too_few_patients",
                              {"n_patients": len(uniq),
                               "n_folds": int(n_folds)})
        orig_out = orig_inner(patient_ids, patient_labels, n_folds, seed)
        k = int(n_folds)
        comp_members = defaultdict(list)
        for p in uniq:
            key = str(comp_map.get(p, p))
            comp_members[key].append(p)
        pure = defaultdict(list)
        mixed = []
        for key in comp_members:
            members = sorted(comp_members[key])
            labs = {labels[p] for p in members}
            if len(labs) == 1:
                pure[next(iter(labs))].append((key, members, key))
            else:
                mixed.append((key, members))
        out = {}
        for cls in sorted(pure):
            group = sorted(
                pure[cls],
                key=lambda x: hashlib.sha256(
                    ("%s:%s" % (seed, x[2])).encode("utf-8")).hexdigest())
            counts = [0] * k
            for _k, members, _hkey in group:
                f = int(np.argmin(counts))
                for p in members:
                    out[p] = f
                counts[f] += len(members)
        if mixed:
            total_counts = [0] * k
            for p, f in out.items():
                total_counts[int(f)] += 1
            mixed_sorted = sorted(
                mixed,
                key=lambda x: hashlib.sha256(
                    ("%s:%s" % (seed, x[0])).encode("utf-8")).hexdigest())
            for _key, members in mixed_sorted:
                f = int(np.argmin(total_counts))
                for p in members:
                    out[p] = f
                total_counts[f] += len(members)
        if set(out) != set(uniq):
            raise E.EvalError("inner_assign_incomplete", {})
        spanning = 0
        n_multi = 0
        n_mixed_present = 0
        for key, members in comp_members.items():
            fset = {int(out[p]) for p in members}
            if len(members) > 1:
                n_multi += 1
                if len({labels[p] for p in members}) > 1:
                    n_mixed_present += 1
            if len(fset) > 1:
                spanning += 1
        if spanning:
            raise E.EvalError("inner_component_cross_fold",
                              {"n_spanning": spanning})
        orig_split = 0
        n_changed = 0
        for key, members in comp_members.items():
            of = {int(orig_out[p]) for p in members}
            if len(members) > 1 and len(of) > 1:
                orig_split += 1
        for p in uniq:
            if int(out[p]) != int(orig_out[p]):
                n_changed += 1
        fold_sizes = [0] * k
        fold_pos = [0] * k
        fold_neg = [0] * k
        for p in uniq:
            f = int(out[p])
            fold_sizes[f] += 1
            if labels[p] == 1:
                fold_pos[f] += 1
            else:
                fold_neg[f] += 1
        diag.append({
            "call_index": len(diag),
            "n_folds": k,
            "inner_seed": int(seed),
            "n_unique_patients": len(uniq),
            "n_components": len(comp_members),
            "n_multi_patient_components": int(n_multi),
            "n_mixed_label_components": int(n_mixed_present),
            "n_components_spanning_inner_folds_grouped": int(spanning),
            "n_components_split_by_ungrouped_assigner": int(orig_split),
            "n_patients_inner_fold_changed_vs_ungrouped": int(n_changed),
            "fold_sizes": fold_sizes,
            "fold_pos": fold_pos,
            "fold_neg": fold_neg,
        })
        return out

    return assign


def run_config_with_grouped_folds(features, records, *, folds_map, comp_map,
                                  salt=SALT, **kwargs):
    """Call fixed E.run_config with grouped outer AND grouped inner folds."""
    pids_in = {str(r["patient_id"]) for r in records}
    missing = sorted(p for p in pids_in if p not in folds_map)
    if missing:
        raise P0Error("fold_map_missing", {"n_missing": len(missing)})
    orig_fold = E.fold_of_patient
    orig_inner = E.assign_inner_folds
    diag = []

    def patched_fold(patient_id, salt2=salt, n_folds=E.N_FOLDS):
        pid = str(patient_id)
        if int(n_folds) == int(E.N_FOLDS) and pid in folds_map:
            return int(folds_map[pid])
        return orig_fold(patient_id, salt2, n_folds)

    grouped_inner = make_grouped_inner_assigner(comp_map, orig_inner, diag)
    E.fold_of_patient = patched_fold
    E.assign_inner_folds = grouped_inner
    try:
        res = E.run_config(features, records, salt=salt, **kwargs)
    finally:
        E.fold_of_patient = orig_fold
        E.assign_inner_folds = orig_inner
    return res, diag


def _clean_arm_entry(a):
    sut = a.get("sensitivity_at_spec_0_90") or {}
    return {
        "auroc": a.get("auroc"),
        "ci": None,
        "reason": CI_REASON,
        "n_positive_patients": a.get("n_positive_patients"),
        "n_negative_patients": a.get("n_negative_patients"),
        "n_patients": a.get("n_patients"),
        "n_images": a.get("n_images"),
        "auprc": a.get("auprc"),
        "sensitivity": sut.get("sensitivity"),
        "achieved_specificity": sut.get("achieved_specificity"),
        "threshold_by_fold": sut.get("threshold_by_fold"),
        "lambda_by_fold": [float(e["lambda"])
                           for e in a.get("lambda_by_fold", [])],
        "edge_lambda_warnings": int(a.get("edge_lambda_warnings", 0)),
        "calibration": a.get("calibration"),
    }


def cell_id_of_innergrouped(backbone, threshold, pooling):
    return "group_aware_innergrouped__%s__t%d__%s" % (
        str(backbone), int(threshold), str(pooling))


def enumerate_innergrouped_cells(backbones=BACKBONES,
                                 thresholds=DUP_THRESHOLDS,
                                 poolings=POOLINGS):
    out = []
    for threshold in thresholds:
        for backbone in backbones:
            for pooling in poolings:
                out.append({
                    "cell_id": cell_id_of_innergrouped(backbone, threshold,
                                                       pooling),
                    "analysis": "group_aware_innergrouped",
                    "backbone": str(backbone),
                    "threshold": int(threshold),
                    "pooling": str(pooling),
                    "salt": SALT,
                })
    return out


def run_duplicate_inner_grouped(records, features_by_backbone,
                                feat_info_by_backbone, comp_by_threshold,
                                cells_dir, *, gate_info, kernel_slug,
                                kernel_version, kernel_title, meta_sha256,
                                workers=DEFAULT_WORKERS, deadline_ts=None,
                                max_iter=E.MAX_ITER, resume=True):
    cells = enumerate_innergrouped_cells()
    cells_dir = Path(cells_dir)
    cells_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    n_skipped = 0
    n_computed = 0
    for cell in cells:
        cid = cell["cell_id"]
        cpath = cells_dir / (cid + ".json")
        if resume and cpath.is_file():
            try:
                existing = json.loads(cpath.read_text(encoding="utf-8"))
                if (existing.get("status") == "OK"
                        and existing.get("cell_id") == cid
                        and all(bool(v) for v in
                                (existing.get("checks") or {}).values())):
                    entries.append(existing)
                    n_skipped += 1
                    continue
            except (OSError, ValueError):
                pass
        if deadline_ts is not None and time.time() >= float(deadline_ts):
            raise P0Error("wall_deadline_reached",
                          {"cell_id": cid, "n_computed": n_computed,
                           "n_skipped": n_skipped})
        t_cell = time.time()
        thr = int(cell["threshold"])
        backbone = cell["backbone"]
        pooling = cell["pooling"]
        comp = comp_by_threshold[thr]
        features = features_by_backbone[backbone]
        feat_info = feat_info_by_backbone[backbone]
        engaged = {}

        def eng_progress(event, _cid=cid, **kw):
            engaged.setdefault("events", []).append(
                {"event": str(event), "cell_id": _cid})

        base_kwargs = dict(
            backbone=backbone, pooling=pooling,
            metadata_sha256=meta_sha256,
            features_sha256=feat_info["file_sha256"],
            protocol_sha256=gate_info["protocol_sha256"],
            freeze_sha256=gate_info["freeze_sha256"],
            n_boot=1, seed=E.PROTOCOL_BOOT_SEED, alpha=E.ALPHA,
            workers=int(workers), deadline_ts=deadline_ts,
            progress=eng_progress, enforce_pins=False,
            expected_dim=int(features.shape[1]),
            private_scores_path=None, score_path=None,
            per_config_bootstrap=False, task_id=TASK_ID,
            max_iter=int(max_iter),
        )
        t_eng = time.time()
        engine_res, inner_diag = run_config_with_grouped_folds(
            features, records, folds_map=comp["folds"],
            comp_map=comp["comp_map"], salt=SALT, **base_kwargs)
        engine_elapsed = round(float(time.time() - t_eng), 2)
        manual_arms = T9.recount_arms(records)
        arm_recount_match = bool(manual_arms == engine_res["arm_counts"])
        engine_counts_match = T9.engine_counts_consistent(engine_res,
                                                          manual_arms)
        ed = engine_res.get("data", {}) or {}
        stats = comp["stats"]
        fold_counts_match = bool(
            [int(x) for x in ed.get("fold_sizes", [])]
            == [int(x) for x in stats["fold_sizes_images"]]
            and [int(x) for x in ed.get("fold_sizes_biopsied", [])]
            == [int(x) for x in stats["fold_sizes_biopsied_images"]]
            and int(ed.get("patients_crossing_outer_folds", -1)) == 0)
        inner_ok = bool(
            len(inner_diag) > 0
            and all(d["n_components_spanning_inner_folds_grouped"] == 0
                    for d in inner_diag))
        arms_clean = {arm: _clean_arm_entry(engine_res["arms"][arm])
                      for arm in ("A", "B", "C", "A_restricted")}
        aA = float(arms_clean["A"]["auroc"])
        aB = float(arms_clean["B"]["auroc"])
        aC = float(arms_clean["C"]["auroc"])
        aAR = float(arms_clean["A_restricted"]["auroc"])
        prim = float(engine_res["primary_delta_select"]["point"])
        dimg = float(engine_res["secondary_deltas"]["delta_images"]["point"])
        dtrn = float(engine_res["secondary_deltas"]["delta_train"]["point"])
        decomp = copy.deepcopy(
            engine_res["secondary_deltas"]["decomposition"])
        checks = {
            "arm_recount_match": bool(arm_recount_match),
            "engine_counts_match": bool(engine_counts_match),
            "fold_counts_match": bool(fold_counts_match),
            "primary_point_identity": bool(
                abs(prim - (aA - aAR)) <= 1e-12),
            "delta_images_point_identity": bool(
                abs(dimg - (aAR - aB)) <= 1e-12),
            "delta_train_point_identity": bool(
                abs(dtrn - (aB - aC)) <= 1e-12),
            "decomposition_within_tolerance": bool(
                decomp.get("within_tolerance") is True),
            "sensitivity_rule_90": bool(all(
                float((arms_clean[arm].get("sensitivity") is not None))
                == 1.0 for arm in ("A", "B", "C", "A_restricted"))),
            "all_arm_ci_null": bool(all(
                arms_clean[arm].get("ci") is None
                for arm in ("A", "B", "C", "A_restricted"))),
            "inner_cv_grouped_no_component_spans_folds": bool(inner_ok),
            "inner_cv_calls_present": bool(len(inner_diag) > 0),
        }
        if not all(bool(v) for v in checks.values()):
            raise P0Error("cell_check_failed",
                          {"cell_id": cid,
                           "failed": sorted(k for k, v in checks.items()
                                            if not v)})
        inner_summary = {
            "rule": INNER_GROUP_RULE,
            "n_calls": len(inner_diag),
            "n_components_checked_total": int(sum(
                d["n_components"] for d in inner_diag)),
            "n_multi_patient_components_checked_total": int(sum(
                d["n_multi_patient_components"] for d in inner_diag)),
            "n_mixed_label_components_checked_total": int(sum(
                d["n_mixed_label_components"] for d in inner_diag)),
            "n_components_spanning_inner_folds_grouped": int(sum(
                d["n_components_spanning_inner_folds_grouped"]
                for d in inner_diag)),
            "n_components_split_by_ungrouped_assigner": int(sum(
                d["n_components_split_by_ungrouped_assigner"]
                for d in inner_diag)),
            "n_patients_inner_fold_changed_vs_ungrouped": int(sum(
                d["n_patients_inner_fold_changed_vs_ungrouped"]
                for d in inner_diag)),
            "per_call": copy.deepcopy(inner_diag),
        }
        entry = {
            "post_protocol_header": POST_HEADER,
            "banner": BANNER,
            "task": TASK_ID,
            "status": "OK",
            "platform": "kaggle_cpu",
            "accelerator": "CPU",
            "kernel_slug": kernel_slug,
            "kernel_title": kernel_title,
            "kernel_version": kernel_version,
            "protocol_sha256": gate_info["protocol_sha256"],
            "freeze_sha256": gate_info["freeze_sha256"],
            "salt": SALT,
            "analysis": "group_aware_innergrouped",
            "cell_id": cid,
            "backbone": backbone,
            "threshold": thr,
            "pooling": pooling,
            "ci": None,
            "reason": CI_REASON,
            "arms": arms_clean,
            "primary_delta_select": {"point": prim, "ci": None,
                                     "reason": CI_REASON},
            "secondary_deltas": {
                "delta_images": {"point": dimg, "ci": None,
                                 "reason": CI_REASON},
                "delta_train": {"point": dtrn, "ci": None,
                                "reason": CI_REASON},
                "decomposition": decomp,
            },
            "mechanism": copy.deepcopy(engine_res.get("mechanism")),
            "arm_counts": copy.deepcopy(engine_res["arm_counts"]),
            "outer_fold_stats": copy.deepcopy(stats),
            "outer_group_aware_fold_rule": GROUP_AWARE_OUTER_RULE,
            "inner_grouped_cv": inner_summary,
            "features": copy.deepcopy(feat_info),
            "checks": checks,
            "engine_elapsed_s": engine_elapsed,
            "elapsed_s": round(float(time.time() - t_cell), 2),
            "started_utc": utc_now(),
        }
        sha = write_json_atomic(cpath, entry)
        entry["_json_sha256"] = sha
        entries.append(entry)
        n_computed += 1

    summary = {
        "post_protocol_header": POST_HEADER,
        "banner": BANNER,
        "task": TASK_ID,
        "status": "OK",
        "n_cells_expected": len(cells),
        "n_cells_complete": len(entries),
        "n_computed": n_computed,
        "n_skipped": n_skipped,
        "salt": SALT,
        "thresholds": list(DUP_THRESHOLDS),
        "backbones": list(BACKBONES),
        "poolings": list(POOLINGS),
        "outer_group_aware_fold_rule": GROUP_AWARE_OUTER_RULE,
        "inner_grouped_cv_rule": INNER_GROUP_RULE,
        "component_stats": {
            str(thr): copy.deepcopy(comp_by_threshold[thr]["stats"])
            for thr in DUP_THRESHOLDS
        },
        "cells": [
            {
                "cell_id": e["cell_id"],
                "backbone": e["backbone"],
                "threshold": e["threshold"],
                "pooling": e["pooling"],
                "json_sha256": e.get("_json_sha256")
                or sha256_file(cells_dir / (e["cell_id"] + ".json")),
                "arm_auroc": {arm: e["arms"][arm]["auroc"]
                              for arm in ("A", "B", "C", "A_restricted")},
                "delta_select": e["primary_delta_select"]["point"],
                "delta_images": e["secondary_deltas"]["delta_images"]["point"],
                "delta_train": e["secondary_deltas"]["delta_train"]["point"],
                "lambdas_A": e["arms"]["A"]["lambda_by_fold"],
                "lambdas_C": e["arms"]["C"]["lambda_by_fold"],
                "sensitivity_A": e["arms"]["A"]["sensitivity"],
                "specificity_A": e["arms"]["A"]["achieved_specificity"],
                "inner_grouped_cv_summary": {
                    k: v for k, v in e["inner_grouped_cv"].items()
                    if k != "per_call"},
            }
            for e in entries
        ],
        "all_cells_ok": bool(all(
            e.get("status") == "OK"
            and all(bool(v) for v in (e.get("checks") or {}).values())
            for e in entries)),
        "all_pulled_ci_null": True,
        "reason_ci": CI_REASON,
    }
    if not summary["all_cells_ok"]:
        raise P0Error("duplicate_cells_failed", {})
    return summary


# --------------------------------------------------------------------------- #
# Item 3: collapse audit and T=8 cross-patient group listing
# --------------------------------------------------------------------------- #
def collapse_audit(records, shas, phashes, exact_groups, threshold_pairs,
                   thresholds=ALL_THRESHOLDS):
    n = len(records)
    all_rows = list(range(n))
    by_threshold = {}
    checks = {}
    for thr in thresholds:
        thr = int(thr)
        pairs_t = threshold_pairs[thr]
        plan = T9.compute_collapse(
            records, shas, phashes, near_pair_list=pairs_t,
            exact_groups_list=exact_groups, representative_rule="min_img_id")
        before_lab = T9.patient_labels_of(records, all_rows)
        after_lab = T9.patient_labels_of(records, plan["kept_rows"])
        changed = []
        n_pos_to_neg = 0
        n_neg_to_pos = 0
        for p in sorted(after_lab):
            b = int(before_lab.get(p, 0))
            a = int(after_lab[p])
            if a != b:
                direction = ("positive_to_negative" if (b == 1 and a == 0)
                             else "negative_to_positive")
                if direction == "positive_to_negative":
                    n_pos_to_neg += 1
                else:
                    n_neg_to_pos += 1
                changed.append({"patient_id": p, "label_pre": b,
                                "label_post": a, "direction": direction})
        sizes = [len(g) for g in plan["collapse_groups"]]
        largest = int(max(sizes)) if sizes else 0
        size_dist = Counter(sizes)
        cc = plan["counts"]
        # Consistency against the fix1-t7 collapse counts computed here.
        ok_pos_neg = bool(
            int(cc["n_patient_label_changes_positive_to_negative"])
            == n_pos_to_neg)
        ok_total = bool(
            int(cc["n_patient_label_changes_vs_original_cohort"])
            == len(changed))
        ok_dir_sum = bool(len(changed) == n_pos_to_neg + n_neg_to_pos)
        ok_count = bool(
            int(cc["n_patients_dropped"])
            == int(cc["n_patients_before"]) - int(cc["n_patients_after"]))
        thr_checks = {
            "pos_to_neg_matches_plan_count": ok_pos_neg,
            "total_matches_plan_count": ok_total,
            "direction_sum_equals_total": ok_dir_sum,
            "patients_dropped_identity": ok_count,
        }
        if not all(thr_checks.values()):
            raise P0Error("collapse_audit_check_failed",
                          {"threshold": thr, "checks": thr_checks})
        by_threshold[str(thr)] = {
            "threshold": thr,
            "n_collapse_groups": int(len(plan["collapse_groups"])),
            "largest_component_size": largest,
            "collapse_group_size_distribution": {
                str(k): int(v) for k, v in sorted(size_dist.items())},
            "n_patients_label_changed": int(len(changed)),
            "n_positive_to_negative": int(n_pos_to_neg),
            "n_negative_to_positive": int(n_neg_to_pos),
            "changed_patients": changed,
            "n_patients_before": int(cc["n_patients_before"]),
            "n_patients_after": int(cc["n_patients_after"]),
            "n_patients_dropped": int(cc["n_patients_dropped"]),
            "n_images_before": int(cc["n_images_before"]),
            "n_images_after": int(cc["n_images_after"]),
            "n_images_dropped": int(cc["n_images_dropped"]),
            "n_positive_patients_after": int(cc["n_positive_patients_after"]),
            "n_negative_patients_after": int(cc["n_negative_patients_after"]),
            "kept_rows_digest": cc["kept_rows_digest"],
            "representative_rule": cc["representative_rule"],
            "checks": thr_checks,
        }
        checks[str(thr)] = thr_checks
    return {
        "post_protocol_header": POST_HEADER,
        "banner": BANNER,
        "task": TASK_ID,
        "status": "OK",
        "rule": COLLAPSE_AUDIT_RULE,
        "thresholds": [int(t) for t in thresholds],
        "by_threshold": by_threshold,
        "checks": {k: all(v.values()) for k, v in checks.items()},
    }


def t8_cross_patient_groups(records, shas, phashes, exact_groups, pairs8,
                            cross_patient_threshold=8):
    plan = T9.compute_collapse(
        records, shas, phashes, near_pair_list=pairs8,
        exact_groups_list=exact_groups, representative_rule="min_img_id")
    cross = []
    for g in plan["collapse_groups"]:
        pats = sorted({str(records[i]["patient_id"]) for i in g})
        if len(pats) > 1:
            cross.append((g, pats))
    cross.sort(key=lambda x: (x[1][0],
                              min(str(records[i]["img_id"]) for i in x[0])))
    groups = []
    for k, (g, pats) in enumerate(cross, start=1):
        ordered = sorted(g, key=lambda i: (str(records[i]["img_id"]), i))
        images = [{"img_id": str(records[i]["img_id"]),
                   "patient_id": str(records[i]["patient_id"])}
                  for i in ordered]
        pairs = []
        for a in range(len(ordered)):
            for b in range(a + 1, len(ordered)):
                ia, ib = ordered[a], ordered[b]
                d = int(T9.hamming64(phashes[ia], phashes[ib]))
                pairs.append({
                    "img_a": str(records[ia]["img_id"]),
                    "img_b": str(records[ib]["img_id"]),
                    "hamming": d,
                    "exact_sha_equal": bool(shas[ia] == shas[ib]),
                })
        near_edges = [p for p in pairs if p["hamming"] <= cross_patient_threshold]
        groups.append({
            "group_id": "T8CP-%02d" % k,
            "n_images": len(ordered),
            "n_patients": len(pats),
            "patient_ids": pats,
            "images": images,
            "n_pairs": len(pairs),
            "pairs": pairs,
            "n_near_edges_hamming_le_8": len(near_edges),
            "min_hamming": (min(p["hamming"] for p in pairs) if pairs else None),
            "max_hamming": (max(p["hamming"] for p in pairs) if pairs else None),
            "has_exact_sha_pair": bool(any(p["exact_sha_equal"]
                                           for p in pairs)),
        })
    checks = {
        "all_groups_cross_patients": bool(all(g["n_patients"] >= 2
                                              for g in groups)),
        "n_groups_equals_computed": bool(
            len(groups) == len(cross)),
        "n_images_equals_sum": bool(
            sum(g["n_images"] for g in groups)
            == sum(len(g) for g, _ in cross)),
        "no_image_bytes_included": True,
    }
    if not all(checks.values()):
        raise P0Error("t8_group_check_failed", {"checks": checks})
    return {
        "post_protocol_header": POST_HEADER,
        "banner": BANNER,
        "task": TASK_ID,
        "status": "OK",
        "rule": T8_GROUP_RULE,
        "threshold": int(cross_patient_threshold),
        "n_groups_crossing_patients": len(groups),
        "n_images_in_cross_patient_groups": int(
            sum(g["n_images"] for g in groups)),
        "groups": groups,
        "checks": checks,
        "note": ("id-only listing (group id, patient ids, image ids, Hamming "
                 "distances); no images, metadata rows or labels beyond ids"),
    }


# --------------------------------------------------------------------------- #
# VM runner
# --------------------------------------------------------------------------- #
def run_vm(out_dir, kernel_slug, kernel_version, *, kernel_title=None,
           input_root=None, metadata_override=None, features_override=None,
           gate=None, synthetic=False, enforce_pins=True, expected_t4=None,
           wall_cap_s=None, cap_total_s=CAP_TOTAL_S, started_ts=None,
           workers=DEFAULT_WORKERS, phash_workers=MAX_PHASH_WORKERS,
           max_iter=E.MAX_ITER, score_pins=None, proto_expected=None,
           boot_draws=BOOT_DRAWS, boot_seed=BOOT_SEED, resume=True):
    t0 = time.time() if started_ts is None else float(started_ts)
    started_utc = utc_now()
    out_dir = Path(out_dir or os.environ.get("P0FIX5C_OUT_DIR",
                                             "/kaggle/working/out"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cells_dir = out_dir / CELLS_DIRNAME
    cells_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / EVENTS_NAME
    if not resume or not events_path.exists():
        events_path.write_text("", encoding="utf-8")
    if wall_cap_s is None:
        remaining_cap = max(0.0, float(cap_total_s) - max(
            0.0, time.time() - t0))
        deadline_s = min(float(WALL_DEADLINE_S), remaining_cap)
    else:
        deadline_s = float(wall_cap_s)
    deadline_ts = t0 + deadline_s

    def log(event, **kw):
        rec = {"event": str(event), "ts": utc_now(), "task": TASK_ID,
               "banner": BANNER, "post_protocol_header": POST_HEADER}
        rec.update(kw)
        append_event(events_path, rec)
        print(json.dumps(rec, sort_keys=True, default=str), flush=True)

    try:
        if synthetic:
            gate_info = {"ok": True,
                         "protocol_sha256": "SYNTHETIC_PROTOCOL_SHA",
                         "freeze_sha256": "SYNTHETIC_FREEZE_SHA",
                         "synthetic": True}
        else:
            gate_info = dict(T9.validate_gate_record(gate))
            gate_info["synthetic"] = False
        log("start", kernel_slug=kernel_slug, kernel_title=kernel_title,
            kernel_version=kernel_version, wall_cap_s=float(deadline_s),
            cap_total_s=float(cap_total_s), synthetic=bool(synthetic),
            enforce_pins=bool(enforce_pins), workers=int(workers),
            boot_draws=int(boot_draws), boot_seed=int(boot_seed),
            protocol_sha256=gate_info["protocol_sha256"],
            freeze_sha256=gate_info["freeze_sha256"])

        # ---- metadata ----
        if metadata_override:
            metadata_path = metadata_override
            if not os.path.isfile(metadata_path):
                raise P0Error("metadata_override_missing", {})
        else:
            metadata_path = T9.resolve_metadata_path(input_root=input_root)
        csv_text, meta_bytes, meta_sha = T9.verify_metadata_file(
            metadata_path, enforce_pins=bool(enforce_pins))
        log("metadata_verified", metadata_bytes=int(meta_bytes),
            metadata_sha256=meta_sha)
        parsed = parse_metadata_full(csv_text)
        records = parsed["records"]
        summary_full = parsed["summary"]
        if enforce_pins:
            verify_metadata_counts_real(summary_full)
        log("metadata_parsed", **{k: summary_full[k] for k in (
            "n_images", "n_patients", "n_positive_patients",
            "n_negative_patients", "n_biopsied_images",
            "n_biopsied_patients", "n_biopsied_positive_patients",
            "n_biopsied_negative_patients", "n_images_A_restricted")})
        tables = patient_level_tables(records)
        full_ids = set(tables["patients"])
        restricted_ids = {p for p, v in tables["patients"].items()
                          if v["biopsied"] == 1}
        log("patient_tables_built", n_patients=len(full_ids),
            n_restricted=len(restricted_ids),
            region_distribution=tables["region_distribution"],
            fitz_distribution_biopsied=tables["fitz_distribution_biopsied"])

        # ---- features ----
        features_by_backbone = {}
        feat_info_by_backbone = {}
        for bb in BACKBONES:
            fpath = T9.resolve_features_file(
                input_root=input_root, features_override=features_override,
                backbone=bb)
            arr, info = T9.load_features(fpath, enforce_pins=bool(enforce_pins),
                                         backbone=bb)
            if int(arr.shape[0]) != len(records):
                raise P0Error("features_records_shape",
                              {"backbone": bb, "rows": int(arr.shape[0]),
                               "n_records": len(records)})
            features_by_backbone[bb] = arr
            feat_info_by_backbone[bb] = info
            log("features_verified", backbone=bb,
                file_bytes=int(info["file_bytes"]),
                file_sha256=info["file_sha256"], shape=info["shape"])

        # ---- images + pHash ----
        if input_root is None:
            input_root = os.environ.get("P0FIX5C_INPUT_ROOT", "/kaggle/input")
        mirror_dir = T9.resolve_mirror_dir(input_root=input_root)
        image_paths = T9.discover_image_files(mirror_dir,
                                              exclude_path=metadata_path)
        paths_by_row, join_counts = T9.join_images_to_metadata(records,
                                                               image_paths)
        log("images_joined", **join_counts)
        t_hash = time.time()
        hashed = T9.hash_images(paths_by_row, workers=int(phash_workers))
        phash_elapsed = round(float(time.time() - t_hash), 2)
        shas = [h[0] for h in hashed]
        phashes = [int(h[1]) for h in hashed]
        for p in phashes:
            if p < 0 or p >= (1 << 63):
                raise P0Error("phash_range", {})
        log("images_hashed", n=len(hashed), elapsed_s=phash_elapsed)

        # ---- audit t4 self-check at T=8 (fold-independent fields) ----
        items_std = [{"patient": str(r["patient_id"]),
                      "fold": E.fold_of_patient(str(r["patient_id"]), SALT)}
                     for r in records]
        observed_t4, exact_groups, pairs8_list, near_groups8 = \
            T9.build_t4_observed(items_std, shas, phashes,
                                 metadata_bytes=meta_bytes,
                                 metadata_sha256=meta_sha,
                                 join_counts=join_counts)
        all_pairs10, threshold_pairs = T9.near_pairs_by_threshold(
            phashes, ALL_THRESHOLDS)
        expected_use = (expected_t4 if expected_t4 is not None
                        else (None if synthetic else T9.EXPECTED_T4))
        t4_check = {"checked": expected_use is not None}
        if expected_use is not None:
            cmp = T9.compare_t4(expected_use, observed_t4)
            required = T9.t4_required_statements(observed_t4)
            all_true = bool(cmp["match"] and all(required.values()))
            t4_check.update({
                "match": bool(cmp["match"]),
                "n_mismatches": int(cmp["n_mismatches"]),
                "required": required,
                "all_true": all_true,
            })
            if not all_true:
                raise P0Error("t4_reproduction_mismatch",
                              {"mismatches": cmp["mismatches"][:10],
                               "required": required})
        log("t4_self_check", checked=t4_check["checked"],
            all_true=t4_check.get("all_true"))

        # ---- item 3: collapse audit + T8 cross-patient groups ----
        t3 = time.time()
        audit = collapse_audit(records, shas, phashes, exact_groups,
                               threshold_pairs, ALL_THRESHOLDS)
        t8_groups = t8_cross_patient_groups(records, shas, phashes,
                                            exact_groups, threshold_pairs[8])
        audit["metadata_sha256"] = meta_sha
        audit["metadata_bytes"] = int(meta_bytes)
        audit["t4_self_check"] = copy.deepcopy(t4_check)
        t8_groups["metadata_sha256"] = meta_sha
        t8_groups["metadata_bytes"] = int(meta_bytes)
        t8_groups["t4_self_check"] = copy.deepcopy(t4_check)
        sha_collapse = write_json_atomic(out_dir / COLLAPSE_VM, audit)
        sha_t8 = write_json_atomic(out_dir / T8_VM, t8_groups)
        log("item3_done", collapse_sha256=sha_collapse,
            t8_groups_sha256=sha_t8, elapsed_s=round(time.time() - t3, 2),
            t8_n_groups=t8_groups["n_groups_crossing_patients"])

        # ---- item 1: protocol subgroups ----
        t1 = time.time()
        expected_arm_counts = {"A": len(full_ids),
                               "A_restricted": len(restricted_ids),
                               "B": len(restricted_ids),
                               "C": len(restricted_ids)}
        expected_rows = (len(full_ids) + 3 * len(restricted_ids))
        score_loaded = load_score_dataset(
            input_root, full_ids=full_ids, restricted_ids=restricted_ids,
            expected_arm_counts=expected_arm_counts,
            expected_rows=expected_rows, pins=score_pins,
            enforce_pins=bool(enforce_pins), backbones=BACKBONES,
            partitions=PARTITIONS, pooling=SUBGROUP_POOLING)
        score_loaded["cohort_summary"] = {
            "n_patients": len(full_ids), "n_biopsied": len(restricted_ids),
            "n_positive_patients": int(sum(
                v["label"] for v in tables["patients"].values())),
            "n_negative_patients": int(sum(
                1 - v["label"] for v in tables["patients"].values())),
        }
        log("score_files_loaded", n_files=len(score_loaded["files"]))
        subgroups = compute_subgroup_analysis(
            records, tables, score_loaded, meta_sha256=meta_sha,
            meta_bytes=meta_bytes, partitions=PARTITIONS,
            backbones=BACKBONES, boot_seed=int(boot_seed),
            boot_draws=int(boot_draws), alpha=BOOT_ALPHA,
            proto_expected=proto_expected,
            enforce_counts=bool(enforce_pins))
        sha_sub = write_json_atomic(out_dir / SUBGROUPS_VM, subgroups)
        log("item1_done", subgroups_sha256=sha_sub,
            elapsed_s=round(time.time() - t1, 2))

        # ---- item 2: duplicate group-aware rerun with grouped inner CV ----
        t2 = time.time()
        comp_by_threshold = {}
        for thr in DUP_THRESHOLDS:
            near_groups_t = T9.connected_groups(len(records),
                                                threshold_pairs[thr])
            comp = component_map_from_groups(records, near_groups_t,
                                             salt=SALT)
            ref = T9.patient_component_folds(records, near_groups_t, salt=SALT)
            if comp["folds"] != ref["folds"]:
                raise P0Error("component_fold_mismatch_fix1_t7", {})
            comp["stats"] = ref["stats"]
            comp_by_threshold[thr] = comp
            log("components_prepared", threshold=int(thr),
                n_components=comp["n_components"],
                n_multi_patient_components=ref["stats"][
                    "n_multi_patient_components"],
                n_patients_in_multi=ref["stats"][
                    "n_patients_in_multi_patient_components"])
        dup_summary = run_duplicate_inner_grouped(
            records, features_by_backbone, feat_info_by_backbone,
            comp_by_threshold, cells_dir, gate_info=gate_info,
            kernel_slug=kernel_slug, kernel_version=kernel_version,
            kernel_title=kernel_title, meta_sha256=meta_sha,
            workers=int(workers), deadline_ts=deadline_ts,
            max_iter=int(max_iter), resume=bool(resume))
        dup_summary["kernel_slug"] = kernel_slug
        dup_summary["kernel_title"] = kernel_title
        dup_summary["kernel_version"] = kernel_version
        dup_summary["platform"] = "kaggle_cpu"
        dup_summary["accelerator"] = "CPU"
        dup_summary["synthetic"] = bool(synthetic)
        dup_summary["metadata_sha256"] = meta_sha
        dup_summary["metadata_bytes"] = int(meta_bytes)
        dup_summary["t4_self_check"] = copy.deepcopy(t4_check)
        sha_dup = write_json_atomic(out_dir / DUP_VM, dup_summary)
        log("item2_done", dup_summary_sha256=sha_dup,
            elapsed_s=round(time.time() - t2, 2),
            n_cells_complete=dup_summary["n_cells_complete"])

        elapsed = round(float(time.time() - t0), 2)
        log("vm_done", elapsed_s=elapsed,
            n_cells_complete=dup_summary["n_cells_complete"],
            n_cells_expected=dup_summary["n_cells_expected"])
        summary = {
            "post_protocol_header": POST_HEADER,
            "banner": BANNER,
            "task": TASK_ID,
            "status": "OK",
            "platform": "local_synthetic" if synthetic else "kaggle_cpu",
            "accelerator": "CPU",
            "synthetic": bool(synthetic),
            "kernel_slug": kernel_slug,
            "kernel_title": kernel_title,
            "kernel_version": kernel_version,
            "protocol_sha256": gate_info["protocol_sha256"],
            "freeze_sha256": gate_info["freeze_sha256"],
            "started_utc": started_utc,
            "finished_utc": utc_now(),
            "elapsed_s": elapsed,
            "phash_elapsed_s": phash_elapsed,
            "wall_cap_s": float(deadline_s),
            "cap_total_s": float(cap_total_s),
            "wall_over_cap": bool(elapsed > float(cap_total_s)),
            "items": {
                "item1_subgroups": {"file": SUBGROUPS_VM, "sha256": sha_sub},
                "item2_duplicate_inner_grouped": {
                    "file": DUP_VM, "sha256": sha_dup,
                    "n_cells_expected": dup_summary["n_cells_expected"],
                    "n_cells_complete": dup_summary["n_cells_complete"]},
                "item3_collapse_audit": {
                    "file": COLLAPSE_VM, "sha256": sha_collapse},
                "item3_t8_cross_patient_groups": {
                    "file": T8_VM, "sha256": sha_t8},
            },
            "metadata_sha256": meta_sha,
            "metadata_bytes": int(meta_bytes),
            "boot_draws": int(boot_draws),
            "boot_seed": int(boot_seed),
            "t4_self_check": copy.deepcopy(t4_check),
            "features": {bb: {
                "file_sha256": feat_info_by_backbone[bb]["file_sha256"],
                "bytes": int(feat_info_by_backbone[bb]["file_bytes"]),
                "shape": feat_info_by_backbone[bb]["shape"],
            } for bb in BACKBONES},
        }
        # Write per-item files first, then summary, then manifest covering all.
        out_files = []
        for rel in [SUBGROUPS_VM, DUP_VM, COLLAPSE_VM, T8_VM]:
            p = out_dir / rel
            out_files.append({"path": "out/" + rel,
                              "bytes": int(p.stat().st_size),
                              "sha256": sha256_file(p)})
        for p in sorted(cells_dir.glob("*.json")):
            out_files.append({"path": "out/" + CELLS_DIRNAME + "/" + p.name,
                              "bytes": int(p.stat().st_size),
                              "sha256": sha256_file(p)})
        ev = out_dir / EVENTS_NAME
        out_files.append({"path": "out/" + EVENTS_NAME,
                          "bytes": int(ev.stat().st_size),
                          "sha256": sha256_file(ev)})
        sha_summary = write_json_atomic(out_dir / RESULT_NAME, summary)
        out_files.append({"path": "out/" + RESULT_NAME,
                          "bytes": int((out_dir / RESULT_NAME).stat().st_size),
                          "sha256": sha_summary})
        manifest = {
            "post_protocol_header": POST_HEADER,
            "banner": BANNER,
            "task": TASK_ID,
            "status": "OK",
            "files": out_files,
            "n_files": len(out_files),
        }
        write_json_atomic(out_dir / MANIFEST_NAME, manifest)
        return summary
    except Exception as exc:
        err = {
            "post_protocol_header": POST_HEADER,
            "banner": BANNER,
            "task": TASK_ID,
            "status": "ERROR",
            "platform": "local_synthetic" if synthetic else "kaggle_cpu",
            "accelerator": "CPU",
            "synthetic": bool(synthetic),
            "kernel_slug": kernel_slug,
            "kernel_title": kernel_title,
            "kernel_version": kernel_version,
            "started_utc": started_utc,
            "finished_utc": utc_now(),
            "elapsed_s": round(float(time.time() - t0), 2),
            "error": {
                "type": type(exc).__name__,
                "code": getattr(exc, "code", None),
                "message": redact(str(exc))[:400],
                "detail": getattr(exc, "detail", None),
            },
            "traceback_tail": redact(traceback.format_exc())[-2000:],
        }
        try:
            write_json_atomic(out_dir / RESULT_NAME, err)
        except OSError:
            pass
        log("vm_error", code=err["error"]["code"],
            message=err["error"]["message"])
        raise

# --------------------------------------------------------------------------- #
# Synthetic fixture (tests / dry-run only; never real data)
# --------------------------------------------------------------------------- #
def _write_png_bytes(path, arr_u8):
    from PIL import Image as _Image
    img = _Image.fromarray(np.asarray(arr_u8, dtype=np.uint8), mode="L")
    img.save(str(path), format="PNG")
    return Path(path).read_bytes()


def make_synthetic_fixture(root, *, seed=12345):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    mirror = root / "wed4-b3-pad20-mirror"
    imgdir = mirror / "images"
    imgdir.mkdir(parents=True, exist_ok=True)

    n_pos = 40
    n_neg_bio = 20
    n_neg_nonbio = 20
    descriptors = []
    # Regions chosen so FACE has >= 10 pos and >= 10 neg in both arms,
    # ARM kept in Arm A only, the rest collapsed into 'other'.
    for k in range(n_pos):
        if k < 24:
            reg = "FACE"
        elif k < 34:
            reg = "ARM"
        else:
            reg = ["CHEST", "BACK", "HAND", "THIGH", "NECK", "CHEST"][k - 34]
        fitz = ["I", "II", "III", "IV", "II", "III", "II", "II"][k % 8]
        if k == n_pos - 1:
            fitz = "missing"
        descriptors.append({
            "label": 1, "biopsied": 1,
            "diagnostic": ("BCC", "SCC", "MEL")[k % 3],
            "region": reg, "fitz": fitz,
        })
    for k in range(n_neg_bio):
        if k < 12:
            reg = "FACE"
        elif k < 20:
            reg = "ARM"
        fitz = ["II", "III", "I", "IV", "missing", "II", "III", "II"][k % 8]
        descriptors.append({
            "label": 0, "biopsied": 1,
            "diagnostic": ("ACK", "NEV", "SEK")[k % 3],
            "region": reg, "fitz": fitz,
        })
    for k in range(n_neg_nonbio):
        reg = ["FACE"] * 10 + ["ARM"] * 4 + ["CHEST", "BACK", "HAND", "THIGH",
                                             "NECK", "CHEST"][0:6]
        reg = reg[k] if k < len(reg) else "HAND"
        descriptors.append({
            "label": 0, "biopsied": 0,
            "diagnostic": ("ACK", "NEV", "SEK")[k % 3],
            "region": reg, "fitz": "",
        })
    for i, d in enumerate(descriptors):
        d["patient_id"] = "SYN_P%03d" % (i + 1)
    # Base image per patient with deterministic pattern.
    base_bytes = {}
    for i, d in enumerate(descriptors):
        arr = np.zeros((24, 24), dtype=np.uint8)
        yy, xx = np.mgrid[0:24, 0:24]
        arr[:] = ((xx * (i + 3) + yy * (i + 7) + (i * 13) % 251) % 256).astype(
            np.uint8)
        name = "syn_%04d.png" % (i + 1)
        raw = _write_png_bytes(imgdir / name, arr)
        base_bytes[d["patient_id"]] = (name, raw)
    rows = []
    img_counter = len(descriptors)
    # One row per patient (base image).
    for i, d in enumerate(descriptors):
        name, _ = base_bytes[d["patient_id"]]
        rows.append({
            "patient_id": d["patient_id"], "img_id": name,
            "diagnostic": d["diagnostic"],
            "biopsed": "1" if d["biopsied"] else "0",
            "region": d["region"], "fitspatrick": d["fitz"],
        })
    # Extra images: same-patient duplicate (patient 4), cross-patient exact
    # copies (patient 1 extra = patient 5 base; patient 2 extra = patient 6
    # base), and a mixed-region extra image for patient 3 (ARM region).
    extras = []
    # same-patient duplicate for patient index 4
    extras.append((5, None, None))   # patient 5 extra copies patient 5 base
    extras.append((1, 5, None))      # patient 1 extra copies patient 5 base
    extras.append((2, 6, None))      # patient 2 extra copies patient 6 base
    extras.append((3, None, "ARM"))  # patient 3 extra has different region
    for pid_idx, copy_from, region_override in extras:
        d = descriptors[pid_idx - 1]
        src_d = descriptors[copy_from - 1] if copy_from else d
        img_counter += 1
        name = "syn_%04d.png" % img_counter
        raw = base_bytes[src_d["patient_id"]][1]
        (imgdir / name).write_bytes(raw)
        rows.append({
            "patient_id": d["patient_id"], "img_id": name,
            "diagnostic": d["diagnostic"],
            "biopsed": "1" if d["biopsied"] else "0",
            "region": region_override or d["region"],
            "fitspatrick": d["fitz"],
        })
    header = ["patient_id", "img_id", "diagnostic", "biopsed", "region",
              "fitspatrick"]
    meta_txt = ",".join(header) + "\n" + "\n".join(
        ",".join(r[h] for h in header) for r in rows) + "\n"
    meta_path = mirror / "metadata.csv"
    meta_path.write_text(meta_txt, encoding="utf-8")
    n_rows = len(rows)
    # Features
    feat_dirs = {
        "dinov2ref": ("p0-fix1-feat-dinov2ref", "features_dinov2ref.npz", 6),
        "clip": ("p0-rob-feat-clip", "features_clip.npz", 6),
        "convnext": ("p0-rob-feat-convnext", "features_convnext.npz", 8),
    }
    for bb, (dname, fname, dim) in feat_dirs.items():
        d = root / dname
        d.mkdir(parents=True, exist_ok=True)
        feats = rng.normal(size=(n_rows, dim)).astype(np.float32)
        np.savez_compressed(d / fname, embed=feats,
                            n_done=np.asarray([n_rows], dtype=np.int64))
    # Score files: 3 backbones x 10 partitions x max pooling (label-free).
    sdir = root / "p0-fix1-scores"
    sdir.mkdir(parents=True, exist_ok=True)
    patients_sorted = [d["patient_id"] for d in descriptors]
    labels = {d["patient_id"]: d["label"] for d in descriptors}
    bio_pids = sorted(d["patient_id"] for d in descriptors if d["biopsied"])
    for bb in BACKBONES:
        for pi in range(1, 11):
            salt = "p0-split-%02d" % pi
            s_rng = np.random.default_rng(
                int(seed) * 1000 + pi * 31 + BACKBONES.index(bb))
            scores = {}
            for p in patients_sorted:
                scores[p] = float(s_rng.normal(0.0, 1.0)
                                  + 1.5 * labels[p]
                                  + 0.2 * BACKBONES.index(bb))
            lines = ["patient_id,arm,partition,pooling,backbone,score"]
            for p in patients_sorted:
                lines.append("%s,A,%s,max,%s,%.17g" % (
                    p, salt, bb, scores[p]))
            for arm in ("A_restricted", "B", "C"):
                for p in bio_pids:
                    lines.append("%s,%s,%s,max,%s,%.17g" % (
                        p, arm, salt, bb, scores[p]))
            blob = ("\n".join(lines) + "\n").encode("utf-8")
            gz = gzip.compress(blob)
            (sdir / ("%s__%s__max.bin" % (bb, salt))).write_bytes(gz)
    return {
        "root": str(root), "n_patients": len(descriptors), "n_images": n_rows,
        "n_biopsied": len(bio_pids), "metadata_path": str(meta_path),
        "n_positive": n_pos, "n_negative": n_neg_bio + n_neg_nonbio,
    }


# --------------------------------------------------------------------------- #
# Kernel emit
# --------------------------------------------------------------------------- #
KERNEL_MAIN_TEMPLATE = '''#!/usr/bin/env python3
"""p0-fix5c: protocol subgroups, inner-grouped duplicate repair, collapse audit.

Post-protocol analysis: POST-PROTOCOL ANALYSIS (added 2026-12-21 after external
review; results seen; DEVIATIONS rows 7-8).
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.

Private Kaggle CPU kernel (enable_gpu false, enable_tpu false,
enable_internet false). Boots a sha256-pinned payload of rob_engine.py,
t9_dup_collapse.py and p0_fix5c.py, validates the freeze gate record, and runs
p0_fix5c.run_vm on the mounted private datasets.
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

POST_HEADER = $POST_HEADER
BANNER = $BANNER
TASK_ID = $TASK_ID
KERNEL_SLUG = $KERNEL_SLUG
KERNEL_TITLE = $KERNEL_TITLE
KERNEL_VERSION = $KERNEL_VERSION
MAX_UNIT_S = $MAX_UNIT_S
CAP_TOTAL_S = $CAP_TOTAL_S
PAYLOAD = json.loads($PAYLOAD_JSON)
GATE = json.loads($GATE_JSON)
CONFIG = json.loads($CONFIG_JSON)


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _redact(text):
    s = str(text)
    return re.sub(r"(hf_|KGAT_|sk-|ghp_)[A-Za-z0-9_\\-]{6,}", "<redacted>", s)


def _log(event, **kw):
    rec = {"event": event, "ts": _utc(), "task": TASK_ID, "banner": BANNER,
           "post_protocol_header": POST_HEADER}
    rec.update(kw)
    print(json.dumps(rec, sort_keys=True, default=str), flush=True)


def _boot_payload():
    root = tempfile.mkdtemp(prefix="p0fix5c_payload_")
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


def main():
    t0 = time.time()
    out_dir = os.environ.get("P0FIX5C_OUT_DIR", "/kaggle/working/out")
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, "summary.json")
    report = {"post_protocol_header": POST_HEADER, "banner": BANNER,
              "task": TASK_ID, "kernel_slug": KERNEL_SLUG,
              "kernel_title": KERNEL_TITLE, "kernel_version": KERNEL_VERSION,
              "started_utc": _utc()}
    root = None
    try:
        if os.environ.get("P0FIX5C_ALLOW_LOCAL") != "1":
            if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE") \\
                    and not os.path.isdir("/kaggle/input"):
                raise RuntimeError("VM_REQUIRED")
        root = _boot_payload()
        for rel in ("scripts/paper0/rob", "scripts/paper0/p0-fix5c"):
            p = os.path.join(root, rel)
            if p not in sys.path:
                sys.path.insert(0, p)
        import p0_fix5c as mod
        mod.T9.validate_gate_record(GATE)
        res = mod.run_vm(
            out_dir, KERNEL_SLUG, KERNEL_VERSION,
            kernel_title=KERNEL_TITLE, started_ts=t0, gate=GATE,
            synthetic=False, score_pins=CONFIG["score_pins"],
            proto_expected=CONFIG["proto_expected"],
            wall_cap_s=CONFIG["wall_cap_s"],
            cap_total_s=CONFIG["cap_total_s"],
            workers=int(os.environ.get("P0FIX5C_WORKERS", "4")),
            phash_workers=int(os.environ.get("P0FIX5C_PHASH_WORKERS", "4")),
            boot_draws=int(CONFIG["boot_draws"]),
            boot_seed=int(CONFIG["boot_seed"]))
        _log("done", status=res.get("status"), elapsed_s=res.get("elapsed_s"))
        return 0 if res.get("status") == "OK" else 1
    except Exception as exc:
        tb = _redact(traceback.format_exc())
        report["error"] = {"type": type(exc).__name__,
                           "code": getattr(exc, "code", None),
                           "message": _redact(str(exc))[:400]}
        report["traceback_tail"] = tb[-2000:]
        report["elapsed_s"] = round(time.time() - t0, 2)
        report["status"] = "ERROR"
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


def collect_payload(module_path=None, t9_path=None, engine_path=None):
    out = {}
    for rel, p in ((MODULE_REL, Path(module_path or (MEDCV / MODULE_REL))),
                   (T9_REL, Path(t9_path or (MEDCV / T9_REL))),
                   (ENGINE_REL, Path(engine_path or (MEDCV / ENGINE_REL)))):
        blob = p.read_bytes()
        out[rel] = {
            "sha256": sha256_bytes(blob),
            "bytes": len(blob),
            "b64": base64.b64encode(zlib.compress(blob, 9)).decode("ascii"),
        }
    return out


def collect_score_pins(medcv=MEDCV):
    pins = {}
    for bb in BACKBONES:
        d = Path(medcv) / SCORE_DIRS[bb]
        for i in range(1, 11):
            salt = "p0-split-%02d" % i
            f = d / ("%s__%s__max.csv.gz" % (bb, salt))
            if not f.is_file():
                raise P0Error("score_source_missing", {"path": str(f)})
            pins["%s__%s__max" % (bb, salt)] = sha256_file(f)
    return pins


def collect_proto_expected(medcv=MEDCV):
    out = {}
    for bb in BACKBONES:
        p = Path(medcv) / PROTO_BOOT_RELS[bb]
        if not p.is_file():
            raise P0Error("proto_bootstrap_source_missing",
                          {"path": str(p)})
        obj = json.loads(p.read_text(encoding="utf-8"))
        ds = obj["estimands"]["delta_select"]
        out[bb] = {
            "point": float(ds["point"]),
            "ci": [float(ds["ci"][0]), float(ds["ci"][1])],
            "n_used": int(ds["n_used"]),
            "n_dropped": int(ds["n_dropped"]),
        }
    return out


def collect_feature_manifests(medcv=MEDCV):
    rels = {
        "dinov2ref": "runs/paper0/fix1-t1/out/p0f1_manifest.json",
        "clip": "runs/paper0/rob-t1/out/p0r1_manifest.json",
        "convnext": "runs/paper0/rob-t2/out/p0r2_manifest.json",
    }
    out = {}
    for bb in BACKBONES:
        p = Path(medcv) / rels[bb]
        if not p.is_file():
            raise P0Error("feature_manifest_missing", {"backbone": bb})
        obj = json.loads(p.read_text(encoding="utf-8"))
        ff = obj.get("feature_file") or {}
        cfg = T9.BACKBONE_CONFIGS[bb]
        ok = (int(ff.get("bytes", -1)) == int(cfg["file_bytes"])
              and str(ff.get("sha256") or "").lower() == cfg["file_sha256"])
        if not ok:
            raise P0Error("feature_manifest_pin_mismatch",
                          {"backbone": bb, "manifest": rels[bb],
                           "feature_file": ff})
        out[bb] = {"manifest_rel": rels[bb], "manifest_sha256": sha256_file(p),
                   "feature_file": cfg["file_name"],
                   "feature_bytes": int(cfg["file_bytes"]),
                   "feature_sha256": cfg["file_sha256"]}
    return out


def render_kernel_main(payload, gate, config, full_slug, slug, version):
    tpl = Template(KERNEL_MAIN_TEMPLATE)
    return tpl.substitute(
        POST_HEADER=repr(POST_HEADER),
        BANNER=repr(BANNER),
        TASK_ID=repr(TASK_ID),
        KERNEL_SLUG=repr(full_slug),
        KERNEL_TITLE=repr(slug),
        KERNEL_VERSION=repr(int(version)),
        MAX_UNIT_S=repr(float(WALL_DEADLINE_S)),
        CAP_TOTAL_S=repr(float(CAP_TOTAL_S)),
        PAYLOAD_JSON=repr(json.dumps(payload, sort_keys=True)),
        GATE_JSON=repr(json.dumps(gate, sort_keys=True)),
        CONFIG_JSON=repr(json.dumps(config, sort_keys=True)),
    )


def kernel_metadata(slug):
    return {
        "code_file": "main.py",
        "competition_sources": [],
        "dataset_sources": list(DATASET_SOURCES),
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


def payload_roundtrip_check(main_path, payload):
    text = Path(main_path).read_text(encoding="utf-8")
    m = re.search(r"PAYLOAD = json\.loads\((.*)\)\n", text)
    if not m:
        return {"ok": False, "reason": "payload_not_found"}
    loaded = json.loads(eval(m.group(1)))  # noqa: S307 - self-emitted literal
    ok = True
    details = {}
    for rel, meta in payload.items():
        if rel not in loaded:
            ok = False
            details[rel] = {"ok": False, "reason": "missing"}
            continue
        blob = zlib.decompress(base64.b64decode(loaded[rel]["b64"]))
        got = sha256_bytes(blob)
        good = bool(got == loaded[rel]["sha256"] == meta["sha256"])
        ok = ok and good
        details[rel] = {"ok": good, "bytes": len(blob), "sha256": got}
    return {"ok": bool(ok and details), "files": details}


def gate_roundtrip_check(main_path):
    text = Path(main_path).read_text(encoding="utf-8")
    m = re.search(r"GATE = json\.loads\((.*)\)\n", text)
    if not m:
        return {"ok": False, "reason": "gate_not_found"}
    try:
        loaded = json.loads(eval(m.group(1)))  # noqa: S307
        validated = T9.validate_gate_record(loaded)
    except Exception:
        return {"ok": False, "reason": "gate_invalid"}
    return {"ok": True, "protocol_sha256": validated["protocol_sha256"],
            "freeze_sha256": validated["freeze_sha256"]}


def emit_kernel(out_dir, slug, version, *, freeze_path=None,
                protocol_path=None, module_path=None, t9_path=None,
                engine_path=None):
    out_dir = Path(out_dir)
    slug = str(slug).strip().strip("/")
    if "/" in slug:
        owner, _, bare = slug.rpartition("/")
        if owner != KAGGLE_USER:
            raise P0Error("slug_owner_mismatch", {"owner": owner})
        slug = bare
    if not slug:
        raise P0Error("slug_required", {})
    if not isinstance(version, int) or version <= 0:
        raise P0Error("version_positive_int_required", {})
    kdir = out_dir / "kernel"

    def _clear():
        for name in ("main.py", "kernel-metadata.json"):
            p = kdir / name
            if p.is_file():
                p.unlink()

    try:
        gate_full = T9.verify_freeze(freeze_path=freeze_path,
                                     protocol_path=protocol_path)
        engine_pins = T9.verify_fixed_engine_pins(engine_path=engine_path)
        manifest_pins = T9.verify_dinov2ref_manifest()
        feature_manifests = collect_feature_manifests()
        t9_p = Path(t9_path or (MEDCV / T9_REL))
        eng_p = Path(engine_path or (MEDCV / ENGINE_REL))
        t9_live = sha256_file(t9_p)
        eng_live = sha256_file(eng_p)
        if t9_live != T9_EXPECTED_SHA256:
            raise P0Error("t9_sha_mismatch", {"observed": t9_live})
        if eng_live != ENGINE_EXPECTED_SHA256:
            raise P0Error("engine_sha_mismatch", {"observed": eng_live})
        score_pins = collect_score_pins()
        proto_expected = collect_proto_expected()
    except P0Error:
        _clear()
        raise
    except T9.T9Error as exc:
        _clear()
        raise P0Error(exc.code, exc.detail)
    gate = {
        "ok": True,
        "protocol_sha256": gate_full["protocol_sha256"],
        "freeze_sha256": gate_full["freeze_sha256"],
        "freeze_recorded_sha256": gate_full["freeze_recorded_sha256"],
    }
    kdir.mkdir(parents=True, exist_ok=True)
    payload = collect_payload(module_path=module_path, t9_path=t9_path,
                              engine_path=engine_path)
    if payload[ENGINE_REL]["sha256"] != ENGINE_EXPECTED_SHA256:
        _clear()
        raise P0Error("engine_payload_sha256_mismatch",
                      {"observed": payload[ENGINE_REL]["sha256"]})
    if payload[T9_REL]["sha256"] != T9_EXPECTED_SHA256:
        _clear()
        raise P0Error("t9_payload_sha256_mismatch",
                      {"observed": payload[T9_REL]["sha256"]})
    config = {
        "score_pins": score_pins,
        "proto_expected": proto_expected,
        "wall_cap_s": float(WALL_DEADLINE_S),
        "cap_total_s": float(CAP_TOTAL_S),
        "boot_draws": int(BOOT_DRAWS),
        "boot_seed": int(BOOT_SEED),
    }
    full_slug = KAGGLE_USER + "/" + slug
    text = render_kernel_main(payload, gate, config, full_slug, slug, version)
    main_path = kdir / "main.py"
    main_path.write_text(text, encoding="utf-8")
    meta = kernel_metadata(slug)
    meta_path = kdir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    with tempfile.TemporaryDirectory() as td:
        py_compile.compile(str(main_path),
                           cfile=os.path.join(td, "main.pyc"), doraise=True)
    rt = payload_roundtrip_check(main_path, payload)
    gt = gate_roundtrip_check(main_path)
    scan_paths = [kdir, MEDCV / MODULE_REL]
    scan = token_shape_scan_paths([str(p) for p in scan_paths])
    checks = {
        "compiles": True,
        "is_private": meta.get("is_private") is True,
        "enable_gpu_false": meta.get("enable_gpu") is False,
        "enable_tpu_false": meta.get("enable_tpu") is False,
        "enable_internet_false": meta.get("enable_internet") is False,
        "kernel_type_script": meta.get("kernel_type") == "script",
        "language_python": meta.get("language") == "python",
        "session_timeout_le_3600": int(meta.get(
            "session_timeout_seconds", -1)) <= 3600,
        "id": meta.get("id") == full_slug,
        "title": meta.get("title") == slug,
        "dataset_sources": meta.get("dataset_sources") == list(
            DATASET_SOURCES),
        "kernel_sources_empty": meta.get("kernel_sources") == [],
        "competition_sources_empty": meta.get("competition_sources") == [],
        "payload_roundtrip": bool(rt.get("ok")),
        "gate_roundtrip": bool(gt.get("ok")),
        "engine_pin_ok": bool(
            engine_pins["rob_engine_live_sha256"] == ENGINE_EXPECTED_SHA256),
        "dinov2ref_manifest_pin_ok": bool(
            all(manifest_pins["checks"].values())),
        "token_scan_zero": int(scan.get("credential_hits", -1)) == 0,
    }
    ok = bool(all(bool(v) for v in checks.values()))
    checks["ok"] = ok
    record = {
        "post_protocol_header": POST_HEADER,
        "banner": BANNER,
        "task": TASK_ID,
        "status": "EMITTED" if ok else "EMIT_CHECK_FAILED",
        "slug": slug,
        "kernel_slug": full_slug,
        "kernel_version": int(version),
        "max_unit_s": float(WALL_DEADLINE_S),
        "cap_total_s": float(CAP_TOTAL_S),
        "gate": gate,
        "engine_pins": engine_pins,
        "dinov2ref_manifest_pins": manifest_pins,
        "feature_manifests": feature_manifests,
        "score_pins_n": len(score_pins),
        "score_pins_sha256": sha256_bytes(json.dumps(
            score_pins, sort_keys=True).encode("utf-8")),
        "proto_expected": proto_expected,
        "payload_pins": {r: {"sha256": m["sha256"], "bytes": m["bytes"]}
                         for r, m in payload.items()},
        "main_sha256": sha256_file(main_path),
        "metadata_sha256": sha256_file(meta_path),
        "metadata": meta,
        "token_scan": scan,
        "checks": checks,
    }
    write_json_atomic(out_dir / "emit_record.json", record)
    if not ok:
        raise P0Error("emit_check_failed",
                      {"failed": sorted(k for k, v in checks.items()
                                        if not v and k != "ok")})
    return record


# --------------------------------------------------------------------------- #
# Dry-run / validation
# --------------------------------------------------------------------------- #
def validate_vm_outputs(out_dir, *, expect_cells=12):
    out_dir = Path(out_dir)
    checks = {}
    summary = json.loads((out_dir / RESULT_NAME).read_text(encoding="utf-8"))
    checks["summary_status_ok"] = summary.get("status") == "OK"
    checks["summary_header"] = summary.get("post_protocol_header") == POST_HEADER
    checks["summary_banner"] = summary.get("banner") == BANNER
    manifest = json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    man_ok = True
    for f in manifest.get("files", []):
        rel = f["path"]
        if rel.startswith("out/"):
            rel = rel[len("out/"):]
        p = out_dir / rel
        if not (p.is_file() and p.stat().st_size == f["bytes"]
                and sha256_file(p) == f["sha256"]):
            man_ok = False
    checks["manifest_hashes_ok"] = bool(man_ok)
    checks["manifest_n_files"] = int(manifest.get("n_files", -1)) == len(
        manifest.get("files", []))
    sub = json.loads((out_dir / SUBGROUPS_VM).read_text(encoding="utf-8"))
    dup = json.loads((out_dir / DUP_VM).read_text(encoding="utf-8"))
    col = json.loads((out_dir / COLLAPSE_VM).read_text(encoding="utf-8"))
    t8 = json.loads((out_dir / T8_VM).read_text(encoding="utf-8"))
    for name, obj in (("subgroups", sub), ("dup", dup), ("collapse", col),
                      ("t8", t8)):
        checks[name + "_header"] = obj.get("post_protocol_header") == POST_HEADER
        checks[name + "_banner"] = obj.get("banner") == BANNER
        checks[name + "_status_ok"] = obj.get("status") == "OK"
    checks["subgroups_checks_all_true"] = bool(
        all(bool(v) for v in sub.get("checks", {}).values()
            if isinstance(v, bool)))
    checks["subgroups_schema"] = bool(
        "region_auroc" in sub.get("tables", {})
        and "fitzpatrick_auroc_biopsied_cohort" in sub.get("tables", {})
        and "region_negative_composition" in sub.get("tables", {}))
    checks["dup_n_cells"] = int(dup.get("n_cells_complete", -1)) == int(
        expect_cells)
    checks["dup_all_cells_ok"] = bool(dup.get("all_cells_ok"))
    cell_files = sorted((out_dir / CELLS_DIRNAME).glob("*.json"))
    checks["dup_cell_files"] = len(cell_files) == int(expect_cells)
    cell_ok = True
    for cf in cell_files:
        c = json.loads(cf.read_text(encoding="utf-8"))
        if (c.get("status") != "OK"
                or not all(bool(v) for v in (c.get("checks") or {}).values())
                or c.get("post_protocol_header") != POST_HEADER):
            cell_ok = False
        if (c.get("inner_grouped_cv") or {}).get(
                "n_components_spanning_inner_folds_grouped") != 0:
            cell_ok = False
    checks["dup_cells_valid"] = bool(cell_ok)
    checks["collapse_checks_all_true"] = bool(
        all(bool(v) for v in col.get("checks", {}).values()))
    checks["collapse_thresholds"] = set(col.get("by_threshold", {})) >= {
        "6", "8", "10"}
    checks["t8_checks_all_true"] = bool(
        all(bool(v) for v in t8.get("checks", {}).values()))
    checks["t8_groups_present"] = isinstance(t8.get("groups"), list)
    checks["ok"] = bool(all(bool(v) for v in checks.values()))
    return {"ok": checks["ok"], "checks": checks}


def dry_run(out_dir, *, boot_draws=SYN_BOOT_DRAWS):
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="p0fix5c_fixture_")
    try:
        fix = make_synthetic_fixture(tmp)
        dry_out = out_dir / "synthetic_out"
        if dry_out.exists():
            shutil.rmtree(dry_out)
        run_vm(dry_out, "local-synthetic", 1,
               kernel_title="local-synthetic", input_root=str(Path(tmp)),
               gate=None, synthetic=True, enforce_pins=False,
               wall_cap_s=1800.0, cap_total_s=1800.0, workers=1,
               phash_workers=1, score_pins=None, proto_expected=None,
               boot_draws=int(boot_draws), boot_seed=BOOT_SEED, resume=False)
        val = validate_vm_outputs(dry_out, expect_cells=12)
        record = {
            "post_protocol_header": POST_HEADER,
            "banner": BANNER,
            "task": TASK_ID,
            "synthetic": True,
            "status": "PASS" if val["ok"] else "FAIL",
            "checks": val["checks"],
            "fixture": {k: fix[k] for k in ("n_patients", "n_images",
                                            "n_biopsied", "n_positive",
                                            "n_negative")},
            "boot_draws": int(boot_draws),
            "output_dir": str(dry_out),
        }
        write_json_atomic(out_dir / "dry_run_record.json", record)
        return record
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Pull verification / finalize (Mac)
# --------------------------------------------------------------------------- #
def _locate_pulled_out(pulled_root):
    pulled_root = Path(pulled_root)
    cands = []
    direct = pulled_root / "out"
    if direct.is_dir():
        cands.append(direct)
    for p in sorted(pulled_root.rglob("out")):
        if p.is_dir() and p not in cands:
            cands.append(p)
    if not cands and (pulled_root / SUBGROUPS_VM).is_file():
        cands.append(pulled_root)
    if not cands:
        raise P0Error("pulled_out_dir_missing", {})
    cands.sort(key=lambda p: (len(p.parts), str(p)))
    return cands[0]


def verify_pulled(pulled_root, *, expect_cells=12):
    pulled_root = Path(pulled_root)
    pout = _locate_pulled_out(pulled_root)
    allowed_out = {SUBGROUPS_VM, DUP_VM, COLLAPSE_VM, T8_VM, RESULT_NAME,
                   MANIFEST_NAME, EVENTS_NAME}
    bad_ext = (".npz", ".pt", ".pkl", ".npy", ".csv", ".parquet", ".zip",
               ".tar", ".gz", ".png", ".jpg", ".jpeg")
    problems = []
    actual = {}
    for p in sorted(pout.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(pout)).replace(os.sep, "/")
        if p.suffix.lower() in bad_ext:
            problems.append("forbidden_file_type:" + rel)
        actual[rel] = p
    for p in sorted(pulled_root.rglob("*")):
        if not p.is_file():
            continue
        if pout in p.parents:
            continue
        if p.suffix.lower() in bad_ext:
            problems.append("forbidden_file_type:" + p.name)
    manifest = json.loads((pout / MANIFEST_NAME).read_text(encoding="utf-8"))
    man_rel = {}
    for f in manifest.get("files", []):
        rel = f["path"]
        if rel.startswith("out/"):
            rel = rel[len("out/"):]
        man_rel[rel] = f
        p = pout / rel
        if not p.is_file():
            problems.append("missing:" + rel)
        elif p.stat().st_size != f["bytes"]:
            problems.append("bytes:" + rel)
        elif sha256_file(p) != f["sha256"]:
            problems.append("sha256:" + rel)
    summary = json.loads((pout / RESULT_NAME).read_text(encoding="utf-8"))
    cell_rels = set()
    for p in (pout / CELLS_DIRNAME).glob("*.json"):
        cell_rels.add(CELLS_DIRNAME + "/" + p.name)
    expected_set = set(man_rel) | {MANIFEST_NAME}
    if set(actual) != expected_set:
        problems.append("file_set_mismatch")
    if len(cell_rels) != int(expect_cells):
        problems.append("cell_count:%d" % len(cell_rels))
    if summary.get("status") != "OK":
        problems.append("summary_not_ok")
    for rel, p in actual.items():
        if rel.endswith(".json") or rel == EVENTS_NAME:
            try:
                if rel == EVENTS_NAME:
                    for line in p.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            json.loads(line)
                else:
                    json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                problems.append("invalid_json:" + rel)
    out = {
        "post_protocol_header": POST_HEADER,
        "banner": BANNER,
        "task": TASK_ID,
        "status": "OK" if not problems else "FAIL",
        "pulled_out_dir": str(pout),
        "n_files": len(actual),
        "n_cells": len(cell_rels),
        "problems": problems[:50],
        "checks": {
            "allowlist_ok": bool(not problems),
            "n_cells_ok": len(cell_rels) == int(expect_cells),
            "manifest_ok": bool(not any(
                x.startswith(("sha256:", "bytes:", "missing:"))
                for x in problems)),
            "summary_ok": summary.get("status") == "OK",
            "no_forbidden_types": bool(not any(
                x.startswith("forbidden_file_type")
                for x in problems)),
        },
        "pulled_summary_sha256": sha256_file(pout / RESULT_NAME),
        "pulled_manifest_sha256": sha256_file(pout / MANIFEST_NAME),
    }
    return out


def _fmt_num(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(float(v))
    return str(v)


def finalize(out_dir, *, pulled_dir=None, medcv=MEDCV, expect_cells=12):
    out_dir = Path(out_dir)
    medcv = Path(medcv)
    pulled_root = Path(pulled_dir) if pulled_dir else (out_dir / "pulled")
    vp = verify_pulled(pulled_root, expect_cells=expect_cells)
    if vp["status"] != "OK":
        raise P0Error("pull_verification_failed",
                      {"problems": vp["problems"]})
    pout = Path(vp["pulled_out_dir"])
    sub_vm = json.loads((pout / SUBGROUPS_VM).read_text(encoding="utf-8"))
    dup_vm = json.loads((pout / DUP_VM).read_text(encoding="utf-8"))
    col_vm = json.loads((pout / COLLAPSE_VM).read_text(encoding="utf-8"))
    t8_vm = json.loads((pout / T8_VM).read_text(encoding="utf-8"))
    manifest_vm = json.loads((pout / MANIFEST_NAME).read_text(
        encoding="utf-8"))
    final_dir = out_dir / "out"
    final_dir.mkdir(parents=True, exist_ok=True)

    # ---- local fix1 sources ----
    f1_sum_path = medcv / FIX1_T7_SUMMARY_REL
    f1_sum = json.loads(f1_sum_path.read_text(encoding="utf-8"))
    f1_sum_sha = sha256_file(f1_sum_path)
    f1_cell_map = {c["cell_id"]: c
                   for c in f1_sum.get("cells", [])
                   if isinstance(c, dict)}
    score_pins_local = collect_score_pins(medcv)
    proto_expected_local = collect_proto_expected(medcv)
    proto_boot_sources = {
        bb: {"local_path": PROTO_BOOT_RELS[bb],
             "sha256": sha256_file(medcv / PROTO_BOOT_RELS[bb])}
        for bb in BACKBONES
    }
    feature_manifests = collect_feature_manifests(medcv)

    # ---- subgroups.json ----
    sub = copy.deepcopy(sub_vm)
    sub["post_protocol_header"] = POST_HEADER
    sub["banner"] = BANNER
    local_score_sources = []
    for f in sub["sources"]["score_files"]:
        key = f["key"]
        bb = f["backbone"]
        salt = f["partition"]
        pool = f["pooling"]
        local_rel = "%s/%s__%s__%s.csv.gz" % (
            SCORE_DIRS[bb], bb, salt, pool)
        if score_pins_local.get(key) != f["sha256"]:
            raise P0Error("local_score_sha_mismatch", {"key": key})
        entry = dict(f)
        entry["local_path"] = local_rel
        entry["dataset_path"] = "%s/%s" % (SCORES_DATASET_REF, f["dataset_file"])
        entry["sha256_check_local_vs_vm"] = True
        local_score_sources.append(entry)
    sub["sources"]["score_files"] = local_score_sources
    sub["sources"]["protocol_bootstrap_expected_sources"] = proto_boot_sources
    sub["sources"]["fix1_protocol_bootstrap_values"] = proto_expected_local
    sub["sources"]["feature_manifests"] = feature_manifests
    sub["sources"]["metadata_local_note"] = (
        "metadata.csv stays on the VM/dataset; sha256 and bytes are recorded")
    sub_sha = write_json_atomic(final_dir / "subgroups.json", sub)

    # ---- dup_inner_grouped.json ----
    dup_rows = []
    fix1_cell_sources = {}
    dup_vm_sha = sha256_file(pout / DUP_VM)
    sub_vm_sha = sha256_file(pout / SUBGROUPS_VM)
    col_vm_sha = sha256_file(pout / COLLAPSE_VM)
    t8_vm_sha = sha256_file(pout / T8_VM)
    # Copy VM cell JSONs into the final out directory.
    dst_cells = final_dir / CELLS_DIRNAME
    if dst_cells.exists():
        shutil.rmtree(dst_cells)
    dst_cells.mkdir(parents=True, exist_ok=True)
    for p in sorted((pout / CELLS_DIRNAME).glob("*.json")):
        shutil.copyfile(p, dst_cells / p.name)
    for c in dup_vm["cells"]:
        cid = c["cell_id"]
        bb = c["backbone"]
        thr = int(c["threshold"])
        pool = c["pooling"]
        f1_cid = "group_aware__%s__t%d__%s" % (bb, thr, pool)
        f1_path = medcv / FIX1_T7_CELLS_REL / (f1_cid + ".json")
        if not f1_path.is_file():
            raise P0Error("fix1_t7_cell_missing", {"cell_id": f1_cid})
        f1_cell = json.loads(f1_path.read_text(encoding="utf-8"))
        f1_sha = sha256_file(f1_path)
        fix1_cell_sources[f1_cid] = {
            "local_path": "%s/%s.json" % (FIX1_T7_CELLS_REL, f1_cid),
            "sha256": f1_sha,
        }
        new_vals = {
            "A_auroc": float(c["arm_auroc"]["A"]),
            "B_auroc": float(c["arm_auroc"]["B"]),
            "C_auroc": float(c["arm_auroc"]["C"]),
            "A_restricted_auroc": float(c["arm_auroc"]["A_restricted"]),
            "delta_select": float(c["delta_select"]),
            "delta_images": float(c["delta_images"]),
            "delta_train": float(c["delta_train"]),
            "sensitivity_A": float(c["sensitivity_A"]),
            "specificity_A": float(c["specificity_A"]),
        }
        fix_vals = {
            "A_auroc": float(f1_cell["arms"]["A"]["auroc"]),
            "B_auroc": float(f1_cell["arms"]["B"]["auroc"]),
            "C_auroc": float(f1_cell["arms"]["C"]["auroc"]),
            "A_restricted_auroc": float(
                f1_cell["arms"]["A_restricted"]["auroc"]),
            "delta_select": float(
                f1_cell["primary_delta_select"]["point"]),
            "delta_images": float(
                f1_cell["secondary_deltas"]["delta_images"]["point"]),
            "delta_train": float(
                f1_cell["secondary_deltas"]["delta_train"]["point"]),
            "sensitivity_A": float(
                f1_cell["arms"]["A"]["sensitivity_at_spec_0_90"][
                    "sensitivity"]),
            "specificity_A": float(
                f1_cell["arms"]["A"]["sensitivity_at_spec_0_90"][
                    "achieved_specificity"]),
        }
        diff = {k: float(new_vals[k] - fix_vals[k]) for k in new_vals}
        lambdas_new_A = [float(x) for x in c["lambdas_A"]]
        lambdas_new_C = [float(x) for x in c["lambdas_C"]]
        lambdas_fix_A = [float(e["lambda"])
                         for e in f1_cell["arms"]["A"]["lambda_by_fold"]]
        lambdas_fix_C = [float(e["lambda"])
                         for e in f1_cell["arms"]["C"]["lambda_by_fold"]]
        # Identity checks computed here.
        ident_new = abs(new_vals["delta_select"] - (
            new_vals["A_auroc"] - new_vals["A_restricted_auroc"])) <= 1e-12
        ident_fix = abs(fix_vals["delta_select"] - (
            fix_vals["A_auroc"] - fix_vals["A_restricted_auroc"])) <= 1e-12
        if not (ident_new and ident_fix):
            raise P0Error("delta_select_identity_failed", {"cell_id": cid})
        if len(lambdas_new_A) != len(lambdas_new_C) or len(
                lambdas_new_A) != 5:
            raise P0Error("lambda_list_length", {"cell_id": cid})
        new_cell_rel = "out/%s/%s.json" % (CELLS_DIRNAME, cid)
        copied = final_dir / CELLS_DIRNAME / (cid + ".json")
        if not (copied.is_file()
                and sha256_file(copied) == c["json_sha256"]):
            raise P0Error("copied_cell_sha_mismatch", {"cell_id": cid})
        dup_rows.append({
            "cell_id": cid,
            "threshold": thr,
            "backbone": bb,
            "pooling": pool,
            "new": {
                **new_vals,
                "lambdas_A": lambdas_new_A,
                "lambdas_C": lambdas_new_C,
                "inner_grouped_cv_summary":
                    copy.deepcopy(c["inner_grouped_cv_summary"]),
            },
            "fix1_t7": {
                **fix_vals,
                "lambdas_A": lambdas_fix_A,
                "lambdas_C": lambdas_fix_C,
            },
            "difference_new_minus_fix1": diff,
            "lambda_A_changed_folds": int(sum(
                1 for a, b in zip(lambdas_new_A, lambdas_fix_A)
                if a != b)),
            "lambda_C_changed_folds": int(sum(
                1 for a, b in zip(lambdas_new_C, lambdas_fix_C)
                if a != b)),
            "checks": {
                "new_delta_select_identity": bool(ident_new),
                "fix1_delta_select_identity": bool(ident_fix),
            },
            "sources": {
                "new_vm_summary": {
                    "pulled_path": "out/" + DUP_VM,
                    "sha256": dup_vm_sha,
                },
                "new_vm_cell": {
                    "local_path": "runs/paper0/p0-fix5c/" + new_cell_rel,
                    "pulled_path": "out/" + CELLS_DIRNAME + "/" + cid + ".json",
                    "sha256": c["json_sha256"],
                },
                "fix1_cell": fix1_cell_sources[f1_cid],
            },
        })
    dup_rows.sort(key=lambda r: (r["threshold"], r["backbone"],
                                 r["pooling"]))
    dup = {
        "post_protocol_header": POST_HEADER,
        "banner": BANNER,
        "task": TASK_ID,
        "status": "OK",
        "items": "Item 2: group_aware duplicate sensitivity cells rerun with "
                 "INNER CV folds also grouped by duplicate component",
        "settings": {
            "thresholds": list(DUP_THRESHOLDS),
            "backbones": list(BACKBONES),
            "poolings": list(POOLINGS),
            "salt": SALT,
        },
        "outer_group_aware_fold_rule": GROUP_AWARE_OUTER_RULE,
        "inner_grouped_cv_rule": INNER_GROUP_RULE,
        "component_stats": copy.deepcopy(dup_vm["component_stats"]),
        "n_cells": len(dup_rows),
        "rows": dup_rows,
        "all_cells_ok": bool(dup_vm.get("all_cells_ok")),
        "checks": {
            "n_cells_12": len(dup_rows) == 12,
            "all_cells_ok": bool(dup_vm.get("all_cells_ok")),
            "all_identities_ok": bool(all(
                all(r["checks"].values()) for r in dup_rows)),
            "all_inner_grouped_no_cross": bool(all(
                r["new"]["inner_grouped_cv_summary"][
                    "n_components_spanning_inner_folds_grouped"] == 0
                for r in dup_rows)),
        },
        "sources": {
            "metadata_sha256": dup_vm.get("metadata_sha256"),
            "features": dup_vm.get("features") or {},
            "fix1_t7_dup_summary": {
                "local_path": FIX1_T7_SUMMARY_REL, "sha256": f1_sum_sha},
            "fix1_t7_cells": fix1_cell_sources,
            "vm_summary_sha256": vp.get("pulled_summary_sha256"),
            "vm_dup_summary_sha256": dup_vm_sha,
            "vm_subgroups_sha256": sub_vm_sha,
            "vm_collapse_audit_sha256": col_vm_sha,
            "vm_t8_groups_sha256": t8_vm_sha,
        },
    }
    dup_sha = write_json_atomic(final_dir / "dup_inner_grouped.json", dup)

    # ---- collapse_audit.json ----
    col = copy.deepcopy(col_vm)
    col["post_protocol_header"] = POST_HEADER
    col["banner"] = BANNER
    cross = {}
    dc_sources = {}
    for thr in col["thresholds"]:
        ts = str(thr)
        vm_t = col["by_threshold"][ts]
        f1_cid = "duplicate_collapsed__dinov2ref__t%d__max" % int(thr)
        f1_cell = f1_cell_map.get(f1_cid)
        if f1_cell is None:
            raise P0Error("fix1_t7_collapse_cell_missing", {"cell_id": f1_cid})
        f1_path = medcv / FIX1_T7_CELLS_REL / (f1_cid + ".json")
        if not f1_path.is_file():
            raise P0Error("fix1_t7_cell_file_missing", {"cell_id": f1_cid})
        f1_sha = sha256_file(f1_path)
        dc_sources[f1_cid] = {"local_path": "%s/%s.json" % (
            FIX1_T7_CELLS_REL, f1_cid), "sha256": f1_sha}
        cc = f1_cell["collapse_counts"]
        tga = f1_sum["threshold_group_aggregates"][ts]
        f1_dist = tga["group_size_distribution"]
        f1_largest = max(int(k) for k in f1_dist)
        cmp_fields = {
            "n_patients_label_changed": [
                vm_t["n_patients_label_changed"],
                int(cc["n_patient_label_changes_vs_original_cohort"])],
            "n_positive_to_negative": [
                vm_t["n_positive_to_negative"],
                int(cc["n_patient_label_changes_positive_to_negative"])],
            "largest_component_size": [
                vm_t["largest_component_size"], int(f1_largest)],
            "n_images_after": [
                vm_t["n_images_after"], int(cc["n_images_after"])],
            "n_patients_dropped": [
                vm_t["n_patients_dropped"], int(cc["n_patients_dropped"])],
            "n_images_dropped": [
                vm_t["n_images_dropped"], int(cc["n_images_dropped"])],
            "collapse_group_size_distribution": [
                vm_t["collapse_group_size_distribution"],
                dict(f1_dist)],
        }
        checks_t = {}
        values = {}
        for k, (got, want) in cmp_fields.items():
            eq = bool(got == want)
            checks_t[k + "_matches_fix1_t7"] = eq
            values[k] = {"new_vm": got, "fix1_t7": want, "match": eq}
        cross[ts] = {
            "fix1_cell_id": f1_cid,
            "fix1_cell_path": "%s/%s.json" % (FIX1_T7_CELLS_REL, f1_cid),
            "fix1_cell_sha256": f1_sha,
            "values": values,
            "checks": checks_t,
        }
        if not all(checks_t.values()):
            raise P0Error("collapse_cross_check_failed",
                          {"threshold": thr, "checks": checks_t})
    col["cross_check_fix1_t7"] = cross
    col["checks"]["all_threshold_checks_true"] = bool(
        all(all(v["checks"].values()) for v in cross.values()))
    col["sources"] = {
        "fix1_t7_dup_summary": {"local_path": FIX1_T7_SUMMARY_REL,
                                "sha256": f1_sum_sha},
        "fix1_t7_cells": dc_sources,
        "metadata_sha256": col_vm.get("metadata_sha256"),
        "metadata_bytes": col_vm.get("metadata_bytes"),
    }
    col_sha = write_json_atomic(final_dir / "collapse_audit.json", col)

    # ---- t8_cross_patient_groups.json ----
    t8 = copy.deepcopy(t8_vm)
    t8["post_protocol_header"] = POST_HEADER
    t8["banner"] = BANNER
    f1_near8 = f1_sum["threshold_group_aggregates"]["8"]["near"]
    t8_cross = {
        "fix1_t7_fields": {
            "n_groups_crossing_patients":
                int(f1_near8["n_groups_crossing_patients"]),
            "n_images_in_cross_patient_groups":
                int(f1_near8["n_images_in_cross_patient_groups"]),
        },
        "checks": {
            "n_groups_matches_fix1_t7": bool(
                t8["n_groups_crossing_patients"]
                == int(f1_near8["n_groups_crossing_patients"])),
            "n_images_matches_fix1_t7": bool(
                t8["n_images_in_cross_patient_groups"]
                == int(f1_near8["n_images_in_cross_patient_groups"])),
        },
    }
    if not all(t8_cross["checks"].values()):
        raise P0Error("t8_cross_check_failed", t8_cross)
    t8["cross_check_fix1_t7"] = t8_cross
    t8["sources"] = {
        "fix1_t7_dup_summary": {"local_path": FIX1_T7_SUMMARY_REL,
                                "sha256": f1_sum_sha},
        "metadata_sha256": t8_vm.get("metadata_sha256"),
        "metadata_bytes": t8_vm.get("metadata_bytes"),
    }
    t8_sha = write_json_atomic(final_dir / "t8_cross_patient_groups.json", t8)

    # ---- inputs_manifest.json ----
    emit_rec_path = out_dir / "emit_record.json"
    vm_payload_pins = {}
    if emit_rec_path.is_file():
        try:
            vm_payload_pins = {
                k: v.get("sha256") for k, v in (
                    json.loads(emit_rec_path.read_text(
                        encoding="utf-8")).get("payload_pins") or {}).items()
            }
        except (OSError, ValueError):
            vm_payload_pins = {}
    inputs = {
        "post_protocol_header": POST_HEADER,
        "banner": BANNER,
        "task": TASK_ID,
        "datasets": {
            "mirror": T9.MIRROR_DATASET_REF,
            "features": {
                "dinov2ref": T9.DINOV2REF_DATASET_REF,
                "clip": T9.CLIP_DATASET_REF,
                "convnext": T9.CONVNEXT_DATASET_REF,
            },
            "scores": SCORES_DATASET_REF,
        },
        "metadata": {"dataset": "p0author/wed4-b3-pad20-mirror",
                     "file": "metadata.csv",
                     "bytes": int(T9.METADATA_BYTES),
                     "sha256": T9.METADATA_SHA256},
        "feature_manifests": feature_manifests,
        "fix1_t7_dup_summary": {"local_path": FIX1_T7_SUMMARY_REL,
                                "sha256": f1_sum_sha},
        "fix1_t7_cells": {**fix1_cell_sources},
        "fix1_protocol_bootstrap": proto_boot_sources,
        "score_files_30": {
            key: {"local_path": "%s/%s.csv.gz" % (
                SCORE_DIRS[key.split("__")[0]], key.replace("__", "__")),
                "sha256": sha}
            for key, sha in sorted(score_pins_local.items())
        },
        "fix1_t7_collapse_cells": dc_sources,
        "scripts": {
            MODULE_REL: sha256_file(MEDCV / MODULE_REL),
            T9_REL: sha256_file(MEDCV / T9_REL),
            ENGINE_REL: sha256_file(MEDCV / ENGINE_REL),
        },
        "vm_payload_pins": vm_payload_pins,
        "module_sha256_note": (
            "vm_payload_pins are the sha256 of the modules actually run on "
            "the VM (from the v27 emit_record / kernel payload); scripts are "
            "the current local files. After the v27 run only Mac-side "
            "finalize / verify_final / table-rendering code changed; the VM "
            "analysis functions are byte-identical."),
    }
    # Fix score local_path names correctly (canonical .csv.gz names).
    for key in list(inputs["score_files_30"]):
        bb, salt, pool = key.split("__")
        inputs["score_files_30"][key]["local_path"] = "%s/%s__%s__%s.csv.gz" % (
            SCORE_DIRS[bb], bb, salt, pool)
    inputs_sha = write_json_atomic(final_dir / "inputs_manifest.json", inputs)

    # ---- tables.md ----
    md = _render_tables_md(sub, dup, col, t8, inputs,
                           {"subgroups.json": sub_sha,
                            "dup_inner_grouped.json": dup_sha,
                            "collapse_audit.json": col_sha,
                            "t8_cross_patient_groups.json": t8_sha,
                            "inputs_manifest.json": inputs_sha})
    md_path = final_dir / "tables.md"
    md_path.write_text(md, encoding="utf-8")
    md_sha = sha256_file(md_path)

    # ---- manifest.json ----
    files = []
    for p in sorted(final_dir.iterdir()):
        if p.is_file() and p.name != MANIFEST_NAME:
            files.append({"path": "out/" + p.name,
                          "bytes": int(p.stat().st_size),
                          "sha256": sha256_file(p)})
    for p in sorted((final_dir / CELLS_DIRNAME).glob("*.json")):
        files.append({"path": "out/" + CELLS_DIRNAME + "/" + p.name,
                      "bytes": int(p.stat().st_size),
                      "sha256": sha256_file(p)})
    manifest = {
        "post_protocol_header": POST_HEADER,
        "banner": BANNER,
        "task": TASK_ID,
        "status": "OK",
        "files": files,
        "n_files": len(files),
    }
    write_json_atomic(final_dir / MANIFEST_NAME, manifest)
    fman_sha = sha256_file(final_dir / MANIFEST_NAME)

    vf = verify_final(out_dir)
    record = {
        "post_protocol_header": POST_HEADER,
        "banner": BANNER,
        "task": TASK_ID,
        "status": "PASS" if vf["ok"] else "FAIL",
        "pull_verification": vp,
        "verify_final": vf,
        "files": {
            "out/subgroups.json": sub_sha,
            "out/dup_inner_grouped.json": dup_sha,
            "out/collapse_audit.json": col_sha,
            "out/t8_cross_patient_groups.json": t8_sha,
            "out/inputs_manifest.json": inputs_sha,
            "out/tables.md": md_sha,
            "out/manifest.json": fman_sha,
        },
    }
    write_json_atomic(out_dir / "finalize_record.json", record)
    return record


def _render_tables_md(sub, dup, col, t8, inputs, file_shas):
    L = []
    L.append("# p0-fix5c — " + POST_HEADER)
    L.append("")
    L.append("- **" + BANNER + "**")
    L.append("- Task: `p0-fix5c` (Paper 0, post-protocol; DEVIATIONS rows 7-8)")
    L.append("- All numbers below are printed at full float precision; the "
             "JSON files carry the same values with source tags and sha256.")
    L.append("- Result files: " + "; ".join(
        "`out/%s` sha256 `%s`" % (k, v)
        for k, v in sorted(file_shas.items())))
    L.append("")
    # 1. Subgroups
    L.append("## 1. Protocol subgroups (descriptive only, no inference)")
    L.append("")
    L.append("Rules: " + REGION_RULE)
    L.append("")
    L.append("Bootstrap: " + SUBGROUP_BOOT_RULE)
    L.append("")
    L.append("### 1a. AUROC by anatomical region (Arms A and A-restricted; "
             "max pooling; mean over p0-split-01..10)")
    L.append("")
    L.append("Source: `out/subgroups.json` sha256 `%s`; score files: 30 "
             "label-free per-patient score files from `%s` (sha256 listed "
             "in `out/subgroups.json` -> sources.score_files and in "
             "`out/inputs_manifest.json` -> score_files_30); metadata.csv "
             "sha256 `%s`." % (file_shas["subgroups.json"], SCORES_DATASET_REF,
                               T9.METADATA_SHA256))
    L.append("")
    L.append("| Arm | Region | n_pos | n_neg | Backbone | AUROC | 95% CI | "
             "n_used | n_dropped |")
    L.append("|---|---|---:|---:|---|---:|---|---:|---:|")
    for arm in ("A", "A_restricted"):
        tb = sub["tables"]["region_auroc"][arm]
        for cell in tb["kept_regions"] + ["other"]:
            blk = tb["cells"][cell]
            for bb in BACKBONES:
                e = blk["by_backbone"][bb]
                ci = ("[" + _fmt_num(e["ci"][0]) + ", "
                      + _fmt_num(e["ci"][1]) + "]") if e["ci"] else "null"
                L.append("| %s | %s | %d | %d | %s | %s | %s | %d | %d |" % (
                    arm, cell, blk["n_pos"], blk["n_neg"], bb,
                    _fmt_num(e["auroc"]), ci, e["n_used"], e["n_dropped"]))
    L.append("")
    for arm in ("A", "A_restricted"):
        tb = sub["tables"]["region_auroc"][arm]
        L.append("- Arm %s kept regions: %s; collapsed into 'other': %s" % (
            arm, ", ".join(tb["kept_regions"]) or "(none)",
            ", ".join(tb["collapsed_regions"]) or "(none)"))
    L.append("")
    L.append("### 1b. AUROC by Fitzpatrick type within the biopsied cohort "
             "(783 patients; max pooling; mean over p0-split-01..10)")
    L.append("")
    L.append("Rule: " + FITZ_RULE)
    L.append("")
    L.append("Source: `out/subgroups.json` sha256 `%s` (same score and "
             "metadata sources as 1a)." % file_shas["subgroups.json"])
    L.append("")
    fb = sub["tables"]["fitzpatrick_auroc_biopsied_cohort"]
    L.append("Arm A on the biopsied cohort equals Arm A-restricted: %s "
             "(max abs diff %s)." % (
                 _fmt_num(fb["arm_A_biopsied_cohort_equals_A_restricted"]),
                 _fmt_num(fb["max_abs_diff"])))
    L.append("")
    L.append("| Arm | Fitzpatrick | n_pos | n_neg | Backbone | AUROC | 95% CI | "
             "n_used | n_dropped |")
    L.append("|---|---|---:|---:|---|---:|---|---:|---:|")
    for arm in ("A_restricted", "A_biopsied_cohort"):
        cells = fb["arms"][arm]["cells"]
        for cat in fb["categories_in_order"]:
            blk = cells[cat]
            for bb in BACKBONES:
                e = blk["by_backbone"][bb]
                ci = ("[" + _fmt_num(e["ci"][0]) + ", "
                      + _fmt_num(e["ci"][1]) + "]") if e["ci"] else "null"
                L.append("| %s | %s | %d | %d | %s | %s | %s | %d | %d |" % (
                    arm, cat, blk["n_pos"], blk["n_neg"], bb,
                    _fmt_num(e["auroc"]), ci, e["n_used"], e["n_dropped"]))
    L.append("")
    L.append("### 1c. Removed vs retained negatives by region (n, mean Arm A "
             "score)")
    L.append("")
    L.append("Rule: " + NEG_TABLE_RULE)
    L.append("")
    L.append("Source: `out/subgroups.json` sha256 `%s` (score files and "
             "metadata as 1a)." % file_shas["subgroups.json"])
    L.append("")
    L.append("| Region | n_removed | n_retained | mean A removed denov2ref | "
             "mean A retained denov2ref | mean A removed clip | mean A "
             "retained clip | mean A removed convnext | mean A retained "
             "convnext |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    nt = sub["tables"]["region_negative_composition"]["regions"]
    for reg in sorted(nt):
        row = nt[reg]
        cells = [reg, str(row["n_removed"]), str(row["n_retained"])]
        for bb in BACKBONES:
            cells.append(_fmt_num(row["mean_arm_A_score"][bb]["removed"]))
            cells.append(_fmt_num(row["mean_arm_A_score"][bb]["retained"]))
        L.append("| " + " | ".join(cells) + " |")
    L.append("")
    # 2. Duplicate inner-grouped
    L.append("## 2. Duplicate group-aware rerun with inner-CV folds grouped "
             "by duplicate component (p0-split-01)")
    L.append("")
    L.append("Inner rule: " + INNER_GROUP_RULE)
    L.append("")
    L.append("Outer rule: " + GROUP_AWARE_OUTER_RULE)
    L.append("")
    L.append("Source: `out/dup_inner_grouped.json` sha256 `%s`; per-cell new "
             "outputs `out/dup_inner_grouped_cells/<cell>.json` (sha256 in "
             "the JSON); fix1 comparison values from "
             "`runs/paper0/fix1-t7/out/cells/group_aware__<bb>__t<T>__<pool>"
             ".json` (sha256 in `out/dup_inner_grouped.json` -> sources and "
             "`out/inputs_manifest.json`)." % file_shas["dup_inner_grouped.json"])
    L.append("")
    L.append("| Cell | new Δ_select | fix1 Δ_select | diff | new Δ_images | "
             "fix1 Δ_images | new Δ_train | fix1 Δ_train | new A | fix1 A | "
             "new A-restricted | fix1 A-restricted | new sens/spec A | "
             "fix1 sens/spec A | λ_A new | λ_A fix1 | inner groups split by "
             "old assigner | inner patients changed |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|")
    for r in dup["rows"]:
        n = r["new"]
        f = r["fix1_t7"]
        d = r["difference_new_minus_fix1"]
        ig = n["inner_grouped_cv_summary"]
        L.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | "
            "%s / %s | %s / %s | %s | %s | %d | %d |" % (
                r["cell_id"], _fmt_num(n["delta_select"]),
                _fmt_num(f["delta_select"]), _fmt_num(d["delta_select"]),
                _fmt_num(n["delta_images"]), _fmt_num(f["delta_images"]),
                _fmt_num(n["delta_train"]), _fmt_num(f["delta_train"]),
                _fmt_num(n["A_auroc"]), _fmt_num(f["A_auroc"]),
                _fmt_num(n["A_restricted_auroc"]),
                _fmt_num(f["A_restricted_auroc"]),
                _fmt_num(n["sensitivity_A"]), _fmt_num(n["specificity_A"]),
                _fmt_num(f["sensitivity_A"]), _fmt_num(f["specificity_A"]),
                ",".join(_fmt_num(x) for x in n["lambdas_A"]),
                ",".join(_fmt_num(x) for x in f["lambdas_A"]),
                int(ig["n_components_split_by_ungrouped_assigner"]),
                int(ig["n_patients_inner_fold_changed_vs_ungrouped"])))
    L.append("")
    L.append("All 12 cells: inner components spanning inner folds = 0; "
             "arm recount, fold counts, point identities and decomposition "
             "checks true; no protocol CI for single-partition cells (`ci` "
             "null with reason).")
    L.append("")
    # 3. Collapse audit
    L.append("## 3. Collapse audit (fix1-t7 duplicate rule)")
    L.append("")
    L.append("Rule: " + COLLAPSE_AUDIT_RULE)
    L.append("")
    L.append("Source: `out/collapse_audit.json` sha256 `%s`; cross-check "
             "against `runs/paper0/fix1-t7/out/dup_summary.json` sha256 "
             "`%s` and the 12 fix1-t7 cell JSONs (sha256 in the JSON)." % (
                 file_shas["collapse_audit.json"],
                 inputs["fix1_t7_dup_summary"]["sha256"]))
    L.append("")
    L.append("| T | collapse groups | largest component | patients label "
             "changed | positive→negative | negative→positive | fix1 "
             "cross-check |")
    L.append("|---:|---:|---:|---:|---:|---:|---|")
    for thr in col["thresholds"]:
        t = col["by_threshold"][str(thr)]
        cc = col["cross_check_fix1_t7"][str(thr)]
        L.append("| %d | %d | %d | %d | %d | %d | %s |" % (
            int(thr), t["n_collapse_groups"], t["largest_component_size"],
            t["n_patients_label_changed"], t["n_positive_to_negative"],
            t["n_negative_to_positive"],
            "PASS" if all(cc["checks"].values()) else "FAIL"))
    L.append("")
    L.append("Patients whose label changed (id only):")
    L.append("")
    L.append("| T | patient_id | before | after | direction |")
    L.append("|---:|---|---:|---:|---|")
    for thr in col["thresholds"]:
        t = col["by_threshold"][str(thr)]
        for ch in t["changed_patients"]:
            L.append("| %d | %s | %d | %d | %s |" % (
                int(thr), ch["patient_id"], ch["label_pre"],
                ch["label_post"], ch["direction"]))
    L.append("")
    # 4. T8 cross-patient groups
    L.append("## 4. T=8 cross-patient duplicate groups (id only; no images)")
    L.append("")
    L.append("Rule: " + T8_GROUP_RULE)
    L.append("")
    L.append("Source: `out/t8_cross_patient_groups.json` sha256 `%s`; "
             "cross-check vs `runs/paper0/fix1-t7/out/dup_summary.json` "
             "sha256 `%s` (%s)." % (
                 file_shas["t8_cross_patient_groups.json"],
                 inputs["fix1_t7_dup_summary"]["sha256"],
                 "PASS" if all(t8["cross_check_fix1_t7"]["checks"].values())
                 else "FAIL"))
    L.append("")
    L.append("| group_id | n_images | n_patients | patient_ids | image_ids | "
             "min_hamming | max_hamming | pair Hamming distances |")
    L.append("|---|---:|---:|---|---|---:|---:|---|")
    for g in t8["groups"]:
        imgs = ",".join(x["img_id"] for x in g["images"])
        pts = ",".join(g["patient_ids"])
        pair_str = "; ".join("%s-%s:%d" % (
            p["img_a"], p["img_b"], p["hamming"]) for p in g["pairs"])
        L.append("| %s | %d | %d | %s | %s | %s | %s | %s |" % (
            g["group_id"], g["n_images"], g["n_patients"], pts, imgs,
            _fmt_num(g["min_hamming"]), _fmt_num(g["max_hamming"]),
            pair_str))
    L.append("")
    L.append("## Sources (sha256)")
    L.append("")
    L.append("- module: `%s` `%s`" % (MODULE_REL,
                                      inputs["scripts"][MODULE_REL]))
    L.append("- engine: `%s` `%s`" % (T9_REL, inputs["scripts"][T9_REL]))
    L.append("- rob_engine: `%s` `%s`" % (ENGINE_REL,
                                          inputs["scripts"][ENGINE_REL]))
    L.append("- metadata.csv: `%s` (dataset only, not on Mac)" %
             T9.METADATA_SHA256)
    for bb in BACKBONES:
        fm = inputs["feature_manifests"][bb]
        L.append("- %s features: `%s` sha256 `%s`; manifest `%s` `%s`" % (
            bb, fm["feature_file"], fm["feature_sha256"],
            fm["manifest_rel"], fm["manifest_sha256"]))
    for key in sorted(inputs["score_files_30"]):
        e = inputs["score_files_30"][key]
        L.append("- score %s: `%s` `%s`" % (key, e["local_path"],
                                            e["sha256"]))
    L.append("- fix1-t7 dup_summary: `%s` `%s`" % (
        FIX1_T7_SUMMARY_REL, inputs["fix1_t7_dup_summary"]["sha256"]))
    for cid in sorted(inputs["fix1_t7_cells"]):
        e = inputs["fix1_t7_cells"][cid]
        L.append("- fix1-t7 cell %s: `%s` `%s`" % (
            cid, e["local_path"], e["sha256"]))
    for bb in BACKBONES:
        e = inputs["fix1_protocol_bootstrap"][bb]
        L.append("- fix1 protocol bootstrap %s: `%s` `%s`" % (
            bb, e["local_path"], e["sha256"]))
    L.append("")
    return "\n".join(L) + "\n"


def verify_final(out_dir):
    out_dir = Path(out_dir)
    final_dir = out_dir / "out"
    checks = {}
    sub = json.loads((final_dir / "subgroups.json").read_text(encoding="utf-8"))
    dup = json.loads((final_dir / "dup_inner_grouped.json").read_text(
        encoding="utf-8"))
    col = json.loads((final_dir / "collapse_audit.json").read_text(
        encoding="utf-8"))
    t8 = json.loads((final_dir / "t8_cross_patient_groups.json").read_text(
        encoding="utf-8"))
    inputs = json.loads((final_dir / "inputs_manifest.json").read_text(
        encoding="utf-8"))
    for name, obj in (("subgroups", sub), ("dup", dup), ("collapse", col),
                      ("t8", t8)):
        checks[name + "_header"] = obj.get("post_protocol_header") == POST_HEADER
        checks[name + "_banner"] = obj.get("banner") == BANNER
    md_text = (final_dir / "tables.md").read_text(encoding="utf-8")
    checks["tables_header"] = POST_HEADER in md_text
    forbidden_wording = "pre" + "-specified"
    texts = {p.name: p.read_text(encoding="utf-8")
             for p in final_dir.rglob("*")
             if p.is_file() and p.name != MANIFEST_NAME and p.suffix in (
                 ".json", ".md", ".txt")}
    checks["no_prespecified_wording"] = bool(all(
        forbidden_wording not in t.lower() for t in texts.values()))

    # ---- subgroups recomputation to full precision ----
    max_diff = 0.0
    recomp = 0
    ok = True
    boot_draws = int(sub["settings"]["bootstrap_draws"])
    for arm in ("A", "A_restricted"):
        tb = sub["tables"]["region_auroc"][arm]
        sum_pos = 0
        sum_neg = 0
        for cell in tb["kept_regions"] + ["other"]:
            blk = tb["cells"][cell]
            sum_pos += int(blk["n_pos"])
            sum_neg += int(blk["n_neg"])
            for bb in BACKBONES:
                e = blk["by_backbone"][bb]
                if e["auroc"] is None:
                    if any(v is not None for v in e["per_partition"].values()):
                        ok = False
                    continue
                m = float(np.mean([float(e["per_partition"][s])
                                   for s in sub["settings"]["partitions"]]))
                max_diff = max(max_diff, abs(m - float(e["auroc"])))
                recomp += 1
                ci = e["ci"]
                if ci is not None:
                    ok = ok and (float(ci[0]) <= float(ci[1]))
                ok = ok and (int(e["n_used"]) + int(e["n_dropped"])
                             == boot_draws)
        if arm == "A":
            ok = ok and (sum_pos == T9.EXPECTED_N_POSITIVE_PATIENTS
                         and sum_neg == T9.EXPECTED_N_NEGATIVE_PATIENTS)
        else:
            ok = ok and (sum_pos == T9.EXPECTED_N_POSITIVE_PATIENTS
                         and sum_neg == EXPECTED_REAL_COUNTS[
                             "n_biopsied_negative_patients"])
    fb = sub["tables"]["fitzpatrick_auroc_biopsied_cohort"]
    f_pos = 0
    f_neg = 0
    for arm in ("A_restricted", "A_biopsied_cohort"):
        for cat in fb["categories_in_order"]:
            blk = fb["arms"][arm]["cells"][cat]
            if arm == "A_restricted":
                f_pos += int(blk["n_pos"])
                f_neg += int(blk["n_neg"])
            for bb in BACKBONES:
                e = blk["by_backbone"][bb]
                if e["auroc"] is None:
                    continue
                m = float(np.mean([float(e["per_partition"][s])
                                   for s in sub["settings"]["partitions"]]))
                max_diff = max(max_diff, abs(m - float(e["auroc"])))
                recomp += 1
                ok = ok and (int(e["n_used"]) + int(e["n_dropped"])
                             == boot_draws)
    ok = ok and (f_pos == T9.EXPECTED_N_POSITIVE_PATIENTS
                 and f_neg == EXPECTED_REAL_COUNTS[
                     "n_biopsied_negative_patients"])
    checks["subgroups_recomputed_ok"] = bool(ok)
    checks["subgroups_recomputed_count"] = int(recomp)
    checks["subgroups_source_shas_ok"] = bool(all(
        (Path(MEDCV) / f["local_path"]).is_file()
        and sha256_file(Path(MEDCV) / f["local_path"]) == f["sha256"]
        for f in sub["sources"]["score_files"]))
    checks["subgroups_proto_regression_ok"] = bool(
        sub.get("protocol_bootstrap_regression_check") is None
        or all(v.get("ok") for v in
               sub["protocol_bootstrap_regression_check"].values()))
    # negative table totals
    nt = sub["tables"]["region_negative_composition"]["regions"]
    nr = sum(int(v["n_removed"]) for k, v in nt.items() if k != "all")
    nret = sum(int(v["n_retained"]) for k, v in nt.items() if k != "all")
    checks["neg_table_totals_ok"] = bool(
        nr == 590 and nret == 140
        and nt["all"]["n_removed"] == 590
        and nt["all"]["n_retained"] == 140)

    # ---- dup recomputation ----
    dup_ok = len(dup["rows"]) == 12
    diff_max = 0.0
    for r in dup["rows"]:
        n = r["new"]
        f = r["fix1_t7"]
        d = r["difference_new_minus_fix1"]
        for k in ("A_auroc", "B_auroc", "C_auroc", "A_restricted_auroc",
                  "delta_select", "delta_images", "delta_train",
                  "sensitivity_A", "specificity_A"):
            recomputed_diff = float(n[k]) - float(f[k])
            diff_max = max(diff_max, abs(recomputed_diff - float(d[k])))
            dup_ok = dup_ok and (recomputed_diff == float(d[k]))
        dup_ok = dup_ok and abs(float(n["delta_select"]) - (
            float(n["A_auroc"]) - float(n["A_restricted_auroc"]))) <= 1e-12
        dup_ok = dup_ok and len(n["lambdas_A"]) == 5
        dup_ok = dup_ok and len(n["lambdas_C"]) == 5
        dup_ok = dup_ok and len(f["lambdas_A"]) == 5
        dup_ok = dup_ok and int(n["inner_grouped_cv_summary"][
            "n_components_spanning_inner_folds_grouped"]) == 0
        # fix1 cell source sha verification
        fc = r["sources"]["fix1_cell"]
        p = Path(MEDCV) / fc["local_path"]
        dup_ok = dup_ok and p.is_file() and sha256_file(p) == fc["sha256"]
        new_cell = out_dir / "out" / CELLS_DIRNAME / (r["cell_id"] + ".json")
        dup_ok = dup_ok and new_cell.is_file() and (
            sha256_file(new_cell) == r["sources"]["new_vm_cell"]["sha256"])
    checks["dup_recomputed_ok"] = bool(dup_ok)
    checks["dup_diff_recompute_max_abs"] = float(diff_max)
    checks["dup_all_cell_checks"] = bool(
        all(all(r["checks"].values()) for r in dup["rows"]))

    # ---- collapse recomputation ----
    col_ok = True
    for thr in col["thresholds"]:
        t = col["by_threshold"][str(thr)]
        ch = t["changed_patients"]
        col_ok = col_ok and (
            t["n_patients_label_changed"] == len(ch))
        col_ok = col_ok and (
            t["n_positive_to_negative"] + t["n_negative_to_positive"]
            == len(ch))
        col_ok = col_ok and (
            max(int(k) for k in t["collapse_group_size_distribution"])
            == t["largest_component_size"])
        col_ok = col_ok and all(t["checks"].values())
        cc = col["cross_check_fix1_t7"][str(thr)]
        col_ok = col_ok and all(cc["checks"].values())
        p = Path(MEDCV) / cc["fix1_cell_path"]
        col_ok = col_ok and p.is_file() and sha256_file(p) == cc[
            "fix1_cell_sha256"]
    checks["collapse_recomputed_ok"] = bool(col_ok)

    # ---- t8 recomputation ----
    t8_ok = True
    ids = set()
    for g in t8["groups"]:
        t8_ok = t8_ok and g["n_images"] == len(g["images"])
        t8_ok = t8_ok and g["n_patients"] == len(g["patient_ids"])
        t8_ok = t8_ok and g["n_pairs"] == len(g["pairs"])
        t8_ok = t8_ok and g["n_pairs"] == (
            g["n_images"] * (g["n_images"] - 1) // 2)
        t8_ok = t8_ok and all(0 <= int(p["hamming"]) <= 64
                              for p in g["pairs"])
        t8_ok = t8_ok and (g["min_hamming"] == min(
            p["hamming"] for p in g["pairs"]))
        t8_ok = t8_ok and (g["max_hamming"] == max(
            p["hamming"] for p in g["pairs"]))
        t8_ok = t8_ok and g["n_patients"] >= 2
        t8_ok = t8_ok and g["group_id"] not in ids
        ids.add(g["group_id"])
    t8_ok = t8_ok and (sum(g["n_images"] for g in t8["groups"])
                       == t8["n_images_in_cross_patient_groups"])
    t8_ok = t8_ok and (len(t8["groups"])
                       == t8["n_groups_crossing_patients"])
    t8_ok = t8_ok and all(t8["checks"].values())
    t8_ok = t8_ok and all(t8["cross_check_fix1_t7"]["checks"].values())
    checks["t8_recomputed_ok"] = bool(t8_ok)

    # ---- manifest and source sha checks ----
    manifest = json.loads((final_dir / MANIFEST_NAME).read_text(
        encoding="utf-8"))
    man_ok = True
    listed = set()
    for f in manifest["files"]:
        rel = f["path"]
        if rel.startswith("out/"):
            rel = rel[len("out/"):]
        p = final_dir / rel
        listed.add(rel)
        man_ok = man_ok and p.is_file() and (
            p.stat().st_size == f["bytes"]) and (
            sha256_file(p) == f["sha256"])
    checks["final_manifest_ok"] = bool(man_ok)
    src_ok = True
    for key, e in inputs["score_files_30"].items():
        p = Path(MEDCV) / e["local_path"]
        src_ok = src_ok and p.is_file() and sha256_file(p) == e["sha256"]
    for key, e in inputs["fix1_t7_cells"].items():
        p = Path(MEDCV) / e["local_path"]
        src_ok = src_ok and p.is_file() and sha256_file(p) == e["sha256"]
    for bb, e in inputs["fix1_protocol_bootstrap"].items():
        p = Path(MEDCV) / e["local_path"]
        src_ok = src_ok and p.is_file() and sha256_file(p) == e["sha256"]
    checks["all_local_source_shas_ok"] = bool(src_ok)
    checks["all_passed"] = bool(all(
        bool(v) for v in checks.values() if isinstance(v, bool)))
    all_ok = bool(all(
        bool(v) for v in checks.values() if isinstance(v, bool)))
    out = {
        "post_protocol_header": POST_HEADER,
        "banner": BANNER,
        "task": TASK_ID,
        "status": "OK" if all_ok else "FAIL",
        "ok": all_ok,
        "checks": checks,
        "subgroups_mean_recompute_max_abs_diff": float(max_diff),
        "dup_diff_recompute_max_abs": float(diff_max),
    }
    write_json_atomic(out_dir / "verify_record.json", out)
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description="p0-fix5c Paper 0 post-protocol")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--slug")
    ap.add_argument("--version", type=int)
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--paths", nargs="*")
    ap.add_argument("--pulled", default=None)
    ap.add_argument("--boot-draws", type=int, default=SYN_BOOT_DRAWS)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.dry_run:
        rec = dry_run(out, boot_draws=args.boot_draws)
        print(json.dumps(rec, indent=2, sort_keys=True, default=str))
        return 0 if rec["status"] == "PASS" else 1
    if args.emit:
        if not args.slug or args.version is None:
            raise SystemExit("--emit requires --slug and --version")
        rec = emit_kernel(out, args.slug, args.version)
        print(json.dumps(rec, indent=2, sort_keys=True, default=str))
        return 0 if rec["checks"].get("ok") else 1
    if args.finalize:
        rec = finalize(out, pulled_dir=args.pulled)
        print(json.dumps({k: rec[k] for k in ("status", "files")},
                         indent=2, sort_keys=True, default=str))
        return 0 if rec["status"] == "PASS" else 1
    if args.verify:
        rec = verify_final(out)
        print(json.dumps(rec, indent=2, sort_keys=True, default=str))
        return 0 if rec["status"] == "OK" else 1
    if args.token_scan:
        paths = args.paths or [str(out), str(MEDCV / MODULE_REL)]
        scan = token_shape_scan_paths(paths)
        out.mkdir(parents=True, exist_ok=True)
        write_json_atomic(out / "token_scan.json", {
            "post_protocol_header": POST_HEADER,
            "banner": BANNER, "task": TASK_ID,
            "paths": paths, "scan": scan,
        })
        print(json.dumps(scan, indent=2, sort_keys=True))
        return 0 if int(scan.get("credential_hits", -1)) == 0 else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())

