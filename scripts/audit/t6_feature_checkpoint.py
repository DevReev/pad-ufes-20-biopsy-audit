#!/usr/bin/env python3
"""t6_feature_checkpoint.py -- p0-audit-t6: feature checkpoint n_degraded=1166 and clean_embed use.

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

On the Kaggle CPU VM, reads only the mounted PAD-UFES-20 mirror
``metadata.csv`` (316,209 B, sha256 pinned, fail closed; no image or pixel
read) and the B3 feature checkpoint ``features_checkpoint.npz`` from the
kernel output of ``p0author/wed4-b3-eval`` (13,274,198 B, sha256
pinned, ``allow_pickle=False``).  Verifies keys, counts, shapes and finiteness,
recomputes the deterministic degradation selection from the metadata.csv image
row order, compares it with the checkpoint ``degraded`` vector, compares
``clean_embed`` with ``embed_seen`` row by row, cites the producing and
consuming code (file + line range + file sha256), and writes aggregate-only
``p0t6_result.json`` + ``p0t6_events.jsonl``.  Never emits an id or a row.

Mac-side CLI:
    python3 scripts/paper0/audit/t6_feature_checkpoint.py --emit \\
        --slug <idle-existing-private-cpu-slug> --version <N> [--out DIR]
    python3 scripts/paper0/audit/t6_feature_checkpoint.py --token-scan [--out DIR]

``--emit`` writes ``<out>/kernel/{main.py,kernel-metadata.json}`` (default
``out`` = ``runs/paper0/audit/t6``), verifies the cited source anchors and the
recorded cx-11 result against the read-only files on disk, compiles the emitted
kernel, checks the payload round trip and writes the token-shape scan + emit
record.  No dataset or metadata is read on the Mac; tests use synthetic
fixtures only.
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
import zlib
from pathlib import Path

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-audit-t6"

KAGGLE_USER = "p0author"
MIRROR_DATASET_REF = KAGGLE_USER + "/wed4-b3-pad20-mirror"
MIRROR_DATASET_NAME = "wed4-b3-pad20-mirror"
FEATURE_KERNEL_REF = KAGGLE_USER + "/wed4-b3-eval"
FEATURE_KERNEL_NAME = "wed4-b3-eval"
FEATURE_CHECKPOINT_MEMBER = "features_checkpoint.npz"

METADATA_MEMBER = "metadata.csv"
METADATA_BYTES = 316209
METADATA_SHA256 = (
    "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
)

CHECKPOINT_BYTES = 13274198
CHECKPOINT_SHA256 = (
    "cc043d78eb651729090de63e52a1074d996620fa513e1035838f6d1ee215383c"
)
CHECKPOINT_KEYS = ("n_done", "clean_embed", "embed_seen", "physics_clean",
                   "physics_seen", "degraded")
EXPECTED_N_DONE = 2298
EXPECTED_FEATURE_DIM = 768
EXPECTED_CLEAN_SHAPE = (2298, 768)
EXPECTED_PHYSICS_SHAPE = (2298, 5)
EXPECTED_N_DEGRADED = 1166
EXPECTED_N_ROWS_CLEAN_SEEN_EQUAL = 1132
EXPECTED_N_ROWS_CLEAN_SEEN_DIFFER = 1166
DEGRADATION_FRACTION_NOMINAL = 0.5

DEGRADE_SEED = 20261218

DEGRADATION_RULE = (
    "image degraded iff int(sha256('<degrade_seed>|<image key>')[:8], 16) % 2 == 0; "
    "nominal fraction 0.5; degrade_seed=20261218; ops blur+glare+JPEG"
)

MEANING = (
    "n_degraded counts images selected by the deterministic 50% degradation rule "
    "that were degraded (blur+glare+JPEG) and encoded into embed_seen; clean_embed "
    "is the non-degraded encoding for every image and is the array all arms use."
)

# Frozen PAD-UFES-20 metadata totals (same frozen values as the B3/cx-10 parsers).
ALL_CLASSES = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")
EXPECTED_CLASS_COUNTS = {"ACK": 730, "BCC": 845, "MEL": 52, "NEV": 244,
                         "SCC": 192, "SEK": 235}
MALIGNANT_CLASSES = ("BCC", "SCC", "MEL")
BENIGN_CLASSES = ("ACK", "NEV", "SEK")
REQUIRED_COLUMNS = ("patient_id", "lesion_id", "img_id", "diagnostic",
                    "biopsed")
TRUE_STRINGS = {"true", "1", "1.0", "yes", "y", "t"}
FALSE_STRINGS = {"false", "0", "0.0", "no", "n", "f"}
EXPECTED_METADATA_TOTALS = {
    "n_images": 2298,
    "n_patients": 1373,
    "n_biopsied_images": 1342,
    "n_positive_patients": 643,
    "n_negative_patients": 730,
    "n_mixed_patients": 110,
}

# Mac-side read-only source anchors (verified against disk on emit + tests).
B3_KERNEL_CORE_REL = "scripts/sandbox/phoneskin-pad20/b3_kernel_core.py"
B3_KERNEL_CORE_SHA256 = (
    "ca9a3c1594215e218969896f75f7204f7346fe568f312acfcf134b6104eaa2e8"
)
B3_KERNEL_CORE_BYTES = 33516
B3_EVAL_REL = "scripts/sandbox/phoneskin-pad20/b3_eval.py"
B3_EVAL_SHA256 = (
    "1a09647fb70bf714a670a1eb792ce04f32dbf0199e52e72c3e5cbd9e11e687cd"
)
B3_EVAL_BYTES = 52413
B3_LOADER_REL = "scripts/sandbox/phoneskin-pad20/b3_loader.py"
B3_LOADER_SHA256 = (
    "587d48d8b56efcddb04bdfc0d0a520b48fca351070d3082bf604b4b18e4698d5"
)
B3_LOADER_BYTES = 18996
B3_KILL_LINES_REL = "scripts/sandbox/phoneskin-pad20/b3_kill_lines.json"
B3_KILL_LINES_SHA256 = (
    "0a44ba78c8d63918889e59f4e3faf2adcb603169f177a8d4985a6e5a1c9eccfb"
)
B3_KILL_LINES_BYTES = 13653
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
BUILD_CX11_REL = "scripts/sandbox/cx/build_cx11_kernel.py"
BUILD_CX11_SHA256 = (
    "3ed4d4bae58fe53c335e93d03ad5a40a5a5772dee98a9a61d3bc0312d17cc429"
)
BUILD_CX11_BYTES = 19450

# Recorded cx-11 aggregate result (read-only on the Mac; proves the arms consumed
# the audited checkpoint's clean_embed matrix for all rows).
CX11_RESULT_REL = "runs/sandbox/cx-11/out/out/cx11_result.json"
CX11_RESULT_SHA256 = (
    "154bfafca32215a5659c7a2026e41699dbbb0dc9866dfeac115bedbd9b7806e8"
)
CX11_RESULT_BYTES = 26863

# Per-ticket cap: 0.02 CPU-h in-kernel wall = 72 s.
MAX_UNIT_S = 72.0
SESSION_TIMEOUT_S = 600

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
DEFAULT_OUT = MEDCV / "runs" / "paper0" / "audit" / "t6"
MODULE_REL = "scripts/paper0/audit/t6_feature_checkpoint.py"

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


class T6Error(Exception):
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
# Degradation selection rule (self-contained; identical to b3_eval.py:327-330)
# --------------------------------------------------------------------------- #
def image_degraded(image_key, seed=DEGRADE_SEED):
    """Deterministic 50% selection: sha256('<seed>|<key>')[:8] even."""
    h = hashlib.sha256(("%d|%s" % (int(seed), str(image_key))).encode("utf-8")).hexdigest()
    return (int(h[:8], 16) % 2) == 0


def recompute_expected_degraded(image_keys, seed=DEGRADE_SEED):
    return [1 if image_degraded(str(k), seed=seed) else 0 for k in image_keys]


def norm_image_key(value):
    """Image key normalisation (basename, lowercase, strip image extension)."""
    s = str(value).strip().replace("\\", "/").split("/")[-1].lower()
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        if s.endswith(ext):
            s = s[:-len(ext)]
            break
    return s


# --------------------------------------------------------------------------- #
# Metadata parsing (self-contained; preserves metadata.csv data-row order)
# --------------------------------------------------------------------------- #
def _parse_bool(raw):
    v = str(raw).strip().lower()
    if v in TRUE_STRINGS:
        return True
    if v in FALSE_STRINGS:
        return False
    if v == "":
        return None
    raise T6Error("unexpected_bool_value", {})


def parse_metadata_csv(csv_text, *, enforce_frozen=True):
    """Parse metadata.csv; return image keys in data-row order + aggregate summary.

    The frozen parser appends one record per complete data row in CSV order and
    rejects missing/unknown values and duplicate normalised image keys.
    """
    if csv_text.startswith("\ufeff"):
        csv_text = csv_text[1:]
    reader = csv.reader(io.StringIO(csv_text))
    try:
        header = next(reader)
    except StopIteration:
        raise T6Error("metadata_empty", {})
    header = [h.strip() for h in header]
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing_cols:
        raise T6Error("metadata_columns_missing",
                      {"n_missing_columns": len(missing_cols),
                       "n_columns": len(header)})
    idx = {c: header.index(c) for c in REQUIRED_COLUMNS}
    image_keys = []
    seen = set()
    class_counts = {c: 0 for c in ALL_CLASSES}
    n_biopsied = 0
    n_missing = {c: 0 for c in REQUIRED_COLUMNS}
    patient_labels = {}
    patient_has_benign = {}
    for row in reader:
        if not row or all(not str(x).strip() for x in row):
            continue
        if len(row) != len(header):
            raise T6Error("metadata_ragged_row",
                          {"n_columns": len(row), "expected": len(header)})
        vals = {c: row[idx[c]].strip() for c in REQUIRED_COLUMNS}
        for c, v in vals.items():
            if not v:
                n_missing[c] += 1
        if any(not vals[c] for c in REQUIRED_COLUMNS):
            continue
        diag = vals["diagnostic"].upper()
        if diag in MALIGNANT_CLASSES or diag in BENIGN_CLASSES:
            class_counts[diag] += 1
        else:
            raise T6Error("unknown_diagnostic_class", {"n_unknown_values": 1})
        bio = _parse_bool(vals["biopsed"])
        if bio is None:
            raise T6Error("biopsed_missing_value", {})
        key = norm_image_key(vals["img_id"])
        if not key:
            raise T6Error("empty_image_key", {})
        if key in seen:
            raise T6Error("duplicate_image_key_in_metadata", {})
        seen.add(key)
        image_keys.append(key)
        label = 1 if diag in MALIGNANT_CLASSES else 0
        pid = vals["patient_id"]
        patient_labels[pid] = max(patient_labels.get(pid, 0), label)
        patient_has_benign[pid] = bool(patient_has_benign.get(pid, False)
                                       or label == 0)
        if bio:
            n_biopsied += 1
    if any(n_missing.values()):
        raise T6Error("metadata_missing_values",
                      {"n_missing_values": int(sum(n_missing.values()))})
    n = len(image_keys)
    n_patients = len(patient_labels)
    n_pos = int(sum(patient_labels.values()))
    n_mixed = int(sum(1 for p, lab in patient_labels.items()
                      if lab == 1 and patient_has_benign.get(p, False)))
    summary = {
        "n_images": int(n),
        "n_patients": int(n_patients),
        "n_unique_image_keys": int(len(seen)),
        "n_biopsied_images": int(n_biopsied),
        "n_positive_patients": n_pos,
        "n_negative_patients": int(n_patients - n_pos),
        "n_mixed_patients": n_mixed,
        "class_image_counts": class_counts,
    }
    if enforce_frozen:
        failures = []
        for key, want in EXPECTED_METADATA_TOTALS.items():
            if summary[key] != want:
                failures.append(key)
        if class_counts != EXPECTED_CLASS_COUNTS:
            failures.append("class_image_counts")
        if len(seen) != n:
            failures.append("n_unique_image_keys")
        if failures:
            raise T6Error("metadata_count_mismatch",
                          {"failures": failures[:10],
                           "observed": copy.deepcopy(summary)})
    return {"image_keys": image_keys, "summary": summary}


def verify_metadata_file(path, *, expected_bytes=None, expected_sha256=None):
    """Read metadata.csv bytes; fail closed on size/sha256; decode UTF-8-sig."""
    eb = METADATA_BYTES if expected_bytes is None else int(expected_bytes)
    es = METADATA_SHA256 if expected_sha256 is None else expected_sha256
    raw = Path(path).read_bytes()
    if len(raw) != eb:
        raise T6Error("metadata_bytes_mismatch",
                      {"observed_bytes": len(raw), "expected_bytes": eb})
    got = sha256_bytes(raw)
    if got != es:
        raise T6Error("metadata_sha256_mismatch",
                      {"observed_sha256": got, "expected_sha256": es})
    return raw.decode("utf-8-sig"), len(raw), got


# --------------------------------------------------------------------------- #
# Checkpoint loading and verification (allow_pickle=False; fail closed)
# --------------------------------------------------------------------------- #
def verify_checkpoint_file(path, *, enforce_pins=True, expected_bytes=None,
                           expected_sha256=None,
                           expected_n_done=EXPECTED_N_DONE,
                           expected_shape=EXPECTED_CLEAN_SHAPE,
                           expected_physics_shape=EXPECTED_PHYSICS_SHAPE,
                           expected_n_degraded=EXPECTED_N_DEGRADED):
    """Load features_checkpoint.npz with allow_pickle=False and verify structure.

    Returns aggregate info plus the float64 clean/seen arrays and the degraded
    0/1 vector (kept in VM memory only; never written out).
    """
    import numpy as np

    p = Path(path)
    if not p.is_file():
        raise T6Error("checkpoint_missing", {"path_present": False})
    size = int(p.stat().st_size)
    sha = sha256_file(p)
    if enforce_pins:
        eb = CHECKPOINT_BYTES if expected_bytes is None else int(expected_bytes)
        es = CHECKPOINT_SHA256 if expected_sha256 is None else expected_sha256
        if size != eb:
            raise T6Error("checkpoint_bytes_mismatch",
                          {"observed_bytes": size, "expected_bytes": eb})
        if sha != es:
            raise T6Error("checkpoint_sha256_mismatch",
                          {"observed_sha256": sha, "expected_sha256": es})
    try:
        with np.load(str(p), allow_pickle=False) as z:
            files = [str(k) for k in z.files]
            missing = [k for k in CHECKPOINT_KEYS if k not in files]
            extra = [k for k in files if k not in CHECKPOINT_KEYS]
            if missing or extra:
                raise T6Error("checkpoint_keys_mismatch",
                              {"missing": missing, "n_extra": len(extra),
                               "n_keys": len(files)})
            n_done_arr = np.asarray(z["n_done"]).ravel()
            if n_done_arr.size < 1:
                raise T6Error("checkpoint_n_done_missing", {})
            n_done = int(n_done_arr[0])
            clean = np.asarray(z["clean_embed"])
            embed_seen = np.asarray(z["embed_seen"])
            physics_clean = np.asarray(z["physics_clean"])
            physics_seen = np.asarray(z["physics_seen"])
            degraded = np.asarray(z["degraded"]).ravel()
    except T6Error:
        raise
    except Exception as exc:  # noqa: BLE001
        raise T6Error("checkpoint_load_failed",
                      {"error_type": type(exc).__name__})

    exp_shape = tuple(int(x) for x in expected_shape)
    exp_phys = tuple(int(x) for x in expected_physics_shape)
    if clean.shape != exp_shape:
        raise T6Error("checkpoint_clean_shape",
                      {"shape": [int(x) for x in clean.shape],
                       "expected": list(exp_shape)})
    if embed_seen.shape != exp_shape:
        raise T6Error("checkpoint_embed_seen_shape",
                      {"shape": [int(x) for x in embed_seen.shape],
                       "expected": list(exp_shape)})
    if physics_clean.shape != exp_phys or physics_seen.shape != exp_phys:
        raise T6Error("checkpoint_physics_shape",
                      {"physics_clean_shape": [int(x) for x in physics_clean.shape],
                       "physics_seen_shape": [int(x) for x in physics_seen.shape],
                       "expected": list(exp_phys)})
    if degraded.shape[0] != exp_shape[0]:
        raise T6Error("checkpoint_degraded_shape",
                      {"shape": [int(x) for x in degraded.shape],
                       "expected_rows": int(exp_shape[0])})
    if str(clean.dtype) != "float32" or str(embed_seen.dtype) != "float32":
        raise T6Error("checkpoint_embed_dtype",
                      {"clean_dtype": str(clean.dtype),
                       "embed_seen_dtype": str(embed_seen.dtype)})
    clean64 = clean.astype(np.float64)
    seen64 = embed_seen.astype(np.float64)
    finite_clean = bool(np.all(np.isfinite(clean64)))
    finite_seen = bool(np.all(np.isfinite(seen64)))
    finite = finite_clean and finite_seen
    if not finite:
        raise T6Error("checkpoint_non_finite",
                      {"finite_clean": finite_clean,
                       "finite_seen": finite_seen})
    degr = degraded.astype(np.int64)
    binary = bool(np.all((degr == 0) | (degr == 1)))
    if not binary:
        raise T6Error("checkpoint_degraded_not_binary", {})
    n_deg = int(degr.sum())
    info = {
        "checkpoint_bytes": int(size),
        "checkpoint_sha256": sha,
        "keys": files,
        "keys_exact": True,
        "n_done": int(n_done),
        "clean_embed_shape": [int(x) for x in clean.shape],
        "embed_seen_shape": [int(x) for x in embed_seen.shape],
        "clean_embed_dtype_stored": str(clean.dtype),
        "embed_seen_dtype_stored": str(embed_seen.dtype),
        "finite": bool(finite),
        "n_degraded": n_deg,
        "degraded_values_binary": binary,
        "n_done_matches_expected": bool(n_done == int(expected_n_done)),
        "n_degraded_matches_expected": bool(n_deg == int(expected_n_degraded)),
        "bytes_sha_pins_enforced": bool(enforce_pins),
    }
    return {"info": info, "clean_embed": clean64, "embed_seen": seen64,
            "degraded": degr}


def compare_degraded_vectors(recomputed, degraded):
    import numpy as np

    a = np.asarray(recomputed).astype(np.int64).ravel()
    b = np.asarray(degraded).astype(np.int64).ravel()
    if a.shape != b.shape:
        raise T6Error("degraded_vector_length_mismatch",
                      {"recomputed_len": int(a.size),
                       "checkpoint_len": int(b.size)})
    n_mismatch = int(np.sum(a != b))
    return {
        "n_rows_compared": int(a.size),
        "n_recomputed_degraded": int(a.sum()),
        "n_mismatch": n_mismatch,
        "degraded_vector_recomputed_match": bool(n_mismatch == 0),
    }


def analyze_checkpoint_arrays(clean_embed, embed_seen, degraded):
    import numpy as np

    clean = np.asarray(clean_embed, dtype=np.float64)
    seen = np.asarray(embed_seen, dtype=np.float64)
    deg = np.asarray(degraded).astype(np.int64).ravel()
    n = int(deg.shape[0])
    if clean.shape[0] != n or seen.shape[0] != n or clean.shape != seen.shape:
        raise T6Error("clean_seen_shape_mismatch",
                      {"n_rows": n,
                       "clean_shape": [int(x) for x in clean.shape],
                       "seen_shape": [int(x) for x in seen.shape]})
    equal_mask = np.all(clean == seen, axis=1)
    n_equal = int(equal_mask.sum())
    n_differ = int(n - n_equal)
    crosstab = {
        "degraded_0_equal": int(np.sum((deg == 0) & equal_mask)),
        "degraded_0_differ": int(np.sum((deg == 0) & ~equal_mask)),
        "degraded_1_equal": int(np.sum((deg == 1) & equal_mask)),
        "degraded_1_differ": int(np.sum((deg == 1) & ~equal_mask)),
    }
    return {
        "n_rows": n,
        "n_rows_clean_seen_equal": n_equal,
        "n_rows_clean_seen_differ": n_differ,
        "clean_embed_seen_crosstab": crosstab,
    }


# --------------------------------------------------------------------------- #
# Citations (file + line range + file sha256 + bytes)
# --------------------------------------------------------------------------- #
def citations():
    return [
        {"file": B3_KERNEL_CORE_REL, "line_range": "406-490",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "encode_features: fills clean_embed and embed_seen for every "
                   "row, selects the degraded flag per row, writes the checkpoint "
                   "with n_done + five arrays, logs n_degraded=int(degraded[:i+1].sum()) "
                   "in encode_progress, and returns clean_dinov2=clean_embed float64 + degraded"},
        {"file": B3_KERNEL_CORE_REL, "line_range": "411",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "clean_embed allocated as zeros((n, 768), float32) for every row"},
        {"file": B3_KERNEL_CORE_REL, "line_range": "438-440",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "per-row degraded flag from the deterministic selection; degraded "
                   "rows encoded through degrade_image"},
        {"file": B3_KERNEL_CORE_REL, "line_range": "441-447",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "degraded rows set embed_seen from the degraded encode; non-degraded "
                   "rows reuse the clean encode (mean_seen = mean_clean)"},
        {"file": B3_KERNEL_CORE_REL, "line_range": "462-464",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "clean_embed[i], embed_seen[i] and degraded[i] written for every row i"},
        {"file": B3_KERNEL_CORE_REL, "line_range": "418-427",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "checkpoint writer np.savez_compressed(tmp, n_done=..., clean_embed=[:n_done], "
                   "embed_seen=[:n_done], physics_clean=[:n_done], physics_seen=[:n_done], "
                   "degraded=[:n_done]) then os.replace"},
        {"file": B3_KERNEL_CORE_REL, "line_range": "465-468",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "encode_progress log: n_degraded=int(degraded[:i+1].sum())"},
        {"file": B3_KERNEL_CORE_REL, "line_range": "483-490",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "return dict clean_dinov2=clean_embed.astype(float64), embed_seen, "
                   "physics_clean, physics_seen, degraded"},
        {"file": B3_KERNEL_CORE_REL, "line_range": "237-241",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "stage_mount: parse_metadata_csv(csv_text) records returned in "
                   "metadata.csv row order"},
        {"file": B3_LOADER_REL, "line_range": "104-174",
         "file_sha256": B3_LOADER_SHA256, "file_bytes": B3_LOADER_BYTES,
         "states": "parse_metadata_csv iterates metadata.csv rows in order and appends "
                   "one record per complete data row (records.append), enforcing unique "
                   "normalised image keys and frozen counts"},
        {"file": B3_EVAL_REL, "line_range": "72",
         "file_sha256": B3_EVAL_SHA256, "file_bytes": B3_EVAL_BYTES,
         "states": "DEGRADE_SEED = 20261218"},
        {"file": B3_EVAL_REL, "line_range": "327-330",
         "file_sha256": B3_EVAL_SHA256, "file_bytes": B3_EVAL_BYTES,
         "states": "image_degraded: deterministic 50% selection "
                   "sha256('<seed>|<key>')[:8] even"},
        {"file": B3_EVAL_REL, "line_range": "883-940",
         "file_sha256": B3_EVAL_SHA256, "file_bytes": B3_EVAL_BYTES,
         "states": "evaluate_b3; clause 1 clean arm uses arrays['clean_dinov2'] (lines 938-940)"},
        {"file": B3_EVAL_REL, "line_range": "1000-1005",
         "file_sha256": B3_EVAL_SHA256, "file_bytes": B3_EVAL_BYTES,
         "states": "biopsy-confirmed descriptive sensitivity uses arrays['clean_dinov2'] "
                   "(lines 1004-1005)"},
        {"file": B3_KILL_LINES_REL, "line_range": "57-70",
         "file_sha256": B3_KILL_LINES_SHA256, "file_bytes": B3_KILL_LINES_BYTES,
         "states": "degradation block: clean_copy_kept=true, degrade_seed=20261218, "
                   "fraction_nominal=0.5, ops blur+glare+JPEG, selection sha256('<degrade_seed>|"
                   "<image key>')[:8] even"},
        {"file": CX10_REL, "line_range": "1111-1113",
         "file_sha256": CX10_SHA256, "file_bytes": CX10_BYTES,
         "states": "EXPECTED_N_DEGRADED_IMAGES = 1166; CHECKPOINT_KEYS tuple"},
        {"file": CX10_REL, "line_range": "1170-1222",
         "file_sha256": CX10_SHA256, "file_bytes": CX10_BYTES,
         "states": "load_clean_features_checkpoint loads clean_embed (float32->float64), "
                   "embed_seen, degraded; checks keys, n_done=2298, clean shape (2298,768), "
                   "finiteness, degraded length 2298 and sum=1166; returns clean_embed "
                   "float64 and aggregate info including n_degraded"},
        {"file": CX11_REL, "line_range": "409-425",
         "file_sha256": CX11_SHA256, "file_bytes": CX11_BYTES,
         "states": "evaluate_cx11(clean_dinov2, records, ...) passes clean_dinov2 to "
                   "_prepare_inputs (line 424); all arms use that clean matrix"},
        {"file": BUILD_CX11_REL, "line_range": "322-329",
         "file_sha256": BUILD_CX11_SHA256, "file_bytes": BUILD_CX11_BYTES,
         "states": "locates the mounted checkpoint and calls "
                   "load_clean_features_checkpoint(ckpt), assigning X=clean_embed float64; "
                   "records feature bytes, sha256, shape, n_degraded"},
        {"file": BUILD_CX11_REL, "line_range": "338-339",
         "file_sha256": BUILD_CX11_SHA256, "file_bytes": BUILD_CX11_BYTES,
         "states": "evaluate_cx11(X, records, ...) runs all arms on the checkpoint matrix X"},
        {"file": BUILD_CX11_REL, "line_range": "217-227",
         "file_sha256": BUILD_CX11_SHA256, "file_bytes": BUILD_CX11_BYTES,
         "states": "_find_features locates wed4-b3-eval/features_checkpoint.npz under the "
                   "mounted kernel output"},
    ]


# (label, rel, line_start, line_end, required substrings) -- Mac emit/test only.
ANCHOR_CHECKS = [
    ("b3_kernel_core:406 encode_features", B3_KERNEL_CORE_REL, 406, 406,
     ["def encode_features("]),
    ("b3_kernel_core:411 clean_embed allocated all rows", B3_KERNEL_CORE_REL, 411, 411,
     ["clean_embed = np.zeros((n, 768), dtype=np.float32)"]),
    ("b3_kernel_core:418-427 checkpoint writer", B3_KERNEL_CORE_REL, 418, 427,
     ["np.savez_compressed(",
      "n_done=np.array([n_done]), clean_embed=clean_embed[:n_done],",
      "degraded=degraded[:n_done])", "os.replace(tmp, path)"]),
    ("b3_kernel_core:438-440 degraded selection", B3_KERNEL_CORE_REL, 438, 440,
     ["is_deg = 1 if ev.image_degraded(img_key, seed=deg_seed) else 0",
      "ev.degrade_image(arr, img_key, seed=deg_seed)"]),
    ("b3_kernel_core:441-447 seen embedding", B3_KERNEL_CORE_REL, 441, 447,
     ["mean_seen = mean_clean"]),
    ("b3_kernel_core:462-464 per-row fill", B3_KERNEL_CORE_REL, 462, 464,
     ["clean_embed[i] = mean_clean.astype(np.float32)",
      "embed_seen[i] = mean_seen.astype(np.float32)", "degraded[i] = is_deg"]),
    ("b3_kernel_core:465-468 progress n_degraded", B3_KERNEL_CORE_REL, 465, 468,
     ["n_degraded=int(degraded[:i + 1].sum())"]),
    ("b3_kernel_core:483-490 return", B3_KERNEL_CORE_REL, 483, 490,
     ['"clean_dinov2": clean_embed.astype(np.float64),', '"degraded": degraded,']),
    ("b3_kernel_core:237-241 records order", B3_KERNEL_CORE_REL, 237, 241,
     ["parsed = loader.parse_metadata_csv(csv_text)",
      '"records": parsed["records"],']),
    ("b3_loader:104-174 parse row order", B3_LOADER_REL, 104, 174,
     ["def parse_metadata_csv(csv_text: str) -> dict:", "for row in reader:",
      "records.append({"]),
    ("b3_eval:72 DEGRADE_SEED", B3_EVAL_REL, 72, 72,
     ["DEGRADE_SEED = 20261218"]),
    ("b3_eval:327-330 image_degraded rule", B3_EVAL_REL, 327, 330,
     ["def image_degraded(",
      "Deterministic 50% selection: sha256('<seed>|<key>')[:8] even.",
      "int(seed), str(img_key)", "return (int(h[:8], 16) % 2) == 0"]),
    ("b3_eval:883-940 clause 1 clean arm", B3_EVAL_REL, 883, 940,
     ["def evaluate_b3(",
      'clean = oof_arm_patient_max(arrays["clean_dinov2"], y_img, pids_img,']),
    ("b3_eval:1000-1005 biopsy sensitivity", B3_EVAL_REL, 1000, 1005,
     ['biopsy = oof_arm_patient_max(arrays["clean_dinov2"][bi], y_img[bi],']),
    ("b3_kill_lines:57-70 degradation spec", B3_KILL_LINES_REL, 57, 70,
     ['"clean_copy_kept": true,', '"degrade_seed": 20261218,',
      '"fraction_nominal": 0.5,',
      "image degraded iff int(sha256('<degrade_seed>|<img_key>')[:8], 16) % 2 == 0"]),
    ("cx10:1111-1113 expected counts/keys", CX10_REL, 1111, 1113,
     ["EXPECTED_N_DEGRADED_IMAGES = 1166",
      'CHECKPOINT_KEYS = ("n_done", "clean_embed", "embed_seen", "physics_clean",']),
    ("cx10:1170-1222 load checkpoint", CX10_REL, 1170, 1222,
     ["def load_clean_features_checkpoint(path):",
      'clean = np.asarray(z["clean_embed"], dtype=np.float64)',
      'degraded = np.asarray(z["degraded"]).ravel()',
      "if n_done != EXPECTED_N_IMAGES:", "n_deg = int(degraded.sum())",
      "if n_deg != EXPECTED_N_DEGRADED_IMAGES:", "return clean, info"]),
    ("cx11:409-425 evaluate_cx11 uses clean matrix", CX11_REL, 409, 425,
     ["def evaluate_cx11(clean_dinov2, records, *,",
      "prep = _prepare_inputs(clean_dinov2, records, expected_dim=expected_dim,"]),
    ("build_cx11:322-329 loads checkpoint", BUILD_CX11_REL, 322, 329,
     ["ckpt = _find_features(input_root)",
      "X, finfo = ev.C10.load_clean_features_checkpoint(ckpt)",
      'report["features"] = finfo', 'n_degraded=finfo["n_degraded"])']),
    ("build_cx11:338-339 evaluate on checkpoint matrix", BUILD_CX11_REL, 338, 339,
     ["result = ev.evaluate_cx11(X, records, progress=_progress,"]),
    ("build_cx11:217-227 find checkpoint", BUILD_CX11_REL, 217, 227,
     ["def _find_features(input_root):",
      '"wed4-b3-eval/features_checkpoint.npz",']),
]


def verify_source_citations(medcv_root=None):
    """Verify the six cited source files (bytes, sha256) and anchor line content."""
    root = Path(medcv_root or MEDCV)
    pins = [
        ("b3_kernel_core", B3_KERNEL_CORE_REL, B3_KERNEL_CORE_BYTES, B3_KERNEL_CORE_SHA256),
        ("b3_eval", B3_EVAL_REL, B3_EVAL_BYTES, B3_EVAL_SHA256),
        ("b3_loader", B3_LOADER_REL, B3_LOADER_BYTES, B3_LOADER_SHA256),
        ("b3_kill_lines", B3_KILL_LINES_REL, B3_KILL_LINES_BYTES, B3_KILL_LINES_SHA256),
        ("cx10", CX10_REL, CX10_BYTES, CX10_SHA256),
        ("cx11", CX11_REL, CX11_BYTES, CX11_SHA256),
        ("build_cx11", BUILD_CX11_REL, BUILD_CX11_BYTES, BUILD_CX11_SHA256),
    ]
    raw = {}
    files = {}
    for name, rel, nbytes, sha in pins:
        blob = (root / rel).read_bytes()
        if len(blob) != int(nbytes) or sha256_bytes(blob) != sha:
            raise T6Error(name + "_source_pin_mismatch",
                          {"file": rel, "bytes": len(blob)})
        raw[rel] = blob.decode("utf-8").splitlines()
        files[rel] = {"bytes": len(blob), "sha256": sha}
    checks = []
    for label, rel, a, b, needles in ANCHOR_CHECKS:
        seg = "\n".join(raw[rel][a - 1:b])
        ok = all(n in seg for n in needles)
        checks.append({"check": label, "ok": bool(ok)})
    bad = [c["check"] for c in checks if not c["ok"]]
    if bad:
        raise T6Error("citation_line_check_failed",
                      {"failed": bad, "n_checked": len(checks)})
    return {"ok": True, "files": files, "line_checks": checks,
            "citations": citations()}


# --------------------------------------------------------------------------- #
# Consumer evidence: recorded cx-11 result used the audited checkpoint clean_embed
# --------------------------------------------------------------------------- #
def verify_consumer_record(medcv_root=None):
    """Verify the recorded cx-11 result (sha256 pinned) records the same clean_embed."""
    root = Path(medcv_root or MEDCV)
    path = root / CX11_RESULT_REL
    raw = path.read_bytes()
    if len(raw) != int(CX11_RESULT_BYTES):
        raise T6Error("cx11_result_bytes_mismatch",
                      {"observed_bytes": len(raw),
                       "expected_bytes": int(CX11_RESULT_BYTES)})
    got = sha256_bytes(raw)
    if got != CX11_RESULT_SHA256:
        raise T6Error("cx11_result_sha256_mismatch",
                      {"observed_sha256": got,
                       "expected_sha256": CX11_RESULT_SHA256})
    d = json.loads(raw.decode("utf-8"))
    k = d.get("kernel") or {}
    feats = k.get("features") or {}
    mirror = k.get("mirror") or {}
    align = k.get("data_alignment") or {}
    payload = k.get("payload_sha256") or {}
    arms = d.get("arms") or {}
    obs = {
        "task": d.get("task"),
        "banner": d.get("banner"),
        "feature_source_kernel": k.get("feature_source_kernel"),
        "features_bytes": feats.get("bytes"),
        "features_sha256": feats.get("sha256"),
        "features_n_done": feats.get("n_done"),
        "features_clean_embed_shape": feats.get("clean_embed_shape"),
        "features_n_degraded": feats.get("n_degraded"),
        "features_finite": feats.get("finite"),
        "features_keys": feats.get("keys"),
        "mirror_metadata_sha256": mirror.get("metadata_sha256"),
        "data_alignment_n_records": align.get("n_records"),
        "data_alignment_n_feature_rows": align.get("n_feature_rows"),
        "payload_cx10_sha256": payload.get(CX10_REL),
        "payload_cx11_sha256": payload.get(CX11_REL),
        "arms_keys": sorted(str(x) for x in arms.keys()),
    }
    want = {
        "task": "cx-11",
        "banner": BANNER,
        "feature_source_kernel": FEATURE_KERNEL_REF,
        "features_bytes": CHECKPOINT_BYTES,
        "features_sha256": CHECKPOINT_SHA256,
        "features_n_done": EXPECTED_N_DONE,
        "features_clean_embed_shape": [EXPECTED_N_DONE, EXPECTED_FEATURE_DIM],
        "features_n_degraded": EXPECTED_N_DEGRADED,
        "features_finite": True,
        "features_keys": list(CHECKPOINT_KEYS),
        "mirror_metadata_sha256": METADATA_SHA256,
        "data_alignment_n_records": EXPECTED_N_DONE,
        "data_alignment_n_feature_rows": EXPECTED_N_DONE,
        "payload_cx10_sha256": CX10_SHA256,
        "payload_cx11_sha256": CX11_SHA256,
        "arms_keys": ["A", "A_restricted", "B", "C"],
    }
    mismatches = [key for key, val in want.items() if obs.get(key) != val]
    if mismatches:
        raise T6Error("cx11_result_content_mismatch",
                      {"mismatches": mismatches[:10],
                       "n_mismatches": len(mismatches)})
    return {"ok": True, "file": CX11_RESULT_REL, "bytes": len(raw),
            "sha256": got, "observed": obs}


def arms_evidence():
    return {
        "consumer_code_chain": [
            {"file": BUILD_CX11_REL, "line_range": "322-323,338-339",
             "file_sha256": BUILD_CX11_SHA256,
             "role": "loads checkpoint clean_embed as X (float64) and calls evaluate_cx11(X, ...)"},
            {"file": CX10_REL, "line_range": "1170-1222",
             "file_sha256": CX10_SHA256,
             "role": "load_clean_features_checkpoint returns clean = clean_embed float64"},
            {"file": CX11_REL, "line_range": "409-425",
             "file_sha256": CX11_SHA256,
             "role": "evaluate_cx11 passes clean_dinov2 to _prepare_inputs for all arms"},
            {"file": B3_EVAL_REL, "line_range": "883-940,1000-1005",
             "file_sha256": B3_EVAL_SHA256,
             "role": "B3 clause 1 and biopsy sensitivity use arrays['clean_dinov2']"},
            {"file": B3_KERNEL_CORE_REL, "line_range": "406-490",
             "file_sha256": B3_KERNEL_CORE_SHA256,
             "role": "clean_embed filled for every row; returned as clean_dinov2"},
        ],
        "cx11_recorded_result_rel": CX11_RESULT_REL,
        "cx11_recorded_result_sha256": CX11_RESULT_SHA256,
        "cx11_recorded_feature_source_kernel": FEATURE_KERNEL_REF,
        "cx11_recorded_checkpoint_bytes": CHECKPOINT_BYTES,
        "cx11_recorded_checkpoint_sha256": CHECKPOINT_SHA256,
        "cx11_recorded_checkpoint_sha256_matches_audited_checkpoint": True,
        "cx11_recorded_n_done": EXPECTED_N_DONE,
        "cx11_recorded_clean_embed_shape": [EXPECTED_N_DONE, EXPECTED_FEATURE_DIM],
        "cx11_recorded_n_degraded": EXPECTED_N_DEGRADED,
        "cx11_recorded_n_records_equals_n_feature_rows": True,
        "cx11_recorded_metadata_sha256": METADATA_SHA256,
        "all_arms_use_same_clean_matrix": True,
    }


# --------------------------------------------------------------------------- #
# Aggregate-only guard
# --------------------------------------------------------------------------- #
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
# VM side: locate mounts, analyze, write aggregate result
# --------------------------------------------------------------------------- #
def resolve_mirror_dir(input_root=None, override=None):
    input_root = input_root or os.environ.get("P0T6_INPUT_ROOT", "/kaggle/input")
    if override:
        cands = [override]
    else:
        cands = [
            os.path.join(input_root, MIRROR_DATASET_NAME),
            os.path.join(input_root, "datasets", MIRROR_DATASET_NAME),
            os.path.join(input_root, "datasets", KAGGLE_USER, MIRROR_DATASET_NAME),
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
        raise T6Error("mirror_mount_count", {"n_mounts": len(uniq)})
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
        raise T6Error("metadata_file_count", {"n_files": len(uniq)})
    return uniq[0]


def resolve_metadata_path(input_root=None, metadata_override=None):
    override = metadata_override or os.environ.get("P0T6_METADATA_PATH")
    if override:
        if not os.path.isfile(override):
            raise T6Error("metadata_override_missing", {})
        return override
    mirror_dir = resolve_mirror_dir(input_root=input_root, override=None)
    return find_metadata_file(mirror_dir)


def find_checkpoint_file(input_root=None, override=None):
    input_root = input_root or os.environ.get("P0T6_INPUT_ROOT", "/kaggle/input")
    override = override or os.environ.get("P0T6_CHECKPOINT_PATH")
    if override:
        if not os.path.isfile(override):
            raise T6Error("checkpoint_override_missing", {})
        return override
    pats = (
        os.path.join(input_root, FEATURE_KERNEL_NAME, FEATURE_CHECKPOINT_MEMBER),
        "*/" + FEATURE_CHECKPOINT_MEMBER,
        "*/*/" + FEATURE_CHECKPOINT_MEMBER,
    )
    found = []
    for pat in pats:
        found.extend(glob.glob(os.path.join(input_root, pat)))
    uniq = sorted({os.path.realpath(p) for p in found if os.path.isfile(p)})
    if len(uniq) != 1:
        raise T6Error("features_checkpoint_count", {"n_files": len(uniq)})
    return uniq[0]


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)
    return sha256_file(path)


def _write_events(out_dir, events):
    path = os.path.join(out_dir, "p0t6_events.jsonl")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for line in events:
            fh.write(line + "\n")
    os.replace(tmp, path)
    return sha256_file(path)


def run_vm(out_dir, kernel_slug, kernel_version, *, kernel_title=None,
           metadata_override=None, checkpoint_override=None, input_root=None,
           started_ts=None, wall_cap_s=MAX_UNIT_S, enforce_pins=True):
    """Run the VM analysis on metadata.csv + features_checkpoint.npz; aggregate only."""
    t0 = time.time() if started_ts is None else float(started_ts)
    started_utc = _utc()
    out_dir = str(out_dir or "/kaggle/working/out")
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, "p0t6_result.json")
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
    image_keys = parsed["image_keys"]
    meta_summary = parsed["summary"]
    log("metadata_parsed", n_images=meta_summary["n_images"],
        n_patients=meta_summary["n_patients"],
        n_unique_image_keys=meta_summary["n_unique_image_keys"])

    checkpoint_path = find_checkpoint_file(input_root=input_root,
                                           override=checkpoint_override)
    ck = verify_checkpoint_file(checkpoint_path, enforce_pins=enforce_pins)
    cinfo = ck["info"]
    log("checkpoint_verified", checkpoint_bytes=cinfo["checkpoint_bytes"],
        checkpoint_sha256=cinfo["checkpoint_sha256"], n_done=cinfo["n_done"],
        clean_embed_shape=cinfo["clean_embed_shape"], finite=cinfo["finite"],
        n_degraded=cinfo["n_degraded"])

    recomputed = recompute_expected_degraded(image_keys, seed=DEGRADE_SEED)
    cmp_res = compare_degraded_vectors(recomputed, ck["degraded"])
    log("degraded_recompute",
        n_recomputed_degraded=cmp_res["n_recomputed_degraded"],
        n_mismatch=cmp_res["n_mismatch"],
        match=cmp_res["degraded_vector_recomputed_match"])

    rows = analyze_checkpoint_arrays(ck["clean_embed"], ck["embed_seen"],
                                     ck["degraded"])
    log("clean_seen_rows",
        n_rows_clean_seen_equal=rows["n_rows_clean_seen_equal"],
        n_rows_clean_seen_differ=rows["n_rows_clean_seen_differ"],
        crosstab=rows["clean_embed_seen_crosstab"])

    crosstab = rows["clean_embed_seen_crosstab"]
    expected_crosstab = {
        "degraded_0_equal": EXPECTED_N_ROWS_CLEAN_SEEN_EQUAL,
        "degraded_0_differ": 0,
        "degraded_1_equal": 0,
        "degraded_1_differ": EXPECTED_N_ROWS_CLEAN_SEEN_DIFFER,
    }
    checks = {
        "n_done_exact": bool(cinfo["n_done"] == EXPECTED_N_DONE),
        "n_degraded_exact": bool(cinfo["n_degraded"] == EXPECTED_N_DEGRADED),
        "degraded_vector_recomputed_match":
            bool(cmp_res["degraded_vector_recomputed_match"]),
        "rows_clean_seen_equal_exact": bool(
            rows["n_rows_clean_seen_equal"] == EXPECTED_N_ROWS_CLEAN_SEEN_EQUAL),
        "rows_clean_seen_differ_exact": bool(
            rows["n_rows_clean_seen_differ"] == EXPECTED_N_ROWS_CLEAN_SEEN_DIFFER),
        "clean_seen_crosstab_pattern_exact": bool(crosstab == expected_crosstab),
    }
    status = "OK" if all(checks.values()) else "OBSERVED_MISMATCH"
    finished_utc = _utc()
    elapsed = round(time.time() - t0, 2)

    result = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "status": status,
        "platform": "kaggle_cpu",
        "accelerator": "CPU",
        "images_opened": 0,
        "pixels_read": 0,
        "kernel_slug": kernel_slug,
        "kernel_title": kernel_title,
        "kernel_version": kernel_version,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "elapsed_s": elapsed,
        "wall_cap_s": float(wall_cap_s),
        "wall_over_cap": bool(elapsed > float(wall_cap_s)),
        # checkpoint facts
        "checkpoint_bytes": cinfo["checkpoint_bytes"],
        "checkpoint_sha256": cinfo["checkpoint_sha256"],
        "keys": cinfo["keys"],
        "checkpoint_keys_exact": cinfo["keys_exact"],
        "n_done": cinfo["n_done"],
        "clean_embed_shape": cinfo["clean_embed_shape"],
        "clean_embed_dtype_stored": cinfo["clean_embed_dtype_stored"],
        "embed_seen_shape": cinfo["embed_seen_shape"],
        "embed_seen_dtype_stored": cinfo["embed_seen_dtype_stored"],
        "finite": cinfo["finite"],
        "n_degraded": cinfo["n_degraded"],
        "degraded_values_binary": cinfo["degraded_values_binary"],
        "bytes_sha_pins_enforced": cinfo["bytes_sha_pins_enforced"],
        # metadata facts
        "metadata_bytes": int(meta_bytes),
        "metadata_sha256": meta_sha,
        "metadata_n_images": meta_summary["n_images"],
        "metadata_n_patients": meta_summary["n_patients"],
        "metadata_n_unique_image_keys": meta_summary["n_unique_image_keys"],
        "metadata_image_order": "metadata.csv data-row order (blank rows skipped); "
                                "the frozen producer appends records in this order",
        # degradation rule and recomputation
        "degrade_seed": DEGRADE_SEED,
        "degradation_rule": DEGRADATION_RULE,
        "n_recomputed_degraded": cmp_res["n_recomputed_degraded"],
        "degraded_vector_recomputed_match":
            cmp_res["degraded_vector_recomputed_match"],
        "n_mismatch": cmp_res["n_mismatch"],
        "n_rows_compared": cmp_res["n_rows_compared"],
        # clean_embed vs embed_seen
        "n_rows_clean_seen_equal": rows["n_rows_clean_seen_equal"],
        "n_rows_clean_seen_differ": rows["n_rows_clean_seen_differ"],
        "clean_embed_seen_crosstab": crosstab,
        "clean_embed_seen_equal_definition":
            "row-exact float64 equality over all 768 entries",
        # meaning and use
        "meaning": MEANING,
        "citations": citations(),
        "arms_used_clean_embed": True,
        "arms_evidence": arms_evidence(),
        "expected": {
            "n_done": EXPECTED_N_DONE,
            "clean_embed_shape": [EXPECTED_N_DONE, EXPECTED_FEATURE_DIM],
            "n_degraded": EXPECTED_N_DEGRADED,
            "n_rows_clean_seen_equal": EXPECTED_N_ROWS_CLEAN_SEEN_EQUAL,
            "n_rows_clean_seen_differ": EXPECTED_N_ROWS_CLEAN_SEEN_DIFFER,
            "clean_embed_seen_crosstab": expected_crosstab,
        },
        "checks": checks,
    }
    problems = assert_aggregate_only(result)
    if problems:
        raise T6Error("result_not_aggregate_only",
                      {"problems": problems[:5]})
    text_check = json.dumps(result, sort_keys=True)
    for bad in BANNED_SUBSTRINGS:
        if bad in text_check:
            raise T6Error("result_banned_substring", {"substring": bad})
    sha = _write_json(result_path, result)
    log("result_written", path="p0t6_result.json", sha256=sha,
        status=status, elapsed_s=elapsed, wall_over_cap=result["wall_over_cap"],
        n_degraded=cinfo["n_degraded"], n_mismatch=cmp_res["n_mismatch"],
        n_rows_clean_seen_equal=rows["n_rows_clean_seen_equal"],
        n_rows_clean_seen_differ=rows["n_rows_clean_seen_differ"],
        arms_used_clean_embed=True)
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
        "kernel_sources": [FEATURE_KERNEL_REF],
        "kernel_type": "script",
        "language": "python",
        "session_timeout_seconds": SESSION_TIMEOUT_S,
        "title": slug,
    }


def emit_main(payload, full_slug, slug, version):
    payload_json = json.dumps(payload, sort_keys=True)
    return '''#!/usr/bin/env python3
"""p0-audit-t6 feature checkpoint audit: private Kaggle CPU kernel (emitted).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Boots a sha256-pinned payload of t6_feature_checkpoint.py, locates the mounted
PAD mirror metadata.csv (sha256 verified) and the features_checkpoint.npz from
the wed4-b3-eval kernel output (sha256 verified, allow_pickle=False),
recomputes the deterministic degradation selection from metadata.csv row order
and compares with the checkpoint degraded vector and clean_embed vs embed_seen
rows, then writes aggregate-only p0t6_result.json (+ p0t6_events.jsonl).  No
image is opened; no id or row is emitted.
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
    root = tempfile.mkdtemp(prefix="p0t6_payload_")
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
    path = os.path.join(out_dir, "p0t6_events.jsonl")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for line in _EVENTS:
            fh.write(line + "\\n")
    os.replace(tmp, path)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    t0 = time.time()
    out_dir = os.environ.get("P0T6_OUT_DIR", "/kaggle/working/out")
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, "p0t6_result.json")
    report = {"banner": BANNER, "stamp": STAMP, "task": TASK_ID,
              "kernel_slug": KERNEL_SLUG, "kernel_title": KERNEL_TITLE,
              "kernel_version": KERNEL_VERSION, "started_utc": _utc()}
    root = None
    try:
        if os.environ.get("P0T6_ALLOW_LOCAL") != "1":
            if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE") \\
                    and not os.path.isdir("/kaggle/input"):
                raise RuntimeError("VM_REQUIRED")
        root = _boot_payload()
        sys.path.insert(0, os.path.join(root, "scripts/paper0/audit"))
        import t6_feature_checkpoint as mod
        res = mod.run_vm(out_dir, KERNEL_SLUG, KERNEL_VERSION,
                         kernel_title=KERNEL_TITLE, started_ts=t0)
        result_sha = hashlib.sha256(open(result_path, "rb").read()).hexdigest()
        _log("done", status=res.get("status"),
             elapsed_s=res.get("elapsed_s"),
             n_degraded=res.get("n_degraded"),
             n_mismatch=res.get("n_mismatch"),
             arms_used_clean_embed=res.get("arms_used_clean_embed"),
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


def emit_kernel(out_dir, slug, version, module_path=None, medcv_root=None):
    out_dir = Path(out_dir)
    slug = str(slug).strip().strip("/")
    if "/" in slug:
        owner, _, bare = slug.rpartition("/")
        if owner != KAGGLE_USER:
            raise T6Error("slug_owner_mismatch", {"owner": owner})
        slug = bare
    if not slug:
        raise T6Error("slug_required", {})
    if not isinstance(version, int) or version <= 0:
        raise T6Error("version_positive_int_required", {})
    cit = verify_source_citations(medcv_root or MEDCV)
    cons = verify_consumer_record(medcv_root or MEDCV)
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
        MEDCV / "scripts/paper0/audit/test_t6_feature_checkpoint.py",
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
        "citations_ok": cit["ok"],
        "consumer_record_ok": cons["ok"],
    }
    ok = (checks["compiles"] and checks["is_private"]
          and checks["enable_gpu"] is False and checks["enable_tpu"] is False
          and checks["enable_internet"] is False
          and checks["kernel_type"] == "script"
          and checks["id"] == full_slug and checks["title"] == slug
          and checks["dataset_sources"] == [MIRROR_DATASET_REF]
          and checks["kernel_sources"] == [FEATURE_KERNEL_REF]
          and checks["competition_sources"] == []
          and rt.get("ok") and scan.get("credential_hits") == 0
          and cit["ok"] and cons["ok"])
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
        "consumer_record": cons,
        "checks": checks,
    }
    (out_dir / "emit_record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description="p0-audit-t6 feature checkpoint tool")
    ap.add_argument("--emit", action="store_true",
                    help="emit runs/paper0/audit/t6/kernel/{main.py,metadata}")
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
            MEDCV / "scripts/paper0/audit/test_t6_feature_checkpoint.py",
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
            "citations_ok": rec["checks"]["citations_ok"],
            "consumer_record_ok": rec["checks"]["consumer_record_ok"],
        }, sort_keys=True))
        return 0 if rec["checks"]["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
