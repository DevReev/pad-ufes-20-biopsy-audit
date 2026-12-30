#!/usr/bin/env python3
"""t3_dinov2_verify.py -- p0-rob-t3: verify features_checkpoint.npz usable as-is + provenance manifest.

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

On the Kaggle CPU VM, reads only the mounted PAD-UFES-20 mirror
``metadata.csv`` (316,209 B, sha256 pinned, fail closed; image key order and
patient counts only -- diagnostic/biopsed columns are NEVER accessed, so
``labels_read = false``; no image or pixel read) and the B3 feature checkpoint
``features_checkpoint.npz`` from the kernel output of
``p0author/wed4-b3-eval`` (13,274,198 B, sha256 pinned,
``allow_pickle=False``).  Verifies the exact key set, counts, shapes, float32
dtype and finiteness, recomputes the deterministic degradation selection from
the metadata.csv data-row order, compares it with the checkpoint ``degraded``
vector, records the DINOv2-B/14 provenance (frozen pins from
b3_kill_lines.json, preprocessing from b3_kernel_core.py, n_failed), and
writes aggregate-only ``p0r3_manifest.json`` + ``p0r3_events.jsonl`` with
``usable_as_is``.  Never emits an id or a row.

Mac-side CLI:
    python3 scripts/paper0/rob/t3_dinov2_verify.py --dry-run --slug <idle-existing-private-cpu-slug> [--version N]
    python3 scripts/paper0/rob/t3_dinov2_verify.py --emit --slug <slug> --version <N> [--out DIR]
    python3 scripts/paper0/rob/t3_dinov2_verify.py --finalize --pulled <json> --slug <slug> --version <N>
    python3 scripts/paper0/rob/t3_dinov2_verify.py --token-scan [--out DIR]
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
import sys
import tempfile
import time
import zlib
from pathlib import Path

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-rob-t3"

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
EXPECTED_N_IMAGES = 2298
EXPECTED_N_PATIENTS = 1373

DEGRADE_SEED = 20261218
DEGRADATION_RULE = (
    "image degraded iff int(sha256('<degrade_seed>|<image key>')[:8], 16) % 2 == 0; "
    "nominal fraction 0.5; degrade_seed=20261218; ops blur+glare+JPEG"
)
KEY_NORMALISATION_RULE = (
    "basename (last path component, backslash treated as separator), lowercase, "
    "strip one image extension (.png/.jpg/.jpeg/.bmp/.webp)"
)

# DINOv2-B/14 frozen encoder pin (copied from b3_kill_lines.json:114-125;
# verified against that file pin + anchor lines on the Mac at emit/test).
MODEL_NAME = "dinov2_vitb14"
ENCODER_REPO = "facebookresearch/dinov2"
ENCODER_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
WEIGHTS_SHA256 = (
    "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"
)
WEIGHTS_URL = (
    "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth"
)
ENCODER_LICENCE = "Apache-2.0"
ENCODER_DIM = 768
ENCODER_INPUT_PX = 224
ENCODER_PATCH_GRID = "16x16x768"
ENCODER_FEATURES = "global mean of 16x16 patch tokens (x_norm_patchtokens), 768-d"

# Preprocessing (from b3_kernel_core.py:369-380,437).
PREPROC_LIBRARY = "PIL"
PREPROC_COLOUR = "RGB"
PREPROC_INPUT_PX = 224
PREPROC_MEAN = [0.485, 0.456, 0.406]
PREPROC_STD = [0.229, 0.224, 0.225]
PREPROC_SCALE = "float32 / 255.0 then (x - mean) / std"
PREPROC_FORWARD = (
    "model.forward_features(x) -> x_norm_patchtokens[0] (256, 768)"
)
PREPROC_PATCH_GRID = "16x16"
PREPROC_PATCH_TOKENS = 256
PREPROC_POOLING = "global mean over 16x16=256 patch tokens (axis=0)"
PREPROC_EMBED_DIM = 768

# Mac-side read-only source pins (verified against disk on emit + tests).
B3_KERNEL_CORE_REL = "scripts/sandbox/phoneskin-pad20/b3_kernel_core.py"
B3_KERNEL_CORE_SHA256 = (
    "ca9a3c1594215e218969896f75f7204f7346fe568f312acfcf134b6104eaa2e8"
)
B3_KERNEL_CORE_BYTES = 33516
B3_KILL_LINES_REL = "scripts/sandbox/phoneskin-pad20/b3_kill_lines.json"
B3_KILL_LINES_SHA256 = (
    "0a44ba78c8d63918889e59f4e3faf2adcb603169f177a8d4985a6e5a1c9eccfb"
)
B3_KILL_LINES_BYTES = 13653
B3_REPORT_REL = "runs/reports/tx-b3-2.md"
B3_REPORT_SHA256 = (
    "197de582b58f80306700224873ab4d61bfcf6c52ab7c7b7ced3ae554474ab722"
)
B3_REPORT_BYTES = 25672

# Per-ticket cap: 0.03 CPU-h in-kernel wall = 108 s.
MAX_UNIT_S = 108.0
SESSION_TIMEOUT_S = 600

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
DEFAULT_OUT = MEDCV / "runs" / "paper0" / "rob-t3"
MODULE_REL = "scripts/paper0/rob/t3_dinov2_verify.py"
TEST_REL = "scripts/paper0/rob/test_t3_dinov2_verify.py"
REPORT_REL = "runs/reports/p0-rob-t3.md"

# Public frozen pin literals that the shape-only scan may see as 40-hex.
PUBLIC_PIN_ALLOWLIST = {ENCODER_REVISION: "dino_v2_repo_commit"}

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
        r"KAGGLE_API_V1_TOKEN|HF_TOKEN|WANDB_API_KEY)\s*=\s*[\"']"
        r"(?!\$[\(\{])[^\"']{8,}[\"']"),
}

FORBIDDEN_KEYS = {
    "patient_id", "patient_ids", "patient_key", "unit_id", "unit_ids",
    "unit_hash", "case_id", "image_id", "image_ids", "image_key", "img_key",
    "img_id", "img_ids", "patient_keys", "lesion_id", "lesion_key",
    "slide_id", "instance_id", "score_rows", "oof_rows", "patient_clusters",
}
BANNED_SUBSTRINGS = ("patient_id", "lesion_id", "img_id", "img_key", "PAT_")

REQUIRED_COLUMNS = ("patient_id", "img_id")


class T3Error(Exception):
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
# Degradation selection rule and key normalisation
# --------------------------------------------------------------------------- #
def image_degraded(image_key, seed=DEGRADE_SEED):
    """Deterministic 50% selection: sha256('<seed>|<key>')[:8] even."""
    h = hashlib.sha256(
        ("%d|%s" % (int(seed), str(image_key))).encode("utf-8")
    ).hexdigest()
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
# Metadata parsing: image key order + patient count ONLY (no label columns)
# --------------------------------------------------------------------------- #
def parse_metadata_csv(csv_text):
    """Parse metadata.csv for image-key order and patient count.

    Reads only the ``patient_id`` and ``img_id`` columns; the diagnostic and
    biopsed columns are never accessed (labels_read=false).  Returns image keys
    in metadata.csv data-row order plus aggregate counts.
    """
    if csv_text.startswith("\ufeff"):
        csv_text = csv_text[1:]
    reader = csv.reader(io.StringIO(csv_text))
    try:
        header = next(reader)
    except StopIteration:
        raise T3Error("metadata_empty", {})
    header = [h.strip() for h in header]
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing_cols:
        raise T3Error("metadata_columns_missing",
                      {"n_missing_columns": len(missing_cols),
                       "n_columns": len(header)})
    idx = {c: header.index(c) for c in REQUIRED_COLUMNS}
    image_keys = []
    seen = set()
    patient_keys = set()
    for row in reader:
        if not row or all(not str(x).strip() for x in row):
            continue
        if len(row) != len(header):
            raise T3Error("metadata_ragged_row",
                          {"n_columns": len(row), "expected": len(header)})
        pid = row[idx["patient_id"]].strip()
        img = row[idx["img_id"]].strip()
        if not pid or not img:
            raise T3Error("metadata_missing_values", {})
        key = norm_image_key(img)
        if not key:
            raise T3Error("empty_image_key", {})
        if key in seen:
            raise T3Error("duplicate_image_key_in_metadata", {})
        seen.add(key)
        image_keys.append(key)
        patient_keys.add(pid)
    summary = {
        "n_images": int(len(image_keys)),
        "n_patients": int(len(patient_keys)),
        "n_unique_image_keys": int(len(seen)),
        "labels_columns_read": False,
    }
    return {"image_keys": image_keys, "summary": summary}


def verify_metadata_file(path, *, expected_bytes=None, expected_sha256=None):
    """Read metadata.csv bytes; fail closed on size/sha256; decode UTF-8-sig."""
    eb = METADATA_BYTES if expected_bytes is None else int(expected_bytes)
    es = METADATA_SHA256 if expected_sha256 is None else expected_sha256
    raw = Path(path).read_bytes()
    if len(raw) != eb:
        raise T3Error("metadata_bytes_mismatch",
                      {"observed_bytes": len(raw), "expected_bytes": eb})
    got = sha256_bytes(raw)
    if got != es:
        raise T3Error("metadata_sha256_mismatch",
                      {"observed_sha256": got, "expected_sha256": es})
    return raw.decode("utf-8-sig"), len(raw), got


# --------------------------------------------------------------------------- #
# Checkpoint loading and verification (allow_pickle=False; fail closed)
# --------------------------------------------------------------------------- #
def verify_checkpoint_file(path, *, expected_bytes=None, expected_sha256=None,
                           expected_shape=EXPECTED_CLEAN_SHAPE,
                           expected_physics_shape=EXPECTED_PHYSICS_SHAPE):
    """Load features_checkpoint.npz with allow_pickle=False and verify structure.

    Returns aggregate info plus the degraded 0/1 vector (kept in VM memory
    only; never written out).  Byte/sha256 pins are checked fail-closed before
    opening the archive.
    """
    import numpy as np

    p = Path(path)
    if not p.is_file():
        raise T3Error("checkpoint_missing", {"path_present": False})
    size = int(p.stat().st_size)
    sha = sha256_file(p)
    eb = CHECKPOINT_BYTES if expected_bytes is None else int(expected_bytes)
    es = CHECKPOINT_SHA256 if expected_sha256 is None else expected_sha256
    if size != eb:
        raise T3Error("checkpoint_bytes_mismatch",
                      {"observed_bytes": size, "expected_bytes": eb})
    if sha != es:
        raise T3Error("checkpoint_sha256_mismatch",
                      {"observed_sha256": sha, "expected_sha256": es})
    try:
        with np.load(str(p), allow_pickle=False) as z:
            files = [str(k) for k in z.files]
            missing = [k for k in CHECKPOINT_KEYS if k not in files]
            if missing or len(files) != len(CHECKPOINT_KEYS):
                raise T3Error("checkpoint_keys_mismatch",
                              {"n_missing": len(missing),
                               "n_keys": len(files)})
            n_done_arr = np.asarray(z["n_done"]).ravel()
            if n_done_arr.size < 1:
                raise T3Error("checkpoint_n_done_missing", {})
            n_done = int(n_done_arr[0])
            clean = np.asarray(z["clean_embed"])
            embed_seen = np.asarray(z["embed_seen"])
            physics_clean = np.asarray(z["physics_clean"])
            physics_seen = np.asarray(z["physics_seen"])
            degraded = np.asarray(z["degraded"]).ravel()
    except T3Error:
        raise
    except Exception as exc:  # noqa: BLE001
        raise T3Error("checkpoint_load_failed",
                      {"error_type": type(exc).__name__})

    exp_shape = tuple(int(x) for x in expected_shape)
    exp_phys = tuple(int(x) for x in expected_physics_shape)
    if clean.shape != exp_shape:
        raise T3Error("checkpoint_clean_shape",
                      {"shape": [int(x) for x in clean.shape],
                       "expected": list(exp_shape)})
    if embed_seen.shape != exp_shape:
        raise T3Error("checkpoint_embed_seen_shape",
                      {"shape": [int(x) for x in embed_seen.shape],
                       "expected": list(exp_shape)})
    if physics_clean.shape != exp_phys or physics_seen.shape != exp_phys:
        raise T3Error("checkpoint_physics_shape",
                      {"physics_clean_shape": [int(x) for x in physics_clean.shape],
                       "physics_seen_shape": [int(x) for x in physics_seen.shape],
                       "expected": list(exp_phys)})
    if degraded.shape[0] != exp_shape[0]:
        raise T3Error("checkpoint_degraded_shape",
                      {"shape": [int(x) for x in degraded.shape],
                       "expected_rows": int(exp_shape[0])})
    if str(clean.dtype) != "float32" or str(embed_seen.dtype) != "float32":
        raise T3Error("checkpoint_embed_dtype",
                      {"clean_dtype": str(clean.dtype),
                       "embed_seen_dtype": str(embed_seen.dtype)})
    finite_clean = bool(np.all(np.isfinite(clean)))
    if not finite_clean:
        raise T3Error("checkpoint_non_finite", {"finite_clean": finite_clean})
    degr = degraded.astype(np.int64)
    binary = bool(np.all((degr == 0) | (degr == 1)))
    if not binary:
        raise T3Error("checkpoint_degraded_not_binary", {})
    info = {
        "checkpoint_bytes": int(size),
        "checkpoint_sha256": sha,
        "keys": sorted(files),
        "keys_exact": True,
        "n_done": int(n_done),
        "clean_embed_shape": [int(x) for x in clean.shape],
        "embed_seen_shape": [int(x) for x in embed_seen.shape],
        "clean_embed_dtype_stored": str(clean.dtype),
        "embed_seen_dtype_stored": str(embed_seen.dtype),
        "finite": bool(finite_clean),
        "n_degraded": int(degr.sum()),
        "degraded_values_binary": binary,
    }
    return {"info": info, "degraded": degr}


def compare_degraded_vectors(recomputed, degraded, expected_n_rows=None):
    """Compare recomputed 0/1 selection with the checkpoint degraded vector."""
    import numpy as np

    a = np.asarray(recomputed).astype(np.int64).ravel()
    b = np.asarray(degraded).astype(np.int64).ravel()
    n_meta = int(a.size)
    n_ck = int(b.size)
    if expected_n_rows is not None and n_meta != int(expected_n_rows):
        raise T3Error("degraded_vector_length_mismatch",
                      {"recomputed_len": n_meta,
                       "expected_len": int(expected_n_rows)})
    if n_meta != n_ck:
        raise T3Error("degraded_vector_length_mismatch",
                      {"recomputed_len": n_meta, "checkpoint_len": n_ck})
    n_mismatch = int(np.sum(a != b))
    return {
        "n_rows_compared": n_meta,
        "n_recomputed_degraded": int(a.sum()),
        "n_mismatch": n_mismatch,
        "degraded_vector_recomputed_match": bool(n_mismatch == 0),
    }


# --------------------------------------------------------------------------- #
# Provenance blocks and citations (file + line range + file sha256 + bytes)
# --------------------------------------------------------------------------- #
def preprocessing_block():
    return {
        "library": PREPROC_LIBRARY,
        "colour": PREPROC_COLOUR,
        "resize_px": PREPROC_INPUT_PX,
        "resize_rule": "pil_img.convert('RGB').resize((224, 224))",
        "mean": list(PREPROC_MEAN),
        "std": list(PREPROC_STD),
        "scale_rule": PREPROC_SCALE,
        "forward": PREPROC_FORWARD,
        "patch_grid": PREPROC_PATCH_GRID,
        "patch_tokens": PREPROC_PATCH_TOKENS,
        "pooling": PREPROC_POOLING,
        "embedding_dim": PREPROC_EMBED_DIM,
        "citation_file": B3_KERNEL_CORE_REL,
        "citation_line_range": "369-380,437",
        "citation_file_sha256": B3_KERNEL_CORE_SHA256,
        "citation_file_bytes": B3_KERNEL_CORE_BYTES,
    }


def encoder_provenance_block():
    return {
        "model": MODEL_NAME,
        "architecture": "DINOv2-B/14",
        "licence": ENCODER_LICENCE,
        "repo": ENCODER_REPO,
        "revision": ENCODER_REVISION,
        "weights_sha256": WEIGHTS_SHA256,
        "weights_url": WEIGHTS_URL,
        "dim": ENCODER_DIM,
        "input_px": ENCODER_INPUT_PX,
        "patch_grid": ENCODER_PATCH_GRID,
        "features": ENCODER_FEATURES,
        "frozen_pin_citation": {
            "file": B3_KILL_LINES_REL,
            "line_range": "114-125",
            "file_sha256": B3_KILL_LINES_SHA256,
            "file_bytes": B3_KILL_LINES_BYTES,
        },
    }


def n_failed_block(n_done=None):
    searched = [
        {"file": B3_KERNEL_CORE_REL, "line_range": "406-490",
         "file_sha256": B3_KERNEL_CORE_SHA256,
         "file_bytes": B3_KERNEL_CORE_BYTES,
         "note": "encode_features has no per-image failure counter; any encode "
                 "exception raises StageAbort and aborts the stage"},
        {"file": B3_REPORT_REL, "line_range": "58,79",
         "file_sha256": B3_REPORT_SHA256,
         "file_bytes": B3_REPORT_BYTES,
         "note": "tx-b3-2 report records v2 encode of 2,298 images (encode "
                 "1259.5 s) with no failed-image count"},
        {"file": B3_KILL_LINES_REL, "line_range": "114-125",
         "file_sha256": B3_KILL_LINES_SHA256,
         "file_bytes": B3_KILL_LINES_BYTES,
         "note": "encoder pin records no failure count"},
    ]
    out = {"value": "not_recorded", "searched": searched}
    if n_done is not None:
        out["n_done_equals_n_images"] = bool(int(n_done) == EXPECTED_N_IMAGES)
    return out


def citations():
    return [
        {"file": B3_KILL_LINES_REL, "line_range": "114-125",
         "file_sha256": B3_KILL_LINES_SHA256, "file_bytes": B3_KILL_LINES_BYTES,
         "states": "encoder_pin: model dinov2_vitb14 (DINOv2-B/14), Apache-2.0, "
                   "repo facebookresearch/dinov2 with frozen repo_commit, weights_sha256, "
                   "weights_url, dim 768, input_px 224, patch_grid 16x16x768, global "
                   "mean of 16x16 patch tokens (x_norm_patchtokens)"},
        {"file": B3_KILL_LINES_REL, "line_range": "57-70",
         "file_sha256": B3_KILL_LINES_SHA256, "file_bytes": B3_KILL_LINES_BYTES,
         "states": "degradation block: clean_copy_kept=true, degrade_seed=20261218, "
                   "fraction_nominal=0.5, ops blur+glare+JPEG, deterministic selection "
                   "sha256('<degrade_seed>|<image key>')[:8] even"},
        {"file": B3_KERNEL_CORE_REL, "line_range": "304-329",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "_tokens_from_forward_features: reads x_norm_patchtokens as "
                   "(256, 768) and x_norm_clstoken as (768,)"},
        {"file": B3_KERNEL_CORE_REL, "line_range": "340-386",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "make_real_encoder: weights sha256 verified, PIL RGB resize "
                   "224x224, ImageNet mean/std normalisation, forward_features, "
                   "report dim 768 patch_tokens 256 input_px 224"},
        {"file": B3_KERNEL_CORE_REL, "line_range": "369-370",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]"},
        {"file": B3_KERNEL_CORE_REL, "line_range": "373",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "PIL convert('RGB').resize((224, 224))"},
        {"file": B3_KERNEL_CORE_REL, "line_range": "379-380",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "model.forward_features(x) then _tokens_from_forward_features"},
        {"file": B3_KERNEL_CORE_REL, "line_range": "437",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "clean_embed row = mean of patch tokens over 16x16=256 tokens (axis=0), 768-d"},
        {"file": B3_KERNEL_CORE_REL, "line_range": "406-490",
         "file_sha256": B3_KERNEL_CORE_SHA256, "file_bytes": B3_KERNEL_CORE_BYTES,
         "states": "encode_features: fills clean_embed for every row, writes "
                   "features_checkpoint.npz with six keys (n_done, clean_embed, "
                   "embed_seen, physics_clean, physics_seen, degraded) and no "
                   "n_failed counter; any exception aborts the stage"},
        {"file": B3_REPORT_REL, "line_range": "58",
         "file_sha256": B3_REPORT_SHA256, "file_bytes": B3_REPORT_BYTES,
         "states": "tx-b3-2 v2 COMPLETE log: encoder DINOv2-B/14 weights sha256 "
                   "verified; encode 1259.5 s over 2,298 images; no failure count"},
        {"file": B3_REPORT_REL, "line_range": "79",
         "file_sha256": B3_REPORT_SHA256, "file_bytes": B3_REPORT_BYTES,
         "states": "tx-b3-2 data summary: 2,298 images; one clean encode pass plus "
                   "1,166 degraded seen encodings; no failed-image count recorded"},
    ]


ANCHOR_CHECKS = [
    ("b3_kill_lines:114-125 encoder_pin", B3_KILL_LINES_REL, 114, 125,
     ['"encoder_pin": {',
      '"features": "global mean of 16x16 patch tokens (x_norm_patchtokens), 768-d;',
      '"input_px": 224,', '"licence": "Apache-2.0",',
      '"model": "dinov2_vitb14",', '"patch_grid": "16x16x768",',
      '"repo_commit": "' + ENCODER_REVISION + '",',
      '"weights_sha256": "' + WEIGHTS_SHA256 + '",',
      '"weights_url": "' + WEIGHTS_URL + '"']),
    ("b3_kill_lines:57-70 degradation spec", B3_KILL_LINES_REL, 57, 70,
     ['"clean_copy_kept": true,', '"degrade_seed": 20261218,',
      '"fraction_nominal": 0.5,',
      "image degraded iff int(sha256('<degrade_seed>|<img_key>')[:8], 16) % 2 == 0"]),
    ("b3_kernel_core:304-329 patch tokens", B3_KERNEL_CORE_REL, 304, 329,
     ["def _tokens_from_forward_features(out):",
      'if "x_norm_patchtokens" not in out or "x_norm_clstoken" not in out:',
      'patch = np.asarray(_np(out["x_norm_patchtokens"]), dtype=np.float32)',
      "if patch.shape != (256, 768) or cls.shape != (768,):"]),
    ("b3_kernel_core:340-386 encoder", B3_KERNEL_CORE_REL, 340, 386,
     ["from PIL import Image", "def make_real_encoder(freeze_res, work_root):",
      "mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)",
      "std = np.array([0.229, 0.224, 0.225], dtype=np.float32)",
      'im = pil_img.convert("RGB").resize((224, 224))',
      "out = model.forward_features(x)",
      '"dim": 768, "patch_tokens": 256, "input_px": 224,']),
    ("b3_kernel_core:369-370 mean/std", B3_KERNEL_CORE_REL, 369, 370,
     ["mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)",
      "std = np.array([0.229, 0.224, 0.225], dtype=np.float32)"]),
    ("b3_kernel_core:373 PIL RGB resize 224", B3_KERNEL_CORE_REL, 373, 373,
     ['im = pil_img.convert("RGB").resize((224, 224))']),
    ("b3_kernel_core:379-380 forward_features", B3_KERNEL_CORE_REL, 379, 380,
     ["out = model.forward_features(x)",
      "return _tokens_from_forward_features(out)"]),
    ("b3_kernel_core:437 patch-token global mean", B3_KERNEL_CORE_REL, 437, 437,
     ['mean_clean = np.asarray(tok["patch"], dtype=np.float64).mean(axis=0)']),
    ("b3_kernel_core:406-490 encode_features + checkpoint", B3_KERNEL_CORE_REL, 406, 490,
     ["def encode_features(",
      "clean_embed = np.zeros((n, 768), dtype=np.float32)",
      "np.savez_compressed(",
      "n_done=np.array([n_done]), clean_embed=clean_embed[:n_done],",
      "degraded=degraded[:n_done])",
      '"clean_dinov2": clean_embed.astype(np.float64),',
      '"degraded": degraded,']),
    ("b3_report:58 v2 encode provenance", B3_REPORT_REL, 58, 58,
     ["encoder DINOv2-B/14 `cuda`, weights sha256 `0b8b82f85de91b42…` verified; "
      "encode 1259.5 s", "2,298 images"]),
    ("b3_report:79 encode provenance", B3_REPORT_REL, 79, 79,
     ["2,298 images", 'one clean encode pass + 1,166 degraded "seen" encodings']),
]


def verify_source_citations(medcv_root=None):
    """Verify cited source files (bytes, sha256) and anchor line content."""
    root = Path(medcv_root or MEDCV)
    pins = [
        ("b3_kernel_core", B3_KERNEL_CORE_REL, B3_KERNEL_CORE_BYTES,
         B3_KERNEL_CORE_SHA256),
        ("b3_kill_lines", B3_KILL_LINES_REL, B3_KILL_LINES_BYTES,
         B3_KILL_LINES_SHA256),
        ("b3_report", B3_REPORT_REL, B3_REPORT_BYTES, B3_REPORT_SHA256),
    ]
    raw = {}
    files = {}
    for name, rel, nbytes, sha in pins:
        blob = (root / rel).read_bytes()
        if len(blob) != int(nbytes) or sha256_bytes(blob) != sha:
            raise T3Error(name + "_source_pin_mismatch",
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
        raise T3Error("citation_line_check_failed",
                      {"failed": bad, "n_checked": len(checks)})
    return {"ok": True, "files": files, "line_checks": checks,
            "citations": citations(),
            "provenance": {
                "encoder": encoder_provenance_block(),
                "preprocessing": preprocessing_block(),
                "n_failed": n_failed_block(),
            }}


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
    allowed = []
    n_checked = 0
    for name, text in texts.items():
        n_checked += 1
        for pat_name, pat in TOKEN_PATTERNS.items():
            for m in pat.finditer(text):
                span = m.group(0)
                if pat_name == "hex40" and span in PUBLIC_PIN_ALLOWLIST:
                    allowed.append({"file": name, "pattern": pat_name,
                                    "span_len": len(span),
                                    "allowlist": PUBLIC_PIN_ALLOWLIST[span]})
                    continue
                hits.append({"file": name, "pattern": pat_name,
                             "span_len": len(span)})
    return {"files_scanned": n_checked, "credential_hits": len(hits),
            "hits": hits[:20],
            "allowed_public_pin_hits": len(allowed),
            "allowed_public_pins": sorted(set(PUBLIC_PIN_ALLOWLIST.values())),
            "allowed_hits": allowed[:20],
            "token_files_opened": False}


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
# VM side: locate mounts, verify, write aggregate manifest
# --------------------------------------------------------------------------- #
def resolve_mirror_dir(input_root=None, override=None):
    input_root = input_root or os.environ.get("P0R3_INPUT_ROOT", "/kaggle/input")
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
    override = metadata_override or os.environ.get("P0R3_METADATA_PATH")
    if override:
        if not os.path.isfile(override):
            raise T3Error("metadata_override_missing", {})
        return override
    mirror_dir = resolve_mirror_dir(input_root=input_root, override=None)
    return find_metadata_file(mirror_dir)


def find_checkpoint_file(input_root=None, override=None):
    input_root = input_root or os.environ.get("P0R3_INPUT_ROOT", "/kaggle/input")
    override = override or os.environ.get("P0R3_CHECKPOINT_PATH")
    if override:
        if not os.path.isfile(override):
            raise T3Error("checkpoint_override_missing", {})
        return override
    pats = (
        os.path.join(input_root, FEATURE_KERNEL_NAME,
                     FEATURE_CHECKPOINT_MEMBER),
        "*/" + FEATURE_CHECKPOINT_MEMBER,
        "*/*/" + FEATURE_CHECKPOINT_MEMBER,
    )
    found = []
    for pat in pats:
        found.extend(glob.glob(os.path.join(input_root, pat)))
    uniq = sorted({os.path.realpath(p) for p in found if os.path.isfile(p)})
    if len(uniq) != 1:
        raise T3Error("features_checkpoint_count", {"n_files": len(uniq)})
    return uniq[0]


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)
    return sha256_file(path)


def _write_events(out_dir, events):
    path = os.path.join(out_dir, "p0r3_events.jsonl")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for line in events:
            fh.write(line + "\n")
    os.replace(tmp, path)
    return sha256_file(path)


def default_expected():
    return {
        "checkpoint_bytes": CHECKPOINT_BYTES,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "metadata_bytes": METADATA_BYTES,
        "metadata_sha256": METADATA_SHA256,
        "n_images": EXPECTED_N_IMAGES,
        "n_patients": EXPECTED_N_PATIENTS,
        "n_done": EXPECTED_N_DONE,
        "clean_embed_shape": list(EXPECTED_CLEAN_SHAPE),
        "n_degraded": EXPECTED_N_DEGRADED,
        "n_unique_image_keys": EXPECTED_N_IMAGES,
        "n_unjoined": 0,
        "n_mismatch": 0,
        "revision": ENCODER_REVISION,
        "weights_sha256": WEIGHTS_SHA256,
        "model": MODEL_NAME,
        "licence": ENCODER_LICENCE,
    }


def _encoder_pin_valid():
    ok = (
        MODEL_NAME == "dinov2_vitb14"
        and ENCODER_LICENCE == "Apache-2.0"
        and bool(re.fullmatch(r"[0-9a-f]{40}", ENCODER_REVISION))
        and bool(re.fullmatch(r"[0-9a-f]{64}", WEIGHTS_SHA256))
        and ENCODER_DIM == 768
        and ENCODER_INPUT_PX == 224
    )
    return bool(ok)


def _preprocessing_valid():
    return bool(
        PREPROC_LIBRARY == "PIL" and PREPROC_COLOUR == "RGB"
        and PREPROC_INPUT_PX == 224
        and PREPROC_MEAN == [0.485, 0.456, 0.406]
        and PREPROC_STD == [0.229, 0.224, 0.225]
        and PREPROC_PATCH_GRID == "16x16"
        and PREPROC_PATCH_TOKENS == 256
        and PREPROC_EMBED_DIM == 768
        and "global mean" in PREPROC_POOLING
    )


def run_vm(out_dir, kernel_slug, kernel_version, *, kernel_title=None,
           metadata_override=None, checkpoint_override=None, input_root=None,
           started_ts=None, wall_cap_s=MAX_UNIT_S, expected=None):
    """Verify metadata.csv + features_checkpoint.npz on the VM; aggregate only."""
    t0 = time.time() if started_ts is None else float(started_ts)
    started_utc = _utc()
    out_dir = str(out_dir or "/kaggle/working/out")
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "p0r3_manifest.json")
    events = []
    exp = default_expected()
    if expected:
        exp.update(expected)

    def log(event, **kw):
        rec = {"event": event, "ts": _utc(), "task": TASK_ID,
               "banner": BANNER}
        rec.update(kw)
        events.append(json.dumps(rec, sort_keys=True, default=str))
        print(events[-1], flush=True)

    log("start", kernel_slug=kernel_slug, kernel_title=kernel_title,
        kernel_version=kernel_version, wall_cap_s=wall_cap_s,
        labels_read=False, images_opened=0, pixels_read=0)

    metadata_path = resolve_metadata_path(input_root=input_root,
                                          metadata_override=metadata_override)
    csv_text, meta_bytes, meta_sha = verify_metadata_file(
        metadata_path, expected_bytes=exp["metadata_bytes"],
        expected_sha256=exp["metadata_sha256"])
    log("metadata_verified", metadata_bytes=meta_bytes,
        metadata_sha256=meta_sha, images_opened=0, pixels_read=0,
        labels_read=False)
    parsed = parse_metadata_csv(csv_text)
    image_keys = parsed["image_keys"]
    meta_summary = parsed["summary"]
    log("metadata_parsed", n_images=meta_summary["n_images"],
        n_patients=meta_summary["n_patients"],
        n_unique_image_keys=meta_summary["n_unique_image_keys"])

    checkpoint_path = find_checkpoint_file(input_root=input_root,
                                           override=checkpoint_override)
    ck = verify_checkpoint_file(
        checkpoint_path, expected_bytes=exp["checkpoint_bytes"],
        expected_sha256=exp["checkpoint_sha256"],
        expected_shape=tuple(exp["clean_embed_shape"]))
    cinfo = ck["info"]
    log("checkpoint_verified", checkpoint_bytes=cinfo["checkpoint_bytes"],
        checkpoint_sha256=cinfo["checkpoint_sha256"], n_done=cinfo["n_done"],
        clean_embed_shape=cinfo["clean_embed_shape"],
        finite=cinfo["finite"], n_degraded=cinfo["n_degraded"])

    recomputed = recompute_expected_degraded(image_keys, seed=DEGRADE_SEED)
    cmp_res = compare_degraded_vectors(recomputed, ck["degraded"],
                                       expected_n_rows=exp["n_images"])
    log("degraded_recompute",
        n_recomputed_degraded=cmp_res["n_recomputed_degraded"],
        n_mismatch=cmp_res["n_mismatch"],
        match=cmp_res["degraded_vector_recomputed_match"])

    n_unjoined = abs(int(meta_summary["n_images"]) - int(cinfo["n_done"]))
    checks = {
        "checkpoint_bytes_exact":
            bool(cinfo["checkpoint_bytes"] == int(exp["checkpoint_bytes"])),
        "checkpoint_sha256_exact":
            bool(cinfo["checkpoint_sha256"] == str(exp["checkpoint_sha256"])),
        "checkpoint_keys_exact": bool(cinfo["keys_exact"]),
        "clean_embed_shape_exact":
            bool(cinfo["clean_embed_shape"] == [int(x) for x in exp["clean_embed_shape"]]),
        "clean_embed_dtype_float32": bool(cinfo["clean_embed_dtype_stored"] == "float32"),
        "clean_embed_finite": bool(cinfo["finite"]),
        "n_done_exact": bool(cinfo["n_done"] == int(exp["n_done"])),
        "n_degraded_exact": bool(cinfo["n_degraded"] == int(exp["n_degraded"])),
        "metadata_bytes_exact": bool(int(meta_bytes) == int(exp["metadata_bytes"])),
        "metadata_sha256_exact": bool(meta_sha == str(exp["metadata_sha256"])),
        "metadata_n_images_exact":
            bool(meta_summary["n_images"] == int(exp["n_images"])),
        "metadata_n_patients_exact":
            bool(meta_summary["n_patients"] == int(exp["n_patients"])),
        "n_unique_image_keys_exact":
            bool(meta_summary["n_unique_image_keys"] == int(exp["n_unique_image_keys"])),
        "n_unjoined_zero": bool(n_unjoined == int(exp["n_unjoined"])),
        "n_mismatch_zero": bool(cmp_res["n_mismatch"] == int(exp["n_mismatch"])),
        "degraded_vector_recomputed_match":
            bool(cmp_res["degraded_vector_recomputed_match"]),
        "encoder_pin_valid": bool(_encoder_pin_valid()),
        "encoder_pin_matches_expected": bool(
            MODEL_NAME == exp["model"]
            and ENCODER_LICENCE == exp["licence"]
            and ENCODER_REVISION == exp["revision"]
            and WEIGHTS_SHA256 == exp["weights_sha256"]),
        "preprocessing_valid": bool(_preprocessing_valid()),
    }
    usable_as_is = bool(all(checks.values()))
    status = "OK" if usable_as_is else "USABLE_AS_IS_FALSE"
    finished_utc = _utc()
    elapsed = round(time.time() - t0, 2)

    manifest = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "status": status,
        "usable_as_is": usable_as_is,
        "platform": "kaggle_cpu",
        "accelerator": "CPU",
        "images_opened": 0,
        "pixels_read": 0,
        "labels_read": False,
        "kernel_slug": kernel_slug,
        "kernel_title": kernel_title,
        "kernel_version": kernel_version,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "elapsed_s": elapsed,
        "wall_cap_s": float(wall_cap_s),
        "wall_over_cap": bool(elapsed > float(wall_cap_s)),
        # checkpoint observed values
        "checkpoint_bytes": cinfo["checkpoint_bytes"],
        "checkpoint_sha256": cinfo["checkpoint_sha256"],
        "checkpoint_keys": cinfo["keys"],
        "checkpoint_keys_exact": bool(cinfo["keys_exact"]),
        "clean_embed_shape": cinfo["clean_embed_shape"],
        "clean_embed_dtype_stored": cinfo["clean_embed_dtype_stored"],
        "embed_seen_shape": cinfo["embed_seen_shape"],
        "embed_seen_dtype_stored": cinfo["embed_seen_dtype_stored"],
        "clean_embed_finite": bool(cinfo["finite"]),
        "n_done": cinfo["n_done"],
        "n_degraded": cinfo["n_degraded"],
        "degraded_values_binary": bool(cinfo["degraded_values_binary"]),
        "bytes_sha_pins_enforced": True,
        # metadata observed values and alignment
        "metadata_bytes": int(meta_bytes),
        "metadata_sha256": meta_sha,
        "metadata_n_images": meta_summary["n_images"],
        "n_images": meta_summary["n_images"],
        "n_patients": meta_summary["n_patients"],
        "n_unique_image_keys": meta_summary["n_unique_image_keys"],
        "n_unjoined": int(n_unjoined),
        "metadata_row_order": (
            "metadata.csv data-row order (blank rows skipped); checkpoint row i "
            "corresponds to metadata data row i"),
        "key_normalisation": KEY_NORMALISATION_RULE,
        # degradation rule and recomputation
        "degrade_seed": DEGRADE_SEED,
        "degradation_rule": DEGRADATION_RULE,
        "n_recomputed_degraded": cmp_res["n_recomputed_degraded"],
        "degraded_vector_recomputed_match":
            cmp_res["degraded_vector_recomputed_match"],
        "n_mismatch": cmp_res["n_mismatch"],
        "n_rows_compared": cmp_res["n_rows_compared"],
        # provenance
        "model": MODEL_NAME,
        "revision": ENCODER_REVISION,
        "weights_sha256": WEIGHTS_SHA256,
        "licence": ENCODER_LICENCE,
        "preprocessing": preprocessing_block(),
        "encoder_provenance": encoder_provenance_block(),
        "n_failed": "not_recorded",
        "n_failed_search": n_failed_block(n_done=cinfo["n_done"]),
        "citations": citations(),
        "expected": exp,
        "checks": checks,
    }
    problems = assert_aggregate_only(manifest)
    if problems:
        raise T3Error("manifest_not_aggregate_only", {"problems": problems[:5]})
    text_check = json.dumps(manifest, sort_keys=True)
    for bad in BANNED_SUBSTRINGS:
        if bad in text_check:
            raise T3Error("manifest_banned_substring", {"substring": bad})
    sha = _write_json(manifest_path, manifest)
    log("manifest_written", path="p0r3_manifest.json", sha256=sha,
        status=status, usable_as_is=usable_as_is, elapsed_s=elapsed,
        wall_over_cap=manifest["wall_over_cap"],
        n_degraded=cinfo["n_degraded"], n_mismatch=cmp_res["n_mismatch"],
        n_unjoined=int(n_unjoined))
    _write_events(out_dir, events)
    return manifest


# --------------------------------------------------------------------------- #
# Kernel emit / dry-run, finalize, token scan (Mac side)
# --------------------------------------------------------------------------- #
KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""p0-rob-t3 DINOv2 feature-checkpoint verify: private Kaggle CPU kernel (emitted).

Banner: __BANNER__
Stamp:  __STAMP__

Boots a sha256-pinned payload of t3_dinov2_verify.py, locates the mounted
PAD-UFES-20 mirror metadata.csv (sha256 verified) and features_checkpoint.npz
from the wed4-b3-eval kernel output (sha256 verified, allow_pickle=False),
recomputes the deterministic degradation selection from metadata.csv row order
and compares it with the checkpoint degraded vector, records the DINOv2-B/14
provenance, and writes aggregate-only p0r3_manifest.json (+ p0r3_events.jsonl).
No image is opened; no label column is read; no id or row is emitted.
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

BANNER = __BANNER__
STAMP = __STAMP__
TASK_ID = __TASK_ID__
KERNEL_SLUG = __KERNEL_SLUG__
KERNEL_TITLE = __KERNEL_TITLE__
KERNEL_VERSION = __KERNEL_VERSION__
MAX_UNIT_S = __MAX_UNIT_S__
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
    root = tempfile.mkdtemp(prefix="p0r3_payload_")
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
        fh.write("\n")
    os.replace(tmp, path)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    t0 = time.time()
    out_dir = os.environ.get("P0R3_OUT_DIR", "/kaggle/working/out")
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "p0r3_manifest.json")
    report = {"banner": BANNER, "stamp": STAMP, "task": TASK_ID,
              "kernel_slug": KERNEL_SLUG, "kernel_title": KERNEL_TITLE,
              "kernel_version": KERNEL_VERSION, "started_utc": _utc(),
              "usable_as_is": False}
    root = None
    try:
        if os.environ.get("P0R3_ALLOW_LOCAL") != "1":
            if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE") \
                    and not os.path.isdir("/kaggle/input"):
                raise RuntimeError("VM_REQUIRED")
        root = _boot_payload()
        sys.path.insert(0, os.path.join(root, "scripts/paper0/rob"))
        import t3_dinov2_verify as mod
        res = mod.run_vm(out_dir, KERNEL_SLUG, KERNEL_VERSION,
                         kernel_title=KERNEL_TITLE, started_ts=t0)
        manifest_sha = hashlib.sha256(open(manifest_path, "rb").read()).hexdigest()
        _log("done", status=res.get("status"),
             usable_as_is=res.get("usable_as_is"),
             elapsed_s=res.get("elapsed_s"),
             n_degraded=res.get("n_degraded"),
             n_mismatch=res.get("n_mismatch"),
             result_sha256=manifest_sha)
        return 0 if res.get("usable_as_is") else 1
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
            _write_json(manifest_path, report)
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


def emit_main(payload, full_slug, slug, version):
    payload_json = json.dumps(payload, sort_keys=True)
    return (KERNEL_TEMPLATE
            .replace("__BANNER__", repr(BANNER))
            .replace("__STAMP__", repr(STAMP))
            .replace("__TASK_ID__", repr(TASK_ID))
            .replace("__KERNEL_SLUG__", repr(full_slug))
            .replace("__KERNEL_TITLE__", repr(slug))
            .replace("__KERNEL_VERSION__", repr(int(version)))
            .replace("__MAX_UNIT_S__", repr(float(MAX_UNIT_S)))
            .replace("__PAYLOAD__", repr(payload_json)))


def payload_roundtrip_check(main_path, payload):
    text = Path(main_path).read_text(encoding="utf-8")
    m = re.search(r"^PAYLOAD = json\.loads\((.*)\)$", text, flags=re.M)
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


def _normalise_slug(slug):
    slug = str(slug).strip().strip("/")
    if "/" in slug:
        owner, _, bare = slug.rpartition("/")
        if owner != KAGGLE_USER:
            raise T3Error("slug_owner_mismatch", {"owner": owner})
        slug = bare
    if not slug:
        raise T3Error("slug_required", {})
    return slug


def _emit_at(out_dir, slug, version, module_path=None, medcv_root=None,
             mode="emit", dry_run=False):
    out_dir = Path(out_dir)
    bare = _normalise_slug(slug)
    if version is None:
        raise T3Error("version_required", {})
    if not isinstance(version, int) or version <= 0:
        raise T3Error("version_positive_int_required", {})
    cit = verify_source_citations(medcv_root or MEDCV)
    kdir = out_dir / "kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    payload = collect_payload(module_path=module_path)
    full_slug = KAGGLE_USER + "/" + bare
    text = emit_main(payload, full_slug, bare, version)
    main_path = kdir / "main.py"
    main_path.write_text(text, encoding="utf-8")
    meta = kernel_metadata(bare)
    meta_path = kdir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    py_compile.compile(str(main_path), doraise=True)
    rt = payload_roundtrip_check(main_path, payload)
    scan_paths = [kdir, MEDCV / MODULE_REL, MEDCV / TEST_REL]
    if (MEDCV / REPORT_REL).is_file():
        scan_paths.append(MEDCV / REPORT_REL)
    scan = token_shape_scan_paths(scan_paths)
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
    }
    ok = (checks["compiles"] and checks["is_private"]
          and checks["enable_gpu"] is False and checks["enable_tpu"] is False
          and checks["enable_internet"] is False
          and checks["kernel_type"] == "script"
          and checks["id"] == full_slug and checks["title"] == bare
          and checks["dataset_sources"] == [MIRROR_DATASET_REF]
          and checks["kernel_sources"] == [FEATURE_KERNEL_REF]
          and checks["competition_sources"] == []
          and rt.get("ok") and scan.get("credential_hits") == 0
          and cit["ok"])
    checks["ok"] = bool(ok)
    record = {
        "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
        "mode": mode, "dry_run": bool(dry_run),
        "slug": bare, "kernel_slug": full_slug, "kernel_version": int(version),
        "max_unit_s": MAX_UNIT_S,
        "payload_pins": {r: {"sha256": m["sha256"], "bytes": m["bytes"]}
                         for r, m in payload.items()},
        "main_sha256": sha256_file(main_path),
        "metadata_sha256": sha256_file(meta_path),
        "metadata": meta,
        "citations": cit,
        "checks": checks,
    }
    (out_dir / "build_record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def dry_run(out_dir, slug, version, module_path=None, medcv_root=None):
    return _emit_at(out_dir, slug, version, module_path=module_path,
                    medcv_root=medcv_root, mode="dry_run", dry_run=True)


def emit_kernel(out_dir, slug, version, module_path=None, medcv_root=None):
    return _emit_at(out_dir, slug, version, module_path=module_path,
                    medcv_root=medcv_root, mode="emit", dry_run=False)


REQUIRED_MANIFEST_FIELDS = (
    "banner", "stamp", "task", "usable_as_is", "checkpoint_sha256", "revision",
    "weights_sha256", "preprocessing", "n_images", "n_failed", "checks",
)


def finalize_manifest(pulled, *, kernel_slug, kernel_version):
    """Validate a pulled manifest and fill kernel slug/version; aggregate only."""
    if not isinstance(pulled, dict):
        raise T3Error("pulled_not_object", {})
    missing = [k for k in REQUIRED_MANIFEST_FIELDS if k not in pulled]
    if missing:
        raise T3Error("pulled_missing_fields", {"missing": missing})
    if pulled.get("banner") != BANNER or pulled.get("stamp") != STAMP:
        raise T3Error("pulled_banner_stamp_mismatch", {})
    checks = pulled.get("checks")
    if not isinstance(checks, dict) or not checks:
        raise T3Error("pulled_checks_missing", {})
    if not isinstance(pulled.get("usable_as_is"), bool):
        raise T3Error("pulled_usable_as_is_not_bool", {})
    if bool(pulled["usable_as_is"]) != bool(all(bool(v) for v in checks.values())):
        raise T3Error("pulled_usable_as_is_inconsistent", {})
    problems = assert_aggregate_only(pulled)
    if problems:
        raise T3Error("pulled_not_aggregate_only", {"problems": problems[:5]})
    text = json.dumps(pulled, sort_keys=True)
    for bad in BANNED_SUBSTRINGS:
        if bad in text:
            raise T3Error("pulled_banned_substring", {"substring": bad})
    out = json.loads(json.dumps(pulled))
    out["kernel_slug"] = str(kernel_slug)
    out["kernel_version"] = int(kernel_version)
    out["finalized_utc"] = _utc()
    return out


def _read_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_json_file(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, str(path))
    return sha256_file(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="p0-rob-t3 DINOv2 verify tool")
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--slug", default=None)
    ap.add_argument("--version", type=int, default=None)
    ap.add_argument("--pulled", default=None)
    ap.add_argument("--final-out", default=None)
    args = ap.parse_args(argv)
    if args.token_scan:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        paths = [out, MEDCV / MODULE_REL, MEDCV / TEST_REL]
        if (MEDCV / REPORT_REL).is_file():
            paths.append(MEDCV / REPORT_REL)
        scan = token_shape_scan_paths(paths)
        scan["scanned_utc"] = _utc()
        scan["banner"] = BANNER
        scan["stamp"] = STAMP
        (out / "token_scan.json").write_text(
            json.dumps(scan, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        print(json.dumps(scan, sort_keys=True))
        return 0 if scan["credential_hits"] == 0 else 1
    if args.dry_run:
        if not args.slug or args.version is None:
            ap.error("--dry-run requires --slug and --version")
        rec = dry_run(args.out, args.slug, args.version)
        print(json.dumps({
            "ok": rec["checks"]["ok"],
            "mode": rec["mode"],
            "kernel_slug": rec["kernel_slug"],
            "kernel_version": rec["kernel_version"],
            "main_sha256": rec["main_sha256"],
            "metadata_sha256": rec["metadata_sha256"],
            "payload_roundtrip": rec["checks"]["payload_roundtrip"]["ok"],
            "credential_hits": rec["checks"]["token_scan"]["credential_hits"],
            "citations_ok": rec["checks"]["citations_ok"],
        }, sort_keys=True))
        return 0 if rec["checks"]["ok"] else 1
    if args.emit:
        if not args.slug or args.version is None:
            ap.error("--emit requires --slug and --version")
        rec = emit_kernel(args.out, args.slug, args.version)
        print(json.dumps({
            "ok": rec["checks"]["ok"],
            "mode": rec["mode"],
            "kernel_slug": rec["kernel_slug"],
            "kernel_version": rec["kernel_version"],
            "main_sha256": rec["main_sha256"],
            "metadata_sha256": rec["metadata_sha256"],
            "payload_roundtrip": rec["checks"]["payload_roundtrip"]["ok"],
            "credential_hits": rec["checks"]["token_scan"]["credential_hits"],
            "citations_ok": rec["checks"]["citations_ok"],
        }, sort_keys=True))
        return 0 if rec["checks"]["ok"] else 1
    if args.finalize:
        if not args.pulled or not args.slug or args.version is None:
            ap.error("--finalize requires --pulled, --slug and --version")
        pulled = _read_json(args.pulled)
        out = finalize_manifest(pulled, kernel_slug=args.slug,
                                kernel_version=int(args.version))
        final_out = args.final_out or str(
            Path(args.out) / "out" / "p0r3_manifest.json")
        sha = _write_json_file(final_out, out)
        print(json.dumps({
            "ok": True, "final_out": str(final_out), "sha256": sha,
            "pulled_sha256": sha256_file(args.pulled),
            "kernel_slug": out["kernel_slug"],
            "kernel_version": out["kernel_version"],
            "usable_as_is": out["usable_as_is"],
            "status": out.get("status"),
        }, sort_keys=True))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
