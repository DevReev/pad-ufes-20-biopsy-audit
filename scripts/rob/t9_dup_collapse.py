#!/usr/bin/env python3
"""t9_dup_collapse.py -- p0-fix1-t7: duplicate sensitivity analyses complete.

Banner: Paper 0, frozen protocol v1.0; pre-specified analysis.
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Protocol section 4.2 item 5 (frozen v1.0): two duplicate sensitivity analyses,
(a) group-aware folds and (b) duplicate-collapsed, x the three protocol
backbones (dinov2ref, clip, convnext) x partition p0-split-01 x pHash thresholds
6, 8 and 10 (18 cells), both patient poolings (max, mean) = 36 result configs.

Runs on a private Kaggle CPU VM (enable_gpu false, enable_tpu false,
enable_internet false) mounting the PAD-UFES-20 mirror (metadata.csv + images)
and the three private feature datasets (dinov2ref, clip, convnext).  It
recomputes the audit t4 near-duplicate groups at threshold 8 and self-checks
the fold-independent audit aggregates before any analysis, then for each
threshold runs:
  (a) group-aware folds: patients sharing a duplicate group are joined into
      connected components; component fold = int(sha256(salt + '|' + min
      patient_id in component).hexdigest(), 16) % 5 (salt p0-split-01); the
      full cohort is evaluated with the fixed engine using that fold map;
  (b) duplicate-collapsed: keep one image per duplicate group (lowest img_id
      in verbatim Unicode code point string order), drop emptied patients,
      rebuild labels any-positive from kept images, keep biopsied masks
      unchanged, and run the fixed engine on the collapsed cohort.
Per-cell aggregate JSON is written atomically and resumable; per-patient
scores (if written) stay only in the VM-private directory and are never
pulled.  Aggregate-only dup_summary.json, cells/*.json, manifest.json and
events.jsonl leave the VM.

Freeze gate (mandatory): the emitter and the kernel refuse to emit/push/run
the real job unless paper0/FREEZE.txt exists and its recorded sha256 equals
sha256(paper0/PROTOCOL.md) read at run time.  If absent or mismatched the
emitter exits non-zero and writes no pushable kernel.  Workers never create or
edit FREEZE.txt.  The fixed engine is imported read-only; its live sha256 must
equal the post-change pin in runs/paper0/fix1-t2/change_record.json.

Mac-side CLI:
    python3 scripts/paper0/rob/t9_dup_collapse.py --dry-run [--out DIR]
    python3 scripts/paper0/rob/t9_dup_collapse.py --emit \
        --slug <idle-existing-private-cpu-slug> --version <N> [--out DIR]
    python3 scripts/paper0/rob/t9_dup_collapse.py --finalize [--out DIR]
    python3 scripts/paper0/rob/t9_dup_collapse.py --token-scan [--out DIR]

Tests use synthetic fixtures only; no dataset, image or feature file is read
on the Mac.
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
import glob
import hashlib
import io
import json
import py_compile
import re
import shutil
import sys
import tempfile
import time
import traceback
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn as _dctn

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import rob_engine as E  # noqa: E402

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
PROTOCOL_BANNER = "Paper 0, frozen protocol v1.0; pre-specified analysis"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-fix1-t7"

KAGGLE_USER = "p0author"
MIRROR_DATASET_REF = KAGGLE_USER + "/wed4-b3-pad20-mirror"
MIRROR_DATASET_NAME = "wed4-b3-pad20-mirror"
DINOV2REF_DATASET_REF = KAGGLE_USER + "/p0-fix1-feat-dinov2ref"
CLIP_DATASET_REF = KAGGLE_USER + "/p0-rob-feat-clip"
CONVNEXT_DATASET_REF = KAGGLE_USER + "/p0-rob-feat-convnext"
DATASET_SOURCES = [
    MIRROR_DATASET_REF, DINOV2REF_DATASET_REF, CLIP_DATASET_REF,
    CONVNEXT_DATASET_REF,
]

METADATA_MEMBER = "metadata.csv"
METADATA_BYTES = 316209
METADATA_SHA256 = (
    "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
)
EXPECTED_N_IMAGES = 2298
EXPECTED_N_PATIENTS = 1373
EXPECTED_N_POSITIVE_PATIENTS = 643
EXPECTED_N_NEGATIVE_PATIENTS = 730
EXPECTED_N_BIOPSIED_IMAGES = 1342
EXPECTED_N_BIOPSIED_PATIENTS = 783
EXPECTED_N_A_RESTRICTED_IMAGES = 1478
T4_RESULT_REL = "runs/paper0/audit/t4/out/p0t4_result.json"
T4_RESULT_SHA256 = (
    "d70a035c8330861d2817f12a636e1789e0d87ee726967fa75073836b70d7ef6d"
)

# Fixed engine pins (post-change hashes recorded in fix1-t2 change_record).
CHANGE_RECORD_REL = "runs/paper0/fix1-t2/change_record.json"
ENGINE_EXPECTED_SHA256 = (
    "ba69d8cdf5546273aa178cb8ce983d8e3d2afc24d2f5f4f00d8aecb24c9409de"
)
GRID_KERNEL_EXPECTED_SHA256 = (
    "1a98836dd4452d3aff3463d5d08980a5a1a60a9e7e0014ff1e67ee393330aba2"
)
DINOV2REF_MANIFEST_REL = "runs/paper0/fix1-t1/out/p0f1_manifest.json"
DINOV2REF_FEATURE_FILE = "features_dinov2ref.npz"
DINOV2REF_FEATURE_BYTES = 7072020
DINOV2REF_FEATURE_SHA256 = (
    "becf7696a3b45ac25030a3654e0645bdbbe9d800e7361bdbac1c3f3311f37632"
)

# Protocol backbones (fix1 names) and their pinned feature files.
BACKBONES = ("dinov2ref", "clip", "convnext")
BACKBONE_CONFIGS = {
    "dinov2ref": {
        "dataset_ref": DINOV2REF_DATASET_REF,
        "file_name": DINOV2REF_FEATURE_FILE,
        "file_bytes": DINOV2REF_FEATURE_BYTES,
        "file_sha256": DINOV2REF_FEATURE_SHA256,
        "feature_key": "embed",
        "dim": 768,
        "globs": (
            "p0-fix1-feat-dinov2ref/features_dinov2ref.npz",
            "*/features_dinov2ref.npz",
            "*/*/features_dinov2ref.npz",
            "*/*/*/features_dinov2ref.npz",
        ),
    },
    "clip": {
        "dataset_ref": CLIP_DATASET_REF,
        "file_name": "features_clip.npz",
        "file_bytes": 7070290,
        "file_sha256": (
            "2b21d9ba31dc6417a46cd3f2ca743a75518271a353dcd0af61c0148a28efd934"
        ),
        "feature_key": "embed",
        "dim": 768,
        "globs": (
            "p0-rob-feat-clip/features_clip.npz",
            "*/features_clip.npz",
            "*/*/features_clip.npz",
            "*/*/*/features_clip.npz",
        ),
    },
    "convnext": {
        "dataset_ref": CONVNEXT_DATASET_REF,
        "file_name": "features_convnext.npz",
        "file_bytes": 9423586,
        "file_sha256": (
            "568c4839cd63d368ca7982a40c2fec7640c7c2e5b0be09c3672267a6c0114f09"
        ),
        "feature_key": "embed",
        "dim": 1024,
        "globs": (
            "p0-rob-feat-convnext/features_convnext.npz",
            "*/features_convnext.npz",
            "*/*/features_convnext.npz",
            "*/*/*/features_convnext.npz",
        ),
    },
}
FEATURE_KEY = "embed"
FEATURE_DIM = 768

SALT = "p0-split-01"
POOLING = "max"
POOLINGS = tuple(E.POOLINGS)
ANALYSES = ("group_aware", "duplicate_collapsed")
PHASH_THRESHOLDS = (6, 8, 10)
N_OUTER_FOLDS = 5
FOLD_SALT = "p0-split-01|"
FOLD_RULE = "int(sha256('p0-split-01|' + patient_id).hexdigest(), 16) % 5"
GROUP_AWARE_FOLD_RULE = (
    "connected components of the patient graph (patients sharing any duplicate "
    "group at the cell threshold are joined); component fold = int(sha256("
    "'p0-split-01|' + min patient_id in component by Unicode code point)"
    ".hexdigest(), 16) % 5; every duplicate group and every patient stays in "
    "one fold"
)

CI_REASON = (
    "single partition p0-split-01; protocol CI is defined only for the "
    "10-partition primary grid"
)

# Fixed duplicate / collapse rule constants (verbatim, recorded in result).
PHASH_RESIZE = 32
PHASH_BLOCK = 8
PHASH_N_COEFF = 63
PHASH_HAMMING_MAX = 8
PHASH_TIE_RULE = "strictly greater than the median; ties -> 0"
PHASH_ALGORITHM = (
    "64-bit perceptual hash = PIL grayscale \u2192 resize 32\u00d732 (bilinear) "
    "\u2192 2-D DCT-II \u2192 top-left 8\u00d78 block \u2192 use the 63 "
    "coefficients excluding DC \u2192 bit = coefficient > median of those 63 "
    "(ties 0) \u2192 64-bit integer (or standard 63-bit with leading 0). "
    "Near-duplicate pair iff Hamming distance \u2264 the cell threshold T "
    "(T in {6, 8, 10}; audit t4 self-check at T = 8)."
)
EXACT_DUPLICATE_RULE = "exact duplicate iff file sha256 equal (raw file bytes)"
NEAR_DUPLICATE_GROUP_RULE = (
    "connected components of the pair graph: nodes are images, an edge joins "
    "two images iff 64-bit pHash Hamming distance <= threshold T, with T in "
    "{6, 8, 10} (audit t4 definition at T = 8)"
)
COLLAPSE_RULE = (
    "collapse groups = connected components of the graph exact pairs union "
    "near pairs (nodes are images; exact edge iff file sha256 equal; near "
    "edge iff 64-bit pHash Hamming distance <= threshold T, T in {6, 8, 10})"
)
IMG_ID_ORDER_RULE = (
    "img_id order: verbatim raw string compared as Python str (Unicode code "
    "point lexicographic), no numeric parsing and no case folding; all ids "
    "must be unique non-empty ASCII tokens without whitespace or path "
    "separators"
)
REPRESENTATIVE_RULE = (
    "per collapse group keep ONE representative = the member with the lowest "
    "img_id in verbatim Unicode code point (Python str) lexicographic order; "
    "drop the rest"
)
FAMILY_RULE = (
    "collapse group family: 'exact_only' = group has equal-sha256 pair(s) and "
    "no near pair (Hamming <= threshold T) with unequal sha256; 'near_only' = "
    "no equal-sha256 pair; 'both' = has equal-sha256 pair(s) and at least one "
    "near pair with unequal sha256. dropped_by_family counts images dropped "
    "(group_size - 1) per family."
)
LABEL_REBUILD_RULE = (
    "image positive iff diagnostic in {BCC,SCC,MEL}; patient positive iff "
    "any kept image is positive (any-positive rule); biopsied mask of kept "
    "images is unchanged (only rows are dropped, biopsied is never recomputed"
    ")"
)
JOIN_RULE = (
    "join images to metadata rows by normalised stem (basename, lowercase, "
    "strip trailing .png/.jpg/.jpeg/.bmp/.webp); fail closed if any image is "
    "unjoined or any metadata row lacks an image"
)

# Ticket cap 1.20 CPU-h in-kernel wall = 4320 s; wall deadline is
# min(2400 s, remaining cap).  Session timeout is kept above the deadline.
CAP_TOTAL_S = 4320.0
WALL_DEADLINE_S = 2400.0
MAX_UNIT_S = min(WALL_DEADLINE_S, CAP_TOTAL_S)
SESSION_TIMEOUT_S = 2700
PROJECTION_MIN_CELLS = 3
MAX_PHASH_WORKERS = 4
DEFAULT_WORKERS = 4
MAX_LIST_LEN = 100

RESULT_NAME = "dup_summary.json"
EVENTS_NAME = "events.jsonl"
CELLS_DIRNAME = "cells"
MANIFEST_NAME = "manifest.json"

RULES = {
    "phash_algorithm": PHASH_ALGORITHM,
    "phash_thresholds": list(PHASH_THRESHOLDS),
    "phash_resize": PHASH_RESIZE,
    "phash_block": PHASH_BLOCK,
    "phash_n_coefficients": PHASH_N_COEFF,
    "phash_audit_hamming_max": PHASH_HAMMING_MAX,
    "phash_tie_rule": PHASH_TIE_RULE,
    "exact_duplicate_rule": EXACT_DUPLICATE_RULE,
    "near_duplicate_group_rule": NEAR_DUPLICATE_GROUP_RULE,
    "collapse_rule": COLLAPSE_RULE,
    "img_id_order_rule": IMG_ID_ORDER_RULE,
    "representative_rule": REPRESENTATIVE_RULE,
    "family_rule": FAMILY_RULE,
    "label_rebuild_rule": LABEL_REBUILD_RULE,
    "join_rule": JOIN_RULE,
    "fold_rule": FOLD_RULE,
    "group_aware_fold_rule": GROUP_AWARE_FOLD_RULE,
}

# Frozen audit t4 aggregate result (p0t4_result.json, sha256 T4_RESULT_SHA256).
# Recomputed on the VM and compared before any collapse; any mismatch stops.
EXPECTED_T4 = {
    "metadata_bytes": 316209,
    "metadata_sha256": METADATA_SHA256,
    "n_images": 2298,
    "n_images_unjoined": 0,
    "n_metadata_rows": 2298,
    "n_metadata_without_image": 0,
    "n_duplicate_image_keys": 0,
    "n_image_keys_unique": 2298,
    "exact_duplicate_image_digest":
        "db46588156341c1cea90f259a444de693916eae75a398acf8e921a3969845e1d",
    "phash_image_digest":
        "ad203f0295bdd2e7dfe9f46bde07dec006ced4d04117e279449bfad3b0ebaefd",
    "exact": {
        "group_size_distribution": {"2": 15},
        "n_groups": 15,
        "n_groups_crossing_outer_folds": 0,
        "n_groups_crossing_patients": 0,
        "n_groups_same_fold": 15,
        "n_groups_same_patient": 15,
        "n_images_in_cross_fold_groups": 0,
        "n_images_in_cross_patient_groups": 0,
        "n_images_in_groups": 30,
        "n_images_in_same_fold_groups": 30,
        "n_images_in_same_patient_groups": 30,
        "n_pairs": 15,
        "n_pairs_cross_fold": 0,
        "n_pairs_cross_patient": 0,
        "n_pairs_same_fold": 15,
        "n_pairs_same_patient": 15,
        "n_within_group_pairs": 15,
    },
    "near": {
        "group_size_distribution": {"11": 1, "2": 23, "3": 1, "8": 1},
        "n_cross_fold_near_pairs": 26,
        "n_cross_patient_near_pairs": 35,
        "n_groups": 26,
        "n_groups_crossing_outer_folds": 8,
        "n_groups_crossing_patients": 8,
        "n_groups_same_fold": 18,
        "n_groups_same_patient": 18,
        "n_images_in_cross_fold_groups": 32,
        "n_images_in_cross_patient_groups": 32,
        "n_images_in_groups": 68,
        "n_images_in_same_fold_groups": 36,
        "n_images_in_same_patient_groups": 36,
        "n_pairs": 54,
        "n_pairs_cross_fold": 72,
        "n_pairs_cross_patient": 90,
        "n_pairs_same_fold": 37,
        "n_pairs_same_patient": 19,
        "n_same_fold_near_pairs": 28,
        "n_same_patient_near_pairs": 19,
        "n_within_group_pairs": 109,
        "pair_hamming_distribution": {
            "0": 16, "1": 0, "2": 0, "3": 0, "4": 3,
            "5": 0, "6": 7, "7": 0, "8": 28,
        },
    },
}

# Ticket self-check statements (checked on the observed recomputation).
T4_REQUIRED_STATEMENTS = {
    "exact_15_groups": ("exact", "n_groups", 15),
    "exact_30_images": ("exact", "n_images_in_groups", 30),
    "exact_15_pairs": ("exact", "n_pairs", 15),
    "near_26_groups": ("near", "n_groups", 26),
    "near_68_images": ("near", "n_images_in_groups", 68),
    "near_54_pairs": ("near", "n_pairs", 54),
    "near_8_groups_cross_patients":
        ("near", "n_groups_crossing_patients", 8),
    "near_32_images_cross_patients":
        ("near", "n_images_in_cross_patient_groups", 32),
    "n_images_unjoined_zero": (None, "n_images_unjoined", 0),
}
T4_DIGEST_FIELDS = (
    "exact_duplicate_image_digest", "phash_image_digest",
)
T4_JOIN_FIELDS = (
    "metadata_bytes", "metadata_sha256", "n_images", "n_images_unjoined",
    "n_metadata_rows", "n_metadata_without_image", "n_duplicate_image_keys",
    "n_image_keys_unique",
)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
DROPPED_FAMILIES = ("exact_only", "near_only", "both")

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
DEFAULT_OUT = MEDCV / "runs" / "paper0" / "fix1-t7"
MODULE_REL = "scripts/paper0/rob/t9_dup_collapse.py"
ENGINE_REL = "scripts/paper0/rob/rob_engine.py"
GRID_KERNEL_REL = "scripts/paper0/rob/rob_grid_kernel.py"
TEST_REL = "scripts/paper0/rob/test_t9_dup_collapse.py"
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
        r"KAGGLE_API_V1_TOKEN|HF_TOKEN|WANDB_API_KEY)\s*=\s*[\"'][^\"']{8,}"
        r"[\"']"),
}


class T9Error(Exception):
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


def _write_json(path, obj):
    path = str(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)
    return sha256_file(path)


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
        raise T9Error("freeze_blocked",
                      {"status": "BLOCKED_FREEZE", "reason": "protocol_missing"})
    protocol_sha = sha256_bytes(pp.read_bytes())
    if not fp.is_file():
        raise T9Error("freeze_blocked",
                      {"status": "BLOCKED_FREEZE", "reason": "freeze_missing"})
    freeze_bytes = fp.read_bytes()
    freeze_file_sha = sha256_bytes(freeze_bytes)
    text = freeze_bytes.decode("utf-8", errors="replace")
    tokens = [m.group(1).lower() for m in HEX64_FIND.finditer(text)]
    if not tokens:
        raise T9Error("freeze_blocked",
                      {"status": "BLOCKED_FREEZE",
                       "reason": "freeze_no_sha256"})
    if any(t != protocol_sha for t in tokens):
        raise T9Error("freeze_blocked",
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
        raise T9Error("freeze_gate_invalid", {"reason": "not_dict"})
    if gate.get("ok") is not True:
        raise T9Error("freeze_gate_invalid", {"reason": "ok_not_true"})
    p = str(gate.get("protocol_sha256") or "").lower()
    f = str(gate.get("freeze_sha256") or "").lower()
    if not HEX64_RE.match(p):
        raise T9Error("freeze_gate_invalid", {"reason": "protocol_sha_format"})
    if not HEX64_RE.match(f):
        raise T9Error("freeze_gate_invalid", {"reason": "freeze_sha_format"})
    rec = gate.get("freeze_recorded_sha256")
    if rec is not None:
        if (not isinstance(rec, list) or not rec
                or any(str(x).lower() != p for x in rec)):
            raise T9Error("freeze_gate_invalid",
                          {"reason": "recorded_sha_mismatch"})
    return {"ok": True, "protocol_sha256": p, "freeze_sha256": f,
            "n_recorded_sha256": (len(rec) if isinstance(rec, list)
                                  else None)}


# --------------------------------------------------------------------------- #
# Fixed perceptual hash and pair graph
# --------------------------------------------------------------------------- #
_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")


def compute_phash_pil(img):
    """64-bit pHash implemented exactly as the fixed threshold spec."""
    gray = img.convert("L").resize((PHASH_RESIZE, PHASH_RESIZE), _BILINEAR)
    arr = np.asarray(gray, dtype=np.float64)
    coeff = _dctn(arr, type=2, norm="ortho")
    block = coeff[:PHASH_BLOCK, :PHASH_BLOCK]
    vals = []
    for r in range(PHASH_BLOCK):
        for c in range(PHASH_BLOCK):
            if r == 0 and c == 0:
                continue
            vals.append(float(block[r, c]))
    if len(vals) != PHASH_N_COEFF:
        raise T9Error("phash_coeff_count", {"n": len(vals)})
    med = float(np.median(np.asarray(vals, dtype=np.float64)))
    h = 0
    for v in vals:
        h = (h << 1) | (1 if v > med else 0)
    return int(h)


def hash_and_phash_bytes(raw):
    """Return (file sha256 hex, 63-bit pHash int) for raw image bytes."""
    sha = sha256_bytes(raw)
    with Image.open(io.BytesIO(raw)) as im:
        ph = compute_phash_pil(im)
    return sha, ph


def hash_one_image(path):
    with open(path, "rb") as fh:
        raw = fh.read()
    return hash_and_phash_bytes(raw)


def hash_images(paths, workers=MAX_PHASH_WORKERS):
    """Compute (sha256, phash) for every path using at most 4 workers."""
    workers = int(workers)
    if workers < 1 or workers > MAX_PHASH_WORKERS:
        raise T9Error("workers_out_of_range", {"workers": workers})
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(hash_one_image, paths))
    if len(results) != len(paths):
        raise T9Error("hash_count_mismatch",
                      {"n": len(results), "expected": len(paths)})
    return results


def popcount_u64(arr):
    """Vectorised popcount for a numpy uint64 array (SWAR)."""
    a = np.ascontiguousarray(arr, dtype=np.uint64)
    with np.errstate(over="ignore"):
        a = a - ((a >> np.uint64(1)) & np.uint64(0x5555555555555555))
        a = (a & np.uint64(0x3333333333333333)) + (
            (a >> np.uint64(2)) & np.uint64(0x3333333333333333)
        )
        a = (a + (a >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        a = ((a * np.uint64(0x0101010101010101)) >> np.uint64(56)) \
            & np.uint64(0xFF)
    return a


def hamming64(a, b):
    return int((int(a) ^ int(b)).bit_count())


def near_pairs(phashes, max_hamming=PHASH_HAMMING_MAX):
    """Return list of (i, j, dist) for all i < j with dist <= max_hamming."""
    arr = np.asarray(phashes, dtype=np.uint64)
    n = int(arr.shape[0])
    out = []
    limit = np.uint64(int(max_hamming))
    for i in range(n - 1):
        dist = popcount_u64(arr[i] ^ arr[i + 1:])
        js = np.nonzero(dist <= limit)[0]
        for off in js:
            out.append((i, 1 + i + int(off), int(dist[off])))
    return out


def connected_groups(n, pairs):
    """Connected components of the pair graph; groups of size >= 2 only."""
    parent = list(range(n))
    size = [1] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _d in pairs:
        ri, rj = find(int(i)), find(int(j))
        if ri == rj:
            continue
        if size[ri] < size[rj]:
            ri, rj = rj, ri
        parent[rj] = ri
        size[ri] += size[rj]
    comp = defaultdict(list)
    for idx in range(n):
        comp[find(idx)].append(idx)
    groups = [sorted(idxs) for idxs in comp.values() if len(idxs) >= 2]
    groups.sort(key=lambda g: g[0])
    return groups


def exact_groups_from_shas(shas):
    by_sha = defaultdict(list)
    for i, s in enumerate(shas):
        by_sha[s].append(i)
    groups = [sorted(v) for v in by_sha.values() if len(v) >= 2]
    groups.sort(key=lambda g: g[0])
    return groups


def digest_sorted_lines(values):
    h = hashlib.sha256()
    for v in sorted(values):
        h.update(str(v).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Duplicate statistics (audit t4 aggregate definitions)
# --------------------------------------------------------------------------- #
def group_stats(items, groups):
    """Summarise groups (lists of image indices) for patient/fold crossings."""
    stats = {
        "n_groups": 0,
        "n_images_in_groups": 0,
        "group_size_distribution": {},
        "n_within_group_pairs": 0,
        "n_groups_crossing_patients": 0,
        "n_images_in_cross_patient_groups": 0,
        "n_groups_crossing_outer_folds": 0,
        "n_images_in_cross_fold_groups": 0,
        "n_groups_same_patient": 0,
        "n_images_in_same_patient_groups": 0,
        "n_groups_same_fold": 0,
        "n_images_in_same_fold_groups": 0,
        "n_pairs_same_patient": 0,
        "n_pairs_cross_patient": 0,
        "n_pairs_same_fold": 0,
        "n_pairs_cross_fold": 0,
    }
    size_dist = Counter()
    for idxs in groups:
        s = len(idxs)
        if s < 2:
            continue
        stats["n_groups"] += 1
        stats["n_images_in_groups"] += s
        size_dist[s] += 1
        pats = {items[i]["patient"] for i in idxs}
        folds = {items[i]["fold"] for i in idxs}
        cross_pat = len(pats) > 1
        cross_fold = len(folds) > 1
        if cross_pat:
            stats["n_groups_crossing_patients"] += 1
            stats["n_images_in_cross_patient_groups"] += s
        else:
            stats["n_groups_same_patient"] += 1
            stats["n_images_in_same_patient_groups"] += s
        if cross_fold:
            stats["n_groups_crossing_outer_folds"] += 1
            stats["n_images_in_cross_fold_groups"] += s
        else:
            stats["n_groups_same_fold"] += 1
            stats["n_images_in_same_fold_groups"] += s
        for a in range(s):
            ia = idxs[a]
            for b in range(a + 1, s):
                ib = idxs[b]
                stats["n_within_group_pairs"] += 1
                if items[ia]["patient"] == items[ib]["patient"]:
                    stats["n_pairs_same_patient"] += 1
                else:
                    stats["n_pairs_cross_patient"] += 1
                if items[ia]["fold"] == items[ib]["fold"]:
                    stats["n_pairs_same_fold"] += 1
                else:
                    stats["n_pairs_cross_fold"] += 1
    stats["group_size_distribution"] = {
        str(k): int(v) for k, v in sorted(size_dist.items())
    }
    return stats


def build_t4_observed(items, shas, phashes, *, metadata_bytes,
                      metadata_sha256, join_counts):
    """Recompute the audit t4 aggregate blocks and digests (no per-image id)."""
    exact_groups = exact_groups_from_shas(shas)
    exact_block = group_stats(items, exact_groups)
    exact_block["n_pairs"] = exact_block["n_within_group_pairs"]
    nh_pairs = near_pairs(phashes, PHASH_HAMMING_MAX)
    near_groups = connected_groups(len(phashes), nh_pairs)
    near_block = group_stats(items, near_groups)
    near_block["n_pairs"] = len(nh_pairs)
    same_pat = 0
    same_fold = 0
    hist = Counter()
    for i, j, d in nh_pairs:
        hist[int(d)] += 1
        if items[i]["patient"] == items[j]["patient"]:
            same_pat += 1
        if items[i]["fold"] == items[j]["fold"]:
            same_fold += 1
    near_block["n_same_patient_near_pairs"] = int(same_pat)
    near_block["n_cross_patient_near_pairs"] = int(len(nh_pairs) - same_pat)
    near_block["n_same_fold_near_pairs"] = int(same_fold)
    near_block["n_cross_fold_near_pairs"] = int(len(nh_pairs) - same_fold)
    near_block["pair_hamming_distribution"] = {
        str(d): int(hist.get(d, 0))
        for d in range(0, PHASH_HAMMING_MAX + 1)
    }
    exact_digest = digest_sorted_lines(shas)
    phash_digest = digest_sorted_lines("%016x" % int(p) for p in phashes)
    observed = {
        "metadata_bytes": int(metadata_bytes),
        "metadata_sha256": str(metadata_sha256),
        "n_images": int(join_counts["n_images"]),
        "n_images_unjoined": int(join_counts["n_images_unjoined"]),
        "n_metadata_rows": int(join_counts["n_metadata_rows"]),
        "n_metadata_without_image": int(
            join_counts["n_metadata_without_image"]),
        "n_duplicate_image_keys": int(join_counts["n_duplicate_image_keys"]),
        "n_image_keys_unique": int(join_counts["n_image_keys_unique"]),
        "exact_duplicate_image_digest": exact_digest,
        "phash_image_digest": phash_digest,
        "exact": exact_block,
        "near": near_block,
    }
    return observed, exact_groups, nh_pairs, near_groups


def _strip_fold_fields(obj):
    """Copy an aggregate dict without any fold-dependent fields.

    The audit t4 result was computed with a different fold salt; all fold
    crossing/same-fold counts depend on that salt.  The self-check here uses
    only the fold-independent audit aggregates (group sizes, image/pair
    counts, cross-patient counts, digests, join/metadata counts).
    """
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if "fold" in str(k).lower():
                continue
            out[k] = _strip_fold_fields(v)
        return out
    if isinstance(obj, list):
        return [_strip_fold_fields(v) for v in obj]
    return obj


def _count_leaves(obj):
    n = 0
    if isinstance(obj, dict):
        for v in obj.values():
            n += _count_leaves(v)
    elif isinstance(obj, list):
        for v in obj:
            n += _count_leaves(v)
    else:
        n += 1
    return n


def compare_t4(expected, observed):
    """Compare fold-independent recomputed t4 aggregates with the audit result."""
    e_foldfree = _strip_fold_fields(expected)
    o_foldfree = _strip_fold_fields(observed)
    mismatches = []

    def walk(e, o, prefix):
        if prefix.count(".") > 6:
            mismatches.append(prefix + " (too_deep)")
            return
        if isinstance(e, dict):
            if not isinstance(o, dict):
                mismatches.append(prefix + " (not_dict)")
                return
            for k in sorted(e):
                path = prefix + "." + str(k) if prefix else str(k)
                if k not in o:
                    mismatches.append(path + " (missing)")
                else:
                    walk(e[k], o[k], path)
            for k in sorted(o):
                if k not in e:
                    path = prefix + "." + str(k) if prefix else str(k)
                    mismatches.append(path + " (unexpected)")
        else:
            if e != o:
                mismatches.append(prefix if prefix else "root")
            elif isinstance(e, (int, float)) and isinstance(o, (int, float)) \
                    and isinstance(e, bool) != isinstance(o, bool):
                mismatches.append(prefix if prefix else "root")

    walk(e_foldfree, o_foldfree, "")
    if not mismatches and e_foldfree != o_foldfree:
        mismatches.append("root")
    checks = {
        "metadata_match": (
            expected.get("metadata_bytes") == observed.get("metadata_bytes")
            and expected.get("metadata_sha256")
            == observed.get("metadata_sha256")),
        "join_counts_match": all(
            expected.get(k) == observed.get(k) for k in T4_JOIN_FIELDS[2:]),
        "exact_match": e_foldfree.get("exact") == o_foldfree.get("exact"),
        "near_match": e_foldfree.get("near") == o_foldfree.get("near"),
        "digests_match": all(
            expected.get(k) == observed.get(k) for k in T4_DIGEST_FIELDS),
    }
    checks["match"] = (len(mismatches) == 0 and all(
        v for k, v in checks.items() if k != "match"))
    return {
        "checks": checks,
        "mismatches": mismatches[:50],
        "n_mismatches": len(mismatches),
        "match": bool(checks["match"]),
        "n_compared_fields": int(_count_leaves(e_foldfree)),
        "fold_dependent_fields_excluded": True,
    }


def t4_required_statements(observed):
    out = {}
    for name, (block, key, want) in T4_REQUIRED_STATEMENTS.items():
        if block is None:
            got = observed.get(key)
        else:
            got = (observed.get(block, {}) or {}).get(key)
        out[name] = bool(got == want)
    return out


# --------------------------------------------------------------------------- #
# Collapse rule and label rebuild
# --------------------------------------------------------------------------- #
def collapse_groups_from_pairs(n, exact_groups, near_pair_list):
    pairs = set()
    for g in exact_groups:
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                i, j = g[a], g[b]
                pairs.add((i, j) if i < j else (j, i))
    for i, j, _d in near_pair_list:
        pairs.add((i, j) if i < j else (j, i))
    return connected_groups(n, [(i, j, 0) for i, j in sorted(pairs)])


def patient_labels_of(records, rows):
    lab = {}
    for i in rows:
        p = str(records[i]["patient_id"])
        lab[p] = max(lab.get(p, 0), int(records[i]["label"]))
    return lab


def compute_collapse(records, shas, phashes, *,
                     near_pair_list=None, exact_groups_list=None,
                     representative_rule="min_img_id"):
    """Apply the fixed collapse rule; return kept rows and aggregate counts."""
    if representative_rule not in ("min_img_id", "min_row_index"):
        raise T9Error("representative_rule_invalid",
                      {"representative_rule": str(representative_rule)})
    n = len(records)
    if not (len(shas) == len(phashes) == n):
        raise T9Error("collapse_length_mismatch",
                      {"n_records": n, "n_shas": len(shas),
                       "n_phashes": len(phashes)})
    img_ids = [str(r.get("img_id", "")) for r in records]
    n_missing_img_id = int(sum(1 for s in img_ids if not s.strip()))
    if n_missing_img_id:
        raise T9Error("img_id_missing", {"n_missing": n_missing_img_id})
    if len(set(img_ids)) != len(img_ids):
        raise T9Error("img_id_not_unique",
                      {"n_unique": int(len(set(img_ids))), "n": int(n)})
    if exact_groups_list is None:
        exact_groups_list = exact_groups_from_shas(shas)
    if near_pair_list is None:
        near_pair_list = near_pairs(phashes, PHASH_HAMMING_MAX)
    collapse_groups = collapse_groups_from_pairs(
        n, exact_groups_list, near_pair_list)
    near_pair_set = {(min(int(i), int(j)), max(int(i), int(j)))
                     for i, j, _d in near_pair_list}
    group_family = {}
    for g in collapse_groups:
        has_exact = False
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                if shas[g[a]] == shas[g[b]]:
                    has_exact = True
                    break
            if has_exact:
                break
        has_near_nonexact = False
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                i, j = g[a], g[b]
                key = (min(i, j), max(i, j))
                if key in near_pair_set and shas[i] != shas[j]:
                    has_near_nonexact = True
                    break
            if has_near_nonexact:
                break
        if has_exact and has_near_nonexact:
            fam = "both"
        elif has_exact:
            fam = "exact_only"
        else:
            fam = "near_only"
        group_family[min(g)] = fam

    def _representative(group):
        if representative_rule == "min_row_index":
            return min(group)
        return min(group, key=lambda i: (img_ids[i], i))

    dropped = []
    dropped_by_family = {f: 0 for f in DROPPED_FAMILIES}
    groups_by_family = {f: 0 for f in DROPPED_FAMILIES}
    size_dist = Counter()
    n_rep_differs = 0
    for g in collapse_groups:
        rep = _representative(g)
        if rep != min(g):
            n_rep_differs += 1
        fam = group_family[min(g)]
        groups_by_family[fam] += 1
        size_dist[len(g)] += 1
        for idx in g:
            if idx != rep:
                dropped.append(int(idx))
        dropped_by_family[fam] += len(g) - 1
    dropped_set = set(dropped)
    kept_rows = [i for i in range(n) if i not in dropped_set]
    # Row-index representative kept rows, for an explicit comparison count.
    alt_dropped = set()
    for g in collapse_groups:
        alt_rep = min(g)
        for idx in g:
            if idx != alt_rep:
                alt_dropped.add(int(idx))
    alt_kept_rows = [i for i in range(n) if i not in alt_dropped]

    all_rows = list(range(n))
    before_lab = patient_labels_of(records, all_rows)
    after_lab = patient_labels_of(records, kept_rows)

    def biopsied_patients(rows):
        return sorted({str(records[i]["patient_id"]) for i in rows
                       if int(records[i]["biopsied"]) == 1})

    def biopsied_panel_labels(rows):
        lab = {}
        for i in rows:
            if int(records[i]["biopsied"]) == 1:
                p = str(records[i]["patient_id"])
                lab[p] = max(lab.get(p, 0), int(records[i]["label"]))
        return lab

    bio_rows_before = [i for i in all_rows
                       if int(records[i]["biopsied"]) == 1]
    bio_rows_after = [i for i in kept_rows
                      if int(records[i]["biopsied"]) == 1]
    bio_patients_before = biopsied_patients(all_rows)
    bio_patients_after = biopsied_patients(kept_rows)
    bio_lab_after_biopsied = biopsied_panel_labels(kept_rows)
    bio_panel_set_after = set(bio_patients_after)
    n_bio_patients_pos_all_after = int(sum(
        1 for p in bio_patients_after if after_lab.get(p, 0) == 1))
    n_bio_patients_pos_bio_after = int(sum(
        1 for p in bio_patients_after
        if bio_lab_after_biopsied.get(p, 0) == 1))
    n_label_changes = int(sum(
        1 for p in after_lab if int(after_lab[p]) != int(before_lab.get(p, 0))
    ))
    n_pos_to_neg = int(sum(
        1 for p in after_lab
        if int(before_lab.get(p, 0)) == 1 and int(after_lab[p]) == 0))
    kept_rows_digest = sha256_bytes(
        ("\n".join(str(i) for i in kept_rows)).encode("utf-8"))
    alt_kept_rows_digest = sha256_bytes(
        ("\n".join(str(i) for i in alt_kept_rows)).encode("utf-8"))
    panel_rows_after = [i for i in kept_rows
                        if str(records[i]["patient_id"]) in bio_panel_set_after]

    counts = {
        "n_images_before": int(n),
        "n_images_after": int(len(kept_rows)),
        "n_images_dropped": int(len(dropped)),
        "n_patients_before": int(len(before_lab)),
        "n_patients_after": int(len(after_lab)),
        "n_patients_dropped": int(len(before_lab) - len(after_lab)),
        "n_collapse_groups": int(len(collapse_groups)),
        "n_images_in_collapse_groups": int(sum(len(g) for g in collapse_groups)),
        "collapse_group_size_distribution": {
            str(k): int(v) for k, v in sorted(size_dist.items())},
        "n_groups_by_family": groups_by_family,
        "dropped_by_family": dropped_by_family,
        "n_images_dropped_sum_families": int(sum(dropped_by_family.values())),
        "all_dropped_accounted": bool(
            sum(dropped_by_family.values()) == len(dropped)),
        "n_exact_groups": int(len(exact_groups_list)),
        "n_near_groups": int(len({tuple(sorted(g)) for g in connected_groups(
            n, near_pair_list)})),
        "n_near_pairs": int(len(near_pair_list)),
        "n_positive_images_before": int(sum(
            int(records[i]["label"]) for i in all_rows)),
        "n_positive_images_after": int(sum(
            int(records[i]["label"]) for i in kept_rows)),
        "n_positive_patients_before": int(sum(before_lab.values())),
        "n_negative_patients_before": int(
            len(before_lab) - sum(before_lab.values())),
        "n_positive_patients_after": int(sum(after_lab.values())),
        "n_negative_patients_after": int(
            len(after_lab) - sum(after_lab.values())),
        "n_patient_label_changes_vs_original_cohort": n_label_changes,
        "n_patient_label_changes_positive_to_negative": n_pos_to_neg,
        "n_biopsied_images_before": int(len(bio_rows_before)),
        "n_biopsied_images_after": int(len(bio_rows_after)),
        "n_biopsied_patients_before": int(len(bio_patients_before)),
        "n_biopsied_patients_after": int(len(bio_patients_after)),
        "n_biopsied_positive_patients_after_all_images":
            n_bio_patients_pos_all_after,
        "n_biopsied_positive_patients_after_biopsied_images":
            n_bio_patients_pos_bio_after,
        "n_biopsied_patients_before_biopsied_images_pos": int(len(
            biopsied_panel_labels(all_rows))),
        "n_biopsied_images_A_restricted_after": int(len(panel_rows_after)),
        "biopsied_mask_unchanged": True,
        "label_rebuild_rule": LABEL_REBUILD_RULE,
        "representative_rule": (
            REPRESENTATIVE_RULE if representative_rule == "min_img_id"
            else "per collapse group keep ONE representative = the member "
                 "with the smallest metadata.csv data-row index; drop the rest"),
        "representative_mode_used": str(representative_rule),
        "img_id_order_rule": IMG_ID_ORDER_RULE,
        "n_groups_representative_differs_from_min_row": int(n_rep_differs),
        "n_groups_representative_same_as_min_row": int(
            len(collapse_groups) - n_rep_differs),
        "representative_differs_from_min_row_rule": bool(n_rep_differs > 0),
        "n_kept_rows_differ_from_min_row_rule": int(
            len(set(kept_rows) ^ set(alt_kept_rows))),
        "kept_rows_digest": kept_rows_digest,
        "kept_rows_digest_min_row_rule": alt_kept_rows_digest,
        "kept_rows_digest_definition": (
            "sha256 over newline-joined sorted 0-based kept metadata.csv "
            "data-row indices (no per-image list stored)"),
    }
    return {"kept_rows": kept_rows, "counts": counts,
            "collapse_groups": collapse_groups,
            "dropped_rows": dropped}


def recount_arms(records):
    """Manual arm counts (A/B/C/A-restricted) from kept records."""
    pids = [str(r["patient_id"]) for r in records]
    y = [int(r["label"]) for r in records]
    bio = [int(r["biopsied"]) for r in records]

    def plabel(rows):
        d = {}
        for i in rows:
            d[pids[i]] = max(d.get(pids[i], 0), y[i])
        return d

    def counts_of(lab, n_images):
        n = len(lab)
        pos = int(sum(lab.values()))
        return {"n_patients": int(n), "n_positive_patients": int(pos),
                "n_negative_patients": int(n - pos),
                "n_images": int(n_images)}

    all_rows = list(range(len(records)))
    bio_rows = [i for i in all_rows if bio[i] == 1]
    bio_pids = {pids[i] for i in bio_rows}
    panel_rows = [i for i in all_rows if pids[i] in bio_pids]
    return {
        "A": counts_of(plabel(all_rows), len(all_rows)),
        "B": counts_of(plabel(bio_rows), len(bio_rows)),
        "C": counts_of(plabel(bio_rows), len(bio_rows)),
        "A_restricted": counts_of(plabel(panel_rows), len(panel_rows)),
    }


# --------------------------------------------------------------------------- #
# Metadata, images, features (VM)
# --------------------------------------------------------------------------- #
def norm_img_key(value):
    """Image key normalisation: basename, lowercase, strip image extension."""
    s = str(value).strip().replace("\\", "/").split("/")[-1].lower()
    for ext in IMAGE_EXTS:
        if s.endswith(ext):
            return s[:-len(ext)]
    return s


def resolve_mirror_dir(input_root=None, override=None):
    input_root = input_root or os.environ.get("P0T9_INPUT_ROOT",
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
        raise T9Error("mirror_mount_count", {"n_mounts": len(uniq)})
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
        raise T9Error("metadata_file_count", {"n_files": len(uniq)})
    return uniq[0]


def resolve_metadata_path(input_root=None, metadata_override=None):
    override = metadata_override or os.environ.get("P0T9_METADATA_PATH")
    if override:
        if not os.path.isfile(override):
            raise T9Error("metadata_override_missing", {})
        return override
    mirror_dir = resolve_mirror_dir(input_root=input_root, override=None)
    return find_metadata_file(mirror_dir)


def verify_metadata_file(path, enforce_pins=True):
    raw = Path(path).read_bytes()
    if enforce_pins:
        if len(raw) != int(METADATA_BYTES):
            raise T9Error("metadata_bytes_mismatch",
                          {"observed_bytes": len(raw),
                           "expected_bytes": int(METADATA_BYTES)})
        got = sha256_bytes(raw)
        if got != METADATA_SHA256:
            raise T9Error("metadata_sha256_mismatch",
                          {"observed_sha256": got,
                           "expected_sha256": METADATA_SHA256})
    return raw.decode("utf-8-sig"), len(raw), sha256_bytes(raw)


def discover_image_files(mirror_dir, exclude_path=None):
    ex = os.path.realpath(exclude_path) if exclude_path else None
    images = []
    for base, dirs, files in os.walk(mirror_dir):
        rel = os.path.relpath(base, mirror_dir)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth > 6:
            dirs[:] = []
            continue
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(base, f)
            if ex and os.path.realpath(p) == ex:
                continue
            if f.lower().endswith(IMAGE_EXTS):
                images.append(p)
    images.sort()
    return images


def join_images_to_metadata(records, image_paths):
    keys = [norm_img_key(os.path.basename(p)) for p in image_paths]
    key_set = set(keys)
    meta_map = {}
    for i, r in enumerate(records):
        k = norm_img_key(r["img_id"])
        if k in meta_map:
            raise T9Error("metadata_duplicate_normalised_key", {})
        meta_map[k] = i
    counts = {
        "n_images": int(len(image_paths)),
        "n_image_keys_unique": int(len(key_set)),
        "n_duplicate_image_keys": int(len(keys) - len(key_set)),
        "n_images_unjoined": int(sum(1 for k in keys if k not in meta_map)),
        "n_metadata_rows": int(len(records)),
        "n_metadata_without_image": int(sum(
            1 for k in meta_map if k not in key_set)),
    }
    ok = (counts["n_duplicate_image_keys"] == 0
          and counts["n_images_unjoined"] == 0
          and counts["n_metadata_without_image"] == 0
          and counts["n_images"] == counts["n_metadata_rows"]
          and len(meta_map) == len(records))
    if not ok:
        raise T9Error("join_fail_closed", counts)
    paths_by_row = [None] * len(records)
    for p, k in zip(image_paths, keys):
        paths_by_row[meta_map[k]] = p
    if any(p is None for p in paths_by_row):
        raise T9Error("join_incomplete", {})
    return paths_by_row, counts


def backbone_cfg(backbone):
    name = str(backbone)
    if name not in BACKBONE_CONFIGS:
        raise T9Error("backbone_unknown",
                      {"backbone": name, "allowed": list(BACKBONES)})
    return BACKBONE_CONFIGS[name]


def resolve_features_file(input_root=None, features_override=None,
                          backbone="dinov2ref"):
    """Resolve one backbone's feature file under input_root (unique match)."""
    cfg = backbone_cfg(backbone)
    override = None
    if isinstance(features_override, dict):
        override = features_override.get(str(backbone))
    elif features_override:
        override = features_override
    if not override:
        envs = {b: os.environ.get("P0T9_FEATURES_PATH_" + b.upper())
                for b in BACKBONES}
        override = envs.get(str(backbone))
    if override:
        if not os.path.isfile(override):
            raise T9Error("features_override_missing",
                          {"backbone": str(backbone)})
        return override
    input_root = input_root or os.environ.get("P0T9_INPUT_ROOT",
                                              "/kaggle/input")
    found = set()
    for pat in cfg["globs"]:
        for p in glob.glob(os.path.join(str(input_root), str(pat))):
            if os.path.isfile(p):
                found.add(os.path.realpath(p))
    uniq = sorted(found)
    if len(uniq) != 1:
        raise T9Error("feature_file_match_count",
                      {"backbone": str(backbone), "n_matches": len(uniq)})
    return uniq[0]


def load_features(path, enforce_pins=True, backbone="dinov2ref"):
    cfg = backbone_cfg(backbone)
    want_key = cfg["feature_key"]
    if not os.path.isfile(path):
        raise T9Error("feature_file_missing",
                      {"path_present": False, "backbone": str(backbone)})
    size = int(os.path.getsize(path))
    sha = sha256_file(path)
    if enforce_pins:
        if size != int(cfg["file_bytes"]):
            raise T9Error("feature_file_bytes_mismatch",
                          {"backbone": str(backbone), "observed": size,
                           "expected": int(cfg["file_bytes"])})
        if sha != cfg["file_sha256"]:
            raise T9Error("feature_file_sha256_mismatch",
                          {"backbone": str(backbone), "observed": sha})
    with np.load(path, allow_pickle=False) as z:
        keys = sorted(str(k) for k in z.files)
        if want_key not in z.files:
            raise T9Error("feature_key_missing",
                          {"backbone": str(backbone), "keys": keys,
                           "wanted": want_key})
        arr = np.asarray(z[want_key])
        n_done = None
        if "n_done" in z.files:
            n_done = int(np.asarray(z["n_done"]).ravel()[0])
    if enforce_pins:
        if n_done is not None and n_done != EXPECTED_N_IMAGES:
            raise T9Error("feature_n_done_mismatch",
                          {"backbone": str(backbone), "observed": n_done})
        if arr.ndim != 2 or tuple(int(x) for x in arr.shape) != (
                EXPECTED_N_IMAGES, int(cfg["dim"])):
            raise T9Error("feature_shape_mismatch",
                          {"backbone": str(backbone),
                           "shape": [int(x) for x in arr.shape],
                           "expected": [EXPECTED_N_IMAGES, int(cfg["dim"])]})
    elif arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise T9Error("feature_shape_invalid",
                      {"backbone": str(backbone),
                       "shape": [int(x) for x in arr.shape]})
    arr64 = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr64)):
        raise T9Error("feature_non_finite", {"backbone": str(backbone)})
    array_sha = hashlib.sha256(
        np.ascontiguousarray(arr).tobytes()).hexdigest()
    info = {
        "backbone": str(backbone),
        "file_bytes": size,
        "file_sha256": sha,
        "feature_key": want_key,
        "shape": [int(x) for x in arr.shape],
        "dim": int(arr.shape[1]),
        "dtype": str(arr.dtype),
        "array_sha256": array_sha,
        "n_done": n_done,
        "expected_file_bytes": int(cfg["file_bytes"]),
        "expected_file_sha256": cfg["file_sha256"],
        "expected_shape": [EXPECTED_N_IMAGES, int(cfg["dim"])],
    }
    return arr64, info


# --------------------------------------------------------------------------- #
# Duplicate aggregation per threshold, img_id format, group-aware fold map
# --------------------------------------------------------------------------- #
def img_id_format_analysis(records):
    """Aggregate-only format check for the img_id column order rule."""
    ids = [str(r.get("img_id", "")) for r in records]
    n = int(len(ids))
    n_unique = int(len(set(ids)))
    n_empty = int(sum(1 for s in ids if not s.strip()))
    n_non_ascii = int(sum(1 for s in ids
                           if any(ord(c) > 127 for c in s)))
    n_whitespace = int(sum(1 for s in ids
                           if any(ch.isspace() for ch in s)))
    n_strip_diff = int(sum(1 for s in ids if s != s.strip()))
    n_path_sep = int(sum(1 for s in ids
                         if "/" in s or "\\" in s))
    n_with_ext = int(sum(1 for s in ids
                         if s.lower().endswith(tuple(IMAGE_EXTS))))

    def _shape(s):
        out = []
        prev = None
        for ch in s:
            if ch.isdigit():
                cls = "9"
            elif ch.isalpha():
                cls = "a"
            else:
                cls = ch
            if cls != prev:
                out.append(cls)
                prev = cls
        return "".join(out)

    templates = Counter(_shape(s) for s in ids)
    n_templates = int(len(templates))
    largest = int(max(templates.values())) if templates else 0
    safe_token = bool(all(
        s and s == s.strip() and "/" not in s and "\\" not in s
        and all(ord(c) < 128 and not c.isspace() for c in s)
        and any(c.isalnum() for c in s)
        for s in ids))
    checks = {
        "all_unique": bool(n_unique == n),
        "all_nonempty": bool(n_empty == 0),
        "all_ascii": bool(n_non_ascii == 0),
        "no_whitespace": bool(n_whitespace == 0 and n_strip_diff == 0),
        "no_path_separators": bool(n_path_sep == 0),
        "all_have_image_extension": bool(n_with_ext == n),
        "all_same_shape_template": bool(n_templates <= 1),
        "safe_unique_tokens": bool(safe_token and n_unique == n),
    }
    checks["format_consistent"] = bool(all(
        checks[k] for k in ("all_unique", "all_nonempty", "all_ascii",
                            "no_whitespace", "no_path_separators",
                            "all_have_image_extension")))
    return {
        "n_ids": n,
        "n_unique": n_unique,
        "n_empty": n_empty,
        "n_non_ascii": n_non_ascii,
        "n_whitespace": n_whitespace,
        "n_strip_diff": n_strip_diff,
        "n_path_separators": n_path_sep,
        "n_with_image_extension": n_with_ext,
        "n_shape_templates": n_templates,
        "largest_shape_template_count": largest,
        "min_length": int(min(len(s) for s in ids)) if ids else 0,
        "max_length": int(max(len(s) for s in ids)) if ids else 0,
        "checks": checks,
        "format_consistent": checks["format_consistent"],
        "order_rule": IMG_ID_ORDER_RULE,
        "note": ("shape template = digit runs -> 9, letter runs -> a "
                 "(case-insensitive), other chars verbatim; ids themselves "
                 "are not stored"),
    }


def near_pairs_by_threshold(phashes, thresholds=PHASH_THRESHOLDS):
    """Near pairs nested per threshold (all returned pairs have d <= max)."""
    ths = tuple(sorted(int(t) for t in thresholds))
    if not ths:
        raise T9Error("thresholds_empty", {})
    all_pairs = near_pairs(phashes, ths[-1])
    out = {}
    for t in ths:
        out[t] = [p for p in all_pairs if int(p[2]) <= t]
    return all_pairs, out


def threshold_group_aggregate(records, shas, phashes, *,
                              exact_groups_list, near_pairs_t, threshold,
                              items=None):
    """Fold-independent duplicate group aggregates at one pHash threshold."""
    n = len(records)
    if items is None:
        items = [{"patient": str(r["patient_id"]), "fold": 0}
                 for r in records]
    exact_block = group_stats(items, exact_groups_list)
    exact_block["n_pairs"] = int(exact_block["n_within_group_pairs"])
    near_groups = connected_groups(n, near_pairs_t)
    near_block = group_stats(items, near_groups)
    near_block["n_pairs"] = int(len(near_pairs_t))
    hist = Counter(int(d) for _i, _j, d in near_pairs_t)
    near_block["pair_hamming_distribution"] = {
        str(d): int(hist.get(d, 0)) for d in range(int(threshold) + 1)
    }
    same_pat_edges = int(sum(
        1 for i, j, _d in near_pairs_t
        if items[int(i)]["patient"] == items[int(j)]["patient"]))
    near_block["n_same_patient_near_pairs"] = same_pat_edges
    near_block["n_cross_patient_near_pairs"] = int(
        len(near_pairs_t) - same_pat_edges)
    exact_ff = _strip_fold_fields(exact_block)
    near_ff = _strip_fold_fields(near_block)
    return {
        "threshold": int(threshold),
        "n_exact_groups": int(len(exact_groups_list)),
        "exact": exact_ff,
        "near": near_ff,
        "n_duplicate_groups": int(near_ff.get("n_groups", 0)),
        "n_images_in_duplicate_groups":
            int(near_ff.get("n_images_in_groups", 0)),
        "n_near_pairs": int(len(near_pairs_t)),
        "n_duplicate_groups_crossing_patients":
            int(near_ff.get("n_groups_crossing_patients", 0)),
        "n_images_in_cross_patient_duplicate_groups":
            int(near_ff.get("n_images_in_cross_patient_groups", 0)),
        "group_size_distribution":
            dict(near_ff.get("group_size_distribution", {})),
    }


def patient_component_folds(records, groups, salt=SALT, n_folds=E.N_FOLDS):
    """Group-aware outer folds from duplicate-group connected components.

    Patient graph: two patients are joined when they share a duplicate group.
    Component fold = int(sha256(salt + '|' + min patient_id in component
    by Unicode code point).hexdigest(), 16) % n_folds.
    """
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
    folds = {}
    comp_sizes = Counter()
    n_multi = 0
    n_pat_multi = 0
    n_changed = 0
    for comp in comps.values():
        comp_sorted = sorted(comp)
        min_pid = comp_sorted[0]
        f = int(E.fold_of_patient(min_pid, salt, n_folds))
        for p in comp_sorted:
            folds[p] = f
            if int(E.fold_of_patient(p, salt, n_folds)) != f:
                n_changed += 1
        comp_sizes[len(comp_sorted)] += 1
        if len(comp_sorted) > 1:
            n_multi += 1
            n_pat_multi += len(comp_sorted)

    # Verify: every patient one fold; every duplicate group one fold.
    pat_folds = defaultdict(set)
    for r in records:
        p = str(r["patient_id"])
        pat_folds[p].add(int(folds[p]))
    patients_crossing = int(sum(1 for v in pat_folds.values() if len(v) > 1))
    n_groups_cross = 0
    n_images_cross = 0
    for g in groups:
        fset = {int(folds[pids[int(i)]]) for i in g}
        if len(fset) > 1:
            n_groups_cross += 1
            n_images_cross += len(g)
    if patients_crossing or n_groups_cross:
        raise T9Error("group_aware_fold_leak",
                      {"patients_crossing": patients_crossing,
                       "n_duplicate_groups_crossing_folds": n_groups_cross,
                       "n_images_in_cross_fold_duplicate_groups":
                           n_images_cross})

    plabel = {}
    bio_pat = set()
    for r in records:
        p = str(r["patient_id"])
        plabel[p] = max(plabel.get(p, 0), int(r["label"]))
        if int(r["biopsied"]) == 1:
            bio_pat.add(p)
    patients_per_fold = [0] * int(n_folds)
    images_per_fold = [0] * int(n_folds)
    pos_pat_per_fold = [0] * int(n_folds)
    neg_pat_per_fold = [0] * int(n_folds)
    bio_img_per_fold = [0] * int(n_folds)
    bio_pat_per_fold = [0] * int(n_folds)
    for p in uniq:
        f = int(folds[p])
        patients_per_fold[f] += 1
        if int(plabel.get(p, 0)) == 1:
            pos_pat_per_fold[f] += 1
        else:
            neg_pat_per_fold[f] += 1
        if p in bio_pat:
            bio_pat_per_fold[f] += 1
    for r in records:
        p = str(r["patient_id"])
        f = int(folds[p])
        images_per_fold[f] += 1
        if int(r["biopsied"]) == 1:
            bio_img_per_fold[f] += 1
    stats = {
        "n_folds": int(n_folds),
        "fold_rule": GROUP_AWARE_FOLD_RULE,
        "salt": str(salt),
        "n_patients": int(len(uniq)),
        "n_components": int(len(comps)),
        "component_size_distribution": {
            str(k): int(v) for k, v in sorted(comp_sizes.items())},
        "n_multi_patient_components": int(n_multi),
        "n_patients_in_multi_patient_components": int(n_pat_multi),
        "n_patients_fold_changed_vs_sha_rule": int(n_changed),
        "patients_crossing_outer_folds": 0,
        "n_duplicate_groups_crossing_folds": 0,
        "n_images_in_cross_fold_duplicate_groups": 0,
        "all_duplicate_groups_same_fold": True,
        "all_patients_one_fold": True,
        "fold_sizes_patients": [int(x) for x in patients_per_fold],
        "fold_sizes_images": [int(x) for x in images_per_fold],
        "fold_sizes_positive_patients": [int(x) for x in pos_pat_per_fold],
        "fold_sizes_negative_patients": [int(x) for x in neg_pat_per_fold],
        "fold_sizes_biopsied_images": [int(x) for x in bio_img_per_fold],
        "fold_sizes_biopsied_patients": [int(x) for x in bio_pat_per_fold],
    }
    return {"folds": folds, "stats": stats}


def standard_fold_counts(records, salt=SALT, n_folds=E.N_FOLDS):
    """Fold counts for a cohort under the standard patient-fold rule."""
    patients_per_fold = [0] * int(n_folds)
    images_per_fold = [0] * int(n_folds)
    bio_img_per_fold = [0] * int(n_folds)
    plabel = {}
    bio_pat = set()
    for r in records:
        p = str(r["patient_id"])
        plabel[p] = max(plabel.get(p, 0), int(r["label"]))
        if int(r["biopsied"]) == 1:
            bio_pat.add(p)
    pfold = {p: int(E.fold_of_patient(p, salt, n_folds)) for p in plabel}
    for p in plabel:
        patients_per_fold[pfold[p]] += 1
    for r in records:
        p = str(r["patient_id"])
        images_per_fold[pfold[p]] += 1
        if int(r["biopsied"]) == 1:
            bio_img_per_fold[pfold[p]] += 1
    pos_per_fold = [0] * int(n_folds)
    for p, lab in plabel.items():
        if int(lab) == 1:
            pos_per_fold[pfold[p]] += 1
    return {
        "n_folds": int(n_folds),
        "fold_rule": FOLD_RULE,
        "salt": str(salt),
        "fold_sizes_patients": [int(x) for x in patients_per_fold],
        "fold_sizes_images": [int(x) for x in images_per_fold],
        "fold_sizes_positive_patients": [int(x) for x in pos_per_fold],
        "fold_sizes_biopsied_images": [int(x) for x in bio_img_per_fold],
    }


def run_config_with_folds(features, records, *, folds_map, salt=SALT,
                          **kwargs):
    """Call fixed E.run_config with an explicit patient->fold map.

    The engine is imported read-only; only its in-memory fold hook is bound for
    the duration of the call (restored in finally).  This changes only outer
    fold assignment, never the file on disk.
    """
    pids_in = {str(r["patient_id"]) for r in records}
    missing = sorted(p for p in pids_in if p not in folds_map)
    if missing:
        raise T9Error("fold_map_missing", {"n_missing": len(missing)})
    orig = E.fold_of_patient

    def patched(patient_id, salt2=salt, n_folds=E.N_FOLDS):
        pid = str(patient_id)
        if int(n_folds) == int(E.N_FOLDS) and pid in folds_map:
            return int(folds_map[pid])
        return orig(patient_id, salt2, n_folds)

    E.fold_of_patient = patched
    try:
        res = E.run_config(features, records, salt=salt, **kwargs)
    finally:
        E.fold_of_patient = orig
    return res


def engine_counts_consistent(engine_res, arm_recount):
    """Engine data counts equal the manual arm recount on the same cohort."""
    ed = engine_res.get("data", {}) or {}
    A = arm_recount.get("A", {}) or {}
    B = arm_recount.get("B", {}) or {}
    AR = arm_recount.get("A_restricted", {}) or {}
    return bool(
        ed.get("n_images") == A.get("n_images")
        and ed.get("n_patients") == A.get("n_patients")
        and ed.get("n_positive_patients") == A.get("n_positive_patients")
        and ed.get("n_negative_patients") == A.get("n_negative_patients")
        and ed.get("n_biopsied_images") == B.get("n_images")
        and ed.get("n_biopsied_patients") == B.get("n_patients")
        and ed.get("n_images_A_restricted") == AR.get("n_images"))


def cell_id_of(analysis, backbone, threshold, pooling):
    return "%s__%s__t%d__%s" % (
        str(analysis), str(backbone), int(threshold), str(pooling))


def enumerate_cells(backbones=BACKBONES, thresholds=PHASH_THRESHOLDS,
                    poolings=POOLINGS, analyses=ANALYSES):
    """Deterministic 18-cell x 2-pooling = 36 result-config enumeration."""
    out = []
    for analysis in analyses:
        for backbone in backbones:
            for threshold in thresholds:
                for pooling in poolings:
                    out.append({
                        "cell_id": cell_id_of(analysis, backbone, threshold,
                                              pooling),
                        "analysis": str(analysis),
                        "backbone": str(backbone),
                        "threshold": int(threshold),
                        "salt": SALT,
                        "pooling": str(pooling),
                        "engine_config_id": E.config_id_of(
                            backbone, SALT, pooling),
                    })
    return out


def expected_cell_ids(backbones=BACKBONES, thresholds=PHASH_THRESHOLDS,
                      poolings=POOLINGS, analyses=ANALYSES):
    return {c["cell_id"] for c in enumerate_cells(
        backbones=backbones, thresholds=thresholds, poolings=poolings,
        analyses=analyses)}


# --------------------------------------------------------------------------- #
# Aggregate-only guard (delegates to the engine guard plus local detail)
# --------------------------------------------------------------------------- #
def assert_aggregate_only(obj):
    return E.assert_aggregate_only(obj, max_list=MAX_LIST_LEN)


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
    skip_names = ("kaggle.token", "hf.token", "wandb.token", "token_scan.json")
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if (f.is_file() and f.suffix in suffixes
                        and f.name not in skip_names):
                    try:
                        texts[str(f)] = f.read_text(encoding="utf-8",
                                                   errors="replace")
                    except OSError:
                        pass
        elif p.is_file():
            if p.name not in skip_names:
                try:
                    texts[str(p)] = p.read_text(encoding="utf-8",
                                                errors="replace")
                except OSError:
                    pass
    return token_shape_scan_texts(texts)


# --------------------------------------------------------------------------- #
# VM runner
# --------------------------------------------------------------------------- #
def _append_event(events_path, rec):
    line = json.dumps(rec, sort_keys=True, default=str)
    with open(events_path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
    return line


def existing_completed_cells(cells_dir):
    """Completed per-cell JSON files (atomic per-cell resume)."""
    out = {}
    p = Path(cells_dir)
    if not p.is_dir():
        return out
    for f in sorted(p.glob("*.json")):
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(obj, dict) or obj.get("status") != "OK":
            continue
        if str(obj.get("cell_id")) != f.stem:
            continue
        if assert_aggregate_only(obj):
            continue
        out[f.stem] = {"sha256": sha256_file(f),
                       "bytes": int(f.stat().st_size)}
    return out


def _full_cohort_counts(records):
    arms = recount_arms(records)
    n_pos_images = int(sum(int(r["label"]) for r in records))
    n_pat = int(arms["A"]["n_patients"])
    return {
        "cohort": "full",
        "n_images_before": int(len(records)),
        "n_images_after": int(len(records)),
        "n_images_dropped": 0,
        "n_patients_before": n_pat,
        "n_patients_after": n_pat,
        "n_patients_dropped": 0,
        "n_collapse_groups": 0,
        "n_images_in_collapse_groups": 0,
        "n_positive_images_before": n_pos_images,
        "n_positive_images_after": n_pos_images,
        "n_positive_patients_before": int(arms["A"]["n_positive_patients"]),
        "n_negative_patients_before": int(arms["A"]["n_negative_patients"]),
        "n_positive_patients_after": int(arms["A"]["n_positive_patients"]),
        "n_negative_patients_after": int(arms["A"]["n_negative_patients"]),
        "n_biopsied_images_before": int(arms["B"]["n_images"]),
        "n_biopsied_images_after": int(arms["B"]["n_images"]),
        "n_biopsied_patients_before": int(arms["B"]["n_patients"]),
        "n_biopsied_patients_after": int(arms["B"]["n_patients"]),
        "n_biopsied_images_A_restricted_after": int(
            arms["A_restricted"]["n_images"]),
        "n_patient_label_changes_vs_original_cohort": 0,
        "n_patient_label_changes_positive_to_negative": 0,
        "biopsied_mask_unchanged": True,
        "all_dropped_accounted": True,
    }


def _clean_arm_entry(a):
    op = a.get("sensitivity_at_spec_0_90") or {}
    cal = a.get("calibration") or {}
    return {
        "auroc": float(a["auroc"]),
        "ci": None,
        "reason": CI_REASON,
        "auprc": (float(a["auprc"]) if a.get("auprc") is not None
                  else None),
        "prevalence": a.get("prevalence"),
        "auprc_prevalence_baseline": a.get("auprc_prevalence_baseline"),
        "n_patients": int(a.get("n_patients", 0)),
        "n_positive_patients": int(a.get("n_positive_patients", 0)),
        "n_negative_patients": int(a.get("n_negative_patients", 0)),
        "n_images": int(a.get("n_images", 0)),
        "sensitivity_at_spec_0_90": copy.deepcopy(op),
        "calibration": {
            "slope": cal.get("slope"),
            "intercept": cal.get("intercept"),
            "n_patients": cal.get("n_patients"),
            "method": cal.get("method"),
        },
        "lambda_by_fold": copy.deepcopy(a.get("lambda_by_fold")),
        "edge_lambda_warnings": int(a.get("edge_lambda_warnings", 0)),
        "uses_A_fitted_models": bool(a.get("uses_A_fitted_models")),
    }


def run_vm(out_dir, kernel_slug, kernel_version, *, kernel_title=None,
           input_root=None, metadata_override=None, features_override=None,
           gate=None, synthetic=False, enforce_pins=True, expected_t4=None,
           wall_cap_s=None, cap_total_s=CAP_TOTAL_S, started_ts=None,
           private_dir=None, workers=DEFAULT_WORKERS,
           phash_workers=MAX_PHASH_WORKERS, max_iter=E.MAX_ITER,
           write_private=True, resume=True, only_cell_ids=None,
           projection_enabled=True, projection_min_cells=PROJECTION_MIN_CELLS,
           thresholds=PHASH_THRESHOLDS, backbones=BACKBONES,
           poolings=POOLINGS, analyses=ANALYSES):
    """Run all 18 duplicate cells x both poolings on the VM (or a fixture)."""
    t0 = time.time() if started_ts is None else float(started_ts)
    started_utc = _utc()
    out_dir = Path(out_dir or os.environ.get("P0T9_OUT_DIR",
                                             "/kaggle/working/out"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cells_dir = out_dir / CELLS_DIRNAME
    if not resume and cells_dir.is_dir():
        for f in sorted(cells_dir.glob("*.json")):
            f.unlink()
    cells_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / RESULT_NAME
    manifest_path = out_dir / MANIFEST_NAME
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
        rec = {"event": str(event), "ts": _utc(), "task": TASK_ID,
               "banner": BANNER, "protocol_banner": PROTOCOL_BANNER}
        rec.update(kw)
        _append_event(events_path, rec)
        print(json.dumps(rec, sort_keys=True, default=str), flush=True)

    try:
        if synthetic:
            if (isinstance(gate, dict) and gate.get("protocol_sha256")
                    and gate.get("freeze_sha256")):
                gate_info = {
                    "ok": True,
                    "protocol_sha256": str(gate["protocol_sha256"]).lower(),
                    "freeze_sha256": str(gate["freeze_sha256"]).lower(),
                    "synthetic": True,
                }
            else:
                gate_info = {
                    "ok": True,
                    "protocol_sha256": sha256_bytes(
                        b"SYNTHETIC_PROTOCOL_ONLY"),
                    "freeze_sha256": sha256_bytes(b"SYNTHETIC_FREEZE_ONLY"),
                    "synthetic": True,
                }
        else:
            gate_info = dict(validate_gate_record(gate))
            gate_info["synthetic"] = False

        if expected_t4 is None:
            expected_t4_use = None if synthetic else EXPECTED_T4
        else:
            expected_t4_use = expected_t4

        all_cells_expected = enumerate_cells(
            backbones=backbones, thresholds=thresholds, poolings=poolings,
            analyses=analyses)
        cells_list = [c for c in all_cells_expected
                      if only_cell_ids is None
                      or c["cell_id"] in set(only_cell_ids)]
        log("start", kernel_slug=kernel_slug, kernel_title=kernel_title,
            kernel_version=kernel_version, wall_cap_s=float(deadline_s),
            cap_total_s=float(cap_total_s), deadline_utc_ts=deadline_ts,
            synthetic=bool(synthetic), enforce_pins=bool(enforce_pins),
            n_cells_expected=len(all_cells_expected),
            n_cells_to_run=len(cells_list),
            protocol_sha256=gate_info["protocol_sha256"],
            freeze_sha256=gate_info["freeze_sha256"],
            backbones=list(backbones), thresholds=[int(x) for x in thresholds],
            poolings=list(poolings), analyses=list(analyses), salt=SALT,
            workers=int(workers), resume=bool(resume))

        metadata_path = resolve_metadata_path(
            input_root=input_root, metadata_override=metadata_override)
        csv_text, meta_bytes, meta_sha = verify_metadata_file(
            metadata_path, enforce_pins=bool(enforce_pins))
        log("metadata_verified", metadata_bytes=int(meta_bytes),
            metadata_sha256=meta_sha)
        parsed = E.parse_metadata(csv_text)
        records = parsed["records"]
        if enforce_pins:
            E.verify_frozen_metadata(parsed["summary"])
        summary_full = parsed["summary"]
        log("metadata_parsed", n_images=int(summary_full["n_images"]),
            n_patients=int(summary_full["n_patients"]),
            n_positive_patients=int(summary_full["n_positive_patients"]),
            n_biopsied_images=int(summary_full["n_biopsied_images"]))
        if not records:
            raise T9Error("records_empty", {})

        features_by_backbone = {}
        feat_info_by_backbone = {}
        for backbone in backbones:
            feat_path = resolve_features_file(
                input_root=input_root, features_override=features_override,
                backbone=backbone)
            features, feat_info = load_features(
                feat_path, enforce_pins=bool(enforce_pins),
                backbone=backbone)
            if int(features.shape[0]) != len(records):
                raise T9Error("features_records_shape",
                              {"backbone": str(backbone),
                               "feature_rows": int(features.shape[0]),
                               "n_records": len(records)})
            features_by_backbone[backbone] = features
            feat_info_by_backbone[backbone] = feat_info
            log("features_verified", backbone=str(backbone),
                file_bytes=int(feat_info["file_bytes"]),
                file_sha256=feat_info["file_sha256"],
                shape=feat_info["shape"], n_done=feat_info["n_done"],
                feature_key=feat_info["feature_key"])

        if metadata_override:
            mirror_dir = os.path.dirname(os.path.abspath(metadata_override))
        else:
            mirror_dir = resolve_mirror_dir(input_root=input_root)
        image_paths = discover_image_files(mirror_dir,
                                           exclude_path=metadata_path)
        paths_by_row, join_counts = join_images_to_metadata(records,
                                                             image_paths)
        log("images_joined", **join_counts)

        t_hash = time.time()
        hashed = hash_images(paths_by_row, workers=int(phash_workers))
        phash_elapsed = round(float(time.time() - t_hash), 2)
        shas = [h[0] for h in hashed]
        phashes = [int(h[1]) for h in hashed]
        for p in phashes:
            if p < 0 or p >= (1 << 63):
                raise T9Error("phash_range", {"bits_gt_63": 1})
        log("images_hashed", n=len(hashed), elapsed_s=phash_elapsed)

        items_std = [{"patient": str(r["patient_id"]),
                      "fold": E.fold_of_patient(str(r["patient_id"]), SALT)}
                     for r in records]
        observed_t4, exact_groups_list, near_pair_list8, near_groups8 = \
            build_t4_observed(items_std, shas, phashes,
                              metadata_bytes=meta_bytes,
                              metadata_sha256=meta_sha,
                              join_counts=join_counts)
        all_pairs10, threshold_pairs = near_pairs_by_threshold(
            phashes, thresholds)
        pair8_match = None
        if 8 in threshold_pairs:
            pair8_match = bool(
                [(int(i), int(j), int(d))
                 for i, j, d in threshold_pairs[8]]
                == [(int(i), int(j), int(d))
                    for i, j, d in near_pair_list8])

        self_check = {
            "expected_source": T4_RESULT_REL,
            "expected_result_sha256": T4_RESULT_SHA256,
            "fold_dependent_fields_excluded": True,
            "observed": _strip_fold_fields(observed_t4),
            "required_statements": t4_required_statements(observed_t4),
        }
        if expected_t4_use is None:
            self_check.update({
                "expected": None,
                "checked": False,
                "checks": None,
                "mismatches": [],
                "n_mismatches": 0,
                "match": None,
                "all_true": None,
                "ticket_required_values_checked": False,
                "n_compared_fields": None,
            })
        else:
            cmp = compare_t4(expected_t4_use, observed_t4)
            use_ticket_values = (
                (not synthetic) or (expected_t4_use == EXPECTED_T4))
            all_true = bool(
                cmp["match"]
                and (not use_ticket_values
                     or all(self_check["required_statements"].values())))
            self_check.update({
                "expected": _strip_fold_fields(expected_t4_use),
                "checked": True,
                "checks": cmp["checks"],
                "mismatches": cmp["mismatches"],
                "n_mismatches": int(cmp["n_mismatches"]),
                "match": bool(cmp["match"]),
                "all_true": all_true,
                "ticket_required_values_checked": bool(use_ticket_values),
                "n_compared_fields": int(cmp["n_compared_fields"]),
            })
            if not all_true:
                log("t4_self_check_failed", checks=cmp["checks"],
                    n_mismatches=int(cmp["n_mismatches"]))
                raise T9Error("t4_reproduction_mismatch",
                              {"mismatches": cmp["mismatches"][:20],
                               "checks": cmp["checks"],
                               "required": self_check["required_statements"]})
        log("t4_self_check", all_true=self_check.get("all_true"),
            checked=self_check["checked"],
            n_mismatches=self_check.get("n_mismatches"),
            n_compared_fields=self_check.get("n_compared_fields"))

        img_id_format = img_id_format_analysis(records)
        threshold_aggs = {}
        collapse_plans = {}
        component_folds = {}
        collapse_fold_counts = {}
        collapse_groups_match = {}
        thr_sorted = tuple(sorted(int(t) for t in thresholds))
        for thr in thr_sorted:
            pairs_t = threshold_pairs[thr]
            near_groups_t = connected_groups(len(records), pairs_t)
            agg = threshold_group_aggregate(
                records, shas, phashes, exact_groups_list=exact_groups_list,
                near_pairs_t=pairs_t, threshold=thr, items=items_std)
            threshold_aggs[str(thr)] = agg
            plan = compute_collapse(
                records, shas, phashes, near_pair_list=pairs_t,
                exact_groups_list=exact_groups_list,
                representative_rule="min_img_id")
            collapse_plans[thr] = plan
            gset_plan = {tuple(sorted(g)) for g in plan["collapse_groups"]}
            gset_near = {tuple(sorted(g)) for g in near_groups_t}
            collapse_groups_match[thr] = bool(gset_plan == gset_near)
            if not collapse_groups_match[thr]:
                raise T9Error("collapse_group_definition_mismatch",
                              {"threshold": int(thr),
                               "n_plan_groups": len(gset_plan),
                               "n_near_groups": len(gset_near)})
            comp = patient_component_folds(records, near_groups_t, salt=SALT)
            component_folds[thr] = comp
            records_kept_t = [records[i] for i in plan["kept_rows"]]
            collapse_fold_counts[thr] = standard_fold_counts(
                records_kept_t, salt=SALT)
            counts_t = plan["counts"]
            log("threshold_prepared", threshold=int(thr),
                n_duplicate_groups=agg["n_duplicate_groups"],
                n_images_in_duplicate_groups=agg[
                    "n_images_in_duplicate_groups"],
                n_near_pairs=agg["n_near_pairs"],
                n_duplicate_groups_crossing_patients=agg[
                    "n_duplicate_groups_crossing_patients"],
                collapse_n_images_after=counts_t["n_images_after"],
                collapse_n_patients_after=counts_t["n_patients_after"],
                collapse_n_patients_dropped=counts_t["n_patients_dropped"],
                collapse_n_images_dropped=counts_t["n_images_dropped"],
                collapse_n_collapse_groups=counts_t["n_collapse_groups"],
                collapse_rep_differs_from_min_row=counts_t[
                    "n_groups_representative_differs_from_min_row"],
                group_aware_components=comp["stats"]["n_components"],
                group_aware_multi_patient_components=comp["stats"][
                    "n_multi_patient_components"])

        if "8" in threshold_aggs:
            t8_ff = {"exact": threshold_aggs["8"]["exact"],
                     "near": threshold_aggs["8"]["near"]}
            obs_ff = {"exact": _strip_fold_fields(
                observed_t4.get("exact", {})),
                "near": _strip_fold_fields(observed_t4.get("near", {}))}
            threshold8_matches_t4 = bool(t8_ff == obs_ff)
        else:
            threshold8_matches_t4 = None

        completed_existing = existing_completed_cells(cells_dir) if resume \
            else {}
        pdir = (Path(private_dir) if private_dir is not None else Path(
            os.environ.get("P0T9_PRIVATE_DIR",
                           "/kaggle/working/private_scores")))
        skipped_cell_ids = []
        computed_cell_ids = []
        cell_times = []
        cell_entries = []
        projection = {
            "enabled": bool(projection_enabled),
            "checked": False,
            "over_deadline": False,
            "deadline_s": float(deadline_s),
            "cap_total_s": float(cap_total_s),
            "min_cells": int(projection_min_cells),
            "projected_total_s": None,
            "at_cells_computed": None,
            "avg_cell_s": None,
            "remaining_cells": None,
        }
        for cell in cells_list:
            cid = cell["cell_id"]
            analysis = cell["analysis"]
            backbone = cell["backbone"]
            thr = int(cell["threshold"])
            pooling = cell["pooling"]
            cpath = cells_dir / (cid + ".json")
            if cid in completed_existing and cpath.is_file():
                existing = json.loads(cpath.read_text(encoding="utf-8"))
                cell_entries.append(existing)
                skipped_cell_ids.append(cid)
                log("cell_skipped_completed", cell_id=cid,
                    json_sha256=completed_existing[cid]["sha256"])
                continue
            if time.time() >= deadline_ts:
                raise T9Error("wall_deadline_reached",
                              {"cell_id": cid,
                               "n_computed": len(computed_cell_ids),
                               "n_skipped": len(skipped_cell_ids),
                               "deadline_s": float(deadline_s)})
            log("cell_start", cell_id=cid, analysis=analysis,
                backbone=backbone, threshold=int(thr), salt=SALT,
                pooling=pooling, engine_config_id=cell["engine_config_id"])
            t_cell = time.time()
            feat_info = feat_info_by_backbone[backbone]
            features_full = features_by_backbone[backbone]
            if analysis == "group_aware":
                records_cell = records
                features_cell = features_full
                cohort_counts = _full_cohort_counts(records)
                collapse_counts = None
                fold_counts = component_folds[thr]["stats"]
                folds_map = component_folds[thr]["folds"]
            else:
                plan_t = collapse_plans[thr]
                kept_rows = plan_t["kept_rows"]
                records_cell = [records[i] for i in kept_rows]
                features_cell = features_full[kept_rows]
                if not np.all(np.isfinite(features_cell)):
                    raise T9Error("collapsed_features_non_finite",
                                  {"cell_id": cid})
                collapse_counts = copy.deepcopy(plan_t["counts"])
                cohort_counts = copy.deepcopy(plan_t["counts"])
                cohort_counts["cohort"] = "duplicate_collapsed"
                fold_counts = collapse_fold_counts[thr]
                folds_map = None
            private_path = None
            if write_private:
                private_path = pdir / (cid + ".npz")

            def eng_progress(event, _cid=cid, **kw):
                log("engine_" + str(event), cell_id=_cid, **kw)

            base_kwargs = dict(
                backbone=backbone, pooling=pooling,
                metadata_sha256=meta_sha,
                features_sha256=feat_info["file_sha256"],
                protocol_sha256=gate_info["protocol_sha256"],
                freeze_sha256=gate_info["freeze_sha256"],
                n_boot=1, seed=E.PROTOCOL_BOOT_SEED, alpha=E.ALPHA,
                workers=int(workers), deadline_ts=deadline_ts,
                progress=eng_progress, enforce_pins=False,
                expected_dim=int(features_cell.shape[1]),
                private_scores_path=private_path, score_path=None,
                per_config_bootstrap=False, task_id=TASK_ID,
                max_iter=int(max_iter))
            t_eng = time.time()
            if analysis == "group_aware":
                engine_res = run_config_with_folds(
                    features_cell, records_cell, folds_map=folds_map,
                    salt=SALT, **base_kwargs)
            else:
                engine_res = E.run_config(
                    features_cell, records_cell, salt=SALT, **base_kwargs)
            engine_elapsed = round(float(time.time() - t_eng), 2)

            manual_arms = recount_arms(records_cell)
            arm_recount_match = bool(manual_arms == engine_res["arm_counts"])
            if not arm_recount_match:
                raise T9Error("arm_recount_mismatch",
                              {"cell_id": cid, "manual": manual_arms,
                               "engine": engine_res["arm_counts"]})
            engine_counts_match = engine_counts_consistent(
                engine_res, manual_arms)
            if not engine_counts_match:
                raise T9Error("engine_counts_mismatch",
                              {"cell_id": cid, "manual": manual_arms,
                               "engine_data": engine_res.get("data")})
            if analysis == "duplicate_collapsed":
                cc = collapse_counts
                collapse_counts_match = bool(
                    manual_arms["A"]["n_images"] == cc["n_images_after"]
                    and manual_arms["A"]["n_patients"]
                    == cc["n_patients_after"]
                    and manual_arms["A"]["n_positive_patients"]
                    == cc["n_positive_patients_after"]
                    and manual_arms["A"]["n_negative_patients"]
                    == cc["n_negative_patients_after"]
                    and manual_arms["B"]["n_images"]
                    == cc["n_biopsied_images_after"]
                    and manual_arms["B"]["n_patients"]
                    == cc["n_biopsied_patients_after"]
                    and manual_arms["A_restricted"]["n_images"]
                    == cc["n_biopsied_images_A_restricted_after"])
                if not collapse_counts_match:
                    raise T9Error("collapse_arm_counts_mismatch",
                                  {"cell_id": cid, "manual": manual_arms,
                                   "collapsed": cc})
            else:
                collapse_counts_match = None
            ed = engine_res.get("data", {}) or {}
            fold_counts_match = bool(
                [int(x) for x in ed.get("fold_sizes", [])]
                == [int(x) for x in fold_counts.get(
                    "fold_sizes_images", [])]
                and [int(x) for x in ed.get("fold_sizes_biopsied", [])]
                == [int(x) for x in fold_counts.get(
                    "fold_sizes_biopsied_images", [])])
            if not fold_counts_match:
                raise T9Error("fold_counts_mismatch",
                              {"cell_id": cid,
                               "engine_fold_sizes": ed.get("fold_sizes"),
                               "expected_fold_sizes": fold_counts.get(
                                   "fold_sizes_images"),
                               "engine_fold_sizes_biopsied": ed.get(
                                   "fold_sizes_biopsied"),
                               "expected_fold_sizes_biopsied":
                                   fold_counts.get(
                                       "fold_sizes_biopsied_images")})
            if analysis == "group_aware" and int(
                    ed.get("patients_crossing_outer_folds", -1)) != 0:
                raise T9Error("group_aware_patient_crosses_folds",
                              {"cell_id": cid,
                               "patients_crossing_outer_folds": ed.get(
                                   "patients_crossing_outer_folds")})

            arms_clean = {
                arm: _clean_arm_entry(engine_res["arms"][arm])
                for arm in ("A", "B", "C", "A_restricted")
            }
            auroc_A = float(arms_clean["A"]["auroc"])
            auroc_B = float(arms_clean["B"]["auroc"])
            auroc_C = float(arms_clean["C"]["auroc"])
            auroc_AR = float(arms_clean["A_restricted"]["auroc"])
            prim = float(engine_res["primary_delta_select"]["point"])
            dimg = float(engine_res["secondary_deltas"]["delta_images"]["point"])
            dtrn = float(engine_res["secondary_deltas"]["delta_train"]["point"])
            decomp = copy.deepcopy(
                engine_res["secondary_deltas"]["decomposition"])
            checks_cell = {
                "arm_recount_match": bool(arm_recount_match),
                "engine_counts_match": bool(engine_counts_match),
                "fold_counts_match": bool(fold_counts_match),
                "primary_point_identity": bool(
                    abs(prim - (auroc_A - auroc_AR)) <= 1e-12),
                "delta_images_point_identity": bool(
                    abs(dimg - (auroc_AR - auroc_B)) <= 1e-12),
                "delta_train_point_identity": bool(
                    abs(dtrn - (auroc_B - auroc_C)) <= 1e-12),
                "decomposition_within_tolerance": bool(
                    decomp.get("within_tolerance") is True),
                "sensitivity_rule_90": bool(all(
                    float(arms_clean[arm]["sensitivity_at_spec_0_90"].get(
                        "target_specificity", -1)) == 0.90
                    and float(arms_clean[arm]["sensitivity_at_spec_0_90"].get(
                        "threshold_percentile", -1)) == 90.0
                    and arms_clean[arm]["sensitivity_at_spec_0_90"].get(
                        "sensitivity") is not None
                    and arms_clean[arm]["sensitivity_at_spec_0_90"].get(
                        "achieved_specificity") is not None
                    for arm in ("A", "B", "C", "A_restricted"))),
                "all_arm_ci_null": bool(all(
                    arms_clean[arm].get("ci") is None
                    for arm in ("A", "B", "C", "A_restricted"))),
                "collapse_patients_dropped_reported": bool(
                    (analysis != "duplicate_collapsed")
                    or ("n_patients_dropped" in cohort_counts)),
                "group_aware_zero_cross_fold_groups": bool(
                    (analysis != "group_aware")
                    or (fold_counts.get("n_duplicate_groups_crossing_folds")
                        == 0
                        and fold_counts.get(
                            "n_images_in_cross_fold_duplicate_groups") == 0
                        and fold_counts.get("all_duplicate_groups_same_fold")
                        is True
                        and fold_counts.get("all_patients_one_fold") is True
                        and fold_counts.get(
                            "patients_crossing_outer_folds") == 0)),
            }
            if analysis == "duplicate_collapsed":
                checks_cell["collapse_counts_match"] = bool(
                    collapse_counts_match)
            if not all(bool(v) for v in checks_cell.values()):
                failed = sorted(k for k, v in checks_cell.items() if not v)
                raise T9Error("cell_check_failed",
                              {"cell_id": cid, "failed": failed})
            cell_elapsed = round(float(time.time() - t_cell), 2)
            entry = {
                "banner": BANNER,
                "protocol_banner": PROTOCOL_BANNER,
                "stamp": STAMP,
                "task": TASK_ID,
                "status": "OK",
                "platform": ("local_synthetic" if synthetic
                             else "kaggle_cpu"),
                "accelerator": "CPU",
                "synthetic": bool(synthetic),
                "kernel_slug": kernel_slug,
                "kernel_title": kernel_title,
                "kernel_version": kernel_version,
                "protocol_sha256": gate_info["protocol_sha256"],
                "freeze_sha256": gate_info["freeze_sha256"],
                "salt": SALT,
                "analysis": analysis,
                "backbone": backbone,
                "threshold": int(thr),
                "pooling": pooling,
                "cell_id": cid,
                "engine_config_id": engine_res["config_id"],
                "ci": None,
                "reason": CI_REASON,
                "protocol_ci_computed": False,
                "per_config_bootstrap": False,
                "arms": arms_clean,
                "primary_delta_select": {
                    "point": prim,
                    "ci": None,
                    "reason": CI_REASON,
                    "superseded_not_protocol_ci": True,
                },
                "secondary_deltas": {
                    "delta_images": {
                        "point": dimg, "ci": None, "reason": CI_REASON,
                        "superseded_not_protocol_ci": True},
                    "delta_train": {
                        "point": dtrn, "ci": None, "reason": CI_REASON,
                        "superseded_not_protocol_ci": True},
                    "decomposition": decomp,
                },
                "mechanism": copy.deepcopy(engine_res.get("mechanism")),
                "arm_counts": copy.deepcopy(engine_res["arm_counts"]),
                "arm_recount": copy.deepcopy(manual_arms),
                "arm_recount_match": bool(arm_recount_match),
                "engine_counts_match": bool(engine_counts_match),
                "collapse_counts_match": collapse_counts_match,
                "cohort_counts": copy.deepcopy(cohort_counts),
                "collapse_counts": (copy.deepcopy(collapse_counts)
                                    if collapse_counts is not None
                                    else None),
                "fold_counts": copy.deepcopy(fold_counts),
                "fold_counts_match": bool(fold_counts_match),
                "group_aggregates": copy.deepcopy(threshold_aggs[str(thr)]),
                "features": copy.deepcopy(feat_info),
                "sensitivity_rule": (
                    "target specificity 0.90; per outer fold threshold = "
                    "90th percentile of negative training-fold patients' "
                    "inner-CV out-of-fold patient scores in the same arm and "
                    "pooling; achieved specificity reported"),
                "engine_elapsed_s": engine_elapsed,
                "elapsed_s": cell_elapsed,
                "started_utc": started_utc,
                "finished_utc": _utc(),
                "private_scores_written": bool(write_private),
                "private_scores_present": bool(
                    private_path is not None and Path(private_path).is_file()),
                "checks": checks_cell,
            }
            if assert_aggregate_only(entry):
                raise T9Error("cell_not_aggregate_only",
                              {"cell_id": cid,
                               "problems": assert_aggregate_only(entry)[:5]})
            entry_sha = _write_json(cpath, entry)
            cell_entries.append(entry)
            computed_cell_ids.append(cid)
            cell_times.append(float(time.time() - t_cell))
            log("cell_done", cell_id=cid, json_sha256=entry_sha,
                elapsed_s=cell_elapsed, engine_elapsed_s=engine_elapsed,
                auroc_A=auroc_A, auroc_B=auroc_B, auroc_C=auroc_C,
                auroc_A_restricted=auroc_AR, delta_select=prim,
                ci=None)
            if (projection_enabled and not projection["checked"]
                    and len(cell_times) >= int(projection_min_cells)):
                remaining = len(cells_list) - (
                    len(skipped_cell_ids) + len(computed_cell_ids))
                avg = float(sum(cell_times) / len(cell_times))
                elapsed_loop = float(time.time() - t0)
                projected_total = elapsed_loop + avg * max(0, remaining)
                projection.update({
                    "checked": True,
                    "at_cells_computed": len(computed_cell_ids),
                    "avg_cell_s": round(avg, 4),
                    "remaining_cells": int(max(0, remaining)),
                    "elapsed_s": round(elapsed_loop, 3),
                    "projected_total_s": round(projected_total, 3),
                })
                projection["over_deadline"] = bool(
                    projected_total > float(deadline_s))
                log("projection_checked", **projection)
                if projection["over_deadline"]:
                    raise T9Error("projected_over_deadline",
                                  {"projected_total_s": round(projected_total,
                                                              3),
                                   "deadline_s": float(deadline_s),
                                   "n_computed": len(computed_cell_ids),
                                   "n_remaining": int(max(0, remaining))})

        expected_ids = {c["cell_id"] for c in all_cells_expected}
        complete_ids = {c["cell_id"] for c in cell_entries}
        all_expected_complete = bool(
            expected_ids == complete_ids
            and len(cell_entries) == len(all_cells_expected)
            and all(c.get("status") == "OK" for c in cell_entries))
        if synthetic:
            status = "SYNTHETIC_OK" if (
                all_expected_complete
                or (only_cell_ids is not None
                    and len(cell_entries) == len(cells_list))) else "PARTIAL"
        else:
            status = "OK" if all_expected_complete else "PARTIAL"
        elapsed = round(float(time.time() - t0), 2)
        if len(cell_entries) != len(all_cells_expected) and only_cell_ids is None:
            raise T9Error("cells_incomplete",
                          {"n_expected": len(all_cells_expected),
                           "n_complete": len(cell_entries)})
        top_checks = {
            "t4_self_check_checked": bool(self_check["checked"]),
            "t4_self_check_all_true": self_check.get("all_true"),
            "near_pairs_threshold8_match": pair8_match,
            "threshold8_matches_t4": threshold8_matches_t4,
            "img_id_format_consistent": bool(
                img_id_format["format_consistent"]),
            "all_collapse_groups_match_near_groups": bool(
                all(collapse_groups_match.values())),
            "all_cells_ok": bool(all(
                c.get("status") == "OK" for c in cell_entries)),
            "all_arm_recount_match": bool(all(
                c["arm_recount_match"] for c in cell_entries)),
            "all_engine_counts_match": bool(all(
                c["engine_counts_match"] for c in cell_entries)),
            "all_fold_counts_match": bool(all(
                c["fold_counts_match"] for c in cell_entries)),
            "all_arm_ci_null": bool(all(
                c["checks"]["all_arm_ci_null"] for c in cell_entries)),
            "all_decomposition_within_tolerance": bool(all(
                c["checks"]["decomposition_within_tolerance"]
                for c in cell_entries)),
            "all_sensitivity_rule_90": bool(all(
                c["checks"]["sensitivity_rule_90"] for c in cell_entries)),
            "collapse_patients_dropped_reported": bool(all(
                (c["analysis"] != "duplicate_collapsed")
                or ("n_patients_dropped" in c["cohort_counts"])
                for c in cell_entries)),
            "no_ci_fabricated": bool(all(
                c["ci"] is None
                and c["primary_delta_select"]["ci"] is None
                and c["secondary_deltas"]["delta_images"]["ci"] is None
                and c["secondary_deltas"]["delta_train"]["ci"] is None
                for c in cell_entries)),
        }
        summary = {
            "banner": BANNER,
            "protocol_banner": PROTOCOL_BANNER,
            "stamp": STAMP,
            "task": TASK_ID,
            "status": status,
            "platform": ("local_synthetic" if synthetic else "kaggle_cpu"),
            "accelerator": "CPU",
            "synthetic": bool(synthetic),
            "kernel_slug": kernel_slug,
            "kernel_title": kernel_title,
            "kernel_version": kernel_version,
            "protocol_sha256": gate_info["protocol_sha256"],
            "freeze_sha256": gate_info["freeze_sha256"],
            "freeze_gate": gate_info,
            "metadata_bytes": int(meta_bytes),
            "metadata_sha256": meta_sha,
            "metadata_bytes_expected": int(METADATA_BYTES),
            "metadata_sha256_expected": METADATA_SHA256,
            "features": copy.deepcopy(feat_info_by_backbone),
            "backbones": list(backbones),
            "thresholds": [int(x) for x in thr_sorted],
            "poolings": list(poolings),
            "analyses": list(analyses),
            "salt": SALT,
            "fold_rule": FOLD_RULE,
            "group_aware_fold_rule": GROUP_AWARE_FOLD_RULE,
            "rules": copy.deepcopy(RULES),
            "ci": None,
            "reason": CI_REASON,
            "protocol_ci_computed": False,
            "n_cells_expected": int(len(all_cells_expected)),
            "n_cells_complete": int(len(cell_entries)),
            "n_result_configs_expected": int(len(all_cells_expected)),
            "n_result_configs_complete": int(len(cell_entries)),
            "cells": cell_entries,
            "threshold_group_aggregates": copy.deepcopy(threshold_aggs),
            "phash": {
                "algorithm": PHASH_ALGORITHM,
                "resize": PHASH_RESIZE,
                "block": PHASH_BLOCK,
                "n_coefficients": PHASH_N_COEFF,
                "tie_rule": PHASH_TIE_RULE,
                "thresholds": [int(x) for x in thr_sorted],
                "audit_hamming_max": int(PHASH_HAMMING_MAX),
                "n_images": int(len(phashes)),
                "phash_image_digest": observed_t4.get(
                    "phash_image_digest"),
                "exact_duplicate_image_digest": observed_t4.get(
                    "exact_duplicate_image_digest"),
                "n_all_pairs_up_to_max_threshold": int(len(all_pairs10)),
                "elapsed_s": float(phash_elapsed),
            },
            "img_id_format_check": img_id_format,
            "t4_self_check": self_check,
            "resume": {
                "enabled": bool(resume),
                "n_skipped_completed": int(len(skipped_cell_ids)),
                "skipped_cell_ids": sorted(skipped_cell_ids),
                "n_computed": int(len(computed_cell_ids)),
                "computed_cell_ids": list(computed_cell_ids),
            },
            "projection": copy.deepcopy(projection),
            "timing": {
                "started_utc": started_utc,
                "finished_utc": _utc(),
                "elapsed_s": elapsed,
                "phash_elapsed_s": float(phash_elapsed),
                "wall_cap_s": float(deadline_s),
                "cap_total_s": float(cap_total_s),
                "wall_over_deadline": bool(elapsed > float(deadline_s)),
                "wall_over_cap": bool(elapsed > float(cap_total_s)),
            },
            "n_workers": int(workers),
            "checks": top_checks,
        }
        if assert_aggregate_only(summary):
            raise T9Error("summary_not_aggregate_only",
                          {"problems": assert_aggregate_only(summary)[:5]})
        summary_sha = _write_json(result_path, summary)
        log("summary_written", path=RESULT_NAME, sha256=summary_sha,
            status=status, elapsed_s=elapsed,
            n_cells_complete=int(len(cell_entries)),
            n_cells_expected=int(len(all_cells_expected)),
            wall_over_deadline=summary["timing"]["wall_over_deadline"],
            wall_over_cap=summary["timing"]["wall_over_cap"])
        cell_sha_map = {}
        for c in cell_entries:
            cid = str(c["cell_id"])
            f = cells_dir / (cid + ".json")
            cell_sha_map[cid] = {
                "sha256": sha256_file(f),
                "bytes": int(f.stat().st_size),
                "status": str(c.get("status")),
            }
        events_sha = sha256_file(events_path)
        manifest = {
            "banner": BANNER,
            "protocol_banner": PROTOCOL_BANNER,
            "stamp": STAMP,
            "task": TASK_ID,
            "status": status,
            "platform": ("local_synthetic" if synthetic else "kaggle_cpu"),
            "accelerator": "CPU",
            "synthetic": bool(synthetic),
            "kernel_slug": kernel_slug,
            "kernel_title": kernel_title,
            "kernel_version": kernel_version,
            "protocol_sha256": gate_info["protocol_sha256"],
            "freeze_sha256": gate_info["freeze_sha256"],
            "metadata_bytes": int(meta_bytes),
            "metadata_sha256": meta_sha,
            "features": copy.deepcopy(feat_info_by_backbone),
            "n_cells_expected": int(len(all_cells_expected)),
            "n_cells_complete": int(len(cell_entries)),
            "cells": cell_sha_map,
            "summary": {
                "file": RESULT_NAME,
                "sha256": summary_sha,
                "bytes": int(result_path.stat().st_size),
            },
            "events": {
                "file": EVENTS_NAME,
                "sha256": events_sha,
                "bytes": int(events_path.stat().st_size),
            },
            "started_utc": started_utc,
            "finished_utc": _utc(),
            "elapsed_s": elapsed,
            "wall_cap_s": float(deadline_s),
            "cap_total_s": float(cap_total_s),
            "wall_over_deadline": summary["timing"]["wall_over_deadline"],
            "wall_over_cap": summary["timing"]["wall_over_cap"],
        }
        if assert_aggregate_only(manifest):
            raise T9Error("manifest_not_aggregate_only",
                          {"problems": assert_aggregate_only(manifest)[:5]})
        _write_json(manifest_path, manifest)
        return summary
    finally:
        pass


# --------------------------------------------------------------------------- #
# Synthetic fixture (tests and dry-run only; tiny images, no real data)
# --------------------------------------------------------------------------- #
SYNTH_HEADER = "patient_id,lesion_id,img_id,diagnostic,biopsed"


def _png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_synthetic_fixture(input_root, *, n_patients=40, n_pos=20, dim=4,
                           seed=7, img_size=16):
    """Write a tiny mirror-like input tree with planted duplicates.

    Rows (metadata order): 2 images per patient; image 0 = BCC (positive)
    biopsied for positive patients (ACK benign biopsied for negatives),
    image 1 = ACK benign non-biopsied.  Planted duplicates:
      - row 3 exact byte copy of row 1  -> collapse group {1,3}, exact_only
      - row 5 near copy of row 4        -> collapse group {4,5}, near_only
      - row 9 near copy of row 7        -> collapse group {7,9}, near_only
    Three synthetic feature files are written under the real dataset folder
    names with key `embed` and member n_done.
    """
    root = Path(input_root)
    mirror = root / MIRROR_DATASET_NAME
    mirror.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    rows = []
    raws = []
    feats_by_backbone = {b: [] for b in BACKBONES}
    for pi in range(int(n_patients)):
        pid = "SYN_P%03d" % pi
        pos = pi < int(n_pos)
        for j in range(2):
            diag = ("BCC" if pos else "ACK") if j == 0 else "ACK"
            bio = "True" if j == 0 else "False"
            img_id = "sim_%03d_%d.png" % (pi, j)
            arr = rng.integers(0, 256, size=(img_size, img_size, 3),
                               dtype=np.uint8)
            raw = _png_bytes(Image.fromarray(arr, "RGB"))
            raws.append(raw)
            rows.append((pid, "SYN_L%03d" % pi, img_id, diag, bio))
            for b in BACKBONES:
                feats_by_backbone[b].append(
                    rng.normal(size=dim) + (0.5 if pos else -0.5))

    def _near_copy(raw, dy=1, dx=1, delta=1):
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        px = np.array(im)
        px[dy, dx, 0] = (int(px[dy, dx, 0]) + delta) % 256
        return _png_bytes(Image.fromarray(px, "RGB"))

    raws[3] = raws[1]                   # exact duplicate
    raws[5] = _near_copy(raws[4])       # near duplicate (same patient)
    raws[9] = _near_copy(raws[7], 2, 2)  # near duplicate (cross patient)

    for i, (pid, les, img_id, diag, bio) in enumerate(rows):
        (mirror / img_id).write_bytes(raws[i])
    lines = [SYNTH_HEADER]
    for r in rows:
        lines.append(",".join(str(x) for x in r))
    (mirror / METADATA_MEMBER).write_text("\n".join(lines) + "\n",
                                          encoding="utf-8")
    feature_paths = {}
    for b in BACKBONES:
        cfg = backbone_cfg(b)
        fdir = root / cfg["dataset_ref"].split("/")[-1]
        fdir.mkdir(parents=True, exist_ok=True)
        fpath = fdir / cfg["file_name"]
        feats_arr = np.asarray(feats_by_backbone[b], dtype=np.float64)
        np.savez_compressed(
            fpath,
            embed=feats_arr.astype(np.float32),
            n_done=np.asarray([len(rows)], dtype=np.int64),
        )
        feature_paths[b] = str(fpath)
    return {
        "input_root": str(root),
        "mirror_dir": str(mirror),
        "metadata_path": str(mirror / METADATA_MEMBER),
        "features_path": feature_paths["dinov2ref"],
        "features_paths": feature_paths,
        "n_images": len(rows),
        "n_patients": int(n_patients),
        "dim": int(dim),
    }


# --------------------------------------------------------------------------- #
# Kernel emit (refuses unless the freeze gate passes)
# --------------------------------------------------------------------------- #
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


def emit_main(payload, gate, full_slug, slug, version):
    payload_json = json.dumps(payload, sort_keys=True)
    gate_json = json.dumps(gate, sort_keys=True)
    return '''#!/usr/bin/env python3
"""p0-fix1-t7 duplicate sensitivity analyses: private Kaggle CPU kernel.

Banner: Paper 0, frozen protocol v1.0; pre-specified analysis.
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Boots a sha256-pinned payload of t9_dup_collapse.py and rob_engine.py,
validates the freeze gate record embedded only after paper0/FREEZE.txt
matched paper0/PROTOCOL.md at emit time, self-checks the audit t4 duplicate
aggregates, and runs the 18 duplicate cells (group-aware folds and
duplicate-collapsed x dinov2ref/clip/convnext x pHash thresholds 6/8/10 on
p0-split-01) x both poolings = 36 result configs with atomic per-cell resume.
Aggregate-only dup_summary.json, cells/*.json, manifest.json and events.jsonl
leave the VM; the re-pulls are sha256-verified.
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
PROTOCOL_BANNER = %r
STAMP = %r
TASK_ID = %r
KERNEL_SLUG = %r
KERNEL_TITLE = %r
KERNEL_VERSION = %r
MAX_UNIT_S = %r
CAP_TOTAL_S = %r
PAYLOAD = json.loads(%r)
GATE = json.loads(%r)


def _utc():
    return time.strftime("%%Y-%%m-%%dT%%H:%%M:%%SZ", time.gmtime())


def _redact(text):
    s = str(text)
    return re.sub(r"(hf_|KGAT_|sk-|ghp_)[A-Za-z0-9_\\-]{6,}", "<redacted>", s)


def _log(event, **kw):
    rec = {"event": event, "ts": _utc(), "task": TASK_ID, "banner": BANNER,
           "protocol_banner": PROTOCOL_BANNER}
    rec.update(kw)
    print(json.dumps(rec, sort_keys=True, default=str), flush=True)


def _boot_payload():
    root = tempfile.mkdtemp(prefix="p0f1t7_payload_")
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
    out_dir = os.environ.get("P0T9_OUT_DIR", "/kaggle/working/out")
    private_dir = os.environ.get("P0T9_PRIVATE_DIR",
                                 "/kaggle/working/private_scores")
    workers = int(os.environ.get("P0T9_WORKERS", "4"))
    phash_workers = int(os.environ.get("P0T9_PHASH_WORKERS", "4"))
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, "dup_summary.json")
    report = {"banner": BANNER, "protocol_banner": PROTOCOL_BANNER,
              "stamp": STAMP, "task": TASK_ID,
              "kernel_slug": KERNEL_SLUG, "kernel_title": KERNEL_TITLE,
              "kernel_version": KERNEL_VERSION, "started_utc": _utc()}
    root = None
    try:
        if os.environ.get("P0T9_ALLOW_LOCAL") != "1":
            if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE") \\
                    and not os.path.isdir("/kaggle/input"):
                raise RuntimeError("VM_REQUIRED")
        root = _boot_payload()
        sys.path.insert(0, os.path.join(root, "scripts/paper0/rob"))
        import t9_dup_collapse as mod
        gate_ok = mod.validate_gate_record(GATE)
        res = mod.run_vm(out_dir, KERNEL_SLUG, KERNEL_VERSION,
                         kernel_title=KERNEL_TITLE, started_ts=t0,
                         gate=GATE, synthetic=False, private_dir=private_dir,
                         workers=workers, phash_workers=phash_workers,
                         wall_cap_s=MAX_UNIT_S, cap_total_s=CAP_TOTAL_S)
        result_sha = hashlib.sha256(open(result_path, "rb").read()).hexdigest()
        manifest_path = os.path.join(out_dir, "manifest.json")
        manifest_sha = (hashlib.sha256(open(manifest_path, "rb").read())
                        .hexdigest() if os.path.isfile(manifest_path)
                        else None)
        _log("done", status=res.get("status"),
             elapsed_s=res.get("elapsed_s"),
             n_cells_complete=res.get("n_cells_complete"),
             n_cells_expected=res.get("n_cells_expected"),
             protocol_sha256=gate_ok.get("protocol_sha256"),
             freeze_sha256=gate_ok.get("freeze_sha256"),
             result_sha256=result_sha, manifest_sha256=manifest_sha)
        return 0 if res.get("status") == "OK" else 1
    except Exception as exc:
        tb = _redact(traceback.format_exc())
        report["error"] = {"type": type(exc).__name__,
                           "code": getattr(exc, "code", None),
                           "message": _redact(str(exc))[:400]}
        report["traceback_tail"] = tb[-2000:]
        report["elapsed_s"] = round(time.time() - t0, 2)
        report["wall_cap_s"] = MAX_UNIT_S
        report["cap_total_s"] = CAP_TOTAL_S
        report["wall_over_cap"] = bool(time.time() - t0 > CAP_TOTAL_S)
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
''' % (BANNER, PROTOCOL_BANNER, STAMP, TASK_ID, full_slug, slug,
       int(version), MAX_UNIT_S, CAP_TOTAL_S, payload_json, gate_json)


def load_change_record_pins(change_record_path=None):
    """Read the fix1-t2 change record and verify its engine pins."""
    p = Path(change_record_path or (MEDCV / CHANGE_RECORD_REL))
    if not p.is_file():
        raise T9Error("change_record_missing", {})
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise T9Error("change_record_invalid", {})
    post = obj.get("post_change_files", {}) or {}
    eng = str((post.get("rob_engine.py") or {}).get("sha256") or "").lower()
    grid = str(
        (post.get("rob_grid_kernel.py") or {}).get("sha256") or "").lower()
    if eng != ENGINE_EXPECTED_SHA256:
        raise T9Error("change_record_engine_pin_mismatch",
                      {"record": eng, "expected": ENGINE_EXPECTED_SHA256})
    if grid != GRID_KERNEL_EXPECTED_SHA256:
        raise T9Error("change_record_grid_kernel_pin_mismatch",
                      {"record": grid,
                       "expected": GRID_KERNEL_EXPECTED_SHA256})
    return {
        "change_record_rel": CHANGE_RECORD_REL,
        "change_record_sha256": sha256_file(p),
        "rob_engine.py": eng,
        "rob_grid_kernel.py": grid,
    }


def verify_fixed_engine_pins(engine_path=None, grid_path=None,
                             change_record_path=None):
    """Fixed engine and grid kernel live sha256 must equal change_record pins."""
    rec = load_change_record_pins(change_record_path=change_record_path)
    ep = Path(engine_path or (MEDCV / ENGINE_REL))
    gp = Path(grid_path or (MEDCV / GRID_KERNEL_REL))
    if not ep.is_file():
        raise T9Error("engine_file_missing", {})
    if not gp.is_file():
        raise T9Error("grid_kernel_file_missing", {})
    eng_sha = sha256_file(ep)
    grid_sha = sha256_file(gp)
    if eng_sha != rec["rob_engine.py"]:
        raise T9Error("engine_live_sha256_mismatch",
                      {"observed": eng_sha, "expected": rec["rob_engine.py"]})
    if grid_sha != rec["rob_grid_kernel.py"]:
        raise T9Error("grid_kernel_live_sha256_mismatch",
                      {"observed": grid_sha,
                       "expected": rec["rob_grid_kernel.py"]})
    return {
        "ok": True,
        "change_record": rec,
        "rob_engine_live_sha256": eng_sha,
        "rob_grid_kernel_live_sha256": grid_sha,
    }


def verify_dinov2ref_manifest(manifest_path=None):
    """Verify the p0-fix1-t1 output manifest pins for dinov2ref features."""
    p = Path(manifest_path or (MEDCV / DINOV2REF_MANIFEST_REL))
    if not p.is_file():
        raise T9Error("dinov2ref_manifest_missing", {})
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise T9Error("dinov2ref_manifest_invalid", {})
    ff = obj.get("feature_file") or {}
    n_done = obj.get("n_done")
    if n_done is None:
        n_done = obj.get("n_images")
    checks = {
        "status_complete": obj.get("status") == "COMPLETE",
        "dim_768": int(obj.get("dim", -1)) == 768,
        "file_name": str(ff.get("name") or "") == DINOV2REF_FEATURE_FILE,
        "file_bytes": int(ff.get("bytes", -1)) == DINOV2REF_FEATURE_BYTES,
        "file_sha256": str(ff.get("sha256") or "").lower()
        == DINOV2REF_FEATURE_SHA256,
        "n_done": bool(int(n_done if n_done is not None else -1)
                       == EXPECTED_N_IMAGES),
        "n_images": bool(int(obj.get("n_images", -1)) == EXPECTED_N_IMAGES),
    }
    if not all(checks.values()):
        raise T9Error("dinov2ref_manifest_pin_mismatch", {"checks": checks})
    return {
        "manifest_rel": DINOV2REF_MANIFEST_REL,
        "manifest_sha256": sha256_file(p),
        "feature_file": {
            "name": DINOV2REF_FEATURE_FILE,
            "bytes": DINOV2REF_FEATURE_BYTES,
            "sha256": DINOV2REF_FEATURE_SHA256,
        },
        "checks": checks,
    }


def collect_payload(module_path=None, engine_path=None):
    module_path = Path(module_path or (MEDCV / MODULE_REL))
    engine_path = Path(engine_path or (MEDCV / ENGINE_REL))
    out = {}
    for rel, p in ((MODULE_REL, module_path), (ENGINE_REL, engine_path)):
        blob = p.read_bytes()
        out[rel] = {
            "sha256": sha256_bytes(blob),
            "bytes": len(blob),
            "b64": base64.b64encode(zlib.compress(blob, 9)).decode("ascii"),
        }
    return out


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
        validated = validate_gate_record(loaded)
    except Exception:
        return {"ok": False, "reason": "gate_invalid"}
    return {"ok": True, "protocol_sha256": validated["protocol_sha256"],
            "freeze_sha256": validated["freeze_sha256"]}


def emit_kernel(out_dir, slug, version, freeze_path=None, protocol_path=None,
                module_path=None, engine_path=None):
    """Emit the private Kaggle CPU kernel; refuses unless pins and gate pass."""
    out_dir = Path(out_dir)
    slug = str(slug).strip().strip("/")
    if "/" in slug:
        owner, _, bare = slug.rpartition("/")
        if owner != KAGGLE_USER:
            raise T9Error("slug_owner_mismatch", {"owner": owner})
        slug = bare
    if not slug:
        raise T9Error("slug_required", {})
    if not isinstance(version, int) or version <= 0:
        raise T9Error("version_positive_int_required", {})
    kdir = out_dir / "kernel"

    def _clear_kernel():
        for name in ("main.py", "kernel-metadata.json"):
            p = kdir / name
            if p.is_file():
                p.unlink()

    try:
        gate_full = verify_freeze(freeze_path=freeze_path,
                                  protocol_path=protocol_path)
        engine_pins = verify_fixed_engine_pins()
        manifest_pins = verify_dinov2ref_manifest()
    except T9Error:
        _clear_kernel()
        raise
    gate = {
        "ok": True,
        "protocol_sha256": gate_full["protocol_sha256"],
        "freeze_sha256": gate_full["freeze_sha256"],
        "freeze_recorded_sha256": gate_full["freeze_recorded_sha256"],
    }
    kdir.mkdir(parents=True, exist_ok=True)
    payload = collect_payload(module_path=module_path,
                              engine_path=engine_path)
    engine_payload_ok = bool(
        payload.get(ENGINE_REL, {}).get("sha256") == ENGINE_EXPECTED_SHA256)
    if not engine_payload_ok:
        _clear_kernel()
        raise T9Error("engine_payload_sha256_mismatch",
                      {"observed": payload.get(ENGINE_REL, {}).get("sha256"),
                       "expected": ENGINE_EXPECTED_SHA256})
    full_slug = KAGGLE_USER + "/" + slug
    text = emit_main(payload, gate, full_slug, slug, version)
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
    scan = token_shape_scan_paths([kdir, MEDCV / MODULE_REL, MEDCV / TEST_REL])
    n_cells_expected = len(enumerate_cells())
    checks = {
        "compiles": True,
        "is_private": meta.get("is_private") is True,
        "enable_gpu": meta.get("enable_gpu"),
        "enable_tpu": meta.get("enable_tpu"),
        "enable_internet": meta.get("enable_internet"),
        "kernel_type": meta.get("kernel_type"),
        "language": meta.get("language"),
        "session_timeout_seconds": meta.get("session_timeout_seconds"),
        "session_timeout_le_2700": int(meta.get(
            "session_timeout_seconds", -1)) <= 2700,
        "id": meta.get("id"),
        "title": meta.get("title"),
        "dataset_sources": meta.get("dataset_sources"),
        "kernel_sources": meta.get("kernel_sources"),
        "competition_sources": meta.get("competition_sources"),
        "n_cells_expected": int(n_cells_expected),
        "payload_roundtrip": rt,
        "gate_roundtrip": gt,
        "gate_ok": True,
        "engine_pin_ok": bool(engine_payload_ok),
        "grid_kernel_pin_ok": bool(
            engine_pins["rob_grid_kernel_live_sha256"]
            == GRID_KERNEL_EXPECTED_SHA256),
        "dinov2ref_manifest_pin_ok": bool(
            all(manifest_pins["checks"].values())),
        "engine_pins": engine_pins,
        "dinov2ref_manifest_pins": manifest_pins,
        "token_scan": scan,
    }
    ok = (checks["compiles"] and checks["is_private"]
          and checks["enable_gpu"] is False and checks["enable_tpu"] is False
          and checks["enable_internet"] is False
          and checks["kernel_type"] == "script"
          and checks["language"] == "python"
          and checks["session_timeout_le_2700"]
          and checks["id"] == full_slug and checks["title"] == slug
          and checks["dataset_sources"] == list(DATASET_SOURCES)
          and checks["kernel_sources"] == []
          and checks["competition_sources"] == []
          and checks["n_cells_expected"] == 36
          and checks["engine_pin_ok"] and checks["grid_kernel_pin_ok"]
          and checks["dinov2ref_manifest_pin_ok"]
          and rt.get("ok") and gt.get("ok")
          and set((rt.get("files") or {}).keys()) == {MODULE_REL, ENGINE_REL}
          and scan.get("credential_hits") == 0)
    checks["ok"] = bool(ok)
    record = {
        "banner": BANNER, "protocol_banner": PROTOCOL_BANNER, "stamp": STAMP,
        "task": TASK_ID,
        "status": "EMITTED" if ok else "EMIT_CHECK_FAILED",
        "slug": slug, "kernel_slug": full_slug, "kernel_version": version,
        "max_unit_s": float(MAX_UNIT_S), "cap_total_s": float(CAP_TOTAL_S),
        "protocol_sha256": gate["protocol_sha256"],
        "freeze_sha256": gate["freeze_sha256"],
        "gate": gate,
        "engine_pins": engine_pins,
        "dinov2ref_manifest_pins": manifest_pins,
        "n_cells_expected": int(n_cells_expected),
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
# Dry-run / finalize (Mac)
# --------------------------------------------------------------------------- #
def dry_run(out_dir, module_path=None, engine_path=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = {}

    try:
        live_gate = verify_freeze()
        checks["live_freeze_gate_ok"] = True
        live_gate_status = {
            "ok": True,
            "protocol_sha256": live_gate["protocol_sha256"],
            "freeze_sha256": live_gate["freeze_sha256"],
        }
    except T9Error as exc:
        checks["live_freeze_gate_ok"] = False
        live_gate_status = {
            "ok": False,
            "status": "BLOCKED_FREEZE",
            "reason": exc.detail.get("reason"),
        }
    try:
        ep = verify_fixed_engine_pins()
        checks["fixed_engine_pins_ok"] = bool(ep.get("ok") is True)
    except T9Error:
        checks["fixed_engine_pins_ok"] = False
    try:
        mp = verify_dinov2ref_manifest()
        checks["dinov2ref_manifest_pin_ok"] = bool(
            all(mp["checks"].values()))
    except T9Error:
        checks["dinov2ref_manifest_pin_ok"] = False

    tmp = Path(tempfile.mkdtemp(prefix="p0f1t7_dryrun_"))
    try:
        fix = make_synthetic_fixture(tmp / "input", n_patients=40, n_pos=20,
                                     dim=4, seed=7)
        run_out = tmp / "run_out"
        res = run_vm(run_out, KAGGLE_USER + "/dry-run-slug", 0,
                     kernel_title="dry-run-slug", input_root=fix["input_root"],
                     synthetic=True, enforce_pins=False, expected_t4=None,
                     private_dir=str(tmp / "private"), max_iter=80,
                     workers=1, phash_workers=2, projection_enabled=False)
        res_path = run_out / RESULT_NAME
        ev_path = run_out / EVENTS_NAME
        cells_dir = run_out / CELLS_DIRNAME
        res_text = res_path.read_text(encoding="utf-8")
        ev_text = ev_path.read_text(encoding="utf-8")
        loaded = json.loads(res_text)
        cell_texts = [p.read_text(encoding="utf-8")
                      for p in sorted(cells_dir.glob("*.json"))]
        checks["synthetic_run_status_ok"] = bool(
            res["status"] == "SYNTHETIC_OK")
        exp_ids = expected_cell_ids()
        got_ids = {c["cell_id"] for c in loaded.get("cells", [])}
        checks["synthetic_cells_36"] = bool(
            loaded.get("n_cells_expected") == 36
            and loaded.get("n_cells_complete") == 36
            and len(loaded.get("cells", [])) == 36
            and got_ids == exp_ids
            and len(loaded.get("thresholds", [])) == 3)
        checks["synthetic_aggregate_only"] = bool(
            assert_aggregate_only(loaded) == []
            and all(assert_aggregate_only(json.loads(t)) == []
                    for t in cell_texts)
            and "SYN_P" not in res_text and "sim_" not in res_text)
        checks["synthetic_no_ids_in_events"] = bool(
            "SYN_P" not in ev_text and "sim_" not in ev_text)
        checks["synthetic_no_ids_in_cells"] = bool(all(
            "SYN_P" not in t and "sim_" not in t for t in cell_texts))
        checks["synthetic_ci_null_all"] = bool(all(
            c.get("ci") is None and c.get("reason") == CI_REASON
            and c["primary_delta_select"].get("ci") is None
            and c["secondary_deltas"]["delta_images"].get("ci") is None
            and c["secondary_deltas"]["delta_train"].get("ci") is None
            and all(c["arms"][a].get("ci") is None
                    for a in ("A", "B", "C", "A_restricted"))
            for c in loaded.get("cells", [])))
        checks["synthetic_arm_recount_match"] = bool(all(
            c.get("arm_recount_match") is True
            and c.get("engine_counts_match") is True
            for c in loaded.get("cells", [])))
        checks["synthetic_fold_counts_match"] = bool(all(
            c.get("fold_counts_match") is True
            for c in loaded.get("cells", [])))
        checks["synthetic_group_aware_zero_cross_fold_groups"] = bool(all(
            c["analysis"] != "group_aware"
            or c["fold_counts"].get("n_duplicate_groups_crossing_folds") == 0
            for c in loaded.get("cells", [])))
        checks["synthetic_collapse_counts_reported"] = bool(all(
            c["analysis"] != "duplicate_collapsed"
            or "n_patients_dropped" in c["cohort_counts"]
            for c in loaded.get("cells", [])))
        tga = loaded.get("threshold_group_aggregates", {})
        checks["synthetic_group_aggregates_6_8_10"] = bool(
            set(tga.keys()) == {"6", "8", "10"}
            and tga["6"]["n_near_pairs"] <= tga["8"]["n_near_pairs"]
            <= tga["10"]["n_near_pairs"]
            and all("n_duplicate_groups" in tga[k] for k in ("6", "8", "10")))
        checks["synthetic_private_scores_written"] = bool(
            all(c.get("private_scores_written") is True
                and c.get("private_scores_present") is True
                for c in loaded.get("cells", []))
            and len(list((tmp / "private").glob("*.npz"))) == 36
            and str(tmp / "private") not in res_text)
        checks["synthetic_img_id_format"] = bool(
            loaded.get("img_id_format_check", {}).get("format_consistent")
            is True
            and loaded["img_id_format_check"]["n_ids"] == 80)
        # resume: complete skip of already-present cells
        cell_hashes_before = {
            p.name: sha256_file(p) for p in sorted(cells_dir.glob("*.json"))}
        res2 = run_vm(run_out, KAGGLE_USER + "/dry-run-slug", 0,
                      kernel_title="dry-run-slug",
                      input_root=fix["input_root"], synthetic=True,
                      enforce_pins=False, expected_t4=None,
                      private_dir=str(tmp / "private"), max_iter=80,
                      workers=1, phash_workers=2, projection_enabled=False,
                      resume=True)
        cell_hashes_after = {
            p.name: sha256_file(p) for p in sorted(cells_dir.glob("*.json"))}
        checks["synthetic_resume_skips_completed"] = bool(
            res2["status"] == "SYNTHETIC_OK"
            and res2["resume"]["n_skipped_completed"] == 36
            and res2["resume"]["n_computed"] == 0
            and cell_hashes_before == cell_hashes_after)
        # mismatch self-check stops before any cell run / summary write
        observed = json.loads(json.dumps(
            json.loads(res_text)["t4_self_check"]["observed"]))
        bad = json.loads(json.dumps(observed))
        bad["exact"]["n_groups"] = int(bad["exact"]["n_groups"]) + 1
        mismatch_stopped = False
        try:
            run_vm(tmp / "mismatch_out", KAGGLE_USER + "/dry-run-slug", 0,
                   kernel_title="dry-run-slug",
                   input_root=fix["input_root"], synthetic=True,
                   enforce_pins=False, expected_t4=bad,
                   private_dir=str(tmp / "private2"), max_iter=60,
                   workers=1, phash_workers=2, projection_enabled=False)
        except T9Error as exc:
            mismatch_stopped = bool(
                exc.code == "t4_reproduction_mismatch"
                and not (tmp / "mismatch_out" / RESULT_NAME).exists()
                and not (tmp / "mismatch_out" / CELLS_DIRNAME
                         / "group_aware__dinov2ref__t6__max.json").exists())
        checks["synthetic_t4_mismatch_stops"] = mismatch_stopped

        proto = tmp / "PROTOCOL.md"
        proto.write_text("dry-run protocol bytes\n", encoding="utf-8")
        psha = sha256_bytes(proto.read_bytes())
        good_freeze = tmp / "FREEZE.txt"
        good_freeze.write_text("sha256: %s\n" % psha, encoding="utf-8")
        bad_freeze = tmp / "BAD_FREEZE.txt"
        bad_freeze.write_text("sha256: %s\n" % ("0" * 64), encoding="utf-8")
        blocked_dir = tmp / "blocked_out"
        refusal_missing = False
        try:
            emit_kernel(blocked_dir, "dry-run-slug", 1,
                        freeze_path=tmp / "NO_FREEZE.txt",
                        protocol_path=proto, module_path=module_path,
                        engine_path=engine_path)
        except T9Error as exc:
            refusal_missing = bool(
                exc.code == "freeze_blocked"
                and exc.detail.get("status") == "BLOCKED_FREEZE"
                and not (blocked_dir / "kernel" / "main.py").exists())
        refusal_wrong = False
        try:
            emit_kernel(blocked_dir, "dry-run-slug", 1,
                        freeze_path=bad_freeze, protocol_path=proto,
                        module_path=module_path, engine_path=engine_path)
        except T9Error as exc:
            refusal_wrong = bool(
                exc.code == "freeze_blocked"
                and not (blocked_dir / "kernel" / "main.py").exists())
        checks["freeze_refusal_missing"] = refusal_missing
        checks["freeze_refusal_wrong"] = refusal_wrong
        emit_dir = tmp / "emit_out"
        rec = emit_kernel(emit_dir, "dry-run-slug", 1,
                          freeze_path=good_freeze, protocol_path=proto,
                          module_path=module_path, engine_path=engine_path)
        checks["kernel_emit_checks_ok"] = bool(rec["checks"]["ok"])
        checks["kernel_compiles"] = bool(rec["checks"]["compiles"])
        checks["kernel_metadata_ok"] = bool(
            rec["checks"]["is_private"] is True
            and rec["checks"]["enable_gpu"] is False
            and rec["checks"]["enable_tpu"] is False
            and rec["checks"]["enable_internet"] is False
            and rec["checks"]["kernel_type"] == "script"
            and rec["checks"]["language"] == "python"
            and rec["checks"]["dataset_sources"] == list(DATASET_SOURCES)
            and rec["checks"]["kernel_sources"] == []
            and rec["checks"]["competition_sources"] == []
            and rec["checks"]["session_timeout_le_2700"]
            and rec["checks"]["n_cells_expected"] == 36)
        checks["kernel_payload_roundtrip"] = bool(
            rec["checks"]["payload_roundtrip"]["ok"]
            and set(rec["checks"]["payload_roundtrip"]["files"]) == {
                MODULE_REL, ENGINE_REL})
        checks["kernel_gate_roundtrip"] = bool(
            rec["checks"]["gate_roundtrip"]["ok"])
        checks["kernel_engine_pin_ok"] = bool(
            rec["checks"]["engine_pin_ok"]
            and rec["checks"]["grid_kernel_pin_ok"]
            and rec["checks"]["dinov2ref_manifest_pin_ok"])
        checks["kernel_token_scan_zero"] = bool(
            rec["checks"]["token_scan"]["credential_hits"] == 0)
        # wrong engine payload refused
        fake_engine = tmp / "fake_engine.py"
        fake_engine.write_text("# not the fixed engine\n", encoding="utf-8")
        bad_engine_dir = tmp / "bad_engine_out"
        engine_refusal = False
        try:
            emit_kernel(bad_engine_dir, "dry-run-slug", 1,
                        freeze_path=good_freeze, protocol_path=proto,
                        module_path=module_path, engine_path=fake_engine)
        except T9Error as exc:
            engine_refusal = bool(
                exc.code == "engine_payload_sha256_mismatch"
                and not (bad_engine_dir / "kernel" / "main.py").exists())
        checks["engine_pin_refusal"] = engine_refusal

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
            except T9Error:
                pass
        try:
            validate_gate_record({
                "ok": True, "protocol_sha256": psha,
                "freeze_sha256": sha256_bytes(good_freeze.read_bytes()),
                "freeze_recorded_sha256": [psha]})
        except T9Error:
            gate_refusals = False
        checks["kernel_gate_refusals"] = bool(gate_refusals)

        scan = token_shape_scan_paths([
            out_dir, MEDCV / MODULE_REL, MEDCV / TEST_REL,
        ])
        checks["token_scan_zero"] = bool(scan["credential_hits"] == 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    bool_checks = {k: v for k, v in checks.items() if isinstance(v, bool)}
    all_ok = bool(bool_checks) and all(bool_checks.values())
    record = {
        "banner": BANNER, "protocol_banner": PROTOCOL_BANNER,
        "stamp": STAMP, "task": TASK_ID,
        "checked_utc": _utc(),
        "status": "PASS" if all_ok else "FAIL",
        "freeze_gate_live": live_gate_status,
        "checks": checks,
        "ok": all_ok,
    }
    _write_json(out_dir / "build_record.json", record)
    return record


RAW_ID_PATTERNS = {
    "pat_id": re.compile(r"PAT_[0-9]"),
    "syn_patient": re.compile(r"SYN_P[0-9]"),
    "syn_image": re.compile(r"sim_[0-9]"),
}


def check_pulled_allowlist(pulled_root):
    """Pull allowlist: only out aggregate JSON/JSONL/manifest + root log."""
    root = Path(pulled_root)
    if not root.is_dir():
        return {"ok": False, "problems": ["pulled_root_missing"], "files": []}
    problems = []
    files = []
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(root).as_posix()
        files.append(rel)
        low = rel.lower()
        if (low.endswith(".npz") or low.endswith(".pt")
                or "private_scores" in low or low.endswith(".csv")
                or low.endswith(".csv.gz")):
            problems.append("private/data file forbidden: " + rel)
            continue
        ok = False
        if rel in ("out/%s" % RESULT_NAME, "out/%s" % MANIFEST_NAME,
                   "out/%s" % EVENTS_NAME):
            ok = True
        elif rel.startswith("out/%s/" % CELLS_DIRNAME) and rel.endswith(
                ".json"):
            rest = rel[len("out/%s/" % CELLS_DIRNAME):-len(".json")]
            if rest and "/" not in rest:
                ok = True
        elif "/" not in rel and rel.endswith(".log"):
            ok = True
        elif rel == "out/kernel_error.json":
            ok = True
        if not ok:
            problems.append("not in pull allowlist: " + rel)
    return {"ok": len(problems) == 0, "problems": problems[:50],
            "files": files}


def verify_pull(pulled_root):
    """Hash-verify, aggregate-guard and raw-id-scan a pulled output tree."""
    root = Path(pulled_root)
    allow = check_pulled_allowlist(root)
    problems = list(allow["problems"])
    files = []
    if allow["files"]:
        for rel in allow["files"]:
            p = root / rel
            files.append({"rel": rel, "bytes": int(p.stat().st_size),
                          "sha256": sha256_file(p)})
    manifest_path = root / "out" / MANIFEST_NAME
    summary_path = root / "out" / RESULT_NAME
    events_path = root / "out" / EVENTS_NAME
    cells_dir = root / "out" / CELLS_DIRNAME
    manifest = None
    summary = None
    cells = {}
    texts = {}
    checks = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            texts[manifest_path.relative_to(root).as_posix()] = \
                manifest_path.read_text(encoding="utf-8")
        except (OSError, ValueError):
            problems.append("manifest_unreadable")
    else:
        problems.append("manifest_missing")
    if summary_path.is_file():
        try:
            summary_text = summary_path.read_text(encoding="utf-8")
            summary = json.loads(summary_text)
            texts[summary_path.relative_to(root).as_posix()] = summary_text
        except (OSError, ValueError):
            problems.append("summary_unreadable")
    else:
        problems.append("summary_missing")
    if events_path.is_file():
        try:
            ev_text = events_path.read_text(encoding="utf-8",
                                            errors="replace")
            texts[events_path.relative_to(root).as_posix()] = ev_text
            checks["events_aggregate_only"] = True
            for line in ev_text.splitlines():
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    checks["events_aggregate_only"] = False
                    break
                if assert_aggregate_only(ev):
                    checks["events_aggregate_only"] = False
                    break
        except OSError:
            problems.append("events_unreadable")
    else:
        checks["events_present"] = False
        problems.append("events_missing")
    if cells_dir.is_dir():
        for f in sorted(cells_dir.glob("*.json")):
            try:
                txt = f.read_text(encoding="utf-8")
                obj = json.loads(txt)
            except (OSError, ValueError):
                problems.append("cell_unreadable: " + f.name)
                continue
            cells[f.stem] = obj
            texts[f.relative_to(root).as_posix()] = txt
    else:
        problems.append("cells_dir_missing")

    checks["manifest_found"] = bool(manifest is not None)
    checks["summary_found"] = bool(summary is not None)
    checks["manifest_aggregate_only"] = bool(
        manifest is None or assert_aggregate_only(manifest) == [])
    checks["summary_aggregate_only"] = bool(
        summary is None or assert_aggregate_only(summary) == [])
    checks["cells_aggregate_only"] = bool(all(
        assert_aggregate_only(c) == [] for c in cells.values()))
    # manifest hash pins
    if manifest is not None and summary is not None:
        sm = manifest.get("summary") or {}
        checks["summary_sha_matches_manifest"] = bool(
            sm.get("sha256") == sha256_file(summary_path)
            and int(sm.get("bytes", -1)) == int(summary_path.stat().st_size))
        ev = manifest.get("events") or {}
        checks["events_sha_matches_manifest"] = bool(
            events_path.is_file()
            and ev.get("sha256") == sha256_file(events_path)
            and int(ev.get("bytes", -1)) == int(events_path.stat().st_size))
        m_cells = manifest.get("cells") or {}
        checks["expected_36_cell_files"] = bool(len(cells) == 36)
        checks["manifest_cell_set_matches"] = bool(
            set(m_cells.keys()) == set(cells.keys()))
        cell_hash_ok = True
        for cid, obj in cells.items():
            entry = m_cells.get(cid) or {}
            fp = cells_dir / (cid + ".json")
            if not fp.is_file():
                cell_hash_ok = False
                break
            if (entry.get("sha256") != sha256_file(fp)
                    or int(entry.get("bytes", -1))
                    != int(fp.stat().st_size)):
                cell_hash_ok = False
                break
        checks["cell_shas_match_manifest"] = bool(cell_hash_ok)
        checks["manifest_n_cells_36"] = bool(
            manifest.get("n_cells_expected") == 36
            and manifest.get("n_cells_complete") == 36)
    # raw-id / b3-fold scan over pulled aggregate texts
    raw_hits = []
    b3_hits = 0
    for name, text in texts.items():
        if "b3-fold" in text:
            b3_hits += 1
        for pat_name, pat in RAW_ID_PATTERNS.items():
            if pat.search(text):
                raw_hits.append({"file": name, "pattern": pat_name})
    checks["no_b3_fold_reference"] = bool(b3_hits == 0)
    checks["raw_id_scan_zero"] = bool(len(raw_hits) == 0)
    checks["pull_allowlist_ok"] = bool(allow["ok"])
    for k, v in checks.items():
        if not v:
            problems.append("check_failed: " + k)
    ok = bool(problems == [] and all(checks.values()))
    return {
        "ok": bool(ok),
        "checks": checks,
        "problems": problems,
        "allowlist": allow,
        "files": files,
        "manifest": manifest,
        "summary": summary,
        "cells": cells,
        "pulled_root": str(root),
    }


def _finalize_checks(res, cells, verify):
    checks = {}
    if res is None:
        return {"summary_present": False}
    synthetic = bool(res.get("synthetic"))
    checks["banner_ok"] = bool(
        res.get("banner") == BANNER
        and res.get("protocol_banner") == PROTOCOL_BANNER)
    checks["stamp_ok"] = bool(res.get("stamp") == STAMP)
    checks["task_ok"] = bool(res.get("task") == TASK_ID)
    checks["status_ok"] = bool(
        res.get("status") in ("OK", "SYNTHETIC_OK"))
    checks["n_cells_expected_36"] = bool(
        res.get("n_cells_expected") == 36
        and res.get("n_result_configs_expected") == 36)
    checks["n_cells_complete_36"] = bool(
        res.get("n_cells_complete") == 36
        and res.get("n_result_configs_complete") == 36
        and len(cells) == 36)
    checks["salt_is_p0_split_01_only"] = bool(
        res.get("salt") == SALT
        and all(c.get("salt") == SALT for c in cells.values()))
    checks["protocol_sha256_format"] = bool(
        HEX64_RE.match(str(res.get("protocol_sha256") or "").lower()))
    checks["freeze_sha256_format"] = bool(
        HEX64_RE.match(str(res.get("freeze_sha256") or "").lower()))
    checks["freeze_gate_ok"] = bool(
        isinstance(res.get("freeze_gate"), dict)
        and res["freeze_gate"].get("ok") is True)
    if synthetic:
        checks["metadata_pin_ok"] = bool(
            int(res.get("metadata_bytes", -1)) > 0
            and len(str(res.get("metadata_sha256") or "")) == 64)
        checks["features_pin_ok"] = bool(all(
            b in (res.get("features") or {})
            and len(str((res.get("features") or {}).get(b, {}).get(
                "file_sha256", ""))) == 64
            for b in BACKBONES))
        checks["t4_self_check_present"] = True
        checks["t4_self_check_all_true"] = bool(
            res.get("t4_self_check", {}).get("checked") is not True
            or res["t4_self_check"].get("all_true") is True)
        checks["t4_required_statements_true"] = bool(
            res.get("t4_self_check", {}).get("checked") is not True
            or all(bool(v) for v in (res["t4_self_check"].get(
                "required_statements") or {}).values()))
        checks["freeze_now_matches_result"] = True
    else:
        checks["metadata_pin_ok"] = bool(
            res.get("metadata_bytes") == METADATA_BYTES
            and res.get("metadata_sha256") == METADATA_SHA256)
        feats = res.get("features") or {}
        feat_ok = True
        for b in BACKBONES:
            cfg = BACKBONE_CONFIGS[b]
            fi = feats.get(b) or {}
            if not (fi.get("file_bytes") == int(cfg["file_bytes"])
                    and fi.get("file_sha256") == cfg["file_sha256"]
                    and fi.get("feature_key") == cfg["feature_key"]
                    and fi.get("shape") == [EXPECTED_N_IMAGES, int(cfg["dim"])]
                    and fi.get("n_done") in (None, EXPECTED_N_IMAGES)):
                feat_ok = False
        checks["features_pin_ok"] = bool(feat_ok)
        sc = res.get("t4_self_check", {})
        checks["t4_self_check_present"] = bool(
            isinstance(sc, dict) and sc.get("checked") is True
            and isinstance(sc.get("checks"), dict)
            and sc.get("fold_dependent_fields_excluded") is True)
        checks["t4_self_check_all_true"] = bool(
            sc.get("all_true") is True
            and sc.get("match") is True
            and sc.get("n_mismatches") == 0
            and all(bool(v) for v in (sc.get("checks") or {}).values()))
        checks["t4_required_statements_true"] = bool(
            isinstance(sc.get("required_statements"), dict)
            and all(bool(v) for v in sc["required_statements"].values()))
    # per-cell checks
    expected_map = {
        (c["analysis"], c["backbone"], c["threshold"], c["pooling"]):
            c["cell_id"] for c in enumerate_cells()}
    cell_combo_ok = True
    cell_fields_ok = True
    cell_ci_ok = True
    cell_arms_ok = True
    cell_identity_ok = True
    cell_decomp_ok = True
    cell_sens_ok = True
    cell_cohort_ok = True
    cell_collapse_ok = True
    cell_group_aware_ok = True
    cell_fold_ok = True
    cell_agg_ok = True
    cohort_keys = (
        "n_images_before", "n_images_after", "n_images_dropped",
        "n_patients_before", "n_patients_after", "n_patients_dropped",
        "n_positive_patients_after", "n_negative_patients_after",
        "n_biopsied_images_after", "n_biopsied_patients_after",
        "n_biopsied_images_A_restricted_after")
    tga = res.get("threshold_group_aggregates") or {}
    for cid, c in cells.items():
        key = (c.get("analysis"), c.get("backbone"), c.get("threshold"),
               c.get("pooling"))
        if expected_map.get(key) != cid or c.get("cell_id") != cid:
            cell_combo_ok = False
        if not (c.get("status") == "OK" and c.get("ci") is None
                and c.get("reason") == CI_REASON
                and all(isinstance(c.get("checks", {}).get(k), bool)
                        and c["checks"][k] is True
                        for k in (c.get("checks") or {}))):
            cell_fields_ok = False
        arms = c.get("arms") or {}
        ps = c.get("primary_delta_select") or {}
        sd = c.get("secondary_deltas") or {}
        if not (c.get("ci") is None
                and ps.get("ci") is None and ps.get("reason") == CI_REASON
                and sd.get("delta_images", {}).get("ci") is None
                and sd.get("delta_images", {}).get("reason") == CI_REASON
                and sd.get("delta_train", {}).get("ci") is None
                and sd.get("delta_train", {}).get("reason") == CI_REASON
                and all(arms.get(a, {}).get("ci") is None
                        for a in ("A", "B", "C", "A_restricted"))):
            cell_ci_ok = False
        aurocs = {}
        for a in ("A", "B", "C", "A_restricted"):
            au = arms.get(a, {}).get("auroc")
            if not isinstance(au, (int, float)) or not (0.0 <= au <= 1.0):
                cell_arms_ok = False
            aurocs[a] = au
            op = arms.get(a, {}).get("sensitivity_at_spec_0_90") or {}
            if not (float(op.get("target_specificity", -1)) == 0.90
                    and float(op.get("threshold_percentile", -1)) == 90.0
                    and isinstance(op.get("sensitivity"), (int, float))
                    and isinstance(op.get("achieved_specificity"),
                                    (int, float))
                    and "90th percentile" in str(op.get("threshold_rule"))):
                cell_sens_ok = False
        if not (isinstance(ps.get("point"), (int, float))
                and abs(float(ps["point"])
                        - (float(aurocs["A"]) - float(aurocs["A_restricted"])))
                <= 1e-9
                and abs(float(sd.get("delta_images", {}).get("point", 9e9))
                        - (float(aurocs["A_restricted"])
                           - float(aurocs["B"]))) <= 1e-9
                and abs(float(sd.get("delta_train", {}).get("point", 9e9))
                        - (float(aurocs["B"]) - float(aurocs["C"])))
                <= 1e-9):
            cell_identity_ok = False
        if not (sd.get("decomposition", {}).get("within_tolerance")
                is True):
            cell_decomp_ok = False
        cc = c.get("cohort_counts") or {}
        if not all(k in cc for k in cohort_keys):
            cell_cohort_ok = False
        ac = c.get("arm_counts") or {}
        if c.get("analysis") == "duplicate_collapsed":
            ccounts = c.get("collapse_counts") or {}
            if not ccounts:
                cell_collapse_ok = False
            else:
                if not (cc.get("n_images_before", -1)
                        - cc.get("n_images_after", -2)
                        == cc.get("n_images_dropped", -3)
                        and cc.get("n_patients_before", -1)
                        - cc.get("n_patients_after", -2)
                        == cc.get("n_patients_dropped", -3)
                        and cc.get("n_images_dropped_sum_families")
                        == cc.get("n_images_dropped")
                        and sum((cc.get("dropped_by_family") or {}).values())
                        == cc.get("n_images_dropped")
                        and cc.get("all_dropped_accounted") is True
                        and cc.get("biopsied_mask_unchanged") is True
                        and cc.get("representative_mode_used") == "min_img_id"
                        and isinstance(cc.get(
                            "n_groups_representative_differs_from_min_row"),
                            int)
                        and ac.get("A", {}).get("n_images")
                        == cc.get("n_images_after")
                        and ac.get("A", {}).get("n_patients")
                        == cc.get("n_patients_after")
                        and ac.get("A", {}).get("n_positive_patients")
                        == cc.get("n_positive_patients_after")
                        and ac.get("B", {}).get("n_images")
                        == cc.get("n_biopsied_images_after")
                        and ac.get("A_restricted", {}).get("n_images")
                        == cc.get("n_biopsied_images_A_restricted_after")):
                    cell_collapse_ok = False
        else:
            if not (cc.get("n_images_dropped") == 0
                    and cc.get("n_patients_dropped") == 0
                    and ac.get("A", {}).get("n_images")
                    == cc.get("n_images_after")
                    and ac.get("A", {}).get("n_patients")
                    == cc.get("n_patients_after")
                    and ac.get("A", {}).get("n_positive_patients")
                    == cc.get("n_positive_patients_after")
                    and ac.get("B", {}).get("n_images")
                    == cc.get("n_biopsied_images_after")
                    and ac.get("A_restricted", {}).get("n_images")
                    == cc.get("n_biopsied_images_A_restricted_after")):
                cell_group_aware_ok = False
        fc = c.get("fold_counts") or {}
        if c.get("analysis") == "group_aware":
            if not (fc.get("fold_rule") == GROUP_AWARE_FOLD_RULE
                    and fc.get("n_duplicate_groups_crossing_folds") == 0
                    and fc.get("n_images_in_cross_fold_duplicate_groups") == 0
                    and fc.get("all_duplicate_groups_same_fold") is True
                    and fc.get("all_patients_one_fold") is True
                    and fc.get("patients_crossing_outer_folds") == 0
                    and sum(fc.get("fold_sizes_patients", []))
                    == cc.get("n_patients_after")
                    and sum(fc.get("fold_sizes_images", []))
                    == cc.get("n_images_after")
                    and sum(fc.get("fold_sizes_biopsied_images", []))
                    == cc.get("n_biopsied_images_after")):
                cell_fold_ok = False
        else:
            if not (fc.get("fold_rule") == FOLD_RULE
                    and sum(fc.get("fold_sizes_images", []))
                    == cc.get("n_images_after")
                    and sum(fc.get("fold_sizes_biopsied_images", []))
                    == cc.get("n_biopsied_images_after")):
                cell_fold_ok = False
        ga = c.get("group_aggregates") or {}
        if not (ga.get("threshold") == c.get("threshold")
                and ga == tga.get(str(c.get("threshold")))):
            cell_agg_ok = False
    checks["cells_combos_36"] = bool(cell_combo_ok)
    checks["cells_status_and_checks_true"] = bool(cell_fields_ok)
    checks["cells_ci_null_with_reason"] = bool(cell_ci_ok)
    checks["cells_arms_auroc_present"] = bool(cell_arms_ok)
    checks["cells_point_identities"] = bool(cell_identity_ok)
    checks["cells_decomposition_within_tolerance"] = bool(cell_decomp_ok)
    checks["cells_sensitivity_90_present"] = bool(cell_sens_ok)
    checks["cells_cohort_counts_present"] = bool(cell_cohort_ok)
    checks["cells_collapse_counts_consistent"] = bool(cell_collapse_ok)
    checks["cells_group_aware_cohort_consistent"] = bool(cell_group_aware_ok)
    checks["cells_fold_counts_consistent"] = bool(cell_fold_ok)
    checks["cells_group_aggregates_match_threshold_table"] = bool(cell_agg_ok)
    # threshold group aggregates
    thresholds_ok = bool(set(tga.keys()) == {
        str(t) for t in PHASH_THRESHOLDS})
    tga_required_ok = bool(
        thresholds_ok
        and tga["8"]["exact"].get("n_groups") == 15
        and tga["8"]["exact"].get("n_images_in_groups") == 30
        and tga["8"]["near"].get("n_groups") == 26
        and tga["8"]["near"].get("n_images_in_groups") == 68
        and tga["8"]["near"].get("n_pairs") == 54
        and tga["8"]["near"].get("n_groups_crossing_patients") == 8
        and tga["8"]["near"].get("n_images_in_cross_patient_groups") == 32)
    nested_pairs_ok = bool(
        thresholds_ok
        and int(tga["6"].get("n_near_pairs", 9e9))
        <= int(tga["8"].get("n_near_pairs", -1))
        <= int(tga["10"].get("n_near_pairs", -1)))
    checks["threshold_group_aggregates_6_8_10_present"] = bool(thresholds_ok)
    checks["threshold8_audit_group_counts_match"] = bool(
        thresholds_ok if synthetic else tga_required_ok)
    checks["threshold_near_pairs_nested"] = bool(nested_pairs_ok)
    # img_id format check
    imf = res.get("img_id_format_check") or {}
    checks["img_id_format_consistent"] = bool(
        imf.get("format_consistent") is True
        and imf.get("order_rule") == IMG_ID_ORDER_RULE
        and (imf.get("checks") or {}).get("all_unique") is True
        and (imf.get("checks") or {}).get("safe_unique_tokens") is True)
    # top-level run checks and timing
    top_checks = res.get("checks") or {}
    if synthetic:
        checks["top_level_checks_all_true"] = bool(
            top_checks and all(
                v is True
                or (k == "t4_self_check_checked" and v is False)
                or (k == "t4_self_check_all_true" and v is None)
                for k, v in top_checks.items()))
    else:
        checks["top_level_checks_all_true"] = bool(
            top_checks and all(v is True for v in top_checks.values()))
    checks["ci_null_top_level"] = bool(
        res.get("ci") is None and res.get("reason") == CI_REASON
        and res.get("protocol_ci_computed") is False)
    checks["pull_verify_ok"] = bool(verify.get("ok") is True)
    checks["pull_allowlist_ok"] = bool(verify.get("allowlist", {}).get(
        "ok") is True)
    checks["pull_no_b3_fold_reference"] = bool(
        verify.get("checks", {}).get("no_b3_fold_reference") is True)
    checks["pull_raw_id_scan_zero"] = bool(
        verify.get("checks", {}).get("raw_id_scan_zero") is True)
    checks["pull_events_aggregate_only"] = bool(
        verify.get("checks", {}).get("events_aggregate_only") is True)
    timing = res.get("timing") or {}
    checks["wall_over_deadline_false"] = bool(
        timing.get("wall_over_deadline") is False)
    proj = res.get("projection") or {}
    checks["projection_over_deadline_false"] = bool(
        proj.get("over_deadline") is False)
    return checks


def finalize(out_dir, pulled_dir=None, freeze_path=None, protocol_path=None):
    """Verify the pulled run output and write final copies + records."""
    out = Path(out_dir)
    final_dir = out / "out"
    final_dir.mkdir(parents=True, exist_ok=True)
    record = {"banner": BANNER, "protocol_banner": PROTOCOL_BANNER,
              "stamp": STAMP, "task": TASK_ID,
              "checked_utc": _utc(), "checks": {}, "ok": False}
    pulled = Path(pulled_dir) if pulled_dir is not None else out / "pulled"
    if not pulled.is_dir():
        fp = (Path(freeze_path) if freeze_path is not None
              else MEDCV / FREEZE_REL)
        record["status"] = ("WAITING_FOR_FREEZE" if not fp.is_file()
                            else "RESULT_MISSING")
        record["resolved_output"] = None
        _write_json(final_dir / "finalize_record.json", record)
        return record
    verify = verify_pull(pulled)
    record["verify"] = {"pulled_root": str(pulled),
                        "checks": verify["checks"],
                        "problems": verify["problems"],
                        "ok": verify["ok"]}
    _write_json(final_dir / "verify_record.json", verify)
    res = verify.get("summary")
    cells = verify.get("cells") or {}
    checks = _finalize_checks(res, cells, verify)
    # live freeze agreement (real runs)
    if res is not None and not res.get("synthetic"):
        fp = (Path(freeze_path) if freeze_path is not None
              else MEDCV / FREEZE_REL)
        pp = (Path(protocol_path) if protocol_path is not None
              else MEDCV / PROTOCOL_REL)
        if fp.is_file():
            try:
                g = verify_freeze(freeze_path=fp, protocol_path=pp)
                checks["freeze_now_matches_result"] = bool(
                    g["protocol_sha256"]
                    == str(res.get("protocol_sha256") or "").lower()
                    and g["freeze_sha256"]
                    == str(res.get("freeze_sha256") or "").lower())
            except T9Error as exc:
                checks["freeze_now_matches_result"] = False
                checks["freeze_now_error"] = exc.detail.get("reason")
        else:
            checks["freeze_now_matches_result"] = False
            checks["freeze_now_error"] = "freeze_missing"
    # write final copies to out/ (same bytes as pulled; hashes match manifest)
    final_cells_dir = final_dir / CELLS_DIRNAME
    final_cells_dir.mkdir(parents=True, exist_ok=True)
    for cid in sorted(cells.keys()):
        src = pulled / "out" / CELLS_DIRNAME / (cid + ".json")
        if src.is_file():
            shutil.copyfile(src, final_cells_dir / (cid + ".json"))
    for name in (RESULT_NAME, EVENTS_NAME):
        src = pulled / "out" / name
        if src.is_file():
            shutil.copyfile(src, final_dir / name)
    manifest = verify.get("manifest")
    final_manifest_sha = None
    if isinstance(manifest, dict):
        fm = copy.deepcopy(manifest)
        fm["finalized_utc"] = _utc()
        fm["finalized_from_pulled"] = True
        fm["final_files_sha256"] = {
            f["rel"]: f["sha256"] for f in verify.get("files", [])
            if f["rel"].startswith("out/")
        }
        final_manifest_sha = _write_json(final_dir / MANIFEST_NAME, fm)
    bool_checks = {k: v for k, v in checks.items() if isinstance(v, bool)}
    ok = bool(bool_checks) and all(bool_checks.values())
    record["checks"] = checks
    record["ok"] = bool(ok)
    record["status"] = "PASS" if ok else "FAIL"
    record["n_cells"] = len(cells)
    record["final_manifest_sha256"] = final_manifest_sha
    if res is not None:
        record["summary_sha256"] = sha256_file(pulled / "out" / RESULT_NAME)
        record["n_cells_expected"] = res.get("n_cells_expected")
        record["n_cells_complete"] = res.get("n_cells_complete")
        record["threshold_group_aggregates_summary"] = {
            k: {
                "n_duplicate_groups": v.get("n_duplicate_groups"),
                "n_images_in_duplicate_groups": v.get(
                    "n_images_in_duplicate_groups"),
                "n_near_pairs": v.get("n_near_pairs"),
                "n_groups_crossing_patients": v.get(
                    "n_duplicate_groups_crossing_patients"),
            }
            for k, v in (res.get("threshold_group_aggregates") or {}).items()
        }
        record["collapse_patients_dropped"] = {
            "%d__%s__%s" % (c["threshold"], c["backbone"], c["pooling"]):
                (c.get("cohort_counts") or {}).get("n_patients_dropped")
            for c in cells.values()
            if c.get("analysis") == "duplicate_collapsed"
        }
        record["cells_summary"] = [{
            "cell_id": c.get("cell_id"),
            "analysis": c.get("analysis"),
            "backbone": c.get("backbone"),
            "threshold": c.get("threshold"),
            "pooling": c.get("pooling"),
            "auroc_A": c["arms"]["A"]["auroc"],
            "auroc_B": c["arms"]["B"]["auroc"],
            "auroc_C": c["arms"]["C"]["auroc"],
            "auroc_A_restricted": c["arms"]["A_restricted"]["auroc"],
            "delta_select": c["primary_delta_select"]["point"],
            "delta_images": c["secondary_deltas"]["delta_images"]["point"],
            "delta_train": c["secondary_deltas"]["delta_train"]["point"],
        } for _, c in sorted(cells.items())]
    _write_json(final_dir / "finalize_record.json", record)
    return record


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="p0-fix1-t7 duplicate sensitivity analyses (36 cells)")
    ap.add_argument("--dry-run", action="store_true",
                    help="synthetic end-to-end checks + kernel emit compile")
    ap.add_argument("--emit", action="store_true",
                    help="emit kernel/{main.py,metadata} (requires pin+freeze)")
    ap.add_argument("--finalize", action="store_true",
                    help="verify pulled aggregate output and write records")
    ap.add_argument("--token-scan", action="store_true",
                    help="scan out dir + module/test; write token_scan.json")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--pulled", default=None,
                    help="pulled Kaggle output dir (default OUT/pulled)")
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
        scan["protocol_banner"] = PROTOCOL_BANNER
        scan["stamp"] = STAMP
        _write_json(out / "token_scan.json", scan)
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
        except T9Error as exc:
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
            "engine_pin_ok": rec["checks"]["engine_pin_ok"],
            "grid_kernel_pin_ok": rec["checks"]["grid_kernel_pin_ok"],
            "dinov2ref_manifest_pin_ok":
                rec["checks"]["dinov2ref_manifest_pin_ok"],
            "n_cells_expected": rec["checks"]["n_cells_expected"],
            "credential_hits": rec["checks"]["token_scan"]["credential_hits"],
        }, sort_keys=True))
        return 0 if rec["checks"]["ok"] else 1
    if args.finalize:
        rec = finalize(args.out, pulled_dir=args.pulled)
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
