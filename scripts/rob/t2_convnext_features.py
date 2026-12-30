#!/usr/bin/env python3
"""t2_convnext_features.py -- p0-rob-t2: ConvNeXt-B features on 2,298 PAD-UFES-20 images.

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Ticket: runs/tasks/p0-rob-t2.md (goal runs/tasks/p0-impl-robust.md behaviour 2).
Tier X, public PAD-UFES-20 only (Mendeley Data zr7vgbcyr2 v1, DOI
10.17632/zr7vgbcyr2.1, CC BY 4.0; private mirror
p0author/wed4-b3-pad20-mirror).  Platform: Colab T4, one session per
job, cap 0.30 T4-h (1080 s session wall).

End to end (VM real run, ``--run``):
  1. Consume the temporary Kaggle token file uploaded with ``colab upload``
     (read into ``KAGGLE_API_TOKEN`` inside this process only, never printed,
     logged or on argv), download the private mirror with Kaggle CLI 2.2.5
     (``kaggle datasets download ... --unzip``), and delete the token file
     immediately after the download attempt.
  2. Read ``metadata.csv`` for the ``img_id`` column order ONLY (the other
     columns are never read, stored, used or emitted; ``labels_read: false``);
     normalise keys (basename, lowercase, strip one trailing
     .png/.jpg/.jpeg/.bmp/.webp); assert ``n_images == 2298`` and
     ``n_unjoined == 0``.
  3. Encode every image with ``timm`` ``convnext_base.fb_in22k_ft_in1k``
     (Apache-2.0; public/ungated HF ``timm/convnext_base.fb_in22k_ft_in1k``,
     anonymous download, no hf.token).  Feature = global pooled pre-classifier
     embedding (1024-d):
         feats = model.forward_head(model.forward_features(x), pre_logits=True)
     Preprocessing = timm's resolved reference data config
     (``timm.data.resolve_model_data_config(model)`` +
     ``timm.data.create_transform(**data_config, is_training=False)``); every
     resolved parameter is recorded verbatim.  Eval mode, ``torch.no_grad()``,
     deterministic.  Per-batch atomic checkpoint on the VM, resumable by batch;
     resume is proven on a synthetic subset with a real child kill.
  4. Finalize ``features_convnext.npz`` (embed 2298x1024 float32 in
     metadata.csv data-row order + metadata) and the aggregate-only JSON
     manifest ``p0r2_manifest.json``; publish both to the NEW PRIVATE Kaggle
     dataset ``p0author/p0-rob-feat-convnext`` (``kaggle datasets
     create -p DIR --dir-mode zip``; private is the default) and confirm
     ``isPrivate: true``, the file listing and the anonymous refusal.

Mac-side CLI (also carried inside the emitted Colab job script):
    python3 scripts/paper0/rob/t2_convnext_features.py --dry-run [--out DIR]
    python3 scripts/paper0/rob/t2_convnext_features.py --emit [--out DIR]
    python3 scripts/paper0/rob/t2_convnext_features.py --token-scan [--out DIR]
    python3 scripts/paper0/rob/t2_convnext_features.py --run [--work-dir DIR]
    python3 scripts/paper0/rob/t2_convnext_features.py --finalize [--work-dir DIR]

``--dry-run`` runs the synthetic end-to-end pipeline on CPU (no network, no
real data, no torch/timm): key normalisation, row-order alignment,
preprocessing capture, atomic per-batch resume (in-process + real child
kill), finalize npz + manifest, aggregate-only guard and the publish flow with
a fake Kaggle runner.  ``--emit`` writes
``runs/paper0/rob-t2/colab_job.py`` (sha256-pinned zlib+base64 payload of this
module) and ``emit_record.json``.  ``--token-scan`` runs a shape-only token
pattern scan over the run dir, this module, the test file and the report.

Tests use synthetic fixtures only; no dataset or metadata is read on the Mac.
"""
from __future__ import annotations

import argparse
import base64
import csv
import datetime
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path

import numpy as np

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-rob-t2"

KAGGLE_USER = "p0author"
MIRROR_DATASET_REF = "p0author/wed4-b3-pad20-mirror"
MIRROR_DATASET_NAME = "wed4-b3-pad20-mirror"
METADATA_MEMBER = "metadata.csv"
METADATA_BYTES = 316209
METADATA_SHA256 = (
    "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
)
EXPECTED_N_IMAGES = 2298
IMG_ID_COLUMN = "img_id"
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
LABELS_READ = False

MODEL_ID = "timm/convnext_base.fb_in22k_ft_in1k"
MODEL_NAME = "convnext_base.fb_in22k_ft_in1k"
MODEL_LICENCE = "apache-2.0"
EMBED_DIM = 1024
POOLING = "global average pool then flatten; pre-classifier (pre_logits=True)"
FEATURE_CALL = (
    "model.forward_head(model.forward_features(x), pre_logits=True) -> "
    "(B, 1024) global-pooled pre-classifier embedding"
)
ROW_ORDER_DESC = (
    "metadata.csv data-row order (blank rows skipped); feature row i = "
    "metadata.csv data row i"
)

FEATURE_DATASET_REF = "p0author/p0-rob-feat-convnext"
FEATURE_DATASET_TITLE = "p0-rob-feat-convnext"
FEATURE_NPZ_NAME = "features_convnext.npz"
OUT_MANIFEST_NAME = "p0r2_manifest.json"
COLAB_JOB_NAME = "colab_job.py"

BATCH_SIZE = 32
COLAB_T4_CAP_H = 0.30
WALL_CAP_S = COLAB_T4_CAP_H * 3600.0       # 1080 s session wall cap
FINALIZE_RESERVE_S = 60.0                  # reserve for finalize + publish
SAFETY_MARGIN_S = 60.0
PROJECTION_MIN_BATCHES = 3
KAGGLE_CLI_VERSION = "2.2.5"
TIM_PIN = "1.0.32"
TORCH_SEED = 0
SESSION_NAME_DEFAULT = "p0-rob-t2"
WORK_DIR_DEFAULT = "/content/rob-t2"
TOKEN_ENV_FILE = "P0R2_KAGGLE_TOKEN_FILE"
TOKEN_ENV_NAME = "KAGGLE_API_TOKEN"
SESSION_START_ENV = "P0R2_SESSION_START_UTC"
SESSION_NAME_ENV = "P0R2_SESSION_NAME"
COLAB_CLI_VERSION_ENV = "P0R2_COLAB_CLI_VERSION"

HERE = Path(__file__).resolve().parent
MEDCV_ROOT = HERE.parents[2] if len(HERE.parents) > 2 else HERE
DEFAULT_RUN_DIR = MEDCV_ROOT / "runs" / "paper0" / "rob-t2"
MODULE_REL = "scripts/paper0/rob/t2_convnext_features.py"
TEST_REL = "scripts/paper0/rob/test_t2_convnext_features.py"
REPORT_REL = "runs/reports/p0-rob-t2.md"

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")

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
    "rows", "records", "per_row", "image_paths", "paths", "items",
}
BANNED_ID_SUBSTRINGS = ("PAT_",)


class T2Error(Exception):
    """Fail-closed error carrying a short code and aggregate-only detail."""

    def __init__(self, code, detail=None):
        super().__init__(code)
        self.code = str(code)
        self.detail = detail or {}


class SimulatedInterrupt(Exception):
    """Test seam: stop the encode loop after N computed batches."""


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def utc_to_epoch(value):
    """Parse an ISO-8601 UTC timestamp (``YYYY-MM-DDTHH:MM:SSZ``) to epoch."""
    if value is None:
        return None
    v = str(value).strip()
    if not v:
        return None
    forms = ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S.%fZ")
    for fmt in forms:
        try:
            dt = datetime.datetime.strptime(v, fmt).replace(
                tzinfo=datetime.timezone.utc)
            return float(dt.timestamp())
        except ValueError:
            pass
    try:
        return float(datetime.datetime.fromisoformat(
            v.replace("Z", "+00:00")).timestamp())
    except Exception:
        raise T2Error("bad_utc_timestamp", {})


def sha256_bytes(blob):
    return hashlib.sha256(bytes(blob)).hexdigest()


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _redact(text):
    """Scrub token values (from the env only) and token-prefix shapes."""
    s = str(text)
    for env_name in (TOKEN_ENV_NAME, "KAGGLE_KEY", "HF_TOKEN"):
        val = os.environ.get(env_name)
        if val and len(val) >= 6:
            s = s.replace(val, "<redacted>")
    return re.sub(r"(hf_|KGAT_|sk-|ghp_)[A-Za-z0-9_\-]{6,}", "<redacted>", s)


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, str(path))
    return sha256_file(path)


def _print_event(event, **kw):
    rec = {"event": str(event), "ts_utc": _utcnow(), "task": TASK_ID,
           "banner": BANNER}
    rec.update(kw)
    print(json.dumps(rec, sort_keys=True, default=str), flush=True)


def norm_img_key(value):
    """Basename, lowercase, strip one trailing image extension."""
    s = str(value).strip().replace("\\", "/")
    s = s.rsplit("/", 1)[-1].lower()
    for ext in IMAGE_EXTS:
        if s.endswith(ext):
            return s[:-len(ext)]
    return s


# --------------------------------------------------------------------------- #
# Metadata.csv: img_id column ONLY (pins verified; labels_read false)
# --------------------------------------------------------------------------- #
def parse_metadata_img_id_order(raw, *,
                                expected_bytes=METADATA_BYTES,
                                expected_sha256=METADATA_SHA256,
                                expected_n=EXPECTED_N_IMAGES):
    """Parse metadata.csv reading ONLY the img_id column, in data-row order.

    The header is used only to locate the unique ``img_id`` column.  No other
    column value is read, stored, validated, used or emitted (``labels_read``
    is false).  A row whose img_id cell is empty is skipped only when every
    cell of that row is empty (blank separator line); otherwise it fails.
    """
    raw = bytes(raw)
    if expected_bytes is not None and len(raw) != int(expected_bytes):
        raise T2Error("metadata_bytes_mismatch",
                      {"observed": len(raw), "expected": int(expected_bytes)})
    if expected_sha256 is not None:
        got = sha256_bytes(raw)
        if got != expected_sha256:
            raise T2Error("metadata_sha256_mismatch",
                          {"observed": got[:16] + "...",
                           "expected": expected_sha256[:16] + "..."})
    text = raw.decode("utf-8-sig")
    reader = csv.reader(io.StringIO(text))
    try:
        header = [str(h).strip() for h in next(reader)]
    except StopIteration:
        raise T2Error("metadata_empty", {})
    n_cols = len(header)
    if IMG_ID_COLUMN not in header:
        raise T2Error("metadata_img_id_missing", {"n_columns": n_cols})
    if header.count(IMG_ID_COLUMN) != 1:
        raise T2Error("metadata_img_id_duplicate_column", {"n_columns": n_cols})
    ii = header.index(IMG_ID_COLUMN)
    keys = []
    seen = set()
    n_blank_rows = 0
    for row in reader:
        if not row:
            n_blank_rows += 1
            continue
        if len(row) != n_cols:
            raise T2Error("metadata_ragged_row",
                          {"n_columns": len(row), "n_header": n_cols})
        raw_id = str(row[ii]).strip()
        if not raw_id:
            if all(not str(cell).strip() for cell in row):
                n_blank_rows += 1
                continue
            raise T2Error("metadata_missing_img_id", {})
        key = norm_img_key(raw_id)
        if not key:
            raise T2Error("empty_image_key", {})
        if key in seen:
            raise T2Error("metadata_duplicate_image_key", {})
        seen.add(key)
        keys.append(key)
    if not keys:
        raise T2Error("metadata_no_rows", {})
    if expected_n is not None and len(keys) != int(expected_n):
        raise T2Error("metadata_row_count_mismatch",
                      {"n_rows": len(keys), "expected": int(expected_n)})
    return {
        "keys": keys,
        "n_rows": len(keys),
        "n_unique_keys": len(seen),
        "n_blank_rows": int(n_blank_rows),
        "metadata_sha256": sha256_bytes(raw),
        "metadata_bytes": len(raw),
        "columns_read": [IMG_ID_COLUMN],
        "labels_read": LABELS_READ,
    }


# --------------------------------------------------------------------------- #
# Mirror tree discovery, safe zip extraction and 1:1 row-order join
# --------------------------------------------------------------------------- #
def discover_mirror_tree(root):
    """Find metadata.csv and image files in an extracted mirror tree."""
    root = str(root)
    if not os.path.isdir(root):
        raise T2Error("mirror_mount_missing", {"entries": 0})
    images = []
    metas = []
    for base, dirs, files in os.walk(root):
        rel = os.path.relpath(base, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth > 6:
            dirs[:] = []
            continue
        dirs.sort()
        for f in sorted(files):
            fl = f.lower()
            p = os.path.join(base, f)
            if fl == METADATA_MEMBER:
                metas.append(p)
            elif fl.endswith(IMAGE_EXTS):
                images.append(p)
    if len(metas) != 1:
        raise T2Error("mirror_metadata_count", {"n": len(metas)})
    if not images:
        raise T2Error("mirror_images_missing", {"n_images": 0})
    return {"metadata_path": metas[0], "image_paths": sorted(images),
            "mount": root}


def safe_extract_zip(zip_path, dest_dir):
    """Extract a zip safely (refuse absolute or .. member paths)."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    dest_real = os.path.realpath(str(dest))
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if name.startswith("/") or ".." in Path(name).parts or ":" in name:
                raise T2Error("unsafe_zip_member", {"n_members": len(zf.infolist())})
            target = os.path.realpath(os.path.join(dest_real, name))
            if not (target == dest_real or target.startswith(dest_real + os.sep)):
                raise T2Error("unsafe_zip_member", {"n_members": len(zf.infolist())})
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(str(dest))
    return dest


def ensure_mirror_tree(download_dir, extract_dir=None):
    """Return the mirror tree, extracting leftover zips when needed."""
    download_dir = Path(download_dir)
    try:
        tree = discover_mirror_tree(download_dir)
        tree["n_zip_extracted"] = 0
    except T2Error:
        zips = sorted(download_dir.rglob("*.zip"))
        if not zips:
            raise T2Error("mirror_tree_missing", {"n_zips": 0})
        edir = Path(extract_dir) if extract_dir else (download_dir / "extracted")
        for z in zips:
            safe_extract_zip(z, edir)
        tree = discover_mirror_tree(edir)
        tree["n_zip_extracted"] = len(zips)
    return tree


def join_images_in_row_order(keys_in_order, image_paths, *,
                             expected_n=EXPECTED_N_IMAGES):
    """1:1 join image files to metadata row keys; return paths in row order."""
    by_key = {}
    n_dup = 0
    for p in image_paths:
        k = norm_img_key(os.path.basename(str(p)))
        if k in by_key:
            n_dup += 1
            continue
        by_key[k] = str(p)
    key_set = set(keys_in_order)
    n_unjoined = int(sum(1 for k in keys_in_order if k not in by_key))
    n_meta_without = int(sum(1 for k in by_key if k not in key_set))
    counts = {
        "n_images": len(image_paths),
        "n_images_unique_keys": len(by_key),
        "n_duplicate_image_keys": n_dup,
        "n_unjoined": n_unjoined,
        "n_metadata_rows": len(keys_in_order),
        "n_metadata_without_image": n_meta_without,
    }
    if (n_dup or n_unjoined or n_meta_without
            or len(image_paths) != len(keys_in_order)
            or (expected_n is not None and len(image_paths) != int(expected_n))):
        raise T2Error("join_fail_closed", counts)
    return counts, [by_key[k] for k in keys_in_order]


# --------------------------------------------------------------------------- #
# Preprocessing capture (verbatim resolved timm data config)
# --------------------------------------------------------------------------- #
def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, str)) or value is None:
        return value
    if hasattr(value, "value"):
        try:
            return int(value.value)
        except (TypeError, ValueError):
            return str(value.value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return str(value)


def preprocessing_from_data_config(data_config):
    """Record every resolved timm preprocessing parameter verbatim."""
    raw = _json_safe(dict(data_config or {}))
    resolved = {
        "source": (
            "timm.data.resolve_model_data_config(model) -> "
            "timm.data.create_transform(**data_config, is_training=False)"
        ),
        "data_config_verbatim": raw,
        "input_size": raw.get("input_size"),
        "crop_pct": raw.get("crop_pct"),
        "crop_mode": raw.get("crop_mode"),
        "interpolation": raw.get("interpolation"),
        "mean": raw.get("mean"),
        "std": raw.get("std"),
    }
    for key in ("test_input_size", "test_crop_pct", "color_jitter",
                "re_prob", "scale", "ratio"):
        if key in raw:
            resolved[key] = raw[key]
    return resolved


def describe_transform_pipeline(transform):
    """Verbatim description of the resolved transform steps (class + repr)."""
    steps = getattr(transform, "transforms", None)
    if steps is None:
        steps = [transform]
    return [{"type": type(t).__name__, "repr": str(t)} for t in steps]


def preprocessing_checks(preprocessing):
    dc = preprocessing.get("data_config_verbatim")
    if not isinstance(dc, dict):
        dc = {}
    size = preprocessing.get("input_size", dc.get("input_size"))
    mean = preprocessing.get("mean", dc.get("mean"))
    std = preprocessing.get("std", dc.get("std"))
    crop_pct = preprocessing.get("crop_pct", dc.get("crop_pct"))
    ic = (preprocessing.get("interpolation", dc.get("interpolation")))

    def _len3(v):
        return isinstance(v, (list, tuple)) and len(v) == 3

    return {
        "input_size_present": bool(_len3(size)),
        "crop_pct_present": (
            isinstance(crop_pct, (int, float)) and 0.0 < float(crop_pct) <= 1.0),
        "mean_present": bool(_len3(mean)),
        "std_present": bool(_len3(std)),
        "interpolation_present": bool(isinstance(ic, str) and ic),
    }


# --------------------------------------------------------------------------- #
# Image loading + per-batch atomic checkpoint store (resumable by batch)
# --------------------------------------------------------------------------- #
def load_rgb_image(path):
    from PIL import Image
    im = Image.open(str(path))
    try:
        im.load()
        return im.convert("RGB")
    finally:
        try:
            im.close()
        except Exception:
            pass


def batch_ranges(n_images, batch_size):
    n_images = int(n_images)
    batch_size = int(batch_size)
    if n_images <= 0:
        raise T2Error("no_images", {})
    if batch_size <= 0:
        raise T2Error("bad_batch_size", {})
    return [(s, min(s + batch_size, n_images))
            for s in range(0, n_images, batch_size)]


def batch_checkpoint_path(state_dir, start, end):
    return Path(state_dir) / ("batch_%06d_%06d.npz" % (int(start), int(end)))


def write_batch_checkpoint(state_dir, start, end, embed):
    """Atomically persist one batch embedding (tmp write + fsync + replace)."""
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    path = batch_checkpoint_path(state_dir, start, end)
    tmp = str(path) + ".tmp"
    arr = np.asarray(embed, dtype=np.float32)
    with open(tmp, "wb") as fh:
        np.savez(fh, start=np.array(int(start), dtype=np.int64),
                 end=np.array(int(end), dtype=np.int64), embed=arr)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, str(path))
    return sha256_file(path)


def read_batch_checkpoint(path, *, dim=EMBED_DIM):
    with np.load(str(path), allow_pickle=False) as z:
        start = int(z["start"])
        end = int(z["end"])
        emb = z["embed"]
    if emb.dtype != np.float32:
        raise T2Error("checkpoint_dtype", {"dtype": str(emb.dtype)})
    if emb.ndim != 2 or emb.shape != (end - start, int(dim)):
        raise T2Error("checkpoint_shape",
                      {"shape": list(emb.shape), "start": start, "end": end})
    if start < 0 or end <= start:
        raise T2Error("checkpoint_range", {"start": start, "end": end})
    if not np.isfinite(emb).all():
        raise T2Error("checkpoint_nonfinite", {})
    return {"start": start, "end": end, "embed": emb}


def load_completed_batches(state_dir, ranges, *, dim=EMBED_DIM):
    range_end = {int(s): int(e) for (s, e) in ranges}
    done = {}
    n_corrupt = 0
    state_dir = Path(state_dir)
    if not state_dir.is_dir():
        return done, n_corrupt
    for f in sorted(state_dir.glob("batch_*.npz")):
        try:
            rec = read_batch_checkpoint(f, dim=dim)
        except Exception:
            n_corrupt += 1
            continue
        s, e = rec["start"], rec["end"]
        if s not in range_end or range_end[s] != e or s in done:
            n_corrupt += 1
            continue
        done[s] = rec["embed"]
    return done, n_corrupt


def assemble_embed(completed, ranges, n_images, dim=EMBED_DIM):
    out = np.zeros((int(n_images), int(dim)), dtype=np.float32)
    covered = np.zeros(int(n_images), dtype=np.int64)
    for (s, e) in ranges:
        if s in completed:
            emb = np.asarray(completed[s], dtype=np.float32)
            if emb.shape != (e - s, int(dim)):
                raise T2Error("checkpoint_shape_range_mismatch",
                              {"shape": list(emb.shape), "start": s, "end": e})
            out[s:e] = emb
            covered[s:e] += 1
    return out, covered


def encode_images_resumable(items, state_dir, encode_fn, *,
                            load_fn=load_rgb_image,
                            dim=EMBED_DIM,
                            batch_size=BATCH_SIZE,
                            session_start_epoch=None,
                            wall_cap_s=None,
                            reserve_s=FINALIZE_RESERVE_S,
                            progress=None,
                            kill_after_batches=None,
                            interrupt_after_batches=None,
                            projection_min_batches=PROJECTION_MIN_BATCHES,
                            clock=None):
    """Encode items with per-batch atomic checkpoints; resumable by batch.

    ``session_start_epoch`` anchors the session wall clock (cap accounting);
    ``wall_cap_s`` is the hard session wall cap.  After the first
    ``projection_min_batches`` computed batches, and on every later batch, the
    honest projection (elapsed session wall + remaining batches at the mean
    batch time + reserve) is checked against ``wall_cap_s``; if it exceeds the
    cap the loop stops with ``projected_over_cap`` (no further work).
    """
    clock = clock or time.time
    n_images = len(items)
    if n_images <= 0:
        raise T2Error("no_images", {})
    if session_start_epoch is None:
        session_start_epoch = clock()
    session_start_epoch = float(session_start_epoch)
    ranges = batch_ranges(n_images, batch_size)
    os.makedirs(state_dir, exist_ok=True)
    done, n_corrupt = load_completed_batches(state_dir, ranges, dim=dim)
    skipped = int(sum(1 for (s, e) in ranges if s in done))
    computed = 0
    n_failed = 0
    batch_times = []
    t_loop = clock()
    projection = {
        "checked": False,
        "over_cap": False,
        "wall_cap_s": (float(wall_cap_s) if wall_cap_s is not None else None),
        "reserve_s": float(reserve_s),
        "projected_session_s": None,
        "at_batches_computed": None,
        "remaining_batches": None,
        "avg_batch_s": None,
        "within_cap": None,
    }

    def n_done_now():
        return int(sum(e - s for (s, e) in ranges if s in done))

    for idx, (s, e) in enumerate(ranges):
        if s in done:
            continue
        if wall_cap_s is not None:
            elapsed_session = clock() - session_start_epoch
            if elapsed_session >= float(wall_cap_s) - float(reserve_s):
                raise T2Error("wall_cap_reached", {
                    "n_done": n_done_now(), "n_failed": n_failed,
                    "n_batches_computed": computed,
                    "n_batches_skipped": skipped,
                    "elapsed_session_s": round(elapsed_session, 2),
                    "wall_cap_s": float(wall_cap_s),
                    "reserve_s": float(reserve_s)})
        imgs = []
        for j in range(s, e):
            try:
                imgs.append(load_fn(items[j]))
            except Exception:
                n_failed += 1
        if n_failed > 0:
            raise T2Error("image_load_failed", {
                "n_failed": n_failed, "n_done": n_done_now(),
                "batch_start": s, "batch_end": e})
        tb = clock()
        try:
            emb = np.asarray(encode_fn(imgs), dtype=np.float32)
        except T2Error:
            raise
        except Exception:
            n_failed += (e - s)
            raise T2Error("encode_batch_failed", {
                "n_failed": n_failed, "n_done": n_done_now(),
                "batch_start": s, "batch_end": e})
        if emb.shape != (e - s, int(dim)):
            raise T2Error("embed_shape_mismatch",
                          {"shape": list(emb.shape),
                           "expected": [e - s, int(dim)]})
        if not np.isfinite(emb).all():
            raise T2Error("embed_nonfinite",
                          {"batch_start": s, "batch_end": e})
        write_batch_checkpoint(state_dir, s, e, emb)
        done[s] = emb
        computed += 1
        batch_times.append(clock() - tb)
        if progress is not None:
            progress("batch_done", batch=idx, n_batches=len(ranges),
                     n_done=n_done_now(), n_images=n_images,
                     elapsed_s=round(clock() - session_start_epoch, 2),
                     batch_s=round(batch_times[-1], 3),
                     n_batches_skipped=skipped,
                     n_batches_computed=computed)
        if kill_after_batches is not None and computed >= int(kill_after_batches):
            os._exit(137)
        if interrupt_after_batches is not None and computed >= int(interrupt_after_batches):
            raise SimulatedInterrupt("interrupt_after_batches")
        if ((not projection["checked"]) and wall_cap_s is not None
                and computed >= int(projection_min_batches)):
            remaining = len(ranges) - (skipped + computed)
            avg = float(sum(batch_times) / len(batch_times))
            elapsed = clock() - session_start_epoch
            projected = elapsed + avg * remaining + float(reserve_s)
            projection.update({
                "checked": True,
                "over_cap": bool(projected > float(wall_cap_s)),
                "projected_session_s": round(projected, 2),
                "at_batches_computed": computed,
                "remaining_batches": remaining,
                "avg_batch_s": round(avg, 4),
                "within_cap": bool(projected <= float(wall_cap_s)),
            })
            if progress is not None:
                progress("projection", projected_session_s=round(projected, 2),
                         wall_cap_s=float(wall_cap_s), within_cap=projection["within_cap"],
                         remaining_batches=remaining, avg_batch_s=round(avg, 4))
            if projection["over_cap"]:
                detail = dict(projection)
                detail["n_done"] = n_done_now()
                detail["n_failed"] = n_failed
                raise T2Error("projected_over_cap", detail)
    embed, covered = assemble_embed(done, ranges, n_images, dim=dim)
    n_done = int(covered.sum())
    if n_done != n_images or int((covered != 1).sum()) != 0:
        raise T2Error("incomplete_coverage",
                      {"n_done": n_done, "n_images": n_images})
    return {
        "embed": embed,
        "n_done": n_done,
        "n_failed": int(n_failed),
        "n_batches_total": len(ranges),
        "n_batches_computed": int(computed),
        "n_batches_skipped": int(skipped),
        "n_corrupt_checkpoints": int(n_corrupt),
        "projection": projection,
        "encode_loop_s": round(clock() - t_loop, 3),
    }


# --------------------------------------------------------------------------- #
# Synthetic helpers (tests + dry-run + resume proof; no real data)
# --------------------------------------------------------------------------- #
def stub_encode_images(pil_images, dim=EMBED_DIM):
    """Deterministic per-image vector from the image pixel bytes (test seam)."""
    out = np.zeros((len(pil_images), int(dim)), dtype=np.float32)
    for i, im in enumerate(pil_images):
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h = hashlib.sha256(hashlib.sha256(arr.tobytes()).digest()
                           + str(int(dim)).encode("ascii")).digest()
        seed = int.from_bytes(h[:8], "little")
        rng = np.random.default_rng(seed)
        out[i] = rng.standard_normal(int(dim)).astype(np.float32)
    return out


def make_synth_images(dir_path, n_items=10, seed=20261220):
    """Create deterministic synthetic RGB PNG files; return sorted paths."""
    from PIL import Image
    d = Path(dir_path)
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = []
    for i in range(int(n_items)):
        arr = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
        p = d / ("synth_%04d.png" % i)
        Image.fromarray(arr, mode="RGB").save(p)
        paths.append(str(p))
    return sorted(paths)


def make_synth_mirror(work_dir, *, n_images=12, seed=7):
    """Synthetic mirror tree: images + metadata.csv with junk other columns."""
    from PIL import Image
    work = Path(work_dir)
    img_dir = work / "mirror" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ids = ["img%03d" % i for i in range(int(n_images))]
    order = list(ids)
    rng.shuffle(order)
    for k in ids:
        arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(img_dir / (k.upper() + ".PNG"))
    lines = ["img_id,diagnostic,biopsed,age,gender,fitspatrick,region"]
    for i, k in enumerate(order):
        lines.append("%s,NOT_A_CLASS,maybe,-999,NA,XX,??/%d" % (k, i))
    meta = work / "mirror" / "metadata.csv"
    meta.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"metadata_path": str(meta), "image_dir": str(img_dir),
            "order": order, "ids": ids}


def _resume_child_entry(argv):
    """Child process for the synthetic kill/resume proof."""
    if len(argv) < 5:
        return 2
    items_dir, state_dir = argv[0], argv[1]
    kill_after = int(argv[2])
    batch_size = int(argv[3])
    dim = int(argv[4])
    items = sorted(str(p) for p in Path(items_dir).iterdir() if p.is_file())
    res = encode_images_resumable(
        items, state_dir,
        lambda imgs: stub_encode_images(imgs, dim=dim),
        dim=dim, batch_size=batch_size,
        session_start_epoch=time.time(), wall_cap_s=None,
        kill_after_batches=(kill_after if kill_after > 0 else None),
        projection_min_batches=10 ** 9)
    out = {
        "skipped": int(res["n_batches_skipped"]),
        "computed": int(res["n_batches_computed"]),
        "n_done": int(res["n_done"]),
        "n_failed": int(res["n_failed"]),
        "embed_sha256": sha256_bytes(res["embed"].tobytes()),
    }
    print(json.dumps(out, sort_keys=True))
    return 0


def synthetic_resume_proof(work_dir, *, n_items=10, batch_size=2, dim=EMBED_DIM,
                           timeout_s=180.0):
    """Prove per-batch atomic resume by killing a child mid-encode and resuming."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    items_dir = work / "items"
    make_synth_images(items_dir, n_items=n_items)
    module_path = str(Path(__file__).resolve())

    def _run(state_dir, kill_after):
        cmd = [sys.executable, module_path, "--resume-child",
               str(items_dir), str(state_dir), str(int(kill_after)),
               str(int(batch_size)), str(int(dim))]
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout_s)
        lines = [l for l in (p.stdout or "").splitlines() if l.strip()]
        payload = {}
        if lines:
            try:
                payload = json.loads(lines[-1])
            except ValueError:
                payload = {}
        return int(p.returncode), payload

    rc_kill, out_kill = _run(work / "state_resumed", 1)
    n_killed_files = len(list((work / "state_resumed").glob("batch_*.npz")))
    rc_resume, out_resume = _run(work / "state_resumed", 0)
    rc_clean, out_clean = _run(work / "state_clean", 0)
    n_total_files = len(list((work / "state_resumed").glob("batch_*.npz")))
    n_batches = (int(n_items) + int(batch_size) - 1) // int(batch_size)
    identical = bool(
        out_resume.get("embed_sha256")
        and out_resume.get("embed_sha256") == out_clean.get("embed_sha256"))
    ok = bool(
        rc_kill == 137
        and rc_resume == 0 and rc_clean == 0
        and n_killed_files == 1
        and n_total_files == n_batches
        and int(out_resume.get("skipped", 0)) == 1
        and int(out_resume.get("computed", 0)) == n_batches - 1
        and int(out_resume.get("n_done", 0)) == int(n_items)
        and identical)
    return {
        "ok": ok,
        "child_killed_rc": rc_kill,
        "child_resume_rc": rc_resume,
        "child_clean_rc": rc_clean,
        "n_batch_files_after_kill": n_killed_files,
        "resumed_skipped_batches": int(out_resume.get("skipped", 0)),
        "resumed_computed_batches": int(out_resume.get("computed", 0)),
        "n_done_resumed": int(out_resume.get("n_done", 0)),
        "n_done_clean": int(out_clean.get("n_done", 0)),
        "embed_sha256_resumed": out_resume.get("embed_sha256"),
        "embed_sha256_clean": out_clean.get("embed_sha256"),
        "identical": identical,
        "n_items": int(n_items),
        "batch_size": int(batch_size),
        "dim": int(dim),
    }


# --------------------------------------------------------------------------- #
# Token temp-file path (item-34(c)): read into env, delete file, never log
# --------------------------------------------------------------------------- #
def consume_token_file(path):
    """Read the uploaded token temp file into KAGGLE_API_TOKEN env (no log)."""
    if not path:
        raise T2Error("token_file_path_missing", {})
    path = str(path)
    if not os.path.isfile(path):
        raise T2Error("token_file_missing", {})
    try:
        with open(path, encoding="utf-8") as fh:
            tok = fh.read().strip()
    except OSError:
        raise T2Error("token_file_unreadable", {})
    if not tok:
        raise T2Error("token_file_empty", {})
    os.environ[TOKEN_ENV_NAME] = tok
    return {"present": True, "consumed": True,
            "path_sha256": sha256_bytes(path.encode("utf-8"))}


def delete_token_file(path):
    """Delete the token temp file; return aggregate-only deletion evidence."""
    if not path:
        return {"existed_before_delete": False,
                "deleted_after_download": False}
    path = str(path)
    existed = os.path.exists(path)
    deleted = False
    if existed:
        try:
            os.remove(path)
            deleted = not os.path.exists(path)
        except OSError:
            deleted = False
    return {"existed_before_delete": bool(existed),
            "deleted_after_download": bool(deleted),
            "deleted_utc": _utcnow()}


# --------------------------------------------------------------------------- #
# Kaggle CLI helpers (2.2.5); token only through the process env
# --------------------------------------------------------------------------- #
def _kaggle_version():
    try:
        return str(importlib.metadata.version("kaggle"))
    except Exception:
        return None


def kaggle_base_command():
    return [sys.executable, "-m", "kaggle"]


def kaggle_env():
    env = dict(os.environ)
    env.setdefault("KAGGLE_USERNAME", KAGGLE_USER)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def ensure_kaggle_cli(log=None):
    log = log or _print_event
    have = _kaggle_version()
    if have == KAGGLE_CLI_VERSION:
        return {"installed": False, "version": have, "want": KAGGLE_CLI_VERSION}
    log("kaggle_cli_install", want=KAGGLE_CLI_VERSION, have=have)
    env = dict(os.environ)
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    try:
        p = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-input",
             "kaggle==" + KAGGLE_CLI_VERSION],
            capture_output=True, text=True, timeout=300, env=env)
    except Exception as exc:
        raise T2Error("kaggle_cli_install_failed",
                      {"error_type": type(exc).__name__})
    if int(p.returncode) != 0:
        raise T2Error("kaggle_cli_install_failed",
                      {"rc": int(p.returncode),
                       "tail": _redact((p.stderr or "")[-300:])})
    try:
        importlib.invalidate_caches()
    except Exception:
        pass
    have2 = _kaggle_version()
    if have2 != KAGGLE_CLI_VERSION:
        raise T2Error("kaggle_cli_version_mismatch",
                      {"version": have2, "want": KAGGLE_CLI_VERSION})
    return {"installed": True, "version": have2, "want": KAGGLE_CLI_VERSION}


def _default_kaggle_runner(args, env=None, timeout=900):
    try:
        p = subprocess.run(kaggle_base_command() + list(args),
                           capture_output=True, text=True,
                           timeout=int(timeout), env=env or kaggle_env())
        return {"rc": int(p.returncode),
                "stdout": _redact((p.stdout or "")[-4000:]),
                "stderr": _redact((p.stderr or "")[-4000:])}
    except subprocess.TimeoutExpired:
        return {"rc": 124, "stdout": "", "stderr": "timeout"}
    except Exception as exc:
        return {"rc": 1, "stdout": "", "stderr": type(exc).__name__}


def download_mirror(mirror_dir, *, log=None, timeout_s=600.0,
                    popen_factory=None, heartbeat_s=15.0):
    """Download the private mirror dataset on the VM (heartbeat every 15 s)."""
    log = log or _print_event
    os.makedirs(str(mirror_dir), exist_ok=True)
    args = kaggle_base_command() + [
        "datasets", "download", "-d", MIRROR_DATASET_REF,
        "-p", str(mirror_dir), "--unzip"]
    t = time.time()
    env = kaggle_env()
    p = (popen_factory(args, env) if popen_factory is not None
         else subprocess.Popen(args, env=env))
    rc = None
    while True:
        try:
            rc = int(p.wait(timeout=float(heartbeat_s)))
            break
        except subprocess.TimeoutExpired:
            elapsed = time.time() - t
            log("download_wait", elapsed_s=round(elapsed, 2),
                timeout_s=float(timeout_s))
            if elapsed >= float(timeout_s):
                try:
                    p.kill()
                except Exception:
                    pass
                raise T2Error("download_timeout",
                              {"elapsed_s": round(elapsed, 2),
                               "timeout_s": float(timeout_s)})
    elapsed = round(time.time() - t, 3)
    log("mirror_downloaded", rc=rc, elapsed_s=elapsed)
    if rc != 0:
        raise T2Error("mirror_download_failed", {"rc": rc,
                                                 "elapsed_s": elapsed})
    return {"rc": rc, "elapsed_s": elapsed,
            "dataset": MIRROR_DATASET_REF}


def _dir_bytes(root):
    total = 0
    for base, _dirs, files in os.walk(str(root)):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(base, f))
            except OSError:
                pass
    return int(total)


# --------------------------------------------------------------------------- #
# Model: timm ConvNeXt-B, HF revision + weights sha256, preprocessing, encode
# --------------------------------------------------------------------------- #
def library_versions():
    v = {"python": sys.version.split()[0]}
    specs = [("numpy", "numpy", "numpy"), ("torch", "torch", "torch"),
             ("torchvision", "torchvision", "torchvision"),
             ("timm", "timm", "timm"),
             ("huggingface_hub", "huggingface_hub", "huggingface_hub"),
             ("safetensors", "safetensors", "safetensors"),
             ("pillow", "Pillow", "PIL"), ("kaggle", "kaggle", "kaggle")]
    for label, dist, modname in specs:
        val = None
        try:
            val = str(importlib.metadata.version(dist))
        except Exception:
            try:
                mod = importlib.import_module(modname)
                val = str(getattr(mod, "__version__", "unknown"))
            except Exception:
                val = None
        v[label] = val if val is not None else "unavailable"
    return v


def ensure_torch_timm(log=None):
    """Import torch/torchvision/timm (install timm pin only if missing)."""
    log = log or _print_event
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(k, None)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    info = {"timm_installed": False, "timm_pin": TIM_PIN,
            "hf_token_env_present": False,
            "hf_download_mode": "anonymous (HF_HUB_DISABLE_IMPLICIT_TOKEN=1)"}
    try:
        import timm  # noqa: F401
    except Exception:
        log("timm_install", pin=TIM_PIN)
        env = dict(os.environ)
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        try:
            p = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-input",
                 "timm==" + TIM_PIN],
                capture_output=True, text=True, timeout=360, env=env)
        except Exception as exc:
            raise T2Error("timm_install_failed",
                          {"error_type": type(exc).__name__})
        if int(p.returncode) != 0:
            raise T2Error("timm_install_failed",
                          {"rc": int(p.returncode),
                           "tail": _redact((p.stderr or "")[-300:])})
        importlib.invalidate_caches()
        info["timm_installed"] = True
    import torch
    import torchvision  # noqa: F401
    import timm
    info["torch_version"] = str(torch.__version__)
    info["torchvision_version"] = str(torchvision.__version__)
    info["timm_version"] = str(timm.__version__)
    return info


def device_info():
    import torch
    has = bool(torch.cuda.is_available())
    return {
        "cuda_available": has,
        "device": "cuda:0" if has else "cpu",
        "device_count": int(torch.cuda.device_count()) if has else 0,
        "gpu_type": (str(torch.cuda.get_device_name(0)) if has else "cpu"),
    }


def load_convnext_model(model_name=MODEL_NAME, device=None):
    """Load timm convnext_base.fb_in22k_ft_in1k (pretrained), eval, frozen."""
    import torch
    import timm
    torch.manual_seed(TORCH_SEED)
    model = timm.create_model(model_name, pretrained=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    return model, dev


def model_pretrained_cfg_summary(model):
    cfg = getattr(model, "pretrained_cfg", None) or {}
    keep = ("hf_hub_id", "url", "file", "input_size", "crop_pct",
            "interpolation", "mean", "std", "num_classes", "classifier",
            "license", "architecture")
    out = {}
    for k in keep:
        if k in cfg:
            out[k] = _json_safe(cfg[k])
    return out


def capture_preprocessing_vm(model):
    """Resolve timm's reference preprocessing and capture it verbatim."""
    import timm
    data_config = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_config, is_training=False)
    pre = preprocessing_from_data_config(data_config)
    pre["transform_class"] = type(transform).__name__
    pre["transform_steps"] = describe_transform_pipeline(transform)
    return pre, transform


def resolve_hf_revision_and_weights(model_id=MODEL_ID, *, revision="main",
                                    cache_dir=None):
    """Resolve HF commit hash + sha256 of the actually downloaded weight file(s)."""
    from huggingface_hub import HfApi, constants
    api = HfApi()
    info = api.model_info(model_id, revision=revision)
    sha = getattr(info, "sha", None)
    if not sha:
        raise T2Error("hf_revision_missing", {})
    rev = str(sha)
    repo_files = sorted(str(f) for f in api.list_repo_files(model_id,
                                                            revision=rev))
    weight_repo_names = sorted(
        f for f in repo_files
        if f.lower().endswith((".safetensors", ".bin", ".pt", ".pth", ".ckpt")))
    hub_cache = (cache_dir
                 or getattr(constants, "HF_HUB_CACHE", None)
                 or os.path.join(os.path.expanduser("~"), ".cache",
                                 "huggingface", "hub"))
    repo_dir = Path(hub_cache) / ("models--" + model_id.replace("/", "--"))
    snap_root = repo_dir / "snapshots"
    snapshot_dirs = []
    if snap_root.is_dir():
        snapshot_dirs = sorted(p.name for p in snap_root.iterdir() if p.is_dir())
    if rev not in snapshot_dirs:
        raise T2Error("hf_snapshot_revision_mismatch",
                      {"n_snapshots": len(snapshot_dirs),
                       "revision_matches": False})
    snap = snap_root / rev
    found = []
    for name in sorted(os.listdir(snap)):
        if name.lower().endswith((".safetensors", ".bin", ".pt", ".pth",
                                  ".ckpt")):
            p = snap / name
            if not p.is_file():
                continue
            found.append({"name": name, "bytes": int(p.stat().st_size),
                          "sha256": sha256_file(p)})
    if not found:
        raise T2Error("weight_file_not_downloaded", {"n_files": 0})
    primary = next((w for w in found
                    if w["name"].lower().endswith(".safetensors")), found[0])
    return {
        "hf_revision": rev,
        "revision_source": (
            "huggingface_hub.HfApi().model_info(%r, revision=%r).sha"
            % (model_id, revision)),
        "repo_files": repo_files,
        "weight_repo_names": weight_repo_names,
        "weight_files": found,
        "weight_sha256": str(primary["sha256"]),
        "weight_file_primary": primary["name"],
        "weight_file_primary_bytes": int(primary["bytes"]),
        "snapshot_revision_dirs": snapshot_dirs,
        "snapshot_revision_matches": True,
    }


def make_convnext_encode_fn(model, transform, device):
    """Exact feature call: forward_head(forward_features(x), pre_logits=True)."""
    import torch

    def _encode(pil_images):
        tensors = torch.stack([transform(im) for im in pil_images], dim=0)
        tensors = tensors.to(device)
        with torch.no_grad():
            feats = model.forward_features(tensors)
            emb = model.forward_head(feats, pre_logits=True)
        if emb is None:
            raise T2Error("pre_logits_none", {})
        return emb.detach().to(torch.float32).cpu().numpy()

    return _encode


# --------------------------------------------------------------------------- #
# features_convnext.npz writer, manifest, aggregate-only guard
# --------------------------------------------------------------------------- #
FEATURE_NPZ_MEMBERS = [
    "embed", "n_done", "n_failed", "dim", "n_images", "model_id", "model_name",
    "hf_revision", "weight_sha256", "pooling", "feature_call", "row_order",
    "preprocessing", "library_versions", "gpu_type", "banner", "stamp", "task",
]


def write_feature_npz(path, embed, *, n_done, n_failed, model_id,
                      hf_revision, weight_sha256, preprocessing,
                      library_versions_dict, gpu_type):
    """Write features_convnext.npz atomically (embed float32 rows x 1024 + meta)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(embed, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != EMBED_DIM:
        raise T2Error("feature_npz_shape", {"shape": list(arr.shape)})
    if not np.isfinite(arr).all():
        raise T2Error("feature_npz_nonfinite", {})
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(
            fh,
            embed=arr,
            n_done=np.array(int(n_done), dtype=np.int64),
            n_failed=np.array(int(n_failed), dtype=np.int64),
            dim=np.array(EMBED_DIM, dtype=np.int64),
            n_images=np.array(int(arr.shape[0]), dtype=np.int64),
            model_id=np.array(str(model_id)),
            model_name=np.array(MODEL_NAME),
            hf_revision=np.array(str(hf_revision)),
            weight_sha256=np.array(str(weight_sha256)),
            pooling=np.array(POOLING),
            feature_call=np.array(FEATURE_CALL),
            row_order=np.array(ROW_ORDER_DESC),
            preprocessing=np.array(json.dumps(preprocessing, sort_keys=True)),
            library_versions=np.array(
                json.dumps(library_versions_dict, sort_keys=True)),
            gpu_type=np.array(str(gpu_type)),
            banner=np.array(BANNER),
            stamp=np.array(STAMP),
            task=np.array(TASK_ID),
        )
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, str(path))
    return {"name": path.name, "bytes": int(os.path.getsize(path)),
            "sha256": sha256_file(path)}


def aggregate_only_problems(obj, path="root"):
    """Forbidden per-unit keys/arrays found in an aggregate-only manifest."""
    problems = []

    def walk(node, where):
        if isinstance(node, dict):
            for k, v in node.items():
                ks = str(k)
                if ks.lower() in FORBIDDEN_KEYS:
                    problems.append("%s.%s" % (where, ks))
                for bad in BANNED_ID_SUBSTRINGS:
                    if bad in ks:
                        problems.append("%s.%s" % (where, ks))
                walk(v, "%s.%s" % (where, ks))
        elif isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                walk(v, "%s[%d]" % (where, i))
        elif isinstance(node, np.ndarray):
            problems.append("%s:ndarray" % where)
        elif isinstance(node, str):
            for bad in BANNED_ID_SUBSTRINGS:
                if bad in node:
                    problems.append("%s:%s" % (where, bad))

    walk(obj, path)
    return problems


def base_manifest():
    return {
        "task": TASK_ID,
        "banner": BANNER,
        "stamp": STAMP,
        "status": "INIT",
        "platform": "Colab",
        "accelerator": "T4",
        "session_name": None,
        "labels_read": LABELS_READ,
        "columns_read": [IMG_ID_COLUMN],
        "row_order": ROW_ORDER_DESC,
        "model_id": MODEL_ID,
        "model_name": MODEL_NAME,
        "model_licence": MODEL_LICENCE,
        "dim": EMBED_DIM,
        "pooling": POOLING,
        "feature_call": FEATURE_CALL,
    }


def required_manifest_fields():
    return [
        "task", "banner", "stamp", "status", "platform", "accelerator",
        "labels_read", "columns_read", "row_order", "metadata_sha256",
        "metadata_bytes", "n_metadata_rows", "n_images", "n_image_files",
        "n_unjoined", "n_duplicate_image_keys", "model_id", "model_name",
        "model_licence", "hf_revision", "hf_revision_source", "weight_files",
        "weight_sha256", "weight_file_primary", "dim", "pooling",
        "feature_call", "n_done", "n_failed", "embed_shape", "embed_dtype",
        "finite", "feature_file", "feature_npz_members", "preprocessing",
        "library_versions", "gpu_type", "device", "device_count",
        "batch_size", "n_batches", "n_batches_resumed",
        "synthetic_resume_proof", "timing", "dataset", "token_file",
        "publish", "aggregate_only_assertion",
    ]


# --------------------------------------------------------------------------- #
# Private Kaggle dataset publish (new dataset; private default)
# --------------------------------------------------------------------------- #
def feature_dataset_metadata(dataset_ref=FEATURE_DATASET_REF,
                             title=FEATURE_DATASET_TITLE):
    return {
        "id": str(dataset_ref),
        "title": str(title),
        "subtitle": "ConvNeXt-B PAD-UFES-20 features (private research only)",
        "description": (
            "%s\n%s\np0-rob-t2 timm convnext_base.fb_in22k_ft_in1k "
            "global-pooled pre-classifier embeddings (2298 x 1024 float32; "
            "row order = metadata.csv data-row order) + aggregate manifest. "
            "Public PAD-UFES-20 only (CC BY 4.0); features stay on this "
            "private Kaggle dataset; no labels, no patient ids."
            % (BANNER, STAMP)),
        "isPrivate": True,
        "licenses": [{"name": "CC-BY-4.0"}],
    }


def _find_bool_key(node, wanted, depth=0):
    if depth > 12:
        return None
    if isinstance(node, dict):
        for k, v in node.items():
            lk = str(k).lower().replace("_", "")
            if lk == wanted:
                if isinstance(v, bool):
                    return v
                if isinstance(v, str):
                    return v.strip().lower() == "true"
        for v in node.values():
            got = _find_bool_key(v, wanted, depth + 1)
            if got is not None:
                return got
    elif isinstance(node, list):
        for v in node:
            got = _find_bool_key(v, wanted, depth + 1)
            if got is not None:
                return got
    return None


def _parse_files_json(stdout):
    txt = str(stdout or "").strip()
    try:
        doc = json.loads(txt)
    except ValueError:
        return None
    recs = None
    if isinstance(doc, list):
        recs = doc
    elif isinstance(doc, dict):
        for k in ("files", "data", "items", "datasetFiles"):
            if isinstance(doc.get(k), list):
                recs = doc[k]
                break
    if recs is None:
        return None
    names = []
    for r in recs:
        if isinstance(r, str):
            names.append(r)
        elif isinstance(r, dict):
            nm = r.get("name") or r.get("fileName") or r.get("file_name")
            if isinstance(nm, str):
                names.append(nm)
            else:
                return None
        else:
            return None
    return sorted(names)


def _anonymous_http_status(url):
    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(url, headers={"User-Agent": "p0r2-check/1.0"})
    try:
        with opener.open(req, timeout=30) as resp:
            return int(getattr(resp, "status", 200))
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except Exception:
        return None


def publish_feature_dataset(npz_path, manifest_path, *,
                            dataset_ref=FEATURE_DATASET_REF,
                            title=FEATURE_DATASET_TITLE,
                            runner=None, anonymous_status_fn=None,
                            tmp_root=None, status_timeout_s=180.0,
                            status_poll_s=3.0):
    """Publish features_convnext.npz + manifest to the NEW PRIVATE dataset.

    Uses `kaggle datasets create -p DIR --dir-mode zip` (private is the
    default; refuses any -u/--public/--private token), then verifies status
    + current version (`datasets status --format json`), `isPrivate` true via
    downloaded metadata, the exact file listing, and an anonymous refusal.
    The Kaggle credential comes only from the process env (never logged).
    """
    ref = str(dataset_ref)
    tmp_root = tmp_root or tempfile.mkdtemp(prefix="p0r2_pub_")
    stage = os.path.join(tmp_root, "stage")
    meta_dir = os.path.join(tmp_root, "meta")
    record = {
        "banner": BANNER, "stamp": STAMP, "dataset_ref": ref,
        "cli_version": KAGGLE_CLI_VERSION, "published": False,
        "failure_reason": None, "create_rc": None, "create_args": None,
        "create_tail": None, "status": None, "version": None,
        "metadata_downloaded": False, "metadata_is_private": None,
        "metadata_sha256": None, "is_private": None, "files_rc": None,
        "files_listed": None, "files_exactly_expected": False,
        "anonymous_http_status": None, "anonymous_refused": False,
    }
    try:
        os.makedirs(stage, exist_ok=True)
        os.makedirs(meta_dir, exist_ok=True)
        for src in (str(npz_path), str(manifest_path)):
            if not os.path.isfile(src):
                raise T2Error("publish_source_missing", {})
            dst = os.path.join(stage, os.path.basename(src))
            shutil.copyfile(src, dst)
        meta = feature_dataset_metadata(ref, title)
        if meta.get("isPrivate") is not True:
            raise T2Error("dataset_metadata_not_private", {})
        write_json_atomic(os.path.join(stage, "dataset-metadata.json"), meta)
        runner = runner or _default_kaggle_runner

        args = ["datasets", "create", "-p", stage, "--dir-mode", "zip", "-q"]
        if any(tok in ("-u", "--public", "--private") for tok in args):
            raise T2Error("public_flag_refused", {})
        res = runner(args, kaggle_env())
        rc = int(res.get("rc", res.get("returncode", 1)))
        record["create_rc"] = rc
        record["create_args"] = list(args)
        tail = _redact((res.get("stdout") or "")[-600:] + "\n"
                       + (res.get("stderr") or "")[-600:])
        record["create_tail"] = tail
        if rc != 0:
            record["failure_reason"] = "kaggle datasets create failed rc=%d" % rc
            return record

        # Dataset processing is async: poll status until READY (or FAILED).
        t_poll = time.time()
        while True:
            res = runner(["datasets", "status", ref, "--format", "json"],
                         kaggle_env())
            try:
                st = json.loads((res.get("stdout") or "").strip())
            except ValueError:
                st = None
            if (int(res.get("rc", res.get("returncode", 1))) == 0
                    and isinstance(st, dict)):
                record["status"] = st.get("status")
                record["version"] = st.get("current_version_number")
                sval = str(st.get("status") or "").lower()
                if sval == "ready":
                    break
                if sval in ("failed", "deleted"):
                    record["failure_reason"] = (
                        "dataset status %r" % (st.get("status"),))
                    return record
            if time.time() - t_poll >= float(status_timeout_s):
                record["failure_reason"] = (
                    "dataset status not READY within %.0f s (status=%r)"
                    % (float(status_timeout_s), record["status"]))
                return record
            time.sleep(float(status_poll_s))
        if str(record["status"] or "").lower() != "ready":
            record["failure_reason"] = (
                "dataset status %r != ready" % (record["status"],))
            return record

        res = runner(["datasets", "metadata", ref, "-p", meta_dir],
                     kaggle_env())
        meta_path = os.path.join(meta_dir, "dataset-metadata.json")
        record["metadata_downloaded"] = bool(
            int(res.get("rc", res.get("returncode", 1))) == 0
            and os.path.isfile(meta_path))
        if record["metadata_downloaded"]:
            try:
                doc = json.loads(Path(meta_path).read_text(encoding="utf-8"))
                record["metadata_is_private"] = _find_bool_key(
                    doc, "isprivate")
                record["metadata_sha256"] = sha256_file(meta_path)
            except Exception:
                record["metadata_is_private"] = None
        record["is_private"] = record["metadata_is_private"]
        if record["metadata_is_private"] is not True:
            record["failure_reason"] = (
                "dataset metadata does not confirm isPrivate true")
            return record

        res = runner(["datasets", "files", ref, "--format", "json"],
                     kaggle_env())
        record["files_rc"] = int(res.get("rc", res.get("returncode", 1)))
        names = _parse_files_json(res.get("stdout") or "")
        record["files_listed"] = names
        expected = sorted([FEATURE_NPZ_NAME, OUT_MANIFEST_NAME])
        record["files_exactly_expected"] = bool(
            record["files_rc"] == 0 and names == expected)
        if not record["files_exactly_expected"]:
            record["failure_reason"] = (
                "dataset files listing does not match the two expected files")
            return record

        url = ("https://www.kaggle.com/api/v1/datasets/download/" + ref)
        if anonymous_status_fn is not None:
            http_status = anonymous_status_fn(url)
        else:
            http_status = _anonymous_http_status(url)
        record["anonymous_http_status"] = (
            int(http_status) if http_status is not None else None)
        record["anonymous_refused"] = bool(
            http_status is not None and int(http_status) != 200
            and int(http_status) >= 400)
        if not record["anonymous_refused"]:
            record["failure_reason"] = (
                "anonymous dataset download was not refused (status=%r)"
                % (http_status,))
            return record

        record["published"] = True
        return record
    except Exception as exc:
        record["failure_reason"] = (
            "publish exception: %s" % _redact(str(exc))[:200]
            if isinstance(exc, T2Error)
            else "publish exception: " + type(exc).__name__)
        return record
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def make_fake_kaggle_runner(expected_files, *, metadata_is_private=True,
                            files_listed=None, create_rc=0):
    """Fake Kaggle CLI runner for dry-run/tests (no network)."""
    calls = []
    listed = list(files_listed) if files_listed is not None else list(expected_files)

    def runner(args, env=None):
        args = list(args)
        calls.append(args)
        if args[:2] == ["datasets", "create"]:
            return {"rc": int(create_rc),
                    "stdout": ("Your dataset is being created"
                               if int(create_rc) == 0 else ""),
                    "stderr": "" if int(create_rc) == 0 else "create failed"}
        if args[:2] == ["datasets", "status"]:
            return {"rc": 0, "stdout": json.dumps(
                {"status": "ready", "current_version_number": 1}), "stderr": ""}
        if args[:2] == ["datasets", "metadata"]:
            d = args[args.index("-p") + 1] if "-p" in args else "."
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "dataset-metadata.json"), "w",
                      encoding="utf-8") as fh:
                json.dump({"id": args[2] if len(args) > 2 else None,
                           "isPrivate": bool(metadata_is_private)}, fh)
            return {"rc": 0, "stdout": "Downloaded metadata", "stderr": ""}
        if args[:2] == ["datasets", "files"]:
            return {"rc": 0, "stdout": json.dumps(
                [{"name": n, "size": 1} for n in listed]), "stderr": ""}
        return {"rc": 1, "stdout": "", "stderr": "unexpected args"}

    runner.calls = calls
    return runner


# --------------------------------------------------------------------------- #
# Finalize (checkpoint -> features_convnext.npz + manifest -> publish)
# --------------------------------------------------------------------------- #
def finalize_from_checkpoint(work_dir, *, runner=None, anonymous_status_fn=None,
                             publish=True, log=None):
    """Rebuild npz + manifest from a finished per-batch checkpoint directory."""
    log = log or _print_event
    work_dir = Path(work_dir)
    out_dir = work_dir / "out"
    ckpt_dir = work_dir / "ckpt"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = work_dir / "run_config.json"
    if not cfg_path.is_file():
        raise T2Error("run_config_missing", {})
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dim = int(cfg.get("dim", EMBED_DIM))
    n_images = int(cfg["n_images"])
    batch_size = int(cfg["batch_size"])
    ranges = batch_ranges(n_images, batch_size)
    done, n_corrupt = load_completed_batches(ckpt_dir, ranges, dim=dim)
    embed, covered = assemble_embed(done, ranges, n_images, dim=dim)
    n_done = int(covered.sum())
    if n_done != n_images or int((covered != 1).sum()) != 0:
        raise T2Error("checkpoint_incomplete",
                      {"n_done": n_done, "n_images": n_images,
                       "n_corrupt": n_corrupt})
    if not np.isfinite(embed).all():
        raise T2Error("embed_nonfinite", {})
    n_failed = int(cfg.get("n_failed", 0))
    if n_failed != 0:
        raise T2Error("n_failed_nonzero", {"n_failed": n_failed})

    manifest = base_manifest()
    manifest.update({
        "platform": cfg.get("platform", "Colab"),
        "accelerator": cfg.get("accelerator", "T4"),
        "session_name": cfg.get("session_name"),
        "metadata_sha256": cfg.get("metadata_sha256"),
        "metadata_bytes": cfg.get("metadata_bytes"),
        "n_metadata_rows": int(cfg.get("n_metadata_rows", n_images)),
        "n_images": n_images,
        "n_image_files": int(cfg.get("n_image_files", n_images)),
        "n_unjoined": int(cfg.get("n_unjoined", 0)),
        "n_duplicate_image_keys": int(cfg.get("n_duplicate_image_keys", 0)),
        "hf_revision": cfg.get("hf_revision"),
        "hf_revision_source": cfg.get("hf_revision_source"),
        "weight_files": cfg.get("weight_files"),
        "weight_sha256": cfg.get("weight_sha256"),
        "weight_file_primary": cfg.get("weight_file_primary"),
        "preprocessing": cfg.get("preprocessing"),
        "library_versions": cfg.get("library_versions"),
        "gpu_type": cfg.get("gpu_type"),
        "device": cfg.get("device"),
        "device_count": int(cfg.get("device_count", 0)),
        "batch_size": batch_size,
        "n_batches": len(ranges),
        "n_batches_resumed": int(cfg.get("n_batches_resumed", 0)),
        "n_batches_computed": int(cfg.get("n_batches_computed", len(ranges))),
        "synthetic_resume_proof": cfg.get("synthetic_resume_proof"),
        "token_file": cfg.get("token_file"),
        "timing": dict(cfg.get("timing") or {}),
        "model_pretrained_cfg": cfg.get("model_pretrained_cfg"),
        "timm_info": cfg.get("timm_info"),
    })
    manifest["n_done"] = n_done
    manifest["n_failed"] = n_failed
    manifest["embed_shape"] = [n_images, dim]
    manifest["embed_dtype"] = "float32"
    manifest["finite"] = True

    npz_path = out_dir / FEATURE_NPZ_NAME
    finfo = write_feature_npz(
        npz_path, embed, n_done=n_done, n_failed=n_failed,
        model_id=cfg.get("model_id", MODEL_ID),
        hf_revision=cfg.get("hf_revision"),
        weight_sha256=cfg.get("weight_sha256"),
        preprocessing=cfg.get("preprocessing"),
        library_versions_dict=cfg.get("library_versions"),
        gpu_type=cfg.get("gpu_type"))
    manifest["feature_file"] = finfo
    manifest["feature_npz_members"] = list(FEATURE_NPZ_MEMBERS)
    manifest["status"] = "FINALIZED"
    manifest["dataset"] = None
    manifest["publish"] = None
    manifest["timing"]["finalize_started_utc"] = _utcnow()

    manifest_path = out_dir / OUT_MANIFEST_NAME
    problems = aggregate_only_problems(manifest)
    if problems:
        raise T2Error("manifest_not_aggregate_only", {"problems": problems[:5]})
    manifest["aggregate_only_assertion"] = problems
    write_json_atomic(manifest_path, manifest)
    published_manifest_sha = sha256_file(manifest_path)

    if publish:
        t_pub = time.time()
        pub = publish_feature_dataset(
            npz_path, manifest_path, runner=runner,
            anonymous_status_fn=anonymous_status_fn)
        manifest["publish"] = pub
        manifest["timing"]["publish_s"] = round(time.time() - t_pub, 3)
        manifest["published_manifest_sha256"] = published_manifest_sha
        if pub.get("published"):
            manifest["dataset"] = {
                "slug": pub.get("dataset_ref"),
                "version": pub.get("version"),
                "private": bool(pub.get("is_private") is True),
                "status": pub.get("status"),
                "files_listed": pub.get("files_listed"),
                "files_exactly_expected": pub.get("files_exactly_expected"),
                "anonymous_http_status": pub.get("anonymous_http_status"),
                "anonymous_refused": pub.get("anonymous_refused"),
                "metadata_is_private": pub.get("metadata_is_private"),
                "metadata_sha256": pub.get("metadata_sha256"),
                "verified_on": "colab_vm",
            }
            manifest["status"] = "OK"
        else:
            manifest["status"] = "PUBLISH_FAILED"
    else:
        manifest["publish"] = {"published": False, "skipped": True,
                               "failure_reason": "publish disabled"}
        manifest["status"] = "FINALIZED_NO_PUBLISH"

    manifest["timing"]["finalize_finished_utc"] = _utcnow()
    manifest["aggregate_only_assertion"] = aggregate_only_problems(manifest)
    write_json_atomic(manifest_path, manifest)
    log("finalized", status=manifest["status"], n_done=n_done,
        n_failed=n_failed, feature_sha256=finfo["sha256"],
        feature_bytes=finfo["bytes"],
        published=bool(isinstance(manifest.get("publish"), dict)
                       and manifest["publish"].get("published")))
    return manifest


# --------------------------------------------------------------------------- #
# VM real run (--run)
# --------------------------------------------------------------------------- #
def run_real(work_dir=None, *, token_file=None, session_start_utc=None,
             publish=True, runner=None, anonymous_status_fn=None, log=None,
             session_name=None, colab_cli_version=None,
             download_timeout_s=600.0, skip_resume_proof=False):
    """Full VM pipeline: download -> encode -> finalize -> publish -> manifest."""
    log = log or _print_event
    work_dir = Path(work_dir or os.environ.get("P0R2_WORK_DIR")
                    or WORK_DIR_DEFAULT)
    mirror_dir = work_dir / "mirror"
    ckpt_dir = work_dir / "ckpt"
    out_dir = work_dir / "out"
    tmp_dir = work_dir / "tmp"
    for d in (mirror_dir, ckpt_dir, out_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / OUT_MANIFEST_NAME
    manifest = base_manifest()
    manifest["session_name"] = str(
        session_name or os.environ.get(SESSION_NAME_ENV) or SESSION_NAME_DEFAULT)
    manifest["colab_cli_version"] = str(
        colab_cli_version or os.environ.get(COLAB_CLI_VERSION_ENV) or "")
    manifest["platform"] = "Colab"
    manifest["accelerator"] = "T4"
    t_job = time.time()
    session_start_raw = session_start_utc or os.environ.get(SESSION_START_ENV)
    try:
        session_start_epoch = utc_to_epoch(session_start_raw)
    except T2Error:
        session_start_epoch = None
    if session_start_epoch is None:
        session_start_epoch = t_job
        session_start_raw = _utcnow()
    manifest["timing"] = {
        "started_utc": _utcnow(),
        "session_start_utc": str(session_start_raw),
        "cap_t4_h": COLAB_T4_CAP_H,
        "cap_s": WALL_CAP_S,
        "finalize_reserve_s": FINALIZE_RESERVE_S,
    }
    manifest["status"] = "RUNNING"
    manifest["aggregate_only_assertion"] = []
    write_json_atomic(manifest_path, manifest)
    token_path = token_file or os.environ.get(TOKEN_ENV_FILE)
    token_info = {"present": False, "consumed": False,
                  "deleted_after_download": False, "path_sha256": None}
    timings = manifest["timing"]

    def _save_manifest(status=None):
        if status is not None:
            manifest["status"] = status
        manifest["finished_utc"] = _utcnow()
        manifest["timing"] = dict(timings)
        manifest["timing"]["session_wall_s"] = round(
            time.time() - session_start_epoch, 3)
        manifest["timing"]["job_wall_s"] = round(time.time() - t_job, 3)
        manifest["aggregate_only_assertion"] = aggregate_only_problems(manifest)
        write_json_atomic(manifest_path, manifest)

    log("start", platform="Colab", accelerator="T4",
        session_name=manifest["session_name"], wall_cap_s=WALL_CAP_S,
        cap_t4_h=COLAB_T4_CAP_H)
    try:
        # ---- 1. token temp file -> env, download, delete token file ---------
        tinfo = consume_token_file(token_path)
        token_info.update(tinfo)
        manifest["token_file"] = token_info
        log("token_file_consumed", present=True, consumed=True,
            path_sha256=token_info["path_sha256"])
        try:
            cli_info = ensure_kaggle_cli(log=log)
            manifest["kaggle_cli"] = cli_info
            elapsed_now = time.time() - session_start_epoch
            remaining = WALL_CAP_S - elapsed_now - FINALIZE_RESERVE_S
            if remaining <= 20.0:
                raise T2Error("wall_cap_reached",
                              {"elapsed_session_s": round(elapsed_now, 2),
                               "wall_cap_s": WALL_CAP_S,
                               "reserve_s": FINALIZE_RESERVE_S,
                               "stage": "before_download"})
            dl_timeout = max(20.0, min(float(download_timeout_s), remaining))
            timings["download_timeout_s"] = round(dl_timeout, 2)
            dl = download_mirror(mirror_dir, log=log, timeout_s=dl_timeout)
            manifest["download"] = dl
        finally:
            dinfo = delete_token_file(token_path)
            token_info.update(dinfo)
            manifest["token_file"] = token_info
            log("token_file_deleted", deleted_after_download=dinfo.get(
                "deleted_after_download"))
        timings["download_s"] = float(dl.get("elapsed_s", 0.0))
        timings["download_bytes"] = _dir_bytes(mirror_dir)
        if timings["download_s"] > 0:
            timings["download_mb_per_s"] = round(
                timings["download_bytes"] / timings["download_s"] / 1e6, 2)

        # ---- 2. mirror tree: metadata img_id order ONLY; 1:1 join ----------
        tree = ensure_mirror_tree(mirror_dir, extract_dir=work_dir / "mirror_extracted")
        manifest["mirror_zip_extracted"] = int(tree.get("n_zip_extracted", 0))
        raw = Path(tree["metadata_path"]).read_bytes()
        parsed = parse_metadata_img_id_order(raw)
        counts, ordered_paths = join_images_in_row_order(
            parsed["keys"], tree["image_paths"])
        n_images = int(parsed["n_rows"])
        manifest.update({
            "metadata_sha256": parsed["metadata_sha256"],
            "metadata_bytes": int(parsed["metadata_bytes"]),
            "n_metadata_rows": n_images,
            "n_images": n_images,
            "n_image_files": int(counts["n_images"]),
            "n_unjoined": int(counts["n_unjoined"]),
            "n_duplicate_image_keys": int(counts["n_duplicate_image_keys"]),
        })
        log("mirror_joined", n_images=n_images,
            n_unjoined=counts["n_unjoined"], labels_read=LABELS_READ,
            metadata_sha256=parsed["metadata_sha256"])
        if n_images != EXPECTED_N_IMAGES or counts["n_unjoined"] != 0:
            raise T2Error("image_join_assertion_failed",
                          {"n_images": n_images,
                           "n_unjoined": counts["n_unjoined"]})

        # ---- 3. model: timm ConvNeXt-B, revision, weights, preprocessing ---
        t_setup = time.time()
        timm_info = ensure_torch_timm(log=log)
        manifest["timm_info"] = timm_info
        dinfo = device_info()
        manifest.update({"gpu_type": dinfo["gpu_type"],
                         "device": dinfo["device"],
                         "device_count": dinfo["device_count"]})
        model, device = load_convnext_model(MODEL_NAME, device=dinfo["device"])
        manifest["model_pretrained_cfg"] = model_pretrained_cfg_summary(model)
        hw = resolve_hf_revision_and_weights(MODEL_ID)
        manifest.update({
            "hf_revision": hw["hf_revision"],
            "hf_revision_source": hw["revision_source"],
            "weight_files": hw["weight_files"],
            "weight_sha256": hw["weight_sha256"],
            "weight_file_primary": hw["weight_file_primary"],
            "weight_file_primary_bytes": hw["weight_file_primary_bytes"],
            "hf_repo_files": hw["repo_files"],
            "hf_weight_repo_names": hw["weight_repo_names"],
            "hf_snapshot_revision_dirs": hw["snapshot_revision_dirs"],
        })
        preprocessing, transform = capture_preprocessing_vm(model)
        manifest["preprocessing"] = preprocessing
        pchecks = preprocessing_checks(preprocessing)
        if not all(pchecks.values()):
            raise T2Error("preprocessing_incomplete", pchecks)
        libv = library_versions()
        manifest["library_versions"] = libv
        timings["model_setup_s"] = round(time.time() - t_setup, 3)
        log("model_ready", model_id=MODEL_ID,
            hf_revision=hw["hf_revision"],
            weight_sha256=hw["weight_sha256"],
            weight_files=[w["name"] for w in hw["weight_files"]],
            gpu_type=dinfo["gpu_type"], device=dinfo["device"],
            timm_version=timm_info.get("timm_version"),
            torch_version=timm_info.get("torch_version"),
            input_size=preprocessing.get("input_size"),
            crop_pct=preprocessing.get("crop_pct"),
            interpolation=preprocessing.get("interpolation"),
            mean=preprocessing.get("mean"), std=preprocessing.get("std"),
            imgs_per_s=None)

        # ---- 4. synthetic resume proof + per-batch encode ------------------
        if not skip_resume_proof:
            rp = synthetic_resume_proof(work_dir / "resume_proof",
                                        n_items=10, batch_size=2, dim=EMBED_DIM)
            manifest["synthetic_resume_proof"] = rp
            log("resume_proof", ok=rp["ok"],
                killed_rc=rp["child_killed_rc"],
                skipped=rp["resumed_skipped_batches"],
                identical=rp["identical"])
            if not rp["ok"]:
                raise T2Error("resume_proof_failed", {"ok": False})

        run_config = {
            "task": TASK_ID, "banner": BANNER, "stamp": STAMP,
            "platform": "Colab", "accelerator": "T4",
            "session_name": manifest["session_name"],
            "dim": EMBED_DIM, "n_images": n_images,
            "batch_size": BATCH_SIZE,
            "model_id": MODEL_ID, "model_name": MODEL_NAME,
            "model_licence": MODEL_LICENCE,
            "model_pretrained_cfg": manifest["model_pretrained_cfg"],
            "timm_info": timm_info,
            "hf_revision": hw["hf_revision"],
            "hf_revision_source": hw["revision_source"],
            "weight_files": hw["weight_files"],
            "weight_sha256": hw["weight_sha256"],
            "weight_file_primary": hw["weight_file_primary"],
            "preprocessing": preprocessing,
            "library_versions": libv,
            "gpu_type": dinfo["gpu_type"], "device": dinfo["device"],
            "device_count": dinfo["device_count"],
            "metadata_sha256": parsed["metadata_sha256"],
            "metadata_bytes": int(parsed["metadata_bytes"]),
            "n_metadata_rows": n_images,
            "n_image_files": int(counts["n_images"]),
            "n_unjoined": int(counts["n_unjoined"]),
            "n_duplicate_image_keys": int(counts["n_duplicate_image_keys"]),
            "synthetic_resume_proof": manifest.get("synthetic_resume_proof"),
            "token_file": token_info,
            "n_failed": 0,
            "timing": dict(timings),
        }
        write_json_atomic(work_dir / "run_config.json", run_config)

        encode_fn = make_convnext_encode_fn(model, transform, device)
        t_enc = time.time()
        try:
            enc = encode_images_resumable(
                ordered_paths, ckpt_dir, encode_fn, dim=EMBED_DIM,
                batch_size=BATCH_SIZE, session_start_epoch=session_start_epoch,
                wall_cap_s=WALL_CAP_S, reserve_s=FINALIZE_RESERVE_S,
                progress=log)
        except T2Error as exc:
            if exc.code in ("projected_over_cap", "wall_cap_reached"):
                manifest["projection"] = dict(exc.detail)
                manifest["n_failed"] = int(exc.detail.get("n_failed", 0))
                manifest["n_done"] = int(exc.detail.get("n_done", 0))
                manifest["error"] = {"code": exc.code, "detail": exc.detail}
                _save_manifest("STOPPED_PROJECTED_OVER_CAP"
                               if exc.code == "projected_over_cap"
                               else "STOPPED_WALL_CAP")
                log("stopped_over_cap", code=exc.code, detail=exc.detail)
                return manifest
            manifest["error"] = {"code": exc.code, "detail": exc.detail}
            manifest["n_failed"] = int(exc.detail.get("n_failed", 0))
            manifest["n_done"] = int(exc.detail.get("n_done", 0))
            _save_manifest(exc.code)
            log("error", code=exc.code, detail=exc.detail)
            return manifest
        timings["encode_s"] = round(time.time() - t_enc, 3)
        manifest["n_batches"] = int(enc["n_batches_total"])
        manifest["n_batches_resumed"] = int(enc["n_batches_skipped"])
        manifest["n_batches_computed"] = int(enc["n_batches_computed"])
        manifest["projection"] = enc["projection"]
        manifest["n_failed"] = int(enc["n_failed"])
        log("encode_done", n_done=enc["n_done"], n_failed=enc["n_failed"],
            n_batches=enc["n_batches_total"],
            n_batches_skipped=enc["n_batches_skipped"],
            n_batches_computed=enc["n_batches_computed"],
            encode_s=timings["encode_s"],
            imgs_per_s=round(enc["n_done"] / max(timings["encode_s"], 1e-6), 2),
            projected_session_s=(enc["projection"] or {}).get("projected_session_s"),
            within_cap=(enc["projection"] or {}).get("within_cap"))
        if int(enc["n_failed"]) != 0:
            manifest["error"] = {"code": "n_failed_nonzero",
                                 "detail": {"n_failed": int(enc["n_failed"])}}
            _save_manifest("STOPPED_FAILED_IMAGES")
            return manifest

        # ---- 5. finalize + publish -----------------------------------------
        run_config["timing"] = dict(timings)
        run_config["n_batches_resumed"] = int(enc["n_batches_skipped"])
        run_config["n_batches_computed"] = int(enc["n_batches_computed"])
        run_config["n_failed"] = int(enc["n_failed"])
        write_json_atomic(work_dir / "run_config.json", run_config)
        t_fin = time.time()
        final = finalize_from_checkpoint(
            work_dir, runner=runner, anonymous_status_fn=anonymous_status_fn,
            publish=publish, log=log)
        timings["finalize_s"] = round(time.time() - t_fin, 3)
        final["timing"] = dict(timings, **{
            k: v for k, v in (final.get("timing") or {}).items()
            if k not in timings})
        final["timing"]["session_wall_s"] = round(
            time.time() - session_start_epoch, 3)
        final["timing"]["job_wall_s"] = round(time.time() - t_job, 3)
        final["timing"]["within_cap"] = bool(
            final["timing"]["session_wall_s"] <= WALL_CAP_S)
        final["finished_utc"] = _utcnow()
        final["aggregate_only_assertion"] = aggregate_only_problems(final)
        write_json_atomic(manifest_path, final)
        log("done", status=final["status"], n_images=final.get("n_images"),
            n_done=final.get("n_done"), n_failed=final.get("n_failed"),
            feature_sha256=(final.get("feature_file") or {}).get("sha256"),
            dataset=final.get("dataset"))
        return final
    except T2Error as exc:
        manifest["error"] = {"code": exc.code,
                             "detail": {k: _redact(v) if isinstance(v, str) else v
                                        for k, v in (exc.detail or {}).items()}}
        manifest["token_file"] = token_info
        _save_manifest(exc.code)
        log("error", code=exc.code, detail=exc.detail)
        return manifest
    except Exception as exc:
        tb = _redact(traceback.format_exc())
        manifest["error"] = {"code": "uncaught",
                             "type": type(exc).__name__,
                             "message": _redact(str(exc))[:400],
                             "traceback_tail": tb[-1500:]}
        manifest["token_file"] = token_info
        _save_manifest("ERROR")
        log("error", code="uncaught", type=type(exc).__name__,
            message=_redact(str(exc))[:300], traceback=tb[-800:])
        return manifest
    finally:
        os.environ.pop(TOKEN_ENV_NAME, None)


# --------------------------------------------------------------------------- #
# Dry run (synthetic end-to-end; no network, no real data, no torch/timm)
# --------------------------------------------------------------------------- #
def dry_run(out_dir=None, *, n_images=12, seed=7, batch_size=4,
            dim=EMBED_DIM):
    """Synthetic end-to-end pipeline check with fake encode + fake publish."""
    checks = {}
    with tempfile.TemporaryDirectory(prefix="p0r2_dry_") as td:
        work = Path(td)
        mirror = make_synth_mirror(work, n_images=n_images, seed=seed)
        raw = Path(mirror["metadata_path"]).read_bytes()
        parsed = parse_metadata_img_id_order(
            raw, expected_bytes=None, expected_sha256=None,
            expected_n=n_images)
        order_keys = [norm_img_key(k) for k in mirror["order"]]
        checks["metadata_img_id_only"] = bool(
            parsed["columns_read"] == [IMG_ID_COLUMN]
            and parsed["labels_read"] is False
            and parsed["n_rows"] == n_images
            and parsed["keys"] == order_keys)
        checks["key_normalisation"] = bool(
            norm_img_key("sub/IMG_007.PNG") == "img_007"
            and norm_img_key("A\\B\\X.JPEG") == "x"
            and norm_img_key("plain.jpg") == "plain"
            and norm_img_key("noext") == "noext")
        tree = discover_mirror_tree(work / "mirror")
        counts, ordered_paths = join_images_in_row_order(
            parsed["keys"], tree["image_paths"], expected_n=n_images)
        checks["join_1to1"] = bool(
            counts["n_unjoined"] == 0 and counts["n_images"] == n_images
            and counts["n_metadata_without_image"] == 0)

        dcfg = {
            "input_size": (3, 224, 224),
            "interpolation": "bicubic",
            "mean": (0.485, 0.456, 0.406),
            "std": (0.229, 0.224, 0.225),
            "crop_pct": 0.875,
            "crop_mode": "squish",
            "test_input_size": (3, 288, 288),
            "test_crop_pct": 1.0,
        }
        pre = preprocessing_from_data_config(dcfg)
        pre["transform_steps"] = describe_transform_pipeline(
            _FakeTransformPipeline(["Resize(196, bicubic)", "CenterCrop(224)",
                                    "ToTensor", "Normalize"]))
        checks["preprocessing_capture"] = bool(
            pre["data_config_verbatim"] == _json_safe(dcfg)
            and pre["crop_pct"] == 0.875
            and pre["interpolation"] == "bicubic"
            and pre["mean"] == [0.485, 0.456, 0.406]
            and pre["std"] == [0.229, 0.224, 0.225]
            and all(preprocessing_checks(pre).values())
            and len(pre["transform_steps"]) == 4)

        # row-order alignment + in-process interrupt/resume
        calls = {"n_encoded": 0}

        def _counted_encoder(pils):
            calls["n_encoded"] += 1
            return stub_encode_images(pils, dim=dim)

        state_resume = work / "ckpt"
        try:
            encode_images_resumable(
                ordered_paths, state_resume, _counted_encoder, dim=dim,
                batch_size=batch_size, session_start_epoch=time.time(),
                wall_cap_s=None, interrupt_after_batches=1,
                projection_min_batches=10 ** 9)
            interrupted = False
        except SimulatedInterrupt:
            interrupted = True
        res_resume = encode_images_resumable(
            ordered_paths, state_resume, _counted_encoder, dim=dim,
            batch_size=batch_size, session_start_epoch=time.time(),
            wall_cap_s=None, projection_min_batches=10 ** 9)
        res_clean = encode_images_resumable(
            ordered_paths, work / "ckpt_clean",
            lambda pils: stub_encode_images(pils, dim=dim), dim=dim,
            batch_size=batch_size, session_start_epoch=time.time(),
            wall_cap_s=None, projection_min_batches=10 ** 9)
        n_batches = len(batch_ranges(n_images, batch_size))
        checks["atomic_resume"] = bool(
            interrupted
            and res_resume["n_batches_skipped"] == 1
            and res_resume["n_batches_computed"] == n_batches - 1
            and calls["n_encoded"] == n_batches
            and np.array_equal(res_resume["embed"], res_clean["embed"]))
        # row-order alignment: embed row i equals the vector for metadata row i
        from PIL import Image
        align_ok = True
        for i, p in enumerate(ordered_paths):
            with Image.open(p) as im:
                expect = stub_encode_images([im.convert("RGB")], dim=dim)[0]
            if not np.array_equal(res_clean["embed"][i], expect):
                align_ok = False
                break
        checks["row_order_alignment"] = bool(align_ok)

        rp = synthetic_resume_proof(work / "resume_proof", n_items=10,
                                    batch_size=2, dim=dim)
        checks["resume_proof_child_kill"] = bool(rp["ok"])

        run_config = {
            "task": TASK_ID, "banner": BANNER, "stamp": STAMP,
            "platform": "Colab (dry-run synthetic)", "accelerator": "T4",
            "session_name": "dry-run",
            "dim": dim, "n_images": n_images, "batch_size": batch_size,
            "model_id": MODEL_ID, "model_name": MODEL_NAME,
            "model_licence": MODEL_LICENCE,
            "hf_revision": "dryrun-synthetic-not-a-commit",
            "hf_revision_source": "dry-run synthetic value",
            "weight_files": [{"name": "synthetic.safetensors",
                              "bytes": 1, "sha256": "0" * 64}],
            "weight_sha256": "0" * 64,
            "weight_file_primary": "synthetic.safetensors",
            "preprocessing": pre,
            "library_versions": {"python": sys.version.split()[0],
                                 "numpy": str(np.__version__)},
            "gpu_type": "cpu (dry-run)", "device": "cpu", "device_count": 0,
            "metadata_sha256": parsed["metadata_sha256"],
            "metadata_bytes": parsed["metadata_bytes"],
            "n_metadata_rows": n_images, "n_image_files": n_images,
            "n_unjoined": 0, "n_duplicate_image_keys": 0,
            "synthetic_resume_proof": rp, "token_file": {"present": False},
            "n_failed": 0, "timing": {"started_utc": _utcnow()},
        }
        write_json_atomic(work / "run_config.json", run_config)
        fake = make_fake_kaggle_runner([FEATURE_NPZ_NAME, OUT_MANIFEST_NAME])
        manifest = finalize_from_checkpoint(
            work, runner=fake, anonymous_status_fn=lambda u: 403,
            publish=True, log=lambda *a, **k: None)
        checks["manifest_fields"] = bool(
            all(k in manifest for k in required_manifest_fields()))
        checks["manifest_aggregate_only"] = bool(
            aggregate_only_problems(manifest) == [])
        mtext = json.dumps(manifest, sort_keys=True)
        checks["no_ids_in_manifest"] = bool(
            not any(k in mtext for k in mirror["ids"]))
        with np.load(str(work / "out" / FEATURE_NPZ_NAME),
                     allow_pickle=False) as z:
            keys = sorted(str(k) for k in z.files)
            emb = z["embed"]
            checks["npz_roundtrip"] = bool(
                keys == sorted(FEATURE_NPZ_MEMBERS)
                and emb.dtype == np.float32
                and list(emb.shape) == [n_images, dim]
                and bool(np.isfinite(emb).all())
                and int(z["n_done"]) == n_images
                and int(z["n_failed"]) == 0
                and int(z["dim"]) == dim
                and np.array_equal(emb, res_clean["embed"]))
        checks["publish_private"] = bool(
            manifest["status"] == "OK"
            and manifest["publish"]["published"] is True
            and manifest["dataset"]["private"] is True
            and manifest["dataset"]["version"] == 1
            and manifest["dataset"]["files_exactly_expected"] is True
            and manifest["dataset"]["anonymous_http_status"] == 403)
        checks["labels_read_false"] = bool(manifest["labels_read"] is False)
        checks["banner_stamp"] = bool(
            manifest["banner"] == BANNER and manifest["stamp"] == STAMP)
        checks["feature_file_sha"] = bool(
            manifest["feature_file"]["sha256"]
            == sha256_file(work / "out" / FEATURE_NPZ_NAME))
        ok = bool(all(checks.values()))
        record = {
            "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
            "dry_run": True, "status": "DRY_RUN_OK" if ok else "DRY_RUN_FAILED",
            "checks": checks, "resume_proof": rp,
            "n_images": n_images, "dim": dim, "batch_size": batch_size,
            "utc": _utcnow(), "ok": ok,
        }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_json_atomic(out / "dry_run_record.json", record)
    return record


class _FakeStep:
    def __init__(self, text):
        self.text = str(text)

    def __str__(self):
        return self.text


class _FakeTransformPipeline:
    def __init__(self, texts):
        self.transforms = [_FakeStep(t) for t in texts]


# --------------------------------------------------------------------------- #
# Emit: standalone Colab job script carrying a sha256-pinned module payload
# --------------------------------------------------------------------------- #
def collect_payload(module_path=None):
    module_path = Path(module_path) if module_path else (MEDCV_ROOT / MODULE_REL)
    blob = module_path.read_bytes()
    return {
        MODULE_REL: {
            "sha256": sha256_bytes(blob),
            "bytes": len(blob),
            "b64": base64.b64encode(zlib.compress(blob, 9)).decode("ascii"),
        }
    }


_JOB_TEMPLATE = '''#!/usr/bin/env python3
"""p0-rob-t2 ConvNeXt-B features: Colab T4 job script (emitted).

Banner: __BANNER__
Stamp:  __STAMP__

Self-contained Colab ``exec -f`` job: boots a sha256-pinned payload of
``__MODULE_REL__`` into a temp dir and runs the VM pipeline (``--run``) on the
Colab T4 VM, or the synthetic dry-run pipeline (``--dry-run``) on this host.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import sys
import tempfile
import zlib

BANNER = __BANNER_REPR__
STAMP = __STAMP_REPR__
TASK_ID = __TASK_REPR__
PAYLOAD = json.loads(__PAYLOAD_REPR__)


def _boot_payload():
    root = tempfile.mkdtemp(prefix="p0r2_payload_")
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


def main():
    if "--dry-run" in sys.argv[1:]:
        mod_args = ["--dry-run"]
    else:
        mod_args = ["--run"]
    root = _boot_payload()
    try:
        sys.path.insert(0, os.path.join(root, "scripts/paper0/rob"))
        import t2_convnext_features as mod
        try:
            rc = mod.main(mod_args)
        except SystemExit as exc:
            rc = exc.code if isinstance(exc.code, int) else 1
        print(json.dumps({"event": "job_exit", "rc": int(rc),
                          "task": TASK_ID, "banner": BANNER},
                         sort_keys=True), flush=True)
        return int(rc)
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
'''


def render_job_script(payload):
    payload_repr = json.dumps(payload, sort_keys=True)
    text = _JOB_TEMPLATE
    repl = {
        "__BANNER__": BANNER,
        "__STAMP__": STAMP,
        "__MODULE_REL__": MODULE_REL,
        "__BANNER_REPR__": repr(BANNER),
        "__STAMP_REPR__": repr(STAMP),
        "__TASK_REPR__": repr(TASK_ID),
        "__PAYLOAD_REPR__": repr(payload_repr),
    }
    for k, v in repl.items():
        text = text.replace(k, v)
    return text


def payload_roundtrip_check(job_path, payload):
    text = Path(job_path).read_text(encoding="utf-8")
    m = re.search(r"PAYLOAD = json\.loads\((.*)\)\n", text)
    if not m:
        return {"ok": False, "reason": "payload_not_found"}
    loaded = json.loads(eval(m.group(1), {"__builtins__": {}}, {}))  # noqa: S307
    ok = True
    details = {}
    for rel, meta in loaded.items():
        blob = zlib.decompress(base64.b64decode(meta["b64"]))
        got = sha256_bytes(blob)
        good = bool(got == meta["sha256"] == payload[rel]["sha256"])
        ok = ok and good
        details[rel] = {"ok": good, "bytes": len(blob), "sha256": got}
    return {"ok": bool(ok), "files": details}


def emit_job_script(out_dir=None, *, module_path=None, selftest=True,
                    timeout_s=300.0):
    """Emit runs/paper0/rob-t2/colab_job.py + emit_record.json."""
    out = Path(out_dir) if out_dir else DEFAULT_RUN_DIR
    out.mkdir(parents=True, exist_ok=True)
    payload = collect_payload(module_path=module_path)
    text = render_job_script(payload)
    job_path = out / COLAB_JOB_NAME
    job_path.write_text(text, encoding="utf-8")
    compile(text, COLAB_JOB_NAME, "exec")
    rt = payload_roundtrip_check(job_path, payload)
    selftest_result = {"ran": False, "ok": None}
    if selftest:
        try:
            p = subprocess.run([sys.executable, str(job_path), "--dry-run"],
                               capture_output=True, text=True,
                               timeout=float(timeout_s))
            lines = [l for l in (p.stdout or "").splitlines() if l.strip()]
            dry = {}
            exit_rc = None
            for line in lines:
                try:
                    doc = json.loads(line)
                except ValueError:
                    continue
                if isinstance(doc, dict) and doc.get("event") == "job_exit":
                    exit_rc = doc.get("rc")
                elif isinstance(doc, dict) and doc.get("status") == "DRY_RUN_OK":
                    dry = doc
            selftest_result = {"ran": True, "rc": int(p.returncode),
                               "job_exit_rc": exit_rc,
                               "ok": bool(int(p.returncode) == 0
                                          and exit_rc == 0
                                          and dry.get("status") == "DRY_RUN_OK"
                                          and dry.get("ok") is True),
                               "dry_run_status": dry.get("status"),
                               "stderr_tail": _redact((p.stderr or "")[-300:])}
        except Exception as exc:
            selftest_result = {"ran": True, "ok": False,
                               "error": type(exc).__name__}
    checks = {
        "compiles": True,
        "payload_roundtrip": rt,
        "selftest": selftest_result,
    }
    checks["ok"] = bool(rt.get("ok") and selftest_result.get("ok"))
    record = {
        "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
        "emit": True, "colab_job": COLAB_JOB_NAME,
        "colab_job_sha256": sha256_file(job_path),
        "colab_job_bytes": int(os.path.getsize(job_path)),
        "module_rel": MODULE_REL,
        "module_sha256": payload[MODULE_REL]["sha256"],
        "module_bytes": payload[MODULE_REL]["bytes"],
        "payload_pins": {r: {"sha256": m["sha256"], "bytes": m["bytes"]}
                         for r, m in payload.items()},
        "checks": checks,
        "utc": _utcnow(),
    }
    write_json_atomic(out / "emit_record.json", record)
    return record


# --------------------------------------------------------------------------- #
# Token-shape scan (shape only; never opens token files)
# --------------------------------------------------------------------------- #
def token_shape_scan_texts(texts, *, allowlisted_hex40=None):
    allowed = {str(x).strip().lower()
               for x in (allowlisted_hex40 or ()) if str(x).strip()}
    hits = []
    allowlisted = []
    n_checked = 0
    for name, text in texts.items():
        n_checked += 1
        for pat_name, pat in TOKEN_PATTERNS.items():
            for m in pat.finditer(text):
                val = m.group(0)
                if pat_name == "hex40" and val.lower() in allowed:
                    allowlisted.append({
                        "file": str(name), "pattern": pat_name,
                        "value": val.lower(),
                        "reason": "public HF revision commit hash (not a credential)"})
                    continue
                hits.append({"file": str(name), "pattern": pat_name,
                             "span_len": len(val)})
    return {
        "files_scanned": n_checked,
        "credential_hits": len(hits),
        "hits": hits[:20],
        "allowlisted_hex40": sorted(allowed),
        "allowlisted_hits": len(allowlisted),
        "allowlisted": allowlisted[:40],
        "token_files_opened": False,
    }


def token_shape_scan_paths(paths, *, allowlisted_hex40=None):
    texts = {}
    suffixes = (".py", ".json", ".md", ".txt", ".log", ".jsonl")
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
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
    return token_shape_scan_texts(texts, allowlisted_hex40=allowlisted_hex40)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--resume-child":
        return _resume_child_entry(argv[1:])

    ap = argparse.ArgumentParser(description="p0-rob-t2 ConvNeXt-B features")
    ap.add_argument("--run", action="store_true",
                    help="VM real run (Colab T4): download, encode, publish")
    ap.add_argument("--dry-run", action="store_true",
                    help="synthetic end-to-end checks (no network/GPU/torch)")
    ap.add_argument("--emit", action="store_true",
                    help="write the standalone Colab job script + record")
    ap.add_argument("--finalize", action="store_true",
                    help="rebuild npz + manifest (+ publish) from checkpoint")
    ap.add_argument("--token-scan", action="store_true",
                    help="shape-only token scan; write token_scan.json")
    ap.add_argument("--out", default=None,
                    help="run dir root for --dry-run/--emit/--token-scan "
                         "(default runs/paper0/rob-t2)")
    ap.add_argument("--work-dir", default=None,
                    help="VM work dir for --run/--finalize (default "
                         "/content/rob-t2 or P0R2_WORK_DIR)")
    ap.add_argument("--token-file", default=None,
                    help="VM temp token file path (default env "
                         "P0R2_KAGGLE_TOKEN_FILE)")
    ap.add_argument("--session-start-utc", default=None,
                    help="Colab session start UTC (default env "
                         "P0R2_SESSION_START_UTC)")
    ap.add_argument("--no-publish", action="store_true",
                    help="skip the Kaggle dataset publish (tests/staging)")
    ap.add_argument("--no-selftest", action="store_true",
                    help="--emit: skip the emitted-script dry-run selftest")
    ap.add_argument("--allow-hex40", action="append", default=[],
                    help="--token-scan: allowlist a public 40-hex value "
                         "(repeatable); the manifest hf_revision is auto-"
                         "allowed when present")
    args = ap.parse_args(argv)

    if args.token_scan:
        out = Path(args.out) if args.out else DEFAULT_RUN_DIR
        out.mkdir(parents=True, exist_ok=True)
        allowed = list(args.allow_hex40)
        mp = out / "out" / OUT_MANIFEST_NAME
        if not mp.is_file():
            mp = out / OUT_MANIFEST_NAME
        if mp.is_file():
            try:
                doc = json.loads(mp.read_text(encoding="utf-8"))
                rev = str(doc.get("hf_revision") or "").strip().lower()
                if HEX40_RE.match(rev) and rev not in allowed:
                    allowed.append(rev)
            except Exception:
                pass
        scan = token_shape_scan_paths([
            out,
            MEDCV_ROOT / MODULE_REL,
            MEDCV_ROOT / TEST_REL,
            MEDCV_ROOT / REPORT_REL,
        ], allowlisted_hex40=allowed)
        scan["scanned_utc"] = _utcnow()
        scan["banner"] = BANNER
        scan["stamp"] = STAMP
        write_json_atomic(out / "token_scan.json", scan)
        print(json.dumps({
            "credential_hits": scan["credential_hits"],
            "files_scanned": scan["files_scanned"],
            "allowlisted_hits": scan["allowlisted_hits"],
            "token_files_opened": scan["token_files_opened"],
        }, sort_keys=True))
        return 0 if scan["credential_hits"] == 0 else 1

    if args.dry_run:
        out = Path(args.out) if args.out else None
        rec = dry_run(out)
        print(json.dumps({
            "ok": rec["ok"], "status": rec["status"],
            "failed_checks": sorted(k for k, v in rec["checks"].items()
                                    if not v),
        }, sort_keys=True))
        return 0 if rec["ok"] else 1

    if args.emit:
        out = Path(args.out) if args.out else DEFAULT_RUN_DIR
        rec = emit_job_script(out, selftest=(not args.no_selftest))
        print(json.dumps({
            "ok": rec["checks"]["ok"],
            "colab_job_sha256": rec["colab_job_sha256"],
            "module_sha256": rec["module_sha256"],
            "payload_roundtrip": rec["checks"]["payload_roundtrip"]["ok"],
            "selftest_ok": rec["checks"]["selftest"].get("ok"),
        }, sort_keys=True))
        return 0 if rec["checks"]["ok"] else 1

    if args.finalize:
        wd = Path(args.work_dir or os.environ.get("P0R2_WORK_DIR")
                  or WORK_DIR_DEFAULT)
        try:
            manifest = finalize_from_checkpoint(
                wd, publish=(not args.no_publish), log=_print_event)
            rc = 0 if manifest.get("status") == "OK" else 1
            print(json.dumps({"ok": rc == 0, "status": manifest.get("status"),
                              "n_done": manifest.get("n_done"),
                              "n_failed": manifest.get("n_failed")},
                             sort_keys=True))
            return rc
        except T2Error as exc:
            print(json.dumps({"ok": False, "status": exc.code,
                              "detail": exc.detail}, sort_keys=True))
            return 1

    if args.run:
        wd = Path(args.work_dir or os.environ.get("P0R2_WORK_DIR")
                  or WORK_DIR_DEFAULT)
        if not os.path.isdir("/content") and os.environ.get(
                "P0R2_ALLOW_LOCAL") != "1":
            print(json.dumps({"ok": False, "status": "VM_REQUIRED",
                              "banner": BANNER, "stamp": STAMP},
                             sort_keys=True))
            return 2
        res = run_real(
            wd, token_file=args.token_file,
            session_start_utc=args.session_start_utc,
            publish=(not args.no_publish), log=_print_event)
        return 0 if res.get("status") == "OK" else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
