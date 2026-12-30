#!/usr/bin/env python3
"""p0-fix1-t1: DINOv2-B/14 reference features for all 2,298 PAD-UFES-20 images.

Banner: Paper 0, frozen protocol v1.0; pre-specified analysis
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED
Tier X, public PAD-UFES-20 only (Mendeley DOI 10.17632/zr7vgbcyr2.1, CC BY 4.0;
private mirror dataset p0author/wed4-b3-pad20-mirror).

What this script does on the private Kaggle GPU VM:

  1. Reads only the ``img_id`` column of ``metadata.csv`` (data-row order only;
     none of diagnostic/biopsed/age/gender/fitspatrick/region or any other
     column is parsed, used or emitted; ``labels_read`` is recorded as false).
     Normalised keys (basename, lowercase, trailing image extension stripped)
     are joined 1:1 to the mirror image files; asserts n_images == 2298 and
     n_unjoined == 0.
  2. Preprocesses every image with the reference HF ``AutoImageProcessor``
     defaults from ``facebook/dinov2-base`` (shortest-edge resize 256, 224
     centre crop, RGB, ImageNet mean [0.485,0.456,0.406] / std
     [0.229,0.224,0.225], rescale 1/255; no overrides) and encodes it with
     ``Dinov2Model`` in eval mode under ``torch.no_grad``.  Pooling:
     ``Dinov2Model.pooler_output`` (768-d CLS pooled embedding).
  3. Checkpoints every batch to disk atomically on the VM (resumable by
     batch; resume is proven by a real force-kill/restart on a synthetic
     subset before the real run), then writes ``features_dinov2ref.npz`` with
     ``embed`` (2298 x 768 float32, row order = metadata.csv data-row order),
     ``n_done``, ``n_failed=0``, ``dim=768``, model id, resolved HF revision
     commit hash, weight file name + sha256, preprocessing dict, library
     versions and GPU type.  Any image failure stops the run without imputing.
  4. Publishes ``features_dinov2ref.npz`` + a JSON manifest to the NEW PRIVATE
     Kaggle dataset ``p0author/p0-fix1-feat-dinov2ref`` in-kernel with
     the proven exp2 publish path (``kaggle datasets create -p DIR --dir-mode
     zip``, ambient kernel token) and returns only the aggregate manifest
     ``p0f1_manifest.json`` from the kernel.  Features and image keys never
     leave the VM / private Kaggle dataset.

Commands (Mac):
    python3 scripts/paper0/rob/f1_t1_dinov2ref_features.py --dry-run
    python3 scripts/paper0/rob/f1_t1_dinov2ref_features.py --emit --slug <slug>
    python3 scripts/paper0/rob/f1_t1_dinov2ref_features.py --finalize --pulled P --out O \
        --kernel-slug <slug> --kernel-version N --dataset-verified-private true
    python3 scripts/paper0/rob/f1_t1_dinov2ref_features.py --token-scan --scan-paths ...
"""
from __future__ import annotations

import argparse
import ast
import base64
import csv
import hashlib
import importlib
import importlib.util
import io
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

# --------------------------------------------------------------------------- #
# Banner / stamp / task identity
# --------------------------------------------------------------------------- #
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
PROTOCOL_BANNER = "Paper 0, frozen protocol v1.0; pre-specified analysis"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-fix1-t1"

# --------------------------------------------------------------------------- #
# Frozen data anchors, model and kernel constants
# --------------------------------------------------------------------------- #
KAGGLE_USER = "p0author"
MIRROR_DATASET_REF = "p0author/wed4-b3-pad20-mirror"
METADATA_MEMBER = "metadata.csv"
METADATA_SHA256 = (
    "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
)
METADATA_BYTES = 316209
EXPECTED_N_IMAGES = 2298
IMG_ID_COLUMN = "img_id"
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
LABELS_READ = False

MODEL_ID = "facebook/dinov2-base"
MODEL_LICENCE = "apache-2.0"
EMBED_DIM = 768
POOLING = "cls_pooler_output"
POOLING_NOTE = (
    "Dinov2Model.pooler_output: 768-d CLS pooled embedding (the CLS token "
    "of the last hidden state after the model's final LayerNorm)."
)
ROW_ORDER_DESC = "metadata_csv_data_row_order"
ROW_ORDER_NOTE = (
    "metadata.csv data-row order (2298 data rows; 1:1 join by normalised "
    "img_id key: basename, lowercase, trailing image extension stripped)"
)

FEATURE_DATASET_REF = "p0author/p0-fix1-feat-dinov2ref"
FEATURE_DATASET_TITLE = "p0-fix1-feat-dinov2ref"
FEATURE_NPZ_NAME = "features_dinov2ref.npz"
FEATURE_MANIFEST_NAME = "p0f1_manifest.json"
OUT_MANIFEST_NAME = "p0f1_manifest.json"

BATCH_SIZE = 32
WALL_CAP_S = 0.30 * 3600.0          # 0.30 GPU-h in-kernel wall = 1080 s
PUBLISH_RESERVE_S = 60.0
PROJECTION_MIN_BATCHES = 3
KERNEL_TIMEOUT_S = 1200
KERNEL_SLUG_DEFAULT = "hd-canary"
KERNEL_SLUG = None
# Dedicated p0-fix1-t1 Kaggle GPU slug note; never shared concurrently.
SLUG_NOTE = (
    "p0-fix1-t1 dedicated Kaggle GPU host slug p0author/hd-canary; "
    "never share with a concurrent ticket"
)

_SEED_SYNTH = 12345
TORCH_SEED = 0

HERE = Path(__file__).resolve().parent
MEDCV_ROOT = HERE.parents[2] if len(HERE.parents) > 2 else HERE
DEFAULT_RUN_DIR = MEDCV_ROOT / "runs" / "paper0" / "fix1-t1"
PAYLOAD_REL = "scripts/paper0/rob/f1_t1_dinov2ref_features.py"
TEST_FILE_NAME = "test_f1_t1_dinov2ref_features.py"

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

# Keys that must never appear in an aggregate-only manifest.
FORBIDDEN_KEYS = {
    "img_id", "img_ids", "image_id", "image_ids", "image_key", "image_keys",
    "img_key", "img_keys", "image_path", "image_paths", "image_name",
    "image_names", "patient_id", "patient_ids", "patient_key", "patient_keys",
    "lesion_id", "lesion_ids", "embed", "embeddings", "feature_rows",
    "per_image_rows", "score_rows", "oof_rows", "patient_scores",
    "diagnostic", "biopsed", "age", "gender", "fitspatrick", "region",
}


class FeatureError(RuntimeError):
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


def write_json_atomic(path, obj) -> str:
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


def _redact(text: str) -> str:
    s = str(text)
    return re.sub(r"(hf_|KGAT_|sk-|ghp_)[A-Za-z0-9_\-]{6,}", "<redacted>", s)


# --------------------------------------------------------------------------- #
# Image key normalisation, join, row-order alignment
# --------------------------------------------------------------------------- #
def norm_img_key(value) -> str:
    """Basename, lowercase, strip one trailing image extension."""
    s = str(value).strip().replace("\\", "/")
    s = s.rsplit("/", 1)[-1].lower()
    for ext in IMAGE_EXTS:
        if s.endswith(ext):
            return s[: -len(ext)]
    return s


def discover_mirror_tree(mount_dir):
    """Find metadata.csv and image files in an extracted mirror tree."""
    mount_dir = str(mount_dir)
    if not os.path.isdir(mount_dir):
        raise FeatureError("mirror_mount_missing", {"entries": 0})
    images = []
    metas = []
    for base, dirs, files in os.walk(mount_dir):
        rel = os.path.relpath(base, mount_dir)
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
        raise FeatureError("mirror_metadata_count", {"n": len(metas)})
    if not images:
        raise FeatureError("mirror_images_missing", {"n_images": 0})
    images = sorted(images)
    return {"metadata_path": metas[0], "image_paths": images}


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
        raise FeatureError("mirror_mount_count", {"n": len(uniq)})
    return uniq[0]


def find_mirror_tree(input_root, override=None):
    mount = find_mirror_mount(input_root, override)
    tree = discover_mirror_tree(mount)
    tree["mount"] = mount
    return tree


def parse_metadata_img_id_order(raw: bytes, *,
                               expected_bytes=METADATA_BYTES,
                               expected_sha256=METADATA_SHA256) -> dict:
    """Parse metadata.csv reading ONLY the img_id column (row order).

    Never accesses, stores or emits any other column; labels_read is false.
    """
    if expected_bytes is not None and len(raw) != int(expected_bytes):
        raise FeatureError("metadata_bytes_mismatch",
                           {"observed": len(raw),
                            "expected": int(expected_bytes)})
    if expected_sha256 is not None:
        got = sha256_bytes(raw)
        if got != expected_sha256:
            raise FeatureError("metadata_sha256_mismatch",
                               {"observed": got[:16] + "...",
                                "expected": expected_sha256[:16] + "..."})
    text = raw.decode("utf-8-sig")
    reader = csv.reader(io.StringIO(text))
    try:
        header = [str(h).strip() for h in next(reader)]
    except StopIteration:
        raise FeatureError("metadata_empty", {})
    n_cols = len(header)
    if IMG_ID_COLUMN not in header:
        raise FeatureError("metadata_img_id_missing", {})
    if header.count(IMG_ID_COLUMN) != 1:
        raise FeatureError("metadata_img_id_duplicate_column", {})
    ii = header.index(IMG_ID_COLUMN)
    keys = []
    seen = set()
    for row in reader:
        if not row or all(not str(x).strip() for x in row):
            continue
        if len(row) != n_cols:
            raise FeatureError("metadata_ragged_row",
                               {"n_columns": len(row), "n_header": n_cols})
        raw_id = str(row[ii]).strip()
        if not raw_id:
            raise FeatureError("metadata_missing_img_id", {})
        key = norm_img_key(raw_id)
        if not key:
            raise FeatureError("empty_image_key", {})
        if key in seen:
            raise FeatureError("metadata_duplicate_image_key", {})
        seen.add(key)
        keys.append(key)
    if not keys:
        raise FeatureError("metadata_no_rows", {})
    return {
        "keys": keys,
        "n_rows": len(keys),
        "n_unique_keys": len(seen),
        "metadata_sha256": sha256_bytes(raw),
        "metadata_bytes": len(raw),
        "columns_read": [IMG_ID_COLUMN],
        "labels_read": LABELS_READ,
    }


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
            or (expected_n is not None
                and len(image_paths) != int(expected_n))):
        raise FeatureError("join_fail_closed", counts)
    return counts, [by_key[k] for k in keys_in_order]


# --------------------------------------------------------------------------- #
# Preprocessing capture (verbatim resolved reference processor config)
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
    if hasattr(value, "keys") and callable(getattr(value, "keys")):
        try:
            return {str(k): _json_safe(value[k]) for k in value.keys()}
        except Exception:
            pass
    if hasattr(value, "value"):
        try:
            return int(value.value)
        except (TypeError, ValueError):
            return str(value.value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return str(value)


def capture_preprocessing(processor) -> dict:
    """Record every resolved reference preprocessing parameter verbatim."""
    raw = _json_safe(processor.to_dict()) if hasattr(processor, "to_dict") else {}
    config_json = None
    if hasattr(processor, "to_json_string"):
        try:
            config_json = str(processor.to_json_string())
        except Exception:
            config_json = None
    size = _json_safe(getattr(processor, "size", None))
    crop = _json_safe(getattr(processor, "crop_size", None))
    resample = getattr(processor, "resample", None)
    rescale = getattr(processor, "rescale_factor", None)
    try:
        rescale = float(rescale) if rescale is not None else None
    except (TypeError, ValueError):
        rescale = _json_safe(rescale)
    resolve_shortest = None
    resolve_longest = None
    if isinstance(size, dict):
        resolve_shortest = size.get("shortest_edge")
        resolve_longest = size.get("longest_edge")
    elif isinstance(size, (int, np.integer)):
        resolve_shortest = int(size)
    resolved = {
        "processor_class": type(processor).__name__,
        "do_resize": bool(getattr(processor, "do_resize", False)),
        "size": size,
        "resize_shortest_edge": resolve_shortest,
        "resize_longest_edge": resolve_longest,
        "do_center_crop": bool(getattr(processor, "do_center_crop", False)),
        "crop_size": crop,
        "do_rescale": bool(getattr(processor, "do_rescale", False)),
        "rescale_factor": rescale,
        "do_normalize": bool(getattr(processor, "do_normalize", False)),
        "image_mean": _json_safe(getattr(processor, "image_mean", None)),
        "image_std": _json_safe(getattr(processor, "image_std", None)),
        "do_convert_rgb": bool(getattr(processor, "do_convert_rgb", False)),
        "resample": _json_safe(resample),
        "resample_name": (getattr(resample, "name", None)
                          if resample is not None else None),
    }
    for name in ("do_pad", "pad_size", "return_tensors"):
        if hasattr(processor, name):
            resolved[name] = _json_safe(getattr(processor, name))
    out = {"resolved": resolved, "config_verbatim": raw}
    if config_json is not None:
        out["config_json_verbatim"] = config_json
    return out


def preprocessing_checks(preprocessing: dict) -> dict:
    r = preprocessing.get("resolved", {})
    size = r.get("size")
    crop = r.get("crop_size")
    crop_ok = False
    if isinstance(crop, dict):
        crop_ok = (int(crop.get("height", -1)) == 224
                   and int(crop.get("width", -1)) == 224)
    elif isinstance(crop, (int, np.integer)):
        crop_ok = int(crop) == 224
    mean = r.get("image_mean")
    std = r.get("image_std")
    imagenet_mean = (isinstance(mean, list) and len(mean) == 3
                     and all(abs(float(a) - b) < 1e-6
                             for a, b in zip(mean, [0.485, 0.456, 0.406])))
    imagenet_std = (isinstance(std, list) and len(std) == 3
                    and all(abs(float(a) - b) < 1e-6
                            for a, b in zip(std, [0.229, 0.224, 0.225])))
    rescale = r.get("rescale_factor")
    rescale_ok = (isinstance(rescale, (int, float))
                  and abs(float(rescale) - 1.0 / 255.0) < 1e-12)
    return {
        "resize_shortest_edge_256": bool(r.get("resize_shortest_edge") == 256),
        "center_crop_224": bool(crop_ok),
        "rescale_1_255": bool(rescale_ok),
        "imagenet_mean": bool(imagenet_mean),
        "imagenet_std": bool(imagenet_std),
        "size_present": size is not None,
    }


# --------------------------------------------------------------------------- #
# Image loading + per-batch atomic checkpoint store (resumable by batch)
# --------------------------------------------------------------------------- #
def load_rgb_image(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def batch_ranges(n_images: int, batch_size: int):
    n_images = int(n_images)
    batch_size = int(batch_size)
    if n_images <= 0:
        raise FeatureError("no_images", {})
    if batch_size <= 0:
        raise FeatureError("bad_batch_size", {})
    return [(s, min(s + batch_size, n_images))
            for s in range(0, n_images, batch_size)]


def batch_checkpoint_path(state_dir, start: int, end: int) -> Path:
    return Path(state_dir) / ("batch_%06d_%06d.npz" % (int(start), int(end)))


def write_batch_checkpoint(state_dir, start: int, end: int, embed) -> str:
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


def read_batch_checkpoint(path, *, dim: int = EMBED_DIM) -> dict:
    with np.load(str(path), allow_pickle=False) as z:
        start = int(z["start"])
        end = int(z["end"])
        emb = z["embed"]
    if emb.dtype != np.float32:
        raise FeatureError("checkpoint_dtype", {"dtype": str(emb.dtype)})
    if emb.ndim != 2 or emb.shape != (end - start, int(dim)):
        raise FeatureError("checkpoint_shape",
                           {"shape": list(emb.shape), "start": start,
                            "end": end})
    if start < 0 or end <= start:
        raise FeatureError("checkpoint_range", {"start": start, "end": end})
    if not np.isfinite(emb).all():
        raise FeatureError("checkpoint_nonfinite", {})
    return {"start": start, "end": end, "embed": emb}


def load_completed_batches(state_dir, ranges, *, dim: int = EMBED_DIM):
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


def assemble_embed(completed, ranges, n_images: int, dim: int = EMBED_DIM):
    out = np.zeros((int(n_images), int(dim)), dtype=np.float32)
    covered = np.zeros(int(n_images), dtype=np.int64)
    for (s, e) in ranges:
        if s in completed:
            emb = np.asarray(completed[s], dtype=np.float32)
            if emb.shape != (e - s, int(dim)):
                raise FeatureError("checkpoint_shape_range_mismatch",
                                   {"shape": list(emb.shape),
                                    "start": s, "end": e})
            out[s:e] = emb
            covered[s:e] += 1
    return out, covered


def encode_images_resumable(items, state_dir, encode_fn, *,
                            load_fn=load_rgb_image,
                            dim: int = EMBED_DIM,
                            batch_size: int = BATCH_SIZE,
                            t_kernel_start=None,
                            wall_cap_s=None,
                            deadline_ts=None,
                            reserve_s: float = 0.0,
                            progress=None,
                            kill_after_batches=None,
                            projection_min_batches: int = PROJECTION_MIN_BATCHES,
                            clock=None):
    """Encode items with per-batch atomic checkpoints; resumable by batch."""
    clock = clock or time.time
    n_images = len(items)
    if n_images <= 0:
        raise FeatureError("no_images", {})
    if t_kernel_start is None:
        t_kernel_start = clock()
    if deadline_ts is None and wall_cap_s is not None:
        deadline_ts = float(t_kernel_start) + float(wall_cap_s) - float(reserve_s)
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
        "projected_total_s": None,
        "at_batches_computed": None,
    }

    def n_done_now():
        return int(sum(e - s for (s, e) in ranges if s in done))

    for idx, (s, e) in enumerate(ranges):
        if s in done:
            continue
        if deadline_ts is not None and clock() >= float(deadline_ts):
            raise FeatureError("wall_cap_reached", {
                "n_done": n_done_now(), "n_failed": n_failed,
                "n_batches_computed": computed,
                "n_batches_skipped": skipped})
        imgs = []
        for j in range(s, e):
            try:
                imgs.append(load_fn(items[j]))
            except Exception:
                n_failed += 1
        if n_failed > 0:
            raise FeatureError("image_load_failed", {
                "n_failed": n_failed, "n_done": n_done_now(),
                "batch_start": s, "batch_end": e})
        tb = clock()
        try:
            emb = np.asarray(encode_fn(imgs), dtype=np.float32)
        except FeatureError:
            raise
        except Exception:
            n_failed += (e - s)
            raise FeatureError("encode_batch_failed", {
                "n_failed": n_failed, "n_done": n_done_now(),
                "batch_start": s, "batch_end": e})
        if emb.shape != (e - s, int(dim)):
            raise FeatureError("embed_shape_mismatch", {
                "shape": list(emb.shape), "expected": [e - s, int(dim)]})
        if not np.isfinite(emb).all():
            raise FeatureError("embed_nonfinite",
                               {"batch_start": s, "batch_end": e})
        write_batch_checkpoint(state_dir, s, e, emb)
        done[s] = emb
        computed += 1
        dt = clock() - tb
        batch_times.append(dt)
        if progress is not None:
            progress("batch_done", batch=idx, n_batches=len(ranges),
                     n_done=n_done_now(), n_images=n_images,
                     elapsed_s=round(clock() - t_kernel_start, 2),
                     batch_s=round(dt, 3), n_batches_skipped=skipped)
        if kill_after_batches is not None and computed >= int(kill_after_batches):
            os._exit(137)
        if ((not projection["checked"]) and wall_cap_s is not None
                and computed >= int(projection_min_batches)):
            remaining = len(ranges) - (skipped + computed)
            avg = float(sum(batch_times) / len(batch_times))
            elapsed = clock() - t_kernel_start
            projected_total = elapsed + avg * remaining + float(reserve_s)
            projection.update({
                "checked": True,
                "at_batches_computed": computed,
                "avg_batch_s": round(avg, 4),
                "remaining_batches": remaining,
                "elapsed_s": round(elapsed, 3),
                "projected_total_s": round(projected_total, 3),
            })
            if projected_total > float(wall_cap_s):
                projection["over_cap"] = True
                raise FeatureError("projected_over_cap", {
                    "projected_total_s": round(projected_total, 3),
                    "wall_cap_s": float(wall_cap_s),
                    "n_done": n_done_now(),
                    "n_batches_computed": computed})
    embed, covered = assemble_embed(done, ranges, n_images, dim)
    if not bool(np.all(covered == 1)):
        raise FeatureError("incomplete_coverage", {
            "n_covered_once": int((covered == 1).sum()),
            "n_images": n_images})
    return {
        "embed": embed,
        "n_images": int(n_images),
        "n_done": int(covered.sum()),
        "n_failed": int(n_failed),
        "n_batches_total": len(ranges),
        "n_batches_skipped": skipped,
        "n_batches_computed": int(computed),
        "n_corrupt_checkpoints": int(n_corrupt),
        "encode_s": round(clock() - t_loop, 3),
        "mean_batch_s": (round(float(np.mean(batch_times)), 4)
                         if batch_times else None),
        "max_batch_s": (round(float(np.max(batch_times)), 4)
                        if batch_times else None),
        "projection": projection,
    }


# --------------------------------------------------------------------------- #
# Deterministic synthetic encoder + force-kill/restart resume proof
# --------------------------------------------------------------------------- #
def synthetic_pil_images(n: int = 10, size: int = 48):
    out = []
    for i in range(n):
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
        arr = (120.0
               + 50.0 * np.sin(xx / 5.0 + i * 0.7)
               + 40.0 * np.cos(yy / 7.0 - i * 0.3)
               + 60.0 * np.exp(-((xx - size * (0.2 + 0.06 * i)) ** 2
                                 + (yy - size * 0.5) ** 2)
                               / (2 * (size * 0.15) ** 2)))
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        rgb = np.stack([arr, np.roll(arr, 2, axis=1),
                        np.roll(arr, 3, axis=0)], axis=-1)
        out.append(Image.fromarray(rgb))
    return out


_STUB_W_CACHE = {}


def stub_encode_images(images, *, dim: int = EMBED_DIM) -> np.ndarray:
    """Deterministic stub encoder (no model); used only for synthetic tests."""
    rows = []
    for im in images:
        small = im.convert("RGB").resize((8, 8))
        arr = np.asarray(small, dtype=np.float64) / 255.0
        base = np.concatenate([
            arr.mean(axis=(0, 1)), arr.std(axis=(0, 1)),
            arr[0].ravel(), arr[-1].ravel()])
        key = (int(base.size), int(dim))
        if key not in _STUB_W_CACHE:
            rng = np.random.default_rng(_SEED_SYNTH)
            _STUB_W_CACHE[key] = rng.standard_normal(key).astype(np.float32)
        rows.append((base.astype(np.float32) @ _STUB_W_CACHE[key]).astype(np.float32))
    return np.stack(rows, axis=0).astype(np.float32)


def _resume_proof_child(work_dir: str) -> int:
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    n_images = 10
    batch_size = 4
    kill_env = os.environ.get("F1T1_SYNTH_KILL_AFTER_BATCHES")
    kill_after = int(kill_env) if kill_env not in (None, "") else None
    imgs = synthetic_pil_images(n_images)
    stats = encode_images_resumable(
        imgs, work_dir / "state",
        lambda batch: stub_encode_images(batch, dim=EMBED_DIM),
        load_fn=lambda im: im, dim=EMBED_DIM, batch_size=batch_size,
        kill_after_batches=kill_after,
        projection_min_batches=10 ** 9)
    embed = stats.pop("embed")
    np.save(str(work_dir / "final_embed.npy"), embed)
    stats["embed_sha256"] = sha256_bytes(embed.tobytes())
    stats["embed_shape"] = list(embed.shape)
    stats["n_images"] = n_images
    stats["batch_size"] = batch_size
    write_json_atomic(work_dir / "child_result.json", stats)
    return 0


def synthetic_resume_proof(work_dir, *, timeout_s: float = 180.0) -> dict:
    """Prove atomic per-batch resume with a real force-kill and restart."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = work_dir / "ref"
    kill_dir = work_dir / "kill"
    for d in (ref_dir, kill_dir):
        d.mkdir(parents=True, exist_ok=True)
    me = os.path.abspath(__file__)

    def _run(target_dir, kill_after=None):
        env = dict(os.environ)
        env.pop("F1T1_SYNTH_KILL_AFTER_BATCHES", None)
        if kill_after is not None:
            env["F1T1_SYNTH_KILL_AFTER_BATCHES"] = str(int(kill_after))
        p = subprocess.run(
            [sys.executable, me, "--resume-proof-child", str(target_dir)],
            capture_output=True, text=True, timeout=float(timeout_s), env=env)
        return int(p.returncode)

    rc_ref = _run(ref_dir)
    rc_kill = _run(kill_dir, kill_after=1)
    checkpoints_after_kill = len(sorted((kill_dir / "state").glob("batch_*.npz")))
    no_final_after_kill = not (kill_dir / "child_result.json").exists()
    rc_resume = _run(kill_dir)
    failed = False
    detail = {}
    if rc_ref != 0:
        failed = True
        detail["ref_rc"] = rc_ref
    if rc_kill != 137:
        failed = True
        detail["kill_rc"] = rc_kill
    if checkpoints_after_kill != 1 or not no_final_after_kill:
        failed = True
        detail["checkpoints_after_kill"] = checkpoints_after_kill
        detail["no_final_after_kill"] = no_final_after_kill
    ref_stats, res_stats = {}, {}
    if rc_resume != 0:
        failed = True
        detail["resume_rc"] = rc_resume
    else:
        ref_stats = json.loads((ref_dir / "child_result.json").read_text())
        res_stats = json.loads((kill_dir / "child_result.json").read_text())
        ref_emb = np.load(str(ref_dir / "final_embed.npy"))
        res_emb = np.load(str(kill_dir / "final_embed.npy"))
        exact = bool(ref_emb.shape == res_emb.shape
                     and np.array_equal(ref_emb, res_emb))
        if not exact:
            failed = True
        if res_stats.get("n_batches_skipped") != 1:
            failed = True
        if res_stats.get("n_batches_computed") != 2:
            failed = True
        if res_stats.get("n_done") != 10:
            failed = True
        detail.update({
            "exact_match": exact,
            "ref_embed_sha256": ref_stats.get("embed_sha256"),
            "resumed_embed_sha256": res_stats.get("embed_sha256"),
        })
    return {
        "ok": bool(not failed),
        "method": "subprocess force-kill (os._exit(137)) after batch 1, restart",
        "n_images": 10, "batch_size": 4,
        "kill_rc": rc_kill,
        "checkpoints_after_kill": checkpoints_after_kill,
        "no_final_after_kill": no_final_after_kill,
        "resumed_batches_skipped": res_stats.get("n_batches_skipped"),
        "resumed_batches_computed": res_stats.get("n_batches_computed"),
        "resumed_n_done": res_stats.get("n_done"),
        "reference_n_done": ref_stats.get("n_done"),
        "exact_match": bool(ref_stats and res_stats
                            and ref_stats.get("embed_sha256")
                            == res_stats.get("embed_sha256")),
        "reference_embed_sha256": ref_stats.get("embed_sha256"),
        "resumed_embed_sha256": res_stats.get("embed_sha256"),
        "detail": detail,
    }


# --------------------------------------------------------------------------- #
# Model loading, weights sha256, HF revision, DINOv2 encoding
# --------------------------------------------------------------------------- #
def ensure_dependencies() -> bool:
    installed = False
    try:
        import transformers  # noqa: F401
        import huggingface_hub  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "transformers", "huggingface_hub"],
                       check=True, timeout=900)
        installed = True
    return installed


def library_versions() -> dict:
    v = {"python": sys.version.split()[0]}
    for name, modname in (("numpy", "numpy"), ("torch", "torch"),
                          ("transformers", "transformers"),
                          ("huggingface_hub", "huggingface_hub"),
                          ("pillow", "PIL")):
        try:
            mod = importlib.import_module(modname)
            v[name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            v[name] = "unavailable"
    return v


def combine_weight_sha(weight_files) -> str:
    if len(weight_files) == 1:
        return str(weight_files[0]["sha256"])
    payload = "".join("%s\x00%s\n" % (w["name"], w["sha256"])
                      for w in sorted(weight_files, key=lambda w: w["name"]))
    return sha256_bytes(payload.encode("utf-8"))


def resolve_model_revision_and_weights(model_id: str = MODEL_ID, *,
                                       cache_dir=None,
                                       revision: str = "main"):
    """Resolve HF commit hash and sha256 of the downloaded weight file(s)."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    info = api.model_info(model_id, revision=revision)
    sha = getattr(info, "sha", None)
    if not sha:
        raise FeatureError("hf_revision_missing", {})
    rev = str(sha)
    files = api.list_repo_files(model_id, revision=rev)
    weight_names = sorted(
        f for f in files
        if f.lower().endswith((".safetensors", ".bin", ".pt", ".pth")))
    safetensors = [f for f in weight_names
                   if f.lower().endswith(".safetensors")]
    chosen = safetensors if safetensors else weight_names
    if not chosen:
        raise FeatureError("weight_file_missing", {"n_repo_files": len(files)})
    weight_files = []
    for name in chosen:
        path = hf_hub_download(repo_id=model_id, filename=name,
                               revision=rev, cache_dir=cache_dir)
        weight_files.append({"name": name,
                             "bytes": int(os.path.getsize(path)),
                             "sha256": sha256_file(path)})
    return rev, weight_files, combine_weight_sha(weight_files)


def load_dinov2_processor(model_id: str = MODEL_ID, revision=None,
                          cache_dir=None):
    from transformers import AutoImageProcessor
    return AutoImageProcessor.from_pretrained(
        model_id, revision=revision, cache_dir=cache_dir)


def load_dinov2_model(model_id: str = MODEL_ID, revision=None,
                      cache_dir=None):
    from transformers import Dinov2Model
    model = Dinov2Model.from_pretrained(
        model_id, revision=revision, cache_dir=cache_dir)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def make_dinov2_encode_fn(model, processor, device):
    """Dinov2Model CLS pooled embedding (pooler_output, 768-d)."""
    import torch

    def _encode(pil_images):
        inputs = processor(images=pil_images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        with torch.no_grad():
            outputs = model(pixel_values=pixel_values)
            emb = outputs.pooler_output
        if emb is None:
            raise FeatureError("pooler_output_missing", {})
        return emb.detach().to(torch.float32).cpu().numpy()

    return _encode


# --------------------------------------------------------------------------- #
# features_dinov2ref.npz writer, aggregate-only check, manifest
# --------------------------------------------------------------------------- #
FEATURE_NPZ_MEMBERS = [
    "embed", "n_done", "n_failed", "dim", "n_images", "model_id",
    "hf_revision", "weight_file", "weight_sha256", "pooling", "row_order",
    "preprocessing", "library_versions", "gpu_type", "banner", "stamp", "task",
]


def write_feature_npz(path, embed, *, n_done: int, n_failed: int,
                      model_id: str, hf_revision: str, weight_file: str,
                      weight_sha256: str, preprocessing: dict,
                      library_versions_dict: dict, gpu_type: str):
    """Write features_dinov2ref.npz atomically (embed float32 rows x 768 + meta)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(embed, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != EMBED_DIM:
        raise FeatureError("feature_npz_shape", {"shape": list(arr.shape)})
    if not np.isfinite(arr).all():
        raise FeatureError("feature_npz_nonfinite", {})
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
            hf_revision=np.array(str(hf_revision)),
            weight_file=np.array(str(weight_file)),
            weight_sha256=np.array(str(weight_sha256)),
            pooling=np.array(POOLING),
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
    problems = []

    def walk(node, where):
        if isinstance(node, dict):
            for k, v in node.items():
                ks = str(k)
                if ks in FORBIDDEN_KEYS:
                    problems.append("%s.%s" % (where, ks))
                walk(v, "%s.%s" % (where, ks))
        elif isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                walk(v, "%s[%d]" % (where, i))
        elif isinstance(node, np.ndarray):
            problems.append("%s:ndarray" % where)

    walk(obj, path)
    return problems


def base_manifest(kernel_slug=None) -> dict:
    return {
        "task": TASK_ID,
        "protocol_banner": PROTOCOL_BANNER,
        "banner": BANNER,
        "stamp": STAMP,
        "status": "INIT",
        "platform": "Kaggle GPU",
        "accelerator": "GPU",
        "kernel_slug": (str(kernel_slug) if kernel_slug is not None else None),
        "kernel_version": None,
        "labels_read": False,
        "columns_read": [IMG_ID_COLUMN],
        "row_order": ROW_ORDER_DESC,
    }


def required_manifest_fields() -> list:
    return [
        "task", "protocol_banner", "banner", "stamp", "status", "platform",
        "accelerator", "kernel_slug", "kernel_version", "labels_read",
        "columns_read", "row_order", "metadata_sha256", "metadata_bytes",
        "n_images", "n_metadata_rows", "n_unjoined",
        "n_metadata_without_image", "n_duplicate_image_keys", "model_id",
        "model_licence", "hf_revision", "weight_file", "weight_sha256",
        "weight_files", "dim", "pooling", "n_done", "n_failed",
        "embed_shape", "embed_dtype", "finite", "feature_file",
        "feature_npz_members", "preprocessing", "library_versions",
        "gpu_type", "device", "device_count", "batch_size",
        "synthetic_resume_proof", "timing", "dataset",
        "aggregate_only_assertion",
    ]


# --------------------------------------------------------------------------- #
# Private Kaggle dataset publish (proven exp2 publish path)
# --------------------------------------------------------------------------- #
def _default_kaggle_runner(args, timeout=240):
    try:
        p = subprocess.run(["kaggle"] + list(args), capture_output=True,
                           text=True, timeout=int(timeout))
        return {"returncode": int(p.returncode),
                "stdout": (p.stdout or "")[-4000:],
                "stderr": (p.stderr or "")[-4000:]}
    except FileNotFoundError as exc:
        return {"returncode": 127, "stdout": "", "stderr": str(exc)}
    except Exception as exc:
        return {"returncode": 1, "stdout": "", "stderr": str(exc)}


def feature_dataset_metadata(dataset_ref=FEATURE_DATASET_REF,
                             title=FEATURE_DATASET_TITLE) -> dict:
    return {
        "id": str(dataset_ref),
        "title": str(title),
        "subtitle": ("DINOv2-B/14 reference CLS embeddings for PAD-UFES-20 "
                     "(private, research only)"),
        "description": (
            "%s\n%s\n%s\np0-fix1-t1 facebook/dinov2-base reference "
            "preprocessing (HF AutoImageProcessor defaults) and CLS "
            "pooler_output embeddings (2298 x 768 float32; row order = "
            "metadata_csv_data_row_order) + aggregate manifest. Public "
            "PAD-UFES-20 only (CC BY 4.0); features stay on this private "
            "Kaggle dataset; no labels, no patient ids."
            % (PROTOCOL_BANNER, BANNER, STAMP)),
        "isPrivate": True,
        "licenses": [{"name": "CC-BY-4.0"}],
    }


def publish_feature_dataset(staging_dir, dataset_ref, title, source_files, *,
                            created=False, runner=None,
                            message="p0-fix1-t1 features_dinov2ref") -> dict:
    """Publish features_dinov2ref.npz + manifest to a NEW PRIVATE Kaggle dataset.

    Uses the kernel's ambient Kaggle credentials via the `kaggle` CLI only; no
    token is read, written, passed on argv or logged here (proven exp2 path).
    """
    d = os.path.abspath(staging_dir)
    os.makedirs(d, exist_ok=True)
    meta = feature_dataset_metadata(dataset_ref, title)
    if meta.get("isPrivate") is not True:
        raise FeatureError("dataset_metadata_not_private", {})
    write_json_atomic(os.path.join(d, "dataset-metadata.json"), meta)
    staged = []
    for src in source_files:
        if os.path.isfile(src):
            dst = os.path.join(d, os.path.basename(src))
            with open(src, "rb") as fh:
                blob = fh.read()
            tmp = dst + ".tmp"
            with open(tmp, "wb") as fh:
                fh.write(blob)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, dst)
            staged.append(os.path.basename(dst))
    runner = runner or _default_kaggle_runner

    def _one(action):
        if action == "create":
            args = ["datasets", "create", "-p", d, "--dir-mode", "zip", "-q"]
        else:
            args = ["datasets", "version", "-p", d, "-m", str(message)[:100],
                    "--dir-mode", "zip", "-q"]
        res = runner(args)
        rc = int(res.get("returncode", res.get("rc", 1)))
        text = (str(res.get("stdout", "")) + "\n" + str(res.get("stderr", "")))
        low = text.lower()
        ok = (rc == 0 and "error" not in low
              and ("is being created" in low or "successfully" in low
                   or "check progress" in low or "dataset version" in low
                   or "starting to create" in low))
        m = re.search(r"version\s+(\d+)", low)
        version = int(m.group(1)) if m else (1 if action == "create"
                                             and ok else None)
        return {"action": action, "returncode": rc, "ok": bool(ok),
                "version": version,
                "stdout_tail": _redact(str(res.get("stdout", ""))[-600:]),
                "stderr_tail": _redact(str(res.get("stderr", ""))[-600:])}

    out = _one("version" if created else "create")
    if not out["ok"] and out["action"] == "create" and (
            "already in use" in (out["stdout_tail"] + out["stderr_tail"]).lower()
            or "exists" in (out["stdout_tail"] + out["stderr_tail"]).lower()):
        out = _one("version")
    out.update({"dataset_ref": str(dataset_ref), "staged_files": staged,
                "ts_utc": _utcnow(), "private_metadata": True,
                "created": bool(out["action"] == "create" and out["ok"])})
    return out


# --------------------------------------------------------------------------- #
# Kernel-side driver (emitted main.py boots the payload and calls this)
# --------------------------------------------------------------------------- #
def run_kernel(input_root=None, out_dir=None, mirror_override=None, *,
               kernel_slug=None, allow_local=False, hf_cache_dir=None,
               runner=None) -> int:
    t0 = time.time()
    started_utc = _utcnow()
    kernel_slug = (kernel_slug or os.environ.get("F1T1_KERNEL_SLUG")
                   or KERNEL_SLUG or "unknown")
    out_dir = out_dir or os.environ.get("F1T1_OUT_DIR", "/kaggle/working/out")
    input_root = input_root or os.environ.get("F1T1_INPUT_ROOT", "/kaggle/input")
    mirror_override = mirror_override or os.environ.get("F1T1_MIRROR_DIR")
    work_dir = os.environ.get("F1T1_WORK_DIR") or tempfile.mkdtemp(
        prefix="p0f1_work_")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)
    manifest = base_manifest(kernel_slug=kernel_slug)
    manifest["wall_cap_s"] = float(WALL_CAP_S)
    manifest["batch_size"] = BATCH_SIZE
    events = []
    progress_path = os.path.join(out_dir, "progress.jsonl")

    def log(event, **kw):
        rec = {"event": event, "ts": _utcnow(), "task": TASK_ID,
               "banner": BANNER}
        rec.update(kw)
        line = json.dumps(rec, sort_keys=True, default=str)
        events.append(line)
        print(line, flush=True)

    def _write_events():
        try:
            tmp = os.path.join(out_dir, "events.jsonl.tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                for line in events:
                    fh.write(line + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, os.path.join(out_dir, "events.jsonl"))
        except OSError:
            pass

    def progress(event, **kw):
        log(event, **kw)
        try:
            with open(progress_path, "a", encoding="utf-8") as fh:
                rec = {"event": event, "ts": _utcnow(), "task": TASK_ID}
                rec.update(kw)
                fh.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
                fh.flush()
        except OSError:
            pass

    def _finish_error(code, detail, rc):
        manifest["status"] = str(code)
        manifest["error"] = {"code": _redact(str(code)),
                             "detail": detail}
        if "n_images" not in manifest:
            manifest["n_images"] = None
        if isinstance(detail, dict):
            manifest.setdefault("n_done", int(detail.get("n_done", 0)))
            manifest.setdefault("n_failed", int(detail.get("n_failed", 0)))
        manifest.setdefault("n_done", 0)
        manifest.setdefault("n_failed", 0)
        manifest["finished_utc"] = _utcnow()
        elapsed = round(time.time() - t0, 3)
        manifest["timing"] = {
            "started_utc": started_utc,
            "finished_utc": manifest["finished_utc"],
            "elapsed_s": elapsed,
            "wall_cap_s": float(WALL_CAP_S),
            "wall_over_cap": bool(elapsed > WALL_CAP_S),
        }
        try:
            probs = aggregate_only_problems(manifest)
            manifest["aggregate_only_assertion"] = (
                "passed" if not probs else "FAILED")
            write_json_atomic(os.path.join(out_dir, OUT_MANIFEST_NAME),
                              manifest)
        except OSError:
            pass
        log("error", code=_redact(str(code)), detail=detail,
            elapsed_s=elapsed)
        _write_events()
        return rc

    try:
        if (not allow_local
                and not os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
                and not os.path.isdir(str(input_root))
                and not mirror_override):
            raise FeatureError("vm_required", {})
        log("kernel_start", kernel_slug=kernel_slug, wall_cap_s=WALL_CAP_S)
        # 1. Prove atomic per-batch resume by force-kill/restart on synthetic.
        proof_dir = os.path.join(work_dir, "resume_proof")
        rp = synthetic_resume_proof(proof_dir)
        manifest["synthetic_resume_proof"] = rp
        log("resume_proof", ok=rp["ok"], kill_rc=rp["kill_rc"],
            resumed_batches_skipped=rp["resumed_batches_skipped"],
            exact_match=rp["exact_match"])
        if not rp["ok"]:
            raise FeatureError("resume_proof_failed",
                               {"ok": rp["ok"], "detail": rp.get("detail")})
        # 2. Mirror + metadata img_id order + 1:1 join.
        tree = find_mirror_tree(input_root, mirror_override)
        raw_meta = Path(tree["metadata_path"]).read_bytes()
        parsed = parse_metadata_img_id_order(raw_meta)
        counts, ordered_paths = join_images_in_row_order(
            parsed["keys"], tree["image_paths"], expected_n=EXPECTED_N_IMAGES)
        manifest.update({
            "metadata_sha256": parsed["metadata_sha256"],
            "metadata_bytes": parsed["metadata_bytes"],
            "columns_read": parsed["columns_read"],
            "labels_read": bool(parsed["labels_read"]),
            "n_images": counts["n_images"],
            "n_metadata_rows": counts["n_metadata_rows"],
            "n_unjoined": counts["n_unjoined"],
            "n_metadata_without_image": counts["n_metadata_without_image"],
            "n_duplicate_image_keys": counts["n_duplicate_image_keys"],
            "n_images_unique_keys": counts["n_images_unique_keys"],
        })
        log("join_ok", n_images=counts["n_images"],
            n_unjoined=counts["n_unjoined"],
            n_metadata_rows=counts["n_metadata_rows"],
            labels_read=False)
        # 3. Dependencies + model (revision, weight file + sha256, preprocessing).
        pip_installed = ensure_dependencies()
        for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            os.environ.pop(k, None)
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        import torch
        torch.manual_seed(TORCH_SEED)
        cache_dir = (hf_cache_dir or os.environ.get("F1T1_HF_CACHE")
                     or os.path.join(work_dir, "hf_cache"))
        rev, weight_files, weight_sha = resolve_model_revision_and_weights(
            MODEL_ID, cache_dir=cache_dir)
        weight_file = (str(weight_files[0]["name"]) if len(weight_files) == 1
                       else "+".join(w["name"] for w in weight_files))
        processor = load_dinov2_processor(MODEL_ID, rev, cache_dir)
        preprocessing = capture_preprocessing(processor)
        model = load_dinov2_model(MODEL_ID, rev, cache_dir)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        gpu_type = (torch.cuda.get_device_name(0) if device == "cuda"
                    else "CPU")
        device_count = (int(torch.cuda.device_count())
                        if device == "cuda" else 0)
        manifest.update({
            "model_id": MODEL_ID,
            "model_licence": MODEL_LICENCE,
            "hf_revision": rev,
            "weight_file": weight_file,
            "weight_files": weight_files,
            "weight_sha256": weight_sha,
            "hf_download_mode": "anonymous (HF_HUB_DISABLE_IMPLICIT_TOKEN=1)",
            "hf_token_env_present": False,
            "preprocessing": preprocessing,
            "preprocessing_checks": preprocessing_checks(preprocessing),
            "dim": EMBED_DIM,
            "pooling": POOLING,
            "embedding_note": POOLING_NOTE,
            "row_order_note": ROW_ORDER_NOTE,
            "library_versions": library_versions(),
            "pip_installed": bool(pip_installed),
            "gpu_type": str(gpu_type),
            "device": str(device),
            "device_count": int(device_count),
            "torch_manual_seed": int(TORCH_SEED),
            "eval_mode": True,
            "no_grad": True,
        })
        setup_s = round(time.time() - t0, 3)
        log("model_loaded", hf_revision=rev, weight_file=weight_file,
            weight_files=[w["name"] for w in weight_files],
            device=device, gpu_type=gpu_type, device_count=device_count,
            setup_s=setup_s)
        # 4. Resumable per-batch encoding.
        encode_fn = make_dinov2_encode_fn(model, processor, device)
        state_dir = os.path.join(work_dir, "state")
        res = encode_images_resumable(
            ordered_paths, state_dir, encode_fn, load_fn=load_rgb_image,
            dim=EMBED_DIM, batch_size=BATCH_SIZE, t_kernel_start=t0,
            wall_cap_s=WALL_CAP_S,
            deadline_ts=t0 + WALL_CAP_S - PUBLISH_RESERVE_S,
            reserve_s=PUBLISH_RESERVE_S, progress=progress)
        embed = res.pop("embed")
        if res["n_failed"] != 0:
            raise FeatureError("images_failed",
                               {"n_failed": res["n_failed"],
                                "n_done": res["n_done"]})
        if embed.shape != (EXPECTED_N_IMAGES, EMBED_DIM):
            raise FeatureError("embed_final_shape",
                               {"shape": list(embed.shape)})
        if not np.isfinite(embed).all():
            raise FeatureError("embed_final_nonfinite", {})
        if res["n_done"] != EXPECTED_N_IMAGES:
            raise FeatureError("embed_final_count",
                               {"n_done": res["n_done"]})
        manifest.update({
            "n_done": int(res["n_done"]),
            "n_failed": int(res["n_failed"]),
            "embed_shape": list(embed.shape),
            "embed_dtype": "float32",
            "finite": True,
            "batches": {
                "n_batches_total": res["n_batches_total"],
                "n_batches_skipped": res["n_batches_skipped"],
                "n_batches_computed": res["n_batches_computed"],
                "n_corrupt_checkpoints": res["n_corrupt_checkpoints"],
                "mean_batch_s": res["mean_batch_s"],
                "max_batch_s": res["max_batch_s"],
            },
            "projection": res["projection"],
            "encode_s": res["encode_s"],
        })
        # 5. Write features_dinov2ref.npz (features stay on VM / private dataset).
        npz_path = os.path.join(work_dir, FEATURE_NPZ_NAME)
        feat = write_feature_npz(
            npz_path, embed, n_done=res["n_done"], n_failed=res["n_failed"],
            model_id=MODEL_ID, hf_revision=rev, weight_file=weight_file,
            weight_sha256=weight_sha, preprocessing=preprocessing,
            library_versions_dict=manifest["library_versions"],
            gpu_type=str(gpu_type))
        with np.load(npz_path, allow_pickle=False) as z:
            members = sorted(z.files)
            re_embed = z["embed"]
            if (re_embed.shape != (EXPECTED_N_IMAGES, EMBED_DIM)
                    or re_embed.dtype != np.float32
                    or not np.isfinite(re_embed).all()):
                raise FeatureError("feature_npz_reload_check_failed", {
                    "shape": list(re_embed.shape),
                    "dtype": str(re_embed.dtype)})
        manifest.update({
            "feature_file": feat,
            "feature_npz_members": members,
            "feature_reload_ok": True,
        })
        log("feature_npz_written", name=feat["name"], bytes=feat["bytes"],
            sha256=feat["sha256"], shape=list(embed.shape))
        # 6. Publish features_dinov2ref.npz + manifest to NEW private dataset.
        staging = tempfile.mkdtemp(prefix="p0f1_publish_", dir=work_dir)
        staged_manifest = json.dumps(manifest, indent=2, sort_keys=True,
                                     default=str) + "\n"
        staged_manifest_path = os.path.join(staging, FEATURE_MANIFEST_NAME)
        with open(staged_manifest_path, "w", encoding="utf-8") as fh:
            fh.write(staged_manifest)
            fh.flush()
            os.fsync(fh.fileno())
        t_pub = time.time()
        receipt = publish_feature_dataset(
            staging, FEATURE_DATASET_REF, FEATURE_DATASET_TITLE,
            [npz_path, staged_manifest_path], created=False, runner=runner)
        publish_s = round(time.time() - t_pub, 3)
        manifest["dataset"] = {
            "slug": FEATURE_DATASET_REF,
            "private_metadata": True,
            "created": bool(receipt.get("created")),
            "version": receipt.get("version"),
            "publish": receipt,
            "verified_private": None,
            "publish_s": publish_s,
        }
        log("dataset_publish", action=receipt.get("action"),
            ok=receipt.get("ok"), returncode=receipt.get("returncode"),
            version=receipt.get("version"), publish_s=publish_s)
        if not receipt.get("ok"):
            raise FeatureError("dataset_publish_failed", {
                "action": receipt.get("action"),
                "returncode": receipt.get("returncode")})
        manifest["status"] = "COMPLETE"
        manifest["finished_utc"] = _utcnow()
        elapsed = round(time.time() - t0, 3)
        manifest["timing"] = {
            "started_utc": started_utc,
            "finished_utc": manifest["finished_utc"],
            "setup_s": setup_s,
            "encode_s": res["encode_s"],
            "publish_s": publish_s,
            "elapsed_s": elapsed,
            "wall_cap_s": float(WALL_CAP_S),
            "wall_over_cap": bool(elapsed > WALL_CAP_S),
        }
        probs = aggregate_only_problems(manifest)
        if probs:
            raise FeatureError("manifest_not_aggregate_only",
                               {"n": len(probs), "sample": probs[:5]})
        manifest["aggregate_only_assertion"] = "passed"
        sha = write_json_atomic(os.path.join(out_dir, OUT_MANIFEST_NAME),
                                manifest)
        log("manifest_written", path=OUT_MANIFEST_NAME, sha256=sha,
            elapsed_s=elapsed,
            wall_over_cap=manifest["timing"]["wall_over_cap"])
        _write_events()
        return 0
    except FeatureError as exc:
        rc = 2 if exc.code in ("wall_cap_reached", "projected_over_cap") else 1
        return _finish_error(exc.code, exc.detail, rc)
    except Exception as exc:  # noqa: BLE001
        return _finish_error(type(exc).__name__,
                             {"message": _redact(str(exc))[:300]}, 1)


# --------------------------------------------------------------------------- #
# Kernel template (--emit / --dry-run) + payload round-trip
# --------------------------------------------------------------------------- #
MAIN_TEMPLATE = '''#!/usr/bin/env python3
"""p0-fix1-t1: DINOv2-B/14 reference features for 2,298 PAD-UFES-20 images.

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Private Kaggle GPU script kernel (enable_gpu true, enable_internet true,
is_private true). Boots a sha256-pinned, zlib+base64 embedded payload of
scripts/paper0/rob/f1_t1_dinov2ref_features.py, reads only the img_id column of
metadata.csv from the mirror dataset, encodes all 2,298 images with
facebook/dinov2-base (HF AutoImageProcessor defaults; Dinov2Model.pooler_output
CLS pooling, 768-d), checkpoints per batch (atomic, resumable), writes
features_dinov2ref.npz and publishes features_dinov2ref.npz + p0f1_manifest.json
to the new private Kaggle dataset p0author/p0-fix1-feat-dinov2ref. Only
the aggregate manifest p0f1_manifest.json is returned by the kernel.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import time
import zlib

BANNER = __BANNER__
STAMP = __STAMP__
TASK_ID = "p0-fix1-t1"
KERNEL_SLUG = __KERNEL_SLUG__
PAYLOAD = json.loads(__PAYLOAD_JSON__)
PAYLOAD_REL = "scripts/paper0/rob/f1_t1_dinov2ref_features.py"


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _redact(text):
    s = str(text)
    return re.sub(r"(hf_|KGAT_|sk-|ghp_)[A-Za-z0-9_\\-]{6,}", "<redacted>", s)


def _boot_payload():
    root = tempfile.mkdtemp(prefix="p0f1_payload_")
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
    root = None
    try:
        root = _boot_payload()
        mod_path = os.path.join(root, PAYLOAD_REL)
        spec = importlib.util.spec_from_file_location(
            "f1_t1_dinov2ref_features", mod_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if os.environ.get("F1T1_BOOT_SELFTEST") == "1":
            print(json.dumps({
                "boot": "ok",
                "payload_sha256": PAYLOAD[PAYLOAD_REL]["sha256"],
                "kernel_slug": KERNEL_SLUG,
                "ts_utc": _utc(),
            }, sort_keys=True), flush=True)
            return 0
        return int(mod.run_kernel(kernel_slug=KERNEL_SLUG))
    except Exception as exc:
        print(json.dumps({
            "event": "template_error",
            "error_type": type(exc).__name__,
            "message": _redact(str(exc))[:300],
            "ts_utc": _utc(),
        }, sort_keys=True), flush=True)
        return 1
    finally:
        if root:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
'''


def kernel_metadata(slug: str = KERNEL_SLUG_DEFAULT) -> dict:
    slug = str(slug)
    return {
        "id": "%s/%s" % (KAGGLE_USER, slug),
        "title": slug,
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "session_timeout_seconds": KERNEL_TIMEOUT_S,
        "dataset_sources": [MIRROR_DATASET_REF],
        "competition_sources": [],
        "kernel_sources": [],
    }


def _b64_zlib(blob: bytes) -> str:
    return base64.b64encode(zlib.compress(blob, 9)).decode("ascii")


def collect_payload() -> dict:
    src_path = MEDCV_ROOT / PAYLOAD_REL
    if not src_path.is_file():
        src_path = Path(__file__).resolve()
    blob = src_path.read_bytes()
    return {PAYLOAD_REL: {"sha256": sha256_bytes(blob), "bytes": len(blob),
                          "b64": _b64_zlib(blob)}}


def build_kernel_source(payload: dict, slug: str) -> str:
    payload_json = json.dumps(payload, sort_keys=True)
    text = MAIN_TEMPLATE
    text = text.replace("__BANNER__", repr(BANNER))
    text = text.replace("__STAMP__", repr(STAMP))
    text = text.replace("__KERNEL_SLUG__", repr(str(slug)))
    text = text.replace("__PAYLOAD_JSON__", repr(payload_json))
    compile(text, "main.py", "exec")
    return text


def emit_kernel(emit_dir=None, slug: str = None) -> dict:
    slug = str(slug or KERNEL_SLUG_DEFAULT)
    out = Path(emit_dir) if emit_dir else DEFAULT_RUN_DIR / "kernel"
    out.mkdir(parents=True, exist_ok=True)
    payload = collect_payload()
    src = build_kernel_source(payload, slug)
    main_path = out / "main.py"
    main_path.write_text(src, encoding="utf-8")
    meta = kernel_metadata(slug)
    meta_path = out / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    py_compile.compile(str(main_path), doraise=True)
    return {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "emit_dir": str(out),
        "slug": slug,
        "slug_note": SLUG_NOTE,
        "main_sha256": sha256_file(main_path),
        "main_bytes": int(main_path.stat().st_size),
        "metadata_sha256": sha256_file(meta_path),
        "compile_ok": True,
        "payload_pins": {rel: {"sha256": m["sha256"], "bytes": m["bytes"]}
                         for rel, m in payload.items()},
        "metadata": meta,
    }


def payload_roundtrip_check(main_path) -> dict:
    text = Path(main_path).read_text(encoding="utf-8")
    m = re.search(r"PAYLOAD = json\.loads\((.*)\)\n", text)
    if not m:
        return {"ok": False, "reason": "payload_not_found"}
    payload = json.loads(ast.literal_eval(m.group(1)))
    ok = True
    details = {}
    for rel, meta in payload.items():
        blob = zlib.decompress(base64.b64decode(meta["b64"]))
        got = sha256_bytes(blob)
        src_path = MEDCV_ROOT / rel
        src_sha = sha256_file(src_path) if src_path.is_file() else None
        good = (got == meta["sha256"] == src_sha)
        ok = ok and good
        details[rel] = {"ok": good, "bytes": len(blob), "sha256": got,
                        "source_sha256": src_sha}
    return {"ok": bool(ok), "files": details}


def boot_selftest(main_path, *, timeout_s: float = 60.0) -> dict:
    env = dict(os.environ)
    env["F1T1_BOOT_SELFTEST"] = "1"
    try:
        p = subprocess.run([sys.executable, str(main_path)],
                           capture_output=True, text=True,
                           timeout=float(timeout_s), env=env)
    except Exception as exc:
        return {"ok": False, "reason": type(exc).__name__}
    out = (p.stdout or "").strip().splitlines()
    parsed = {}
    if out:
        try:
            parsed = json.loads(out[-1])
        except Exception:
            parsed = {}
    ok = (int(p.returncode) == 0 and parsed.get("boot") == "ok")
    return {"ok": bool(ok), "returncode": int(p.returncode),
            "payload_sha256": parsed.get("payload_sha256"),
            "kernel_slug": parsed.get("kernel_slug")}


def token_shape_scan_texts(texts: dict, allowlist=None) -> dict:
    hits = []
    allowed = []
    allow = {str(x) for x in (allowlist or [])}
    n_checked = 0
    for name, text in texts.items():
        n_checked += 1
        for pat_name, pat in TOKEN_PATTERNS.items():
            for m in pat.finditer(text):
                span = m.group(0)
                if pat_name == "hex40" and span in allow:
                    allowed.append({"file": str(name), "pattern": pat_name,
                                    "span_len": len(span)})
                    continue
                hits.append({"file": str(name), "pattern": pat_name,
                             "span_len": len(span)})
    return {
        "files_scanned": n_checked,
        "credential_hits": len(hits),
        "hits": hits[:20],
        "allowed_public_pin_hits": len(allowed),
        "allowed_public_pin_count": len(allow),
        "token_files_opened": False,
    }


def token_shape_scan_paths(paths, allowlist=None) -> dict:
    texts = {}
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if (f.is_file() and f.suffix in (
                        ".py", ".json", ".md", ".txt", ".log", ".jsonl")
                        and f.name != "token_scan.json"):
                    try:
                        texts[str(f)] = f.read_text(
                            encoding="utf-8", errors="replace")
                    except OSError:
                        pass
        elif p.is_file():
            if p.name != "token_scan.json":
                try:
                    texts[str(p)] = p.read_text(encoding="utf-8",
                                                errors="replace")
                except OSError:
                    pass
    return token_shape_scan_texts(texts, allowlist=allowlist)


def finalize_manifest(pulled: dict, *, kernel_slug=None, kernel_version=None,
                      dataset_verified_private=None,
                      dataset_verified_utc=None) -> dict:
    out = json.loads(json.dumps(pulled))
    if kernel_slug is not None:
        out["kernel_slug"] = str(kernel_slug)
    if kernel_version is not None:
        out["kernel_version"] = int(kernel_version)
    if dataset_verified_private is not None:
        ds = out.get("dataset")
        if not isinstance(ds, dict):
            ds = {"slug": FEATURE_DATASET_REF}
        ds["verified_private"] = bool(dataset_verified_private)
        ds["verified_utc"] = (dataset_verified_utc
                              if dataset_verified_utc is not None
                              else _utcnow())
        out["dataset"] = ds
    return out


def dry_run(out_root=None, slug: str = KERNEL_SLUG_DEFAULT) -> dict:
    out_root = Path(out_root) if out_root else DEFAULT_RUN_DIR
    out_root.mkdir(parents=True, exist_ok=True)
    kdir = out_root / "kernel"
    rec = emit_kernel(kdir, slug=slug)
    py_compile.compile(str(kdir / "main.py"), doraise=True)
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    rt = payload_roundtrip_check(kdir / "main.py")
    boot = boot_selftest(kdir / "main.py")
    scan = token_shape_scan_paths([
        kdir,
        MEDCV_ROOT / PAYLOAD_REL,
        HERE / TEST_FILE_NAME,
        out_root,
    ])
    checks = {
        "compiles": True,
        "id": meta.get("id"),
        "title": meta.get("title"),
        "is_private": meta.get("is_private") is True,
        "enable_gpu": meta.get("enable_gpu"),
        "enable_tpu": meta.get("enable_tpu"),
        "enable_internet": meta.get("enable_internet"),
        "kernel_type": meta.get("kernel_type"),
        "language": meta.get("language"),
        "dataset_sources": meta.get("dataset_sources"),
        "kernel_sources": meta.get("kernel_sources"),
        "competition_sources": meta.get("competition_sources"),
        "session_timeout_seconds": meta.get("session_timeout_seconds"),
        "payload_roundtrip": rt,
        "boot_selftest": boot,
        "token_scan": scan,
        "metadata": meta,
    }
    ok = (
        checks["compiles"]
        and checks["is_private"]
        and checks["enable_gpu"] is True
        and checks["enable_tpu"] is False
        and checks["enable_internet"] is True
        and checks["kernel_type"] == "script"
        and checks["language"] == "python"
        and checks["id"] == "%s/%s" % (KAGGLE_USER, slug)
        and checks["title"] == slug
        and checks["dataset_sources"] == [MIRROR_DATASET_REF]
        and checks["kernel_sources"] == []
        and checks["competition_sources"] == []
        and int(checks["session_timeout_seconds"]) == KERNEL_TIMEOUT_S
        and rt.get("ok")
        and boot.get("ok")
        and scan.get("credential_hits") == 0
    )
    checks["ok"] = bool(ok)
    record = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "dry_run": True,
        "slug": slug,
        "slug_note": SLUG_NOTE,
        "wall_cap_s": float(WALL_CAP_S),
        "kernel": rec,
        "checks": checks,
    }
    write_json_atomic(out_root / "build_record.json", record)
    return record


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="p0-fix1-t1 DINOv2-B/14 reference features")
    ap.add_argument("--dry-run", action="store_true",
                    help="emit kernel, compile, payload round-trip, metadata "
                         "and token checks")
    ap.add_argument("--emit", action="store_true",
                    help="write the standalone private Kaggle GPU kernel")
    ap.add_argument("--out", default=None,
                    help="run dir root for --emit/--dry-run (default "
                         "runs/paper0/fix1-t1)")
    ap.add_argument("--slug", default=KERNEL_SLUG_DEFAULT)
    ap.add_argument("--finalize", action="store_true",
                    help="fill kernel slug/version and dataset privacy into "
                         "a pulled manifest")
    ap.add_argument("--pulled", default=None)
    ap.add_argument("--kernel-slug", default=KERNEL_SLUG_DEFAULT)
    ap.add_argument("--kernel-version", type=int, default=None)
    ap.add_argument("--dataset-verified-private",
                    choices=["true", "false"], default=None)
    ap.add_argument("--dataset-verified-utc", default=None)
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--scan-paths", nargs="*", default=[])
    ap.add_argument("--scan-out", default=None)
    ap.add_argument("--allow-hex40", nargs="*", default=[])
    ap.add_argument("--resume-proof-child", default=None,
                    help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.resume_proof_child:
        return _resume_proof_child(args.resume_proof_child)
    if args.dry_run:
        rec = dry_run(args.out, slug=args.slug)
        print(json.dumps(rec, indent=2, sort_keys=True, default=str))
        return 0 if rec["checks"]["ok"] else 1
    if args.emit:
        out_root = Path(args.out) if args.out else DEFAULT_RUN_DIR
        out_root.mkdir(parents=True, exist_ok=True)
        rec = emit_kernel(out_root / "kernel", slug=args.slug)
        write_json_atomic(out_root / "build_record.json", {
            "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
            "dry_run": False, "slug": rec["slug"], "slug_note": SLUG_NOTE,
            "kernel": rec,
        })
        print(json.dumps({"ok": True, "emit_dir": rec["emit_dir"],
                          "main_sha256": rec["main_sha256"],
                          "metadata_sha256": rec["metadata_sha256"],
                          "payload_pins": rec["payload_pins"]},
                         sort_keys=True))
        return 0
    if args.finalize:
        if not args.pulled or not args.out:
            raise SystemExit("--finalize requires --pulled and --out")
        pulled = json.loads(Path(args.pulled).read_text(encoding="utf-8"))
        out = finalize_manifest(
            pulled, kernel_slug=args.kernel_slug,
            kernel_version=args.kernel_version,
            dataset_verified_private=(
                None if args.dataset_verified_private is None
                else args.dataset_verified_private == "true"),
            dataset_verified_utc=args.dataset_verified_utc)
        sha = write_json_atomic(args.out, out)
        print(json.dumps({
            "ok": True, "out": str(args.out), "sha256": sha,
            "pulled_sha256": sha256_file(args.pulled),
            "kernel_slug": out.get("kernel_slug"),
            "kernel_version": out.get("kernel_version"),
            "dataset": out.get("dataset"),
        }, sort_keys=True, default=str))
        return 0
    if args.token_scan:
        scan = token_shape_scan_paths(args.scan_paths,
                                      allowlist=args.allow_hex40)
        out_path = args.scan_out or str(DEFAULT_RUN_DIR / "token_scan.json")
        write_json_atomic(out_path, scan)
        print(json.dumps(scan, sort_keys=True))
        return 0 if scan["credential_hits"] == 0 else 1
    return run_kernel()


if __name__ == "__main__":
    raise SystemExit(main())
