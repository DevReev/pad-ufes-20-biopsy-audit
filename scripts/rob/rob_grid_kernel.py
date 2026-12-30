#!/usr/bin/env python3
"""rob_grid_kernel.py -- Paper 0 robustness grid kernel emitter, VM driver and Mac CLI.

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Generic private Kaggle CPU script kernel for the 22-config robustness shard
(11 salts x 2 poolings) of one backbone. The emitted main.py boots a
sha256-pinned payload (b64+zlib) of rob_engine.py and rob_grid_kernel.py,
verifies the mounted metadata.csv and feature file pins, runs the configs
with an in-kernel wall deadline, writes one atomic aggregate-only JSON per
config plus events/progress JSONL, a completion manifest, fail-closed error
JSON, and private per-patient scores only under /kaggle/working/private_scores.

Commands (Mac, from medcv/):
    python rob_grid_kernel.py --dry-run --backbone-config cfg.json --out DIR \
        --kernel-slug <slug> [--synthetic]
    python rob_grid_kernel.py --emit --backbone-config cfg.json --out DIR \
        --kernel-slug <slug>
    python rob_grid_kernel.py --finalize --pulled DIR --out DIR \
        --kernel-slug <slug> --kernel-version N
    python rob_grid_kernel.py --token-scan --paths <paths...> --out FILE

The real-data --emit / --dry-run (without --synthetic) require
paper0/FREEZE.txt with a recorded sha256 equal to sha256(paper0/PROTOCOL.md
read at run time); otherwise the CLI exits non-zero and emits no kernel.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import ast
import base64
import glob
import hashlib
import json
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import rob_engine as E  # noqa: E402

BANNER = E.BANNER
STAMP = E.STAMP
TASK_ID = "p0-rob-t4"
USER = "p0author"
MIRROR_DATASET_REF = USER + "/wed4-b3-pad20-mirror"
DEFAULT_FEATURE_KERNEL_REF = USER + "/wed4-b3-eval"
DEFAULT_SESSION_TIMEOUT_S = 2400
MAX_SESSION_TIMEOUT_S = 2700
DEFAULT_WALL_CAP_S = 2400.0
METADATA_BYTES = 316209
METADATA_SHA256 = (
    "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
)
PAYLOAD_FILES = ("rob_engine.py", "rob_grid_kernel.py")

TOKEN_PATTERNS = {
    "hf_prefix": re.compile(r"hf_[A-Za-z0-9]{16,}"),
    "kgat_prefix": re.compile(r"KGAT_[A-Za-z0-9_\-]{10,}"),
    "sk_prefix": re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    "ghp_prefix": re.compile(r"\bghp_[A-Za-z0-9]{16,}"),
    "pem_header": re.compile(r"-----BEGIN [A-Z ]+-----"),
    "bearer_header": re.compile(r"(?i)Bearer\s+[A-Za-z0-9\-_\.]{16,}"),
    "hex40": re.compile(r"\b[0-9a-fA-F]{40}\b"),
    "token_assignment_literal_only": re.compile(
        r"(?i)(?:KAGGLE_API_TOKEN|KAGGLE_KEY|KAGGLE_USER_SECRETS_TOKEN|"
        r"KAGGLE_API_V1_TOKEN|HF_TOKEN|WANDB_API_KEY)\s*=\s*[\"'](?!\$[\(\{])"
        r"([^\"']{8,})[\"']"),
}

HEX64_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])")


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _is_hex64(s) -> bool:
    return isinstance(s, str) and bool(HEX64_RE.fullmatch(s))


def _redact(text) -> str:
    s = str(text)
    return re.sub(r"(hf_|KGAT_|sk-|ghp_)[A-Za-z0-9_\-]{6,}", "<redacted>", s)


def _b64_zlib(blob: bytes) -> str:
    return base64.b64encode(zlib.compress(blob, 9)).decode("ascii")


# --------------------------------------------------------------------------- #
# Backbone config and grid enumeration
# --------------------------------------------------------------------------- #
def dinov2_backbone_config() -> dict:
    return {
        "name": "dinov2",
        "dim": 768,
        "feature_key": "clean_embed",
        "feature_file_glob": [
            "wed4-b3-eval/features_checkpoint.npz",
            "*/features_checkpoint.npz",
            "*/*/features_checkpoint.npz",
        ],
        "dataset_sources": [MIRROR_DATASET_REF],
        "kernel_sources": [DEFAULT_FEATURE_KERNEL_REF],
        "file_bytes": 13274198,
        "file_sha256": (
            "cc043d78eb651729090de63e52a1074d996620fa513e1035838f6d1ee215383c"
        ),
        "array_sha256": None,
        "expected_shape": [E.N_IMAGES, 768],
        "n_done_key": "n_done",
        "session_timeout_seconds": DEFAULT_SESSION_TIMEOUT_S,
        "wall_cap_s": DEFAULT_WALL_CAP_S,
        "n_boot": E.N_BOOT,
        "seed": E.BOOT_SEED,
        "alpha": E.ALPHA,
    }


# Fix 5: fix1 backbone registry (names dinov2ref, clip, convnext, dinov2cx11).
FIX1_BACKBONES = ("dinov2ref", "clip", "convnext", "dinov2cx11")
FIX1_DINOV2REF_DATASET_REF = USER + "/p0-fix1-feat-dinov2ref"
FIX1_CLIP_DATASET_REF = USER + "/p0-rob-feat-clip"
FIX1_CONVNEXT_DATASET_REF = USER + "/p0-rob-feat-convnext"
FIX1_CLIP_SHA256 = (
    "2b21d9ba31dc6417a46cd3f2ca743a75518271a353dcd0af61c0148a28efd934")
FIX1_CONVNEXT_SHA256 = (
    "568c4839cd63d368ca7982a40c2fec7640c7c2e5b0be09c3672267a6c0114f09")
FIX1_CONVNEXT_BYTES = 9423586
FIX1_CX11_SHA256 = (
    "cc043d78eb651729090de63e52a1074d996620fa513e1035838f6d1ee215383c")
FIX1_CX11_BYTES = 13274198


def fix1_backbone_config(name, *, feature_sha256=None, file_bytes=None,
                         file_name=None, feature_key=None, salts=None,
                         poolings=None, n_boot=E.N_BOOT, protocol_boot_n=None,
                         per_config_bootstrap=False) -> dict:
    """Backbone config for a fix1 shard, keyed by name.

    `dinov2ref` needs `feature_sha256` (and optionally `file_bytes`) from the
    p0-fix1-t1 manifest; the other three carry their known pins. Defaults to
    22 configs (11 salts x 2 poolings), per_config_bootstrap=False (the
    per-config bootstrap is superseded by the protocol bootstrap).
    """
    name = str(name)
    if name not in FIX1_BACKBONES:
        raise E.EvalError("backbone_config_invalid",
                          {"field": "name", "reason": "unknown fix1 backbone",
                           "allowed": list(FIX1_BACKBONES)})
    common = {
        "salts": list(E.SALTS) if salts is None else salts,
        "poolings": list(E.POOLINGS) if poolings is None else poolings,
        "n_boot": int(n_boot),
        "per_config_bootstrap": bool(per_config_bootstrap),
        "seed": E.PROTOCOL_BOOT_SEED,
        "alpha": E.ALPHA,
        "protocol_boot_n": (E.PROTOCOL_BOOT_N if protocol_boot_n is None
                            else int(protocol_boot_n)),
    }
    if name == "dinov2ref":
        fn = file_name or "features_dinov2ref.npz"
        cfg = {
            "name": "dinov2ref", "dim": 768,
            "feature_key": feature_key or "embed",
            "feature_file_glob": [
                FIX1_DINOV2REF_DATASET_REF.split("/")[-1] + "/" + fn,
                "*/" + fn, "*/*/" + fn, "*/*/*/" + fn],
            "dataset_sources": [MIRROR_DATASET_REF,
                                FIX1_DINOV2REF_DATASET_REF],
            "kernel_sources": [],
            "file_sha256": feature_sha256,
            "file_bytes": file_bytes,
            "expected_shape": [E.N_IMAGES, 768],
        }
    elif name == "clip":
        fn = file_name or "features_clip.npz"
        cfg = {
            "name": "clip", "dim": 768,
            "feature_key": feature_key or "embed",
            "feature_file_glob": [
                "p0-rob-feat-clip/" + fn, "*/" + fn, "*/*/" + fn,
                "*/*/*/" + fn, "*/*/*/*/" + fn],
            "dataset_sources": [MIRROR_DATASET_REF, FIX1_CLIP_DATASET_REF],
            "kernel_sources": [],
            "file_sha256": feature_sha256 or FIX1_CLIP_SHA256,
            "file_bytes": file_bytes,
            "expected_shape": [E.N_IMAGES, 768],
        }
    elif name == "convnext":
        fn = file_name or "features_convnext.npz"
        cfg = {
            "name": "convnext", "dim": 1024,
            "feature_key": feature_key or "embed",
            "feature_file_glob": [
                "p0-rob-feat-convnext/" + fn, "*/" + fn, "*/*/" + fn],
            "dataset_sources": [MIRROR_DATASET_REF, FIX1_CONVNEXT_DATASET_REF],
            "kernel_sources": [],
            "file_sha256": feature_sha256 or FIX1_CONVNEXT_SHA256,
            "file_bytes": (FIX1_CONVNEXT_BYTES if file_bytes is None
                           else file_bytes),
            "expected_shape": [E.N_IMAGES, 1024],
        }
    else:  # dinov2cx11
        fn = file_name or "features_checkpoint.npz"
        cfg = {
            "name": "dinov2cx11", "dim": 768,
            "feature_key": feature_key or "clean_embed",
            "feature_file_glob": [
                "wed4-b3-eval/" + fn, "*/" + fn, "*/*/" + fn],
            "dataset_sources": [MIRROR_DATASET_REF],
            "kernel_sources": [DEFAULT_FEATURE_KERNEL_REF],
            "file_sha256": feature_sha256 or FIX1_CX11_SHA256,
            "file_bytes": (FIX1_CX11_BYTES if file_bytes is None
                           else file_bytes),
            "expected_shape": [E.N_IMAGES, 768],
            "n_done_key": "n_done",
        }
    cfg.update(common)
    return validate_backbone_config(cfg)


def _as_list(v, name):
    if isinstance(v, str):
        return [v]
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v]
    raise E.EvalError("backbone_config_invalid",
                      {"field": name, "reason": "must be a list"})


def validate_backbone_config(cfg) -> dict:
    if not isinstance(cfg, dict):
        raise E.EvalError("backbone_config_invalid", {"reason": "not a dict"})
    cfg = json.loads(json.dumps(cfg))
    required = ("name", "dim", "feature_key", "feature_file_glob",
                "dataset_sources", "kernel_sources")
    missing = [k for k in required if k not in cfg]
    if missing:
        raise E.EvalError("backbone_config_missing_keys", {"missing": missing})
    name = str(cfg["name"]).strip()
    if not name:
        raise E.EvalError("backbone_config_invalid", {"field": "name"})
    dim = int(cfg["dim"])
    if dim <= 0:
        raise E.EvalError("backbone_config_invalid", {"field": "dim"})
    cfg["name"] = name
    cfg["dim"] = dim
    cfg["feature_key"] = str(cfg["feature_key"])
    if not cfg["feature_key"]:
        raise E.EvalError("backbone_config_invalid",
                          {"field": "feature_key"})
    globs = _as_list(cfg["feature_file_glob"], "feature_file_glob")
    if not globs:
        raise E.EvalError("backbone_config_invalid",
                          {"field": "feature_file_glob"})
    cfg["feature_file_glob"] = globs
    ds = _as_list(cfg["dataset_sources"], "dataset_sources")
    ks = _as_list(cfg["kernel_sources"], "kernel_sources")
    if MIRROR_DATASET_REF not in ds:
        raise E.EvalError("backbone_config_invalid",
                          {"field": "dataset_sources",
                           "reason": "must include the metadata mirror"})
    cfg["dataset_sources"] = ds
    cfg["kernel_sources"] = ks
    timeout = int(cfg.get("session_timeout_seconds",
                          DEFAULT_SESSION_TIMEOUT_S))
    if timeout < 1 or timeout > MAX_SESSION_TIMEOUT_S:
        raise E.EvalError("backbone_config_invalid",
                          {"field": "session_timeout_seconds",
                           "reason": "must be 1..%d" % MAX_SESSION_TIMEOUT_S})
    cfg["session_timeout_seconds"] = timeout
    wall = float(cfg.get("wall_cap_s", min(DEFAULT_WALL_CAP_S, timeout)))
    if wall <= 0 or wall > float(timeout):
        raise E.EvalError("backbone_config_invalid",
                          {"field": "wall_cap_s",
                           "reason": "must be > 0 and <= session_timeout"})
    cfg["wall_cap_s"] = wall
    n_boot = int(cfg.get("n_boot", E.N_BOOT))
    if n_boot < 1:
        raise E.EvalError("backbone_config_invalid", {"field": "n_boot"})
    cfg["n_boot"] = n_boot
    cfg["per_config_bootstrap"] = bool(
        cfg.get("per_config_bootstrap", True))
    protocol_boot_n = int(cfg.get("protocol_boot_n", 0))
    if protocol_boot_n < 0:
        raise E.EvalError("backbone_config_invalid",
                          {"field": "protocol_boot_n"})
    cfg["protocol_boot_n"] = protocol_boot_n
    cfg["seed"] = int(cfg.get("seed", E.BOOT_SEED))
    alpha = float(cfg.get("alpha", E.ALPHA))
    if not (0.0 < alpha < 1.0):
        raise E.EvalError("backbone_config_invalid", {"field": "alpha"})
    cfg["alpha"] = alpha
    fs = cfg.get("file_sha256")
    if fs is not None:
        if not _is_hex64(str(fs).lower()):
            raise E.EvalError("backbone_config_invalid",
                              {"field": "file_sha256"})
        cfg["file_sha256"] = str(fs).lower()
    fb = cfg.get("file_bytes")
    if fb is not None:
        fb = int(fb)
        if fb <= 0:
            raise E.EvalError("backbone_config_invalid",
                              {"field": "file_bytes"})
        cfg["file_bytes"] = fb
    ash = cfg.get("array_sha256")
    if ash is not None:
        if not _is_hex64(str(ash).lower()):
            raise E.EvalError("backbone_config_invalid",
                              {"field": "array_sha256"})
        cfg["array_sha256"] = str(ash).lower()
    shape = cfg.get("expected_shape")
    if shape is not None:
        shape = [int(x) for x in shape]
        if len(shape) != 2 or shape[0] < 2 or shape[1] != int(cfg["dim"]):
            raise E.EvalError("backbone_config_invalid",
                              {"field": "expected_shape"})
        cfg["expected_shape"] = shape
    else:
        cfg["expected_shape"] = [E.N_IMAGES, int(cfg["dim"])]
    nk = cfg.get("n_done_key")
    cfg["n_done_key"] = None if nk is None else str(nk)
    max_iter = int(cfg.get("max_iter", E.MAX_ITER))
    if max_iter < 1:
        raise E.EvalError("backbone_config_invalid", {"field": "max_iter"})
    gtol = float(cfg.get("gtol", E.GTOL))
    ftol = float(cfg.get("ftol", E.FTOL))
    if not (gtol > 0 and ftol > 0):
        raise E.EvalError("backbone_config_invalid",
                          {"field": "gtol_ftol"})
    cfg["max_iter"] = max_iter
    cfg["gtol"] = gtol
    cfg["ftol"] = ftol
    salts = _as_list(cfg.get("salts", list(E.SALTS)), "salts")
    poolings = _as_list(cfg.get("poolings", list(E.POOLINGS)), "poolings")
    if not salts or len(set(salts)) != len(salts) \
            or any(s not in E.SALTS for s in salts):
        raise E.EvalError("backbone_config_invalid", {"field": "salts"})
    if not poolings or len(set(poolings)) != len(poolings) \
            or any(p not in E.POOLINGS for p in poolings):
        raise E.EvalError("backbone_config_invalid", {"field": "poolings"})
    cfg["salts"] = salts
    cfg["poolings"] = poolings
    return cfg


def enumerate_grid_configs(cfg) -> list:
    cfg = validate_backbone_config(cfg)
    out = []
    for salt in cfg["salts"]:
        for pooling in cfg["poolings"]:
            out.append({
                "config_id": E.config_id_of(cfg["name"], salt, pooling),
                "backbone": cfg["name"],
                "salt": salt,
                "pooling": pooling,
            })
    return out


def kernel_metadata(kernel_slug: str, cfg) -> dict:
    cfg = validate_backbone_config(cfg)
    slug = str(kernel_slug)
    return {
        "code_file": "main.py",
        "competition_sources": [],
        "dataset_sources": list(cfg["dataset_sources"]),
        "enable_gpu": False,
        "enable_internet": False,
        "enable_tpu": False,
        "id": USER + "/" + slug,
        "is_private": True,
        "kernel_sources": list(cfg["kernel_sources"]),
        "kernel_type": "script",
        "language": "python",
        "session_timeout_seconds": int(cfg["session_timeout_seconds"]),
        "title": slug,
    }


# --------------------------------------------------------------------------- #
# Input resolution and pin verification (VM)
# --------------------------------------------------------------------------- #
def _write_json_atomic(path, obj) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, str(path))
    return E.sha256_file(path)


def find_matching_paths(input_root, patterns) -> list:
    found = set()
    for pat in patterns:
        for p in glob.glob(os.path.join(str(input_root), str(pat))):
            if os.path.isfile(p):
                found.add(os.path.realpath(p))
    return sorted(found)


def resolve_feature_file(input_root, cfg) -> str:
    cfg = validate_backbone_config(cfg)
    files = find_matching_paths(input_root, cfg["feature_file_glob"])
    if len(files) != 1:
        raise E.EvalError("feature_file_match_count", {"n_matches": len(files)})
    return files[0]


def load_features(path, cfg):
    cfg = validate_backbone_config(cfg)
    if not os.path.isfile(path):
        raise E.EvalError("feature_file_missing", {"path_present": False})
    size = int(os.path.getsize(path))
    sha = E.sha256_file(path)
    if cfg.get("file_bytes") is not None and size != int(cfg["file_bytes"]):
        raise E.EvalError("feature_file_bytes_mismatch", {"observed": size})
    if cfg.get("file_sha256") is not None and sha != cfg["file_sha256"]:
        raise E.EvalError("feature_file_sha256_mismatch", {"observed": sha})
    with np.load(path, allow_pickle=False) as z:
        keys = sorted(str(k) for k in z.files)
        key = cfg["feature_key"]
        if key not in z.files:
            raise E.EvalError("feature_key_missing",
                              {"keys": keys, "wanted": key})
        arr = np.asarray(z[key])
        n_done = None
        if cfg.get("n_done_key"):
            if cfg["n_done_key"] not in z.files:
                raise E.EvalError("feature_n_done_missing", {"keys": keys})
            n_done = int(np.asarray(z[cfg["n_done_key"]]).ravel()[0])
            if n_done != E.N_IMAGES:
                raise E.EvalError("feature_n_done_mismatch",
                                  {"observed": n_done})
    want_shape = tuple(int(x) for x in cfg["expected_shape"])
    if arr.ndim != 2 or tuple(int(x) for x in arr.shape) != want_shape:
        raise E.EvalError("feature_shape_mismatch",
                          {"shape": [int(x) for x in arr.shape],
                           "expected": list(want_shape)})
    array_sha = hashlib.sha256(
        np.ascontiguousarray(arr).tobytes()).hexdigest()
    if cfg.get("array_sha256") is not None \
            and array_sha != cfg["array_sha256"]:
        raise E.EvalError("feature_array_sha256_mismatch",
                          {"observed": array_sha})
    arr64 = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr64)):
        raise E.EvalError("feature_non_finite", {})
    info = {
        "file_bytes": size,
        "file_sha256": sha,
        "feature_key": cfg["feature_key"],
        "shape": [int(x) for x in arr.shape],
        "dtype": str(arr.dtype),
        "array_sha256": array_sha,
        "n_done": n_done,
        "keys": keys,
    }
    return arr64, info


def _find_mirror(input_root) -> str:
    root = str(input_root)
    cands = [os.path.join(root, "wed4-b3-pad20-mirror"),
             os.path.join(root, "datasets", "wed4-b3-pad20-mirror"),
             os.path.join(root, "datasets", USER, "wed4-b3-pad20-mirror")]
    for pat in ("datasets/*/wed4-b3-pad20-mirror", "*/wed4-b3-pad20-mirror"):
        cands.extend(glob.glob(os.path.join(root, pat)))
    uniq = []
    seen = set()
    for c in cands:
        rc = os.path.realpath(c)
        if os.path.isdir(rc) and rc not in seen:
            seen.add(rc)
            uniq.append(c)
    if len(uniq) != 1:
        raise E.EvalError("mirror_mount_count", {"n_matches": len(uniq)})
    return uniq[0]


def resolve_metadata_file(input_root) -> str:
    mirror_dir = _find_mirror(input_root)
    found = []
    for pat in ("metadata.csv", "*/metadata.csv", "*/*/metadata.csv"):
        found.extend(glob.glob(os.path.join(mirror_dir, pat)))
    uniq = sorted({os.path.realpath(p) for p in found if os.path.isfile(p)})
    if len(uniq) != 1:
        raise E.EvalError("metadata_file_match_count",
                          {"n_matches": len(uniq)})
    return uniq[0]


def load_metadata(path, embed) -> tuple:
    if not os.path.isfile(path):
        raise E.EvalError("metadata_missing", {"path_present": False})
    with open(path, "rb") as fh:
        raw = fh.read()
    pins = embed.get("metadata_pins", {}) or {}
    got_sha = E.sha256_bytes(raw)
    want_bytes = pins.get("bytes")
    want_sha = pins.get("sha256")
    if want_bytes is not None and len(raw) != int(want_bytes):
        raise E.EvalError("metadata_bytes_mismatch", {"observed": len(raw)})
    if want_sha is not None and got_sha != str(want_sha).lower():
        raise E.EvalError("metadata_sha256_mismatch", {"observed": got_sha})
    parsed = E.parse_metadata(raw.decode("utf-8-sig"))
    if embed.get("enforce_pins", True):
        E.verify_frozen_metadata(parsed["summary"])
    info = {
        "bytes": len(raw),
        "sha256": got_sha,
        "n_images": int(parsed["summary"]["n_images"]),
        "n_patients": int(parsed["summary"]["n_patients"]),
        "n_biopsied_images": int(parsed["summary"]["n_biopsied_images"]),
        "class_counts": dict(parsed["summary"].get("class_counts", {})),
    }
    return parsed["records"], info


# --------------------------------------------------------------------------- #
# Grid driver (VM and tests)
# --------------------------------------------------------------------------- #
def existing_completed_configs(out_dir) -> dict:
    out = {}
    p = Path(out_dir)
    if not p.is_dir():
        return out
    skip = {"manifest.json", "kernel_error.json", "finalize_record.json"}
    for f in sorted(p.glob("*.json")):
        if f.name in skip:
            continue
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(obj, dict) or obj.get("status") != "OK":
            continue
        if str(obj.get("config_id")) != f.stem:
            continue
        if E.assert_aggregate_only(obj):
            continue
        out[f.stem] = {"sha256": E.sha256_file(f), "status": "OK"}
    return out


def _score_file_entry(path):
    """Summarise a label-free score file for manifest/entry records."""
    p = Path(path)
    if not p.is_file():
        return {"present": False}
    try:
        info = E.verify_score_file(p)
    except E.EvalError as exc:
        return {"present": True, "verified": False, "code": exc.code}
    return {"present": True, "verified": True, "n_rows": info["n_rows"],
            "bytes": info["bytes"], "sha256": info["sha256"],
            "arm_counts": info["arm_counts"]}


def _patient_label_maps(records):
    """Patient label over all images and over biopsied images only."""
    label_full = {}
    label_panel = {}
    for r in records:
        pid = str(r["patient_id"])
        lab = int(r["label"])
        label_full[pid] = max(label_full.get(pid, 0), lab)
        if int(r["biopsied"]) == 1:
            label_panel[pid] = max(label_panel.get(pid, 0), lab)
    return label_full, label_panel


def assemble_protocol_inputs(backbone, pooling, splits, scores_dir,
                             label_full, label_panel):
    """Build the per_partition input for E.protocol_bootstrap from score files."""
    per_partition = {}
    for salt in splits:
        path = Path(scores_dir) / (E.config_id_of(backbone, salt, pooling)
                                   + ".csv.gz")
        if not path.is_file():
            return None, {"reason": "score_file_missing",
                          "salt": str(salt), "file": path.name}
        parsed = E.read_scores_csv_gz(path)
        arms = parsed["arms"]
        pids_full = [str(p) for p in arms["A"][0]]
        sc_full = np.asarray(arms["A"][1], dtype=np.float64)
        pids_panel = [str(p) for p in arms["A_restricted"][0]]
        sc_ar = np.asarray(arms["A_restricted"][1], dtype=np.float64)
        b_map = {str(p): float(s)
                 for p, s in zip(arms["B"][0], arms["B"][1])}
        c_map = {str(p): float(s)
                 for p, s in zip(arms["C"][0], arms["C"][1])}
        try:
            sc_b = np.array([b_map[p] for p in pids_panel], dtype=np.float64)
            sc_c = np.array([c_map[p] for p in pids_panel], dtype=np.float64)
            labels_full = [int(label_full[p]) for p in pids_full]
            labels_panel = [int(label_panel[p]) for p in pids_panel]
        except KeyError as exc:
            return None, {"reason": "score_label_missing",
                          "salt": str(salt), "missing": str(exc)}
        per_partition[str(salt)] = {
            "pids_full": pids_full,
            "labels_full": labels_full,
            "scores_full": sc_full,
            "pids_panel": pids_panel,
            "labels_panel": labels_panel,
            "scores_ar": sc_ar,
            "scores_b": sc_b,
            "scores_c": sc_c,
        }
    return per_partition, None


def run_grid(records, features, backbone_cfg, *, protocol_sha256,
             freeze_sha256, metadata_sha256, features_sha256,
             out_dir, private_dir, events_path=None, manifest_path=None,
             workers: int = 1, deadline_ts=None, t0=None,
             task_id: str = TASK_ID, enforce_pins: bool = True,
             write_private: bool = True) -> dict:
    cfg = validate_backbone_config(backbone_cfg)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    private_dir = Path(private_dir)
    events_path = Path(events_path) if events_path else out_dir / "events.jsonl"
    manifest_path = Path(manifest_path) if manifest_path else (
        out_dir / "manifest.json")
    t_start = time.time() if t0 is None else float(t0)
    wave = enumerate_grid_configs(cfg)
    events_path.parent.mkdir(parents=True, exist_ok=True)
    scores_dir = out_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)

    def emit(event, **kw):
        rec = {"event": str(event), "ts": _utc(), "task": str(task_id),
               "banner": BANNER}
        rec.update(kw)
        with open(events_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
            fh.flush()

    emit("grid_start", backbone=cfg["name"], dim=cfg["dim"],
         n_configs=len(wave), pooling=str(cfg["poolings"]),
         salts=list(cfg["salts"]), protocol_sha256=protocol_sha256,
         freeze_sha256=freeze_sha256, enforce_pins=bool(enforce_pins),
         wall_cap_s=float(cfg["wall_cap_s"]),
         n_boot=int(cfg["n_boot"]), seed=int(cfg["seed"]),
         alpha=float(cfg["alpha"]))
    done = existing_completed_configs(out_dir)
    entries = []
    n_private_written = 0
    for item in wave:
        cid = item["config_id"]
        if cid in done:
            entries.append({
                "config_id": cid, "status": "SKIP_COMPLETED",
                "salt": item["salt"], "pooling": item["pooling"],
                "json_sha256": done[cid]["sha256"],
                "private_scores_written": False, "elapsed_s": 0.0,
                "score_file": _score_file_entry(scores_dir / (cid + ".csv.gz")),
            })
            emit("config_skipped_completed", config_id=cid,
                 json_sha256=done[cid]["sha256"])
            continue
        if deadline_ts is not None and time.time() > float(deadline_ts):
            entries.append({
                "config_id": cid, "status": "NOT_RUN_DEADLINE",
                "salt": item["salt"], "pooling": item["pooling"],
                "json_sha256": None, "private_scores_written": False,
                "elapsed_s": 0.0,
                "score_file": {"present": False},
            })
            emit("config_not_run_deadline", config_id=cid)
            continue
        emit("config_start", config_id=cid, salt=item["salt"],
             pooling=item["pooling"])
        t_cfg = time.time()
        private_path = (private_dir / (cid + ".npz")) if write_private else None
        score_path = scores_dir / (cid + ".csv.gz")

        def cfg_progress(event, _cid=cid, **kw):
            emit("progress", config_id=_cid, phase=str(event), **kw)

        result = E.run_config(
            features, records, backbone=cfg["name"], salt=item["salt"],
            pooling=item["pooling"], metadata_sha256=metadata_sha256,
            features_sha256=features_sha256, protocol_sha256=protocol_sha256,
            freeze_sha256=freeze_sha256, n_boot=int(cfg["n_boot"]),
            seed=int(cfg["seed"]), alpha=float(cfg["alpha"]),
            workers=int(workers), deadline_ts=deadline_ts,
            progress=cfg_progress, enforce_pins=bool(enforce_pins),
            expected_dim=int(cfg["dim"]), private_scores_path=private_path,
            score_path=score_path,
            per_config_bootstrap=bool(cfg.get("per_config_bootstrap", True)),
            task_id=str(task_id), max_iter=int(cfg["max_iter"]),
            gtol=float(cfg["gtol"]), ftol=float(cfg["ftol"]))
        problems = E.assert_aggregate_only(result)
        if problems:
            raise E.EvalError("result_not_aggregate_only",
                              {"config_id": cid, "problems": problems[:5]})
        json_sha = _write_json_atomic(out_dir / (cid + ".json"), result)
        if write_private:
            n_private_written += 1
        entries.append({
            "config_id": cid, "status": "OK", "salt": item["salt"],
            "pooling": item["pooling"], "json_sha256": json_sha,
            "private_scores_written": bool(write_private),
            "elapsed_s": float(round(time.time() - t_cfg, 2)),
            "auroc_A": float(result["arms"]["A"]["auroc"]),
            "auroc_B": float(result["arms"]["B"]["auroc"]),
            "auroc_C": float(result["arms"]["C"]["auroc"]),
            "auroc_A_restricted":
                float(result["arms"]["A_restricted"]["auroc"]),
            "delta_select": float(result["primary_delta_select"]["point"]),
            "n_valid_boot": int(result["primary_delta_select"]["n_valid_boot"]),
            "score_file": _score_file_entry(score_path),
        })
        emit("config_done", config_id=cid, json_sha256=json_sha,
             private_scores_written=bool(write_private),
             elapsed_s=float(round(time.time() - t_cfg, 2)))
    if not events_path.exists():
        events_path.write_text("", encoding="utf-8")
    statuses = [e["status"] for e in entries]
    all_complete = bool(all(s in ("OK", "SKIP_COMPLETED") for s in statuses))
    elapsed = round(float(time.time() - t_start), 2)
    completed = [e["config_id"] for e in entries
                 if e["status"] in ("OK", "SKIP_COMPLETED")]
    skipped_completed = [e["config_id"] for e in entries
                         if e["status"] == "SKIP_COMPLETED"]
    not_run_deadline = [e["config_id"] for e in entries
                        if e["status"] == "NOT_RUN_DEADLINE"]

    # Fix (b): protocol bootstrap once per pooling over the 10 p0-split configs.
    protocol_info = {}
    pb_n = int(cfg.get("protocol_boot_n", 0))
    if pb_n > 0:
        label_full, label_panel = _patient_label_maps(records)
        completed_ids = set(completed)
        for pooling in cfg["poolings"]:
            splits = list(E.PROTOCOL_BOOT_SALTS)
            missing = [E.config_id_of(cfg["name"], s, pooling)
                       for s in splits
                       if E.config_id_of(cfg["name"], s, pooling)
                       not in completed_ids]
            if missing:
                protocol_info[pooling] = {
                    "status": "skipped",
                    "reason": "not_all_p0_split_configs_completed",
                    "n_missing": int(len(missing))}
                emit("protocol_bootstrap_skipped", pooling=pooling,
                     reason="not_all_p0_split_configs_completed",
                     n_missing=int(len(missing)))
                continue
            per_partition, err = assemble_protocol_inputs(
                cfg["name"], pooling, splits, scores_dir, label_full,
                label_panel)
            if per_partition is None:
                protocol_info[pooling] = {
                    "status": "skipped", "reason": err.get("reason"),
                    "detail": err}
                emit("protocol_bootstrap_skipped", pooling=pooling,
                     reason=err.get("reason"), detail=err)
                continue
            try:
                pb = E.protocol_bootstrap(
                    per_partition, backbone=cfg["name"], pooling=pooling,
                    n_boot=pb_n, seed=E.PROTOCOL_BOOT_SEED,
                    alpha=float(cfg["alpha"]), task_id=str(task_id),
                    enforce_counts=bool(enforce_pins))
            except E.EvalError as exc:
                protocol_info[pooling] = {
                    "status": "error", "code": exc.code, "detail": exc.detail}
                emit("protocol_bootstrap_error", pooling=pooling,
                     code=exc.code)
                continue
            fname = "protocol_bootstrap__%s__%s.json" % (cfg["name"], pooling)
            pb_sha = _write_json_atomic(out_dir / fname, pb)
            protocol_info[pooling] = {
                "status": "ok", "file": fname, "sha256": pb_sha,
                "bytes": int((out_dir / fname).stat().st_size),
                "n_draws": int(pb["n_draws"]), "seed": int(pb["seed"]),
                "n_used": {e: pb["estimands"][e]["n_used"]
                           for e in pb["estimands"]},
                "n_dropped": {e: pb["estimands"][e]["n_dropped"]
                              for e in pb["estimands"]},
            }
            emit("protocol_bootstrap_done", pooling=pooling, file=fname,
                 sha256=pb_sha, n_draws=int(pb["n_draws"]))
    else:
        for pooling in cfg["poolings"]:
            protocol_info[pooling] = {"status": "disabled",
                                      "reason": "protocol_boot_n=0"}

    emit("grid_done", all_complete=all_complete, n_configs=len(wave),
         completed=int(len(completed)),
         skipped_completed=int(len(skipped_completed)),
         not_run_deadline=int(len(not_run_deadline)),
         elapsed_s=elapsed)
    events_sha = E.sha256_file(events_path)
    manifest = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": str(task_id),
        "backbone": cfg["name"],
        "dim": int(cfg["dim"]),
        "protocol_sha256": protocol_sha256,
        "freeze_sha256": freeze_sha256,
        "metadata_sha256": metadata_sha256,
        "features_sha256": features_sha256,
        "n_configs": len(wave),
        "configs": entries,
        "completed": completed,
        "skipped_completed": skipped_completed,
        "not_run_deadline": not_run_deadline,
        "failed": [],
        "all_complete": all_complete,
        "n_private_scores_written": int(n_private_written),
        "scores_dir": "scores",
        "protocol_bootstrap": protocol_info,
        "protocol_boot_n": int(pb_n),
        "n_boot": int(cfg["n_boot"]),
        "per_config_bootstrap": bool(
            cfg.get("per_config_bootstrap", True)),
        "seed": int(cfg["seed"]),
        "alpha": float(cfg["alpha"]),
        "events_file": events_path.name,
        "events_sha256": events_sha,
        "events_bytes": int(events_path.stat().st_size),
        "started_utc": _utc(),
        "elapsed_s": elapsed,
        "wall_cap_s": float(cfg["wall_cap_s"]),
        "wall_over_cap": bool(elapsed > float(cfg["wall_cap_s"])),
    }
    manifest_sha = _write_json_atomic(manifest_path, manifest)
    manifest["manifest_sha256"] = manifest_sha
    return manifest


# --------------------------------------------------------------------------- #
# Kernel entry (VM)
# --------------------------------------------------------------------------- #
def kernel_main(embed, env=None) -> int:
    env = os.environ if env is None else env
    t0 = time.time()
    task_id = str(embed.get("task", TASK_ID))
    wall_cap_s = float(embed.get("wall_cap_s", DEFAULT_WALL_CAP_S))
    out_dir = Path(env.get("ROB_OUT_DIR", "/kaggle/working/out"))
    private_dir = Path(env.get("ROB_PRIVATE_DIR",
                               "/kaggle/working/private_scores"))
    local_ok = env.get("ROB_ALLOW_LOCAL") == "1"
    try:
        if embed.get("synthetic") and not local_ok:
            raise RuntimeError("synthetic_embed_local_only")
        if not local_ok and not env.get("KAGGLE_KERNEL_RUN_TYPE") \
                and not os.path.isdir("/kaggle/input"):
            raise RuntimeError("VM_REQUIRED")
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = validate_backbone_config(embed["backbone"])
        protocol_sha = embed.get("protocol_sha256")
        freeze_sha = embed.get("freeze_sha256")
        if not embed.get("synthetic"):
            if not (_is_hex64(protocol_sha) and _is_hex64(freeze_sha)
                    and protocol_sha == freeze_sha):
                raise E.EvalError("freeze_pin_missing_or_mismatch",
                                  {"freeze_verified":
                                   embed.get("freeze_verified")})
        if embed.get("synthetic"):
            protocol_sha = protocol_sha or ("0" * 64)
            freeze_sha = freeze_sha or protocol_sha
        input_root = env.get("ROB_INPUT_ROOT", "/kaggle/input")
        workers = int(env.get("ROB_WORKERS", str(min(4, os.cpu_count() or 1))))
        deadline_ts = t0 + wall_cap_s
        meta_file = resolve_metadata_file(input_root)
        records, meta_info = load_metadata(
            meta_file, embed)
        feat_file = resolve_feature_file(input_root, cfg)
        features, feat_info = load_features(feat_file, cfg)
        manifest = run_grid(
            records, features, cfg, protocol_sha256=protocol_sha,
            freeze_sha256=freeze_sha, metadata_sha256=meta_info["sha256"],
            features_sha256=feat_info["file_sha256"], out_dir=out_dir,
            private_dir=private_dir, workers=workers, deadline_ts=deadline_ts,
            t0=t0, task_id=task_id,
            enforce_pins=bool(embed.get("enforce_pins", True)))
        manifest["kernel_slug"] = embed.get("kernel_slug")
        manifest["kernel_version"] = None
        manifest["kernel_entry"] = "rob_grid_kernel.kernel_main"
        manifest["metadata"] = meta_info
        manifest["features"] = feat_info
        manifest["versions"] = {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": __import__("scipy").__version__,
            "sklearn": __import__("sklearn").__version__,
        }
        manifest["payload_sha256"] = {
            rel: m["sha256"] for rel, m in embed["payload"].items()}
        manifest["synthetic"] = bool(embed.get("synthetic"))
        manifest["freeze_verified"] = bool(embed.get("freeze_verified", False))
        manifest["enforce_pins"] = bool(embed.get("enforce_pins", True))
        manifest["elapsed_s"] = round(float(time.time() - t0), 2)
        manifest["wall_over_cap"] = bool(time.time() - t0 > wall_cap_s)
        _write_json_atomic(out_dir / "manifest.json", manifest)
        return 0
    except Exception as exc:  # noqa: BLE001
        err = {
            "banner": BANNER,
            "stamp": STAMP,
            "task": task_id,
            "status": "ERROR",
            "error": {
                "type": type(exc).__name__,
                "code": getattr(exc, "code", None),
                "message": _redact(str(exc))[:400],
            },
            "elapsed_s": round(float(time.time() - t0), 2),
            "synthetic": bool(embed.get("synthetic")),
        }
        for d in (out_dir,):
            try:
                d.mkdir(parents=True, exist_ok=True)
                _write_json_atomic(d / "kernel_error.json", err)
            except OSError:
                pass
        return 1


# --------------------------------------------------------------------------- #
# Emitter (Mac)
# --------------------------------------------------------------------------- #
KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""Paper 0 robustness grid kernel (emitted private Kaggle CPU script kernel).

Banner: __BANNER__
Stamp:  __STAMP__

Boots a sha256-pinned payload (b64+zlib) of the engine and driver, verifies
the mounted metadata.csv and feature pins, runs the 22-config shard into
kaggle working aggregate JSONs, events and a manifest; private per-patient
scores go only to the VM private directory.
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

BANNER = __BANNER__
STAMP = __STAMP__
EMBED = json.loads(__EMBED__)


def _boot_payload():
    root = tempfile.mkdtemp(prefix="rob_payload_")
    for rel, meta in EMBED["payload"].items():
        blob = zlib.decompress(base64.b64decode(meta["b64"]))
        if hashlib.sha256(blob).hexdigest() != meta["sha256"]:
            raise RuntimeError("payload_sha256_mismatch: " + rel)
        path = os.path.join(root, rel)
        with open(path, "wb") as fh:
            fh.write(blob)
    return root


def main():
    root = None
    try:
        root = _boot_payload()
        sys.path.insert(0, root)
        import rob_grid_kernel as K
        return int(K.kernel_main(EMBED))
    except Exception as exc:  # noqa: BLE001
        msg = "%s: %s" % (type(exc).__name__, str(exc))
        print(msg[:600], flush=True)
        try:
            with open("/kaggle/working/kernel_boot_error.json", "w",
                      encoding="utf-8") as fh:
                json.dump({"banner": BANNER, "stamp": STAMP,
                           "error": msg[:400]}, fh)
        except OSError:
            pass
        return 1
    finally:
        if root:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
'''


def build_embed(backbone_cfg, *, protocol_sha256, freeze_sha256,
                kernel_slug, metadata_pins=None, enforce_pins=True,
                synthetic=False, freeze_verified=True, module_dir=None,
                wall_cap_s=None, task_id=TASK_ID) -> dict:
    cfg = validate_backbone_config(backbone_cfg)
    module_dir = Path(module_dir or _HERE).resolve()
    payload = {}
    for rel in PAYLOAD_FILES:
        blob = (module_dir / rel).read_bytes()
        payload[rel] = {
            "sha256": E.sha256_bytes(blob),
            "bytes": int(len(blob)),
            "b64": _b64_zlib(blob),
        }
    if metadata_pins is None:
        metadata_pins = {"bytes": METADATA_BYTES, "sha256": METADATA_SHA256}
    embed = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": str(task_id),
        "backbone": cfg,
        "protocol_sha256": protocol_sha256,
        "freeze_sha256": freeze_sha256,
        "freeze_verified": bool(freeze_verified),
        "synthetic": bool(synthetic),
        "enforce_pins": bool(enforce_pins),
        "metadata_pins": dict(metadata_pins),
        "wall_cap_s": float(wall_cap_s if wall_cap_s is not None
                            else cfg["wall_cap_s"]),
        "kernel_slug": str(kernel_slug),
        "n_configs": len(enumerate_grid_configs(cfg)),
        "grid": {"salts": list(cfg["salts"]), "poolings": list(cfg["poolings"])},
        "payload": payload,
    }
    return embed


def emit_kernel(out_dir, *, backbone_cfg=None, kernel_slug,
                protocol_path="paper0/PROTOCOL.md",
                freeze_path="paper0/FREEZE.txt", synthetic=False,
                module_dir=None) -> dict:
    cfg = validate_backbone_config(backbone_cfg or dinov2_backbone_config())
    freeze_info = None
    if synthetic:
        pp = Path(protocol_path)
        psha = (E.sha256_bytes(pp.read_bytes()) if pp.is_file()
                else "0" * 64)
        protocol_sha256, freeze_sha256 = psha, psha
        freeze_verified = False
    else:
        freeze_info = E.verify_freeze(freeze_path=freeze_path,
                                      protocol_path=protocol_path)
        protocol_sha256 = freeze_info["protocol_sha256"]
        freeze_sha256 = freeze_info["freeze_sha256"]
        freeze_verified = True
    embed = build_embed(
        cfg, protocol_sha256=protocol_sha256, freeze_sha256=freeze_sha256,
        kernel_slug=kernel_slug, synthetic=synthetic,
        freeze_verified=freeze_verified, module_dir=module_dir)
    text = (KERNEL_TEMPLATE
            .replace("__BANNER__", repr(BANNER))
            .replace("__STAMP__", repr(STAMP))
            .replace("__EMBED__",
                     repr(json.dumps(embed, sort_keys=True))))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    main_path = out_dir / "main.py"
    tmp = str(main_path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, str(main_path))
    meta = kernel_metadata(kernel_slug, cfg)
    meta_path = out_dir / "kernel-metadata.json"
    _write_json_atomic(meta_path, meta)
    return {
        "dir": str(out_dir),
        "kernel_slug": str(kernel_slug),
        "main_sha256": E.sha256_file(main_path),
        "metadata_sha256": E.sha256_file(meta_path),
        "payload_pins": {rel: {"sha256": m["sha256"], "bytes": m["bytes"]}
                         for rel, m in embed["payload"].items()},
        "metadata": meta,
        "embed_pins": {
            "protocol_sha256": embed["protocol_sha256"],
            "freeze_sha256": embed["freeze_sha256"],
            "freeze_verified": embed["freeze_verified"],
            "synthetic": embed["synthetic"],
            "enforce_pins": embed["enforce_pins"],
            "metadata_pins": embed["metadata_pins"],
            "wall_cap_s": embed["wall_cap_s"],
            "n_configs": embed["n_configs"],
        },
        "freeze": freeze_info,
        "config_ids": [c["config_id"] for c in enumerate_grid_configs(cfg)],
    }


def payload_roundtrip_check(rec: dict, module_dir=None) -> dict:
    main_path = Path(rec["dir"]) / "main.py"
    text = main_path.read_text(encoding="utf-8")
    m = re.search(r"^EMBED = json\.loads\((.*)\)$", text, flags=re.M)
    if not m:
        return {"ok": False, "reason": "embed_not_found"}
    embed = json.loads(ast.literal_eval(m.group(1)))
    module_dir = Path(module_dir or _HERE).resolve()
    details = {}
    ok = True
    for rel, meta in embed.get("payload", {}).items():
        blob = zlib.decompress(base64.b64decode(meta["b64"]))
        got = hashlib.sha256(blob).hexdigest()
        src = E.sha256_file(module_dir / rel)
        good = bool(got == meta["sha256"] == src)
        ok = ok and good
        details[rel] = {"ok": good, "bytes": len(blob), "sha256": got,
                        "module_sha256": src}
    return {"ok": bool(ok and details), "files": details}


# --------------------------------------------------------------------------- #
# Token-shape scan (never opens token files)
# --------------------------------------------------------------------------- #
def token_shape_scan_texts(texts: dict) -> dict:
    hits = []
    n_checked = 0
    for name, text in texts.items():
        n_checked += 1
        for pat_name, pat in TOKEN_PATTERNS.items():
            for mm in pat.finditer(text):
                hits.append({"file": name, "pattern": pat_name,
                             "span_len": len(mm.group(0))})
    return {"files_scanned": n_checked, "credential_hits": len(hits),
            "hits": hits[:20], "token_files_opened": False}


def token_shape_scan_paths(paths) -> dict:
    texts = {}
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix in (".py", ".json", ".md",
                                                ".txt", ".log", ".jsonl"):
                    if f.name in ("kaggle.token", "hf.token", "wandb.token"):
                        continue
                    try:
                        texts[str(f)] = f.read_text(encoding="utf-8",
                                                    errors="replace")
                    except OSError:
                        pass
        elif p.is_file():
            if p.name in ("kaggle.token", "hf.token", "wandb.token"):
                continue
            texts[str(p)] = p.read_text(encoding="utf-8", errors="replace")
    return token_shape_scan_texts(texts)


# --------------------------------------------------------------------------- #
# Mac-side dry-run, finalize, pull allowlist
# --------------------------------------------------------------------------- #
def dry_run(out_root, *, backbone_cfg=None, kernel_slug,
            protocol_path="paper0/PROTOCOL.md",
            freeze_path="paper0/FREEZE.txt", synthetic=False,
            module_dir=None) -> dict:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    kdir = out_root / "kernel"
    rec = emit_kernel(kdir, backbone_cfg=backbone_cfg, kernel_slug=kernel_slug,
                      protocol_path=protocol_path, freeze_path=freeze_path,
                      synthetic=synthetic, module_dir=module_dir)
    import py_compile
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        py_compile.compile(str(kdir / "main.py"),
                           cfile=os.path.join(td, "main.pyc"), doraise=True)
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    rt = payload_roundtrip_check(rec, module_dir=module_dir)
    scan = token_shape_scan_paths([kdir, Path(__file__).resolve()])
    cfg = validate_backbone_config(backbone_cfg or dinov2_backbone_config())
    checks = {
        "compiles": True,
        "is_private": meta.get("is_private") is True,
        "enable_gpu": meta.get("enable_gpu"),
        "enable_tpu": meta.get("enable_tpu"),
        "enable_internet": meta.get("enable_internet"),
        "kernel_type": meta.get("kernel_type"),
        "language": meta.get("language"),
        "session_timeout_seconds": meta.get("session_timeout_seconds"),
        "session_timeout_le_2700": int(meta.get("session_timeout_seconds",
                                                -1)) <= 2700,
        "id": meta.get("id"),
        "title": meta.get("title"),
        "dataset_sources": meta.get("dataset_sources"),
        "kernel_sources": meta.get("kernel_sources"),
        "competition_sources": meta.get("competition_sources"),
        "n_configs": rec["config_ids"],
        "synthetic": bool(synthetic),
        "payload_roundtrip": rt,
        "token_scan": scan,
    }
    ok = (checks["compiles"] and checks["is_private"]
          and checks["enable_gpu"] is False
          and checks["enable_tpu"] is False
          and checks["enable_internet"] is False
          and checks["kernel_type"] == "script"
          and checks["language"] == "python"
          and checks["session_timeout_le_2700"]
          and checks["id"] == USER + "/" + str(kernel_slug)
          and checks["title"] == str(kernel_slug)
          and checks["dataset_sources"] == cfg["dataset_sources"]
          and checks["kernel_sources"] == cfg["kernel_sources"]
          and checks["competition_sources"] == []
          and len(checks["n_configs"]) >= 1
          and rt.get("ok") and scan.get("credential_hits") == 0)
    checks["ok"] = bool(ok)
    record = {
        "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
        "kernel_slug": str(kernel_slug), "dry_run": True,
        "synthetic": bool(synthetic), "kernel": rec, "checks": checks,
    }
    (out_root / "build_record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def check_pull_allowlist(pulled_root) -> dict:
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
        if low.endswith(".npz") or "private_scores" in low:
            problems.append("private scores forbidden: " + rel)
            continue
        ok = False
        if low.endswith(".log"):
            ok = True
        elif rel in ("out/events.jsonl", "events.jsonl"):
            ok = True
        elif rel in ("out/manifest.json", "manifest.json"):
            ok = True
        elif ((rel.startswith("out/scores/") or rel.startswith("scores/"))
              and rel.endswith(".csv.gz")):
            ok = True
        elif rel.startswith("out/") and "/" not in rel[len("out/"):] \
                and rel.endswith(".json"):
            ok = True
        if not ok:
            problems.append("not in pull allowlist: " + rel)
    return {"ok": len(problems) == 0, "problems": problems[:50],
            "files": files}


def finalize_pull(pulled_root, out_dir, *, kernel_slug, kernel_version,
                  task_id: str = TASK_ID) -> dict:
    root = Path(pulled_root)
    allow = check_pull_allowlist(root)
    if not allow["ok"]:
        raise E.EvalError("pull_allowlist_violation",
                          {"problems": allow["problems"][:10]})
    m_cands = [root / "out" / "manifest.json", root / "manifest.json"]
    m_present = [p for p in m_cands if p.is_file()]
    if len(m_present) > 1:
        raise E.EvalError("ambiguous_manifest", {"n_found": len(m_present)})
    pulled_manifest = None
    pulled_manifest_sha = None
    if m_present:
        pulled_manifest = json.loads(m_present[0].read_text(encoding="utf-8"))
        if not isinstance(pulled_manifest, dict):
            raise E.EvalError("manifest_not_dict", {})
        pulled_manifest_sha = E.sha256_file(m_present[0])
    out_json_dir = (root / "out" if (root / "out").is_dir() else root)
    skip = {"manifest.json", "kernel_error.json", "finalize_record.json"}
    cfg_files = sorted(f for f in out_json_dir.glob("*.json")
                       if f.name not in skip
                       and not f.name.startswith("protocol_bootstrap__"))
    protocol_files = sorted(out_json_dir.glob("protocol_bootstrap__*.json"))
    manifest_entries = {}
    if pulled_manifest is not None:
        for e in pulled_manifest.get("configs", []):
            if isinstance(e, dict) and e.get("config_id"):
                manifest_entries[str(e["config_id"])] = e

    # Pull verifier: label-free score files (schema + no-label + counts + sha).
    score_dirs = [root / "out" / "scores", root / "scores"]
    score_files = []
    for sd in score_dirs:
        if sd.is_dir():
            score_files.extend(sorted(sd.glob("*.csv.gz")))
    cfg_objs = {}
    for f in cfg_files:
        try:
            cfg_objs[f.stem] = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    scores_verified = []
    for sf in score_files:
        cid = sf.name[:-len(".csv.gz")]
        info = E.verify_score_file(sf)
        sfe = (manifest_entries.get(cid, {}) or {}).get("score_file") or {}
        want_sha = sfe.get("sha256")
        if want_sha is not None and str(want_sha) != info["sha256"]:
            raise E.EvalError("score_sha256_mismatch",
                              {"config_id": cid, "observed": info["sha256"]})
        obj = cfg_objs.get(cid)
        if isinstance(obj, dict) and isinstance(obj.get("arm_counts"), dict):
            ac = obj["arm_counts"]
            for arm in E.SCORE_ARMS:
                want = int((ac.get(arm) or {}).get("n_patients", -1))
                if want >= 0 and info["arm_counts"].get(arm) != want:
                    raise E.EvalError(
                        "score_arm_count_mismatch",
                        {"config_id": cid, "arm": arm,
                         "observed": info["arm_counts"].get(arm),
                         "expected": want})
        scores_verified.append({
            "config_id": cid, "sha256": info["sha256"],
            "bytes": info["bytes"], "n_rows": info["n_rows"],
            "arm_counts": info["arm_counts"]})

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    finalized = []
    final_sha_map = {}
    for f in cfg_files:
        cid = f.stem
        obj = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            raise E.EvalError("config_json_not_dict", {"file": f.name})
        problems = E.assert_aggregate_only(obj)
        if problems:
            raise E.EvalError("aggregate_guard_failed",
                              {"config_id": cid, "problems": problems[:5]})
        if manifest_entries:
            if cid not in manifest_entries:
                raise E.EvalError("config_not_in_manifest",
                                  {"config_id": cid})
            want_sha = manifest_entries[cid].get("json_sha256")
            got_sha = E.sha256_file(f)
            if want_sha is not None and str(want_sha) != got_sha:
                raise E.EvalError("pulled_sha256_mismatch",
                                  {"config_id": cid, "observed": got_sha})
        out = json.loads(json.dumps(obj))
        out["kernel_slug"] = str(kernel_slug)
        out["kernel_version"] = int(kernel_version)
        out["kernel"] = {"kernel_slug": str(kernel_slug),
                         "kernel_version": int(kernel_version)}
        sha = _write_json_atomic(out_dir / (cid + ".json"), out)
        final_sha_map[cid] = sha
        finalized.append({
            "config_id": cid, "final_json_sha256": sha,
            "source_json_sha256": E.sha256_file(f),
            "status": out.get("status"),
            "salt": out.get("salt"), "pooling": out.get("pooling"),
            "auroc_A": (out.get("arms", {}).get("A", {}) or {}).get("auroc"),
            "auroc_B": (out.get("arms", {}).get("B", {}) or {}).get("auroc"),
            "auroc_C": (out.get("arms", {}).get("C", {}) or {}).get("auroc"),
            "auroc_A_restricted":
                (out.get("arms", {}).get("A_restricted", {}) or {}).get(
                    "auroc"),
            "delta_select":
                (out.get("primary_delta_select", {}) or {}).get("point"),
        })
    protocol_finalized = []
    protocol_sha_map = {}
    for pf in protocol_files:
        obj = json.loads(pf.read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            raise E.EvalError("protocol_bootstrap_not_dict",
                              {"file": pf.name})
        problems = E.assert_aggregate_only(obj)
        if problems:
            raise E.EvalError("aggregate_guard_failed",
                              {"file": pf.name, "problems": problems[:5]})
        sha = _write_json_atomic(out_dir / pf.name, obj)
        protocol_sha_map[pf.name] = sha
        protocol_finalized.append({
            "file": pf.name, "final_sha256": sha,
            "source_sha256": E.sha256_file(pf),
            "backbone": obj.get("backbone"), "pooling": obj.get("pooling"),
            "n_draws": obj.get("n_draws")})
    final_manifest_sha = None
    if pulled_manifest is not None:
        fm = json.loads(json.dumps(pulled_manifest))
        fm["kernel_slug"] = str(kernel_slug)
        fm["kernel_version"] = int(kernel_version)
        fm["finalized_utc"] = _utc()
        fm["final_json_sha256"] = dict(final_sha_map)
        fm["final_protocol_sha256"] = dict(protocol_sha_map)
        final_manifest_sha = _write_json_atomic(out_dir / "manifest.json", fm)
    record = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": str(task_id),
        "kernel_slug": str(kernel_slug),
        "kernel_version": int(kernel_version),
        "pulled_root": str(pulled_root),
        "allowlist_ok": True,
        "aggregate_only_ok": True,
        "manifest_found": bool(pulled_manifest is not None),
        "pulled_manifest_sha256": pulled_manifest_sha,
        "n_configs_finalized": len(finalized),
        "configs": finalized,
        "n_protocol_bootstrap_files": len(protocol_finalized),
        "protocol_bootstrap_files": protocol_finalized,
        "n_score_files_verified": len(scores_verified),
        "score_files": scores_verified,
        "final_manifest_sha256": final_manifest_sha,
        "finalized_utc": _utc(),
    }
    record["finalize_record_sha256"] = _write_json_atomic(
        out_dir / "finalize_record.json", record)
    return record

def _read_json_file(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--backbone-config", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pulled", default=None)
    ap.add_argument("--kernel-slug", default=None)
    ap.add_argument("--kernel-version", type=int, default=None)
    ap.add_argument("--protocol-path", default="paper0/PROTOCOL.md")
    ap.add_argument("--freeze-path", default="paper0/FREEZE.txt")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--paths", nargs="*", default=[])
    args = ap.parse_args(argv)
    try:
        if args.token_scan:
            scan = token_shape_scan_paths(args.paths)
            scan["note"] = ("token files are never opened or scanned; the "
                            "scan checks touched files for credential shapes "
                            "only")
            scan["patterns"] = sorted(TOKEN_PATTERNS)
            scan["banner"] = BANNER
            scan["stamp"] = STAMP
            sha = None
            if args.out:
                sha = _write_json_atomic(args.out, scan)
            print(json.dumps({"ok": scan["credential_hits"] == 0,
                              "out": args.out, "sha256": sha,
                              "credential_hits": scan["credential_hits"],
                              "files_scanned": scan["files_scanned"]},
                             sort_keys=True))
            return 0 if scan["credential_hits"] == 0 else 1
        cfg = None
        if args.backbone_config:
            cfg = _read_json_file(args.backbone_config)
        if args.emit or args.dry_run:
            if not args.kernel_slug:
                print(json.dumps({"ok": False, "error":
                                  "kernel_slug_required"}, sort_keys=True))
                return 2
            if args.dry_run:
                rec = dry_run(args.out or ".", backbone_cfg=cfg,
                              kernel_slug=args.kernel_slug,
                              protocol_path=args.protocol_path,
                              freeze_path=args.freeze_path,
                              synthetic=bool(args.synthetic))
                print(json.dumps({
                    "ok": rec["checks"]["ok"],
                    "main_sha256": rec["kernel"]["main_sha256"],
                    "payload_roundtrip":
                        rec["checks"]["payload_roundtrip"]["ok"],
                    "credential_hits":
                        rec["checks"]["token_scan"]["credential_hits"],
                    "n_configs": len(rec["checks"]["n_configs"]),
                    "synthetic": rec["synthetic"],
                    "metadata": rec["kernel"]["metadata"]}, sort_keys=True))
                return 0 if rec["checks"]["ok"] else 1
            rec = emit_kernel(args.out, backbone_cfg=cfg,
                              kernel_slug=args.kernel_slug,
                              protocol_path=args.protocol_path,
                              freeze_path=args.freeze_path,
                              synthetic=bool(args.synthetic))
            print(json.dumps({"ok": True, "dir": rec["dir"],
                              "kernel_slug": rec["kernel_slug"],
                              "main_sha256": rec["main_sha256"],
                              "payload_pins": rec["payload_pins"],
                              "embed_pins": rec["embed_pins"],
                              "n_configs": len(rec["config_ids"])},
                             sort_keys=True))
            return 0
        if args.finalize:
            if not (args.pulled and args.out and args.kernel_slug
                    and args.kernel_version is not None):
                print(json.dumps({"ok": False, "error":
                                  "finalize_requires_pulled_out_slug_version"},
                                 sort_keys=True))
                return 2
            rec = finalize_pull(args.pulled, args.out,
                                kernel_slug=args.kernel_slug,
                                kernel_version=int(args.kernel_version))
            print(json.dumps({"ok": True, "out": str(args.out),
                              "kernel_slug": rec["kernel_slug"],
                              "kernel_version": rec["kernel_version"],
                              "manifest_found": rec["manifest_found"],
                              "n_configs_finalized":
                                  rec["n_configs_finalized"],
                              "final_manifest_sha256":
                                  rec["final_manifest_sha256"],
                              "finalize_record_sha256":
                                  rec["finalize_record_sha256"]},
                             sort_keys=True))
            return 0
    except E.EvalError as exc:
        blocked = exc.code.startswith("freeze")
        print(json.dumps({"ok": False, "blocked_freeze": bool(blocked),
                          "code": exc.code, "detail": exc.detail},
                         sort_keys=True, default=str))
        return 3 if blocked else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
