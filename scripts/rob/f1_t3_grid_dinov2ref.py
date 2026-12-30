#!/usr/bin/env python3
"""f1_t3_grid_dinov2ref.py -- Paper 0 fix1 grid shard DINOv2-reference (22 configs).

Banner: Paper 0, frozen protocol v1.0; pre-specified analysis
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Ticket p0-fix1-t3. Thin parameterisation of the post-change fix1 grid kernel
(rob_grid_kernel.py / rob_engine.py, read-only, never edited) for backbone
`dinov2ref` (primary): features = member `embed` from the private dataset file
`p0author/p0-fix1-feat-dinov2ref/features_dinov2ref.npz` (7,072,020 B,
sha256 becf7696...7632, dim 768, metadata.csv data-row order), produced by
p0-fix1-t1. 11 salts (b3-fold seen + p0-split-01..10) x 2 poolings (max, mean)
= 22 configs, config_id = "dinov2ref__<salt>__<pooling>".

b3-fold carries "SEEN, excluded from primary" everywhere. The primary headline
is dinov2ref x max pooling, mean over the 10 p0-split-01..10 partitions, with
the protocol bootstrap CI (protocol_bootstrap__dinov2ref__max.json).

Cap: 1.15 CPU-h in-kernel wall (4,140 s) cumulative across versions. Per-version
in-kernel hard deadline = min(2400 s, remaining cap). Emit refuses when the
honest projection (22 configs + 2 protocol bootstraps) exceeds the remaining
cap.

Pins (verify before launch; refuse on mismatch): live sha256 of rob_engine.py
and rob_grid_kernel.py must equal the post-change hashes recorded in
runs/paper0/fix1-t2/change_record.json; feature file pin must equal the
p0-fix1-t1 manifest.

FREEZE gate (mandatory): real --emit/--dry-run refuses (non-zero, no kernel
written) unless paper0/FREEZE.txt exists and its recorded sha256 equals
sha256(paper0/PROTOCOL.md read at run time).

Commands (Mac, from medcv/):
    python f1_t3_grid_dinov2ref.py --dry-run --out DIR --kernel-slug <slug>
        [--elapsed-prev-s S] [--est-per-config-s S] [--est-bootstrap-s S]
        [--synthetic]
    python f1_t3_grid_dinov2ref.py --emit --out DIR --kernel-slug <slug>
        [--elapsed-prev-s S] [--est-per-config-s S] [--est-bootstrap-s S]
        [--synthetic]
    python f1_t3_grid_dinov2ref.py --finalize --pulled DIR --out DIR \
        --kernel-slug <slug> --kernel-version N [--scores-dir DIR]
    python f1_t3_grid_dinov2ref.py --token-scan --paths <paths...> --out FILE
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import ast
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import rob_engine as E  # noqa: E402
import rob_grid_kernel as K  # noqa: E402

BANNER = K.BANNER
STAMP = K.STAMP
PROTOCOL_BANNER = "Paper 0, frozen protocol v1.0; pre-specified analysis"
TASK_ID = "p0-fix1-t3"
USER = K.USER

DEFAULT_PROTOCOL_PATH = "paper0/PROTOCOL.md"
DEFAULT_FREEZE_PATH = "paper0/FREEZE.txt"
CHANGE_RECORD_PATH = "runs/paper0/fix1-t2/change_record.json"
FIX1T1_MANIFEST_PATH = "runs/paper0/fix1-t1/out/p0f1_manifest.json"

# Caps: 1.15 CPU-h cumulative across versions = 4,140 s in-kernel wall.
CAP_S = 4140.0
HARD_MAX_S = 2400.0
SESSION_TIMEOUT_S = 2700
# ~70 s/config measured on the DINOv2 grid (rob-t5: 68.3 s mean, with the
# superseded per-config bootstrap; fix1 configs skip that bootstrap and add
# one protocol bootstrap per pooling, ~300 s each by local benchmark).
EST_PER_CONFIG_S = 70.0
EST_PROTOCOL_BOOT_S = 300.0

BACKBONE_NAME = "dinov2ref"
FEATURE_DIM = 768
FEATURE_KEY = "embed"
FEATURE_FILE_NAME = "features_dinov2ref.npz"
FEATURE_DATASET_REF = K.FIX1_DINOV2REF_DATASET_REF
FEATURE_BYTES = 7072020
FEATURE_SHA256 = (
    "becf7696a3b45ac25030a3654e0645bdbbe9d800e7361bdbac1c3f3311f37632"
)
METADATA_BYTES = K.METADATA_BYTES
METADATA_SHA256 = K.METADATA_SHA256
MIRROR_DATASET_REF = K.MIRROR_DATASET_REF
SEEN_SALT = "b3-fold"
SEEN_LABEL = "SEEN, excluded from primary"
PRIMARY_POOLING = "max"
PRIMARY_SALTS = list(E.PROTOCOL_BOOT_SALTS)
PRIMARY_CONFIG_ID = E.config_id_of(BACKBONE_NAME, SEEN_SALT, PRIMARY_POOLING)
PRIMARY_DEFINITION = (
    "dinov2ref x max pooling: mean over p0-split-01..10 of delta_select "
    "(protocol bootstrap __dinov2ref__max.json); b3-fold is SEEN, "
    "excluded from primary"
)

# Post-change pins from runs/paper0/fix1-t2/change_record.json.
ENGINE_PINS = {
    "rob_engine.py": (
        "ba69d8cdf5546273aa178cb8ce983d8e3d2afc24d2f5f4f00d8aecb24c9409de"
    ),
    "rob_grid_kernel.py": (
        "1a98836dd4452d3aff3463d5d08980a5a1a60a9e7e0014ff1e67ee393330aba2"
    ),
}
TEST_PINS = {
    "test_rob_engine.py": (
        "758abbd6a0054cd40d07d0fd7318ce6b62197ab30ec621dcbd5e373bdb83b2bc"
    ),
    "test_rob_grid_kernel.py": (
        "4344a1868288f300e6fa2ecd3f7971dbbbd18801f4d309790ac48130cdca4e29"
    ),
}

SALTS = list(E.SALTS)
POOLINGS = list(E.POOLINGS)
EXPECTED_CONFIG_IDS = [E.config_id_of(BACKBONE_NAME, s, p)
                       for s in SALTS for p in POOLINGS]

CONFIG_ID_RE = re.compile(
    r"^dinov2ref__(?:b3-fold|p0-split-(?:0[1-9]|10))__(?:max|mean)$")

REFERENCE_ARM_COUNTS = {
    arm: dict(vals) for arm, vals in E.EXPECTED_ARM_COUNTS.items()
}

REQUIRED_RESULT_KEYS = (
    "banner", "stamp", "task", "config_id", "backbone", "salt", "pooling",
    "status", "protocol_sha256", "freeze_sha256", "metadata_sha256",
    "features_sha256", "feature_dim", "n_boot", "seed", "alpha",
    "arm_counts", "arms", "primary_delta_select", "secondary_deltas",
    "mechanism", "method", "data", "per_config_bootstrap",
)

PROTOCOL_BOOT_FILES = [
    "protocol_bootstrap__%s__%s.json" % (BACKBONE_NAME, p) for p in POOLINGS]


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _repo_root() -> Path:
    return _HERE.parents[2]


def _resolve(path) -> Path:
    """Resolve a default relative path against cwd, then the repo root."""
    p = Path(path)
    if p.is_absolute():
        return p
    if p.exists():
        return p
    alt = _repo_root() / p
    return alt if alt.exists() else p


def _write_json_atomic(path, obj) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, str(path))
    return E.sha256_file(path)


def _write_text_atomic(path, text: str) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, str(path))
    return E.sha256_file(path)


# --------------------------------------------------------------------------- #
# Input pin checks (verify before launch; refuse on mismatch)
# --------------------------------------------------------------------------- #
def check_engine_pins(module_dir=None,
                      change_record_path=CHANGE_RECORD_PATH) -> dict:
    """Refuse unless live engine/kernel hashes equal the post-change pins."""
    md = Path(module_dir or _HERE).resolve()
    files = {}
    for rel, want in ENGINE_PINS.items():
        p = md / rel
        if not p.is_file():
            raise E.EvalError("engine_pin_missing", {"file": rel})
        got = E.sha256_file(p)
        files[rel] = {"sha256": got, "expected": want, "ok": got == want}
        if got != want:
            raise E.EvalError("engine_pin_mismatch",
                              {"file": rel, "observed": got,
                               "expected": want})
    rec = {"files": files, "change_record": None}
    crp = None
    if change_record_path is not None:
        crp = _resolve(change_record_path)
        if not crp.is_file():
            raise E.EvalError("change_record_missing", {"present": False})
        cr = json.loads(crp.read_text(encoding="utf-8"))
        post = cr.get("post_change_files") or {}
        for rel, want in list(ENGINE_PINS.items()) + list(TEST_PINS.items()):
            got = (post.get(rel) or {}).get("sha256")
            if got != want:
                raise E.EvalError("change_record_pin_mismatch",
                                  {"file": rel, "observed": got,
                                   "expected": want})
        rec["change_record"] = {
            "path": str(crp), "sha256": E.sha256_file(crp), "ok": True}
    rec["ok"] = True
    return rec


def check_feature_pins(manifest_path=FIX1T1_MANIFEST_PATH) -> dict:
    """Refuse unless the p0-fix1-t1 manifest matches the pinned feature file."""
    mp = _resolve(manifest_path)
    if not mp.is_file():
        raise E.EvalError("feature_manifest_missing", {"present": False})
    m = json.loads(mp.read_text(encoding="utf-8"))
    ff = m.get("feature_file") or {}
    ds = m.get("dataset") or {}
    checks = [
        ("feature_file.name", ff.get("name"), FEATURE_FILE_NAME),
        ("feature_file.bytes", ff.get("bytes"), FEATURE_BYTES),
        ("feature_file.sha256", ff.get("sha256"), FEATURE_SHA256),
        ("dim", m.get("dim"), FEATURE_DIM),
        ("dataset.slug", ds.get("slug"), FEATURE_DATASET_REF),
        ("dataset.verified_private", ds.get("verified_private"), True),
    ]
    for field, observed, expected in checks:
        if observed != expected:
            raise E.EvalError("feature_pin_mismatch",
                              {"field": field, "observed": observed,
                               "expected": expected})
    return {
        "ok": True,
        "manifest_path": str(mp),
        "manifest_sha256": E.sha256_file(mp),
        "feature_file": {"name": FEATURE_FILE_NAME, "bytes": FEATURE_BYTES,
                         "sha256": FEATURE_SHA256},
        "dim": FEATURE_DIM,
        "dataset": dict(ds),
        "feature_key": FEATURE_KEY,
    }


# --------------------------------------------------------------------------- #
# Backbone config for the dinov2ref shard + cap/projection
# --------------------------------------------------------------------------- #
def remaining_cap_s(elapsed_prev_s=0.0, cap_s=CAP_S) -> float:
    elapsed = float(elapsed_prev_s)
    if elapsed < 0:
        raise E.EvalError("elapsed_prev_s_invalid", {"elapsed": elapsed})
    rem = float(cap_s) - elapsed
    if rem <= 0.0:
        raise E.EvalError("cap_exhausted",
                          {"cap_s": float(cap_s), "elapsed_prev_s": elapsed})
    return rem


def version_wall_cap_s(elapsed_prev_s=0.0, cap_s=CAP_S,
                       hard_max_s=HARD_MAX_S) -> float:
    return float(min(float(hard_max_s),
                     remaining_cap_s(elapsed_prev_s, cap_s)))


def dinov2ref_shard_config(*, elapsed_prev_s: float = 0.0,
                           cap_s: float = CAP_S,
                           hard_max_s: float = HARD_MAX_S,
                           session_timeout_seconds: int = SESSION_TIMEOUT_S,
                           wall_cap_s=None, n_boot=None, seed=None,
                           alpha=None, protocol_boot_n=None) -> dict:
    """Backbone config for the 22-config dinov2ref shard (fix1 schema)."""
    cfg = K.fix1_backbone_config(
        BACKBONE_NAME, feature_sha256=FEATURE_SHA256, file_bytes=FEATURE_BYTES,
        file_name=FEATURE_FILE_NAME, feature_key=FEATURE_KEY,
        salts=list(SALTS), poolings=list(POOLINGS),
        n_boot=(E.N_BOOT if n_boot is None else int(n_boot)),
        protocol_boot_n=(E.PROTOCOL_BOOT_N if protocol_boot_n is None
                         else int(protocol_boot_n)),
        per_config_bootstrap=False)
    timeout = int(session_timeout_seconds)
    if timeout < 1 or timeout > K.MAX_SESSION_TIMEOUT_S:
        raise E.EvalError("t3_session_timeout_invalid", {"value": timeout})
    cfg["session_timeout_seconds"] = timeout
    wall = (version_wall_cap_s(elapsed_prev_s, cap_s, hard_max_s)
            if wall_cap_s is None else float(wall_cap_s))
    if wall <= 0.0 or wall > float(timeout) or wall > float(hard_max_s):
        raise E.EvalError("t3_wall_cap_invalid",
                          {"wall_cap_s": wall, "timeout": timeout})
    cfg["wall_cap_s"] = wall
    if seed is not None:
        cfg["seed"] = int(seed)
    if alpha is not None:
        cfg["alpha"] = float(alpha)
    cfg = K.validate_backbone_config(cfg)
    pins_ok = (
        cfg["name"] == BACKBONE_NAME
        and cfg["dim"] == FEATURE_DIM
        and cfg["feature_key"] == FEATURE_KEY
        and cfg["file_bytes"] == FEATURE_BYTES
        and cfg["file_sha256"] == FEATURE_SHA256
        and cfg["n_done_key"] is None
        and cfg["expected_shape"] == [E.N_IMAGES, FEATURE_DIM]
        and cfg["dataset_sources"] == [MIRROR_DATASET_REF, FEATURE_DATASET_REF]
        and cfg["kernel_sources"] == []
        and cfg["feature_file_glob"][0]
        == FEATURE_DATASET_REF.split("/")[-1] + "/" + FEATURE_FILE_NAME
        and cfg["salts"] == SALTS and cfg["poolings"] == POOLINGS
        and cfg["max_iter"] == E.MAX_ITER and cfg["gtol"] == E.GTOL
        and cfg["ftol"] == E.FTOL
        and cfg["per_config_bootstrap"] is False
        and cfg["protocol_boot_n"] == E.PROTOCOL_BOOT_N
        and cfg["seed"] == E.PROTOCOL_BOOT_SEED
        and cfg["alpha"] == E.ALPHA
    )
    if not pins_ok:
        raise E.EvalError("t3_pin_mismatch", {})
    return cfg


def projection_check(cfg, *, elapsed_prev_s: float = 0.0,
                     est_per_config_s: float = EST_PER_CONFIG_S,
                     est_bootstrap_s: float = EST_PROTOCOL_BOOT_S,
                     cap_s: float = CAP_S) -> dict:
    """STOP when the honest projection exceeds the remaining cap."""
    if float(est_per_config_s) <= 0.0:
        raise E.EvalError("est_per_config_s_invalid",
                          {"value": float(est_per_config_s)})
    if float(est_bootstrap_s) < 0.0:
        raise E.EvalError("est_bootstrap_s_invalid",
                          {"value": float(est_bootstrap_s)})
    rem = remaining_cap_s(elapsed_prev_s, cap_s)
    n = len(K.enumerate_grid_configs(cfg))
    n_boot = len(cfg["poolings"]) if int(cfg.get("protocol_boot_n", 0)) > 0 \
        else 0
    projected = float(n) * float(est_per_config_s) \
        + float(n_boot) * float(est_bootstrap_s)
    would_exceed = bool(projected > rem)
    rec = {
        "n_configs": int(n),
        "est_per_config_s": float(est_per_config_s),
        "est_bootstrap_s": float(est_bootstrap_s),
        "n_protocol_bootstraps": int(n_boot),
        "projected_total_s": projected,
        "cap_s": float(cap_s),
        "elapsed_prev_s": float(elapsed_prev_s),
        "remaining_cap_s": rem,
        "wall_cap_s": float(cfg["wall_cap_s"]),
        "would_exceed": would_exceed,
    }
    if would_exceed:
        raise E.EvalError("projection_exceeds_cap", rec)
    return rec


# --------------------------------------------------------------------------- #
# Kernel emitter (reuses fix1 kernel template + payload builder, task p0-fix1-t3)
# --------------------------------------------------------------------------- #
def emit_shard(out_dir, *, kernel_slug, protocol_path=DEFAULT_PROTOCOL_PATH,
               freeze_path=DEFAULT_FREEZE_PATH, synthetic=False,
               elapsed_prev_s=0.0, est_per_config_s=EST_PER_CONFIG_S,
               est_bootstrap_s=EST_PROTOCOL_BOOT_S, wall_cap_s=None,
               module_dir=None, check_projection=True, task_id=TASK_ID,
               change_record_path=CHANGE_RECORD_PATH,
               feature_manifest_path=FIX1T1_MANIFEST_PATH,
               check_pins=True) -> dict:
    slug = str(kernel_slug or "").strip()
    if not slug:
        raise E.EvalError("kernel_slug_required", {})
    engine_pins = None
    feature_pins = None
    if check_pins:
        engine_pins = check_engine_pins(module_dir, change_record_path)
        feature_pins = check_feature_pins(feature_manifest_path)
    cfg = dinov2ref_shard_config(elapsed_prev_s=elapsed_prev_s,
                                 wall_cap_s=wall_cap_s)
    proj = None
    if check_projection:
        proj = projection_check(cfg, elapsed_prev_s=elapsed_prev_s,
                                est_per_config_s=est_per_config_s,
                                est_bootstrap_s=est_bootstrap_s)
    freeze_info = None
    if synthetic:
        pp = Path(protocol_path)
        psha = E.sha256_bytes(pp.read_bytes()) if pp.is_file() else "0" * 64
        protocol_sha256, freeze_sha256 = psha, psha
        freeze_verified = False
    else:
        freeze_info = E.verify_freeze(freeze_path=freeze_path,
                                      protocol_path=protocol_path)
        protocol_sha256 = freeze_info["protocol_sha256"]
        freeze_sha256 = freeze_info["freeze_sha256"]
        freeze_verified = True
    embed = K.build_embed(
        cfg, protocol_sha256=protocol_sha256, freeze_sha256=freeze_sha256,
        kernel_slug=slug, synthetic=synthetic, freeze_verified=freeze_verified,
        module_dir=module_dir, wall_cap_s=float(cfg["wall_cap_s"]),
        task_id=task_id)
    text = (K.KERNEL_TEMPLATE
            .replace("__BANNER__", repr(BANNER))
            .replace("__STAMP__", repr(STAMP))
            .replace("__EMBED__", repr(json.dumps(embed, sort_keys=True))))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    main_path = out_dir / "main.py"
    main_sha = _write_text_atomic(main_path, text)
    meta = K.kernel_metadata(slug, cfg)
    meta_sha = _write_json_atomic(out_dir / "kernel-metadata.json", meta)
    return {
        "dir": str(out_dir),
        "task": str(task_id),
        "kernel_slug": slug,
        "main_sha256": main_sha,
        "metadata_sha256": meta_sha,
        "payload_pins": {rel: {"sha256": m["sha256"], "bytes": m["bytes"]}
                         for rel, m in embed["payload"].items()},
        "metadata": meta,
        "embed_pins": {
            "task": embed["task"],
            "protocol_sha256": embed["protocol_sha256"],
            "freeze_sha256": embed["freeze_sha256"],
            "freeze_verified": embed["freeze_verified"],
            "synthetic": embed["synthetic"],
            "enforce_pins": embed["enforce_pins"],
            "metadata_pins": embed["metadata_pins"],
            "wall_cap_s": embed["wall_cap_s"],
            "n_configs": embed["n_configs"],
            "grid": embed["grid"],
        },
        "freeze": freeze_info,
        "config_ids": [c["config_id"] for c in K.enumerate_grid_configs(cfg)],
        "projection": proj,
        "wall_cap_s": float(cfg["wall_cap_s"]),
        "elapsed_prev_s": float(elapsed_prev_s),
        "engine_pins": engine_pins,
        "feature_pins": feature_pins,
    }


def dry_run(out_root, *, kernel_slug, protocol_path=DEFAULT_PROTOCOL_PATH,
            freeze_path=DEFAULT_FREEZE_PATH, synthetic=False,
            elapsed_prev_s=0.0, est_per_config_s=EST_PER_CONFIG_S,
            est_bootstrap_s=EST_PROTOCOL_BOOT_S, module_dir=None,
            change_record_path=CHANGE_RECORD_PATH,
            feature_manifest_path=FIX1T1_MANIFEST_PATH) -> dict:
    import py_compile
    import tempfile
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    kdir = out_root / "kernel"
    rec = emit_shard(kdir, kernel_slug=kernel_slug,
                     protocol_path=protocol_path, freeze_path=freeze_path,
                     synthetic=synthetic, elapsed_prev_s=elapsed_prev_s,
                     est_per_config_s=est_per_config_s,
                     est_bootstrap_s=est_bootstrap_s, module_dir=module_dir,
                     change_record_path=change_record_path,
                     feature_manifest_path=feature_manifest_path)
    with tempfile.TemporaryDirectory() as td:
        py_compile.compile(str(kdir / "main.py"),
                           cfile=os.path.join(td, "main.pyc"), doraise=True)
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    rt = K.payload_roundtrip_check(rec, module_dir=module_dir)
    scan_paths = [kdir, Path(__file__).resolve()]
    for rel in K.PAYLOAD_FILES:
        scan_paths.append((Path(module_dir) if module_dir else _HERE) / rel)
    scan = K.token_shape_scan_paths(scan_paths)
    cfg = dinov2ref_shard_config(elapsed_prev_s=elapsed_prev_s)
    text = (kdir / "main.py").read_text(encoding="utf-8")
    m = re.search(r"^EMBED = json\.loads\((.*)\)$", text, flags=re.M)
    embed = json.loads(ast.literal_eval(m.group(1))) if m else {}
    pins = rec["embed_pins"]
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
        "config_ids_exact": rec["config_ids"] == EXPECTED_CONFIG_IDS,
        "task": pins["task"],
        "synthetic": bool(synthetic),
        "payload_roundtrip": rt,
        "token_scan": scan,
        "embed_protocol_sha256": pins["protocol_sha256"],
        "embed_freeze_sha256": pins["freeze_sha256"],
        "embed_freeze_verified": pins["freeze_verified"],
        "embed_metadata_pins": pins["metadata_pins"],
        "embed_wall_cap_s": pins["wall_cap_s"],
        "embed_grid_salts": embed.get("grid", {}).get("salts"),
        "embed_grid_poolings": embed.get("grid", {}).get("poolings"),
        "embed_payload_files": sorted(embed.get("payload", {}).keys()),
        "banner_stamp_in_main": bool(BANNER in text and STAMP in text),
        "engine_pins": rec["engine_pins"],
        "feature_pins": rec["feature_pins"],
    }
    pins_exact = (
        pins["task"] == TASK_ID
        and pins["metadata_pins"] == {"bytes": METADATA_BYTES,
                                      "sha256": METADATA_SHA256}
        and pins["wall_cap_s"] == float(cfg["wall_cap_s"])
        and checks["embed_grid_salts"] == SALTS
        and checks["embed_grid_poolings"] == POOLINGS
        and checks["embed_payload_files"] == sorted(K.PAYLOAD_FILES)
        and checks["banner_stamp_in_main"]
        and rec["engine_pins"] is not None
        and rec["engine_pins"].get("ok") is True
        and rec["feature_pins"] is not None
        and rec["feature_pins"].get("ok") is True
    )
    if synthetic:
        freeze_ok = (pins["synthetic"] is True
                     and pins["freeze_verified"] is False)
    else:
        freeze_ok = (pins["synthetic"] is False
                     and pins["freeze_verified"] is True
                     and rec["freeze"] is not None
                     and rec["freeze"].get("ok") is True
                     and pins["protocol_sha256"] == pins["freeze_sha256"]
                     == rec["freeze"]["protocol_sha256"]
                     == E.sha256_bytes(Path(protocol_path).read_bytes()))
    checks["freeze_pins_ok"] = bool(freeze_ok)
    checks["pins_exact"] = bool(pins_exact)
    checks["ok"] = bool(
        checks["compiles"] and checks["is_private"]
        and checks["enable_gpu"] is False and checks["enable_tpu"] is False
        and checks["enable_internet"] is False
        and checks["kernel_type"] == "script" and checks["language"] == "python"
        and checks["session_timeout_le_2700"]
        and checks["id"] == USER + "/" + str(kernel_slug)
        and checks["title"] == str(kernel_slug)
        and checks["dataset_sources"] == cfg["dataset_sources"]
        and checks["kernel_sources"] == cfg["kernel_sources"]
        and checks["competition_sources"] == []
        and checks["config_ids_exact"] and checks["n_configs"] == \
        EXPECTED_CONFIG_IDS
        and checks["freeze_pins_ok"] and checks["pins_exact"]
        and rt.get("ok") and scan.get("credential_hits") == 0)
    record = {
        "banner": BANNER, "stamp": STAMP, "protocol_banner": PROTOCOL_BANNER,
        "task": TASK_ID, "kernel_slug": str(kernel_slug), "dry_run": True,
        "synthetic": bool(synthetic), "recorded_utc": _utc(),
        "elapsed_prev_s": float(elapsed_prev_s),
        "projection": rec["projection"],
        "freeze": rec["freeze"],
        "protocol_sha256": pins["protocol_sha256"],
        "freeze_sha256": pins["freeze_sha256"],
        "engine_pins": rec["engine_pins"],
        "feature_pins": rec["feature_pins"],
        "kernel": rec, "checks": checks,
    }
    _write_json_atomic(out_root / "build_record.json", record)
    return record


# --------------------------------------------------------------------------- #
# Pull verification, reference check, finalize
# --------------------------------------------------------------------------- #
def _manifest_paths(root) -> list:
    cands = [Path(root) / "out" / "manifest.json",
             Path(root) / "manifest.json"]
    return [p for p in cands if p.is_file()]


def _out_json_dir(root) -> Path:
    return Path(root) / "out" if (Path(root) / "out").is_dir() else Path(root)


def _is_hex64(s) -> bool:
    return isinstance(s, str) and bool(
        re.compile(r"^[0-9a-fA-F]{64}$").match(s))


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) \
        and bool(np.isfinite(float(x)))


def _check_mechanism(obj):
    mech = obj.get("mechanism")
    if not isinstance(mech, dict):
        return "mechanism missing"
    if mech.get("identity_applicable") is not True:
        return "mechanism identity not applicable"
    res = mech.get("identity_residual")
    if not _finite(res) or abs(float(res)) > float(E.MECHANISM_TOL):
        return "mechanism identity residual > tolerance (%s)" % (res,)
    return None


def _check_config_consistency(obj):
    problems = []
    arms = obj.get("arms") or {}
    auroc = {}
    for arm in E.SCORE_ARMS:
        entry = arms.get(arm)
        if not isinstance(entry, dict):
            problems.append("arm missing: " + arm)
            continue
        val = entry.get("auroc")
        if not _finite(val) or not (0.0 <= float(val) <= 1.0):
            problems.append("arm auroc invalid: " + arm)
        else:
            auroc[arm] = float(val)
    if len(auroc) != len(E.SCORE_ARMS):
        return problems
    primary = obj.get("primary_delta_select") or {}
    secondary = obj.get("secondary_deltas") or {}
    d_img = (secondary.get("delta_images") or {}).get("point")
    d_trn = (secondary.get("delta_train") or {}).get("point")
    d_sel = primary.get("point")
    for name, val in (("delta_select", d_sel), ("delta_images", d_img),
                      ("delta_train", d_trn)):
        if not _finite(val):
            problems.append("delta invalid: " + name)
    if problems:
        return problems
    tol = 1e-9
    if abs(float(d_sel) - (auroc["A"] - auroc["A_restricted"])) > tol:
        problems.append("delta_select != A - A_restricted")
    if abs(float(d_img) - (auroc["A_restricted"] - auroc["B"])) > tol:
        problems.append("delta_images != A_restricted - B")
    if abs(float(d_trn) - (auroc["B"] - auroc["C"])) > tol:
        problems.append("delta_train != B - C")
    decomp = secondary.get("decomposition") or {}
    if decomp.get("within_tolerance") is not True:
        problems.append("decomposition not within tolerance")
    if abs(float(decomp.get("abs_error", 1.0))) > float(
            E.DECOMPOSITION_TOL):
        problems.append("decomposition abs_error > tolerance")
    return problems


def verify_pulled(pulled_root, expected_ids=None) -> dict:
    """Allowlist + manifest sha256 + aggregate guard + score/bootstrap checks."""
    expected_ids = list(expected_ids or EXPECTED_CONFIG_IDS)
    root = Path(pulled_root)
    problems = []
    checks = {}
    files = {}
    score_problems = []
    pb_problems = []

    allow = K.check_pull_allowlist(root)
    checks["allowlist_ok"] = bool(allow["ok"])
    problems.extend("allowlist: " + p for p in allow.get("problems", []))

    mpaths = _manifest_paths(root)
    checks["manifest_unique"] = len(mpaths) == 1
    if len(mpaths) != 1:
        problems.append("manifest_count=%d" % len(mpaths))
    manifest = None
    manifest_sha = None
    if len(mpaths) == 1:
        try:
            manifest = json.loads(mpaths[0].read_text(encoding="utf-8"))
            manifest_sha = E.sha256_file(mpaths[0])
        except (OSError, ValueError) as exc:
            problems.append("manifest_unreadable: %s" % type(exc).__name__)
    checks["manifest_present"] = manifest is not None
    out_dir = _out_json_dir(root)

    protocol_info = {}
    if isinstance(manifest, dict):
        checks["manifest_banner_stamp"] = bool(
            manifest.get("banner") == BANNER
            and manifest.get("stamp") == STAMP)
        checks["manifest_task"] = manifest.get("task") == TASK_ID
        checks["manifest_backbone"] = manifest.get("backbone") == BACKBONE_NAME
        checks["manifest_n_configs"] = int(
            manifest.get("n_configs", -1)) == len(expected_ids)
        checks["manifest_all_complete"] = manifest.get("all_complete") is True
        checks["manifest_failed_empty"] = manifest.get("failed") == []
        checks["manifest_no_deadline_miss"] = (
            manifest.get("not_run_deadline") == [])
        checks["manifest_wall_not_over_cap"] = (
            manifest.get("wall_over_cap") is False)
        checks["manifest_aggregate_only"] = (
            E.assert_aggregate_only(manifest) == [])
        checks["manifest_per_config_bootstrap_false"] = (
            manifest.get("per_config_bootstrap") is False)
        checks["manifest_protocol_boot_n"] = (
            int(manifest.get("protocol_boot_n", -1)) == E.PROTOCOL_BOOT_N)
        checks["manifest_protocol_freeze_equal"] = bool(
            manifest.get("protocol_sha256") is not None
            and manifest.get("protocol_sha256")
            == manifest.get("freeze_sha256")
            and _is_hex64(manifest.get("protocol_sha256")))
        for k in ("manifest_banner_stamp", "manifest_task",
                  "manifest_backbone", "manifest_n_configs",
                  "manifest_all_complete", "manifest_failed_empty",
                  "manifest_no_deadline_miss", "manifest_wall_not_over_cap",
                  "manifest_aggregate_only",
                  "manifest_per_config_bootstrap_false",
                  "manifest_protocol_boot_n",
                  "manifest_protocol_freeze_equal"):
            if not checks[k]:
                problems.append("check failed: " + k)
        entries = {}
        for e in manifest.get("configs", []):
            if isinstance(e, dict) and e.get("config_id"):
                entries[str(e["config_id"])] = e
        checks["manifest_entries_count"] = len(entries) == len(expected_ids)
        if not checks["manifest_entries_count"]:
            problems.append("manifest entries=%d" % len(entries))
        protocol_info = manifest.get("protocol_bootstrap") or {}
        if not isinstance(protocol_info, dict):
            protocol_info = {}
        manifest_event_sha = manifest.get("events_sha256")
        manifest_event_bytes = manifest.get("events_bytes")
    else:
        entries = {}
        manifest_event_sha = None
        manifest_event_bytes = None

    # events.jsonl
    ev_path = out_dir / "events.jsonl"
    ev_exists = ev_path.is_file()
    checks["events_present"] = ev_exists
    if not ev_exists:
        problems.append("events.jsonl missing")
    else:
        ev_bytes = ev_path.read_bytes()
        ev_sha = E.sha256_bytes(ev_bytes)
        checks["events_sha_matches_manifest"] = bool(
            manifest_event_sha is not None and ev_sha == manifest_event_sha)
        checks["events_bytes_matches_manifest"] = bool(
            manifest_event_bytes is not None
            and len(ev_bytes) == int(manifest_event_bytes))
        if not checks["events_sha_matches_manifest"]:
            problems.append("events sha256 mismatch vs manifest")
        if not checks["events_bytes_matches_manifest"]:
            problems.append("events bytes mismatch vs manifest")
        ev_problems = 0
        n_lines = 0
        for line in ev_bytes.decode("utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            n_lines += 1
            try:
                ev = json.loads(line)
            except ValueError:
                ev_problems += 1
                continue
            if not isinstance(ev, dict):
                ev_problems += 1
                continue
            if E.assert_aggregate_only(ev):
                ev_problems += 1
            if ev.get("task") != TASK_ID or ev.get("banner") != BANNER:
                ev_problems += 1
        checks["events_aggregate_only"] = ev_problems == 0 and n_lines > 0
        checks["events_n_lines"] = n_lines
        if not checks["events_aggregate_only"]:
            problems.append("events guard problems=%d lines=%d"
                            % (ev_problems, n_lines))
        files["out/events.jsonl"] = {
            "bytes": len(ev_bytes), "sha256": ev_sha,
            "manifest_sha256": manifest_event_sha,
            "sha_matches_manifest": checks["events_sha_matches_manifest"]}

    # the 22 config JSONs
    all_configs_ok = True
    cfg_objs = {}
    for cid in expected_ids:
        p = out_dir / (cid + ".json")
        if not p.is_file():
            problems.append("missing config json: " + cid)
            all_configs_ok = False
            continue
        raw_sha = E.sha256_file(p)
        size = int(p.stat().st_size)
        ent = entries.get(cid)
        want_sha = ent.get("json_sha256") if isinstance(ent, dict) else None
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            problems.append("unparseable config json: " + cid)
            all_configs_ok = False
            continue
        cfg_objs[cid] = obj
        guard = E.assert_aggregate_only(obj)
        missing_keys = [k for k in REQUIRED_RESULT_KEYS if k not in obj]
        ok_sha = bool(want_sha is not None and raw_sha == want_sha)
        ok_status = obj.get("status") == "OK"
        parts = cid.split("__")
        ok_id = (obj.get("config_id") == cid
                 and obj.get("backbone") == BACKBONE_NAME
                 and obj.get("salt") == parts[1]
                 and obj.get("pooling") == parts[2])
        ok_task = obj.get("task") == TASK_ID
        ok_bs = obj.get("banner") == BANNER and obj.get("stamp") == STAMP
        ok_ent_status = bool(
            isinstance(ent, dict)
            and ent.get("status") in ("OK", "SKIP_COMPLETED"))
        ok_pcb = obj.get("per_config_bootstrap") is False
        mech_problem = _check_mechanism(obj)
        consistency = _check_config_consistency(obj)
        primary = obj.get("primary_delta_select") or {}
        ok_superseded = (primary.get("superseded_not_protocol_ci") is True
                         and "protocol_bootstrap" in str(
                             primary.get("protocol_ci_source", "")))
        ok_pins = (
            obj.get("protocol_sha256") is not None
            and obj.get("protocol_sha256") == obj.get("freeze_sha256")
            and _is_hex64(obj.get("protocol_sha256"))
            and _is_hex64(obj.get("features_sha256"))
            and _is_hex64(obj.get("metadata_sha256"))
            and int(obj.get("feature_dim", -1)) > 0
        )
        ok = (ok_sha and ok_status and ok_id and ok_task and ok_bs
              and not guard and not missing_keys and ok_ent_status
              and entries.get(cid) is not None and ok_pcb
              and mech_problem is None and not consistency
              and ok_superseded and ok_pins)
        if not ok:
            all_configs_ok = False
            if not ok_sha:
                problems.append("sha256 mismatch vs manifest: " + cid)
            if not ok_status:
                problems.append("status not OK: " + cid)
            if guard:
                problems.append("aggregate guard: %s %s" % (cid, guard[:3]))
            if missing_keys:
                problems.append("missing keys: %s %s" % (cid, missing_keys))
            if not ok_ent_status or entries.get(cid) is None:
                problems.append("manifest entry bad: " + cid)
            if not (ok_id and ok_task and ok_bs):
                problems.append("identity/banner/stamp: " + cid)
            if not ok_pcb:
                problems.append("per_config_bootstrap not False: " + cid)
            if mech_problem:
                problems.append("mechanism: %s %s" % (cid, mech_problem))
            if consistency:
                problems.append("consistency: %s %s" % (cid, consistency[:3]))
            if not ok_superseded:
                problems.append("superseded tag: " + cid)
            if not ok_pins:
                problems.append("pins invalid: " + cid)
        files["out/" + cid + ".json"] = {
            "bytes": size, "sha256": raw_sha, "manifest_sha256": want_sha,
            "sha_matches_manifest": ok_sha, "status": obj.get("status")}
    checks["all_22_configs_ok"] = bool(
        all_configs_ok and len(expected_ids) == len(EXPECTED_CONFIG_IDS))

    # label-free score files: exact set, schema/row counts, sha vs manifest
    scores_dir = out_dir / "scores"
    present_scores = sorted(f.name for f in scores_dir.glob("*.csv.gz")) \
        if scores_dir.is_dir() else []
    expected_score_names = sorted(cid + ".csv.gz" for cid in expected_ids)
    checks["score_files_exact_set"] = present_scores == expected_score_names
    if not checks["score_files_exact_set"]:
        score_problems.append("score files set mismatch: present=%d expected=%d"
                              % (len(present_scores),
                                 len(expected_score_names)))
    n_scores_ok = 0
    for cid in expected_ids:
        sf = scores_dir / (cid + ".csv.gz")
        if not sf.is_file():
            score_problems.append("missing score file: " + cid)
            continue
        parts = cid.split("__")
        try:
            info = E.verify_score_file(sf, expected_backbone=BACKBONE_NAME,
                                       expected_pooling=parts[2],
                                       expected_salt=parts[1])
        except Exception as exc:  # noqa: BLE001 (fail-closed on corrupt file)
            code = getattr(exc, "code", type(exc).__name__)
            score_problems.append("score verify failed: %s %s"
                                  % (cid, code))
            continue
        sfe = (entries.get(cid) or {}).get("score_file") or {}
        want_sha = sfe.get("sha256")
        ok_sha = bool(want_sha is not None and want_sha == info["sha256"])
        if not ok_sha:
            score_problems.append("score sha mismatch vs manifest: " + cid)
        ok_rows = True
        obj = cfg_objs.get(cid)
        if isinstance(obj, dict):
            ac = obj.get("arm_counts") or {}
            for arm in E.SCORE_ARMS:
                want_n = int((ac.get(arm) or {}).get("n_patients", -1))
                if want_n >= 0 and info["arm_counts"].get(arm) != want_n:
                    ok_rows = False
                    score_problems.append(
                        "score arm count mismatch: %s %s" % (cid, arm))
            if int(sfe.get("n_rows", -1)) >= 0 \
                    and int(sfe.get("n_rows")) != int(info["n_rows"]):
                ok_rows = False
                score_problems.append("score row count mismatch: " + cid)
        good = bool(ok_sha and ok_rows and sfe.get("verified") is True)
        if good:
            n_scores_ok += 1
        files["out/scores/" + sf.name] = {
            "bytes": info["bytes"], "sha256": info["sha256"],
            "manifest_sha256": want_sha, "sha_matches_manifest": ok_sha,
            "n_rows": info["n_rows"], "arm_counts": info["arm_counts"]}
    checks["all_score_files_ok"] = bool(
        n_scores_ok == len(expected_ids) and not score_problems)
    problems.extend("scores: " + p for p in score_problems)

    # protocol bootstrap JSONs (10 p0-split partitions only, seed 20261220)
    pb_ok = True
    for pooling in POOLINGS:
        fname = "protocol_bootstrap__%s__%s.json" % (BACKBONE_NAME, pooling)
        pf = out_dir / fname
        if not pf.is_file():
            pb_problems.append("missing " + fname)
            pb_ok = False
            continue
        raw_sha = E.sha256_file(pf)
        size = int(pf.stat().st_size)
        try:
            obj = json.loads(pf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pb_problems.append("unparseable " + fname)
            pb_ok = False
            continue
        guard = E.assert_aggregate_only(obj)
        local = []
        if guard:
            local.append("aggregate guard: %s" % (guard[:3],))
        if obj.get("banner") != BANNER or obj.get("stamp") != STAMP:
            local.append("banner/stamp")
        if obj.get("task") != TASK_ID:
            local.append("task")
        if obj.get("backbone") != BACKBONE_NAME:
            local.append("backbone")
        if obj.get("pooling") != pooling:
            local.append("pooling")
        if int(obj.get("n_draws", -1)) != E.PROTOCOL_BOOT_N:
            local.append("n_draws")
        if int(obj.get("seed", -1)) != E.PROTOCOL_BOOT_SEED:
            local.append("seed")
        if not _finite(obj.get("alpha")) \
                or abs(float(obj.get("alpha")) - E.ALPHA) > 1e-12:
            local.append("alpha")
        if obj.get("partition_salts") != PRIMARY_SALTS:
            local.append("partition_salts (must be 10 p0-split only)")
        if int(obj.get("n_patients_full", -1)) != E.N_PATIENTS:
            local.append("n_patients_full")
        if int(obj.get("n_patients_restricted", -1)) != E.N_BIOPSIED_PATIENTS:
            local.append("n_patients_restricted")
        estimands = obj.get("estimands")
        if not isinstance(estimands, dict) or set(estimands) != {
                "delta_select", "delta_images", "delta_train"}:
            local.append("estimands keys")
        else:
            for e in ("delta_select", "delta_images", "delta_train"):
                ent = estimands[e] or {}
                pt = ent.get("point")
                ci = ent.get("ci")
                n_used = ent.get("n_used")
                n_drop = ent.get("n_dropped")
                ppp = ent.get("per_partition_point")
                if not _finite(pt):
                    local.append("point " + e)
                if not (isinstance(ci, list) and len(ci) == 2
                        and all(_finite(v) for v in ci) and ci[0] <= ci[1]):
                    local.append("ci " + e)
                if not (isinstance(n_used, int) and isinstance(n_drop, int)
                        and n_used + n_drop == E.PROTOCOL_BOOT_N):
                    local.append("counts " + e)
                if not isinstance(ppp, dict) \
                        or sorted(ppp) != sorted(PRIMARY_SALTS) \
                        or not all(_finite(v) for v in ppp.values()):
                    local.append("per_partition_point " + e)
                elif _finite(pt):
                    mean_ppp = float(np.mean([float(ppp[s])
                                              for s in PRIMARY_SALTS]))
                    if abs(mean_ppp - float(pt)) > 1e-12:
                        local.append("point != mean(per_partition) " + e)
        downstream = obj.get("draw_spec")
        if not isinstance(downstream, dict) \
                or int(downstream.get("seed", -1)) != E.PROTOCOL_BOOT_SEED \
                or int(downstream.get("n_draws", -1)) != E.PROTOCOL_BOOT_N \
                or downstream.get("partitions") != PRIMARY_SALTS:
            local.append("draw_spec")
        pinfo = protocol_info.get(pooling) or {}
        want_sha = pinfo.get("sha256")
        ok_sha = bool(want_sha is not None and raw_sha == want_sha)
        if not ok_sha:
            local.append("sha256 mismatch vs manifest")
        if pinfo.get("status") != "ok" or pinfo.get("file") != fname:
            local.append("manifest protocol_bootstrap entry")
        if local:
            pb_ok = False
            pb_problems.append("%s: %s" % (fname, local[:4]))
        files["out/" + fname] = {
            "bytes": size, "sha256": raw_sha, "manifest_sha256": want_sha,
            "sha_matches_manifest": ok_sha}
    checks["protocol_bootstrap_ok"] = bool(pb_ok and not pb_problems)
    problems.extend("protocol_bootstrap: " + p for p in pb_problems)

    # unexpected extra JSONs in out/
    expected_names = {cid + ".json" for cid in expected_ids}
    expected_names.add("manifest.json")
    expected_names.update(PROTOCOL_BOOT_FILES)
    extras = sorted(f.name for f in out_dir.glob("*.json")
                    if f.name not in expected_names)
    checks["no_extra_json"] = extras == []
    if extras:
        problems.append("unexpected json files: %s" % extras[:5])
    # every non-log pulled file's sha recorded
    for rel in allow.get("files", []):
        if rel in files:
            continue
        f = root / rel
        files[rel] = {"bytes": int(f.stat().st_size),
                      "sha256": E.sha256_file(f),
                      "manifest_sha256": None,
                      "sha_matches_manifest": None,
                      "note": "log or manifest (no manifest sha reference)"}
    checks["manifest_sha256"] = manifest_sha
    ok = not problems and all(
        checks.get(k) is True for k in (
            "allowlist_ok", "manifest_unique", "manifest_present",
            "manifest_banner_stamp", "manifest_task", "manifest_backbone",
            "manifest_n_configs", "manifest_all_complete",
            "manifest_failed_empty", "manifest_no_deadline_miss",
            "manifest_wall_not_over_cap", "manifest_aggregate_only",
            "manifest_per_config_bootstrap_false",
            "manifest_protocol_boot_n", "manifest_protocol_freeze_equal",
            "manifest_entries_count", "events_present",
            "events_sha_matches_manifest",
            "events_bytes_matches_manifest", "events_aggregate_only",
            "all_22_configs_ok", "score_files_exact_set",
            "all_score_files_ok", "protocol_bootstrap_ok", "no_extra_json"))
    return {
        "ok": bool(ok), "checks": checks, "problems": problems,
        "files": files, "pulled_root": str(root),
        "expected_config_ids": list(expected_ids),
        "n_expected_configs": len(expected_ids),
    }


def reference_check(config_obj, *, protocol_sha256_now=None,
                    protocol_bootstrap_obj=None) -> dict:
    """Acceptance gate on dinov2ref__b3-fold__max (SEEN, excluded from primary).

    No prior AUROC reference exists for the new dinov2ref features; the gate
    asserts identity/pins/arm counts/consistency and the headline protocol
    bootstrap invariants (10 p0-split partitions, b3-fold excluded).
    """
    differences = []
    obj = config_obj if isinstance(config_obj, dict) else {}
    seq_checks = {
        "status_ok": obj.get("status") == "OK",
        "config_id_exact": obj.get("config_id") == PRIMARY_CONFIG_ID,
        "backbone_exact": obj.get("backbone") == BACKBONE_NAME,
        "salt_exact_seen": obj.get("salt") == SEEN_SALT,
        "pooling_exact": obj.get("pooling") == PRIMARY_POOLING,
        "feature_dim_exact": int(obj.get("feature_dim", -1)) == FEATURE_DIM,
        "features_sha256_exact": obj.get("features_sha256") == FEATURE_SHA256,
        "metadata_sha256_exact": obj.get("metadata_sha256") == METADATA_SHA256,
        "protocol_equals_freeze":
            obj.get("protocol_sha256") is not None
            and obj.get("protocol_sha256") == obj.get("freeze_sha256"),
        "per_config_bootstrap_false":
            obj.get("per_config_bootstrap") is False,
        "mechanism_identity_ok":
            _check_mechanism(obj) is None,
    }
    if protocol_sha256_now is not None:
        seq_checks["protocol_sha256_matches_now"] = (
            obj.get("protocol_sha256") == protocol_sha256_now)
    for k, v in seq_checks.items():
        if not v:
            differences.append(k)

    arm_counts = obj.get("arm_counts", {}) or {}
    counts_out = {}
    for arm, want in REFERENCE_ARM_COUNTS.items():
        got = arm_counts.get(arm, {}) or {}
        per = {}
        for field, wval in want.items():
            observed = got.get(field)
            good = observed == wval
            per[field] = {"observed": observed, "expected": wval,
                          "ok": bool(good)}
            if not good:
                differences.append("arm_counts.%s.%s" % (arm, field))
        counts_out[arm] = per
    counts_ok = all(v["ok"] for arm in counts_out.values()
                    for v in arm.values())

    arms = obj.get("arms", {}) or {}
    auroc_out = {}
    auroc = {}
    for arm in E.SCORE_ARMS:
        observed = (arms.get(arm, {}) or {}).get("auroc")
        good = _finite(observed) and 0.0 <= float(observed) <= 1.0
        auroc_out[arm] = {"observed": observed, "ok": bool(good)}
        if not good:
            differences.append("auroc.%s missing_or_invalid" % arm)
        else:
            auroc[arm] = float(observed)
    consistency = _check_config_consistency(obj)
    differences.extend(consistency)
    consistency_ok = not consistency and len(auroc) == len(E.SCORE_ARMS)

    mech = obj.get("mechanism") or {}
    mech_ok = _check_mechanism(obj) is None

    pb_checks = {
        "present": isinstance(protocol_bootstrap_obj, dict),
        "backbone": isinstance(protocol_bootstrap_obj, dict)
        and protocol_bootstrap_obj.get("backbone") == BACKBONE_NAME,
        "pooling": isinstance(protocol_bootstrap_obj, dict)
        and protocol_bootstrap_obj.get("pooling") == PRIMARY_POOLING,
        "ten_p0_split_only": isinstance(protocol_bootstrap_obj, dict)
        and protocol_bootstrap_obj.get("partition_salts") == PRIMARY_SALTS,
        "b3_fold_excluded": isinstance(protocol_bootstrap_obj, dict)
        and SEEN_SALT not in (protocol_bootstrap_obj.get("partition_salts")
                              or []),
        "seed": isinstance(protocol_bootstrap_obj, dict)
        and int(protocol_bootstrap_obj.get("seed", -1)) == E.PROTOCOL_BOOT_SEED,
        "n_draws": isinstance(protocol_bootstrap_obj, dict)
        and int(protocol_bootstrap_obj.get("n_draws", -1)) == E.PROTOCOL_BOOT_N,
    }
    headline = None
    if isinstance(protocol_bootstrap_obj, dict):
        sel = ((protocol_bootstrap_obj.get("estimands") or {})
               .get("delta_select") or {})
        if _finite(sel.get("point")):
            headline = {
                "definition": PRIMARY_DEFINITION,
                "delta_select_point": float(sel["point"]),
                "delta_select_ci": sel.get("ci"),
                "n_used": sel.get("n_used"),
                "n_dropped": sel.get("n_dropped"),
                "per_partition_point": sel.get("per_partition_point"),
            }
            pb_checks["delta_select_point_valid"] = bool(
                sel.get("ci") is not None)
        else:
            pb_checks["delta_select_point_valid"] = False
    else:
        pb_checks["delta_select_point_valid"] = False
    pb_ok = all(pb_checks.values())
    if not pb_ok:
        differences.extend("protocol_bootstrap." + k for k, v in pb_checks.items()
                           if not v)

    ok = (all(seq_checks.values()) and counts_ok and consistency_ok
          and mech_ok and pb_ok and not differences)
    return {
        "banner": BANNER, "stamp": STAMP, "protocol_banner": PROTOCOL_BANNER,
        "task": TASK_ID,
        "config_id": PRIMARY_CONFIG_ID,
        "partition_label": SEEN_LABEL,
        "seen_excluded_from_primary": True,
        "ok": bool(ok),
        "arm_counts_exact": bool(counts_ok),
        "consistency_ok": bool(consistency_ok),
        "mechanism_identity_ok": bool(mech_ok),
        "mechanism_identity_residual": mech.get("identity_residual"),
        "protocol_bootstrap_ok": bool(pb_ok),
        "sequential_checks": seq_checks,
        "arm_counts": counts_out,
        "auroc": auroc_out,
        "protocol_bootstrap_checks": pb_checks,
        "headline_primary": headline,
        "differences": differences,
        "n_boot": obj.get("n_boot"), "seed": obj.get("seed"),
        "alpha": obj.get("alpha"),
        "protocol_sha256": obj.get("protocol_sha256"),
        "freeze_sha256": obj.get("freeze_sha256"),
    }


def finalize_shard(pulled_root, out_dir, *, kernel_slug, kernel_version,
                   protocol_path=DEFAULT_PROTOCOL_PATH,
                   freeze_path=DEFAULT_FREEZE_PATH,
                   expected_ids=None, task_id=TASK_ID,
                   scores_dir=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verify = verify_pulled(pulled_root, expected_ids=expected_ids)
    record = {
        "banner": BANNER, "stamp": STAMP, "protocol_banner": PROTOCOL_BANNER,
        "task": str(task_id),
        "checked_utc": _utc(),
        "kernel_slug": str(kernel_slug),
        "kernel_version": int(kernel_version),
        "pulled_root": str(pulled_root),
        "partition_labels": {
            SEEN_SALT: SEEN_LABEL,
            "p0-split-01..10": "pre-specified primary partitions",
            "primary_headline": PRIMARY_DEFINITION,
        },
        "ok": False,
        "verify": verify,
        "reference": None,
        "finalize": None,
        "scores_copied": None,
        "problems": list(verify["problems"]),
    }
    if not verify["ok"]:
        sha = _write_json_atomic(out_dir / "verify_record.json", record)
        record["verify_record_sha256"] = sha
        return record
    fin = K.finalize_pull(pulled_root, out_dir, kernel_slug=kernel_slug,
                          kernel_version=int(kernel_version),
                          task_id=str(task_id))
    record["finalize"] = {
        "kernel_slug": fin["kernel_slug"],
        "kernel_version": fin["kernel_version"],
        "n_configs_finalized": fin["n_configs_finalized"],
        "manifest_found": fin["manifest_found"],
        "pulled_manifest_sha256": fin["pulled_manifest_sha256"],
        "final_manifest_sha256": fin["final_manifest_sha256"],
        "finalize_record_sha256": fin["finalize_record_sha256"],
    }
    # Copy the verified label-free score files to the run dir scores/.
    pulled_out = _out_json_dir(pulled_root)
    src_scores = pulled_out / "scores"
    if scores_dir is None:
        dest_scores = (out_dir.parent / "scores"
                       if out_dir.name == "out" else out_dir / "scores")
    else:
        dest_scores = Path(scores_dir)
    dest_scores.mkdir(parents=True, exist_ok=True)
    copied = []
    copy_ok = True
    manifest_entries = {str(e.get("config_id")): e
                        for e in (fin.get("configs") or [])}
    for cid in (expected_ids or EXPECTED_CONFIG_IDS):
        src = src_scores / (cid + ".csv.gz")
        dst = dest_scores / (cid + ".csv.gz")
        tmp = str(dst) + ".tmp"
        shutil.copyfile(src, tmp)
        src_sha = E.sha256_file(src)
        got_sha = E.sha256_file(tmp)
        if src_sha != got_sha:
            copy_ok = False
            record["problems"].append("score copy sha mismatch: " + cid)
        os.replace(tmp, str(dst))
        info = E.verify_score_file(dst)
        copied.append({"config_id": cid, "file": str(dst),
                       "sha256": got_sha, "bytes": info["bytes"],
                       "n_rows": info["n_rows"],
                       "arm_counts": info["arm_counts"]})
    record["scores_copied"] = {
        "scores_dir": str(dest_scores), "n_files": len(copied),
        "sha256_verified": bool(copy_ok), "files": copied}
    current_protocol_sha = None
    freeze_info = None
    try:
        freeze_info = E.verify_freeze(freeze_path=freeze_path,
                                      protocol_path=protocol_path)
        current_protocol_sha = freeze_info["protocol_sha256"]
    except E.EvalError as exc:
        record["problems"].append("freeze_now: %s" % exc.code)
    final_primary = out_dir / (PRIMARY_CONFIG_ID + ".json")
    pb_max_path = out_dir / ("protocol_bootstrap__%s__%s.json"
                             % (BACKBONE_NAME, PRIMARY_POOLING))
    pb_obj = None
    if pb_max_path.is_file():
        pb_obj = json.loads(pb_max_path.read_text(encoding="utf-8"))
    else:
        record["problems"].append("protocol_bootstrap max json missing in out/")
    if final_primary.is_file():
        ref = reference_check(
            json.loads(final_primary.read_text(encoding="utf-8")),
            protocol_sha256_now=current_protocol_sha,
            protocol_bootstrap_obj=pb_obj)
    else:
        ref = reference_check({}, protocol_sha256_now=current_protocol_sha,
                              protocol_bootstrap_obj=pb_obj)
        ref["differences"].append("primary config json missing in out/")
        ref["ok"] = False
    ref["checked_utc"] = _utc()
    ref["freeze_now"] = freeze_info
    ref_sha = _write_json_atomic(out_dir / "reference_check.json", ref)
    record["reference"] = ref
    record["reference_check_sha256"] = ref_sha
    record["finalize_record_aggregate_only"] = (
        E.assert_aggregate_only(fin) == [])
    record["ok"] = bool(verify["ok"] and ref["ok"]
                        and record["finalize_record_aggregate_only"]
                        and freeze_info is not None and copy_ok)
    if not ref["ok"]:
        record["problems"].extend("reference: " + d
                                  for d in ref["differences"])
    sha = _write_json_atomic(out_dir / "verify_record.json", record)
    record["verify_record_sha256"] = sha
    return record


# --------------------------------------------------------------------------- #
# Token-shape scan (never opens token files)
# --------------------------------------------------------------------------- #
def token_scan(paths, out_path=None) -> dict:
    scan = K.token_shape_scan_paths(paths)
    scan["note"] = ("token files are never opened or scanned; the scan checks "
                    "touched files for credential shapes only")
    scan["patterns"] = sorted(K.TOKEN_PATTERNS)
    scan["banner"] = BANNER
    scan["stamp"] = STAMP
    scan["protocol_banner"] = PROTOCOL_BANNER
    scan["task"] = TASK_ID
    scan["scanned_utc"] = _utc()
    if out_path:
        scan["sha256"] = _write_json_atomic(out_path, scan)
    return scan


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pulled", default=None)
    ap.add_argument("--kernel-slug", default=None)
    ap.add_argument("--kernel-version", type=int, default=None)
    ap.add_argument("--protocol-path", default=DEFAULT_PROTOCOL_PATH)
    ap.add_argument("--freeze-path", default=DEFAULT_FREEZE_PATH)
    ap.add_argument("--change-record-path", default=CHANGE_RECORD_PATH)
    ap.add_argument("--feature-manifest-path", default=FIX1T1_MANIFEST_PATH)
    ap.add_argument("--scores-dir", default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--elapsed-prev-s", type=float, default=0.0)
    ap.add_argument("--est-per-config-s", type=float, default=EST_PER_CONFIG_S)
    ap.add_argument("--est-bootstrap-s", type=float, default=EST_PROTOCOL_BOOT_S)
    ap.add_argument("--paths", nargs="*", default=[])
    args = ap.parse_args(argv)
    try:
        if args.token_scan:
            scan = token_scan(args.paths, out_path=args.out)
            print(json.dumps({
                "ok": scan["credential_hits"] == 0, "out": args.out,
                "sha256": scan.get("sha256"),
                "credential_hits": scan["credential_hits"],
                "files_scanned": scan["files_scanned"]}, sort_keys=True))
            return 0 if scan["credential_hits"] == 0 else 1
        if args.dry_run or args.emit:
            if not args.kernel_slug:
                print(json.dumps({"ok": False,
                                  "error": "kernel_slug_required"},
                                 sort_keys=True))
                return 2
            out_root = Path(args.out or ".")
            if args.dry_run:
                rec = dry_run(
                    out_root, kernel_slug=args.kernel_slug,
                    protocol_path=args.protocol_path,
                    freeze_path=args.freeze_path,
                    synthetic=bool(args.synthetic),
                    elapsed_prev_s=float(args.elapsed_prev_s),
                    est_per_config_s=float(args.est_per_config_s),
                    est_bootstrap_s=float(args.est_bootstrap_s),
                    change_record_path=args.change_record_path,
                    feature_manifest_path=args.feature_manifest_path)
                c = rec["checks"]
                print(json.dumps({
                    "ok": c["ok"], "main_sha256": rec["kernel"]["main_sha256"],
                    "payload_roundtrip": c["payload_roundtrip"]["ok"],
                    "credential_hits": c["token_scan"]["credential_hits"],
                    "n_configs": len(c["n_configs"]),
                    "synthetic": rec["synthetic"], "task": TASK_ID,
                    "protocol_sha256": rec["protocol_sha256"],
                    "freeze_sha256": rec["freeze_sha256"],
                    "freeze_verified": c["embed_freeze_verified"],
                    "wall_cap_s": rec["kernel"]["wall_cap_s"],
                    "projection": rec["projection"],
                    "metadata": rec["kernel"]["metadata"]},
                    sort_keys=True))
                return 0 if c["ok"] else 1
            kdir = out_root / "kernel"
            rec = emit_shard(
                kdir, kernel_slug=args.kernel_slug,
                protocol_path=args.protocol_path,
                freeze_path=args.freeze_path,
                synthetic=bool(args.synthetic),
                elapsed_prev_s=float(args.elapsed_prev_s),
                est_per_config_s=float(args.est_per_config_s),
                est_bootstrap_s=float(args.est_bootstrap_s),
                change_record_path=args.change_record_path,
                feature_manifest_path=args.feature_manifest_path)
            scan = K.token_shape_scan_paths([kdir, Path(__file__).resolve()])
            emit_record = {
                "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
                "emit": True, "synthetic": bool(args.synthetic),
                "emitted_utc": _utc(), "kernel": rec,
                "credential_hits": scan["credential_hits"],
                "token_scan": scan,
            }
            sha = _write_json_atomic(out_root / "emit_record.json",
                                     emit_record)
            print(json.dumps({
                "ok": scan["credential_hits"] == 0, "dir": rec["dir"],
                "kernel_slug": rec["kernel_slug"],
                "main_sha256": rec["main_sha256"],
                "metadata_sha256": rec["metadata_sha256"],
                "payload_pins": rec["payload_pins"],
                "embed_pins": rec["embed_pins"],
                "n_configs": len(rec["config_ids"]),
                "projection": rec["projection"],
                "emit_record_sha256": sha,
                "credential_hits": scan["credential_hits"]},
                sort_keys=True))
            return 0 if scan["credential_hits"] == 0 else 1
        if args.finalize:
            if not (args.pulled and args.out and args.kernel_slug
                    and args.kernel_version is not None):
                print(json.dumps({
                    "ok": False,
                    "error": "finalize_requires_pulled_out_slug_version"},
                    sort_keys=True))
                return 2
            rec = finalize_shard(
                args.pulled, args.out, kernel_slug=args.kernel_slug,
                kernel_version=int(args.kernel_version),
                protocol_path=args.protocol_path,
                freeze_path=args.freeze_path,
                scores_dir=args.scores_dir)
            print(json.dumps({
                "ok": rec["ok"], "out": str(args.out),
                "kernel_slug": rec["kernel_slug"],
                "kernel_version": rec["kernel_version"],
                "n_configs_finalized": (rec["finalize"] or {}).get(
                    "n_configs_finalized"),
                "reference_check_ok": bool(
                    rec["reference"] and rec["reference"]["ok"]),
                "reference_differences": (rec["reference"] or {}).get(
                    "differences"),
                "scores_copied": (rec["scores_copied"] or {}).get("n_files"),
                "verify_record_sha256": rec.get("verify_record_sha256"),
                "reference_check_sha256": rec.get("reference_check_sha256"),
                "finalize_record_sha256": (rec["finalize"] or {}).get(
                    "finalize_record_sha256"),
                "problems": rec["problems"][:20]}, sort_keys=True))
            return 0 if rec["ok"] else 1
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
