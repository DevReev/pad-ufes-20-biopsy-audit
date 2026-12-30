#!/usr/bin/env python3
"""f1_t5_grid_convnext.py -- Paper 0 fix1 grid shard: ConvNeXt-Base, 22 configs.

Banner: Paper 0, frozen protocol v1.0; pre-specified analysis
Tier X:  EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:   RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Ticket p0-fix1-t5. Thin parameterisation of the fixed grid kernel
(rob_engine.py + rob_grid_kernel.py, imported read-only, never edited) for
backbone ``convnext`` (protocol backbone iii): features = ``embed``
(2298 x 1024 float32) from the private Kaggle dataset
``p0author/p0-rob-feat-convnext``, file ``features_convnext.npz``
(9,423,586 B, sha256 568c4839...c0114f09), row order = metadata.csv data-row
order; 11 salts (b3-fold = SEEN, excluded from primary; p0-split-01..10) x
2 poolings (max, mean) = 22 configs, config_id =
``convnext__<salt>__<pooling>``.

The fixed engine computes per config: point AUROCs A/B/C/A-restricted,
Delta_select/Delta_images/Delta_train, sensitivity and achieved specificity
at the 90th-percentile threshold, calibration, mechanism block with the
identity assertion (residual <= 1e-9), and a label-free per-patient OOF score
file ``out/scores/<config_id>.csv.gz``; once per pooling it writes the
protocol bootstrap ``out/protocol_bootstrap__convnext__<pooling>.json``
(seed 20261220, 5,000 draws, 10 ``p0-split`` partitions only).

Cap: 1.15 CPU-h in-kernel wall (4,140 s). Per-version in-kernel hard deadline
= min(2400 s, remaining cap). Emit refuses when the honest projection exceeds
the remaining cap.

FREEZE gate (mandatory): real --emit/--dry-run/--finalize refuse (non-zero,
no kernel emitted) unless paper0/FREEZE.txt exists and its recorded sha256
equals sha256(paper0/PROTOCOL.md read at run time). The live engine/kernel
sha256 must equal the post-change pins in
runs/paper0/fix1-t2/change_record.json; otherwise refuse.

Commands (Mac, from medcv/):
    python f1_t5_grid_convnext.py --dry-run --out DIR --kernel-slug SLUG \
        [--elapsed-prev-s S] [--est-per-config-s S] [--synthetic] \
        [--protocol-path P] [--freeze-path F] [--change-record FILE] \
        [--record FILE]
    python f1_t5_grid_convnext.py --emit --out KERNEL_DIR --kernel-slug SLUG \
        [--elapsed-prev-s S] [--est-per-config-s S] [--synthetic] \
        [--protocol-path P] [--freeze-path F] [--change-record FILE] \
        [--record FILE]
    python f1_t5_grid_convnext.py --finalize --pulled DIR --out OUT_DIR \
        --kernel-slug SLUG --kernel-version N [--scores-dir DIR] \
        [--reference-dir DIR] [--protocol-path P] [--freeze-path F] \
        [--change-record FILE] [--synthetic] [--receipts-path FILE]
    python f1_t5_grid_convnext.py --verify --out OUT_DIR [--synthetic] \
        [--kernel-slug SLUG] [--kernel-version N] [--reference-dir DIR] \
        [--scores-dir DIR] [--change-record FILE]
    python f1_t5_grid_convnext.py --token-scan --paths ... --out FILE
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
import math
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

BANNER = E.BANNER
STAMP = E.STAMP
PAPER_BANNER = "Paper 0, frozen protocol v1.0; pre-specified analysis"
TASK_ID = "p0-fix1-t5"
USER = K.USER

DEFAULT_PROTOCOL_PATH = "paper0/PROTOCOL.md"
DEFAULT_FREEZE_PATH = "paper0/FREEZE.txt"

BACKBONE_NAME = "convnext"
FEATURE_KEY = "embed"
FEATURE_FILE_NAME = "features_convnext.npz"
FEATURE_DIM = 1024
FEATURE_DATASET_REF = K.FIX1_CONVNEXT_DATASET_REF
FEATURE_SHA256 = K.FIX1_CONVNEXT_SHA256
FEATURE_BYTES = int(K.FIX1_CONVNEXT_BYTES)
MIRROR_DATASET_REF = K.MIRROR_DATASET_REF
METADATA_BYTES = int(K.METADATA_BYTES)
METADATA_SHA256 = K.METADATA_SHA256
FEATURE_FILE_GLOBS = (
    "p0-rob-feat-convnext/features_convnext.npz",
    "*/features_convnext.npz",
    "*/*/features_convnext.npz",
)
EXPECTED_SHAPE = [E.N_IMAGES, FEATURE_DIM]
EXPECTED_ARM_COUNTS = E.EXPECTED_ARM_COUNTS
ARMS = ("A", "B", "C", "A_restricted")
SEEN_SALT = "b3-fold"
SEEN_NOTE = "seen, excluded from primary"

# Cap: 1.15 CPU-h in-kernel wall = 4140 s. Per-version hard deadline 2400 s.
CAP_S = 4140.0
HARD_MAX_S = 2400.0
SESSION_TIMEOUT_S = 2700
# rob-t7 measured ~63-69 s/config for ConvNeXt; 75 s is the honest per-config
# estimate used by the projection gate (22 x 75 = 1650 s).
EST_PER_CONFIG_S = 75.0

# Post-change engine pins (runs/paper0/fix1-t2/change_record.json).
ENGINE_FILES = ("rob_engine.py", "rob_grid_kernel.py")
EXPECTED_ENGINE_SHA = {
    "rob_engine.py":
        "ba69d8cdf5546273aa178cb8ce983d8e3d2afc24d2f5f4f00d8aecb24c9409de",
    "rob_grid_kernel.py":
        "1a98836dd4452d3aff3463d5d08980a5a1a60a9e7e0014ff1e67ee393330aba2",
}
ENGINE_CHANGE_RECORD_DEFAULT = "runs/paper0/fix1-t2/change_record.json"

# Reference check target: pre-change engine outputs of rob-t7 (seen).
REFERENCE_DIR_DEFAULT = "runs/paper0/rob-t7/out"
AUROC_TOL = 1e-6

CONFIG_ID_RE = re.compile(
    r"^convnext__(?:b3-fold|p0-split-(?:0[1-9]|10))__(?:max|mean)$")

SALTS = list(E.SALTS)
POOLINGS = list(E.POOLINGS)
EXPECTED_CONFIG_IDS = [E.config_id_of(BACKBONE_NAME, salt, pooling)
                       for salt in SALTS for pooling in POOLINGS]

RESULTS_ALLOWED_JSON = {"manifest.json", "finalize_record.json",
                        "reference_check.json", "verify_record.json"}


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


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


def _is_num(v) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(float(v)))


# --------------------------------------------------------------------------- #
# Engine pins (post-change hashes + change record)
# --------------------------------------------------------------------------- #
def load_engine_pins(change_record_path=ENGINE_CHANGE_RECORD_DEFAULT,
                     module_dir=None) -> dict:
    """Verify the live engine/kernel hashes equal the post-change pins."""
    p = Path(change_record_path)
    if not p.is_file():
        raise E.EvalError("engine_pin_record_missing",
                          {"path_present": False})
    try:
        raw = p.read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise E.EvalError("engine_pin_record_unreadable",
                          {"reason": type(exc).__name__})
    post = data.get("post_change_files") if isinstance(data, dict) else None
    if not isinstance(post, dict):
        raise E.EvalError("engine_pin_record_invalid",
                          {"reason": "post_change_files_missing"})
    md = Path(module_dir or _HERE).resolve()
    failures = []
    files = {}
    for rel in ENGINE_FILES:
        rec = post.get(rel) or {}
        rec_sha = str(rec.get("sha256", "")).lower()
        expected = EXPECTED_ENGINE_SHA[rel]
        if not K._is_hex64(rec_sha):
            failures.append(rel + ":record_sha_not_hex64")
            continue
        if rec_sha != expected:
            failures.append(rel + ":record_sha_not_expected")
            continue
        live_path = md / rel
        if not live_path.is_file():
            failures.append(rel + ":live_file_missing")
            continue
        live_sha = E.sha256_file(live_path)
        if live_sha != expected:
            failures.append(rel + ":live_sha_mismatch")
        files[rel] = {
            "record_sha256": rec_sha,
            "expected_sha256": expected,
            "live_sha256": live_sha,
            "bytes": int(live_path.stat().st_size),
        }
    if failures:
        raise E.EvalError("engine_pin_mismatch",
                          {"failures": failures[:10]})
    return {
        "ok": True,
        "change_record_path": str(p),
        "change_record_sha256": E.sha256_bytes(raw),
        "files": files,
    }


# --------------------------------------------------------------------------- #
# Backbone config for the ConvNeXt fix1 shard, cap and projection gate
# --------------------------------------------------------------------------- #
def remaining_cap_s(elapsed_prev_s=0.0, cap_s=CAP_S) -> float:
    elapsed = float(elapsed_prev_s)
    if not math.isfinite(elapsed) or elapsed < 0:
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


def convnext_shard_config(*, elapsed_prev_s: float = 0.0,
                          cap_s: float = CAP_S, hard_max_s: float = HARD_MAX_S,
                          session_timeout_seconds: int = SESSION_TIMEOUT_S,
                          wall_cap_s=None, n_boot=None, seed=None,
                          alpha=None, protocol_boot_n=None,
                          per_config_bootstrap=False) -> dict:
    """Backbone config for the 22-config ConvNeXt fix1 shard."""
    timeout = int(session_timeout_seconds)
    if timeout < 1 or timeout > K.MAX_SESSION_TIMEOUT_S:
        raise E.EvalError("t5_session_timeout_invalid", {"value": timeout})
    wall = (version_wall_cap_s(elapsed_prev_s, cap_s, hard_max_s)
            if wall_cap_s is None else float(wall_cap_s))
    if (not math.isfinite(wall) or wall <= 0.0
            or wall > float(hard_max_s) or wall > float(timeout)):
        raise E.EvalError("t5_wall_cap_invalid",
                          {"wall_cap_s": wall, "timeout": timeout,
                           "hard_max_s": float(hard_max_s)})
    nb = int(E.N_BOOT) if n_boot is None else int(n_boot)
    sd = (int(E.PROTOCOL_BOOT_SEED) if seed is None else int(seed))
    al = float(E.ALPHA) if alpha is None else float(alpha)
    pbn = (int(E.PROTOCOL_BOOT_N) if protocol_boot_n is None
           else int(protocol_boot_n))
    cfg = K.fix1_backbone_config(
        BACKBONE_NAME, n_boot=nb, protocol_boot_n=pbn,
        per_config_bootstrap=bool(per_config_bootstrap),
        salts=list(E.SALTS), poolings=list(E.POOLINGS))
    cfg["session_timeout_seconds"] = timeout
    cfg["wall_cap_s"] = wall
    cfg["seed"] = sd
    cfg["alpha"] = al
    cfg = K.validate_backbone_config(cfg)
    pins_ok = (
        cfg["name"] == BACKBONE_NAME
        and cfg["dim"] == FEATURE_DIM
        and cfg["feature_key"] == FEATURE_KEY
        and cfg["file_sha256"] == FEATURE_SHA256
        and cfg["file_bytes"] == FEATURE_BYTES
        and [int(x) for x in cfg["expected_shape"]] == EXPECTED_SHAPE
        and cfg["dataset_sources"] == [MIRROR_DATASET_REF, FEATURE_DATASET_REF]
        and cfg["kernel_sources"] == []
        and cfg["salts"] == SALTS and cfg["poolings"] == POOLINGS
        and cfg["max_iter"] == E.MAX_ITER and cfg["gtol"] == E.GTOL
        and cfg["ftol"] == E.FTOL
        and cfg["per_config_bootstrap"] is False
    )
    if not pins_ok:
        raise E.EvalError("t5_pin_mismatch", {})
    return cfg


def expected_config_ids() -> list:
    return [E.config_id_of(BACKBONE_NAME, salt, pooling)
            for salt in E.SALTS for pooling in E.POOLINGS]


def projection_check(cfg, *, elapsed_prev_s: float = 0.0,
                     est_per_config_s: float = EST_PER_CONFIG_S,
                     cap_s: float = CAP_S) -> dict:
    """STOP when the honest projection exceeds the remaining cap."""
    if (not _is_num(est_per_config_s) or float(est_per_config_s) <= 0.0):
        raise E.EvalError("est_per_config_s_invalid",
                          {"value": float(est_per_config_s)})
    rem = remaining_cap_s(elapsed_prev_s, cap_s)
    n = len(K.enumerate_grid_configs(cfg))
    projected = float(n) * float(est_per_config_s)
    would_exceed = bool(projected > rem)
    rec = {
        "n_configs": int(n),
        "est_per_config_s": float(est_per_config_s),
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
# Kernel emitter / dry-run (freeze gate and pins before any write)
# --------------------------------------------------------------------------- #
def emit_convnext_kernel(out_dir, *, backbone_cfg, kernel_slug,
                         protocol_path=DEFAULT_PROTOCOL_PATH,
                         freeze_path=DEFAULT_FREEZE_PATH,
                         synthetic=False, module_dir=None,
                         elapsed_prev_s=0.0,
                         est_per_config_s=EST_PER_CONFIG_S,
                         check_projection=True,
                         change_record_path=ENGINE_CHANGE_RECORD_DEFAULT,
                         task_id=TASK_ID) -> dict:
    slug = str(kernel_slug or "").strip()
    if not slug:
        raise E.EvalError("kernel_slug_required", {})
    cfg = K.validate_backbone_config(backbone_cfg)
    if cfg["name"] != BACKBONE_NAME:
        raise E.EvalError("backbone_name_not_convnext", {"name": cfg["name"]})
    engine_pins = load_engine_pins(change_record_path, module_dir=module_dir)
    proj = None
    if check_projection:
        proj = projection_check(cfg, elapsed_prev_s=elapsed_prev_s,
                                est_per_config_s=est_per_config_s)
    if not synthetic:
        params_ok = (
            int(cfg["n_boot"]) == int(E.N_BOOT)
            and int(cfg["protocol_boot_n"]) == int(E.PROTOCOL_BOOT_N)
            and int(cfg["seed"]) == int(E.PROTOCOL_BOOT_SEED)
            and abs(float(cfg["alpha"]) - float(E.ALPHA)) < 1e-12
            and cfg.get("per_config_bootstrap") is False
        )
        if not params_ok:
            raise E.EvalError("protocol_bootstrap_params_invalid",
                              {"n_boot": cfg.get("n_boot"),
                               "protocol_boot_n": cfg.get("protocol_boot_n"),
                               "seed": cfg.get("seed"),
                               "alpha": cfg.get("alpha"),
                               "per_config_bootstrap":
                                   cfg.get("per_config_bootstrap")})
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
        kernel_slug=slug, synthetic=synthetic,
        freeze_verified=freeze_verified, module_dir=module_dir,
        wall_cap_s=float(cfg["wall_cap_s"]), task_id=str(task_id))
    text = (K.KERNEL_TEMPLATE
            .replace("__BANNER__", repr(BANNER))
            .replace("__STAMP__", repr(STAMP))
            .replace("__EMBED__", repr(json.dumps(embed, sort_keys=True))))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    main_path = out_dir / "main.py"
    main_sha = _write_text_atomic(main_path, text)
    meta = K.kernel_metadata(slug, cfg)
    meta_path = out_dir / "kernel-metadata.json"
    meta_sha = _write_json_atomic(meta_path, meta)
    feature_pin = {
        "backbone": BACKBONE_NAME,
        "feature_key": cfg["feature_key"],
        "feature_file_name": FEATURE_FILE_NAME,
        "feature_sha256": cfg.get("file_sha256"),
        "feature_bytes": cfg.get("file_bytes"),
        "expected_shape": [int(x) for x in cfg["expected_shape"]],
        "dim": int(cfg["dim"]),
        "dataset_sources": list(cfg["dataset_sources"]),
        "kernel_sources": list(cfg["kernel_sources"]),
    }
    return {
        "dir": str(out_dir),
        "task": str(task_id),
        "kernel_slug": slug,
        "main_sha256": main_sha,
        "metadata_sha256": meta_sha,
        "payload_pins": {rel: {"sha256": m["sha256"],
                               "bytes": m["bytes"]}
                         for rel, m in embed["payload"].items()},
        "metadata": meta,
        "feature_pin": feature_pin,
        "engine_pins": engine_pins,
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
            "backbone": embed["backbone"]["name"],
            "dim": embed["backbone"]["dim"],
            "feature_key": embed["backbone"]["feature_key"],
            "feature_sha256": embed["backbone"].get("file_sha256"),
            "feature_bytes": embed["backbone"].get("file_bytes"),
            "dataset_sources": embed["backbone"]["dataset_sources"],
            "kernel_sources": embed["backbone"]["kernel_sources"],
        },
        "freeze": freeze_info,
        "config_ids": [c["config_id"] for c in
                       K.enumerate_grid_configs(cfg)],
        "projection": proj,
        "wall_cap_s": float(cfg["wall_cap_s"]),
        "elapsed_prev_s": float(elapsed_prev_s),
    }


def _embed_from_main(main_path):
    text = Path(main_path).read_text(encoding="utf-8")
    m = re.search(r"^EMBED = json\.loads\((.*)\)$", text, flags=re.M)
    if not m:
        return None, text
    try:
        return json.loads(ast.literal_eval(m.group(1))), text
    except (ValueError, SyntaxError):
        return None, text


def dry_run(out_root, *, kernel_slug, backbone_cfg=None,
            protocol_path=DEFAULT_PROTOCOL_PATH,
            freeze_path=DEFAULT_FREEZE_PATH, synthetic=False,
            elapsed_prev_s=0.0, est_per_config_s=EST_PER_CONFIG_S,
            module_dir=None,
            change_record_path=ENGINE_CHANGE_RECORD_DEFAULT) -> dict:
    import py_compile
    import tempfile
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    kdir = out_root / "kernel"
    cfg = (convnext_shard_config(elapsed_prev_s=elapsed_prev_s)
           if backbone_cfg is None else
           K.validate_backbone_config(backbone_cfg))
    rec = emit_convnext_kernel(
        kdir, backbone_cfg=cfg, kernel_slug=kernel_slug,
        protocol_path=protocol_path, freeze_path=freeze_path,
        synthetic=synthetic, module_dir=module_dir,
        elapsed_prev_s=elapsed_prev_s,
        est_per_config_s=est_per_config_s,
        change_record_path=change_record_path)
    with tempfile.TemporaryDirectory() as td:
        py_compile.compile(str(kdir / "main.py"),
                           cfile=os.path.join(td, "main.pyc"), doraise=True)
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    rt = K.payload_roundtrip_check(rec, module_dir=module_dir)
    scan_paths = [kdir, Path(__file__).resolve()]
    for rel in ENGINE_FILES:
        scan_paths.append((Path(module_dir).resolve() if module_dir
                           else _HERE) / rel)
    scan = K.token_shape_scan_paths(scan_paths)
    embed, main_text = _embed_from_main(kdir / "main.py")
    embed = embed or {}
    pins = rec["embed_pins"]
    main_cfg = embed.get("backbone") or {}
    ds = list(meta.get("dataset_sources") or [])
    expected_ids = expected_config_ids()
    checks = {
        "compiles": True,
        "is_private": meta.get("is_private") is True,
        "enable_gpu": meta.get("enable_gpu"),
        "enable_tpu": meta.get("enable_tpu"),
        "enable_internet": meta.get("enable_internet"),
        "kernel_type": meta.get("kernel_type"),
        "language": meta.get("language"),
        "session_timeout_seconds": meta.get("session_timeout_seconds"),
        "session_timeout_le_2700": int(
            meta.get("session_timeout_seconds", -1)) <= 2700,
        "id": meta.get("id"),
        "title": meta.get("title"),
        "dataset_sources": ds,
        "kernel_sources": meta.get("kernel_sources"),
        "competition_sources": meta.get("competition_sources"),
        "n_configs": rec["config_ids"],
        "n_configs_expected_22": (
            len(rec["config_ids"]) == 22
            and rec["config_ids"] == expected_ids),
        "feature_dataset_included": FEATURE_DATASET_REF in ds,
        "mirror_included": MIRROR_DATASET_REF in ds,
        "dataset_sources_exact": ds == list(cfg["dataset_sources"]),
        "kernel_sources_empty": meta.get("kernel_sources") == [],
        "feature_pin_present": bool(FEATURE_SHA256 in main_text
                                    and FEATURE_FILE_NAME in main_text),
        "feature_pin": rec["feature_pin"],
        "banner_stamp_in_main": bool(BANNER in main_text
                                     and STAMP in main_text),
        "embed_task": embed.get("task"),
        "embed_backbone_name": main_cfg.get("name"),
        "embed_feature_sha256": main_cfg.get("file_sha256"),
        "embed_feature_bytes": main_cfg.get("file_bytes"),
        "embed_grid_salts": (embed.get("grid") or {}).get("salts"),
        "embed_grid_poolings": (embed.get("grid") or {}).get("poolings"),
        "embed_payload_files": sorted((embed.get("payload") or {}).keys()),
        "embed_wall_cap_s": embed.get("wall_cap_s"),
        "embed_metadata_pins": embed.get("metadata_pins"),
        "synthetic": bool(synthetic),
        "payload_roundtrip": rt,
        "token_scan": scan,
        "projection": rec["projection"],
        "engine_pins_ok": bool((rec.get("engine_pins") or {}).get("ok")),
        "freeze_verified": bool(pins["freeze_verified"]),
        "protocol_sha256": pins["protocol_sha256"],
        "freeze_sha256": pins["freeze_sha256"],
        "wall_cap_s": pins["wall_cap_s"],
        "n_boot": cfg.get("n_boot"),
        "protocol_boot_n": cfg.get("protocol_boot_n"),
        "seed": cfg.get("seed"),
        "alpha": cfg.get("alpha"),
        "per_config_bootstrap": cfg.get("per_config_bootstrap"),
    }
    pins_exact = (
        pins["task"] == str(TASK_ID)
        and pins["metadata_pins"] == {"bytes": METADATA_BYTES,
                                      "sha256": METADATA_SHA256}
        and pins["wall_cap_s"] == float(cfg["wall_cap_s"])
        and checks["embed_task"] == str(TASK_ID)
        and checks["embed_feature_sha256"] == FEATURE_SHA256
        and checks["embed_feature_bytes"] == FEATURE_BYTES
        and checks["embed_grid_salts"] == SALTS
        and checks["embed_grid_poolings"] == POOLINGS
        and checks["embed_payload_files"] == sorted(K.PAYLOAD_FILES)
        and checks["banner_stamp_in_main"]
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
                     == E.sha256_bytes(Path(protocol_path).read_bytes())
                     and pins["enforce_pins"] is True)
    proj_ok = (rec["projection"] is None
               or rec["projection"].get("would_exceed") is False)
    checks["pins_exact"] = bool(pins_exact)
    checks["freeze_pins_ok"] = bool(freeze_ok)
    checks["projection_within_cap"] = bool(proj_ok)
    checks["ok"] = bool(
        checks["compiles"] and checks["is_private"]
        and checks["enable_gpu"] is False
        and checks["enable_tpu"] is False
        and checks["enable_internet"] is False
        and checks["kernel_type"] == "script"
        and checks["language"] == "python"
        and checks["session_timeout_le_2700"]
        and checks["id"] == USER + "/" + str(kernel_slug)
        and checks["title"] == str(kernel_slug)
        and checks["dataset_sources_exact"]
        and checks["feature_dataset_included"]
        and checks["mirror_included"]
        and checks["kernel_sources_empty"]
        and checks["competition_sources"] == []
        and checks["n_configs_expected_22"]
        and checks["feature_pin_present"]
        and checks["payload_roundtrip"].get("ok")
        and checks["token_scan"].get("credential_hits") == 0
        and checks["pins_exact"] and checks["freeze_pins_ok"]
        and checks["projection_within_cap"] and checks["engine_pins_ok"])
    record = {
        "banner": BANNER, "stamp": STAMP, "paper_banner": PAPER_BANNER,
        "task": TASK_ID, "created_utc": _utc(),
        "kernel_slug": str(kernel_slug), "dry_run": True,
        "synthetic": bool(synthetic),
        "elapsed_prev_s": float(elapsed_prev_s),
        "projection": rec["projection"],
        "freeze": rec["freeze"],
        "protocol_sha256": pins["protocol_sha256"],
        "freeze_sha256": pins["freeze_sha256"],
        "engine_pins": rec["engine_pins"],
        "kernel": rec, "checks": checks,
    }
    _write_json_atomic(out_root / "build_record.json", record)
    return record


# --------------------------------------------------------------------------- #
# Per-config sanity checks over one aggregate config JSON (fixed engine)
# --------------------------------------------------------------------------- #
def check_config_sanity(obj, *, expected_config_id=None,
                        protocol_sha256=None, freeze_sha256=None,
                        metadata_sha256=None, features_sha256=None,
                        expected_dim=None, strict=True) -> dict:
    failures = []

    def need(cond, name):
        if not cond:
            failures.append(name)

    if not isinstance(obj, dict):
        return {"ok": False, "failures": ["not_a_dict"]}
    need(obj.get("status") == "OK", "status_OK")
    need(obj.get("banner") == BANNER, "banner")
    need(obj.get("stamp") == STAMP, "stamp")
    need(obj.get("task") == TASK_ID, "task")
    cid = str(obj.get("config_id"))
    if expected_config_id is not None:
        need(cid == expected_config_id, "config_id_matches_filename")
    need(obj.get("backbone") == BACKBONE_NAME, "backbone")
    parts = cid.split("__")
    need(len(parts) == 3 and parts[0] == BACKBONE_NAME,
         "config_id_schema")
    if len(parts) == 3:
        need(parts[1] == str(obj.get("salt")) and parts[1] in E.SALTS,
             "salt_in_config_id")
        need(parts[2] == str(obj.get("pooling"))
             and parts[2] in E.POOLINGS, "pooling_in_config_id")
    if protocol_sha256 is not None:
        need(obj.get("protocol_sha256") == protocol_sha256,
             "protocol_sha256")
    else:
        need(K._is_hex64(obj.get("protocol_sha256")), "protocol_sha256_hex64")
    if freeze_sha256 is not None:
        need(obj.get("freeze_sha256") == freeze_sha256, "freeze_sha256")
    else:
        need(K._is_hex64(obj.get("freeze_sha256")), "freeze_sha256_hex64")
    need(obj.get("protocol_sha256") == obj.get("freeze_sha256"),
         "protocol_equals_freeze_sha")
    if metadata_sha256 is not None:
        need(obj.get("metadata_sha256") == metadata_sha256,
             "metadata_sha256")
    else:
        need(K._is_hex64(obj.get("metadata_sha256")),
             "metadata_sha256_hex64")
    if features_sha256 is not None:
        need(obj.get("features_sha256") == features_sha256,
             "features_sha256")
    else:
        need(K._is_hex64(obj.get("features_sha256")),
             "features_sha256_hex64")
    if expected_dim is None:
        if strict:
            need(int(obj.get("feature_dim", -1)) == FEATURE_DIM,
                 "feature_dim")
        else:
            need(int(obj.get("feature_dim", -1)) > 0, "feature_dim_positive")
    else:
        need(int(obj.get("feature_dim", -1)) == int(expected_dim),
             "feature_dim")

    n_boot = int(obj.get("n_boot", -1))
    seed = int(obj.get("seed", -2))
    alpha = float(obj.get("alpha", -1.0))
    if strict:
        need(n_boot == E.N_BOOT, "n_boot_2000")
        need(seed == E.PROTOCOL_BOOT_SEED, "seed_20261220")
        need(abs(alpha - E.ALPHA) < 1e-12, "alpha_0.05")
    else:
        need(n_boot >= 1, "n_boot_positive")
        need(0.0 < alpha < 1.0, "alpha_range")
    need(seed == E.PROTOCOL_BOOT_SEED, "seed_protocol")
    need(obj.get("per_config_bootstrap") is False,
         "per_config_bootstrap_false")
    need(int(obj.get("n_valid_boot", -1)) == 0, "n_valid_boot_zero")
    need(int(obj.get("n_valid_boot_panel", -1)) == 0,
         "n_valid_boot_panel_zero")

    counts = obj.get("arm_counts") or {}
    arms = obj.get("arms") or {}
    edge_summary = {}
    prevalence = {}
    for arm in ARMS:
        got = counts.get(arm) or {}
        count_keys = ("n_patients", "n_positive_patients",
                      "n_negative_patients", "n_images")
        for k in count_keys:
            need(k in got, "arm_counts.%s.%s_present" % (arm, k))
        if strict:
            want = EXPECTED_ARM_COUNTS[arm]
            for k, v in want.items():
                if int(got.get(k, -1)) != int(v):
                    failures.append("arm_counts.%s.%s" % (arm, k))
        a = arms.get(arm) or {}
        arm_fields = ("auroc", "ci", "n_valid_boot", "ci_source", "auprc",
                      "prevalence", "auprc_prevalence_baseline",
                      "n_positive_patients", "n_negative_patients",
                      "n_patients", "n_images",
                      "sensitivity_at_spec_0_90", "calibration",
                      "lambda_by_fold", "edge_lambda_warnings",
                      "uses_A_fitted_models")
        for fld in arm_fields:
            need(fld in a, "arms.%s.%s_present" % (arm, fld))
        n_pat = int(got.get("n_patients", -1))
        n_pos = int(got.get("n_positive_patients", -1))
        n_neg = int(got.get("n_negative_patients", -1))
        n_img = int(got.get("n_images", -1))
        if n_pat > 0 and n_pos >= 0:
            exp_prev = float(n_pos) / float(n_pat)
            prev = a.get("prevalence")
            need(_is_num(prev) and abs(float(prev) - exp_prev) < 1e-12,
                 "arms.%s.prevalence" % arm)
            baseline = a.get("auprc_prevalence_baseline")
            need(_is_num(baseline) and abs(float(baseline) - exp_prev) < 1e-12,
                 "arms.%s.auprc_prevalence_baseline" % arm)
            prevalence[arm] = float(prev) if _is_num(prev) else None
        need(n_pos + n_neg == n_pat, "arms.%s.pos_neg_sum" % arm)
        need(int(a.get("n_patients", -1)) == n_pat
             and int(a.get("n_positive_patients", -1)) == n_pos
             and int(a.get("n_negative_patients", -1)) == n_neg
             and int(a.get("n_images", -1)) == n_img,
             "arms.%s.fields_match_counts" % arm)
        # fixed engine: per-config bootstrap is skipped and superseded
        need(int(a.get("n_valid_boot", -1)) == 0,
             "arms.%s.n_valid_boot_zero" % arm)
        need(a.get("ci") is None, "arms.%s.ci_none" % arm)
        need("superseded" in str(a.get("ci_source", "")),
             "arms.%s.ci_source_superseded" % arm)
        op = a.get("sensitivity_at_spec_0_90")
        if not isinstance(op, dict):
            failures.append("arms.%s.sensitivity_block" % arm)
        else:
            for k in ("target_specificity", "sensitivity",
                      "achieved_specificity", "threshold_percentile",
                      "threshold_by_fold", "threshold_rule",
                      "n_pos_patients", "n_neg_patients",
                      "n_predicted_positive", "tp", "fn", "tn", "fp"):
                need(k in op, "arms.%s.sensitivity.%s_present" % (arm, k))
            need(abs(float(op.get("target_specificity", -1.0)) - 0.90)
                 < 1e-12, "arms.%s.sensitivity.target_0.90" % arm)
            need(abs(float(op.get("threshold_percentile", -1.0)) - 90.0)
                 < 1e-12, "arms.%s.sensitivity.percentile_90" % arm)
            need("90th percentile" in str(op.get("threshold_rule", "")),
                 "arms.%s.sensitivity.rule_text_90th" % arm)
            need(_is_num(op.get("sensitivity"))
                 and 0.0 <= float(op.get("sensitivity")) <= 1.0,
                 "arms.%s.sensitivity.value" % arm)
            need(_is_num(op.get("achieved_specificity"))
                 and 0.0 <= float(op.get("achieved_specificity")) <= 1.0,
                 "arms.%s.sensitivity.achieved_specificity" % arm)
            tbf = op.get("threshold_by_fold")
            n_folds_present = (len(tbf) if isinstance(tbf, list)
                               else -1)
            need(isinstance(tbf, list)
                 and (n_folds_present == E.N_FOLDS if strict
                      else 1 <= n_folds_present <= E.N_FOLDS),
                 "arms.%s.sensitivity.threshold_by_fold_1to5" % arm)
            if isinstance(tbf, list) and len(tbf) <= E.N_FOLDS:
                seen_folds = set()
                for i, e in enumerate(tbf):
                    good = (isinstance(e, dict)
                            and isinstance(e.get("fold"), int)
                            and e.get("fold") in range(E.N_FOLDS)
                            and _is_num(e.get("threshold")))
                    need(good, "arms.%s.sensitivity.threshold_entry_%d"
                         % (arm, i))
                    if good and e["fold"] not in seen_folds:
                        seen_folds.add(e["fold"])
            else:
                need(False, "arms.%s.sensitivity.threshold_by_fold_len" % arm)
        cal = a.get("calibration")
        if not isinstance(cal, dict):
            failures.append("arms.%s.calibration_block" % arm)
        else:
            need(_is_num(cal.get("slope")), "arms.%s.calibration.slope" % arm)
            need(_is_num(cal.get("intercept")),
                 "arms.%s.calibration.intercept" % arm)
            need(int(cal.get("n_patients", -1)) == n_pat,
                 "arms.%s.calibration.n_patients" % arm)
        lbf = a.get("lambda_by_fold")
        n_lbf = len(lbf) if isinstance(lbf, list) else -1
        need(isinstance(lbf, list)
             and (n_lbf == E.N_FOLDS if strict
                  else 1 <= n_lbf <= E.N_FOLDS),
             "arms.%s.lambda_by_fold_sane" % arm)
        n_edge = -1
        if isinstance(lbf, list) and len(lbf) <= E.N_FOLDS:
            n_edge = 0
            for i, e in enumerate(lbf):
                if not isinstance(e, dict):
                    failures.append("arms.%s.lambda_entry_dict" % arm)
                    continue
                li = e.get("lambda_index")
                good_idx = isinstance(li, int) and 0 <= li < len(E.LAMBDA_GRID)
                need(good_idx, "arms.%s.lambda_index" % arm)
                need(isinstance(e.get("fold"), int)
                     and e.get("fold") in range(E.N_FOLDS),
                     "arms.%s.lambda_fold_%d" % (arm, i))
                exp_edge = bool(li == 0 or li == len(E.LAMBDA_GRID) - 1) \
                    if good_idx else False
                need(bool(e.get("edge")) == exp_edge,
                     "arms.%s.edge_flag_matches_index" % arm)
                if good_idx:
                    need(abs(float(e.get("lambda", -1.0))
                             - float(E.LAMBDA_GRID[li])) < 1e-12,
                         "arms.%s.lambda_value" % arm)
                if e.get("edge") is True:
                    n_edge += 1
            need(int(a.get("edge_lambda_warnings", -1)) == n_edge,
                 "arms.%s.edge_count_matches_folds" % arm)
        edge_summary[arm] = int(a.get("edge_lambda_warnings", -1))
    if strict:
        need((arms.get("B") or {}).get("lambda_by_fold")
             == (arms.get("A") or {}).get("lambda_by_fold"),
             "B_lambdas_equal_A")
        need((arms.get("A_restricted") or {}).get("lambda_by_fold")
             == (arms.get("A") or {}).get("lambda_by_fold"),
             "A_restricted_lambdas_equal_A")
    need((arms.get("B") or {}).get("uses_A_fitted_models") is True,
         "B_uses_A_fitted_models")
    need((arms.get("C") or {}).get("uses_A_fitted_models") is False,
         "C_uses_A_fitted_models")
    need((arms.get("A_restricted") or {}).get(
        "uses_A_fitted_models") is True, "A_restricted_uses_A_fitted_models")
    need((arms.get("A") or {}).get("uses_A_fitted_models") is False,
         "A_uses_A_fitted_models")

    prim = obj.get("primary_delta_select") or {}
    need(_is_num(prim.get("point")), "primary_delta_select.point")
    need("ci" in prim and prim.get("ci") is None,
         "primary_delta_select.ci_none")
    need(int(prim.get("n_valid_boot", -1)) == 0,
         "primary_delta_select.n_valid_boot_zero")
    need(prim.get("superseded_not_protocol_ci") is True,
         "primary_delta_select.superseded_tag")
    need("protocol_bootstrap" in str(prim.get("protocol_ci_source", "")),
         "primary_delta_select.protocol_ci_source")
    sec = obj.get("secondary_deltas") or {}
    for key in ("delta_images", "delta_train"):
        blk = sec.get(key) or {}
        need(_is_num(blk.get("point")), "secondary_deltas.%s.point" % key)
        need(blk.get("ci") is None, "secondary_deltas.%s.ci_none" % key)
        need(int(blk.get("n_valid_boot", -1)) == 0,
             "secondary_deltas.%s.n_valid_boot_zero" % key)
        need(blk.get("superseded_not_protocol_ci") is True,
             "secondary_deltas.%s.superseded_tag" % key)
    dec = sec.get("decomposition") or {}
    need(dec.get("within_tolerance") is True,
         "decomposition_within_tolerance")

    # Fix (c): mechanism block and identity residual <= 1e-9.
    mech = obj.get("mechanism")
    if not isinstance(mech, dict):
        failures.append("mechanism_block")
    else:
        for k in ("auc_pos_vs_removed_neg", "auc_pos_vs_retained_neg",
                  "auc_pos_vs_all_neg", "n_positives", "n_removed_negatives",
                  "n_retained_negatives", "n_total_negatives",
                  "n_positives_retained", "fraction_removed",
                  "delta_select_estimate", "delta_select_from_A_scores",
                  "identity_applicable", "identity_residual",
                  "identity_tolerance", "by_negative_diagnosis",
                  "negative_patient_diagnosis_rule"):
            need(k in mech, "mechanism.%s_present" % k)
        need(mech.get("identity_applicable") is True,
             "mechanism.identity_applicable")
        resid = mech.get("identity_residual")
        need(_is_num(resid) and float(resid) <= float(E.MECHANISM_TOL),
             "mechanism.identity_residual_le_1e-9")
        need(_is_num(mech.get("identity_tolerance"))
             and float(mech.get("identity_tolerance")) <= 1e-9,
             "mechanism.identity_tolerance")
        if _is_num(resid) and _is_num(prim.get("point")) \
                and _is_num(mech.get("delta_select_estimate")):
            need(abs(float(prim["point"])
                     - float(mech["delta_select_estimate"]))
                 <= float(E.MECHANISM_TOL),
                 "mechanism.identity_matches_primary_point")
            need(abs(float(resid)
                     - abs(float(mech.get("delta_select_from_A_scores"))
                           - float(mech.get("delta_select_estimate"))))
                 <= 1e-12, "mechanism.identity_residual_consistent")
        need(_is_num(mech.get("auc_pos_vs_removed_neg")),
             "mechanism.auc_removed_number")
        need(_is_num(mech.get("auc_pos_vs_retained_neg")),
             "mechanism.auc_retained_number")
        nd = mech.get("by_negative_diagnosis")
        if not isinstance(nd, dict):
            failures.append("mechanism.by_negative_diagnosis_dict")
        else:
            need(set(nd) == set(E.BENIGN_CLASSES),
                 "mechanism.by_negative_diagnosis_classes")
            for cls in E.BENIGN_CLASSES:
                blk = nd.get(cls) or {}
                for k in ("n_retained", "n_removed", "mean_score_retained",
                          "mean_score_removed", "auc_pos_vs_retained",
                          "auc_pos_vs_removed"):
                    need(k in blk,
                         "mechanism.by_negative_diagnosis.%s.%s_present"
                         % (cls, k))
        if strict:
            need(int(mech.get("n_positives", -1)) == E.N_POSITIVE_PATIENTS,
                 "mechanism.n_positives")
            need(int(mech.get("n_removed_negatives", -1)) == 590,
                 "mechanism.n_removed_negatives_590")
            need(int(mech.get("n_retained_negatives", -1)) == 140,
                 "mechanism.n_retained_negatives_140")
            need(int(mech.get("n_total_negatives", -1)) == E.N_NEGATIVE_PATIENTS,
                 "mechanism.n_total_negatives_730")

    data_block = obj.get("data") or {}
    data_keys = ("n_images", "n_patients", "n_positive_patients",
                 "n_negative_patients", "n_biopsied_images",
                 "n_biopsied_patients", "n_images_A_restricted",
                 "patients_crossing_outer_folds",
                 "n_patient_label_changes_vs_all_images")
    for k in data_keys:
        need(k in data_block, "data.%s_present" % k)
    if strict:
        pins = {
            "n_images": E.N_IMAGES, "n_patients": E.N_PATIENTS,
            "n_positive_patients": E.N_POSITIVE_PATIENTS,
            "n_negative_patients": E.N_NEGATIVE_PATIENTS,
            "n_biopsied_images": E.N_BIOPSIED_IMAGES,
            "n_biopsied_patients": E.N_BIOPSIED_PATIENTS,
            "n_images_A_restricted": E.N_A_RESTRICTED_IMAGES,
            "patients_crossing_outer_folds": 0,
            "n_patient_label_changes_vs_all_images": 0,
        }
        for k, v in pins.items():
            if int(data_block.get(k, -1)) != int(v):
                failures.append("data.%s" % k)
    need(E.assert_aggregate_only(obj) == [], "aggregate_only")

    return {
        "ok": len(failures) == 0,
        "failures": failures[:80],
        "config_id": cid,
        "salt": obj.get("salt"),
        "pooling": obj.get("pooling"),
        "arm_counts": counts,
        "prevalence": prevalence,
        "edge_lambda_warnings": edge_summary,
        "n_boot": obj.get("n_boot"),
        "seed": obj.get("seed"),
        "alpha": obj.get("alpha"),
        "mechanism_identity_residual": (
            (mech or {}).get("identity_residual")
            if isinstance(mech, dict) else None),
    }


# --------------------------------------------------------------------------- #
# Protocol bootstrap sanity (fix (b))
# --------------------------------------------------------------------------- #
def check_protocol_bootstrap(obj, *, pooling, strict=True,
                             n_draws_expected=None,
                             task_id=TASK_ID,
                             expected_backbone=BACKBONE_NAME) -> dict:
    failures = []

    def need(cond, name):
        if not cond:
            failures.append(name)

    if not isinstance(obj, dict):
        return {"ok": False, "failures": ["not_a_dict"]}
    need(obj.get("banner") == BANNER, "banner")
    need(obj.get("stamp") == STAMP, "stamp")
    need(obj.get("task") == str(task_id), "task")
    need(obj.get("backbone") == expected_backbone, "backbone")
    need(obj.get("pooling") == str(pooling), "pooling")
    nd = int(obj.get("n_draws", -1))
    if strict:
        need(nd == int(E.PROTOCOL_BOOT_N), "n_draws_5000")
    if n_draws_expected is not None:
        need(nd == int(n_draws_expected), "n_draws_expected")
    need(nd >= 1, "n_draws_positive")
    need(int(obj.get("seed", -1)) == int(E.PROTOCOL_BOOT_SEED),
         "seed_20261220")
    need(_is_num(obj.get("alpha"))
         and abs(float(obj.get("alpha")) - float(E.ALPHA)) < 1e-12,
         "alpha_0.05")
    salts = list(E.PROTOCOL_BOOT_SALTS)
    need(obj.get("partition_salts") == salts, "partition_salts_10_p0_split")
    n_full = int(obj.get("n_patients_full", -1))
    n_rest = int(obj.get("n_patients_restricted", -1))
    if strict:
        need(n_full == E.N_PATIENTS, "n_patients_full_1373")
        need(n_rest == E.N_BIOPSIED_PATIENTS, "n_patients_restricted_783")
    else:
        need(n_full > 0 and n_rest > 0, "n_patients_positive")
    est = obj.get("estimands")
    if not isinstance(est, dict):
        failures.append("estimands_dict")
    else:
        need(set(est) == {"delta_select", "delta_images", "delta_train"},
             "estimands_keys")
        for name in ("delta_select", "delta_images", "delta_train"):
            blk = est.get(name)
            if not isinstance(blk, dict):
                failures.append("estimands.%s_dict" % name)
                continue
            for k in ("point", "ci", "n_used", "n_dropped",
                      "per_partition_point"):
                need(k in blk, "estimands.%s.%s_present" % (name, k))
            need(_is_num(blk.get("point")),
                 "estimands.%s.point" % name)
            ci = blk.get("ci")
            ci_ok = (isinstance(ci, list) and len(ci) == 2
                     and _is_num(ci[0]) and _is_num(ci[1])
                     and float(ci[0]) <= float(ci[1]))
            need(ci_ok, "estimands.%s.ci_pair" % name)
            n_used = int(blk.get("n_used", -1))
            n_drop = int(blk.get("n_dropped", -1))
            need(n_used >= 1, "estimands.%s.n_used_positive" % name)
            need(n_drop >= 0, "estimands.%s.n_dropped_nonneg" % name)
            need(n_used + n_drop == nd, "estimands.%s.used_plus_dropped"
                 % name)
            ppp = blk.get("per_partition_point")
            if not isinstance(ppp, dict):
                failures.append("estimands.%s.per_partition_point_dict" % name)
            else:
                need(set(ppp) == set(salts),
                     "estimands.%s.per_partition_point_salts" % name)
                vals = [ppp.get(s) for s in salts]
                need(all(_is_num(v) for v in vals),
                     "estimands.%s.per_partition_point_numbers" % name)
                if all(_is_num(v) for v in vals) and _is_num(blk.get("point")):
                    need(abs(float(np.mean([float(v) for v in vals]))
                             - float(blk["point"])) <= 1e-12,
                         "estimands.%s.point_is_mean" % name)
    ds = obj.get("draw_spec")
    if not isinstance(ds, dict):
        failures.append("draw_spec_dict")
    else:
        need(int(ds.get("n_draws", -1)) == nd, "draw_spec.n_draws")
        need(int(ds.get("seed", -1)) == int(E.PROTOCOL_BOOT_SEED),
             "draw_spec.seed")
        need(ds.get("partitions") == salts, "draw_spec.partitions")
    need(E.assert_aggregate_only(obj) == [], "aggregate_only")
    return {
        "ok": len(failures) == 0,
        "failures": failures[:80],
        "pooling": str(pooling),
        "n_draws": nd,
        "n_used": {e: (est.get(e) or {}).get("n_used")
                   for e in ("delta_select", "delta_images", "delta_train")}
        if isinstance(est, dict) else None,
        "n_dropped": {e: (est.get(e) or {}).get("n_dropped")
                      for e in ("delta_select", "delta_images", "delta_train")}
        if isinstance(est, dict) else None,
    }


# --------------------------------------------------------------------------- #
# Pulled-file guards, layout, events and pull verification
# --------------------------------------------------------------------------- #
def _manifest_paths(root) -> list:
    cands = [Path(root) / "out" / "manifest.json", Path(root) / "manifest.json"]
    return [p for p in cands if p.is_file()]


def _out_dir_of(root) -> Path:
    root = Path(root)
    return root / "out" if (root / "out").is_dir() else root


def _forbidden_text_hits(text) -> list:
    hits = []
    for key in sorted(E.FORBIDDEN_KEYS):
        pat = re.compile(
            r"(?<![A-Za-z0-9_])(?:[\"']" + re.escape(key) + r"[\"']"
            r"|" + re.escape(key) + r")\s*[:=]")
        if pat.search(text):
            hits.append(key)
    return hits


def check_pulled_layout(pulled_root, expected_ids=None) -> dict:
    expected_ids = list(expected_ids or expected_config_ids())
    root = Path(pulled_root)
    if not root.is_dir():
        return {"ok": False, "problems": ["pulled_root_missing"],
                "n_config_json": 0, "n_score_files": 0}
    out_dir = _out_dir_of(root)
    problems = []
    for f in sorted(root.iterdir()):
        if f.is_dir():
            if f.name != "out":
                problems.append("unexpected root dir: " + f.name)
        elif out_dir != root:
            if f.suffix.lower() != ".log":
                problems.append("unexpected root file: " + f.name)
    want_cfg = set(cid + ".json" for cid in expected_ids)
    want_pb = {"protocol_bootstrap__%s__%s.json" % (BACKBONE_NAME, p)
               for p in POOLINGS}
    allowed = want_cfg | want_pb | {"manifest.json", "events.jsonl"}
    names = set()
    for sub in sorted(out_dir.iterdir()):
        if sub.is_dir():
            if sub.name != "scores":
                problems.append("unexpected out dir: " + sub.name)
        else:
            names.add(sub.name)
    if "kernel_error.json" in names:
        problems.append("kernel_error.json present (failed kernel)")
    for n in sorted(names - allowed):
        problems.append("unexpected out file: " + n)
    missing = sorted(allowed - names)
    if missing:
        problems.append("missing out files: " + ",".join(missing[:6]))
    got_score = set()
    sdir = out_dir / "scores"
    if not sdir.is_dir():
        problems.append("scores dir missing")
    else:
        for f in sorted(sdir.iterdir()):
            if f.is_dir():
                problems.append("unexpected scores dir: " + f.name)
            else:
                got_score.add(f.name)
        want_score = {cid + ".csv.gz" for cid in expected_ids}
        miss = sorted(want_score - got_score)
        if miss:
            problems.append("missing score files: " + ",".join(miss[:6]))
        extra = sorted(got_score - want_score)
        if extra:
            problems.append("unexpected score files: " + ",".join(extra[:6]))
    n_cfg = sum(1 for cid in expected_ids
                if (out_dir / (cid + ".json")).is_file())
    return {
        "ok": len(problems) == 0,
        "problems": problems[:50],
        "n_config_json": int(n_cfg),
        "n_score_files": int(len(got_score)),
        "out_dir": str(out_dir),
    }


def guard_pulled_files(pulled_root, expected_ids=None) -> dict:
    """Aggregate-only / forbidden-id guard over every pulled file."""
    expected_ids = list(expected_ids or expected_config_ids())
    root = Path(pulled_root)
    if not root.is_dir():
        return {"ok": False, "problems": ["pulled_root_missing"],
                "files": [], "n_files": 0}
    problems = []
    files = []
    want_score_names = {cid + ".csv.gz" for cid in expected_ids}
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(root).as_posix()
        files.append(rel)
        low = rel.lower()
        if low.endswith(".npz") or "private_scores" in low:
            problems.append("private scores forbidden: " + rel)
            continue
        if low.endswith(".csv.gz"):
            if f.name not in want_score_names:
                problems.append("unexpected score file: " + rel)
                continue
            try:
                E.verify_score_file(f)
            except E.EvalError as exc:
                problems.append("score file invalid %s: %s"
                                % (rel, exc.code))
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            problems.append("unreadable: " + rel)
            continue
        if low.endswith(".json"):
            try:
                obj = json.loads(text)
            except ValueError:
                problems.append("invalid json: " + rel)
                continue
            for p in E.assert_aggregate_only(obj):
                problems.append("%s: %s" % (rel, p))
        elif low.endswith(".jsonl"):
            for i, line in enumerate(text.splitlines()):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    problems.append("invalid jsonl line %d: %s" % (i, rel))
                    continue
                for p in E.assert_aggregate_only(obj):
                    problems.append("%s[%d]: %s" % (rel, i, p))
        else:
            for key in _forbidden_text_hits(text):
                problems.append("forbidden key token %s in %s" % (key, rel))
    return {"ok": len(problems) == 0, "problems": problems[:50],
            "files": files, "n_files": len(files)}


def _events_check(manifest, pulled_root, ids) -> dict:
    out_dir = _out_dir_of(pulled_root)
    ev_name = str(manifest.get("events_file") or "events.jsonl")
    ev_path = out_dir / ev_name
    if not ev_path.is_file():
        return {"ok": False, "problems": ["events_file_missing"]}
    problems = []
    sha = E.sha256_file(ev_path)
    size = int(ev_path.stat().st_size)
    if manifest.get("events_sha256") is not None \
            and sha != manifest.get("events_sha256"):
        problems.append("events_sha256_mismatch")
    if manifest.get("events_bytes") is not None \
            and size != int(manifest.get("events_bytes")):
        problems.append("events_bytes_mismatch")
    done_by_cid = {}
    pb_done = {}
    grid_done_all_complete = None
    n_events = 0
    for line in ev_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            problems.append("events_invalid_jsonl")
            break
        n_events += 1
        if not isinstance(rec, dict):
            problems.append("events_not_dict")
            continue
        if rec.get("banner") != BANNER:
            problems.append("events_banner")
        if rec.get("task") != TASK_ID:
            problems.append("events_task")
        if E.assert_aggregate_only(rec):
            problems.append("events_aggregate_only")
        if rec.get("event") == "config_done" and rec.get("config_id"):
            done_by_cid[str(rec["config_id"])] = rec.get("json_sha256")
        if rec.get("event") == "protocol_bootstrap_done":
            pb_done[str(rec.get("pooling"))] = rec.get("sha256")
        if rec.get("event") == "grid_done":
            grid_done_all_complete = bool(rec.get("all_complete"))
    entries = manifest.get("configs") or []
    entry_ids = set()
    for e in entries:
        if not isinstance(e, dict):
            continue
        cid = str(e.get("config_id"))
        entry_ids.add(cid)
        if e.get("status") in ("OK", "SKIP_COMPLETED"):
            if done_by_cid.get(cid) != e.get("json_sha256"):
                problems.append("events_config_done_missing_or_mismatch:"
                                + cid)
        elif cid not in done_by_cid:
            problems.append("events_skip_without_done:" + cid)
    if grid_done_all_complete is not True:
        problems.append("events_grid_done_not_all_complete")
    if set(done_by_cid) != entry_ids:
        problems.append("events_config_done_set_mismatch")
    pb_info = manifest.get("protocol_bootstrap") or {}
    for pooling in POOLINGS:
        info = pb_info.get(pooling) or {}
        if info.get("status") == "ok":
            want = info.get("sha256")
            if pb_done.get(pooling) != want:
                problems.append("events_protocol_bootstrap_done_mismatch:"
                                + pooling)
        else:
            problems.append("events_protocol_bootstrap_not_ok:" + pooling)
    return {"ok": len(problems) == 0,
            "problems": sorted(set(problems))[:30],
            "n_events": n_events, "n_config_done": len(done_by_cid),
            "events_sha256": sha}


def verify_pulled(pulled_root, *, expected_ids=None, synthetic=False,
                  protocol_sha256_now=None, strict=None) -> dict:
    """Allowlist + layout + manifest sha + guards + scores + protocol boot."""
    strict = (not bool(synthetic)) if strict is None else bool(strict)
    ids = list(expected_ids or expected_config_ids())
    root = Path(pulled_root)
    problems = []
    checks = {}
    files = {}

    allow = K.check_pull_allowlist(root)
    checks["allowlist_ok"] = bool(allow["ok"])
    problems.extend("allowlist: " + p for p in allow.get("problems", []))

    layout = check_pulled_layout(root, ids)
    checks["layout_ok"] = bool(layout["ok"])
    problems.extend("layout: " + p for p in layout.get("problems", []))

    guard = guard_pulled_files(root, ids)
    checks["aggregate_guard_ok"] = bool(guard["ok"])
    problems.extend("guard: " + p for p in guard.get("problems", []))

    mpaths = _manifest_paths(root)
    checks["manifest_unique"] = len(mpaths) == 1
    if len(mpaths) != 1:
        problems.append("manifest_count=%d" % len(mpaths))
    manifest = None
    if len(mpaths) == 1:
        try:
            manifest = json.loads(mpaths[0].read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                manifest = None
                problems.append("manifest_not_dict")
        except (OSError, ValueError) as exc:
            problems.append("manifest_unreadable: %s" % type(exc).__name__)
    checks["manifest_present"] = isinstance(manifest, dict)
    out_dir = _out_dir_of(root)
    entries = {}
    pb_info = {}
    if isinstance(manifest, dict):
        checks["manifest_banner_stamp"] = bool(
            manifest.get("banner") == BANNER
            and manifest.get("stamp") == STAMP)
        checks["manifest_task"] = manifest.get("task") == TASK_ID
        checks["manifest_backbone"] = manifest.get("backbone") == BACKBONE_NAME
        checks["manifest_n_configs"] = int(
            manifest.get("n_configs", -1)) == len(ids)
        checks["manifest_all_complete"] = manifest.get("all_complete") is True
        checks["manifest_failed_empty"] = manifest.get("failed") == []
        checks["manifest_no_deadline_miss"] = (
            manifest.get("not_run_deadline") == [])
        comp = list(manifest.get("completed") or [])
        checks["manifest_completed_set"] = (
            len(comp) == len(ids) and set(comp) == set(ids))
        checks["manifest_wall_not_over_cap"] = (
            manifest.get("wall_over_cap") is False)
        checks["manifest_aggregate_only"] = (
            E.assert_aggregate_only(manifest) == [])
        checks["manifest_per_config_bootstrap_false"] = (
            manifest.get("per_config_bootstrap") is False)
        checks["manifest_protocol_boot_n"] = (
            int(manifest.get("protocol_boot_n", -1)) == int(E.PROTOCOL_BOOT_N)
            if strict else int(manifest.get("protocol_boot_n", -1)) >= 1)
        checks["manifest_seed"] = (
            int(manifest.get("seed", -1)) == int(E.PROTOCOL_BOOT_SEED))
        checks["manifest_alpha"] = (
            _is_num(manifest.get("alpha"))
            and abs(float(manifest.get("alpha")) - float(E.ALPHA)) < 1e-12)
        checks["manifest_n_boot"] = (
            int(manifest.get("n_boot", -1)) == int(E.N_BOOT)
            if strict else int(manifest.get("n_boot", -1)) >= 1)
        psha = manifest.get("protocol_sha256")
        fsha = manifest.get("freeze_sha256")
        checks["manifest_protocol_equals_freeze"] = bool(
            K._is_hex64(psha) and psha == fsha)
        if protocol_sha256_now is not None:
            checks["manifest_protocol_matches_now"] = (
                psha == protocol_sha256_now)
        checks["manifest_protocol_matches_now"] = checks.get(
            "manifest_protocol_matches_now", True)
        if strict:
            checks["manifest_metadata_sha"] = (
                manifest.get("metadata_sha256") == METADATA_SHA256)
            checks["manifest_features_sha"] = (
                manifest.get("features_sha256") == FEATURE_SHA256)
            checks["manifest_dim"] = int(manifest.get("dim", -1)) == FEATURE_DIM
        else:
            checks["manifest_metadata_sha"] = K._is_hex64(
                manifest.get("metadata_sha256"))
            checks["manifest_features_sha"] = K._is_hex64(
                manifest.get("features_sha256"))
            checks["manifest_dim"] = int(manifest.get("dim", -1)) > 0
        pp = manifest.get("payload_sha256")
        checks["manifest_payload_pins_ok"] = bool(
            isinstance(pp, dict)
            and pp.get("rob_engine.py") == EXPECTED_ENGINE_SHA["rob_engine.py"]
            and pp.get("rob_grid_kernel.py")
            == EXPECTED_ENGINE_SHA["rob_grid_kernel.py"])
        for k in ("manifest_banner_stamp", "manifest_task", "manifest_backbone",
                  "manifest_n_configs", "manifest_all_complete",
                  "manifest_failed_empty", "manifest_no_deadline_miss",
                  "manifest_completed_set", "manifest_wall_not_over_cap",
                  "manifest_aggregate_only",
                  "manifest_per_config_bootstrap_false",
                  "manifest_protocol_boot_n", "manifest_seed",
                  "manifest_alpha", "manifest_n_boot",
                  "manifest_protocol_equals_freeze",
                  "manifest_protocol_matches_now", "manifest_metadata_sha",
                  "manifest_features_sha", "manifest_dim",
                  "manifest_payload_pins_ok"):
            if not checks[k]:
                problems.append("check failed: " + k)
        for e in manifest.get("configs") or []:
            if isinstance(e, dict) and e.get("config_id"):
                entries[str(e["config_id"])] = e
        checks["manifest_entries_count"] = len(entries) == len(ids)
        if not checks["manifest_entries_count"]:
            problems.append("manifest entries=%d" % len(entries))
        pb_info = manifest.get("protocol_bootstrap") or {}
        if not isinstance(pb_info, dict):
            pb_info = {}
            problems.append("manifest protocol_bootstrap not dict")
        events = _events_check(manifest, root, ids)
        checks["events_ok"] = bool(events["ok"])
        problems.extend("events: " + p for p in events.get("problems", []))
    else:
        events = {"ok": False, "problems": ["manifest_missing"]}

    # Protocol bootstrap JSONs (once per pooling).
    pb_parsed = {}
    for pooling in POOLINGS:
        fname = "protocol_bootstrap__%s__%s.json" % (BACKBONE_NAME, pooling)
        p = out_dir / fname
        if not p.is_file():
            problems.append("missing protocol bootstrap: " + fname)
            continue
        raw_sha = E.sha256_file(p)
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            problems.append("unparseable protocol bootstrap: " + fname)
            continue
        pb_parsed[pooling] = obj
        info = pb_info.get(pooling) or {}
        if info.get("file") != fname:
            problems.append("protocol_bootstrap manifest file: " + pooling)
        if info.get("sha256") != raw_sha:
            problems.append("protocol_bootstrap sha mismatch: " + pooling)
        if info.get("bytes") is not None \
                and int(info.get("bytes")) != int(p.stat().st_size):
            problems.append("protocol_bootstrap bytes mismatch: " + pooling)
        san = check_protocol_bootstrap(
            obj, pooling=pooling, strict=strict,
            n_draws_expected=info.get("n_draws"))
        checks["protocol_bootstrap_%s_ok" % pooling] = bool(san["ok"])
        if not san["ok"]:
            problems.append("protocol_bootstrap %s: %s"
                            % (pooling, san["failures"][:5]))
        files["out/" + fname] = {
            "bytes": int(p.stat().st_size), "sha256": raw_sha,
            "manifest_sha256": info.get("sha256"),
            "sha_matches_manifest": info.get("sha256") == raw_sha,
            "n_draws": obj.get("n_draws"),
            "n_used": san.get("n_used"), "n_dropped": san.get("n_dropped")}

    # 22 config JSONs + 22 score files.
    all_configs_ok = True
    per_config_points = {}
    for cid in ids:
        p = out_dir / (cid + ".json")
        ent = entries.get(cid)
        if not p.is_file() or not isinstance(ent, dict):
            problems.append("missing config json: " + cid)
            all_configs_ok = False
            continue
        raw_sha = E.sha256_file(p)
        size = int(p.stat().st_size)
        want_sha = ent.get("json_sha256")
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            problems.append("unparseable config json: " + cid)
            all_configs_ok = False
            continue
        ok_sha = bool(want_sha is not None and raw_sha == want_sha)
        ok_ent = ent.get("status") in ("OK", "SKIP_COMPLETED")
        pin_kwargs = {}
        if isinstance(manifest, dict):
            pin_kwargs = {
                "protocol_sha256": manifest.get("protocol_sha256"),
                "freeze_sha256": manifest.get("freeze_sha256"),
                "metadata_sha256": manifest.get("metadata_sha256"),
                "features_sha256": manifest.get("features_sha256"),
                "expected_dim": int(manifest.get("dim", -1))
                if strict else None,
            }
            if not strict:
                pin_kwargs = {
                    "protocol_sha256": manifest.get("protocol_sha256"),
                    "freeze_sha256": manifest.get("freeze_sha256"),
                    "metadata_sha256": manifest.get("metadata_sha256"),
                    "features_sha256": manifest.get("features_sha256"),
                }
        san = check_config_sanity(
            obj, expected_config_id=cid, strict=strict, **pin_kwargs)
        fails = list(san["failures"])
        if not ok_sha:
            fails.append("score_sha_vs_manifest")
        if not ok_ent:
            fails.append("manifest_entry_status")
        if fails:
            all_configs_ok = False
            problems.append("config %s: %s" % (cid, fails[:6]))
        files["out/" + cid + ".json"] = {
            "bytes": size, "sha256": raw_sha,
            "manifest_sha256": want_sha,
            "sha_matches_manifest": ok_sha, "status": obj.get("status")}
        per_config_points[cid] = {
            "delta_select": ((obj.get("primary_delta_select") or {})
                             .get("point")),
            "delta_images": (((obj.get("secondary_deltas") or {})
                              .get("delta_images") or {}).get("point")),
            "delta_train": (((obj.get("secondary_deltas") or {})
                             .get("delta_train") or {}).get("point")),
        }
        # score file
        sf = out_dir / "scores" / (cid + ".csv.gz")
        sfe = ent.get("score_file") or {}
        if not sf.is_file():
            problems.append("missing score file: " + cid)
            all_configs_ok = False
            continue
        expect_counts = {}
        ac = obj.get("arm_counts") if isinstance(obj, dict) else {}
        try:
            expect_counts = {arm: int((ac.get(arm) or {}).get("n_patients"))
                             for arm in E.SCORE_ARMS}
            info = E.verify_score_file(
                sf, expected_counts=expect_counts,
                expected_backbone=BACKBONE_NAME,
                expected_pooling=str(obj.get("pooling")),
                expected_salt=str(obj.get("salt")))
        except E.EvalError as exc:
            problems.append("score file verify %s: %s" % (cid, exc.code))
            all_configs_ok = False
            continue
        s_sha = info["sha256"]
        if sfe.get("sha256") is not None and sfe.get("sha256") != s_sha:
            problems.append("score sha vs manifest: " + cid)
            all_configs_ok = False
        if sfe.get("bytes") is not None \
                and int(sfe.get("bytes")) != int(info["bytes"]):
            problems.append("score bytes vs manifest: " + cid)
            all_configs_ok = False
        if sfe.get("n_rows") is not None \
                and int(sfe.get("n_rows")) != int(info["n_rows"]):
            problems.append("score rows vs manifest: " + cid)
            all_configs_ok = False
        if sum(expect_counts.values()) != int(info["n_rows"]):
            problems.append("score n_rows vs arm counts: " + cid)
            all_configs_ok = False
        if strict:
            expected_rows = E.N_PATIENTS + 3 * E.N_BIOPSIED_PATIENTS
            if int(info["n_rows"]) != expected_rows:
                problems.append("score n_rows_3722: " + cid)
                all_configs_ok = False
            for arm_name, want in EXPECTED_ARM_COUNTS.items():
                if int(info["arm_counts"].get(arm_name, -1)) \
                        != int(want["n_patients"]):
                    problems.append("score arm_count %s: %s" % (arm_name, cid))
                    all_configs_ok = False
        files["out/scores/" + cid + ".csv.gz"] = {
            "bytes": int(info["bytes"]), "sha256": s_sha,
            "manifest_sha256": sfe.get("sha256"),
            "sha_matches_manifest": sfe.get("sha256") == s_sha,
            "n_rows": int(info["n_rows"]),
            "arm_counts": info["arm_counts"]}
    checks["all_22_configs_ok"] = bool(
        all_configs_ok and len(ids) == len(EXPECTED_CONFIG_IDS))

    # cross-check protocol bootstrap points vs mean of per-partition points
    for pooling in POOLINGS:
        pb = pb_parsed.get(pooling)
        if not isinstance(pb, dict):
            continue
        est = pb.get("estimands") or {}
        for e_name in ("delta_select", "delta_images", "delta_train"):
            vals = []
            ok = True
            for salt in E.PROTOCOL_BOOT_SALTS:
                cid = E.config_id_of(BACKBONE_NAME, salt, pooling)
                v = (per_config_points.get(cid) or {}).get(e_name)
                if not _is_num(v):
                    ok = False
                    break
                vals.append(float(v))
            if not ok or not _is_num((est.get(e_name) or {}).get("point")):
                problems.append("protocol point source missing: %s %s"
                                % (pooling, e_name))
                continue
            m = float(np.mean(vals))
            p = float((est.get(e_name) or {}).get("point"))
            if abs(m - p) > 1e-12:
                problems.append("protocol point != mean of config points: "
                                "%s %s diff=%g" % (pooling, e_name,
                                                  abs(m - p)))
    checks["protocol_points_match_configs"] = not any(
        p.startswith("protocol point") for p in problems)

    # unexpected extra JSONs / dirs in out/
    expected_json = {cid + ".json" for cid in ids} | {
        "protocol_bootstrap__%s__%s.json" % (BACKBONE_NAME, p)
        for p in POOLINGS} | {"manifest.json"}
    extras = sorted(f.name for f in out_dir.glob("*.json")
                    if f.name not in expected_json)
    checks["no_extra_json"] = extras == []
    if extras:
        problems.append("unexpected json files: %s" % extras[:5])
    for f in root.rglob("*"):
        if f.is_file() and (f.suffix.lower() == ".npz"
                            or "private_scores" in f.name):
            problems.append("private scores in pulled: " + str(f))
    checks["no_private_scores"] = not any(
        "private scores" in p for p in problems)

    # every pulled file's sha recorded
    for rel in allow.get("files", []):
        if rel in files:
            continue
        f = root / rel
        if f.is_file():
            files[rel] = {"bytes": int(f.stat().st_size),
                          "sha256": E.sha256_file(f),
                          "note": "log or manifest (no manifest sha ref)"}
    checks["manifest_sha256"] = (
        E.sha256_file(mpaths[0]) if len(mpaths) == 1 else None)
    ok = (not problems) and all(
        checks.get(k) is True for k in (
            "allowlist_ok", "layout_ok", "aggregate_guard_ok",
            "manifest_unique", "manifest_present", "events_ok",
            "protocol_bootstrap_max_ok", "protocol_bootstrap_mean_ok",
            "all_22_configs_ok", "protocol_points_match_configs",
            "no_extra_json", "no_private_scores"))
    return {
        "ok": bool(ok), "checks": checks, "problems": problems[:80],
        "files": files, "pulled_root": str(root),
        "expected_config_ids": list(ids),
        "n_expected_configs": len(ids),
        "events_check": events,
        "layout": layout,
        "aggregate_guard": guard,
        "pull_allowlist": allow,
    }


# --------------------------------------------------------------------------- #
# Reference check: 22 configs' point AUROCs vs rob-t7 outputs (<= 1e-6)
# --------------------------------------------------------------------------- #
def compare_auroc_to_reference(obj, ref, *, tolerance=AUROC_TOL) -> dict:
    differences = []
    out = {}
    max_diff = 0.0
    have_any = False
    for arm in ARMS:
        obs = ((obj.get("arms") or {}).get(arm) or {}).get("auroc")
        r = ((ref.get("arms") or {}).get(arm) or {}).get("auroc")
        if _is_num(obs) and _is_num(r):
            diff = abs(float(obs) - float(r))
            max_diff = max(max_diff, diff)
            have_any = True
            good = bool(diff <= float(tolerance))
        else:
            diff = None
            good = False
        out[arm] = {"observed": obs, "reference": r, "abs_diff": diff,
                    "ok": good}
        if not good:
            differences.append("auroc.%s diff=%s" % (arm, diff))
    return {
        "ok": bool(not differences and have_any),
        "arms": out,
        "max_abs_diff": float(max_diff) if have_any else None,
        "tolerance": float(tolerance),
        "differences": differences,
    }


def reference_check_all(out_dir, reference_dir=REFERENCE_DIR_DEFAULT, *,
                        expected_ids=None, tolerance=AUROC_TOL,
                        write_path=None) -> dict:
    ids = list(expected_ids or expected_config_ids())
    out_dir = Path(out_dir)
    reference_dir = Path(reference_dir)
    problems = []
    per_config = {}
    ref_hashes = {}
    overall_max = 0.0
    n_arms = 0
    n_arms_ok = 0
    for cid in ids:
        op = out_dir / (cid + ".json")
        rp = reference_dir / (cid + ".json")
        if not op.is_file():
            problems.append("missing config json: " + cid)
            per_config[cid] = {"ok": False, "problems": ["missing_output"]}
            continue
        if not rp.is_file():
            problems.append("missing reference json: " + cid)
            per_config[cid] = {"ok": False,
                               "problems": ["missing_reference"]}
            continue
        try:
            o = json.loads(op.read_text(encoding="utf-8"))
            r = json.loads(rp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            problems.append("unparseable json: " + cid)
            per_config[cid] = {"ok": False, "problems": ["unparseable"]}
            continue
        ref_hashes[cid] = E.sha256_file(rp)
        cmp = compare_auroc_to_reference(o, r, tolerance=tolerance)
        for arm in ARMS:
            n_arms += 1
            if cmp["arms"][arm]["ok"]:
                n_arms_ok += 1
        if cmp["max_abs_diff"] is not None:
            overall_max = max(overall_max, float(cmp["max_abs_diff"]))
        if not cmp["ok"]:
            problems.extend(cid + ": " + d for d in cmp["differences"])
        per_config[cid] = cmp
    out = {
        "banner": BANNER, "stamp": STAMP, "paper_banner": PAPER_BANNER,
        "task": TASK_ID, "checked_utc": _utc(),
        "out_dir": str(out_dir), "reference_dir": str(reference_dir),
        "reference_note": (
            "runs/paper0/rob-t7/out (ConvNeXt, pre-change engine; seen); "
            "b3-fold reference is SEEN, excluded from primary"),
        "tolerance": float(tolerance),
        "n_configs": len(ids),
        "n_configs_ok": sum(1 for c in per_config.values() if c.get("ok")),
        "n_arms": int(n_arms), "n_arms_ok": int(n_arms_ok),
        "max_abs_diff_overall": float(overall_max),
        "ok": bool(not problems and n_arms_ok == n_arms
                   and n_arms == len(ids) * len(ARMS)),
        "problems": problems[:60],
        "per_config": per_config,
        "reference_file_sha256": ref_hashes,
    }
    if write_path is not None:
        out["reference_check_sha256"] = _write_json_atomic(write_path, out)
    return out


# --------------------------------------------------------------------------- #
# Finalize / verify
# --------------------------------------------------------------------------- #
def verify_out_dir(out_dir, *, kernel_slug=None, kernel_version=None,
                   expected_ids=None, synthetic=False,
                   protocol_sha256_now=None, features_sha256=None,
                   metadata_sha256=None, scores_dir=None,
                   reference_dir=REFERENCE_DIR_DEFAULT,
                   check_reference=True) -> dict:
    strict = not bool(synthetic)
    out_dir = Path(out_dir)
    ids = list(expected_ids or expected_config_ids())
    failures = []
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        return {"ok": False, "failures": ["manifest_missing"],
                "n_configs": 0, "configs": []}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"ok": False, "failures": ["manifest_invalid_json"],
                "n_configs": 0, "configs": []}
    if not isinstance(manifest, dict):
        return {"ok": False, "failures": ["manifest_not_dict"],
                "n_configs": 0, "configs": []}
    if manifest.get("banner") != BANNER:
        failures.append("manifest.banner")
    if manifest.get("stamp") != STAMP:
        failures.append("manifest.stamp")
    if manifest.get("task") != TASK_ID:
        failures.append("manifest.task")
    if manifest.get("backbone") != BACKBONE_NAME:
        failures.append("manifest.backbone")
    if strict and int(manifest.get("dim", -1)) != FEATURE_DIM:
        failures.append("manifest.dim")
    if not strict and int(manifest.get("dim", -1)) <= 0:
        failures.append("manifest.dim_positive")
    if int(manifest.get("n_configs", -1)) != len(ids):
        failures.append("manifest.n_configs")
    if manifest.get("all_complete") is not True:
        failures.append("manifest.all_complete")
    if manifest.get("failed") not in ([], None):
        failures.append("manifest.failed_nonempty")
    comp = list(manifest.get("completed") or [])
    if len(comp) != len(ids) or set(comp) != set(ids):
        failures.append("manifest.completed_set")
    if list(manifest.get("not_run_deadline") or []):
        failures.append("manifest.not_run_deadline_nonempty")
    if manifest.get("wall_over_cap") is True:
        failures.append("manifest.wall_over_cap")
    if manifest.get("per_config_bootstrap") is not False:
        failures.append("manifest.per_config_bootstrap_false")
    if int(manifest.get("protocol_boot_n", -1)) != int(E.PROTOCOL_BOOT_N) \
            and strict:
        failures.append("manifest.protocol_boot_n_5000")
    if int(manifest.get("seed", -1)) != int(E.PROTOCOL_BOOT_SEED):
        failures.append("manifest.seed_20261220")
    if manifest.get("kernel_slug") != kernel_slug:
        failures.append("manifest.kernel_slug")
    if kernel_version is not None \
            and manifest.get("kernel_version") != int(kernel_version):
        failures.append("manifest.kernel_version")
    proto = manifest.get("protocol_sha256")
    frz = manifest.get("freeze_sha256")
    if not (K._is_hex64(proto) and proto == frz):
        failures.append("manifest.protocol_freeze_pins")
    if protocol_sha256_now is not None and proto != protocol_sha256_now:
        failures.append("manifest.protocol_matches_now")
    if strict and manifest.get("metadata_sha256") != METADATA_SHA256:
        failures.append("manifest.metadata_sha256")
    if strict and manifest.get("features_sha256") != FEATURE_SHA256:
        failures.append("manifest.features_sha256")
    pp = manifest.get("payload_sha256") or {}
    if (pp.get("rob_engine.py") != EXPECTED_ENGINE_SHA["rob_engine.py"]
            or pp.get("rob_grid_kernel.py")
            != EXPECTED_ENGINE_SHA["rob_grid_kernel.py"]):
        failures.append("manifest.payload_pins")
    final_sha_map = manifest.get("final_json_sha256")
    if not isinstance(final_sha_map, dict) or set(final_sha_map) != set(ids):
        failures.append("manifest.final_json_sha256_set")
        final_sha_map = {}
    pb_names = {"protocol_bootstrap__%s__%s.json" % (BACKBONE_NAME, p)
                for p in POOLINGS}
    final_pb_map = manifest.get("final_protocol_sha256")
    if not isinstance(final_pb_map, dict) or set(final_pb_map) != pb_names:
        failures.append("manifest.final_protocol_sha256_set")
        final_pb_map = {}
    if E.assert_aggregate_only(manifest):
        failures.append("manifest.aggregate_only")

    summaries = []
    entries = {}
    for e in manifest.get("configs") or []:
        if isinstance(e, dict) and e.get("config_id"):
            entries[str(e["config_id"])] = e
    for cid in ids:
        p = out_dir / (cid + ".json")
        if not p.is_file():
            failures.append("missing_config_json.%s" % cid)
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            failures.append("invalid_json.%s" % cid)
            continue
        if final_sha_map.get(cid) != E.sha256_file(p):
            failures.append("final_json_sha256.%s" % cid)
        if kernel_slug is not None and obj.get("kernel_slug") != kernel_slug:
            failures.append("config.kernel_slug.%s" % cid)
        if kernel_version is not None \
                and obj.get("kernel_version") != int(kernel_version):
            failures.append("config.kernel_version.%s" % cid)
        san = check_config_sanity(
            obj, expected_config_id=cid, protocol_sha256=proto,
            freeze_sha256=frz,
            metadata_sha256=manifest.get("metadata_sha256"),
            features_sha256=manifest.get("features_sha256"),
            expected_dim=int(manifest.get("dim", -1))
            if strict else None,
            strict=strict)
        for f in san["failures"]:
            failures.append("%s:%s" % (cid, f))
        summary = dict(san)
        summary["status"] = obj.get("status")
        summary["auroc"] = {arm: (obj.get("arms") or {}).get(arm, {}).get(
            "auroc") for arm in ARMS}
        summary["primary_delta_select"] = obj.get("primary_delta_select")
        summary["secondary_deltas"] = obj.get("secondary_deltas")
        summary["mechanism_identity_residual"] = (
            (obj.get("mechanism") or {}).get("identity_residual"))
        summaries.append(summary)

    # protocol bootstrap files
    for pooling in POOLINGS:
        fname = "protocol_bootstrap__%s__%s.json" % (BACKBONE_NAME, pooling)
        p = out_dir / fname
        if not p.is_file():
            failures.append("missing_protocol_bootstrap.%s" % pooling)
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            failures.append("invalid_protocol_bootstrap.%s" % pooling)
            continue
        if final_pb_map.get(fname) != E.sha256_file(p):
            failures.append("final_protocol_sha256.%s" % pooling)
        pb_info = (manifest.get("protocol_bootstrap") or {}).get(pooling) or {}
        san = check_protocol_bootstrap(
            obj, pooling=pooling, strict=strict,
            n_draws_expected=(pb_info.get("n_draws") if not strict
                              else None))
        if strict and int(obj.get("n_draws", -1)) != int(E.PROTOCOL_BOOT_N):
            failures.append("protocol_bootstrap.%s.n_draws_5000" % pooling)
        for f in san["failures"]:
            failures.append("protocol_bootstrap.%s:%s" % (pooling, f))

    # score files on disk
    sdir = Path(scores_dir) if scores_dir else (out_dir / "scores")
    score_ok = True
    score_files = []
    for cid in ids:
        sf = sdir / (cid + ".csv.gz")
        if not sf.is_file():
            failures.append("missing_score_file.%s" % cid)
            score_ok = False
            continue
        cfg_path = out_dir / (cid + ".json")
        obj = {}
        if cfg_path.is_file():
            try:
                obj = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                obj = {}
        ac = obj.get("arm_counts") or {}
        try:
            expect_counts = {arm: int((ac.get(arm) or {}).get("n_patients"))
                             for arm in E.SCORE_ARMS}
            info = E.verify_score_file(
                sf, expected_counts=expect_counts,
                expected_backbone=BACKBONE_NAME,
                expected_pooling=str(obj.get("pooling")),
                expected_salt=str(obj.get("salt")))
        except (KeyError, TypeError, ValueError, E.EvalError) as exc:
            failures.append("score_file_verify.%s:%s"
                            % (cid, getattr(exc, "code", type(exc).__name__)))
            score_ok = False
            continue
        ent = entries.get(cid) or {}
        sfe = ent.get("score_file") or {}
        if sfe.get("sha256") is not None \
                and sfe.get("sha256") != info["sha256"]:
            failures.append("score_sha_vs_manifest.%s" % cid)
            score_ok = False
        score_files.append({
            "config_id": cid, "sha256": info["sha256"],
            "bytes": info["bytes"], "n_rows": info["n_rows"],
            "arm_counts": info["arm_counts"]})

    extra_json = sorted(
        f.name for f in out_dir.glob("*.json")
        if f.name not in (RESULTS_ALLOWED_JSON | set(cid + ".json" for cid in ids)
                          | pb_names))
    if extra_json:
        failures.append("unexpected_json:" + ",".join(extra_json[:5]))

    # reference check
    ref_ok = True
    ref_summary = None
    if check_reference:
        rp = out_dir / "reference_check.json"
        if not rp.is_file():
            failures.append("reference_check_missing")
            ref_ok = False
        else:
            try:
                rc = json.loads(rp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                failures.append("reference_check_invalid")
                rc = None
                ref_ok = False
            if isinstance(rc, dict):
                ref_summary = {
                    "ok": rc.get("ok"),
                    "n_configs": rc.get("n_configs"),
                    "n_configs_ok": rc.get("n_configs_ok"),
                    "n_arms": rc.get("n_arms"), "n_arms_ok": rc.get("n_arms_ok"),
                    "max_abs_diff_overall": rc.get("max_abs_diff_overall"),
                    "tolerance": rc.get("tolerance"),
                }
                if rc.get("ok") is not True:
                    failures.append("reference_check_not_ok")
                    ref_ok = False
            else:
                ref_ok = False
    else:
        ref_summary = {"skipped": True}

    return {
        "ok": len(failures) == 0,
        "failures": failures[:100],
        "n_configs": len(summaries),
        "n_configs_expected": len(ids),
        "manifest_summary": {
            "task": manifest.get("task"),
            "backbone": manifest.get("backbone"),
            "dim": manifest.get("dim"),
            "n_configs": manifest.get("n_configs"),
            "all_complete": manifest.get("all_complete"),
            "protocol_sha256": proto,
            "freeze_sha256": frz,
            "metadata_sha256": manifest.get("metadata_sha256"),
            "features_sha256": manifest.get("features_sha256"),
            "n_boot": manifest.get("n_boot"),
            "seed": manifest.get("seed"),
            "alpha": manifest.get("alpha"),
            "protocol_boot_n": manifest.get("protocol_boot_n"),
            "per_config_bootstrap": manifest.get("per_config_bootstrap"),
            "payload_sha256": pp,
            "elapsed_s": manifest.get("elapsed_s"),
            "wall_cap_s": manifest.get("wall_cap_s"),
            "wall_over_cap": manifest.get("wall_over_cap"),
            "kernel_slug": manifest.get("kernel_slug"),
            "kernel_version": manifest.get("kernel_version"),
            "events_sha256": manifest.get("events_sha256"),
            "events_bytes": manifest.get("events_bytes"),
        },
        "configs": summaries,
        "score_files": score_files,
        "n_score_files": len(score_files),
        "reference": ref_summary,
    }


def finalize_shard(pulled_root, out_dir, *, kernel_slug, kernel_version,
                   protocol_path=DEFAULT_PROTOCOL_PATH,
                   freeze_path=DEFAULT_FREEZE_PATH,
                   synthetic=False, expected_ids=None,
                   change_record_path=ENGINE_CHANGE_RECORD_DEFAULT,
                   scores_dir=None, reference_dir=REFERENCE_DIR_DEFAULT,
                   check_reference=True, task_id=TASK_ID,
                   receipts_path=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = list(expected_ids or expected_config_ids())
    engine_pins = load_engine_pins(change_record_path)
    protocol_sha_now = None
    freeze_info = None
    if not synthetic:
        freeze_info = E.verify_freeze(freeze_path=freeze_path,
                                      protocol_path=protocol_path)
        protocol_sha_now = freeze_info["protocol_sha256"]
    verify = verify_pulled(
        pulled_root, expected_ids=ids, synthetic=synthetic,
        protocol_sha256_now=protocol_sha_now)
    record = {
        "banner": BANNER, "stamp": STAMP, "paper_banner": PAPER_BANNER,
        "task": str(task_id), "checked_utc": _utc(),
        "kernel_slug": str(kernel_slug),
        "kernel_version": int(kernel_version),
        "pulled_root": str(pulled_root),
        "out_dir": str(out_dir),
        "synthetic": bool(synthetic),
        "engine_pins": engine_pins,
        "freeze_now": freeze_info,
        "verify_pulled": verify,
        "finalize": None,
        "scores": None,
        "reference": None,
        "verification": None,
        "ok": False,
        "problems": list(verify["problems"]),
    }
    if not verify["ok"]:
        sha = _write_json_atomic(out_dir / "verify_record.json", record)
        record["verify_record_sha256"] = sha
        if receipts_path:
            _write_json_atomic(receipts_path, record)
        return record
    fin = K.finalize_pull(pulled_root, out_dir,
                          kernel_slug=str(kernel_slug),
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
        "n_protocol_bootstrap_files": fin["n_protocol_bootstrap_files"],
        "n_score_files_verified": fin["n_score_files_verified"],
    }
    # Copy the 22 label-free score files to the ticket's scores/ dir, verified.
    pulled_out = _out_dir_of(Path(pulled_root))
    sdir = Path(scores_dir) if scores_dir else (out_dir / "scores")
    sdir.mkdir(parents=True, exist_ok=True)
    pulled_manifest = json.loads(
        _manifest_paths(pulled_root)[0].read_text(encoding="utf-8"))
    entries = {e["config_id"]: e for e in pulled_manifest.get("configs", [])
               if isinstance(e, dict) and e.get("config_id")}
    cfg_objs = {}
    for cid in ids:
        p = out_dir / (cid + ".json")
        if p.is_file():
            cfg_objs[cid] = json.loads(p.read_text(encoding="utf-8"))
    copied = []
    copy_ok = True
    for cid in ids:
        src = pulled_out / "scores" / (cid + ".csv.gz")
        dst = sdir / (cid + ".csv.gz")
        tmp = str(dst) + ".tmp"
        shutil.copyfile(str(src), tmp)
        os.replace(tmp, str(dst))
        info = E.verify_score_file(
            dst,
            expected_counts={arm: int(
                (cfg_objs[cid]["arm_counts"][arm]["n_patients"]))
                for arm in E.SCORE_ARMS},
            expected_backbone=BACKBONE_NAME,
            expected_pooling=str(cfg_objs[cid]["pooling"]),
            expected_salt=str(cfg_objs[cid]["salt"]))
        want_sha = (entries.get(cid, {}).get("score_file") or {}).get(
            "sha256")
        sha_ok = (want_sha is None or want_sha == info["sha256"])
        src_sha_ok = E.sha256_file(src) == info["sha256"]
        if not (sha_ok and src_sha_ok):
            copy_ok = False
            record["problems"].append("score_copy_sha:" + cid)
        copied.append({"config_id": cid, "sha256": info["sha256"],
                       "bytes": info["bytes"], "n_rows": info["n_rows"],
                       "arm_counts": info["arm_counts"],
                       "manifest_sha256": want_sha,
                       "sha_matches_manifest": bool(sha_ok),
                       "label_free": True})
    record["scores"] = {
        "dir": str(sdir), "n_files": len(copied), "ok": bool(copy_ok),
        "files": copied,
    }
    ref = None
    if check_reference:
        ref = reference_check_all(
            out_dir, reference_dir, expected_ids=ids,
            write_path=(out_dir / "reference_check.json"))
        record["reference"] = {
            "ok": ref["ok"], "n_configs": ref["n_configs"],
            "n_configs_ok": ref["n_configs_ok"], "n_arms": ref["n_arms"],
            "n_arms_ok": ref["n_arms_ok"],
            "max_abs_diff_overall": ref["max_abs_diff_overall"],
            "tolerance": ref["tolerance"],
            "reference_check_sha256": ref.get("reference_check_sha256"),
            "problems": ref["problems"][:20],
        }
        if not ref["ok"]:
            record["problems"].extend(
                "reference: " + d for d in ref["problems"][:20])
    ver = verify_out_dir(
        out_dir, kernel_slug=str(kernel_slug),
        kernel_version=int(kernel_version), expected_ids=ids,
        synthetic=synthetic, protocol_sha256_now=protocol_sha_now,
        scores_dir=sdir, reference_dir=reference_dir,
        check_reference=bool(check_reference))
    record["verification"] = ver
    record["finalize_record_aggregate_only"] = (
        E.assert_aggregate_only(fin) == [])
    if not ver["ok"]:
        record["problems"].extend("verify: " + f for f in ver["failures"][:20])
    record["ok"] = bool(
        verify["ok"] and copy_ok and ver["ok"]
        and (not check_reference or (ref is not None and ref["ok"]))
        and record["finalize_record_aggregate_only"]
        and (synthetic or freeze_info is not None))
    record["finalized_utc"] = _utc()
    sha = _write_json_atomic(out_dir / "verify_record.json", record)
    record["verify_record_sha256"] = sha
    if receipts_path:
        _write_json_atomic(receipts_path, record)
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
    scan["paper_banner"] = PAPER_BANNER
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
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pulled", default=None)
    ap.add_argument("--kernel-slug", default=None)
    ap.add_argument("--kernel-version", type=int, default=None)
    ap.add_argument("--protocol-path", default=DEFAULT_PROTOCOL_PATH)
    ap.add_argument("--freeze-path", default=DEFAULT_FREEZE_PATH)
    ap.add_argument("--change-record",
                    default=ENGINE_CHANGE_RECORD_DEFAULT)
    ap.add_argument("--reference-dir", default=REFERENCE_DIR_DEFAULT)
    ap.add_argument("--scores-dir", default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--elapsed-prev-s", type=float, default=0.0)
    ap.add_argument("--est-per-config-s", type=float, default=EST_PER_CONFIG_S)
    ap.add_argument("--record", default=None)
    ap.add_argument("--receipts-path", default=None)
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
            if not args.kernel_slug or not args.out:
                print(json.dumps({"ok": False,
                                  "error": "kernel_slug_and_out_required"},
                                 sort_keys=True))
                return 2
            if args.dry_run:
                rec = dry_run(
                    args.out, kernel_slug=args.kernel_slug,
                    protocol_path=args.protocol_path,
                    freeze_path=args.freeze_path,
                    synthetic=bool(args.synthetic),
                    elapsed_prev_s=float(args.elapsed_prev_s),
                    est_per_config_s=float(args.est_per_config_s),
                    change_record_path=args.change_record)
                c = rec["checks"]
                if args.record:
                    _write_json_atomic(args.record, rec)
                print(json.dumps({
                    "ok": c["ok"],
                    "main_sha256": rec["kernel"]["main_sha256"],
                    "payload_roundtrip": c["payload_roundtrip"]["ok"],
                    "credential_hits": c["token_scan"]["credential_hits"],
                    "n_configs": len(c["n_configs"]),
                    "synthetic": rec["synthetic"], "task": TASK_ID,
                    "protocol_sha256": rec["protocol_sha256"],
                    "freeze_sha256": rec["freeze_sha256"],
                    "freeze_verified": c["freeze_verified"],
                    "wall_cap_s": rec["kernel"]["wall_cap_s"],
                    "projection": rec["projection"],
                    "feature_pin": rec["kernel"]["feature_pin"],
                    "embed_pins": rec["kernel"]["embed_pins"],
                    "metadata": rec["kernel"]["metadata"]},
                    sort_keys=True))
                return 0 if c["ok"] else 1
            cfg = convnext_shard_config(
                elapsed_prev_s=float(args.elapsed_prev_s))
            rec = emit_convnext_kernel(
                args.out, backbone_cfg=cfg, kernel_slug=args.kernel_slug,
                protocol_path=args.protocol_path,
                freeze_path=args.freeze_path,
                synthetic=bool(args.synthetic),
                elapsed_prev_s=float(args.elapsed_prev_s),
                est_per_config_s=float(args.est_per_config_s),
                change_record_path=args.change_record)
            scan = K.token_shape_scan_paths(
                [Path(args.out), Path(__file__).resolve()])
            emit_record = {
                "banner": BANNER, "stamp": STAMP,
                "paper_banner": PAPER_BANNER, "task": TASK_ID,
                "emit": True, "synthetic": bool(args.synthetic),
                "emitted_utc": _utc(), "kernel": rec,
                "credential_hits": scan["credential_hits"],
                "token_scan": scan,
            }
            if args.record:
                emit_record["emit_record_sha256"] = _write_json_atomic(
                    args.record, emit_record)
            print(json.dumps({
                "ok": scan["credential_hits"] == 0, "dir": rec["dir"],
                "kernel_slug": rec["kernel_slug"],
                "main_sha256": rec["main_sha256"],
                "metadata_sha256": rec["metadata_sha256"],
                "payload_pins": rec["payload_pins"],
                "embed_pins": rec["embed_pins"],
                "feature_pin": rec["feature_pin"],
                "n_configs": len(rec["config_ids"]),
                "config_ids": rec["config_ids"],
                "projection": rec["projection"],
                "freeze": rec["freeze"],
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
                args.pulled, args.out,
                kernel_slug=args.kernel_slug,
                kernel_version=int(args.kernel_version),
                protocol_path=args.protocol_path,
                freeze_path=args.freeze_path,
                synthetic=bool(args.synthetic),
                change_record_path=args.change_record,
                scores_dir=args.scores_dir,
                reference_dir=args.reference_dir,
                receipts_path=args.receipts_path)
            print(json.dumps({
                "ok": rec["ok"], "out": str(args.out),
                "kernel_slug": rec["kernel_slug"],
                "kernel_version": rec["kernel_version"],
                "n_configs_finalized": (rec["finalize"] or {}).get(
                    "n_configs_finalized"),
                "reference_check_ok": bool(
                    rec["reference"] and rec["reference"].get("ok")),
                "reference_max_abs_diff": (
                    rec["reference"] or {}).get("max_abs_diff_overall"),
                "scores_ok": (rec.get("scores") or {}).get("ok"),
                "verification_ok": (rec.get("verification") or {}).get("ok"),
                "verify_record_sha256": rec.get("verify_record_sha256"),
                "finalize_record_sha256": (rec["finalize"] or {}).get(
                    "finalize_record_sha256"),
                "problems": rec["problems"][:20]}, sort_keys=True))
            return 0 if rec["ok"] else 1
        if args.verify:
            if not args.out:
                print(json.dumps({"ok": False, "error": "out_required"},
                                 sort_keys=True))
                return 2
            engine_pins = load_engine_pins(args.change_record)
            protocol_sha_now = None
            if not args.synthetic:
                protocol_sha_now = E.verify_freeze(
                    freeze_path=args.freeze_path,
                    protocol_path=args.protocol_path)["protocol_sha256"]
            ver = verify_out_dir(
                args.out, kernel_slug=args.kernel_slug,
                kernel_version=args.kernel_version,
                synthetic=bool(args.synthetic),
                protocol_sha256_now=protocol_sha_now,
                scores_dir=args.scores_dir,
                reference_dir=args.reference_dir)
            print(json.dumps({
                "ok": ver["ok"], "task": TASK_ID,
                "engine_pins_ok": bool(engine_pins.get("ok")),
                "n_configs": ver["n_configs"],
                "failures": ver["failures"][:20],
                "reference": ver.get("reference"),
                "manifest_summary": ver.get("manifest_summary")},
                sort_keys=True))
            return 0 if ver["ok"] else 1
    except E.EvalError as exc:
        blocked = str(exc.code).startswith("freeze")
        print(json.dumps({"ok": False, "blocked_freeze": bool(blocked),
                          "code": exc.code, "detail": exc.detail},
                         sort_keys=True, default=str))
        return 3 if blocked else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
