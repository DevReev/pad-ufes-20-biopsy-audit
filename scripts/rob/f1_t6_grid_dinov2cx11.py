#!/usr/bin/env python3
"""f1_t6_grid_dinov2cx11.py -- Paper 0 fix1 grid shard DINOv2-cx11 (22 configs).

Banner: Paper 0, frozen protocol v1.0; pre-specified analysis
Tier X:  EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:   RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Ticket p0-fix1-t6. Supplementary "seen-pipeline" backbone (DEVIATIONS #2):
the pre-existing cx-11 feature file `features_checkpoint.npz` member
`clean_embed` from kernel source p0author/wed4-b3-eval (224x224
squash resize, mean of patch tokens; 13,274,198 B, sha256 cc043d78...), dim
768, metadata-row order. 11 salts (b3-fold + p0-split-01..10) x 2 poolings
(max, mean) = 22 configs `config_id = "dinov2cx11__<salt>__<pooling>"`.

The post-change fixed engine (rob_engine.py / rob_grid_kernel.py at the
post-change sha256 in runs/paper0/fix1-t2/change_record.json) is imported
read-only; this module only parameterises it and adds its own kernel entry
so every config JSON carries `supplementary_seen_pipeline: true` (and the
b3-fold partition carries "SEEN, excluded from primary").

Cap: 1.15 CPU-h cumulative across versions (4,140 s in-kernel wall).
Per-version in-kernel hard deadline = min(2,400 s, remaining cap). Emit
refuses when the honest projection exceeds the remaining cap.

FREEZE gate (mandatory): real --emit/--dry-run refuses (non-zero, no kernel
written) unless paper0/FREEZE.txt exists and its recorded sha256 equals
sha256(paper0/PROTOCOL.md read at run time). Every config JSON carries
protocol_sha256 and freeze_sha256.

Commands (Mac, from medcv/):
    python f1_t6_grid_dinov2cx11.py --dry-run --out DIR --kernel-slug <slug>
        [--elapsed-prev-s S] [--est-per-config-s S] [--synthetic]
    python f1_t6_grid_dinov2cx11.py --emit --out DIR --kernel-slug <slug>
        [--elapsed-prev-s S] [--est-per-config-s S] [--synthetic]
    python f1_t6_grid_dinov2cx11.py --finalize --pulled DIR --out DIR \
        --kernel-slug <slug> --kernel-version N
    python f1_t6_grid_dinov2cx11.py --token-scan --paths <paths...> --out FILE
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import base64
import json
import re
import sys
import time
import zlib
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import rob_engine as E  # noqa: E402
import rob_grid_kernel as K  # noqa: E402

BANNER = "Paper 0, frozen protocol v1.0; pre-specified analysis"
TIER_X = E.BANNER
STAMP = E.STAMP
KERNEL_BANNER = E.BANNER
TASK_ID = "p0-fix1-t6"
USER = K.USER

DEFAULT_PROTOCOL_PATH = "paper0/PROTOCOL.md"
DEFAULT_FREEZE_PATH = "paper0/FREEZE.txt"
DEFAULT_REFERENCE_DIR = "runs/paper0/rob-t5/out"

# Cap: 1.15 CPU-h cumulative across versions = 4,140 s in-kernel wall.
CAP_S = 4140.0
HARD_MAX_S = 2400.0
SESSION_TIMEOUT_S = 2700
# ~68 s/config measured on the Kaggle CPU in the t5 shard.
EST_PER_CONFIG_S = 70.0

BACKBONE_NAME = "dinov2cx11"
FEATURE_DIM = 768
FEATURE_KEY = "clean_embed"
FEATURE_BYTES = K.FIX1_CX11_BYTES
FEATURE_SHA256 = K.FIX1_CX11_SHA256
METADATA_BYTES = K.METADATA_BYTES
METADATA_SHA256 = K.METADATA_SHA256
MIRROR_DATASET_REF = K.MIRROR_DATASET_REF
FEATURE_KERNEL_REF = K.DEFAULT_FEATURE_KERNEL_REF
SEEN_SALT = "b3-fold"
PROTOCOL_BOOT_N = E.PROTOCOL_BOOT_N
PROTOCOL_BOOT_SEED = E.PROTOCOL_BOOT_SEED
REFERENCE_TOL = 1e-6
MECHANISM_TOL = E.MECHANISM_TOL
SUPPLEMENTARY_NOTE = "supplementary (seen-pipeline)"
SEEN_NOTE = "SEEN, excluded from primary"

SALTS = list(E.SALTS)
POOLINGS = list(E.POOLINGS)
EXPECTED_CONFIG_IDS = [E.config_id_of(BACKBONE_NAME, s, p)
                       for s in SALTS for p in POOLINGS]
EXPECTED_BOOTSTRAP_NAMES = [
    "protocol_bootstrap__%s__%s.json" % (BACKBONE_NAME, p) for p in POOLINGS]

CONFIG_ID_RE = re.compile(
    r"^dinov2cx11__(?:b3-fold|p0-split-(?:0[1-9]|10))__(?:max|mean)$")

PAYLOAD_FILES = tuple(K.PAYLOAD_FILES) + (Path(__file__).name,)
SHARD_MODULE = Path(__file__).name

REQUIRED_RESULT_KEYS = (
    "banner", "stamp", "task", "config_id", "backbone", "salt", "pooling",
    "status", "protocol_sha256", "freeze_sha256", "metadata_sha256",
    "features_sha256", "feature_dim", "n_boot", "seed", "alpha",
    "arm_counts", "arms", "primary_delta_select", "mechanism",
    "supplementary_seen_pipeline",
)
REQUIRED_ESTIMANDS = ("delta_select", "delta_images", "delta_train")
REQUIRED_PULL_CHECKS = (
    "allowlist_ok", "manifest_unique", "manifest_present",
    "manifest_banner_stamp", "manifest_task", "manifest_backbone",
    "manifest_n_configs", "manifest_all_complete", "manifest_failed_empty",
    "manifest_no_deadline_miss", "manifest_wall_not_over_cap",
    "manifest_aggregate_only", "manifest_entries_count", "events_present",
    "events_sha_matches_manifest", "events_bytes_matches_manifest",
    "events_aggregate_only", "all_22_configs_ok", "all_22_score_files_ok",
    "supplementary_tags_ok", "mechanism_identity_ok",
    "protocol_bootstrap_ok", "no_extra_json", "no_extra_score_files",
)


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


# --------------------------------------------------------------------------- #
# Backbone config for the DINOv2-cx11 shard + cap/projection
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


def dinov2cx11_shard_config(*, elapsed_prev_s: float = 0.0, cap_s: float = CAP_S,
                            hard_max_s: float = HARD_MAX_S,
                            session_timeout_seconds: int = SESSION_TIMEOUT_S,
                            wall_cap_s=None, n_boot=None, seed=None,
                            alpha=None) -> dict:
    """Backbone config for the 22-config supplementary shard."""
    cfg = K.fix1_backbone_config(BACKBONE_NAME)
    timeout = int(session_timeout_seconds)
    if timeout < 1 or timeout > K.MAX_SESSION_TIMEOUT_S:
        raise E.EvalError("t6_session_timeout_invalid", {"value": timeout})
    cfg["session_timeout_seconds"] = timeout
    wall = (version_wall_cap_s(elapsed_prev_s, cap_s, hard_max_s)
            if wall_cap_s is None else float(wall_cap_s))
    if wall <= 0.0 or wall > float(timeout) or wall > float(hard_max_s):
        raise E.EvalError("t6_wall_cap_invalid",
                          {"wall_cap_s": wall, "timeout": timeout,
                           "hard_max_s": float(hard_max_s)})
    cfg["wall_cap_s"] = wall
    if n_boot is not None:
        cfg["n_boot"] = int(n_boot)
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
        and cfg["n_done_key"] == "n_done"
        and cfg["expected_shape"] == [E.N_IMAGES, FEATURE_DIM]
        and cfg["dataset_sources"] == [MIRROR_DATASET_REF]
        and cfg["kernel_sources"] == [FEATURE_KERNEL_REF]
        and cfg["salts"] == SALTS and cfg["poolings"] == POOLINGS
        and cfg["max_iter"] == E.MAX_ITER and cfg["gtol"] == E.GTOL
        and cfg["ftol"] == E.FTOL
        and bool(cfg["per_config_bootstrap"]) is False
        and int(cfg["protocol_boot_n"]) == PROTOCOL_BOOT_N
        and int(cfg["seed"]) == PROTOCOL_BOOT_SEED
    )
    if not pins_ok:
        raise E.EvalError("t6_pin_mismatch", {})
    return cfg


def projection_check(cfg, *, elapsed_prev_s: float = 0.0,
                     est_per_config_s: float = EST_PER_CONFIG_S,
                     cap_s: float = CAP_S) -> dict:
    """STOP when the honest projection exceeds the remaining cap."""
    if float(est_per_config_s) <= 0.0:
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
# Kernel emitter (own entry: run_grid + supplementary tags)
# --------------------------------------------------------------------------- #
def _b64_zlib(blob: bytes) -> str:
    return base64.b64encode(zlib.compress(blob, 9)).decode("ascii")


def build_shard_embed(cfg, *, protocol_sha256, freeze_sha256, kernel_slug,
                      synthetic=False, freeze_verified=True, module_dir=None,
                      wall_cap_s=None, task_id=TASK_ID, enforce_pins=True,
                      metadata_pins=None) -> dict:
    module_dir = Path(module_dir or _HERE).resolve()
    embed = K.build_embed(
        cfg, protocol_sha256=protocol_sha256, freeze_sha256=freeze_sha256,
        kernel_slug=kernel_slug, synthetic=synthetic,
        freeze_verified=freeze_verified, module_dir=module_dir,
        wall_cap_s=wall_cap_s, task_id=task_id, enforce_pins=enforce_pins,
        metadata_pins=metadata_pins)
    blob = (module_dir / SHARD_MODULE).read_bytes()
    embed["payload"][SHARD_MODULE] = {
        "sha256": E.sha256_bytes(blob), "bytes": int(len(blob)),
        "b64": _b64_zlib(blob)}
    embed["task"] = str(task_id)
    embed["shard"] = {"backbone": BACKBONE_NAME, "module": SHARD_MODULE,
                      "supplementary_seen_pipeline": True}
    return embed


KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""Paper 0 fix1 grid shard kernel: dinov2cx11 (supplementary seen-pipeline).

Banner: __PAPER_BANNER__
Tier X: __BANNER__
Stamp:  __STAMP__

Boots a sha256-pinned payload (b64+zlib) of the fixed engine, the fixed grid
driver and this shard module; verifies the mounted metadata.csv and feature
pins; runs the 22-config shard into aggregate JSONs, label-free per-config
score files, two protocol-bootstrap JSONs, events and a manifest. Every
config JSON is tagged supplementary (seen-pipeline); b3-fold is tagged
"SEEN, excluded from primary".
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
    root = tempfile.mkdtemp(prefix="f1t6_payload_")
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
        import f1_t6_grid_dinov2cx11 as M
        return int(M.kernel_main(EMBED))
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


def emit_shard(out_dir, *, kernel_slug, protocol_path=DEFAULT_PROTOCOL_PATH,
               freeze_path=DEFAULT_FREEZE_PATH, synthetic=False,
               elapsed_prev_s=0.0, est_per_config_s=EST_PER_CONFIG_S,
               wall_cap_s=None, module_dir=None, check_projection=True,
               task_id=TASK_ID) -> dict:
    slug = str(kernel_slug or "").strip()
    if not slug:
        raise E.EvalError("kernel_slug_required", {})
    cfg = dinov2cx11_shard_config(elapsed_prev_s=elapsed_prev_s,
                                  wall_cap_s=wall_cap_s)
    proj = None
    if check_projection:
        proj = projection_check(cfg, elapsed_prev_s=elapsed_prev_s,
                                est_per_config_s=est_per_config_s)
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
    embed = build_shard_embed(
        cfg, protocol_sha256=protocol_sha256, freeze_sha256=freeze_sha256,
        kernel_slug=slug, synthetic=synthetic, freeze_verified=freeze_verified,
        module_dir=module_dir, wall_cap_s=float(cfg["wall_cap_s"]),
        task_id=task_id)
    text = (KERNEL_TEMPLATE
            .replace("__PAPER_BANNER__", repr(BANNER))
            .replace("__BANNER__", repr(KERNEL_BANNER))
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
            "supplementary_seen_pipeline": embed["shard"][
                "supplementary_seen_pipeline"],
        },
        "freeze": freeze_info,
        "config_ids": [c["config_id"] for c in K.enumerate_grid_configs(cfg)],
        "projection": proj,
        "wall_cap_s": float(cfg["wall_cap_s"]),
        "elapsed_prev_s": float(elapsed_prev_s),
    }


def dry_run(out_root, *, kernel_slug, protocol_path=DEFAULT_PROTOCOL_PATH,
            freeze_path=DEFAULT_FREEZE_PATH, synthetic=False,
            elapsed_prev_s=0.0, est_per_config_s=EST_PER_CONFIG_S,
            module_dir=None) -> dict:
    import py_compile
    import tempfile
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    kdir = out_root / "kernel"
    rec = emit_shard(kdir, kernel_slug=kernel_slug,
                     protocol_path=protocol_path, freeze_path=freeze_path,
                     synthetic=synthetic, elapsed_prev_s=elapsed_prev_s,
                     est_per_config_s=est_per_config_s, module_dir=module_dir)
    with tempfile.TemporaryDirectory() as td:
        py_compile.compile(str(kdir / "main.py"),
                           cfile=os.path.join(td, "main.pyc"), doraise=True)
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    rt = K.payload_roundtrip_check(rec, module_dir=module_dir)
    scan_paths = [kdir, Path(__file__).resolve()]
    for rel in PAYLOAD_FILES:
        scan_paths.append((Path(module_dir) if module_dir else _HERE) / rel)
    scan = K.token_shape_scan_paths(scan_paths)
    cfg = dinov2cx11_shard_config(elapsed_prev_s=elapsed_prev_s)
    text = (kdir / "main.py").read_text(encoding="utf-8")
    m = re.search(r"^EMBED = json\.loads\((.*)\)$", text, flags=re.M)
    embed = json.loads(__import__("ast").literal_eval(m.group(1))) if m else {}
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
        "embed_supplementary": pins["supplementary_seen_pipeline"],
        "banner_stamp_in_main": bool(BANNER in text and STAMP in text
                                     and KERNEL_BANNER in text),
    }
    pins_exact = (
        pins["task"] == TASK_ID
        and pins["metadata_pins"] == {"bytes": METADATA_BYTES,
                                      "sha256": METADATA_SHA256}
        and pins["wall_cap_s"] == float(cfg["wall_cap_s"])
        and checks["embed_grid_salts"] == SALTS
        and checks["embed_grid_poolings"] == POOLINGS
        and checks["embed_payload_files"] == sorted(PAYLOAD_FILES)
        and checks["embed_supplementary"] is True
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
        "banner": BANNER, "tier_x": TIER_X, "stamp": STAMP, "task": TASK_ID,
        "kernel_slug": str(kernel_slug), "dry_run": True,
        "synthetic": bool(synthetic), "recorded_utc": _utc(),
        "elapsed_prev_s": float(elapsed_prev_s),
        "projection": rec["projection"],
        "freeze": rec["freeze"],
        "protocol_sha256": pins["protocol_sha256"],
        "freeze_sha256": pins["freeze_sha256"],
        "kernel": rec, "checks": checks,
    }
    _write_json_atomic(out_root / "build_record.json", record)
    return record


# --------------------------------------------------------------------------- #
# Kernel entry (VM and tests)
# --------------------------------------------------------------------------- #
def tag_supplementary(out_dir, manifest, backbone, task_id=TASK_ID) -> dict:
    """Inject the paper banner and supplementary (seen-pipeline) tags."""
    out_dir = Path(out_dir)
    tagged = 0
    protocol_tagged = 0
    for entry in manifest.get("configs", []) or []:
        if not isinstance(entry, dict):
            continue
        if entry.get("status") not in ("OK", "SKIP_COMPLETED"):
            continue
        cid = str(entry.get("config_id"))
        path = out_dir / (cid + ".json")
        if not path.is_file():
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        changed = False
        if obj.get("banner") != BANNER:
            obj["banner"] = BANNER
            changed = True
        if obj.get("tier_x_banner") != KERNEL_BANNER:
            obj["tier_x_banner"] = KERNEL_BANNER
            changed = True
        if obj.get("supplementary_seen_pipeline") is not True:
            obj["supplementary_seen_pipeline"] = True
            changed = True
        if obj.get("supplementary_note") != SUPPLEMENTARY_NOTE:
            obj["supplementary_note"] = SUPPLEMENTARY_NOTE
            changed = True
        if str(obj.get("salt")) == SEEN_SALT:
            if obj.get("seen_excluded_from_primary") is not True:
                obj["seen_excluded_from_primary"] = True
                changed = True
            if obj.get("partition_role") != SEEN_NOTE:
                obj["partition_role"] = SEEN_NOTE
                changed = True
        if changed:
            entry["json_sha256"] = _write_json_atomic(path, obj)
            tagged += 1
        entry["supplementary_seen_pipeline"] = True
    pb_info = manifest.get("protocol_bootstrap") or {}
    for pooling, info in pb_info.items():
        if not isinstance(info, dict) or info.get("status") != "ok":
            continue
        name = info.get("file") or (
            "protocol_bootstrap__%s__%s.json" % (backbone, pooling))
        path = out_dir / name
        if not path.is_file():
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        changed = False
        if obj.get("banner") != BANNER:
            obj["banner"] = BANNER
            changed = True
        if obj.get("tier_x_banner") != KERNEL_BANNER:
            obj["tier_x_banner"] = KERNEL_BANNER
            changed = True
        if obj.get("supplementary_seen_pipeline") is not True:
            obj["supplementary_seen_pipeline"] = True
            changed = True
        if changed:
            new_sha = _write_json_atomic(path, obj)
            info["sha256"] = new_sha
            info["bytes"] = int(path.stat().st_size)
            protocol_tagged += 1
    manifest["banner"] = BANNER
    manifest["tier_x_banner"] = KERNEL_BANNER
    manifest["supplementary_seen_pipeline"] = True
    manifest["supplementary_note"] = SUPPLEMENTARY_NOTE
    manifest["b3_fold_role"] = SEEN_NOTE
    manifest["n_supplementary_tagged"] = int(tagged)
    manifest["n_protocol_tagged"] = int(protocol_tagged)
    manifest["task"] = str(task_id)
    manifest["backbone"] = str(backbone)
    return manifest


def kernel_main(embed, env=None) -> int:
    env = os.environ if env is None else env
    t0 = time.time()
    task_id = str(embed.get("task", TASK_ID))
    wall_cap_s = float(embed.get("wall_cap_s", HARD_MAX_S))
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
        cfg = K.validate_backbone_config(embed["backbone"])
        protocol_sha = embed.get("protocol_sha256")
        freeze_sha = embed.get("freeze_sha256")
        if not embed.get("synthetic"):
            if not (K._is_hex64(protocol_sha) and K._is_hex64(freeze_sha)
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
        meta_file = K.resolve_metadata_file(input_root)
        records, meta_info = K.load_metadata(meta_file, embed)
        feat_file = K.resolve_feature_file(input_root, cfg)
        features, feat_info = K.load_features(feat_file, cfg)
        manifest = K.run_grid(
            records, features, cfg, protocol_sha256=protocol_sha,
            freeze_sha256=freeze_sha, metadata_sha256=meta_info["sha256"],
            features_sha256=feat_info["file_sha256"], out_dir=out_dir,
            private_dir=private_dir, workers=workers, deadline_ts=deadline_ts,
            t0=t0, task_id=task_id,
            enforce_pins=bool(embed.get("enforce_pins", True)))
        manifest = tag_supplementary(out_dir, manifest, cfg["name"],
                                     task_id=task_id)
        manifest["kernel_slug"] = embed.get("kernel_slug")
        manifest["kernel_version"] = None
        manifest["kernel_entry"] = "f1_t6_grid_dinov2cx11.kernel_main"
        manifest["metadata"] = meta_info
        manifest["features"] = feat_info
        manifest["versions"] = {
            "python": sys.version.split()[0],
            "numpy": __import__("numpy").__version__,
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
            "banner": KERNEL_BANNER,
            "stamp": STAMP,
            "task": task_id,
            "status": "ERROR",
            "error": {
                "type": type(exc).__name__,
                "code": getattr(exc, "code", None),
                "message": K._redact(str(exc))[:400],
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
# Pull verification and reference check
# --------------------------------------------------------------------------- #
def _manifest_paths(root) -> list:
    cands = [Path(root) / "out" / "manifest.json", Path(root) / "manifest.json"]
    return [p for p in cands if p.is_file()]


def _out_json_dir(root) -> Path:
    return Path(root) / "out" if (Path(root) / "out").is_dir() else Path(root)


def _check_score_file(path, cid, obj, entries):
    """Label-free schema + counts + sha256 vs the manifest entry."""
    info = E.verify_score_file(
        path,
        expected_counts={a: int((obj.get("arm_counts", {}).get(a) or {})
                                .get("n_patients", -1))
                         for a in E.SCORE_ARMS},
        expected_backbone=BACKBONE_NAME,
        expected_pooling=str(obj.get("pooling")),
        expected_salt=str(obj.get("salt")))
    ent = entries.get(cid) or {}
    want_sha = (ent.get("score_file") or {}).get("sha256")
    n_rows = int(info["n_rows"])
    n_expected = int(sum(info["arm_counts"].values()))
    return {
        "ok": bool(want_sha is not None and str(want_sha) == info["sha256"]
                   and n_rows == n_expected),
        "sha256": info["sha256"], "bytes": info["bytes"], "n_rows": n_rows,
        "arm_counts": info["arm_counts"], "manifest_sha256": want_sha,
        "sha_matches_manifest": bool(
            want_sha is not None and str(want_sha) == info["sha256"]),
        "row_count_ok": bool(n_rows == n_expected),
    }


def _check_protocol_bootstrap(path, pooling, manifest_protocol):
    obj = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    if obj.get("banner") != BANNER or obj.get("stamp") != STAMP:
        problems.append("banner_stamp")
    if obj.get("tier_x_banner") != KERNEL_BANNER:
        problems.append("tier_x_banner")
    if obj.get("supplementary_seen_pipeline") is not True:
        problems.append("supplementary_flag")
    if obj.get("task") != TASK_ID:
        problems.append("task")
    if obj.get("backbone") != BACKBONE_NAME:
        problems.append("backbone")
    if obj.get("pooling") != pooling:
        problems.append("pooling")
    if int(obj.get("n_draws", -1)) != int(PROTOCOL_BOOT_N):
        problems.append("n_draws")
    if int(obj.get("seed", -1)) != int(PROTOCOL_BOOT_SEED):
        problems.append("seed")
    if list(obj.get("partition_salts") or []) != list(E.PROTOCOL_BOOT_SALTS):
        problems.append("partition_salts")
    est = obj.get("estimands") or {}
    if sorted(est) != sorted(REQUIRED_ESTIMANDS):
        problems.append("estimands_set")
    for name in REQUIRED_ESTIMANDS:
        rec = est.get(name) or {}
        for key in ("point", "ci", "n_used", "n_dropped",
                    "per_partition_point"):
            if key not in rec:
                problems.append("%s.%s" % (name, key))
        ci = rec.get("ci")
        if not (isinstance(ci, list) and len(ci) == 2
                and float(ci[0]) <= float(ci[1])):
            problems.append("%s.ci_shape" % name)
        pp = rec.get("per_partition_point") or {}
        if sorted(pp) != list(E.PROTOCOL_BOOT_SALTS):
            problems.append("%s.per_partition" % name)
        if SEEN_SALT in pp:
            problems.append("%s.b3_fold_present" % name)
    if E.assert_aggregate_only(obj):
        problems.append("aggregate_guard")
    want_sha = (manifest_protocol.get(pooling) or {}).get("sha256")
    got_sha = E.sha256_file(path)
    if want_sha is not None and str(want_sha) != got_sha:
        problems.append("sha256_vs_manifest")
    return {
        "ok": not problems, "problems": problems, "pooling": pooling,
        "sha256": got_sha, "bytes": int(path.stat().st_size),
        "n_draws": obj.get("n_draws"), "seed": obj.get("seed"),
        "n_used": {e: (est.get(e) or {}).get("n_used")
                   for e in REQUIRED_ESTIMANDS},
        "n_dropped": {e: (est.get(e) or {}).get("n_dropped")
                      for e in REQUIRED_ESTIMANDS},
    }


def verify_pulled(pulled_root, expected_ids=None) -> dict:
    """Allowlist + manifest sha256 + tags + scores + protocol bootstrap."""
    expected_ids = list(expected_ids or EXPECTED_CONFIG_IDS)
    root = Path(pulled_root)
    problems = []
    checks = {}
    files = {}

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

    entries = {}
    manifest_protocol = {}
    manifest_event_sha = None
    manifest_event_bytes = None
    if isinstance(manifest, dict):
        checks["manifest_banner_stamp"] = bool(
            manifest.get("banner") == BANNER and manifest.get("stamp") == STAMP)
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
        checks["manifest_supplementary"] = (
            manifest.get("supplementary_seen_pipeline") is True)
        for k in ("manifest_banner_stamp", "manifest_task",
                  "manifest_backbone", "manifest_n_configs",
                  "manifest_all_complete", "manifest_failed_empty",
                  "manifest_no_deadline_miss", "manifest_wall_not_over_cap",
                  "manifest_aggregate_only", "manifest_supplementary"):
            if not checks[k]:
                problems.append("check failed: " + k)
        for e in manifest.get("configs", []):
            if isinstance(e, dict) and e.get("config_id"):
                entries[str(e["config_id"])] = e
        checks["manifest_entries_count"] = len(entries) == len(expected_ids)
        if not checks["manifest_entries_count"]:
            problems.append("manifest entries=%d" % len(entries))
        manifest_event_sha = manifest.get("events_sha256")
        manifest_event_bytes = manifest.get("events_bytes")
        manifest_protocol = manifest.get("protocol_bootstrap") or {}

    # events.jsonl
    ev_path = out_dir / "events.jsonl"
    checks["events_present"] = ev_path.is_file()
    if not ev_path.is_file():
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
            if ev.get("task") != TASK_ID or ev.get("banner") != KERNEL_BANNER:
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

    # 22 config JSONs + tags + mechanism identity
    all_configs_ok = True
    tags_ok = True
    mech_ok = True
    for cid in expected_ids:
        p = out_dir / (cid + ".json")
        if not p.is_file():
            problems.append("missing config json: " + cid)
            all_configs_ok = False
            tags_ok = False
            mech_ok = False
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
        guard = E.assert_aggregate_only(obj)
        missing_keys = [k for k in REQUIRED_RESULT_KEYS if k not in obj]
        ok_sha = bool(want_sha is not None and raw_sha == want_sha)
        ok_status = obj.get("status") == "OK"
        ok_id = (obj.get("config_id") == cid
                 and obj.get("backbone") == BACKBONE_NAME)
        ok_task = obj.get("task") == TASK_ID
        ok_bs = obj.get("banner") == BANNER and obj.get("stamp") == STAMP
        ok_ent_status = bool(
            isinstance(ent, dict)
            and ent.get("status") in ("OK", "SKIP_COMPLETED"))
        ok = (ok_sha and ok_status and ok_id and ok_task and ok_bs
              and not guard and not missing_keys and ok_ent_status
              and ent is not None)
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
            if not ok_ent_status or ent is None:
                problems.append("manifest entry bad: " + cid)
            if not (ok_id and ok_task and ok_bs):
                problems.append("identity/banner/stamp: " + cid)
        # supplementary tags
        tag_problems = []
        if obj.get("tier_x_banner") != KERNEL_BANNER:
            tag_problems.append("tier x banner")
        if obj.get("supplementary_seen_pipeline") is not True:
            tag_problems.append("supplementary flag")
        if obj.get("supplementary_note") != SUPPLEMENTARY_NOTE:
            tag_problems.append("supplementary note")
        if str(obj.get("salt")) == SEEN_SALT:
            if obj.get("seen_excluded_from_primary") is not True:
                tag_problems.append("b3-fold seen flag")
            if obj.get("partition_role") != SEEN_NOTE:
                tag_problems.append("b3-fold role")
        if tag_problems:
            tags_ok = False
            problems.append("tags %s: %s" % (cid, tag_problems))
        # mechanism identity
        mech = obj.get("mechanism") or {}
        residual = mech.get("identity_residual")
        if mech.get("identity_applicable") is not True:
            mech_ok = False
            problems.append("mechanism not applicable: " + cid)
        elif not isinstance(residual, (int, float)) \
                or abs(float(residual)) > float(MECHANISM_TOL):
            mech_ok = False
            problems.append("mechanism residual: %s %r" % (cid, residual))
        files["out/" + cid + ".json"] = {
            "bytes": size, "sha256": raw_sha, "manifest_sha256": want_sha,
            "sha_matches_manifest": ok_sha, "status": obj.get("status"),
            "mechanism_identity_residual": residual}
    checks["all_22_configs_ok"] = bool(
        all_configs_ok and len(expected_ids) == len(EXPECTED_CONFIG_IDS))
    checks["supplementary_tags_ok"] = bool(tags_ok)
    checks["mechanism_identity_ok"] = bool(mech_ok)

    # 22 label-free score files
    scores_dir = next((d for d in (out_dir / "scores", root / "scores")
                       if d.is_dir()), None)
    score_files_ok = True
    n_scores = 0
    if scores_dir is None:
        score_files_ok = False
        problems.append("scores/ directory missing")
    else:
        for cid in expected_ids:
            sp = scores_dir / (cid + ".csv.gz")
            if not sp.is_file():
                score_files_ok = False
                problems.append("missing score file: " + cid)
                continue
            try:
                obj = json.loads((out_dir / (cid + ".json")).read_text(
                    encoding="utf-8"))
            except (OSError, ValueError):
                score_files_ok = False
                problems.append("score check needs config json: " + cid)
                continue
            try:
                rec = _check_score_file(sp, cid, obj, entries)
            except E.EvalError as exc:
                score_files_ok = False
                problems.append("score verify %s: %s" % (cid, exc.code))
                continue
            n_scores += 1
            if not rec["ok"]:
                score_files_ok = False
                problems.append("score file mismatch: " + cid)
            files["out/scores/" + cid + ".csv.gz"] = dict(rec, n_rows=rec[
                "n_rows"])
        extra_scores = sorted(
            f.name for f in scores_dir.glob("*.csv.gz")
            if f.name[:-len(".csv.gz")] not in set(expected_ids))
        checks["no_extra_score_files"] = extra_scores == []
        if extra_scores:
            problems.append("unexpected score files: %s" % extra_scores[:5])
    checks["all_22_score_files_ok"] = bool(
        score_files_ok and n_scores == len(EXPECTED_CONFIG_IDS))

    # both protocol-bootstrap JSONs
    boot_ok = True
    boot_files = 0
    for name in EXPECTED_BOOTSTRAP_NAMES:
        bp = out_dir / name
        pooling = name[len("protocol_bootstrap__" + BACKBONE_NAME + "__"):
                       -len(".json")]
        if not bp.is_file():
            boot_ok = False
            problems.append("missing protocol bootstrap: " + name)
            continue
        try:
            rec = _check_protocol_bootstrap(bp, pooling, manifest_protocol)
        except (OSError, ValueError, E.EvalError) as exc:
            boot_ok = False
            problems.append("protocol bootstrap %s: %s"
                            % (name, type(exc).__name__))
            continue
        boot_files += 1
        if not rec["ok"]:
            boot_ok = False
            problems.append("protocol bootstrap %s: %s"
                            % (name, rec["problems"]))
        files["out/" + name] = {
            "bytes": rec["bytes"], "sha256": rec["sha256"],
            "n_draws": rec["n_draws"], "seed": rec["seed"],
            "n_used": rec["n_used"], "n_dropped": rec["n_dropped"],
            "pooling": rec["pooling"]}

    # unexpected extra JSONs in out/
    expected_names = {cid + ".json" for cid in expected_ids}
    expected_names.add("manifest.json")
    expected_names.update(EXPECTED_BOOTSTRAP_NAMES)
    extras = sorted(f.name for f in out_dir.glob("*.json")
                    if f.name not in expected_names)
    checks["no_extra_json"] = extras == []
    if extras:
        problems.append("unexpected json files: %s" % extras[:5])
    checks["protocol_bootstrap_ok"] = bool(
        boot_ok and boot_files == len(EXPECTED_BOOTSTRAP_NAMES))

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
    ok = not problems and all(checks.get(k) is True
                              for k in REQUIRED_PULL_CHECKS)
    return {
        "ok": bool(ok), "checks": checks, "problems": problems,
        "files": files, "pulled_root": str(root),
        "expected_config_ids": list(expected_ids),
        "n_expected_configs": len(expected_ids),
    }


def _auroc_of(obj, arm):
    val = ((obj.get("arms") or {}).get(arm) or {}).get("auroc")
    return float(val) if isinstance(val, (int, float)) else None


def reference_check_all(final_out_dir, *,
                        reference_dir=DEFAULT_REFERENCE_DIR,
                        tolerance=REFERENCE_TOL,
                        expected_ids=None) -> dict:
    """Compare the 22 point AUROCs with the rob-t5 dinov2 outputs (<=1e-6)."""
    expected_ids = list(expected_ids or EXPECTED_CONFIG_IDS)
    ref_dir = Path(reference_dir)
    out_dir = Path(final_out_dir)
    per_config = []
    differences = []
    max_abs = 0.0
    missing = []
    for cid in expected_ids:
        salt, pooling = cid.split("__")[1], cid.split("__")[2]
        ref_name = E.config_id_of("dinov2", salt, pooling) + ".json"
        ref_path = ref_dir / ref_name
        out_path = out_dir / (cid + ".json")
        rec = {"config_id": cid, "salt": salt, "pooling": pooling,
               "reference_file": str(ref_path), "ok": False,
               "auroc": {}, "abs_diff": {}}
        if not out_path.is_file():
            rec["reason"] = "final config json missing"
            differences.append(cid + ": final config json missing")
            per_config.append(rec)
            continue
        if not ref_path.is_file():
            rec["reason"] = "reference json missing"
            missing.append(ref_name)
            differences.append(cid + ": reference json missing")
            per_config.append(rec)
            continue
        obj = json.loads(out_path.read_text(encoding="utf-8"))
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        ok = True
        cfg_max = 0.0
        for arm in ("A", "B", "C", "A_restricted"):
            got = _auroc_of(obj, arm)
            want = _auroc_of(ref, arm)
            if got is None or want is None:
                ok = False
                rec["auroc"][arm] = {"observed": got, "reference": want,
                                     "abs_diff": None, "ok": False}
                differences.append("%s.%s: missing value" % (cid, arm))
                continue
            diff = abs(got - want)
            cfg_max = max(cfg_max, diff)
            max_abs = max(max_abs, diff)
            within = bool(diff <= float(tolerance))
            ok = ok and within
            rec["auroc"][arm] = {"observed": got, "reference": want,
                                 "abs_diff": diff, "ok": within}
            if not within:
                differences.append("%s.%s diff=%r" % (cid, arm, diff))
        rec["max_abs_diff"] = cfg_max
        rec["ok"] = bool(ok)
        rec["reference_sha256"] = E.sha256_file(ref_path)
        per_config.append(rec)
    ok_all = bool(not differences and not missing
                  and len(per_config) == len(expected_ids)
                  and all(r["ok"] for r in per_config))
    return {
        "banner": BANNER, "tier_x": TIER_X, "stamp": STAMP, "task": TASK_ID,
        "checked_utc": _utc(),
        "reference_dir": str(ref_dir),
        "reference_backbone": "dinov2",
        "tolerance": float(tolerance),
        "n_configs": len(expected_ids),
        "n_ok": int(sum(1 for r in per_config if r["ok"])),
        "max_abs_diff": float(max_abs),
        "missing_reference_files": missing,
        "differences": differences,
        "ok": ok_all,
        "per_config": per_config,
        "note": ("same features and point metrics as the rob-t5 dinov2 grid; "
                 "the threshold-percentile change does not move AUROC"),
    }


def finalize_shard(pulled_root, out_dir, *, kernel_slug, kernel_version,
                   protocol_path=DEFAULT_PROTOCOL_PATH,
                   freeze_path=DEFAULT_FREEZE_PATH,
                   reference_dir=DEFAULT_REFERENCE_DIR,
                   expected_ids=None, task_id=TASK_ID) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verify = verify_pulled(pulled_root, expected_ids=expected_ids)
    record = {
        "banner": BANNER, "tier_x": TIER_X, "stamp": STAMP,
        "task": str(task_id),
        "checked_utc": _utc(),
        "kernel_slug": str(kernel_slug),
        "kernel_version": int(kernel_version),
        "pulled_root": str(pulled_root),
        "ok": False,
        "verify": verify,
        "reference": None,
        "finalize": None,
        "problems": list(verify["problems"]),
    }
    if not verify["ok"]:
        sha = _write_json_atomic(out_dir / "verify_record.json", record)
        record["verify_record_sha256"] = sha
        return record
    for stale in ("verify_record.json", "reference_check.json"):
        p = out_dir / stale
        if p.is_file():
            p.unlink()
    fin = K.finalize_pull(pulled_root, out_dir, kernel_slug=kernel_slug,
                          kernel_version=int(kernel_version),
                          task_id=str(task_id))
    record["finalize"] = {
        "kernel_slug": fin["kernel_slug"],
        "kernel_version": fin["kernel_version"],
        "n_configs_finalized": fin["n_configs_finalized"],
        "n_protocol_bootstrap_files": fin["n_protocol_bootstrap_files"],
        "n_score_files_verified": fin["n_score_files_verified"],
        "manifest_found": fin["manifest_found"],
        "pulled_manifest_sha256": fin["pulled_manifest_sha256"],
        "final_manifest_sha256": fin["final_manifest_sha256"],
        "finalize_record_sha256": fin["finalize_record_sha256"],
    }
    current_protocol_sha = None
    freeze_info = None
    try:
        freeze_info = E.verify_freeze(freeze_path=freeze_path,
                                      protocol_path=protocol_path)
        current_protocol_sha = freeze_info["protocol_sha256"]
    except E.EvalError as exc:
        record["problems"].append("freeze_now: %s" % exc.code)
    ref = reference_check_all(out_dir, reference_dir=reference_dir,
                              expected_ids=expected_ids)
    ref["freeze_now"] = freeze_info
    ref["protocol_sha256_now"] = current_protocol_sha
    ref_sha = _write_json_atomic(out_dir / "reference_check.json", ref)
    record["reference"] = ref
    record["reference_check_sha256"] = ref_sha
    record["finalize_record_aggregate_only"] = (
        E.assert_aggregate_only(fin) == [])
    record["ok"] = bool(verify["ok"] and ref["ok"]
                        and record["finalize_record_aggregate_only"]
                        and freeze_info is not None)
    if not ref["ok"]:
        record["problems"].extend("reference: " + d
                                  for d in ref["differences"][:20])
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
    scan["tier_x"] = TIER_X
    scan["stamp"] = STAMP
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
    ap.add_argument("--reference-dir", default=DEFAULT_REFERENCE_DIR)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--elapsed-prev-s", type=float, default=0.0)
    ap.add_argument("--est-per-config-s", type=float, default=EST_PER_CONFIG_S)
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
                    est_per_config_s=float(args.est_per_config_s))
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
                est_per_config_s=float(args.est_per_config_s))
            scan = K.token_shape_scan_paths([kdir, Path(__file__).resolve()])
            emit_record = {
                "banner": BANNER, "tier_x": TIER_X, "stamp": STAMP,
                "task": TASK_ID,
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
                reference_dir=args.reference_dir)
            print(json.dumps({
                "ok": rec["ok"], "out": str(args.out),
                "kernel_slug": rec["kernel_slug"],
                "kernel_version": rec["kernel_version"],
                "n_configs_finalized": (rec["finalize"] or {}).get(
                    "n_configs_finalized"),
                "n_score_files_verified": (rec["finalize"] or {}).get(
                    "n_score_files_verified"),
                "n_protocol_bootstrap_files": (rec["finalize"] or {}).get(
                    "n_protocol_bootstrap_files"),
                "reference_check_ok": bool(
                    rec["reference"] and rec["reference"]["ok"]),
                "reference_max_abs_diff": (rec["reference"] or {}).get(
                    "max_abs_diff"),
                "reference_differences": (rec["reference"] or {}).get(
                    "differences", [])[:10],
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
