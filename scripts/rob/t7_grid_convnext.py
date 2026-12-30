#!/usr/bin/env python3
"""t7_grid_convnext.py -- Paper 0 robustness grid shard: ConvNeXt-B, 22 configs.

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Parameterises the t4 grid kernel (rob_engine.py + rob_grid_kernel.py, read-only)
for backbone ``convnext``: features = ``embed`` (2298 x 1024 float32) from the
private Kaggle dataset ``p0author/p0-rob-feat-convnext``, pinned to the
sha256 and byte size recorded in
``runs/paper0/rob-t2/out/p0r2_manifest.json``; row order = metadata.csv
data-row order. 22 configs: salts ``b3-fold``, ``p0-split-01`` ...
``p0-split-10`` x poolings ``max``, ``mean``, config_id
``convnext__<salt>__<pooling>``.

Commands (Mac, from medcv/):
    python t7_grid_convnext.py --dry-run --out DIR --kernel-slug SLUG \
        [--t2-manifest PATH] [--remaining-cap-s S] [--synthetic] \
        [--protocol-path P] [--freeze-path F] [--record FILE]
    python t7_grid_convnext.py --emit --out DIR --kernel-slug SLUG ...
    python t7_grid_convnext.py --finalize --pulled DIR --out DIR \
        --kernel-slug SLUG --kernel-version N [--t2-manifest PATH] \
        [--protocol-path P] [--freeze-path F] [--synthetic] \
        [--receipts-path FILE]
    python t7_grid_convnext.py --verify --out DIR [--t2-manifest PATH] \
        [--kernel-slug SLUG] [--kernel-version N] [--synthetic]
    python t7_grid_convnext.py --token-scan --paths ... --out FILE

The real-data --emit / --dry-run (without --synthetic) and the non-synthetic
--finalize require paper0/FREEZE.txt with a recorded sha256 equal to
sha256(paper0/PROTOCOL.md read at run time); otherwise the CLI exits non-zero
(exit 3, blocked_freeze true) and emits no kernel.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import os as _os
import re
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
TASK_ID = "p0-rob-t7"
USER = "p0author"
CONVNEXT_DATASET_REF = USER + "/p0-rob-feat-convnext"
MIRROR_DATASET_REF = K.MIRROR_DATASET_REF
BACKBONE_NAME = "convnext"
FEATURE_KEY = "embed"
FEATURE_FILE_NAME = "features_convnext.npz"
FEATURE_DIM = 1024
EXPECTED_SHAPE = [E.N_IMAGES, FEATURE_DIM]
FEATURE_FILE_GLOBS = (
    "p0-rob-feat-convnext/" + FEATURE_FILE_NAME,
    "*/" + FEATURE_FILE_NAME,
    "*/*/" + FEATURE_FILE_NAME,
)
T2_MANIFEST_DEFAULT = "runs/paper0/rob-t2/out/p0r2_manifest.json"
CAP_CPU_H = 0.70
CAP_S = 2520.0
WALL_DEADLINE_CAP_S = 2400.0
SESSION_TIMEOUT_S = 2700
ARMS = ("A", "B", "C", "A_restricted")


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# --------------------------------------------------------------------------- #
# Dependency manifest (t2 ConvNeXt features) -> backbone config
# --------------------------------------------------------------------------- #
def load_t2_manifest(path=T2_MANIFEST_DEFAULT) -> dict:
    """Load and validate the t2 ConvNeXt feature manifest (fail closed)."""
    p = Path(path)
    if not p.is_file():
        raise E.EvalError("t2_manifest_missing", {"path_present": False})
    try:
        raw = p.read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise E.EvalError("t2_manifest_unreadable",
                          {"reason": type(exc).__name__})
    if not isinstance(data, dict):
        raise E.EvalError("t2_manifest_invalid", {"failures": ["not_a_dict"]})
    failures = []

    def need(cond, name):
        if not cond:
            failures.append(name)

    need(data.get("status") == "OK", "status_ok")
    need(int(data.get("n_done", -1)) == E.N_IMAGES, "n_done")
    need(int(data.get("n_failed", -1)) == 0, "n_failed_zero")
    need(int(data.get("dim", -1)) == FEATURE_DIM, "dim")
    need([int(x) for x in (data.get("embed_shape") or [])] == EXPECTED_SHAPE,
         "embed_shape")
    need(data.get("embed_dtype") == "float32", "embed_dtype")
    need(data.get("finite") is True, "finite")
    need(data.get("labels_read") is False, "labels_read_false")
    members = data.get("feature_npz_members")
    need(isinstance(members, list) and FEATURE_KEY in members
         and "n_done" in members, "feature_npz_members")
    row_order = str(data.get("row_order", ""))
    need("metadata.csv" in row_order and "data-row order" in row_order,
         "row_order")
    ff = data.get("feature_file") or {}
    need(isinstance(ff, dict) and ff.get("name") == FEATURE_FILE_NAME,
         "feature_file_name")
    sha = str(ff.get("sha256", "")).lower()
    need(K._is_hex64(sha), "feature_sha256_hex64")
    fbytes = ff.get("bytes")
    need(isinstance(fbytes, int) and int(fbytes) > 0, "feature_bytes")
    ds = data.get("dataset") or {}
    need(isinstance(ds, dict) and ds.get("slug") == CONVNEXT_DATASET_REF,
         "dataset_slug")
    need(ds.get("private") is True, "dataset_private")
    need(ds.get("status") == "ready", "dataset_status_ready")
    need(data.get("metadata_sha256") == K.METADATA_SHA256, "metadata_sha256")
    if failures:
        raise E.EvalError("t2_manifest_invalid",
                          {"failures": failures[:10]})
    return {
        "path": str(p),
        "sha256": E.sha256_bytes(raw),
        "bytes": len(raw),
        "feature_key": FEATURE_KEY,
        "feature_file_name": FEATURE_FILE_NAME,
        "feature_sha256": sha,
        "feature_bytes": int(fbytes),
        "dim": int(data["dim"]),
        "expected_shape": [int(x) for x in data["embed_shape"]],
        "n_done": int(data["n_done"]),
        "n_failed": int(data["n_failed"]),
        "n_images": int(data.get("n_images", E.N_IMAGES)),
        "metadata_sha256": str(data["metadata_sha256"]),
        "dataset_slug": str(ds["slug"]),
        "dataset_version": ds.get("version"),
        "model_id": data.get("model_id"),
        "model_name": data.get("model_name"),
        "model_licence": data.get("model_licence"),
        "weight_sha256": data.get("weight_sha256"),
        "labels_read": False,
        "t2_task": data.get("task"),
    }


def convnext_backbone_config(t2, *,
                             remaining_cap_s: float = CAP_S,
                             session_timeout_seconds: int = SESSION_TIMEOUT_S
                             ) -> dict:
    """Build the validated convnext backbone config from the t2 pins."""
    remaining = float(remaining_cap_s)
    if not np.isfinite(remaining) or remaining <= 0:
        raise E.EvalError("remaining_cap_nonpositive",
                          {"remaining_cap_s": remaining})
    if int(session_timeout_seconds) < 1 \
            or int(session_timeout_seconds) > K.MAX_SESSION_TIMEOUT_S:
        raise E.EvalError("session_timeout_out_of_range",
                          {"session_timeout_seconds":
                           int(session_timeout_seconds)})
    wall = float(min(WALL_DEADLINE_CAP_S, remaining))
    cfg = {
        "name": BACKBONE_NAME,
        "dim": int(t2["dim"]),
        "feature_key": FEATURE_KEY,
        "feature_file_glob": list(FEATURE_FILE_GLOBS),
        "dataset_sources": [MIRROR_DATASET_REF, CONVNEXT_DATASET_REF],
        "kernel_sources": [],
        "file_bytes": int(t2["feature_bytes"]),
        "file_sha256": str(t2["feature_sha256"]).lower(),
        "array_sha256": None,
        "expected_shape": [int(x) for x in t2["expected_shape"]],
        "n_done_key": "n_done",
        "session_timeout_seconds": int(session_timeout_seconds),
        "wall_cap_s": wall,
        "n_boot": int(E.N_BOOT),
        "seed": int(E.BOOT_SEED),
        "alpha": float(E.ALPHA),
        "salts": list(E.SALTS),
        "poolings": list(E.POOLINGS),
    }
    cfg = K.validate_backbone_config(cfg)
    if cfg["name"] != BACKBONE_NAME or int(cfg["dim"]) != FEATURE_DIM \
            or [int(x) for x in cfg["expected_shape"]] != EXPECTED_SHAPE:
        raise E.EvalError("backbone_config_invalid",
                          {"field": "name_or_dim_or_shape"})
    return cfg


def expected_config_ids() -> list:
    return [E.config_id_of(BACKBONE_NAME, salt, pooling)
            for salt in E.SALTS for pooling in E.POOLINGS]


# --------------------------------------------------------------------------- #
# Kernel emit / dry-run (task_id p0-rob-t7; freeze gate before any write)
# --------------------------------------------------------------------------- #
def emit_convnext_kernel(out_dir, *, backbone_cfg, kernel_slug,
                         protocol_path="paper0/PROTOCOL.md",
                         freeze_path="paper0/FREEZE.txt",
                         synthetic=False, module_dir=None,
                         task_id=TASK_ID, t2_info=None) -> dict:
    cfg = K.validate_backbone_config(backbone_cfg)
    if cfg["name"] != BACKBONE_NAME:
        raise E.EvalError("backbone_name_not_convnext",
                          {"name": cfg["name"]})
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
    embed = K.build_embed(
        cfg, protocol_sha256=protocol_sha256, freeze_sha256=freeze_sha256,
        kernel_slug=kernel_slug, synthetic=synthetic,
        freeze_verified=freeze_verified, module_dir=module_dir,
        task_id=str(task_id))
    text = (K.KERNEL_TEMPLATE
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
    _os.replace(tmp, str(main_path))
    meta = K.kernel_metadata(kernel_slug, cfg)
    meta_path = out_dir / "kernel-metadata.json"
    K._write_json_atomic(meta_path, meta)
    cfg_ids = [c["config_id"] for c in K.enumerate_grid_configs(cfg)]
    feature_pin = {
        "backbone": BACKBONE_NAME,
        "feature_key": cfg["feature_key"],
        "feature_file_name": FEATURE_FILE_NAME,
        "feature_sha256": cfg.get("file_sha256"),
        "feature_bytes": cfg.get("file_bytes"),
        "expected_shape": [int(x) for x in cfg["expected_shape"]],
        "dim": int(cfg["dim"]),
        "source_manifest": T2_MANIFEST_DEFAULT,
        "t2_manifest_sha256": (t2_info or {}).get("sha256"),
        "t2_manifest_path": (t2_info or {}).get("path"),
    }
    return {
        "dir": str(out_dir),
        "task": str(task_id),
        "kernel_slug": str(kernel_slug),
        "main_sha256": E.sha256_file(main_path),
        "metadata_sha256": E.sha256_file(meta_path),
        "payload_pins": {rel: {"sha256": m["sha256"],
                               "bytes": m["bytes"]}
                         for rel, m in embed["payload"].items()},
        "metadata": meta,
        "feature_pin": feature_pin,
        "embed_pins": {
            "protocol_sha256": embed["protocol_sha256"],
            "freeze_sha256": embed["freeze_sha256"],
            "freeze_verified": embed["freeze_verified"],
            "synthetic": embed["synthetic"],
            "enforce_pins": embed["enforce_pins"],
            "metadata_pins": embed["metadata_pins"],
            "wall_cap_s": embed["wall_cap_s"],
            "n_configs": embed["n_configs"],
            "backbone": embed["backbone"]["name"],
            "dim": embed["backbone"]["dim"],
            "feature_key": embed["backbone"]["feature_key"],
            "feature_sha256": embed["backbone"].get("file_sha256"),
            "feature_bytes": embed["backbone"].get("file_bytes"),
            "dataset_sources": embed["backbone"]["dataset_sources"],
            "kernel_sources": embed["backbone"]["kernel_sources"],
        },
        "freeze": freeze_info,
        "config_ids": cfg_ids,
    }


def dry_run(out_root, *, backbone_cfg, kernel_slug, t2_info=None,
            protocol_path="paper0/PROTOCOL.md",
            freeze_path="paper0/FREEZE.txt", synthetic=False,
            module_dir=None) -> dict:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    kdir = out_root / "kernel"
    rec = emit_convnext_kernel(
        kdir, backbone_cfg=backbone_cfg, kernel_slug=kernel_slug,
        protocol_path=protocol_path, freeze_path=freeze_path,
        synthetic=synthetic, module_dir=module_dir, t2_info=t2_info)
    import py_compile
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        py_compile.compile(str(kdir / "main.py"),
                           cfile=_os.path.join(td, "main.pyc"), doraise=True)
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    rt = K.payload_roundtrip_check(rec, module_dir=module_dir)
    scan = K.token_shape_scan_paths([kdir, Path(__file__).resolve()])
    cfg = K.validate_backbone_config(backbone_cfg)
    main_text = (kdir / "main.py").read_text(encoding="utf-8")
    feat_sha = cfg.get("file_sha256")
    feature_pin_present = bool(feat_sha) and (feat_sha in main_text)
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
        "n_configs_expected_22": (len(rec["config_ids"]) == 22
                                  and rec["config_ids"] == expected_ids),
        "synthetic": bool(synthetic),
        "payload_roundtrip": rt,
        "token_scan": scan,
        "feature_dataset_included": CONVNEXT_DATASET_REF in ds,
        "mirror_included": MIRROR_DATASET_REF in ds,
        "dataset_sources_exact": ds == list(cfg["dataset_sources"]),
        "kernel_sources_empty": meta.get("kernel_sources") == [],
        "feature_pin_present": feature_pin_present,
        "feature_pin": rec["feature_pin"],
        "freeze_verified": bool(rec["embed_pins"]["freeze_verified"]),
        "protocol_sha256": rec["embed_pins"]["protocol_sha256"],
        "freeze_sha256": rec["embed_pins"]["freeze_sha256"],
        "wall_cap_s": rec["embed_pins"]["wall_cap_s"],
        "n_boot": cfg.get("n_boot"),
        "seed": cfg.get("seed"),
        "alpha": cfg.get("alpha"),
        "t2_manifest_sha256": (t2_info or {}).get("sha256"),
    }
    freeze_ok = bool(synthetic) or (
        rec["embed_pins"]["freeze_verified"] is True
        and isinstance(rec["freeze"], dict)
        and rec["freeze"].get("ok") is True
        and rec["embed_pins"]["protocol_sha256"]
        == rec["embed_pins"]["freeze_sha256"])
    ok = (checks["compiles"] and checks["is_private"]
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
          and rt.get("ok") and scan.get("credential_hits") == 0
          and freeze_ok)
    checks["ok"] = bool(ok)
    record = {
        "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
        "created_utc": _utc(),
        "kernel_slug": str(kernel_slug), "dry_run": True,
        "synthetic": bool(synthetic), "kernel": rec, "checks": checks,
    }
    K._write_json_atomic(out_root / "build_record.json", record)
    return record


# --------------------------------------------------------------------------- #
# Sanity checks over one aggregate config JSON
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
        need(seed == E.BOOT_SEED, "seed_0")
        need(abs(alpha - E.ALPHA) < 1e-12, "alpha_0.05")
        need(int(obj.get("n_valid_boot", -1)) == E.N_BOOT,
             "n_valid_boot_2000")
        need(int(obj.get("n_valid_boot_panel", -1)) == E.N_BOOT,
             "n_valid_boot_panel_2000")
    else:
        need(n_boot >= 1, "n_boot_positive")
        need(0.0 < alpha < 1.0, "alpha_range")
        nvb = int(obj.get("n_valid_boot", -1))
        nvp = int(obj.get("n_valid_boot_panel", -1))
        need(1 <= nvb <= n_boot, "n_valid_boot_range")
        need(1 <= nvp <= n_boot, "n_valid_boot_panel_range")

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
            want = E.EXPECTED_ARM_COUNTS[arm]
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
            need(isinstance(prev, (int, float))
                 and abs(float(prev) - exp_prev) < 1e-12,
                 "arms.%s.prevalence" % arm)
            baseline = a.get("auprc_prevalence_baseline")
            need(isinstance(baseline, (int, float))
                 and abs(float(baseline) - exp_prev) < 1e-12,
                 "arms.%s.auprc_prevalence_baseline" % arm)
            prevalence[arm] = float(prev) if prev is not None else None
        need(n_pos + n_neg == n_pat, "arms.%s.pos_neg_sum" % arm)
        need(int(a.get("n_patients", -1)) == n_pat
             and int(a.get("n_positive_patients", -1)) == n_pos
             and int(a.get("n_negative_patients", -1)) == n_neg
             and int(a.get("n_images", -1)) == n_img,
             "arms.%s.fields_match_counts" % arm)
        want_nvb = n_boot if not strict else E.N_BOOT
        nvb_arm = int(a.get("n_valid_boot", -1))
        if strict:
            need(nvb_arm == want_nvb, "arms.%s.n_valid_boot" % arm)
        else:
            need(1 <= nvb_arm <= want_nvb, "arms.%s.n_valid_boot_range"
                 % arm)
        lbf = a.get("lambda_by_fold")
        need(isinstance(lbf, list) and len(lbf) == E.N_FOLDS,
             "arms.%s.lambda_by_fold_5" % arm)
        n_edge = -1
        if isinstance(lbf, list) and len(lbf) == E.N_FOLDS:
            n_edge = 0
            for e in lbf:
                if not isinstance(e, dict):
                    failures.append("arms.%s.lambda_entry_dict" % arm)
                    continue
                li = e.get("lambda_index")
                good_idx = isinstance(li, int) and 0 <= li < len(E.LAMBDA_GRID)
                need(good_idx, "arms.%s.lambda_index" % arm)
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
    need("point" in prim and "ci" in prim, "primary_delta_select_fields")
    want_nvb = E.N_BOOT if strict else n_boot
    nvb_prim = int(prim.get("n_valid_boot", -1))
    if strict:
        need(nvb_prim == want_nvb,
             "primary_delta_select.n_valid_boot")
    else:
        need(1 <= nvb_prim <= want_nvb,
             "primary_delta_select.n_valid_boot_range")
    dec = ((obj.get("secondary_deltas") or {})
           .get("decomposition") or {})
    need(dec.get("within_tolerance") is True,
         "decomposition_within_tolerance")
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
        "failures": failures[:60],
        "config_id": cid,
        "salt": obj.get("salt"),
        "pooling": obj.get("pooling"),
        "arm_counts": counts,
        "prevalence": prevalence,
        "edge_lambda_warnings": edge_summary,
        "n_valid_boot": obj.get("n_valid_boot"),
        "n_valid_boot_panel": obj.get("n_valid_boot_panel"),
        "n_boot": obj.get("n_boot"),
        "seed": obj.get("seed"),
        "alpha": obj.get("alpha"),
    }


def _arms_summary(obj) -> dict:
    arms = obj.get("arms") or {}
    out = {}
    for arm in ARMS:
        a = arms.get(arm) or {}
        out[arm] = {
            "auroc": a.get("auroc"),
            "ci": a.get("ci"),
            "prevalence": a.get("prevalence"),
            "auprc": a.get("auprc"),
            "auprc_prevalence_baseline": a.get("auprc_prevalence_baseline"),
            "n_valid_boot": a.get("n_valid_boot"),
            "edge_lambda_warnings": a.get("edge_lambda_warnings"),
        }
    return out


# --------------------------------------------------------------------------- #
# Pulled-file guards and finalize / verify
# --------------------------------------------------------------------------- #
def _forbidden_text_hits(text) -> list:
    hits = []
    for key in sorted(E.FORBIDDEN_KEYS):
        pat = re.compile(
            r"(?<![A-Za-z0-9_])(?:[\"']" + re.escape(key) + r"[\"']"
            r"|" + re.escape(key) + r")\s*[:=]")
        if pat.search(text):
            hits.append(key)
    return hits


def guard_pulled_files(pulled_root) -> dict:
    """Aggregate-only / forbidden-id guard over every pulled file.

    JSON and JSONL files are parsed and checked with the engine's key-based
    aggregate-only guard; other text files (kernel logs) are scanned for
    forbidden-key assignments only (prose mentions inside method strings are
    not keys and are ignored).
    """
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


def check_pulled_layout(pulled_root, expected_ids) -> dict:
    root = Path(pulled_root)
    out_dir = (root / "out" if (root / "out").is_dir() else root)
    problems = []
    want_cfg = set(cid + ".json" for cid in expected_ids)
    for f in sorted(root.iterdir()):
        if f.is_dir():
            if f.name != "out":
                problems.append("unexpected root dir: " + f.name)
        elif not (f.suffix.lower() == ".log"
                  or (out_dir == root
                      and f.name in ("manifest.json", "events.jsonl"))):
            problems.append("unexpected root file: " + f.name)
    names = sorted(p.name for p in out_dir.rglob("*"))
    for sub in sorted(out_dir.iterdir()):
        if sub.is_dir():
            problems.append("unexpected out dir: " + sub.name)
    if "kernel_error.json" in names:
        problems.append("kernel_error.json present (failed kernel)")
    got_cfg = sorted(n for n in names if n in want_cfg)
    missing = sorted(want_cfg - set(got_cfg))
    if missing:
        problems.append("missing config files: " + ",".join(missing[:5]))
    extra_names = sorted(set(names) - want_cfg
                         - {"manifest.json", "events.jsonl",
                            "kernel_error.json"})
    if extra_names:
        problems.append("unexpected out files: " + ",".join(extra_names[:5]))
    return {"ok": len(problems) == 0, "problems": problems[:30],
            "n_config_files": len(got_cfg)}


def verify_out_dir(out_dir, *, t2_info=None, expected_config_ids_=None,
                   kernel_slug=None, kernel_version=None,
                   strict=True) -> dict:
    out_dir = Path(out_dir)
    failures = []
    ids = (list(expected_config_ids_) if expected_config_ids_ is not None
           else expected_config_ids())
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        return {"ok": False, "failures": ["manifest_missing"],
                "n_configs": 0, "configs": []}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except ValueError:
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
    if strict:
        if int(manifest.get("dim", -1)) != FEATURE_DIM:
            failures.append("manifest.dim")
    elif int(manifest.get("dim", -1)) <= 0:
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
    nrd = list(manifest.get("not_run_deadline") or [])
    if nrd:
        failures.append("manifest.not_run_deadline_nonempty")
    entries = {}
    for e in manifest.get("configs") or []:
        if isinstance(e, dict) and e.get("config_id"):
            entries[str(e["config_id"])] = e
    if set(entries) != set(ids):
        failures.append("manifest.config_entries_set")
    for cid in ids:
        e = entries.get(cid) or {}
        if e.get("status") not in ("OK", "SKIP_COMPLETED"):
            failures.append("manifest.status.%s" % cid)
        if not K._is_hex64(e.get("json_sha256")):
            failures.append("manifest.json_sha256.%s" % cid)
    proto = manifest.get("protocol_sha256")
    frz = manifest.get("freeze_sha256")
    if not (K._is_hex64(proto) and proto == frz):
        failures.append("manifest.protocol_freeze_pins")
    if t2_info is not None and manifest.get("features_sha256") \
            != t2_info["feature_sha256"]:
        failures.append("manifest.features_sha256")
    if strict and manifest.get("metadata_sha256") != K.METADATA_SHA256:
        failures.append("manifest.metadata_sha256")
    n_boot = int(manifest.get("n_boot", -1))
    if strict:
        if n_boot != E.N_BOOT:
            failures.append("manifest.n_boot_2000")
        if int(manifest.get("seed", -1)) != E.BOOT_SEED:
            failures.append("manifest.seed_0")
    if manifest.get("wall_over_cap") is True:
        failures.append("manifest.wall_over_cap")
    if kernel_slug is not None and manifest.get("kernel_slug") != kernel_slug:
        failures.append("manifest.kernel_slug")
    if kernel_version is not None \
            and manifest.get("kernel_version") != int(kernel_version):
        failures.append("manifest.kernel_version")
    final_sha_map = manifest.get("final_json_sha256") or {}
    if not isinstance(final_sha_map, dict) or set(final_sha_map) != set(ids):
        failures.append("manifest.final_json_sha256_set")

    summaries = []
    for cid in ids:
        p = out_dir / (cid + ".json")
        if not p.is_file():
            failures.append("missing_config_json.%s" % cid)
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            failures.append("invalid_json.%s" % cid)
            continue
        if final_sha_map.get(cid) != E.sha256_file(p):
            failures.append("final_json_sha256.%s" % cid)
        if kernel_slug is not None and obj.get("kernel_slug") != kernel_slug:
            failures.append("config.kernel_slug.%s" % cid)
        if kernel_version is not None \
                and obj.get("kernel_version") != int(kernel_version):
            failures.append("config.kernel_version.%s" % cid)
        sanity = check_config_sanity(
            obj, expected_config_id=cid, protocol_sha256=proto,
            freeze_sha256=frz,
            metadata_sha256=manifest.get("metadata_sha256"),
            features_sha256=manifest.get("features_sha256"),
            expected_dim=int(manifest.get("dim", -1)),
            strict=bool(strict))
        for f in sanity["failures"]:
            failures.append("%s:%s" % (cid, f))
        summary = dict(sanity)
        summary.update(summarised_arms=_arms_summary(obj))
        summary["status"] = obj.get("status")
        summary["primary_delta_select"] = obj.get("primary_delta_select")
        summary["secondary_deltas"] = obj.get("secondary_deltas")
        summary["auroc"] = {arm: (obj.get("arms") or {}).get(arm, {}).get(
            "auroc") for arm in ARMS}
        summary["auroc_ci"] = {arm: (obj.get("arms") or {}).get(arm, {}).get(
            "ci") for arm in ARMS}
        summaries.append(summary)
    extra_json = sorted(
        f.name for f in out_dir.glob("*.json")
        if f.name not in ("manifest.json", "finalize_record.json")
        and f.name not in set(cid + ".json" for cid in ids))
    if extra_json:
        failures.append("unexpected_json:" + ",".join(extra_json[:5]))
    if list(out_dir.glob("*.npz")) or list(out_dir.rglob("private_scores")):
        failures.append("private_scores_in_out")
    return {
        "ok": len(failures) == 0,
        "failures": failures[:80],
        "n_configs": len(summaries),
        "n_configs_expected": len(ids),
        "manifest_summary": {
            "task": manifest.get("task"),
            "backbone": manifest.get("backbone"),
            "dim": manifest.get("dim"),
            "n_configs": manifest.get("n_configs"),
            "all_complete": manifest.get("all_complete"),
            "completed": manifest.get("completed"),
            "skipped_completed": manifest.get("skipped_completed"),
            "not_run_deadline": manifest.get("not_run_deadline"),
            "protocol_sha256": proto,
            "freeze_sha256": frz,
            "metadata_sha256": manifest.get("metadata_sha256"),
            "features_sha256": manifest.get("features_sha256"),
            "n_boot": manifest.get("n_boot"),
            "seed": manifest.get("seed"),
            "alpha": manifest.get("alpha"),
            "elapsed_s": manifest.get("elapsed_s"),
            "wall_cap_s": manifest.get("wall_cap_s"),
            "wall_over_cap": manifest.get("wall_over_cap"),
            "kernel_slug": manifest.get("kernel_slug"),
            "kernel_version": manifest.get("kernel_version"),
            "events_sha256": manifest.get("events_sha256"),
            "events_bytes": manifest.get("events_bytes"),
        },
        "configs": summaries,
    }


def _events_check(pulled_manifest, pulled_root) -> dict:
    root = Path(pulled_root)
    out_dir = (root / "out" if (root / "out").is_dir() else root)
    ev_name = str(pulled_manifest.get("events_file") or "events.jsonl")
    ev_path = out_dir / ev_name
    if not ev_path.is_file():
        return {"ok": False, "problems": ["events_file_missing"]}
    problems = []
    sha = E.sha256_file(ev_path)
    if pulled_manifest.get("events_sha256") is not None \
            and sha != pulled_manifest.get("events_sha256"):
        problems.append("events_sha256_mismatch")
    if pulled_manifest.get("events_bytes") is not None \
            and int(ev_path.stat().st_size) != int(
                pulled_manifest.get("events_bytes")):
        problems.append("events_bytes_mismatch")
    done_by_cid = {}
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
        if rec.get("banner") != BANNER:
            problems.append("events_banner")
        if rec.get("task") != TASK_ID:
            problems.append("events_task")
        if rec.get("event") == "config_done" and rec.get("config_id"):
            done_by_cid[str(rec["config_id"])] = rec.get("json_sha256")
        if rec.get("event") == "grid_done":
            grid_done_all_complete = bool(rec.get("all_complete"))
    entries = pulled_manifest.get("configs") or []
    for e in entries:
        if not isinstance(e, dict):
            continue
        cid = str(e.get("config_id"))
        if e.get("status") == "OK":
            if done_by_cid.get(cid) != e.get("json_sha256"):
                problems.append("events_config_done_missing_or_mismatch:"
                                + cid)
        if e.get("status") == "SKIP_COMPLETED" and cid not in done_by_cid:
            problems.append("events_skip_without_done:" + cid)
    if grid_done_all_complete is not True:
        problems.append("events_grid_done_not_all_complete")
    if done_by_cid and set(done_by_cid) != set(
            str(e.get("config_id")) for e in entries if isinstance(e, dict)):
        problems.append("events_config_done_set_mismatch")
    if pulled_manifest.get("all_complete") is True \
            and len(done_by_cid) != len(entries):
        problems.append("events_done_count")
    return {"ok": len(problems) == 0, "problems": sorted(set(problems))[:20],
            "n_events": n_events, "n_config_done": len(done_by_cid),
            "events_sha256": sha}


def finalize_pull_t7(pulled_root, out_dir, *, kernel_slug, kernel_version,
                     t2_info=None, protocol_path="paper0/PROTOCOL.md",
                     freeze_path="paper0/FREEZE.txt", synthetic=False,
                     receipts_path=None) -> dict:
    pulled_root = Path(pulled_root)
    out_dir = Path(out_dir)
    ids = expected_config_ids()
    if not synthetic:
        freeze_info = E.verify_freeze(freeze_path=freeze_path,
                                      protocol_path=protocol_path)
        protocol_sha = freeze_info["protocol_sha256"]
        freeze_sha = freeze_info["freeze_sha256"]
    allow = K.check_pull_allowlist(pulled_root)
    if not allow["ok"]:
        raise E.EvalError("pull_allowlist_violation",
                          {"problems": allow["problems"][:10]})
    layout = check_pulled_layout(pulled_root, ids)
    if not layout["ok"]:
        raise E.EvalError("pulled_layout_invalid",
                          {"problems": layout["problems"][:10]})
    guard = guard_pulled_files(pulled_root)
    if not guard["ok"]:
        raise E.EvalError("aggregate_guard_failed",
                          {"problems": guard["problems"][:10]})
    m_cands = [pulled_root / "out" / "manifest.json",
               pulled_root / "manifest.json"]
    m_present = [p for p in m_cands if p.is_file()]
    if len(m_present) != 1:
        raise E.EvalError("manifest_present_count",
                          {"n_found": len(m_present)})
    pulled_manifest = json.loads(m_present[0].read_text(encoding="utf-8"))
    if not isinstance(pulled_manifest, dict):
        raise E.EvalError("manifest_not_dict", {})
    if pulled_manifest.get("task") != TASK_ID:
        raise E.EvalError("manifest_task_mismatch", {})
    if pulled_manifest.get("backbone") != BACKBONE_NAME:
        raise E.EvalError("manifest_backbone_mismatch", {})
    if not synthetic:
        if pulled_manifest.get("protocol_sha256") != protocol_sha \
                or pulled_manifest.get("freeze_sha256") != freeze_sha:
            raise E.EvalError("manifest_freeze_pin_mismatch",
                              {"protocol_sha256_matches":
                               pulled_manifest.get("protocol_sha256")
                               == protocol_sha,
                               "freeze_sha256_matches":
                               pulled_manifest.get("freeze_sha256")
                               == freeze_sha})
    meta_sha = pulled_manifest.get("metadata_sha256")
    feat_sha = pulled_manifest.get("features_sha256")
    if not synthetic:
        if meta_sha != K.METADATA_SHA256:
            raise E.EvalError("pulled_metadata_sha256_mismatch",
                              {"observed": meta_sha})
        if t2_info is not None and feat_sha != t2_info["feature_sha256"]:
            raise E.EvalError("pulled_features_sha256_mismatch",
                              {"observed": feat_sha})
    if not (K._is_hex64(meta_sha) and K._is_hex64(feat_sha)):
        raise E.EvalError("manifest_pin_hex64_missing", {})
    if t2_info is not None and not synthetic \
            and pulled_manifest.get("protocol_sha256") != protocol_sha:
        raise E.EvalError("protocol_pin_mismatch", {})
    events = _events_check(pulled_manifest, pulled_root)
    if not events["ok"]:
        raise E.EvalError("events_check_failed",
                          {"problems": events["problems"][:10]})
    rec = K.finalize_pull(pulled_root, out_dir, kernel_slug=kernel_slug,
                          kernel_version=int(kernel_version),
                          task_id=TASK_ID)
    verify = verify_out_dir(
        out_dir, t2_info=t2_info, expected_config_ids_=ids,
        kernel_slug=str(kernel_slug), kernel_version=int(kernel_version),
        strict=not bool(synthetic))
    if t2_info is not None and not synthetic \
            and pulled_manifest.get("protocol_sha256") != protocol_sha:
        verify["ok"] = False
        verify["failures"].append("protocol_pin_mismatch")
    if not verify["ok"]:
        raise E.EvalError("verify_failed",
                          {"failures": verify["failures"][:10]})
    out = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "finalized_utc": _utc(),
        "kernel_slug": str(kernel_slug),
        "kernel_version": int(kernel_version),
        "synthetic": bool(synthetic),
        "pulled_root": str(pulled_root),
        "out_dir": str(out_dir),
        "pull_allowlist": allow,
        "pulled_layout": layout,
        "aggregate_guard": guard,
        "events_check": events,
        "t2_manifest_sha256": (t2_info or {}).get("sha256"),
        "finalize_pull": {k: rec.get(k) for k in (
            "kernel_slug", "kernel_version", "manifest_found",
            "pulled_manifest_sha256", "n_configs_finalized",
            "final_manifest_sha256", "finalize_record_sha256",
            "finalized_utc")},
        "verification": verify,
        "ok": bool(verify["ok"]),
    }
    rp = Path(receipts_path) if receipts_path else (
        out_dir.resolve().parent / "receipts" / "finalize_verification.json")
    out["receipts_sha256"] = K._write_json_atomic(rp, out)
    fi = verify.get("configs") or []
    aurocs_A = [c.get("auroc", {}).get("A") for c in fi]
    edges = {arm: sum(int((c.get("edge_lambda_warnings") or {}).get(arm, 0))
                      for c in fi) for arm in ARMS}
    arm_counts_exact_all = bool(fi) and all(
        all(int(((c.get("arm_counts") or {}).get(arm) or {}).get(k, -1))
            == int(v)
            for arm, want in E.EXPECTED_ARM_COUNTS.items()
            for k, v in want.items())
        for c in fi)
    out["summary"] = {
        "n_configs": verify.get("n_configs"),
        "all_status_OK": all(c.get("status") == "OK" for c in fi),
        "all_sanity_ok": all(c.get("ok") is True for c in fi),
        "arm_counts_exact_all": arm_counts_exact_all,
        "edge_lambda_warnings_totals": edges,
        "n_boot": (verify.get("manifest_summary") or {}).get("n_boot"),
        "seed": (verify.get("manifest_summary") or {}).get("seed"),
        "alpha": (verify.get("manifest_summary") or {}).get("alpha"),
        "auroc_A_by_config": aurocs_A,
    }
    return out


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
    ap.add_argument("--t2-manifest", default=T2_MANIFEST_DEFAULT)
    ap.add_argument("--remaining-cap-s", type=float, default=CAP_S)
    ap.add_argument("--protocol-path", default="paper0/PROTOCOL.md")
    ap.add_argument("--freeze-path", default="paper0/FREEZE.txt")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--record", default=None)
    ap.add_argument("--receipts-path", default=None)
    ap.add_argument("--paths", nargs="*", default=[])
    args = ap.parse_args(argv)
    try:
        if args.token_scan:
            scan = K.token_shape_scan_paths(args.paths)
            scan["note"] = ("token files are never opened or scanned; the "
                            "scan checks touched files for credential shapes "
                            "only")
            scan["patterns"] = sorted(K.TOKEN_PATTERNS)
            scan["banner"] = BANNER
            scan["stamp"] = STAMP
            scan["task"] = TASK_ID
            sha = None
            if args.out:
                sha = K._write_json_atomic(args.out, scan)
            print(json.dumps({"ok": scan["credential_hits"] == 0,
                              "out": args.out, "sha256": sha,
                              "credential_hits": scan["credential_hits"],
                              "files_scanned": scan["files_scanned"]},
                             sort_keys=True))
            return 0 if scan["credential_hits"] == 0 else 1
        if args.dry_run or args.emit:
            if not args.kernel_slug or not args.out:
                print(json.dumps({"ok": False, "error":
                                  "kernel_slug_and_out_required"},
                                 sort_keys=True))
                return 2
            t2 = load_t2_manifest(args.t2_manifest)
            cfg = convnext_backbone_config(
                t2, remaining_cap_s=float(args.remaining_cap_s))
            if args.dry_run:
                rec = dry_run(
                    args.out, backbone_cfg=cfg, kernel_slug=args.kernel_slug,
                    t2_info=t2, protocol_path=args.protocol_path,
                    freeze_path=args.freeze_path,
                    synthetic=bool(args.synthetic))
                if args.record:
                    K._write_json_atomic(args.record, rec)
                print(json.dumps({
                    "ok": rec["checks"]["ok"],
                    "task": TASK_ID,
                    "main_sha256": rec["kernel"]["main_sha256"],
                    "payload_roundtrip":
                        rec["checks"]["payload_roundtrip"]["ok"],
                    "credential_hits":
                        rec["checks"]["token_scan"]["credential_hits"],
                    "n_configs": len(rec["checks"]["n_configs"]),
                    "config_ids": rec["kernel"]["config_ids"],
                    "synthetic": rec["synthetic"],
                    "freeze_verified":
                        rec["kernel"]["embed_pins"]["freeze_verified"],
                    "protocol_sha256":
                        rec["kernel"]["embed_pins"]["protocol_sha256"],
                    "freeze_sha256":
                        rec["kernel"]["embed_pins"]["freeze_sha256"],
                    "feature_pin": rec["kernel"]["feature_pin"],
                    "embed_pins": rec["kernel"]["embed_pins"],
                    "metadata": rec["kernel"]["metadata"],
                }, sort_keys=True))
                return 0 if rec["checks"]["ok"] else 1
            rec = emit_convnext_kernel(
                args.out, backbone_cfg=cfg, kernel_slug=args.kernel_slug,
                protocol_path=args.protocol_path,
                freeze_path=args.freeze_path,
                synthetic=bool(args.synthetic), t2_info=t2)
            if args.record:
                K._write_json_atomic(args.record, rec)
            print(json.dumps({
                "ok": True,
                "task": TASK_ID,
                "dir": rec["dir"],
                "kernel_slug": rec["kernel_slug"],
                "main_sha256": rec["main_sha256"],
                "metadata_sha256": rec["metadata_sha256"],
                "payload_pins": rec["payload_pins"],
                "embed_pins": rec["embed_pins"],
                "feature_pin": rec["feature_pin"],
                "n_configs": len(rec["config_ids"]),
                "config_ids": rec["config_ids"],
                "freeze": rec["freeze"],
            }, sort_keys=True))
            return 0
        if args.finalize:
            if not (args.pulled and args.out and args.kernel_slug
                    and args.kernel_version is not None):
                print(json.dumps({
                    "ok": False,
                    "error": "finalize_requires_pulled_out_slug_version"},
                    sort_keys=True))
                return 2
            t2 = load_t2_manifest(args.t2_manifest)
            rec = finalize_pull_t7(
                args.pulled, args.out, kernel_slug=args.kernel_slug,
                kernel_version=int(args.kernel_version), t2_info=t2,
                protocol_path=args.protocol_path,
                freeze_path=args.freeze_path,
                synthetic=bool(args.synthetic),
                receipts_path=args.receipts_path)
            print(json.dumps({
                "ok": rec["ok"],
                "task": TASK_ID,
                "out": str(args.out),
                "kernel_slug": rec["kernel_slug"],
                "kernel_version": rec["kernel_version"],
                "n_configs": rec["summary"]["n_configs"],
                "all_status_OK": rec["summary"]["all_status_OK"],
                "all_sanity_ok": rec["summary"]["all_sanity_ok"],
                "receipts_sha256": rec["receipts_sha256"],
                "final_manifest_sha256":
                    rec["finalize_pull"]["final_manifest_sha256"],
                "finalize_record_sha256":
                    rec["finalize_pull"]["finalize_record_sha256"],
            }, sort_keys=True))
            return 0 if rec["ok"] else 1
        if args.verify:
            if not args.out:
                print(json.dumps({"ok": False, "error": "out_required"},
                                 sort_keys=True))
                return 2
            t2 = load_t2_manifest(args.t2_manifest)
            ver = verify_out_dir(
                args.out, t2_info=t2, kernel_slug=args.kernel_slug,
                kernel_version=args.kernel_version,
                strict=not bool(args.synthetic))
            print(json.dumps({
                "ok": ver["ok"],
                "task": TASK_ID,
                "n_configs": ver["n_configs"],
                "failures": ver["failures"],
                "manifest_summary": ver.get("manifest_summary"),
            }, sort_keys=True))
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
