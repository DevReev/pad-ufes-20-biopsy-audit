#!/usr/bin/env python3
"""t5_grid_dinov2.py -- Paper 0 robustness grid shard DINOv2 (22 configs).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Ticket p0-rob-t5. Thin parameterisation of the t4 grid kernel
(rob_grid_kernel.py / rob_engine.py, read-only, never edited) for backbone
`dinov2`: features = `clean_embed` from the mounted `features_checkpoint.npz`
(`p0author/wed4-b3-eval`; 13,274,198 B, sha256 cc043d78...), dim 768,
metadata order; 11 salts (b3-fold + p0-split-01..10) x 2 poolings (max, mean)
= 22 configs, `config_id = "dinov2__<salt>__<pooling>"`.

Cap: 0.60 CPU-h cumulative across versions (2,160 s in-kernel wall). Per-version
in-kernel hard deadline = min(2400 s, remaining cap). Emit refuses when the
honest projection exceeds the remaining cap.

FREEZE gate (mandatory): real --emit/--dry-run refuses (non-zero, no kernel
written) unless paper0/FREEZE.txt exists and its recorded sha256 equals
sha256(paper0/PROTOCOL.md read at run time). Every config JSON carries
protocol_sha256 and freeze_sha256.

Commands (Mac, from medcv/):
    python t5_grid_dinov2.py --dry-run --out DIR --kernel-slug <slug>
        [--elapsed-prev-s S] [--est-per-config-s S] [--synthetic]
    python t5_grid_dinov2.py --emit --out DIR --kernel-slug <slug>
        [--elapsed-prev-s S] [--est-per-config-s S] [--synthetic]
    python t5_grid_dinov2.py --finalize --pulled DIR --out DIR \
        --kernel-slug <slug> --kernel-version N
    python t5_grid_dinov2.py --token-scan --paths <paths...> --out FILE
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import re
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import rob_engine as E  # noqa: E402
import rob_grid_kernel as K  # noqa: E402

BANNER = K.BANNER
STAMP = K.STAMP
TASK_ID = "p0-rob-t5"
USER = K.USER

DEFAULT_PROTOCOL_PATH = "paper0/PROTOCOL.md"
DEFAULT_FREEZE_PATH = "paper0/FREEZE.txt"

# Cap: 0.60 CPU-h cumulative across versions = 2,160 s in-kernel wall.
CAP_S = 2160.0
HARD_MAX_S = 2400.0
SESSION_TIMEOUT_S = 2700
# ~70 s/config measured in audit t7.
EST_PER_CONFIG_S = 70.0

BACKBONE_NAME = "dinov2"
FEATURE_DIM = 768
FEATURE_KEY = "clean_embed"
FEATURE_BYTES = 13274198
FEATURE_SHA256 = (
    "cc043d78eb651729090de63e52a1074d996620fa513e1035838f6d1ee215383c"
)
METADATA_BYTES = K.METADATA_BYTES
METADATA_SHA256 = K.METADATA_SHA256
MIRROR_DATASET_REF = K.MIRROR_DATASET_REF
FEATURE_KERNEL_REF = K.DEFAULT_FEATURE_KERNEL_REF
SEEN_SALT = "b3-fold"
PRIMARY_SALT = "b3-fold"
PRIMARY_POOLING = "max"
PRIMARY_CONFIG_ID = E.config_id_of(BACKBONE_NAME, PRIMARY_SALT,
                                   PRIMARY_POOLING)

SALTS = list(E.SALTS)
POOLINGS = list(E.POOLINGS)
EXPECTED_CONFIG_IDS = [E.config_id_of(BACKBONE_NAME, s, p)
                       for s in SALTS for p in POOLINGS]

CONFIG_ID_RE = re.compile(
    r"^dinov2__(?:b3-fold|p0-split-(?:0[1-9]|10))__(?:max|mean)$")

# Reference values from runs/paper0/audit/t7/out/p0t7_result.json.
AUROC_TOL = 0.001
REFERENCE_ARM_COUNTS = {
    "A": {"n_patients": 1373, "n_positive_patients": 643,
          "n_negative_patients": 730, "n_images": 2298},
    "B": {"n_patients": 783, "n_positive_patients": 643,
          "n_negative_patients": 140, "n_images": 1342},
    "C": {"n_patients": 783, "n_positive_patients": 643,
          "n_negative_patients": 140, "n_images": 1342},
    "A_restricted": {"n_patients": 783, "n_positive_patients": 643,
                     "n_negative_patients": 140, "n_images": 1478},
}
REFERENCE_AUROC = {
    "A": 0.8892051385841199,
    "B": 0.7900244390135525,
    "C": 0.7832370584314596,
    "A_restricted": 0.7797489446789603,
}
REFERENCE_T7_PATH = "runs/paper0/audit/t7/out/p0t7_result.json"

REQUIRED_RESULT_KEYS = (
    "banner", "stamp", "task", "config_id", "backbone", "salt", "pooling",
    "status", "protocol_sha256", "freeze_sha256", "metadata_sha256",
    "features_sha256", "feature_dim", "n_boot", "seed", "alpha",
    "arm_counts", "arms", "primary_delta_select",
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
# Backbone config for the DINOv2 shard + cap/projection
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


def dinov2_shard_config(*, elapsed_prev_s: float = 0.0, cap_s: float = CAP_S,
                        hard_max_s: float = HARD_MAX_S,
                        session_timeout_seconds: int = SESSION_TIMEOUT_S,
                        wall_cap_s=None, n_boot=None, seed=None,
                        alpha=None) -> dict:
    """Backbone config for the 22-config DINOv2 shard (t4 schema)."""
    cfg = K.dinov2_backbone_config()
    cfg["name"] = BACKBONE_NAME
    cfg["dim"] = FEATURE_DIM
    cfg["feature_key"] = FEATURE_KEY
    cfg["file_bytes"] = FEATURE_BYTES
    cfg["file_sha256"] = FEATURE_SHA256
    cfg["n_done_key"] = "n_done"
    cfg["expected_shape"] = [E.N_IMAGES, FEATURE_DIM]
    cfg["dataset_sources"] = [MIRROR_DATASET_REF]
    cfg["kernel_sources"] = [FEATURE_KERNEL_REF]
    cfg["salts"] = list(SALTS)
    cfg["poolings"] = list(POOLINGS)
    timeout = int(session_timeout_seconds)
    if timeout < 1 or timeout > K.MAX_SESSION_TIMEOUT_S:
        raise E.EvalError("t5_session_timeout_invalid", {"value": timeout})
    cfg["session_timeout_seconds"] = timeout
    wall = (version_wall_cap_s(elapsed_prev_s, cap_s, hard_max_s)
            if wall_cap_s is None else float(wall_cap_s))
    if wall <= 0.0 or wall > float(timeout) or wall > float(hard_max_s):
        raise E.EvalError("t5_wall_cap_invalid",
                          {"wall_cap_s": wall, "timeout": timeout})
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
    )
    if not pins_ok:
        raise E.EvalError("t5_pin_mismatch", {})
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
# Kernel emitter (reuses t4's template + payload builder, task p0-rob-t5)
# --------------------------------------------------------------------------- #
def emit_shard(out_dir, *, kernel_slug, protocol_path=DEFAULT_PROTOCOL_PATH,
               freeze_path=DEFAULT_FREEZE_PATH, synthetic=False,
               elapsed_prev_s=0.0, est_per_config_s=EST_PER_CONFIG_S,
               wall_cap_s=None, module_dir=None, check_projection=True,
               task_id=TASK_ID) -> dict:
    slug = str(kernel_slug or "").strip()
    if not slug:
        raise E.EvalError("kernel_slug_required", {})
    cfg = dinov2_shard_config(elapsed_prev_s=elapsed_prev_s,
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
    for rel in K.PAYLOAD_FILES:
        scan_paths.append((Path(module_dir) if module_dir else _HERE) / rel)
    scan = K.token_shape_scan_paths(scan_paths)
    cfg = dinov2_shard_config(elapsed_prev_s=elapsed_prev_s)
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
        "banner_stamp_in_main": bool(BANNER in text and STAMP in text),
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
        "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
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
# Pull verification, reference check, finalize
# --------------------------------------------------------------------------- #
def _manifest_paths(root) -> list:
    cands = [Path(root) / "out" / "manifest.json", Path(root) / "manifest.json"]
    return [p for p in cands if p.is_file()]


def _out_json_dir(root) -> Path:
    return Path(root) / "out" if (Path(root) / "out").is_dir() else Path(root)


def verify_pulled(pulled_root, expected_ids=None) -> dict:
    """Allowlist + manifest sha256 + aggregate guard over every pulled file."""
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
        for k in ("manifest_banner_stamp", "manifest_task",
                  "manifest_backbone", "manifest_n_configs",
                  "manifest_all_complete", "manifest_failed_empty",
                  "manifest_no_deadline_miss", "manifest_wall_not_over_cap",
                  "manifest_aggregate_only"):
            if not checks[k]:
                problems.append("check failed: " + k)
        entries = {}
        for e in manifest.get("configs", []):
            if isinstance(e, dict) and e.get("config_id"):
                entries[str(e["config_id"])] = e
        checks["manifest_entries_count"] = len(entries) == len(expected_ids)
        if not checks["manifest_entries_count"]:
            problems.append("manifest entries=%d" % len(entries))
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
              and entries.get(cid) is not None)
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
        files["out/" + cid + ".json"] = {
            "bytes": size, "sha256": raw_sha, "manifest_sha256": want_sha,
            "sha_matches_manifest": ok_sha, "status": obj.get("status")}
    checks["all_22_configs_ok"] = bool(
        all_configs_ok and len(expected_ids) == len(EXPECTED_CONFIG_IDS))

    # unexpected extra JSONs in out/
    expected_names = {cid + ".json" for cid in expected_ids}
    expected_names.add("manifest.json")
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
            "manifest_entries_count", "events_present",
            "events_sha_matches_manifest",
            "events_bytes_matches_manifest", "events_aggregate_only",
            "all_22_configs_ok", "no_extra_json"))
    return {
        "ok": bool(ok), "checks": checks, "problems": problems,
        "files": files, "pulled_root": str(root),
        "expected_config_ids": list(expected_ids),
        "n_expected_configs": len(expected_ids),
    }


def reference_check(config_obj, *, protocol_sha256_now=None,
                    tolerance=AUROC_TOL) -> dict:
    """Acceptance gate on dinov2__b3-fold__max (t7 reference)."""
    differences = []
    obj = config_obj if isinstance(config_obj, dict) else {}
    seq_checks = {
        "status_ok": obj.get("status") == "OK",
        "config_id_exact": obj.get("config_id") == PRIMARY_CONFIG_ID,
        "backbone_exact": obj.get("backbone") == BACKBONE_NAME,
        "salt_exact": obj.get("salt") == PRIMARY_SALT,
        "pooling_exact": obj.get("pooling") == PRIMARY_POOLING,
        "feature_dim_exact": int(obj.get("feature_dim", -1)) == FEATURE_DIM,
        "features_sha256_exact":
            obj.get("features_sha256") == FEATURE_SHA256,
        "metadata_sha256_exact":
            obj.get("metadata_sha256") == METADATA_SHA256,
        "protocol_equals_freeze":
            obj.get("protocol_sha256") is not None
            and obj.get("protocol_sha256") == obj.get("freeze_sha256"),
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

    arms = obj.get("arms", {}) or {}
    auroc_out = {}
    for arm, ref in REFERENCE_AUROC.items():
        observed = (arms.get(arm, {}) or {}).get("auroc")
        diff = (abs(float(observed) - float(ref))
                if isinstance(observed, (int, float)) else None)
        good = bool(diff is not None and diff <= float(tolerance))
        auroc_out[arm] = {
            "observed": observed, "reference": float(ref),
            "abs_diff": diff, "tolerance": float(tolerance), "ok": good,
        }
        if not good:
            differences.append("auroc.%s diff=%s" % (arm, diff))
    counts_ok = all(v["ok"] for arm in counts_out.values()
                    for v in arm.values())
    auroc_ok = all(v["ok"] for v in auroc_out.values())
    ok = (all(seq_checks.values()) and counts_ok and auroc_ok
          and not differences)
    return {
        "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
        "config_id": PRIMARY_CONFIG_ID,
        "ok": bool(ok),
        "arm_counts_exact": bool(counts_ok),
        "auroc_within_tolerance": bool(auroc_ok),
        "tolerance": float(tolerance),
        "sequential_checks": seq_checks,
        "arm_counts": counts_out,
        "auroc": auroc_out,
        "differences": differences,
        "n_boot": obj.get("n_boot"), "seed": obj.get("seed"),
        "alpha": obj.get("alpha"),
        "protocol_sha256": obj.get("protocol_sha256"),
        "freeze_sha256": obj.get("freeze_sha256"),
    }


def finalize_shard(pulled_root, out_dir, *, kernel_slug, kernel_version,
                   protocol_path=DEFAULT_PROTOCOL_PATH,
                   freeze_path=DEFAULT_FREEZE_PATH,
                   expected_ids=None, task_id=TASK_ID) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verify = verify_pulled(pulled_root, expected_ids=expected_ids)
    record = {
        "banner": BANNER, "stamp": STAMP, "task": str(task_id),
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
    current_protocol_sha = None
    freeze_info = None
    try:
        freeze_info = E.verify_freeze(freeze_path=freeze_path,
                                      protocol_path=protocol_path)
        current_protocol_sha = freeze_info["protocol_sha256"]
    except E.EvalError as exc:
        record["problems"].append("freeze_now: %s" % exc.code)
    final_primary = out_dir / (PRIMARY_CONFIG_ID + ".json")
    if final_primary.is_file():
        ref = reference_check(
            json.loads(final_primary.read_text(encoding="utf-8")),
            protocol_sha256_now=current_protocol_sha)
    else:
        ref = reference_check({}, protocol_sha256_now=current_protocol_sha)
        ref["differences"].append("primary config json missing in out/")
        ref["ok"] = False
    ref["checked_utc"] = _utc()
    ref["freeze_now"] = freeze_info
    ref["reference_t7_path"] = REFERENCE_T7_PATH
    t7p = Path(REFERENCE_T7_PATH)
    if t7p.is_file():
        ref["t7_reference_sha256"] = E.sha256_file(t7p)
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
                freeze_path=args.freeze_path)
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
