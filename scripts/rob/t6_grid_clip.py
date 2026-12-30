#!/usr/bin/env python3
"""t6_grid_clip.py -- Paper 0 robustness grid shard: CLIP (22 configs).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Parameterises the p0-rob-t4 grid kernel for backbone `clip`: features are
`embed` (2298 x 768 float32) from the private Kaggle dataset
`p0author/p0-rob-feat-clip`, pinned to the sha256 and byte size
recorded in the p0-rob-t1 manifest. Uses rob_engine.py and
rob_grid_kernel.py read-only. 22 configs = salts `b3-fold`, `p0-split-01`
.. `p0-split-10` x poolings `max`, `mean`.

Real emit / dry-run refuse unless paper0/FREEZE.txt exists and every
recorded 64-hex sha256 equals sha256(paper0/PROTOCOL.md read at run time);
on refusal the CLI exits non-zero and writes no pushable kernel.

Commands (Mac, from medcv/):
    python t6_grid_clip.py --dry-run --out DIR --kernel-slug <slug>
    python t6_grid_clip.py --emit --out DIR --kernel-slug <slug>
    python t6_grid_clip.py --finalize --pulled DIR --out DIR \
        --kernel-slug <slug> --kernel-version N
    python t6_grid_clip.py --verify --out DIR [--verify-out FILE]
    python t6_grid_clip.py --token-scan --paths <paths...> --out FILE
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
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import rob_engine as E  # noqa: E402
import rob_grid_kernel as K  # noqa: E402

BANNER = E.BANNER
STAMP = E.STAMP
TASK_ID = "p0-rob-t6"
FEATURE_DATASET_REF = "p0author/p0-rob-feat-clip"
FEATURE_FILE_NAME = "features_clip.npz"
FEATURE_KEY = "embed"
N_DONE_KEY = "n_done"
FEATURE_DIM = 768
N_IMAGES = E.N_IMAGES
T1_MANIFEST_PATH = "runs/paper0/rob-t1/out/p0r1_manifest.json"
T1_MANIFEST_SHA256 = (
    "b2dddd2737aceefa37046ff27ab98d93f26c32bca8953fae8b1acf41ad039a6a"
)
FEATURE_FILE_GLOBS = [
    "p0-rob-feat-clip/features_clip.npz",
    "*/features_clip.npz",
    "*/*/features_clip.npz",
    "*/*/*/features_clip.npz",
    "*/*/*/*/features_clip.npz",
]
CAP_CPU_S = 2160.0
SESSION_TIMEOUT_S = 2400
MAX_IN_KERNEL_DEADLINE_S = 2400.0
EST_SEC_PER_CONFIG = 70.0
N_CONFIGS = 22


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _is_num(x) -> bool:
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(float(x)))


def _require_manifest(cond, field):
    if not cond:
        raise E.EvalError("t1_manifest_invalid", {"field": field})


def load_t1_pins(manifest_path=T1_MANIFEST_PATH,
                 expected_manifest_sha256=T1_MANIFEST_SHA256) -> dict:
    """Read the p0-rob-t1 manifest and verify its pins (fail closed)."""
    path = Path(manifest_path)
    if not path.is_file():
        raise E.EvalError("t1_manifest_missing", {"present": False})
    raw = path.read_bytes()
    sha = E.sha256_bytes(raw)
    if expected_manifest_sha256 is not None:
        exp = str(expected_manifest_sha256).lower()
        if not K._is_hex64(exp):
            raise E.EvalError("t1_manifest_pin_invalid", {})
        if sha != exp:
            raise E.EvalError("t1_manifest_sha256_mismatch",
                              {"observed": sha})
    try:
        doc = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise E.EvalError("t1_manifest_unreadable", {})
    if not isinstance(doc, dict):
        raise E.EvalError("t1_manifest_invalid", {"field": "root"})

    _require_manifest(doc.get("task") == "p0-rob-t1", "task")
    _require_manifest(doc.get("status") == "COMPLETE", "status")
    _require_manifest(doc.get("banner") == BANNER, "banner")
    _require_manifest(doc.get("stamp") == STAMP, "stamp")
    dataset = doc.get("dataset")
    _require_manifest(isinstance(dataset, dict), "dataset")
    _require_manifest(dataset.get("slug") == FEATURE_DATASET_REF,
                      "dataset.slug")
    _require_manifest(dataset.get("private_metadata") is True,
                      "dataset.private_metadata")
    _require_manifest(dataset.get("verified_private") is True,
                      "dataset.verified_private")
    feature_file = doc.get("feature_file")
    _require_manifest(isinstance(feature_file, dict), "feature_file")
    _require_manifest(feature_file.get("name") == FEATURE_FILE_NAME,
                      "feature_file.name")
    f_bytes = feature_file.get("bytes")
    _require_manifest(isinstance(f_bytes, int) and not isinstance(f_bytes, bool)
                      and f_bytes > 0, "feature_file.bytes")
    f_sha = feature_file.get("sha256")
    _require_manifest(isinstance(f_sha, str) and K._is_hex64(f_sha.lower()),
                      "feature_file.sha256")
    _require_manifest(int(doc.get("dim", -1)) == FEATURE_DIM, "dim")
    _require_manifest(list(doc.get("embed_shape", [])) == [N_IMAGES,
                                                           FEATURE_DIM],
                      "embed_shape")
    _require_manifest(int(doc.get("n_images", -1)) == N_IMAGES, "n_images")
    _require_manifest(int(doc.get("n_done", -1)) == N_IMAGES, "n_done")
    _require_manifest(int(doc.get("n_failed", -1)) == 0, "n_failed")
    members = doc.get("feature_npz_members")
    _require_manifest(isinstance(members, list), "feature_npz_members")
    _require_manifest(FEATURE_KEY in members, "feature_npz_members.embed")
    _require_manifest(N_DONE_KEY in members, "feature_npz_members.n_done")
    _require_manifest(doc.get("feature_reload_ok") is True,
                      "feature_reload_ok")
    _require_manifest(doc.get("finite") is True, "finite")
    model_id = doc.get("model_id")
    _require_manifest(isinstance(model_id, str) and bool(model_id.strip()),
                      "model_id")
    hf_rev = doc.get("hf_revision")
    _require_manifest(isinstance(hf_rev, str) and len(hf_rev) >= 12,
                      "hf_revision")
    weight_sha = doc.get("weight_sha256")
    _require_manifest(isinstance(weight_sha, str)
                      and K._is_hex64(weight_sha.lower()), "weight_sha256")
    return {
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha,
        "dataset_ref": FEATURE_DATASET_REF,
        "dataset_version": dataset.get("version"),
        "feature_file_name": FEATURE_FILE_NAME,
        "file_bytes": int(f_bytes),
        "file_sha256": f_sha.lower(),
        "dim": FEATURE_DIM,
        "n_images": N_IMAGES,
        "n_done": N_IMAGES,
        "n_failed": 0,
        "feature_key": FEATURE_KEY,
        "n_done_key": N_DONE_KEY,
        "model_id": model_id,
        "hf_revision_prefix": hf_rev[:12],
        "weight_sha256": weight_sha.lower(),
        "model_licence": doc.get("model_licence"),
    }


def clip_backbone_config(manifest_path=T1_MANIFEST_PATH,
                         expected_manifest_sha256=T1_MANIFEST_SHA256,
                         remaining_cap_s=CAP_CPU_S,
                         wall_cap_s=None,
                         session_timeout_s=SESSION_TIMEOUT_S) -> dict:
    """Backbone config for the CLIP shard, pinned to the t1 manifest."""
    pins = load_t1_pins(manifest_path, expected_manifest_sha256)
    rem = float(remaining_cap_s)
    if rem <= 0:
        raise E.EvalError("cap_exhausted", {"remaining_cap_s": rem})
    timeout = int(session_timeout_s)
    if timeout < 1 or timeout > K.MAX_SESSION_TIMEOUT_S:
        raise E.EvalError("backbone_config_invalid",
                          {"field": "session_timeout_seconds"})
    hard = min(float(MAX_IN_KERNEL_DEADLINE_S), rem)
    wall = float(wall_cap_s) if wall_cap_s is not None else hard
    if wall <= 0 or wall > float(timeout):
        raise E.EvalError("backbone_config_invalid",
                          {"field": "wall_cap_s",
                           "reason": "must be > 0 and <= session_timeout"})
    cfg = {
        "name": "clip",
        "dim": int(pins["dim"]),
        "feature_key": FEATURE_KEY,
        "feature_file_glob": list(FEATURE_FILE_GLOBS),
        "dataset_sources": [K.MIRROR_DATASET_REF, FEATURE_DATASET_REF],
        "kernel_sources": [],
        "file_bytes": int(pins["file_bytes"]),
        "file_sha256": pins["file_sha256"],
        "array_sha256": None,
        "expected_shape": [int(N_IMAGES), int(pins["dim"])],
        "n_done_key": N_DONE_KEY,
        "session_timeout_seconds": timeout,
        "wall_cap_s": float(wall),
        "n_boot": int(E.N_BOOT),
        "seed": int(E.BOOT_SEED),
        "alpha": float(E.ALPHA),
        "salts": list(E.SALTS),
        "poolings": list(E.POOLINGS),
        "remaining_cap_s": rem,
        "compute_cap_cpu_s": float(CAP_CPU_S),
        "feature_provenance": {
            "dataset_ref": pins["dataset_ref"],
            "dataset_version": pins["dataset_version"],
            "t1_manifest_sha256": pins["manifest_sha256"],
            "model_id": pins["model_id"],
            "hf_revision_prefix": pins["hf_revision_prefix"],
            "weight_sha256": pins["weight_sha256"],
            "n_images": pins["n_images"],
            "n_done": pins["n_done"],
            "n_failed": pins["n_failed"],
        },
    }
    return K.validate_backbone_config(cfg)


def expected_config_ids(cfg) -> list:
    return [c["config_id"] for c in K.enumerate_grid_configs(cfg)]


def projection_check(n_configs=N_CONFIGS,
                     est_sec_per_config=EST_SEC_PER_CONFIG,
                     remaining_cap_s=CAP_CPU_S) -> dict:
    n = int(n_configs)
    est = float(est_sec_per_config)
    cap = float(remaining_cap_s)
    if n < 1 or est <= 0 or cap <= 0:
        raise E.EvalError("projection_invalid",
                          {"n_configs": n, "est_sec_per_config": est,
                           "remaining_cap_s": cap})
    proj = n * est
    return {
        "n_configs": n,
        "est_sec_per_config": est,
        "projected_s": float(round(proj, 3)),
        "remaining_cap_s": cap,
        "headroom_s": float(round(cap - proj, 3)),
        "within_cap": bool(proj <= cap),
    }


def emit_kernel(out_dir, *, backbone_cfg=None, kernel_slug,
                protocol_path="paper0/PROTOCOL.md",
                freeze_path="paper0/FREEZE.txt", synthetic=False,
                module_dir=None) -> dict:
    """Emit main.py + kernel-metadata.json for the CLIP shard."""
    cfg = K.validate_backbone_config(backbone_cfg or clip_backbone_config())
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
        task_id=TASK_ID)
    text = (K.KERNEL_TEMPLATE
            .replace("__BANNER__", repr(BANNER))
            .replace("__STAMP__", repr(STAMP))
            .replace("__EMBED__", repr(json.dumps(embed, sort_keys=True))))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    main_path = out_dir / "main.py"
    tmp = str(main_path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, str(main_path))
    meta = K.kernel_metadata(kernel_slug, cfg)
    meta_path = out_dir / "kernel-metadata.json"
    K._write_json_atomic(meta_path, meta)
    return {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "dir": str(out_dir),
        "kernel_slug": str(kernel_slug),
        "main_sha256": E.sha256_file(main_path),
        "metadata_sha256": E.sha256_file(meta_path),
        "payload_pins": {rel: {"sha256": m["sha256"], "bytes": m["bytes"]}
                         for rel, m in embed["payload"].items()},
        "metadata": meta,
        "backbone_pins": {
            "name": cfg["name"],
            "dim": int(cfg["dim"]),
            "feature_key": cfg["feature_key"],
            "feature_file_glob": list(cfg["feature_file_glob"]),
            "dataset_sources": list(cfg["dataset_sources"]),
            "kernel_sources": list(cfg["kernel_sources"]),
            "file_bytes": cfg.get("file_bytes"),
            "file_sha256": cfg.get("file_sha256"),
            "expected_shape": cfg.get("expected_shape"),
            "n_done_key": cfg.get("n_done_key"),
            "wall_cap_s": float(cfg["wall_cap_s"]),
            "session_timeout_seconds": int(cfg["session_timeout_seconds"]),
            "n_boot": int(cfg["n_boot"]),
            "seed": int(cfg["seed"]),
            "alpha": float(cfg["alpha"]),
            "remaining_cap_s": cfg.get("remaining_cap_s"),
            "feature_provenance": cfg.get("feature_provenance"),
        },
        "embed_pins": {
            "protocol_sha256": embed["protocol_sha256"],
            "freeze_sha256": embed["freeze_sha256"],
            "freeze_verified": embed["freeze_verified"],
            "synthetic": embed["synthetic"],
            "enforce_pins": embed["enforce_pins"],
            "metadata_pins": embed["metadata_pins"],
            "wall_cap_s": embed["wall_cap_s"],
            "n_configs": embed["n_configs"],
            "task": embed["task"],
        },
        "freeze": freeze_info,
        "config_ids": expected_config_ids(cfg),
    }


def embed_roundtrip_check(rec: dict) -> dict:
    main_path = Path(rec["dir"]) / "main.py"
    text = main_path.read_text(encoding="utf-8")
    m = re.search(r"^EMBED = json\.loads\((.*)\)$", text, flags=re.M)
    if not m:
        return {"ok": False, "reason": "embed_not_found"}
    embed = json.loads(ast.literal_eval(m.group(1)))
    bb = embed.get("backbone") or {}
    bp = rec.get("backbone_pins") or {}
    ok = bool(
        embed.get("task") == TASK_ID
        and bb.get("name") == "clip"
        and bb.get("feature_key") == FEATURE_KEY
        and bb.get("file_sha256") == bp.get("file_sha256")
        and bb.get("file_bytes") == bp.get("file_bytes")
        and bb.get("dataset_sources") == bp.get("dataset_sources")
        and FEATURE_DATASET_REF in (bb.get("dataset_sources") or [])
        and K.MIRROR_DATASET_REF in (bb.get("dataset_sources") or [])
        and bb.get("kernel_sources") == []
        and embed.get("protocol_sha256") == embed.get("freeze_sha256")
    )
    return {
        "ok": ok,
        "task": embed.get("task"),
        "backbone_name": bb.get("name"),
        "feature_key": bb.get("feature_key"),
        "file_sha256": bb.get("file_sha256"),
        "file_bytes": bb.get("file_bytes"),
        "dataset_sources": bb.get("dataset_sources"),
        "kernel_sources": bb.get("kernel_sources"),
        "wall_cap_s": embed.get("wall_cap_s"),
        "synthetic": embed.get("synthetic"),
        "freeze_verified": embed.get("freeze_verified"),
        "n_configs": embed.get("n_configs"),
    }


def dry_run(out_root, *, backbone_cfg=None, kernel_slug,
            protocol_path="paper0/PROTOCOL.md",
            freeze_path="paper0/FREEZE.txt", synthetic=False,
            module_dir=None) -> dict:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    kdir = out_root / "kernel"
    cfg = K.validate_backbone_config(backbone_cfg or clip_backbone_config())
    rec = emit_kernel(kdir, backbone_cfg=cfg, kernel_slug=kernel_slug,
                      protocol_path=protocol_path, freeze_path=freeze_path,
                      synthetic=synthetic, module_dir=module_dir)
    import py_compile
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        py_compile.compile(str(kdir / "main.py"),
                           cfile=os.path.join(td, "main.pyc"), doraise=True)
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    rt = K.payload_roundtrip_check(rec, module_dir=module_dir)
    er = embed_roundtrip_check(rec)
    scan = K.token_shape_scan_paths([kdir, Path(__file__).resolve()])
    bp = rec["backbone_pins"]
    proj = projection_check(N_CONFIGS, EST_SEC_PER_CONFIG,
                            float(cfg.get("remaining_cap_s", CAP_CPU_S)))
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
        "dataset_sources_include_mirror":
            K.MIRROR_DATASET_REF in (meta.get("dataset_sources") or []),
        "dataset_sources_include_feature_dataset":
            FEATURE_DATASET_REF in (meta.get("dataset_sources") or []),
        "feature_sha_pin_present": bool(
            isinstance(bp.get("file_sha256"), str)
            and K._is_hex64(bp["file_sha256"].lower())
            and isinstance(bp.get("file_bytes"), int)
            and bp["file_bytes"] > 0),
        "feature_key": bp.get("feature_key"),
        "feature_dim": bp.get("dim"),
        "n_configs": rec["config_ids"],
        "task": TASK_ID,
        "embed_roundtrip": er,
        "projection": proj,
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
          and checks["id"] == K.USER + "/" + str(kernel_slug)
          and checks["title"] == str(kernel_slug)
          and checks["dataset_sources"] == cfg["dataset_sources"]
          and checks["kernel_sources"] == cfg["kernel_sources"]
          and checks["competition_sources"] == []
          and checks["dataset_sources_include_mirror"]
          and checks["dataset_sources_include_feature_dataset"]
          and checks["feature_sha_pin_present"]
          and checks["feature_key"] == FEATURE_KEY
          and int(checks["feature_dim"] or 0) == FEATURE_DIM
          and len(checks["n_configs"]) == N_CONFIGS
          and checks["n_configs"][0] == "clip__b3-fold__max"
          and checks["n_configs"][-1] == "clip__p0-split-10__mean"
          and er.get("ok")
          and proj.get("within_cap")
          and rec["embed_pins"]["task"] == TASK_ID
          and rt.get("ok") and scan.get("credential_hits") == 0)
    checks["ok"] = bool(ok)
    record = {
        "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
        "kernel_slug": str(kernel_slug), "dry_run": True,
        "synthetic": bool(synthetic), "kernel": rec, "checks": checks,
        "projection": proj,
        "dry_run_utc": _utc(),
    }
    (out_root / "build_record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def finalize_pull(pulled_root, out_dir, *, kernel_slug, kernel_version,
                  backbone_cfg=None, expected_config_ids=None,
                  protocol_path="paper0/PROTOCOL.md",
                  freeze_path="paper0/FREEZE.txt",
                  require_manifest=True) -> dict:
    """Verify the pulled shard (allowlist, freeze pins, aggregate guard)
    and finalize it into out_dir."""
    cfg = K.validate_backbone_config(backbone_cfg or clip_backbone_config())
    freeze_info = E.verify_freeze(freeze_path=freeze_path,
                                  protocol_path=protocol_path)
    psha = freeze_info["protocol_sha256"]
    root = Path(pulled_root)
    allow = K.check_pull_allowlist(root)
    if not allow["ok"]:
        raise E.EvalError("pull_allowlist_violation",
                          {"problems": allow["problems"][:10]})
    m_cands = [root / "out" / "manifest.json", root / "manifest.json"]
    m_present = [p for p in m_cands if p.is_file()]
    if len(m_present) > 1:
        raise E.EvalError("ambiguous_manifest", {"n_found": len(m_present)})
    if require_manifest and not m_present:
        raise E.EvalError("manifest_missing", {"n_found": 0})
    if m_present:
        pulled_manifest = json.loads(m_present[0].read_text(encoding="utf-8"))
        if not isinstance(pulled_manifest, dict):
            raise E.EvalError("manifest_not_dict", {})
        probs = E.assert_aggregate_only(pulled_manifest)
        if probs:
            raise E.EvalError("aggregate_guard_failed",
                              {"scope": "manifest", "problems": probs[:5]})
        for k in ("protocol_sha256", "freeze_sha256"):
            if pulled_manifest.get(k) != psha:
                raise E.EvalError("result_freeze_mismatch",
                                  {"scope": "manifest", "field": k})
        if pulled_manifest.get("all_complete") is not True \
                or pulled_manifest.get("failed"):
            raise E.EvalError("manifest_incomplete", {
                "all_complete": pulled_manifest.get("all_complete"),
                "n_failed": len(pulled_manifest.get("failed") or [])})
        if pulled_manifest.get("task") != TASK_ID:
            raise E.EvalError("manifest_task_mismatch", {})
    for ev_rel in ("out/events.jsonl", "events.jsonl"):
        p = root / ev_rel
        if p.is_file():
            for i, line in enumerate(
                    p.read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    raise E.EvalError("events_unreadable", {"line": i})
                probs = E.assert_aggregate_only(ev)
                if probs:
                    raise E.EvalError("aggregate_guard_failed",
                                      {"scope": "events", "line": i,
                                       "problems": probs[:5]})
    out_json_dir = (root / "out" if (root / "out").is_dir() else root)
    skip = {"manifest.json", "kernel_error.json", "finalize_record.json"}
    cfg_files = sorted(f for f in out_json_dir.glob("*.json")
                       if f.name not in skip)
    present_ids = []
    for f in cfg_files:
        obj = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            raise E.EvalError("config_json_not_dict", {"file": f.name})
        cid = f.stem
        if obj.get("config_id") != cid:
            raise E.EvalError("config_id_filename_mismatch",
                              {"config_id": cid})
        for k in ("protocol_sha256", "freeze_sha256"):
            if obj.get(k) != psha:
                raise E.EvalError("result_freeze_mismatch",
                                  {"config_id": cid, "field": k})
        if obj.get("status") != "OK":
            raise E.EvalError("config_not_ok", {"config_id": cid})
        present_ids.append(cid)
    if expected_config_ids is not None:
        exp = set(str(x) for x in expected_config_ids)
        got = set(present_ids)
        if got != exp:
            raise E.EvalError("config_set_mismatch", {
                "n_expected": len(exp), "n_present": len(got),
                "n_missing": len(exp - got), "n_extra": len(got - exp)})
    rec = K.finalize_pull(root, out_dir, kernel_slug=kernel_slug,
                          kernel_version=int(kernel_version), task_id=TASK_ID)
    if rec.get("task") != TASK_ID:
        raise E.EvalError("finalize_task_mismatch", {})
    return rec


def verify_results(out_dir, expected_config_ids, *, backbone_cfg,
                   protocol_sha256, require_finalized=True,
                   metadata_sha256=K.METADATA_SHA256) -> dict:
    """Sanity-check the 22 finalized aggregate config JSONs."""
    cfg = K.validate_backbone_config(backbone_cfg)
    out_dir = Path(out_dir)
    problems = []
    summary = []
    mpath = out_dir / "manifest.json"
    if not mpath.is_file():
        problems.append("manifest_missing")
    else:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        for x in E.assert_aggregate_only(manifest):
            problems.append("manifest:" + x)
        mc = [
            ("backbone", manifest.get("backbone") == cfg["name"]),
            ("dim", int(manifest.get("dim", -1)) == int(cfg["dim"])),
            ("n_configs",
             int(manifest.get("n_configs", -1)) == len(expected_config_ids)),
            ("all_complete", manifest.get("all_complete") is True),
            ("failed", not manifest.get("failed")),
            ("task", manifest.get("task") == TASK_ID),
            ("n_boot", int(manifest.get("n_boot", -1)) == int(cfg["n_boot"])),
            ("seed", int(manifest.get("seed", -1)) == int(cfg["seed"])),
            ("alpha",
             abs(float(manifest.get("alpha", -1)) - float(cfg["alpha"]))
             < 1e-12),
            ("protocol_sha256",
             manifest.get("protocol_sha256") == protocol_sha256),
            ("freeze_sha256",
             manifest.get("freeze_sha256") == protocol_sha256),
            ("metadata_sha256",
             manifest.get("metadata_sha256") == metadata_sha256),
            ("features_sha256",
             manifest.get("features_sha256") == cfg.get("file_sha256")),
            ("banner", manifest.get("banner") == BANNER),
            ("stamp", manifest.get("stamp") == STAMP),
        ]
        if require_finalized:
            mc.append(("kernel_slug", bool(manifest.get("kernel_slug"))))
            mc.append(("kernel_version",
                       isinstance(manifest.get("kernel_version"), int)))
        bad = [n for n, okv in mc if not okv]
        if bad:
            problems.append("manifest: failed checks " + ",".join(bad))
    for cid in expected_config_ids:
        p = out_dir / (cid + ".json")
        if not p.is_file():
            problems.append("missing_config:" + cid)
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            problems.append("unreadable_config:" + cid)
            continue
        if not isinstance(obj, dict):
            problems.append("config_not_dict:" + cid)
            continue
        for x in E.assert_aggregate_only(obj):
            problems.append(cid + ":" + x)
        parts = str(cid).split("__")
        if len(parts) != 3 or parts[0] != cfg["name"] \
                or parts[2] not in E.POOLINGS:
            problems.append("bad_config_id_schema:" + str(cid))
            continue
        checks = [
            ("status", obj.get("status") == "OK"),
            ("config_id", obj.get("config_id") == cid),
            ("backbone", obj.get("backbone") == cfg["name"]),
            ("salt", obj.get("salt") == parts[1]),
            ("pooling", obj.get("pooling") == parts[2]),
            ("task", obj.get("task") == TASK_ID),
            ("banner", obj.get("banner") == BANNER),
            ("stamp", obj.get("stamp") == STAMP),
            ("n_boot", int(obj.get("n_boot", -1)) == int(cfg["n_boot"])),
            ("seed", int(obj.get("seed", -1)) == int(cfg["seed"])),
            ("alpha", abs(float(obj.get("alpha", -1))
                          - float(cfg["alpha"])) < 1e-12),
            ("protocol_sha256",
             obj.get("protocol_sha256") == protocol_sha256),
            ("freeze_sha256", obj.get("freeze_sha256") == protocol_sha256),
            ("metadata_sha256",
             obj.get("metadata_sha256") == metadata_sha256),
            ("features_sha256",
             obj.get("features_sha256") == cfg.get("file_sha256")),
            ("feature_dim",
             int(obj.get("feature_dim", -1)) == int(cfg["dim"])),
            ("n_valid_boot",
             int(obj.get("n_valid_boot", -1)) == int(cfg["n_boot"])),
            ("n_valid_boot_panel",
             int(obj.get("n_valid_boot_panel", -1)) == int(cfg["n_boot"])),
            ("arm_counts", obj.get("arm_counts") == E.EXPECTED_ARM_COUNTS),
        ]
        if require_finalized:
            checks.append(("kernel_slug", bool(obj.get("kernel_slug"))))
            checks.append(("kernel_version",
                           isinstance(obj.get("kernel_version"), int)))
        arms = obj.get("arms") if isinstance(obj.get("arms"), dict) else {}
        for arm in ("A", "B", "C", "A_restricted"):
            a = arms.get(arm)
            if not isinstance(a, dict):
                checks.append(("arm_" + arm, False))
                continue
            prev = a.get("prevalence")
            checks.extend([
                ("arm_%s_auroc" % arm, _is_num(a.get("auroc"))),
                ("arm_%s_prevalence" % arm,
                 _is_num(prev) and 0.0 <= float(prev) <= 1.0),
                ("arm_%s_edge_lambda_warnings" % arm,
                 isinstance(a.get("edge_lambda_warnings"), int)),
                ("arm_%s_n_valid_boot" % arm,
                 int(a.get("n_valid_boot", -1)) == int(cfg["n_boot"])),
                ("arm_%s_lambda_by_fold" % arm,
                 isinstance(a.get("lambda_by_fold"), list)
                 and len(a["lambda_by_fold"]) == E.N_FOLDS),
            ])
        pds = obj.get("primary_delta_select")
        if not isinstance(pds, dict):
            checks.append(("primary_delta_select", False))
            pds = {}
        else:
            checks.append(("primary_point", _is_num(pds.get("point"))))
            checks.append(("primary_n_valid_boot",
                           int(pds.get("n_valid_boot", -1))
                           == int(cfg["n_boot"])))
        sd = obj.get("secondary_deltas")
        if not isinstance(sd, dict):
            checks.append(("secondary_deltas", False))
            sd = {}
        else:
            for dk in ("delta_images", "delta_train"):
                dd = sd.get(dk) if isinstance(sd.get(dk), dict) else {}
                checks.append(("secondary_" + dk, _is_num(dd.get("point"))
                               and int(dd.get("n_valid_boot", -1))
                               == int(cfg["n_boot"])))
            dc = sd.get("decomposition") \
                if isinstance(sd.get("decomposition"), dict) else {}
            checks.append(("decomposition", bool(dc.get("within_tolerance"))))
        bad = [n for n, okv in checks if not okv]
        if bad:
            problems.append(cid + ": failed checks " + ",".join(bad[:8]))
        else:
            summary.append({
                "config_id": cid, "salt": parts[1], "pooling": parts[2],
                "auroc_A": float(arms["A"]["auroc"]),
                "auroc_B": float(arms["B"]["auroc"]),
                "auroc_C": float(arms["C"]["auroc"]),
                "auroc_A_restricted":
                    float(arms["A_restricted"]["auroc"]),
                "delta_select_point": float(pds["point"]),
                "delta_select_ci": pds.get("ci"),
                "n_valid_boot": int(pds["n_valid_boot"]),
                "edge_lambda_warnings_A":
                    int(arms["A"]["edge_lambda_warnings"]),
                "edge_lambda_warnings_C":
                    int(arms["C"]["edge_lambda_warnings"]),
                "kernel_slug": obj.get("kernel_slug"),
                "kernel_version": obj.get("kernel_version"),
            })
    return {
        "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
        "out_dir": str(out_dir), "n_expected": len(expected_config_ids),
        "n_checked": len(summary), "ok": len(problems) == 0,
        "problems": problems[:50], "configs": summary,
        "verify_utc": _utc(),
    }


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
    ap.add_argument("--protocol-path", default="paper0/PROTOCOL.md")
    ap.add_argument("--freeze-path", default="paper0/FREEZE.txt")
    ap.add_argument("--t1-manifest", default=T1_MANIFEST_PATH)
    ap.add_argument("--t1-manifest-sha256", default=T1_MANIFEST_SHA256)
    ap.add_argument("--remaining-cap-s", type=float, default=CAP_CPU_S)
    ap.add_argument("--wall-cap-s", type=float, default=None)
    ap.add_argument("--est-sec-per-config", type=float,
                    default=EST_SEC_PER_CONFIG)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--paths", nargs="*", default=[])
    ap.add_argument("--verify-out", default=None)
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
            scan["scanned_utc"] = _utc()
            sha = None
            if args.out:
                sha = K._write_json_atomic(args.out, scan)
            print(json.dumps({"ok": scan["credential_hits"] == 0,
                              "out": args.out, "sha256": sha,
                              "credential_hits": scan["credential_hits"],
                              "files_scanned": scan["files_scanned"]},
                             sort_keys=True))
            return 0 if scan["credential_hits"] == 0 else 1
        if args.emit or args.dry_run:
            if not args.kernel_slug:
                print(json.dumps({"ok": False, "error":
                                  "kernel_slug_required"}, sort_keys=True))
                return 2
            cfg = clip_backbone_config(
                manifest_path=args.t1_manifest,
                expected_manifest_sha256=args.t1_manifest_sha256,
                remaining_cap_s=args.remaining_cap_s,
                wall_cap_s=args.wall_cap_s)
            proj = projection_check(N_CONFIGS, args.est_sec_per_config,
                                    args.remaining_cap_s)
            if not proj["within_cap"]:
                print(json.dumps({"ok": False, "task": TASK_ID,
                                  "code": "projection_exceeds_cap",
                                  "projection": proj}, sort_keys=True))
                return 4
            if args.dry_run:
                rec = dry_run(args.out or ".", backbone_cfg=cfg,
                              kernel_slug=args.kernel_slug,
                              protocol_path=args.protocol_path,
                              freeze_path=args.freeze_path,
                              synthetic=bool(args.synthetic))
                print(json.dumps({
                    "ok": rec["checks"]["ok"],
                    "task": TASK_ID,
                    "main_sha256": rec["kernel"]["main_sha256"],
                    "payload_roundtrip":
                        rec["checks"]["payload_roundtrip"]["ok"],
                    "embed_roundtrip":
                        rec["checks"]["embed_roundtrip"]["ok"],
                    "feature_sha_pin_present":
                        rec["checks"]["feature_sha_pin_present"],
                    "dataset_sources_include_feature_dataset":
                        rec["checks"]
                        ["dataset_sources_include_feature_dataset"],
                    "credential_hits":
                        rec["checks"]["token_scan"]["credential_hits"],
                    "n_configs": len(rec["checks"]["n_configs"]),
                    "synthetic": rec["synthetic"],
                    "projection": rec["projection"],
                    "metadata": rec["kernel"]["metadata"]}, sort_keys=True))
                return 0 if rec["checks"]["ok"] else 1
            rec = emit_kernel(args.out, backbone_cfg=cfg,
                              kernel_slug=args.kernel_slug,
                              protocol_path=args.protocol_path,
                              freeze_path=args.freeze_path,
                              synthetic=bool(args.synthetic))
            print(json.dumps({"ok": True, "task": TASK_ID,
                              "dir": rec["dir"],
                              "kernel_slug": rec["kernel_slug"],
                              "main_sha256": rec["main_sha256"],
                              "payload_pins": rec["payload_pins"],
                              "embed_pins": rec["embed_pins"],
                              "backbone_pins": rec["backbone_pins"],
                              "n_configs": len(rec["config_ids"]),
                              "projection": proj}, sort_keys=True))
            return 0
        if args.finalize:
            if not (args.pulled and args.out and args.kernel_slug
                    and args.kernel_version is not None):
                print(json.dumps({"ok": False, "error":
                                  "finalize_requires_pulled_out_slug_version"},
                                 sort_keys=True))
                return 2
            cfg = clip_backbone_config(
                manifest_path=args.t1_manifest,
                expected_manifest_sha256=args.t1_manifest_sha256,
                remaining_cap_s=args.remaining_cap_s,
                wall_cap_s=args.wall_cap_s)
            rec = finalize_pull(
                args.pulled, args.out, kernel_slug=args.kernel_slug,
                kernel_version=int(args.kernel_version),
                backbone_cfg=cfg,
                expected_config_ids=expected_config_ids(cfg),
                protocol_path=args.protocol_path,
                freeze_path=args.freeze_path)
            print(json.dumps({"ok": True, "task": TASK_ID,
                              "out": str(args.out),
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
        if args.verify:
            if not args.out:
                print(json.dumps({"ok": False, "error": "out_required"},
                                 sort_keys=True))
                return 2
            cfg = clip_backbone_config(
                manifest_path=args.t1_manifest,
                expected_manifest_sha256=args.t1_manifest_sha256,
                remaining_cap_s=args.remaining_cap_s,
                wall_cap_s=args.wall_cap_s)
            freeze_info = E.verify_freeze(freeze_path=args.freeze_path,
                                          protocol_path=args.protocol_path)
            res = verify_results(
                args.out, expected_config_ids(cfg), backbone_cfg=cfg,
                protocol_sha256=freeze_info["protocol_sha256"])
            if args.verify_out:
                res["verify_out_sha256"] = K._write_json_atomic(
                    args.verify_out, res)
            print(json.dumps({"ok": res["ok"], "task": TASK_ID,
                              "n_expected": res["n_expected"],
                              "n_checked": res["n_checked"],
                              "problems": res["problems"][:10],
                              "verify_out": args.verify_out}, sort_keys=True))
            return 0 if res["ok"] else 1
    except E.EvalError as exc:
        blocked = exc.code.startswith("freeze")
        print(json.dumps({"ok": False, "task": TASK_ID,
                          "blocked_freeze": bool(blocked),
                          "code": exc.code, "detail": exc.detail},
                         sort_keys=True, default=str))
        return 3 if blocked else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
