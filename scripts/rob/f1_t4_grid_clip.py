#!/usr/bin/env python3
"""f1_t4_grid_clip.py -- Paper 0 fix1 robustness grid shard: CLIP (22 configs).

Banner: Paper 0, frozen protocol v1.0; pre-specified analysis
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Parameterises the fixed grid kernel (fix (a)-(d): 90th-percentile threshold,
protocol bootstrap, mechanism outputs + identity assertion, label-free
per-config per-patient score files) for backbone `clip`: features are
`embed` (2298 x 768 float32) from the private Kaggle dataset
`p0author/p0-rob-feat-clip` v1, file `features_clip.npz`, pinned to
sha256 2b21d9ba...f934 and 7,070,290 bytes. Uses rob_engine.py and
rob_grid_kernel.py read-only; refuses to run unless the live sha256 of both
files equals the post-change pins recorded in
`runs/paper0/fix1-t2/change_record.json`. 22 configs = salts `b3-fold`,
`p0-split-01` .. `p0-split-10` x poolings `max`, `mean`.

Real emit / dry-run / finalize / verify refuse unless paper0/FREEZE.txt exists
and every recorded 64-hex sha256 equals sha256(paper0/PROTOCOL.md read at run
time); on refusal the CLI exits non-zero and writes no pushable kernel.

Commands (Mac, from medcv/):
    python f1_t4_grid_clip.py --dry-run --out DIR --kernel-slug <slug>
    python f1_t4_grid_clip.py --emit --out DIR --kernel-slug <slug>
    python f1_t4_grid_clip.py --finalize --pulled DIR --out DIR \
        --kernel-slug <slug> --kernel-version N [--scores-dir DIR]
    python f1_t4_grid_clip.py --verify --out DIR [--verify-out FILE]
    python f1_t4_grid_clip.py --reference-check --out DIR [--reference-dir DIR]
    python f1_t4_grid_clip.py --token-scan --paths <paths...> --out FILE
"""
from __future__ import annotations

import hashlib
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from pathlib import Path

_HERE = Path(__file__).resolve().parent


class EnginePinError(RuntimeError):
    """Live shared-engine files differ from the pinned post-change hashes."""

    def __init__(self, code: str, detail=None):
        self.code = str(code)
        self.detail = detail
        super().__init__("%s: %s" % (self.code, detail))


ENGINE_PINS = {
    "rob_engine.py": (
        "ba69d8cdf5546273aa178cb8ce983d8e3d2afc24d2f5f4f00d8aecb24c9409de"
    ),
    "rob_grid_kernel.py": (
        "1a98836dd4452d3aff3463d5d08980a5a1a60a9e7e0014ff1e67ee393330aba2"
    ),
}
CHANGE_RECORD_PATH = "runs/paper0/fix1-t2/change_record.json"


def _sha256_file_early(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_engine_pins(module_dir=None, pins=None) -> dict:
    """Refuse unless the live shared engine/kernel files match the pins."""
    md = Path(module_dir or _HERE)
    want = dict(ENGINE_PINS if pins is None else pins)
    observed = {}
    problems = []
    for name in sorted(want):
        p = md / name
        if not p.is_file():
            problems.append({"file": name, "reason": "missing"})
            continue
        got = _sha256_file_early(p)
        observed[name] = got
        if got != str(want[name]).lower():
            problems.append({"file": name,
                             "expected": str(want[name]).lower(),
                             "observed": got})
    if problems:
        raise EnginePinError("engine_pin_mismatch", {"problems": problems})
    return observed


# Verify the shared files BEFORE importing them (import read-only, fail closed).
ENGINE_PINS_OBSERVED = verify_engine_pins(_HERE)

import argparse  # noqa: E402
import ast  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import rob_engine as E  # noqa: E402
import rob_grid_kernel as K  # noqa: E402

BANNER = E.BANNER
STAMP = E.STAMP
PAPER0_BANNER = "Paper 0, frozen protocol v1.0; pre-specified analysis"
TASK_ID = "p0-fix1-t4"

FEATURE_DATASET_REF = "p0author/p0-rob-feat-clip"
FEATURE_DATASET_VERSION = 1
FEATURE_FILE_NAME = "features_clip.npz"
FEATURE_FILE_SHA256 = (
    "2b21d9ba31dc6417a46cd3f2ca743a75518271a353dcd0af61c0148a28efd934"
)
FEATURE_FILE_BYTES = 7070290
FEATURE_KEY = "embed"
N_DONE_KEY = "n_done"
FEATURE_DIM = 768
N_IMAGES = 2298
MODEL_ID = "openai/clip-vit-base-patch16"
HF_REVISION_PREFIX = "57c216476eef"
WEIGHT_SHA256 = (
    "ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0"
)
MODEL_LICENCE = "MIT"

# Ticket cap 1.15 CPU-h cumulative (4140 s); estimate 0.80 CPU-h (2880 s);
# per-version in-kernel wall deadline min(2400 s, remaining cap).
CAP_CPU_S = 1.15 * 3600.0
EST_SEC_PER_CONFIG = (0.80 * 3600.0) / 22.0
MAX_IN_KERNEL_DEADLINE_S = 2400.0
SESSION_TIMEOUT_S = 2400
N_CONFIGS = 22
SCORE_ROWS_PER_CONFIG = 3722
ROB_T6_REF_DIR = "runs/paper0/rob-t6/out"
REFERENCE_TOL = 1e-6

EXPECTED_MECHANISM = {
    "n_positives": E.N_POSITIVE_PATIENTS,
    "n_removed_negatives": (E.N_NEGATIVE_PATIENTS
                            - E.N_BIOPSIED_NEGATIVE_PATIENTS),
    "n_retained_negatives": E.N_BIOPSIED_NEGATIVE_PATIENTS,
    "n_total_negatives": E.N_NEGATIVE_PATIENTS,
}


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _is_num(x) -> bool:
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(float(x)))


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def verify_change_record(path=CHANGE_RECORD_PATH, pins=None) -> dict:
    """Check the fix1-t2 change record carries the pinned engine hashes."""
    p = Path(path)
    if not p.is_file():
        raise E.EvalError("change_record_missing", {"present": False})
    raw = p.read_bytes()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise E.EvalError("change_record_unreadable", {})
    if not isinstance(doc, dict):
        raise E.EvalError("change_record_invalid", {"field": "root"})
    post = doc.get("post_change_files")
    if not isinstance(post, dict):
        raise E.EvalError("change_record_invalid",
                          {"field": "post_change_files"})
    want = dict(ENGINE_PINS if pins is None else pins)
    problems = []
    for name in sorted(want):
        entry = post.get(name)
        rec_sha = entry.get("sha256") if isinstance(entry, dict) else None
        if str(rec_sha).lower() != str(want[name]).lower():
            problems.append({"file": name, "record_sha256": rec_sha,
                             "pin": str(want[name]).lower()})
    if problems:
        raise E.EvalError("change_record_pin_mismatch",
                          {"problems": problems})
    return {
        "path": str(path),
        "sha256": E.sha256_bytes(raw),
        "engine_pins": want,
        "ok": True,
    }


# --------------------------------------------------------------------------- #
# Backbone config, 22-config grid, cap/projection gate
# --------------------------------------------------------------------------- #
def clip_backbone_config(*, remaining_cap_s=CAP_CPU_S, wall_cap_s=None,
                         session_timeout_s=SESSION_TIMEOUT_S,
                         feature_sha256=FEATURE_FILE_SHA256,
                         feature_bytes=FEATURE_FILE_BYTES,
                         salts=None, poolings=None, n_boot=None,
                         protocol_boot_n=None, per_config_bootstrap=False,
                         module_dir=None) -> dict:
    """Fixed-kernel backbone config for the CLIP shard (22 configs)."""
    observed = verify_engine_pins(module_dir)
    if observed != ENGINE_PINS:
        raise E.EvalError("engine_pin_mismatch",
                          {"observed": observed, "expected": ENGINE_PINS})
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
    f_sha = str(feature_sha256).lower() if feature_sha256 is not None \
        else FEATURE_FILE_SHA256
    if not K._is_hex64(f_sha):
        raise E.EvalError("backbone_config_invalid",
                          {"field": "feature_sha256"})
    f_bytes = int(feature_bytes)
    if f_bytes <= 0:
        raise E.EvalError("backbone_config_invalid",
                          {"field": "feature_bytes"})
    cfg = K.fix1_backbone_config(
        "clip",
        feature_sha256=f_sha,
        file_bytes=f_bytes,
        file_name=FEATURE_FILE_NAME,
        feature_key=FEATURE_KEY,
        salts=salts,
        poolings=poolings,
        n_boot=(E.N_BOOT if n_boot is None else int(n_boot)),
        protocol_boot_n=(E.PROTOCOL_BOOT_N if protocol_boot_n is None
                         else int(protocol_boot_n)),
        per_config_bootstrap=bool(per_config_bootstrap),
    )
    cfg["n_done_key"] = N_DONE_KEY
    cfg["session_timeout_seconds"] = timeout
    cfg["wall_cap_s"] = float(wall)
    cfg["remaining_cap_s"] = rem
    cfg["compute_cap_cpu_s"] = float(CAP_CPU_S)
    cfg["feature_provenance"] = {
        "dataset_ref": FEATURE_DATASET_REF,
        "dataset_version": FEATURE_DATASET_VERSION,
        "feature_file": FEATURE_FILE_NAME,
        "feature_sha256": f_sha,
        "feature_bytes": f_bytes,
        "model_id": MODEL_ID,
        "hf_revision_prefix": HF_REVISION_PREFIX,
        "weight_sha256": WEIGHT_SHA256,
        "model_licence": MODEL_LICENCE,
        "n_images": N_IMAGES,
        "dim": FEATURE_DIM,
        "row_order": "metadata.csv data-row order",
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


# --------------------------------------------------------------------------- #
# Emitter (Mac)
# --------------------------------------------------------------------------- #
def emit_kernel(out_dir, *, backbone_cfg=None, kernel_slug,
                protocol_path="paper0/PROTOCOL.md",
                freeze_path="paper0/FREEZE.txt", synthetic=False,
                module_dir=None, change_record_info=None) -> dict:
    """Emit main.py + kernel-metadata.json for the CLIP shard."""
    verify_engine_pins(module_dir)
    cfg = K.validate_backbone_config(backbone_cfg or clip_backbone_config(
        module_dir=module_dir))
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
        "protocol_banner": PAPER0_BANNER,
        "task": TASK_ID,
        "dir": str(out_dir),
        "kernel_slug": str(kernel_slug),
        "main_sha256": E.sha256_file(main_path),
        "metadata_sha256": E.sha256_file(meta_path),
        "engine_pins": dict(ENGINE_PINS_OBSERVED),
        "change_record": change_record_info,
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
            "per_config_bootstrap": bool(cfg.get("per_config_bootstrap")),
            "protocol_boot_n": int(cfg.get("protocol_boot_n", 0)),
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


def embed_roundtrip_check(rec: dict, module_dir=None) -> dict:
    main_path = Path(rec["dir"]) / "main.py"
    text = main_path.read_text(encoding="utf-8")
    m = re.search(r"^EMBED = json\.loads\((.*)\)$", text, flags=re.M)
    if not m:
        return {"ok": False, "reason": "embed_not_found"}
    embed = json.loads(ast.literal_eval(m.group(1)))
    bb = embed.get("backbone") or {}
    bp = rec.get("backbone_pins") or {}
    payload_pins = {rel: meta.get("sha256")
                    for rel, meta in (embed.get("payload") or {}).items()}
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
        and bb.get("per_config_bootstrap") is False
        and payload_pins == dict(ENGINE_PINS)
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
        "per_config_bootstrap": bb.get("per_config_bootstrap"),
        "protocol_boot_n": bb.get("protocol_boot_n"),
        "n_boot": bb.get("n_boot"),
        "wall_cap_s": embed.get("wall_cap_s"),
        "synthetic": embed.get("synthetic"),
        "freeze_verified": embed.get("freeze_verified"),
        "n_configs": embed.get("n_configs"),
        "payload_pins": payload_pins,
        "payload_pins_match_engine_pins": payload_pins == dict(ENGINE_PINS),
    }


def dry_run(out_root, *, backbone_cfg=None, kernel_slug,
            protocol_path="paper0/PROTOCOL.md",
            freeze_path="paper0/FREEZE.txt", synthetic=False,
            module_dir=None, change_record_info=None) -> dict:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    kdir = out_root / "kernel"
    cfg = K.validate_backbone_config(backbone_cfg or clip_backbone_config(
        module_dir=module_dir))
    rec = emit_kernel(kdir, backbone_cfg=cfg, kernel_slug=kernel_slug,
                      protocol_path=protocol_path, freeze_path=freeze_path,
                      synthetic=synthetic, module_dir=module_dir,
                      change_record_info=change_record_info)
    import py_compile
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        py_compile.compile(str(kdir / "main.py"),
                           cfile=os.path.join(td, "main.pyc"), doraise=True)
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    rt = K.payload_roundtrip_check(rec, module_dir=module_dir)
    er = embed_roundtrip_check(rec, module_dir=module_dir)
    scan = K.token_shape_scan_paths([kdir, Path(__file__).resolve()])
    bp = rec["backbone_pins"]
    proj = projection_check(N_CONFIGS, EST_SEC_PER_CONFIG,
                            float(cfg.get("remaining_cap_s", CAP_CPU_S)))
    rt_files = rt.get("files", {})
    engine_payload_ok = bool(
        rt.get("ok")
        and rt_files.get("rob_engine.py", {}).get("sha256")
        == ENGINE_PINS["rob_engine.py"]
        and rt_files.get("rob_grid_kernel.py", {}).get("sha256")
        == ENGINE_PINS["rob_grid_kernel.py"])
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
        "per_config_bootstrap": bp.get("per_config_bootstrap"),
        "protocol_boot_n": bp.get("protocol_boot_n"),
        "n_boot": bp.get("n_boot"),
        "seed": bp.get("seed"),
        "wall_cap_s": bp.get("wall_cap_s"),
        "n_configs": rec["config_ids"],
        "task": TASK_ID,
        "engine_pins": dict(ENGINE_PINS_OBSERVED),
        "engine_pins_match": ENGINE_PINS_OBSERVED == ENGINE_PINS,
        "engine_payload_ok": engine_payload_ok,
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
          and checks["per_config_bootstrap"] is False
          and int(checks["protocol_boot_n"] or 0)
          == int(cfg.get("protocol_boot_n", 0))
          and int(checks["n_boot"] or 0) == int(cfg["n_boot"])
          and int(checks["seed"] or -1) == int(cfg["seed"])
          and abs(float(checks["wall_cap_s"] or -1)
                  - float(cfg["wall_cap_s"])) < 1e-9
          and len(checks["n_configs"]) == N_CONFIGS
          and checks["n_configs"][0] == "clip__b3-fold__max"
          and checks["n_configs"][-1] == "clip__p0-split-10__mean"
          and checks["engine_pins_match"]
          and checks["engine_payload_ok"]
          and er.get("ok")
          and proj.get("within_cap")
          and rec["embed_pins"]["task"] == TASK_ID
          and rt.get("ok") and scan.get("credential_hits") == 0)
    checks["ok"] = bool(ok)
    record = {
        "banner": BANNER, "stamp": STAMP,
        "protocol_banner": PAPER0_BANNER,
        "task": TASK_ID,
        "kernel_slug": str(kernel_slug), "dry_run": True,
        "synthetic": bool(synthetic), "kernel": rec, "checks": checks,
        "projection": proj,
        "engine_pins": dict(ENGINE_PINS_OBSERVED),
        "change_record": change_record_info,
        "dry_run_utc": _utc(),
    }
    (out_root / "build_record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


# --------------------------------------------------------------------------- #
# Pull verifier + finalize (Mac)
# --------------------------------------------------------------------------- #
def _config_obj_problems(obj, cid, cfg, psha, metadata_sha256, *,
                         require_finalized=False) -> (list, dict):
    problems = []
    parts = str(cid).split("__")
    if len(parts) != 3 or parts[0] != cfg["name"] \
            or parts[2] not in E.POOLINGS:
        return ["bad_config_id_schema: " + str(cid)], {}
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
        ("per_config_bootstrap", obj.get("per_config_bootstrap") is False),
        ("seed", int(obj.get("seed", -1)) == int(cfg["seed"])),
        ("alpha", abs(float(obj.get("alpha", -1))
                      - float(cfg["alpha"])) < 1e-12),
        ("protocol_sha256", obj.get("protocol_sha256") == psha),
        ("freeze_sha256", obj.get("freeze_sha256") == psha),
        ("metadata_sha256", obj.get("metadata_sha256") == metadata_sha256),
        ("features_sha256", obj.get("features_sha256") == cfg.get("file_sha256")),
        ("feature_dim", int(obj.get("feature_dim", -1)) == int(cfg["dim"])),
        ("n_valid_boot", int(obj.get("n_valid_boot", -1)) == 0),
        ("n_valid_boot_panel", int(obj.get("n_valid_boot_panel", -1)) == 0),
        ("arm_counts", obj.get("arm_counts") == E.EXPECTED_ARM_COUNTS),
    ]
    if require_finalized:
        checks.append(("kernel_slug", bool(obj.get("kernel_slug"))))
        checks.append(("kernel_version",
                       _is_int(obj.get("kernel_version"))))
    arms = obj.get("arms") if isinstance(obj.get("arms"), dict) else {}
    for arm in ("A", "B", "C", "A_restricted"):
        a = arms.get(arm)
        if not isinstance(a, dict):
            checks.append(("arm_" + arm, False))
            continue
        prev = a.get("prevalence")
        sens = a.get("sensitivity_at_spec_0_90")
        cal = a.get("calibration")
        checks.extend([
            ("arm_%s_auroc" % arm, _is_num(a.get("auroc"))),
            ("arm_%s_prevalence" % arm,
             _is_num(prev) and 0.0 <= float(prev) <= 1.0),
            ("arm_%s_edge_lambda_warnings" % arm,
             _is_int(a.get("edge_lambda_warnings"))),
            ("arm_%s_n_valid_boot" % arm,
             int(a.get("n_valid_boot", -1)) == 0),
            ("arm_%s_ci_none" % arm, a.get("ci") is None),
            ("arm_%s_ci_source_superseded" % arm,
             "superseded" in str(a.get("ci_source", ""))),
            ("arm_%s_lambda_by_fold" % arm,
             isinstance(a.get("lambda_by_fold"), list)
             and len(a["lambda_by_fold"]) == E.N_FOLDS),
            ("arm_%s_sensitivity_present" % arm,
             isinstance(sens, dict) and _is_num(sens.get("sensitivity"))
             and _is_num(sens.get("achieved_specificity"))
             and abs(float(sens.get("threshold_percentile", -1)) - 90.0)
             < 1e-9
             and "90th percentile" in str(sens.get("threshold_rule", ""))),
            ("arm_%s_calibration_present" % arm,
             isinstance(cal, dict) and _is_num(cal.get("slope"))
             and _is_num(cal.get("intercept"))),
        ])
    pds = obj.get("primary_delta_select")
    if not isinstance(pds, dict):
        checks.append(("primary_delta_select", False))
        pds = {}
    else:
        checks.extend([
            ("primary_point", _is_num(pds.get("point"))),
            ("primary_ci_none", pds.get("ci") is None),
            ("primary_n_valid_boot",
             int(pds.get("n_valid_boot", -1)) == 0),
            ("primary_superseded",
             pds.get("superseded_not_protocol_ci") is True),
            ("primary_ci_source",
             "protocol_bootstrap" in str(pds.get("protocol_ci_source", ""))),
        ])
    sd = obj.get("secondary_deltas")
    if not isinstance(sd, dict):
        checks.append(("secondary_deltas", False))
        sd = {}
    else:
        for dk in ("delta_images", "delta_train"):
            dd = sd.get(dk) if isinstance(sd.get(dk), dict) else {}
            checks.extend([
                ("secondary_" + dk,
                 _is_num(dd.get("point"))
                 and int(dd.get("n_valid_boot", -1)) == 0
                 and dd.get("ci") is None
                 and dd.get("superseded_not_protocol_ci") is True),
            ])
        dc = sd.get("decomposition") \
            if isinstance(sd.get("decomposition"), dict) else {}
        checks.append(("decomposition", dc.get("within_tolerance") is True))
    mech = obj.get("mechanism")
    if not isinstance(mech, dict):
        checks.append(("mechanism", False))
        mech = {}
    else:
        res = mech.get("identity_residual")
        bd = mech.get("by_negative_diagnosis")
        checks.extend([
            ("mechanism_identity_applicable",
             mech.get("identity_applicable") is True),
            ("mechanism_identity_residual",
             _is_num(res)
             and float(res) <= float(E.MECHANISM_TOL)),
            ("mechanism_auc_removed",
             _is_num(mech.get("auc_pos_vs_removed_neg"))),
            ("mechanism_auc_retained",
             _is_num(mech.get("auc_pos_vs_retained_neg"))),
            ("mechanism_n_positives",
             int(mech.get("n_positives", -1))
             == EXPECTED_MECHANISM["n_positives"]),
            ("mechanism_n_removed",
             int(mech.get("n_removed_negatives", -1))
             == EXPECTED_MECHANISM["n_removed_negatives"]),
            ("mechanism_n_retained",
             int(mech.get("n_retained_negatives", -1))
             == EXPECTED_MECHANISM["n_retained_negatives"]),
            ("mechanism_n_total_neg",
             int(mech.get("n_total_negatives", -1))
             == EXPECTED_MECHANISM["n_total_negatives"]),
            ("mechanism_by_negative_diagnosis",
             isinstance(bd, dict)
             and all(isinstance(bd.get(c), dict) for c in E.BENIGN_CLASSES)),
        ])
    method = obj.get("method") if isinstance(obj.get("method"), dict) else {}
    checks.append(("method_protocol_ci",
                   "protocol_bootstrap" in str(method.get("protocol_ci", ""))))
    bad = [n for n, okv in checks if not okv]
    if bad:
        problems.append(
            str(cid) + ": failed checks " + ",".join(bad[:12]))
    summary = {}
    if not problems:
        a = arms["A"]
        mi = obj.get("mechanism") or {}
        summary = {
            "config_id": cid, "salt": parts[1], "pooling": parts[2],
            "auroc_A": float(arms["A"]["auroc"]),
            "auroc_B": float(arms["B"]["auroc"]),
            "auroc_C": float(arms["C"]["auroc"]),
            "auroc_A_restricted": float(arms["A_restricted"]["auroc"]),
            "delta_select_point": float(pds["point"]),
            "delta_images_point": float(
                (sd.get("delta_images") or {}).get("point", float("nan"))),
            "delta_train_point": float(
                (sd.get("delta_train") or {}).get("point", float("nan"))),
            "sensitivity_A": a["sensitivity_at_spec_0_90"].get("sensitivity"),
            "achieved_specificity_A":
                a["sensitivity_at_spec_0_90"].get("achieved_specificity"),
            "calibration_slope_A": a["calibration"].get("slope"),
            "mechanism_identity_residual": float(
                mi.get("identity_residual", float("nan"))),
            "mechanism_auc_removed": mi.get("auc_pos_vs_removed_neg"),
            "mechanism_auc_retained": mi.get("auc_pos_vs_retained_neg"),
            "edge_lambda_warnings_A": int(a["edge_lambda_warnings"]),
            "edge_lambda_warnings_C":
                int(arms["C"]["edge_lambda_warnings"]),
            "kernel_slug": obj.get("kernel_slug"),
            "kernel_version": obj.get("kernel_version"),
        }
    return problems, summary


def _protocol_bootstrap_problems(obj, *, pooling, cfg) -> list:
    problems = []
    checks = [
        ("banner", obj.get("banner") == BANNER),
        ("stamp", obj.get("stamp") == STAMP),
        ("task", obj.get("task") == TASK_ID),
        ("backbone", obj.get("backbone") == cfg["name"]),
        ("pooling", obj.get("pooling") == pooling),
        ("n_draws",
         int(obj.get("n_draws", -1)) == int(cfg.get("protocol_boot_n", 0))),
        ("seed", int(obj.get("seed", -1)) == int(E.PROTOCOL_BOOT_SEED)),
        ("alpha", abs(float(obj.get("alpha", -1))
                      - float(cfg["alpha"])) < 1e-12),
        ("partition_salts",
         list(obj.get("partition_salts") or [])
         == list(E.PROTOCOL_BOOT_SALTS)),
        ("n_patients_full",
         int(obj.get("n_patients_full", -1)) == E.N_PATIENTS),
        ("n_patients_restricted",
         int(obj.get("n_patients_restricted", -1))
         == E.N_BIOPSIED_PATIENTS),
        ("b3_fold_excluded",
         E.DEFAULT_SALT not in (obj.get("partition_salts") or [])),
    ]
    n_draws = int(obj.get("n_draws", -1))
    est = obj.get("estimands")
    if not isinstance(est, dict):
        checks.append(("estimands", False))
        est = {}
    for e in ("delta_select", "delta_images", "delta_train"):
        d = est.get(e) if isinstance(est.get(e), dict) else {}
        ppp = d.get("per_partition_point")
        ci = d.get("ci")
        checks.extend([
            ("est_%s_point" % e, _is_num(d.get("point"))),
            ("est_%s_ci" % e,
             isinstance(ci, list) and len(ci) == 2
             and _is_num(ci[0]) and _is_num(ci[1])
             and float(ci[0]) <= float(ci[1])),
            ("est_%s_n_used" % e,
             _is_int(d.get("n_used")) and int(d.get("n_used")) > 0),
            ("est_%s_n_dropped" % e,
             _is_int(d.get("n_dropped"))
             and int(d.get("n_dropped")) >= 0),
            ("est_%s_used_plus_dropped" % e,
             _is_int(d.get("n_used")) and _is_int(d.get("n_dropped"))
             and int(d.get("n_used")) + int(d.get("n_dropped"))
             == n_draws),
            ("est_%s_per_partition_point" % e,
             isinstance(ppp, dict)
             and sorted(str(k) for k in ppp)
             == sorted(E.PROTOCOL_BOOT_SALTS)
             and all(_is_num(v) for v in ppp.values())),
        ])
    bad = [n for n, okv in checks if not okv]
    if bad:
        problems.append(
            "protocol_bootstrap__%s: failed checks %s"
            % (pooling, ",".join(bad[:12])))
    return problems


def _manifest_problems(m, cfg, psha, cfg_ids, *,
                       require_finalized=False) -> list:
    checks = [
        ("banner", m.get("banner") == BANNER),
        ("stamp", m.get("stamp") == STAMP),
        ("task", m.get("task") == TASK_ID),
        ("backbone", m.get("backbone") == cfg["name"]),
        ("dim", int(m.get("dim", -1)) == int(cfg["dim"])),
        ("protocol_sha256", m.get("protocol_sha256") == psha),
        ("freeze_sha256", m.get("freeze_sha256") == psha),
        ("metadata_sha256", m.get("metadata_sha256") == K.METADATA_SHA256),
        ("features_sha256", m.get("features_sha256") == cfg.get("file_sha256")),
        ("n_configs", int(m.get("n_configs", -1)) == len(cfg_ids)),
        ("all_complete", m.get("all_complete") is True),
        ("failed_empty", not (m.get("failed") or [])),
        ("n_boot", int(m.get("n_boot", -1)) == int(cfg["n_boot"])),
        ("per_config_bootstrap",
         m.get("per_config_bootstrap") is False),
        ("protocol_boot_n",
         int(m.get("protocol_boot_n", -1))
         == int(cfg.get("protocol_boot_n", 0))),
        ("seed", int(m.get("seed", -1)) == int(cfg["seed"])),
        ("alpha", abs(float(m.get("alpha", -1))
                      - float(cfg["alpha"])) < 1e-12),
        ("payload_sha256_engine_pins",
         m.get("payload_sha256") == dict(ENGINE_PINS)),
        ("events_file", m.get("events_file") == "events.jsonl"),
        ("events_sha256",
         isinstance(m.get("events_sha256"), str)
         and K._is_hex64(str(m.get("events_sha256")).lower())),
        ("events_bytes",
         _is_int(m.get("events_bytes")) and int(m.get("events_bytes")) > 0),
    ]
    if require_finalized:
        checks.append(("kernel_slug", bool(m.get("kernel_slug"))))
        checks.append(("kernel_version",
                       _is_int(m.get("kernel_version"))))
    pb = m.get("protocol_bootstrap")
    if not isinstance(pb, dict):
        checks.append(("protocol_bootstrap", False))
        pb = {}
    for pooling in E.POOLINGS:
        e = pb.get(pooling) if isinstance(pb.get(pooling), dict) else {}
        checks.extend([
            ("protocol_bootstrap_%s_status" % pooling,
             e.get("status") == "ok"),
            ("protocol_bootstrap_%s_file" % pooling,
             e.get("file")
             == "protocol_bootstrap__%s__%s.json" % (cfg["name"], pooling)),
            ("protocol_bootstrap_%s_sha256" % pooling,
             isinstance(e.get("sha256"), str)
             and K._is_hex64(str(e.get("sha256")).lower())),
            ("protocol_bootstrap_%s_bytes" % pooling,
             _is_int(e.get("bytes")) and int(e.get("bytes")) > 0),
            ("protocol_bootstrap_%s_n_draws" % pooling,
             int(e.get("n_draws", -1))
             == int(cfg.get("protocol_boot_n", 0))),
            ("protocol_bootstrap_%s_seed" % pooling,
             int(e.get("seed", -1)) == int(E.PROTOCOL_BOOT_SEED)),
        ])
    entries = m.get("configs") if isinstance(m.get("configs"), list) else []
    checks.append(("configs_count", len(entries) == len(cfg_ids)))
    by_id = {str(e.get("config_id")): e for e in entries
             if isinstance(e, dict)}
    checks.append(("configs_ids",
                   sorted(by_id) == sorted(str(x) for x in cfg_ids)))
    for cid in cfg_ids:
        e = by_id.get(str(cid), {})
        sf = e.get("score_file") if isinstance(e.get("score_file"), dict) \
            else {}
        checks.extend([
            ("entry_%s_status" % cid,
             e.get("status") in ("OK", "SKIP_COMPLETED")),
            ("entry_%s_json_sha" % cid,
             isinstance(e.get("json_sha256"), str)
             and K._is_hex64(str(e.get("json_sha256")).lower())),
            ("entry_%s_score_verified" % cid,
             sf.get("present") is True and sf.get("verified") is True
             and int(sf.get("n_rows", -1)) == SCORE_ROWS_PER_CONFIG
             and isinstance(sf.get("sha256"), str)
             and K._is_hex64(str(sf.get("sha256")).lower())
             and int(sf.get("bytes", 0)) > 0),
        ])
    bad = [n for n, okv in checks if not okv]
    return bad


def _find_pulled_manifest(root):
    m_cands = [root / "out" / "manifest.json", root / "manifest.json"]
    return [p for p in m_cands if p.is_file()]


def _pulled_out_dir(root):
    return root / "out" if (root / "out").is_dir() else root


def _find_score_file(root, cid):
    cands = []
    for sd in (root / "out" / "scores", root / "scores"):
        p = sd / (cid + ".csv.gz")
        if p.is_file():
            cands.append(p)
    return cands


def _find_events_file(root):
    cands = [p for p in (root / "out" / "events.jsonl",
                         root / "events.jsonl") if p.is_file()]
    return cands


def _load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _atomic_copy(src, dst):
    src = Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(dst) + ".tmp"
    with open(src, "rb") as rfh, open(tmp, "wb") as wfh:
        while True:
            chunk = rfh.read(8 << 20)
            if not chunk:
                break
            wfh.write(chunk)
    os.replace(tmp, str(dst))


def finalize_pull(pulled_root, out_dir, *, kernel_slug, kernel_version,
                  backbone_cfg=None, expected_config_ids=None,
                  protocol_path="paper0/PROTOCOL.md",
                  freeze_path="paper0/FREEZE.txt",
                  scores_dir=None, require_manifest=True,
                  change_record_info=None) -> dict:
    """Verify the pulled fix1 CLIP shard (allowlist, freeze pins, engine pins,
    manifest/score/events sha256, aggregate-only guard, no extra JSONs, both
    protocol bootstrap files) and finalize it into out_dir."""
    verify_engine_pins()
    cfg = K.validate_backbone_config(backbone_cfg or clip_backbone_config())
    freeze_info = E.verify_freeze(freeze_path=freeze_path,
                                  protocol_path=protocol_path)
    psha = freeze_info["protocol_sha256"]
    root = Path(pulled_root)
    allow = K.check_pull_allowlist(root)
    if not allow["ok"]:
        raise E.EvalError("pull_allowlist_violation",
                          {"problems": allow["problems"][:10]})
    m_present = _find_pulled_manifest(root)
    if len(m_present) > 1:
        raise E.EvalError("ambiguous_manifest", {"n_found": len(m_present)})
    if require_manifest and not m_present:
        raise E.EvalError("manifest_missing", {"n_found": 0})
    pulled_manifest = None
    if m_present:
        pulled_manifest = _load_json(m_present[0])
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
        if pulled_manifest.get("task") != TASK_ID:
            raise E.EvalError("manifest_task_mismatch", {})
        if pulled_manifest.get("all_complete") is not True \
                or pulled_manifest.get("failed"):
            raise E.EvalError("manifest_incomplete", {
                "all_complete": pulled_manifest.get("all_complete"),
                "n_failed": len(pulled_manifest.get("failed") or [])})
        if pulled_manifest.get("payload_sha256") != ENGINE_PINS:
            raise E.EvalError("engine_pin_mismatch",
                              {"scope": "manifest.payload_sha256",
                               "observed": pulled_manifest.get(
                                   "payload_sha256")})
        if expected_config_ids is None:
            expected_config_ids = expected_config_ids_from_cfg(cfg)
        bad = _manifest_problems(pulled_manifest, cfg, psha,
                                 list(expected_config_ids),
                                 require_finalized=False)
        if bad:
            raise E.EvalError("manifest_invalid", {"failed_checks": bad[:12]})

    ev_paths = _find_events_file(root)
    if len(ev_paths) != 1:
        raise E.EvalError("events_file_missing",
                          {"n_found": len(ev_paths)})
    ev_raw = ev_paths[0].read_bytes()
    ev_sha = E.sha256_bytes(ev_raw)
    ev_lines = [ln for ln in ev_raw.decode("utf-8").splitlines()
                if ln.strip()]
    for i, line in enumerate(ev_lines):
        try:
            ev = json.loads(line)
        except ValueError:
            raise E.EvalError("events_unreadable", {"line": i})
        probs = E.assert_aggregate_only(ev)
        if probs:
            raise E.EvalError("aggregate_guard_failed",
                              {"scope": "events", "line": i,
                               "problems": probs[:5]})
    if pulled_manifest is not None:
        if ev_sha != str(pulled_manifest.get("events_sha256", "")).lower():
            raise E.EvalError("events_sha256_mismatch",
                              {"observed": ev_sha})
        if len(ev_raw) != int(pulled_manifest.get("events_bytes", -1)):
            raise E.EvalError("events_bytes_mismatch",
                              {"observed": len(ev_raw)})

    out_json_dir = _pulled_out_dir(root)
    expected_ids = [str(x) for x in expected_config_ids]
    boot_names = ["protocol_bootstrap__%s__%s.json" % (cfg["name"], p)
                  for p in E.POOLINGS]
    expected_json = set(cid + ".json" for cid in expected_ids) \
        | set(boot_names) | {"manifest.json"}
    observed_json = sorted(f.name for f in out_json_dir.glob("*.json"))
    extra_json = sorted(set(observed_json) - expected_json)
    if extra_json:
        raise E.EvalError("unexpected_json_files", {"extra": extra_json})
    missing_json = sorted(expected_json - set(observed_json))
    if missing_json:
        raise E.EvalError("missing_json_files", {"missing": missing_json})

    cfg_files = [out_json_dir / (cid + ".json") for cid in expected_ids]
    mechanism_residuals = {}
    for f, cid in zip(cfg_files, expected_ids):
        obj = _load_json(f)
        if not isinstance(obj, dict):
            raise E.EvalError("config_json_not_dict", {"file": f.name})
        probs = E.assert_aggregate_only(obj)
        if probs:
            raise E.EvalError("aggregate_guard_failed",
                              {"config_id": cid, "problems": probs[:5]})
        for k in ("protocol_sha256", "freeze_sha256"):
            if obj.get(k) != psha:
                raise E.EvalError("result_freeze_mismatch",
                                  {"config_id": cid, "field": k})
        if obj.get("status") != "OK":
            raise E.EvalError("config_not_ok", {"config_id": cid})
        if pulled_manifest is not None:
            entries = {str(e.get("config_id")): e
                       for e in (pulled_manifest.get("configs") or [])
                       if isinstance(e, dict)}
            want_sha = (entries.get(cid, {}) or {}).get("json_sha256")
            got_sha = E.sha256_file(f)
            if want_sha is not None \
                    and str(want_sha).lower() != got_sha:
                raise E.EvalError("pulled_sha256_mismatch",
                                  {"config_id": cid, "observed": got_sha})
        cprobs, _summary = _config_obj_problems(
            obj, cid, cfg, psha, K.METADATA_SHA256,
            require_finalized=False)
        if cprobs:
            raise E.EvalError("config_invalid", {"problems": cprobs[:6]})
        mechanism_residuals[cid] = float(
            (obj.get("mechanism") or {}).get("identity_residual"))

    protocol_verified = []
    for pooling, fname in zip(E.POOLINGS, boot_names):
        pf = out_json_dir / fname
        obj = _load_json(pf)
        if not isinstance(obj, dict):
            raise E.EvalError("protocol_bootstrap_invalid",
                              {"file": fname, "reason": "not_dict"})
        probs = E.assert_aggregate_only(obj)
        if probs:
            raise E.EvalError("aggregate_guard_failed",
                              {"file": fname, "problems": probs[:5]})
        bprobs = _protocol_bootstrap_problems(obj, pooling=pooling, cfg=cfg)
        if bprobs:
            raise E.EvalError("protocol_bootstrap_invalid",
                              {"problems": bprobs[:6]})
        if pulled_manifest is not None:
            pe = (pulled_manifest.get("protocol_bootstrap") or {}).get(
                pooling) or {}
            got_sha = E.sha256_file(pf)
            if str(pe.get("sha256", "")).lower() != got_sha:
                raise E.EvalError("protocol_bootstrap_sha256_mismatch",
                                  {"pooling": pooling, "observed": got_sha})
            if int(pe.get("bytes", -1)) != int(pf.stat().st_size):
                raise E.EvalError("protocol_bootstrap_bytes_mismatch",
                                  {"pooling": pooling})
        protocol_verified.append({
            "file": fname, "pooling": pooling,
            "sha256": E.sha256_file(pf),
            "bytes": int(pf.stat().st_size),
            "n_draws": int(obj["n_draws"]),
            "seed": int(obj["seed"]),
            "n_used": {e: int(obj["estimands"][e]["n_used"])
                       for e in ("delta_select", "delta_images",
                                 "delta_train")},
            "n_dropped": {e: int(obj["estimands"][e]["n_dropped"])
                          for e in ("delta_select", "delta_images",
                                    "delta_train")},
        })

    entries_by_id = {}
    if pulled_manifest is not None:
        entries_by_id = {str(e.get("config_id")): e
                         for e in (pulled_manifest.get("configs") or [])
                         if isinstance(e, dict)}
    score_files = []
    pulled_score_paths = {}
    for cid in expected_ids:
        cands = _find_score_file(root, cid)
        if len(cands) != 1:
            raise E.EvalError("score_file_match_count",
                              {"config_id": cid, "n_found": len(cands)})
        sf = cands[0]
        parts = cid.split("__")
        try:
            info = E.verify_score_file(
                sf,
                expected_counts={a: E.EXPECTED_ARM_COUNTS[a]["n_patients"]
                                 for a in E.SCORE_ARMS},
                expected_backbone=cfg["name"],
                expected_pooling=parts[2],
                expected_salt=parts[1])
        except E.EvalError as exc:
            raise E.EvalError("score_file_invalid",
                              {"config_id": cid, "code": exc.code,
                               "detail": exc.detail})
        if int(info["n_rows"]) != SCORE_ROWS_PER_CONFIG:
            raise E.EvalError("score_rows_mismatch",
                              {"config_id": cid,
                               "observed": int(info["n_rows"])})
        want_sha = ((entries_by_id.get(cid, {}) or {}).get("score_file")
                    or {}).get("sha256")
        if want_sha is not None \
                and str(want_sha).lower() != info["sha256"]:
            raise E.EvalError("score_sha256_mismatch",
                              {"config_id": cid,
                               "observed": info["sha256"]})
        pulled_score_paths[cid] = sf
        score_files.append({
            "config_id": cid, "pulled_file": str(sf),
            "sha256": info["sha256"], "bytes": int(info["bytes"]),
            "n_rows": int(info["n_rows"]),
            "arm_counts": info["arm_counts"],
        })

    rec = K.finalize_pull(root, out_dir, kernel_slug=kernel_slug,
                          kernel_version=int(kernel_version), task_id=TASK_ID)
    if rec.get("task") != TASK_ID:
        raise E.EvalError("finalize_task_mismatch", {})
    out_dir = Path(out_dir)
    scores_out = Path(scores_dir) if scores_dir is not None \
        else out_dir / "scores"
    scores_out.mkdir(parents=True, exist_ok=True)
    copied_scores = []
    for entry in score_files:
        cid = entry["config_id"]
        src = pulled_score_paths[cid]
        dst = scores_out / (cid + ".csv.gz")
        _atomic_copy(src, dst)
        got_sha = E.sha256_file(dst)
        if got_sha != entry["sha256"]:
            raise E.EvalError("score_copy_mismatch",
                              {"config_id": cid, "observed": got_sha})
        copied_scores.append({
            "config_id": cid, "file": dst.name,
            "sha256": got_sha, "bytes": int(dst.stat().st_size),
            "n_rows": entry["n_rows"], "arm_counts": entry["arm_counts"],
            "schema_ok": True, "no_label_column": True,
        })
    events_out = out_dir / "events.jsonl"
    _atomic_copy(ev_paths[0], events_out)
    if E.sha256_file(events_out) != ev_sha:
        raise E.EvalError("events_copy_mismatch", {})

    manifest_path = out_dir / "manifest.json"
    fm = _load_json(manifest_path)
    if not isinstance(fm, dict):
        raise E.EvalError("manifest_missing", {"scope": "finalized"})
    files_block = {
        "configs": {cid: {
            "bytes": int((out_dir / (cid + ".json")).stat().st_size),
            "sha256": E.sha256_file(out_dir / (cid + ".json")),
        } for cid in expected_ids},
        "protocol_bootstrap": {fname: {
            "bytes": int((out_dir / fname).stat().st_size),
            "sha256": E.sha256_file(out_dir / fname),
        } for fname in boot_names},
        "scores": {cid: {
            "bytes": int((scores_out / (cid + ".csv.gz")).stat().st_size),
            "sha256": E.sha256_file(scores_out / (cid + ".csv.gz")),
        } for cid in expected_ids},
        "events": {
            "path": "events.jsonl",
            "bytes": int(events_out.stat().st_size),
            "sha256": E.sha256_file(events_out),
        },
    }
    fm["protocol_banner"] = PAPER0_BANNER
    fm["engine_pins"] = dict(ENGINE_PINS_OBSERVED)
    fm["files"] = files_block
    fm["scores_dir"] = str(scores_out)
    fm["mechanism_max_identity_residual"] = float(
        max(mechanism_residuals.values()))
    fm["mechanism_tolerance"] = float(E.MECHANISM_TOL)
    final_manifest_sha = K._write_json_atomic(manifest_path, fm)

    record = json.loads(json.dumps(rec))
    record.pop("finalize_record_sha256", None)
    record["banner"] = BANNER
    record["stamp"] = STAMP
    record["protocol_banner"] = PAPER0_BANNER
    record["engine_pins"] = dict(ENGINE_PINS_OBSERVED)
    record["engine_pin_source"] = (
        str(change_record_info.get("path")) if isinstance(
            change_record_info, dict) and change_record_info.get("path")
        else CHANGE_RECORD_PATH)
    if isinstance(change_record_info, dict):
        record["change_record"] = change_record_info
    record["final_manifest_sha256"] = final_manifest_sha
    record["files"] = files_block
    record["scores_dir"] = str(scores_out)
    record["score_files_copied"] = copied_scores
    record["n_scores_copied"] = len(copied_scores)
    record["protocol_bootstrap_verified"] = protocol_verified
    record["events_verified"] = {
        "file": "events.jsonl", "sha256": ev_sha,
        "bytes": len(ev_raw), "n_lines": len(ev_lines),
        "aggregate_only": True,
    }
    record["extra_jsons_absent"] = True
    record["expected_json_files"] = sorted(expected_json)
    record["n_expected_configs"] = len(expected_ids)
    record["all_configs_ok"] = True
    record["mechanism_max_identity_residual"] = float(
        max(mechanism_residuals.values()))
    record["mechanism_tolerance"] = float(E.MECHANISM_TOL)
    record["scores_schema_check"] = {
        "header": list(E.SCORE_COLUMNS),
        "no_label_column": True,
        "rows_per_config": SCORE_ROWS_PER_CONFIG,
        "n_configs": len(expected_ids),
    }
    fr_path = out_dir / "finalize_record.json"
    K._write_json_atomic(fr_path, record)
    fr_sha = E.sha256_file(fr_path)
    record["finalize_record_sha256"] = fr_sha
    return record


def expected_config_ids_from_cfg(cfg) -> list:
    return [c["config_id"] for c in K.enumerate_grid_configs(cfg)]


# --------------------------------------------------------------------------- #
# Verify finalized shard (Mac)
# --------------------------------------------------------------------------- #
def verify_results(out_dir, expected_config_ids, *, backbone_cfg,
                   protocol_sha256, require_finalized=True,
                   metadata_sha256=K.METADATA_SHA256, scores_dir=None) -> dict:
    """Sanity-check the 22 finalized config JSONs, both protocol bootstrap
    files, the 22 label-free score files and the events record."""
    verify_engine_pins()
    cfg = K.validate_backbone_config(backbone_cfg)
    out_dir = Path(out_dir)
    problems = []
    summary = []
    expected_ids = [str(x) for x in expected_config_ids]
    manifest_path = out_dir / "manifest.json"
    manifest = None
    if not manifest_path.is_file():
        problems.append("manifest_missing")
    else:
        manifest = _load_json(manifest_path)
        if not isinstance(manifest, dict):
            problems.append("manifest_not_dict")
            manifest = None
    if manifest is not None:
        for x in E.assert_aggregate_only(manifest):
            problems.append("manifest:" + x)
        bad = _manifest_problems(manifest, cfg, protocol_sha256,
                                 expected_ids, require_finalized=True)
        if bad:
            problems.append("manifest: failed checks " + ",".join(bad[:12]))
        checks = [
            ("engine_pins", manifest.get("engine_pins")
             == dict(ENGINE_PINS)),
            ("protocol_banner",
             manifest.get("protocol_banner") == PAPER0_BANNER),
            ("final_json_sha256",
             isinstance(manifest.get("final_json_sha256"), dict)
             and sorted(manifest["final_json_sha256"]) == sorted(expected_ids)),
            ("final_protocol_sha256",
             isinstance(manifest.get("final_protocol_sha256"), dict)
             and sorted(manifest["final_protocol_sha256"]) == sorted([
                 "protocol_bootstrap__%s__%s.json" % (cfg["name"], p)
                 for p in E.POOLINGS])),
            ("files_block", isinstance(manifest.get("files"), dict)),
        ]
        bad2 = [n for n, okv in checks if not okv]
        if bad2:
            problems.append("manifest: failed checks " + ",".join(bad2))
    if require_finalized and not (out_dir / "finalize_record.json").is_file():
        problems.append("finalize_record_missing")
    expected_json = set(cid + ".json" for cid in expected_ids) \
        | {"manifest.json", "finalize_record.json", "verify_record.json",
           "protocol_bootstrap__%s__max.json" % cfg["name"],
           "protocol_bootstrap__%s__mean.json" % cfg["name"]}
    observed_json = sorted(f.name for f in out_dir.glob("*.json"))
    extra_json = sorted(set(observed_json) - expected_json)
    if extra_json:
        problems.append("unexpected_json_files:" + ",".join(extra_json[:8]))

    if scores_dir is None:
        md = manifest.get("scores_dir") if isinstance(manifest, dict) else None
        cand = Path(md) if md else out_dir / "scores"
        if not cand.is_dir():
            cand = out_dir / "scores"
        scores_dir = cand
    scores_dir = Path(scores_dir)

    files_block = (manifest or {}).get("files") or {}
    boot_meta = (manifest or {}).get("protocol_bootstrap") or {}
    max_resid = None
    for cid in expected_ids:
        p = out_dir / (cid + ".json")
        if not p.is_file():
            problems.append("missing_config:" + cid)
            continue
        obj = _load_json(p)
        if not isinstance(obj, dict):
            problems.append("unreadable_config:" + cid)
            continue
        for x in E.assert_aggregate_only(obj):
            problems.append(cid + ":" + x)
        cprobs, csum = _config_obj_problems(
            obj, cid, cfg, protocol_sha256, metadata_sha256,
            require_finalized=require_finalized)
        problems.extend(cprobs)
        if isinstance(manifest, dict):
            want = (manifest.get("final_json_sha256") or {}).get(cid)
            if want is not None and str(want).lower() != E.sha256_file(p):
                problems.append("final_json_sha256_mismatch:" + cid)
        if isinstance(files_block.get("configs"), dict):
            fe = files_block["configs"].get(cid) or {}
            if fe and (str(fe.get("sha256", "")).lower() != E.sha256_file(p)
                       or int(fe.get("bytes", -1))
                       != int(p.stat().st_size)):
                problems.append("manifest_files_config_mismatch:" + cid)
        if csum:
            summary.append(csum)
            r = csum.get("mechanism_identity_residual")
            if _is_num(r):
                max_resid = float(r) if max_resid is None \
                    else max(max_resid, float(r))

    boot_summary = []
    for pooling in E.POOLINGS:
        fname = "protocol_bootstrap__%s__%s.json" % (cfg["name"], pooling)
        pf = out_dir / fname
        if not pf.is_file():
            problems.append("missing_protocol_bootstrap:" + pooling)
            continue
        obj = _load_json(pf)
        if not isinstance(obj, dict):
            problems.append("unreadable_protocol_bootstrap:" + pooling)
            continue
        for x in E.assert_aggregate_only(obj):
            problems.append(fname + ":" + x)
        problems.extend(_protocol_bootstrap_problems(obj, pooling=pooling,
                                                     cfg=cfg))
        if isinstance(manifest, dict):
            want = (manifest.get("final_protocol_sha256") or {}).get(fname)
            if want is not None and str(want).lower() != E.sha256_file(pf):
                problems.append("final_protocol_sha256_mismatch:" + pooling)
        if isinstance(files_block.get("protocol_bootstrap"), dict):
            fe = files_block["protocol_bootstrap"].get(fname) or {}
            if fe and (str(fe.get("sha256", "")).lower() != E.sha256_file(pf)
                       or int(fe.get("bytes", -1))
                       != int(pf.stat().st_size)):
                problems.append("manifest_files_protocol_mismatch:" + pooling)
        boot_summary.append({
            "file": fname, "pooling": pooling,
            "n_draws": int(obj.get("n_draws", -1)),
            "seed": int(obj.get("seed", -1)),
            "sha256": E.sha256_file(pf),
            "n_used": {e: int((obj.get("estimands") or {}).get(e, {})
                              .get("n_used", -1))
                       for e in ("delta_select", "delta_images",
                                 "delta_train")},
            "n_dropped": {e: int((obj.get("estimands") or {}).get(e, {})
                                 .get("n_dropped", -1))
                          for e in ("delta_select", "delta_images",
                                    "delta_train")},
        })
        pb_entry = boot_meta.get(pooling) or {}
        if pb_entry and str(pb_entry.get("sha256", "")).lower() \
                != E.sha256_file(pf):
            problems.append("protocol_bootstrap_sha256_mismatch:" + pooling)

    scores_summary = []
    for cid in expected_ids:
        sf = scores_dir / (cid + ".csv.gz")
        if not sf.is_file():
            problems.append("missing_score_file:" + cid)
            continue
        parts = cid.split("__")
        try:
            info = E.verify_score_file(
                sf,
                expected_counts={a: E.EXPECTED_ARM_COUNTS[a]["n_patients"]
                                 for a in E.SCORE_ARMS},
                expected_backbone=cfg["name"],
                expected_pooling=parts[2],
                expected_salt=parts[1])
        except E.EvalError as exc:
            problems.append("score_file_invalid:%s:%s" % (cid, exc.code))
            continue
        if int(info["n_rows"]) != SCORE_ROWS_PER_CONFIG:
            problems.append("score_rows_mismatch:" + cid)
        want = ((files_block.get("scores") or {}).get(cid) or {})
        if want and (str(want.get("sha256", "")).lower() != info["sha256"]
                     or int(want.get("bytes", -1)) != int(info["bytes"])):
            problems.append("manifest_files_score_mismatch:" + cid)
        scores_summary.append({
            "config_id": cid, "file": sf.name, "sha256": info["sha256"],
            "bytes": int(info["bytes"]), "n_rows": int(info["n_rows"]),
            "arm_counts": info["arm_counts"],
            "header": info.get("header", list(E.SCORE_COLUMNS)),
            "no_label_column": True,
        })

    events_out = out_dir / "events.jsonl"
    ev_ok = False
    if not events_out.is_file():
        problems.append("events_missing")
    else:
        ev_sha = E.sha256_file(events_out)
        ev_ok = True
        if manifest is not None:
            if str(manifest.get("events_sha256", "")).lower() != ev_sha:
                problems.append("events_sha256_mismatch")
                ev_ok = False
            if int(manifest.get("events_bytes", -1)) \
                    != int(events_out.stat().st_size):
                problems.append("events_bytes_mismatch")
                ev_ok = False
        fe = files_block.get("events") or {}
        if fe and str(fe.get("sha256", "")).lower() != ev_sha:
            problems.append("manifest_files_events_mismatch")
            ev_ok = False

    return {
        "banner": BANNER,
        "protocol_banner": PAPER0_BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "out_dir": str(out_dir),
        "scores_dir": str(scores_dir),
        "n_expected": len(expected_ids),
        "n_checked": len(summary),
        "ok": len(problems) == 0,
        "problems": problems[:50],
        "configs": summary,
        "protocol_bootstrap": boot_summary,
        "scores": [
            {"config_id": s["config_id"], "file": s["file"],
             "sha256": s["sha256"], "bytes": s["bytes"],
             "n_rows": s["n_rows"], "arm_counts": s["arm_counts"],
             "no_label_column": s["no_label_column"]}
            for s in scores_summary
        ],
        "n_scores_checked": len(scores_summary),
        "events_ok": bool(ev_ok),
        "engine_pins": dict(ENGINE_PINS_OBSERVED),
        "mechanism_max_identity_residual": max_resid,
        "verify_utc": _utc(),
    }


# --------------------------------------------------------------------------- #
# Reference check against the pre-fix rob-t6 CLIP shard (point AUROCs)
# --------------------------------------------------------------------------- #
def reference_check(out_dir, *, reference_dir=ROB_T6_REF_DIR,
                    expected_config_ids=None, tol=REFERENCE_TOL) -> dict:
    out_dir = Path(out_dir)
    ref_dir = Path(reference_dir)
    problems = []
    per = []
    if expected_config_ids is None:
        ids = sorted(p.name[:-5] for p in out_dir.glob("clip__*__*.json"))
    else:
        ids = [str(x) for x in expected_config_ids]
    arms = ("A", "B", "C", "A_restricted")
    overall_max = 0.0
    for cid in ids:
        op = out_dir / (cid + ".json")
        rp = ref_dir / (cid + ".json")
        if not op.is_file():
            problems.append("out_missing:" + cid)
            continue
        if not rp.is_file():
            problems.append("ref_missing:" + cid)
            continue
        o = _load_json(op)
        r = _load_json(rp)
        if not isinstance(o, dict) or not isinstance(r, dict):
            problems.append("unreadable:" + cid)
            continue
        arm_diffs = {}
        cfg_max = 0.0
        for arm in arms:
            ov = ((o.get("arms") or {}).get(arm) or {}).get("auroc")
            rv = ((r.get("arms") or {}).get(arm) or {}).get("auroc")
            if not (_is_num(ov) and _is_num(rv)):
                problems.append("auroc_missing:%s:%s" % (cid, arm))
                arm_diffs[arm] = None
                continue
            d = abs(float(ov) - float(rv))
            arm_diffs[arm] = {
                "fix1": float(ov), "rob_t6": float(rv), "abs_diff": d,
            }
            cfg_max = max(cfg_max, d)
        overall_max = max(overall_max, cfg_max)
        ok_cfg = cfg_max <= float(tol) and all(
            arm_diffs.get(a) is not None for a in arms)
        if not ok_cfg:
            problems.append("diff_exceeds_tol:" + cid)
        per.append({
            "config_id": cid,
            "auroc": arm_diffs,
            "max_abs_diff": float(cfg_max),
            "pass": bool(ok_cfg),
        })
    return {
        "banner": BANNER,
        "protocol_banner": PAPER0_BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "out_dir": str(out_dir),
        "reference_dir": str(ref_dir),
        "tolerance": float(tol),
        "n_expected": len(ids),
        "n_checked": len(per),
        "pass": bool(len(problems) == 0 and len(per) == len(ids)
                     and len(ids) > 0),
        "max_abs_diff_overall": float(overall_max),
        "problems": problems[:50],
        "per_config": per,
        "checked_utc": _utc(),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--reference-check", action="store_true")
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pulled", default=None)
    ap.add_argument("--kernel-slug", default=None)
    ap.add_argument("--kernel-version", type=int, default=None)
    ap.add_argument("--protocol-path", default="paper0/PROTOCOL.md")
    ap.add_argument("--freeze-path", default="paper0/FREEZE.txt")
    ap.add_argument("--change-record", default=CHANGE_RECORD_PATH)
    ap.add_argument("--remaining-cap-s", type=float, default=CAP_CPU_S)
    ap.add_argument("--wall-cap-s", type=float, default=None)
    ap.add_argument("--session-timeout-s", type=int, default=SESSION_TIMEOUT_S)
    ap.add_argument("--est-sec-per-config", type=float,
                    default=EST_SEC_PER_CONFIG)
    ap.add_argument("--scores-dir", default=None)
    ap.add_argument("--reference-dir", default=ROB_T6_REF_DIR)
    ap.add_argument("--reference-out", default=None)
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
            scan["protocol_banner"] = PAPER0_BANNER
            scan["stamp"] = STAMP
            scan["task"] = TASK_ID
            scan["engine_pins"] = dict(ENGINE_PINS_OBSERVED)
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
        verify_engine_pins()
        change_rec = verify_change_record(args.change_record)
        if args.emit or args.dry_run:
            if not args.kernel_slug:
                print(json.dumps({"ok": False, "error":
                                  "kernel_slug_required"}, sort_keys=True))
                return 2
            cfg = clip_backbone_config(
                remaining_cap_s=args.remaining_cap_s,
                wall_cap_s=args.wall_cap_s,
                session_timeout_s=args.session_timeout_s)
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
                              synthetic=bool(args.synthetic),
                              change_record_info=change_rec)
                print(json.dumps({
                    "ok": rec["checks"]["ok"],
                    "task": TASK_ID,
                    "main_sha256": rec["kernel"]["main_sha256"],
                    "payload_roundtrip":
                        rec["checks"]["payload_roundtrip"]["ok"],
                    "embed_roundtrip":
                        rec["checks"]["embed_roundtrip"]["ok"],
                    "engine_payload_ok": rec["checks"]["engine_payload_ok"],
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
                              synthetic=bool(args.synthetic),
                              change_record_info=change_rec)
            print(json.dumps({"ok": True, "task": TASK_ID,
                              "dir": rec["dir"],
                              "kernel_slug": rec["kernel_slug"],
                              "main_sha256": rec["main_sha256"],
                              "payload_pins": rec["payload_pins"],
                              "engine_pins": rec["engine_pins"],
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
                remaining_cap_s=args.remaining_cap_s,
                wall_cap_s=args.wall_cap_s,
                session_timeout_s=args.session_timeout_s)
            rec = finalize_pull(
                args.pulled, args.out, kernel_slug=args.kernel_slug,
                kernel_version=int(args.kernel_version),
                backbone_cfg=cfg,
                expected_config_ids=expected_config_ids(cfg),
                protocol_path=args.protocol_path,
                freeze_path=args.freeze_path,
                scores_dir=args.scores_dir,
                change_record_info=change_rec)
            print(json.dumps({"ok": True, "task": TASK_ID,
                              "out": str(args.out),
                              "kernel_slug": rec["kernel_slug"],
                              "kernel_version": rec["kernel_version"],
                              "manifest_found": rec["manifest_found"],
                              "n_configs_finalized":
                                  rec["n_configs_finalized"],
                              "n_protocol_bootstrap_files":
                                  rec["n_protocol_bootstrap_files"],
                              "n_score_files_verified":
                                  rec["n_score_files_verified"],
                              "n_scores_copied":
                                  rec.get("n_scores_copied"),
                              "scores_dir": rec.get("scores_dir"),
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
                remaining_cap_s=args.remaining_cap_s,
                wall_cap_s=args.wall_cap_s,
                session_timeout_s=args.session_timeout_s)
            freeze_info = E.verify_freeze(freeze_path=args.freeze_path,
                                          protocol_path=args.protocol_path)
            res = verify_results(
                args.out, expected_config_ids(cfg), backbone_cfg=cfg,
                protocol_sha256=freeze_info["protocol_sha256"],
                scores_dir=args.scores_dir)
            vo = args.verify_out or str(Path(args.out) / "verify_record.json")
            res["verify_record_sha256"] = K._write_json_atomic(vo, res)
            print(json.dumps({"ok": res["ok"], "task": TASK_ID,
                              "n_expected": res["n_expected"],
                              "n_checked": res["n_checked"],
                              "n_scores_checked": res["n_scores_checked"],
                              "events_ok": res["events_ok"],
                              "mechanism_max_identity_residual":
                                  res["mechanism_max_identity_residual"],
                              "problems": res["problems"][:10],
                              "verify_out": vo,
                              "verify_record_sha256":
                                  res["verify_record_sha256"]},
                             sort_keys=True))
            return 0 if res["ok"] else 1
        if args.reference_check:
            if not args.out:
                print(json.dumps({"ok": False, "error": "out_required"},
                                 sort_keys=True))
                return 2
            cfg = clip_backbone_config(
                remaining_cap_s=args.remaining_cap_s,
                wall_cap_s=args.wall_cap_s,
                session_timeout_s=args.session_timeout_s)
            res = reference_check(
                args.out, reference_dir=args.reference_dir,
                expected_config_ids=expected_config_ids(cfg))
            ro = args.reference_out or str(
                Path(args.out).parent / "reference_check.json")
            res["reference_record_sha256"] = K._write_json_atomic(ro, res)
            print(json.dumps({"ok": res["pass"], "task": TASK_ID,
                              "pass": res["pass"],
                              "n_checked": res["n_checked"],
                              "max_abs_diff_overall":
                                  res["max_abs_diff_overall"],
                              "tolerance": res["tolerance"],
                              "problems": res["problems"][:10],
                              "reference_out": ro}, sort_keys=True))
            return 0 if res["pass"] else 1
    except EnginePinError as exc:
        print(json.dumps({"ok": False, "task": TASK_ID,
                          "code": exc.code, "detail": exc.detail},
                         sort_keys=True, default=str))
        return 5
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
