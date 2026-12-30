#!/usr/bin/env python3
"""fix5a_cli.py -- Paper 0 p0-fix5a Mac CLI (emit, dry-run, finalize, tables, token scan).

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen; DEVIATIONS rows 7-8)
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

No dataset rows, labels, metadata or features are read or written on the Mac.
The CLI reads only aggregate fix1 outputs (for expected pins / thresholds /
Fitzpatrick missingness), config JSONs and label-free score file hashes.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import ast
import base64
import gzip
import csv
import hashlib
import json
import py_compile
import re
import shutil
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROB = _HERE.parent / "rob"
for _p in (str(_HERE), str(_ROB)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rob_engine as E  # noqa: E402
import fix5a_analysis as A  # noqa: E402

USER = "p0author"
TASK_ID = A.TASK_ID
HEADER = A.POST_PROTOCOL_HEADER
BANNER = A.BANNER
STAMP = A.STAMP

MIRROR_DATASET = USER + "/wed4-b3-pad20-mirror"
FEATURE_DATASETS = {
    "dinov2ref": USER + "/p0-fix1-feat-dinov2ref",
    "clip": USER + "/p0-rob-feat-clip",
    "convnext": USER + "/p0-rob-feat-convnext",
}
SCORES_DATASET = USER + "/p0-fix1-scores"
ALL_DATASET_SOURCES = [
    MIRROR_DATASET, FEATURE_DATASETS["dinov2ref"],
    FEATURE_DATASETS["clip"], FEATURE_DATASETS["convnext"],
    SCORES_DATASET,
]

FIX1_DIRS = {"dinov2ref": "fix1-t3", "clip": "fix1-t4", "convnext": "fix1-t5"}
FIX1_ROB_MANIFESTS = {
    "dinov2ref": "runs/paper0/fix1-t1/out/p0f1_manifest.json",
    "clip": "runs/paper0/rob-t1/out/p0r1_manifest.json",
    "convnext": "runs/paper0/rob-t2/out/p0r2_manifest.json",
}
FEATURE_PINS = {
    "dinov2ref": {"dataset": FEATURE_DATASETS["dinov2ref"],
                  "file": "features_dinov2ref.npz", "bytes": 7072020,
                  "sha256": "becf7696a3b45ac25030a3654e0645bdbbe9d800e7361bdbac1c3f3311f37632",
                  "dim": 768},
    "clip": {"dataset": FEATURE_DATASETS["clip"],
             "file": "features_clip.npz", "bytes": 7070290,
             "sha256": "2b21d9ba31dc6417a46cd3f2ca743a75518271a353dcd0af61c0148a28efd934",
             "dim": 768},
    "convnext": {"dataset": FEATURE_DATASETS["convnext"],
                 "file": "features_convnext.npz", "bytes": 9423586,
                 "sha256": "568c4839cd63d368ca7982a40c2fec7640c7c2e5b0be09c3672267a6c0114f09",
                 "dim": 1024},
}
METADATA_PINS = {"bytes": 316209,
                 "sha256": "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"}
FITZ_SOURCE = "runs/paper0/fix1-t8/out/p0r8_result.json"
DEFAULT_WALL_CAP_S = 5400.0

PAYLOAD_FILES = ("rob_engine.py", "fix5a_analysis.py", "fix5a_kernel.py")

HEX64_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])")

TOKEN_PATTERNS = {
    "hf_prefix": re.compile(r"hf_[A-Za-z0-9]{16,}"),
    "kgat_prefix": re.compile(r"KGAT_[A-Za-z0-9_\-]{10,}"),
    "sk_prefix": re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_\-]{16,}"),
    "ghp_prefix": re.compile(r"ghp_[A-Za-z0-9]{16,}"),
    "pem_header": re.compile(r"-----BEGIN [A-Z ]+-----"),
    "bearer_header": re.compile(r"(?i)Bearer\s+[A-Za-z0-9\-_\.]{16,}"),
    "hex40": re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{40}(?![0-9a-fA-F])"),
    "token_assignment_literal_only": re.compile(
        r"(?i)(?:KAGGLE_API_TOKEN|KAGGLE_KEY|KAGGLE_USER_SECRETS_TOKEN|"
        r"KAGGLE_API_V1_TOKEN|HF_TOKEN|WANDB_API_KEY)\s*=\s*[\"'](?!\$[\(\{])"
        r"([^\"']{8,})[\"']"),
}
SKIP_TOKEN_FILES = {"kaggle.token", "hf.token", "wandb.token"}

KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""Paper 0 p0-fix5a post-protocol analysis kernel (private Kaggle CPU script).

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen; DEVIATIONS rows 7-8)
Tier X: __BANNER__
Stamp:  __STAMP__

Boots a sha256-pinned payload (b64+zlib) of the fix1 engine and the p0-fix5a
analysis/kernel modules, verifies mounted input pins, computes C-on-all, the
pathway probe among negatives and the fixed-threshold operating point, writes
aggregate JSON + label-free per-partition score files + a full-precision
verification record and manifest.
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
    root = tempfile.mkdtemp(prefix="fix5a_payload_")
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
        import fix5a_kernel as K
        return int(K.kernel_main(EMBED))
    except Exception as exc:  # noqa: BLE001
        msg = "%s: %s" % (type(exc).__name__, str(exc))
        print(msg[:600], flush=True)
        try:
            with open("/kaggle/working/fix5a_boot_error.json", "w",
                      encoding="utf-8") as fh:
                json.dump({"header": "POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen; DEVIATIONS rows 7-8)",
                           "banner": BANNER, "stamp": STAMP,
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


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path):
    return A.sha256_file(path)


def canonical_json(obj):
    return json.dumps(A.py(obj), sort_keys=True, ensure_ascii=False)


def write_json_atomic(path, obj):
    return A.write_json_atomic(path, obj)


def write_text_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, str(path))
    return sha256_file(path)


def find_repo_root():
    for anc in [Path.cwd(), Path(__file__).resolve().parent] + list(
            Path(__file__).resolve().parents):
        if (anc / "paper0" / "PROTOCOL.md").is_file() and (anc / "scripts").is_dir():
            return anc
    raise RuntimeError("medcv repository root not found")


# --------------------------------------------------------------------------- #
# Freeze gate
# --------------------------------------------------------------------------- #
def build_freeze_gate(root):
    root = Path(root)
    proto = root / "paper0" / "PROTOCOL.md"
    freeze = root / "paper0" / "FREEZE.txt"
    info = E.verify_freeze(freeze_path=freeze, protocol_path=proto)
    text = freeze.read_text(encoding="utf-8", errors="replace")
    recorded = [m.group(0).lower() for m in HEX64_RE.finditer(text)]
    return {
        "ok": True,
        "protocol_path": "paper0/PROTOCOL.md",
        "freeze_path": "paper0/FREEZE.txt",
        "protocol_sha256": info["protocol_sha256"],
        "freeze_sha256": info["freeze_sha256"],
        "freeze_recorded_sha256": recorded,
        "n_recorded_sha256": len(recorded),
        "all_recorded_match": bool(recorded and all(
            x == info["protocol_sha256"] for x in recorded)),
    }


# --------------------------------------------------------------------------- #
# Expected aggregate values from fix1 outputs (read-only)
# --------------------------------------------------------------------------- #
def build_expected(root):
    root = Path(root)
    configs = {}
    protocol = {}
    source_tags = {}
    for bb in A.REFERENCE_BACKBONES:
        d = FIX1_DIRS[bb]
        for salt in A.P0_SALTS:
            for pooling in A.POOLINGS:
                cid = "%s__%s__%s" % (bb, salt, pooling)
                p = root / "runs" / "paper0" / d / "out" / (cid + ".json")
                data = json.loads(p.read_text(encoding="utf-8"))
                sha = sha256_file(p)
                rel = "runs/paper0/%s/out/%s.json" % (d, cid)
                source_tags[rel] = sha
                arms = data["arms"]
                th_a = {str(int(e["fold"])): float(e["threshold"])
                        for e in arms["A"]["sensitivity_at_spec_0_90"]["threshold_by_fold"]}
                th_ar = {str(int(e["fold"])): float(e["threshold"])
                         for e in arms["A_restricted"]["sensitivity_at_spec_0_90"]["threshold_by_fold"]}
                configs[cid] = {
                    "config_id": cid, "backbone": bb, "salt": salt,
                    "pooling": pooling,
                    "auroc_A": float(arms["A"]["auroc"]),
                    "auroc_B": float(arms["B"]["auroc"]),
                    "auroc_C": float(arms["C"]["auroc"]),
                    "auroc_A_restricted": float(arms["A_restricted"]["auroc"]),
                    "delta_select": float(data["primary_delta_select"]["point"]),
                    "lambda_C": [float(e["lambda"]) for e in arms["C"]["lambda_by_fold"]],
                    "lambda_A": [float(e["lambda"]) for e in arms["A"]["lambda_by_fold"]],
                    "thresholds_A": th_a,
                    "thresholds_AR": th_ar,
                    "A_sens": float(arms["A"]["sensitivity_at_spec_0_90"]["sensitivity"]),
                    "A_spec": float(arms["A"]["sensitivity_at_spec_0_90"]["achieved_specificity"]),
                    "AR_sens": float(arms["A_restricted"]["sensitivity_at_spec_0_90"]["sensitivity"]),
                    "AR_spec": float(arms["A_restricted"]["sensitivity_at_spec_0_90"]["achieved_specificity"]),
                    "source_file": rel, "source_sha256": sha,
                }
        for pooling in A.POOLINGS:
            rel_pb = "runs/paper0/%s/out/protocol_bootstrap__%s__%s.json" % (
                d, bb, pooling)
            p = root / rel_pb
            pb = json.loads(p.read_text(encoding="utf-8"))
            psha = sha256_file(p)
            source_tags[rel_pb] = psha
            ds = pb["estimands"]["delta_select"]
            protocol["%s__%s" % (bb, pooling)] = {
                "point": float(ds["point"]),
                "ci": [float(x) for x in ds["ci"]],
                "n_used": int(ds["n_used"]),
                "n_dropped": int(ds["n_dropped"]),
                "per_partition_point": {str(k): float(v)
                                        for k, v in ds["per_partition_point"].items()},
                "n_draws": int(pb["n_draws"]), "seed": int(pb["seed"]),
                "alpha": float(pb["alpha"]),
                "source_file": rel_pb, "source_sha256": psha,
            }
    # Fitzpatrick missingness table from fix1-t8 (not used in the probe)
    fz_path = root / FITZ_SOURCE
    fz = json.loads(fz_path.read_text(encoding="utf-8"))
    fz_sha = sha256_file(fz_path)
    source_tags[FITZ_SOURCE] = fz_sha
    fz_table = fz["tables"]["fitzpatrick"]
    fitz = {
        "source_file": FITZ_SOURCE, "source_sha256": fz_sha,
        "note": ("copied from the fix1-t8 aggregate output; the Fitzpatrick "
                 "field is NOT used in the pathway probe"),
        "groups": {
            str(g): {
                "n_patients": int(v["n_patients"]),
                "denominator": int(v["denominator"]),
                "by_category": {str(c): int(x["n"])
                                for c, x in v["by_category"].items()},
            }
            for g, v in fz_table["groups"].items()},
        "raw_code_counts": fz_table.get("raw_code_counts"),
    }
    # label-free fix1 score file pins (local sha256 = uploaded .bin bytes)
    score_files = {}
    for bb in A.REFERENCE_BACKBONES:
        d = FIX1_DIRS[bb]
        for salt in A.P0_SALTS:
            for pooling in A.POOLINGS:
                cid = "%s__%s__%s" % (bb, salt, pooling)
                p = root / "runs" / "paper0" / d / "scores" / (cid + ".csv.gz")
                if not p.is_file():
                    raise RuntimeError("missing fix1 score file: %s" % p)
                score_files[cid] = {
                    "dataset": SCORES_DATASET,
                    "remote_name": cid + ".bin",
                    "bytes": int(p.stat().st_size),
                    "sha256": sha256_file(p),
                    "source_file": "runs/paper0/%s/scores/%s.csv.gz" % (d, cid),
                }
    # verify feature pins against recorded manifests when available
    feature_pins = {}
    for bb in A.REFERENCE_BACKBONES:
        pin = dict(FEATURE_PINS[bb])
        man_rel = FIX1_ROB_MANIFESTS[bb]
        mp = root / man_rel
        if mp.is_file():
            man = json.loads(mp.read_text(encoding="utf-8"))
            ff = man.get("feature_file") or {}
            if ff.get("bytes") is not None and int(ff["bytes"]) != int(pin["bytes"]):
                raise RuntimeError("feature pin bytes mismatch vs manifest: %s" % bb)
            if ff.get("sha256") and str(ff["sha256"]).lower() != pin["sha256"]:
                raise RuntimeError("feature pin sha mismatch vs manifest: %s" % bb)
            if ff.get("name") and str(ff["name"]) != pin["file"]:
                raise RuntimeError("feature pin file mismatch vs manifest: %s" % bb)
        feature_pins[bb] = pin
    return {
        "configs": configs,
        "protocol_bootstrap": protocol,
        "fitzpatrick_missingness": fitz,
        "score_files": score_files,
        "source_tags": source_tags,
        "feature_pins": feature_pins,
        "metadata_pins": dict(METADATA_PINS),
    }


# --------------------------------------------------------------------------- #
# Kernel emit / dry-run
# --------------------------------------------------------------------------- #
def _b64_zlib(blob):
    return base64.b64encode(zlib.compress(blob, 9)).decode("ascii")


def kernel_metadata(slug, wall_cap_s=DEFAULT_WALL_CAP_S):
    return {
        "code_file": "main.py",
        "competition_sources": [],
        "dataset_sources": list(ALL_DATASET_SOURCES),
        "enable_gpu": False,
        "enable_internet": False,
        "enable_tpu": False,
        "id": USER + "/" + str(slug),
        "is_private": True,
        "kernel_sources": [],
        "kernel_type": "script",
        "language": "python",
        "session_timeout_seconds": int(wall_cap_s),
        "title": str(slug),
    }


def validate_kernel_metadata(meta):
    problems = []
    if meta.get("is_private") is not True:
        problems.append("not_private")
    if meta.get("enable_gpu") is not False:
        problems.append("gpu_enabled")
    if meta.get("enable_tpu") is not False:
        problems.append("tpu_enabled")
    if meta.get("enable_internet") is not False:
        problems.append("internet_enabled")
    if meta.get("kernel_type") != "script":
        problems.append("not_script")
    if meta.get("language") != "python":
        problems.append("not_python")
    if meta.get("dataset_sources") != ALL_DATASET_SOURCES:
        problems.append("dataset_sources_mismatch")
    if meta.get("kernel_sources") != []:
        problems.append("kernel_sources_not_empty")
    if meta.get("competition_sources") != []:
        problems.append("competition_sources_not_empty")
    if meta.get("code_file") != "main.py":
        problems.append("code_file_mismatch")
    if not (1 <= int(meta.get("session_timeout_seconds", 0)) <= 43200):
        problems.append("session_timeout_invalid")
    if problems:
        raise RuntimeError("kernel_metadata_invalid: %s" % problems)
    return True


def emit_kernel(kernel_dir, *, slug, expected, protocol_sha256, freeze_sha256,
                freeze_gate, wall_cap_s=DEFAULT_WALL_CAP_S,
                synthetic=False, module_dir=None, n_boot=None, seed=None,
                alpha=None):
    kdir = Path(kernel_dir)
    kdir.mkdir(parents=True, exist_ok=True)
    module_dir = Path(module_dir or _HERE).resolve()
    payload = {}
    for rel in PAYLOAD_FILES:
        src = module_dir / rel
        if rel == "rob_engine.py":
            src = module_dir.parent / "rob" / "rob_engine.py"
        blob = src.read_bytes()
        payload[rel] = {"sha256": sha256_bytes(blob), "bytes": int(len(blob)),
                        "b64": _b64_zlib(blob)}
    embed = {
        "header": HEADER,
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "synthetic": bool(synthetic),
        "enforce_pins": not bool(synthetic),
        "protocol_sha256": protocol_sha256,
        "freeze_sha256": freeze_sha256,
        "freeze_gate": freeze_gate,
        "metadata_pins": dict(expected.get("metadata_pins") or METADATA_PINS),
        "feature_pins": expected.get("feature_pins") or dict(FEATURE_PINS),
        "expected": {
            "configs": expected["configs"],
            "protocol_bootstrap": expected["protocol_bootstrap"],
            "fitzpatrick_missingness": expected["fitzpatrick_missingness"],
            "score_files": expected["score_files"],
        },
        "n_boot": int(A.BOOT_N if n_boot is None else n_boot),
        "seed": int(A.BOOT_SEED if seed is None else seed),
        "alpha": float(A.ALPHA if alpha is None else alpha),
        "wall_cap_s": float(wall_cap_s),
        "kernel_slug": str(slug),
        "input_datasets": list(ALL_DATASET_SOURCES),
        "payload": payload,
    }
    text = (KERNEL_TEMPLATE
            .replace("__BANNER__", repr(BANNER))
            .replace("__STAMP__", repr(STAMP))
            .replace("__EMBED__", repr(json.dumps(embed, sort_keys=True))))
    main_path = kdir / "main.py"
    write_text_atomic(main_path, text)
    meta = kernel_metadata(slug, wall_cap_s=wall_cap_s)
    validate_kernel_metadata(meta)
    meta_path = kdir / "kernel-metadata.json"
    write_json_atomic(meta_path, meta)
    return {
        "task": TASK_ID, "header": HEADER, "banner": BANNER, "stamp": STAMP,
        "created_utc": utc_now(), "ok": True,
        "kernel_slug": str(slug), "kernel_slug_ref": USER + "/" + str(slug),
        "main_sha256": sha256_file(main_path),
        "metadata_sha256": sha256_file(meta_path),
        "payload_pins": {rel: {"sha256": m["sha256"], "bytes": m["bytes"]}
                         for rel, m in payload.items()},
        "embed_pins": {
            "protocol_sha256": protocol_sha256,
            "freeze_sha256": freeze_sha256,
            "freeze_gate": freeze_gate,
            "synthetic": bool(synthetic),
            "enforce_pins": not bool(synthetic),
            "metadata_pins": embed["metadata_pins"],
            "feature_pins": embed["feature_pins"],
            "n_boot": embed["n_boot"], "seed": embed["seed"],
            "alpha": embed["alpha"], "wall_cap_s": embed["wall_cap_s"],
            "n_configs": len(expected["configs"]),
            "n_fix1_score_files": len(expected["score_files"]),
        },
        "metadata": meta,
    }


def parse_embed_from_main(main_path):
    text = Path(main_path).read_text(encoding="utf-8")
    m = re.search(r"^EMBED = json\.loads\((.*)\)$", text, flags=re.M)
    if not m:
        raise RuntimeError("embed_not_found")
    embed = json.loads(ast.literal_eval(m.group(1)))
    return embed


def payload_roundtrip(kernel_dir, module_dir=None):
    kdir = Path(kernel_dir)
    embed = parse_embed_from_main(kdir / "main.py")
    module_dir = Path(module_dir or _HERE).resolve()
    details = {}
    ok = True
    for rel, meta in embed.get("payload", {}).items():
        blob = zlib.decompress(base64.b64decode(meta["b64"]))
        got = sha256_bytes(blob)
        src = module_dir / rel
        if rel == "rob_engine.py":
            src = module_dir.parent / "rob" / "rob_engine.py"
        want = sha256_file(src)
        good = bool(got == meta["sha256"] == want)
        ok = ok and good
        details[rel] = {"ok": good, "bytes": len(blob), "sha256": got,
                        "module_sha256": want}
    return {"ok": bool(ok and details), "files": details}


def token_scan(paths, allow_hex40=()):
    allow = set(str(a).lower() for a in (allow_hex40 or ()))
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for q in sorted(p.rglob("*")):
                if q.is_file():
                    files.append(q)
        elif p.is_file():
            files.append(p)
        else:
            raise RuntimeError("token_scan_path_missing: %s" % p)
    hits = []
    scanned = 0
    for f in files:
        if f.name in SKIP_TOKEN_FILES:
            continue
        scanned += 1
        try:
            text = f.read_bytes().decode("utf-8", errors="ignore")
        except OSError:
            continue
        for pname, rx in TOKEN_PATTERNS.items():
            for m in rx.finditer(text):
                matched = m.group(0)
                if pname == "hex40" and matched.lower() in allow:
                    continue
                hits.append({"path": str(f), "pattern": pname,
                             "line": int(text.count("\n", 0, m.start())) + 1})
    return {
        "header": HEADER, "banner": BANNER, "stamp": STAMP,
        "task": TASK_ID, "created_utc": utc_now(),
        "files_scanned": int(scanned),
        "files_skipped_token_names": int(len(files) - scanned),
        "credential_hits": int(len(hits)),
        "hits": hits[:30],
        "token_files_opened": False,
        "patterns": sorted(TOKEN_PATTERNS.keys()),
    }


def dry_run(root, out_root, slug, module_dir=None):
    root = Path(root)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    kdir = out_root / "kernel"
    gate = build_freeze_gate(root)
    if not gate["ok"] or not gate["all_recorded_match"]:
        raise RuntimeError("freeze_gate_failed")
    expected = build_expected(root)
    rec = emit_kernel(
        kdir, slug=slug, expected=expected,
        protocol_sha256=gate["protocol_sha256"],
        freeze_sha256=gate["freeze_sha256"], freeze_gate=gate,
        module_dir=module_dir)
    with tempfile.TemporaryDirectory() as td:
        py_compile.compile(str(kdir / "main.py"),
                           cfile=os.path.join(td, "main.pyc"), doraise=True)
    meta = json.loads((kdir / "kernel-metadata.json").read_text(encoding="utf-8"))
    validate_kernel_metadata(meta)
    rt = payload_roundtrip(kdir, module_dir=module_dir)
    scan = token_scan([kdir, Path(__file__).resolve(),
                       _HERE / "fix5a_analysis.py", _HERE / "fix5a_kernel.py"])
    checks = {
        "compiles": True,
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
        "payload_roundtrip": bool(rt["ok"]),
        "credential_hits": int(scan["credential_hits"]),
        "n_configs": len(expected["configs"]),
        "n_fix1_score_files": len(expected["score_files"]),
        "freeze_verified": True,
        "protocol_sha256": gate["protocol_sha256"],
        "freeze_sha256": gate["freeze_sha256"],
    }
    checks["ok"] = bool(checks["compiles"] and checks["is_private"]
                        and checks["enable_gpu"] is False
                        and checks["enable_tpu"] is False
                        and checks["enable_internet"] is False
                        and checks["kernel_type"] == "script"
                        and checks["language"] == "python"
                        and checks["payload_roundtrip"]
                        and checks["credential_hits"] == 0
                        and checks["n_configs"] == 60
                        and checks["n_fix1_score_files"] == 60)
    record = {
        "task": TASK_ID, "header": HEADER, "banner": BANNER, "stamp": STAMP,
        "created_utc": utc_now(), "ok": checks["ok"],
        "dir": str(kdir), "kernel_slug": slug,
        "main_sha256": sha256_file(kdir / "main.py"),
        "metadata_sha256": sha256_file(kdir / "kernel-metadata.json"),
        "payload_pins": rec["payload_pins"],
        "checks": checks,
        "payload_roundtrip": rt,
        "token_scan": {"files_scanned": scan["files_scanned"],
                       "credential_hits": scan["credential_hits"]},
        "metadata": meta,
        "expected_pins": {
            "configs_sha256": sha256_bytes(canonical_json(
                expected["configs"]).encode("utf-8")),
            "protocol_bootstrap_sha256": sha256_bytes(canonical_json(
                expected["protocol_bootstrap"]).encode("utf-8")),
            "score_files_sha256": sha256_bytes(canonical_json(
                expected["score_files"]).encode("utf-8")),
            "fitzpatrick_missingness_sha256": sha256_bytes(canonical_json(
                expected["fitzpatrick_missingness"]).encode("utf-8")),
        },
    }
    write_json_atomic(out_root / "build_record.json", record)
    return record


# --------------------------------------------------------------------------- #
# Finalize: verify pulled VM outputs, copy, build tables
# --------------------------------------------------------------------------- #
def _find_pulled_files(pulled):
    pulled = Path(pulled)
    found = {}
    for p in pulled.rglob("*"):
        if p.is_file():
            found.setdefault(p.name, []).append(p)
    return found


def _fmt(x):
    if isinstance(x, bool) or x is None:
        return json.dumps(x) if x is not None else "null"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return repr(x)
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(_fmt(v) for v in x) + "]"
    return str(x)


def _ci_str(ci):
    if ci is None:
        return "none", "none"
    return _fmt(ci[0]), _fmt(ci[1])


def build_tables_md(results, results_rel, results_sha):
    lines = []
    lines.append("# Paper 0 -- p0-fix5a post-protocol tables")
    lines.append("")
    lines.append(HEADER)
    lines.append("")
    lines.append("Tier X: %s" % BANNER)
    lines.append("")
    lines.append("Stamp: %s" % STAMP)
    lines.append("")
    lines.append("Source for every number in this file: `%s` sha256 `%s`."
                 % (results_rel, results_sha))
    lines.append("All values are printed at full precision (Python repr of "
                 "float64; round-trips exactly to the JSON).")
    lines.append("")
    lines.append("## 1. C-on-all (Arm C refit on biopsied training rows, scored "
                 "on all images of all patients)")
    lines.append("")
    lines.append("| backbone | pooling | AUROC(C, all) point | CI low | CI high | "
                 "AUROC(C, biopsied) point | CI low | CI high | "
                 "Delta_select^C point | CI low | CI high | positive partitions | "
                 "paired diff (A-C) point | CI low | CI high | "
                 "AUC(pos vs removed) | AUC(pos vs retained) | "
                 "max armC check abs diff | Source |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    max_check = 0.0
    for key in sorted(results["item1_c_on_all"]):
        sec = results["item1_c_on_all"][key]
        est = sec["estimands"]
        a = est["auroc_C_all"]
        b = est["auroc_C_biopsied"]
        d = est["delta_select_C"]
        p = est["paired_diff_A_minus_C"]
        me = sec["mechanism"]
        pos = sec["checks"]["positive_partitions"]["delta_select_C"]
        a_lo, a_hi = _ci_str(a["ci"])
        b_lo, b_hi = _ci_str(b["ci"])
        d_lo, d_hi = _ci_str(d["ci"])
        p_lo, p_hi = _ci_str(p["ci"])
        ch = max(float(sec["config_checks"][s]["armC_auroc_abs_diff"])
                 for s in sec["config_checks"])
        max_check = max(max_check, ch)
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | `%s` sha256 `%s` |"
            % (sec["backbone"], sec["pooling"], _fmt(a["point"]), a_lo, a_hi,
               _fmt(b["point"]), b_lo, b_hi, _fmt(d["point"]), d_lo, d_hi,
               _fmt(pos), _fmt(p["point"]), p_lo, p_hi,
               _fmt(me["auc_pos_vs_removed_neg"]["point"]),
               _fmt(me["auc_pos_vs_retained_neg"]["point"]),
               _fmt(ch), results_rel, results_sha))
    lines.append("")
    lines.append("Arm C biopsied check (required to 1e-9) max abs diff over all 60 "
                 "configs: %s." % _fmt(max_check))
    lines.append("")
    lines.append("### Per-partition Delta_select^C and paired difference "
                 "(p0-split-01..10)")
    lines.append("")
    lines.append("| backbone | pooling | partition | AUROC(C, all) | "
                 "AUROC(C, biopsied) | Delta_select^C | paired diff (A-C) | Source |")
    lines.append("|---|---|---|---:|---:|---:|---:|---|")
    for key in sorted(results["item1_c_on_all"]):
        sec = results["item1_c_on_all"][key]
        est = sec["estimands"]
        for salt in sec["partition_salts"]:
            lines.append(
                "| %s | %s | %s | %s | %s | %s | %s | `%s` sha256 `%s` |"
                % (sec["backbone"], sec["pooling"], salt,
                   _fmt(est["auroc_C_all"]["per_partition_point"][salt]),
                   _fmt(est["auroc_C_biopsied"]["per_partition_point"][salt]),
                   _fmt(est["delta_select_C"]["per_partition_point"][salt]),
                   _fmt(est["paired_diff_A_minus_C"]["per_partition_point"][salt]),
                   results_rel, results_sha))
    lines.append("")
    lines.append("### Mechanism split for C by negative diagnosis (mean over "
                 "p0-split-01..10; C-all scores)")
    lines.append("")
    lines.append("| backbone | pooling | class | n retained | n removed | "
                 "AUC(pos vs retained) | AUC(pos vs removed) | Source |")
    lines.append("|---|---|---|---:|---:|---:|---:|---|")
    for key in sorted(results["item1_c_on_all"]):
        sec = results["item1_c_on_all"][key]
        bd = sec["mechanism"].get("by_negative_diagnosis") or {}
        for cls in sorted(bd):
            e = bd[cls]
            lines.append(
                "| %s | %s | %s | %s | %s | %s | %s | `%s` sha256 `%s` |"
                % (sec["backbone"], sec["pooling"], cls,
                   _fmt(e["n_retained"]), _fmt(e["n_removed"]),
                   _fmt(e["auc_pos_vs_retained"]),
                   _fmt(e["auc_pos_vs_removed"]),
                   results_rel, results_sha))
    lines.append("")
    lines.append("## 2. Pathway probe among negative patients (biopsied 1 vs "
                 "not biopsied 0)")
    lines.append("")
    sec2 = results["item2_pathway_probe"]
    lines.append("n patients %s (%s biopsied / %s not biopsied); feature sets; "
                 "Fitzpatrick NOT used." % (
                     _fmt(sec2["n_patients"]),
                     _fmt(sec2["n_biopsied_pathway_positive"]),
                     _fmt(sec2["n_not_biopsied_pathway_negative"])))
    lines.append("")
    lines.append("| feature set | patient-level AUROC point | CI low | CI high | "
                 "n_used | n_dropped | partitions above 0.5 | Source |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for name in sorted(sec2["feature_sets"]):
        e = sec2["feature_sets"][name]
        lo, hi = _ci_str(e["ci"])
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | `%s` sha256 `%s` |"
            % (name, _fmt(e["point"]), lo, hi, _fmt(e["n_used"]),
               _fmt(e["n_dropped"]), _fmt(e["n_partitions_above_half"]),
               results_rel, results_sha))
    lines.append("")
    lines.append("### Pathway probe per partition")
    lines.append("")
    lines.append("| feature set | partition | patient-level AUROC | Source |")
    lines.append("|---|---|---:|---|")
    for name in sorted(sec2["feature_sets"]):
        e = sec2["feature_sets"][name]
        for salt in sec2["partition_salts"]:
            lines.append(
                "| %s | %s | %s | `%s` sha256 `%s` |"
                % (name, salt, _fmt(e["per_partition_point"][salt]),
                   results_rel, results_sha))
    lines.append("")
    lines.append("### Fitzpatrick missingness table (copied from fix1-t8; NOT "
                 "used as a probe feature)")
    lines.append("")
    fz = sec2["fitzpatrick_missingness"]
    lines.append("Source: `%s` sha256 `%s`." % (
        fz["source_file"], fz["source_sha256"]))
    lines.append("")
    lines.append("| group | n patients | I | II | III | IV | V | VI | unknown | "
                 "inconsistent | Source |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for g in sorted(fz["groups"]):
        e = fz["groups"][g]
        cats = e["by_category"]
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | `%s` sha256 `%s` |"
            % (g, _fmt(e["n_patients"]), _fmt(cats.get("I", 0)),
               _fmt(cats.get("II", 0)), _fmt(cats.get("III", 0)),
               _fmt(cats.get("IV", 0)), _fmt(cats.get("V", 0)),
               _fmt(cats.get("VI", 0)), _fmt(cats.get("unknown", 0)),
               _fmt(cats.get("inconsistent", 0)),
               fz["source_file"], fz["source_sha256"]))
    lines.append("")
    lines.append("### Negative-patient feature diagnostics")
    lines.append("")
    diag = sec2["diagnostics"]
    lines.append("| diagnostic | value | Source |")
    lines.append("|---|---|---|")
    for k in sorted(diag):
        if isinstance(diag[k], str) or isinstance(diag[k], (dict, list)):
            continue
        lines.append("| %s | %s | `%s` sha256 `%s` |" % (
            k, _fmt(diag[k]), results_rel, results_sha))
    lines.append("")
    lines.append("## 3. Fixed-threshold operating point (mean over "
                 "p0-split-01..10)")
    lines.append("")
    for pooling in ("max", "mean"):
        lines.append("### Reference encoders, %s pooling" % pooling)
        lines.append("")
        lines.append("| backbone | mean threshold A | mean threshold A-restricted | "
                     "A sens @ A thr | A spec @ A thr | A-restricted sens @ A thr | "
                     "A-restricted spec @ A thr | retained-neg spec @ A thr | "
                     "A-restricted sens @ own thr | A-restricted spec @ own thr | "
                     "Source |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for bb in A.REFERENCE_BACKBONES:
            key = "%s__%s" % (bb, pooling)
            sec = results["item3_fixed_threshold_operating"][key]
            m = sec["mean_over_partitions"]
            lines.append(
                "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | `%s` sha256 `%s` |"
                % (bb, _fmt(m["mean_threshold_A"]),
                   _fmt(m["mean_threshold_A_restricted"]),
                   _fmt(m["arm_A_sensitivity_at_A_threshold"]),
                   _fmt(m["arm_A_specificity_at_A_threshold"]),
                   _fmt(m["arm_A_restricted_sensitivity_at_A_threshold"]),
                   _fmt(m["arm_A_restricted_specificity_at_A_threshold"]),
                   _fmt(m["retained_negatives_specificity_at_A_threshold"]),
                   _fmt(m["arm_A_restricted_sensitivity_at_own_threshold"]),
                   _fmt(m["arm_A_restricted_specificity_at_own_threshold"]),
                   results_rel, results_sha))
        lines.append("")
        lines.append("Per-partition mean thresholds and operating points (%s pooling):"
                     % pooling)
        lines.append("")
        lines.append("| backbone | partition | mean threshold A | "
                     "mean threshold A-restricted | A-restricted sens @ A thr | "
                     "A-restricted spec @ A thr | retained-neg spec @ A thr | "
                     "Source |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---|")
        for bb in A.REFERENCE_BACKBONES:
            key = "%s__%s" % (bb, pooling)
            sec = results["item3_fixed_threshold_operating"][key]
            pp = sec["per_partition"]
            for salt in sec["partition_salts"]:
                lines.append(
                    "| %s | %s | %s | %s | %s | %s | %s | `%s` sha256 `%s` |"
                    % (bb, salt, _fmt(pp["mean_threshold_A"][salt]),
                       _fmt(pp["mean_threshold_A_restricted"][salt]),
                       _fmt(pp["arm_A_restricted_sensitivity_at_A_threshold"][salt]),
                       _fmt(pp["arm_A_restricted_specificity_at_A_threshold"][salt]),
                       _fmt(pp["retained_negatives_specificity_at_A_threshold"][salt]),
                       results_rel, results_sha))
        lines.append("")
    lines.append("## Input source pins (sha256)")
    lines.append("")
    src = results["source_files"]
    lines.append("- metadata.csv: `%s` bytes %s sha256 `%s`" % (
        src["metadata"]["file"], _fmt(src["metadata"]["bytes"]),
        src["metadata"]["sha256"]))
    for bb in sorted(src["features"]):
        f = src["features"][bb]
        lines.append("- feature %s: `%s` bytes %s sha256 `%s`" % (
            bb, f["file"], _fmt(f["bytes"]), f["sha256"]))
    lines.append("- fix1 label-free score files: %d files, see "
                 "`fix5a_results.json` `source_files.fix1_score_files` "
                 "(sha256 per config id)" % len(src["fix1_score_files"]))
    lines.append("- fix1 config JSON aggregates: %d files, see "
                 "`source_files.fix1_config_aggregates`" %
                 len(src["fix1_config_aggregates"]))
    lines.append("- fix1 protocol bootstrap aggregates: "
                 "see `source_files.fix1_protocol_bootstrap_aggregates`")
    lines.append("- fix1-t8 Fitzpatrick missingness: `%s` sha256 `%s`" % (
        src["fix1_t8_fitzpatrick_missingness"]["source_file"],
        src["fix1_t8_fitzpatrick_missingness"]["source_sha256"]))
    lines.append("")
    return "\n".join(lines) + "\n"


def finalize(root, pulled, out_dir, kernel_slug, kernel_version,
             results_rel="runs/paper0/p0-fix5a/out/fix5a_results.json"):
    root = Path(root)
    pulled = Path(pulled)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = []
    found = _find_pulled_files(pulled)

    def locate(name, required=True):
        hits = found.get(name) or []
        if len(hits) == 0:
            if required:
                problems.append("missing_" + name)
            return None
        if len(hits) > 1:
            problems.append("duplicate_" + name)
        return hits[0]

    manifest_path = locate("fix5a_manifest.json")
    results_path = locate("fix5a_results.json")
    verify_path = locate("fix5a_verify.json")
    events_path = locate("fix5a_events.jsonl")
    if problems:
        raise RuntimeError("finalize_missing_files: %s" % problems[:8])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    results = json.loads(results_path.read_text(encoding="utf-8"))
    verify_doc = json.loads(verify_path.read_text(encoding="utf-8"))
    for label, doc in (("manifest", manifest), ("results", results),
                       ("verify", verify_doc)):
        if doc.get("header") != HEADER:
            problems.append(label + "_header_mismatch")
        if doc.get("task") != TASK_ID:
            problems.append(label + "_task_mismatch")
    if "pre-specified" in results_path.read_text(encoding="utf-8"):
        problems.append("results_contains_pre_specified")
    for label, doc in (("results", results), ("verify", verify_doc),
                       ("manifest", manifest)):
        agg = E.assert_aggregate_only(doc)
        if agg:
            problems.append("%s_not_aggregate_only:%d" % (label, len(agg)))
    # manifest file list verification
    listed = manifest.get("files") or {}
    pulled_by_rel = {}
    for p in pulled.rglob("*"):
        if p.is_file():
            pulled_by_rel[p.name] = p
    # score files must be named uniquely across dirs
    score_paths = {}
    for name, hits in found.items():
        if name.endswith(".csv.gz"):
            if len(hits) != 1:
                problems.append("duplicate_score_" + name)
            else:
                score_paths[name] = hits[0]
    verified_files = {}
    for rel, meta in sorted(listed.items()):
        name = Path(rel).name
        p = None
        if rel in found:
            p = found[rel][0]
        elif name in found and len(found[name]) == 1:
            p = found[name][0]
        if p is None:
            problems.append("manifest_file_missing:" + rel)
            continue
        size = int(p.stat().st_size)
        sha = sha256_file(p)
        if meta.get("bytes") is not None and size != int(meta["bytes"]):
            problems.append("manifest_bytes_mismatch:" + rel)
        if sha != str(meta.get("sha256", "")).lower():
            problems.append("manifest_sha_mismatch:" + rel)
        verified_files[rel] = {"bytes": size, "sha256": sha}
    for required in ("fix5a_results.json", "fix5a_verify.json",
                     "fix5a_events.jsonl"):
        if required not in listed:
            problems.append("manifest_missing_entry:" + required)
    # manifest results/verify hash fields
    if manifest.get("results_sha256") != sha256_file(results_path):
        problems.append("manifest_results_sha_field_mismatch")
    if manifest.get("verify_sha256") != sha256_file(verify_path):
        problems.append("manifest_verify_sha_field_mismatch")
    # verify record
    if verify_doc.get("full_precision_all_equal") is not True:
        problems.append("verify_full_precision_not_true")
    mand = verify_doc.get("mandatory_checks") or {}
    if mand.get("all_mandatory_checks_pass") is not True:
        problems.append("verify_mandatory_checks_not_pass")
    if (verify_doc.get("n_mismatches") or 0) != 0:
        problems.append("verify_has_mismatches")
    # mandatory booleans from the results document
    for key, sec in results["item1_c_on_all"].items():
        if not all(bool(ch.get("pass_within_1e_9"))
                   for ch in sec["config_checks"].values()):
            problems.append("armC_check_not_pass:" + key)
        if not all(bool(ch.get("lambda_C_matches_fix1"))
                   for ch in sec["config_checks"].values()):
            problems.append("lambda_C_check_not_pass:" + key)
        chk = sec["checks"].get("delta_select_A_vs_fix1_protocol_bootstrap") or {}
        if chk.get("pass_1e_9") is not True:
            problems.append("delta_select_A_bootstrap_check_not_pass:" + key)
        n_pos_parts = sec["checks"]["positive_partitions"]["delta_select_C"]
        if not (0 <= int(n_pos_parts) <= 10):
            problems.append("positive_partition_count_invalid:" + key)
    for key, sec in results["item3_fixed_threshold_operating"].items():
        if not all(bool(c.get("pass_within_1e_12"))
                   for c in sec["per_partition_checks"].values()):
            problems.append("item3_check_not_pass:" + key)
        if not all(bool(v) for k, v in sec["identities"].items()
                   if not k.endswith("_abs_diff_max")):
            problems.append("item3_identity_not_true:" + key)
    if results["item2_pathway_probe"].get("fitzpatrick_used") is not False:
        problems.append("item2_fitzpatrick_used_not_false")
    # score file schema checks
    expected_score_names = set()
    for key, sec in results["item1_c_on_all"].items():
        for cid, sf in sec["score_files"].items():
            bb, salt, pooling = cid.split("__")
            for arm, prefix in (("C_all", "call"), ("C_biopsied", "cbiop")):
                rel = "scores/%s__%s.csv.gz" % (prefix, cid)
                expected_score_names.add(rel)
                p = score_paths.get("%s__%s.csv.gz" % (prefix, cid))
                if p is None:
                    problems.append("score_file_missing:" + rel)
                    continue
                n_rows, ok = _verify_call_score_file(
                    p, arm=arm, partition=salt, pooling=pooling,
                    backbone=bb,
                    expected_rows=(E.N_PATIENTS if arm == "C_all"
                                   else E.N_BIOPSIED_PATIENTS))
                if not ok:
                    problems.append("score_file_invalid:" + rel)
    for fkey in results["item2_pathway_probe"]["score_files"]:
        name, salt = fkey.split("__", 1)
        rel = "scores/probe__%s__%s.csv.gz" % (name, salt)
        expected_score_names.add(rel)
        p = score_paths.get("probe__%s__%s.csv.gz" % (name, salt))
        if p is None:
            problems.append("score_file_missing:" + rel)
            continue
        n_rows, ok = _verify_probe_score_file(
            p, featureset=name, partition=salt, expected_rows=730)
        if not ok:
            problems.append("score_file_invalid:" + rel)
    listed_scores = {rel for rel in listed if rel.startswith("scores/")}
    if listed_scores != expected_score_names:
        problems.append("manifest_score_set_mismatch:%d_vs_%d" % (
            len(listed_scores), len(expected_score_names)))
    if problems:
        rec = {"header": HEADER, "banner": BANNER, "stamp": STAMP,
               "task": TASK_ID, "ok": False, "problems": problems[:40],
               "n_problems": len(problems)}
        write_json_atomic(out_dir / "finalize_record.json", rec)
        return rec
    # copy pulled files to out dir (atomic)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_out = out_dir / "scores"
    scores_out.mkdir(parents=True, exist_ok=True)
    for rel, meta in verified_files.items():
        name = Path(rel).name
        if name not in found or len(found[name]) != 1:
            problems.append("copy_source_ambiguous:" + rel)
            continue
        src = found[name][0]
        if rel.startswith("scores/"):
            dst = scores_out / name
        else:
            dst = out_dir / name
        tmp = str(dst) + ".tmp"
        shutil.copyfile(str(src), tmp)
        os.replace(tmp, str(dst))
    if problems:
        rec = {"header": HEADER, "banner": BANNER, "stamp": STAMP,
               "task": TASK_ID, "ok": False, "problems": problems[:40],
               "n_problems": len(problems)}
        write_json_atomic(out_dir / "finalize_record.json", rec)
        return rec
    # finalize manifest copy with kernel slug/version injected
    manifest_final = dict(manifest)
    manifest_final["kernel_slug"] = str(kernel_slug)
    manifest_final["kernel_version"] = int(kernel_version) if kernel_version is not None else None
    manifest_final["finalized_utc"] = utc_now()
    manifest_final["finalized_by"] = "p0-fix5a Mac finalize"
    write_json_atomic(out_dir / "fix5a_manifest.json", manifest_final)
    results_sha = sha256_file(out_dir / "fix5a_results.json")
    # tables JSON = exact copy of numeric sections + source tags (full precision)
    tables_obj = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
        "generated_utc": utc_now(),
        "source_file": results_rel,
        "source_sha256": results_sha,
        "source_inputs": results["source_files"],
        "cohort": results["cohort"],
        "item1_c_on_all": results["item1_c_on_all"],
        "item2_pathway_probe": results["item2_pathway_probe"],
        "item3_fixed_threshold_operating": results["item3_fixed_threshold_operating"],
    }
    tables_sha = write_json_atomic(out_dir / "fix5a_tables.json", tables_obj)
    md_text = build_tables_md(results, results_rel, results_sha)
    md_sha = write_text_atomic(out_dir / "fix5a_tables.md", md_text)
    finalize_record = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
        "created_utc": utc_now(), "ok": True, "problems": [],
        "kernel_slug": str(kernel_slug),
        "kernel_version": (int(kernel_version) if kernel_version is not None else None),
        "results_sha256": results_sha,
        "verify_sha256": sha256_file(out_dir / "fix5a_verify.json"),
        "manifest_sha256": sha256_file(out_dir / "fix5a_manifest.json"),
        "events_sha256": sha256_file(out_dir / "fix5a_events.jsonl"),
        "tables_json_sha256": tables_sha,
        "tables_md_sha256": md_sha,
        "files": verified_files,
        "n_files_verified": int(len(verified_files)),
        "n_score_files_verified": int(len(expected_score_names)),
        "n_numbers_checked_by_vm_verify": int(verify_doc.get("n_numbers_checked") or 0),
        "vm_verify_full_precision_all_equal": bool(
            verify_doc.get("full_precision_all_equal")),
        "vm_mandatory_checks": mand,
    }
    write_json_atomic(out_dir / "finalize_record.json", finalize_record)
    return finalize_record


def _verify_call_score_file(path, *, arm, partition, pooling, backbone,
                            expected_rows):
    try:
        with gzip.open(str(path), "rt", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            if tuple(header) != ("patient_id", "arm", "partition", "pooling",
                                 "backbone", "score"):
                return 0, False
            n = 0
            pids = set()
            for row in reader:
                if not row or all(not str(x).strip() for x in row):
                    continue
                if len(row) != 6:
                    return 0, False
                pid, a, part, pool, bb, sc = row
                if a != arm or part != partition or pool != pooling \
                        or bb != backbone:
                    return 0, False
                float(sc)
                pids.add(pid)
                n += 1
    except Exception:
        return 0, False
    return n, bool(n == expected_rows and len(pids) == n)


def _verify_probe_score_file(path, *, featureset, partition, expected_rows):
    try:
        with gzip.open(str(path), "rt", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            if tuple(header) != ("patient_id", "featureset", "partition",
                                 "score"):
                return 0, False
            n = 0
            pids = set()
            for row in reader:
                if not row or all(not str(x).strip() for x in row):
                    continue
                if len(row) != 4:
                    return 0, False
                pid, fs, part, sc = row
                if fs != featureset or part != partition:
                    return 0, False
                float(sc)
                pids.add(pid)
                n += 1
    except Exception:
        return 0, False
    return n, bool(n == expected_rows and len(pids) == n)


def verify_result_file(path):
    """Mac-side internal identity checks on a finalized results/tables JSON."""
    path = Path(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    if doc.get("header") != HEADER:
        problems.append("header_mismatch")
    if "pre-specified" in path.read_text(encoding="utf-8"):
        problems.append("contains_pre_specified")
    if doc.get("task") != TASK_ID:
        problems.append("task_mismatch")
    # internal identities for item1 and item3 (exact arithmetic from stored numbers)
    for key, sec in (doc.get("item1_c_on_all") or {}).items():
        est = sec["estimands"]
        d_pt = float(est["delta_select_C"]["point"])
        a_pt = float(est["auroc_C_all"]["point"])
        b_pt = float(est["auroc_C_biopsied"]["point"])
        if abs((a_pt - b_pt) - d_pt) > 1e-12:
            problems.append("delta_select_C_not_diff_of_means:" + key)
        A_pt = float(est["delta_select_A"]["point"])
        p_pt = float(est["paired_diff_A_minus_C"]["point"])
        if abs((A_pt - d_pt) - p_pt) > 1e-12:
            problems.append("paired_diff_not_point_difference:" + key)
        for salt in sec["partition_salts"]:
            a_s = float(est["auroc_C_all"]["per_partition_point"][salt])
            b_s = float(est["auroc_C_biopsied"]["per_partition_point"][salt])
            d_s = float(est["delta_select_C"]["per_partition_point"][salt])
            if abs((a_s - b_s) - d_s) > 1e-12:
                problems.append("per_partition_delta_C_mismatch:%s:%s" % (key, salt))
    for key, sec in (doc.get("item3_fixed_threshold_operating") or {}).items():
        m = sec["mean_over_partitions"]
        if abs(float(m["retained_negatives_specificity_at_A_threshold"])
               - float(m["arm_A_restricted_specificity_at_A_threshold"])) > 1e-12:
            problems.append("retained_specificity_not_AR_specificity:" + key)
        if abs(float(m["arm_A_restricted_sensitivity_at_A_threshold"])
               - float(m["arm_A_sensitivity_at_A_threshold"])) > 1e-12:
            problems.append("AR_sensitivity_not_A_sensitivity:" + key)
    return {"ok": len(problems) == 0, "problems": problems,
            "file_sha256": sha256_file(path)}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def cli_main(argv=None):
    ap = argparse.ArgumentParser(description="p0-fix5a Mac CLI")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--verify-result", action="store_true")
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--kernel-dir", default=None)
    ap.add_argument("--kernel-slug", default="fixed5a-cpu")
    ap.add_argument("--wall-cap-s", type=float, default=DEFAULT_WALL_CAP_S)
    ap.add_argument("--pulled", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--kernel-version", type=int, default=None)
    ap.add_argument("--paths", nargs="*", default=None)
    ap.add_argument("--scan-out", default=None)
    ap.add_argument("--allow-hex40", nargs="*", default=None)
    ap.add_argument("--result-file", default=None)
    ap.add_argument("--record-out", default=None)
    args = ap.parse_args(argv)
    root = find_repo_root()
    run_root = root / "runs" / "paper0" / "p0-fix5a"
    if args.dry_run:
        rec = dry_run(root, args.out_root or run_root, args.kernel_slug)
        print(canonical_json({"ok": rec["ok"],
                              "checks": rec["checks"]}))
        return 0 if rec["ok"] else 1
    if args.emit:
        out_root = Path(args.out_root) if args.out_root else run_root
        kdir = Path(args.kernel_dir) if args.kernel_dir else out_root / "kernel"
        gate = build_freeze_gate(root)
        expected = build_expected(root)
        rec = emit_kernel(
            kdir, slug=args.kernel_slug, expected=expected,
            protocol_sha256=gate["protocol_sha256"],
            freeze_sha256=gate["freeze_sha256"], freeze_gate=gate,
            wall_cap_s=args.wall_cap_s)
        write_json_atomic(out_root / "emit_record.json", rec)
        print(canonical_json({"ok": True, "kernel_slug": args.kernel_slug,
                              "main_sha256": rec["main_sha256"],
                              "metadata_sha256": rec["metadata_sha256"]}))
        return 0
    if args.finalize:
        rec = finalize(root, args.pulled or (run_root / "pulled"),
                       args.out or (run_root / "out"), args.kernel_slug,
                       args.kernel_version)
        print(canonical_json({"ok": rec["ok"],
                              "problems": rec.get("problems", [])[:10],
                              "n_files_verified": rec.get("n_files_verified")}))
        return 0 if rec["ok"] else 1
    if args.verify_result:
        p = Path(args.result_file) if args.result_file else (
            run_root / "out" / "fix5a_results.json")
        out = verify_result_file(p)
        print(canonical_json(out))
        return 0 if out["ok"] else 1
    if args.token_scan:
        paths = args.paths if args.paths else [
            str(_HERE), str(run_root), str(root / "runs" / "reports" / "p0-fix5a.md")]
        existing = [p for p in paths if Path(p).exists()]
        scan = token_scan(existing, allow_hex40=args.allow_hex40)
        if args.scan_out:
            write_json_atomic(args.scan_out, scan)
        print(canonical_json(scan))
        return 0 if scan["credential_hits"] == 0 else 1
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(cli_main())
