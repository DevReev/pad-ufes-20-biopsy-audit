#!/usr/bin/env python3
"""r1b_cli.py -- Mac CLI for p0-r1b (emit kernels, code hash, token scan).

REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)
EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL

Reads only local code, aggregate pins and pulled aggregate outputs.  Never
reads dataset rows, labels, metadata, features or token files.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import py_compile
import re
import sys
import tempfile
import time
import zlib
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROB = _HERE.parent / "rob"
for _p in (str(_HERE), str(_ROB)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rob_engine as E  # noqa: E402
import r1b_core as C  # noqa: E402

TASK_ID = C.TASK_ID
HEADER = C.HEADER
BANNER = C.BANNER
STAMP = C.STAMP
USER = "p0author"
PAYLOAD_FILES = ("rob_engine.py", "r1b_solver.py", "r1b_core.py",
                 "r1b_engine.py", "r1b_kernel.py", "rehearse.py")

PAD_PINS = {
    "metadata": {"bytes": 316209,
                 "sha256": "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"},
    "dinov2ref": {"bytes": 7072020,
                  "sha256": "becf7696a3b45ac25030a3654e0645bdbbe9d800e7361bdbac1c3f3311f37632"},
}
EXPECTED_GAP_A = 0.10204131197633401
EXPECTED_GAP_C = 0.03319481515523185

KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""p0-r1b kernel (private Kaggle script; mode __MODE__).

REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)
Tier X: __BANNER__
Stamp:  __STAMP__
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import tempfile
import zlib

BANNER = __BANNER__
STAMP = __STAMP__
EMBED = json.loads(__EMBED__)


def _boot_payload():
    root = tempfile.mkdtemp(prefix="r1b_payload_")
    for rel, meta in EMBED["payload"].items():
        blob = zlib.decompress(base64.b64decode(meta["b64"]))
        if hashlib.sha256(blob).hexdigest() != meta["sha256"]:
            raise RuntimeError("payload_sha256_mismatch: " + rel)
        with open(os.path.join(root, rel), "wb") as fh:
            fh.write(blob)
    return root


def main():
    root = None
    try:
        root = _boot_payload()
        sys.path.insert(0, root)
        import r1b_kernel as K
        return int(K.kernel_main(EMBED))
    except Exception as exc:  # noqa: BLE001
        msg = "%s: %s" % (type(exc).__name__, str(exc))
        print(msg[:800], flush=True)
        try:
            work = os.environ.get("R1B_WORK_DIR", "/kaggle/working")
            with open(os.path.join(work, "r1b_boot_error.json"), "w",
                      encoding="utf-8") as fh:
                json.dump({"header": __HEADER__, "task": "p0-r1b",
                           "error": msg[:800]}, fh)
        except OSError:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
'''


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _b64_zlib(blob):
    return base64.b64encode(zlib.compress(blob, 9)).decode("ascii")


def write_json_atomic(path, obj):
    return C.write_json_atomic(path, obj)


def write_text_atomic(path, text):
    return C.write_text_atomic(path, text)


def _payload(module_dir=None):
    module_dir = Path(module_dir or _HERE).resolve()
    out = {}
    for rel in PAYLOAD_FILES:
        src = (module_dir.parent / "rob" / rel) if rel == "rob_engine.py" \
            else module_dir / rel
        blob = src.read_bytes()
        out[rel] = {"sha256": C.sha256_bytes(blob), "bytes": len(blob),
                    "b64": _b64_zlib(blob)}
    return out


def emit_kernel(kernel_dir, *, slug, mode, enable_gpu, datasets,
                wall_cap_s, extra_embed=None, title=None):
    kdir = Path(kernel_dir)
    kdir.mkdir(parents=True, exist_ok=True)
    payload = _payload()
    embed = {
        "header": HEADER, "banner": BANNER, "stamp": STAMP,
        "task": TASK_ID, "mode": str(mode),
        "kernel_slug": str(slug), "wall_cap_s": float(wall_cap_s),
        "payload": payload,
    }
    if extra_embed:
        embed.update(extra_embed)
    text = (KERNEL_TEMPLATE.replace("__MODE__", str(mode))
            .replace("__BANNER__", repr(BANNER))
            .replace("__STAMP__", repr(STAMP))
            .replace("__HEADER__", repr(HEADER))
            .replace("__EMBED__", repr(json.dumps(embed, sort_keys=True))))
    main_path = kdir / "main.py"
    write_text_atomic(main_path, text)
    meta = {
        "code_file": "main.py",
        "competition_sources": [],
        "dataset_sources": list(datasets),
        "enable_gpu": bool(enable_gpu),
        "enable_internet": False,
        "enable_tpu": False,
        "id": "%s/%s" % (USER, slug),
        "is_private": True,
        "kernel_sources": [],
        "kernel_type": "script",
        "language": "python",
        "session_timeout_seconds": max(1200, int(min(43200, wall_cap_s + 600))),
        "title": str(title or slug),
    }
    meta_path = kdir / "kernel-metadata.json"
    write_json_atomic(meta_path, meta)
    with tempfile.TemporaryDirectory() as td:
        py_compile.compile(str(main_path), cfile=os.path.join(td, "main.pyc"),
                           doraise=True)
    return {
        "header": HEADER, "task": TASK_ID, "created_utc": utc_now(),
        "kernel_slug": str(slug), "kernel_ref": "%s/%s" % (USER, slug),
        "mode": str(mode), "enable_gpu": bool(enable_gpu),
        "datasets": list(datasets),
        "main_sha256": C.sha256_file(main_path),
        "metadata_sha256": C.sha256_file(meta_path),
        "payload_pins": {k: {"sha256": v["sha256"], "bytes": v["bytes"]}
                         for k, v in payload.items()},
        "metadata": meta,
    }


def emit_stage1_pad(out_root, *, slug="p0-r1b-stage1-pad",
                    kernel_dir=None, wall_cap_s=2400):
    kdir = Path(kernel_dir or (Path(out_root) / "kernel_pad"))
    rec = emit_kernel(
        kdir, slug=slug, mode="pad_repro", enable_gpu=False,
        datasets=["%s/wed4-b3-pad20-mirror" % USER,
                  "%s/p0-fix1-feat-dinov2ref" % USER],
        wall_cap_s=wall_cap_s,
        extra_embed={
            "pad_metadata_pin": PAD_PINS["metadata"],
            "pad_feature_pin": PAD_PINS["dinov2ref"],
            "expected_gap_A": EXPECTED_GAP_A,
            "expected_gap_C": EXPECTED_GAP_C,
            "expected_gap_A_6dp": "0.102041",
            "expected_gap_C_6dp": "0.033195",
        })
    write_json_atomic(Path(out_root) / "pad_build_record.json", rec)
    return rec


def emit_stage1_agreement(out_root, *, slug="p0-r1b-stage1-agree",
                          kernel_dir=None, wall_cap_s=1800,
                          parts=None, enable_gpu=True, diagnose_scipy=False,
                          agreement_mode="all_penalties"):
    kdir = Path(kernel_dir or (Path(out_root) / "kernel_agree"))
    rec = emit_kernel(
        kdir, slug=slug, mode="agreement", enable_gpu=bool(enable_gpu),
        datasets=["%s/wed4-b3-pad20-mirror" % USER,
                  "%s/p0-fix1-feat-dinov2ref" % USER],
        wall_cap_s=wall_cap_s,
        extra_embed={
            "pad_metadata_pin": PAD_PINS["metadata"],
            "pad_feature_pin": PAD_PINS["dinov2ref"],
            "agreement_parts": list(parts or ["synthetic", "real"]),
            "diagnose_scipy": bool(diagnose_scipy),
            "agreement_mode": str(agreement_mode),
        })
    write_json_atomic(Path(out_root) / "agree_build_record.json", rec)
    return rec


def emit_stage2_shards(out_root, *, slug, kernel_dir, shards, datasets,
                       dataset_layout, n_draws=10, wall_cap_s=5400,
                       dataset_pins=None, extra=None, enable_gpu=True,
                       solver_mode="torch", device="auto"):
    rec = emit_kernel(
        kernel_dir, slug=slug, mode="shards", enable_gpu=bool(enable_gpu),
        datasets=datasets, wall_cap_s=wall_cap_s,
        extra_embed={
            "shards": shards, "n_draws": int(n_draws),
            "dataset_layout": dataset_layout,
            "dataset_pins": dataset_pins or {},
            "solver_mode": str(solver_mode),
            "device": str(device),
            "solver_opts": (extra or {}).get("solver_opts") or {},
            **({"drop_confirm_missing": True} if extra and extra.get(
                "drop_confirm_missing") else {}),
        })
    write_json_atomic(Path(out_root) / ("%s_build_record.json" % slug), rec)
    return rec


def emit_stage2_merge(out_root, *, slug, kernel_dir, datasets,
                      dataset_layout, n_draws_final=10, wall_cap_s=3600,
                      dataset_pins=None, workers=4, n_boot=None,
                      extra=None):
    embed = {
        "shards": [], "n_draws": int(n_draws_final),
        "n_draws_final": int(n_draws_final),
        "dataset_layout": dataset_layout,
        "dataset_pins": dataset_pins or {}, "workers": int(workers),
    }
    if n_boot is not None:
        embed["n_boot"] = int(n_boot)
    if extra:
        embed.update(extra)
    embed.setdefault("solver_opts", {})
    rec = emit_kernel(
        kernel_dir, slug=slug, mode="merge", enable_gpu=False,
        datasets=datasets, wall_cap_s=wall_cap_s, extra_embed=embed)
    write_json_atomic(Path(out_root) / ("%s_build_record.json" % slug), rec)
    return rec


def emit_rehearsal(out_root, *, slug="p0-r1b-rehearsal", kernel_dir,
                   phase="probe", n_draws=10, wall_cap_s=7200,
                   solver_opts=None, kill_after_tasks=6, kill_min_sec=20.0,
                   skip_clean=False, enable_gpu=True, device="auto",
                   solver_mode="torch"):
    dev = str(device)
    if dev == "auto":
        dev = "cuda" if enable_gpu else "cpu"
    rec = emit_kernel(
        kernel_dir, slug=slug, mode="rehearsal", enable_gpu=bool(enable_gpu),
        datasets=[], wall_cap_s=wall_cap_s,
        extra_embed={
            "rehearsal_phase": str(phase), "n_draws": int(n_draws),
            "solver_opts": solver_opts or {},
            "kill_after_tasks": int(kill_after_tasks),
            "kill_min_sec": float(kill_min_sec),
            "skip_clean": bool(skip_clean),
            "device": dev,
            "solver_mode": str(solver_mode),
        })
    write_json_atomic(Path(out_root) / ("rehearsal_%s_build_record.json" %
                                        phase), rec)
    return rec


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


def token_scan(paths):
    hits = []
    scanned = 0
    for p in paths:
        p = Path(p)
        files = [p] if p.is_file() else sorted(
            q for q in p.rglob("*") if q.is_file())
        for f in files:
            if f.name in SKIP_TOKEN_FILES or f.suffix in (".pyc", ".npz",
                                                          ".png", ".pdf"):
                continue
            try:
                if f.stat().st_size > 8 << 20:
                    continue
                text = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            scanned += 1
            for name, pat in TOKEN_PATTERNS.items():
                for m in pat.finditer(text):
                    hits.append({"file": str(f), "pattern": name,
                                 "start": int(m.start())})
    return {"scanned_files": scanned, "credential_hits": len(hits),
            "hits": hits[:20], "token_files_opened": False,
            "paths": [str(p) for p in paths]}


def code_hash(out_root, paths=None):
    files = []
    for name in PAYLOAD_FILES:
        p = (_HERE.parent / "rob" / name) if name == "rob_engine.py" \
            else _HERE / name
        files.append(p)
    if (_HERE / "r1b_cli.py").exists():
        files.append(_HERE / "r1b_cli.py")
    if (_HERE / "test_r1b.py").exists():
        files.append(_HERE / "test_r1b.py")
    if (_HERE / "colab_stage1_agreement_synth.py").exists():
        files.append(_HERE / "colab_stage1_agreement_synth.py")
    rows = [{"path": str(p.relative_to(_HERE.parent.parent.parent)),
             "bytes": int(p.stat().st_size),
             "sha256": C.sha256_file(p)} for p in files]
    combined = hashlib.sha256("".join(
        r["sha256"] for r in rows).encode("ascii")).hexdigest()
    doc = {"header": HEADER, "task": TASK_ID, "created_utc": utc_now(),
           "files": rows, "combined_sha256": combined,
           "note": ("code hash of stage-1 payload and tests before stage 2; "
                    "rob_engine.py is the shared immutable engine")}
    sha = write_json_atomic(Path(out_root) / "code_hash.json", doc)
    return doc, sha


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="runs/paper0/p0-r1b")
    ap.add_argument("--emit-pad", action="store_true")
    ap.add_argument("--emit-agreement", action="store_true")
    ap.add_argument("--agreement-parts", nargs="+", default=None)
    ap.add_argument("--agreement-cpu", action="store_true")
    ap.add_argument("--diagnose-scipy", action="store_true")
    ap.add_argument("--agreement-mode", default="all_penalties")
    ap.add_argument("--slug")
    ap.add_argument("--kernel-dir")
    ap.add_argument("--code-hash", action="store_true")
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--scan-paths", nargs="+")
    ap.add_argument("--scan-out")
    ap.add_argument("--emit-shards", action="store_true")
    ap.add_argument("--emit-merge", action="store_true")
    ap.add_argument("--emit-rehearsal", action="store_true")
    ap.add_argument("--rehearsal-phase", default="probe")
    ap.add_argument("--rehearsal-cpu", action="store_true")
    ap.add_argument("--shards-cpu", action="store_true")
    ap.add_argument("--solver-mode", default="torch")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--shards-json")
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--layout-json")
    ap.add_argument("--n-draws", type=int, default=10)
    ap.add_argument("--wall-cap-s", type=float, default=5400)
    args = ap.parse_args(argv)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if args.emit_pad:
        rec = emit_stage1_pad(out_root, slug=args.slug or
                              "p0-r1b-stage1-pad",
                              kernel_dir=args.kernel_dir)
        print(json.dumps({"ok": True, "kernel_dir": args.kernel_dir,
                          "main_sha256": rec["main_sha256"]}, sort_keys=True))
    if args.emit_agreement:
        rec = emit_stage1_agreement(
            out_root, slug=args.slug or "p0-r1b-stage1-agree",
            kernel_dir=args.kernel_dir, parts=args.agreement_parts,
            enable_gpu=not args.agreement_cpu,
            diagnose_scipy=args.diagnose_scipy,
            agreement_mode=args.agreement_mode)
        print(json.dumps({"ok": True, "kernel_dir": args.kernel_dir,
                          "main_sha256": rec["main_sha256"]}, sort_keys=True))
    if args.emit_shards:
        shards = json.loads(Path(args.shards_json).read_text())
        layout = json.loads(Path(args.layout_json).read_text())
        rec = emit_stage2_shards(
            out_root, slug=args.slug, kernel_dir=args.kernel_dir,
            shards=shards, datasets=args.datasets, dataset_layout=layout,
            n_draws=args.n_draws, wall_cap_s=args.wall_cap_s,
            enable_gpu=not args.shards_cpu, solver_mode=args.solver_mode,
            device=("cpu" if args.shards_cpu and args.device == "auto"
                    else args.device))
        print(json.dumps({"ok": True, "main_sha256": rec["main_sha256"]},
                         sort_keys=True))
    if args.emit_rehearsal:
        rec = emit_rehearsal(
            out_root, slug=args.slug or "p0-r1b-rehearsal",
            kernel_dir=args.kernel_dir, phase=args.rehearsal_phase,
            n_draws=args.n_draws, wall_cap_s=args.wall_cap_s,
            enable_gpu=not args.rehearsal_cpu,
            device=("cpu" if args.rehearsal_cpu else args.device),
            solver_mode=args.solver_mode)
        print(json.dumps({"ok": True, "main_sha256": rec["main_sha256"]},
                         sort_keys=True))
    if args.emit_merge:
        layout = json.loads(Path(args.layout_json).read_text())
        rec = emit_stage2_merge(
            out_root, slug=args.slug, kernel_dir=args.kernel_dir,
            datasets=args.datasets, dataset_layout=layout,
            n_draws_final=args.n_draws, wall_cap_s=args.wall_cap_s)
        print(json.dumps({"ok": True, "main_sha256": rec["main_sha256"]},
                         sort_keys=True))
    if args.code_hash:
        doc, sha = code_hash(out_root)
        print(json.dumps({"combined_sha256": doc["combined_sha256"],
                          "file": sha}, sort_keys=True))
    if args.token_scan:
        paths = args.scan_paths or [str(_HERE), str(out_root),
                                    "runs/reports/p0-r1b.md"]
        scan = token_scan(paths)
        if args.scan_out:
            write_json_atomic(args.scan_out, scan)
        print(json.dumps({"credential_hits": scan["credential_hits"],
                          "scanned_files": scan["scanned_files"]},
                         sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
