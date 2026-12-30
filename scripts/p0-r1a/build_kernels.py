#!/usr/bin/env python3
"""p0-r1a kernel builder (Mac side): concatenate common + body into a standalone kernel main.py.

Writes:
  runs/paper0/p0-r1a/kernel_<name>/{main.py,kernel-metadata.json}
  runs/paper0/p0-r1a/provenance_<name>.json  (sha256 of code, before launch)
"""
import argparse
import hashlib
import json
import os
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
RUNS = MEDCV / "runs" / "paper0" / "p0-r1a"

HEADER = ("REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before "
          "scoring; not registered)")

KERNELS = {
    "cohort": {
        "id": "p0author/p0-r1a-cohort",
        "title": "p0-r1a-cohort",
        "body": "cohort_body.py",
        "enable_gpu": False,
        "case": "cpu",
        "dataset_sources": ["p0author/medcv-exp2-dev-bundle-isic24-dinov2"],
        "session_timeout_seconds": 3600,
    },
    "feat": {
        "id": "p0author/p0-r1a-feat",
        "title": "p0-r1a-feat",
        "body": "feat_body.py",
        "enable_gpu": True,
        "case": "gpu",
        "dataset_sources": [
            "p0author/medcv-exp2-dev-bundle-isic24-dinov2",
            "p0author/wed4-b3-pad20-mirror",
            "p0author/p0-fix1-feat-dinov2ref",
            "p0author/p0-rob-feat-clip",
            "p0author/p0-rob-feat-convnext",
        ],
        "session_timeout_seconds": 7200,
    },
}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(name):
    k = KERNELS[name]
    common_src = (HERE / "r1a_common.py").read_text(encoding="utf-8")
    body_src = (HERE / k["body"]).read_text(encoding="utf-8")
    main_src = ("#!/usr/bin/env python3\n"
                '"""p0-r1a %s kernel (auto-generated from r1a_common.py + %s)."""\n'
                % (name, k["body"])) + common_src + "\n\n" + body_src
    out_dir = RUNS / ("kernel_" + name)
    out_dir.mkdir(parents=True, exist_ok=True)
    main_path = out_dir / "main.py"
    main_path.write_text(main_src, encoding="utf-8")
    meta = {
        "code_file": "main.py",
        "competition_sources": [],
        "dataset_sources": list(k["dataset_sources"]),
        "enable_gpu": bool(k["enable_gpu"]),
        "enable_internet": True,
        "enable_tpu": False,
        "id": k["id"],
        "is_private": True,
        "kernel_sources": [],
        "kernel_type": "script",
        "language": "python",
        "session_timeout_seconds": int(k["session_timeout_seconds"]),
        "title": k["title"],
    }
    meta_path = out_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    # compile check
    py_compile.compile(str(main_path), doraise=True)
    cache = out_dir / "__pycache__"
    if cache.is_dir():
        shutil.rmtree(cache)
    prov = {
        "header": HEADER,
        "stamp": "RESEARCH ONLY - NON-COMMERCIAL (part of ISIC 2020 is CC BY-NC)",
        "kernel": name,
        "kernel_id": k["id"],
        "built_utc": subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]).decode().strip(),
        "files": {
            "r1a_common.py": sha256_file(HERE / "r1a_common.py"),
            k["body"]: sha256_file(HERE / k["body"]),
            "main.py": sha256_file(main_path),
            "kernel-metadata.json": sha256_file(meta_path),
        },
        "main_bytes": os.path.getsize(main_path),
        "budget": {"gpu_h_total": 3.5, "cpu_h_total": 3.0},
        "protocol_sha256": "dd6d01a7522ef837273d5c8db2fa66c080b36aa7c66203e4f5891b18b1291b1b",
    }
    prov_path = RUNS / ("provenance_%s.json" % name)
    prov_path.write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"name": name, "main": str(main_path), "main_sha256": prov["files"]["main.py"],
                      "provenance": str(prov_path)}, indent=2))
    return prov


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel", choices=sorted(KERNELS))
    ap.add_argument("--slug", default=None)
    args = ap.parse_args()
    if args.slug:
        KERNELS[args.kernel] = dict(KERNELS[args.kernel],
                                    id="p0author/" + args.slug, title=args.slug)
    build(args.kernel)
