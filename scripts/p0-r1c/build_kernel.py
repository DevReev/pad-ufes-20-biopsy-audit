#!/usr/bin/env python3
"""Build the self-contained Kaggle CPU kernel package for p0-r1c.

Usage:
  python3 scripts/paper0/p0-r1c/build_kernel.py --out-dir runs/paper0/p0-r1c/kernel \
      [--sources owner/dataset ...]

Stage 1 writes the kernel and metadata template (sources may be empty); Stage 2
passes the p0-r1a handover dataset and the p0-r1b output dataset slugs.
The kernel is a copy of recheck_core.py (single file, no extra imports).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/paper0/p0-r1c/kernel")
    ap.add_argument("--sources", nargs="*", default=[],
                    help="Kaggle dataset sources, e.g. owner/p0-r1a owner/p0-r1b-out")
    ap.add_argument("--kernel-id", default="p0author/p0-r1c-recheck")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    core = os.path.join(here, "recheck_core.py")
    os.makedirs(args.out_dir, exist_ok=True)
    dst = os.path.join(args.out_dir, "kernel.py")
    shutil.copyfile(core, dst)
    os.chmod(dst, 0o755)
    metadata = {
        "id": args.kernel_id,
        "title": "p0-r1c independent recheck (PROTOCOL-R1)",
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": list(args.sources),
        "competition_sources": [],
        "kernel_sources": [],
    }
    meta_path = os.path.join(args.out_dir, "kernel-metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=1)
    with open(core, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    readme = os.path.join(args.out_dir, "README.md")
    with open(readme, "w", encoding="utf-8") as f:
        f.write("# p0-r1c recheck kernel\n\n")
        f.write("Header: REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)\n")
        f.write("Stamp: RESEARCH ONLY - NON-COMMERCIAL\n\n")
        f.write(f"kernel.py = copy of scripts/paper0/p0-r1c/recheck_core.py (sha256 {sha}).\n\n")
        f.write("Local synthetic test:\n")
        f.write("  python3 runs/paper0/p0-r1c/kernel/kernel.py --input-root <dir with "
                "r1_scores.npz, r1_results.json, cohort metadata> --out-dir <out> --synthetic\n\n")
        f.write("Kaggle CPU run (Stage 2, after p0-r1a dataset exists):\n")
        f.write("  kaggle kernels push -p runs/paper0/p0-r1c/kernel\n")
        f.write("  kaggle kernels status p0author/p0-r1c-recheck\n")
        f.write("  kaggle kernels output p0author/p0-r1c-recheck -p runs/paper0/p0-r1c/out\n\n")
        f.write("The kernel scans /kaggle/input recursively for r1_scores.npz, "
                "r1_results.json and a metadata file with patient/target/biopsied/source columns, "
                "writes /kaggle/working/out/recheck.json and recheck.md.  Set "
                "`--workers 4`? No: the script default workers=1; edit kernel.py call or run "
                "with a wrapper if multiprocessing is desired (recommended workers=4 for the "
                "full-size cohort: pass `--workers 4` only if launching via a custom command; "
                "Kaggle script kernels run kernel.py with no args, so worker count is set in "
                "main() default below).\n")
    print("wrote", dst, "sha256", sha)
    print("wrote", meta_path)
    print("wrote", readme)


if __name__ == "__main__":
    main()
