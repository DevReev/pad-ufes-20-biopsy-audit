#!/usr/bin/env python3
"""Build the p0-r1c stage-2 Kaggle CPU kernels.

Part A kernel: runs `recheck_core.py --part-a` on the mounted
p0author/p0-r1a-handover dataset and writes /kaggle/working/out/part_a.json.

Part B kernel: mounts p0-r1a-handover and the p0-r1b score dataset, verifies
scores/cohort/results sha256, and runs the independent recheck; writes
/kaggle/working/out/recheck.json and recheck.md.
Fill only: metadata dataset_sources second entry (--scores-slug) and
RESULTS_FILENAME (--results-file) if not r1_results.json.  --embed-results
embeds the results JSON with its sha256 assertion (used for part B).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "recheck_core.py")
P0_R1A = "p0author/p0-r1a-handover"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def build_part_a(out_root):
    out_dir = os.path.join(out_root, "part_a_kernel")
    os.makedirs(out_dir, exist_ok=True)
    with open(CORE, "r", encoding="utf-8") as f:
        code = f.read()
    tail_old = 'if __name__ == "__main__":\n    sys.exit(main())'
    tail_new = ('if __name__ == "__main__":\n'
                '    sys.exit(main(["--part-a", "--out-dir", "/kaggle/working/out"]))')
    if tail_old not in code:
        raise SystemExit("core tail not found")
    code_a = code.replace(tail_old, tail_new)
    kpath = os.path.join(out_dir, "kernel.py")
    with open(kpath, "w", encoding="utf-8") as f:
        f.write(code_a)
    meta = {
        "id": "p0author/p0-r1c-part-a-cohort-partitions-training-counts",
        "title": "p0-r1c part a cohort partitions training counts",
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": [P0_R1A],
        "competition_sources": [],
        "kernel_sources": [],
    }
    with open(os.path.join(out_dir, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("# p0-r1c part A kernel\n\n")
        f.write("REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)\n")
        f.write("RESEARCH ONLY - NON-COMMERCIAL\n\n")
        f.write("Mounts p0author/p0-r1a-handover, reads cohort.csv, writes "
                "/kaggle/working/out/part_a.json (aggregate counts only).\n")
        f.write(f"kernel.py sha256 {_sha256(kpath)}\n")
    return out_dir, kpath


def _part_b_wrapper(results_sha, scores_sha, cohort_sha, blob):
    lines = [blob[i:i + 100] for i in range(0, len(blob), 100)]
    blob_lit = "\n".join('    "' + ln + '"' for ln in lines)
    parts = []
    parts.append("\n\n# ---- P0_R1C part B wrapper: embedded results, sha assertions, entrypoint ----\n")
    parts.append("_P0_R1C_RESULTS_Z = (\n" + blob_lit + "\n)\n")
    parts.append('_P0_R1C_RESULTS_SHA = "' + results_sha + '"\n')
    parts.append('_P0_R1C_SCORES_SHA = "' + scores_sha + '"\n')
    parts.append('_P0_R1C_COHORT_SHA = "' + cohort_sha + '"\n\n')
    parts.append('''

def _p0r1c_partb_entry():
    import base64 as _b64
    import hashlib as _hl
    import os as _os
    import sys as _sys
    import tempfile as _tf
    import time as _tm
    import zlib as _zl
    t0 = _tm.time()

    def _sha(p):
        h = _hl.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    scores, mounted_results, meta = find_kaggle_inputs("/kaggle/input",
                                                       results_name=RESULTS_FILENAME)
    if not meta:
        print("p0-r1c BLOCKED: no cohort metadata (cohort.csv) under /kaggle/input")
        return 2
    if not scores:
        print("p0-r1c BLOCKED: no scores file under /kaggle/input")
        return 2
    got_scores = _sha(scores)
    print("scores_sha256", got_scores)
    if got_scores != _P0_R1C_SCORES_SHA:
        print("p0-r1c BLOCKED: scores sha256 mismatch")
        return 3
    got_cohort = _sha(meta)
    print("cohort_sha256", got_cohort)
    if _P0_R1C_COHORT_SHA and got_cohort != _P0_R1C_COHORT_SHA:
        print("p0-r1c BLOCKED: cohort sha256 mismatch")
        return 3
    raw = _zl.decompress(_b64.b64decode(_P0_R1C_RESULTS_Z))
    tmpdir = _tf.mkdtemp(prefix="p0r1c_results_")
    rpath = _os.path.join(tmpdir, RESULTS_FILENAME)
    with open(rpath, "wb") as fh:
        fh.write(raw)
    got_results = _sha(rpath)
    print("results_sha256", got_results)
    if got_results != _P0_R1C_RESULTS_SHA:
        print("p0-r1c BLOCKED: embedded results sha256 mismatch")
        return 3
    if mounted_results is not None:
        got_mounted = _sha(mounted_results)
        print("mounted_results_sha256", got_mounted)
        if got_mounted != _P0_R1C_RESULTS_SHA:
            print("p0-r1c BLOCKED: mounted results sha256 mismatch")
            return 3
    workers = min(4, _os.cpu_count() or 1)
    out = run_recheck(scores, rpath, meta, "/kaggle/working/out", tol=TOL,
                      workers=workers, synthetic=False, boot_draws=BOOT_DRAWS)
    print("p0-r1c verdict=%s checks=%d fail=%d unverifiable=%d runtime_s=%.1f" % (
        out["verdict"], out["summary"]["n_checks"], out["summary"]["n_fail"],
        out["summary"]["n_unverifiable"], _tm.time() - t0))
    for f in out["fails"]:
        print("FAIL", f.get("category"), f["check"])
    for w in out["warns"]:
        print("UNVERIFIABLE", w.get("category"), w["check"], str(w.get("detail", ""))[:240])
    return 0


if __name__ == "__main__":
    sys.exit(_p0r1c_partb_entry())
''')
    return "".join(parts)


def build_part_b(out_root, scores_slug="__P0_R1B_SCORES_SLUG__",
                 results_file="r1_results.json", embed_results=None,
                 results_sha="", scores_sha="", cohort_sha=""):
    out_dir = os.path.join(out_root, "part_b_kernel")
    os.makedirs(out_dir, exist_ok=True)
    with open(CORE, "r", encoding="utf-8") as f:
        code = f.read()
    code_b = code.replace(
        'RESULTS_FILENAME = "r1_results.json"',
        'RESULTS_FILENAME = "' + results_file + '"  # P0_R1C part B: fill if different\n'
        'SCORES_SLUG = "' + scores_slug + '"  # P0_R1C part B: fill via build script or metadata')
    if embed_results:
        raw = open(embed_results, "rb").read()
        got_sha = hashlib.sha256(raw).hexdigest()
        if results_sha and got_sha != results_sha:
            raise SystemExit("embedded results sha mismatch: %s != %s" % (got_sha, results_sha))
        blob = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
        tail = 'if __name__ == "__main__":\n    sys.exit(main())'
        if tail not in code_b:
            raise SystemExit("unexpected core tail for part B")
        code_b = code_b.replace(tail, _part_b_wrapper(results_sha, scores_sha,
                                                       cohort_sha, blob))
    kpath = os.path.join(out_dir, "kernel.py")
    with open(kpath, "w", encoding="utf-8") as f:
        f.write(code_b)
    meta = {
        "id": "p0author/p0-r1c-part-b-independent-recheck",
        "title": "p0-r1c part b independent recheck",
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": [P0_R1A, scores_slug],
        "competition_sources": [],
        "kernel_sources": [],
    }
    with open(os.path.join(out_dir, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("# p0-r1c part B kernel\n\n")
        f.write("REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)\n")
        f.write("RESEARCH ONLY - NON-COMMERCIAL\n\n")
        f.write("Mounts p0-r1a-handover for cohort.csv and the p0-r1b score dataset for "
                "r1_scores.npz; checks scores, cohort and embedded results sha256; writes "
                "/kaggle/working/out/recheck.json and recheck.md.\n")
        if embed_results:
            f.write("Results JSON is embedded (zlib+base64) with expected sha256 "
                    f"{results_sha}; scores sha256 {scores_sha}; cohort sha256 {cohort_sha}.\n")
        f.write(f"kernel.py sha256 {_sha256(kpath)}\n")
    return out_dir, kpath


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="runs/paper0/p0-r1c")
    ap.add_argument("--part", choices=["a", "b", "both"], default="both")
    ap.add_argument("--scores-slug", default="__P0_R1B_SCORES_SLUG__")
    ap.add_argument("--results-file", default="r1_results.json")
    ap.add_argument("--embed-results", default=None)
    ap.add_argument("--results-sha", default="")
    ap.add_argument("--scores-sha", default="")
    ap.add_argument("--cohort-sha", default="")
    args = ap.parse_args()
    if args.part in ("a", "both"):
        d, k = build_part_a(args.out_root)
        print("part A kernel:", d, "kernel.py sha256", _sha256(k))
    if args.part in ("b", "both"):
        d, k = build_part_b(args.out_root, args.scores_slug, args.results_file,
                            args.embed_results, args.results_sha, args.scores_sha,
                            args.cohort_sha)
        print("part B kernel:", d, "kernel.py sha256", _sha256(k))


if __name__ == "__main__":
    main()
