#!/usr/bin/env python3
"""Build the self-contained Colab script: r1a_common + feat_body (defs) + colab_body."""
import hashlib, json, os, py_compile, shutil, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
RUNS = MEDCV / "runs" / "paper0" / "p0-r1a"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(8 << 20), b""):
            h.update(c)
    return h.hexdigest()


def build():
    common = (HERE / "r1a_common.py").read_text(encoding="utf-8")
    feat = (HERE / "feat_body.py").read_text(encoding="utf-8")
    cut = feat.find('\nif __name__ == "__main__":')
    if cut > 0:
        feat = feat[:cut]
    body = (HERE / "colab_body.py").read_text(encoding="utf-8")
    src = ("#!/usr/bin/env python3\n"
           '"""p0-r1a Colab extraction script (auto-generated: common + feat defs + colab body)."""\n'
           + common + "\n\n" + feat + "\n\n" + body)
    out_dir = RUNS / "colab"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "r1a_colab.py"
    out.write_text(src, encoding="utf-8")
    py_compile.compile(str(out), doraise=True)
    cache = out_dir / "__pycache__"
    if cache.is_dir():
        shutil.rmtree(cache)
    prov = {
        "header": "REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)",
        "stamp": "RESEARCH ONLY - NON-COMMERCIAL (part of ISIC 2020 is CC BY-NC)",
        "built_utc": subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]).decode().strip(),
        "files": {
            "r1a_common.py": sha256_file(HERE / "r1a_common.py"),
            "feat_body.py": sha256_file(HERE / "feat_body.py"),
            "colab_body.py": sha256_file(HERE / "colab_body.py"),
            "r1a_colab.py": sha256_file(out),
        },
        "bytes": os.path.getsize(out),
        "budget": {"gpu_h_total": 3.5, "cpu_h_total": 3.0},
    }
    (RUNS / "provenance_colab.json").write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n")
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    build()
