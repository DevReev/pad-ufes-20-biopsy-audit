#!/usr/bin/env python3
"""Build Kaggle helper kernels (1 GPU + 3 CPU) for p0-r1a tail shards."""
import hashlib, json, os, py_compile, shutil, subprocess
from pathlib import Path
HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
RUNS = MEDCV / "runs" / "paper0" / "p0-r1a"

HELPERS = [
    {"tag": "g1", "slug": "p0-r1a-shards-g1", "device": "gpu", "gpu": True,
     "shards": "64,63,62,61,60,59,58,57,56,55,54,53", "wall_cap": 2400,
     "multi": [
        {"tag": "g1a", "shards": "64,62,60,58,56,54",
         "slug": "p0author/p0-r1a-shards-g1a"},
        {"tag": "g1b", "shards": "63,61,59,57,55,53",
         "slug": "p0author/p0-r1a-shards-g1b"}]},
    {"tag": "c1", "slug": "p0-r1a-shards-c1", "device": "cpu", "gpu": False,
     "shards": "52,51", "wall_cap": 900, "check": 0},
    {"tag": "c2", "slug": "p0-r1a-shards-c2", "device": "cpu", "gpu": False,
     "shards": "50,49", "wall_cap": 900, "check": 0},
    {"tag": "c3", "slug": "p0-r1a-shards-c3", "device": "cpu", "gpu": False,
     "shards": "48,47", "wall_cap": 900, "check": 0},
]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(8 << 20), b""):
            h.update(c)
    return h.hexdigest()


def build(h):
    common = (HERE / "r1a_common.py").read_text(encoding="utf-8")
    feat = (HERE / "feat_body.py").read_text(encoding="utf-8")
    colab = (HERE / "colab_body.py").read_text(encoding="utf-8")
    body = (HERE / "helper_body.py").read_text(encoding="utf-8")
    for name in ("feat", "colab"):
        pass
    cut = feat.find('\nif __name__ == "__main__":')
    if cut > 0:
        feat = feat[:cut]
    cut = colab.find('\nif __name__ == "__main__":')
    if cut > 0:
        colab = colab[:cut]
    if h.get("multi"):
        child_args = {}
        for i, ch in enumerate(h["multi"]):
            child_args[str(i)] = ["--tag", ch["tag"], "--shards", ch["shards"],
                                  "--slug", ch["slug"], "--device", h["device"],
                                  "--wall-cap", str(h["wall_cap"])]
        common_src = common + "\n\n" + feat + "\n\n" + colab + "\n\n" + body
        src = ("#!/usr/bin/env python3\n"
               '"""p0-r1a helper kernel %s (multi-GPU launcher, auto-generated)."""\n' % h["tag"]
               + common_src
               + "\n\nCHILD_ARGS = %r\n" % (child_args,)
               + 'if __name__ == "__main__":\n'
                 '    import os, subprocess, sys as _s\n'
                 '    os.makedirs("/kaggle/working/out", exist_ok=True)\n'
                 '    if "--child" in _s.argv:\n'
                 '        idx = _s.argv[_s.argv.index("--child") + 1]\n'
                 '        _s.exit(helper_main(CHILD_ARGS[idx]))\n'
                 '    procs = []\n'
                 '    for idx in sorted(CHILD_ARGS):\n'
                 '        env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"] = idx\n'
                 '        lf = open("/kaggle/working/out/child_%s.log" % idx, "ab")\n'
                 '        procs.append(subprocess.Popen([_s.executable, os.path.abspath(__file__), "--child", idx], env=env, stdout=lf, stderr=subprocess.STDOUT))\n'
                 '    rc = 0\n'
                 '    for p in procs:\n'
                 '        rc = p.wait() or rc\n'
                 '    _s.exit(rc)\n')
        d = RUNS / ("helper_" + h["tag"])
        d.mkdir(parents=True, exist_ok=True)
        mp = d / "main.py"
        mp.write_text(src, encoding="utf-8")
        meta = {"code_file": "main.py", "competition_sources": [],
                "dataset_sources": [], "enable_gpu": True,
                "enable_internet": True, "enable_tpu": False,
                "id": "p0author/" + h["slug"], "is_private": True,
                "kernel_sources": [], "kernel_type": "script", "language": "python",
                "session_timeout_seconds": 3600, "title": h["slug"]}
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
        py_compile.compile(str(mp), doraise=True)
        shutil.rmtree(d / "__pycache__", ignore_errors=True)
        return {"tag": h["tag"], "slug": h["slug"], "main_sha256": sha256_file(mp),
                "args": "multi-gpu children g1a/g1b", "bytes": os.path.getsize(mp)}

    args = "--tag %s --shards %s --slug p0author/%s --device %s --wall-cap %s" % (
        h["tag"], h["shards"], h["slug"], h["device"], h["wall_cap"])
    if h.get("check") is not None:
        args += " --check-shard %d" % int(h["check"])
    src = ("#!/usr/bin/env python3\n"
           '"""p0-r1a helper kernel %s (auto-generated)."""\n' % h["tag"]
           + common + "\n\n" + feat + "\n\n" + colab + "\n\n" + body
           + "\n\nif __name__ == \"__main__\":\n    import sys as _sys\n"
             "    _sys.exit(helper_main([%s]))\n" % ", ".join(repr(a) for a in args.split()))
    d = RUNS / ("helper_" + h["tag"])
    d.mkdir(parents=True, exist_ok=True)
    mp = d / "main.py"
    mp.write_text(src, encoding="utf-8")
    meta = {"code_file": "main.py", "competition_sources": [],
            "dataset_sources": [], "enable_gpu": bool(h["gpu"]),
            "enable_internet": True, "enable_tpu": False,
            "id": "p0author/" + h["slug"], "is_private": True,
            "kernel_sources": [], "kernel_type": "script", "language": "python",
            "session_timeout_seconds": 3600 if h["gpu"] else 2700,
            "title": h["slug"]}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    py_compile.compile(str(mp), doraise=True)
    shutil.rmtree(d / "__pycache__", ignore_errors=True)
    return {"tag": h["tag"], "slug": h["slug"], "main_sha256": sha256_file(mp),
            "args": args, "bytes": os.path.getsize(mp)}


if __name__ == "__main__":
    prov = {"built_utc": subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]).decode().strip(),
            "helpers": [build(h) for h in HELPERS]}
    (RUNS / "provenance_helpers.json").write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n")
    print(json.dumps(prov, indent=2))
