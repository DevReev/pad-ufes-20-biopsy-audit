#!/usr/bin/env python3
"""Main-VM sync: pull completed helper shards into /content/r1a_all/shards so the main job skips them.
Run ON the Colab VM. Reads the Kaggle token from a temp file, deletes it immediately."""
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile

MAIN_WORK = "/content/r1a_all"
SHARDS_DIR = os.path.join(MAIN_WORK, "shards")
HELPERS = ["g1a", "g1b", "c1", "c2", "c3"]
TAG_TITLES = {"g1a": "p0-r1a-shards-g1a", "g1b": "p0-r1a-shards-g1b",
              "c1": "p0-r1a-shards-c1", "c2": "p0-r1a-shards-c2",
              "c3": "p0-r1a-shards-c3"}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(8 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    tok_path = sys.argv[1]
    tok = open(tok_path, encoding="utf-8").read().strip()
    os.remove(tok_path)
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = tok
    env["KAGGLE_USERNAME"] = "p0author"

    def kag(args, timeout=600):
        r = subprocess.run(["kaggle"] + args, capture_output=True, text=True, env=env,
                           timeout=600)
        return r.returncode, r.stdout, r.stderr

    names = []
    with open(os.path.join(MAIN_WORK, "cohort", "cohort.csv"), encoding="utf-8") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        ni = head.index("image_name")
        names = [row[ni] for row in rd if row]
    shard_size = 500
    total_shards = (len(names) + shard_size - 1) // shard_size
    report = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "helpers": {}, "new_shards": [], "already": []}
    tmp_root = "/tmp/sync_helpers"
    os.makedirs(tmp_root, exist_ok=True)
    for tag in HELPERS:
        slug = "p0author/" + TAG_TITLES[tag]
        d = os.path.join(tmp_root, tag)
        rc, out, err = kag(["datasets", "files", slug, "--page-size", "200"])
        if rc != 0:
            report["helpers"][tag] = {"listed": False, "rc": rc}
            continue
        files = [ln.split()[0] for ln in out.splitlines()
                 if ln.strip() and ("shard_" in ln or "manifest.json" in ln)]
        shard_names = sorted(f for f in files if f.endswith(".npz"))
        if "manifest.json" not in files:
            report["helpers"][tag] = {"listed": True, "n_shard_files": len(shard_names),
                                      "manifest": False}
            continue
        os.makedirs(d, exist_ok=True)
        rc, o, e = kag(["datasets", "download", slug, "-f", "manifest.json", "-p", d,
                        "--unzip", "-q"])
        mp = os.path.join(d, "manifest.json")
        if rc != 0 or not os.path.isfile(mp):
            report["helpers"][tag] = {"listed": True, "manifest_download": False}
            continue
        man = json.load(open(mp))
        hinfo = {"listed": True, "done": man.get("done"), "complete_shards":
                 man.get("complete_shards", []), "n_files": len(shard_names),
                 "pulled": []}
        for s in man.get("complete_shards", []):
            fn = "shard_%04d.npz" % s
            dest = os.path.join(SHARDS_DIR, fn)
            if os.path.isfile(dest):
                hinfo["already"].append(s)
                continue
            rc, o, e = kag(["datasets", "download", slug, "-f", fn, "-p", d,
                            "--unzip", "-q"])
            src = os.path.join(d, fn)
            if rc != 0 or not os.path.isfile(src):
                hinfo.setdefault("errors", []).append("download failed " + fn)
                continue
            want = (man.get("files") or {}).get(fn, {}).get("sha256")
            got = sha256_file(src)
            if want != got:
                hinfo.setdefault("errors", []).append("sha mismatch " + fn)
                continue
            # row alignment check against the main cohort list
            try:
                import numpy as np
                sl = names[s * 500: min(len(names), (s + 1) * 500)]
                with np.load(src, allow_pickle=False) as z:
                    nm = [str(x) for x in z["image_name"].tolist()]
                    if nm != sl:
                        raise ValueError("image order mismatch")
                    for k, dim in (("embed_dinov2ref", 768), ("embed_clip", 768),
                                   ("embed_convnext", 1024)):
                        a = z[k]
                        if a.shape != (len(sl), dim) or a.dtype != np.float32 or not np.isfinite(a).all():
                            raise ValueError("array check " + k)
            except Exception as exc:  # noqa: BLE001
                hinfo.setdefault("errors", []).append("validate: %r" % (str(exc)[:120],))
                continue
            tmp_dest = dest + ".tmp"
            with open(tmp_dest, "wb") as fh:
                fh.write(open(src, "rb").read())
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_dest, dest)
            meta = {"shard": s, "n": len(sl), "sha256": got,
                    "bytes": os.path.getsize(src), "start": s * 500,
                    "end": s * 500 + len(sl), "source": "helper_" + tag,
                    "seconds": None, "gpu": -1, "utc": report["utc"]}
            with open(os.path.join(SHARDS_DIR, "shard_%04d.json" % s), "w") as fh:
                json.dump(meta, fh, indent=2, sort_keys=True)
            hinfo["pulled"].append(s)
            report["new_shards"].append(s)
            try:
                os.remove(src)
            except OSError:
                pass
        report["helpers"][tag] = hinfo
    report["shards_local_total"] = len([f for f in os.listdir(SHARDS_DIR)
                                        if f.endswith(".npz")])
    print("SYNC " + json.dumps(report, sort_keys=True))
    with open("/tmp/sync_last.json", "w") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
