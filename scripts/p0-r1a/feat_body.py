# === feat_body.py: p0-r1a feature extraction (Kaggle GPU kernel body) ===
# Runs on the VM only.  Never writes dataset rows, ids or features to the Mac.

import sys
import shutil
import threading
import traceback
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

SHARD_SIZE = 500
BATCH_SIZE = 32
PUBLISH_INTERVAL_S = 180.0
WORKER_CODE_NAME = "worker_main.py"
PROOF_N_SHARDS = 2
PROOF_IMAGES_PER_SHARD = 6
PROOF_BATCH = 3
REEXTRACT_RULE = "p0-r1a-reextract-v1|sha256-salted-first-100"
PAD20_RULE = "p0-r1a-pad20-v1|sha256-salted-first-20"


def log(event, **kw):
    rec = {"utc": utcnow(), "event": event}
    rec.update(kw)
    print(json.dumps(rec, sort_keys=True, ensure_ascii=False), flush=True)


def find_input_file(name, root="/kaggle/input"):
    hits = []
    for r, _, files in os.walk(root):
        if name in files:
            hits.append(os.path.join(r, name))
    if not hits:
        return None
    hits.sort(key=lambda p: (len(p), p))
    return hits[0]


def kaggle_cli(args, timeout=900):
    import subprocess
    res = subprocess.run(["kaggle"] + list(args), capture_output=True, text=True,
                         timeout=timeout)
    return {"rc": res.returncode, "stdout": res.stdout[-4000:], "stderr": res.stderr[-2000:]}


def redact(text):
    out = text or ""
    for pat in (re.compile(r"hf_[A-Za-z0-9]{16,}"), re.compile(r"KGAT_[A-Za-z0-9_\-]{10,}"),
                re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"), re.compile(r"\bghp_[A-Za-z0-9]{16,}")):
        out = pat.sub("[redacted]", out)
    return out


def plan_images_only():
    """Kept image list derived exactly as the cohort step; labels are not read."""
    status, _, meta_bytes = http_get_retry(META_V2_URL, timeout=180)
    if len(meta_bytes) != META_V2_BYTES or sha256_bytes(meta_bytes) != META_V2_SHA256:
        raise ValueError("GroundTruth_v2 pin mismatch")
    # names-only parse: read only image_name, patient_id, lesion_id; ignore all label columns
    reader = csv.reader(io.StringIO(meta_bytes.decode("utf-8").lstrip("\ufeff")))
    header = next(reader)
    idx = {n: i for i, n in enumerate(header)}
    rows = []
    for raw in reader:
        if not raw or (len(raw) == 1 and raw[0].strip() == ""):
            continue
        rows.append({"image_name": str(raw[idx["image_name"]]).strip(),
                     "patient_id": str(raw[idx["patient_id"]]).strip(),
                     "lesion_id": str(raw[idx["lesion_id"]]).strip(),
                     "target": 0})
    status, _, dup_bytes = http_get_retry(DUPLICATES_URL, timeout=180)
    dup_pairs = parse_duplicates(dup_bytes.decode("utf-8"))
    bp = find_input_file(BUNDLE_MANIFEST_NAME)
    if not bp:
        raise FileNotFoundError("sealed manifest missing from /kaggle/input")
    b = open(bp, "rb").read()
    if sha256_bytes(b) != SEALED_MANIFEST_SHA256 or len(b) != SEALED_MANIFEST_BYTES:
        raise ValueError("bundle manifest pin mismatch")
    sealed = load_sealed_set(json.loads(b.decode("utf-8")))
    plan = build_plan(rows, dup_pairs, sealed)
    names = [r["image_name"] for r in plan["rows"]]
    return names, plan["stats"], {"duplicates_sha256": sha256_bytes(dup_bytes)}


def n_shards_for(n_images):
    return (n_images + SHARD_SIZE - 1) // SHARD_SIZE


def shard_slice(names, s):
    return names[s * SHARD_SIZE: min(len(names), (s + 1) * SHARD_SIZE)]


def shard_path(work, s):
    return os.path.join(work, "shards", "shard_%04d.npz" % s)


def shard_meta_path(work, s):
    return os.path.join(work, "shards", "shard_%04d.json" % s)


def validate_shard(path, expected_names):
    try:
        with np.load(path, allow_pickle=False) as z:
            need = ("embed_dinov2ref", "embed_clip", "embed_convnext", "image_name")
            if any(k not in z.files for k in need):
                return False
            n = len(expected_names)
            if z["embed_dinov2ref"].shape != (n, DINO["dim"]):
                return False
            if z["embed_clip"].shape != (n, CLIP["dim"]):
                return False
            if z["embed_convnext"].shape != (n, CONVNEXT["dim"]):
                return False
            for k in ("embed_dinov2ref", "embed_clip", "embed_convnext"):
                if z[k].dtype != np.float32 or not np.isfinite(z[k]).all():
                    return False
            names = [str(x) for x in z["image_name"].tolist()]
            if names != list(expected_names):
                return False
        return True
    except Exception:
        return False


def load_encoders(device="cuda:0"):
    import torch
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    from huggingface_hub import hf_hub_download
    from transformers import (AutoImageProcessor, Dinov2Model, CLIPImageProcessor,
                              CLIPVisionModel)
    import timm
    from safetensors.torch import load_file

    # DINOv2-B/14 reference
    p = hf_hub_download(DINO["model_id"], DINO["weight_file"], revision=DINO["revision"])
    if sha256_file(p) != DINO["weight_sha256"] or os.path.getsize(p) != DINO["weight_bytes"]:
        raise ValueError("dinov2 weight pin mismatch")
    dino_proc = AutoImageProcessor.from_pretrained(DINO["model_id"], revision=DINO["revision"])
    dino = Dinov2Model.from_pretrained(DINO["model_id"], revision=DINO["revision"])
    dino.eval().to(device)
    for par in dino.parameters():
        par.requires_grad_(False)

    # CLIP ViT-B/16
    p = hf_hub_download(CLIP["model_id"], CLIP["weight_file"], revision=CLIP["revision"])
    if sha256_file(p) != CLIP["weight_sha256"] or os.path.getsize(p) != CLIP["weight_bytes"]:
        raise ValueError("clip weight pin mismatch")
    clip_proc = CLIPImageProcessor.from_pretrained(CLIP["model_id"], revision=CLIP["revision"])
    clip = CLIPVisionModel.from_pretrained(CLIP["model_id"], revision=CLIP["revision"])
    clip.eval().to(device)
    for par in clip.parameters():
        par.requires_grad_(False)

    # ConvNeXt-Base
    p = hf_hub_download(CONVNEXT["model_id"], CONVNEXT["weight_file"],
                        revision=CONVNEXT["revision"])
    if sha256_file(p) != CONVNEXT["weight_sha256"] or os.path.getsize(p) != CONVNEXT["weight_bytes"]:
        raise ValueError("convnext weight pin mismatch")
    conv = timm.create_model(CONVNEXT["model_name"], pretrained=False)
    state = load_file(p)
    conv.load_state_dict(state, strict=True)
    conv.eval().to(device)
    for par in conv.parameters():
        par.requires_grad_(False)
    data_config = timm.data.resolve_model_data_config(conv)
    conv_tf = timm.data.create_transform(**data_config, is_training=False)
    pre = {
        "dinov2_processor": json.loads(dino_proc.to_json_string()) if hasattr(dino_proc, "to_json_string") else str(dino_proc.to_dict()),
        "clip_processor": json.loads(clip_proc.to_json_string()) if hasattr(clip_proc, "to_json_string") else str(clip_proc.to_dict()),
        "convnext_data_config": {k: (v if isinstance(v, (int, float, str, list, tuple, dict, type(None))) else str(v)) for k, v in data_config.items()},
        "convnext_transform_class": type(conv_tf).__name__,
    }
    return {
        "device": device,
        "dino_proc": dino_proc, "dino": dino,
        "clip_proc": clip_proc, "clip": clip,
        "conv": conv, "conv_tf": conv_tf,
        "preprocessing": pre,
        "versions": {
            "python": sys.version.split()[0],
            "torch": getattr(torch, "__version__", None),
            "transformers": getattr(__import__("transformers"), "__version__", None),
            "timm": getattr(timm, "__version__", None),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cuda_device_count": torch.cuda.device_count(),
        },
    }


def encode_batch(enc, pil_images):
    import torch
    with torch.no_grad():
        inp = enc["dino_proc"](images=pil_images, return_tensors="pt")
        pv = inp["pixel_values"].to(enc["device"])
        e_d = enc["dino"](pixel_values=pv).pooler_output.detach().to(torch.float32).cpu().numpy()
        del pv
        inp = enc["clip_proc"](images=pil_images, return_tensors="pt")
        pv = inp["pixel_values"].to(enc["device"])
        e_c = enc["clip"](pixel_values=pv).pooler_output.detach().to(torch.float32).cpu().numpy()
        del pv
        tens = torch.stack([enc["conv_tf"](im) for im in pil_images], dim=0).to(enc["device"])
        feats = enc["conv"].forward_features(tens)
        e_x = enc["conv"].forward_head(feats, pre_logits=True).detach().to(torch.float32).cpu().numpy()
    return e_d.astype(np.float32), e_c.astype(np.float32), e_x.astype(np.float32)


class ReaderPool:
    def __init__(self, url=JPEG_ZIP_URL, timeout=60.0):
        self.url = url
        self.timeout = timeout
        self.local = threading.local()

    def get(self):
        rf = getattr(self.local, "rf", None)
        if rf is None:
            rf = HttpRangeFile(self.url, timeout=self.timeout)
            self.local.rf = rf
        return rf


def decode_stem(pool, entries, stem):
    from PIL import Image
    rf = pool.get()
    raw = fetch_member(rf, entries[stem])
    im = Image.open(io.BytesIO(raw))
    if im.mode != "RGB":
        im = im.convert("RGB")
    im.load()
    return im


def _prep_one(enc, im):
    """Exact per-image preprocessing for all three encoders (same processors/transforms)."""
    import torch
    with torch.no_grad():
        d = enc["dino_proc"](images=[im], return_tensors="pt")["pixel_values"][0]
        c = enc["clip_proc"](images=[im], return_tensors="pt")["pixel_values"][0]
        x = enc["conv_tf"](im)
    return d, c, x


def _fetch_prep(pool, entries, stem, enc):
    from PIL import Image
    rf = pool.get()
    raw = fetch_member(rf, entries[stem])
    im = Image.open(io.BytesIO(raw))
    if im.mode != "RGB":
        im = im.convert("RGB")
    im.load()
    d, c, x = _prep_one(enc, im)
    im.close()
    return d, c, x


def encode_prepped(enc, D, C, X):
    import torch
    dev = enc["device"]
    with torch.no_grad():
        ed = enc["dino"](pixel_values=D.to(dev)).pooler_output.detach().to(torch.float32).cpu().numpy()
        ec = enc["clip"](pixel_values=C.to(dev)).pooler_output.detach().to(torch.float32).cpu().numpy()
        tens = X.to(dev)
        feats = enc["conv"].forward_features(tens)
        ex = enc["conv"].forward_head(feats, pre_logits=True).detach().to(torch.float32).cpu().numpy()
    return ed.astype(np.float32), ec.astype(np.float32), ex.astype(np.float32)


def process_shard(work, enc, gpu_idx, s, names, entries, pool, threads, timing):
    import queue as _queue
    import torch
    sl = shard_slice(names, s)
    n = len(sl)
    os.makedirs(os.path.join(work, "shards"), exist_ok=True)
    e_d = np.zeros((n, DINO["dim"]), dtype=np.float32)
    e_c = np.zeros((n, CLIP["dim"]), dtype=np.float32)
    e_x = np.zeros((n, CONVNEXT["dim"]), dtype=np.float32)
    q = _queue.Queue(maxsize=2)
    err = []
    batches = [(off, sl[off:off + BATCH_SIZE]) for off in range(0, n, BATCH_SIZE)]

    def producer():
        try:
            ex = ThreadPoolExecutor(max_workers=threads)
            for off, bn in batches:
                futs = [ex.submit(_fetch_prep, pool, entries, nm, enc) for nm in bn]
                res = [f.result(timeout=600) for f in futs]
                D = torch.stack([r[0] for r in res], dim=0)
                C = torch.stack([r[1] for r in res], dim=0)
                X = torch.stack([r[2] for r in res], dim=0)
                q.put((off, D, C, X))
            ex.shutdown(wait=False)
            q.put(None)
        except Exception as exc:  # noqa: BLE001
            err.append(repr(exc)[:300])
            q.put(None)

    th = threading.Thread(target=producer, daemon=True)
    th.start()
    while True:
        item = q.get()
        if item is None:
            break
        off, D, C, X = item
        d, c, x = encode_prepped(enc, D, C, X)
        cnt = int(d.shape[0])
        e_d[off:off + cnt] = d
        e_c[off:off + cnt] = c
        e_x[off:off + cnt] = x
    th.join(timeout=10)
    if err:
        raise RuntimeError("fetch/decode/prep failed: " + err[0])
    path = shard_path(work, s)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, embed_dinov2ref=e_d, embed_clip=e_c, embed_convnext=e_x,
             image_name=np.array(sl), shard_index=np.int64(s),
             start=np.int64(s * SHARD_SIZE), end=np.int64(s * SHARD_SIZE + n),
             header=np.array(HEADER), stamp=np.array(STAMP))
    with open(tmp, "r+b") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    sh = sha256_file(path)
    meta = {"shard": s, "n": n, "sha256": sh, "bytes": os.path.getsize(path),
            "start": s * SHARD_SIZE, "end": s * SHARD_SIZE + n,
            "seconds": round(time.time() - timing["t0"], 3), "gpu": gpu_idx,
            "utc": utcnow()}
    write_json_atomic(shard_meta_path(work, s), meta)
    return meta


def proof_entry(argv):
    """Synthetic resume proof with the real encoders on synthetic PIL images."""
    import numpy as np
    from PIL import Image
    mode = argv[0]  # --proof-clean | --proof-kill | --proof-resume
    work = argv[argv.index("--work") + 1]
    gpu = int(argv[argv.index("--gpu") + 1])
    torch_gpu = gpu
    device = "cuda:%d" % torch_gpu
    pdir = os.path.join(work, "proof")
    os.makedirs(pdir, exist_ok=True)
    enc = load_encoders(device)
    rng = np.random.default_rng(20261229)
    imgs = [Image.fromarray(rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8))
            for _ in range(PROOF_N_SHARDS * PROOF_IMAGES_PER_SHARD)]
    outdir = pdir
    shard_files = [os.path.join(pdir, "shard_%d.npz" % s) for s in range(PROOF_N_SHARDS)]

    def one_shard(s):
        chunk = imgs[s * PROOF_IMAGES_PER_SHARD:(s + 1) * PROOF_IMAGES_PER_SHARD]
        ds, cs, xs = [], [], []
        for j in range(0, len(chunk), PROOF_BATCH):
            d, c, x = encode_batch(enc, chunk[j:j + PROOF_BATCH])
            ds.append(d); cs.append(c); xs.append(x)
        arr = {"embed_dinov2ref": np.concatenate(ds).astype(np.float32),
               "embed_clip": np.concatenate(cs).astype(np.float32),
               "embed_convnext": np.concatenate(xs).astype(np.float32)}
        p = shard_files[s]
        tmp = p + ".tmp.npz"
        np.savez(tmp, **arr)
        os.replace(tmp, p)
        return sha256_file(p)

    if mode == "--proof-clean":
        shas = [one_shard(s) for s in range(PROOF_N_SHARDS)]
        write_json_atomic(os.path.join(pdir, "clean_hashes.json"),
                          {"shas": shas, "utc": utcnow()})
        return 0
    if mode == "--proof-kill":
        # kill ourselves (real forced kill, rc 137) right after shard 0 is checkpointed
        one_shard(0)
        os._exit(137)
    if mode == "--proof-resume":
        skipped = []
        if os.path.isfile(shard_files[0]) and os.path.isfile(os.path.join(pdir, "shard_0.npz")):
            skipped.append(0)
        shas = [sha256_file(shard_files[0]) if 0 in skipped else one_shard(0)]
        shas.append(one_shard(1))
        write_json_atomic(os.path.join(pdir, "resume_hashes.json"),
                          {"shas": shas, "skipped": skipped, "utc": utcnow()})
        return 0
    return 2


def worker_entry(argv):
    import numpy as np
    from PIL import Image
    work = argv[argv.index("--work") + 1]
    gpu = int(argv[argv.index("--gpu") + 1])
    nw = int(argv[argv.index("--n-workers") + 1])
    os.makedirs(os.path.join(work, "shards"), exist_ok=True)
    t0 = time.time()
    print(json.dumps({"event": "worker_start", "gpu": gpu, "utc": utcnow()}), flush=True)
    names, stats, _ = plan_images_only()
    total_shards = n_shards_for(len(names))
    device = "cuda:0"
    enc = load_encoders(device)
    t_models = time.time() - t0
    rf = HttpRangeFile(JPEG_ZIP_URL)
    zinfo = parse_central_directory(rf)
    entries = image_entry_index(zinfo["entries"])
    rf.close()
    missing = [nm for nm in names if nm not in entries]
    if missing:
        raise ValueError("zip entries missing for %d images" % len(missing))
    ncpu = os.cpu_count() or 4
    threads = max(2, min(12, ((ncpu + nw - 1) // nw) * 2))
    pool = ReaderPool()
    progress_path = os.path.join(work, "progress_%d.jsonl" % gpu)
    done = {"gpu": gpu, "n_workers": nw, "total_shards": total_shards,
            "skipped": [], "computed": [], "failed": [], "model_load_s": round(t_models, 3)}
    my = [s for s in range(total_shards) if s % nw == gpu]
    write_json_atomic(os.path.join(work, "worker_%d_start.json" % gpu),
                      {"gpu": gpu, "total_shards": total_shards, "my_shards": len(my),
                       "model_load_s": round(t_models, 3), "threads": threads,
                       "utc": utcnow(), "preprocessing": enc["preprocessing"],
                       "versions": enc["versions"]})
    for s in my:
        sl = shard_slice(names, s)
        if os.path.isfile(shard_path(work, s)) and validate_shard(shard_path(work, s), sl):
            done["skipped"].append(s)
            with open(progress_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"event": "shard_skipped", "gpu": gpu, "shard": s,
                                     "sha256": sha256_file(shard_path(work, s)),
                                     "utc": utcnow()}) + "\n")
                fh.flush(); os.fsync(fh.fileno())
            continue
        if os.path.isfile(shard_path(work, s)):
            os.remove(shard_path(work, s))
        timing = {"t0": time.time()}
        try:
            meta = process_shard(work, enc, gpu, s, names, entries, pool, threads, timing)
            done["computed"].append(s)
            with open(progress_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"event": "shard_done", "gpu": gpu, "shard": s,
                                     "sha256": meta["sha256"], "n": meta["n"],
                                     "seconds": meta["seconds"], "utc": utcnow()}) + "\n")
                fh.flush(); os.fsync(fh.fileno())
        except Exception as exc:  # noqa: BLE001
            done["failed"].append({"shard": s, "error": repr(exc)[:300]})
            with open(progress_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"event": "shard_failed", "gpu": gpu, "shard": s,
                                     "error": repr(exc)[:300], "utc": utcnow()}) + "\n")
                fh.flush(); os.fsync(fh.fileno())
            raise
    done["elapsed_s"] = round(time.time() - t0, 3)
    write_json_atomic(os.path.join(work, "worker_%d_done.json" % gpu), done)
    print(json.dumps({"event": "worker_done", **done}), flush=True)
    return 0


# --------------------------------------------------------------------------- #
# Publishing helpers (private datasets)
# --------------------------------------------------------------------------- #
def dataset_metadata(slug, title, subtitle, description, licences):
    return {"id": slug, "title": title, "subtitle": subtitle,
            "description": description, "isPrivate": True, "licenses": licences}


def dataset_exists(slug):
    r = kaggle_cli(["datasets", "status", slug])
    return r["rc"] == 0


def _find_file(root, name):
    for r, _, files in os.walk(root):
        if name in files:
            return os.path.join(r, name)
    return None


def publish_private(stage_dir, slug, title, message, expected_sizes, verify_files=(),
                    attempts=8, sleep_s=5.0):
    """Create or version a private dataset; verify privacy and file bytes by download."""
    rec = {"ok": False, "slug": slug, "utc": utcnow(), "attempts": 0, "errors": []}
    existed = dataset_exists(slug)
    meta = dataset_metadata(
        slug, title, "p0-r1a private research dataset (research only, non-commercial)",
        "%s\n%s\np0-r1a intermediate/final handover data. Private; never public."
        % (HEADER, STAMP), [{"name": "other"}])
    write_json_atomic(os.path.join(stage_dir, "dataset-metadata.json"), meta)
    if existed:
        res = kaggle_cli(["datasets", "version", "-p", stage_dir, "--dir-mode", "zip",
                          "-m", message, "-q"])
        rec["action"] = "version"
    else:
        res = kaggle_cli(["datasets", "create", "-p", stage_dir, "--dir-mode", "zip", "-q"])
        rec["action"] = "create"
    rec["rc"] = res["rc"]
    rec["tail"] = redact((res["stdout"] + "\n" + res["stderr"])[-500:])
    if res["rc"] != 0:
        rec["errors"].append("create/version rc=%d" % res["rc"])
        return rec
    want = {}
    for fn in verify_files:
        fp = os.path.join(stage_dir, fn)
        if not os.path.isfile(fp):
            rec["errors"].append("local verify file missing " + fn)
            return rec
        want[fn] = sha256_file(fp)
    for attempt in range(int(attempts)):
        rec["attempts"] = attempt + 1
        errs = []
        priv = None
        vdir = os.path.join(stage_dir, "verify_meta")
        shutil.rmtree(vdir, ignore_errors=True)
        os.makedirs(vdir, exist_ok=True)
        mres = kaggle_cli(["datasets", "metadata", slug, "-p", vdir])
        mp = os.path.join(vdir, "dataset-metadata.json")
        if mres["rc"] == 0 and os.path.isfile(mp):
            def _find_priv(node, depth=0):
                if depth > 6:
                    return None
                if isinstance(node, dict):
                    if "isPrivate" in node:
                        return bool(node["isPrivate"])
                    for v in node.values():
                        rr = _find_priv(v, depth + 1)
                        if rr is not None:
                            return rr
                elif isinstance(node, list):
                    for v in node:
                        rr = _find_priv(v, depth + 1)
                        if rr is not None:
                            return rr
                return None
            try:
                priv = _find_priv(json.load(open(mp)))
            except Exception:
                priv = None
        if priv is not True:
            errs.append("metadata privacy not confirmed")
        checked = {}
        for fn, want_sha in want.items():
            dd = os.path.join(stage_dir, "verify_dl")
            shutil.rmtree(dd, ignore_errors=True)
            os.makedirs(dd, exist_ok=True)
            r4 = kaggle_cli(["datasets", "download", slug, "-f", fn, "-p", dd,
                             "--unzip", "-q"])
            pth = os.path.join(dd, fn) if r4["rc"] == 0 else None
            if pth and not os.path.isfile(pth):
                pth = _find_file(dd, fn)
            if not pth or not os.path.isfile(pth):
                errs.append("not downloadable: " + fn)
                checked[fn] = None
            else:
                got = sha256_file(pth)
                checked[fn] = got
                if got != want_sha:
                    errs.append("sha mismatch: " + fn)
        rec["isPrivate"] = priv
        rec["download_verify"] = {k: (v == want[k]) for k, v in checked.items()}
        if not errs:
            lst = kaggle_cli(["datasets", "files", slug, "--page-size", "200"])
            listing = lst["stdout"] + lst["stderr"]
            rec["files_listing_rc"] = lst["rc"]
            rec["listing_has_all"] = all(os.path.basename(k) in listing
                                         for k in expected_sizes)
            rec["listing_note"] = redact(listing[-400:])
        rec["errors"] = errs
        if not errs:
            rec["ok"] = True
            break
        if attempt + 1 < attempts:
            time.sleep(sleep_s)
    return rec


def shard_manifest(work, names, total_shards, extra=None):
    files = {}
    done_shards = []
    for s in range(total_shards):
        p = shard_path(work, s)
        mp = shard_meta_path(work, s)
        if os.path.isfile(p) and os.path.isfile(mp):
            meta = json.load(open(mp))
            if meta.get("sha256") == sha256_file(p):
                done_shards.append(s)
                files[os.path.basename(p)] = {"bytes": os.path.getsize(p),
                                              "sha256": meta["sha256"], "shard": s,
                                              "n": meta["n"]}
    out = {
        "header": HEADER, "stamp": STAMP, "task": TASK_ID,
        "kind": "p0-r1a feature shards (interim private)",
        "n_images_total": len(names), "shard_size": SHARD_SIZE,
        "total_shards": total_shards,
        "complete_shards": done_shards, "n_complete_shards": len(done_shards),
        "n_images_done": sum(files[os.path.basename(shard_path(work, s))]["n"]
                             for s in done_shards),
        "files": files, "published_utc": utcnow(),
        "encoders": [DINO, CLIP, CONVNEXT],
    }
    if extra:
        out.update(extra)
    return out


def publish_shards(work, names, total_shards, message, verify_newest=True):
    stage = os.path.join(work, "stage_shards")
    if os.path.isdir(stage):
        shutil.rmtree(stage)
    os.makedirs(stage)
    man = shard_manifest(work, names, total_shards)
    write_json_atomic(os.path.join(stage, "manifest.json"), man)
    expected = {"manifest.json": os.path.getsize(os.path.join(stage, "manifest.json"))}
    newest = None
    for fname, info in sorted(man["files"].items()):
        src = os.path.join(work, "shards", fname)
        dst = os.path.join(stage, fname)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
        expected[fname] = info["bytes"]
        newest = fname
    ver = ["manifest.json"]
    if verify_newest and newest:
        ver.append(newest)
    rec = publish_private(stage, SHARDS_SLUG, "p0-r1a-feat-shards", message,
                          expected, verify_files=ver)
    rec["n_complete_shards"] = man["n_complete_shards"]
    rec["n_images_done"] = man["n_images_done"]
    return rec, man


# --------------------------------------------------------------------------- #
# Checks: re-extract 100 images; PAD-UFES-20 against stored Paper 0 features
# --------------------------------------------------------------------------- #
def _compare_arrays(a, b):
    import numpy as np
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = np.abs(a - b)
    denom = np.linalg.norm(b, axis=1) + 1e-12
    rel_l2 = np.linalg.norm(a - b, axis=1) / denom
    cos = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) *
                                   np.linalg.norm(b, axis=1) + 1e-12)
    return {"n": int(a.shape[0]),
            "max_abs": float(diff.max()),
            "mean_abs": float(diff.mean()),
            "max_rel_l2": float(rel_l2.max()),
            "min_cosine": float(cos.min()),
            "identical_rows": int(np.sum(diff.max(axis=1) == 0.0))}


def check_entry(argv):
    mode = argv[0]
    work = argv[argv.index("--work") + 1]
    out = argv[argv.index("--out") + 1]
    if mode == "--check-reextract":
        import numpy as np
        from PIL import Image
        names, stats, _ = plan_images_only()
        enc = load_encoders("cuda:0")
        order = sorted(range(len(names)), key=lambda i: sha256_bytes(
            ("p0-r1a-reextract|" + names[i]).encode("utf-8")))
        idx = sorted(order[:100])
        rf = HttpRangeFile(JPEG_ZIP_URL)
        entries = image_entry_index(parse_central_directory(rf)["entries"])
        pool = ReaderPool()
        imgs = []
        for i in idx:
            imgs.append(decode_stem(pool, entries, names[i]))
        rf.close()
        ds, cs, xs = [], [], []
        for j in range(0, len(imgs), BATCH_SIZE):
            d, c, x = encode_batch(enc, imgs[j:j + BATCH_SIZE])
            ds.append(d); cs.append(c); xs.append(x)
        d = np.concatenate(ds); c = np.concatenate(cs); x = np.concatenate(xs)
        res = {"rule": REEXTRACT_RULE, "n": len(idx), "encoders": {}}
        with np.load(os.path.join(work, "final", "features_dinov2ref.npz"),
                     allow_pickle=False) as z:
            res["encoders"]["dinov2ref"] = _compare_arrays(d, z["embed"][idx])
        with np.load(os.path.join(work, "final", "features_clip.npz"),
                     allow_pickle=False) as z:
            res["encoders"]["clip"] = _compare_arrays(c, z["embed"][idx])
        with np.load(os.path.join(work, "final", "features_convnext.npz"),
                     allow_pickle=False) as z:
            res["encoders"]["convnext"] = _compare_arrays(x, z["embed"][idx])
        res["utc"] = utcnow()
        res["fresh_process"] = True
        write_json_atomic(out, res)
        return 0
    if mode == "--check-pad20":
        import numpy as np
        from PIL import Image
        enc = load_encoders("cuda:0")
        # read only img_id column order of metadata.csv (labels never read)
        meta_path = find_input_file("metadata.csv")
        if meta_path is None:
            raise FileNotFoundError("PAD-UFES metadata.csv not found")
        if (os.path.getsize(meta_path) != 316209 or sha256_file(meta_path) !=
                "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"):
            raise ValueError("PAD-UFES metadata.csv pin mismatch")
        reader = csv.reader(io.StringIO(open(meta_path, encoding="utf-8",
                                             errors="replace").read().lstrip("\ufeff")))
        header = next(reader)
        idx = header.index("img_id")
        img_ids = []
        for raw in reader:
            if not raw or (len(raw) == 1 and raw[0].strip() == ""):
                continue
            img_ids.append(str(raw[idx]).strip())
        root = os.path.dirname(os.path.dirname(meta_path))
        stem2path = {}
        img_root = None
        for r, _, files in os.walk("/kaggle/input/wed4-b3-pad20-mirror"):
            for f in files:
                low = f.lower()
                if low.endswith((".png", ".jpg", ".jpeg")):
                    stem = os.path.splitext(f)[0].lower()
                    stem2path.setdefault(stem, os.path.join(r, f))
        order = sorted(range(len(img_ids)), key=lambda i: sha256_bytes(
            ("p0-r1a-pad20|" + img_ids[i]).encode("utf-8")))
        sel = sorted(order[:20])
        imgs, rows = [], []
        for i in sel:
            stem = os.path.splitext(os.path.basename(img_ids[i].replace("\\", "/")))[0].lower()
            if stem not in stem2path:
                raise FileNotFoundError("PAD-UFES image not found for a selected row")
            im = Image.open(stem2path[stem])
            if im.mode != "RGB":
                im = im.convert("RGB")
            im.load()
            imgs.append(im); rows.append(i)
        ds, cs, xs = [], [], []
        for j in range(0, len(imgs), 10):
            d, c, x = encode_batch(enc, imgs[j:j + 10])
            ds.append(d); cs.append(c); xs.append(x)
        d = np.concatenate(ds); c = np.concatenate(cs); x = np.concatenate(xs)
        res = {"rule": PAD20_RULE, "n": len(rows), "encoders": {}}
        pins = [
            ("dinov2ref", "features_dinov2ref.npz",
             "becf7696a3b45ac25030a3654e0645bdbbe9d800e7361bdbac1c3f3311f37632", d),
            ("clip", "features_clip.npz",
             "2b21d9ba31dc6417a46cd3f2ca743a75518271a353dcd0af61c0148a28efd934", c),
            ("convnext", "features_convnext.npz",
             "568c4839cd63d368ca7982a40c2fec7640c7c2e5b0be09c3672267a6c0114f09", x),
        ]
        for name, fname, expected_sha, ours in pins:
            p = find_input_file(fname)
            if p is None:
                raise FileNotFoundError("stored Paper 0 feature file missing: " + fname)
            sha = sha256_file(p)
            if sha != expected_sha:
                raise ValueError("stored feature file sha mismatch for " + fname)
            with np.load(p, allow_pickle=False) as z:
                stored = z["embed"][rows]
            cmp = _compare_arrays(ours, stored)
            cmp["stored_file"] = fname
            cmp["stored_sha256"] = sha
            res["encoders"][name] = cmp
        res["utc"] = utcnow()
        res["fresh_process"] = True
        res["labels_read"] = False
        write_json_atomic(out, res)
        return 0
    return 2


# --------------------------------------------------------------------------- #
# Parent orchestration
# --------------------------------------------------------------------------- #
def main():
    import numpy as np
    t_start = time.time()
    out_dir = "/kaggle/working/out"
    work = "/tmp/p0r1a_feat"
    for d in (out_dir, work, os.path.join(work, "shards")):
        os.makedirs(d, exist_ok=True)
    log("start", task=TASK_ID, header=HEADER, stamp=STAMP)

    import torch
    if not torch.cuda.is_available():
        write_json_atomic(os.path.join(out_dir, "status.json"),
                          {"status": "NO_GPU", "utc": utcnow()})
        log("no_gpu")
        return 0
    n_gpu = int(torch.cuda.device_count())
    n_workers = min(n_gpu, 2)
    gpu_name = torch.cuda.get_device_name(0)
    wall_budget_s = GPU_BUDGET_H * 3600.0 / n_workers
    soft_deadline_s = wall_budget_s * 0.95
    log("gpu_env", n_gpu=n_gpu, n_workers=n_workers, gpu_name=gpu_name,
        wall_budget_s=wall_budget_s)
    # ensure exact Paper 0 timm version for ConvNeXt preprocessing/model
    import subprocess as _sp
    try:
        import timm as _timm
        tv = getattr(_timm, "__version__", None)
    except Exception:
        tv = None
    if tv != CONVNEXT["timm_pin"]:
        log("timm_install", found=tv, pin=CONVNEXT["timm_pin"])
        _sp.run([sys.executable, "-m", "pip", "install", "-q",
                 "timm==%s" % CONVNEXT["timm_pin"]], check=False, timeout=600)
    else:
        log("timm_ok", version=tv)

    # plan / image list (labels not read)
    names, plan_stats, plan_extra = plan_images_only()
    n_images = len(names)
    total_shards = n_shards_for(n_images)
    images_sha = sha256_bytes(("\n".join(names)).encode("utf-8"))
    log("plan_ok", n_images=n_images, n_patients=plan_stats["kept_patients"],
        total_shards=total_shards, images_sha256=images_sha, labels_read=False)

    # zip directory
    rf = HttpRangeFile(JPEG_ZIP_URL)
    zinfo = parse_central_directory(rf)
    zsize = zinfo["size"]
    entries = image_entry_index(zinfo["entries"])
    rf.close()
    if zsize != JPEG_ZIP_BYTES:
        raise ValueError("zip size mismatch %d" % zsize)
    missing = [nm for nm in names if nm not in entries]
    if missing:
        raise ValueError("zip entries missing for %d images" % len(missing))
    log("zip_ok", size=zsize, entries=len(zinfo["entries"]), images_indexed=len(entries))

    # code copy for subprocesses
    worker_code = os.path.join(work, WORKER_CODE_NAME)
    shutil.copyfile(os.path.abspath(__file__), worker_code)
    py_env = dict(os.environ)
    py_env["PYTHONUNBUFFERED"] = "1"
    py_env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    def run_sub(args, gpu, logname, timeout=1800):
        env = dict(py_env)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        import subprocess
        with open(os.path.join(work, logname), "w") as lf:
            p = subprocess.run([sys.executable, worker_code] + list(args), env=env,
                               stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
        return p.returncode

    # ---- synthetic resume proof with real encoders (before the full run) ----
    proof = {"utc": utcnow()}
    proof["clean_rc"] = run_sub(["--proof-clean", "--work", work, "--gpu", "0"], 0,
                                "proof_clean.log")
    proof["kill_rc"] = run_sub(["--proof-kill", "--work", work, "--gpu", "0"], 0,
                               "proof_kill.log")
    proof_dir = os.path.join(work, "proof")
    proof["shard0_present_after_kill"] = os.path.isfile(os.path.join(proof_dir, "shard_0.npz"))
    proof["resume_rc"] = run_sub(["--proof-resume", "--work", work, "--gpu", "0"], 0,
                                 "proof_resume.log")
    ch = json.load(open(os.path.join(proof_dir, "clean_hashes.json")))
    rh = json.load(open(os.path.join(proof_dir, "resume_hashes.json")))
    proof["clean_hashes"] = ch["shas"]
    proof["resume_hashes"] = rh["shas"]
    proof["resume_skipped"] = rh["skipped"]
    proof["exact_match"] = bool(ch["shas"] == rh["shas"])
    proof["ok"] = bool(proof["kill_rc"] == 137 and proof["resume_rc"] == 0
                       and proof["clean_rc"] == 0 and proof["exact_match"]
                       and rh["skipped"] == [0])
    write_json_atomic(os.path.join(work, "resume_proof_synthetic.json"), proof)
    log("resume_proof_synthetic", ok=proof["ok"], kill_rc=proof["kill_rc"],
        skipped=proof["resume_skipped"], exact=proof["exact_match"])
    if not proof["ok"]:
        write_json_atomic(os.path.join(out_dir, "status.json"),
                          {"status": "RESUME_PROOF_FAILED", "proof": proof, "utc": utcnow()})
        return 1

    # ---- bootstrap publish + verify (periodic pull path proven before run) ----
    stage = os.path.join(work, "stage_boot")
    os.makedirs(stage, exist_ok=True)
    write_json_atomic(os.path.join(stage, "bootstrap.json"),
                      {"header": HEADER, "stamp": STAMP, "task": TASK_ID,
                       "n_images": n_images, "images_sha256": images_sha,
                       "total_shards": total_shards, "utc": utcnow(),
                       "note": "bootstrap before extraction; shards follow"})
    boot = publish_private(stage, SHARDS_SLUG, "p0-r1a-feat-shards",
                           "p0-r1a bootstrap (pre-extraction)", {"bootstrap.json": 1},
                           verify_files=("bootstrap.json",))
    write_json_atomic(os.path.join(work, "bootstrap_publish.json"), boot)
    log("bootstrap_publish", ok=boot.get("ok"), action=boot.get("action"))
    if not boot.get("ok"):
        write_json_atomic(os.path.join(out_dir, "status.json"),
                          {"status": "BOOTSTRAP_PUBLISH_FAILED", "publish": boot,
                           "utc": utcnow()})
        return 1

    # ---- launch workers ----
    procs = {}
    def start_worker(g):
        env = dict(py_env)
        env["CUDA_VISIBLE_DEVICES"] = str(g)
        import subprocess
        lf = open(os.path.join(work, "worker_%d.out.log" % g), "a")
        p = subprocess.Popen([sys.executable, worker_code, "--worker", "--work", work,
                              "--gpu", str(g), "--n-workers", str(n_workers)],
                             env=env, stdout=lf, stderr=subprocess.STDOUT)
        return p

    for g in range(n_workers):
        procs[g] = start_worker(g)
    log("workers_started", n=n_workers)

    # ---- monitor loop: pilot gate, real forced-kill/resume proof, periodic publish ----
    pub_log = []
    last_pub_t = time.time()
    last_pub_shards = 0
    kill_done = False
    real_resume = {"utc": utcnow(), "done": False}
    pilot = {"done": False}
    status = "RUNNING"
    while True:
        time.sleep(5)
        now = time.time()
        elapsed = now - t_start

        def progress_events(g):
            evs = []
            p = os.path.join(work, "progress_%d.jsonl" % g)
            if os.path.isfile(p):
                for line in open(p, encoding="utf-8"):
                    try:
                        evs.append(json.loads(line))
                    except Exception:
                        pass
            return evs

        # count complete valid shards
        complete = []
        for s in range(total_shards):
            if os.path.isfile(shard_path(work, s)) and os.path.isfile(shard_meta_path(work, s)):
                complete.append(s)
        # pilot gate: first completed shard (500-image timing)
        if not pilot["done"] and n_workers >= 1:
            ev0 = [e for e in progress_events(0) if e.get("event") == "shard_done"]
            if ev0:
                e = ev0[0]
                pilot["done"] = True
                pilot["shard"] = e["shard"]
                pilot["n_pilot_images"] = int(e["n"])
                pilot["pilot_seconds"] = float(e["seconds"])
                setup_gpu_s = 0.0
                for g in range(n_workers):
                    sp = os.path.join(work, "worker_%d_start.json" % g)
                    if os.path.isfile(sp):
                        st = json.load(open(sp))
                        setup_gpu_s += float(st.get("model_load_s", 0.0))
                proj_gpu_s = (pilot["pilot_seconds"] / max(1, pilot["n_pilot_images"])
                              * n_images * 1.10 + setup_gpu_s)
                pilot["projected_gpu_hours"] = round(proj_gpu_s / 3600.0, 4)
                pilot["budget_gpu_hours"] = GPU_BUDGET_H
                pilot["pass"] = bool(pilot["projected_gpu_hours"] <= GPU_BUDGET_H)
                write_json_atomic(os.path.join(work, "pilot_projection.json"), pilot)
                log("pilot_gate", **pilot)
                if not pilot["pass"]:
                    status = "PILOT_STOP"
                    for g in range(n_workers):
                        procs[g].kill()
                    break

        # forced kill/resume proof on the real run: kill worker 0 after >=2 of its shards
        if not kill_done and n_workers >= 1:
            w0_done = [e for e in progress_events(0) if e.get("event") == "shard_done"]
            if len(w0_done) >= 2:
                before = {}
                for e in w0_done[:2]:
                    s = int(e["shard"])
                    before[s] = sha256_file(shard_path(work, s))
                procs[0].kill()
                rc = procs[0].wait()
                after_files = {str(s): {"present": os.path.isfile(shard_path(work, s)),
                                        "sha256": sha256_file(shard_path(work, s))
                                        if os.path.isfile(shard_path(work, s)) else None}
                               for s in before}
                procs[0] = start_worker(0)
                kill_done = True
                real_resume.update({
                    "killed_gpu": 0, "kill_rc": int(rc),
                    "completed_shards_before_kill": {str(s): v for s, v in before.items()},
                    "files_after_kill": after_files,
                    "files_intact": all(after_files[str(s)]["sha256"] == v
                                        for s, v in before.items()),
                    "restarted": True, "kill_utc": utcnow(),
                })
                log("real_forced_kill", kill_rc=rc, shards=list(before.keys()),
                    intact=real_resume["files_intact"])
        # check resumed worker skipped the completed shards
        if kill_done and not real_resume["done"]:
            skipped = [e["shard"] for e in progress_events(0)
                       if e.get("event") == "shard_skipped"]
            if len(skipped) >= len(real_resume.get("completed_shards_before_kill", {})):
                real_resume["resumed_skipped"] = skipped
                real_resume["done"] = True
                real_resume["ok"] = bool(real_resume.get("files_intact")
                                         and all(str(s) in real_resume.get(
                                             "completed_shards_before_kill", {})
                                                 for s in skipped))
                real_resume["resume_utc"] = utcnow()
                write_json_atomic(os.path.join(work, "resume_proof_real.json"), real_resume)
                log("real_resume_proof", ok=real_resume["ok"], skipped=skipped)

        # periodic publish
        ready = [s for s in complete]
        all_complete = len(ready) == total_shards
        if (len(ready) > last_pub_shards and (now - last_pub_t >= PUBLISH_INTERVAL_S)) or all_complete:
            if len(ready) > 0 or all_complete:
                rec, man = publish_shards(work, names, total_shards,
                                          "p0-r1a shards: %d/%d complete" % (len(ready), total_shards))
                rec["elapsed_s"] = round(now - t_start, 2)
                pub_log.append(rec)
                write_json_atomic(os.path.join(work, "publish_log.json"), pub_log)
                last_pub_t = time.time()
                last_pub_shards = len(ready)
                log("shards_published", ok=rec.get("ok"), complete=len(ready),
                    total=total_shards, published_utc=rec.get("utc"))

        # workers finished?
        alive = [g for g in procs if procs[g].poll() is None]
        dones = [os.path.isfile(os.path.join(work, "worker_%d_done.json" % g))
                 for g in range(n_workers)]
        if all(dones) and not alive:
            break
        if not alive and not all(dones):
            status = "WORKER_FAILED"
            break
        if elapsed > soft_deadline_s:
            status = "DEADLINE_STOP"
            for g in procs:
                try:
                    procs[g].kill()
                except Exception:
                    pass
            break

    if status == "RUNNING":
        status = "EXTRACTED"
    complete = [s for s in range(total_shards)
                if os.path.isfile(shard_path(work, s))
                and os.path.isfile(shard_meta_path(work, s))
                and validate_shard(shard_path(work, s), shard_slice(names, s))]
    log("extract_end", status=status, complete=len(complete), total=total_shards,
        elapsed_s=round(time.time() - t_start, 2))
    if status != "EXTRACTED" or len(complete) != total_shards:
        finalsh = publish_shards(work, names, total_shards, "p0-r1a partial shards (stopped)")
        write_json_atomic(os.path.join(out_dir, "status.json"),
                          {"status": status, "complete_shards": len(complete),
                           "total_shards": total_shards, "pilot": pilot,
                           "elapsed_s": round(time.time() - t_start, 2),
                           "utc": utcnow()})
        return 1

    # final publish of shards
    rec, man = publish_shards(work, names, total_shards, "p0-r1a shards complete")
    pub_log.append(rec)
    write_json_atomic(os.path.join(work, "publish_log.json"), pub_log)

    # ---- combine final arrays, verify alignment ----
    final_dir = os.path.join(work, "final")
    os.makedirs(final_dir, exist_ok=True)
    eds, ecs, exs, all_names = [], [], [], []
    for s in range(total_shards):
        sl = shard_slice(names, s)
        with np.load(shard_path(work, s), allow_pickle=False) as z:
            eds.append(z["embed_dinov2ref"].astype(np.float32))
            ecs.append(z["embed_clip"].astype(np.float32))
            exs.append(z["embed_convnext"].astype(np.float32))
            all_names.extend(str(x) for x in z["image_name"].tolist())
    if all_names != names:
        raise ValueError("combined image order mismatch")
    E_D = np.concatenate(eds); E_C = np.concatenate(ecs); E_X = np.concatenate(exs)
    for arr, dim in ((E_D, 768), (E_C, 768), (E_X, 1024)):
        if arr.shape != (n_images, dim) or arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise ValueError("final array check failed shape=%r" % (arr.shape,))
    log("combined", n=n_images, dino=float(E_D.size), clip=float(E_C.size),
        convnext=float(E_X.size))

    # features npz files (with metadata arrays; ids inside private dataset only)
    import json as _json
    pre_path = os.path.join(work, "worker_0_start.json")
    preprocessing = {}
    versions = {}
    if os.path.isfile(pre_path):
        st = json.load(open(pre_path))
        preprocessing = st.get("preprocessing", {})
        versions = st.get("versions", {})
    names_arr = np.array(names)
    feat_files = {}

    def save_feat(fname, embed, pin, extra):
        p = os.path.join(final_dir, fname)
        np.savez(p, embed=embed, image_name=names_arr,
                 n_images=np.int64(n_images), dim=np.int64(pin["dim"]),
                 model_id=np.array(pin["model_id"]),
                 hf_revision=np.array(pin["revision"]),
                 weight_sha256=np.array(pin["weight_sha256"]),
                 pooling=np.array(pin["pooling"]),
                 preprocessing=np.array(_json.dumps(extra, sort_keys=True)),
                 row_order=np.array("image_name ascending (p0-r1a cohort.csv order)"),
                 header=np.array(HEADER), stamp=np.array(STAMP), task=np.array(TASK_ID))
        feat_files[fname] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}
        return p

    save_feat("features_dinov2ref.npz", E_D, DINO,
              {"preprocessing": preprocessing.get("dinov2_processor")})
    save_feat("features_clip.npz", E_C, CLIP,
              {"preprocessing": preprocessing.get("clip_processor")})
    save_feat("features_convnext.npz", E_X, CONVNEXT,
              {"preprocessing": preprocessing.get("convnext_data_config"),
               "transform_class": preprocessing.get("convnext_transform_class"),
               "timm_version": versions.get("timm")})
    log("final_npz_saved", files=feat_files)

    # ---- get cohort.csv from handover dataset and verify row alignment ----
    dl = os.path.join(work, "cohort_dl")
    os.makedirs(dl, exist_ok=True)
    rc_c = None
    for attempt in range(40):
        r = kaggle_cli(["datasets", "download", HANDOVER_SLUG, "-f", "cohort.csv",
                        "-p", dl, "--unzip", "-q", "-o"])
        if r["rc"] == 0 and os.path.isfile(os.path.join(dl, "cohort.csv")):
            rc_c = 0
            break
        time.sleep(15)
    if rc_c != 0:
        write_json_atomic(os.path.join(out_dir, "status.json"),
                          {"status": "COHORT_TABLE_MISSING", "utc": utcnow()})
        log("cohort_missing")
        return 1
    cohort_src = os.path.join(dl, "cohort.csv")
    with open(cohort_src, encoding="utf-8") as fh:
        rd = csv.reader(fh)
        chead = next(rd)
        name_i = chead.index("image_name")
        cohort_names = [row[name_i] for row in rd if row]
    align_ok = (cohort_names == names)
    log("cohort_alignment", ok=align_ok, n_cohort=len(cohort_names), n_features=len(names),
        columns=chead)
    if not align_ok:
        write_json_atomic(os.path.join(out_dir, "status.json"),
                          {"status": "COHORT_ALIGNMENT_FAILED", "utc": utcnow()})
        return 1
    shutil.copyfile(cohort_src, os.path.join(final_dir, "cohort.csv"))

    # ---- checks in fresh processes ----
    checks = {"utc": utcnow(), "labels_read": False}
    rc = run_sub(["--check-reextract", "--work", work, "--out",
                  os.path.join(out_dir, "check_reextract.json")], 0, "check_reextract.log")
    checks["reextract_rc"] = int(rc)
    if rc == 0:
        checks["reextract"] = json.load(open(os.path.join(out_dir, "check_reextract.json")))
    rc = run_sub(["--check-pad20", "--work", work, "--out",
                  os.path.join(out_dir, "check_pad20.json")], 0, "check_pad20.log")
    checks["pad20_rc"] = int(rc)
    if rc == 0:
        checks["pad20"] = json.load(open(os.path.join(out_dir, "check_pad20.json")))
    write_json_atomic(os.path.join(out_dir, "checks.json"), checks)

    # ---- final handover manifest + publish ----
    elapsed = round(time.time() - t_start, 2)
    manifest = {
        "header": HEADER, "stamp": STAMP, "task": TASK_ID,
        "purpose": "p0-r1a ISIC 2020 handover: cohort + row-aligned Paper 0 encoder features (private)",
        "row_order": "image_name ascending (byte order); cohort.csv and all feature files share it",
        "n_rows": n_images,
        "n_patients": plan_stats["kept_patients"],
        "images_sha256": images_sha,
        "cohort_alignment_ok": True,
        "cohort_csv": {"name": "cohort.csv", "sha256": sha256_file(os.path.join(final_dir, "cohort.csv"))},
        "files": feat_files,
        "arrays": {
            "features_dinov2ref.npz": {"embed": [n_images, 768]},
            "features_clip.npz": {"embed": [n_images, 768]},
            "features_convnext.npz": {"embed": [n_images, 1024]},
        },
        "encoders": [DINO, CLIP, CONVNEXT],
        "preprocessing": preprocessing,
        "library_versions": versions,
        "plan": plan_stats, "duplicates_sha256": plan_extra["duplicates_sha256"],
        "labels_read": False,
        "checks": checks,
        "resume_proof_synthetic": proof,
        "resume_proof_real": real_resume,
        "pilot": pilot,
        "timing": {"elapsed_s": elapsed, "start_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)), "end_utc": utcnow(),
            "gpu_name": gpu_name, "n_gpu": n_gpu, "gpu_hours_wall_x_gpu": round(
                elapsed * n_gpu / 3600.0, 4)},
        "publish_log": pub_log,
    }
    write_json_atomic(os.path.join(final_dir, "handover_manifest.json"), manifest)
    expected_sizes = {"cohort.csv": os.path.getsize(os.path.join(final_dir, "cohort.csv"))}
    for k, v in feat_files.items():
        expected_sizes[k] = v["bytes"]
    expected_sizes["handover_manifest.json"] = os.path.getsize(
        os.path.join(final_dir, "handover_manifest.json"))
    fin = publish_private(final_dir, HANDOVER_SLUG, "p0-r1a-handover",
                          "p0-r1a handover: cohort + 3-encoder features",
                          expected_sizes,
                          verify_files=("handover_manifest.json",))
    log("final_publish", ok=fin.get("ok"), action=fin.get("action"))

    # aggregate-only copy for the Mac (no ids, no feature values)
    agg = dict(manifest)
    agg["final_publish"] = {k: v for k, v in fin.items() if k not in ("listing_tail",)}
    write_json_atomic(os.path.join(out_dir, "r1a_handover_manifest.json"), agg)
    scan = scan_tokens([out_dir])
    write_json_atomic(os.path.join(out_dir, "token_scan_kernel.json"), scan)
    status_obj = {"status": "DONE" if fin.get("ok") else "FINAL_PUBLISH_FAILED",
                  "elapsed_s": elapsed, "n_rows": n_images,
                  "checks_ok": bool(checks.get("reextract_rc") == 0 and checks.get("pad20_rc") == 0),
                  "final_publish_ok": fin.get("ok"), "utc": utcnow()}
    write_json_atomic(os.path.join(out_dir, "status.json"), status_obj)
    log("done", **status_obj)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv and argv[0] == "--worker":
        sys.exit(worker_entry(argv))
    elif argv and argv[0] in ("--proof-clean", "--proof-kill", "--proof-resume"):
        sys.exit(proof_entry(argv))
    elif argv and argv[0] in ("--check-reextract", "--check-pad20"):
        sys.exit(check_entry(argv))
    else:
        main()
