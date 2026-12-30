# === colab_body.py: p0-r1a two-session Colab T4 extraction (uses r1a_common + feat_body) ===
# Runs on Colab VMs only.  Never copies the reserved-patient list; the image list
# comes from the published private cohort table.  No dataset rows/ids go to the Mac.

import numpy as np
from PIL import Image

SHARDS_SLUG_A = "p0author/p0-r1a-shards-a"
SHARDS_SLUG_B = "p0author/p0-r1a-shards-b"
COLAB_WALL_CAP_S = 3.5 * 3600.0 * 0.95
PART_SEQ = {"a": 0, "b": 1}


def consume_token_file(path):
    tok = open(path, encoding="utf-8").read().strip()
    os.environ["KAGGLE_API_TOKEN"] = tok
    os.environ["KAGGLE_USERNAME"] = "p0author"
    os.remove(path)
    return {"deleted": not os.path.exists(path), "present": bool(tok)}


def kaggle_full(args, timeout=900):
    import subprocess
    try:
        res = subprocess.run(["kaggle"] + list(args), capture_output=True, text=True,
                             timeout=timeout)
        return {"rc": res.returncode, "stdout": res.stdout, "stderr": res.stderr}
    except Exception as exc:  # noqa: BLE001
        return {"rc": 1, "stdout": "", "stderr": repr(exc)[:300]}


def ensure_kaggle_cli():
    import subprocess
    def ver():
        try:
            r = subprocess.run(["kaggle", "--version"], capture_output=True, text=True,
                               timeout=60)
            return (r.stdout + r.stderr).strip()[:160]
        except Exception:
            return ""
    v = ver()
    if "2.2.5" not in v:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle==2.2.5"],
                       check=False, timeout=600)
        v = ver()
    return v


def ensure_timm_pin():
    import subprocess
    try:
        import timm as _t
        tv = getattr(_t, "__version__", None)
    except Exception:
        tv = None
    if tv != CONVNEXT["timm_pin"]:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "timm==%s" % CONVNEXT["timm_pin"]], check=False, timeout=600)
    try:
        import timm as _t2
        return getattr(_t2, "__version__", None)
    except Exception:
        return None


def download_cohort(dl_dir):
    os.makedirs(dl_dir, exist_ok=True)
    for f in ("cohort.csv", "cohort_manifest.json"):
        r = kaggle_cli(["datasets", "download", HANDOVER_SLUG, "-f", f, "-p", dl_dir,
                        "--unzip", "-q"])
        if r["rc"] != 0 or not os.path.isfile(os.path.join(dl_dir, f)):
            raise RuntimeError("cohort download failed for " + f)
    man = json.load(open(os.path.join(dl_dir, "cohort_manifest.json")))
    csv_path = os.path.join(dl_dir, "cohort.csv")
    if sha256_file(csv_path) != man["files"]["cohort.csv"]["sha256"]:
        raise ValueError("cohort.csv sha mismatch")
    if not man.get("gate_pass"):
        raise ValueError("cohort gate not passed")
    names = []
    with open(csv_path, encoding="utf-8") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        ni = head.index("image_name")
        for row in rd:
            if row:
                names.append(row[ni])
    if len(names) != int(man["n_rows"]):
        raise ValueError("cohort row count mismatch")
    if names != sorted(names) or len(set(names)) != len(names):
        raise ValueError("cohort order not sorted unique")
    return names, man, csv_path


def complete_assigned(work, assigned, names):
    out = []
    for s in assigned:
        sl = shard_slice(names, s)
        if os.path.isfile(shard_path(work, s)) and validate_shard(shard_path(work, s), sl):
            out.append(s)
    return out


def part_slug(part):
    return SHARDS_SLUG_A if part == "a" else SHARDS_SLUG_B


def build_part_stage(work, names, total_shards, part, assigned, final, done_obj=None):
    stage = os.path.join(work, "stage_pub_" + part)
    if os.path.isdir(stage):
        shutil.rmtree(stage)
    os.makedirs(stage)
    files = {}
    complete = []
    for s in assigned:
        p = shard_path(work, s)
        mp = shard_meta_path(work, s)
        if os.path.isfile(p) and os.path.isfile(mp):
            meta = json.load(open(mp))
            sha = sha256_file(p)
            if meta.get("sha256") != sha:
                continue
            dst = os.path.join(stage, os.path.basename(p))
            try:
                os.link(p, dst)
            except OSError:
                shutil.copyfile(p, dst)
            files[os.path.basename(p)] = {"bytes": os.path.getsize(p), "sha256": sha,
                                          "shard": s, "n": meta["n"]}
            complete.append(s)
    man = {
        "header": HEADER, "stamp": STAMP, "task": TASK_ID,
        "kind": "p0-r1a colab shard set",
        "part": part, "total_shards": total_shards, "shard_size": SHARD_SIZE,
        "assigned_shards": list(assigned), "complete_shards": complete,
        "n_assigned": len(assigned), "n_complete": len(complete),
        "n_images_total": len(names),
        "n_images_done": sum(files[os.path.basename(shard_path(work, s))]["n"]
                             for s in complete),
        "files": files, "done": bool(final), "published_utc": utcnow(),
        "encoders": [DINO, CLIP, CONVNEXT],
    }
    expected = {}
    if final:
        df = "done_%s.json" % part
        write_json_atomic(os.path.join(stage, df), done_obj)
        man["done_file"] = df
        expected[df] = os.path.getsize(os.path.join(stage, df))
    write_json_atomic(os.path.join(stage, "manifest.json"), man)
    expected["manifest.json"] = os.path.getsize(os.path.join(stage, "manifest.json"))
    newest = None
    for fn, info in sorted(files.items()):
        expected[fn] = info["bytes"]
        newest = fn
    ver = ["manifest.json"]
    if newest:
        ver.append(newest)
    if final:
        ver.append("done_%s.json" % part)
    return stage, man, expected, ver


def do_publish_part(work, names, total_shards, part, assigned, final, done_obj=None,
                    message=None):
    stage, man, expected, ver = build_part_stage(work, names, total_shards, part,
                                                 assigned, final, done_obj)
    msg = message or ("p0-r1a part %s shards: %d/%d complete" % (
        part, man["n_complete"], man["n_assigned"]))
    rec = publish_private(stage, part_slug(part), "p0-r1a-shards-" + part,
                          msg, expected, verify_files=ver, attempts=10, sleep_s=5.0)
    rec["part"] = part
    rec["n_complete"] = man["n_complete"]
    rec["done"] = bool(final)
    return rec, man


def colab_check_names(work):
    p = os.path.join(work, "cohort", "cohort.csv")
    names = []
    with open(p, encoding="utf-8") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        ni = head.index("image_name")
        for row in rd:
            if row:
                names.append(row[ni])
    return names


def colab_check_entry(argv):
    mode = argv[0]
    work = argv[argv.index("--work") + 1]
    out = argv[argv.index("--out") + 1]
    if mode == "--colab-check-reextract":
        names = colab_check_names(work)
        enc = load_encoders("cuda:0")
        order = sorted(range(len(names)), key=lambda i: sha256_bytes(
            ("p0-r1a-reextract|" + names[i]).encode("utf-8")))
        idx = sorted(order[:100])
        rf = HttpRangeFile(JPEG_ZIP_URL)
        entries = image_entry_index(parse_central_directory(rf)["entries"])
        pool = ReaderPool()
        imgs = [decode_stem(pool, entries, names[i]) for i in idx]
        rf.close()
        ds, cs, xs = [], [], []
        for j in range(0, len(imgs), BATCH_SIZE):
            d, c, x = encode_batch(enc, imgs[j:j + BATCH_SIZE])
            ds.append(d); cs.append(c); xs.append(x)
        d = np.concatenate(ds); c = np.concatenate(cs); x = np.concatenate(xs)
        res = {"rule": REEXTRACT_RULE, "n": len(idx), "encoders": {},
               "utc": utcnow(), "fresh_process": True, "labels_read": False}
        for name, fn, arr in (("dinov2ref", "features_dinov2ref.npz", d),
                              ("clip", "features_clip.npz", c),
                              ("convnext", "features_convnext.npz", x)):
            with np.load(os.path.join(work, "final", fn), allow_pickle=False) as z:
                res["encoders"][name] = _compare_arrays(arr, z["embed"][idx])
        write_json_atomic(out, res)
        return 0
    if mode == "--colab-check-pad20":
        enc = load_encoders("cuda:0")
        dl = os.path.join(work, "pad20_dl")
        os.makedirs(dl, exist_ok=True)
        # metadata.csv (img_id order only)
        r = kaggle_cli(["datasets", "download", "p0author/wed4-b3-pad20-mirror",
                        "-f", "pad-ufes-20/metadata.csv", "-p", dl, "--unzip", "-q"])
        if r["rc"] != 0:
            raise RuntimeError("pad20 metadata download failed")
        meta_path = None
        for root, _, files in os.walk(dl):
            if "metadata.csv" in files:
                meta_path = os.path.join(root, "metadata.csv")
                break
        if not meta_path:
            raise FileNotFoundError("metadata.csv")
        if (os.path.getsize(meta_path) != 316209 or sha256_file(meta_path) !=
                "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"):
            raise ValueError("pad20 metadata pin mismatch")
        reader = csv.reader(io.StringIO(open(meta_path, encoding="utf-8",
                                             errors="replace").read().lstrip("\ufeff")))
        header = next(reader)
        idx = header.index("img_id")
        img_ids = [str(row[idx]).strip() for row in reader
                   if row and not (len(row) == 1 and row[0].strip() == "")]
        # list mirror files via paged CLI
        stem2path = {}
        tok = None
        pages = 0
        while True:
            args = ["datasets", "files", "p0author/wed4-b3-pad20-mirror",
                    "--format", "csv", "--page-size", "200"]
            if tok:
                args += ["--page-token", tok]
            rr = kaggle_full(args)
            if rr["rc"] != 0:
                break
            tok = None
            lines = rr["stdout"].splitlines()
            i = 0
            while i < len(lines):
                if lines[i].startswith("Next Page Token ="):
                    tok = lines[i].split("=", 1)[1].strip(); i += 1; continue
                if lines[i].startswith("name,"):
                    j = i + 1
                    while j < len(lines) and lines[j].strip() and not lines[j].startswith("Next Page Token"):
                        path = lines[j].split(",", 1)[0]
                        low = path.lower()
                        if low.endswith((".png", ".jpg", ".jpeg")):
                            base = os.path.basename(path)
                            stem2path.setdefault(os.path.splitext(base)[0].lower(), path)
                        j += 1
                    i = j; continue
                i += 1
            pages += 1
            if not tok or pages > 40:
                break
        order = sorted(range(len(img_ids)), key=lambda i: sha256_bytes(
            ("p0-r1a-pad20|" + img_ids[i]).encode("utf-8")))
        sel = sorted(order[:20])
        imgs, rows = [], []
        for i in sel:
            stem = os.path.splitext(os.path.basename(
                img_ids[i].replace("\\", "/")))[0].lower()
            if stem not in stem2path:
                raise FileNotFoundError("pad20 image path not found for a row")
            r2 = kaggle_cli(["datasets", "download", "p0author/wed4-b3-pad20-mirror",
                             "-f", stem2path[stem], "-p", dl, "--unzip", "-q"])
            if r2["rc"] != 0:
                raise RuntimeError("pad20 image download failed")
            hit = None
            base = os.path.basename(stem2path[stem])
            for root, _, files in os.walk(dl):
                if base in files:
                    hit = os.path.join(root, base)
                    break
            if not hit:
                raise FileNotFoundError("downloaded pad20 image missing")
            im = Image.open(hit)
            if im.mode != "RGB":
                im = im.convert("RGB")
            im.load()
            imgs.append(im); rows.append(i)
        ds, cs, xs = [], [], []
        for j in range(0, len(imgs), 10):
            d, c, x = encode_batch(enc, imgs[j:j + 10])
            ds.append(d); cs.append(c); xs.append(x)
        d = np.concatenate(ds); c = np.concatenate(cs); x = np.concatenate(xs)
        res = {"rule": PAD20_RULE, "n": len(rows), "encoders": {}, "utc": utcnow(),
               "fresh_process": True, "labels_read": False}
        pins = [
            ("dinov2ref", "p0author/p0-fix1-feat-dinov2ref",
             "features_dinov2ref.npz",
             "becf7696a3b45ac25030a3654e0645bdbbe9d800e7361bdbac1c3f3311f37632", d),
            ("clip", "p0author/p0-rob-feat-clip", "features_clip.npz",
             "2b21d9ba31dc6417a46cd3f2ca743a75518271a353dcd0af61c0148a28efd934", c),
            ("convnext", "p0author/p0-rob-feat-convnext",
             "features_convnext.npz",
             "568c4839cd63d368ca7982a40c2fec7640c7c2e5b0be09c3672267a6c0114f09", x),
        ]
        for name, slug, fname, exp_sha, ours in pins:
            ddir = os.path.join(dl, name)
            os.makedirs(ddir, exist_ok=True)
            r3 = kaggle_cli(["datasets", "download", slug, "-f", fname, "-p", ddir,
                             "--unzip", "-q"])
            if r3["rc"] != 0:
                raise RuntimeError("feature file download failed " + fname)
            hit = None
            for root, _, files in os.walk(ddir):
                if fname in files:
                    hit = os.path.join(root, fname)
                    break
            if not hit:
                raise FileNotFoundError(fname)
            if sha256_file(hit) != exp_sha:
                raise ValueError("stored Paper 0 feature sha mismatch " + fname)
            with np.load(hit, allow_pickle=False) as z:
                stored = z["embed"][rows]
            c2 = _compare_arrays(ours, stored)
            c2["stored_file"] = fname
            c2["stored_sha256"] = exp_sha
            res["encoders"][name] = c2
        write_json_atomic(out, res)
        return 0
    return 2


def wait_for_done_b(work, timeout_s=1800):
    d = os.path.join(work, "b_done")
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
        r = kaggle_cli(["datasets", "download", SHARDS_SLUG_B, "-f", "done_b.json",
                        "-p", d, "--unzip", "-q"])
        p = None
        for root, _, files in os.walk(d):
            if "done_b.json" in files:
                p = os.path.join(root, "done_b.json")
                break
        if r["rc"] == 0 and p:
            obj = json.load(open(p))
            if obj.get("done") and obj.get("part") == "b":
                return obj
        time.sleep(20)
    raise TimeoutError("part b done marker not found")


def colab_part_main(part, token_path):
    t_start = time.time()
    work = "/content/r1a_" + part
    out_dir = "/content/r1a_out_" + part
    os.makedirs(work, exist_ok=True)
    os.makedirs(os.path.join(work, "shards"), exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    tok = consume_token_file(token_path)
    version = ensure_kaggle_cli()
    timm_v = ensure_timm_pin()
    log("colab_start", part=part, token_deleted=tok["deleted"], token_present=tok["present"],
        kaggle_cli=version, timm=timm_v)
    names, cohort_man, cohort_csv = download_cohort(os.path.join(work, "cohort"))
    n_images = len(names)
    total_shards = n_shards_for(n_images)
    if part == "all":
        assigned = list(range(total_shards))
    else:
        assigned = [s for s in range(total_shards) if s % 2 == PART_SEQ[part]]
    images_sha = sha256_bytes(("\n".join(names)).encode("utf-8"))
    log("plan_ok", part=part, n_images=n_images, total_shards=total_shards,
        n_assigned=len(assigned), images_sha256=images_sha,
        cohort_sha256=sha256_file(cohort_csv), labels_read=False)
    rf = HttpRangeFile(JPEG_ZIP_URL)
    zinfo = parse_central_directory(rf)
    zsize = zinfo["size"]
    entries = image_entry_index(zinfo["entries"])
    rf.close()
    if zsize != JPEG_ZIP_BYTES:
        raise ValueError("zip size mismatch")
    missing = [nm for nm in names if nm not in entries]
    if missing:
        raise ValueError("zip entries missing for %d images" % len(missing))
    log("zip_ok", size=zsize, entries=len(zinfo["entries"]))
    worker_code = os.path.join(work, "worker_code.py")
    shutil.copyfile(os.path.abspath(__file__), worker_code)
    py_env = dict(os.environ)
    py_env["PYTHONUNBUFFERED"] = "1"
    py_env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    def run_sub(args, logname, timeout=3600):
        import subprocess
        with open(os.path.join(work, logname), "w") as lf:
            p = subprocess.run([sys.executable, worker_code] + list(args), env=py_env,
                               stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
        return p.returncode

    # synthetic resume proof with real encoders (before the full run)
    proof = {"utc": utcnow(), "part": part}
    proof["clean_rc"] = run_sub(["--proof-clean", "--work", work, "--gpu", "0"], "proof_clean.log")
    proof["kill_rc"] = run_sub(["--proof-kill", "--work", work, "--gpu", "0"], "proof_kill.log")
    pdir = os.path.join(work, "proof")
    proof["shard0_present_after_kill"] = os.path.isfile(os.path.join(pdir, "shard_0.npz"))
    proof["resume_rc"] = run_sub(["--proof-resume", "--work", work, "--gpu", "0"], "proof_resume.log")
    ch = json.load(open(os.path.join(pdir, "clean_hashes.json")))
    rh = json.load(open(os.path.join(pdir, "resume_hashes.json")))
    proof["clean_hashes"] = ch["shas"]
    proof["resume_hashes"] = rh["shas"]
    proof["resume_skipped"] = rh["skipped"]
    proof["exact_match"] = bool(ch["shas"] == rh["shas"])
    proof["ok"] = bool(proof["kill_rc"] == 137 and proof["resume_rc"] == 0
                       and proof["clean_rc"] == 0 and proof["exact_match"]
                       and rh["skipped"] == [0])
    write_json_atomic(os.path.join(work, "resume_proof_synthetic.json"), proof)
    log("resume_proof_synthetic", part=part, ok=proof["ok"], kill_rc=proof["kill_rc"],
        skipped=proof["resume_skipped"], exact=proof["exact_match"])
    if not proof["ok"]:
        write_json_atomic(os.path.join(out_dir, "status.json"),
                          {"status": "RESUME_PROOF_FAILED", "part": part, "proof": proof,
                           "utc": utcnow()})
        return 1

    # bootstrap publish + verify (proves periodic pull path before the run)
    bstage = os.path.join(work, "stage_boot_" + part)
    if os.path.isdir(bstage):
        shutil.rmtree(bstage)
    os.makedirs(bstage)
    write_json_atomic(os.path.join(bstage, "bootstrap.json"),
                      {"header": HEADER, "stamp": STAMP, "task": TASK_ID, "part": part,
                       "n_images": n_images, "images_sha256": images_sha,
                       "assigned_shards": assigned, "utc": utcnow()})
    boot = publish_private(bstage, part_slug(part), "p0-r1a-shards-" + part,
                           "p0-r1a part %s bootstrap (pre-extraction)" % part,
                           {"bootstrap.json": os.path.getsize(os.path.join(bstage, "bootstrap.json"))},
                           verify_files=("bootstrap.json",), attempts=10, sleep_s=5.0)
    write_json_atomic(os.path.join(work, "bootstrap_publish.json"), boot)
    log("bootstrap_publish", part=part, ok=boot.get("ok"), action=boot.get("action"))
    if not boot.get("ok"):
        write_json_atomic(os.path.join(out_dir, "status.json"),
                          {"status": "BOOTSTRAP_PUBLISH_FAILED", "part": part,
                           "publish": {k: boot.get(k) for k in ("ok", "rc", "errors", "action")},
                           "utc": utcnow()})
        return 1

    # extraction
    t_load0 = time.time()
    enc = load_encoders("cuda:0")
    model_load_s = time.time() - t_load0
    write_json_atomic(os.path.join(work, "start.json"),
                      {"part": part, "model_load_s": round(model_load_s, 3),
                       "preprocessing": enc["preprocessing"], "versions": enc["versions"],
                       "utc": utcnow(), "threads_note": "cpu=%s" % (os.cpu_count() or 0)})
    threads = max(4, min(12, (os.cpu_count() or 2) * 2))
    pool = ReaderPool()
    pub_log = []
    last_pub = time.time()
    pilot = None
    skipped = []
    status = "RUNNING"
    for s in assigned:
        if time.time() - t_start > COLAB_WALL_CAP_S:
            status = "DEADLINE_STOP"
            break
        sl = shard_slice(names, s)
        if os.path.isfile(shard_path(work, s)) and validate_shard(shard_path(work, s), sl):
            skipped.append(s)
            log("shard_skipped", part=part, shard=s)
            continue
        if os.path.isfile(shard_path(work, s)):
            os.remove(shard_path(work, s))
        timing = {"t0": time.time()}
        meta = process_shard(work, enc, 0, s, names, entries, pool, threads, timing)
        log("shard_done", part=part, shard=s, n=meta["n"], seconds=meta["seconds"],
            sha256=meta["sha256"][:16])
        if pilot is None:
            pilot = {"part": part, "shard": s, "n_pilot_images": meta["n"],
                     "pilot_seconds": meta["seconds"],
                     "projected_gpu_hours": round(
                         (meta["seconds"] / max(1, meta["n"]) * n_images * 1.10
                          + model_load_s) / 3600.0, 4),
                     "budget_gpu_hours": GPU_BUDGET_H}
            pilot["pass"] = bool(pilot["projected_gpu_hours"] <= GPU_BUDGET_H)
            write_json_atomic(os.path.join(work, "pilot_projection.json"), pilot)
            log("pilot_gate", **pilot)
            if not pilot["pass"]:
                status = "PILOT_STOP"
                break
        if time.time() - last_pub >= PUBLISH_INTERVAL_S:
            rec, man = do_publish_part(work, names, total_shards, part, assigned, False)
            rec["elapsed_s"] = round(time.time() - t_start, 2)
            pub_log.append(rec)
            write_json_atomic(os.path.join(work, "publish_log.json"), pub_log)
            last_pub = time.time()
            log("shards_published", part=part, ok=rec.get("ok"), complete=man["n_complete"],
                assigned=len(assigned))
    if status == "RUNNING":
        complete = complete_assigned(work, assigned, names)
        status = "EXTRACTED" if len(complete) == len(assigned) else "INCOMPLETE"
    done_obj = {
        "header": HEADER, "stamp": STAMP, "task": TASK_ID, "part": part,
        "done": bool(status == "EXTRACTED"), "status": status,
        "assigned_shards": assigned, "complete_shards": complete_assigned(work, assigned, names),
        "skipped_shards": skipped, "n_images": n_images, "total_shards": total_shards,
        "images_sha256": images_sha, "pilot": pilot,
        "proof_synthetic": proof, "publish_log_tail": pub_log[-3:],
        "elapsed_s": round(time.time() - t_start, 2), "utc": utcnow(),
    }
    rec_final, man_final = do_publish_part(work, names, total_shards, part, assigned, True,
                                           done_obj=done_obj,
                                           message="p0-r1a part %s final shards" % part)
    done_obj["final_publish_ok"] = rec_final.get("ok")
    log("final_part_publish", part=part, ok=rec_final.get("ok"),
        complete=man_final["n_complete"], status=status)
    if status != "EXTRACTED":
        write_json_atomic(os.path.join(out_dir, "status.json"),
                          {"status": status, "part": part, "done": done_obj, "utc": utcnow()})
        return 1
    if part == "b":
        write_json_atomic(os.path.join(out_dir, "status.json"),
                          {"status": "DONE", "part": "b", "done": done_obj, "utc": utcnow()})
        log("part_b_done", elapsed_s=round(time.time() - t_start, 2))
        return 0

    # ---- finalize (part a polls part b; part all uses only local shards) ----
    done_b = None
    b_files = {}
    if part == "a":
        done_b = wait_for_done_b(work)
        log("part_b_done_seen", complete_b=len(done_b.get("complete_shards", [])))
        dlb = os.path.join(work, "shards_b")
        if os.path.isdir(dlb):
            shutil.rmtree(dlb)
        os.makedirs(dlb)
        r = kaggle_cli(["datasets", "download", SHARDS_SLUG_B, "-p", dlb, "--unzip", "-q"])
        if r["rc"] != 0:
            raise RuntimeError("download shards-b failed")
        for root, _, files in os.walk(dlb):
            for f in files:
                if f.startswith("shard_") and f.endswith(".npz"):
                    b_files[f] = os.path.join(root, f)
        b_manifest = None
        for root, _, files in os.walk(dlb):
            if "manifest.json" in files:
                b_manifest = json.load(open(os.path.join(root, "manifest.json")))
                break
        if b_manifest is None:
            raise FileNotFoundError("shards-b manifest missing")
        assigned_b = [s for s in range(total_shards) if s % 2 == 1]
        for s in assigned_b:
            fn = os.path.basename(shard_path(work, s))
            info = b_manifest["files"].get(fn)
            if info is None or fn not in b_files:
                raise ValueError("part b shard missing " + fn)
            if sha256_file(b_files[fn]) != info["sha256"]:
                raise ValueError("part b shard sha mismatch " + fn)
    # combine in shard order
    final_dir = os.path.join(work, "final")
    os.makedirs(final_dir, exist_ok=True)
    eds, ecs, exs, all_names = [], [], [], []
    for s in range(total_shards):
        sl = shard_slice(names, s)
        if part == "all" or s % 2 == 0:
            p = shard_path(work, s)
        else:
            p = b_files[os.path.basename(shard_path(work, s))]
        if not validate_shard(p, sl):
            raise ValueError("shard invalid " + str(s))
        with np.load(p, allow_pickle=False) as z:
            eds.append(z["embed_dinov2ref"].astype(np.float32))
            ecs.append(z["embed_clip"].astype(np.float32))
            exs.append(z["embed_convnext"].astype(np.float32))
            all_names.extend(str(x) for x in z["image_name"].tolist())
    if all_names != names:
        raise ValueError("combined order mismatch")
    E_D = np.concatenate(eds); E_C = np.concatenate(ecs); E_X = np.concatenate(exs)
    for arr, dim in ((E_D, 768), (E_C, 768), (E_X, 1024)):
        if arr.shape != (n_images, dim) or arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise ValueError("final array check failed")
    start_info = json.load(open(os.path.join(work, "start.json")))
    preprocessing = start_info.get("preprocessing", {})
    versions = start_info.get("versions", {})
    names_arr = np.array(names)
    feat_files = {}

    def save_feat(fname, embed, pin, extra):
        p = os.path.join(final_dir, fname)
        np.savez(p, embed=embed, image_name=names_arr,
                 n_images=np.int64(n_images), dim=np.int64(pin["dim"]),
                 model_id=np.array(pin["model_id"]), hf_revision=np.array(pin["revision"]),
                 weight_sha256=np.array(pin["weight_sha256"]),
                 pooling=np.array(pin["pooling"]),
                 preprocessing=np.array(json.dumps(extra, sort_keys=True)),
                 row_order=np.array("image_name ascending (p0-r1a cohort.csv order)"),
                 header=np.array(HEADER), stamp=np.array(STAMP), task=np.array(TASK_ID))
        feat_files[fname] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}

    save_feat("features_dinov2ref.npz", E_D, DINO,
              {"preprocessing": preprocessing.get("dinov2_processor")})
    save_feat("features_clip.npz", E_C, CLIP,
              {"preprocessing": preprocessing.get("clip_processor")})
    save_feat("features_convnext.npz", E_X, CONVNEXT,
              {"preprocessing": preprocessing.get("convnext_data_config"),
               "transform_class": preprocessing.get("convnext_transform_class"),
               "timm_version": versions.get("timm")})
    shutil.copyfile(os.path.join(work, "cohort", "cohort.csv"),
                    os.path.join(final_dir, "cohort.csv"))
    log("combined", part="a", n=n_images, files=feat_files)

    checks = {"utc": utcnow(), "labels_read": False}
    rc = run_sub(["--colab-check-reextract", "--work", work, "--out",
                  os.path.join(out_dir, "check_reextract.json")], "check_reextract.log",
                 timeout=1800)
    checks["reextract_rc"] = int(rc)
    if rc == 0:
        checks["reextract"] = json.load(open(os.path.join(out_dir, "check_reextract.json")))
    rc = run_sub(["--colab-check-pad20", "--work", work, "--out",
                  os.path.join(out_dir, "check_pad20.json")], "check_pad20.log",
                 timeout=3600)
    checks["pad20_rc"] = int(rc)
    if rc == 0:
        checks["pad20"] = json.load(open(os.path.join(out_dir, "check_pad20.json")))
    write_json_atomic(os.path.join(out_dir, "checks.json"), checks)
    log("checks_done", reextract_rc=checks["reextract_rc"], pad20_rc=checks["pad20_rc"])

    elapsed = round(time.time() - t_start, 2)
    manifest = {
        "header": HEADER, "stamp": STAMP, "task": TASK_ID,
        "purpose": "p0-r1a ISIC 2020 handover: cohort + row-aligned Paper 0 encoder features (private)",
        "row_order": "image_name ascending (byte order); cohort.csv and all feature files share it",
        "n_rows": n_images, "n_patients": cohort_man.get("n_patients"),
        "images_sha256": images_sha,
        "cohort_alignment_ok": True,
        "cohort_csv": {"name": "cohort.csv",
                       "sha256": sha256_file(os.path.join(final_dir, "cohort.csv"))},
        "files": feat_files,
        "arrays": {"features_dinov2ref.npz": {"embed": [n_images, 768]},
                   "features_clip.npz": {"embed": [n_images, 768]},
                   "features_convnext.npz": {"embed": [n_images, 1024]}},
        "encoders": [DINO, CLIP, CONVNEXT],
        "preprocessing": preprocessing, "library_versions": versions,
        "labels_read": False, "checks": checks,
        "resume_proof_synthetic": proof, "pilot": pilot,
        "done_b": (None if done_b is None else
                   {k: done_b.get(k) for k in ("part", "done", "status",
                                               "complete_shards", "assigned_shards",
                                               "elapsed_s")}),
        "timing": {"elapsed_s": elapsed, "start_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)), "end_utc": utcnow(),
            "platform": "Colab", "gpu": versions.get("gpu"),
            "gpu_hours_session_a": round(elapsed / 3600.0, 4)},
        "publish_log": pub_log[-5:],
    }
    write_json_atomic(os.path.join(final_dir, "handover_manifest.json"), manifest)
    expected = {"cohort.csv": os.path.getsize(os.path.join(final_dir, "cohort.csv")),
                "handover_manifest.json": os.path.getsize(
                    os.path.join(final_dir, "handover_manifest.json"))}
    for k, v in feat_files.items():
        expected[k] = v["bytes"]
    fin = publish_private(final_dir, HANDOVER_SLUG, "p0-r1a-handover",
                          "p0-r1a handover: cohort + 3-encoder features (Colab run)",
                          expected, verify_files=("handover_manifest.json",),
                          attempts=10, sleep_s=5.0)
    log("final_publish", part="a", ok=fin.get("ok"), action=fin.get("action"))
    agg = dict(manifest)
    agg["final_publish"] = {k: fin.get(k) for k in ("ok", "action", "rc", "isPrivate",
                                                     "download_verify", "errors")}
    write_json_atomic(os.path.join(out_dir, "r1a_handover_manifest.json"), agg)
    scan = scan_tokens([out_dir, final_dir])
    write_json_atomic(os.path.join(out_dir, "token_scan_vm.json"), scan)
    status_obj = {"status": "DONE" if fin.get("ok") else "FINAL_PUBLISH_FAILED",
                  "part": "a", "elapsed_s": elapsed, "n_rows": n_images,
                  "checks_ok": bool(checks.get("reextract_rc") == 0
                                    and checks.get("pad20_rc") == 0),
                  "final_publish_ok": fin.get("ok"), "utc": utcnow()}
    write_json_atomic(os.path.join(out_dir, "status.json"), status_obj)
    log("done", **status_obj)
    return 0


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv and argv[0] == "--part":
        part = argv[argv.index("--part") + 1]
        token_path = argv[argv.index("--token-file") + 1]
        try:
            sys.exit(colab_part_main(part, token_path))
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            od = "/content/r1a_out_" + part
            os.makedirs(od, exist_ok=True)
            write_json_atomic(os.path.join(od, "status.json"),
                              {"status": "EXCEPTION", "part": part,
                               "error": repr(exc)[:500], "utc": utcnow()})
            sys.exit(1)
    elif argv and argv[0] in ("--colab-check-reextract", "--colab-check-pad20"):
        sys.exit(colab_check_entry(argv))
    elif argv and argv[0] in ("--proof-clean", "--proof-kill", "--proof-resume"):
        sys.exit(proof_entry(argv))
    else:
        print("usage: r1a_colab.py --part a|b --token-file PATH", flush=True)
        sys.exit(2)
