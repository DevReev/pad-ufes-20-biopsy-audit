# === helper_body.py: p0-r1a Kaggle helper worker (GPU or CPU), disjoint shards from the end ===
# No proof/benchmark; verified shard saves with sha256 and row-alignment checks.

HELPER_WALL_CAP_DEFAULT = 1100.0


def helper_stage(work, tag, slug, names, total_shards, assigned, final, done_obj=None):
    stage = os.path.join(work, "stage")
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
    man = {"header": HEADER, "stamp": STAMP, "task": TASK_ID,
           "kind": "p0-r1a helper shard set", "tag": tag, "total_shards": total_shards,
           "shard_size": SHARD_SIZE, "assigned_shards": list(assigned),
           "complete_shards": complete, "n_assigned": len(assigned),
           "n_complete": len(complete), "n_images_total": len(names),
           "n_images_done": sum(files[os.path.basename(shard_path(work, s))]["n"]
                                for s in complete),
           "files": files, "done": bool(final), "published_utc": utcnow(),
           "encoders": [DINO, CLIP, CONVNEXT]}
    expected = {}
    if final:
        df = "done_%s.json" % tag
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
        ver.append("done_%s.json" % tag)
    return stage, man, expected, ver


def helper_main(argv):
    tag = argv[argv.index("--tag") + 1]
    shards = [int(x) for x in argv[argv.index("--shards") + 1].split(",") if x != ""]
    slug = argv[argv.index("--slug") + 1]
    device = argv[argv.index("--device") + 1] if "--device" in argv else "gpu"
    wall_cap = float(argv[argv.index("--wall-cap") + 1]) if "--wall-cap" in argv else HELPER_WALL_CAP_DEFAULT
    check_shard = int(argv[argv.index("--check-shard") + 1]) if "--check-shard" in argv else None
    t_start = time.time()
    work = "/tmp/p0r1a_h_" + tag
    out_dir = "/kaggle/working/out"
    os.makedirs(work, exist_ok=True)
    os.makedirs(os.path.join(work, "shards"), exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    log("helper_start", tag=tag, n_shards=len(shards), first=shards[0] if shards else None,
        last=shards[-1] if shards else None, device=device, wall_cap=wall_cap)
    names, cohort_man, cohort_csv = download_cohort(os.path.join(work, "cohort"))
    n_images = len(names)
    total_shards = n_shards_for(n_images)
    for s in shards:
        if s < 0 or s >= total_shards:
            raise ValueError("shard out of range %d" % s)
    log("helper_plan_ok", tag=tag, n_images=n_images, total_shards=total_shards,
        cohort_sha256=sha256_file(cohort_csv))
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
    dev = "cuda:0" if device == "gpu" else "cpu"
    enc = load_encoders(dev)
    ncpu = os.cpu_count() or 4
    threads = max(4, min(16, ncpu * 2)) if device == "gpu" else max(2, min(8, ncpu))
    pool = ReaderPool()
    log("helper_models_loaded", tag=tag, device=dev, threads=threads, cpus=ncpu,
        gpu=(enc["versions"].get("gpu")))

    check_res = None
    if check_shard is not None:
        # compare this machine's result for a shard already extracted on the Colab T4
        cdir = os.path.join(work, "ref_shard")
        os.makedirs(cdir, exist_ok=True)
        fn = "shard_%04d.npz" % check_shard
        r = kaggle_cli(["datasets", "download", "p0author/p0-r1a-shards-b",
                        "-f", fn, "-p", cdir, "--unzip", "-q"])
        ref = None
        for root, _, files in os.walk(cdir):
            if fn in files:
                ref = os.path.join(root, fn)
                break
        if r["rc"] != 0 or ref is None:
            write_json_atomic(os.path.join(out_dir, "cpu_check_%s.json" % tag),
                              {"ok": False, "error": "reference shard download failed",
                               "utc": utcnow()})
            log("helper_check_failed", tag=tag)
            return 1
        timing = {"t0": time.time()}
        process_shard(work, enc, 0, check_shard, names, entries, pool, threads, timing)
        mine = shard_path(work, check_shard)
        check_res = {"tag": tag, "shard": check_shard, "utc": utcnow(),
                     "threshold_min_cosine": 0.9999, "encoders": {}}
        ok = True
        with np.load(ref, allow_pickle=False) as zr, np.load(mine, allow_pickle=False) as zm:
            for key, name in (("embed_dinov2ref", "dinov2ref"),
                              ("embed_clip", "clip"),
                              ("embed_convnext", "convnext")):
                cmp = _compare_arrays(zm[key], zr[key])
                check_res["encoders"][name] = cmp
                ok = ok and (cmp["min_cosine"] >= 0.9999)
        check_res["ok"] = bool(ok)
        check_res["seconds"] = round(time.time() - timing["t0"], 2)
        write_json_atomic(os.path.join(out_dir, "cpu_check_%s.json" % tag), check_res)
        log("helper_cpu_check", tag=tag, ok=ok, seconds=check_res["seconds"])
        if not ok:
            write_json_atomic(os.path.join(out_dir, "status_%s.json" % tag),
                              {"status": "CPU_CHECK_FAILED", "tag": tag,
                               "check": check_res, "utc": utcnow()})
            return 0
        # the reference shard is already available locally and used for publication too

    pub_log = []
    last_pub = time.time()
    status = "RUNNING"
    for s in shards:
        if time.time() - t_start > wall_cap:
            status = "WALL_CAP"
            break
        sl = shard_slice(names, s)
        if os.path.isfile(shard_path(work, s)) and validate_shard(shard_path(work, s), sl):
            log("helper_shard_skipped", tag=tag, shard=s)
            continue
        timing = {"t0": time.time()}
        meta = process_shard(work, enc, 0, s, names, entries, pool, threads, timing)
        log("helper_shard_done", tag=tag, shard=s, n=meta["n"], seconds=meta["seconds"],
            sha256=meta["sha256"][:16])
        if time.time() - last_pub >= 180.0:
            stage, man, expected, ver = helper_stage(work, tag, slug, names, total_shards,
                                                    shards, False)
            rec = publish_private(stage, slug, "p0-r1a-shards-" + tag,
                                  "p0-r1a helper %s shards: %d/%d" % (
                                      tag, man["n_complete"], man["n_assigned"]),
                                  expected, verify_files=ver, attempts=8, sleep_s=5.0)
            rec["tag"] = tag
            rec["n_complete"] = man["n_complete"]
            pub_log.append(rec)
            write_json_atomic(os.path.join(work, "pub_log.json"), pub_log)
            last_pub = time.time()
            log("helper_published", tag=tag, ok=rec.get("ok"), complete=man["n_complete"])
    done_obj = {"header": HEADER, "stamp": STAMP, "task": TASK_ID, "tag": tag,
                "done": bool(status in ("RUNNING", "WALL_CAP")),
                "status": status, "assigned_shards": shards,
                "complete_shards": complete_assigned(work, shards, names),
                "cpu_check": check_res, "elapsed_s": round(time.time() - t_start, 2),
                "utc": utcnow(), "device": device}
    stage, man, expected, ver = helper_stage(work, tag, slug, names, total_shards,
                                            shards, True, done_obj)
    rec_final = publish_private(stage, slug, "p0-r1a-shards-" + tag,
                                "p0-r1a helper %s final shards" % tag,
                                expected, verify_files=ver, attempts=8, sleep_s=5.0)
    done_obj["final_publish_ok"] = rec_final.get("ok")
    write_json_atomic(os.path.join(out_dir, "status_%s.json" % tag),
                      {"status": status, "tag": tag, "done": done_obj,
                       "publish_ok": rec_final.get("ok"), "utc": utcnow()})
    log("helper_done", tag=tag, status=status, ok=rec_final.get("ok"),
        complete=man["n_complete"], elapsed_s=round(time.time() - t_start, 2))
    return 0


