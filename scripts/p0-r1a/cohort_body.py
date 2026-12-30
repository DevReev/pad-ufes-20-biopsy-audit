# === cohort_body.py: p0-r1a cohort step (Kaggle CPU kernel body) ===
# Runs on the VM only.  Never writes dataset rows to the Mac.

def log(event, **kw):
    rec = {"utc": utcnow(), "event": event}
    rec.update(kw)
    print(json.dumps(rec, sort_keys=True, ensure_ascii=False), flush=True)


def find_input_file(name):
    hits = []
    for root, _, files in os.walk("/kaggle/input"):
        if name in files:
            hits.append(os.path.join(root, name))
    if not hits:
        raise FileNotFoundError("input file %s not found under /kaggle/input" % name)
    hits.sort(key=lambda p: (len(p), p))
    return hits[0]


def kaggle_cli(args, timeout=600):
    import subprocess
    cmd = ["kaggle"] + list(args)
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return {"rc": res.returncode, "stdout": res.stdout[-4000:], "stderr": res.stderr[-2000:]}


def redact(text):
    out = text or ""
    for pat in (re.compile(r"hf_[A-Za-z0-9]{16,}"), re.compile(r"KGAT_[A-Za-z0-9_\-]{10,}"),
                re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"), re.compile(r"\bghp_[A-Za-z0-9]{16,}")):
        out = pat.sub("[redacted]", out)
    return out


def main():
    t0 = time.time()
    out_dir = "/kaggle/working/out"
    work = "/kaggle/working/cohort"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    log("start", task=TASK_ID, header=HEADER, stamp=STAMP,
        protocol_sha256=PROTOCOL_SHA256)

    # ---- sealed manifest from attached private bundle dataset ----
    bundle_path = find_input_file(BUNDLE_MANIFEST_NAME)
    bbytes = open(bundle_path, "rb").read()
    bsha = sha256_bytes(bbytes)
    if bsha != SEALED_MANIFEST_SHA256 or len(bbytes) != SEALED_MANIFEST_BYTES:
        raise ValueError("bundle_manifest pin mismatch bytes=%d" % len(bbytes))
    sealed_set = load_sealed_set(json.loads(bbytes.decode("utf-8")))
    log("sealed_manifest_ok", n_hashes=len(sealed_set))

    # ---- official metadata CSVs ----
    status, _, meta_bytes = http_get_retry(META_V2_URL, timeout=180)
    if len(meta_bytes) != META_V2_BYTES or sha256_bytes(meta_bytes) != META_V2_SHA256:
        raise ValueError("GroundTruth_v2 pin mismatch bytes=%d" % len(meta_bytes))
    meta_rows = parse_meta_v2(meta_bytes.decode("utf-8"))
    status, _, dup_bytes = http_get_retry(DUPLICATES_URL, timeout=180)
    dup_sha = sha256_bytes(dup_bytes)
    if dup_sha != DUPLICATES_SHA256_PRIOR:
        log("duplicates_sha_note", observed=dup_sha, prior=DUPLICATES_SHA256_PRIOR)
    dup_pairs = parse_duplicates(dup_bytes.decode("utf-8"))
    log("official_csv_ok", meta_rows=len(meta_rows), duplicate_pairs=len(dup_pairs),
        duplicates_sha256=dup_sha)

    # ---- archive API v2 join (collection 70) ----
    archive_by_id, archive_info = fetch_archive_records(log)
    log("archive_ok", **archive_info)

    # ---- plan ----
    plan = build_plan(meta_rows, dup_pairs, sealed_set)
    rows = plan["rows"]
    stats = plan["stats"]
    log("plan_ok", **stats)

    # ---- join + counts ----
    classified = classify_cohort(rows, archive_by_id)
    counts = classified["counts"]
    checks = verify_counts_from_rows(classified["joined_rows"], counts)
    if not checks["ok"]:
        raise ValueError("counts self-check failed: %r" % (checks["problems"],))

    source_info = {
        "groundtruth_v2": {"url": META_V2_URL, "sha256": META_V2_SHA256,
                           "bytes": META_V2_BYTES},
        "duplicates": {"url": DUPLICATES_URL, "sha256": dup_sha, "bytes": len(dup_bytes)},
        "sealed_manifest": {"sha256": bsha, "bytes": len(bbytes),
                            "n_hashes": len(sealed_set)},
        "archive_api": archive_info,
        "plan": stats,
        "counts_selfcheck": checks,
    }
    full = {
        "header": HEADER,
        "stamp": STAMP,
        "task": TASK_ID,
        "protocol_sha256": PROTOCOL_SHA256,
        "source": source_info,
        "counts": counts,
    }
    counts_path = os.path.join(out_dir, "cohort_counts.json")
    write_json_atomic(counts_path, full)
    write_json_atomic(os.path.join(out_dir, "checks.json"), checks)

    # ---- cohort table (private dataset only) ----
    csv_path = os.path.join(work, "cohort.csv")
    cols = ["image_name", "patient_id", "target", "biopsied", "confirm_type",
            "source", "patient_source", "licence", "diagnosis_1", "lesion_id"]
    tmp = csv_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in classified["joined_rows"]:
            w.writerow([
                r["image_name"], r["patient_id"], int(r["target"]),
                1 if r["biopsied"] else 0,
                "" if r["confirm_type"] is None else r["confirm_type"],
                "" if r["source"] is None else r["source"],
                "" if r["patient_source"] is None else r["patient_source"],
                "" if r["licence"] is None else r["licence"],
                "" if r["diagnosis_1"] is None else r["diagnosis_1"],
                r.get("lesion_id", ""),
            ])
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, csv_path)
    csv_sha = sha256_file(csv_path)
    csv_bytes = os.path.getsize(csv_path)
    manifest = {
        "header": HEADER,
        "stamp": STAMP,
        "task": TASK_ID,
        "purpose": "p0-r1a handover: ISIC 2020 cohort table (private, VM side only)",
        "row_order": "image_name ascending (byte order); feature files share this order",
        "n_rows": len(classified["joined_rows"]),
        "n_patients": counts["groups"]["patients"]["total"],
        "columns": cols,
        "files": {"cohort.csv": {"bytes": csv_bytes, "sha256": csv_sha}},
        "cohort_counts_file": "cohort_counts.json",
        "protocol_sha256": PROTOCOL_SHA256,
        "gate_pass": counts["gate_pass"],
    }
    man_path = os.path.join(work, "cohort_manifest.json")
    write_json_atomic(man_path, manifest)
    import shutil
    shutil.copyfile(counts_path, os.path.join(work, "cohort_counts.json"))
    log("cohort_table_written", rows=len(classified["joined_rows"]), csv_bytes=csv_bytes,
        csv_sha256=csv_sha, gate_pass=counts["gate_pass"])

    # ---- publish handover v1 (private) ----
    pub = {
        "ok": False,
        "dataset": HANDOVER_SLUG,
        "gate_pass": counts["gate_pass"],
    }
    try:
        meta = {
            "id": HANDOVER_SLUG,
            "title": "p0-r1a-handover",
            "subtitle": "ISIC 2020 cohort + Paper 0 encoder features (private, research only)",
            "description": ("%s\n%s\np0-r1a handover dataset: cohort.csv + feature "
                            "arrays for Protocol R1 replication. Private; never public."
                            % (HEADER, STAMP)),
            "isPrivate": True,
            "licenses": [{"name": "other"}],
        }
        write_json_atomic(os.path.join(work, "dataset-metadata.json"), meta)
        st = kaggle_cli(["datasets", "status", HANDOVER_SLUG])
        if st["rc"] == 0:
            res = kaggle_cli(["datasets", "version", "-p", work, "--dir-mode", "zip",
                              "-m", "p0-r1a cohort (corrected archive join)", "-q"])
            pub["action"] = "version"
        else:
            res = kaggle_cli(["datasets", "create", "-p", work, "--dir-mode", "zip", "-q"])
            pub["action"] = "create"
        pub["create_rc"] = res["rc"]
        pub["create_tail"] = redact((res["stdout"] + "\n" + res["stderr"])[-600:])
        if res["rc"] == 0:
            vdir = os.path.join(work, "verify_meta")
            os.makedirs(vdir, exist_ok=True)
            r2 = kaggle_cli(["datasets", "metadata", "-p", vdir, HANDOVER_SLUG])
            mfile = os.path.join(vdir, "dataset-metadata.json")
            is_private = None
            if os.path.isfile(mfile):
                def _find_priv(node, depth=0):
                    if depth > 6:
                        return None
                    if isinstance(node, dict):
                        if "isPrivate" in node:
                            return bool(node["isPrivate"])
                        for v in node.values():
                            r = _find_priv(v, depth + 1)
                            if r is not None:
                                return r
                    elif isinstance(node, list):
                        for v in node:
                            r = _find_priv(v, depth + 1)
                            if r is not None:
                                return r
                    return None
                try:
                    is_private = _find_priv(json.load(open(mfile)))
                except Exception:
                    is_private = None
            pub["metadata_rc"] = r2["rc"]
            pub["isPrivate"] = is_private
            r3 = kaggle_cli(["datasets", "files", HANDOVER_SLUG, "--format", "csv"])
            pub["files_rc"] = r3["rc"]
            pub["files_listing"] = redact(r3["stdout"][-1200:])
            vdir2 = os.path.join(work, "verify_dl")
            os.makedirs(vdir2, exist_ok=True)
            r4 = kaggle_cli(["datasets", "download", HANDOVER_SLUG, "-f",
                             "cohort_manifest.json", "-p", vdir2, "--unzip", "-q"])
            pub["download_rc"] = r4["rc"]
            dl = os.path.join(vdir2, "cohort_manifest.json")
            pub["manifest_download_sha256"] = sha256_file(dl) if os.path.isfile(dl) else None
            pub["manifest_sha_match"] = (pub["manifest_download_sha256"] ==
                                         sha256_file(man_path))
            pub["ok"] = bool(pub["isPrivate"] is True and pub["manifest_sha_match"])
    except Exception as exc:  # noqa: BLE001
        pub["error"] = repr(exc)[:500]
    write_json_atomic(os.path.join(out_dir, "cohort_publish.json"), pub)
    log("publish", ok=pub.get("ok"), isPrivate=pub.get("isPrivate"),
        manifest_sha_match=pub.get("manifest_sha_match"))

    # token-shape scan over our own outputs only (shape only)
    scan = scan_tokens([out_dir, work])
    write_json_atomic(os.path.join(out_dir, "token_scan_kernel.json"), scan)
    log("done", elapsed_s=round(time.time() - t0, 2), gate_pass=counts["gate_pass"],
        publish_ok=pub.get("ok"), token_scan_ok=scan["ok"])


if __name__ == "__main__":
    main()
