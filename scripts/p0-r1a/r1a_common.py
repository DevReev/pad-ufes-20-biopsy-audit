"""p0-r1a shared code (stdlib only): ISIC 2020 cohort plan, counts and official-source image reader.

Header: REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)
Stamp:  RESEARCH ONLY - NON-COMMERCIAL (part of ISIC 2020 is CC BY-NC)

No dataset rows live in this file.  It is embedded verbatim in both emitted
Kaggle kernels (cohort CPU kernel and feature GPU kernel) so both derive the
identical kept-image list and row order.
"""
import base64
import csv
import hashlib
import http.client
import io
import json
import os
import re
import struct
import time
import urllib.parse
import zlib

HEADER = ("REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before "
          "scoring; not registered)")
STAMP = "RESEARCH ONLY - NON-COMMERCIAL (part of ISIC 2020 is CC BY-NC)"
TASK_ID = "p0-r1a"

PROTOCOL_SHA256 = "dd6d01a7522ef837273d5c8db2fa66c080b36aa7c66203e4f5891b18b1291b1b"

# ---- official ISIC 2020 anonymous S3 (pins from exp2-isic20 / cx02c) ----
ISIC_S3_2020_BASE = "https://isic-archive.s3.amazonaws.com/challenges/2020/"
META_V2_NAME = "ISIC_2020_Training_GroundTruth_v2.csv"
META_V2_URL = ISIC_S3_2020_BASE + META_V2_NAME
META_V2_BYTES = 2387418
META_V2_SHA256 = "a1c7c97c59e5f49232dfe3b6f6817efaaee5dbf9bcb4ce584c1889e641be5c4e"
DUPLICATES_NAME = "ISIC_2020_Training_Duplicates.csv"
DUPLICATES_URL = ISIC_S3_2020_BASE + DUPLICATES_NAME
DUPLICATES_SHA256_PRIOR = "ddfd6c2d42430bd3581f3b2116bdb1433462a7109c715a02bf7f51115fcfabce"
JPEG_ZIP_NAME = "ISIC_2020_Training_JPEG.zip"
JPEG_ZIP_URL = ISIC_S3_2020_BASE + JPEG_ZIP_NAME
JPEG_ZIP_BYTES = 24707698022

# ---- sealed-121 hash manifest (pre-existing private dataset) ----
BUNDLE_MANIFEST_NAME = "bundle_manifest.json"
SEALED_MANIFEST_SHA256 = "d9c51034748d296e01bcfeabcec9ddb00bb7e182edbf22a8e155f2229e66eb15"
SEALED_MANIFEST_BYTES = 11491
SEALED_COUNT = 121

# ---- ISIC Archive API v2, collection 70 ----
ARCHIVE_COLLECTION = 70
ARCHIVE_IMAGES_API = "https://api.isic-archive.com/api/v2/images/"
ARCHIVE_IMAGES_SEARCH_API = "https://api.isic-archive.com/api/v2/images/search/"
ARCHIVE_PAGE_LIMIT = 500
ARCHIVE_COLLECTION_METADATA = "https://api.isic-archive.com/collections/70/metadata/"
USER_AGENT = "medcv-p0-r1a/1.0 (research; non-commercial)"

# ---- encoders: exact Paper 0 pins ----
DINO = {
    "name": "dinov2ref",
    "model_id": "facebook/dinov2-base",
    "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
    "weight_file": "model.safetensors",
    "weight_bytes": 346345912,
    "weight_sha256": "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
    "dim": 768,
    "pooling": "cls_pooler_output",
    "licence": "apache-2.0",
}
CLIP = {
    "name": "clip",
    "model_id": "openai/clip-vit-base-patch16",
    "revision": "57c216476eefef5ab752ec549e440a49ae4ae5f3",
    "weight_file": "pytorch_model.bin",
    "weight_bytes": 598641023,
    "weight_sha256": "ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0",
    "dim": 768,
    "pooling": "pooler_output",
    "licence": "mit",
}
CONVNEXT = {
    "name": "convnext",
    "model_id": "timm/convnext_base.fb_in22k_ft_in1k",
    "model_name": "convnext_base.fb_in22k_ft_in1k",
    "revision": "67758fcbcf9f007ec7630bf8636b74a8f24e52a0",
    "weight_file": "model.safetensors",
    "weight_bytes": 354400320,
    "weight_sha256": "4853efc8d5dd3ed9b0f888a9c601d7556373599f944f9ac79af8b8ec81aa7381",
    "dim": 1024,
    "pooling": "global average pool then flatten; pre-classifier (pre_logits=True)",
    "licence": "apache-2.0",
    "timm_pin": "1.0.32",
}
ENCODERS = (DINO, CLIP, CONVNEXT)

# ---- handover dataset slugs ----
KAGGLE_USER = "p0author"
HANDOVER_SLUG = "p0author/p0-r1a-handover"
SHARDS_SLUG = "p0author/p0-r1a-feat-shards"

# ---- feasibility gate thresholds (PROTOCOL-R1) ----
GATE_MIN_POSITIVE_PATIENTS = 200
GATE_MIN_RETAINED_NEGATIVE_PATIENTS = 100
GATE_MIN_REMOVED_NEGATIVE_PATIENTS = 100

# ---- budgets ----
GPU_BUDGET_H = 3.5
CPU_BUDGET_H = 3.0

DUP_SALT = "p0-r1a-dup|"


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def write_json_atomic(path, obj):
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, ensure_ascii=False, default=str)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return sha256_file(path)


def http_get(url, timeout=120, headers=None):
    u = urllib.parse.urlparse(url)
    conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=timeout)
    path = u.path + (("?" + u.query) if u.query else "")
    h = {"User-Agent": USER_AGENT}
    if headers:
        h.update(headers)
    try:
        conn.request("GET", path, headers=h)
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, dict(resp.getheaders()), body
    finally:
        conn.close()


def http_get_retry(url, timeout=120, tries=4, sleep_s=2.0, headers=None):
    last = None
    for i in range(tries):
        try:
            status, hdrs, body = http_get(url, timeout=timeout, headers=headers)
            if status == 200:
                return status, hdrs, body
            last = "HTTP %s" % status
        except Exception as exc:  # noqa: BLE001
            last = repr(exc)
        time.sleep(sleep_s * (i + 1))
    raise RuntimeError("GET failed %s: %s" % (url, last))


# --------------------------------------------------------------------------- #
# Official metadata CSVs
# --------------------------------------------------------------------------- #
META_V2_COLUMNS = [
    "image_name", "patient_id", "lesion_id", "sex", "age_approx",
    "anatom_site_general_challenge", "diagnosis", "benign_malignant", "target",
]


def parse_meta_v2(text):
    """Parse official GroundTruth_v2 CSV text into rows (needed columns only)."""
    reader = csv.reader(io.StringIO(text.lstrip("\ufeff")))
    try:
        header = next(reader)
    except StopIteration:
        raise ValueError("empty GroundTruth_v2 CSV")
    if list(header) != META_V2_COLUMNS:
        raise ValueError("GroundTruth_v2 header mismatch: %r" % (header,))
    idx = {n: i for i, n in enumerate(header)}
    rows = []
    seen = set()
    for row_no, raw in enumerate(reader, start=2):
        if not raw or (len(raw) == 1 and raw[0].strip() == ""):
            continue
        if len(raw) != len(header):
            raise ValueError("metadata row %d column count" % row_no)
        image_name = str(raw[idx["image_name"]]).strip()
        patient_id = str(raw[idx["patient_id"]]).strip()
        lesion_id = str(raw[idx["lesion_id"]]).strip()
        if not image_name or image_name in seen:
            raise ValueError("bad/duplicate image_name at row %d" % row_no)
        seen.add(image_name)
        t = float(str(raw[idx["target"]]).strip())
        if t not in (0.0, 1.0):
            raise ValueError("target not 0/1 at row %d" % row_no)
        rows.append({
            "image_name": image_name,
            "patient_id": patient_id,
            "lesion_id": lesion_id,
            "target": int(t),
        })
    return rows


def parse_duplicates(text):
    reader = csv.reader(io.StringIO(text.lstrip("\ufeff")))
    try:
        header = next(reader)
    except StopIteration:
        raise ValueError("empty duplicates CSV")
    if [h.strip() for h in header] != ["image_name_1", "image_name_2"]:
        raise ValueError("duplicates header mismatch: %r" % (header,))
    pairs = []
    for row_no, raw in enumerate(reader, start=2):
        if not raw or (len(raw) == 1 and raw[0].strip() == ""):
            continue
        if len(raw) < 2:
            raise ValueError("duplicates row %d too few columns" % row_no)
        a, b = str(raw[0]).strip(), str(raw[1]).strip()
        if not a or not b or a == b:
            raise ValueError("bad duplicates row %d" % row_no)
        pairs.append((a, b))
    return pairs


def load_sealed_set(manifest_obj):
    hs = manifest_obj.get("sealed_patient_sha256")
    if not isinstance(hs, list) or len(hs) != SEALED_COUNT:
        raise ValueError("sealed manifest hash list invalid")
    if len(set(hs)) != len(hs) or any(
            not re.fullmatch(r"[0-9a-f]{64}", str(h)) for h in hs):
        raise ValueError("sealed manifest hashes malformed")
    if int(manifest_obj.get("sealed_count", -1)) != SEALED_COUNT:
        raise ValueError("sealed_count mismatch")
    return set(str(h) for h in hs)


# --------------------------------------------------------------------------- #
# Cohort plan: sealed exclusion + duplicate collapse (label-blind hash)
# --------------------------------------------------------------------------- #
def build_plan(meta_rows, dup_pairs, sealed_set):
    """Return the kept cohort rows sorted by image_name plus plan statistics."""
    raw_images = len(meta_rows)
    raw_patients = len({r["patient_id"] for r in meta_rows})
    sealed_rows = []
    plan_rows = []
    excluded_patients = set()
    for r in meta_rows:
        ph = sha256_bytes(str(r["patient_id"]).encode("utf-8"))
        if ph in sealed_set:
            excluded_patients.add(r["patient_id"])
            sealed_rows.append(r)
            continue
        plan_rows.append(r)
    plan_names = {r["image_name"] for r in plan_rows}
    if any(sha256_bytes(str(r["patient_id"]).encode("utf-8")) in sealed_set
           for r in plan_rows):
        raise ValueError("sealed patient remains after exclusion")

    # union-find over official duplicate pairs restricted to the permitted bed
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pairs_in_bed = 0
    pairs_touching_plan = 0
    for a, b in dup_pairs:
        ina, inb = a in plan_names, b in plan_names
        if ina and inb:
            pairs_in_bed += 1
            union(a, b)
        if ina or inb:
            pairs_touching_plan += 1
    groups = {}
    for name in list(parent.keys()):
        groups.setdefault(find(name), set()).add(name)
    multi_groups = [g for g in groups.values() if len(g) > 1]
    removed = set()
    kept_by_group = []
    for g in multi_groups:
        ordered = sorted(g, key=lambda n: (sha256_bytes(
            (DUP_SALT + n).encode("utf-8")), n))
        kept = ordered[0]
        kept_by_group.append(kept)
        removed.update(ordered[1:])
    # any map key that ended up as root of a singleton group is untouched
    kept_rows = [r for r in plan_rows if r["image_name"] not in removed]
    kept_rows.sort(key=lambda r: r["image_name"])
    if any(sha256_bytes(str(r["patient_id"]).encode("utf-8")) in sealed_set
           for r in kept_rows):
        raise ValueError("sealed patient in kept rows")
    stats = {
        "raw_images": raw_images,
        "raw_patients": raw_patients,
        "sealed_overlap_patients_excluded": len(excluded_patients),
        "sealed_overlap_images_excluded": len(sealed_rows),
        "sealed_patients_after_exclusion": 0,
        "sealed_overlap_asserted_zero": True,
        "after_sealed_images": len(plan_rows),
        "after_sealed_patients": len({r["patient_id"] for r in plan_rows}),
        "official_duplicate_pairs": len(dup_pairs),
        "duplicate_pairs_both_in_plan": pairs_in_bed,
        "duplicate_pairs_touching_plan": pairs_touching_plan,
        "duplicate_groups_collapsed": len(multi_groups),
        "duplicate_images_removed": len(removed),
        "duplicate_groups_size_histogram": {
            str(k): sum(1 for g in multi_groups if len(g) == int(k))
            for k in sorted({len(g) for g in multi_groups})},
        "kept_images": len(kept_rows),
        "kept_patients": len({r["patient_id"] for r in kept_rows}),
        "collapse_rule": ("official duplicates pairs restricted to the "
                          "permitted bed -> connected components; keep the "
                          "image with minimum sha256('p0-r1a-dup|'+image_name)"),
    }
    return {"rows": kept_rows, "stats": stats}


# --------------------------------------------------------------------------- #
# Archive metadata (ISIC Archive API v2, collection 70)
# --------------------------------------------------------------------------- #
ARCHIVE_FIELDS = ("isic_id", "diagnosis_confirm_type", "attribution",
                  "copyright_license", "patient_id", "diagnosis_1")


def _norm_archive_record(obj):
    if not isinstance(obj, dict):
        return None
    out = {}
    for k in ARCHIVE_FIELDS:
        v = obj.get(k)
        if isinstance(v, (dict, list)):
            v = json.dumps(v, sort_keys=True)
        out[k] = None if v is None else str(v).strip()
    return out


def _flatten_meta(md, out, depth=0):
    if not isinstance(md, dict) or depth > 3:
        return
    for k, v in md.items():
        if isinstance(v, dict):
            _flatten_meta(v, out, depth + 1)
        else:
            out.setdefault(str(k), v)


def _archive_rec_from_item(it):
    """ImageOut -> flat record, merging nested metadata dicts (acquisition/clinical/...)."""
    if not isinstance(it, dict):
        return None
    md = {}
    _flatten_meta(it.get("metadata"), md)
    out = {}
    for k in ARCHIVE_FIELDS:
        v = it.get(k)
        if v is None or v == "":
            v = md.get(k)
        if isinstance(v, (dict, list)):
            v = json.dumps(v, sort_keys=True)
        out[k] = None if v is None else str(v).strip()
    return out


def _load_archive_csv():
    status, hdrs, body = http_get_retry(ARCHIVE_COLLECTION_METADATA, timeout=180)
    text = body.decode("utf-8", errors="replace")
    head = text.lstrip("\ufeff").splitlines()[0] if text.strip() else ""
    header = [h.strip() for h in next(csv.reader([head]))] if head else []
    missing = [f for f in ARCHIVE_FIELDS if f not in header]
    if missing:
        raise ValueError("archive CSV missing fields %r" % (missing,))
    records = {}
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    for row in reader:
        rec = _norm_archive_record(row)
        if rec and rec.get("isic_id"):
            records.setdefault(rec["isic_id"], rec)
    return records, {"status": status, "bytes": len(body), "n_cols": len(header),
                     "n_records": len(records)}


def _page_archive_api(log):
    """Page the ISIC Archive API v2 images search for collection 70 (cursor next)."""
    records = {}
    pages = 0
    total = None
    first_top_keys = None
    meta_probe = None
    for limit in (500, 100):
        records = {}
        pages = 0
        total = None
        first_top_keys = None
        meta_probe = None
        url = ("%s?collections=%d&limit=%d" % (ARCHIVE_IMAGES_SEARCH_API,
                                              ARCHIVE_COLLECTION, limit))
        try:
            while url and pages < 5000:
                status, hdrs, body = http_get_retry(url, timeout=90)
                obj = json.loads(body.decode("utf-8"))
                items = obj.get("results", []) if isinstance(obj, dict) else obj
                if pages == 0:
                    total = obj.get("count") if isinstance(obj, dict) else None
                    if items and isinstance(items[0], dict):
                        first_top_keys = sorted(items[0].keys())
                        md = items[0].get("metadata")
                        probe = {}
                        _flatten_meta(md, probe)
                        meta_probe = sorted(probe.keys())
                    log("archive_api_page", page=1, limit=limit, status=status,
                        n_items=len(items), total=total, first_top_keys=first_top_keys,
                        flattened_metadata_keys=meta_probe)
                before = len(records)
                for it in items:
                    rec = _archive_rec_from_item(it)
                    if rec and rec.get("isic_id"):
                        records.setdefault(rec["isic_id"], rec)
                pages += 1
                if len(records) == before and pages > 1:
                    log("archive_api_stall", page=pages)
                    break
                nxt = obj.get("next") if isinstance(obj, dict) else None
                if not nxt:
                    break
                if isinstance(nxt, str) and nxt.startswith("/"):
                    nxt = "https://api.isic-archive.com" + nxt
                url = nxt
            break
        except Exception as exc:  # noqa: BLE001
            log("archive_api_failed", limit=limit, error=repr(exc)[:300])
            continue
    complete = sum(1 for r in records.values()
                   if all(r.get(f) for f in ("diagnosis_confirm_type", "attribution",
                                             "copyright_license", "patient_id")))
    info = {"pages": pages, "n_records": len(records), "reported_total": total,
            "n_complete_records": complete, "first_top_keys": first_top_keys,
            "flattened_metadata_keys": meta_probe,
            "endpoint": ARCHIVE_IMAGES_SEARCH_API + "?collections=70"}
    return records, info


def fetch_archive_records(log):
    """Collection-70 archive metadata: paged API v2 images search + metadata CSV.

    The paged API response nests clinical metadata; if every paged record carries
    all join fields those records are the join source, otherwise the collection
    metadata CSV of the same API host supplies the join fields (both logged).
    Logs only aggregate counts and key names, never rows or ids.
    """
    api_records, api_info = _page_archive_api(log)
    csv_records, csv_info = _load_archive_csv()
    log("archive_csv_ok", **csv_info)
    api_complete = bool(api_records and api_info["n_complete_records"] == len(api_records)
                        and len(api_records) >= len(csv_records) * 0.99)
    if api_complete:
        records = api_records
        mode = "api_v2_images_search_cursor"
    else:
        records = csv_records
        mode = "api_v2_collection_metadata_csv"
    # cross-check isic_id coverage (counts only)
    common_ids = len(set(api_records) & set(csv_records)) if api_records else 0
    info = {"mode": mode, "n_records": len(records), "api": api_info, "csv": csv_info,
            "common_isic_ids_api_csv": common_ids}
    log("archive_ok", mode=mode, n_records=len(records),
        api_records=len(api_records), csv_records=len(csv_records),
        api_complete=api_complete, common_ids=common_ids)
    return records, info


# --------------------------------------------------------------------------- #
# Cohort group classification and aggregate counts
# --------------------------------------------------------------------------- #
def is_biopsied(confirm_type):
    return confirm_type is not None and str(confirm_type).strip().lower() == "histopathology"


def classify_cohort(rows, archive_by_id):
    """Join archive fields and compute groups + aggregate counts (no ids emitted)."""
    joined = []
    n_archive_missing = 0
    for r in rows:
        a = archive_by_id.get(r["image_name"])
        if a is None:
            n_archive_missing += 1
            a = {k: None for k in ARCHIVE_FIELDS}
        ct = a.get("diagnosis_confirm_type")
        if ct == "":
            ct = None
        src = a.get("attribution")
        if src == "":
            src = None
        lic = a.get("copyright_license")
        if lic == "":
            lic = None
        d1 = a.get("diagnosis_1")
        if d1 == "":
            d1 = None
        joined.append({
            "image_name": r["image_name"],
            "patient_id": r["patient_id"],
            "lesion_id": r.get("lesion_id", ""),
            "target": int(r["target"]),
            "archive_patient_id": a.get("patient_id"),
            "confirm_type": ct,
            "biopsied": bool(is_biopsied(ct)),
            "source": src,
            "licence": lic,
            "diagnosis_1": d1,
        })

    # patient-level aggregation
    pats = {}
    for r in joined:
        p = pats.setdefault(r["patient_id"], {
            "images": 0, "pos_images": 0, "biopsied_images": 0,
            "nonbiopsied_images": 0, "sources": {}, "licences": {},
            "confirm_types": {}, "archive_pids": set(), "diagnosis1": set(),
            "targets": set(), "biopsied_flags": set(),
        })
        p["images"] += 1
        p["pos_images"] += r["target"]
        p["biopsied_images"] += int(r["biopsied"])
        p["nonbiopsied_images"] += int(not r["biopsied"])
        p["targets"].add(r["target"])
        p["biopsied_flags"].add(r["biopsied"])
        if r["source"] is not None:
            p["sources"][r["source"]] = p["sources"].get(r["source"], 0) + 1
        if r["licence"] is not None:
            p["licences"][r["licence"]] = p["licences"].get(r["licence"], 0) + 1
        if r["confirm_type"] is not None:
            p["confirm_types"][r["confirm_type"]] = p["confirm_types"].get(r["confirm_type"], 0) + 1
        if r["archive_patient_id"]:
            p["archive_pids"].add(r["archive_patient_id"])
        if r["diagnosis_1"] is not None:
            p["diagnosis1"].add(r["diagnosis_1"])
    for pid, p in pats.items():
        if p["pos_images"] > 0:
            p["group"] = "positive"
        elif p["biopsied_images"] > 0:
            p["group"] = "retained_negative"
        else:
            p["group"] = "removed_negative"
        # patient's source = most frequent one; tie -> lexicographically smallest
        if p["sources"]:
            p["patient_source"] = sorted(
                p["sources"].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        else:
            p["patient_source"] = None

    for r in joined:
        p = pats[r["patient_id"]]
        r["patient_group"] = p["group"]
        r["patient_source"] = p["patient_source"]

    def group_patient(name):
        return [p for p in pats.values() if p["group"] == name]

    def img_stats(vals):
        vals = sorted(vals)
        n = len(vals)
        if n == 0:
            return {"n_patients": 0}
        s = sum(vals)
        if n % 2 == 1:
            med = float(vals[n // 2])
        else:
            med = (vals[n // 2 - 1] + vals[n // 2]) / 2.0
        return {
            "n_patients": n,
            "mean": round(s / n, 4),
            "median": med,
            "min": int(vals[0]),
            "max": int(vals[-1]),
            "total_images": int(s),
        }

    pos_p = [p for p in pats.values() if p["group"] == "positive"]
    ret_p = [p for p in pats.values() if p["group"] == "retained_negative"]
    rem_p = [p for p in pats.values() if p["group"] == "removed_negative"]

    def confirm_counts(rs):
        c = {}
        for r in rs:
            k = r["confirm_type"] if r["confirm_type"] is not None else "(missing)"
            c[k] = c.get(k, 0) + 1
        return c

    def source_counts(items):
        c = {}
        for s in items:
            k = s if s is not None else "(missing)"
            c[k] = c.get(k, 0) + 1
        return c

    by_group = {}
    for gname, rs in (("positive", [r for r in joined if r["patient_group"] == "positive"]),
                      ("retained_negative", [r for r in joined if r["patient_group"] == "retained_negative"]),
                      ("removed_negative", [r for r in joined if r["patient_group"] == "removed_negative"])):
        by_group[gname] = {
            "images": len(rs),
            "patients": len({r["patient_id"] for r in rs}),
            "biopsied_images": sum(1 for r in rs if r["biopsied"]),
            "non_biopsied_images": sum(1 for r in rs if not r["biopsied"]),
            "confirm_type_image_counts": confirm_counts(rs),
            "source_image_counts": source_counts([r["source"] for r in rs]),
            "licence_image_counts": source_counts([r["licence"] for r in rs]),
            "images_per_patient": img_stats([p["images"] for p in
                                             ([p for p in pats.values() if p["group"] == gname])]),
        }

    # source by biopsy status (images), plus patient source by group
    src_biopsy = {}
    for r in joined:
        s = r["source"] if r["source"] is not None else "(missing)"
        e = src_biopsy.setdefault(s, {"biopsied_images": 0, "non_biopsied_images": 0,
                                      "positive_images": 0, "negative_images": 0})
        e["biopsied_images" if r["biopsied"] else "non_biopsied_images"] += 1
        e["positive_images" if r["target"] == 1 else "negative_images"] += 1
    src_patient_group = {}
    for p in pats.values():
        s = p["patient_source"] if p["patient_source"] is not None else "(missing)"
        e = src_patient_group.setdefault(s, {"positive": 0, "retained_negative": 0,
                                             "removed_negative": 0})
        e[p["group"]] += 1

    neg_patients = ret_p + rem_p
    ind_images = [r for r in joined if r["diagnosis_1"] is not None
                  and "indeterminate" in r["diagnosis_1"].lower()]
    missing = {
        "archive_row_missing": n_archive_missing,
        "confirm_type_missing": sum(1 for r in joined if r["confirm_type"] is None),
        "attribution_missing": sum(1 for r in joined if r["source"] is None),
        "licence_missing": sum(1 for r in joined if r["licence"] is None),
        "diagnosis_1_missing": sum(1 for r in joined if r["diagnosis_1"] is None),
        "archive_patient_id_missing": sum(1 for r in joined if not r["archive_patient_id"]),
        "archive_patient_id_conflicts": sum(
            1 for p in pats.values() if len(p["archive_pids"]) > 1),
    }
    pos_images = [r for r in joined if r["target"] == 1]
    pos_images_biopsied = sum(1 for r in pos_images if r["biopsied"])
    neg_patients_split = {
        "all_images_biopsied": sum(1 for p in neg_patients
                                   if p["nonbiopsied_images"] == 0),
        "mixed_biopsied_and_not": sum(1 for p in neg_patients
                                      if p["biopsied_images"] > 0
                                      and p["nonbiopsied_images"] > 0),
        "no_image_biopsied": sum(1 for p in neg_patients
                                 if p["biopsied_images"] == 0),
        "any_image_biopsied": sum(1 for p in neg_patients
                                  if p["biopsied_images"] > 0),
    }
    gate = {
        "thresholds": {
            "positive_patients": GATE_MIN_POSITIVE_PATIENTS,
            "retained_negative_patients": GATE_MIN_RETAINED_NEGATIVE_PATIENTS,
            "removed_negative_patients": GATE_MIN_REMOVED_NEGATIVE_PATIENTS,
        },
        "positive_patients": len(pos_p),
        "retained_negative_patients": len(ret_p),
        "removed_negative_patients": len(rem_p),
        "positive_images_total": len(pos_images),
        "positive_images_biopsied": pos_images_biopsied,
        "positive_images_not_biopsied": len(pos_images) - pos_images_biopsied,
        "every_positive_image_biopsied": pos_images_biopsied == len(pos_images),
        "positive_patients_pass": len(pos_p) >= GATE_MIN_POSITIVE_PATIENTS,
        "retained_negative_patients_pass": len(ret_p) >= GATE_MIN_RETAINED_NEGATIVE_PATIENTS,
        "removed_negative_patients_pass": len(rem_p) >= GATE_MIN_REMOVED_NEGATIVE_PATIENTS,
    }
    gate["pass"] = bool(gate["positive_patients_pass"]
                        and gate["retained_negative_patients_pass"]
                        and gate["removed_negative_patients_pass"]
                        and gate["every_positive_image_biopsied"])

    counts = {
        "header": HEADER,
        "stamp": STAMP,
        "protocol_sha256": PROTOCOL_SHA256,
        "groups": {
            "patients": {
                "positive": len(pos_p),
                "retained_negative": len(ret_p),
                "removed_negative": len(rem_p),
                "negative_total": len(neg_patients),
                "total": len(pats),
            },
            "images": {
                "positive": len(pos_images),
                "retained_negative": by_group["retained_negative"]["images"],
                "removed_negative": by_group["removed_negative"]["images"],
                "negative_total": len(joined) - len(pos_images),
                "total": len(joined),
            },
            "negative_patient_split": neg_patients_split,
            "by_group": by_group,
        },
        "confirm_type": {
            "image_counts_all": confirm_counts(joined),
            "missing": missing["confirm_type_missing"],
        },
        "source": {
            "image_counts": source_counts([r["source"] for r in joined]),
            "patient_counts": source_counts([p["patient_source"] for p in pats.values()]),
            "by_group": src_patient_group,
        },
        "source_by_biopsy_status": src_biopsy,
        "licence": {
            "image_counts": source_counts([r["licence"] for r in joined]),
            "patient_counts": source_counts(
                [sorted(p["licences"].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                 if p["licences"] else None for p in pats.values()]),
        },
        "images_per_patient_by_group": {
            "positive": img_stats([p["images"] for p in pos_p]),
            "retained_negative": img_stats([p["images"] for p in ret_p]),
            "removed_negative": img_stats([p["images"] for p in rem_p]),
        },
        "missing_fields": missing,
        "indeterminate": {
            "diagnosis_1_indeterminate_images": len(ind_images),
            "diagnosis_1_indeterminate_patients": len({r["patient_id"] for r in ind_images}),
            "by_target": {str(t): sum(1 for r in ind_images if r["target"] == t)
                          for t in sorted({r["target"] for r in ind_images})},
            "by_confirm_type": confirm_counts(ind_images),
            "note": "followed official target; kept in cohort",
        },
        "feasibility_gate": gate,
        "gate_pass": gate["pass"],
    }
    return {"joined_rows": joined, "patient_groups": {pid: p["group"] for pid, p in pats.items()},
            "counts": counts, "gate_pass": gate["pass"]}


def verify_counts_from_rows(joined_rows, counts):
    """Recompute key counts from the joined row list and compare to the JSON (in-VM test)."""
    problems = []

    def chk(name, got, want):
        if got != want:
            problems.append({"name": name, "recomputed": got, "reported": want})

    pos_patients = {r["patient_id"] for r in joined_rows if r["target"] == 1}
    by_pat = {}
    for r in joined_rows:
        by_pat.setdefault(r["patient_id"], []).append(r)
    neg_ret = {pid for pid, rs in by_pat.items()
               if not any(r["target"] == 1 for r in rs)
               and any(r["biopsied"] for r in rs)}
    neg_rem = {pid for pid, rs in by_pat.items()
               if not any(r["target"] == 1 for r in rs)
               and not any(r["biopsied"] for r in rs)}
    g = counts["groups"]
    chk("patients.positive", len(pos_patients), g["patients"]["positive"])
    chk("patients.retained_negative", len(neg_ret), g["patients"]["retained_negative"])
    chk("patients.removed_negative", len(neg_rem), g["patients"]["removed_negative"])
    chk("images.positive", sum(r["target"] for r in joined_rows), g["images"]["positive"])
    chk("images.retained_negative",
        sum(1 for r in joined_rows if r["patient_id"] in neg_ret),
        g["images"]["retained_negative"])
    chk("images.removed_negative",
        sum(1 for r in joined_rows if r["patient_id"] in neg_rem),
        g["images"]["removed_negative"])
    chk("missing.confirm_type", sum(1 for r in joined_rows if r["confirm_type"] is None),
        counts["missing_fields"]["confirm_type_missing"])
    chk("missing.attribution", sum(1 for r in joined_rows if r["source"] is None),
        counts["missing_fields"]["attribution_missing"])
    chk("missing.licence", sum(1 for r in joined_rows if r["licence"] is None),
        counts["missing_fields"]["licence_missing"])
    pos_imgs = [r for r in joined_rows if r["target"] == 1]
    chk("gate.positive_images_total", len(pos_imgs),
        counts["feasibility_gate"]["positive_images_total"])
    chk("gate.positive_images_biopsied",
        sum(1 for r in pos_imgs if r["biopsied"]),
        counts["feasibility_gate"]["positive_images_biopsied"])
    return {"ok": not problems, "problems": problems,
            "n_checked": 12, "n_rows": len(joined_rows)}


# --------------------------------------------------------------------------- #
# Official S3 zip reader over HTTP range requests (adapted from exp2-isic20 b1_zip_reader)
# --------------------------------------------------------------------------- #
class RangeError(RuntimeError):
    pass


def _u16(buf, off):
    return struct.unpack_from("<H", buf, off)[0]


def _u32(buf, off):
    return struct.unpack_from("<I", buf, off)[0]


def _u64(buf, off):
    return struct.unpack_from("<Q", buf, off)[0]


class HttpRangeFile:
    """HTTP range reader with keep-alive; one connection per instance (thread-local)."""

    def __init__(self, url, timeout=60.0):
        self.url = str(url)
        u = urllib.parse.urlparse(self.url)
        self.scheme = u.scheme
        self.host = u.hostname
        self.port = u.port or (443 if u.scheme == "https" else 80)
        self.path = u.path + (("?" + u.query) if u.query else "")
        self.timeout = float(timeout)
        self._conn = None
        self._size = None
        self.stats = {"requests": 0, "bytes": 0, "reconnects": 0}
        self._connect()

    def _connect(self):
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        self._conn = cls(self.host, self.port, timeout=self.timeout)

    def _request(self, method, headers=None):
        h = {"User-Agent": USER_AGENT}
        if headers:
            h.update(headers)
        for attempt in (0, 1):
            try:
                if self._conn is None:
                    self._connect()
                self._conn.request(method, self.path, headers=h)
                resp = self._conn.getresponse()
                body = resp.read()
                return resp.status, dict(resp.getheaders()), body
            except Exception:
                self.stats["reconnects"] += 1
                try:
                    if self._conn is not None:
                        self._conn.close()
                except Exception:
                    pass
                self._conn = None
                if attempt == 1:
                    raise
        raise RangeError("unreachable")

    def size(self):
        if self._size is not None:
            return self._size
        status, headers, body = self._request("HEAD")
        if status not in (200, 206):
            raise RangeError("HEAD returned HTTP %s" % status)
        cl = headers.get("Content-Length") or headers.get("content-length")
        if cl is None:
            status, headers, body = self._request("GET", {"Range": "bytes=0-0"})
            cr = headers.get("Content-Range") or headers.get("content-range") or ""
            if "/" not in cr:
                raise RangeError("cannot determine remote zip size")
            cl = cr.rsplit("/", 1)[1].strip()
        self._size = int(cl)
        return self._size

    def read_range(self, start, end):
        if start < 0 or end < start:
            raise RangeError("bad range")
        size = self.size()
        if end > size:
            end = size
        if start >= end:
            return b""
        status, headers, body = self._request(
            "GET", {"Range": "bytes=%d-%d" % (start, end - 1)})
        if status == 200:
            if len(body) != size:
                raise RangeError("server ignored Range")
            blob = body[start:end]
        elif status == 206:
            blob = body
        else:
            raise RangeError("GET range returned HTTP %s" % status)
        self.stats["requests"] += 1
        self.stats["bytes"] += len(blob)
        return blob

    def close(self):
        try:
            if self._conn is not None:
                self._conn.close()
        finally:
            self._conn = None


def parse_central_directory(rf):
    size = int(rf.size())
    if size < 22:
        raise RangeError("remote file too small to be a zip")
    tail_len = min(size, 128 * 1024)
    tail_start = size - tail_len
    tail = rf.read_range(tail_start, size)
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0:
        raise RangeError("EOCD not found")
    eocd_abs = tail_start + pos
    disk = _u16(tail, pos + 4)
    cd_disk = _u16(tail, pos + 6)
    entries_disk = _u16(tail, pos + 8)
    entries_total = _u16(tail, pos + 10)
    cd_size = _u32(tail, pos + 12)
    cd_offset = _u32(tail, pos + 16)
    zip64 = (disk == 0xFFFF or cd_disk == 0xFFFF or entries_disk == 0xFFFF
             or entries_total == 0xFFFF or cd_size == 0xFFFFFFFF
             or cd_offset == 0xFFFFFFFF)
    eocd_used = "eocd"
    if zip64:
        loc_pos = tail.rfind(b"PK\x06\x07", 0, pos)
        if loc_pos < 0:
            raise RangeError("ZIP64 locator not found")
        z64_offset = _u64(tail, loc_pos + 8)
        z64 = rf.read_range(z64_offset, z64_offset + 56)
        if len(z64) < 56 or z64[:4] != b"PK\x06\x06":
            raise RangeError("bad ZIP64 EOCD")
        entries_total = _u64(z64, 32)
        cd_size = _u64(z64, 40)
        cd_offset = _u64(z64, 48)
        eocd_used = "zip64"
    if cd_offset + cd_size > size:
        raise RangeError("central directory beyond file")
    cd = rf.read_range(cd_offset, cd_offset + cd_size)
    if len(cd) != cd_size:
        raise RangeError("short read central directory")
    entries = []
    i = 0
    while i + 46 <= len(cd):
        if cd[i:i + 4] != b"PK\x01\x02":
            break
        method = _u16(cd, i + 10)
        crc = _u32(cd, i + 16)
        comp = _u32(cd, i + 20)
        uncomp = _u32(cd, i + 24)
        name_len = _u16(cd, i + 28)
        extra_len = _u16(cd, i + 30)
        comment_len = _u16(cd, i + 32)
        local_off = _u32(cd, i + 42)
        name_b = cd[i + 46:i + 46 + name_len]
        extra_b = cd[i + 46 + name_len:i + 46 + name_len + extra_len]
        try:
            name = name_b.decode("utf-8")
        except UnicodeDecodeError:
            name = name_b.decode("cp437", errors="replace")
        need_u = uncomp == 0xFFFFFFFF
        need_c = comp == 0xFFFFFFFF
        need_o = local_off == 0xFFFFFFFF
        if need_u or need_c or need_o:
            j = 0
            z = {"uncomp": None, "comp": None, "offset": None}
            while j + 4 <= len(extra_b):
                hid = _u16(extra_b, j)
                hlen = _u16(extra_b, j + 2)
                data = extra_b[j + 4:j + 4 + hlen]
                j += 4 + hlen
                if hid != 0x0001:
                    continue
                k = 0
                if need_u and k + 8 <= len(data):
                    z["uncomp"] = _u64(data, k); k += 8
                if need_c and k + 8 <= len(data):
                    z["comp"] = _u64(data, k); k += 8
                if need_o and k + 8 <= len(data):
                    z["offset"] = _u64(data, k); k += 8
                break
            if need_u:
                uncomp = z["uncomp"]
            if need_c:
                comp = z["comp"]
            if need_o:
                local_off = z["offset"]
        entries.append({"name": name, "method": int(method), "crc32": int(crc),
                        "comp_size": int(comp), "uncomp_size": int(uncomp),
                        "local_header_offset": int(local_off)})
        i += 46 + name_len + extra_len + comment_len
    if len(entries) != int(entries_total):
        raise RangeError("parsed %d entries != EOCD total %d" % (len(entries), entries_total))
    return {"size": size, "entries": entries, "entries_total": int(entries_total),
            "eocd_used": eocd_used, "eocd_abs_offset": int(eocd_abs)}


def image_entry_index(entries):
    idx = {}
    for e in entries:
        name = e["name"]
        if name.endswith("/"):
            continue
        base = os.path.basename(name)
        stem, ext = os.path.splitext(base)
        if ext.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        if stem in idx:
            raise RangeError("duplicate image stem in zip")
        idx[stem] = e
    return idx


def fetch_member(rf, entry):
    off = int(entry["local_header_offset"])
    comp_size = int(entry["comp_size"])
    name_b = entry["name"].encode("utf-8")
    extra_slack = 512
    end = min(int(rf.size()), off + 30 + len(name_b) + extra_slack + comp_size)
    buf = rf.read_range(off, end)
    if len(buf) < 30 or buf[:4] != b"PK\x03\x04":
        raise RangeError("bad local header")
    local_name_len = _u16(buf, 26)
    local_extra_len = _u16(buf, 28)
    data_start = 30 + local_name_len + local_extra_len
    if data_start + comp_size > len(buf):
        need_end = off + data_start + comp_size
        buf = buf + rf.read_range(off + len(buf), need_end)
        if data_start + comp_size > len(buf):
            raise RangeError("could not read compressed bytes")
    compressed = buf[data_start:data_start + comp_size]
    method = int(entry["method"])
    if method == 0:
        raw = compressed
    elif method == 8:
        raw = zlib.decompress(compressed, -15)
    else:
        raise RangeError("unsupported zip method %d" % method)
    if len(raw) != int(entry["uncomp_size"]):
        raise RangeError("uncompressed size mismatch")
    crc = entry.get("crc32")
    if crc and (zlib.crc32(raw) & 0xFFFFFFFF) != int(crc):
        raise RangeError("CRC mismatch")
    return raw


# --------------------------------------------------------------------------- #
# Token shape scan
# --------------------------------------------------------------------------- #
TOKEN_PATTERNS = {
    "hf_prefix": re.compile(r"hf_[A-Za-z0-9]{16,}"),
    "kgat_prefix": re.compile(r"KGAT_[A-Za-z0-9_\-]{10,}"),
    "sk_prefix": re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    "ghp_prefix": re.compile(r"\bghp_[A-Za-z0-9]{16,}"),
    "pem_header": re.compile(r"-----BEGIN [A-Z ]+-----"),
    "bearer_header": re.compile(r"(?i)Bearer\s+[A-Za-z0-9\-_\.]{16,}"),
    "token_assignment": re.compile(
        r"(?i)(?:KAGGLE_API_TOKEN|KAGGLE_KEY|KAGGLE_USER_SECRETS_TOKEN|"
        r"KAGGLE_API_V1_TOKEN|HF_TOKEN|WANDB_API_KEY)\s*=\s*[\"']?[A-Za-z0-9_\-]{16,}"),
    "hex40": re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{40}(?![0-9a-fA-F])"),
}


def scan_tokens(paths, allow_hex40=()):
    allow = set(allow_hex40)
    hits = []
    n_files = 0
    n_bytes = 0
    for p in paths:
        if os.path.isdir(p):
            walk = []
            for root, _, files in os.walk(p):
                for f in files:
                    walk.append(os.path.join(root, f))
        else:
            walk = [p]
        for fp in walk:
            try:
                with open(fp, "rb") as fh:
                    blob = fh.read()
            except OSError:
                continue
            n_files += 1
            n_bytes += len(blob)
            text = blob.decode("utf-8", errors="replace")
            for name, rx in TOKEN_PATTERNS.items():
                for m in rx.finditer(text):
                    s = m.group(0)
                    if name == "hex40" and any(a in s for a in allow):
                        continue
                    line = text.count("\n", 0, m.start()) + 1
                    hits.append({"file": fp, "line": line, "pattern": name,
                                 "length": len(s)})
    return {"ok": not hits, "n_files": n_files, "n_bytes": n_bytes,
            "hits": hits, "secret_files_opened": False}
