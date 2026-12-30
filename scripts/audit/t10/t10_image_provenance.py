#!/usr/bin/env python3
"""p0-audit-t10: image-level provenance, private mirror vs official archive.

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED (PAD-UFES-20 CC BY 4.0).
Tier X, public PAD-UFES-20 (Mendeley Data zr7vgbcyr2 v1, DOI 10.17632/zr7vgbcyr2.1).

Runs on a private Kaggle CPU VM (0 GPU-h, 0.4 CPU-h in-kernel wall cap).
It closes the image-level provenance left open by p0-audit-t1:

  1. Download the official archive (~3.59 GB) from the Mendeley Data public
     zip endpoint into /kaggle/temp (never the Mac), verify its byte size and
     the sha256 reported by the Mendeley zip API, and compute the archive
     sha256 on the full downloaded bytes.
  2. Inventory every image (basename, size, sha256) on both sides: the
     official archive (outer zip -> inner zips -> image members) and the
     mounted private mirror `p0author/wed4-b3-pad20-mirror`.
  3. Emit aggregate-only JSON: n_official, n_mirror, n_name_match,
     n_byte_identical, differing_names (image file names ONLY, empty when
     identical), archive sha256, timings. No patient metadata or CSV row is
     emitted.

The download is a parallel HTTP Range fetch over the redirect target (each
chunk independently retried; the redirect is re-resolved on 401/403), which
keeps the 3.59 GB fetch well inside the 0.4 CPU-h budget. A measured
throughput probe and projection run before any large read; if the honest
projection exceeds the remaining budget the script falls back and states
exactly why, never claiming equality.

Mac-side CLI:
    python3 scripts/paper0/audit/t10/t10_image_provenance.py --emit \
        --slug <idle-existing-private-cpu-slug> --version <N> [--out DIR]
    python3 scripts/paper0/audit/t10/t10_image_provenance.py --token-scan \
        [--out DIR]

`--emit` writes `<out>/kernel/{main.py,kernel-metadata.json}` with a
sha256-pinned embedded payload, verifies payload round trip and writes
`emit_record.json`. No dataset, metadata or image is read on the Mac; tests
use synthetic fixtures only.
"""
from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import json
import os
import py_compile
import re
import shutil
import threading
import time
import traceback
import urllib.error
import urllib.request
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-audit-t10"

KAGGLE_USER = "p0author"
MIRROR_DATASET_REF = KAGGLE_USER + "/wed4-b3-pad20-mirror"
MIRROR_DATASET_NAME = "wed4-b3-pad20-mirror"

# Official PAD-UFES-20 archive (Mendeley Data DOI 10.17632/zr7vgbcyr2.1).
ZIP_API_URL = (
    "https://data.mendeley.com/api/datasets-v2/datasets/zr7vgbcyr2/zip?version=1"
)
DOWNLOAD_URL = (
    "https://data.mendeley.com/public-api/zip/zr7vgbcyr2/download/1"
)
ANCHOR_ARCHIVE_BYTES = 3593344681
ANCHOR_ARCHIVE_SHA256 = (
    "e8c7e17bac1698c97e44d4096ec20ac1b91c135285c1446b7b2e7ebbc9be933c"
)
MIRROR_METADATA_BYTES_ANCHOR = 316209
MIRROR_METADATA_SHA256_ANCHOR = (
    "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
)

# Per-ticket budget: 0.4 CPU-h in-kernel wall = 1440 s.
WALL_CAP_S = 0.4 * 3600.0
SESSION_TIMEOUT_S = 3600
RESULT_RESERVE_S = 25.0

IMAGE_EXTS = (".png", ".jpg", ".jpeg")
STREAM_BUF = 4 * 1024 * 1024

DOWNLOAD_WORKERS = 12
DOWNLOAD_CHUNK_BYTES = 8 * 1024 * 1024
PROBE_WORKERS = 8
PROBE_CHUNK_BYTES = 2 * 1024 * 1024
MIRROR_WORKERS = 8
INNER_HASH_WORKERS = 4

# Conservative rates used only for the pre-download wall-budget projection.
MIRROR_EST_MBPS = 10.0
INFLATE_EST_MBPS = 60.0

USER_AGENT = "p0-audit-t10/1.0"

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[3] if len(HERE.parents) > 3 else HERE
DEFAULT_OUT = MEDCV / "runs" / "paper0" / "audit" / "t10"
MODULE_REL = "scripts/paper0/audit/t10/t10_image_provenance.py"
TEST_REL = "scripts/paper0/audit/t10/test_t10_image_provenance.py"

TOKEN_PATTERNS = {
    "hf_prefix": re.compile(r"hf_[A-Za-z0-9]{16,}"),
    "kgat_prefix": re.compile(r"KGAT_[A-Za-z0-9_\-]{10,}"),
    "sk_prefix": re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    "ghp_prefix": re.compile(r"\bghp_[A-Za-z0-9]{16,}"),
    "pem_header": re.compile(r"-----BEGIN [A-Z ]+-----"),
    "bearer_header": re.compile(r"(?i)Bearer\s+[A-Za-z0-9\-_\.]{16,}"),
    "hex40": re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{40}(?![0-9a-fA-F])"),
    "token_assignment": re.compile(
        r"(?i)(?:KAGGLE_API_TOKEN|KAGGLE_KEY|KAGGLE_USER_SECRETS_TOKEN|"
        r"KAGGLE_API_V1_TOKEN|HF_TOKEN|WANDB_API_KEY)\s*=\s*[\"'][^\"']{8,}[\"']"),
}

IMAGE_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]+\.(?:png|jpg|jpeg)$", re.IGNORECASE)
EXACT_FORBIDDEN_KEYS = {
    "patient_id", "patient_ids", "patient_key", "patient_keys", "unit_id",
    "case_id", "case_ids", "image_id", "image_ids", "image_key", "img_key",
    "lesion_key", "lesion_id", "img_id", "diagnostic", "biopsed",
    "score_rows", "oof_rows", "records", "rows",
}
BANNED_KEY_SUBSTRINGS = ("patient_id", "lesion_id", "img_id", "img_key")
RAW_ID_VALUE_RE = re.compile(r"PAT_[A-Za-z0-9_]+")
CSV_ROW_VALUE_RE = re.compile(r"(?:[^,\n]*,){4,}[^,\n]*")


class AuditError(RuntimeError):
    """Fail-closed error carrying a short code and aggregate-only detail."""

    def __init__(self, code, detail=None):
        self.code = str(code)
        self.detail = detail or {}
        super().__init__(self.code)

    def __str__(self):
        return self.code


class WallCapAbort(AuditError):
    pass


def sha256_bytes(blob):
    return hashlib.sha256(bytes(blob)).hexdigest()


def sha256_file(path, deadline=None, buf_size=STREAM_BUF):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            if deadline is not None:
                check_deadline(deadline, 4.0)
            buf = fh.read(buf_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _redact(text):
    s = str(text)
    return re.sub(r"(hf_|KGAT_|sk-|ghp_)[A-Za-z0-9_\-]{6,}", "<redacted>", s)


def check_deadline(deadline, reserve_s=2.0):
    if deadline is not None and time.time() + reserve_s > deadline:
        raise WallCapAbort("wall_cap")


# --------------------------------------------------------------------------- #
# Mirror discovery + inventory
# --------------------------------------------------------------------------- #

def locate_mirror(search_root="/kaggle/input"):
    """Discover metadata.csv and image files under the mount (no fixed path)."""
    root = Path(search_root)
    if not root.is_dir():
        raise AuditError("mirror_mount_not_found")
    metas = sorted(p for p in root.rglob("metadata.csv") if p.is_file())
    if len(metas) > 1:
        hinted = [
            p for p in metas
            if "pad20" in p.relative_to(root).as_posix().lower()
            or "mirror" in p.relative_to(root).as_posix().lower()
        ]
        if len(hinted) == 1:
            metas = hinted
    if not metas:
        raise AuditError("mirror_metadata_csv_not_found")
    if len(metas) > 1:
        raise AuditError("mirror_metadata_csv_ambiguous")
    meta_path = metas[0]
    base = meta_path.parent
    images = sorted(
        p for p in base.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    return meta_path, base, images


def hash_file_entry(path, deadline=None):
    """Return {name, size, sha256} for one image file."""
    p = Path(path)
    check_deadline(deadline, 3.0)
    size = p.stat().st_size
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            check_deadline(deadline, 3.0)
            buf = fh.read(STREAM_BUF)
            if not buf:
                break
            h.update(buf)
    return {"name": p.name, "size": int(size), "sha256": h.hexdigest()}


def pick_temp_dir(candidates, required_bytes):
    """Pick the first writable temp dir with enough free space."""
    details = []
    chosen = None
    for cand in candidates:
        try:
            p = Path(cand)
            p.mkdir(parents=True, exist_ok=True)
            du = shutil.disk_usage(str(p))
            details.append({
                "dir": str(p),
                "total_bytes": int(du.total),
                "used_bytes": int(du.used),
                "free_bytes": int(du.free),
            })
            if chosen is None and du.free >= required_bytes:
                chosen = str(p)
        except OSError as exc:
            details.append({"dir": str(cand), "error": type(exc).__name__})
    if chosen is None:
        raise AuditError("insufficient_disk_space", {
            "required_bytes": int(required_bytes),
            "candidates": details,
        })
    return {"dir": chosen, "required_bytes": int(required_bytes),
            "candidates": details}


# --------------------------------------------------------------------------- #
# Inventory comparison (pure; aggregate-only output)
# --------------------------------------------------------------------------- #

def compare_inventories(official, mirror):
    """Compare image inventories by basename (multiset-safe). No metadata out."""
    by_o = defaultdict(list)
    by_m = defaultdict(list)
    for e in official:
        by_o[e["name"]].append((int(e["size"]), e["sha256"]))
    for e in mirror:
        by_m[e["name"]].append((int(e["size"]), e["sha256"]))
    oc = Counter(e["name"] for e in official)
    mc = Counter(e["name"] for e in mirror)
    common = set(oc) & set(mc)
    n_name_match = sum(min(oc[k], mc[k]) for k in common)
    n_missing_from_mirror = sum((oc - mc).values())
    n_extra_in_mirror = sum((mc - oc).values())
    n_byte_identical = 0
    n_size_mismatch_pairs = 0
    n_sha_mismatch_pairs = 0
    differing = []
    for name in sorted(set(oc) | set(mc)):
        ol = sorted(by_o.get(name, ()))
        ml = sorted(by_m.get(name, ()))
        name_differs = len(ol) != len(ml)
        for i in range(min(len(ol), len(ml))):
            if ol[i] == ml[i]:
                n_byte_identical += 1
            else:
                name_differs = True
                if ol[i][0] != ml[i][0]:
                    n_size_mismatch_pairs += 1
                else:
                    n_sha_mismatch_pairs += 1
        if name_differs:
            differing.append(name)
    n_official = len(official)
    n_mirror = len(mirror)
    adds_up = bool(
        n_official == n_name_match + n_missing_from_mirror
        and n_mirror == n_name_match + n_extra_in_mirror
        and n_name_match == (n_byte_identical + n_size_mismatch_pairs
                             + n_sha_mismatch_pairs)
        and len(differing) >= 0
    )
    identical = bool(
        n_official == n_mirror == n_name_match == n_byte_identical
        and not differing
        and adds_up
    )
    return {
        "n_official": int(n_official),
        "n_mirror": int(n_mirror),
        "n_name_match": int(n_name_match),
        "n_byte_identical": int(n_byte_identical),
        "n_missing_from_mirror": int(n_missing_from_mirror),
        "n_extra_in_mirror": int(n_extra_in_mirror),
        "n_matched_size_mismatch_pairs": int(n_size_mismatch_pairs),
        "n_matched_sha_mismatch_pairs": int(n_sha_mismatch_pairs),
        "n_differing_names": int(len(differing)),
        "differing_names": differing,
        "counts_add_up": adds_up,
        "identical": identical,
    }


def assert_aggregate_only(obj):
    """Return forbidden per-unit keys/rows/patterns found in aggregates.

    `differing_names` is allowed to hold image file names only (bare basename
    with an image extension); every other string value must be aggregate-free.
    """
    problems = []

    def walk(node, where, depth):
        if depth > 12:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                ks = str(k)
                kl = ks.lower()
                if kl in EXACT_FORBIDDEN_KEYS:
                    problems.append("forbidden key %r at %s" % (ks, where))
                elif ks == "differing_names":
                    if not isinstance(v, list):
                        problems.append("differing_names is not a list at %s"
                                        % where)
                    else:
                        for i, nm in enumerate(v):
                            if (not isinstance(nm, str)
                                    or not IMAGE_NAME_RE.match(nm)):
                                problems.append(
                                    "differing name is not an image filename "
                                    "at %s[%d]" % (where, i))
                                break
                    continue
                else:
                    for bad in BANNED_KEY_SUBSTRINGS:
                        if bad in kl:
                            problems.append("banned substring %r in key at %s"
                                            % (bad, where))
                walk(v, where + "." + ks, depth + 1)
        elif isinstance(node, list):
            if len(node) > 200:
                problems.append("long list (%d) at %s" % (len(node), where))
            for i, v in enumerate(node[:200]):
                walk(v, "%s[%d]" % (where, i), depth + 1)
        elif isinstance(node, str):
            if RAW_ID_VALUE_RE.search(node):
                problems.append("raw id pattern in value at %s" % where)
            if CSV_ROW_VALUE_RE.search(node):
                problems.append("csv-row-like value at %s" % where)

    walk(obj, "root", 0)
    return problems


# --------------------------------------------------------------------------- #
# Token-shape scan (never opens token files)
# --------------------------------------------------------------------------- #

def token_shape_scan_texts(texts):
    hits = []
    n_checked = 0
    for name, text in texts.items():
        n_checked += 1
        for pat_name, pat in TOKEN_PATTERNS.items():
            for m in pat.finditer(text):
                hits.append({"file": name, "pattern": pat_name,
                             "span_len": len(m.group(0))})
    return {"files_scanned": n_checked, "credential_hits": len(hits),
            "hits": hits[:20], "token_files_opened": False}


def token_shape_scan_paths(paths):
    texts = {}
    suffixes = (".py", ".json", ".md", ".txt", ".log", ".jsonl")
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if (f.is_file() and f.suffix in suffixes
                        and f.name != "token_scan.json"):
                    try:
                        texts[str(f)] = f.read_text(encoding="utf-8",
                                                   errors="replace")
                    except OSError:
                        pass
        elif p.is_file():
            if p.name != "token_scan.json":
                texts[str(p)] = p.read_text(encoding="utf-8",
                                            errors="replace")
    return token_shape_scan_texts(texts)


# --------------------------------------------------------------------------- #
# HTTP helpers (VM only; public URLs, no credentials)
# --------------------------------------------------------------------------- #

def http_get_json(url, timeout=45.0, retries=2):
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = int(getattr(resp, "status", 200))
                return status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last = AuditError("http_%d" % exc.code, {"status": exc.code})
            if exc.code < 500 and exc.code != 429:
                break
        except Exception as exc:  # noqa: BLE001
            last = AuditError("fetch_failed_%s" % type(exc).__name__)
        if attempt < retries:
            time.sleep(1.0 + attempt)
    raise last or AuditError("http_failed")


def parse_content_range_total(value):
    m = re.search(r"bytes\s+\d+-\d+/(\d+)", str(value or ""))
    return int(m.group(1)) if m else None


class UrlBox:
    """Holds the current redirect target (presigned URL) with refresh.

    If the resolver target answers Range requests with HTTP 200 (Range not
    honoured), the box falls back to the seed URL: urllib follows its 302 to
    the storage host and preserves the Range header (the path proven by
    p0-audit-t1 on the same Kaggle CPU image).
    """

    def __init__(self, seed_url):
        self._seed = seed_url
        self._url = None
        self._seed_only = False
        self._fallback_reason = None
        self._lock = threading.Lock()

    @property
    def seed(self):
        return self._seed

    def resolve(self, retries=3):
        last = None
        for attempt in range(retries + 1):
            try:
                req = urllib.request.Request(
                    self._seed,
                    headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})
                with urllib.request.urlopen(req, timeout=60.0) as resp:
                    status = int(getattr(resp, "status", 200))
                    final = resp.geturl()
                    cr = resp.headers.get("Content-Range")
                    cl = resp.headers.get("Content-Length")
                    resp.read(1)
                total = parse_content_range_total(cr)
                if total is None and status == 200 and cl and cl.isdigit():
                    total = int(cl)
                if not final:
                    raise AuditError("url_resolve_failed")
                with self._lock:
                    self._url = final
                    self._seed_only = False
                return final, total
            except urllib.error.HTTPError as exc:
                last = AuditError("url_resolve_http_%d" % exc.code)
                if exc.code < 500 and exc.code != 429:
                    raise last
                time.sleep(min(0.5 * (attempt + 1), 3.0))
            except Exception as exc:  # noqa: BLE001
                last = AuditError("url_resolve_failed_%s" % type(exc).__name__)
                time.sleep(min(0.5 * (attempt + 1), 3.0))
        raise last or AuditError("url_resolve_failed")

    def get(self):
        with self._lock:
            if self._seed_only or not self._url:
                return self._seed
            return self._url

    def is_seed(self, url):
        with self._lock:
            return bool(self._seed_only or not self._url or url == self._seed)

    def fall_back_to_seed(self, reason):
        with self._lock:
            self._seed_only = True
            if self._fallback_reason is None:
                self._fallback_reason = str(reason)

    def review(self):
        """Return (used_seed_fallback, fallback_reason) for diagnostics."""
        with self._lock:
            return bool(self._seed_only), self._fallback_reason

    def refresh(self):
        with self._lock:
            if self._seed_only:
                return self._seed
        try:
            final, _total = self.resolve()
            return final
        except Exception:  # noqa: BLE001
            self.fall_back_to_seed("refresh_failed_seed_fallback")
            return self._seed


def _url_host(url):
    try:
        from urllib.parse import urlparse
        return urlparse(url).netloc or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def fetch_range(box, start, end, deadline, retries=5, log=None):
    """Fetch one inclusive byte range from the current URL (seed fallback)."""
    expected = end - start + 1
    last = None
    attempt = 0
    while attempt < retries:
        check_deadline(deadline, 8.0)
        url = box.get()
        used_seed = box.is_seed(url)
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": USER_AGENT,
                         "Range": "bytes=%d-%d" % (start, end)})
            with urllib.request.urlopen(req, timeout=40.0) as resp:
                status = int(getattr(resp, "status", 200))
                if status == 200 and not used_seed:
                    box.fall_back_to_seed("resolved_url_range_status_200")
                    if log is not None:
                        log("range_not_honoured", via="resolved_url",
                            host=_url_host(url), attempt=attempt,
                            falling_back_to_seed=True)
                    continue
                if status != 206:
                    raise AuditError("range_status_%d" % status)
                buf = bytearray()
                while len(buf) < expected:
                    check_deadline(deadline, 6.0)
                    part = resp.read(min(1 << 20, expected - len(buf)))
                    if not part:
                        break
                    buf.extend(part)
                if len(buf) != expected:
                    raise AuditError("range_short_read_%d_of_%d"
                                     % (len(buf), expected))
                return bytes(buf)
        except WallCapAbort:
            raise
        except urllib.error.HTTPError as exc:
            attempt += 1
            last = AuditError("http_%d" % exc.code)
            if exc.code in (401, 403):
                try:
                    box.refresh()
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(min(0.5 * attempt, 3.0))
            elif exc.code == 416:
                raise AuditError("range_not_satisfiable")
            elif exc.code != 429 and exc.code < 500:
                raise last
            else:
                time.sleep(min(0.5 * attempt, 4.0))
        except AuditError as exc:
            last = exc
            if (str(exc).startswith("range_status_4")
                    or str(exc).startswith("range_status_200")):
                raise last
            attempt += 1
            time.sleep(min(0.5 * attempt, 4.0))
        except Exception as exc:  # noqa: BLE001
            attempt += 1
            last = AuditError("fetch_failed_%s" % type(exc).__name__)
            time.sleep(min(0.5 * attempt, 4.0))
    raise last or AuditError("range_fetch_failed")


def probe_parallel(seed_url, total_size, deadline, *,
                   workers=PROBE_WORKERS, chunk_bytes=PROBE_CHUNK_BYTES,
                   log=None):
    """Measure achievable parallel Range throughput with one small probe."""
    box = UrlBox(seed_url)
    try:
        box.resolve()
    except Exception as exc:  # noqa: BLE001
        box.fall_back_to_seed("resolve_%s" % type(exc).__name__)
    n_bytes = min(workers * chunk_bytes, total_size)
    if n_bytes <= 0:
        raise AuditError("probe_total_size_invalid")
    steps = []
    off = 0
    while off < n_bytes:
        end = min(n_bytes - 1, off + chunk_bytes - 1)
        steps.append((off, end))
        off = end + 1
    t0 = time.time()
    ex = ThreadPoolExecutor(max_workers=max(1, min(workers, len(steps))))
    futs = []
    try:
        futs = [ex.submit(fetch_range, box, a, b, deadline, 5, log)
                for a, b in steps]
        got = 0
        for f in as_completed(futs):
            got += len(f.result())
    except Exception:
        for f in futs:
            f.cancel()
        ex.shutdown(wait=True, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    el = max(time.time() - t0, 1e-6)
    used_seed, reason = box.review()
    return {
        "probe_bytes": int(got),
        "probe_s": round(el, 3),
        "workers": int(len(steps)),
        "chunk_bytes": int(chunk_bytes),
        "mb_per_s": round(got / el / 1e6, 2),
        "used_seed_fallback": used_seed,
        "seed_fallback_reason": reason,
    }


def parallel_download(seed_url, total_size, dest, deadline, *,
                      workers=DOWNLOAD_WORKERS,
                      chunk_bytes=DOWNLOAD_CHUNK_BYTES, log=None):
    """Download total_size bytes by parallel Range requests into dest."""
    t_start = time.time()
    box = UrlBox(seed_url)
    try:
        box.resolve()
    except Exception as exc:  # noqa: BLE001
        box.fall_back_to_seed("resolve_%s" % type(exc).__name__)
        if log is not None:
            log("resolve_failed_seed_fallback",
                error=type(exc).__name__)
    if not isinstance(total_size, int) or total_size <= 0:
        raise AuditError("download_total_size_invalid")
    n_chunks = (total_size + chunk_bytes - 1) // chunk_bytes
    steps = []
    for i in range(n_chunks):
        a = i * chunk_bytes
        b = min(total_size - 1, a + chunk_bytes - 1)
        steps.append((a, b))
    fd = os.open(str(dest), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.ftruncate(fd, total_size)
    except OSError:
        os.close(fd)
        raise
    progress = {"done_bytes": 0, "done_chunks": 0, "last_log": time.time()}
    lock = threading.Lock()

    def work(step):
        start, end = step
        data = fetch_range(box, start, end, deadline, 5, log)
        written = 0
        while written < len(data):
            n = os.pwrite(fd, data[written:], start + written)
            if n <= 0:
                raise AuditError("pwrite_failed")
            written += n
        with lock:
            progress["done_bytes"] += len(data)
            progress["done_chunks"] += 1
            now = time.time()
            if log is not None and (now - progress["last_log"] >= 10.0
                                    or progress["done_chunks"] == n_chunks):
                progress["last_log"] = now
                el = max(now - t_start, 1e-6)
                log("download_progress",
                    done_mb=round(progress["done_bytes"] / 1e6, 1),
                    total_mb=round(total_size / 1e6, 1),
                    pct=round(100.0 * progress["done_bytes"] / total_size, 2),
                    mb_per_s=round(progress["done_bytes"] / el / 1e6, 2),
                    elapsed_s=round(now - t_start, 1))
        return len(data)

    ex = ThreadPoolExecutor(max_workers=max(1, min(workers, n_chunks)))
    futs = []
    try:
        futs = [ex.submit(work, s) for s in steps]
        for f in as_completed(futs):
            f.result()
    except WallCapAbort as exc:
        exc.detail = dict(getattr(exc, "detail", {}) or {})
        exc.detail.update({
            "phase": "download",
            "bytes_done": int(progress["done_bytes"]),
            "chunks_done": int(progress["done_chunks"]),
            "total_chunks": int(n_chunks),
            "elapsed_s": round(time.time() - t_start, 1),
        })
        for f in futs:
            f.cancel()
        raise
    except Exception:
        for f in futs:
            f.cancel()
        raise
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        os.close(fd)
    el = time.time() - t_start
    used_seed, reason = box.review()
    return {
        "bytes": int(total_size),
        "chunks": int(n_chunks),
        "workers": int(min(workers, n_chunks)),
        "chunk_bytes": int(chunk_bytes),
        "elapsed_s": round(el, 2),
        "mb_per_s": round(total_size / max(el, 1e-6) / 1e6, 2),
        "used_seed_fallback": used_seed,
        "seed_fallback_reason": reason,
    }


# --------------------------------------------------------------------------- #
# Official archive inventory (outer zip -> inner zips -> image members)
# --------------------------------------------------------------------------- #

def enumerate_official_inventory(outer_zip_path, temp_dir, deadline, *,
                                 hash_workers=INNER_HASH_WORKERS):
    """Inventory every image member inside the official nested zip archive."""
    outer_zip_path = Path(outer_zip_path)
    temp_dir = Path(temp_dir)
    entries = []
    inner_detail = []
    metadata_blob = None
    n_skipped_non_image_members = 0
    n_inner_zips = 0
    with zipfile.ZipFile(outer_zip_path) as ozf:
        infos = [i for i in ozf.infolist() if not i.is_dir()]
        for info in infos:
            check_deadline(deadline, 10.0)
            base = PurePosixPath(info.filename).name
            low = base.lower()
            if low == "metadata.csv":
                metadata_blob = ozf.read(info)
                continue
            if low.endswith(".zip"):
                n_inner_zips += 1
                inner_path = temp_dir / ("t10_inner_%d.zip" % n_inner_zips)
                try:
                    with ozf.open(info, "r") as src, \
                            open(inner_path, "wb") as dst:
                        while True:
                            check_deadline(deadline, 6.0)
                            buf = src.read(STREAM_BUF)
                            if not buf:
                                break
                            dst.write(buf)
                    get_entries, skipped = _hash_inner_zip_members(
                        inner_path, deadline, hash_workers)
                    entries.extend(get_entries)
                    n_skipped_non_image_members += skipped
                    inner_detail.append({
                        "inner_zip": base,
                        "n_image_members": len(get_entries),
                        "n_non_image_members": int(skipped),
                    })
                finally:
                    try:
                        inner_path.unlink()
                    except OSError:
                        pass
            else:
                n_skipped_non_image_members += 1
    if metadata_blob is None:
        raise AuditError("outer_metadata_csv_not_found")
    return {
        "entries": entries,
        "metadata_bytes": len(metadata_blob),
        "metadata_sha256": sha256_bytes(metadata_blob),
        "n_inner_zips": int(n_inner_zips),
        "n_skipped_non_image_members": int(n_skipped_non_image_members),
        "inner_zip_detail": inner_detail,
    }


def _hash_inner_zip_members(inner_path, deadline, hash_workers):
    with zipfile.ZipFile(inner_path) as izf:
        members = [m for m in izf.infolist() if not m.is_dir()]
    img_members = [
        m for m in members
        if PurePosixPath(m.filename).name.lower().endswith(IMAGE_EXTS)
    ]
    skipped = len(members) - len(img_members)
    local = threading.local()
    handles = []
    handles_lock = threading.Lock()

    def getz():
        z = getattr(local, "z", None)
        if z is None:
            z = zipfile.ZipFile(inner_path)
            local.z = z
            with handles_lock:
                handles.append(z)
        return z

    def one(m):
        check_deadline(deadline, 4.0)
        h = hashlib.sha256()
        size = 0
        with getz().open(m, "r") as fh:
            while True:
                check_deadline(deadline, 3.0)
                buf = fh.read(STREAM_BUF)
                if not buf:
                    break
                h.update(buf)
                size += len(buf)
        return {"name": PurePosixPath(m.filename).name,
                "size": int(size), "sha256": h.hexdigest()}

    out = []
    ex = ThreadPoolExecutor(max_workers=max(1, min(hash_workers,
                                                   max(1, len(img_members)))))
    futs = []
    try:
        futs = [ex.submit(one, m) for m in img_members]
        for f in futs:
            out.append(f.result())
    except Exception:
        for f in futs:
            f.cancel()
        raise
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        for z in handles:
            try:
                z.close()
            except Exception:  # noqa: BLE001
                pass
    return out, skipped


# --------------------------------------------------------------------------- #
# Kernel driver
# --------------------------------------------------------------------------- #

def _base_result(kernel_slug, kernel_version, wall_cap_s):
    return {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "status": "RUNNING",
        "platform": "Kaggle CPU",
        "accelerator": "CPU",
        "kernel_slug": kernel_slug,
        "kernel_version": kernel_version,
        "started_utc": utcnow(),
        "finished_utc": None,
        "elapsed_s": None,
        "wall_cap_s": float(wall_cap_s),
        "wall_over_cap": False,
        "official_download_possible": False,
        "identical": False,
        "image_identical": None,
        "n_official": None,
        "n_mirror": None,
        "n_name_match": None,
        "n_byte_identical": None,
        "n_missing_from_mirror": None,
        "n_extra_in_mirror": None,
        "n_matched_size_mismatch_pairs": None,
        "n_matched_sha_mismatch_pairs": None,
        "n_differing_names": None,
        "differing_names": [],
        "differing_names_are_image_filenames_only": True,
        "counts_add_up": None,
        "official_archive_bytes": None,
        "official_archive_sha256": None,
        "official_archive_sha256_matches_api": None,
        "official_archive_sha256_matches_anchor": None,
        "archive_size_matches_api": None,
        "official_api_http_status": None,
        "official_api_bytes": None,
        "official_api_sha256": None,
        "official_api_status": None,
        "official_api_matches_anchor": None,
        "metadata_csv_sha256_mirror": None,
        "metadata_csv_bytes_mirror": None,
        "metadata_csv_sha256_official": None,
        "metadata_csv_bytes_official": None,
        "metadata_csv_identical": None,
        "mirror_n_image_paths": None,
        "mirror_total_bytes": None,
        "official_n_image_entries": None,
        "n_inner_zips": None,
        "n_skipped_non_image_members": None,
        "inner_zip_detail": [],
        "throughput_probe": None,
        "projection": None,
        "download": None,
        "mirror_hash": None,
        "official_hash": None,
        "fallback": {"used": False, "reason": None},
        "error": None,
        "disk": None,
        "timings": None,
    }


def _write_json(path, obj):
    path = Path(path)
    tmp = path.with_name("." + path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")
    os.replace(tmp, path)


def run_audit(*, search_root="/kaggle/input",
              temp_dir_candidates=("/kaggle/temp", "/kaggle/working"),
              out_dir="/kaggle/working/out", wall_cap_s=WALL_CAP_S,
              kernel_slug=None, kernel_version=None):
    t0 = time.time()
    deadline = t0 + float(wall_cap_s)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    result_path = out_path / "p0t10_result.json"
    events_path = out_path / "p0t10_events.jsonl"

    def log(event, **kw):
        rec = {"event": event, "ts": utcnow(), "task": TASK_ID,
               "banner": BANNER}
        rec.update(kw)
        line = json.dumps(rec, sort_keys=True, default=str)
        print(line, flush=True)
        try:
            with open(events_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass

    result = _base_result(kernel_slug, kernel_version, wall_cap_s)
    _write_json(result_path, result)
    log("start", kernel_slug=kernel_slug, kernel_version=kernel_version,
        wall_cap_s=wall_cap_s, platform="Kaggle CPU")

    temp_path = None
    archive_dest = None
    try:
        # ---- 1. mirror discovery + metadata (no image bytes yet)
        meta_path, base, image_paths = locate_mirror(search_root)
        meta_raw = meta_path.read_bytes()
        mirror_meta_sha = sha256_bytes(meta_raw)
        result["metadata_csv_sha256_mirror"] = mirror_meta_sha
        result["metadata_csv_bytes_mirror"] = len(meta_raw)
        result["metadata_csv_sha256_matches_anchor"] = bool(
            mirror_meta_sha == MIRROR_METADATA_SHA256_ANCHOR
            and len(meta_raw) == MIRROR_METADATA_BYTES_ANCHOR)
        result["mirror_n_image_paths"] = len(image_paths)
        mirror_total_bytes = int(sum(p.stat().st_size for p in image_paths))
        result["mirror_total_bytes"] = mirror_total_bytes
        log("mirror_scanned", n_images=len(image_paths),
            mirror_total_bytes=mirror_total_bytes,
            metadata_bytes=len(meta_raw),
            elapsed_s=round(time.time() - t0, 2))
        _write_json(result_path, result)

        # ---- 2. Mendeley zip API (size + reported sha256)
        api_status, api_doc = http_get_json(ZIP_API_URL, timeout=45.0)
        result["official_api_http_status"] = int(api_status)
        total_size = api_doc.get("size")
        api_sha = api_doc.get("sha256_hash")
        result["official_api_bytes"] = total_size
        result["official_api_sha256"] = api_sha
        result["official_api_status"] = api_doc.get("status")
        result["official_api_matches_anchor"] = bool(
            total_size == ANCHOR_ARCHIVE_BYTES and api_sha == ANCHOR_ARCHIVE_SHA256)
        if not isinstance(total_size, int) or total_size <= 0:
            raise AuditError("api_no_archive_size")
        log("zip_api", size=total_size, api_bytes_match_anchor=result[
            "official_api_matches_anchor"], status=api_doc.get("status"))
        _write_json(result_path, result)

        # ---- 3. temp dir with enough space (archive + one inner zip)
        required = int(total_size) + 1400 * 1000 * 1000
        disk = pick_temp_dir(temp_dir_candidates, required)
        result["disk"] = disk
        temp_path = Path(disk["dir"])
        log("disk_ready", dir=disk["dir"], required_bytes=required,
            free_bytes=disk["candidates"][0].get("free_bytes"))
        _write_json(result_path, result)

        # ---- 4. measured parallel throughput probe + honest projection
        probe = probe_parallel(DOWNLOAD_URL, total_size, deadline, log=log)
        result["throughput_probe"] = probe
        est_download_s = total_size / max(probe["mb_per_s"] * 1e6, 1.0)
        est_mirror_s = mirror_total_bytes / (MIRROR_EST_MBPS * 1e6)
        est_hash_s = total_size / (INFLATE_EST_MBPS * 1e6)
        remaining_s = max(deadline - time.time() - RESULT_RESERVE_S, 0.0)
        projection_s = est_download_s * 1.2 + est_mirror_s + est_hash_s + 15.0
        result["projection"] = {
            "probe_mb_per_s": probe["mb_per_s"],
            "probe_workers": probe["workers"],
            "est_download_s": round(est_download_s, 1),
            "est_mirror_hash_s": round(est_mirror_s, 1),
            "est_inflate_hash_s": round(est_hash_s, 1),
            "projected_total_s": round(projection_s, 1),
            "remaining_budget_s": round(remaining_s, 1),
        }
        log("projection", **result["projection"])
        if projection_s > remaining_s:
            result["fallback"] = {
                "used": True,
                "reason": "measured_projection_exceeds_budget",
                "detail": result["projection"],
                "image_sha256_compared": False,
            }
            log("fallback", reason=result["fallback"]["reason"])
            _write_json(result_path, result)
            return _finalize(result, result_path, events_path, t0, log,
                             wall_cap_s)

        # ---- 5. full path: hash mirror + download archive (interleaved)
        mirror_t0 = time.time()
        mirror_lock = threading.Lock()
        mirror_done = {"n": 0}

        def hash_mirror_one(p):
            entry = hash_file_entry(p, deadline)
            with mirror_lock:
                mirror_done["n"] += 1
                if mirror_done["n"] % 400 == 0:
                    log("mirror_hash_progress", n_done=mirror_done["n"],
                        n_total=len(image_paths),
                        elapsed_s=round(time.time() - mirror_t0, 1))
            return entry

        mirror_pool = ThreadPoolExecutor(max_workers=MIRROR_WORKERS)
        mirror_futs = [mirror_pool.submit(hash_mirror_one, p)
                       for p in image_paths]
        try:
            archive_dest = temp_path / "t10_official_archive.zip"
            log("download_start", bytes=total_size,
                workers=DOWNLOAD_WORKERS, chunk_bytes=DOWNLOAD_CHUNK_BYTES)
            dl = parallel_download(DOWNLOAD_URL, total_size, archive_dest,
                                   deadline, log=log)
            result["download"] = dl
            result["official_archive_bytes"] = int(archive_dest.stat().st_size)
            result["archive_size_matches_api"] = bool(
                result["official_archive_bytes"] == total_size)
            log("download_done", bytes=dl["bytes"], mb_per_s=dl["mb_per_s"],
                elapsed_s=dl["elapsed_s"])
            _write_json(result_path, result)

            mirror_entries = []
            try:
                for f in mirror_futs:
                    mirror_entries.append(f.result())
            finally:
                mirror_pool.shutdown(wait=True, cancel_futures=True)
            mirror_el = time.time() - mirror_t0
            result["n_mirror"] = len(mirror_entries)
            result["mirror_hash"] = {
                "n_images": len(mirror_entries),
                "bytes": int(sum(e["size"] for e in mirror_entries)),
                "elapsed_s": round(mirror_el, 2),
                "workers": int(MIRROR_WORKERS),
            }
            log("mirror_hashed", n_images=len(mirror_entries),
                elapsed_s=round(mirror_el, 2))
            _write_json(result_path, result)

            # ---- 6. archive sha256 over the full downloaded bytes
            check_deadline(deadline, 15.0)
            hash_t0 = time.time()
            archive_sha = sha256_file(archive_dest, deadline=deadline)
            result["official_archive_sha256"] = archive_sha
            result["official_archive_sha256_matches_api"] = bool(
                api_sha is not None and archive_sha == api_sha)
            result["official_archive_sha256_matches_anchor"] = bool(
                archive_sha == ANCHOR_ARCHIVE_SHA256)
            log("archive_hashed", sha256=archive_sha,
                matches_api=result["official_archive_sha256_matches_api"],
                elapsed_s=round(time.time() - hash_t0, 2))
            _write_json(result_path, result)

            # ---- 7. inner zips -> per-image inventory
            off_t0 = time.time()
            log("official_extract_start")
            off = enumerate_official_inventory(
                archive_dest, temp_path, deadline,
                hash_workers=INNER_HASH_WORKERS)
            result["official_hash"] = {
                "n_image_entries": len(off["entries"]),
                "bytes": int(sum(e["size"] for e in off["entries"])),
                "elapsed_s": round(time.time() - off_t0, 2),
                "inner_hash_workers": int(INNER_HASH_WORKERS),
            }
            result["official_n_image_entries"] = len(off["entries"])
            result["n_inner_zips"] = off["n_inner_zips"]
            result["n_skipped_non_image_members"] = off[
                "n_skipped_non_image_members"]
            result["inner_zip_detail"] = off["inner_zip_detail"]
            result["metadata_csv_sha256_official"] = off["metadata_sha256"]
            result["metadata_csv_bytes_official"] = off["metadata_bytes"]
            result["metadata_csv_identical"] = bool(
                off["metadata_sha256"] == mirror_meta_sha)
            log("official_hashed", n_images=len(off["entries"]),
                n_inner_zips=off["n_inner_zips"],
                elapsed_s=result["official_hash"]["elapsed_s"])

            # ---- 8. compare inventories (aggregate-only)
            cmp = compare_inventories(off["entries"], mirror_entries)
            result.update(cmp)
            result["image_identical"] = bool(cmp["identical"])
            result["official_download_possible"] = True
            result["identical"] = bool(
                cmp["identical"] and result["metadata_csv_identical"])
            log("compared", identical=result["identical"],
                n_official=result["n_official"],
                n_mirror=result["n_mirror"],
                n_name_match=result["n_name_match"],
                n_byte_identical=result["n_byte_identical"],
                n_differing_names=result["n_differing_names"],
                counts_add_up=result["counts_add_up"])
            _write_json(result_path, result)
        except Exception:
            mirror_pool.shutdown(wait=True, cancel_futures=True)
            raise
    except WallCapAbort as exc:
        result["error"] = {"type": "WallCapAbort", "code": exc.code,
                           "detail": getattr(exc, "detail", {})}
        if result["fallback"].get("reason") is None:
            result["fallback"]["used"] = True
            result["fallback"]["reason"] = exc.code
            result["fallback"]["detail"] = getattr(exc, "detail", {})
        log("wall_cap_abort", code=exc.code, detail=getattr(exc, "detail", {}))
    except AuditError as exc:
        result["error"] = {"type": "AuditError", "code": exc.code,
                           "detail": exc.detail}
        if not result["fallback"].get("used"):
            result["fallback"]["used"] = True
            result["fallback"]["reason"] = exc.code
            result["fallback"]["detail"] = exc.detail
        log("error", code=exc.code, detail=exc.detail)
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        result["error"] = {"type": type(exc).__name__,
                           "message": _redact(str(exc))[:300],
                           "traceback_tail": _redact(tb)[-1500:]}
        result["fallback"]["used"] = True
        result["fallback"]["reason"] = "exception_%s" % type(exc).__name__
        log("exception", type=type(exc).__name__, message=result["error"]["message"])
    finally:
        try:
            if archive_dest is not None and Path(archive_dest).exists():
                Path(archive_dest).unlink()
        except OSError:
            pass
        if temp_path is not None:
            for residual in Path(temp_path).glob("t10_inner_*.zip"):
                try:
                    residual.unlink()
                except OSError:
                    pass

    return _finalize(result, result_path, events_path, t0, log, wall_cap_s)


def _finalize(result, result_path, events_path, t0, log, wall_cap_s):
    elapsed = time.time() - t0
    result["elapsed_s"] = round(elapsed, 2)
    result["wall_over_cap"] = bool(elapsed > wall_cap_s)
    result["finished_utc"] = utcnow()
    result["timings"] = {
        "kernel_start_utc": result.get("started_utc"),
        "kernel_complete_utc": result["finished_utc"],
        "kernel_elapsed_s": result["elapsed_s"],
        "wall_cap_s": float(wall_cap_s),
        "wall_over_cap": result["wall_over_cap"],
    }
    if result.get("fallback", {}).get("used"):
        result["fallback"].setdefault("image_sha256_compared",
                                      bool(result.get("official_download_possible")))
    problems = assert_aggregate_only(result)
    result["aggregate_only_problems"] = problems
    err = result.get("error")
    if err is None:
        result["status"] = ("FALLBACK" if result.get("fallback", {}).get("used")
                            else "COMPLETE")
    elif err.get("type") in ("WallCapAbort", "AuditError"):
        result["status"] = "FALLBACK"
    else:
        result["status"] = "ERROR"
    _write_json(result_path, result)
    log("done", status=result["status"], identical=result["identical"],
        official_download_possible=result["official_download_possible"],
        elapsed_s=result["elapsed_s"], wall_over_cap=result["wall_over_cap"],
        aggregate_only_problems=len(problems))
    return result


# --------------------------------------------------------------------------- #
# Kernel emission (--emit)
# --------------------------------------------------------------------------- #

def kernel_metadata(slug):
    return {
        "code_file": "main.py",
        "competition_sources": [],
        "dataset_sources": [MIRROR_DATASET_REF],
        "enable_gpu": False,
        "enable_internet": True,
        "enable_tpu": False,
        "id": KAGGLE_USER + "/" + slug,
        "is_private": True,
        "kernel_sources": [],
        "kernel_type": "script",
        "language": "python",
        "session_timeout_seconds": SESSION_TIMEOUT_S,
        "title": slug,
    }


def emit_main(payload, full_slug, slug, version):
    payload_json = json.dumps(payload, sort_keys=True)
    return '''#!/usr/bin/env python3
"""p0-audit-t10 image provenance: private Kaggle CPU kernel (emitted).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Boots a sha256-pinned payload of t10_image_provenance.py, downloads the
official PAD-UFES-20 archive on the VM into /kaggle/temp, verifies its size and
sha256, inventories every image in the official archive and in the mounted
mirror, and writes aggregate-only p0t10_result.json (+ p0t10_events.jsonl).
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import traceback
import zlib

BANNER = %r
STAMP = %r
TASK_ID = %r
KERNEL_SLUG = %r
KERNEL_VERSION = %r
WALL_CAP_S = %r
MODULE_REL = %r
PAYLOAD = json.loads(%r)


def _utc():
    return time.strftime("%%Y-%%m-%%dT%%H:%%M:%%SZ", time.gmtime())


def _boot_payload():
    root = tempfile.mkdtemp(prefix="p0t10_payload_")
    for rel, meta in PAYLOAD.items():
        blob = zlib.decompress(base64.b64decode(meta["b64"]))
        got = hashlib.sha256(blob).hexdigest()
        if got != meta["sha256"]:
            raise RuntimeError("payload_sha256_mismatch: " + rel)
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(blob)
    return root


def main():
    root = _boot_payload()
    path = os.path.join(root, MODULE_REL)
    spec = importlib.util.spec_from_file_location("p0t10_module", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    result = mod.run_audit(
        search_root="/kaggle/input",
        temp_dir_candidates=("/kaggle/temp", "/kaggle/working"),
        out_dir="/kaggle/working/out",
        wall_cap_s=WALL_CAP_S,
        kernel_slug=KERNEL_SLUG,
        kernel_version=KERNEL_VERSION)
    print("P0T10_DONE " + json.dumps({
        "status": result.get("status"),
        "identical": result.get("identical"),
        "elapsed_s": result.get("elapsed_s")}, sort_keys=True), flush=True)
    return 0 if result.get("status") in ("COMPLETE", "FALLBACK") else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        tb = traceback.format_exc()
        print("P0T10_FATAL " + json.dumps({"traceback_tail": tb[-1500:]},
                                          default=str), flush=True)
        out = "/kaggle/working/out"
        try:
            os.makedirs(out, exist_ok=True)
            rec = {
                "banner": BANNER,
                "stamp": STAMP,
                "task": TASK_ID,
                "status": "ERROR",
                "error": {"type": "Fatal", "traceback_tail": tb[-1500:]},
                "kernel_slug": KERNEL_SLUG,
                "kernel_version": KERNEL_VERSION,
                "identical": False,
            }
            tmp = os.path.join(out, ".p0t10_result.json.tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(rec, fh, indent=2, sort_keys=True)
                fh.write("\\n")
            os.replace(tmp, os.path.join(out, "p0t10_result.json"))
        except Exception:
            pass
        sys.exit(1)
''' % (BANNER, STAMP, TASK_ID, full_slug, int(version), float(WALL_CAP_S),
       MODULE_REL, payload_json)


def collect_payload(module_path=None):
    module_path = Path(module_path or (MEDCV / MODULE_REL))
    blob = module_path.read_bytes()
    return {
        MODULE_REL: {
            "sha256": sha256_bytes(blob),
            "bytes": len(blob),
            "b64": base64.b64encode(zlib.compress(blob, 9)).decode("ascii"),
        }
    }


def payload_roundtrip_check(main_path, payload):
    text = Path(main_path).read_text(encoding="utf-8")
    m = re.search(r"PAYLOAD = json\.loads\((.*)\)\n", text)
    if not m:
        return {"ok": False, "reason": "payload_not_found"}
    loaded = json.loads(eval(m.group(1)))  # noqa: S307 - self-emitted literal
    ok = True
    details = {}
    for rel, meta in loaded.items():
        blob = zlib.decompress(base64.b64decode(meta["b64"]))
        got = sha256_bytes(blob)
        good = bool(got == meta["sha256"] == payload[rel]["sha256"])
        ok = ok and good
        details[rel] = {"ok": good, "bytes": len(blob), "sha256": got}
    return {"ok": bool(ok), "files": details}


def emit_kernel(out_dir, slug, version, module_path=None):
    out_dir = Path(out_dir)
    slug = str(slug).strip().strip("/")
    if "/" in slug:
        owner, _, bare = slug.rpartition("/")
        if owner != KAGGLE_USER:
            raise AuditError("slug_owner_mismatch")
        slug = bare
    if not slug:
        raise AuditError("slug_required")
    if not isinstance(version, int) or version <= 0:
        raise AuditError("version_positive_int_required")
    kdir = out_dir / "kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    payload = collect_payload(module_path=module_path)
    full_slug = KAGGLE_USER + "/" + slug
    text = emit_main(payload, full_slug, slug, version)
    main_path = kdir / "main.py"
    main_path.write_text(text, encoding="utf-8")
    meta = kernel_metadata(slug)
    meta_path = kdir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    py_compile.compile(str(main_path), doraise=True)
    rt = payload_roundtrip_check(main_path, payload)
    scan = token_shape_scan_paths([
        kdir, MEDCV / MODULE_REL, MEDCV / TEST_REL,
    ])
    checks = {
        "compiles": True,
        "is_private": meta.get("is_private") is True,
        "enable_gpu": meta.get("enable_gpu"),
        "enable_tpu": meta.get("enable_tpu"),
        "enable_internet": meta.get("enable_internet"),
        "kernel_type": meta.get("kernel_type"),
        "language": meta.get("language"),
        "session_timeout_seconds": meta.get("session_timeout_seconds"),
        "id": meta.get("id"),
        "title": meta.get("title"),
        "dataset_sources": meta.get("dataset_sources"),
        "kernel_sources": meta.get("kernel_sources"),
        "competition_sources": meta.get("competition_sources"),
        "payload_roundtrip": rt,
        "token_scan": scan,
        "aggregate_only_self_check": assert_aggregate_only({
            "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
            "identical": False, "differing_names": [],
        }),
    }
    ok = (checks["compiles"] and checks["is_private"]
          and checks["enable_gpu"] is False and checks["enable_tpu"] is False
          and checks["enable_internet"] is True
          and checks["kernel_type"] == "script"
          and checks["language"] == "python"
          and checks["session_timeout_seconds"] == SESSION_TIMEOUT_S
          and checks["id"] == full_slug and checks["title"] == slug
          and checks["dataset_sources"] == [MIRROR_DATASET_REF]
          and checks["kernel_sources"] == []
          and checks["competition_sources"] == []
          and rt.get("ok") and scan.get("credential_hits") == 0
          and len(checks["aggregate_only_self_check"]) == 0)
    checks["ok"] = bool(ok)
    record = {
        "banner": BANNER, "stamp": STAMP, "task": TASK_ID,
        "slug": slug, "kernel_slug": full_slug, "kernel_version": version,
        "wall_cap_s": WALL_CAP_S,
        "payload_pins": {r: {"sha256": m["sha256"], "bytes": m["bytes"]}
                         for r, m in payload.items()},
        "main_sha256": sha256_file(main_path),
        "metadata_sha256": sha256_file(meta_path),
        "metadata": meta,
        "checks": checks,
    }
    (out_dir / "emit_record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description="p0-audit-t10 image provenance")
    ap.add_argument("--emit", action="store_true",
                    help="emit runs/paper0/audit/t10/kernel/{main.py,metadata}")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--slug", default=None,
                    help="bare idle existing private CPU Kaggle slug")
    ap.add_argument("--version", type=int, default=None,
                    help="new version number of the host slug")
    ap.add_argument("--token-scan", action="store_true",
                    help="scan out dir + module/test, write token_scan.json")
    args = ap.parse_args(argv)
    if args.token_scan:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        scan = token_shape_scan_paths([
            out, MEDCV / MODULE_REL, MEDCV / TEST_REL,
        ])
        scan["scanned_utc"] = utcnow()
        scan["banner"] = BANNER
        scan["stamp"] = STAMP
        (out / "token_scan.json").write_text(
            json.dumps(scan, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        print(json.dumps(scan, sort_keys=True))
        return 0 if scan["credential_hits"] == 0 else 1
    if args.emit:
        if not args.slug or args.version is None:
            ap.error("--emit requires --slug and --version")
        rec = emit_kernel(args.out, args.slug, args.version)
        print(json.dumps({
            "ok": rec["checks"]["ok"],
            "kernel_slug": rec["kernel_slug"],
            "kernel_version": rec["kernel_version"],
            "main_sha256": rec["main_sha256"],
            "metadata_sha256": rec["metadata_sha256"],
            "payload_roundtrip": rec["checks"]["payload_roundtrip"]["ok"],
            "credential_hits": rec["checks"]["token_scan"]["credential_hits"],
        }, sort_keys=True))
        return 0 if rec["checks"]["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
