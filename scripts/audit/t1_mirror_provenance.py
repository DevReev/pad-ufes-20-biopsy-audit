#!/usr/bin/env python3
"""p0-audit-t1: mirror provenance (official PAD-UFES-20 vs private mirror).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Tier X, public PAD-UFES-20 only (Mendeley Data zr7vgbcyr2 v1,
DOI 10.17632/zr7vgbcyr2.1, CC BY 4.0).

Runs on a private Kaggle CPU VM (0 GPU-h). It compares the official
PAD-UFES-20 archive with the extracted Kaggle mirror
`p0author/wed4-b3-pad20-mirror`:

  1. Discover the mirror `metadata.csv` + image files under the mount
     (never a hard-coded path); hash metadata and every image.
  2. Resolve the official archive via the Mendeley zip API (size, reported
     sha256) and the public-api download endpoint (302 -> presigned S3).
     Always range-read, in memory on the VM: the first 4 bytes (magic +
     total size from Content-Range), the outer ZIP central directory, and
     the outer `metadata.csv` member (inflate + CRC32 checked).
  3. Measure archive throughput with a small range read and project the
     full download + extract/hash cost against the in-kernel wall cap
     (0.13 CPU-h = 468 s). If the projection fits, download the whole
     archive to /kaggle/temp (never /kaggle/working), stream-hash it,
     extract the outer `metadata.csv` and the inner image zips in
     /kaggle/temp, enumerate every image (basename, size, sha256) by
     reading each inner-zip member (CRC32 checked) and compare.
  4. Fallback (HTTP error, wall cap, projection over cap): report
     `official_download_possible=false`, the exact reason, the metadata
     sha256 compare and the outer central-directory names/sizes/CRC32;
     `image_sha256_compared=false`; never an "identical" claim.

Aggregate output only: counts, booleans and digests. No image names, ids
or per-image hashes are written to the result or the log. The archive and
any extracted files are deleted before exit and never enter out/.

`--emit` writes the standalone private Kaggle CPU script kernel
(`runs/paper0/audit/t1/kernel/{main.py,kernel-metadata.json}`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections import Counter
from pathlib import Path, PurePosixPath

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED (PAD-UFES-20 CC BY 4.0)"
TASK_ID = "p0-audit-t1"
KAGGLE_USER = "p0author"
MIRROR_DATASET_REF = "p0author/wed4-b3-pad20-mirror"
MENDELEY_RECORD = "zr7vgbcyr2"
MENDELEY_VERSION = 1
PAD_DOI = "10.17632/zr7vgbcyr2.1"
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

# In-kernel wall cap: 0.13 CPU-h. Every loop checks this deadline.
WALL_CAP_S = 0.13 * 3600.0
KERNEL_TIMEOUT_S = 600
IMAGE_EXTS = (".png", ".jpg", ".jpeg")
CHUNK_BYTES = 4 * 1024 * 1024
PROBE_BYTES = 8 * 1024 * 1024
ZIP_TAIL_BYTES = 65536
MAX_CD_BYTES = 8 * 1024 * 1024
# Conservative inflate+hash throughput used only for the wall-cap projection.
EST_EXTRACT_RATE_BPS = 50.0 * 1024 * 1024
RESULT_RESERVE_S = 20.0
MIN_DOWNLOAD_RESERVE_S = 45.0
USER_AGENT = "p0-audit-t1/1.0"

# Replaced by --emit with the chosen decision-122 host slug and version;
# a plain run (as emitted main.py) uses the emitted values.
KERNEL_SLUG = None
KERNEL_VERSION = None


class ProvenanceError(RuntimeError):
    """Fixed-code error (never carries an image name or id)."""


class WallCapAbort(ProvenanceError):
    pass


def _utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path, chunk: int = CHUNK_BYTES) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def check_deadline(deadline, reserve_s: float = 2.0) -> None:
    if deadline is not None and time.time() + reserve_s > deadline:
        raise WallCapAbort("wall_cap")


# --------------------------------------------------------------------------- #
# Mirror discovery + inventory (pure filesystem code; tested on fixtures)
# --------------------------------------------------------------------------- #

def locate_mirror(search_root="/kaggle/input"):
    """Discover metadata.csv and image files under the mount (no fixed path)."""
    root = Path(search_root)
    if not root.is_dir():
        raise ProvenanceError("mirror_mount_not_found")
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
        raise ProvenanceError("mirror_metadata_csv_not_found")
    if len(metas) > 1:
        raise ProvenanceError("mirror_metadata_csv_ambiguous")
    meta_path = metas[0]
    base = meta_path.parent
    images = sorted(
        p for p in base.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    return meta_path, base, images


def hash_mirror_images(paths, deadline=None) -> list:
    """Build [{name, size, sha256}] for mirror image files."""
    entries = []
    for p in paths:
        check_deadline(deadline)
        size = p.stat().st_size
        entries.append({"name": p.name, "size": size, "sha256": sha256_file(p)})
    return entries


# --------------------------------------------------------------------------- #
# Inventory digest + comparison (pure; aggregate-only output)
# --------------------------------------------------------------------------- #

def inventory_digest(entries) -> str:
    """sha256 over sorted 'name\\0size\\0sha256\\n' lines."""
    ordered = sorted(
        entries,
        key=lambda e: (e["name"], e["size"] if e.get("size") is not None else -1,
                       e.get("sha256") or ""),
    )
    payload = "".join(
        "%s\x00%s\x00%s\n" % (e["name"], e.get("size"), e.get("sha256") or "")
        for e in ordered
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compare_inventories(official, mirror, *, official_has_sha: bool = True) -> dict:
    """Compare two image inventories. Returns counts/booleans only (no names)."""
    oc = Counter(e["name"] for e in official)
    mc = Counter(e["name"] for e in mirror)
    matched = sum(min(oc[k], mc[k]) for k in set(oc) & set(mc))
    missing = sum((oc - mc).values())
    extra = sum((mc - oc).values())
    names_identical = bool(oc == mc)
    by_o: dict = {}
    by_m: dict = {}
    for e in official:
        by_o.setdefault(e["name"], []).append(e)
    for e in mirror:
        by_m.setdefault(e["name"], []).append(e)
    size_mismatches = 0
    sha_mismatches = 0
    for nm in sorted(set(by_o) & set(by_m)):
        so = sorted(e["size"] for e in by_o[nm])
        sm = sorted(e["size"] for e in by_m[nm])
        if so != sm:
            size_mismatches += 1
        if official_has_sha:
            ho = sorted(e.get("sha256") for e in by_o[nm])
            hm = sorted(e.get("sha256") for e in by_m[nm])
            if ho != hm:
                sha_mismatches += 1
    sizes_identical = bool(names_identical and size_mismatches == 0)
    sha256_identical = bool(
        official_has_sha and names_identical and size_mismatches == 0
        and sha_mismatches == 0
    )
    dup_official = sum(v - 1 for v in oc.values() if v > 1)
    dup_mirror = sum(v - 1 for v in mc.values() if v > 1)
    return {
        "n_images_official": len(official),
        "n_images_mirror": len(mirror),
        "n_names_matched": int(matched),
        "n_missing_from_mirror": int(missing),
        "n_extra_in_mirror": int(extra),
        "names_identical": names_identical,
        "n_size_mismatches": int(size_mismatches),
        "sizes_identical": sizes_identical,
        "n_sha256_mismatches": int(sha_mismatches) if official_has_sha else None,
        "sha256_identical": sha256_identical if official_has_sha else False,
        "official_image_list_digest": inventory_digest(official),
        "mirror_image_list_digest": inventory_digest(mirror),
        "difference_categories": {
            "missing_from_mirror": int(missing),
            "extra_in_mirror": int(extra),
            "size_mismatched_names": int(size_mismatches),
            "sha256_mismatched_names": int(sha_mismatches) if official_has_sha else None,
            "duplicate_basenames_official": int(dup_official),
            "duplicate_basenames_mirror": int(dup_mirror),
        },
    }


# --------------------------------------------------------------------------- #
# ZIP central-directory / member helpers (pure)
# --------------------------------------------------------------------------- #

def locate_eocd(tail: bytes) -> dict:
    idx = tail.rfind(b"PK\x05\x06")
    if idx < 0 or len(tail) - idx < 22:
        raise ProvenanceError("zip_eocd_not_found")
    (_sig, disk_no, cd_disk, n_this, n_total, cd_size, cd_offset,
     _cmt) = struct.unpack_from("<4sHHHHIIH", tail, idx)
    zip64 = bool(
        n_total == 0xFFFF or n_this == 0xFFFF
        or cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF
    )
    return {
        "eocd_index_in_tail": idx,
        "n_entries_total": n_total,
        "cd_size": cd_size,
        "cd_offset": cd_offset,
        "zip64": zip64,
    }


def find_zip64_eocd_offset(tail: bytes, eocd_index: int):
    idx = tail.rfind(b"PK\x06\x07", 0, eocd_index)
    if idx < 0 or idx + 20 > len(tail):
        return None
    (_sig, _disk, z64_off, _total_disks) = struct.unpack_from("<4sIQI", tail, idx)
    return int(z64_off)


def parse_zip64_eocd(record: bytes) -> dict:
    if len(record) < 56 or record[:4] != b"PK\x06\x06":
        raise ProvenanceError("zip64_eocd_invalid")
    (_sig, _size, _vmade, _vneed, _disk, _cddisk, _nthis, n_total,
     cd_size, cd_offset) = struct.unpack_from("<4sQHHIIQQQQ", record, 0)
    return {"n_entries_total": n_total, "cd_size": cd_size,
            "cd_offset": cd_offset, "zip64": True}


def _parse_zip64_extra(extra: bytes, usize, csize, lho):
    i = 0
    while i + 4 <= len(extra):
        hid, sz = struct.unpack_from("<HH", extra, i)
        body = extra[i + 4:i + 4 + sz]
        if hid == 0x0001:
            j = 0
            if usize == 0xFFFFFFFF and j + 8 <= len(body):
                usize = struct.unpack_from("<Q", body, j)[0]
                j += 8
            if csize == 0xFFFFFFFF and j + 8 <= len(body):
                csize = struct.unpack_from("<Q", body, j)[0]
                j += 8
            if lho == 0xFFFFFFFF and j + 8 <= len(body):
                lho = struct.unpack_from("<Q", body, j)[0]
                j += 8
        i += 4 + sz
    return usize, csize, lho


def parse_central_directory(cd: bytes) -> list:
    entries = []
    i = 0
    n = len(cd)
    while i < n:
        if cd[i:i + 4] != b"PK\x01\x02":
            if all(b == 0 for b in cd[i:]):
                break
            raise ProvenanceError("zip_cd_bad_signature")
        if i + 46 > n:
            raise ProvenanceError("zip_cd_truncated")
        (_sig, _vmade, _vneed, flags, method, _mtime, _mdate, crc,
         csize, usize, fnlen, exlen, cmlen, _disk, _iattr, _eattr,
         lho) = struct.unpack_from("<4sHHHHHHIIIHHHHHII", cd, i)
        name_start = i + 46
        name_end = name_start + fnlen
        extra_end = name_end + exlen
        if extra_end + cmlen > n:
            raise ProvenanceError("zip_cd_entry_truncated")
        name = cd[name_start:name_end].decode(
            "utf-8" if (flags & 0x800) else "cp437", errors="replace")
        extra = cd[name_end:extra_end]
        if usize == 0xFFFFFFFF or csize == 0xFFFFFFFF or lho == 0xFFFFFFFF:
            usize, csize, lho = _parse_zip64_extra(extra, usize, csize, lho)
        entries.append({
            "name": name, "method": int(method), "flags": int(flags),
            "crc32": int(crc), "comp_size": int(csize),
            "uncomp_size": int(usize), "local_header_offset": int(lho),
        })
        i = extra_end + cmlen
    if not entries:
        raise ProvenanceError("zip_cd_empty")
    return entries


def parse_local_header(hdr: bytes) -> dict:
    if len(hdr) < 30 or hdr[:4] != b"PK\x03\x04":
        raise ProvenanceError("zip_local_header_invalid")
    (_sig, _vneed, _flags, method, _mtime, _mdate, _crc, _csize, _usize,
     fnlen, exlen) = struct.unpack_from("<4sHHHHHIIIHH", hdr, 0)
    return {"method": int(method), "fname_len": int(fnlen),
            "extra_len": int(exlen), "data_offset": 30 + int(fnlen) + int(exlen)}


def decompress_zip_member(comp: bytes, method: int, comp_size: int,
                          uncomp_size: int, crc32_expected: int) -> bytes:
    if len(comp) != comp_size:
        raise ProvenanceError("zip_member_comp_size_mismatch")
    if method == 0:
        raw = comp
    elif method == 8:
        try:
            raw = zlib.decompress(comp, -15)
        except zlib.error:
            raise ProvenanceError("zip_member_inflate_failed")
    else:
        raise ProvenanceError("zip_member_unsupported_method_%d" % method)
    if len(raw) != uncomp_size:
        raise ProvenanceError("zip_member_uncomp_size_mismatch")
    if (zlib.crc32(raw) & 0xFFFFFFFF) != (crc32_expected & 0xFFFFFFFF):
        raise ProvenanceError("zip_member_crc32_mismatch")
    return raw


# --------------------------------------------------------------------------- #
# HTTP helpers (VM only; public URLs, no credentials)
# --------------------------------------------------------------------------- #

class FetchError(ProvenanceError):
    def __init__(self, code: str, http_status=None):
        super().__init__(code)
        self.http_status = http_status


def http_get(url: str, timeout: float = 60.0, retries: int = 2):
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return int(getattr(resp, "status", 200)), resp.read()
        except urllib.error.HTTPError as exc:
            code = int(exc.code)
            last = FetchError("http_error_%d" % code, http_status=code)
            if code < 500 and code != 429:
                break
        except Exception as exc:  # noqa: BLE001
            last = FetchError("fetch_failed_%s" % type(exc).__name__)
        if attempt < retries:
            time.sleep(1.0 + attempt)
    raise last


def http_range(url: str, start: int, end: int, timeout: float = 120.0,
               retries: int = 2) -> bytes:
    """Inclusive byte range; refuses a 200 full-body response."""
    expected = end - start + 1
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT,
                              "Range": "bytes=%d-%d" % (start, end)})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = int(getattr(resp, "status", 200))
                if status != 206:
                    raise FetchError("range_not_supported_status_%d" % status,
                                     http_status=status)
                raw = resp.read(expected)
                if len(raw) != expected:
                    raise FetchError("range_short_read_%d_of_%d"
                                     % (len(raw), expected))
                return raw
        except FetchError as exc:
            last = exc
            if exc.http_status is not None and exc.http_status < 500 \
                    and exc.http_status != 429:
                break
        except urllib.error.HTTPError as exc:
            code = int(exc.code)
            last = FetchError("http_error_%d" % code, http_status=code)
            if code < 500 and code != 429:
                break
        except Exception as exc:  # noqa: BLE001
            last = FetchError("fetch_failed_%s" % type(exc).__name__)
        if attempt < retries:
            time.sleep(1.0 + attempt)
    raise last


def parse_content_range_total(value: str):
    m = re.search(r"bytes\s+\d+-\d+/(\d+)", str(value or ""))
    return int(m.group(1)) if m else None


def read_central_directory(url: str, total_size: int) -> dict:
    tail_len = min(total_size, ZIP_TAIL_BYTES)
    tail = http_range(url, total_size - tail_len, total_size - 1)
    eo = locate_eocd(tail)
    if eo["zip64"]:
        z64_off = find_zip64_eocd_offset(tail, eo["eocd_index_in_tail"])
        if z64_off is None:
            raise ProvenanceError("zip64_locator_not_found")
        eo = parse_zip64_eocd(http_range(url, z64_off, z64_off + 55))
    cd_size = int(eo["cd_size"])
    cd_offset = int(eo["cd_offset"])
    if cd_size <= 0 or cd_size > MAX_CD_BYTES:
        raise ProvenanceError("zip_cd_size_unreasonable")
    cd = http_range(url, cd_offset, cd_offset + cd_size - 1)
    entries = parse_central_directory(cd)
    if eo.get("n_entries_total") not in (None, len(entries)):
        raise ProvenanceError("zip_cd_entry_count_mismatch")
    return {
        "zip64": bool(eo.get("zip64")),
        "cd_offset": cd_offset,
        "cd_size": cd_size,
        "cd_sha256": sha256_bytes(cd),
        "entries": entries,
    }


def fetch_member_via_range(url: str, entry: dict) -> dict:
    lho = int(entry["local_header_offset"])
    lh = parse_local_header(http_range(url, lho, lho + 29))
    data_start = lho + lh["data_offset"]
    comp_size = int(entry["comp_size"])
    if comp_size <= 0:
        raise FetchError("zip_member_empty")
    comp = http_range(url, data_start, data_start + comp_size - 1)
    raw = decompress_zip_member(
        comp, int(entry["method"]), comp_size, int(entry["uncomp_size"]),
        int(entry["crc32"]))
    return {"raw": raw, "crc32": int(entry["crc32"]),
            "sha256": sha256_bytes(raw), "bytes": len(raw)}


def probe_throughput(url: str, total_size: int, probe_bytes: int = PROBE_BYTES) -> dict:
    n = min(probe_bytes, total_size)
    t = time.time()
    raw = http_range(url, 0, n - 1, timeout=120.0)
    el = max(time.time() - t, 1e-6)
    return {
        "probe_bytes": len(raw),
        "probe_s": round(el, 3),
        "mb_per_s": round(len(raw) / el / 1e6, 2),
        "magic_ok": raw[:4] == b"PK\x03\x04",
    }


# --------------------------------------------------------------------------- #
# Full-archive path (VM only; all temp files stay in /kaggle/temp)
# --------------------------------------------------------------------------- #

def download_archive(url: str, total_size: int, dest: Path, deadline,
                     reserve_s: float = MIN_DOWNLOAD_RESERVE_S):
    """Stream-download to /kaggle/temp and sha256 while writing."""
    h = hashlib.sha256()
    n = 0
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        status = int(getattr(resp, "status", 200))
        if status != 200:
            raise FetchError("download_status_%d" % status, http_status=status)
        cl = resp.headers.get("Content-Length")
        if cl is not None and cl.isdigit() and int(cl) != total_size:
            raise FetchError("download_content_length_mismatch")
        with open(dest, "wb") as fh:
            while True:
                if time.time() + reserve_s > deadline:
                    raise WallCapAbort("wall_cap_during_download")
                buf = resp.read(CHUNK_BYTES)
                if not buf:
                    break
                fh.write(buf)
                h.update(buf)
                n += len(buf)
                if n > total_size:
                    raise FetchError("download_oversize")
    return n, h.hexdigest()


def extract_outer_and_list(zip_path: Path, temp_dir: Path, deadline) -> dict:
    """Read outer metadata.csv and extract inner image zips to temp_dir."""
    inner_dir = temp_dir / "p0t1_inner"
    shutil.rmtree(inner_dir, ignore_errors=True)
    inner_dir.mkdir(parents=True, exist_ok=True)
    meta_blobs = []
    inner_paths = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            base = PurePosixPath(info.filename).name
            if base.lower() == "metadata.csv":
                with zf.open(info, "r") as fh:
                    meta_blobs.append(fh.read())
                continue
            if base.lower().endswith(".zip"):
                check_deadline(deadline, reserve_s=5.0)
                dest = inner_dir / base
                with zf.open(info, "r") as src, open(dest, "wb") as dst:
                    while True:
                        if deadline is not None and time.time() + 5.0 > deadline:
                            raise WallCapAbort("wall_cap_during_extract")
                        buf = src.read(CHUNK_BYTES)
                        if not buf:
                            break
                        dst.write(buf)
                inner_paths.append(dest)
    if len(meta_blobs) != 1:
        raise ProvenanceError("outer_metadata_csv_count_%d" % len(meta_blobs))
    return {"metadata_raw": meta_blobs[0], "inner_zips": sorted(inner_paths)}


def enumerate_inner_zip_images(inner_paths, deadline) -> list:
    """Hash every image member of every inner zip (CRC checked on read)."""
    entries = []
    for zp in inner_paths:
        with zipfile.ZipFile(zp) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                base = PurePosixPath(info.filename).name
                if not base.lower().endswith(IMAGE_EXTS):
                    continue
                check_deadline(deadline, reserve_s=3.0)
                h = hashlib.sha256()
                size = 0
                with zf.open(info, "r") as fh:
                    while True:
                        if deadline is not None and time.time() + 3.0 > deadline:
                            raise WallCapAbort("wall_cap_during_hash")
                        buf = fh.read(CHUNK_BYTES)
                        if not buf:
                            break
                        h.update(buf)
                        size += len(buf)
                entries.append({"name": base, "size": size,
                                "sha256": h.hexdigest()})
    return entries


def enumerate_zip_tree_images(outer_zip: Path, temp_dir: Path, deadline) -> list:
    """Read outer metadata + inner zips and inventory every image."""
    parsed = extract_outer_and_list(outer_zip, temp_dir, deadline)
    entries = enumerate_inner_zip_images(parsed["inner_zips"], deadline)
    parsed["entries"] = entries
    return parsed


def cleanup_temp(temp_dir: Path) -> None:
    shutil.rmtree(temp_dir / "p0t1_inner", ignore_errors=True)
    try:
        (temp_dir / "p0t1_official.zip").unlink()
    except OSError:
        pass


# --------------------------------------------------------------------------- #
# Kernel driver
# --------------------------------------------------------------------------- #

def _log(event: str, **kw) -> None:
    rec = {"event": event, "ts": _utcnow(), "task": TASK_ID, "banner": BANNER}
    rec.update(kw)
    print(json.dumps(rec, sort_keys=True, default=str), flush=True)


def _base_result(kernel_slug, kernel_version, wall_cap_s) -> dict:
    return {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "utc": _utcnow(),
        "official_download_possible": False,
        "official_archive_bytes": None,
        "official_archive_sha256": None,
        "official_archive_sha256_matches_api": None,
        "metadata_csv_sha256_official": None,
        "metadata_csv_sha256_mirror": None,
        "metadata_csv_bytes_official": None,
        "metadata_csv_bytes_mirror": None,
        "metadata_csv_identical": False,
        "n_images_official": None,
        "n_images_mirror": None,
        "n_names_matched": None,
        "n_missing_from_mirror": None,
        "n_extra_in_mirror": None,
        "names_identical": False,
        "n_size_mismatches": None,
        "sizes_identical": False,
        "n_sha256_mismatches": None,
        "sha256_identical": False,
        "official_image_list_digest": None,
        "mirror_image_list_digest": None,
        "identical": False,
        "fallback": None,
        "elapsed_s": None,
        "wall_cap_s": wall_cap_s,
        "wall_over_cap": False,
        "kernel_slug": kernel_slug,
        "kernel_version": kernel_version,
    }


def run_provenance(*, search_root="/kaggle/input", temp_dir="/kaggle/temp",
                   out_dir="/kaggle/working/out", wall_cap_s=WALL_CAP_S,
                   kernel_slug=None, kernel_version=None) -> dict:
    t0 = time.time()
    deadline = t0 + wall_cap_s
    temp_path = Path(temp_dir)
    temp_path.mkdir(parents=True, exist_ok=True)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    result = _base_result(kernel_slug, kernel_version, wall_cap_s)
    _log("start", kernel_slug=kernel_slug, kernel_version=kernel_version,
         wall_cap_s=wall_cap_s, platform="Kaggle CPU")

    # ---- 1. mirror side: discover + read metadata + count images (no image
    # hashing yet; image hashing waits until the official side is known to fit)
    meta_raw = None
    mirror_meta_sha = None
    mirror_inventory = None
    mirror_image_paths = []
    try:
        meta_path, base, image_paths = locate_mirror(search_root)
        meta_raw = meta_path.read_bytes()
        mirror_meta_sha = sha256_bytes(meta_raw)
        result["metadata_csv_sha256_mirror"] = mirror_meta_sha
        result["metadata_csv_bytes_mirror"] = len(meta_raw)
        result["mirror_metadata_sha256_matches_anchor"] = (
            mirror_meta_sha == MIRROR_METADATA_SHA256_ANCHOR)
        mirror_image_paths = image_paths
        result["n_images_mirror"] = len(image_paths)
        result["mirror_metadata_crc32"] = zlib.crc32(meta_raw) & 0xFFFFFFFF
        _log("mirror_scanned", n_images=len(image_paths),
             metadata_bytes=len(meta_raw), elapsed_s=round(time.time() - t0, 1))
    except Exception as exc:  # noqa: BLE001
        result["mirror_error"] = type(exc).__name__
        if isinstance(exc, ProvenanceError):
            result["mirror_error"] = str(exc)
        _log("mirror_error", error=result["mirror_error"])

    # ---- 2. official API + range reads (always, fast)
    api_doc = None
    api_error = None
    total_size = None
    try:
        status, raw = http_get(ZIP_API_URL, timeout=45.0)
        api_doc = json.loads(raw.decode("utf-8"))
        result["mendeley_zip_api_http_status"] = status
        result["official_api_bytes"] = api_doc.get("size")
        result["official_api_sha256"] = api_doc.get("sha256_hash")
        result["official_api_status"] = api_doc.get("status")
        result["official_api_matches_anchor_size"] = (
            api_doc.get("size") == ANCHOR_ARCHIVE_BYTES)
        result["official_api_matches_anchor_sha256"] = (
            api_doc.get("sha256_hash") == ANCHOR_ARCHIVE_SHA256)
        total_size = api_doc.get("size")
        if not isinstance(total_size, int) or total_size <= 0:
            api_error = "mendeley_zip_api_no_size"
    except Exception as exc:  # noqa: BLE001
        api_error = (str(exc) if isinstance(exc, ProvenanceError)
                     else "mendeley_zip_api_%s" % type(exc).__name__)
        result["mendeley_zip_api_error"] = api_error
    _log("zip_api", size=result.get("official_api_bytes"),
         status=api_error or "ok")

    cd_entries = None
    range_meta = None
    range_error = None
    if total_size:
        try:
            # 4-byte range confirms the redirect + total size + ZIP magic
            head = http_range(DOWNLOAD_URL, 0, 3, timeout=60.0)
            result["download_magic_ok"] = head[:4] == b"PK\x03\x04"
            cd = read_central_directory(DOWNLOAD_URL, total_size)
            cd_entries = cd["entries"]
            result["outer_cd_zip64"] = cd["zip64"]
            result["outer_cd_entry_count"] = len(cd_entries)
            result["outer_cd_sha256"] = cd["cd_sha256"]
            result["outer_entries"] = [
                {
                    "name": e["name"],
                    "is_dir": e["name"].endswith("/"),
                    "method": e["method"],
                    "comp_size": e["comp_size"],
                    "uncomp_size": e["uncomp_size"],
                    "crc32": e["crc32"],
                }
                for e in cd_entries
            ]
            meta_entries = [
                e for e in cd_entries
                if not e["name"].endswith("/")
                and PurePosixPath(e["name"]).name.lower() == "metadata.csv"
            ]
            if len(meta_entries) != 1:
                raise ProvenanceError("outer_metadata_csv_count_%d"
                                      % len(meta_entries))
            meta_entry = meta_entries[0]
            result["outer_metadata_entry_name"] = meta_entry["name"]
            result["outer_metadata_entry_bytes"] = meta_entry["uncomp_size"]
            result["outer_metadata_entry_crc32"] = meta_entry["crc32"]
            range_meta = fetch_member_via_range(DOWNLOAD_URL, meta_entry)
            result["metadata_csv_sha256_official"] = range_meta["sha256"]
            result["metadata_csv_bytes_official"] = range_meta["bytes"]
            result["metadata_csv_identical"] = bool(
                mirror_meta_sha is not None
                and range_meta["sha256"] == mirror_meta_sha)
            result["official_metadata_crc32_matches_mirror"] = bool(
                mirror_meta_sha is not None
                and range_meta["crc32"]
                == result.get("mirror_metadata_crc32"))
            all_uncomp = sum(
                e["uncomp_size"] for e in cd_entries if not e["name"].endswith("/"))
            result["outer_total_uncompressed_bytes"] = int(all_uncomp)
            _log("range_reads_ok", outer_entries=len(cd_entries),
                 metadata_sha=result["metadata_csv_sha256_official"],
                 elapsed_s=round(time.time() - t0, 1))
        except Exception as exc:  # noqa: BLE001
            range_error = (str(exc) if isinstance(exc, ProvenanceError)
                           else "range_%s" % type(exc).__name__)
            result["range_error"] = range_error
            _log("range_error", error=range_error)

    # ---- 3. decide full download vs fallback using a measured projection
    fallback = {"used": False, "reason": None, "image_sha256_compared": False}
    full_ok = False
    official_inventory = None
    if (total_size and cd_entries is not None and range_meta is not None
            and mirror_meta_sha is not None):
        try:
            probe = probe_throughput(DOWNLOAD_URL, total_size)
            result["throughput_probe"] = probe
            if not probe["magic_ok"]:
                raise FetchError("download_magic_not_pk0304")
            est_download_s = total_size / (probe["mb_per_s"] * 1e6)
            all_uncomp = result.get("outer_total_uncompressed_bytes") or 0
            est_work_s = all_uncomp / EST_EXTRACT_RATE_BPS
            remaining_s = deadline - time.time() - RESULT_RESERVE_S
            projection_s = est_download_s * 1.15 + est_work_s + 10.0
            result["projection"] = {
                "observed_mb_per_s": probe["mb_per_s"],
                "est_download_s": round(est_download_s, 1),
                "est_extract_hash_s": round(est_work_s, 1),
                "projected_total_s": round(projection_s, 1),
                "remaining_budget_s": round(remaining_s, 1),
            }
            if projection_s > remaining_s:
                fallback.update({
                    "used": True,
                    "reason": "measured_projection_exceeds_wall_cap",
                    "detail": result["projection"],
                })
                _log("fallback", reason=fallback["reason"],
                     projected_s=result["projection"]["projected_total_s"],
                     remaining_s=result["projection"]["remaining_budget_s"])
            else:
                # The full path fits the cap: hash the mirror images, then download.
                mirror_inventory = hash_mirror_images(mirror_image_paths, deadline)
                result["n_images_mirror"] = len(mirror_inventory)
                result["mirror_image_list_digest"] = inventory_digest(mirror_inventory)
                _log("mirror_hashed", n_images=len(mirror_inventory),
                     elapsed_s=round(time.time() - t0, 1))
                official_inventory, full_ok = _full_download_path(
                    total_size, deadline, result, temp_path)
        except Exception as exc:  # noqa: BLE001
            fallback.update({
                "used": True,
                "reason": (str(exc) if isinstance(exc, ProvenanceError)
                           else "projection_%s" % type(exc).__name__),
            })
            _log("fallback", reason=fallback["reason"])
    else:
        fallback.update({
            "used": True,
            "reason": (result.get("mirror_error") or api_error or range_error
                       or "official_archive_unreachable"),
        })

    # ---- 4. compare or report fallback
    if full_ok and official_inventory is not None:
        cmp = compare_inventories(official_inventory, mirror_inventory,
                                  official_has_sha=True)
        result.update(cmp)
        result["official_download_possible"] = True
        result["identical"] = bool(
            result["metadata_csv_identical"]
            and result["names_identical"]
            and result["sizes_identical"]
            and result["sha256_identical"]
        )
    else:
        # Fallback: never claim equality; report metadata + outer CD facts.
        result["official_download_possible"] = False
        result["identical"] = False
        result["names_identical"] = False
        result["sizes_identical"] = False
        result["sha256_identical"] = False
        result["n_sha256_mismatches"] = None
        fallback["used"] = True
        fallback["image_sha256_compared"] = False
        fallback["metadata_sha256_official"] = result.get("metadata_csv_sha256_official")
        fallback["metadata_sha256_mirror"] = result.get("metadata_csv_sha256_mirror")
        fallback["metadata_csv_identical"] = result["metadata_csv_identical"]
        if cd_entries is not None:
            fallback["outer_entries_names_sizes_crc32"] = [
                {"name": e["name"], "is_dir": e["name"].endswith("/"),
                 "comp_size": e["comp_size"], "uncomp_size": e["uncomp_size"],
                 "crc32": e["crc32"]}
                for e in cd_entries
            ]
            fallback["metadata_member_name"] = result.get("outer_metadata_entry_name")
            fallback["metadata_member_size_matches_mirror"] = bool(
                result.get("outer_metadata_entry_bytes")
                == result.get("metadata_csv_bytes_mirror"))
            fallback["metadata_member_crc32_matches_mirror"] = bool(
                result.get("official_metadata_crc32_matches_mirror"))
            fallback["image_names_sizes_crc32_compared"] = False
            fallback["image_names_sizes_crc32_reason"] = (
                "images are inside deflated inner zips; no outer range read "
                "exposes their names/sizes/CRC32 without the full download")
        result["fallback"] = fallback
        if not result.get("fallback", {}).get("reason"):
            result["fallback"]["reason"] = "official_download_not_possible"

    cleanup_temp(temp_path)
    elapsed = time.time() - t0
    result["elapsed_s"] = round(elapsed, 2)
    result["wall_over_cap"] = bool(elapsed > wall_cap_s)
    result["utc"] = _utcnow()
    out_file = out_path / "p0t1_result.json"
    tmp_file = out_path / ".p0t1_result.json.tmp"
    tmp_file.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    os.replace(tmp_file, out_file)
    _log("done", official_download_possible=result["official_download_possible"],
         identical=result["identical"], metadata_csv_identical=result["metadata_csv_identical"],
         n_images_official=result.get("n_images_official"),
         n_images_mirror=result.get("n_images_mirror"),
         elapsed_s=result["elapsed_s"])
    return result


def _full_download_path(total_size, deadline, result, temp_path: Path):
    """Download, hash and inventory the official archive; returns (entries, True)."""
    dest = temp_path / "p0t1_official.zip"
    _log("download_start", bytes=total_size)
    try:
        n_bytes, archive_sha = download_archive(DOWNLOAD_URL, total_size,
                                                dest, deadline)
    except Exception as exc:  # noqa: BLE001
        reason = (str(exc) if isinstance(exc, ProvenanceError)
                  else "download_%s" % type(exc).__name__)
        result["official_download_error"] = reason
        try:
            dest.unlink()
        except OSError:
            pass
        raise ProvenanceError(reason)
    result["official_archive_bytes"] = n_bytes
    result["official_archive_sha256"] = archive_sha
    api_sha = result.get("official_api_sha256")
    result["official_archive_sha256_matches_api"] = bool(
        api_sha is not None and archive_sha == api_sha)
    result["official_archive_bytes_matches_api"] = bool(n_bytes == total_size)
    _log("download_done", bytes=n_bytes,
         sha_matches_api=result["official_archive_sha256_matches_api"])
    if n_bytes != total_size:
        result["official_download_error"] = "download_byte_count_mismatch"
        raise ProvenanceError("download_byte_count_mismatch")
    try:
        parsed = enumerate_zip_tree_images(dest, temp_path, deadline)
    except Exception as exc:  # noqa: BLE001
        reason = (str(exc) if isinstance(exc, ProvenanceError)
                  else "extract_%s" % type(exc).__name__)
        result["official_download_error"] = reason
        raise ProvenanceError(reason)
    result["metadata_csv_sha256_outer_zip"] = sha256_bytes(parsed["metadata_raw"])
    result["metadata_csv_identical_outer_vs_range"] = bool(
        sha256_bytes(parsed["metadata_raw"])
        == result.get("metadata_csv_sha256_official"))
    result["metadata_csv_identical"] = bool(
        result.get("metadata_csv_sha256_mirror") is not None
        and sha256_bytes(parsed["metadata_raw"])
        == result.get("metadata_csv_sha256_mirror"))
    result["n_images_official"] = len(parsed["entries"])
    result["n_inner_zips"] = len(parsed["inner_zips"])
    _log("official_hashed", n_images=len(parsed["entries"]),
         inner_zips=len(parsed["inner_zips"]))
    return parsed["entries"], True


# --------------------------------------------------------------------------- #
# Kernel emission (--emit)
# --------------------------------------------------------------------------- #

def _default_emit_dir() -> Path:
    here = Path(__file__).resolve().parent
    try:
        medcv = here.parents[2]
    except IndexError:
        medcv = here
    return medcv / "runs" / "paper0" / "audit" / "t1" / "kernel"


def kernel_metadata(slug: str, version: int) -> dict:
    return {
        "id": "%s/%s" % (KAGGLE_USER, slug),
        "title": slug,
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "session_timeout_seconds": KERNEL_TIMEOUT_S,
        "dataset_sources": [MIRROR_DATASET_REF],
        "competition_sources": [],
        "kernel_sources": [],
    }


def build_kernel_source(slug: str, version: int) -> str:
    src = Path(__file__).resolve().read_text(encoding="utf-8")
    src = re.sub(r"(?m)^KERNEL_SLUG = None$",
                 "KERNEL_SLUG = %r" % slug, src, count=1)
    src = re.sub(r"(?m)^KERNEL_VERSION = None$",
                 "KERNEL_VERSION = %r" % int(version), src, count=1)
    compile(src, "main.py", "exec")
    return src


def emit_kernel(emit_dir=None, slug: str = None, version: int = None) -> dict:
    slug = slug or KERNEL_SLUG_DEFAULT
    version = int(KERNEL_VERSION_DEFAULT if version is None else version)
    out = Path(emit_dir) if emit_dir else _default_emit_dir()
    out.mkdir(parents=True, exist_ok=True)
    src = build_kernel_source(slug, version)
    (out / "main.py").write_text(src, encoding="utf-8")
    meta = kernel_metadata(slug, version)
    (out / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "banner": BANNER, "task": TASK_ID,
        "emit_dir": str(out),
        "slug": slug, "version": version,
        "main_sha256": sha256_bytes(src.encode("utf-8")),
        "main_bytes": len(src.encode("utf-8")),
        "metadata_sha256": sha256_bytes(
            (out / "kernel-metadata.json").read_bytes()),
        "compile_ok": True,
        "metadata": meta,
    }


KERNEL_SLUG_DEFAULT = "wf-step0"
KERNEL_VERSION_DEFAULT = 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="p0-audit-t1 mirror provenance")
    ap.add_argument("--emit", action="store_true",
                    help="write the standalone private Kaggle CPU kernel")
    ap.add_argument("--emit-dir", default=None,
                    help="kernel output dir (default runs/paper0/audit/t1/kernel)")
    ap.add_argument("--slug", default=KERNEL_SLUG_DEFAULT,
                    help="existing private CPU host slug (decision-122 pool)")
    ap.add_argument("--version", type=int, default=KERNEL_VERSION_DEFAULT,
                    help="expected Kaggle kernel version number")
    ap.add_argument("--search-root", default="/kaggle/input")
    ap.add_argument("--temp-dir", default="/kaggle/temp")
    ap.add_argument("--out-dir", default="/kaggle/working/out")
    args = ap.parse_args(argv)
    if args.emit:
        info = emit_kernel(args.emit_dir, slug=args.slug, version=args.version)
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0
    result = run_provenance(
        search_root=args.search_root, temp_dir=args.temp_dir,
        out_dir=args.out_dir, wall_cap_s=WALL_CAP_S,
        kernel_slug=KERNEL_SLUG, kernel_version=KERNEL_VERSION)
    return 0 if result.get("elapsed_s") is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
