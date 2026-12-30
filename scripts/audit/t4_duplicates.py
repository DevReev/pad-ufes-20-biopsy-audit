#!/usr/bin/env python3
"""p0-audit-t4: duplicates audit (exact sha256 + near-duplicate pHash).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.
Tier X, public PAD-UFES-20 only (CC BY 4.0).

Runs on a private Kaggle CPU VM with internet disabled. Mounts only the
private mirror dataset ``p0author/wed4-b3-pad20-mirror``. It:

  1. Locates the mirror tree (metadata.csv + images) under the mount.
  2. Verifies metadata.csv against its pinned byte size and sha256.
  3. Joins every image file to its metadata row by normalised lowercase stem
     (basename, lower, trailing image extension stripped) and fails closed on
     any unjoined image, any metadata row without an image, any duplicate key,
     and any count other than 2,298.
  4. Computes the file sha256 and the fixed 64-bit perceptual hash for every
     image (threshold constants fixed at module level before any image read).
  5. Builds exact-duplicate groups (equal file sha256) and near-duplicate
     groups (connected components of the pair graph, edge iff 64-bit pHash
     Hamming distance <= 8), and reports aggregate counts only: how many
     groups cross patients, how many cross outer folds under the cx-11 rule
     int(sha256('b3-fold|'+patient_key).hexdigest(), 16) % 5, same-patient and
     same-fold counts, group-size and pair statistics, and one aggregate
     digest per hash family.

No image name, per-image hash or per-unit row is written to the result or to
the log. Only aggregate counts, booleans, distributions and digests leave the
VM.

``--emit`` writes the standalone private Kaggle CPU script kernel
(``runs/paper0/audit/t4/kernel/{main.py,kernel-metadata.json}``).
``--finalize`` fills the kernel slug/version into the pulled result on the
Mac after the push/pull receipt is known.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn as _dctn

# --------------------------------------------------------------------------- #
# Banner / stamp / task identity
# --------------------------------------------------------------------------- #
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
TASK_ID = "p0-audit-t4"

# --------------------------------------------------------------------------- #
# Threshold constants fixed in code BEFORE any image is read (binding).
# --------------------------------------------------------------------------- #
# Verbatim threshold statement (recorded in the result and report):
# 64-bit perceptual hash = PIL grayscale -> resize 32x32 (bilinear) ->
# 2-D DCT-II -> top-left 8x8 block -> use the 63 coefficients excluding DC ->
# bit = coefficient > median of those 63 (ties 0) -> 64-bit integer
# (or standard 63-bit with leading 0). Near-duplicate pair iff Hamming
# distance <= 8.
PHASH_ALGORITHM = (
    "64-bit perceptual hash = PIL grayscale \u2192 resize 32\u00d732 (bilinear) "
    "\u2192 2-D DCT-II \u2192 top-left 8\u00d78 block \u2192 use the 63 "
    "coefficients excluding DC \u2192 bit = coefficient > median of those 63 "
    "(ties 0) \u2192 64-bit integer (or standard 63-bit with leading 0). "
    "Near-duplicate pair iff Hamming distance \u2264 8."
)
PHASH_RESIZE = 32            # side of the resized grayscale image
PHASH_BLOCK = 8              # top-left DCT block side
PHASH_N_COEFF = 63           # non-DC coefficients in the top-left 8x8 block
PHASH_HAMMING_MAX = 8        # near-duplicate pair threshold (Hamming <= 8)
PHASH_TIE_RULE = "strictly greater than the median; ties -> 0"

EXACT_DUPLICATE_RULE = "exact duplicate iff file sha256 equal (raw file bytes)"
NEAR_DUPLICATE_GROUP_RULE = (
    "connected components of the pair graph: nodes are images, an edge joins "
    "two images iff 64-bit pHash Hamming distance <= %d"
    % PHASH_HAMMING_MAX
)

# --------------------------------------------------------------------------- #
# Frozen data anchors and rules
# --------------------------------------------------------------------------- #
KAGGLE_USER = "p0author"
MIRROR_DATASET_REF = "p0author/wed4-b3-pad20-mirror"
METADATA_MEMBER = "metadata.csv"
METADATA_SHA256 = (
    "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
)
METADATA_BYTES = 316209
EXPECTED_N_IMAGES = 2298
N_OUTER_FOLDS = 5
FOLD_SALT = "b3-fold|"
FOLD_RULE = (
    "int(sha256('b3-fold|' + patient_key).hexdigest(), 16) % 5"
)
JOIN_RULE = (
    "basename, lowercase, strip trailing .png/.jpg/.jpeg/.bmp/.webp; fail "
    "closed if any image unjoined or any metadata row without an image"
)
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

# --------------------------------------------------------------------------- #
# Compute / kernel constants
# --------------------------------------------------------------------------- #
MAX_WORKERS = 4                       # at most 4 local workers
WALL_CAP_S = 0.06 * 3600.0            # 0.06 CPU-h in-kernel wall = 216 s
KERNEL_TIMEOUT_S = 600                # session timeout (includes queue slack)
KERNEL_SLUG_DEFAULT = "medcv-e4-crossfamily-step3"
# Replaced by --emit with the chosen decision-122 host slug.
KERNEL_SLUG = None
HERE = Path(__file__).resolve().parent
MEDCV_ROOT = HERE.parents[2] if len(HERE.parents) > 2 else HERE
DEFAULT_T4_DIR = MEDCV_ROOT / "runs" / "paper0" / "audit" / "t4"

# --------------------------------------------------------------------------- #
# Token-shape scan patterns (shape only; token files are never opened)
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
        r"KAGGLE_API_V1_TOKEN|HF_TOKEN|WANDB_API_KEY)\s*=\s*[\"']?"
        r"[A-Za-z0-9_\-]{16,}[\"']?"
    ),
}


class AuditError(RuntimeError):
    """Fixed-code error; its detail carries aggregate counts only."""

    def __init__(self, code, detail=None):
        self.code = str(code)
        self.detail = detail if detail is not None else {}
        super().__init__("%s: %s" % (self.code, self.detail))


def _utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def norm_img_key(value) -> str:
    """Normalised lowercase image stem (basename, lower, strip extension)."""
    s = str(value).strip().replace("\\", "/").split("/")[-1].lower()
    for ext in IMAGE_EXTS:
        if s.endswith(ext):
            return s[: -len(ext)]
    return s


def fold_of_patient(patient_key) -> int:
    """cx-11 outer fold rule: int(sha256('b3-fold|'+key).hexdigest(), 16) % 5."""
    return int(
        hashlib.sha256(
            (FOLD_SALT + str(patient_key)).encode("utf-8")
        ).hexdigest(),
        16,
    ) % N_OUTER_FOLDS


# --------------------------------------------------------------------------- #
# Fixed perceptual hash
# --------------------------------------------------------------------------- #
_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")


def compute_phash_pil(img: "Image.Image") -> int:
    """64-bit pHash implemented exactly as the fixed threshold spec.

    1. PIL grayscale ("L")
    2. resize to 32x32 with bilinear filtering
    3. 2-D DCT-II (scipy.fft.dctn, type=2, orthonormal scaling)
    4. top-left 8x8 block
    5. 63 coefficients excluding DC, row-major
    6. bit = 1 iff coefficient > median(63 coefficients); ties -> 0
    7. bits packed row-major into a 63-bit integer (64-bit with leading 0)
    """
    gray = img.convert("L").resize((PHASH_RESIZE, PHASH_RESIZE), _BILINEAR)
    arr = np.asarray(gray, dtype=np.float64)
    coeff = _dctn(arr, type=2, norm="ortho")
    block = coeff[:PHASH_BLOCK, :PHASH_BLOCK]
    vals = []
    for r in range(PHASH_BLOCK):
        for c in range(PHASH_BLOCK):
            if r == 0 and c == 0:
                continue
            vals.append(float(block[r, c]))
    if len(vals) != PHASH_N_COEFF:
        raise AuditError("phash_coeff_count", {"n": len(vals)})
    med = float(np.median(np.asarray(vals, dtype=np.float64)))
    h = 0
    for v in vals:
        h = (h << 1) | (1 if v > med else 0)
    return int(h)


def hash_and_phash_bytes(raw: bytes):
    """Return (file sha256 hex, 63-bit pHash int) for raw image bytes."""
    sha = sha256_bytes(raw)
    with Image.open(io.BytesIO(raw)) as im:
        ph = compute_phash_pil(im)
    return sha, ph


def hash_one_image(path: str):
    with open(path, "rb") as fh:
        raw = fh.read()
    return hash_and_phash_bytes(raw)


def hash_images(paths, workers: int = MAX_WORKERS):
    """Compute (sha256, phash) for every path using at most 4 workers."""
    workers = int(workers)
    if workers < 1 or workers > MAX_WORKERS:
        raise AuditError("workers_out_of_range", {"workers": workers})
    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = list(ex.map(hash_one_image, paths))
    results.extend(futs)
    if len(results) != len(paths):
        raise AuditError("hash_count_mismatch",
                         {"n": len(results), "expected": len(paths)})
    return results


# --------------------------------------------------------------------------- #
# Hamming distance and near-duplicate pair graph
# --------------------------------------------------------------------------- #
def popcount_u64(arr):
    """Vectorised popcount for a numpy uint64 array (SWAR)."""
    a = np.ascontiguousarray(arr, dtype=np.uint64)
    with np.errstate(over="ignore"):
        a = a - ((a >> np.uint64(1)) & np.uint64(0x5555555555555555))
        a = (a & np.uint64(0x3333333333333333)) + (
            (a >> np.uint64(2)) & np.uint64(0x3333333333333333)
        )
        a = (a + (a >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        a = ((a * np.uint64(0x0101010101010101)) >> np.uint64(56)) & np.uint64(0xFF)
    return a


def hamming64(a: int, b: int) -> int:
    return int((int(a) ^ int(b)).bit_count())


def near_pairs(phashes, max_hamming: int = PHASH_HAMMING_MAX):
    """Return list of (i, j, dist) for all i < j with dist <= max_hamming."""
    arr = np.asarray(phashes, dtype=np.uint64)
    n = int(arr.shape[0])
    out = []
    limit = np.uint64(int(max_hamming))
    for i in range(n - 1):
        dist = popcount_u64(arr[i] ^ arr[i + 1:])
        js = np.nonzero(dist <= limit)[0]
        for off in js:
            out.append((i, 1 + i + int(off), int(dist[off])))
    return out


def connected_groups(n: int, pairs):
    """Connected components of the pair graph; groups of size >= 2 only."""
    parent = list(range(n))
    size = [1] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _d in pairs:
        ri, rj = find(int(i)), find(int(j))
        if ri == rj:
            continue
        if size[ri] < size[rj]:
            ri, rj = rj, ri
        parent[rj] = ri
        size[ri] += size[rj]
    comp = defaultdict(list)
    for idx in range(n):
        comp[find(idx)].append(idx)
    groups = [sorted(idxs) for idxs in comp.values() if len(idxs) >= 2]
    groups.sort(key=lambda g: g[0])
    return groups


# --------------------------------------------------------------------------- #
# Group statistics (aggregate counts only)
# --------------------------------------------------------------------------- #
def _group_stats(items, groups):
    """Summarise groups (lists of image indices) for patient/fold crossings.

    ``items`` rows: {"patient": str, "fold": int} aligned with image order.
    No id, name or per-image row is returned.
    """
    stats = {
        "n_groups": 0,
        "n_images_in_groups": 0,
        "group_size_distribution": {},
        "n_within_group_pairs": 0,
        "n_groups_crossing_patients": 0,
        "n_images_in_cross_patient_groups": 0,
        "n_groups_crossing_outer_folds": 0,
        "n_images_in_cross_fold_groups": 0,
        "n_groups_same_patient": 0,
        "n_images_in_same_patient_groups": 0,
        "n_groups_same_fold": 0,
        "n_images_in_same_fold_groups": 0,
        "n_pairs_same_patient": 0,
        "n_pairs_cross_patient": 0,
        "n_pairs_same_fold": 0,
        "n_pairs_cross_fold": 0,
    }
    size_dist = Counter()
    for idxs in groups:
        s = len(idxs)
        if s < 2:
            continue
        stats["n_groups"] += 1
        stats["n_images_in_groups"] += s
        size_dist[s] += 1
        pats = {items[i]["patient"] for i in idxs}
        folds = {items[i]["fold"] for i in idxs}
        cross_pat = len(pats) > 1
        cross_fold = len(folds) > 1
        if cross_pat:
            stats["n_groups_crossing_patients"] += 1
            stats["n_images_in_cross_patient_groups"] += s
        else:
            stats["n_groups_same_patient"] += 1
            stats["n_images_in_same_patient_groups"] += s
        if cross_fold:
            stats["n_groups_crossing_outer_folds"] += 1
            stats["n_images_in_cross_fold_groups"] += s
        else:
            stats["n_groups_same_fold"] += 1
            stats["n_images_in_same_fold_groups"] += s
        for a in range(s):
            ia = idxs[a]
            for b in range(a + 1, s):
                ib = idxs[b]
                stats["n_within_group_pairs"] += 1
                if items[ia]["patient"] == items[ib]["patient"]:
                    stats["n_pairs_same_patient"] += 1
                else:
                    stats["n_pairs_cross_patient"] += 1
                if items[ia]["fold"] == items[ib]["fold"]:
                    stats["n_pairs_same_fold"] += 1
                else:
                    stats["n_pairs_cross_fold"] += 1
    stats["group_size_distribution"] = {
        str(k): int(v) for k, v in sorted(size_dist.items())
    }
    return stats


def exact_groups_from_shas(shas):
    by_sha = defaultdict(list)
    for i, s in enumerate(shas):
        by_sha[s].append(i)
    groups = [sorted(v) for v in by_sha.values() if len(v) >= 2]
    groups.sort(key=lambda g: g[0])
    return groups


def digest_sorted_lines(values) -> str:
    h = hashlib.sha256()
    for v in sorted(values):
        h.update(str(v).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def summarize_duplicates(items, shas, phashes):
    """Build the exact and near duplicate blocks plus the two digests."""
    if not (len(items) == len(shas) == len(phashes)):
        raise AuditError("length_mismatch",
                         {"n_items": len(items), "n_sha": len(shas),
                          "n_phash": len(phashes)})
    exact_groups = exact_groups_from_shas(shas)
    exact_block = _group_stats(items, exact_groups)
    exact_block["n_pairs"] = exact_block["n_within_group_pairs"]

    nh_pairs = near_pairs(phashes, PHASH_HAMMING_MAX)
    near_groups = connected_groups(len(phashes), nh_pairs)
    near_block = _group_stats(items, near_groups)
    near_block["n_pairs"] = len(nh_pairs)
    same_pat = 0
    same_fold = 0
    hist = Counter()
    for i, j, d in nh_pairs:
        hist[int(d)] += 1
        if items[i]["patient"] == items[j]["patient"]:
            same_pat += 1
        if items[i]["fold"] == items[j]["fold"]:
            same_fold += 1
    near_block["n_same_patient_near_pairs"] = int(same_pat)
    near_block["n_cross_patient_near_pairs"] = int(len(nh_pairs) - same_pat)
    near_block["n_same_fold_near_pairs"] = int(same_fold)
    near_block["n_cross_fold_near_pairs"] = int(len(nh_pairs) - same_fold)
    near_block["pair_hamming_distribution"] = {
        str(d): int(hist.get(d, 0)) for d in range(0, PHASH_HAMMING_MAX + 1)
    }

    exact_digest = digest_sorted_lines(shas)
    phash_digest = digest_sorted_lines("%016x" % int(p) for p in phashes)
    return exact_block, near_block, exact_digest, phash_digest


# --------------------------------------------------------------------------- #
# Mirror discovery, metadata parsing, image join
# --------------------------------------------------------------------------- #
def discover_mirror_tree(mount_dir: str):
    """Find metadata.csv and image files in an extracted mirror tree."""
    mount_dir = str(mount_dir)
    if not os.path.isdir(mount_dir):
        raise AuditError("mirror_mount_missing", {"entries": 0})
    images = []
    metas = []
    for base, dirs, files in os.walk(mount_dir):
        rel = os.path.relpath(base, mount_dir)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth > 6:
            dirs[:] = []
            continue
        dirs.sort()
        for f in sorted(files):
            fl = f.lower()
            p = os.path.join(base, f)
            if fl == METADATA_MEMBER:
                metas.append(p)
            elif fl.endswith(IMAGE_EXTS):
                images.append(p)
    if len(metas) != 1:
        raise AuditError("mirror_metadata_count", {"n": len(metas)})
    images = sorted(images)
    return {"metadata_path": metas[0], "image_paths": images}


def parse_metadata_csv(raw: bytes, *,
                       expected_bytes=METADATA_BYTES,
                       expected_sha256=METADATA_SHA256):
    """Parse metadata.csv bytes and return {normalised image key: patient key}.

    Fails closed on pin mismatch, missing columns, ragged rows, duplicate keys
    or missing values. Returns aggregate count fields alongside the map.
    """
    if expected_bytes is not None and len(raw) != int(expected_bytes):
        raise AuditError("metadata_bytes_mismatch",
                         {"observed": len(raw), "expected": int(expected_bytes)})
    if expected_sha256 is not None:
        got = sha256_bytes(raw)
        if got != expected_sha256:
            raise AuditError("metadata_sha256_mismatch",
                             {"observed": got[:16] + "...",
                              "expected": expected_sha256[:16] + "..."})
    text = raw.decode("utf-8-sig")
    reader = csv.reader(io.StringIO(text))
    try:
        header = [h.strip() for h in next(reader)]
    except StopIteration:
        raise AuditError("metadata_empty", {})
    for col, label in (("patient_id", "patient_key"), ("img_id", "image_key")):
        if col not in header:
            raise AuditError("metadata_column_missing", {"column": label})
    ip = header.index("patient_id")
    ii = header.index("img_id")
    mapping = {}
    n_rows = 0
    for row in reader:
        if not row or all(not str(x).strip() for x in row):
            continue
        if len(row) != len(header):
            raise AuditError("metadata_ragged_row", {"n_columns": len(row)})
        n_rows += 1
        pid = row[ip].strip()
        img = row[ii].strip()
        if not pid or not img:
            raise AuditError("metadata_missing_value", {})
        key = norm_img_key(img)
        if not key:
            raise AuditError("empty_image_key", {})
        if key in mapping:
            raise AuditError("metadata_duplicate_image_key", {})
        mapping[key] = pid
    if n_rows == 0:
        raise AuditError("metadata_no_rows", {})
    return {
        "mapping": mapping,
        "n_rows": n_rows,
        "n_unique_keys": len(mapping),
        "metadata_sha256": sha256_bytes(raw),
        "metadata_bytes": len(raw),
    }


def join_images_to_metadata(mapping, image_paths):
    """Join image files to metadata rows by normalised stem; fail closed."""
    keys = [norm_img_key(os.path.basename(p)) for p in image_paths]
    key_set = set(keys)
    counts = {
        "n_images": len(image_paths),
        "n_keys_unique": len(key_set),
        "n_duplicate_image_keys": len(keys) - len(key_set),
        "n_images_unjoined": int(sum(1 for k in keys if k not in mapping)),
        "n_metadata_rows": len(mapping),
        "n_metadata_without_image": int(sum(1 for k in mapping if k not in key_set)),
    }
    ok = (
        counts["n_duplicate_image_keys"] == 0
        and counts["n_images_unjoined"] == 0
        and counts["n_metadata_without_image"] == 0
        and counts["n_images"] == counts["n_metadata_rows"]
    )
    if not ok:
        raise AuditError("join_fail_closed", counts)
    patients = [mapping[k] for k in keys]
    return counts, patients


# --------------------------------------------------------------------------- #
# Combined audit
# --------------------------------------------------------------------------- #
def aggregate_only_problems(obj, path="root"):
    forbidden = {
        "patient_id", "patient_ids", "patient_key", "unit_id", "unit_ids",
        "unit_hash", "case_id", "image_id", "image_ids", "image_key",
        "img_key", "img_id", "img_ids", "patient_keys", "lesion_id",
        "slide_id", "instance_id", "score_rows", "oof_rows",
        "patient_clusters", "image_paths", "per_image_rows",
    }
    problems = []

    def walk(node, where, depth):
        if depth > 12:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if str(k).lower() in forbidden:
                    problems.append("forbidden key %r at %s" % (str(k), where))
                walk(v, where + "." + str(k), depth + 1)
        elif isinstance(node, list):
            if len(node) > 100:
                problems.append("long list (%d) at %s" % (len(node), where))
            for i, v in enumerate(node[:100]):
                walk(v, "%s[%d]" % (where, i), depth + 1)

    walk(obj, path, 0)
    return problems


def run_audit(mount_dir: str, *,
              kernel_slug=KERNEL_SLUG,
              workers: int = MAX_WORKERS,
              expected_n_images: int = EXPECTED_N_IMAGES,
              metadata_bytes: int = METADATA_BYTES,
              metadata_sha256: str = METADATA_SHA256,
              wall_cap_s: float = WALL_CAP_S,
              progress=None):
    """Run the full duplicate audit on a mirror tree; return aggregate result."""
    t0 = time.time()
    if progress is None:
        progress = lambda name, **kw: None  # noqa: E731
    progress("start", kernel_slug=kernel_slug, expected_n_images=int(expected_n_images),
             workers=int(workers), wall_cap_s=float(wall_cap_s))

    src = discover_mirror_tree(mount_dir)
    progress("mirror_located", n_image_files=len(src["image_paths"]))

    raw = Path(src["metadata_path"]).read_bytes()
    parsed = parse_metadata_csv(raw, expected_bytes=metadata_bytes,
                                expected_sha256=metadata_sha256)
    progress("metadata_verified", metadata_sha256=parsed["metadata_sha256"],
             metadata_bytes=parsed["metadata_bytes"],
             n_rows=parsed["n_rows"])

    counts, patients = join_images_to_metadata(parsed["mapping"], src["image_paths"])
    if counts["n_images"] != int(expected_n_images):
        raise AuditError("n_images_mismatch",
                         {"observed": counts["n_images"],
                          "expected": int(expected_n_images)})
    progress("images_joined", **counts)

    paths = src["image_paths"]
    hashed = hash_images(paths, workers=workers)
    shas = [h[0] for h in hashed]
    phashes = [h[1] for h in hashed]
    for p in phashes:
        if p < 0 or p >= (1 << 63):
            raise AuditError("phash_range", {"bits_gt_63": 1})
    progress("images_hashed", n=len(hashed),
             elapsed_s=round(time.time() - t0, 2))

    items = [{"patient": patients[i], "fold": fold_of_patient(patients[i])}
             for i in range(len(paths))]
    exact_block, near_block, exact_digest, phash_digest = summarize_duplicates(
        items, shas, phashes)
    progress("groups_built",
             exact_groups=exact_block["n_groups"],
             near_groups=near_block["n_groups"],
             exact_pairs=exact_block["n_pairs"],
             near_pairs=near_block["n_pairs"])

    elapsed = round(time.time() - t0, 2)
    result = {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "platform": "Kaggle CPU",
        "kernel_slug": kernel_slug,
        "kernel_version": None,
        "n_images": counts["n_images"],
        "n_images_unjoined": counts["n_images_unjoined"],
        "n_metadata_rows": counts["n_metadata_rows"],
        "n_metadata_without_image": counts["n_metadata_without_image"],
        "n_duplicate_image_keys": counts["n_duplicate_image_keys"],
        "n_image_keys_unique": counts["n_keys_unique"],
        "metadata_sha256": parsed["metadata_sha256"],
        "metadata_bytes": parsed["metadata_bytes"],
        "phash_algorithm": PHASH_ALGORITHM,
        "phash_hamming_max": PHASH_HAMMING_MAX,
        "phash_resize": PHASH_RESIZE,
        "phash_block": PHASH_BLOCK,
        "phash_n_coefficients": PHASH_N_COEFF,
        "phash_tie_rule": PHASH_TIE_RULE,
        "exact_duplicate_rule": EXACT_DUPLICATE_RULE,
        "near_duplicate_group_rule": NEAR_DUPLICATE_GROUP_RULE,
        "fold_rule": FOLD_RULE,
        "join_rule": JOIN_RULE,
        "exact": exact_block,
        "near": near_block,
        "exact_duplicate_image_digest": exact_digest,
        "phash_image_digest": phash_digest,
        "digest_definitions": {
            "exact_duplicate_image_digest":
                "sha256 over the sorted newline-joined lowercase hex file "
                "sha256 of all images (no per-image list stored)",
            "phash_image_digest":
                "sha256 over the sorted newline-joined 16-hex-digit 64-bit "
                "pHashes of all images (no per-image list stored)",
            "n_pairs_exact":
                "unordered image pairs with equal file sha256 (equals "
                "n_within_group_pairs for exact groups)",
            "n_pairs_near":
                "unordered image pairs with pHash Hamming distance <= 8 "
                "(edges of the near-duplicate pair graph)",
            "n_within_group_pairs":
                "sum over groups (size >= 2) of C(group_size, 2)",
        },
        "workers_max": MAX_WORKERS,
        "workers_used": int(workers),
        "elapsed_s": elapsed,
        "wall_cap_s": float(wall_cap_s),
        "wall_over_cap": bool(elapsed > float(wall_cap_s)),
        "started_utc": _utcnow(),
    }
    result["finished_utc"] = _utcnow()
    problems = aggregate_only_problems(result)
    if problems:
        raise AuditError("result_not_aggregate_only", {"n": len(problems)})
    result["aggregate_only_assertion"] = "passed"
    progress("audit_done", elapsed_s=elapsed,
             wall_over_cap=result["wall_over_cap"])
    return result


def write_json_atomic(path, obj) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, str(path))
    return sha256_file(path)


# --------------------------------------------------------------------------- #
# Kernel-side driver (emitted main.py runs this with no arguments)
# --------------------------------------------------------------------------- #
def find_mirror_mount(input_root: str, override=None) -> str:
    if override:
        cands = [override]
    else:
        import glob
        cands = [
            os.path.join(input_root, "wed4-b3-pad20-mirror"),
            os.path.join(input_root, "datasets", "wed4-b3-pad20-mirror"),
            os.path.join(input_root, "datasets", KAGGLE_USER,
                         "wed4-b3-pad20-mirror"),
        ]
        for pat in ("datasets/*/wed4-b3-pad20-mirror",
                    "*/wed4-b3-pad20-mirror"):
            cands.extend(glob.glob(os.path.join(input_root, pat)))
    uniq = []
    seen = set()
    for c in cands:
        rc = os.path.realpath(c)
        if os.path.isdir(rc) and rc not in seen:
            seen.add(rc)
            uniq.append(rc)
    if len(uniq) != 1:
        raise AuditError("mirror_mount_count", {"n": len(uniq)})
    return uniq[0]


def _redact(text: str) -> str:
    s = str(text)
    return re.sub(r"(hf_|KGAT_|sk-|ghp_)[A-Za-z0-9_\-]{6,}", "<redacted>", s)


def run_kernel(input_root=None, out_dir=None, mirror_override=None) -> int:
    t_start = time.time()
    input_root = input_root or os.environ.get("T4_INPUT_ROOT", "/kaggle/input")
    out_dir = out_dir or os.environ.get("T4_OUT_DIR", "/kaggle/working/out")
    mirror_override = mirror_override or os.environ.get("T4_MIRROR_DIR")
    os.makedirs(out_dir, exist_ok=True)
    events = []

    def log(name, **kw):
        rec = {"event": name, "ts": _utcnow(), "task": TASK_ID, "banner": BANNER}
        rec.update(kw)
        line = json.dumps(rec, sort_keys=True, default=str)
        events.append(line)
        print(line, flush=True)

    result_path = os.path.join(out_dir, "p0t4_result.json")
    events_path = os.path.join(out_dir, "p0t4_events.jsonl")
    try:
        if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE") \
                and not os.path.isdir(str(input_root)) and not mirror_override:
            raise AuditError("vm_required", {})
        log("kernel_start", kernel_slug=KERNEL_SLUG)
        mirror = find_mirror_mount(input_root, mirror_override)
        log("mirror_mount_found", resolved=True)
        result = run_audit(mirror, kernel_slug=KERNEL_SLUG, progress=log)
        result["elapsed_s"] = round(time.time() - t_start, 2)
        result["wall_over_cap"] = bool(result["elapsed_s"] > WALL_CAP_S)
        problems = aggregate_only_problems(result)
        if problems:
            raise AuditError("result_not_aggregate_only", {"n": len(problems)})
        sha = write_json_atomic(result_path, result)
        log("result_written", path="p0t4_result.json", sha256=sha,
            elapsed_s=result["elapsed_s"], wall_over_cap=result["wall_over_cap"])
        rc = 0
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", type(exc).__name__)
        detail = getattr(exc, "detail", {})
        err = {
            "banner": BANNER,
            "stamp": STAMP,
            "task": TASK_ID,
            "platform": "Kaggle CPU",
            "kernel_slug": KERNEL_SLUG,
            "kernel_version": None,
            "error": {"type": type(exc).__name__, "code": _redact(code),
                      "detail": detail},
            "elapsed_s": round(time.time() - t_start, 2),
            "wall_cap_s": WALL_CAP_S,
            "wall_over_cap": bool(time.time() - t_start > WALL_CAP_S),
            "started_utc": _utcnow(),
        }
        log("error", code=_redact(code), detail=detail)
        try:
            write_json_atomic(result_path, err)
        except OSError:
            pass
        rc = 1
    try:
        tmp = events_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for line in events:
                fh.write(line + "\n")
        os.replace(tmp, events_path)
    except OSError:
        pass
    return rc


# --------------------------------------------------------------------------- #
# Kernel emission (--emit), finalize (--finalize), token scan
# --------------------------------------------------------------------------- #
def kernel_metadata(slug: str) -> dict:
    return {
        "id": "%s/%s" % (KAGGLE_USER, slug),
        "title": slug,
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "session_timeout_seconds": KERNEL_TIMEOUT_S,
        "dataset_sources": [MIRROR_DATASET_REF],
        "competition_sources": [],
        "kernel_sources": [],
    }


def build_kernel_source(slug: str) -> str:
    src = Path(__file__).resolve().read_text(encoding="utf-8")
    new, n = re.subn(r"(?m)^KERNEL_SLUG = None$",
                     "KERNEL_SLUG = %r" % str(slug), src, count=1)
    if n != 1:
        raise AuditError("emit_slug_placeholder", {"substitutions": n})
    compile(new, "main.py", "exec")
    return new


def emit_kernel(emit_dir=None, slug: str = None) -> dict:
    slug = slug or KERNEL_SLUG_DEFAULT
    out = Path(emit_dir) if emit_dir else DEFAULT_T4_DIR / "kernel"
    out.mkdir(parents=True, exist_ok=True)
    src = build_kernel_source(slug)
    main_path = out / "main.py"
    main_path.write_text(src, encoding="utf-8")
    meta = kernel_metadata(slug)
    meta_path = out / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    return {
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "emit_dir": str(out),
        "slug": slug,
        "main_sha256": sha256_bytes(src.encode("utf-8")),
        "main_bytes": len(src.encode("utf-8")),
        "metadata_sha256": sha256_bytes(meta_path.read_bytes()),
        "compile_ok": True,
        "metadata": meta,
    }


def finalize_result(pulled: dict, *, kernel_slug: str, kernel_version: int) -> dict:
    """Return a copy of the pulled result with kernel slug/version filled in."""
    out = json.loads(json.dumps(pulled))
    out["kernel_slug"] = str(kernel_slug)
    out["kernel_version"] = int(kernel_version)
    return out


def token_shape_scan_texts(texts: dict) -> dict:
    hits = []
    n_checked = 0
    for name, text in texts.items():
        n_checked += 1
        for pat_name, pat in TOKEN_PATTERNS.items():
            for m in pat.finditer(text):
                hits.append({"file": str(name), "pattern": pat_name,
                             "span_len": len(m.group(0))})
    return {
        "files_scanned": n_checked,
        "credential_hits": len(hits),
        "hits": hits[:20],
        "token_files_opened": False,
    }


def token_shape_scan_paths(paths) -> dict:
    texts = {}
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix in (
                    ".py", ".json", ".md", ".txt", ".log", ".jsonl"
                ):
                    try:
                        texts[str(f.relative_to(p.parent))] = f.read_text(
                            encoding="utf-8", errors="replace")
                    except OSError:
                        pass
        elif p.is_file():
            try:
                texts[str(p)] = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass
    return token_shape_scan_texts(texts)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="p0-audit-t4 duplicates audit")
    ap.add_argument("--emit", action="store_true",
                    help="write the standalone private Kaggle CPU kernel")
    ap.add_argument("--emit-dir", default=None)
    ap.add_argument("--slug", default=KERNEL_SLUG_DEFAULT)
    ap.add_argument("--finalize", action="store_true",
                    help="fill kernel slug/version into a pulled result")
    ap.add_argument("--pulled", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--kernel-slug", default=KERNEL_SLUG_DEFAULT)
    ap.add_argument("--kernel-version", type=int, default=None)
    ap.add_argument("--token-scan", action="store_true")
    ap.add_argument("--scan-paths", nargs="*", default=[])
    ap.add_argument("--scan-out", default=None)
    args = ap.parse_args(argv)

    if args.emit:
        info = emit_kernel(args.emit_dir, slug=args.slug)
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0
    if args.finalize:
        pulled = json.loads(Path(args.pulled).read_text(encoding="utf-8"))
        out = finalize_result(pulled, kernel_slug=args.kernel_slug,
                              kernel_version=int(args.kernel_version))
        sha = write_json_atomic(args.out, out)
        print(json.dumps({
            "ok": True, "out": str(args.out), "sha256": sha,
            "pulled_sha256": sha256_file(args.pulled),
            "kernel_slug": out["kernel_slug"],
            "kernel_version": out["kernel_version"],
        }, sort_keys=True))
        return 0
    if args.token_scan:
        scan = token_shape_scan_paths(args.scan_paths)
        out_path = args.scan_out or str(DEFAULT_T4_DIR / "token_scan.json")
        write_json_atomic(out_path, scan)
        print(json.dumps(scan, sort_keys=True))
        return 0 if scan["credential_hits"] == 0 else 1
    return run_kernel()


if __name__ == "__main__":
    raise SystemExit(main())
