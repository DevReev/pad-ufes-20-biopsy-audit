#!/usr/bin/env python3
"""fix5a_kernel.py -- Paper 0 p0-fix5a VM runner (private Kaggle CPU kernel).

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen; DEVIATIONS rows 7-8)
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

All labels and metadata are read on the VM only.  Outputs are aggregate-only
JSON plus label-free per-partition patient score files; no labels, no
patient-level label tables and no dataset files are written out.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import csv
import gzip
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

import rob_engine as E
import fix5a_analysis as A

TASK_ID = A.TASK_ID
HEADER = A.POST_PROTOCOL_HEADER
BANNER = A.BANNER
STAMP = A.STAMP

CALL_HEADER = ["patient_id", "arm", "partition", "pooling", "backbone", "score"]
PROBE_HEADER = ["patient_id", "featureset", "partition", "score"]
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
JPEG_HEAD_BYTES_SMALL = 65536
JPEG_HEAD_BYTES_MID = 1048576
JPEG_HEAD_BYTES_LARGE = 16777216


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _redact(text):
    import re
    s = str(text)
    return re.sub(r"(hf_|KGAT_|sk-|ghp_)[A-Za-z0-9_\-]{6,}", "<redacted>", s)


def _write_text_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, str(path))
    return A.sha256_file(path)


# --------------------------------------------------------------------------- #
# Input discovery and pin verification (VM)
# --------------------------------------------------------------------------- #
def find_metadata_file(input_root):
    hits = [p for p in Path(input_root).rglob("metadata.csv") if p.is_file()]
    if len(hits) != 1:
        raise E.EvalError("metadata_file_match_count", {"n_matches": len(hits)})
    return hits[0]


def find_named_file(input_root, basename):
    hits = [p for p in Path(input_root).rglob(str(basename)) if p.is_file()]
    if len(hits) != 1:
        raise E.EvalError("input_file_match_count",
                          {"basename": str(basename), "n_matches": len(hits)})
    return hits[0]


def parse_extra_columns(csv_text):
    if csv_text.startswith("\ufeff"):
        csv_text = csv_text[1:]
    reader = csv.reader(io.StringIO(csv_text))
    try:
        header = [h.strip() for h in next(reader)]
    except StopIteration:
        raise E.EvalError("metadata_extra_empty", {})
    need = ("patient_id", "img_id", "region")
    missing = [c for c in need if c not in header]
    if missing:
        raise E.EvalError("metadata_extra_columns_missing", {"missing": missing})
    idx = {c: header.index(c) for c in need}
    out = []
    for row in reader:
        if not row or all(not str(x).strip() for x in row):
            continue
        if len(row) != len(header):
            raise E.EvalError("metadata_extra_ragged_row", {})
        img_id = row[idx["img_id"]].strip()
        pid = row[idx["patient_id"]].strip()
        region = row[idx["region"]].strip()
        out.append({"patient_id": pid, "img_id": img_id, "region": region,
                    "img_key": A.norm_img_key(img_id)})
    return header, out


def load_metadata(meta_path, embed):
    raw = Path(meta_path).read_bytes()
    pins = embed.get("metadata_pins") or {}
    if pins.get("bytes") is not None and len(raw) != int(pins["bytes"]):
        raise E.EvalError("metadata_bytes_mismatch", {"observed": len(raw)})
    sha = A.sha256_bytes(raw)
    if pins.get("sha256") and sha != str(pins["sha256"]).lower():
        raise E.EvalError("metadata_sha256_mismatch", {"observed": sha})
    text = raw.decode("utf-8-sig")
    parsed = E.parse_metadata(text)
    if embed.get("enforce_pins", True):
        E.verify_frozen_metadata(parsed["summary"])
    records = parsed["records"]
    header, extras = parse_extra_columns(text)
    if len(extras) != len(records):
        raise E.EvalError("metadata_extra_row_count_mismatch", {
            "n_extra": len(extras), "n_records": len(records)})
    for i, (r, ex) in enumerate(zip(records, extras)):
        if str(r["img_id"]) != ex["img_id"] \
                or str(r["patient_id"]) != ex["patient_id"]:
            raise E.EvalError("metadata_extra_alignment_mismatch", {"row": i})
    region_by_row = [ex["region"] for ex in extras]
    img_key_by_row = [ex["img_key"] for ex in extras]
    info = {
        "bytes": int(len(raw)),
        "sha256": sha,
        "n_images": int(parsed["summary"]["n_images"]),
        "n_patients": int(parsed["summary"]["n_patients"]),
        "class_counts": dict(parsed["summary"].get("class_counts", {})),
        "n_columns": int(len(header)),
        "columns_read": ["patient_id", "img_id", "diagnostic", "biopsed",
                         "region"],
        "fitzpatrick_column_read": False,
    }
    return records, region_by_row, img_key_by_row, parsed["summary"], info


def load_features_for_backbone(input_root, backbone, pin):
    path = find_named_file(input_root, pin["file"])
    size = int(path.stat().st_size)
    sha = E.sha256_file(path)
    if pin.get("bytes") is not None and size != int(pin["bytes"]):
        raise E.EvalError("feature_file_bytes_mismatch", {
            "backbone": backbone, "observed": size,
            "expected": int(pin["bytes"])})
    if sha != str(pin["sha256"]).lower():
        raise E.EvalError("feature_file_sha256_mismatch", {
            "backbone": backbone, "observed": sha})
    with np.load(str(path), allow_pickle=False) as z:
        keys = sorted(str(k) for k in z.files)
        if "embed" not in z.files:
            raise E.EvalError("feature_key_missing", {"keys": keys})
        arr = np.asarray(z["embed"])
        n_done = None
        if "n_done" in z.files:
            n_done = int(np.asarray(z["n_done"]).ravel()[0])
    want_shape = (int(E.N_IMAGES), int(pin["dim"]))
    if arr.ndim != 2 or tuple(int(x) for x in arr.shape) != want_shape:
        raise E.EvalError("feature_shape_mismatch", {
            "backbone": backbone, "shape": [int(x) for x in arr.shape],
            "expected": list(want_shape)})
    if n_done is not None and n_done != int(E.N_IMAGES):
        raise E.EvalError("feature_n_done_mismatch",
                          {"backbone": backbone, "observed": n_done})
    arr64 = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr64)):
        raise E.EvalError("feature_non_finite", {"backbone": backbone})
    return arr64, {
        "file": str(pin["file"]), "bytes": size, "sha256": sha,
        "shape": [int(x) for x in arr.shape], "dtype": str(arr.dtype),
        "embedding_key": "embed", "n_done": n_done, "keys": keys,
    }


def load_fix1_score_files(input_root, embed):
    expected = embed["expected"]["score_files"]
    found = {}
    for p in Path(input_root).rglob("*"):
        if not p.is_file():
            continue
        name = p.name
        stem = None
        if name.endswith(".bin"):
            stem = name[:-4]
        elif name.endswith(".csv.gz"):
            stem = name[:-len(".csv.gz")]
        if stem in expected:
            if stem in found:
                raise E.EvalError("fix1_score_file_duplicate",
                                  {"config_id": stem})
            found[stem] = p
    missing = sorted(cid for cid in expected if cid not in found)
    if missing:
        raise E.EvalError("fix1_score_file_missing", {
            "n_missing": len(missing), "sample": missing[:5]})
    out = {}
    for cid in sorted(expected):
        p = found[cid]
        exp = expected[cid]
        size = int(p.stat().st_size)
        sha = E.sha256_file(p)
        if exp.get("bytes") is not None and size != int(exp["bytes"]):
            raise E.EvalError("fix1_score_bytes_mismatch", {
                "config_id": cid, "observed": size,
                "expected": int(exp["bytes"])})
        if sha != str(exp["sha256"]).lower():
            raise E.EvalError("fix1_score_sha_mismatch", {
                "config_id": cid, "observed": sha})
        parsed = E.read_scores_csv_gz(p)
        bb, salt, pooling = cid.split("__")
        E.verify_score_file(
            p,
            expected_counts={"A": E.N_PATIENTS,
                             "A_restricted": E.N_BIOPSIED_PATIENTS,
                             "B": E.N_BIOPSIED_PATIENTS,
                             "C": E.N_BIOPSIED_PATIENTS},
            expected_backbone=bb, expected_pooling=pooling,
            expected_salt=salt)
        out[cid] = {"sha256": sha, "bytes": size, "file_name": p.name,
                    "arms": parsed["arms"]}
    return out


# --------------------------------------------------------------------------- #
# Image header-only size reads (negative patients' images only)
# --------------------------------------------------------------------------- #
def parse_png_size(blob):
    if len(blob) < 24 or blob[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    if blob[12:16] != b"IHDR":
        return None
    w = int.from_bytes(blob[16:20], "big")
    h = int.from_bytes(blob[20:24], "big")
    return (w, h) if (w > 0 and h > 0) else None


_JPEG_SOF = (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
             0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF)


def parse_jpeg_size(blob):
    n = len(blob)
    if n < 4 or blob[0] != 0xFF or blob[1] != 0xD8:
        return None
    i = 2
    while i < n:
        if blob[i] != 0xFF:
            i += 1
            continue
        while i < n and blob[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = blob[i]
        i += 1
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        if marker in (0xD9, 0xDA):
            break
        if i + 2 > n:
            break
        seg_len = int.from_bytes(blob[i:i + 2], "big")
        if seg_len < 2:
            return None
        if marker in _JPEG_SOF:
            if i + 7 > n:
                return None
            h = int.from_bytes(blob[i + 3:i + 5], "big")
            w = int.from_bytes(blob[i + 5:i + 7], "big")
            return (w, h) if (w > 0 and h > 0) else None
        i += seg_len
    return None


def parse_bmp_size(blob):
    if len(blob) < 26 or blob[:2] != b"BM":
        return None
    w = int.from_bytes(blob[18:22], "little", signed=True)
    h = int.from_bytes(blob[22:26], "little", signed=True)
    h = abs(h)
    return (w, h) if (w > 0 and h > 0) else None


def _read_head(path, nbytes):
    with open(str(path), "rb") as fh:
        return fh.read(int(nbytes))


def read_image_size_header(path):
    p = str(path)
    ext = os.path.splitext(p)[1].lower()
    small = 32 if ext in (".png", ".bmp") else JPEG_HEAD_BYTES_SMALL
    blob = _read_head(p, small)
    wh = None
    if blob[:8] == b"\x89PNG\r\n\x1a\n" or ext == ".png":
        wh = parse_png_size(blob)
    elif blob[:2] == b"\xff\xd8" or ext in (".jpg", ".jpeg"):
        wh = parse_jpeg_size(blob)
        if wh is None and len(blob) < JPEG_HEAD_BYTES_MID:
            blob = _read_head(p, JPEG_HEAD_BYTES_MID)
            wh = parse_jpeg_size(blob)
        if wh is None and len(blob) < JPEG_HEAD_BYTES_LARGE:
            blob = _read_head(p, JPEG_HEAD_BYTES_LARGE)
            wh = parse_jpeg_size(blob)
    elif blob[:2] == b"BM" or ext == ".bmp":
        wh = parse_bmp_size(blob)
    if wh is None or wh[0] <= 0 or wh[1] <= 0:
        raise E.EvalError("image_header_unreadable", {"ext": ext[:8]})
    return int(wh[0]), int(wh[1]), int(len(blob))


def discover_image_files(root_dir):
    images = []
    for base, dirs, files in os.walk(str(root_dir)):
        dirs.sort()
        for f in sorted(files):
            if f.lower().endswith(IMAGE_EXTS):
                images.append(os.path.join(base, f))
    images.sort()
    return images


def read_sizes_for_negative_rows(records, img_key_by_row, mirror_dir):
    plabel = {}
    for r in records:
        p = str(r["patient_id"])
        plabel[p] = max(plabel.get(p, 0), int(r["label"]))
    neg_pids = sorted(p for p, lab in plabel.items() if int(lab) == 0)
    neg_set = set(neg_pids)
    target_keys = sorted({str(img_key_by_row[i])
                          for i, r in enumerate(records)
                          if str(r["patient_id"]) in neg_set})
    paths = discover_image_files(mirror_dir)
    by_key = {}
    dups = 0
    for p in paths:
        k = A.norm_img_key(os.path.basename(p))
        if k in by_key:
            dups += 1
            continue
        by_key[k] = p
    missing = [k for k in target_keys if k not in by_key]
    if missing:
        raise E.EvalError("image_join_missing", {"n_missing": len(missing)})
    sizes = {}
    bytes_read = 0
    for k in target_keys:
        w, h, nb = read_image_size_header(by_key[k])
        sizes[k] = (int(w), int(h))
        bytes_read += int(nb)
    info = {
        "source": "image_headers",
        "images_discovered": int(len(paths)),
        "n_duplicate_image_keys": int(dups),
        "n_target_image_keys": int(len(target_keys)),
        "images_opened": int(len(target_keys)),
        "images_decoded": 0,
        "pixels_read": 0,
        "image_header_bytes_read": int(bytes_read),
    }
    return sizes, info


# --------------------------------------------------------------------------- #
# Label-free score files (VM output; no labels)
# --------------------------------------------------------------------------- #
def _write_scores_gz(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(header))
        for r in rows:
            w.writerow(r)
    os.replace(tmp, str(path))
    return {"sha256": E.sha256_file(path),
            "bytes": int(path.stat().st_size),
            "n_rows": int(len(rows))}


def write_call_scores_gz(path, pids, scores, *, arm, partition, pooling,
                         backbone):
    rows = [[str(p), str(arm), str(partition), str(pooling), str(backbone),
             "%.17g" % float(s)] for p, s in zip(pids, scores)]
    return _write_scores_gz(path, CALL_HEADER, rows)


def write_probe_scores_gz(path, pids, probs, *, featureset, partition):
    rows = [[str(p), str(featureset), str(partition), "%.17g" % float(s)]
            for p, s in zip(pids, probs)]
    return _write_scores_gz(path, PROBE_HEADER, rows)


def read_call_scores_gz(path, *, expected_arm=None, expected_partition=None,
                        expected_pooling=None, expected_backbone=None):
    with gzip.open(str(path), "rt", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            raise E.EvalError("call_score_file_empty", {})
        if tuple(header) != tuple(CALL_HEADER):
            raise E.EvalError("call_score_header_mismatch",
                              {"header": list(header)})
        pids, scores = [], []
        arms, parts, pools, bbs = set(), set(), set(), set()
        for row in reader:
            if not row or all(not str(x).strip() for x in row):
                continue
            if len(row) != len(CALL_HEADER):
                raise E.EvalError("call_score_row_ragged", {})
            pid, arm, part, pool, bb, sc = row
            pids.append(pid)
            scores.append(float(sc))
            arms.add(arm)
            parts.add(part)
            pools.add(pool)
            bbs.add(bb)
    if len(set(pids)) != len(pids):
        raise E.EvalError("call_score_duplicate_pid", {})
    if expected_arm is not None and arms != {str(expected_arm)}:
        raise E.EvalError("call_score_arm_mismatch", {"observed": sorted(arms)})
    if expected_partition is not None and parts != {str(expected_partition)}:
        raise E.EvalError("call_score_partition_mismatch", {})
    if expected_pooling is not None and pools != {str(expected_pooling)}:
        raise E.EvalError("call_score_pooling_mismatch", {})
    if expected_backbone is not None and bbs != {str(expected_backbone)}:
        raise E.EvalError("call_score_backbone_mismatch", {})
    return {"pids": pids, "scores": np.asarray(scores, dtype=np.float64),
            "bytes": int(Path(path).stat().st_size),
            "sha256": E.sha256_file(path), "n_rows": int(len(pids))}


def read_probe_scores_gz(path, *, expected_featureset=None,
                         expected_partition=None):
    with gzip.open(str(path), "rt", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            raise E.EvalError("probe_score_file_empty", {})
        if tuple(header) != tuple(PROBE_HEADER):
            raise E.EvalError("probe_score_header_mismatch",
                              {"header": list(header)})
        pids, scores = [], []
        fsets, parts = set(), set()
        for row in reader:
            if not row or all(not str(x).strip() for x in row):
                continue
            if len(row) != len(PROBE_HEADER):
                raise E.EvalError("probe_score_row_ragged", {})
            pid, fs, part, sc = row
            pids.append(pid)
            scores.append(float(sc))
            fsets.add(fs)
            parts.add(part)
    if len(set(pids)) != len(pids):
        raise E.EvalError("probe_score_duplicate_pid", {})
    if expected_featureset is not None and fsets != {str(expected_featureset)}:
        raise E.EvalError("probe_score_featureset_mismatch", {})
    if expected_partition is not None and parts != {str(expected_partition)}:
        raise E.EvalError("probe_score_partition_mismatch", {})
    return {"pids": pids, "scores": np.asarray(scores, dtype=np.float64),
            "bytes": int(Path(path).stat().st_size),
            "sha256": E.sha256_file(path), "n_rows": int(len(pids))}


def _score_entry(path):
    p = Path(path)
    return {"sha256": E.sha256_file(p), "bytes": int(p.stat().st_size),
            "n_rows": None}


# --------------------------------------------------------------------------- #
# Pure check builders (shared by run and full-precision verification)
# --------------------------------------------------------------------------- #
def make_c_config_check(*, our_pids, our_scores, our_labels, fix1_c_pids,
                        fix1_c_scores, label_panel_map, expected_config,
                        lambda_match):
    our_auroc = float(E.auroc(our_labels, our_scores))
    exp_auroc = float(expected_config["auroc_C"])
    diff = abs(our_auroc - exp_auroc)
    f1_labels = np.array([int(label_panel_map[str(p)]) for p in fix1_c_pids],
                         dtype=np.int64)
    auroc_f1 = float(E.auroc(f1_labels, np.asarray(fix1_c_scores, dtype=np.float64)))
    diff_f1 = abs(auroc_f1 - exp_auroc)
    f1_map = {str(p): float(s) for p, s in zip(fix1_c_pids, fix1_c_scores)}
    our_map = {str(p): float(s) for p, s in zip(our_pids, our_scores)}
    if set(f1_map) != set(our_map):
        raise E.EvalError("c_biop_patient_set_vs_fix1_mismatch", {})
    max_score_diff = max(abs(f1_map[p] - our_map[p]) for p in our_map)
    return {
        "armC_auroc_ours": our_auroc,
        "armC_auroc_fix1_expected": exp_auroc,
        "armC_auroc_abs_diff": float(diff),
        "pass_within_1e_9": bool(diff <= 1e-9),
        "armC_auroc_recomputed_from_fix1_score_file": auroc_f1,
        "fix1_score_file_auroc_abs_diff": float(diff_f1),
        "max_abs_patient_score_diff_ours_vs_fix1_C": float(max_score_diff),
        "lambda_C_matches_fix1": bool(lambda_match),
    }


def make_operating_check(res, exp):
    diffs = {
        "A_sens_abs_diff_vs_fix1": abs(
            float(res["arm_A_at_A_threshold"]["sensitivity"]) - float(exp["A_sens"])),
        "A_spec_abs_diff_vs_fix1": abs(
            float(res["arm_A_at_A_threshold"]["specificity"]) - float(exp["A_spec"])),
        "AR_own_sens_abs_diff_vs_fix1": abs(
            float(res["arm_A_restricted_at_own_threshold"]["sensitivity"])
            - float(exp["AR_sens"])),
        "AR_own_spec_abs_diff_vs_fix1": abs(
            float(res["arm_A_restricted_at_own_threshold"]["specificity"])
            - float(exp["AR_spec"])),
    }
    out = dict(diffs)
    out.update({
        "A_sens_fix1": float(exp["A_sens"]),
        "A_spec_fix1": float(exp["A_spec"]),
        "AR_sens_fix1": float(exp["AR_sens"]),
        "AR_spec_fix1": float(exp["AR_spec"]),
        "pass_within_1e_12": bool(max(diffs.values()) <= 1e-12),
    })
    return out


# --------------------------------------------------------------------------- #
# Section builders from inputs (shared by kernel run and verify)
# --------------------------------------------------------------------------- #
def build_c_section_input(per_partition, *, backbone, pooling, embed,
                          n_boot, seed, alpha, enforce_counts):
    key = "%s__%s" % (backbone, pooling)
    exp_pb = embed["expected"]["protocol_bootstrap"].get(key)
    return A.assemble_c_on_all(
        per_partition, backbone=backbone, pooling=pooling, n_boot=n_boot,
        seed=seed, alpha=alpha, enforce_counts=enforce_counts,
        expected_protocol=exp_pb)


def build_probe_diagnostics_and_hashes(probe):
    diag = dict(probe["diagnostics"])
    diag["feature_matrix_sha256"] = {
        name: A.sha256_bytes(np.ascontiguousarray(arr).tobytes())
        for name, arr in probe["features"].items()}
    return diag


def build_operating_section(per_partition, checks, *, backbone, pooling):
    sec = A.assemble_operating(per_partition, backbone=backbone,
                               pooling=pooling)
    sec["per_partition_checks"] = checks
    return sec


def verify_sections_from_sources(*, embed, out_dir, fix1_scores,
                                 label_full, label_panel, records,
                                 region_by_row, img_key_by_row,
                                 features, sizes_by_key, probe, n_boot, seed,
                                 alpha, workers, deadline_ts):
    """Recompute every result section from the written score files / inputs
    and require exact numeric equality with the stored result sections."""
    out_dir = Path(out_dir)
    scores_dir = out_dir / "scores"
    enforce_counts = not bool(embed.get("synthetic"))
    checks = embed["expected"]["configs"]
    salts = list(A.P0_SALTS)
    recomp = {"item1_c_on_all": {}, "item2_pathway_probe": {},
              "item3_fixed_threshold_operating": {}}

    # ---- item 1 from written call/cbiop score files + fix1 score files ----
    for bb in A.REFERENCE_BACKBONES:
        for pooling in A.POOLINGS:
            key = "%s__%s" % (bb, pooling)
            per_partition = {}
            config_checks = {}
            score_files = {}
            for salt in salts:
                cid = "%s__%s__%s" % (bb, salt, pooling)
                call_path = scores_dir / ("call__%s__%s__%s.csv.gz" % (bb, salt, pooling))
                cb_path = scores_dir / ("cbiop__%s__%s__%s.csv.gz" % (bb, salt, pooling))
                call = read_call_scores_gz(
                    call_path, expected_arm="C_all", expected_partition=salt,
                    expected_pooling=pooling, expected_backbone=bb)
                cb = read_call_scores_gz(
                    cb_path, expected_arm="C_biopsied",
                    expected_partition=salt, expected_pooling=pooling,
                    expected_backbone=bb)
                f1 = fix1_scores[cid]["arms"]
                pids_a = [str(p) for p in f1["A"][0]]
                pids_ar = [str(p) for p in f1["A_restricted"][0]]
                pids_f1_c = [str(p) for p in f1["C"][0]]
                if list(call["pids"]) != pids_a:
                    raise E.EvalError("call_score_pids_not_fix1_A_order",
                                      {"config_id": cid})
                if list(cb["pids"]) != pids_ar:
                    raise E.EvalError("cbiop_score_pids_not_fix1_AR_order",
                                      {"config_id": cid})
                if pids_ar != pids_f1_c:
                    raise E.EvalError("panel_porder_mismatch", {"config_id": cid})
                labels_full = np.array([int(label_full[p]) for p in pids_a],
                                       dtype=np.int64)
                labels_panel = np.array([int(label_panel[p]) for p in pids_ar],
                                        dtype=np.int64)
                mech = A.c_mechanism(
                    call["pids"], labels_full, call["scores"],
                    cb["pids"], cb["scores"], records)
                per_partition[salt] = {
                    "pids_full": list(call["pids"]),
                    "labels_full": [int(x) for x in labels_full],
                    "scores_A_full": [float(x) for x in f1["A"][1]],
                    "scores_C_all": [float(x) for x in call["scores"]],
                    "pids_panel": list(cb["pids"]),
                    "labels_panel": [int(x) for x in labels_panel],
                    "scores_A_ar": [float(x) for x in f1["A_restricted"][1]],
                    "scores_C_biop": [float(x) for x in cb["scores"]],
                    "mechanism": mech,
                }
                config_checks[salt] = make_c_config_check(
                    our_pids=cb["pids"], our_scores=cb["scores"],
                    our_labels=labels_panel, fix1_c_pids=pids_f1_c,
                    fix1_c_scores=f1["C"][1], label_panel_map=label_panel,
                    expected_config=checks[cid], lambda_match=True)
                score_files[cid] = {
                    "call": {"sha256": call["sha256"], "bytes": call["bytes"],
                             "n_rows": call["n_rows"]},
                    "cbiop": {"sha256": cb["sha256"], "bytes": cb["bytes"],
                              "n_rows": cb["n_rows"]},
                }
            sec = build_c_section_input(
                per_partition, backbone=bb, pooling=pooling, embed=embed,
                n_boot=n_boot, seed=seed, alpha=alpha,
                enforce_counts=enforce_counts)
            sec["config_checks"] = config_checks
            sec["score_files"] = score_files
            recomp["item1_c_on_all"][key] = sec

    # ---- item 2 from rebuilt probe features + written probe OOF files ----
    probe_rebuilt = A.build_probe_features(
        records=records, region_by_row=region_by_row,
        img_key_by_row=img_key_by_row, X_dinov2=features["dinov2ref"],
        sizes_by_key=sizes_by_key, enforce_counts=enforce_counts)
    diag_rebuilt = build_probe_diagnostics_and_hashes(probe_rebuilt)
    per_partition_oof = {}
    probe_score_files = {}
    refit_max_abs_diff = 0.0
    for salt in salts:
        if deadline_ts is not None and time.time() > float(deadline_ts):
            raise E.EvalError("wall_clock_deadline", {"stage": "verify_probe",
                                                     "salt": salt})
        refit = A.run_probe_partition(
            probe_rebuilt["features"], probe_rebuilt["y"],
            probe_rebuilt["pids"], salt, workers=int(workers),
            deadline_ts=deadline_ts)
        salt_oof = {}
        for name in A.PROBE_FEATURE_KEYS:
            path = scores_dir / ("probe__%s__%s.csv.gz" % (name, salt))
            parsed = read_probe_scores_gz(
                path, expected_featureset=name, expected_partition=salt)
            if list(parsed["pids"]) != list(probe_rebuilt["pids"]):
                raise E.EvalError("probe_score_pids_mismatch", {
                    "name": name, "salt": salt})
            d = float(np.max(np.abs(
                np.asarray(parsed["scores"], dtype=np.float64)
                - np.asarray(refit[name]["oof_prob"], dtype=np.float64))))
            refit_max_abs_diff = max(refit_max_abs_diff, d)
            salt_oof[name] = [float(x) for x in parsed["scores"]]
            probe_score_files["%s__%s" % (name, salt)] = {
                "sha256": parsed["sha256"], "bytes": parsed["bytes"],
                "n_rows": parsed["n_rows"]}
        per_partition_oof[salt] = salt_oof
    sec2 = A.assemble_probe(
        per_partition_oof, y=probe_rebuilt["y"], pids=probe_rebuilt["pids"],
        n_boot=n_boot, seed=seed, alpha=alpha)
    sec2["diagnostics"] = diag_rebuilt
    sec2["score_files"] = probe_score_files
    sec2["fitzpatrick_used"] = False
    sec2["fitzpatrick_missingness"] = embed["expected"]["fitzpatrick_missingness"]
    recomp["item2_pathway_probe"] = sec2

    # ---- item 3 from fix1 score files + labels + embedded thresholds ----
    for bb in A.REFERENCE_BACKBONES:
        for pooling in A.POOLINGS:
            key = "%s__%s" % (bb, pooling)
            per_part = {}
            op_checks = {}
            for salt in salts:
                cid = "%s__%s__%s" % (bb, salt, pooling)
                exp = checks[cid]
                f1 = fix1_scores[cid]["arms"]
                pids_a = [str(p) for p in f1["A"][0]]
                pids_ar = [str(p) for p in f1["A_restricted"][0]]
                labels_a = np.array([int(label_full[p]) for p in pids_a],
                                    dtype=np.int64)
                labels_ar = np.array([int(label_panel[p]) for p in pids_ar],
                                     dtype=np.int64)
                th_a = {int(k): float(v) for k, v in exp["thresholds_A"].items()}
                th_ar = {int(k): float(v)
                         for k, v in exp["thresholds_AR"].items()}
                res = A.fixed_threshold_operating(
                    labels_A=labels_a,
                    scores_A=np.asarray(f1["A"][1], dtype=np.float64),
                    pids_A=pids_a, labels_panel=labels_ar,
                    scores_AR=np.asarray(f1["A_restricted"][1], dtype=np.float64),
                    pids_panel=pids_ar, thresholds_A_by_fold=th_a,
                    thresholds_AR_by_fold=th_ar, salt=salt)
                per_part[salt] = res
                op_checks[salt] = make_operating_check(res, exp)
            recomp["item3_fixed_threshold_operating"][key] = \
                build_operating_section(per_part, op_checks, backbone=bb,
                                        pooling=pooling)

    return recomp, float(refit_max_abs_diff), probe_rebuilt, diag_rebuilt


# --------------------------------------------------------------------------- #
# Kernel entry
# --------------------------------------------------------------------------- #
def kernel_main(embed, env=None) -> int:
    env = os.environ if env is None else env
    t0 = time.time()
    task_id = str(embed.get("task", TASK_ID))
    wall_cap_s = float(embed.get("wall_cap_s", 5400.0))
    deadline_ts = t0 + wall_cap_s
    synthetic = bool(embed.get("synthetic"))
    local_ok = env.get("FIX5A_ALLOW_LOCAL") == "1"
    out_dir = Path(env.get("FIX5A_OUT_DIR", "/kaggle/working/out"))
    input_root = Path(env.get("FIX5A_INPUT_ROOT", "/kaggle/input"))
    workers = int(env.get("FIX5A_WORKERS", str(min(4, os.cpu_count() or 1))))
    n_boot = int(embed.get("n_boot", A.BOOT_N))
    seed = int(embed.get("seed", A.BOOT_SEED))
    alpha = float(embed.get("alpha", A.ALPHA))
    enforce_counts = not synthetic
    events_path = out_dir / "fix5a_events.jsonl"
    try:
        if synthetic and not local_ok:
            raise RuntimeError("synthetic_embed_local_only")
        if not local_ok and not env.get("KAGGLE_KERNEL_RUN_TYPE") \
                and not input_root.is_dir():
            raise RuntimeError("VM_REQUIRED")
        out_dir.mkdir(parents=True, exist_ok=True)
        scores_dir = out_dir / "scores"
        scores_dir.mkdir(parents=True, exist_ok=True)
        # freeze gate record embedded at emit time
        gate = embed.get("freeze_gate") or {}
        if not synthetic:
            if gate.get("ok") is not True:
                raise E.EvalError("freeze_gate_invalid", {"reason": "ok"})
            p_sha = str(gate.get("protocol_sha256") or "").lower()
            f_sha = str(gate.get("freeze_sha256") or "").lower()
            if p_sha != f_sha or len(p_sha) != 64:
                raise E.EvalError("freeze_gate_invalid",
                                  {"reason": "sha_mismatch"})
            if embed.get("protocol_sha256") != p_sha \
                    or embed.get("freeze_sha256") != p_sha:
                raise E.EvalError("freeze_gate_invalid",
                                  {"reason": "embed_mismatch"})
            recs = gate.get("freeze_recorded_sha256") or []
            if recs and any(str(x).lower() != p_sha for x in recs):
                raise E.EvalError("freeze_gate_invalid",
                                  {"reason": "recorded_sha_mismatch"})

        def emit(event, **kw):
            rec = {"event": str(event), "ts": _utc(), "task": task_id,
                   "header": HEADER, "banner": BANNER}
            rec.update(kw)
            with open(events_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(A.py(rec), sort_keys=True, default=str)
                         + "\n")
                fh.flush()

        emit("kernel_start", wall_cap_s=wall_cap_s, workers=workers,
             n_boot=n_boot, seed=seed, alpha=alpha,
             protocol_sha256=embed.get("protocol_sha256"),
             freeze_sha256=embed.get("freeze_sha256"))

        # ---- load inputs ----
        meta_path = find_metadata_file(input_root)
        records, region_by_row, img_key_by_row, meta_summary, meta_info = \
            load_metadata(meta_path, embed)
        label_full = {}
        label_panel = {}
        for r in records:
            p = str(r["patient_id"])
            lab = int(r["label"])
            label_full[p] = max(label_full.get(p, 0), lab)
            if int(r["biopsied"]) == 1:
                label_panel[p] = max(label_panel.get(p, 0), lab)
        n_disagree = int(sum(1 for p in label_panel
                             if label_panel[p] != label_full[p]))
        cohort = {
            "n_images": int(len(records)),
            "n_patients": int(len(label_full)),
            "n_positive_patients": int(sum(label_full.values())),
            "n_negative_patients": int(len(label_full) - sum(label_full.values())),
            "n_biopsied_images": int(sum(int(r["biopsied"]) for r in records)),
            "n_biopsied_patients": int(len(label_panel)),
            "n_biopsied_positive_patients": int(sum(label_panel.values())),
            "n_biopsied_negative_patients": int(
                len(label_panel) - sum(label_panel.values())),
            "n_removed_negative_patients": int(
                (len(label_full) - sum(label_full.values()))
                - (len(label_panel) - sum(label_panel.values()))),
            "n_label_disagreements_biopsied_vs_all": n_disagree,
            "class_counts": dict(meta_summary.get("class_counts", {})),
        }
        if enforce_counts:
            want = {"n_images": 2298, "n_patients": 1373,
                    "n_positive_patients": 643, "n_negative_patients": 730,
                    "n_biopsied_images": 1342, "n_biopsied_patients": 783,
                    "n_biopsied_positive_patients": 643,
                    "n_biopsied_negative_patients": 140,
                    "n_removed_negative_patients": 590,
                    "n_label_disagreements_biopsied_vs_all": 0}
            bad = [k for k, v in want.items() if cohort.get(k) != v]
            if bad:
                raise E.EvalError("cohort_counts_mismatch", {"failures": bad})

        features = {}
        feature_info = {}
        for bb in A.REFERENCE_BACKBONES:
            X, finfo = load_features_for_backbone(
                input_root, bb, embed["feature_pins"][bb])
            features[bb] = X
            feature_info[bb] = finfo
            emit("features_loaded", backbone=bb, sha256=finfo["sha256"],
                 bytes=finfo["bytes"])

        fix1_scores = load_fix1_score_files(input_root, embed)
        emit("fix1_scores_loaded", n_files=len(fix1_scores))

        mirror_dir = meta_path.parent
        sizes_by_key, size_info = read_sizes_for_negative_rows(
            records, img_key_by_row, mirror_dir)
        emit("image_headers_read", images_opened=size_info["images_opened"],
             image_header_bytes_read=size_info["image_header_bytes_read"])

        # ---- ITEM 1: C-on-all ----
        item1 = {}
        for bb in A.REFERENCE_BACKBONES:
            for pooling in A.POOLINGS:
                key = "%s__%s" % (bb, pooling)
                per_partition = {}
                config_checks = {}
                score_files = {}
                for salt in A.P0_SALTS:
                    if time.time() > deadline_ts:
                        raise E.EvalError("wall_clock_deadline", {
                            "stage": "item1", "key": key, "salt": salt})
                    cid = "%s__%s__%s" % (bb, salt, pooling)
                    emit("item1_config_start", config_id=cid)
                    tcfg = time.time()
                    r = A.run_c_config(
                        features[bb], records, salt=salt, pooling=pooling,
                        backbone=bb, expected_dim=A.BACKBONE_DIM[bb],
                        workers=workers, deadline_ts=deadline_ts,
                        enforce_pins=enforce_counts,
                        progress=lambda ev, _cid=cid, **kw: emit(
                            "progress", config_id=_cid, phase=str(ev), **kw))
                    exp = embed["expected"]["configs"][cid]
                    f1 = fix1_scores[cid]["arms"]
                    f1_c_pids = [str(p) for p in f1["C"][0]]
                    lambda_match = (
                        [float(e["lambda"]) for e in r["lambda_by_fold"]]
                        == [float(x) for x in exp["lambda_C"]])
                    ours_labels = r["labels_C"]
                    # align labels for cbiop via pid map (already same set)
                    check = make_c_config_check(
                        our_pids=r["pids_C"], our_scores=r["scores_C"],
                        our_labels=ours_labels, fix1_c_pids=f1_c_pids,
                        fix1_c_scores=f1["C"][1],
                        label_panel_map=label_panel,
                        expected_config=exp, lambda_match=lambda_match)
                    if not check["pass_within_1e_9"]:
                        raise E.EvalError("armC_auroc_check_failed", {
                            "config_id": cid,
                            "abs_diff": check["armC_auroc_abs_diff"]})
                    if not lambda_match:
                        raise E.EvalError("lambda_C_mismatch_fix1",
                                          {"config_id": cid})
                    info_call = write_call_scores_gz(
                        scores_dir / ("call__%s__%s__%s.csv.gz" % (bb, salt, pooling)),
                        r["pids_C_all"], r["scores_C_all"], arm="C_all",
                        partition=salt, pooling=pooling, backbone=bb)
                    info_cb = write_call_scores_gz(
                        scores_dir / ("cbiop__%s__%s__%s.csv.gz" % (bb, salt, pooling)),
                        r["pids_C"], r["scores_C"], arm="C_biopsied",
                        partition=salt, pooling=pooling, backbone=bb)
                    score_files[cid] = {"call": info_call, "cbiop": info_cb}
                    pids_a = [str(p) for p in f1["A"][0]]
                    pids_ar = [str(p) for p in f1["A_restricted"][0]]
                    if list(r["pids_C_all"]) != pids_a:
                        raise E.EvalError("c_all_pids_not_fix1_A_order",
                                          {"config_id": cid})
                    if list(r["pids_C"]) != pids_ar:
                        raise E.EvalError("c_biop_pids_not_fix1_AR_order",
                                          {"config_id": cid})
                    per_partition[salt] = {
                        "pids_full": [str(p) for p in r["pids_C_all"]],
                        "labels_full": [int(x) for x in r["labels_C_all"]],
                        "scores_A_full": [float(x) for x in f1["A"][1]],
                        "scores_C_all": [float(x) for x in r["scores_C_all"]],
                        "pids_panel": [str(p) for p in r["pids_C"]],
                        "labels_panel": [int(x) for x in r["labels_C"]],
                        "scores_A_ar": [float(x) for x in f1["A_restricted"][1]],
                        "scores_C_biop": [float(x) for x in r["scores_C"]],
                        "mechanism": r["mechanism"],
                    }
                    config_checks[salt] = check
                    emit("item1_config_done", config_id=cid,
                         elapsed_s=round(time.time() - tcfg, 2),
                         auroc_C_all=float(r["auroc_C_all"]),
                         auroc_C_biopsied=float(r["auroc_C_biop"]),
                         delta_select_C=float(r["delta_select_C"]),
                         armC_auroc_abs_diff=float(check["armC_auroc_abs_diff"]))
                sec = build_c_section_input(
                    per_partition, backbone=bb, pooling=pooling, embed=embed,
                    n_boot=n_boot, seed=seed, alpha=alpha,
                    enforce_counts=enforce_counts)
                sec["config_checks"] = config_checks
                sec["score_files"] = score_files
                item1[key] = sec
                emit("item1_done", key=key,
                     point_delta_select_C=float(
                         sec["estimands"]["delta_select_C"]["point"]),
                     ci_delta_select_C=sec["estimands"]["delta_select_C"]["ci"])

        # ---- ITEM 2: pathway probe among negatives ----
        probe = A.build_probe_features(
            records=records, region_by_row=region_by_row,
            img_key_by_row=img_key_by_row, X_dinov2=features["dinov2ref"],
            sizes_by_key=sizes_by_key, enforce_counts=enforce_counts)
        diag = build_probe_diagnostics_and_hashes(probe)
        per_partition_oof = {}
        probe_score_files = {}
        for salt in A.P0_SALTS:
            if time.time() > deadline_ts:
                raise E.EvalError("wall_clock_deadline", {"stage": "item2",
                                                         "salt": salt})
            emit("item2_config_start", salt=salt)
            tcfg = time.time()
            out = A.run_probe_partition(
                probe["features"], probe["y"], probe["pids"], salt,
                workers=workers, deadline_ts=deadline_ts,
                progress=lambda ev, _salt=salt, **kw: emit(
                    "progress", salt=_salt, phase=str(ev), **kw))
            salt_oof = {}
            for name in A.PROBE_FEATURE_KEYS:
                path = scores_dir / ("probe__%s__%s.csv.gz" % (name, salt))
                info = write_probe_scores_gz(
                    path, probe["pids"], out[name]["oof_prob"],
                    featureset=name, partition=salt)
                probe_score_files["%s__%s" % (name, salt)] = info
                salt_oof[name] = [float(x) for x in out[name]["oof_prob"]]
            per_partition_oof[salt] = salt_oof
            emit("item2_config_done", salt=salt,
                 elapsed_s=round(time.time() - tcfg, 2),
                 aurocs={n: float(out[n]["auroc"]) for n in A.PROBE_FEATURE_KEYS})
        sec2 = A.assemble_probe(
            per_partition_oof, y=probe["y"], pids=probe["pids"],
            n_boot=n_boot, seed=seed, alpha=alpha)
        sec2["diagnostics"] = diag
        sec2["score_files"] = probe_score_files
        sec2["fitzpatrick_used"] = False
        sec2["fitzpatrick_missingness"] = \
            embed["expected"]["fitzpatrick_missingness"]
        item2 = sec2
        emit("item2_done", points={n: sec2["feature_sets"][n]["point"]
                                   for n in A.PROBE_FEATURE_KEYS})

        # ---- ITEM 3: fixed-threshold operating point ----
        item3 = {}
        for bb in A.REFERENCE_BACKBONES:
            for pooling in A.POOLINGS:
                key = "%s__%s" % (bb, pooling)
                per_part = {}
                op_checks = {}
                for salt in A.P0_SALTS:
                    if time.time() > deadline_ts:
                        raise E.EvalError("wall_clock_deadline", {
                            "stage": "item3", "key": key, "salt": salt})
                    cid = "%s__%s__%s" % (bb, salt, pooling)
                    exp = embed["expected"]["configs"][cid]
                    f1 = fix1_scores[cid]["arms"]
                    pids_a = [str(p) for p in f1["A"][0]]
                    pids_ar = [str(p) for p in f1["A_restricted"][0]]
                    labels_a = np.array([int(label_full[p]) for p in pids_a],
                                        dtype=np.int64)
                    labels_ar = np.array([int(label_panel[p]) for p in pids_ar],
                                         dtype=np.int64)
                    th_a = {int(k): float(v)
                            for k, v in exp["thresholds_A"].items()}
                    th_ar = {int(k): float(v)
                             for k, v in exp["thresholds_AR"].items()}
                    res = A.fixed_threshold_operating(
                        labels_A=labels_a,
                        scores_A=np.asarray(f1["A"][1], dtype=np.float64),
                        pids_A=pids_a, labels_panel=labels_ar,
                        scores_AR=np.asarray(f1["A_restricted"][1], dtype=np.float64),
                        pids_panel=pids_ar, thresholds_A_by_fold=th_a,
                        thresholds_AR_by_fold=th_ar, salt=salt)
                    chk = make_operating_check(res, exp)
                    if not chk["pass_within_1e_12"]:
                        raise E.EvalError("item3_fix1_config_check_failed", {
                            "config_id": cid, "check": chk})
                    if not res["identities"][
                            "A_restricted_sensitivity_equals_A_sensitivity"]:
                        raise E.EvalError("item3_sensitivity_identity_failed",
                                          {"config_id": cid})
                    if not res["identities"][
                            "retained_negatives_specificity_equals_A_restricted_specificity"]:
                        raise E.EvalError("item3_specificity_identity_failed",
                                          {"config_id": cid})
                    per_part[salt] = res
                    op_checks[salt] = chk
                item3[key] = build_operating_section(
                    per_part, op_checks, backbone=bb, pooling=pooling)
                emit("item3_done", key=key)
        emit("items_computed")

        # ---- write result JSON ----
        sources = {
            "metadata": {
                "dataset": "p0author/wed4-b3-pad20-mirror",
                "file": "metadata.csv", "bytes": meta_info["bytes"],
                "sha256": meta_info["sha256"]},
            "features": {bb: {
                "dataset": embed["feature_pins"][bb]["dataset"],
                "file": embed["feature_pins"][bb]["file"],
                "bytes": feature_info[bb]["bytes"],
                "sha256": feature_info[bb]["sha256"]}
                for bb in A.REFERENCE_BACKBONES},
            "fix1_score_files": {cid: {
                "dataset": "p0author/p0-fix1-scores",
                "remote_name": embed["expected"]["score_files"][cid]["remote_name"],
                "bytes": fix1_scores[cid]["bytes"],
                "sha256": fix1_scores[cid]["sha256"]}
                for cid in sorted(fix1_scores)},
            "fix1_config_aggregates": {cid: {
                "source_file": embed["expected"]["configs"][cid]["source_file"],
                "source_sha256": embed["expected"]["configs"][cid]["source_sha256"]}
                for cid in sorted(embed["expected"]["configs"])},
            "fix1_protocol_bootstrap_aggregates": {
                k: {"source_file": v["source_file"],
                    "source_sha256": v["source_sha256"]}
                for k, v in embed["expected"]["protocol_bootstrap"].items()},
            "fix1_t8_fitzpatrick_missingness": {
                "source_file": embed["expected"]["fitzpatrick_missingness"]["source_file"],
                "source_sha256": embed["expected"]["fitzpatrick_missingness"]["source_sha256"]},
            "fix5a_score_files": {},
        }
        for key in sorted(item1):
            for cid in sorted(item1[key]["score_files"]):
                sf = item1[key]["score_files"][cid]
                sources["fix5a_score_files"][
                    "scores/call__%s.csv.gz" % cid] = {
                        "bytes": int(sf["call"]["bytes"]),
                        "sha256": sf["call"]["sha256"]}
                sources["fix5a_score_files"][
                    "scores/cbiop__%s.csv.gz" % cid] = {
                        "bytes": int(sf["cbiop"]["bytes"]),
                        "sha256": sf["cbiop"]["sha256"]}
        for key in sorted(item2["score_files"]):
            sf = item2["score_files"][key]
            name, salt = key.split("__", 1)
            sources["fix5a_score_files"][
                "scores/probe__%s__%s.csv.gz" % (name, salt)] = {
                    "bytes": int(sf["bytes"]), "sha256": sf["sha256"]}
        results = {
            "header": HEADER,
            "banner": BANNER,
            "stamp": STAMP,
            "task": task_id,
            "created_utc": _utc(),
            "protocol_sha256": embed.get("protocol_sha256"),
            "freeze_sha256": embed.get("freeze_sha256"),
            "freeze_gate": gate,
            "cohort": cohort,
            "item1_c_on_all": item1,
            "item2_pathway_probe": item2,
            "item3_fixed_threshold_operating": item3,
            "source_files": sources,
            "method": {
                "post_protocol_header": HEADER,
                "item1": ("Arm C trained exactly as fix1 (biopsied training-fold "
                          "images only, same lambda grid and inner patient-grouped CV), "
                          "then the fitted fold models score ALL images of ALL "
                          "test-fold patients; C-all patient scores pool all images "
                          "of every patient (max/mean); C-biopsied is fix1 Arm C "
                          "(biopsied images of the 783 biopsied patients)."),
                "item2": ("Patient-level pathway probe among the 730 negative "
                          "patients: target biopsied (1, n=140) vs not biopsied (0, "
                          "n=590); feature sets (a)-(d); same L2 logistic head, "
                          "lambda grid and inner-CV lambda selection as fix1; "
                          "outer folds = int(sha256(salt+'|'+patient_id),16)%5 "
                          "for p0-split-01..10; Fitzpatrick NOT used."),
                "item3": ("Fixed-threshold operating point: fix1 per-fold "
                          "thresholds (90th percentile rule) and fix1 label-free "
                          "per-patient score files; A-restricted evaluated at Arm A's "
                          "per-fold thresholds; retained-negative specificity at "
                          "Arm A's thresholds."),
                "stats": ("protocol bootstrap: seed 20261220, 5,000 draws, one "
                          "patient resample per draw over the sorted patient ids, "
                          "shared across p0-split-01..10, per-draw mean over "
                          "partitions, 95% percentile interval; pathway-probe "
                          "bootstrap over the 730 negative patients with the same "
                          "seed/draw count/scheme."),
            },
            "aggregate_only_assertion": "passed",
        }
        problems = E.assert_aggregate_only(results)
        if problems:
            raise E.EvalError("results_not_aggregate_only",
                              {"problems": problems[:5]})
        res_sha = A.write_json_atomic(out_dir / "fix5a_results.json", results)
        emit("results_written", sha256=res_sha)

        # ---- full-precision verification from written score files/inputs ----
        stored = json.loads((out_dir / "fix5a_results.json").read_text(
            encoding="utf-8"))
        recomp, refit_diff, probe_rebuilt, diag_rebuilt = \
            verify_sections_from_sources(
                embed=embed, out_dir=out_dir, fix1_scores=fix1_scores,
                label_full=label_full, label_panel=label_panel,
                records=records, region_by_row=region_by_row,
                img_key_by_row=img_key_by_row, features=features,
                sizes_by_key=sizes_by_key, probe=probe, n_boot=n_boot,
                seed=seed, alpha=alpha, workers=workers,
                deadline_ts=deadline_ts)
        ver_acc = {}
        for sec in ("item1_c_on_all", "item2_pathway_probe",
                    "item3_fixed_threshold_operating"):
            acc = A.compare_numeric_leaves(stored[sec], recomp[sec])
            ver_acc[sec] = {"ok": len(acc["mismatches"]) == 0,
                            "n_numbers_checked": acc["n_numbers_checked"],
                            "n_mismatches": len(acc["mismatches"]),
                            "mismatches": acc["mismatches"][:20]}
        # cohort numbers recomputed from metadata summary
        cohort_recomp = {
            "n_images": int(meta_summary["n_images"]),
            "n_patients": int(meta_summary["n_patients"]),
            "n_positive_patients": int(meta_summary["n_positive_patients"]),
            "n_negative_patients": int(meta_summary["n_negative_patients"]),
            "n_biopsied_images": int(meta_summary["n_biopsied_images"]),
            "n_biopsied_patients": int(len(label_panel)),
            "n_biopsied_positive_patients": int(sum(label_panel.values())),
            "n_biopsied_negative_patients": int(
                len(label_panel) - sum(label_panel.values())),
            "n_removed_negative_patients": int(
                int(meta_summary["n_negative_patients"])
                - (len(label_panel) - sum(label_panel.values()))),
            "n_label_disagreements_biopsied_vs_all": int(sum(
                1 for p in label_panel if label_panel[p] != label_full[p])),
            "class_counts": dict(meta_summary.get("class_counts", {})),
        }
        acc_cohort = A.compare_numeric_leaves(stored["cohort"], cohort_recomp)
        ver_acc["cohort"] = {"ok": len(acc_cohort["mismatches"]) == 0,
                             "n_numbers_checked": acc_cohort["n_numbers_checked"],
                             "n_mismatches": len(acc_cohort["mismatches"]),
                             "mismatches": acc_cohort["mismatches"][:20]}
        # mandatory check booleans/numbers
        all_c_checks = [stored["item1_c_on_all"][k]["config_checks"]
                        for k in stored["item1_c_on_all"]]
        max_c_diff = max(float(c[s]["armC_auroc_abs_diff"])
                         for c in all_c_checks for s in c)
        all_c_pass = all(bool(c[s]["pass_within_1e_9"])
                         for c in all_c_checks for s in c)
        all_lam = all(bool(c[s]["lambda_C_matches_fix1"])
                      for c in all_c_checks for s in c)
        all_op_pass = all(
            bool(stored["item3_fixed_threshold_operating"][k]
                 ["per_partition_checks"][s]["pass_within_1e_12"])
            for k in stored["item3_fixed_threshold_operating"]
            for s in stored["item3_fixed_threshold_operating"][k]["per_partition_checks"])
        all_dsA_pass = all(
            bool(stored["item1_c_on_all"][k]["checks"]
                 ["delta_select_A_vs_fix1_protocol_bootstrap"]["pass_1e_9"])
            for k in stored["item1_c_on_all"])
        probe_feat_sha_match = (
            stored["item2_pathway_probe"]["diagnostics"]["feature_matrix_sha256"]
            == diag_rebuilt["feature_matrix_sha256"])
        mandatory = {
            "armC_auroc_check_max_abs_diff": float(max_c_diff),
            "armC_auroc_check_all_pass_1e_9": bool(all_c_pass),
            "lambda_C_all_match_fix1": bool(all_lam),
            "item3_fix1_config_values_all_pass_1e_12": bool(all_op_pass),
            "delta_select_A_bootstrap_all_match_fix1": bool(all_dsA_pass),
            "probe_feature_matrix_sha256_match": bool(probe_feat_sha_match),
            "probe_oof_refit_max_abs_diff": float(refit_diff),
            "probe_oof_refit_exact": bool(refit_diff == 0.0),
            "all_numeric_checks_equal_full_precision": bool(
                all(v["ok"] for v in ver_acc.values())),
        }
        mandatory["all_mandatory_checks_pass"] = bool(
            all(mandatory[k] for k in (
                "armC_auroc_check_all_pass_1e_9", "lambda_C_all_match_fix1",
                "item3_fix1_config_values_all_pass_1e_12",
                "delta_select_A_bootstrap_all_match_fix1",
                "probe_feature_matrix_sha256_match", "probe_oof_refit_exact",
                "all_numeric_checks_equal_full_precision")))
        verify_doc = {
            "header": HEADER,
            "banner": BANNER,
            "stamp": STAMP,
            "task": task_id,
            "created_utc": _utc(),
            "method": ("every numeric leaf of fix5a_results.json (items 1-3 "
                       "and cohort) recomputed from the written label-free score "
                       "files / fix1 score files / inputs / metadata on the VM "
                       "and required to be identical (full precision, exact ==); "
                       "probe OOF refit from rebuilt features compared to the "
                       "written probe score files"),
            "full_precision_all_equal": bool(
                all(v["ok"] for v in ver_acc.values())),
            "n_numbers_checked": int(sum(v["n_numbers_checked"]
                                         for v in ver_acc.values())),
            "n_mismatches": int(sum(v["n_mismatches"]
                                    for v in ver_acc.values())),
            "sections": ver_acc,
            "mandatory_checks": mandatory,
        }
        ver_sha = A.write_json_atomic(out_dir / "fix5a_verify.json", verify_doc)
        problems_v = E.assert_aggregate_only(verify_doc)
        if problems_v:
            raise E.EvalError("verify_not_aggregate_only",
                              {"problems": problems_v[:5]})
        emit("verify_written", sha256=ver_sha,
             full_precision_all_equal=verify_doc["full_precision_all_equal"],
             all_mandatory_checks_pass=mandatory["all_mandatory_checks_pass"])

        # ---- manifest (lists every output file with bytes+sha256) ----
        files = {}
        for name in ("fix5a_results.json", "fix5a_verify.json",
                     "fix5a_events.jsonl"):
            p = out_dir / name
            files[name] = {"bytes": int(p.stat().st_size),
                           "sha256": E.sha256_file(p)}
        for p in sorted(scores_dir.glob("*.csv.gz")):
            rel = "scores/" + p.name
            files[rel] = {"bytes": int(p.stat().st_size),
                          "sha256": E.sha256_file(p)}
        elapsed = round(float(time.time() - t0), 2)
        manifest = {
            "header": HEADER,
            "banner": BANNER,
            "stamp": STAMP,
            "task": task_id,
            "created_utc": _utc(),
            "kernel_slug": embed.get("kernel_slug"),
            "kernel_version": None,
            "protocol_sha256": embed.get("protocol_sha256"),
            "freeze_sha256": embed.get("freeze_sha256"),
            "freeze_gate": gate,
            "metadata": meta_info,
            "image_size_header_reads": size_info,
            "features": feature_info,
            "fix1_score_files": {
                cid: {"sha256": fix1_scores[cid]["sha256"],
                      "bytes": fix1_scores[cid]["bytes"]}
                for cid in sorted(fix1_scores)},
            "results_file": "fix5a_results.json",
            "results_sha256": res_sha,
            "results_bytes": int((out_dir / "fix5a_results.json").stat().st_size),
            "verify_file": "fix5a_verify.json",
            "verify_sha256": ver_sha,
            "verify_bytes": int((out_dir / "fix5a_verify.json").stat().st_size),
            "files": files,
            "n_boot": n_boot,
            "seed": seed,
            "alpha": alpha,
            "wall_cap_s": wall_cap_s,
            "wall_over_cap": bool(elapsed > wall_cap_s),
            "elapsed_s": elapsed,
            "synthetic": synthetic,
            "enforce_pins": bool(embed.get("enforce_pins", True)),
            "versions": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "scipy": __import__("scipy").__version__,
                "sklearn": __import__("sklearn").__version__,
            },
            "aggregate_only_assertion": "passed",
        }
        problems_m = E.assert_aggregate_only(manifest)
        if problems_m:
            raise E.EvalError("manifest_not_aggregate_only",
                              {"problems": problems_m[:5]})
        A.write_json_atomic(out_dir / "fix5a_manifest.json", manifest)
        print(json.dumps({"task": task_id, "status": "OK",
                          "elapsed_s": elapsed, "wall_over_cap": bool(elapsed > wall_cap_s),
                          "full_precision_all_equal": verify_doc["full_precision_all_equal"],
                          "all_mandatory_checks_pass": mandatory["all_mandatory_checks_pass"]},
                         sort_keys=True), flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001
        err = {
            "header": HEADER,
            "banner": BANNER,
            "stamp": STAMP,
            "task": task_id,
            "status": "ERROR",
            "error": {"type": type(exc).__name__,
                      "code": getattr(exc, "code", None),
                      "message": _redact(str(exc))[:400]},
            "elapsed_s": round(float(time.time() - t0), 2),
            "synthetic": synthetic,
        }
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            A.write_json_atomic(out_dir / "fix5a_error.json", err)
        except OSError:
            pass
        print(json.dumps({"task": task_id, "status": "ERROR",
                          "code": getattr(exc, "code", None),
                          "message": _redact(str(exc))[:300]}, sort_keys=True),
              flush=True)
        return 1
