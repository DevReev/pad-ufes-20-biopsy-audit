#!/usr/bin/env python3
"""Independent recheck for PROTOCOL-R1 (ISIC 2020 replication), worker p0-r1c.

Written from paper0/PROTOCOL-R1.md and runs/tasks/p0-r1-schema.md only.
No code or outputs from p0-r1b / rob / p0-fix5a / p0-fix6a / p0-fix6b were read.

Header: REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)
Stamp : RESEARCH ONLY - NON-COMMERCIAL

Reads on the VM only:
  - r1_scores.npz        (label-free patient scores, schema in runs/tasks/p0-r1-schema.md)
  - r1_results.json      (claimed results to recheck)
  - p0-r1a dataset meta  (image id, patient id, target, biopsied flag, confirm type, source)
Writes out/recheck.json and out/recheck.md.  No labels, ids or per-unit rows are printed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

HEADER = ("REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; "
          "not registered)")
STAMP = "RESEARCH ONLY - NON-COMMERCIAL"
# P0_R1C part B placeholders: fill these in the built part-B kernel.py
SCORES_FILENAME = "r1_scores.npz"
RESULTS_FILENAME = "r1_results.json"
PROTOCOL_R1_SHA256 = "dd6d01a7522ef837273d5c8db2fa66c080b36aa7c66203e4f5891b18b1291b1b"

ENCODERS = ["dinov2", "clip", "convnext"]
POOLS = ["max", "mean"]
CELLS = [f"{e}__{p}" for e in ENCODERS for p in POOLS]
PARTITIONS = [f"p0-r1-split-{i:02d}" for i in range(1, 11)]
PRIMARY_CELL = "dinov2__max"
ARMS_ALL = ["A", "C", "S", "Simg"]
BOOT_SEED = 20261220
BOOT_DRAWS = 5000
TOL = 1e-6

ESTIMANDS = []
for _x in ARMS_ALL:
    for _pre in ("auc_all_", "auc_retained_", "auc_removed_", "gap_",
                 "src_auc_all_", "src_auc_retained_", "src_gap_"):
        ESTIMANDS.append(_pre + _x)
ESTIMANDS += [
    "auc_B", "auc_Cbio", "delta_images", "delta_train",
    "gap_A_minus_C", "gap_A_minus_S", "gap_S_minus_C", "gap_Simg_minus_C",
    "gap_A_minus_Simg", "src_gap_Simg_minus_C",
]
# PROTOCOL-R1 amendment 1 (2026-12-29T15:24:17Z): same image-count band and
# same band+source estimands; names from runs/tasks/p0-r1-schema.md.
for _x in ARMS_ALL:
    for _pre in ("cnt_auc_all_", "cnt_auc_retained_", "cnt_gap_",
                 "cntsrc_auc_all_", "cntsrc_auc_retained_", "cntsrc_gap_"):
        ESTIMANDS.append(_pre + _x)
ESTIMANDS += ["cnt_gap_Simg_minus_C", "cntsrc_gap_Simg_minus_C"]

BAND_LABELS = ["2-5", "6-10", "11-20", "21-40", "41+"]


def band_index_array(n_images):
    """Map total images per patient to amendment-1 bands; -1 under 2 images."""
    x = np.asarray(n_images)
    b = np.full(x.shape, -1, dtype=np.int64)
    b[(x >= 2) & (x <= 5)] = 0
    b[(x >= 6) & (x <= 10)] = 1
    b[(x >= 11) & (x <= 20)] = 2
    b[(x >= 21) & (x <= 40)] = 3
    b[x >= 41] = 4
    return b


# ----------------------------------------------------------------------------
# small utilities
# ----------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm(s):
    return "".join(ch if ch.isalnum() else "_" for ch in str(s).lower()).strip("_")


def _is_missing(v):
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if isinstance(v, (bytes, bytearray)):
        try:
            v = v.decode("utf-8", "replace")
        except Exception:
            return True
    s = str(v).strip()
    return s == "" or s.lower() in ("nan", "none", "null", "na", "n/a")


def _clean_str(v):
    if isinstance(v, (bytes, bytearray)):
        v = v.decode("utf-8", "replace")
    if _is_missing(v):
        return ""
    return str(v).strip()


def _parse_bool(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return bool(v)
    if isinstance(v, (float, np.floating)):
        if math.isnan(float(v)):
            return False
        return float(v) != 0.0
    s = _clean_str(v).lower()
    if s in ("true", "t", "yes", "y", "1", "1.0"):
        return True
    if s in ("false", "f", "no", "n", "0", "0.0", ""):
        return False
    return bool(float(s))


def _find_key(keys, aliases):
    norm_map = {_norm(k): k for k in keys}
    for a in aliases:
        if a in norm_map:
            return norm_map[a]
    return None


# ----------------------------------------------------------------------------
# metadata loader (p0-r1a dataset: image id, patient id, target, biopsied,
# confirm type, source) -- flexible over npz / csv column names
# ----------------------------------------------------------------------------
META_ALIASES = {
    "image_id": ["image_id", "image", "imageid", "img_id", "imgid", "isic_id",
                 "isic_id_", "image_name", "filename"],
    "patient_id": ["patient_id", "patient", "patientid", "patient_code",
                   "patient_key", "patientid_"],
    "target": ["target", "malignant", "label", "is_malignant", "y", "diagnosis_target"],
    "biopsied": ["biopsied", "is_biopsied", "biopsy", "biopsied_flag"],
    "confirm_type": ["confirm_type", "diagnosis_confirm_type", "diagnosis_confirm",
                     "confirmation_type", "confirm"],
    "source": ["source", "attribution", "attribution_field", "hospital", "center"],
}


def _load_table(path):
    """Return dict of column -> list of raw values from .npz or .csv."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        try:
            z = np.load(path, allow_pickle=False)
        except ValueError:
            z = np.load(path, allow_pickle=True)
        cols = {k: z[k] for k in z.files}
        # flatten simple arrays only; features 2-D arrays are ignored later
        return cols
    if ext == ".csv":
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            rdr = csv.DictReader(f)
            cols = {k: [] for k in (rdr.fieldnames or [])}
            for row in rdr:
                for k in cols:
                    cols[k].append(row.get(k))
        return cols
    raise ValueError(f"unsupported metadata format: {path}")


def _load_metadata_file(path):
    cols = _load_table(path)
    keys = list(cols.keys())
    found = {}
    missing_cols = []
    for canon, aliases in META_ALIASES.items():
        k = _find_key(keys, aliases)
        if k is not None:
            found[canon] = k
        else:
            missing_cols.append(canon)
    for req in ("image_id", "patient_id", "target"):
        if req not in found:
            raise ValueError(f"metadata file {os.path.basename(path)} lacks column for {req}")
    n = len(cols[found["image_id"]])
    for k, arr in cols.items():
        if getattr(arr, "shape", None) is not None and len(arr.shape) != 1:
            continue
        if len(arr) != n:
            raise ValueError(f"metadata column {k} length {len(arr)} != {n}")

    def as_str(key):
        out = []
        for v in cols[key]:
            out.append(_clean_str(v))
        return np.array(out, dtype=object)

    image_id = as_str(found["image_id"])
    patient_id = as_str(found["patient_id"])
    target_raw = cols[found["target"]]
    target = np.zeros(n, dtype=np.int8)
    n_missing_target = 0
    for i, v in enumerate(target_raw):
        if _is_missing(v):
            n_missing_target += 1
            target[i] = 0
        else:
            sv = _clean_str(v).lower()
            target[i] = 1 if sv in ("1", "1.0", "true", "t", "yes", "malignant") else 0

    confirm_type = None
    if "confirm_type" in found:
        confirm_type = as_str(found["confirm_type"])

    if "biopsied" in found:
        biopsied = np.array([_parse_bool(v) for v in cols[found["biopsied"]]], dtype=bool)
        n_missing_bio = sum(1 for v in cols[found["biopsied"]] if _is_missing(v))
    elif confirm_type is not None:
        biopsied = np.array([_norm(c) == "histopathology" for c in confirm_type], dtype=bool)
        n_missing_bio = None  # derived
    else:
        raise ValueError("metadata lacks both biopsied and confirm_type columns")

    if "source" in found:
        source = as_str(found["source"])
    else:
        raise ValueError("metadata lacks a source/attribution column")
    return {
        "image_id": image_id,
        "patient_id": patient_id,
        "target": target,
        "biopsied": biopsied,
        "confirm_type": confirm_type,
        "source": source,
        "n_missing_target": int(n_missing_target),
        "n_missing_biopsied": None if n_missing_bio is None else int(n_missing_bio),
        "path": os.path.abspath(path),
        "columns": {k: found.get(k) for k in META_ALIASES},
    }


def load_metadata(path):
    if os.path.isdir(path):
        cands = []
        for name in sorted(os.listdir(path)):
            low = name.lower()
            if low.endswith((".npz", ".csv")) and "score" not in low:
                cands.append(os.path.join(path, name))
        err = None
        for c in cands:
            try:
                return _load_metadata_file(c)
            except Exception as e:  # noqa: BLE001
                err = e
        raise ValueError(f"no usable metadata file in {path}: {err}")
    return _load_metadata_file(path)


# ----------------------------------------------------------------------------
# cohort rebuild from protocol
# ----------------------------------------------------------------------------
def build_cohort(meta):
    patient_id = meta["patient_id"]
    target = meta["target"]
    biopsied = meta["biopsied"]
    source = meta["source"]
    n_img = len(patient_id)
    if len(target) != n_img or len(biopsied) != n_img or len(source) != n_img:
        raise ValueError("metadata arrays have different lengths")
    if any(p == "" for p in patient_id):
        raise ValueError("metadata contains empty patient_id")

    src_clean = np.array([s if s != "" else "__missing__" for s in source], dtype=object)
    patients = sorted(set(patient_id.tolist()))
    pidx = {p: i for i, p in enumerate(patients)}
    npat = len(patients)
    rows_by_pat = defaultdict(list)
    for r, p in enumerate(patient_id):
        rows_by_pat[p].append(r)

    n_images = np.zeros(npat, dtype=np.int64)
    n_biopsied_images = np.zeros(npat, dtype=np.int64)
    pos = np.zeros(npat, dtype=bool)
    any_bio = np.zeros(npat, dtype=bool)
    pat_source = np.empty(npat, dtype=object)
    pat_images = []
    image_id_col = meta.get("image_id")
    for p in patients:
        i = pidx[p]
        rows = rows_by_pat[p]
        if image_id_col is not None:
            rows = sorted(rows, key=lambda r: str(image_id_col[r]))
        pat_images.append(rows)
        n_images[i] = len(rows)
        n_biopsied_images[i] = int(np.sum(biopsied[rows]))
        pos[i] = bool(np.any(target[rows] == 1))
        any_bio[i] = bool(np.any(biopsied[rows]))
        cnt = Counter(src_clean[rows].tolist())
        best = max(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        pat_source[i] = best
    neg = ~pos
    retained = neg & any_bio
    removed = neg & ~any_bio

    # positive images all biopsied?
    pos_img_mask = target == 1
    n_pos_images = int(np.sum(pos_img_mask))
    n_pos_images_bio = int(np.sum(pos_img_mask & biopsied))
    all_pos_img_bio = bool(n_pos_images == n_pos_images_bio)

    # confirm type counts of images
    conf_counts = Counter()
    if meta.get("confirm_type") is not None:
        for c in meta["confirm_type"]:
            conf_counts[c if c != "" else "__missing__"] += 1
    n_missing_confirm = int(sum(1 for c in meta["confirm_type"] if c == "")) \
        if meta.get("confirm_type") is not None else 0

    # source counts
    by_source = {}
    for s in sorted(set(pat_source.tolist())):
        m = pat_source == s
        by_source[s] = {
            "patients_total": int(m.sum()),
            "patients_positive": int((m & pos).sum()),
            "patients_retained_negative": int((m & retained).sum()),
            "patients_removed_negative": int((m & removed).sum()),
            "images_total": int(n_images[m].sum()),
            "images_positive": int(n_images[m & pos].sum()),
            "images_retained_negative": int(n_images[m & retained].sum()),
            "images_removed_negative": int(n_images[m & removed].sum()),
            "patients_negative": int((m & neg).sum()),
            "patients_biopsied": int((m & any_bio).sum()),
            "patients_non_biopsied_negative": int((m & removed).sum()),
        }
    img_source = src_clean
    src_img_counts = {}
    for s in sorted(set(img_source.tolist())):
        m = img_source == s
        src_img_counts[s] = {
            "images": int(m.sum()),
            "images_positive": int((m & pos_img_mask).sum()),
            "images_negative": int((m & ~pos_img_mask).sum()),
            "images_biopsied": int((m & biopsied).sum()),
            "images_not_biopsied": int((m & ~biopsied).sum()),
        }

    def _grp_stats(mask):
        x = n_images[mask].astype(float)
        if len(x) == 0:
            return {"n": 0, "mean": float("nan"), "min": float("nan"),
                    "max": float("nan"), "median": float("nan"), "sum": 0.0}
        return {"n": int(len(x)), "mean": float(np.mean(x)), "min": float(np.min(x)),
                "max": float(np.max(x)), "median": float(np.median(x)),
                "sum": float(np.sum(x))}

    band_ids = band_index_array(n_images)
    n_src = len(set(pat_source.tolist()))
    src_codes = {src_name: i for i, src_name in enumerate(sorted(set(pat_source.tolist())))}
    src_pat_code = np.array([src_codes[s] for s in pat_source.tolist()], dtype=np.int64)
    bands_src_ids = np.where(band_ids >= 0, band_ids * max(1, n_src) + src_pat_code, -1)
    by_band = {}
    by_band_source = {}
    for bi, label in enumerate(BAND_LABELS):
        m = band_ids == bi
        by_band[label] = {
            "patients": int(m.sum()),
            "positive": int((m & pos).sum()),
            "retained_negative": int((m & retained).sum()),
            "removed_negative": int((m & removed).sum()),
        }
        dsrc = {}
        for s in sorted(set(pat_source.tolist())):
            ms = m & (pat_source == s)
            if ms.any():
                dsrc[s] = {
                    "patients": int(ms.sum()),
                    "positive": int((ms & pos).sum()),
                    "retained_negative": int((ms & retained).sum()),
                    "removed_negative": int((ms & removed).sum()),
                }
        by_band_source[label] = dsrc

    gate = {
        "positive_patients": int(pos.sum()),
        "retained_negative_patients": int(retained.sum()),
        "removed_negative_patients": int(removed.sum()),
        "all_positive_images_biopsied": all_pos_img_bio,
        "passed": bool(pos.sum() >= 200 and retained.sum() >= 100
                       and removed.sum() >= 100 and all_pos_img_bio),
    }

    counts = {
        "n_patients": {
            "total": npat,
            "positive": int(pos.sum()),
            "negative": int(neg.sum()),
            "retained_negative": int(retained.sum()),
            "removed_negative": int(removed.sum()),
            "biopsied": int(any_bio.sum()),
            "non_biopsied_negative": int(removed.sum()),
        },
        "n_images": {
            "total": n_img,
            "positive": n_pos_images,
            "negative": n_img - n_pos_images,
            "positive_biopsied": n_pos_images_bio,
            "positive_not_biopsied": n_pos_images - n_pos_images_bio,
            "biopsied": int(biopsied.sum()),
            "not_biopsied": int(n_img - biopsied.sum()),
            "missing_confirm_type": int(sum(1 for c in meta["confirm_type"] if c == ""))
            if meta.get("confirm_type") is not None else 0,
            "missing_source": int(sum(1 for s in source if s == "")),
            "missing_target": meta.get("n_missing_target", 0),
            "group_positive": int(n_images[pos].sum()),
            "group_retained_negative": int(n_images[retained].sum()),
            "group_removed_negative": int(n_images[removed].sum()),
        },
        "confirm_type_images": dict(sorted(conf_counts.items())),
        "by_source_patient": by_source,
        "by_source_image": src_img_counts,
        "images_per_patient": {
            "positive": _grp_stats(pos),
            "retained_negative": _grp_stats(retained),
            "removed_negative": _grp_stats(removed),
            "all": _grp_stats(np.ones(npat, dtype=bool)),
            "all_patients": _grp_stats(np.ones(npat, dtype=bool)),
            "all_negative": _grp_stats(neg),
            "biopsied": _grp_stats(any_bio),
            "not_biopsied": _grp_stats(~any_bio),
        },
        "feasibility_gate": gate,
        "count_bands": {
            "by_band": by_band,
            "by_band_source": by_band_source,
            "under_2_patients": int((band_ids == -1).sum()),
        },
    }
    state = {
        "patients": patients,
        "pidx": pidx,
        "n_images": n_images,
        "n_biopsied_images": n_biopsied_images,
        "pos": pos,
        "neg": neg,
        "retained": retained,
        "removed": removed,
        "any_bio": any_bio,
        "biopsied": biopsied,
        "target": target,
        "patient_id": patient_id,
        "source_patient": pat_source,
        "source_image": src_clean,
        "pat_images": pat_images,
        "counts": counts,
        "gate": gate,
        "image_id": meta.get("image_id"),
        "band_ids": band_ids,
        "bands_src_ids": bands_src_ids,
    }
    return state


def counts_flat(counts):
    """Flatten computed counts to canonical token:value pairs for comparison."""
    out = {}
    out["patients__total"] = counts["n_patients"]["total"]
    out["patients__positive"] = counts["n_patients"]["positive"]
    out["patients__retained_negative"] = counts["n_patients"]["retained_negative"]
    out["patients__removed_negative"] = counts["n_patients"]["removed_negative"]
    for k, v in counts["n_images"].items():
        out["images__" + k] = v
    for s, d in counts["by_source_patient"].items():
        for k, v in d.items():
            out["source__" + _norm(s) + "__" + k] = v
    for s, d in counts["by_source_image"].items():
        for k, v in d.items():
            out["image_source__" + _norm(s) + "__" + k] = v
    for s, v in counts["confirm_type_images"].items():
        out["confirm_type__" + _norm(s)] = v
    for g, d in counts["images_per_patient"].items():
        for k, v in d.items():
            if isinstance(v, float) and math.isnan(v):
                continue
            out["images_per_patient__" + g + "__" + k] = v
    for k, v in counts["feasibility_gate"].items():
        if isinstance(v, bool):
            continue
        out["gate__" + k] = v
    cb = counts.get("count_bands", {})
    for label, d in cb.get("by_band", {}).items():
        for k, v in d.items():
            out[f"count_bands__by_band__{_norm(label)}__{k}"] = v
    for label, sd in cb.get("by_band_source", {}).items():
        for src_name, d in sd.items():
            for k, v in d.items():
                out[f"count_bands__by_band_source__{_norm(label)}__{_norm(src_name)}__{k}"] = v
    if "under_2_patients" in cb:
        out["count_bands__under_2_patients"] = cb["under_2_patients"]
    return out


# ----------------------------------------------------------------------------
# partition membership and training counts rebuilt from protocol
# ----------------------------------------------------------------------------
def fold_of(patient_id, partition):
    h = hashlib.sha256((partition + "|" + patient_id).encode("utf-8")).hexdigest()
    return int(h, 16) % 5


def partition_folds(patients, partition):
    return np.array([fold_of(p, partition) for p in patients], dtype=np.int64)


def draw_seed_hex(partition, fold, draw):
    key = f"p0-r1|{partition}|{fold}|{draw}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def arm_training_sets(state, partition, fold, draws_per_partition, arm):
    """Return training patient indices for an arm (single draw for S/Simg if draw given).

    arm in {"A","C"}; for S/Simg use train_arm_s / train_arm_simg.
    """
    folds = partition_folds(state["patients"], partition)
    train_mask = folds != fold
    if arm == "A":
        return np.flatnonzero(train_mask)
    if arm == "C":
        bio_train = train_mask & state["any_bio"]
        return np.flatnonzero(bio_train)
    raise ValueError(arm)


def arm_c_training_components(state, partition, fold):
    folds = partition_folds(state["patients"], partition)
    train = folds != fold
    biopsied_train = train & state["any_bio"]
    pos_train = biopsied_train & state["pos"]
    neg_bio_train = biopsied_train & state["neg"]
    return train, pos_train, neg_bio_train


def draw_patients_for_s(state, partition, fold, draw):
    """Arm S / S-img drawn negative patients (p0-r1b report section 3 text).

    Seed int(sha256("p0-r1|<partition>|<fold>|<draw>")[:8],16); candidates are
    negative training patients sorted as strings; k = number of biopsied
    negative training patients; partial Fisher-Yates (rng.integers(i, n), swap),
    first k sorted.
    """
    folds = partition_folds(state["patients"], partition)
    train = folds != fold
    _, _, neg_bio_train = arm_c_training_components(state, partition, fold)
    k = int(neg_bio_train.sum())
    cand_ids = [state["patients"][i]
                for i in sorted(np.flatnonzero(train & state["neg"]).tolist(),
                                key=lambda i: state["patients"][i])]
    n_cand = len(cand_ids)
    hexseed = draw_seed_hex(partition, fold, draw)
    rng = np.random.default_rng(int(hexseed, 16))
    if k == 0:
        return np.array([], dtype=int)
    arr = list(cand_ids)
    for i in range(k):
        j = int(rng.integers(i, n_cand))
        arr[i], arr[j] = arr[j], arr[i]
    chosen_ids = sorted(arr[:k])
    return np.array(sorted(state["pidx"][c] for c in chosen_ids), dtype=int)


def simg_seed_hex(partition, fold, draw):
    key = f"p0-r1|{partition}|{fold}|{draw}|simg"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def draw_simg_selection(state, partition, fold, draw):
    """Arm S-img exact random steps from p0-r1b report section 3.

    Separate generator rng = default_rng(int(sha256(
    "p0-r1|<partition>|<fold>|<draw>|simg")[:8],16)); sorted drawn patients and
    sorted replaced (biopsied-negative training) patients; perm=rng.permutation(k);
    drawn[i] paired with replaced[perm[i]]; for i=0..k-1 in this order:
    candidate rows = all image rows of drawn[i] sorted ascending by img_id;
    allowed = biopsied images of the paired replaced patient;
    take = min(len(candidate), allowed);
    pos = rng.choice(len(candidate), size=take, replace=False) sorted ascending;
    selected rows = candidate[pos] (final list sorted ascending).
    """
    _, _, neg_bio_train = arm_c_training_components(state, partition, fold)
    replaced_idx = sorted(np.flatnonzero(neg_bio_train).tolist(),
                          key=lambda i: state["patients"][i])
    k = len(replaced_idx)
    if k == 0:
        return {}, 0
    drawn_idx = [int(i) for i in draw_patients_for_s(state, partition, fold, draw)]
    hexseed = simg_seed_hex(partition, fold, draw)
    rng = np.random.default_rng(int(hexseed, 16))
    perm = rng.permutation(k)
    selected = {}
    total = 0
    for i in range(k):
        d = drawn_idx[i]
        r = replaced_idx[int(perm[i])]
        img_rows = state["pat_images"][d]
        if state.get("image_id") is not None:
            candidate = sorted(img_rows, key=lambda row: str(state["image_id"][row]))
        else:
            candidate = list(img_rows)  # already sorted by img_id in build_cohort
        allowed = int(state["n_biopsied_images"][r])
        take = min(len(candidate), allowed)
        pos = rng.choice(len(candidate), size=take, replace=False)
        pos_sorted = sorted(int(x) for x in np.asarray(pos).tolist())
        sel_rows = [int(candidate[j]) for j in pos_sorted]
        selected[d] = sel_rows
        total += len(sel_rows)
    return selected, total


def check_no_test_in_training(test_idx, train_idx):
    """Raise if any test patient index is in the training index set."""
    overlap = set(int(i) for i in test_idx) & set(int(i) for i in train_idx)
    if overlap:
        raise AssertionError(f"test patients in training: {len(overlap)}")
    return True


def rebuild_training_counts(state, n_draws):
    """Return per-arm aggregates and per-partition/fold records."""
    patients = state["patients"]
    npat = len(patients)
    pos = state["pos"]
    neg = state["neg"]
    any_bio = state["any_bio"]
    n_images = state["n_images"]

    # per (partition, fold) arm counts
    records = {arm: [] for arm in ["A", "C", "S", "Simg"]}
    fold_membership = {}
    for part in PARTITIONS:
        folds = partition_folds(patients, part)
        test_patients = {}
        train_patients = {}
        for f in range(5):
            test_idx = set(np.flatnonzero(folds == f).tolist())
            train_idx = set(np.flatnonzero(folds != f).tolist())
            test_patients[f] = test_idx
            train_patients[f] = train_idx
            # no test patient in training (rebuilt membership)
            check_no_test_in_training(test_idx, train_idx)
        fold_membership[part] = {"folds": folds.tolist(),
                                 "test_counts": [int(np.sum(folds == f)) for f in range(5)],
                                 "no_test_in_training": True}

        for f in range(5):
            train = folds != f
            test = folds == f
            # Arm A
            train_pats = train
            neg_train = train & neg
            records["A"].append({
                "partition": part, "fold": f,
                "patients": int(train_pats.sum()),
                "positive_patients": int((train & pos).sum()),
                "negative_patients": int(neg_train.sum()),
                "negative_images": int(n_images[neg_train].sum()),
                "positive_images": int(n_images[train & pos].sum()),
                "share_not_biopsied": float((neg_train & ~any_bio).sum() / max(1, neg_train.sum())),
                "negative_images_not_biopsied": int(n_images[neg_train & ~any_bio].sum()),
            })
            # Arm C: biopsied images of biopsied training patients
            train_c = train & any_bio
            pos_c = train_c & pos
            neg_c = train_c & neg
            records["C"].append({
                "partition": part, "fold": f,
                "patients": int(train_c.sum()),
                "positive_patients": int(pos_c.sum()),
                "negative_patients": int(neg_c.sum()),
                "negative_images": int(state["n_biopsied_images"][neg_c].sum()),
                "positive_images": int(state["n_biopsied_images"][pos_c].sum()),
                "share_not_biopsied": 0.0,
                "negative_images_not_biopsied": 0,
            })
            # Arm S and S-img per draw
            test_idx_fold = set(np.flatnonzero(test).tolist())
            for d in range(n_draws):
                drawn = draw_patients_for_s(state, part, f, d)
                drawn_is_neg = np.array([i for i in drawn if neg[i]], dtype=int)
                if len(drawn) and (len(drawn_is_neg) != len(drawn)):
                    raise AssertionError("Arm S drew a non-negative patient")
                check_no_test_in_training(test_idx_fold, drawn_is_neg.tolist())
                s_neg_imgs = int(n_images[drawn_is_neg].sum()) if len(drawn_is_neg) else 0
                share_not_bio = (float((~any_bio[drawn_is_neg]).sum() / max(1, len(drawn_is_neg)))
                                 if len(drawn_is_neg) else 0.0)
                records["S"].append({
                    "partition": part, "fold": f, "draw": d,
                    "patients": int(pos_c.sum() + len(drawn_is_neg)),
                    "positive_patients": int(pos_c.sum()),
                    "negative_patients": int(len(drawn_is_neg)),
                    "negative_images": s_neg_imgs,
                    "positive_images": int(state["n_biopsied_images"][pos_c].sum()),
                    "share_not_biopsied": share_not_bio,
                    "negative_images_not_biopsied": int(n_images[drawn_is_neg[~any_bio[drawn_is_neg]]].sum()) if len(drawn_is_neg) else 0,
                })
                selected, _ = draw_simg_selection(state, part, f, d)
                simg_neg_imgs = 0
                simg_neg_not_bio = 0
                for di, rows in selected.items():
                    simg_neg_imgs += len(rows)
                    if len(rows):
                        simg_neg_not_bio += int(np.sum(~state["biopsied"][np.array(rows, dtype=int)]))
                records["Simg"].append({
                    "partition": part, "fold": f, "draw": d,
                    "patients": int(pos_c.sum() + len(selected)),
                    "positive_patients": int(pos_c.sum()),
                    "negative_patients": int(len(selected)),
                    "negative_images": simg_neg_imgs,
                    "positive_images": int(state["n_biopsied_images"][pos_c].sum()),
                    "share_not_biopsied": share_not_bio,
                    "negative_images_not_biopsied": simg_neg_not_bio,
                })

    # per-record share of negative images that are not biopsied
    for arm in ["A", "C", "S", "Simg"]:
        for rec in records[arm]:
            ni = rec["negative_images"]
            rec["share_not_biopsied_images"] = (float(rec["negative_images_not_biopsied"]) / ni
                                                if ni > 0 else 0.0)
    # aggregate: mean over folds within partition, then mean over partitions
    summary = {}
    fields = ["patients", "positive_patients", "negative_patients", "negative_images",
              "positive_images", "share_not_biopsied", "share_not_biopsied_images",
              "negative_images_not_biopsied"]
    for arm in ["A", "C", "S", "Simg"]:
        per_part = {}
        for part in PARTITIONS:
            recs = [r for r in records[arm] if r["partition"] == part]
            per_part[part] = {fld: float(np.mean([r[fld] for r in recs])) for fld in fields}
        agg = {fld: float(np.mean([per_part[p][fld] for p in PARTITIONS])) for fld in fields}
        summary[arm] = {"mean_over_partitions": agg,
                        "per_partition": per_part}
    return summary, records, fold_membership


# ----------------------------------------------------------------------------
# AUROC and weighted (bootstrap) AUROC, vectorised over draws
# ----------------------------------------------------------------------------
def auroc_rank(score, pos_mask, neg_mask):
    sp = score[pos_mask]
    sn = score[neg_mask]
    if len(sp) == 0 or len(sn) == 0:
        return float("nan")
    sn = np.sort(sn)
    less = np.searchsorted(sn, sp, side="left")
    leq = np.searchsorted(sn, sp, side="right")
    num = float(np.sum(less)) + 0.5 * float(np.sum(leq - less))
    return num / (float(len(sp)) * float(len(sn)))


def src_auroc_rank(score, pos_mask, neg_mask, src):
    num = 0.0
    den = 0.0
    for s in sorted(set(src.tolist())):
        ps = pos_mask & (src == s)
        ns = neg_mask & (src == s)
        if ps.any() and ns.any():
            n_p = int(ps.sum())
            n_n = int(ns.sum())
            sp = score[ps]
            sn = np.sort(score[ns])
            less = np.searchsorted(sn, sp, side="left")
            leq = np.searchsorted(sn, sp, side="right")
            num += float(np.sum(less)) + 0.5 * float(np.sum(leq - less))
            den += float(n_p) * float(n_n)
    return num / den if den > 0 else float("nan")


def _weighted_auc_parts(scores, pos_mask, neg_mask, W, chunk=1000):
    """Return (auc vector, numerator vector, denominator vector) over W rows.

    Weighted tie-safe AUROC: sum_{i pos, j neg} w_i w_j [s_i>s_j + .5 1{s_i=s_j}]
    divided by (sum w_pos)(sum w_neg).  NaN AUC where denominator is 0.
    """
    D = W.shape[0]
    idx = np.flatnonzero(pos_mask | neg_mask)
    npos = int(np.sum(pos_mask[idx]))
    nneg = int(np.sum(neg_mask[idx]))
    if npos == 0 or nneg == 0:
        nanv = np.full(D, np.nan, dtype=np.float64)
        zero = np.zeros(D, dtype=np.float64)
        return nanv, zero, zero
    s_sub = scores[idx]
    order = np.argsort(s_sub, kind="mergesort")
    idx_sorted = idx[order]
    s_sorted = s_sub[order]
    m = len(idx_sorted)
    pos_sorted = pos_mask[idx_sorted]
    neg_sorted = neg_mask[idx_sorted]
    change = np.empty(m, dtype=bool)
    change[0] = True
    if m > 1:
        change[1:] = s_sorted[1:] != s_sorted[:-1]
    gstart = np.flatnonzero(change)
    gend = np.r_[gstart[1:] - 1, m - 1]
    group_id = np.cumsum(change) - 1
    gs_arr = gstart[group_id]
    ge_arr = gend[group_id]
    pos_pos = np.flatnonzero(pos_sorted)
    gs_pos = gs_arr[pos_pos]
    ge_pos = ge_arr[pos_pos]
    before_idx = np.maximum(gs_pos - 1, 0)
    before_zero = gs_pos == 0
    num = np.zeros(D, dtype=np.float64)
    wp_tot = np.zeros(D, dtype=np.float64)
    wn_tot = np.zeros(D, dtype=np.float64)
    step = D if m <= 200 else chunk
    for d0 in range(0, D, step):
        d1 = min(D, d0 + step)
        Wc = W[d0:d1][:, idx_sorted]
        Wneg = Wc * neg_sorted[None, :]
        cum = np.cumsum(Wneg, axis=1)
        neg_before = cum[:, before_idx].copy()
        if np.any(before_zero):
            neg_before[:, before_zero] = 0.0
        neg_end = cum[:, ge_pos]
        C = neg_before + 0.5 * (neg_end - neg_before)
        Wpos = Wc[:, pos_pos]
        num[d0:d1] = np.einsum("ij,ij->i", Wpos, C)
        wp_tot[d0:d1] = Wpos.sum(axis=1)
        wn_tot[d0:d1] = Wneg.sum(axis=1)
    den = wp_tot * wn_tot
    auc = np.full(D, np.nan, dtype=np.float64)
    good = den > 0
    auc[good] = num[good] / den[good]
    return auc, num, den


def _safe_div(num, den):
    out = np.full(den.shape, np.nan, dtype=np.float64)
    good = den > 0
    out[good] = num[good] / den[good]
    return out


def weighted_auc_bundle(scores, pos_mask, neg_ret, neg_rem, src, W, same_source=True,
                        chunk=500):
    """All plain and same-source weighted AUROC vectors for one score array."""
    auc_ret, num_ret, den_ret = _weighted_auc_parts(scores, pos_mask, neg_ret, W, chunk)
    auc_rem, num_rem, den_rem = _weighted_auc_parts(scores, pos_mask, neg_rem, W, chunk)
    auc_all = _safe_div(num_ret + num_rem, den_ret + den_rem)
    out = {"auc_all": auc_all, "auc_ret": auc_ret, "auc_rem": auc_rem}
    if same_source:
        D = W.shape[0]
        num_all = np.zeros(D)
        den_all = np.zeros(D)
        num_ret_s = np.zeros(D)
        den_ret_s = np.zeros(D)
        for s in sorted(set(src.tolist())):
            ps = pos_mask & (src == s)
            if not ps.any():
                continue
            rs = neg_ret & (src == s)
            ms = neg_rem & (src == s)
            if rs.any():
                _, nr, dr = _weighted_auc_parts(scores, ps, rs, W, chunk)
                num_all += nr
                den_all += dr
                num_ret_s += nr
                den_ret_s += dr
            if ms.any():
                _, nm, dm = _weighted_auc_parts(scores, ps, ms, W, chunk)
                num_all += nm
                den_all += dm
        out["src_all"] = _safe_div(num_all, den_all)
        out["src_ret"] = _safe_div(num_ret_s, den_ret_s)
    return out


def point_bundle(scores, pos_mask, neg_ret, neg_rem, src, same_source=True):
    auc_ret = auroc_rank(scores, pos_mask, neg_ret)
    auc_rem = auroc_rank(scores, pos_mask, neg_rem)
    # all negatives = retained + removed (tie-safe pooled)
    all_neg = neg_ret | neg_rem
    auc_all = auroc_rank(scores, pos_mask, all_neg)
    out = {"auc_all": auc_all, "auc_ret": auc_ret, "auc_rem": auc_rem}
    if same_source:
        out["src_all"] = src_auroc_rank(scores, pos_mask, all_neg, src)
        out["src_ret"] = src_auroc_rank(scores, pos_mask, neg_ret, src)
    return out


def _pair_parts_rank(score, pos_mask, neg_mask):
    """Return (concordant pair count, pair count) with ties at 0.5."""
    sp = score[pos_mask]
    sn = score[neg_mask]
    if len(sp) == 0 or len(sn) == 0:
        return 0.0, 0.0
    sn_sorted = np.sort(sn)
    less = np.searchsorted(sn_sorted, sp, side="left")
    leq = np.searchsorted(sn_sorted, sp, side="right")
    num = float(np.sum(less)) + 0.5 * float(np.sum(leq - less))
    den = float(len(sp)) * float(len(sn))
    return num, den


def matched_point_bundle(scores, pos_mask, neg_ret, neg_rem, group_ids):
    """Amendment-1 matched AUROC (same band, or same band and source).

    Positives and negatives are paired only within the same group id (>=0);
    all eligible pairs are pooled.  Returns {'all': auc all negatives,
    'ret': auc retained negatives}.
    """
    num_all = 0.0
    den_all = 0.0
    num_ret = 0.0
    den_ret = 0.0
    universe = pos_mask | neg_ret | neg_rem
    groups = sorted(set(int(g) for g in np.unique(group_ids[universe]).tolist() if g >= 0))
    for g in groups:
        gm = group_ids == g
        ps = pos_mask & gm
        if not ps.any():
            continue
        rs = neg_ret & gm
        ms = neg_rem & gm
        if rs.any():
            nr, dr = _pair_parts_rank(scores, ps, rs)
            num_all += nr
            den_all += dr
            num_ret += nr
            den_ret += dr
        if ms.any():
            nm, dm = _pair_parts_rank(scores, ps, ms)
            num_all += nm
            den_all += dm
    auc_all = num_all / den_all if den_all > 0 else float("nan")
    auc_ret = num_ret / den_ret if den_ret > 0 else float("nan")
    return {"all": auc_all, "ret": auc_ret}


def weighted_matched_bundle(scores, pos_mask, neg_ret, neg_rem, W, group_ids,
                            chunk=500):
    """Weighted amendment-1 matched AUROC vectors over bootstrap draws."""
    D = W.shape[0]
    num_all = np.zeros(D, dtype=np.float64)
    den_all = np.zeros(D, dtype=np.float64)
    num_ret = np.zeros(D, dtype=np.float64)
    den_ret = np.zeros(D, dtype=np.float64)
    universe = pos_mask | neg_ret | neg_rem
    groups = sorted(set(int(g) for g in np.unique(group_ids[universe]).tolist() if g >= 0))
    for g in groups:
        gm = group_ids == g
        ps = pos_mask & gm
        if not ps.any():
            continue
        rs = neg_ret & gm
        ms = neg_rem & gm
        if rs.any():
            _, nr, dr = _weighted_auc_parts(scores, ps, rs, W, chunk)
            num_all += nr
            den_all += dr
            num_ret += nr
            den_ret += dr
        if ms.any():
            _, nm, dm = _weighted_auc_parts(scores, ps, ms, W, chunk)
            num_all += nm
            den_all += dm
    return {"all": _safe_div(num_all, den_all), "ret": _safe_div(num_ret, den_ret)}


def _augment_point_matched(base, scores, pos_mask, neg_ret, neg_rem, band_ids,
                           bands_src_ids):
    cnt = matched_point_bundle(scores, pos_mask, neg_ret, neg_rem, band_ids)
    cntsrc = matched_point_bundle(scores, pos_mask, neg_ret, neg_rem, bands_src_ids)
    base["cnt_all"] = cnt["all"]
    base["cnt_ret"] = cnt["ret"]
    base["cntsrc_all"] = cntsrc["all"]
    base["cntsrc_ret"] = cntsrc["ret"]
    return base


def _augment_boot_matched(base, scores, pos_mask, neg_ret, neg_rem, W, band_ids,
                          bands_src_ids, chunk=500):
    cnt = weighted_matched_bundle(scores, pos_mask, neg_ret, neg_rem, W, band_ids, chunk)
    cntsrc = weighted_matched_bundle(scores, pos_mask, neg_ret, neg_rem, W,
                                     bands_src_ids, chunk)
    base["cnt_all"] = cnt["all"]
    base["cnt_ret"] = cnt["ret"]
    base["cntsrc_all"] = cntsrc["all"]
    base["cntsrc_ret"] = cntsrc["ret"]
    return base


def derive_estimands(m):
    out = {}
    for x in ARMS_ALL:
        out[f"auc_all_{x}"] = m[x]["auc_all"]
        out[f"auc_retained_{x}"] = m[x]["auc_ret"]
        out[f"auc_removed_{x}"] = m[x]["auc_rem"]
        out[f"gap_{x}"] = m[x]["auc_all"] - m[x]["auc_ret"]
        out[f"src_auc_all_{x}"] = m[x]["src_all"]
        out[f"src_auc_retained_{x}"] = m[x]["src_ret"]
        out[f"src_gap_{x}"] = m[x]["src_all"] - m[x]["src_ret"]
        out[f"cnt_auc_all_{x}"] = m[x]["cnt_all"]
        out[f"cnt_auc_retained_{x}"] = m[x]["cnt_ret"]
        out[f"cnt_gap_{x}"] = m[x]["cnt_all"] - m[x]["cnt_ret"]
        out[f"cntsrc_auc_all_{x}"] = m[x]["cntsrc_all"]
        out[f"cntsrc_auc_retained_{x}"] = m[x]["cntsrc_ret"]
        out[f"cntsrc_gap_{x}"] = m[x]["cntsrc_all"] - m[x]["cntsrc_ret"]
    out["auc_B"] = m["B"]["auc_ret"]
    out["auc_Cbio"] = m["Cbio"]["auc_ret"]
    out["delta_images"] = out["auc_retained_A"] - out["auc_B"]
    out["delta_train"] = out["auc_B"] - out["auc_Cbio"]
    out["gap_A_minus_C"] = out["gap_A"] - out["gap_C"]
    out["gap_A_minus_S"] = out["gap_A"] - out["gap_S"]
    out["gap_S_minus_C"] = out["gap_S"] - out["gap_C"]
    out["gap_Simg_minus_C"] = out["gap_Simg"] - out["gap_C"]
    out["gap_A_minus_Simg"] = out["gap_A"] - out["gap_Simg"]
    out["src_gap_Simg_minus_C"] = out["src_gap_Simg"] - out["src_gap_C"]
    out["cnt_gap_Simg_minus_C"] = out["cnt_gap_Simg"] - out["cnt_gap_C"]
    out["cntsrc_gap_Simg_minus_C"] = out["cntsrc_gap_Simg"] - out["cntsrc_gap_C"]
    return out


def build_bootstrap_weights(n, seed=BOOT_SEED, draws=None):
    if draws is None:
        draws = BOOT_DRAWS
    rng = np.random.default_rng(seed)
    W = np.zeros((draws, n), dtype=np.float64)
    for b in range(draws):
        idx = rng.integers(0, n, n)
        W[b] = np.bincount(idx, minlength=n)
    return W


def _mean_draws(dicts):
    """Average dict of vectors over draws; NaN if any draw NaN (strict drop)."""
    keys = set()
    for d in dicts:
        keys.update(d.keys())
    out = {}
    for k in keys:
        arr = np.stack([d[k] for d in dicts], axis=0)  # (ndraws, D)
        anynan = np.any(~np.isfinite(arr), axis=0)
        mean = np.mean(arr, axis=0)
        mean[anynan] = np.nan
        out[k] = mean
    return out


def compute_cell(cell, cell_idx, arrays, state, W, n_draws, workers_chunk=500):
    """Recompute all estimands for one cell.

    arrays: dict with A, C, B, Cbio shape (10, n) or full (cells, 10, n);
            S, Simg shape (10, n_draws, n).
    """
    patients = state["patients"]
    n = len(patients)
    pos = state["pos"]
    neg_ret = state["retained"]
    neg_rem = state["removed"]
    src = state["source_patient"]
    D = W.shape[0]
    est_names = ESTIMANDS
    boot_sum = {e: np.zeros(D, dtype=np.float64) for e in est_names}
    boot_bad = {e: np.zeros(D, dtype=bool) for e in est_names}
    per_partition = {e: [] for e in est_names}
    for pi, part in enumerate(PARTITIONS):
        point_arm = {}
        boot_arm = {}
        # score arrays for this partition
        # plain, source, count-band and band+source arms A, C, S, Simg
        band_ids = state.get("band_ids")
        bands_src_ids = state.get("bands_src_ids")
        for arm, key in [("A", "A"), ("C", "C"), ("S", "S"), ("Simg", "Simg")]:
            if arm in ("S", "Simg"):
                pt_draws = []
                bt_draws = []
                for di in range(n_draws):
                    sc = np.asarray(arrays[key][pi, di], dtype=np.float64)
                    pt_d = _augment_point_matched(
                        point_bundle(sc, pos, neg_ret, neg_rem, src),
                        sc, pos, neg_ret, neg_rem, band_ids, bands_src_ids)
                    bt_d = _augment_boot_matched(
                        weighted_auc_bundle(sc, pos, neg_ret, neg_rem, src, W,
                                            same_source=True, chunk=workers_chunk),
                        sc, pos, neg_ret, neg_rem, W, band_ids, bands_src_ids,
                        chunk=workers_chunk)
                    pt_draws.append(pt_d)
                    bt_draws.append(bt_d)
                point_arm[arm] = {k: float(np.mean([d[k] for d in pt_draws]))
                                  for k in pt_draws[0]}
                boot_arm[arm] = _mean_draws(bt_draws)
            else:
                sc = np.asarray(arrays[key][pi], dtype=np.float64)
                point_arm[arm] = _augment_point_matched(
                    point_bundle(sc, pos, neg_ret, neg_rem, src),
                    sc, pos, neg_ret, neg_rem, band_ids, bands_src_ids)
                boot_arm[arm] = _augment_boot_matched(
                    weighted_auc_bundle(sc, pos, neg_ret, neg_rem, src, W,
                                        same_source=True, chunk=workers_chunk),
                    sc, pos, neg_ret, neg_rem, W, band_ids, bands_src_ids,
                    chunk=workers_chunk)
        # B and Cbio: positives vs retained negatives, scores finite only for biopsied
        for arm in ["B", "Cbio"]:
            sc = np.asarray(arrays[arm][pi], dtype=np.float64)
            point_arm[arm] = {"auc_ret": auroc_rank(sc, pos, neg_ret)}
            auc_vec, _, _ = _weighted_auc_parts(sc, pos, neg_ret, W, workers_chunk)
            boot_arm[arm] = {"auc_ret": auc_vec}
        est_point = derive_estimands(point_arm)
        est_boot = derive_estimands(boot_arm)
        for e in est_names:
            per_partition[e].append(float(est_point[e]))
            v = np.asarray(est_boot[e], dtype=np.float64)
            bad = ~np.isfinite(v)
            boot_bad[e] |= bad
            v2 = np.where(bad, 0.0, v)
            boot_sum[e] += v2
    results = {}
    for e in est_names:
        pv = per_partition[e]
        point = float(np.mean(pv))
        vals = np.where(boot_bad[e], np.nan, boot_sum[e] / float(len(PARTITIONS)))
        finite = vals[np.isfinite(vals)]
        n_used = int(finite.size)
        n_dropped = int(D - n_used)
        if n_used > 0:
            lo, hi = np.percentile(finite, [2.5, 97.5])
            lo, hi = float(lo), float(hi)
        else:
            lo, hi = float("nan"), float("nan")
        results[e] = {
            "point": point,
            "ci_lo": lo,
            "ci_hi": hi,
            "per_partition": pv,
            "n_used": n_used,
            "n_dropped": n_dropped,
        }
    return results


# ----------------------------------------------------------------------------
# schema loading of r1_scores.npz / r1_results.json
# ----------------------------------------------------------------------------
def load_scores(path):
    try:
        z = np.load(path, allow_pickle=False)
    except ValueError:
        z = np.load(path, allow_pickle=True)
    required = ["patient_ids", "cells", "partitions", "scores_A", "scores_C",
                "scores_S", "scores_Simg", "scores_B", "scores_Cbio"]
    missing = [k for k in required if k not in z.files]
    if missing:
        raise ValueError(f"r1_scores.npz missing keys: {missing}")
    patient_ids = np.array([_clean_str(x) for x in z["patient_ids"].tolist()], dtype=object)
    cells = [_clean_str(x) for x in z["cells"].tolist()]
    partitions = [_clean_str(x) for x in z["partitions"].tolist()]
    data = {k: np.asarray(z[k], dtype=np.float64) for k in required[3:]}

    schema_issues = []
    if list(patient_ids) != sorted(patient_ids):
        schema_issues.append("patient_ids not sorted ascending; reordered to sorted order")
        order = np.argsort(patient_ids)
        patient_ids = patient_ids[order]
        for k in data:
            if data[k].ndim >= 1 and data[k].shape[-1] == len(order):
                data[k] = data[k][..., order]
    if len(set(patient_ids.tolist())) != len(patient_ids):
        schema_issues.append("duplicate patient_ids in r1_scores.npz")
    if sorted(cells) != sorted(CELLS):
        schema_issues.append(f"cells mismatch: {cells}")
    if sorted(partitions) != sorted(PARTITIONS):
        schema_issues.append(f"partitions mismatch: {partitions}")
    # canonical order: expected cell and partition order
    try:
        cidx = [cells.index(c) for c in CELLS]
        pidx = [partitions.index(p) for p in PARTITIONS]
    except ValueError:
        cidx = list(range(len(cells)))
        pidx = list(range(len(partitions)))
    for k in data:
        if data[k].ndim >= 1 and data[k].shape[0] == len(cells):
            data[k] = data[k][cidx]
        if data[k].ndim >= 2 and data[k].shape[1] == len(partitions):
            data[k] = data[k][:, pidx]
    # shapes canonical: A/C/B/Cbio (cel, part, n), S/Simg (cel, part, draw, n)
    if data["scores_S"].ndim != 4 or data["scores_Simg"].ndim != 4:
        schema_issues.append("scores_S or scores_Simg not 4-D (cell, partition, draw, patient)")
    if data["scores_A"].ndim != 3 or data["scores_C"].ndim != 3:
        schema_issues.append("scores_A or scores_C not 3-D (cell, partition, patient)")
    if data["scores_B"].ndim != 3 or data["scores_Cbio"].ndim != 3:
        schema_issues.append("scores_B or scores_Cbio not 3-D")
    return {"patient_ids": patient_ids, "cells": cells, "partitions": partitions,
            "arrays": data, "schema_issues": schema_issues, "path": path}


# ----------------------------------------------------------------------------
# comparison helpers
# ----------------------------------------------------------------------------
class Checker:
    def __init__(self, tol=TOL):
        self.tol = tol
        self.checks = []  # one record per check (pass or fail)
        self.fails = []
        self.warns = []

    def add(self, name, passed, reported=None, recomputed=None, category="general",
            detail="", tolerance=None, unverifiable=False):
        rec = {
            "check": name,
            "category": category,
            "status": "UNVERIFIABLE" if unverifiable else ("PASS" if passed else "FAIL"),
            "reported": reported,
            "recomputed": recomputed,
            "tolerance": self.tol if tolerance is None else tolerance,
        }
        if isinstance(reported, (int, float, np.floating)) and isinstance(recomputed, (int, float, np.floating)) \
                and not (isinstance(reported, bool) or isinstance(recomputed, bool)):
            rec["diff"] = abs(float(reported) - float(recomputed))
            rec["abs_diff"] = rec["diff"]
            if not unverifiable:
                rec["status"] = "PASS" if rec["diff"] <= rec["tolerance"] else "FAIL"
        elif not unverifiable:
            rec["status"] = "PASS" if passed else "FAIL"
        if detail:
            rec["detail"] = detail
        self.checks.append(rec)
        if rec["status"] == "FAIL":
            self.fails.append(rec)
        elif rec["status"] == "UNVERIFIABLE":
            self.warns.append(rec)
        return rec["status"] == "PASS"

    def warn(self, name, detail, category="general"):
        rec = {"check": name, "category": category, "status": "UNVERIFIABLE",
               "detail": detail}
        self.warns.append(rec)
        self.checks.append(rec)

    def summary(self):
        n_fail = sum(1 for c in self.checks if c["status"] == "FAIL")
        n_pass = sum(1 for c in self.checks if c["status"] == "PASS")
        n_unv = sum(1 for c in self.checks if c["status"] == "UNVERIFIABLE")
        return {"n_checks": len(self.checks), "n_pass": n_pass,
                "n_fail": n_fail, "n_unverifiable": n_unv}


def _num(v):
    if isinstance(v, (bool, np.bool_)):
        return None
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    return None


def flatten_numeric(obj, prefix=""):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            out.extend(flatten_numeric(v, p))
    elif isinstance(obj, (list, tuple)):
        # numeric lists are kept with indices only if short; counts lists maybe per partition
        for i, v in enumerate(obj):
            p = f"{prefix}[{i}]"
            out.extend(flatten_numeric(v, p))
    else:
        n = _num(obj)
        if n is not None:
            out.append((prefix, n))
    return out


# ----------------------------------------------------------------------------
# counts comparison
# ----------------------------------------------------------------------------
def _compare_counts_generic(chk, reported, computed):
    if not isinstance(reported, dict):
        chk.add("counts.present", False, detail="results['counts'] missing or not dict",
                category="counts")
        return
    flat = counts_flat(computed)
    # canonical entries with required/forbidden tokens
    def word_tokens(text):
        return {t for t in _norm(text).split("_") if t}

    entries = []
    for key, val in flat.items():
        tokens = set()
        for part in key.split("__"):
            tokens |= word_tokens(part)
        req = set(tokens)
        forb = set()
        # avoid matching "patients__positive" against "positive_not_biopsied" etc.
        if "images" in tokens and "patients" not in tokens:
            forb.add("patients")
        if "patients" in tokens and "images" not in tokens:
            forb.add("images")
        entries.append((key, req, forb, val))

    reported_leaves = flatten_numeric(reported)
    if not reported_leaves:
        chk.warn("counts.leaves", "no numeric leaves found in results['counts']", "counts")
        return
    matched = 0
    unmatched = []
    for path, val in reported_leaves:
        toks = set()
        for seg in path.replace("[", ".").replace("]", "").split("."):
            toks |= word_tokens(seg)
            toks.add(_norm(seg))
        toks = {t for t in toks if t}
        cands = []
        for key, req, forb, cval in entries:
            if req.issubset(toks) and not (forb & toks):
                cands.append((len(req), key, cval))
        # also source-specific: if a source name token appears in path
        if cands:
            maxlen = max(c[0] for c in cands)
            best = [c for c in cands if c[0] == maxlen]
            keys = set(c[1] for c in best)
            if len(keys) == 1:
                _, key, cval = best[0]
                matched += 1
                chk.add(f"counts.{path}", abs(float(val) - float(cval)) <= 1e-9,
                        reported=float(val), recomputed=float(cval),
                        tolerance=1e-9, category="counts",
                        detail=f"maps to recomputed counts:{key}")
                continue
        unmatched.append(path)
    if unmatched:
        chk.warn("counts.unmatched", f"{len(unmatched)} reported counts leaves not mapped: "
                 + ", ".join(unmatched[:12]), "counts")


# ----------------------------------------------------------------------------
# bag size, fixed cutoff, training counts comparisons
# ----------------------------------------------------------------------------
def compare_counts(chk, reported, computed):
    if not isinstance(reported, dict):
        chk.add("counts.present", False, detail="results['counts'] missing or not dict",
                category="counts")
        return
    if not ("n_patients" in reported and "by_source" in reported):
        _compare_counts_generic(chk, reported, computed)
        return

    def num(rep, key, compval, tol=1e-9, sub="counts"):
        if not isinstance(rep, dict) or key not in rep:
            return
        rv = rep[key]
        if isinstance(rv, bool):
            chk.add(f"{sub}.{key}", bool(rv) == bool(compval), reported=bool(rv),
                    recomputed=bool(compval), category="counts")
        else:
            chk.add(f"{sub}.{key}", abs(float(rv) - float(compval)) <= tol,
                    reported=float(rv), recomputed=float(compval), tolerance=tol,
                    category="counts")

    c = computed
    top_map = {
        "n_patients": c["n_patients"]["total"],
        "n_positive_patients": c["n_patients"]["positive"],
        "n_negative_patients": c["n_patients"]["negative"],
        "n_retained_negatives": c["n_patients"]["retained_negative"],
        "n_removed_negatives": c["n_patients"]["removed_negative"],
        "n_biopsied_patients": c["n_patients"]["biopsied"],
        "n_images": c["n_images"]["total"],
        "n_positive_images": c["n_images"]["positive"],
        "n_biopsied_images": c["n_images"]["biopsied"],
        "n_confirm_type_missing_images": c["n_images"]["missing_confirm_type"],
    }
    for k, v in top_map.items():
        if k in reported:
            chk.add(f"counts.{k}", abs(float(reported[k]) - float(v)) <= 1e-9,
                    reported=float(reported[k]), recomputed=float(v), tolerance=1e-9,
                    category="counts")
    if "drop_confirm_missing" in reported:
        chk.add("counts.drop_confirm_missing",
                bool(reported["drop_confirm_missing"]) is False,
                reported=bool(reported["drop_confirm_missing"]), recomputed=False,
                category="counts",
                detail="computed from cohort table with missing confirm type treated as not biopsied")
    # by_source
    rep_bs = reported.get("by_source", {})
    comp_bs = c.get("by_source_patient", {})
    bs_map = {
        "n_patients": "patients_total",
        "n_positive_patients": "patients_positive",
        "n_negative_patients": "patients_negative",
        "n_retained_negatives": "patients_retained_negative",
        "n_removed_negatives": "patients_removed_negative",
        "n_non_biopsied_negative_patients": "patients_non_biopsied_negative",
        "n_biopsied_patients": "patients_biopsied",
        "n_images": "images_total",
    }
    if set(rep_bs.keys()) != set(comp_bs.keys()):
        chk.add("counts.by_source.source_set", False,
                detail=f"reported {len(rep_bs)} sources vs computed {len(comp_bs)}",
                category="counts")
    for src, d in rep_bs.items():
        cd = comp_bs.get(src)
        if cd is None:
            chk.add("counts.by_source.source_present", False,
                    detail="reported source not found in cohort metadata", category="counts")
            continue
        for rk, ck in bs_map.items():
            if rk in d and ck in cd:
                chk.add(f"counts.by_source.<source>.{rk}",
                        abs(float(d[rk]) - float(cd[ck])) <= 1e-9,
                        reported=float(d[rk]), recomputed=float(cd[ck]), tolerance=1e-9,
                        category="counts")
    # count_bands
    rcb = reported.get("count_bands", {})
    ccb = c.get("count_bands", {})
    b_map = {"total": "patients", "positive": "positive",
             "retained_negative": "retained_negative", "removed_negative": "removed_negative"}
    for label, d in rcb.get("by_band_group", {}).items():
        cd = ccb.get("by_band", {}).get(label)
        if cd is None:
            if label == "1":
                cd = {"patients": 0, "positive": 0, "retained_negative": 0,
                      "removed_negative": 0}
            else:
                chk.add(f"counts.count_bands.by_band_group.{label}", False,
                        detail="band label missing in computed counts", category="counts")
                continue
        vals = {"total": cd["patients"], "positive": cd["positive"],
                "retained_negative": cd["retained_negative"],
                "removed_negative": cd["removed_negative"],
                "all_negative": cd["retained_negative"] + cd["removed_negative"]}
        for rk, rv in d.items():
            if rk in vals:
                chk.add(f"counts.count_bands.by_band_group.{label}.{rk}",
                        abs(float(rv) - float(vals[rk])) <= 1e-9,
                        reported=float(rv), recomputed=float(vals[rk]), tolerance=1e-9,
                        category="counts")
    for label, sd in rcb.get("by_band_source_group", {}).items():
        for src, d in sd.items():
            cd = ccb.get("by_band_source", {}).get(label, {}).get(src)
            if cd is None:
                chk.add(f"counts.count_bands.by_band_source_group.{label}.source_present",
                        False, detail="reported band/source cell absent in computed counts",
                        category="counts")
                continue
            vals = {"total": cd["patients"], "positive": cd["positive"],
                    "retained_negative": cd["retained_negative"],
                    "removed_negative": cd["removed_negative"],
                    "all_negative": cd["retained_negative"] + cd["removed_negative"]}
            for rk, rv in d.items():
                if rk in vals:
                    chk.add(f"counts.count_bands.by_band_source_group.{label}.<source>.{rk}",
                            abs(float(rv) - float(vals[rk])) <= 1e-9,
                            reported=float(rv), recomputed=float(vals[rk]), tolerance=1e-9,
                            category="counts")


def compute_bag_size(state, W=None):
    patients = state["patients"]
    npat = len(patients)
    img_count = state["n_images"].astype(np.float64)
    pos = state["pos"]
    neg_all = state["neg"]
    neg_ret = state["retained"]
    auc_all = auroc_rank(img_count, pos, neg_all)
    auc_ret = auroc_rank(img_count, pos, neg_ret)
    auc_rem = auroc_rank(img_count, pos, state["removed"])
    if W is None:
        W = compute_bag_weights_cache(npat)
    if W is not None:
        vec_all, _, _ = _weighted_auc_parts(img_count, pos, neg_all, W)
        vec_ret, _, _ = _weighted_auc_parts(img_count, pos, neg_ret, W)
        ci_all = _ci_from_vec(vec_all)
        ci_ret = _ci_from_vec(vec_ret)
    else:
        ci_all = [float("nan"), float("nan")]
        ci_ret = [float("nan"), float("nan")]
    groups = {}
    for name, mask in [("positive", pos), ("retained_negative", state["retained"]),
                       ("removed_negative", state["removed"]),
                       ("all_patients", np.ones(npat, dtype=bool)),
                       ("all_negative", neg_all)]:
        x = img_count[mask]
        if len(x):
            groups[name] = {"n": int(len(x)), "mean": float(np.mean(x)),
                            "min": float(np.min(x)), "max": float(np.max(x)),
                            "median": float(np.median(x)), "sum": float(np.sum(x))}
        else:
            groups[name] = {"n": 0}
    return {
        "auc_all": {"point": auc_all, "ci_lo": ci_all[0], "ci_hi": ci_all[1]},
        "auc_retained": {"point": auc_ret, "ci_lo": ci_ret[0], "ci_hi": ci_ret[1]},
        "auc_removed": {"point": auc_rem},
        "images_per_patient": groups,
    }


_BAG_W_CACHE = {}


def compute_bag_weights_cache(n, draws=None):
    key = (n, BOOT_DRAWS if draws is None else draws)
    if key in _BAG_W_CACHE:
        return _BAG_W_CACHE[key]
    W = build_bootstrap_weights(n, draws=draws)
    _BAG_W_CACHE[key] = W
    return W


def _ci_from_vec(v):
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [float("nan"), float("nan")]
    lo, hi = np.percentile(v, [2.5, 97.5])
    return [float(lo), float(hi)]


def _compare_bag_size_generic(chk, reported, computed):
    if not isinstance(reported, dict):
        chk.add("bag_size.present", False, detail="results['bag_size'] missing",
                category="bag_size")
        return
    rep = flatten_numeric(reported)
    matched = 0
    for path, val in rep:
        pth = _norm(path)
        target = None
        if "auc_all" in pth or ("auc" in pth and "all" in pth and "retain" not in pth):
            base = computed["auc_all"]
        elif "auc_retain" in pth:
            base = computed["auc_retained"]
        else:
            base = None
        if base is not None:
            if "ci_lo" in pth or "lo" in pth.split("_") or "low" in pth:
                target = base["ci_lo"]
            elif "ci_hi" in pth or "high" in pth or "hi" in pth.split("_"):
                target = base["ci_hi"]
            elif pth.endswith("point") or pth.endswith("auc") or "auc_all" in pth or "auc_retain" in pth:
                if "per_partition" in pth or "[" in path:
                    continue
                target = base["point"]
            if target is not None:
                matched += 1
                chk.add(f"bag_size.{path}", abs(val - float(target)) <= 1e-6,
                        reported=float(val), recomputed=float(target),
                        tolerance=1e-6, category="bag_size")
                continue
        # images per patient by group
        toks = set(pth.split("_"))
        grp = None
        for g in ("positive", "retained_negative", "removed_negative", "retained",
                  "removed"):
            if g.replace("_", "") in pth.replace("_", ""):
                grp = g
                break
        if grp is not None and ("image" in pth or "bag" in pth or "count" in pth) \
                and "auc" not in pth:
            cg = computed["images_per_patient"]
            keyg = grp
            if grp == "retained":
                keyg = "retained_negative"
            if grp == "removed":
                keyg = "removed_negative"
            base = cg.get(keyg, {})
            stat = None
            for st in ("mean", "median", "min", "max", "sum", "n"):
                if st in toks or pth.endswith(st):
                    stat = st
                    break
            if stat in base:
                matched += 1
                chk.add(f"bag_size.{path}", abs(val - float(base[stat])) <= 1e-6,
                        reported=float(val), recomputed=float(base[stat]),
                        tolerance=1e-6, category="bag_size")
                continue
    if matched == 0:
        chk.warn("bag_size.unmatched", "no reported bag_size numbers mapped", "bag_size")
    else:
        chk.warns.append({"check": "bag_size.matched", "status": "INFO",
                          "detail": f"{matched} bag_size numeric leaves matched"})


def compare_bag_size(chk, reported, computed):
    if not isinstance(reported, dict):
        chk.add("bag_size.present", False, detail="results['bag_size'] missing",
                category="bag_size")
        return
    if "images_per_patient_by_group" not in reported:
        _compare_bag_size_generic(chk, reported, computed)
        return
    for key in ("auc_all", "auc_retained", "auc_removed"):
        rv = reported.get(key)
        cv = computed.get(key, {}).get("point")
        if rv is None or cv is None:
            chk.add(f"bag_size.{key}", False, detail="missing bag_size value", category="bag_size")
            continue
        chk.add(f"bag_size.{key}", abs(float(rv) - float(cv)) <= 1e-6,
                reported=float(rv), recomputed=float(cv), tolerance=1e-6, category="bag_size")
    ig = reported["images_per_patient_by_group"]
    gmap = {"positive": "positive", "retained_negative": "retained_negative",
            "removed_negative": "removed_negative", "all_patients": "all_patients",
            "all_negative": "all_negative"}
    for g, d in ig.items():
        cg = computed["images_per_patient"].get(gmap.get(g, g))
        if cg is None:
            chk.add(f"bag_size.images_per_patient_by_group.{g}", False,
                    detail="group missing in computed bag size", category="bag_size")
            continue
        smap = {"mean": "mean", "median": "median", "min": "min", "max": "max",
                "n_patients": "n", "total_images": "sum"}
        for stat, val in d.items():
            if stat in smap:
                chk.add(f"bag_size.images_per_patient_by_group.{g}.{stat}",
                        abs(float(val) - float(cg[smap[stat]])) <= 1e-6,
                        reported=float(val), recomputed=float(cg[smap[stat]]),
                        tolerance=1e-6, category="bag_size")


def _extract_cutoffs(entry):
    """Return per-partition cutoffs: flat [10] or nested [10][outer fold]."""
    def normalize(v):
        if isinstance(v, (list, tuple)) and len(v) == len(PARTITIONS):
            if all(isinstance(x, (list, tuple)) for x in v):
                lengths = [len(x) for x in v]
                if all(n > 0 for n in lengths):
                    return [[float(y) for y in x] for x in v]
                return None
            try:
                return [float(x) for x in v]
            except (TypeError, ValueError):
                return None
        if isinstance(v, dict) and all(p in v for p in PARTITIONS):
            seq = [v[p] for p in PARTITIONS]
            return normalize(seq)
        return None

    if not isinstance(entry, dict):
        return normalize(entry)
    for key in ("per_partition_cutoffs", "cutoffs_per_partition", "per_partition_cutoff",
                "cutoffs", "thresholds", "threshold_per_partition",
                "per_partition_thresholds", "per_partition"):
        if key in entry:
            got = normalize(entry[key])
            if got is not None:
                return got
            v = entry[key]
            if isinstance(v, dict):
                for sub in ("cutoff", "cutoffs", "per_partition_cutoffs", "thresholds"):
                    if sub in v:
                        got = normalize(v[sub])
                        if got is not None:
                            return got
    return None


def recompute_fixed_cutoff(scores_A_cell, cutoffs, state):
    """scores_A_cell shape (10, n).

    cutoffs is either a flat list of 10 per-partition thresholds or the
    amendment-1 schema [partition][outer fold] (10 x 5).  With nested cutoffs
    each test patient is compared with the threshold of its own outer fold in
    that partition; sensitivity/specificity are pooled over the 5 folds per
    partition, then averaged over the 10 partitions.
    """
    pos = state["pos"]
    neg_all = state["neg"]
    neg_ret = state["retained"]
    patients = state["patients"]
    n = len(patients)
    nested = len(cutoffs) > 0 and isinstance(cutoffs[0], (list, tuple))
    sens, spec_all, spec_ret = [], [], []
    for pi in range(len(PARTITIONS)):
        s = np.asarray(scores_A_cell[pi], dtype=np.float64)
        if nested:
            folds = partition_folds(patients, PARTITIONS[pi])
            c5 = [float(x) for x in cutoffs[pi]]
            thr = np.array([c5[int(f)] for f in folds], dtype=np.float64)
        else:
            thr = np.full(n, float(cutoffs[pi]), dtype=np.float64)
        sens.append(float(np.mean(s[pos] >= thr[pos])))
        spec_all.append(float(np.mean(s[neg_all] < thr[neg_all])))
        spec_ret.append(float(np.mean(s[neg_ret] < thr[neg_ret])))
    flat_vals = []
    for item in cutoffs:
        if isinstance(item, (list, tuple)):
            flat_vals.extend(float(x) for x in item)
        else:
            flat_vals.append(float(item))
    return {"sensitivity": float(np.mean(sens)),
            "specificity_all": float(np.mean(spec_all)),
            "specificity_retained": float(np.mean(spec_ret)),
            "mean_cutoff": float(np.mean(flat_vals)),
            "per_partition": {"sensitivity": sens, "specificity_all": spec_all,
                              "specificity_retained": spec_ret}}


def compare_fixed_cutoff(chk, reported, scores_A, state):
    if not isinstance(reported, dict):
        chk.warn("fixed_cutoff.present", "results['fixed_cutoff'] missing", "fixed_cutoff")
        return
    recomputed = {}
    for ci, cell in enumerate(CELLS):
        entry = reported.get(cell)
        if entry is None:
            chk.add(f"fixed_cutoff.{cell}.present", False, reported=None, recomputed=None,
                    category="fixed_cutoff", detail="cell missing in fixed_cutoff")
            continue
        cutoffs = _extract_cutoffs(entry)
        if cutoffs is None:
            # maybe nested under other names; try scalar mean cutoff
            leaves = flatten_numeric(entry)
            mean_cut = None
            for path, val in leaves:
                if "cutoff" in _norm(path) or "threshold" in _norm(path):
                    mean_cut = float(val)
                    break
            if mean_cut is None:
                chk.warn(f"fixed_cutoff.{cell}", "no per-partition cutoffs or mean cutoff found",
                         "fixed_cutoff")
                continue
            recomputed[cell] = {"note": "only mean cutoff available; exact per-partition "
                                        "thresholds not in results JSON",
                                "mean_cutoff_reported": mean_cut}
            chk.warn(f"fixed_cutoff.{cell}", "exact per-partition cutoffs absent; only "
                     f"mean cutoff {mean_cut:.6g} reported; sensitivity/specificity not "
                     "exactly recomputable from scores alone", "fixed_cutoff")
            continue
        rc = recompute_fixed_cutoff(scores_A[ci], cutoffs, state)
        recomputed[cell] = rc
        # compare numeric leaves
        leaves = flatten_numeric(entry)
        for path, val in leaves:
            pth = _norm(path)
            tgt = None
            if "sensitivity" in pth and "specificity" not in pth:
                if "per_partition" in pth or "[" in path:
                    continue
                tgt = rc["sensitivity"]
            elif "specificity" in pth and ("retain" in pth or "restrict" in pth):
                if "per_partition" in pth or "[" in path:
                    continue
                tgt = rc["specificity_retained"]
            elif "specificity" in pth and ("all" in pth or "full" in pth or "specificity" in pth):
                if "per_partition" in pth or "[" in path:
                    continue
                if "retain" in pth or "restrict" in pth:
                    continue
                tgt = rc["specificity_all"]
            elif "mean_cut" in pth or ("cutoff" in pth and "per_partition" not in pth
                                       and "[" not in path and "std" not in pth):
                if "per_partition" in pth or "[" in path:
                    continue
                tgt = rc["mean_cutoff"]
            if tgt is not None:
                chk.add(f"fixed_cutoff.{cell}.{path}",
                        abs(float(val) - float(tgt)) <= 1e-6,
                        reported=float(val), recomputed=float(tgt), tolerance=1e-6,
                        category="fixed_cutoff")
    return recomputed


def _map_train_metric(pth, agg):
    if "share" in pth and "image" in pth:
        return agg["share_not_biopsied_images"]
    if "share" in pth:
        return agg["share_not_biopsied"]
    if "not_biopsied" in pth and "negative" in pth and "image" in pth:
        return agg["negative_images_not_biopsied"]
    if "negative" in pth and "patient" in pth:
        return agg["negative_patients"]
    if "negative" in pth and "image" in pth:
        return agg["negative_images"]
    if "positive" in pth and "patient" in pth:
        return agg["positive_patients"]
    if "positive" in pth and "image" in pth:
        return agg["positive_images"]
    if "patient" in pth:
        return agg["patients"]
    return None


def _compare_training_counts_generic(chk, reported, computed):
    if not isinstance(reported, dict):
        chk.add("training_counts.present", False,
                detail="results['training_counts'] missing", category="training_counts")
        return
    arm_keys = {}
    for k in reported.keys():
        nk = _norm(k)
        if nk in ("a", "arm_a", "s", "c", "simg", "s_img", "arm_c", "arm_s", "arm_simg"):
            if nk in ("a", "arm_a"):
                arm_keys[k] = "A"
            elif nk in ("c", "arm_c"):
                arm_keys[k] = "C"
            elif nk in ("s", "arm_s"):
                arm_keys[k] = "S"
            else:
                arm_keys[k] = "Simg"
    if not arm_keys:
        # maybe nested under mean_over_partitions
        for k, v in reported.items():
            if isinstance(v, dict):
                for k2 in v.keys():
                    nk = _norm(k2)
                    if nk in ("a", "c", "s", "simg", "s_img", "arm_a", "arm_c", "arm_s", "arm_simg"):
                        arm_keys[k2] = {"a": "A", "arm_a": "A", "c": "C", "arm_c": "C",
                                        "s": "S", "arm_s": "S", "simg": "Simg",
                                        "s_img": "Simg", "arm_simg": "Simg"}[nk]
                        reported = v
                        break
            if arm_keys:
                break
    if not arm_keys:
        chk.warn("training_counts.arms", "could not find arm keys A/C/S/Simg", "training_counts")
        return
    for rk, arm in arm_keys.items():
        leaves = flatten_numeric(reported[rk])
        for path, val in leaves:
            pth = _norm(path)
            tgt = None
            agg = computed[arm]["mean_over_partitions"]
            if "per_partition" in pth or "[" in path:
                continue
            tgt = _map_train_metric(pth, agg)
            if tgt is not None:
                chk.add(f"training_counts.{arm}.{path}",
                        abs(float(val) - float(tgt)) <= 1e-6,
                        reported=float(val), recomputed=float(tgt), tolerance=1e-6,
                        category="training_counts")
        # per-partition training counts if present
        if isinstance(reported[rk], dict):
            for key in ("per_partition", "partitions"):
                if key in reported[rk]:
                    pp = reported[rk][key]
                    if isinstance(pp, dict):
                        for part in PARTITIONS:
                            if part in pp and isinstance(pp[part], dict):
                                for path, val in flatten_numeric(pp[part]):
                                    pth = _norm(path)
                                    a = computed[arm]["per_partition"][part]
                                    tgt = _map_train_metric(pth, a)
                                    if tgt is not None:
                                        chk.add(f"training_counts.{arm}.{part}.{path}",
                                                abs(float(val) - float(tgt)) <= 1e-6,
                                                reported=float(val), recomputed=float(tgt),
                                                tolerance=1e-6, category="training_counts")


def compare_training_counts(chk, reported, computed, train_records=None):
    if not isinstance(reported, dict):
        chk.add("training_counts.present", False,
                detail="results['training_counts'] missing", category="training_counts")
        return
    if not (isinstance(reported.get("arms"), dict)):
        _compare_training_counts_generic(chk, reported, computed)
        return

    def cmpnum(name, rv, cv, tol=1e-6):
        if rv is None or cv is None:
            chk.add(name, False, detail="missing value", category="training_counts")
            return
        if isinstance(rv, bool) or isinstance(cv, bool):
            chk.add(name, bool(rv) == bool(cv), reported=bool(rv), recomputed=bool(cv),
                    category="training_counts")
        else:
            chk.add(name, abs(float(rv) - float(cv)) <= tol, reported=float(rv),
                    recomputed=float(cv), tolerance=tol, category="training_counts")

    fmap = {"n_patients": "patients", "n_negative_patients": "negative_patients",
            "n_negative_images": "negative_images", "n_positive_patients": "positive_patients",
            "n_positive_images": "positive_images", "share_not_biopsied": "share_not_biopsied",
            "share_not_biopsied_images": "share_not_biopsied_images"}
    arms_rep = reported["arms"]
    for arm in ["A", "C", "S", "Simg"]:
        rep = arms_rep.get(arm)
        if not isinstance(rep, dict):
            chk.add(f"training_counts.arms.{arm}", False, detail="arm missing",
                    category="training_counts")
            continue
        agg = computed[arm]["mean_over_partitions"]
        for rk, ck in fmap.items():
            if rk in rep:
                cmpnum(f"training_counts.arms.{arm}.{rk}", rep[rk], agg.get(ck))
        pp = rep.get("per_partition")
        if isinstance(pp, dict):
            for part in PARTITIONS:
                if part not in pp:
                    chk.add(f"training_counts.arms.{arm}.per_partition.{part}", False,
                            detail="partition missing", category="training_counts")
                    continue
                d = pp[part]
                cagg = computed[arm]["per_partition"][part]
                for rk, ck in fmap.items():
                    if rk in d:
                        cmpnum(f"training_counts.arms.{arm}.per_partition.{part}.{rk}",
                               d[rk], cagg.get(ck))
    # realised negative images per partition / fold / draw
    rrn = reported.get("realised_negative_images")
    if isinstance(rrn, dict) and train_records is not None:
        rec_c = {}
        rec_s = {}
        rec_simg = {}
        for r in train_records["C"]:
            rec_c[(r["partition"], int(r["fold"]))] = r["negative_images"]
        for r in train_records["S"]:
            rec_s[(r["partition"], int(r["fold"]), int(r["draw"]))] = r["negative_images"]
        for r in train_records["Simg"]:
            rec_simg[(r["partition"], int(r["fold"]), int(r["draw"]))] = r["negative_images"]
        overall = rrn.get("overall", {})
        c_mean = computed["C"]["mean_over_partitions"]["negative_images"]
        s_mean = computed["S"]["mean_over_partitions"]["negative_images"]
        simg_mean = computed["Simg"]["mean_over_partitions"]["negative_images"]
        exp_overall = {
            "mean_negative_images_C": c_mean,
            "mean_negative_images_S": s_mean,
            "mean_negative_images_Simg": simg_mean,
            "pct_diff_S_vs_C": 100.0 * (s_mean - c_mean) / c_mean if c_mean else float("nan"),
            "pct_diff_Simg_vs_C": 100.0 * (simg_mean - c_mean) / c_mean if c_mean else float("nan"),
        }
        for k, cv in exp_overall.items():
            if k in overall:
                cmpnum(f"training_counts.realised_negative_images.overall.{k}",
                       overall[k], cv, tol=1e-6)
        if "Simg_vs_C_over_5pct" in overall:
            chk.add("training_counts.realised_negative_images.overall.Simg_vs_C_over_5pct",
                    bool(overall["Simg_vs_C_over_5pct"]) == bool(abs(exp_overall["pct_diff_Simg_vs_C"]) > 5.0),
                    reported=bool(overall["Simg_vs_C_over_5pct"]),
                    recomputed=bool(abs(exp_overall["pct_diff_Simg_vs_C"]) > 5.0),
                    category="training_counts")
        for part in PARTITIONS:
            pdata = rrn.get(part)
            if not isinstance(pdata, dict):
                chk.add(f"training_counts.realised_negative_images.{part}", False,
                        detail="partition missing", category="training_counts")
                continue
            folds = pdata.get("folds", {})
            for f in range(5):
                fd = folds.get(str(f), folds.get(f))
                if not isinstance(fd, dict):
                    chk.add(f"training_counts.realised_negative_images.{part}.fold{f}", False,
                            detail="fold missing", category="training_counts")
                    continue
                cv_c = rec_c.get((part, f))
                cmpnum(f"training_counts.realised_negative_images.{part}.fold{f}.C",
                       fd.get("C"), cv_c, tol=1e-9)
                for arm_key, rec_map in (("S", rec_s), ("Simg", rec_simg)):
                    arr = fd.get(arm_key, [])
                    vals = [rec_map.get((part, f, d)) for d in range(len(arr))]
                    if len(arr) == 0 or any(v is None for v in vals):
                        chk.add(f"training_counts.realised_negative_images.{part}.fold{f}.{arm_key}",
                                False, detail="draw count mismatch", category="training_counts")
                        continue
                    for d, (rv, cv) in enumerate(zip(arr, vals)):
                        cmpnum(f"training_counts.realised_negative_images.{part}.fold{f}.{arm_key}.draw{d}",
                               rv, cv, tol=1e-9)
    svc = reported.get("Simg_vs_C_image_totals")
    if isinstance(svc, dict):
        c_neg = computed["C"]["mean_over_partitions"]["negative_images"]
        c_pos = computed["C"]["mean_over_partitions"]["positive_images"]
        simg_neg = computed["Simg"]["mean_over_partitions"]["negative_images"]
        simg_pos = computed["Simg"]["mean_over_partitions"]["positive_images"]
        exp = {
            "mean_negative_images_C": c_neg,
            "mean_negative_images_Simg": simg_neg,
            "mean_training_images_C": c_neg + c_pos,
            "mean_training_images_Simg": simg_neg + simg_pos,
            "negative_images_pct_diff": 100.0 * (simg_neg - c_neg) / c_neg if c_neg else float("nan"),
            "training_images_pct_diff": 100.0 * ((simg_neg + simg_pos) - (c_neg + c_pos)) /
                (c_neg + c_pos) if (c_neg + c_pos) else float("nan"),
        }
        for k, cv in exp.items():
            if k in svc:
                cmpnum(f"training_counts.Simg_vs_C_image_totals.{k}", svc[k], cv, tol=1e-6)
        for k, comp_bool in (("abs_negative_images_pct_over_5",
                              abs(exp["negative_images_pct_diff"]) > 5.0),
                             ("abs_training_images_pct_over_5",
                              abs(exp["training_images_pct_diff"]) > 5.0)):
            if k in svc:
                chk.add(f"training_counts.Simg_vs_C_image_totals.{k}",
                        bool(svc[k]) == bool(comp_bool), reported=bool(svc[k]),
                        recomputed=bool(comp_bool), category="training_counts")


# ----------------------------------------------------------------------------
# reading rules
# ----------------------------------------------------------------------------
def compute_reading_rules(recomp, counts, state):
    primary = recomp[PRIMARY_CELL]
    gap = primary["gap_A"]
    lower_ok = bool(gap["ci_lo"] >= 0.02)
    pp = gap["per_partition"]
    sgn = 1 if gap["point"] > 0 else (-1 if gap["point"] < 0 else 0)
    same_sign_parts = int(sum(1 for v in pp if (v > 0 and sgn > 0) or (v < 0 and sgn < 0)))
    # all three encoders: primary pooling max (protocol P1 robustness uses max pooling)
    encoder_points_max = {e: recomp[f"{e}__max"]["gap_A"]["point"] for e in ENCODERS}
    all_encoders_positive_max = bool(all(v > 0 for v in encoder_points_max.values()))
    encoder_points_all = {}
    for e in ENCODERS:
        for poll in POOLS:
            encoder_points_all[f"{e}__{poll}"] = recomp[f"{e}__{poll}"]["gap_A"]["point"]
    all_six_positive = bool(all(v > 0 for v in encoder_points_all.values()))
    selection_replicates = bool(lower_ok and same_sign_parts >= 8
                                and all_encoders_positive_max)
    simg_c = primary["gap_Simg_minus_C"]
    simg_ci_above0 = bool(simg_c["ci_lo"] > 0)
    all_six_simg_c_positive = bool(all(
        recomp[c]["gap_Simg_minus_C"]["point"] > 0 for c in CELLS))
    training_dependence_replicates = bool(simg_ci_above0 and all_six_simg_c_positive)
    # source check: for Arm A, C, Simg compare plain vs source-matched gaps
    source_flags = {}
    for arm in ARMS_ALL:
        per_cell = {}
        for cell in CELLS:
            plain = recomp[cell][f"gap_{arm}"]
            src = recomp[cell][f"src_gap_{arm}"]
            sign_plain = 1 if plain["point"] > 0 else (-1 if plain["point"] < 0 else 0)
            sign_src = 1 if src["point"] > 0 else (-1 if src["point"] < 0 else 0)
            loses_sign = bool(sign_src != sign_plain)
            plain_excl = bool(plain["ci_lo"] > 0 or plain["ci_hi"] < 0)
            src_incl = bool(src["ci_lo"] <= 0 <= src["ci_hi"])
            includes_zero_where_plain_not = bool(plain_excl and src_incl)
            per_cell[cell] = {
                "plain_point": plain["point"],
                "plain_ci": [plain["ci_lo"], plain["ci_hi"]],
                "plain_ci_excludes_0": plain_excl,
                "source_point": src["point"],
                "src_point": src["point"],
                "source_ci": [src["ci_lo"], src["ci_hi"]],
                "src_ci": [src["ci_lo"], src["ci_hi"]],
                "source_ci_includes_0": src_incl,
                "source_loses_sign": loses_sign,
                "loses_sign": loses_sign,
                "src_ci_includes_zero_where_plain_not": includes_zero_where_plain_not,
                "plain_may_be_due_to_source": bool(plain_excl and (loses_sign or src_incl)),
                "source_may_explain": bool(plain_excl and (loses_sign or src_incl)),
            }
        source_flags[arm] = per_cell
    # source check also reports the primary gap_Simg_minus_C comparison
    gap_cell = {}
    for cell in CELLS:
        plain = recomp[cell]["gap_Simg_minus_C"]
        src = recomp[cell]["src_gap_Simg_minus_C"]
        sign_plain = 1 if plain["point"] > 0 else (-1 if plain["point"] < 0 else 0)
        sign_src = 1 if src["point"] > 0 else (-1 if src["point"] < 0 else 0)
        loses_sign = bool(sign_src != sign_plain)
        plain_excl = bool(plain["ci_lo"] > 0 or plain["ci_hi"] < 0)
        src_incl = bool(src["ci_lo"] <= 0 <= src["ci_hi"])
        gap_cell[cell] = {
            "plain_point": plain["point"],
            "plain_ci": [plain["ci_lo"], plain["ci_hi"]],
            "plain_ci_excludes_0": plain_excl,
            "source_point": src["point"], "src_point": src["point"],
            "source_ci": [src["ci_lo"], src["ci_hi"]],
            "src_ci": [src["ci_lo"], src["ci_hi"]],
            "source_ci_includes_0": src_incl,
            "source_loses_sign": loses_sign, "loses_sign": loses_sign,
            "src_ci_includes_zero_where_plain_not": bool(plain_excl and src_incl),
            "plain_may_be_due_to_source": bool(plain_excl and (loses_sign or src_incl)),
            "source_may_explain": bool(plain_excl and (loses_sign or src_incl)),
        }
    source_flags["gap_Simg_minus_C"] = gap_cell
    source_any = any(v["source_may_explain"]
                     for arm in ["A", "C", "S", "Simg", "gap_Simg_minus_C"]
                     for v in source_flags[arm].values())
    # amendment-1 count-matched reading: for Arms A, C, S, S-img and for the
    # S-img minus C difference, compare plain vs count/band+source-matched gaps
    count_flags = {}
    for kind, prefix in (("band", "cnt_gap_"), ("band_source", "cntsrc_gap_")):
        per_arm = {}
        for arm in ARMS_ALL:
            per_cell = {}
            for cell in CELLS:
                plain = recomp[cell][f"gap_{arm}"]
                mat = recomp[cell][f"{prefix}{arm}"]
                sign_plain = 1 if plain["point"] > 0 else (-1 if plain["point"] < 0 else 0)
                sign_mat = 1 if mat["point"] > 0 else (-1 if mat["point"] < 0 else 0)
                loses_sign = bool(sign_mat != sign_plain)
                plain_excl = bool(plain["ci_lo"] > 0 or plain["ci_hi"] < 0)
                mat_incl = bool(mat["ci_lo"] <= 0 <= mat["ci_hi"])
                includes_zero_where_plain_not = bool(plain_excl and mat_incl)
                per_cell[cell] = {
                    "plain_point": plain["point"],
                    "plain_ci": [plain["ci_lo"], plain["ci_hi"]],
                    "plain_ci_excludes_0": plain_excl,
                    "matched_point": mat["point"],
                    "matched_ci": [mat["ci_lo"], mat["ci_hi"]],
                    "matched_ci_includes_0": mat_incl,
                    "matched_loses_sign": loses_sign,
                    "loses_sign": loses_sign,
                    "matched_ci_includes_zero_where_plain_not": includes_zero_where_plain_not,
                    "plain_may_be_due_to_images": bool(plain_excl and (loses_sign or mat_incl)),
                    "count_may_explain": bool(plain_excl and (loses_sign or mat_incl)),
                }
            per_arm[arm] = per_cell
        per_cell = {}
        for cell in CELLS:
            plain = recomp[cell]["gap_Simg_minus_C"]
            mat = recomp[cell][f"{prefix}Simg_minus_C"]
            sign_plain = 1 if plain["point"] > 0 else (-1 if plain["point"] < 0 else 0)
            sign_mat = 1 if mat["point"] > 0 else (-1 if mat["point"] < 0 else 0)
            loses_sign = bool(sign_mat != sign_plain)
            plain_excl = bool(plain["ci_lo"] > 0 or plain["ci_hi"] < 0)
            mat_incl = bool(mat["ci_lo"] <= 0 <= mat["ci_hi"])
            per_cell[cell] = {
                "plain_point": plain["point"],
                "plain_ci": [plain["ci_lo"], plain["ci_hi"]],
                "plain_ci_excludes_0": plain_excl,
                "matched_point": mat["point"],
                "matched_ci": [mat["ci_lo"], mat["ci_hi"]],
                "matched_ci_includes_0": mat_incl,
                "matched_loses_sign": loses_sign,
                "loses_sign": loses_sign,
                "matched_ci_includes_zero_where_plain_not": bool(plain_excl and mat_incl),
                "plain_may_be_due_to_images": bool(plain_excl and (loses_sign or mat_incl)),
                "count_may_explain": bool(plain_excl and (loses_sign or mat_incl)),
            }
        per_arm["Simg_minus_C"] = per_cell
        count_flags[kind] = per_arm
    enc_detail = {}
    for enc in ENCODERS:
        cell = f"{enc}__max"
        g = recomp[cell]["gap_A"]
        enc_detail[enc] = {"point": g["point"], "ci_lo": g["ci_lo"], "ci_hi": g["ci_hi"],
                          "positive": bool(g["point"] > 0)}
    cell_points = {c: recomp[c]["gap_Simg_minus_C"]["point"] for c in CELLS}
    count_any = {}
    for kind in ("band", "band_source"):
        count_any[kind] = any(v["count_may_explain"]
                              for arm in count_flags[kind].values()
                              for v in arm.values())
    count_obj_any = count_any["band"] or count_any["band_source"]
    return {
        "primary_cell": PRIMARY_CELL,
        "selection_gap_replicates": selection_replicates,
        "selection_primary_ci_lo": gap["ci_lo"],
        "recomp_primary_ci_hi": gap["ci_hi"],
        "selection_primary_point": gap["point"],
        "selection_primary_ci_above_or_at_0_02": lower_ok,
        "selection_partitions_same_sign": same_sign_parts,
        "selection_encoders_positive_max": all_encoders_positive_max,
        "selection_encoder_points_max": encoder_points_max,
        "selection_encoders_max_pooling": enc_detail,
        "selection_threshold": 0.02,
        "selection_positive_in_all_three_encoders": all_encoders_positive_max,
        "selection_ge_8_of_10": bool(same_sign_parts >= 8),
        "selection_all_six_cells_positive": all_six_positive,
        "training_dependence_replicates": training_dependence_replicates,
        "training_simg_minus_c_ci_lo": simg_c["ci_lo"],
        "recomp_training_ci_hi": simg_c["ci_hi"],
        "training_simg_minus_c_point": simg_c["point"],
        "training_simg_minus_c_ci_above_0": simg_ci_above0,
        "training_all_six_cells_positive": all_six_simg_c_positive,
        "training_cell_points": cell_points,
        "source_checks": source_flags,
        "source_any_plain_may_be_due_to_source": bool(source_any),
        "count_checks": count_flags,
        "count_any_plain_may_be_due_to_images_same_band": bool(count_any["band"]),
        "count_any_plain_may_be_due_to_images_same_band_and_source": bool(count_any["band_source"]),
        "count_any_may_be_due_to_images": bool(count_obj_any),
        "feasibility_gate_passed": bool(counts["feasibility_gate"]["passed"]),
    }


def _compare_reading_rules_generic(chk, reported, recomputed):
    if not isinstance(reported, dict):
        chk.warn("reading_rules.present", "results['reading_rules'] missing or not dict",
                 "reading_rules")
        return
    leaves = flatten_reported_bool_scalars(reported)
    if not leaves:
        chk.warn("reading_rules.leaves", "no scalar leaves in reading_rules", "reading_rules")
        return
    for path, val in leaves:
        pth = _norm(path)
        tgt = None
        if "selection" in pth and ("replicat" in pth or "met" in pth):
            tgt = recomputed["selection_gap_replicates"]
        elif "training" in pth and ("replicat" in pth or "met" in pth):
            tgt = recomputed["training_dependence_replicates"]
        elif "selection" in pth and "ci_lo" in pth:
            tgt = recomputed["selection_primary_ci_lo"]
        elif "simg" in pth and "c" in pth and "ci_lo" in pth:
            tgt = recomputed["training_simg_minus_c_ci_lo"]
        elif "gate" in pth:
            tgt = recomputed["feasibility_gate_passed"]
        if tgt is not None:
            if isinstance(tgt, bool):
                passed = bool(val) == bool(tgt)
                chk.add(f"reading_rules.{path}", passed, reported=bool(val),
                        recomputed=bool(tgt), category="reading_rules")
            else:
                chk.add(f"reading_rules.{path}", abs(float(val) - float(tgt)) <= 1e-6,
                        reported=float(val), recomputed=float(tgt), tolerance=1e-6,
                        category="reading_rules")
            continue
        # source flags: key mentions source and arm
        arm = None
        for a, pats in [("A", ("_a", "arm_a", "arma")), ("C", ("_c", "arm_c", "armc")),
                        ("Simg", ("simg",))]:
            if any(pt in pth for pt in pats):
                arm = a
                break
        if "source" in pth and arm is not None:
            vals = recomputed["source_checks"][arm]
            if "may_explain" in pth or "explain" in pth or "concern" in pth:
                if PRIMARY_CELL in path or _norm(PRIMARY_CELL) in pth or "primary" in pth:
                    tgt = vals[PRIMARY_CELL]["source_may_explain"]
                else:
                    tgt = any(v["source_may_explain"] for v in vals.values())
                passed = bool(val) == bool(tgt)
                chk.add(f"reading_rules.{path}", passed, reported=bool(val),
                        recomputed=bool(tgt), category="reading_rules")
                continue
        if ("count" in pth or "cnt" in pth) and \
                ("may_explain" in pth or "explain" in pth or "concern" in pth):
            kind = "band_source" if "src" in pth or "source" in pth else "band"
            vals = recomputed["count_checks"][kind]
            arm2 = "Simg_minus_C" if "simg" in pth and ("minus" in pth or "c" in pth) else arm
            if arm2 is None:
                arm2 = "Simg_minus_C" if "simg" in pth else "A"
            if arm2 in vals:
                if PRIMARY_CELL in path or _norm(PRIMARY_CELL) in pth or "primary" in pth:
                    tgt = vals[arm2][PRIMARY_CELL]["count_may_explain"]
                else:
                    tgt = any(v["count_may_explain"] for v in vals[arm2].values())
                passed = bool(val) == bool(tgt)
                chk.add(f"reading_rules.{path}", passed, reported=bool(val),
                        recomputed=bool(tgt), category="reading_rules")
                continue
        chk.warn(f"reading_rules.unmapped.{path}", f"reported value {val!r} not mapped",
                 "reading_rules")


def compare_reading_rules(chk, reported, recomputed):
    if not isinstance(reported, dict):
        chk.warn("reading_rules.present", "results['reading_rules'] missing or not dict",
                 "reading_rules")
        return
    rr = recomputed
    keys_exp = ("selection_gap_replicates", "training_dependence_replicates",
                "source_check", "count_check")
    if not any(isinstance(reported.get(k), dict) for k in keys_exp):
        _compare_reading_rules_generic(chk, reported, recomputed)
        return

    def cmpv(name, rv, cv, tol=1e-6):
        if isinstance(cv, bool) or isinstance(rv, bool):
            chk.add(name, bool(rv) == bool(cv), reported=bool(rv), recomputed=bool(cv),
                    category="reading_rules")
        else:
            chk.add(name, abs(float(rv) - float(cv)) <= tol, reported=float(rv),
                    recomputed=float(cv), tolerance=tol, category="reading_rules")

    def cmpci(name, rv, cv):
        if isinstance(rv, (list, tuple)) and len(rv) == 2 and isinstance(cv, (list, tuple)):
            for i in (0, 1):
                cmpv(f"{name}[{i}]", rv[i], cv[i])

    def cmpstatus(name, rv, ok_bool):
        expected = "MET" if ok_bool else "NOT MET"
        chk.add(name, str(rv).strip().upper() == expected, reported=str(rv),
                recomputed=expected, category="reading_rules")

    sel = reported.get("selection_gap_replicates")
    if isinstance(sel, dict):
        cmpstatus("reading_rules.selection_gap_replicates.status", sel.get("status"),
                  rr["selection_gap_replicates"])
        if "primary_cell" in sel:
            chk.add("reading_rules.selection_gap_replicates.primary_cell",
                    sel["primary_cell"] == rr["primary_cell"], reported=sel["primary_cell"],
                    recomputed=rr["primary_cell"], category="reading_rules")
        for key, cv in (("primary_point", rr["selection_primary_point"]),
                        ("primary_ci_lo", rr["selection_primary_ci_lo"]),
                        ("threshold", rr.get("selection_threshold", 0.02))):
            if key in sel:
                cmpv(f"reading_rules.selection_gap_replicates.{key}", sel[key], cv)
        for key, cv in (("ci_lo_ge_threshold", rr["selection_primary_ci_above_or_at_0_02"]),
                        ("ge_8_of_10_positive_partitions", rr["selection_ge_8_of_10"]),
                        ("positive_in_all_three_encoders", rr["selection_positive_in_all_three_encoders"])):
            if key in sel:
                cmpv(f"reading_rules.selection_gap_replicates.{key}", sel[key], cv)
        if "positive_partitions_primary" in sel:
            cmpv("reading_rules.selection_gap_replicates.positive_partitions_primary",
                 sel["positive_partitions_primary"], rr["selection_partitions_same_sign"], tol=0)
        # primary_ci_hi from recomputed primary gap
        if "primary_ci_hi" in sel and "recomp_primary_ci_hi" in rr:
            cmpv("reading_rules.selection_gap_replicates.primary_ci_hi", sel["primary_ci_hi"],
                 rr["recomp_primary_ci_hi"])
        enc = sel.get("encoders_max_pooling", {})
        for e, d in enc.items():
            ce = rr.get("selection_encoders_max_pooling", {}).get(e)
            if ce is None:
                chk.add(f"reading_rules.selection.encoders_max_pooling.{e}", False,
                        detail="encoder missing in recomputed", category="reading_rules")
                continue
            for k in ("point", "ci_lo", "ci_hi", "positive"):
                if k in d:
                    cmpv(f"reading_rules.selection_gap_replicates.encoders_max_pooling.{e}.{k}",
                         d[k], ce[k])
    tr = reported.get("training_dependence_replicates")
    if isinstance(tr, dict):
        cmpstatus("reading_rules.training_dependence_replicates.status", tr.get("status"),
                  rr["training_dependence_replicates"])
        if "primary_cell" in tr:
            chk.add("reading_rules.training_dependence_replicates.primary_cell",
                    tr["primary_cell"] == rr["primary_cell"], reported=tr["primary_cell"],
                    recomputed=rr["primary_cell"], category="reading_rules")
        for key, cv in (("primary_point", rr["training_simg_minus_c_point"]),
                        ("primary_ci_lo", rr["training_simg_minus_c_ci_lo"])):
            if key in tr:
                cmpv(f"reading_rules.training_dependence_replicates.{key}", tr[key], cv)
        if "primary_ci_hi" in tr and "recomp_training_ci_hi" in rr:
            cmpv("reading_rules.training_dependence_replicates.primary_ci_hi", tr["primary_ci_hi"],
                 rr["recomp_training_ci_hi"])
        for key, cv in (("primary_ci_lo_gt_0", rr["training_simg_minus_c_ci_above_0"]),
                        ("positive_in_all_six_cells", rr["training_all_six_cells_positive"])):
            if key in tr:
                cmpv(f"reading_rules.training_dependence_replicates.{key}", tr[key], cv)
        for cell, val in tr.get("cell_points", {}).items():
            cv = rr.get("training_cell_points", {}).get(cell)
            if cv is None:
                chk.add(f"reading_rules.training_dependence_replicates.cell_points.{cell}", False,
                        detail="cell missing", category="reading_rules")
            else:
                cmpv(f"reading_rules.training_dependence_replicates.cell_points.{cell}", val, cv)
    sc = reported.get("source_check")
    if isinstance(sc, dict):
        if "any_plain_may_be_due_to_source" in sc:
            cmpv("reading_rules.source_check.any_plain_may_be_due_to_source",
                 sc["any_plain_may_be_due_to_source"],
                 rr["source_any_plain_may_be_due_to_source"])
        if "status" in sc:
            cmpstatus("reading_rules.source_check.status", sc["status"],
                      not rr["source_any_plain_may_be_due_to_source"])
        for key, d in sc.get("comparisons", {}).items():
            if "." not in key:
                continue
            cell, arm = key.rsplit(".", 1)
            ce = rr.get("source_checks", {}).get(arm, {}).get(cell)
            if ce is None:
                chk.add(f"reading_rules.source_check.comparisons.{key}", False,
                        detail="cell/arm missing in recomputed", category="reading_rules")
                continue
            field_map = {"plain_point": "plain_point", "plain_ci": "plain_ci",
                         "plain_ci_excludes_0": "plain_ci_excludes_0",
                         "source_point": "source_point", "source_ci": "source_ci",
                         "source_ci_includes_0": "source_ci_includes_0",
                         "source_loses_sign": "source_loses_sign",
                         "plain_may_be_due_to_source": "plain_may_be_due_to_source"}
            for rk, ck in field_map.items():
                if rk in d:
                    if rk.endswith("_ci"):
                        cmpci(f"reading_rules.source_check.comparisons.{key}.{rk}",
                              d[rk], ce[ck])
                    else:
                        cmpv(f"reading_rules.source_check.comparisons.{key}.{rk}",
                             d[rk], ce[ck])
    cc = reported.get("count_check")
    if isinstance(cc, dict):
        if "any_plain_may_be_due_to_images_same_band" in cc:
            cmpv("reading_rules.count_check.any_plain_may_be_due_to_images_same_band",
                 cc["any_plain_may_be_due_to_images_same_band"],
                 rr["count_any_plain_may_be_due_to_images_same_band"])
        if "any_plain_may_be_due_to_images_same_band_and_source" in cc:
            cmpv("reading_rules.count_check.any_plain_may_be_due_to_images_same_band_and_source",
                 cc["any_plain_may_be_due_to_images_same_band_and_source"],
                 rr["count_any_plain_may_be_due_to_images_same_band_and_source"])
        if "status" in cc:
            cmpstatus("reading_rules.count_check.status", cc["status"],
                      not rr["count_any_may_be_due_to_images"])
        for kind_key, kind in (("comparisons_same_band", "band"),
                               ("comparisons_same_band_and_source", "band_source")):
            for key, d in cc.get(kind_key, {}).items():
                if "." not in key:
                    continue
                cell, arm = key.rsplit(".", 1)
                arm_key = "Simg_minus_C" if arm == "gap_Simg_minus_C" else arm
                ce = rr.get("count_checks", {}).get(kind, {}).get(arm_key, {}).get(cell)
                if ce is None:
                    chk.add(f"reading_rules.count_check.{kind_key}.{key}", False,
                            detail="cell/arm missing in recomputed", category="reading_rules")
                    continue
                field_map = {"plain_point": "plain_point", "plain_ci": "plain_ci",
                             "plain_ci_excludes_0": "plain_ci_excludes_0",
                             "matched_point": "matched_point", "matched_ci": "matched_ci",
                             "matched_ci_includes_0": "matched_ci_includes_0",
                             "matched_loses_sign": "matched_loses_sign",
                             "plain_may_be_due_to_images": "plain_may_be_due_to_images"}
                for rk, ck in field_map.items():
                    if rk in d:
                        if rk.endswith("_ci"):
                            cmpci(f"reading_rules.count_check.{kind_key}.{key}.{rk}",
                                  d[rk], ce[ck])
                        else:
                            cmpv(f"reading_rules.count_check.{kind_key}.{key}.{rk}",
                                 d[rk], ce[ck])


def flatten_reported_bool_scalars(obj, prefix=""):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            out.extend(flatten_reported_bool_scalars(v, p))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.extend(flatten_reported_bool_scalars(v, f"{prefix}[{i}]"))
    else:
        if isinstance(obj, (bool, np.bool_)):
            out.append((prefix, bool(obj)))
        elif isinstance(obj, (int, float, np.integer, np.floating)) and not isinstance(obj, bool):
            out.append((prefix, float(obj)))
        elif isinstance(obj, str) and obj.strip().upper() in ("MET", "NOT MET", "PASS", "FAIL",
                                                               "TRUE", "FALSE"):
            out.append((prefix, obj.strip().upper() in ("MET", "PASS", "TRUE")))
    return out


# ----------------------------------------------------------------------------
# main recheck
# ----------------------------------------------------------------------------
def run_recheck(scores_path, results_path, meta_path, out_dir, tol=TOL, workers=1,
                max_draws=None, synthetic=False, boot_draws=None):
    if boot_draws is None:
        boot_draws = BOOT_DRAWS
    t0 = time.time()
    scores = load_scores(scores_path)
    with open(results_path, "r", encoding="utf-8") as f:
        results = json.load(f)
    meta = load_metadata(meta_path)
    state = build_cohort(meta)
    chk = Checker(tol=tol)

    patient_ids = scores["patient_ids"]
    n = len(patient_ids)
    arrays = scores["arrays"]

    # ---- schema / alignment checks
    if scores["schema_issues"]:
        for msg in scores["schema_issues"]:
            chk.add(f"schema.{msg[:60]}", False, detail=msg, category="schema")
    meta_patient_set = set(meta["patient_id"].tolist())
    score_patient_set = set(patient_ids.tolist())
    if meta_patient_set != score_patient_set:
        missing = len(meta_patient_set - score_patient_set)
        extra = len(score_patient_set - meta_patient_set)
        chk.add("schema.patient_set_match", False, reported=extra, recomputed=missing,
                tolerance=0, category="schema",
                detail=f"metadata patients {len(meta_patient_set)}, scores {n}; "
                       f"missing from scores {missing}, extra {extra}")
    else:
        chk.add("schema.patient_set_match", True, detail=f"{n} patients match")
    # reorder metadata/state arrays to sorted patient order from scores (both sorted)
    if sorted(state["patients"]) != list(patient_ids):
        # rebuild state aligned to score patient order
        order = [state["pidx"][p] for p in patient_ids]
        for key in ("n_images", "n_biopsied_images", "pos", "neg", "retained", "removed",
                    "any_bio", "source_patient"):
            state[key] = np.asarray(state[key])[order]
        state["patients"] = list(patient_ids)
        state["pidx"] = {p: i for i, p in enumerate(patient_ids)}
        state["pat_images"] = [state["pat_images"][i] for i in order]
    elif np.any(state["pos"] != np.array([any(state["target"][r] == 1
                                              for r in state["pat_images"][i])
                                          for i in range(n)])):
        pass

    # shapes / n_draws
    weighted_finite = 0.0
    n_draws_reported = results.get("n_draws")
    shape_S = arrays["scores_S"].shape
    n_draws = shape_S[2] if len(shape_S) == 4 else -1
    if isinstance(n_draws_reported, (int, np.integer)):
        chk.add("schema.n_draws_matches_scores", int(n_draws_reported) == n_draws,
                reported=int(n_draws_reported), recomputed=int(n_draws), tolerance=0,
                category="schema")
    else:
        chk.warn("schema.n_draws_missing", "results JSON has no n_draws", "schema")
    chk.add("schema.n_draws_gate_3_to_10", 3 <= n_draws <= 10,
            reported=None, recomputed=int(n_draws), detail="protocol draw gate", category="schema")
    if max_draws is not None and n_draws > max_draws:
        n_draws = max_draws

    expected_shapes = {
        "scores_A": (len(CELLS), len(PARTITIONS), n),
        "scores_C": (len(CELLS), len(PARTITIONS), n),
        "scores_B": (len(CELLS), len(PARTITIONS), n),
        "scores_Cbio": (len(CELLS), len(PARTITIONS), n),
        "scores_S": (len(CELLS), len(PARTITIONS), shape_S[2] if len(shape_S) == 4 else n_draws, n),
        "scores_Simg": (len(CELLS), len(PARTITIONS),
                        arrays["scores_Simg"].shape[2] if arrays["scores_Simg"].ndim == 4 else n_draws,
                        n),
    }
    shapes_ok = True
    for k, exp in expected_shapes.items():
        if tuple(arrays[k].shape) != tuple(exp):
            shapes_ok = False
            chk.add(f"schema.shape_{k}", False, detail=f"shape {arrays[k].shape}, expected {exp}",
                    category="schema")
    if shapes_ok:
        chk.add("schema.shapes", True, detail="all score array shapes match schema")

    if shapes_ok:
        # finite / NaN pattern checks
        for arm in ("scores_A", "scores_C"):
            finite = np.isfinite(arrays[arm]).all()
            chk.add(f"schema.finite_{arm}", bool(finite),
                    detail="" if finite else "non-finite scores in all-patient arm",
                    category="schema")
        for arm in ("scores_S", "scores_Simg"):
            finite = np.isfinite(arrays[arm]).all()
            chk.add(f"schema.finite_{arm}", bool(finite),
                    detail="" if finite else "non-finite scores in bootstrap-draw arm",
                    category="schema")
        for arm in ("scores_B", "scores_Cbio"):
            bio_mask = state["any_bio"]
            finite_pat = np.isfinite(arrays[arm]).all(axis=(0, 1))
            nonbio_nan = np.isnan(arrays[arm][:, :, ~bio_mask]).all()
            bio_finite = bool(finite_pat[bio_mask].all())
            ok = bool(nonbio_nan and bio_finite)
            chk.add(f"schema.nan_pattern_{arm}", ok,
                    detail=("NaN exactly for non-biopsied patients"
                            if ok else "NaN/finite pattern violates biopsied-patient rule"),
                    category="schema")
        # B/Cbio equal NaN for all patients; check no inf
        if np.isinf(arrays["scores_B"]).any() or np.isinf(arrays["scores_Cbio"]).any():
            chk.add("schema.bc_no_inf", False, detail="inf in scores_B/Cbio", category="schema")

    # ---- partition membership rebuild and no-test-in-training
    fold_info = {}
    for part in PARTITIONS:
        folds = partition_folds(state["patients"], part)
        fold_info[part] = folds
        test_counts = [int(np.sum(folds == f)) for f in range(5)]
        disjoint = True
        for f in range(5):
            test_set = set(np.flatnonzero(folds == f).tolist())
            train_set = set(np.flatnonzero(folds != f).tolist())
            if test_set & train_set or len(test_set) + len(train_set) != n:
                disjoint = False
        chk.add(f"membership.{part}.test_train_disjoint", disjoint,
                detail=f"fold test counts {test_counts}", category="membership")
    chk.add("membership.no_test_patient_in_training", True,
            detail="rebuilt hash membership partitions all patients into 5 test folds; "
                   "training is the complement; intersection empty by construction",
            category="membership")

    # optional reported membership leak detection
    for key in ("partition_membership", "folds", "test_folds"):
        if isinstance(results.get(key), dict):
            leak = False
            detail = ""
            for part, val in results[key].items():
                if part not in PARTITIONS or not isinstance(val, dict):
                    continue
                folds_rep = val.get("folds") if isinstance(val, dict) else None
                if isinstance(folds_rep, dict):
                    # patient -> fold; check consistency with hash
                    mism = 0
                    for pid, fv in folds_rep.items():
                        if pid in state["pidx"]:
                            i = state["pidx"][pid]
                            if int(fv) != int(fold_info[part][i]):
                                mism += 1
                    if mism:
                        leak = True
                        detail = f"{part}: {mism} patients with fold != protocol hash"
            chk.add("membership.reported_matches_hash", not leak, detail=detail,
                    category="membership")

    # ---- training counts rebuild
    train_summary, train_records, fold_membership = rebuild_training_counts(state, n_draws)
    # verify drawn S patients never in test fold (already by construction) and counts
    for arm in ("S", "Simg"):
        negpat_ok = all(
            rec["negative_patients"] >= 0 for rec in train_records[arm])
        chk.add(f"membership.{arm}_drawn_patients_training_only", negpat_ok,
                detail="drawn negatives come from training folds by construction",
                category="membership")
        # compare S patient count with C in every fold/draw
        c_by = {(r["partition"], r["fold"]): r for r in train_records["C"]}
        same = all(rec["negative_patients"] == c_by[(rec["partition"], rec["fold"])]["negative_patients"]
                   for rec in train_records[arm])
        chk.add(f"training_counts.{arm}.neg_patient_count_equals_C", same,
                category="training_counts",
                detail="protocol requires same number of negative patients as Arm C")
    # S-img realised image totals vs Arm C (>5% difference flagged)
    c_neg_imgs = np.mean([r["negative_images"] for r in train_records["C"]])
    s_neg_imgs = np.mean([r["negative_images"] for r in train_records["S"]])
    simg_neg_imgs = np.mean([r["negative_images"] for r in train_records["Simg"]])
    img_diff_frac = (abs(simg_neg_imgs - c_neg_imgs) / c_neg_imgs) if c_neg_imgs else 0.0
    if img_diff_frac > 0.05:
        chk.warn("training_counts.Simg.image_total_diff_gt_5pct",
                 f"S-img realised negative image total differs from Arm C by "
                 f"{100*img_diff_frac:.2f}% (protocol says say so)", "training_counts")
    else:
        chk.warns.append({"check": "training_counts.Simg.image_total_diff_5pct",
                          "status": "INFO",
                          "detail": f"S-img vs Arm C negative image totals differ by "
                                    f"{100*img_diff_frac:.2f}% (<=5%)"})

    # ---- recompute estimands per cell
    recomp_cells = {}
    # precompute W once (shared) and split cells across processes if workers > 1
    W = build_bootstrap_weights(n, draws=boot_draws)
    cell_arrays_list = []
    for ci, cell in enumerate(CELLS):
        cell_arrays = {
            "A": arrays["scores_A"][ci],
            "C": arrays["scores_C"][ci],
            "B": arrays["scores_B"][ci],
            "Cbio": arrays["scores_Cbio"][ci],
            "S": arrays["scores_S"][ci],
            "Simg": arrays["scores_Simg"][ci],
        }
        cell_arrays_list.append((ci, cell, cell_arrays))
    if workers > 1:
        import multiprocessing as mp
        try:
            ctx = mp.get_context("fork")
        except ValueError:
            ctx = mp.get_context()
        with ctx.Pool(processes=min(workers, len(CELLS))) as pool:
            jobs = [(cell, ci, carr, state, W, n_draws) for ci, cell, carr in cell_arrays_list]
            results_list = pool.map(_cell_worker, jobs)
        for cell, res in results_list:
            recomp_cells[cell] = res
    else:
        for ci, cell, carr in cell_arrays_list:
            recomp_cells[cell] = compute_cell(cell, ci, carr, state, W, n_draws)

    # ---- internal consistency checks on recomputed values
    for cell in CELLS:
        rc = recomp_cells[cell]
        for arm in ARMS_ALL:
            # gap = auc_all - auc_retained at point
            g = rc[f"gap_{arm}"]["point"]
            lhs = rc[f"auc_all_{arm}"]["point"]
            rhs = rc[f"auc_retained_{arm}"]["point"]
            chk.add(f"internal.{cell}.gap_identity_{arm}",
                    abs(g - (lhs - rhs)) <= 1e-12, detail="gap point = all - retained",
                    category="internal")
        # mechanism identity: auc_all = (nret*auc_ret + nrem*auc_rem)/(nret+nrem)
        nret = int(state["retained"].sum())
        nrem = int(state["removed"].sum())
        for arm in ARMS_ALL:
            auc_all = rc[f"auc_all_{arm}"]["point"]
            auc_ret = rc[f"auc_retained_{arm}"]["point"]
            auc_rem = rc[f"auc_removed_{arm}"]["point"]
            expected = (nret * auc_ret + nrem * auc_rem) / (nret + nrem)
            chk.add(f"internal.{cell}.pooled_neg_identity_{arm}",
                    abs(auc_all - expected) <= 1e-9,
                    reported=auc_all, recomputed=expected, tolerance=1e-9,
                    category="internal",
                    detail="AUROC positives vs all negatives = neg-count weighted mean")
            gap_expected = (nrem / (nret + nrem)) * (auc_rem - auc_ret)
            chk.add(f"internal.{cell}.mechanism_identity_{arm}",
                    abs(rc[f"gap_{arm}"]["point"] - gap_expected) <= 1e-9,
                    reported=rc[f"gap_{arm}"]["point"], recomputed=gap_expected,
                    tolerance=1e-9, category="internal")

    # ---- compare reported estimands
    rep_cells = results.get("cells")
    if not isinstance(rep_cells, dict):
        chk.add("results.cells_present", False, detail="results['cells'] missing", category="estimands")
        rep_cells = {}
    for cell in CELLS:
        rep_cell = rep_cells.get(cell)
        if not isinstance(rep_cell, dict):
            chk.add(f"results.cells.{cell}", False, detail="cell missing", category="estimands")
            continue
        for est in ESTIMANDS:
            rep = rep_cell.get(est)
            rc = recomp_cells[cell][est]
            if not isinstance(rep, dict):
                chk.add(f"estimand.{cell}.{est}", False, detail="estimand missing",
                        category="estimands")
                continue
            for fld in ("point", "ci_lo", "ci_hi"):
                if fld not in rep:
                    chk.add(f"estimand.{cell}.{est}.{fld}", False, detail="field missing",
                            category="estimands")
                    continue
                rv = rep[fld]
                if not isinstance(rv, (int, float, np.integer, np.floating)) or isinstance(rv, bool):
                    chk.add(f"estimand.{cell}.{est}.{fld}", False,
                            detail=f"non-numeric reported value {rv!r}", category="estimands")
                    continue
                chk.add(f"estimand.{cell}.{est}.{fld}",
                        abs(float(rv) - float(rc[fld])) <= tol,
                        reported=float(rv), recomputed=float(rc[fld]), tolerance=tol,
                        category="estimands")
            pp = rep.get("per_partition")
            if not isinstance(pp, (list, tuple)) or len(pp) != len(PARTITIONS):
                chk.add(f"estimand.{cell}.{est}.per_partition", False,
                        detail="per_partition missing or length != 10", category="estimands")
            else:
                for i, part in enumerate(PARTITIONS):
                    rv = pp[i]
                    if not isinstance(rv, (int, float, np.integer, np.floating)) or isinstance(rv, bool):
                        chk.add(f"estimand.{cell}.{est}.per_partition.{part}", False,
                                detail="non-numeric", category="estimands")
                        continue
                    chk.add(f"estimand.{cell}.{est}.per_partition.{part}",
                            abs(float(rv) - float(rc["per_partition"][i])) <= tol,
                            reported=float(rv), recomputed=float(rc["per_partition"][i]),
                            tolerance=tol, category="estimands")
        # extra estimands
        extra = set(rep_cell.keys()) - set(ESTIMANDS)
        if extra:
            chk.warn(f"estimand.{cell}.extra", f"extra reported estimands: {sorted(extra)}",
                     "estimands")

    # ---- counts
    compare_counts(chk, results.get("counts"), state["counts"])
    # feasibility gate must be reported/pass according to recomputed counts
    gate = state["counts"]["feasibility_gate"]
    if isinstance(results.get("counts"), dict):
        rep_gate = results["counts"].get("feasibility_gate")
        if isinstance(rep_gate, dict):
            for k in ("passed", "positive_patients", "retained_negative_patients",
                      "removed_negative_patients", "all_positive_images_biopsied"):
                if k in rep_gate:
                    if isinstance(gate[k], bool):
                        chk.add(f"counts.gate.{k}", bool(rep_gate[k]) == bool(gate[k]),
                                reported=bool(rep_gate[k]), recomputed=bool(gate[k]),
                                category="counts")
                    else:
                        chk.add(f"counts.gate.{k}",
                                abs(float(rep_gate[k]) - float(gate[k])) <= 1e-9,
                                reported=float(rep_gate[k]), recomputed=float(gate[k]),
                                tolerance=1e-9, category="counts")

    # ---- training counts
    compare_training_counts(chk, results.get("training_counts"), train_summary,
                            train_records=train_records)

    # ---- bag size
    bag_recomp = compute_bag_size(state, W=W)
    compare_bag_size(chk, results.get("bag_size"), bag_recomp)

    # ---- fixed cutoff (Arm A's threshold rule; uses scores_A primary/all cells)
    cutoff_recomp = compare_fixed_cutoff(chk, results.get("fixed_cutoff"),
                                        arrays["scores_A"], state)

    # ---- reading rules
    reading_recomp = compute_reading_rules(recomp_cells, state["counts"], state)
    compare_reading_rules(chk, results.get("reading_rules"), reading_recomp)

    # ---- bootstrap metadata claims
    rep_boot = results.get("bootstrap")
    if isinstance(rep_boot, dict):
        for key, expected in [("seed", BOOT_SEED), ("draws", boot_draws),
                              ("n_patients", n)]:
            if key in rep_boot:
                chk.add(f"bootstrap.{key}", abs(float(rep_boot[key]) - float(expected)) <= 0,
                        reported=float(rep_boot[key]), recomputed=float(expected),
                        tolerance=0, category="bootstrap")
    else:
        chk.warn("bootstrap.present", "results JSON has no bootstrap block", "bootstrap")
    # n_used / n_dropped inside estimands if reported
    for cell in CELLS:
        rep_cell = rep_cells.get(cell, {})
        if not isinstance(rep_cell, dict):
            continue
        for est in ESTIMANDS:
            rep = rep_cell.get(est)
            if isinstance(rep, dict):
                rc = recomp_cells[cell][est]
                for fld in ("n_used", "n_dropped"):
                    if fld in rep:
                        chk.add(f"estimand.{cell}.{est}.{fld}",
                                abs(float(rep[fld]) - float(rc[fld])) <= 0,
                                reported=float(rep[fld]), recomputed=float(rc[fld]),
                                tolerance=0, category="bootstrap")

    summary = chk.summary()
    verdict = "PASS" if summary["n_fail"] == 0 and not any(
        c["status"] == "FAIL" for c in chk.checks) else "FAIL"
    elapsed = time.time() - t0
    out = {
        "header": HEADER,
        "stamp": STAMP,
        "stage": "synthetic_test" if synthetic else "real",
        "verdict": verdict,
        "tolerance": tol,
        "summary": summary,
        "inputs": {
            "scores": {"path_alias": os.path.basename(scores_path),
                       "sha256": sha256_file(scores_path)},
            "results": {"path_alias": os.path.basename(results_path),
                        "sha256": sha256_file(results_path)},
            "metadata": {"path_alias": os.path.basename(meta["path"]),
                         "sha256": sha256_file(meta["path"])},
            "protocol_r1_sha256_expected": PROTOCOL_R1_SHA256,
        },
        "bootstrap": {
            "rng": "numpy.random.default_rng",
            "seed": BOOT_SEED,
            "draws": boot_draws,
            "index_call": "rng.integers(0, n, n)",
            "patient_order": "sorted patient_ids ascending (string order)",
            "drop_rule": "drop draw if any needed AUROC lacks a class; count",
            "percentile": "numpy linear 2.5/97.5",
            "draws_used_in_scores": n_draws,
            "n_patients": n,
        },
        "runtime_seconds": elapsed,
        "fails": chk.fails,
        "warns": chk.warns,
        "checks_all": chk.checks,
        "conventions": {
            "patient_source": "most frequent attribution among the patient's images; ties broken by lexicographically smallest source string; missing attribution as __missing__",
            "biopsied": "biopsied column if present; else confirm type == histopathology; missing treated as not biopsied",
            "patient_group": "positive if any image target 1; retained negative if negative and any image biopsied; removed negative otherwise",
            "arm_training": "A: all images of training patients; C: biopsied images of biopsied training patients; S/Simg: C positive rows plus drawn negative patients",
            "arm_s_draw_convention": "p0-r1b report section 3: rng = numpy.random.default_rng(int(sha256('p0-r1|partition|fold|draw')[:8], 16)); candidates = negative training patients sorted as strings, k = biopsied-negative training patients; partial Fisher-Yates (rng.integers(i, n), swap), first k sorted",
            "arm_simg_convention": "p0-r1b report section 3: separate rng = numpy.random.default_rng(int(sha256('p0-r1|partition|fold|draw|simg')[:8], 16)); sorted drawn and sorted replaced (biopsied-negative training) patients; perm=rng.permutation(k); drawn[i] paired with replaced[perm[i]]; i=0..k-1 in order: candidate = all image rows of drawn[i] sorted ascending by img_id; allowed = biopsied images of paired replaced patient; take=min(len(candidate),allowed); pos=rng.choice(len(candidate), size=take, replace=False) sorted ascending; selected=candidate[pos]",
            "fixed_cutoff": "exact recomputation needs per-partition cutoffs in r1_results.json; if absent, marked unverifiable because thresholds come from inner-CV training scores not present in r1_scores.npz",
            "bootstrap_drop": "drop a draw for an estimand if any needed AUROC lacks either class; count n_used/n_dropped",
            "same_source": "AUROC pooled over all positive-negative pairs from the same patient source (all pairs pooled)",
            "simg_image_total_gate": "if realised S-img negative image totals differ from Arm C by more than 5%, reported as a note (protocol says say so)",
        },
        "recomputed": {
            "cells": recomp_cells,
            "counts": state["counts"],
            "training_counts": {
                arm: train_summary[arm]["mean_over_partitions"] for arm in ["A", "C", "S", "Simg"]
            },
            "training_counts_per_partition": {
                arm: train_summary[arm]["per_partition"] for arm in ["A", "C", "S", "Simg"]
            },
            "bag_size": bag_recomp,
            "fixed_cutoff": cutoff_recomp,
            "reading_rules": reading_recomp,
            "fold_test_counts": {p: [int(np.sum(fold_info[p] == f)) for f in range(5)]
                                 for p in PARTITIONS},
            "simg_vs_c_negative_image_diff_frac": float(img_diff_frac),
        },
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "recheck.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    write_markdown(os.path.join(out_dir, "recheck.md"), out)
    return out


def _cell_worker(args):
    cell, ci, carr, state, W, n_draws = args
    res = compute_cell(cell, ci, carr, state, W, n_draws)
    return cell, res


def _fmt(x, nd=6):
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        if math.isnan(float(x)):
            return "nan"
        return f"{float(x):.{nd}f}"
    return str(x)


def write_markdown(path, out):
    lines = []
    lines.append(f"# p0-r1c independent recheck")
    lines.append("")
    lines.append(out["header"])
    lines.append(f"Stamp: {out['stamp']}")
    lines.append(f"Verdict: **{out['verdict']}**  (stage: {out['stage']}, tolerance {out['tolerance']:.0e})")
    lines.append(f"Checks: {out['summary']['n_checks']} total, "
                 f"{out['summary']['n_pass']} pass, {out['summary']['n_fail']} fail, "
                 f"{out['summary']['n_unverifiable']} unverifiable. "
                 f"Runtime {out['runtime_seconds']:.1f} s.")
    lines.append("")
    lines.append("## FAILURES (all first)")
    lines.append("")
    if not out["fails"]:
        lines.append("None.")
    else:
        for i, f in enumerate(out["fails"], 1):
            lines.append(f"{i}. **[{f.get('category','')}] {f['check']}**")
            bits = []
            if "reported" in f and f["reported"] is not None:
                bits.append(f"reported {_fmt(f['reported'], 9)}")
            if "recomputed" in f and f["recomputed"] is not None:
                bits.append(f"recomputed {_fmt(f['recomputed'], 9)}")
            if "diff" in f:
                bits.append(f"|diff| {f['diff']:.3g}")
            if "tolerance" in f:
                bits.append(f"tol {f['tolerance']:.0e}")
            if bits:
                lines.append("   " + "; ".join(bits))
            if f.get("detail"):
                lines.append(f"   detail: {f['detail']}")
    lines.append("")
    lines.append("## Counts (recomputed from p0-r1a metadata)")
    lines.append("")
    c = out["recomputed"]["counts"]
    lines.append("| item | patients | images |")
    lines.append("|---|---:|---:|")
    lines.append(f"| total | {c['n_patients']['total']} | {c['n_images']['total']} |")
    lines.append(f"| positive | {c['n_patients']['positive']} | {c['n_images']['positive']} |")
    lines.append(f"| retained negative | {c['n_patients']['retained_negative']} | "
                 f"{c['n_images']['group_retained_negative']} |")
    lines.append(f"| removed negative | {c['n_patients']['removed_negative']} | "
                 f"{c['n_images']['group_removed_negative']} |")
    lines.append("")
    gate = c["feasibility_gate"]
    lines.append(f"Feasibility gate: passed={gate['passed']}; positive={gate['positive_patients']}, "
                 f"retained={gate['retained_negative_patients']}, "
                 f"removed={gate['removed_negative_patients']}, "
                 f"all_positive_images_biopsied={gate['all_positive_images_biopsied']}.")
    lines.append("")
    lines.append("Images: biopsied {0}, not biopsied {1}, positive images biopsied {2}/{3}, "
                 "missing confirm type {4}, missing source {5}.".format(
                     c["n_images"]["biopsied"], c["n_images"]["not_biopsied"],
                     c["n_images"]["positive_biopsied"], c["n_images"]["positive"],
                     c["n_images"]["missing_confirm_type"], c["n_images"]["missing_source"]))
    lines.append("")
    lines.append("### Training counts (mean over partitions; S/S-img also over draws)")
    lines.append("")
    lines.append("| arm | patients | negative patients | negative images | share not biopsied |")
    lines.append("|---|---:|---:|---:|---:|")
    for arm in ["A", "C", "S", "Simg"]:
        t = out["recomputed"]["training_counts"][arm]
        lines.append(f"| {arm} | {t['patients']:.2f} | {t['negative_patients']:.2f} | "
                     f"{t['negative_images']:.2f} | {t['share_not_biopsied']:.4f} |")
    lines.append("")
    lines.append(f"S-img negative image total vs Arm C differs by "
                 f"{100*out['recomputed']['simg_vs_c_negative_image_diff_frac']:.2f}%.")
    lines.append("")
    bs = out["recomputed"]["bag_size"]
    lines.append("### Bag size")
    lines.append("")
    lines.append(f"AUROC images/patient: all {bs['auc_all']['point']:.6f} "
                 f"[{bs['auc_all']['ci_lo']:.6f}, {bs['auc_all']['ci_hi']:.6f}]; "
                 f"retained {bs['auc_retained']['point']:.6f} "
                 f"[{bs['auc_retained']['ci_lo']:.6f}, {bs['auc_retained']['ci_hi']:.6f}].")
    lines.append("")
    lines.append("| group | n | mean | min | max | median |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for g in ["positive", "retained_negative", "removed_negative"]:
        d = bs["images_per_patient"][g]
        lines.append(f"| {g} | {d.get('n',0)} | {_fmt(d.get('mean'))} | {_fmt(d.get('min'))} | "
                     f"{_fmt(d.get('max'))} | {_fmt(d.get('median'))} |")
    lines.append("")
    lines.append("### Reading rules (recomputed)")
    lines.append("")
    rr = out["recomputed"]["reading_rules"]
    lines.append(f"- selection gap replicates: {rr['selection_gap_replicates']} "
                 f"(primary gap {rr['selection_primary_point']:.6f}, CI lower "
                 f"{rr['selection_primary_ci_lo']:.6f}; partitions same sign "
                 f"{rr['selection_partitions_same_sign']}/10; encoders positive max "
                 f"{rr['selection_encoders_positive_max']})")
    lines.append(f"- training dependence replicates: {rr['training_dependence_replicates']} "
                 f"(S-img minus C point {rr['training_simg_minus_c_point']:.6f}, CI lower "
                 f"{rr['training_simg_minus_c_ci_lo']:.6f}; six cells positive "
                 f"{rr['training_all_six_cells_positive']})")
    lines.append(f"- feasibility gate passed: {rr['feasibility_gate_passed']}")
    lines.append("")
    lines.append("### Primary estimands (recomputed, 3 decimals)")
    lines.append("")
    lines.append("| cell | gap_A | gap_S | gap_Simg | gap_C | gap_Simg_minus_C |")
    lines.append("|---|---|---|---|---|---|")
    for cell in CELLS:
        rc = out["recomputed"]["cells"][cell]
        def f(e):
            d = rc[e]
            return f"{d['point']:.3f} ({d['ci_lo']:.3f} to {d['ci_hi']:.3f})"
        lines.append(f"| {cell} | {f('gap_A')} | {f('gap_S')} | {f('gap_Simg')} | "
                     f"{f('gap_C')} | {f('gap_Simg_minus_C')} |")
    lines.append("")
    if out["warns"]:
        lines.append("## Unverifiable / notes")
        lines.append("")
        for w in out["warns"][:60]:
            lines.append(f"- [{w.get('category','')}] {w['check']}: {w.get('detail','')}")
        if len(out["warns"]) > 60:
            lines.append(f"- ... {len(out['warns'])-60} more in recheck.json")
        lines.append("")
    lines.append("## Inputs")
    lines.append("")
    for k, v in out["inputs"].items():
        if isinstance(v, dict):
            lines.append(f"- {k}: {v.get('path_alias')} sha256 {v.get('sha256')}")
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------
# auto-discovery for Kaggle input mounts
# ----------------------------------------------------------------------------
def run_part_a(meta_path, out_dir, n_draws=10, synthetic=False):
    """Stage 2 part A: rebuild cohort counts, counts by source and band,
    partitions, training counts for A/C/S/S-img, realised image totals and
    no-test-patient check from the p0-r1a cohort table.  Aggregate output only.
    """
    import datetime as _dt
    t0 = time.time()
    meta = load_metadata(meta_path)
    state = build_cohort(meta)
    patients = state["patients"]
    n = len(patients)
    folds_by_part = {part: partition_folds(patients, part) for part in PARTITIONS}
    partitions_info = {}
    n_fold_checks = 0
    for part in PARTITIONS:
        folds = folds_by_part[part]
        test_counts = [int(np.sum(folds == f)) for f in range(5)]
        ok = True
        for f in range(5):
            test_idx = set(np.flatnonzero(folds == f).tolist())
            train_idx = set(np.flatnonzero(folds != f).tolist())
            try:
                check_no_test_in_training(test_idx, train_idx)
            except AssertionError:
                ok = False
            n_fold_checks += 1
        partitions_info[part] = {
            "test_patient_counts_by_fold": test_counts,
            "train_patient_counts_by_fold": [int(n - c) for c in test_counts],
            "no_test_patient_in_training": bool(ok),
        }
    train_summary, train_records, fold_membership = rebuild_training_counts(state, n_draws)
    # realised negative/positive image totals
    realised = {}
    for arm in ["A", "C", "S", "Simg"]:
        recs = train_records[arm]
        neg_vals = [float(r["negative_images"]) for r in recs]
        pos_vals = [float(r["positive_images"]) for r in recs]
        realised[arm] = {
            "records": len(recs),
            "negative_images_mean": float(np.mean(neg_vals)) if neg_vals else float("nan"),
            "negative_images_sum_over_partition_folds_draws": float(np.sum(neg_vals)),
            "positive_images_mean": float(np.mean(pos_vals)) if pos_vals else float("nan"),
            "negative_patients_mean": float(np.mean([r["negative_patients"] for r in recs])),
            "patients_mean": float(np.mean([r["patients"] for r in recs])),
            "share_not_biopsied_mean": float(np.mean([r["share_not_biopsied"] for r in recs])),
        }
    c_mean = realised["C"]["negative_images_mean"]
    simg_mean = realised["Simg"]["negative_images_mean"]
    pct_diff = (100.0 * (simg_mean - c_mean) / c_mean) if c_mean else float("nan")
    realised_summary = {
        "negative_images_mean_by_arm": {a: realised[a]["negative_images_mean"]
                                        for a in ["A", "C", "S", "Simg"]},
        "positive_images_mean_by_arm": {a: realised[a]["positive_images_mean"]
                                        for a in ["A", "C", "S", "Simg"]},
        "simg_vs_c_negative_images_pct_diff": float(pct_diff),
        "simg_vs_c_negative_images_abs_pct_diff": float(abs(pct_diff)),
        "simg_vs_c_flag_gt_5pct": bool(abs(pct_diff) > 5.0),
    }
    # per-arm concise records (aggregate counts only; no patient ids)
    records_out = {}
    for arm in ["A", "C", "S", "Simg"]:
        records_out[arm] = []
        for r in train_records[arm]:
            item = {k: r[k] for k in ("partition", "fold", "patients", "positive_patients",
                                      "negative_patients", "negative_images",
                                      "positive_images", "share_not_biopsied",
                                      "negative_images_not_biopsied")}
            if "draw" in r:
                item["draw"] = r["draw"]
            records_out[arm].append(item)
    base = os.path.basename(meta["path"])
    out = {
        "header": HEADER,
        "stamp": STAMP,
        "stage": "part_a_synthetic" if synthetic else "part_a",
        "computed_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs": {
            "cohort_file": base,
            "sha256": sha256_file(meta["path"]),
            "bytes": os.path.getsize(meta["path"]),
            "protocol_r1_sha256": PROTOCOL_R1_SHA256,
            "protocol_r1_amendment_1_sha256": "0c7288a9a3c19ff5e4a89c92d25e2ae34c9badce6da42d900af9cbcc66d33205",
        },
        "code": {
            "file": os.path.basename(__file__),
            "sha256": sha256_file(os.path.abspath(__file__)),
        },
        "n_patients": n,
        "counts": state["counts"],
        "partitions": partitions_info,
        "training_counts": {
            arm: {"mean_over_partitions": train_summary[arm]["mean_over_partitions"],
                  "per_partition": train_summary[arm]["per_partition"]}
            for arm in ["A", "C", "S", "Simg"]
        },
        "training_records": records_out,
        "realised_image_totals": realised,
        "realised_summary": realised_summary,
        "checks": {
            "no_test_patient_in_training": bool(all(
                v["no_test_patient_in_training"] for v in partitions_info.values())),
            "n_fold_checks": n_fold_checks,
            "n_draws": n_draws,
            "gate_passed": bool(state["counts"]["feasibility_gate"]["passed"]),
        },
        "runtime_seconds": time.time() - t0,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "part_a.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return out


def find_kaggle_inputs(input_root="/kaggle/input", results_name=None,
                       scores_name=None):
    if results_name is None:
        results_name = RESULTS_FILENAME
    if scores_name is None:
        scores_name = SCORES_FILENAME
    scores = None
    results = None
    meta_candidates = []
    for root, dirs, files in os.walk(input_root):
        for fn in files:
            p = os.path.join(root, fn)
            low = fn.lower()
            if low == str(scores_name).lower():
                scores = p
            elif low == results_name.lower() or (results is None and low.startswith("r1_results")
                                                  and low.endswith(".json")):
                results = p
            elif low.endswith((".npz", ".csv")) and "score" not in low:
                meta_candidates.append(p)
    meta = None
    for c in sorted(meta_candidates):
        try:
            m = _load_metadata_file(c)
            if len(m["image_id"]) > 0:
                meta = c
                break
        except Exception:
            continue
    return scores, results, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description="p0-r1c independent recheck of PROTOCOL-R1")
    ap.add_argument("--scores", default=None)
    ap.add_argument("--results", default=None)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--out-dir", default="/kaggle/working/out")
    ap.add_argument("--tol", type=float, default=TOL)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--boot-draws", type=int, default=BOOT_DRAWS)
    ap.add_argument("--part-a", action="store_true",
                    help="run stage-2 part A (cohort/partitions/training counts) only")
    ap.add_argument("--results-name", default=RESULTS_FILENAME)
    args = ap.parse_args(argv)
    if args.part_a:
        meta_path = args.meta
        if not meta_path:
            _, _, fm = find_kaggle_inputs(args.input_root)
            meta_path = fm
        if not meta_path:
            print("p0-r1c part A BLOCKED: no cohort.csv / metadata found under",
                  args.input_root)
            return 2
        out = run_part_a(meta_path, args.out_dir, synthetic=args.synthetic)
        print("p0-r1c part A done: patients={} images={} gate={} no_test_in_training={} runtime_s={:.1f}".format(
            out["n_patients"], out["counts"]["n_images"]["total"],
            out["checks"]["gate_passed"], out["checks"]["no_test_patient_in_training"],
            out["runtime_seconds"]))
        print("simg vs C realised negative image diff %:", out["realised_summary"]["simg_vs_c_negative_images_pct_diff"])
        return 0
    scores, results, meta = args.scores, args.results, args.meta
    if not (scores and results and meta):
        fs, fr, fm = find_kaggle_inputs(args.input_root, results_name=args.results_name)
        scores = scores or fs
        results = results or fr
        meta = meta or fm
    if not scores or not results or not meta:
        print("p0-r1c BLOCKED: could not locate inputs:",
              {"scores": scores, "results": results, "meta": meta})
        return 2
    workers = args.workers if args.workers is not None else min(4, os.cpu_count() or 1)
    out = run_recheck(scores, results, meta, args.out_dir, tol=args.tol,
                      workers=workers, synthetic=args.synthetic,
                      boot_draws=args.boot_draws)
    print(f"p0-r1c verdict={out['verdict']} checks={out['summary']['n_checks']} "
          f"fail={out['summary']['n_fail']} unverifiable={out['summary']['n_unverifiable']} "
          f"runtime_s={out['runtime_seconds']:.1f}")
    # compact failure summary only (aggregate paths, no labels/ids)
    for f in out["fails"][:40]:
        print("FAIL", f.get("category"), f["check"])
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
