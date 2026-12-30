#!/usr/bin/env python3
"""r1b_core.py -- analysis core for p0-r1b (ISIC 2020 replication, PROTOCOL-R1).

REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)
EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL

Pure cohort / sampler / metric / bootstrap / schema code.  No labels, metadata
or features are read or written by this module.  Built on
scripts/paper0/rob/rob_engine.py (fold rule, inner-CV rule, AUROC, L2 logistic,
threshold rule) and the p0-fix6a analysis patterns (Arm S sampler, protocol
bootstrap from patient multiplicity counts).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

import rob_engine as E

TASK_ID = "p0-r1b"
HEADER = ("REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before "
          "scoring; not registered)")
BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL"

BACKBONES = ("dinov2", "clip", "convnext")
POOLINGS = ("max", "mean")
CELLS = tuple("%s__%s" % (b, p) for b in BACKBONES for p in POOLINGS)
PARTITIONS = tuple("p0-r1-split-%02d" % i for i in range(1, 11))
ARM_NAMES = ("A", "C", "S", "Simg")

LAMBDA_GRID = tuple(float(x) for x in E.LAMBDA_GRID)
N_FOLDS = int(E.N_FOLDS)
INNER_FOLDS = int(E.INNER_FOLDS)
INNER_SEED = int(E.INNER_SEED)
TARGET_SPECIFICITY = float(E.TARGET_SPECIFICITY)

N_DRAWS_PLANNED = 10
N_DRAWS_MIN = 3
BOOT_N = 5000
BOOT_SEED = 20261220
ALPHA = 0.05
DRAW_PREFIX = "p0-r1"

PRIMARY_CELL = "dinov2__max"
PRIMARY_GAP_THRESHOLD = 0.02

ESTIMANDS = (
    ["auc_all_%s" % a for a in ARM_NAMES]
    + ["auc_retained_%s" % a for a in ARM_NAMES]
    + ["auc_removed_%s" % a for a in ARM_NAMES]
    + ["gap_%s" % a for a in ARM_NAMES]
    + ["src_auc_all_%s" % a for a in ARM_NAMES]
    + ["src_auc_retained_%s" % a for a in ARM_NAMES]
    + ["src_gap_%s" % a for a in ARM_NAMES]
    + ["auc_B", "auc_Cbio", "delta_images", "delta_train",
       "gap_A_minus_C", "gap_A_minus_S", "gap_S_minus_C",
       "gap_Simg_minus_C", "gap_A_minus_Simg", "src_gap_Simg_minus_C"]
    + ["cnt_auc_all_%s" % a for a in ARM_NAMES]
    + ["cnt_auc_retained_%s" % a for a in ARM_NAMES]
    + ["cnt_gap_%s" % a for a in ARM_NAMES]
    + ["cntsrc_auc_all_%s" % a for a in ARM_NAMES]
    + ["cntsrc_auc_retained_%s" % a for a in ARM_NAMES]
    + ["cntsrc_gap_%s" % a for a in ARM_NAMES]
    + ["cnt_gap_Simg_minus_C", "cntsrc_gap_Simg_minus_C"]
)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def py(value):
    if isinstance(value, dict):
        return {str(k): py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [py(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return py(value.tolist())
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    return value


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(py(obj), fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, str(path))
    return sha256_file(path)


def write_text_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, str(path))
    return sha256_file(path)


def _percentile_ci(values, alpha):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [None, None]
    lo_q = 100.0 * float(alpha) / 2.0
    hi_q = 100.0 * (1.0 - float(alpha) / 2.0)
    return [float(np.percentile(v, lo_q)), float(np.percentile(v, hi_q))]


def _mean_or_none(vals):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None
    return float(np.mean(vals))


# --------------------------------------------------------------------------- #
# Cohort and folds
# --------------------------------------------------------------------------- #
def fold_of_patient(patient_id, salt):
    digest = hashlib.sha256((str(salt) + "|" + str(patient_id)).encode("utf-8"))
    return int(digest.hexdigest(), 16) % N_FOLDS


def build_cohort(records):
    """Build canonical patient-level and image-level arrays from row records.

    Each record needs: patient_id, label (0/1 image target), biopsied (0/1),
    and optionally img_id, source.  Missing source -> "MISSING".
    """
    n_img = len(records)
    if n_img == 0:
        raise E.EvalError("empty_cohort", {})
    pids_img = [str(r["patient_id"]) for r in records]
    labels_img = np.array([int(r["label"]) for r in records], dtype=np.int64)
    if not set(int(v) for v in labels_img).issubset({0, 1}):
        raise E.EvalError("image_label_not_binary", {})
    bio_img = np.array([int(r["biopsied"]) for r in records], dtype=np.int64)
    if not set(int(v) for v in bio_img).issubset({0, 1}):
        raise E.EvalError("biopsied_not_binary", {})
    sources_img = []
    for r in records:
        s = r.get("source", None)
        if s is None or str(s).strip() == "":
            s = "MISSING"
        sources_img.append(str(s))
    img_ids = []
    for i, r in enumerate(records):
        v = r.get("img_id", None)
        img_ids.append(str(v) if (v is not None and str(v) != "")
                       else "ROW%07d" % i)
    if len(set(img_ids)) != len(img_ids):
        raise E.EvalError("duplicate_img_id", {})
    patients = sorted(set(pids_img))
    p_index = {p: i for i, p in enumerate(patients)}
    img_pat_idx = np.array([p_index[p] for p in pids_img], dtype=np.int64)
    n_pat = len(patients)
    patient_label = np.zeros(n_pat, dtype=np.int64)
    np.maximum.at(patient_label, img_pat_idx, labels_img)
    patient_biopsied = np.zeros(n_pat, dtype=np.int64)
    np.maximum.at(patient_biopsied, img_pat_idx, bio_img)
    patient_n_images = np.bincount(img_pat_idx, minlength=n_pat).astype(np.int64)
    patient_n_biop_images = np.bincount(
        img_pat_idx, weights=bio_img.astype(np.float64),
        minlength=n_pat).astype(np.int64)
    patient_rows = []
    for i in range(n_pat):
        rows = np.flatnonzero(img_pat_idx == i)
        order = sorted(rows.tolist(), key=lambda r: img_ids[r])
        patient_rows.append(np.asarray(order, dtype=np.int64))
    patient_source = []
    for i in range(n_pat):
        rows = patient_rows[i]
        c = Counter(sources_img[int(r)] for r in rows)
        best = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        patient_source.append(best)
    return {
        "n_images": int(n_img),
        "n_patients": int(n_pat),
        "patient_ids": patients,
        "image_pids": pids_img,
        "image_ids": img_ids,
        "image_label": labels_img,
        "image_biopsied": bio_img,
        "image_source": sources_img,
        "img_pat_idx": img_pat_idx,
        "patient_label": patient_label,
        "patient_biopsied": patient_biopsied,
        "patient_n_images": patient_n_images,
        "patient_n_biop_images": patient_n_biop_images,
        "patient_rows": patient_rows,
        "patient_source": patient_source,
        "patient_index": p_index,
    }


def patient_folds(cohort, salt):
    return np.array([fold_of_patient(p, salt)
                     for p in cohort["patient_ids"]], dtype=np.int64)


COUNT_BAND_LABELS = ("2-5", "6-10", "11-20", "21-40", "41+")
# Single-image patients (if any) form their own same-count band so they can
# still be paired with each other; the five protocol bands cover >= 2 images.
COUNT_BAND_ONE = "1"


def count_band(n):
    n = int(n)
    if n <= 1:
        return COUNT_BAND_ONE
    if n <= 5:
        return "2-5"
    if n <= 10:
        return "6-10"
    if n <= 20:
        return "11-20"
    if n <= 40:
        return "21-40"
    return "41+"


def patient_count_bands(cohort):
    return [count_band(int(n)) for n in cohort["patient_n_images"]]


def patient_band_source_keys(cohort):
    bands = patient_count_bands(cohort)
    return ["%s||%s" % (bands[i], cohort["patient_source"][i])
            for i in range(cohort["n_patients"])]


# --------------------------------------------------------------------------- #
# Samplers: Arm S and Arm S-img (PROTOCOL-R1, seed rule)
# --------------------------------------------------------------------------- #
def draw_seed_hex(partition, fold, draw):
    key = "%s|%s|%d|%d" % (DRAW_PREFIX, str(partition), int(fold), int(draw))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def draw_seed_int(partition, fold, draw):
    return int(draw_seed_hex(partition, fold, draw), 16)


def simg_seed_int(partition, fold, draw):
    key = "%s|%s|%d|%d|simg" % (DRAW_PREFIX, str(partition), int(fold),
                                int(draw))
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def draw_negative_patients(partition, fold, draw, candidates, k):
    """Draw k negative patients without replacement (partial Fisher-Yates).

    Same rule as fix6a Arm S: candidates sorted ascending as strings;
    rng = numpy.random.default_rng(int(sha256('p0-r1|<part>|<fold>|<draw>')
    [:8], 16)); for i=0..k-1, j = rng.integers(i, len(candidates)); swap
    entries i and j; first k entries are drawn.  Returned sorted.
    """
    cands = sorted(str(p) for p in candidates)
    if len(set(cands)) != len(cands):
        raise E.EvalError("draw_candidates_not_unique", {})
    k = int(k)
    if k < 0 or k > len(cands):
        raise E.EvalError("draw_k_out_of_range",
                          {"k": k, "n_candidates": len(cands)})
    if k == 0:
        return []
    rng = np.random.default_rng(draw_seed_int(partition, fold, draw))
    pool = list(range(len(cands)))
    picked = []
    for i in range(k):
        j = int(rng.integers(i, len(cands)))
        pool[i], pool[j] = pool[j], pool[i]
        picked.append(cands[pool[i]])
    return sorted(picked)


def simg_select_images(cohort, partition, fold, draw, drawn_patients,
                       replaced_patients):
    """Arm S-img pairing and image selection (label-blind, deterministic).

    Rule: sorted drawn patients and sorted replaced biopsied-negative
    training patients; rng = default_rng(simg_seed_int(partition, fold,
    draw)); perm = rng.permutation(k); drawn[i] paired with
    replaced[perm[i]].  In that order, for each pair: allowed =
    patient_n_biop_images[replaced]; candidate image rows of drawn patient
    sorted by img_id; take = min(len(candidate), allowed); positions =
    rng.choice(len(candidate), size=take, replace=False) (in ascending
    position order after choice).  Returns (pairs list of
    (drawn_pid, replaced_pid, n_selected, n_allowed), selected row array).
    """
    drawn = sorted(str(p) for p in drawn_patients)
    replaced = sorted(str(p) for p in replaced_patients)
    if len(drawn) != len(replaced):
        raise E.EvalError("simg_pair_count_mismatch", {})
    k = len(drawn)
    if k == 0:
        return [], np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(simg_seed_int(partition, fold, draw))
    perm = rng.permutation(k)
    p_index = cohort["patient_index"]
    rows_by_pat = cohort["patient_rows"]
    n_biop = cohort["patient_n_biop_images"]
    pairs = []
    selected_rows = []
    for i in range(k):
        dp = drawn[i]
        rp = replaced[int(perm[i])]
        cand_rows = rows_by_pat[p_index[dp]]
        allowed = int(n_biop[p_index[rp]])
        take = min(int(cand_rows.size), allowed)
        if take > 0:
            pos = rng.choice(int(cand_rows.size), size=int(take),
                             replace=False)
            pos = np.sort(np.asarray(pos, dtype=np.int64))
            chosen = cand_rows[pos]
            selected_rows.extend(int(r) for r in chosen)
        else:
            chosen = np.zeros(0, dtype=np.int64)
        pairs.append((dp, rp, int(chosen.size), allowed))
    return pairs, np.asarray(sorted(selected_rows), dtype=np.int64)


def build_partition_plan(cohort, salt, n_draws):
    """Arm A/C/S/S-img training-row masks and counts for one partition."""
    n_img = cohort["n_images"]
    n_pat = cohort["n_patients"]
    patient_ids = cohort["patient_ids"]
    p_index = cohort["patient_index"]
    pf = patient_folds(cohort, salt)
    img_pat_idx = cohort["img_pat_idx"]
    folds_img = pf[img_pat_idx]
    labels_img = cohort["image_label"]
    bio_img = cohort["image_biopsied"]
    plabel = cohort["patient_label"]
    pat_bio = cohort["patient_biopsied"]
    n_img_pat = cohort["patient_n_images"]
    n_biop_pat = cohort["patient_n_biop_images"]
    rows_by_pat = cohort["patient_rows"]
    folds = {}
    for f in range(N_FOLDS):
        train_pat_idx = [i for i in range(n_pat) if int(pf[i]) != f]
        train_ids = [patient_ids[i] for i in train_pat_idx]
        pos_train = sorted(p for p in train_ids
                           if int(plabel[p_index[p]]) == 1)
        neg_train = sorted(p for p in train_ids
                           if int(plabel[p_index[p]]) == 0)
        biop_neg_train = sorted(p for p in neg_train
                                if int(pat_bio[p_index[p]]) == 1)
        k = len(biop_neg_train)
        draws = [draw_negative_patients(salt, f, d, neg_train, k)
                 for d in range(int(n_draws))]
        # row masks
        armc_rows = (bio_img == 1) & (folds_img != f)
        pos_rows = armc_rows & (plabel[img_pat_idx] == 1)
        s_masks = []
        simg_masks = []
        simg_info = []
        for d in range(int(n_draws)):
            drawn = draws[d]
            row_drawn = np.zeros(n_img, dtype=bool)
            for p in drawn:
                row_drawn[rows_by_pat[p_index[p]]] = True
            s_masks.append(pos_rows | row_drawn)
            pairs, sel_rows = simg_select_images(
                cohort, salt, f, d, drawn, biop_neg_train)
            row_sel = np.zeros(n_img, dtype=bool)
            row_sel[sel_rows] = True
            simg_masks.append(pos_rows | row_sel)
            simg_info.append({"pairs": pairs, "selected_rows": sel_rows,
                              "n_selected": int(sel_rows.size)})
        # realised counts (mean-ish per fold and draw)
        pos_pat_imgs = int(sum(int(n_img_pat[p_index[p]]) for p in pos_train))
        # Arm C counts
        c_neg_imgs = int(sum(int(n_biop_pat[p_index[p]])
                             for p in biop_neg_train))
        c_pos_imgs = int(sum(
            int(np.sum(bio_img[rows_by_pat[p_index[p]]] == 1)
                & (plabel[p_index[p]] == 1)) for p in [])) if False else int(
            pos_rows.sum())
        counts_A = _counts_from_patient_sets(
            cohort, p_index, pf, f, train_ids, pos_train, neg_train)
        counts_C = {
            "n_patients": len(pos_train) + len(biop_neg_train),
            "n_positive_patients": len(pos_train),
            "n_negative_patients": len(biop_neg_train),
            "n_negative_images": c_neg_imgs,
            "n_positive_images": int(pos_rows.sum()),
            "share_not_biopsied": 0.0,
            "share_not_biopsied_images": 0.0,
        }
        s_rows_counts = []
        simg_rows_counts = []
        for d in range(int(n_draws)):
            drawn = draws[d]
            nb = len(drawn)
            nb_removed = sum(1 for p in drawn
                             if int(pat_bio[p_index[p]]) == 0)
            nb_img = int(sum(int(n_img_pat[p_index[p]]) for p in drawn))
            nb_rem_img = int(sum(
                int(n_img_pat[p_index[p]]) for p in drawn
                if int(pat_bio[p_index[p]]) == 0))
            s_rows_counts.append({
                "n_patients": len(pos_train) + nb,
                "n_positive_patients": len(pos_train),
                "n_negative_patients": nb,
                "n_negative_images": nb_img,
                "n_positive_images": int(pos_rows.sum()),
                "share_not_biopsied": (float(nb_removed) / nb) if nb else None,
                "share_not_biopsied_images": (
                    float(nb_rem_img) / nb_img) if nb_img else None,
            })
            sel = simg_info[d]["selected_rows"]
            sel_rem = int(np.sum(bio_img[sel] == 0)) if sel.size else 0
            simg_rows_counts.append({
                "n_patients": len(pos_train) + nb,
                "n_positive_patients": len(pos_train),
                "n_negative_patients": nb,
                "n_negative_images": int(sel.size),
                "n_positive_images": int(pos_rows.sum()),
                "share_not_biopsied": (float(nb_removed) / nb) if nb else None,
                "share_not_biopsied_images": (
                    float(sel_rem) / sel.size) if sel.size else None,
            })
        folds[int(f)] = {
            "fold": int(f),
            "n_test_patients": int(np.sum(pf == f)),
            "pos_train_pids": pos_train,
            "biop_neg_train_pids": biop_neg_train,
            "removed_neg_train_pids": [p for p in neg_train
                                       if p not in set(biop_neg_train)],
            "neg_candidates": neg_train,
            "k_draw": int(k),
            "draws": draws,
            "armc_rows": armc_rows,
            "pos_rows": pos_rows,
            "s_masks": s_masks,
            "simg_masks": simg_masks,
            "simg_info": simg_info,
            "counts_A": counts_A,
            "counts_C": counts_C,
            "counts_S_per_draw": s_rows_counts,
            "counts_Simg_per_draw": simg_rows_counts,
        }
    return {
        "salt": str(salt),
        "n_draws": int(n_draws),
        "n_folds": N_FOLDS,
        "folds": folds,
    }


def _counts_from_patient_sets(cohort, p_index, pf, f, train_ids, pos_train,
                              neg_train):
    n_img_pat = cohort["patient_n_images"]
    pat_bio = cohort["patient_biopsied"]
    neg_img = int(sum(int(n_img_pat[p_index[p]]) for p in neg_train))
    neg_rem = [p for p in neg_train if int(pat_bio[p_index[p]]) == 0]
    neg_rem_img = int(sum(int(n_img_pat[p_index[p]]) for p in neg_rem))
    return {
        "n_patients": len(train_ids),
        "n_positive_patients": len(pos_train),
        "n_negative_patients": len(neg_train),
        "n_negative_images": neg_img,
        "n_positive_images": int(sum(
            int(n_img_pat[p_index[p]]) for p in pos_train)),
        "share_not_biopsied": (float(len(neg_rem)) / len(neg_train)
                               if neg_train else None),
        "share_not_biopsied_images": (float(neg_rem_img) / neg_img
                                      if neg_img else None),
    }


def check_plan_masks(cohort, salt, plan):
    """Sampler / no-test-patient checks for one partition plan."""
    p_index = cohort["patient_index"]
    pf = patient_folds(cohort, salt)
    img_pat_idx = cohort["img_pat_idx"]
    rows_by_pat = cohort["patient_rows"]
    labels_img = cohort["image_label"]
    n_draws = plan["n_draws"]
    out = {}
    for f in sorted(plan["folds"]):
        fr = plan["folds"][f]
        test_patient_set = set(cohort["patient_ids"][i]
                               for i in range(cohort["n_patients"])
                               if int(pf[i]) == f)
        armc = fr["armc_rows"]
        armc_pat = set(cohort["patient_ids"][int(i)] for i in
                       np.unique(img_pat_idx[armc]))
        pos_rows = fr["pos_rows"]
        pos_pat = set(cohort["patient_ids"][int(i)] for i in
                      np.unique(img_pat_idx[pos_rows]))
        k = fr["k_draw"]
        cands = set(fr["neg_candidates"])
        per_draw = []
        for d in range(n_draws):
            drawn = fr["draws"][d]
            s_mask = fr["s_masks"][d]
            si_mask = fr["simg_masks"][d]
            s_pat = set(cohort["patient_ids"][int(i)] for i in
                        np.unique(img_pat_idx[s_mask]))
            si_pat = set(cohort["patient_ids"][int(i)] for i in
                         np.unique(img_pat_idx[si_mask]))
            s_neg = s_pat - pos_pat
            si_neg = si_pat - pos_pat
            drawn_set = set(drawn)
            # Arm S rows are exactly pos_rows | all images of drawn patients
            expected_s = pos_rows.copy()
            for p in drawn:
                expected_s[rows_by_pat[p_index[p]]] = True
            s_exact = bool(np.array_equal(s_mask, expected_s))
            # Simg rows are pos_rows | selected rows of drawn patients
            sel_rows = fr["simg_info"][d]["selected_rows"]
            row_sel = np.zeros(cohort["n_images"], dtype=bool)
            if sel_rows.size:
                row_sel[sel_rows] = True
            si_exact = bool(np.array_equal(si_mask, pos_rows | row_sel))
            pairs = fr["simg_info"][d]["pairs"]
            pair_ok = (len(pairs) == k
                       and sorted(dp for dp, _, _, _ in pairs) == sorted(drawn)
                       and sorted(rp for _, rp, _, _ in pairs)
                       == sorted(fr["biop_neg_train_pids"])
                       and all(0 < ns <= na for _, _, ns, na in pairs)
                       and all(int(cohort["patient_biopsied"][
                           p_index[rp]]) == 1 for _, rp, _, _ in pairs))
            # every selected row belongs to a drawn patient and is distinct
            sel_pat_ok = True
            if sel_rows.size:
                sel_pats = set(cohort["patient_ids"][int(i)]
                               for i in np.unique(img_pat_idx[sel_rows]))
                sel_pat_ok = sel_pats.issubset(drawn_set) \
                    and len(sel_pats) == len(drawn_set)
            n_sel_by_drawn = Counter()
            for r in sel_rows:
                n_sel_by_drawn[cohort["patient_ids"][int(img_pat_idx[int(r)])]] += 1
            cap_ok = True
            for dp, rp, ns, na in pairs:
                allowed = int(cohort["patient_n_biop_images"][p_index[rp]])
                cap_ok = cap_ok and (na == allowed
                                     and n_sel_by_drawn[dp] <= allowed
                                     and n_sel_by_drawn[dp] == ns)
            per_draw.append({
                "draw": int(d),
                "s_patient_count_equals_armc": bool(len(s_pat) == len(armc_pat)),
                "s_negative_count_equals_armc": bool(len(s_neg) == k),
                "simg_patient_count_equals_armc": bool(
                    len(si_pat) == len(armc_pat)),
                "simg_negative_count_equals_armc": bool(len(si_neg) == k),
                "s_same_drawn_patients_as_simg": bool(s_neg == si_neg),
                "no_test_patient_in_training": bool(
                    not (s_pat & test_patient_set)
                    and not (si_pat & test_patient_set)
                    and not (armc_pat & test_patient_set)),
                "positive_rows_equal_armC": bool(
                    np.array_equal(s_mask & pos_rows, pos_rows)
                    and np.array_equal(si_mask & pos_rows, pos_rows)
                    and (bool(np.all(
                        cohort["patient_label"][
                            img_pat_idx[np.flatnonzero(s_mask & ~pos_rows)]]
                        == 0)) if np.any(s_mask & ~pos_rows) else True)
                    and (bool(np.all(
                        cohort["patient_label"][
                            img_pat_idx[np.flatnonzero(si_mask & ~pos_rows)]]
                        == 0)) if np.any(si_mask & ~pos_rows) else True)),
                "drawn_from_training_negatives": bool(
                    drawn_set.issubset(cands) and len(drawn_set) == k),
                "drawn_without_replacement": bool(len(drawn) == k),
                "added_rows_are_negative_patients": bool(
                    s_neg.issubset(cands) and si_neg.issubset(cands)),
                "s_rows_exact": s_exact,
                "simg_rows_exact": si_exact,
                "simg_pairing_ok": bool(pair_ok),
                "simg_selected_images_ok": bool(sel_pat_ok and cap_ok),
            })
        out[str(f)] = {
            "n_draws": int(n_draws),
            "per_draw": per_draw,
            "all_pass": bool(all(all(v for kk, v in rec.items()
                                     if kk != "draw") for rec in per_draw)),
            "armC_n_train_patients": int(len(armc_pat)),
            "armC_k_biopsied_negatives": int(k),
        }
    return out


def summarize_training_counts(cohort, plans):
    """Mean over partitions of per-partition mean over folds (and draws)."""
    arms = ("A", "C", "S", "Simg")
    key_of = {"A": "counts_A", "C": "counts_C"}
    fields = ["n_patients", "n_positive_patients", "n_negative_patients",
              "n_negative_images", "n_positive_images",
              "share_not_biopsied", "share_not_biopsied_images"]
    out = {a: {} for a in arms}
    per_part_vals = {a: {s: {} for s in plans} for a in arms}
    simg_c_neg = []
    simg_c_total = []
    for a in arms:
        for salt in sorted(plans):
            plan = plans[salt]
            folds = plan["folds"]
            per_fold = {}
            for f in sorted(folds):
                fr = folds[f]
                if a in ("A", "C"):
                    per_fold[f] = fr[key_of[a]]
                elif a == "S":
                    rows = fr["counts_S_per_draw"]
                    per_fold[f] = {kk: float(np.mean(
                        [float(r[kk]) for r in rows if r[kk] is not None]))
                        if any(r[kk] is not None for r in rows) else None
                        for kk in fields}
                else:
                    rows = fr["counts_Simg_per_draw"]
                    per_fold[f] = {kk: float(np.mean(
                        [float(r[kk]) for r in rows if r[kk] is not None]))
                        if any(r[kk] is not None for r in rows) else None
                        for kk in fields}
            for kk in fields:
                vals = [per_fold[f][kk] for f in per_fold
                        if per_fold[f].get(kk) is not None]
                per_part_vals[a][salt][kk] = (
                    float(np.mean(vals)) if vals else None)
            if a == "Simg":
                c_neg = float(np.mean([
                    folds[f]["counts_C"]["n_negative_images"]
                    for f in folds]))
                c_tot = float(np.mean([
                    folds[f]["counts_C"]["n_negative_images"]
                    + folds[f]["counts_C"]["n_positive_images"]
                    for f in folds]))
                simg_neg = per_part_vals["Simg"][salt]["n_negative_images"]
                simg_tot = float(np.mean([
                    folds[f]["counts_Simg_per_draw"][d]["n_negative_images"]
                    + folds[f]["counts_Simg_per_draw"][d]["n_positive_images"]
                    for f in folds for d in range(len(folds[f][
                        "counts_Simg_per_draw"]))]))
                simg_c_neg.append((c_neg, simg_neg))
                simg_c_total.append((c_tot, simg_tot))
        for kk in fields:
            vals = [per_part_vals[a][s][kk] for s in sorted(plans)
                    if per_part_vals[a][s][kk] is not None]
            out[a][kk] = float(np.mean(vals)) if vals else None
        out[a]["per_partition"] = {
            s: {kk: per_part_vals[a][s][kk] for kk in fields}
            for s in sorted(plans)}
    mean_c_neg = float(np.mean([x[0] for x in simg_c_neg]))
    mean_si_neg = float(np.mean([x[1] for x in simg_c_neg]))
    mean_c_tot = float(np.mean([x[0] for x in simg_c_total]))
    mean_si_tot = float(np.mean([x[1] for x in simg_c_total]))
    pct_neg = (100.0 * (mean_si_neg - mean_c_neg) / mean_c_neg
               if mean_c_neg else None)
    pct_tot = (100.0 * (mean_si_tot - mean_c_tot) / mean_c_tot
               if mean_c_tot else None)
    realised = {}
    neg_C, neg_S, neg_Simg = [], [], []
    for salt in sorted(plans):
        plan = plans[salt]
        folds_detail = {}
        for f in sorted(plan["folds"]):
            fr = plan["folds"][f]
            c_neg = int(fr["counts_C"]["n_negative_images"])
            s_list = [int(r["n_negative_images"])
                      for r in fr["counts_S_per_draw"]]
            si_list = [int(r["n_negative_images"])
                       for r in fr["counts_Simg_per_draw"]]
            folds_detail[str(f)] = {
                "C": c_neg, "S": s_list, "Simg": si_list}
            neg_C.append(c_neg)
            neg_S.extend(s_list)
            neg_Simg.extend(si_list)
        realised[str(salt)] = {"folds": folds_detail}
    mean_c_real = float(np.mean(neg_C)) if neg_C else None
    mean_s_real = float(np.mean(neg_S)) if neg_S else None
    mean_si_real = float(np.mean(neg_Simg)) if neg_Simg else None
    pct_si_c = (100.0 * (mean_si_real - mean_c_real) / mean_c_real
                if mean_c_real else None)
    pct_s_c = (100.0 * (mean_s_real - mean_c_real) / mean_c_real
               if mean_c_real else None)
    realised["overall"] = {
        "definition": ("negative-image totals per partition, outer fold "
                       "(0..4) and draw (0..n_draws-1); C is a single "
                       "number per fold/draw (biopsied images of the "
                       "replaced biopsied-negative training patients), S "
                       "is all images of the drawn negative patients, "
                       "Simg is the selected images of the drawn negative "
                       "patients"),
        "mean_negative_images_C": mean_c_real,
        "mean_negative_images_S": mean_s_real,
        "mean_negative_images_Simg": mean_si_real,
        "pct_diff_Simg_vs_C": pct_si_c,
        "pct_diff_S_vs_C": pct_s_c,
        "Simg_vs_C_over_5pct": bool(pct_si_c is not None
                                    and abs(pct_si_c) > 5.0),
    }
    return {
        "arms": out,
        "realised_negative_images": realised,
        "Simg_vs_C_image_totals": {
            "mean_negative_images_C": mean_c_neg,
            "mean_negative_images_Simg": mean_si_neg,
            "negative_images_pct_diff": pct_neg,
            "mean_training_images_C": mean_c_tot,
            "mean_training_images_Simg": mean_si_tot,
            "training_images_pct_diff": pct_tot,
            "abs_negative_images_pct_over_5": bool(
                pct_neg is not None and abs(pct_neg) > 5.0),
            "abs_training_images_pct_over_5": bool(
                pct_tot is not None and abs(pct_tot) > 5.0),
            "definition": ("mean over partitions of the per-partition mean "
                           "over folds (over draws for Simg)"),
        },
    }


# --------------------------------------------------------------------------- #
# Group aggregation and metric helpers
# --------------------------------------------------------------------------- #
def group_stats(values, group_idx, pooling, n_groups=None):
    """Aggregate rows by integer group (present groups only).

    values: (n,) or (n, L) finite array.  Returns (present_groups sorted,
    aggregated array) with max or mean pooling.  Stable ordering preserves
    row order within a group.
    """
    v = np.asarray(values, dtype=np.float64)
    g = np.asarray(group_idx, dtype=np.int64)
    if v.shape[0] != g.shape[0]:
        raise E.EvalError("group_stats_length", {})
    squeeze = (v.ndim == 1)
    if squeeze:
        v = v[:, None]
    order = np.argsort(g, kind="stable")
    sg = g[order]
    starts = np.concatenate(([0], np.flatnonzero(sg[1:] != sg[:-1]) + 1))
    present = sg[starts]
    counts = np.diff(np.concatenate((starts, [g.size])))
    vo = v[order]
    if str(pooling) == "max":
        agg = np.maximum.reduceat(vo, starts, axis=0)
    elif str(pooling) == "mean":
        sums = np.add.reduceat(vo, starts, axis=0)
        agg = sums / counts[:, None].astype(np.float64)
    else:
        raise E.EvalError("pooling_invalid", {"pooling": pooling})
    if squeeze:
        return present, agg[:, 0]
    return present, agg


def fast_same_source_point(scores, sources, pos_idx, neg_idx):
    """Same-source AUROC over all positive-negative pairs pooled (point)."""
    s = np.asarray(scores, dtype=np.float64)
    pos_idx = np.asarray(pos_idx, dtype=np.int64)
    neg_idx = np.asarray(neg_idx, dtype=np.int64)
    if pos_idx.size == 0 or neg_idx.size == 0:
        return None
    src = list(sources)
    neg_by = {}
    for j in neg_idx:
        neg_by.setdefault(str(src[int(j)]), []).append(int(j))
    pos_by = {}
    for i in pos_idx:
        pos_by.setdefault(str(src[int(i)]), []).append(int(i))
    num = 0.0
    den = 0.0
    for g in sorted(set(pos_by) & set(neg_by)):
        pi = np.asarray(pos_by[g], dtype=np.int64)
        ni = np.asarray(neg_by[g], dtype=np.int64)
        ns = s[ni]
        order = np.argsort(ns, kind="mergesort")
        ns = ns[order]
        ps = s[pi]
        rl = np.searchsorted(ns, ps, side="left").astype(np.float64)
        rr = np.searchsorted(ns, ps, side="right").astype(np.float64)
        term = rl + 0.5 * (rr - rl)
        num += float(term.sum())
        den += float(pi.size) * float(ni.size)
    if den <= 0.0:
        return None
    return float(num / den)


def prepare_same_source(scores, sources, pos_idx, neg_idx):
    s = np.asarray(scores, dtype=np.float64)
    pos_idx = np.asarray(pos_idx, dtype=np.int64)
    neg_idx = np.asarray(neg_idx, dtype=np.int64)
    src = list(sources)
    neg_by = {}
    for j in neg_idx:
        neg_by.setdefault(str(src[int(j)]), []).append(int(j))
    pos_by = {}
    for i in pos_idx:
        pos_by.setdefault(str(src[int(i)]), []).append(int(i))
    out = []
    for g in sorted(set(pos_by) & set(neg_by)):
        pi = np.asarray(pos_by[g], dtype=np.int64)
        ni = np.asarray(neg_by[g], dtype=np.int64)
        ns = s[ni]
        order_local = np.argsort(ns, kind="mergesort")
        ni_sorted = ni[order_local]
        ns_sorted = ns[order_local]
        ps = s[pi]
        rl = np.searchsorted(ns_sorted, ps, side="left")
        rr = np.searchsorted(ns_sorted, ps, side="right")
        has_ties = bool(np.any(rr != rl))
        out.append({"source": g, "pos_idx": pi, "neg_order": ni_sorted,
                    "rankL": rl, "rankR": rr, "has_ties": has_ties})
    return {"groups": out, "n_pos": int(pos_idx.size),
            "n_neg": int(neg_idx.size)}


def boot_same_source_auc(prep, counts_T, chunk=250):
    B = int(counts_T.shape[1])
    out = np.full(B, np.nan, dtype=np.float64)
    if not prep["groups"]:
        return out
    C = int(chunk)
    for b0 in range(0, B, C):
        b1 = min(B, b0 + C)
        cb = counts_T[:, b0:b1]
        num = np.zeros(b1 - b0, dtype=np.float64)
        den = np.zeros(b1 - b0, dtype=np.float64)
        for grp in prep["groups"]:
            order = grp["neg_order"]
            Wn = np.ascontiguousarray(cb[order])
            m = int(order.size)
            Cn = np.empty((m + 1, b1 - b0), dtype=np.float64)
            Cn[0] = 0.0
            np.cumsum(Wn, axis=0, out=Cn[1:])
            term = Cn[grp["rankL"]]
            if grp["has_ties"]:
                term = term + 0.5 * (Cn[grp["rankR"]] - term)
            Wp = np.ascontiguousarray(cb[grp["pos_idx"]])
            num += np.einsum("pb,pb->b", Wp, term)
            den += Wp.sum(axis=0) * Cn[m]
        ok = den > 0.0
        arr = np.full(b1 - b0, np.nan, dtype=np.float64)
        arr[ok] = num[ok] / den[ok]
        out[b0:b1] = arr
    return out


fast_matched_point = fast_same_source_point
prepare_matched = prepare_same_source
boot_matched_auc = boot_same_source_auc


def auroc_three_subsets(counts_T, scores, pos_idx, neg_all_idx,
                        neg_ret_idx, neg_rem_idx, chunk=250):
    """Exact bootstrap AUROC for all/retained/removed negative subsets.

    Vectorised from fix6a_analysis.boot_auc_all_subsets: tie-aware rank
    formula from patient multiplicity counts; identical to average-rank
    sklearn AUROC on each resampled multiset.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    pos_idx = np.asarray(pos_idx, dtype=np.int64)
    neg_all_idx = np.asarray(neg_all_idx, dtype=np.int64)
    m = int(neg_all_idx.size)
    B = int(counts_T.shape[1])
    out = {k: np.full(B, np.nan, dtype=np.float64)
           for k in ("all_neg", "retained_neg", "removed_neg")}
    if m == 0 or pos_idx.size == 0:
        return out
    order = neg_all_idx[np.argsort(s[neg_all_idx], kind="mergesort")]
    pos_scores = s[pos_idx]
    neg_scores = s[order]
    rl = np.searchsorted(neg_scores, pos_scores, side="left")
    rr = np.searchsorted(neg_scores, pos_scores, side="right")
    has_ties = bool(np.any(rr != rl))
    ret_set = set(int(i) for i in np.asarray(neg_ret_idx, dtype=np.int64))
    rem_set = set(int(i) for i in np.asarray(neg_rem_idx, dtype=np.int64))
    ret_mask = np.array([1.0 if int(i) in ret_set else 0.0 for i in order])
    rem_mask = np.array([1.0 if int(i) in rem_set else 0.0 for i in order])
    specs = (("all_neg", None), ("retained_neg", ret_mask),
             ("removed_neg", rem_mask))
    C = int(chunk)
    for b0 in range(0, B, C):
        b1 = min(B, b0 + C)
        cb = counts_T[:, b0:b1]
        Wn = np.ascontiguousarray(cb[order])
        Wp = np.ascontiguousarray(cb[pos_idx])
        p_tot = Wp.sum(axis=0)
        for name, mask in specs:
            Wneg = Wn if mask is None else Wn * mask[:, None]
            Cn = np.empty((m + 1, b1 - b0), dtype=np.float64)
            Cn[0] = 0.0
            np.cumsum(Wneg, axis=0, out=Cn[1:])
            cl = Cn[rl]
            term = (cl + 0.5 * (Cn[rr] - cl)) if has_ties else cl
            num = np.einsum("pb,pb->b", Wp, term)
            n_tot = Cn[m]
            valid = (p_tot > 0.0) & (n_tot > 0.0)
            arr = np.full(b1 - b0, np.nan, dtype=np.float64)
            arr[valid] = num[valid] / (p_tot[valid] * n_tot[valid])
            out[name][b0:b1] = arr
    return out


def boot_auc_plain(counts_T, scores, pos_idx, neg_idx, chunk=250):
    """Exact bootstrap AUROC for one positive set vs one negative set."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    pos_idx = np.asarray(pos_idx, dtype=np.int64)
    neg_idx = np.asarray(neg_idx, dtype=np.int64)
    B = int(counts_T.shape[1])
    out = np.full(B, np.nan, dtype=np.float64)
    if pos_idx.size == 0 or neg_idx.size == 0:
        return out
    order = neg_idx[np.argsort(s[neg_idx], kind="mergesort")]
    ns = s[order]
    ps = s[pos_idx]
    rl = np.searchsorted(ns, ps, side="left")
    rr = np.searchsorted(ns, ps, side="right")
    has_ties = bool(np.any(rr != rl))
    m = int(order.size)
    C = int(chunk)
    for b0 in range(0, B, C):
        b1 = min(B, b0 + C)
        cb = counts_T[:, b0:b1]
        Wn = np.ascontiguousarray(cb[order])
        Cn = np.empty((m + 1, b1 - b0), dtype=np.float64)
        Cn[0] = 0.0
        np.cumsum(Wn, axis=0, out=Cn[1:])
        cl = Cn[rl]
        term = (cl + 0.5 * (Cn[rr] - cl)) if has_ties else cl
        Wp = np.ascontiguousarray(cb[pos_idx])
        num = np.einsum("pb,pb->b", Wp, term)
        p_tot = Wp.sum(axis=0)
        n_tot = Cn[m]
        valid = (p_tot > 0.0) & (n_tot > 0.0)
        arr = np.full(b1 - b0, np.nan, dtype=np.float64)
        arr[valid] = num[valid] / (p_tot[valid] * n_tot[valid])
        out[b0:b1] = arr
    return out


def bootstrap_counts(n_full, n_boot=BOOT_N, seed=BOOT_SEED):
    rng = np.random.default_rng(int(seed))
    counts = np.zeros((int(n_boot), int(n_full)), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = rng.integers(0, int(n_full), size=int(n_full))
        counts[b] = np.bincount(idx, minlength=int(n_full))
    return counts


def auroc_pair(pos_scores, neg_scores):
    return E._binary_contrast_auc(pos_scores, neg_scores)


# --------------------------------------------------------------------------- #
# Point metrics and protocol bootstrap per cell
# --------------------------------------------------------------------------- #
_BOOT_STATE = {}


def _point_metrics(scores, labels, sources, band_keys, cntsrc_keys,
                   pos_idx, all_neg_idx, ret_idx, rem_idx, want_source=True):
    a_all = float(E.auroc(labels, scores))
    a_ret = auroc_pair(scores[pos_idx], scores[ret_idx])
    a_rem = auroc_pair(scores[pos_idx], scores[rem_idx])
    if a_ret is not None:
        a_ret = float(a_ret)
    if a_rem is not None:
        a_rem = float(a_rem)
    out = {
        "auc_all": a_all,
        "auc_retained": a_ret,
        "auc_removed": a_rem,
        "gap": (float(a_all - a_ret) if a_ret is not None else None),
    }
    if want_source:
        sa = fast_same_source_point(scores, sources, pos_idx, all_neg_idx)
        sr = fast_same_source_point(scores, sources, pos_idx, ret_idx)
        out["src_auc_all"] = sa
        out["src_auc_retained"] = sr
        out["src_gap"] = (float(sa - sr)
                          if (sa is not None and sr is not None) else None)
    for prefix, keys in (("cnt", band_keys), ("cntsrc", cntsrc_keys)):
        ka = fast_matched_point(scores, keys, pos_idx, all_neg_idx)
        kr = fast_matched_point(scores, keys, pos_idx, ret_idx)
        out[prefix + "_auc_all"] = ka
        out[prefix + "_auc_retained"] = kr
        out[prefix + "_gap"] = (float(ka - kr)
                                if (ka is not None and kr is not None)
                                else None)
    return out


def _bootstrap_one_score_vector(counts_T, scores, pos_idx, all_neg_idx,
                                ret_idx, rem_idx, sources, band_keys,
                                cntsrc_keys, want_source=True):
    plain = auroc_three_subsets(counts_T, scores, pos_idx, all_neg_idx,
                               ret_idx, rem_idx)
    out = {
        "auc_all": plain["all_neg"],
        "auc_retained": plain["retained_neg"],
        "auc_removed": plain["removed_neg"],
        "gap": plain["all_neg"] - plain["retained_neg"],
    }
    if want_source:
        prep_all = prepare_same_source(scores, sources, pos_idx, all_neg_idx)
        prep_ret = prepare_same_source(scores, sources, pos_idx, ret_idx)
        sa = boot_same_source_auc(prep_all, counts_T)
        sr = boot_same_source_auc(prep_ret, counts_T)
        out["src_auc_all"] = sa
        out["src_auc_retained"] = sr
        out["src_gap"] = sa - sr
    for prefix, keys in (("cnt", band_keys), ("cntsrc", cntsrc_keys)):
        pa = prepare_matched(scores, keys, pos_idx, all_neg_idx)
        pr = prepare_matched(scores, keys, pos_idx, ret_idx)
        ba = boot_matched_auc(pa, counts_T)
        br = boot_matched_auc(pr, counts_T)
        out[prefix + "_auc_all"] = ba
        out[prefix + "_auc_retained"] = br
        out[prefix + "_gap"] = ba - br
    return out


def estimate_one_cell(cell, cohort, per_partition, n_draws, counts_T,
                      alpha=ALPHA, want_source=True):
    labels = cohort["patient_label"]
    biopsied = cohort["patient_biopsied"].astype(bool)
    sources = cohort["patient_source"]
    pos_idx = np.flatnonzero(labels == 1)
    all_neg = np.flatnonzero(labels == 0)
    ret_idx = np.flatnonzero((labels == 0) & biopsied)
    rem_idx = np.flatnonzero((labels == 0) & (~biopsied))
    band_keys = patient_count_bands(cohort)
    cntsrc_keys = patient_band_source_keys(cohort)
    salts = list(PARTITIONS)
    B = int(counts_T.shape[1])

    pp = {est: [] for est in ESTIMANDS}
    boot_parts = {s: {} for s in salts}
    diag = {"n_boot": B, "dropped": {}}

    for salt in salts:
        rec = per_partition[salt]
        # ---- Arm A / C ----
        boot_comp = {}
        for arm in ("A", "C"):
            scores = np.asarray(rec["scores_" + arm][cell], dtype=np.float64)
            pm = _point_metrics(scores, labels, sources, band_keys,
                               cntsrc_keys, pos_idx, all_neg,
                               ret_idx, rem_idx, want_source=want_source)
            base_keys = ["auc_all", "auc_retained", "auc_removed", "gap"]
            if want_source:
                base_keys += ["src_auc_all", "src_auc_retained", "src_gap"]
            base_keys += ["cnt_auc_all", "cnt_auc_retained", "cnt_gap",
                          "cntsrc_auc_all", "cntsrc_auc_retained",
                          "cntsrc_gap"]
            for k in base_keys:
                pp["%s_%s" % (k, arm)].append(pm[k])
            b = _bootstrap_one_score_vector(
                counts_T, scores, pos_idx, all_neg, ret_idx, rem_idx,
                sources, band_keys, cntsrc_keys, want_source=want_source)
            for k, v in b.items():
                boot_comp["%s_%s" % (k, arm)] = v
        # ---- B / Cbio ----
        for arm in ("B", "Cbio"):
            scores = np.asarray(rec["scores_" + arm][cell], dtype=np.float64)
            pv = auroc_pair(scores[pos_idx], scores[ret_idx])
            pv = None if pv is None else float(pv)
            pp["auc_" + arm].append(pv)
            boot_comp["auc_" + arm] = boot_auc_plain(
                counts_T, scores, pos_idx, ret_idx)
        # ---- S / Simg per draw ----
        for arm in ("S", "Simg"):
            arr = np.asarray(rec["scores_" + arm][cell], dtype=np.float64)
            if arr.shape != (int(n_draws), cohort["n_patients"]):
                raise E.EvalError("scores_S_shape",
                                  {"cell": cell, "salt": salt,
                                   "arm": arm, "shape": list(arr.shape)})
            keys = ["auc_all", "auc_retained", "auc_removed", "gap"]
            if want_source:
                keys += ["src_auc_all", "src_auc_retained", "src_gap"]
            keys += ["cnt_auc_all", "cnt_auc_retained", "cnt_gap",
                     "cntsrc_auc_all", "cntsrc_auc_retained", "cntsrc_gap"]
            acc_point = {k: [] for k in keys}
            acc_boot = {k: np.zeros(B, dtype=np.float64) for k in keys}
            for d in range(int(n_draws)):
                sd = arr[d]
                pm = _point_metrics(sd, labels, sources, band_keys,
                                    cntsrc_keys, pos_idx, all_neg,
                                    ret_idx, rem_idx,
                                    want_source=want_source)
                for k in keys:
                    acc_point[k].append(pm[k])
                b = _bootstrap_one_score_vector(
                    counts_T, sd, pos_idx, all_neg, ret_idx, rem_idx,
                    sources, band_keys, cntsrc_keys,
                    want_source=want_source)
                for k in keys:
                    acc_boot[k] = acc_boot[k] + b[k]
            for k in keys:
                pp["%s_%s" % (k, arm)].append(_mean_or_none(acc_point[k]))
                boot_comp["%s_%s" % (k, arm)] = acc_boot[k] / float(n_draws)
        # composite point values per partition
        def _diff(a, b):
            va = pp[a][-1]
            vb = pp[b][-1]
            return (float(va - vb) if (va is not None and vb is not None)
                    else None)
        pp["delta_images"].append(_diff("auc_retained_A", "auc_B"))
        pp["delta_train"].append(_diff("auc_B", "auc_Cbio"))
        pp["gap_A_minus_C"].append(_diff("gap_A", "gap_C"))
        pp["gap_A_minus_S"].append(_diff("gap_A", "gap_S"))
        pp["gap_S_minus_C"].append(_diff("gap_S", "gap_C"))
        pp["gap_Simg_minus_C"].append(_diff("gap_Simg", "gap_C"))
        pp["gap_A_minus_Simg"].append(_diff("gap_A", "gap_Simg"))
        pp["src_gap_Simg_minus_C"].append(
            _diff("src_gap_Simg", "src_gap_C"))
        pp["cnt_gap_Simg_minus_C"].append(_diff("cnt_gap_Simg", "cnt_gap_C"))
        pp["cntsrc_gap_Simg_minus_C"].append(
            _diff("cntsrc_gap_Simg", "cntsrc_gap_C"))

        # bootstrap composites for this partition
        def bdiff(a, b):
            return boot_comp[a] - boot_comp[b]
        boot_comp["delta_images"] = bdiff("auc_retained_A", "auc_B")
        boot_comp["delta_train"] = bdiff("auc_B", "auc_Cbio")
        boot_comp["gap_A_minus_C"] = bdiff("gap_A", "gap_C")
        boot_comp["gap_A_minus_S"] = bdiff("gap_A", "gap_S")
        boot_comp["gap_S_minus_C"] = bdiff("gap_S", "gap_C")
        boot_comp["gap_Simg_minus_C"] = bdiff("gap_Simg", "gap_C")
        boot_comp["gap_A_minus_Simg"] = bdiff("gap_A", "gap_Simg")
        if want_source:
            boot_comp["src_gap_Simg_minus_C"] = bdiff("src_gap_Simg",
                                                      "src_gap_C")
        boot_comp["cnt_gap_Simg_minus_C"] = bdiff("cnt_gap_Simg",
                                                  "cnt_gap_C")
        boot_comp["cntsrc_gap_Simg_minus_C"] = bdiff("cntsrc_gap_Simg",
                                                     "cntsrc_gap_C")
        boot_parts[salt] = boot_comp

    result = {}
    for est in ESTIMANDS:
        vals = pp[est]
        point = _mean_or_none(vals)
        arrs = []
        for salt in salts:
            a = boot_parts[salt].get(est)
            if a is None and est.startswith("src_") and not want_source:
                a = np.full(B, np.nan)
            if a is None:
                raise E.EvalError("bootstrap_estimand_missing",
                                  {"cell": cell, "estimand": est})
            arrs.append(a)
        pooled = np.mean(np.stack(arrs, axis=0), axis=0)
        ci = _percentile_ci(pooled, alpha)
        n_used = int(np.sum(np.isfinite(pooled)))
        diag["dropped"][est] = {"n_used": n_used,
                                "n_dropped": int(B - n_used)}
        result[est] = {
            "point": point,
            "ci_lo": None if ci[0] is None else float(ci[0]),
            "ci_hi": None if ci[1] is None else float(ci[1]),
            "per_partition": [float(v) if v is not None else None
                              for v in vals],
        }
    return result, diag


def _estimate_cell_worker(cell):
    st = _BOOT_STATE
    return cell, estimate_one_cell(
        cell, st["cohort"], st["per_partition"], st["n_draws"],
        st["counts_T"], alpha=st["alpha"], want_source=st["want_source"])[0], \
        None


def estimate_cells(cohort, per_partition, n_draws, *, n_boot=BOOT_N,
                   seed=BOOT_SEED, alpha=ALPHA, workers=1,
                   want_source=True, cells=CELLS):
    n_pat = cohort["n_patients"]
    if int(n_boot) < 1:
        raise E.EvalError("n_boot_invalid", {})
    counts = bootstrap_counts(n_pat, n_boot=n_boot, seed=seed)
    counts_T = np.ascontiguousarray(counts.T)
    out = {}
    diags = {}
    if int(workers) > 1 and len(cells) > 1:
        import concurrent.futures
        import multiprocessing as mp
        _BOOT_STATE.clear()
        _BOOT_STATE.update({"cohort": cohort, "per_partition": per_partition,
                            "n_draws": int(n_draws), "counts_T": counts_T,
                            "alpha": float(alpha),
                            "want_source": bool(want_source)})
        ctx = mp.get_context("fork")
        ex = concurrent.futures.ProcessPoolExecutor(
            max_workers=int(workers), mp_context=ctx)
        try:
            futs = [ex.submit(_estimate_cell_worker, c) for c in cells]
            for fut in futs:
                c, res, _ = fut.result()
                out[c] = res
        finally:
            ex.shutdown(wait=True, cancel_futures=True)
            _BOOT_STATE.clear()
    else:
        for c in cells:
            res, diag = estimate_one_cell(
                c, cohort, per_partition, n_draws, counts_T, alpha=alpha,
                want_source=want_source)
            out[c] = res
            diags[c] = diag
    return out, {
        "n_boot": int(n_boot), "seed": int(seed), "alpha": float(alpha),
        "rng": "numpy.random.default_rng(%d) (PCG64 default)" % int(seed),
        "index_call": ("per draw rng.integers(0, %d, size=%d), sequential "
                       "d=1..n_boot, multiplicity preserved"
                       % (n_pat, n_pat)),
        "patient_order": "patient_id strings sorted ascending",
        "shared_index": ("one patient resample per draw applied to every "
                         "arm, cell, partition and draw"),
        "average": ("per bootstrap draw: mean over draws (S/Simg), then "
                    "mean over the 10 partitions; 2.5th and 97.5th "
                    "percentiles (numpy linear)"),
        "drop_rule": ("a draw is dropped for an estimand if a needed AUROC "
                      "lacks a class in the resampled patient set"),
        "estimand_definitions": {
            "auc_all_X": "AUROC of positive vs all negative patients",
            "auc_retained_X": "AUROC positives vs retained (biopsied) negatives",
            "auc_removed_X": "AUROC positives vs removed (not biopsied) negatives",
            "gap_X": "auc_all_X - auc_retained_X",
            "src_auc_all_X": "same-source pairs only, positives vs all negatives",
            "src_auc_retained_X": "same-source pairs only, positives vs retained negatives",
            "src_gap_X": "src_auc_all_X - src_auc_retained_X",
            "auc_B": "AUROC of Arm B (A models on biopsied images) on biopsied patients",
            "auc_Cbio": "AUROC of Arm C on biopsied images of biopsied patients",
            "delta_images": "auc_retained_A - auc_B",
            "delta_train": "auc_B - auc_Cbio",
            "gap_A_minus_C": "gap_A - gap_C within each bootstrap draw",
            "gap_A_minus_S": "gap_A - gap_S within each bootstrap draw",
            "gap_S_minus_C": "gap_S - gap_C within each bootstrap draw",
            "gap_Simg_minus_C": "gap_Simg - gap_C within each bootstrap draw",
            "gap_A_minus_Simg": "gap_A - gap_Simg within each bootstrap draw",
            "src_gap_Simg_minus_C": "src_gap_Simg - src_gap_C within each bootstrap draw",
            "cnt_auc_all_X": ("Amendment 1: positives vs all negatives, only "
                              "pairs in the same image-count band, all pairs "
                              "pooled"),
            "cnt_auc_retained_X": ("Amendment 1: positives vs retained "
                                   "negatives in the same image-count band"),
            "cnt_gap_X": "cnt_auc_all_X - cnt_auc_retained_X",
            "cnt_gap_Simg_minus_C": ("cnt_gap_Simg - cnt_gap_C within each "
                                     "bootstrap draw"),
            "cntsrc_auc_all_X": ("Amendment 1: pairs matched on both "
                                 "image-count band and source"),
            "cntsrc_auc_retained_X": ("Amendment 1: positives vs retained "
                                      "negatives matched on band and source"),
            "cntsrc_gap_X": "cntsrc_auc_all_X - cntsrc_auc_retained_X",
            "cntsrc_gap_Simg_minus_C": ("cntsrc_gap_Simg - cntsrc_gap_C "
                                        "within each bootstrap draw"),
        },
    }


# --------------------------------------------------------------------------- #
# Bag size, counts, fixed cutoff, reading rules
# --------------------------------------------------------------------------- #
def compute_bag_size(cohort):
    labels = cohort["patient_label"]
    biopsied = cohort["patient_biopsied"].astype(bool)
    n_img = cohort["patient_n_images"].astype(np.float64)
    pos_idx = np.flatnonzero(labels == 1)
    ret_idx = np.flatnonzero((labels == 0) & biopsied)
    rem_idx = np.flatnonzero((labels == 0) & (~biopsied))

    def _stats(idx):
        vals = n_img[idx]
        if vals.size == 0:
            return {"n_patients": 0, "mean": None, "median": None,
                    "min": None, "max": None, "total_images": 0}
        return {"n_patients": int(vals.size),
                "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "min": int(vals.min()), "max": int(vals.max()),
                "total_images": int(vals.sum())}

    return {
        "auc_all": float(E.auroc(labels, n_img)),
        "auc_retained": auroc_pair(n_img[pos_idx], n_img[ret_idx]),
        "auc_removed": auroc_pair(n_img[pos_idx], n_img[rem_idx]),
        "images_per_patient_by_group": {
            "positive": _stats(pos_idx),
            "retained_negative": _stats(ret_idx),
            "removed_negative": _stats(rem_idx),
            "all_negative": _stats(np.concatenate([ret_idx, rem_idx])),
            "all_patients": _stats(np.arange(cohort["n_patients"])),
        },
    }


def compute_counts(cohort, extra_counts=None):
    labels = cohort["patient_label"]
    biopsied = cohort["patient_biopsied"].astype(bool)
    sources = cohort["patient_source"]
    n_img_pat = cohort["patient_n_images"]
    counts = {
        "n_images": int(cohort["n_images"]),
        "n_patients": int(cohort["n_patients"]),
        "n_positive_patients": int(np.sum(labels == 1)),
        "n_negative_patients": int(np.sum(labels == 0)),
        "n_biopsied_patients": int(np.sum(biopsied)),
        "n_retained_negatives": int(np.sum((labels == 0) & biopsied)),
        "n_removed_negatives": int(np.sum((labels == 0) & (~biopsied))),
        "n_positive_images": int(np.sum(cohort["image_label"] == 1)),
        "n_biopsied_images": int(np.sum(cohort["image_biopsied"] == 1)),
    }
    by_src = {}
    for i, s in enumerate(sources):
        d = by_src.setdefault(str(s), {
            "n_patients": 0, "n_images": 0, "n_positive_patients": 0,
            "n_negative_patients": 0, "n_retained_negatives": 0,
            "n_removed_negatives": 0, "n_biopsied_patients": 0,
            "n_non_biopsied_negative_patients": 0,
        })
        d["n_patients"] += 1
        d["n_images"] += int(n_img_pat[i])
        if int(labels[i]) == 1:
            d["n_positive_patients"] += 1
        else:
            d["n_negative_patients"] += 1
            if bool(biopsied[i]):
                d["n_retained_negatives"] += 1
            else:
                d["n_removed_negatives"] += 1
        if bool(biopsied[i]):
            d["n_biopsied_patients"] += 1
        elif int(labels[i]) == 0:
            d["n_non_biopsied_negative_patients"] += 1
    counts["by_source"] = by_src
    bands = patient_count_bands(cohort)
    by_band_group = {}
    by_band_src_group = {}
    for i in range(cohort["n_patients"]):
        b = str(bands[i])
        src = str(sources[i])
        if int(labels[i]) == 1:
            grp = "positive"
        elif bool(biopsied[i]):
            grp = "retained_negative"
        else:
            grp = "removed_negative"
        gb = by_band_group.setdefault(b, {
            "positive": 0, "retained_negative": 0, "removed_negative": 0,
            "all_negative": 0, "total": 0})
        gb[grp] += 1
        if grp != "positive":
            gb["all_negative"] += 1
        gb["total"] += 1
        sb = by_band_src_group.setdefault(b, {}).setdefault(
            src, {"positive": 0, "retained_negative": 0,
                  "removed_negative": 0, "all_negative": 0, "total": 0})
        sb[grp] += 1
        if grp != "positive":
            sb["all_negative"] += 1
        sb["total"] += 1
    counts["count_bands"] = {
        "definition": ("total images per patient in the final cohort; bands "
                       "2-5, 6-10, 11-20, 21-40, 41+ (plus band '1' for any "
                       "single-image patient, if present)"),
        "band_order": [COUNT_BAND_ONE] + list(COUNT_BAND_LABELS),
        "by_band_group": by_band_group,
        "by_band_source_group": by_band_src_group,
    }
    if extra_counts:
        for k, v in extra_counts.items():
            counts[k] = v
    return counts


def compute_fixed_cutoff(cohort, per_partition):
    labels = cohort["patient_label"]
    biopsied = cohort["patient_biopsied"].astype(bool)
    pos = labels == 1
    neg_all = labels == 0
    neg_ret = neg_all & biopsied
    out = {}
    for cell in CELLS:
        sens_l = []
        spec_all_l = []
        spec_ret_l = []
        cut_l = []
        per_part_cut = []
        for salt in PARTITIONS:
            rec = per_partition[salt]
            scores = np.asarray(rec["scores_A"][cell], dtype=np.float64)
            thr = rec["fold_thresholds_A"][cell]
            if len(thr) != N_FOLDS:
                raise E.EvalError("fold_thresholds_length", {
                    "cell": cell, "salt": salt, "n": len(thr)})
            per_part_cut.append([float(x) for x in thr])
            pf = patient_folds(cohort, salt)
            pred = np.zeros(cohort["n_patients"], dtype=bool)
            for f in range(N_FOLDS):
                m = pf == f
                pred[m] = scores[m] >= float(thr[f])
            cut_l.append(float(np.mean([float(x) for x in thr])))
            tp = int(np.sum(pred & pos))
            fn = int(np.sum((~pred) & pos))
            sens_l.append(float(tp) / float(tp + fn) if (tp + fn) else None)
            tn_a = int(np.sum((~pred) & neg_all))
            fp_a = int(np.sum(pred & neg_all))
            spec_all_l.append(float(tn_a) / float(tn_a + fp_a)
                              if (tn_a + fp_a) else None)
            tn_r = int(np.sum((~pred) & neg_ret))
            fp_r = int(np.sum(pred & neg_ret))
            spec_ret_l.append(float(tn_r) / float(tn_r + fp_r)
                              if (tn_r + fp_r) else None)
        out[cell] = {
            "sensitivity": _mean_or_none(sens_l),
            "specificity_all": _mean_or_none(spec_all_l),
            "specificity_retained": _mean_or_none(spec_ret_l),
            "mean_cutoff": _mean_or_none(cut_l),
            "per_partition_cutoffs": per_part_cut,
            "cutoff_fold_order": [int(f) for f in range(N_FOLDS)],
            "partition_order": list(PARTITIONS),
        }
    return out


def compute_reading_rules(cells):
    # 1. primary selection gap
    ga = cells[PRIMARY_CELL]["gap_A"]
    parts = ga["per_partition"]
    n_pos_parts = int(sum(1 for v in parts if v is not None and float(v) > 0))
    enc_max = {}
    for b in BACKBONES:
        g = cells[b + "__max"]["gap_A"]
        enc_max[b] = {"point": g["point"], "ci_lo": g["ci_lo"],
                      "ci_hi": g["ci_hi"],
                      "positive": bool(g["point"] is not None
                                       and float(g["point"]) > 0)}
    all_enc_positive = bool(all(v["positive"] for v in enc_max.values()))
    ci_lo_ok = bool(ga["ci_lo"] is not None
                    and float(ga["ci_lo"]) >= PRIMARY_GAP_THRESHOLD)
    parts_ok = bool(n_pos_parts >= 8)
    selection_status = "MET" if (ci_lo_ok and parts_ok
                                 and all_enc_positive) else "NOT MET"
    selection = {
        "rule": ("Selection gap replicates if P1's material rule is met: "
                 "lower limit of the primary (gap_A, dinov2__max) >= 0.02, "
                 "same sign in >= 8 of 10 partitions, and in all three "
                 "encoders (max pooling cells)"),
        "primary_cell": PRIMARY_CELL,
        "primary_point": ga["point"],
        "primary_ci_lo": ga["ci_lo"], "primary_ci_hi": ga["ci_hi"],
        "threshold": PRIMARY_GAP_THRESHOLD,
        "ci_lo_ge_threshold": ci_lo_ok,
        "positive_partitions_primary": n_pos_parts,
        "ge_8_of_10_positive_partitions": parts_ok,
        "encoders_max_pooling": enc_max,
        "positive_in_all_three_encoders": all_enc_positive,
        "status": selection_status,
    }
    # 2. training dependence
    sec = cells[PRIMARY_CELL]["gap_Simg_minus_C"]
    sec_ci_lo_ok = bool(sec["ci_lo"] is not None and float(sec["ci_lo"]) > 0.0)
    cell_points = {c: cells[c]["gap_Simg_minus_C"]["point"] for c in CELLS}
    all_positive = bool(all(v is not None and float(v) > 0.0
                            for v in cell_points.values()))
    training = {
        "rule": ("Training dependence replicates if the 95% interval for "
                 "gap_Simg minus gap_C is above 0 in the primary cell "
                 "(dinov2__max) and the estimate is positive in all six "
                 "cells"),
        "primary_cell": PRIMARY_CELL,
        "primary_point": sec["point"],
        "primary_ci_lo": sec["ci_lo"], "primary_ci_hi": sec["ci_hi"],
        "primary_ci_lo_gt_0": sec_ci_lo_ok,
        "cell_points": cell_points,
        "positive_in_all_six_cells": all_positive,
        "status": "MET" if (sec_ci_lo_ok and all_positive) else "NOT MET",
    }
    # 3. source check
    comparisons = {}
    flagged_any = False
    for cell in CELLS:
        for arm in ("A", "C", "S", "Simg"):
            plain = cells[cell]["gap_" + arm]
            src = cells[cell]["src_gap_" + arm]
            plain_excl = bool(plain["ci_lo"] is not None
                              and plain["ci_hi"] is not None
                              and (float(plain["ci_lo"]) > 0.0
                                   or float(plain["ci_hi"]) < 0.0))
            sign_loss = bool(plain["point"] is not None
                             and src["point"] is not None
                             and (float(plain["point"]) > 0.0)
                             != (float(src["point"]) > 0.0))
            src_incl = bool(src["ci_lo"] is not None
                            and src["ci_hi"] is not None
                            and float(src["ci_lo"]) <= 0.0
                            <= float(src["ci_hi"]))
            flagged = bool(plain_excl and (sign_loss or src_incl))
            flagged_any = flagged_any or flagged
            comparisons["%s.%s" % (cell, arm)] = {
                "plain_point": plain["point"], "plain_ci": [
                    plain["ci_lo"], plain["ci_hi"]],
                "plain_ci_excludes_0": plain_excl,
                "source_point": src["point"], "source_ci": [
                    src["ci_lo"], src["ci_hi"]],
                "source_loses_sign": sign_loss,
                "source_ci_includes_0": src_incl,
                "plain_may_be_due_to_source": flagged,
            }
    # secondary source gap difference
    plain2 = cells[PRIMARY_CELL]["gap_Simg_minus_C"]
    src2 = cells[PRIMARY_CELL]["src_gap_Simg_minus_C"]
    plain2_excl = bool(plain2["ci_lo"] is not None
                       and plain2["ci_hi"] is not None
                       and (float(plain2["ci_lo"]) > 0.0
                            or float(plain2["ci_hi"]) < 0.0))
    src2_incl = bool(src2["ci_lo"] is not None and src2["ci_hi"] is not None
                     and float(src2["ci_lo"]) <= 0.0 <= float(src2["ci_hi"]))
    sign_loss2 = bool(plain2["point"] is not None
                      and src2["point"] is not None
                      and (float(plain2["point"]) > 0.0)
                      != (float(src2["point"]) > 0.0))
    flagged2 = bool(plain2_excl and (sign_loss2 or src2_incl))
    flagged_any = flagged_any or flagged2
    comparisons["%s.gap_Simg_minus_C" % PRIMARY_CELL] = {
        "plain_point": plain2["point"],
        "plain_ci": [plain2["ci_lo"], plain2["ci_hi"]],
        "plain_ci_excludes_0": plain2_excl,
        "source_point": src2["point"],
        "source_ci": [src2["ci_lo"], src2["ci_hi"]],
        "source_loses_sign": sign_loss2,
        "source_ci_includes_0": src2_incl,
        "plain_may_be_due_to_source": flagged2,
    }
    source_rule = {
        "rule": ("If a source-matched result loses its sign or its interval "
                 "includes 0 where the plain one did not, the paper says the "
                 "plain result may be due to source; here no plain-significant "
                 "gap result loses its sign or significance under same-source "
                 "matching is MET"),
        "comparisons": comparisons,
        "any_plain_may_be_due_to_source": bool(flagged_any),
        "status": "NOT MET" if flagged_any else "MET",
    }
    # 4. count-band check (PROTOCOL-R1-AMENDMENT-1)
    def _cmp(plain, alt):
        plain_excl = bool(plain["ci_lo"] is not None
                          and plain["ci_hi"] is not None
                          and (float(plain["ci_lo"]) > 0.0
                               or float(plain["ci_hi"]) < 0.0))
        sign_loss = bool(plain["point"] is not None
                         and alt["point"] is not None
                         and (float(plain["point"]) > 0.0)
                         != (float(alt["point"]) > 0.0))
        alt_incl = bool(alt["ci_lo"] is not None
                        and alt["ci_hi"] is not None
                        and float(alt["ci_lo"]) <= 0.0 <= float(alt["ci_hi"]))
        return {
            "plain_point": plain["point"],
            "plain_ci": [plain["ci_lo"], plain["ci_hi"]],
            "plain_ci_excludes_0": plain_excl,
            "matched_point": alt["point"],
            "matched_ci": [alt["ci_lo"], alt["ci_hi"]],
            "matched_loses_sign": sign_loss,
            "matched_ci_includes_0": alt_incl,
            "plain_may_be_due_to_images": bool(
                plain_excl and (sign_loss or alt_incl)),
        }
    count_cmps = {}
    count_cmps_band_source = {}
    flagged_any_count = False
    flagged_any_count_src = False
    for cell in CELLS:
        for arm in ("A", "C", "S", "Simg"):
            plain = cells[cell]["gap_" + arm]
            c1 = _cmp(plain, cells[cell]["cnt_gap_" + arm])
            c2 = _cmp(plain, cells[cell]["cntsrc_gap_" + arm])
            count_cmps["%s.%s" % (cell, arm)] = c1
            count_cmps_band_source["%s.%s" % (cell, arm)] = c2
            flagged_any_count = flagged_any_count or c1[
                "plain_may_be_due_to_images"]
            flagged_any_count_src = flagged_any_count_src or c2[
                "plain_may_be_due_to_images"]
        plain2 = cells[cell]["gap_Simg_minus_C"]
        c1 = _cmp(plain2, cells[cell]["cnt_gap_Simg_minus_C"])
        c2 = _cmp(plain2, cells[cell]["cntsrc_gap_Simg_minus_C"])
        count_cmps["%s.gap_Simg_minus_C" % cell] = c1
        count_cmps_band_source["%s.gap_Simg_minus_C" % cell] = c2
        flagged_any_count = flagged_any_count or c1[
            "plain_may_be_due_to_images"]
        flagged_any_count_src = flagged_any_count_src or c2[
            "plain_may_be_due_to_images"]
    count_rule = {
        "rule": ("Amendment 1: if a count-band matched result loses its sign, "
                 "or its interval includes 0 where the plain one did not, "
                 "the paper says the plain result may be due to the number "
                 "of images per patient; MET here means no plain-significant "
                 "gap result shows that loss"),
        "comparisons_same_band": count_cmps,
        "comparisons_same_band_and_source": count_cmps_band_source,
        "any_plain_may_be_due_to_images_same_band": bool(flagged_any_count),
        "any_plain_may_be_due_to_images_same_band_and_source": bool(
            flagged_any_count_src),
        "status": ("NOT MET" if (flagged_any_count or flagged_any_count_src)
                   else "MET"),
    }
    return {
        "selection_gap_replicates": selection,
        "training_dependence_replicates": training,
        "source_check": source_rule,
        "count_check": count_rule,
    }


# --------------------------------------------------------------------------- #
# Assemble the schema result document
# --------------------------------------------------------------------------- #
def assemble_results(cohort, per_partition, n_draws, *, inputs=None,
                     extra_counts=None, training_counts=None,
                     n_boot=BOOT_N, seed=BOOT_SEED, alpha=ALPHA, workers=1,
                     want_source=True, cells_override=None):
    if training_counts is None:
        plans = {s: build_partition_plan(cohort, s, n_draws)
                 for s in PARTITIONS}
        training_counts = summarize_training_counts(cohort, plans)
    cells_res, boot_meta = estimate_cells(
        cohort, per_partition, n_draws, n_boot=n_boot, seed=seed,
        alpha=alpha, workers=workers, want_source=want_source)
    if cells_override:
        for c, v in cells_override.items():
            cells_res[c] = v
    counts = compute_counts(cohort, extra_counts=extra_counts)
    doc = {
        "header": HEADER,
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "created_utc": utc_now(),
        "counts": counts,
        "n_draws": int(n_draws),
        "cells": cells_res,
        "reading_rules": compute_reading_rules(cells_res),
        "bootstrap": boot_meta,
        "sources": {
            "inputs": inputs or {},
            "counts_by_source": counts["by_source"],
        },
        "bag_size": compute_bag_size(cohort),
        "fixed_cutoff": compute_fixed_cutoff(cohort, per_partition),
        "training_counts": training_counts,
    }
    return doc


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def _fmt(x, nd=6):
    if x is None:
        return "n/a"
    return ("%." + str(int(nd)) + "f") % float(x)


def _fmt_ci(est, nd=6):
    return "[%s, %s]" % (_fmt(est.get("ci_lo"), nd),
                         _fmt(est.get("ci_hi"), nd))


def render_tables_md(results, results_rel="out/r1_results.json",
                     results_sha256=None):
    lines = []
    lines.append("# p0-r1b ISIC 2020 replication (PROTOCOL-R1) tables")
    lines.append("")
    lines.append("**%s**" % results.get("header", HEADER))
    lines.append("**%s**" % results.get("banner", BANNER))
    lines.append("**%s**" % results.get("stamp", STAMP))
    if results_sha256:
        lines.append("Source: `%s` sha256 `%s`" % (results_rel,
                                                   results_sha256))
    lines.append("")
    rr = results.get("reading_rules") or {}
    lines.append("## Reading rules")
    lines.append("")
    lines.append("| rule | status | numbers |")
    lines.append("|---|---|---|")
    s = rr.get("selection_gap_replicates", {})
    lines.append("| selection gap replicates | **%s** | primary %s %s; ci_lo>=0.02 %s; positive partitions %s/10; all three encoders %s |"
                 % (s.get("status"), _fmt(s.get("primary_point")),
                    _fmt_ci({"ci_lo": s.get("primary_ci_lo"),
                             "ci_hi": s.get("primary_ci_hi")}),
                    s.get("ci_lo_ge_threshold"),
                    s.get("positive_partitions_primary"),
                    s.get("positive_in_all_three_encoders")))
    t = rr.get("training_dependence_replicates", {})
    lines.append("| training dependence replicates | **%s** | primary %s %s; positive in all six cells %s |"
                 % (t.get("status"), _fmt(t.get("primary_point")),
                    _fmt_ci({"ci_lo": t.get("primary_ci_lo"),
                             "ci_hi": t.get("primary_ci_hi")}),
                    t.get("positive_in_all_six_cells")))
    sc = rr.get("source_check", {})
    lines.append("| source check (no plain result lost) | **%s** | any flagged %s |"
                 % (sc.get("status"), sc.get("any_plain_may_be_due_to_source")))
    lines.append("")
    lines.append("## Gaps and paired differences")
    lines.append("")
    lines.append("| cell | gap_A | gap_S | gap_Simg | gap_C | gap_Simg_minus_C | gap_A_minus_C |")
    lines.append("|---|---|---|---|---|---|---|")
    for c in CELLS:
        ce = results["cells"][c]
        def _g(name):
            e = ce.get(name, {})
            return "%s %s" % (_fmt(e.get("point")), _fmt_ci(e))
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            c, _g("gap_A"), _g("gap_S"), _g("gap_Simg"), _g("gap_C"),
            _g("gap_Simg_minus_C"), _g("gap_A_minus_C")))
    lines.append("")
    lines.append("## Full estimands (point [95% CI])")
    for c in CELLS:
        lines.append("")
        lines.append("### %s" % c)
        lines.append("")
        lines.append("| estimand | point | 95% CI |")
        lines.append("|---|---:|---|")
        for est in ESTIMANDS:
            e = results["cells"][c].get(est, {})
            lines.append("| %s | %s | %s |" % (est, _fmt(e.get("point")),
                                               _fmt_ci(e)))
    lines.append("")
    lines.append("## Bag size (images per patient)")
    lines.append("")
    bs = results.get("bag_size", {})
    lines.append("AUROC of image count: all %s; retained %s; removed %s" % (
        _fmt(bs.get("auc_all")), _fmt(bs.get("auc_retained")),
        _fmt(bs.get("auc_removed"))))
    lines.append("")
    lines.append("| group | n patients | mean | median | min | max | total images |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for g, st in (bs.get("images_per_patient_by_group") or {}).items():
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            g, st.get("n_patients"), _fmt(st.get("mean"), 3),
            _fmt(st.get("median"), 3), st.get("min"), st.get("max"),
            st.get("total_images")))
    lines.append("")
    lines.append("## Fixed cut-offs (Arm A 90th percentile rule)")
    lines.append("")
    lines.append("| cell | sensitivity | specificity all | specificity retained | mean cut-off |")
    lines.append("|---|---:|---:|---:|---:|")
    for c, fc in (results.get("fixed_cutoff") or {}).items():
        lines.append("| %s | %s | %s | %s | %s |" % (
            c, _fmt(fc.get("sensitivity")), _fmt(fc.get("specificity_all")),
            _fmt(fc.get("specificity_retained")),
            _fmt(fc.get("mean_cutoff"))))
    lines.append("")
    lines.append("## Training counts (mean over partitions/folds/draws)")
    lines.append("")
    lines.append("| arm | patients | negative patients | negative images | share not biopsied (patients) | share not biopsied (images) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    tc = results.get("training_counts", {})
    for arm, st in (tc.get("arms") or {}).items():
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            arm, _fmt(st.get("n_patients"), 3),
            _fmt(st.get("n_negative_patients"), 3),
            _fmt(st.get("n_negative_images"), 3),
            _fmt(st.get("share_not_biopsied"), 6),
            _fmt(st.get("share_not_biopsied_images"), 6)))
    sv = tc.get("Simg_vs_C_image_totals")
    if sv:
        lines.append("")
        lines.append("S-img vs C negative images: C %s, S-img %s, diff %s%%; "
                     "training images diff %s%%; over 5%%: neg %s, total %s." % (
                         _fmt(sv.get("mean_negative_images_C"), 3),
                         _fmt(sv.get("mean_negative_images_Simg"), 3),
                         _fmt(sv.get("negative_images_pct_diff"), 3),
                         _fmt(sv.get("training_images_pct_diff"), 3),
                         sv.get("abs_negative_images_pct_over_5"),
                         sv.get("abs_training_images_pct_over_5")))
    lines.append("")
    lines.append("## Cohort counts")
    lines.append("")
    cnt = results.get("counts", {})
    for k in sorted(cnt):
        if k == "by_source":
            continue
        lines.append("- %s: %s" % (k, cnt[k]))
    if cnt.get("by_source"):
        lines.append("")
        lines.append("| source | patients | images | positive | retained neg | removed neg |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for src, d in sorted(cnt["by_source"].items()):
            lines.append("| %s | %s | %s | %s | %s | %s |" % (
                src, d.get("n_patients"), d.get("n_images"),
                d.get("n_positive_patients"), d.get("n_retained_negatives"),
                d.get("n_removed_negatives")))
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Schema score npz and shard files
# --------------------------------------------------------------------------- #
def shard_name(encoder, partition):
    return "shard-%s-%s.npz" % (str(encoder), str(partition))


def save_shard_npz(path, *, patient_ids, encoder, partition, cells,
                   scores_A, scores_C, scores_S, scores_Simg, scores_B,
                   scores_Cbio, fold_thresholds_A, meta=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp.npz"
    np.savez_compressed(
        tmp,
        patient_ids=np.asarray(patient_ids, dtype=str),
        encoder=np.array(str(encoder)),
        partition=np.array(str(partition)),
        cells=np.asarray(cells, dtype=str),
        scores_A=np.asarray(scores_A, dtype=np.float64),
        scores_C=np.asarray(scores_C, dtype=np.float64),
        scores_S=np.asarray(scores_S, dtype=np.float64),
        scores_Simg=np.asarray(scores_Simg, dtype=np.float64),
        scores_B=np.asarray(scores_B, dtype=np.float64),
        scores_Cbio=np.asarray(scores_Cbio, dtype=np.float64),
        fold_thresholds_A=np.asarray(fold_thresholds_A, dtype=np.float64),
        meta=np.array(json.dumps(py(meta or {}), sort_keys=True)),
    )
    os.replace(tmp, str(path))
    return {"file": path.name, "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path)}


def load_shard_npz(path):
    with np.load(str(path), allow_pickle=False) as z:
        out = {
            "patient_ids": [str(x) for x in z["patient_ids"].tolist()],
            "encoder": str(z["encoder"].item()),
            "partition": str(z["partition"].item()),
            "cells": [str(x) for x in z["cells"].tolist()],
            "scores_A": np.asarray(z["scores_A"], dtype=np.float64),
            "scores_C": np.asarray(z["scores_C"], dtype=np.float64),
            "scores_S": np.asarray(z["scores_S"], dtype=np.float64),
            "scores_Simg": np.asarray(z["scores_Simg"], dtype=np.float64),
            "scores_B": np.asarray(z["scores_B"], dtype=np.float64),
            "scores_Cbio": np.asarray(z["scores_Cbio"], dtype=np.float64),
            "fold_thresholds_A": np.asarray(z["fold_thresholds_A"],
                                            dtype=np.float64),
            "meta": json.loads(str(z["meta"].item())),
        }
    return out


def merge_shards(shards, cohort):
    """Combine shard dicts (list or dict) into schema per_partition mapping."""
    if isinstance(shards, dict):
        shards = list(shards.values())
    by_key = {}
    for sh in shards:
        enc = sh["encoder"]
        part = sh["partition"]
        if enc not in BACKBONES:
            raise E.EvalError("shard_encoder_invalid", {"encoder": enc})
        if part not in PARTITIONS:
            raise E.EvalError("shard_partition_invalid",
                              {"partition": part})
        if [str(x) for x in sh["patient_ids"]] != cohort["patient_ids"]:
            raise E.EvalError("shard_patient_order_mismatch",
                              {"encoder": enc, "partition": part})
        key = (enc, part)
        if key in by_key:
            raise E.EvalError("shard_duplicate", {"encoder": enc,
                                                  "partition": part})
        cells_expected = [enc + "__max", enc + "__mean"]
        if [str(x) for x in sh["cells"]] != cells_expected:
            raise E.EvalError("shard_cells_mismatch",
                              {"encoder": enc, "cells": list(sh["cells"])})
        by_key[key] = sh
    missing = [(b, p) for b in BACKBONES for p in PARTITIONS
               if (b, p) not in by_key]
    if missing:
        raise E.EvalError("shard_missing", {
            "n_missing": len(missing),
            "sample": ["%s/%s" % (b, p) for b, p in missing[:5]]})
    per_partition = {}
    for part in PARTITIONS:
        rec = {
            "scores_A": {}, "scores_C": {}, "scores_S": {},
            "scores_Simg": {}, "scores_B": {}, "scores_Cbio": {},
            "fold_thresholds_A": {},
        }
        for enc in BACKBONES:
            sh = by_key[(enc, part)]
            for i, cell in enumerate(sh["cells"]):
                rec["scores_A"][cell] = np.asarray(sh["scores_A"][i],
                                                   dtype=np.float64)
                rec["scores_C"][cell] = np.asarray(sh["scores_C"][i],
                                                   dtype=np.float64)
                rec["scores_S"][cell] = np.asarray(sh["scores_S"][i],
                                                   dtype=np.float64)
                rec["scores_Simg"][cell] = np.asarray(sh["scores_Simg"][i],
                                                      dtype=np.float64)
                rec["scores_B"][cell] = np.asarray(sh["scores_B"][i],
                                                   dtype=np.float64)
                rec["scores_Cbio"][cell] = np.asarray(sh["scores_Cbio"][i],
                                                      dtype=np.float64)
                rec["fold_thresholds_A"][cell] = [
                    float(x) for x in
                    np.asarray(sh["fold_thresholds_A"][i]).ravel()]
        per_partition[part] = rec
    return per_partition


def save_schema_scores_npz(path, cohort, per_partition, n_draws):
    cells = list(CELLS)
    parts = list(PARTITIONS)
    n = cohort["n_patients"]
    scores_A = np.full((len(cells), len(parts), n), np.nan)
    scores_C = np.full_like(scores_A, np.nan)
    scores_B = np.full_like(scores_A, np.nan)
    scores_Cbio = np.full_like(scores_A, np.nan)
    scores_S = np.full((len(cells), len(parts), int(n_draws), n), np.nan)
    scores_Simg = np.full_like(scores_S, np.nan)
    for ci, cell in enumerate(cells):
        for pi, part in enumerate(parts):
            rec = per_partition[part]
            scores_A[ci, pi] = np.asarray(rec["scores_A"][cell],
                                          dtype=np.float64)
            scores_C[ci, pi] = np.asarray(rec["scores_C"][cell],
                                          dtype=np.float64)
            scores_B[ci, pi] = np.asarray(rec["scores_B"][cell],
                                          dtype=np.float64)
            scores_Cbio[ci, pi] = np.asarray(rec["scores_Cbio"][cell],
                                             dtype=np.float64)
            scores_S[ci, pi] = np.asarray(rec["scores_S"][cell],
                                          dtype=np.float64)
            scores_Simg[ci, pi] = np.asarray(rec["scores_Simg"][cell],
                                             dtype=np.float64)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp.npz"
    np.savez_compressed(
        tmp,
        patient_ids=np.asarray(cohort["patient_ids"], dtype=str),
        cells=np.asarray(cells, dtype=str),
        partitions=np.asarray(parts, dtype=str),
        scores_A=scores_A, scores_C=scores_C, scores_S=scores_S,
        scores_Simg=scores_Simg, scores_B=scores_B, scores_Cbio=scores_Cbio,
    )
    os.replace(tmp, str(path))
    return {"file": path.name, "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path)}


def load_schema_scores_npz(path):
    with np.load(str(path), allow_pickle=False) as z:
        return {
            "patient_ids": [str(x) for x in z["patient_ids"].tolist()],
            "cells": [str(x) for x in z["cells"].tolist()],
            "partitions": [str(x) for x in z["partitions"].tolist()],
            "scores_A": np.asarray(z["scores_A"], dtype=np.float64),
            "scores_C": np.asarray(z["scores_C"], dtype=np.float64),
            "scores_S": np.asarray(z["scores_S"], dtype=np.float64),
            "scores_Simg": np.asarray(z["scores_Simg"], dtype=np.float64),
            "scores_B": np.asarray(z["scores_B"], dtype=np.float64),
            "scores_Cbio": np.asarray(z["scores_Cbio"], dtype=np.float64),
        }


def per_partition_from_schema_scores(scores_doc):
    """Turn schema score arrays back into per_partition mapping (no thresholds)."""
    cells = scores_doc["cells"]
    parts = scores_doc["partitions"]
    per_partition = {}
    for pi, part in enumerate(parts):
        rec = {"scores_A": {}, "scores_C": {}, "scores_S": {},
               "scores_Simg": {}, "scores_B": {}, "scores_Cbio": {},
               "fold_thresholds_A": {}}
        for ci, cell in enumerate(cells):
            rec["scores_A"][cell] = scores_doc["scores_A"][ci, pi]
            rec["scores_C"][cell] = scores_doc["scores_C"][ci, pi]
            rec["scores_S"][cell] = scores_doc["scores_S"][ci, pi]
            rec["scores_Simg"][cell] = scores_doc["scores_Simg"][ci, pi]
            rec["scores_B"][cell] = scores_doc["scores_B"][ci, pi]
            rec["scores_Cbio"][cell] = scores_doc["scores_Cbio"][ci, pi]
        per_partition[part] = rec
    return per_partition
