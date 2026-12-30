#!/usr/bin/env python3
"""fix5a_analysis.py -- Paper 0 p0-fix5a post-protocol analysis functions.

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen; DEVIATIONS rows 7-8)
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Deterministic, label-agnostic analysis code shared by the p0-fix5a Kaggle CPU
kernel and the Mac pytest suite.  Reuses the frozen fix1 engine `rob_engine`
read-only (import).  Nothing in this module reads labels from disk; labels
exist only inside the VM process.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import hashlib
import json
import time
from pathlib import Path

import numpy as np

import rob_engine as E

BANNER = E.BANNER
STAMP = E.STAMP
POST_PROTOCOL_HEADER = (
    "POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; "
    "results seen; DEVIATIONS rows 7-8)")
TASK_ID = "p0-fix5a"

REFERENCE_BACKBONES = ("dinov2ref", "clip", "convnext")
BACKBONE_DIM = {"dinov2ref": 768, "clip": 768, "convnext": 1024}
P0_SALTS = tuple("p0-split-%02d" % i for i in range(1, 11))
POOLINGS = ("max", "mean")
PROBE_FEATURE_KEYS = (
    "a_dinov2ref_mean_embedding",
    "b_image_size_only",
    "c_region_onehot_only",
    "d_size_plus_region",
)
BOOT_SEED = int(E.PROTOCOL_BOOT_SEED)
BOOT_N = int(E.PROTOCOL_BOOT_N)
ALPHA = float(E.ALPHA)

C_ESTIMAND_KEYS = (
    "auroc_C_all",
    "auroc_C_biopsied",
    "delta_select_C",
    "auroc_A_full",
    "auroc_A_restricted",
    "delta_select_A",
    "paired_diff_A_minus_C",
    "auroc_C_all_on_biopsied_patients",
    "delta_select_C_all_restricted",
)


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def py(value):
    """Convert numpy scalars/arrays recursively into plain Python objects."""
    if isinstance(value, dict):
        return {str(k): py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [py(v) for v in value]
    if isinstance(value, np.ndarray):
        return [py(v) for v in value.tolist()]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def write_json_atomic(path, obj) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(py(obj), fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, str(path))
    return sha256_file(path)


def _percentile_ci(values, alpha: float):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    lo_q = 100.0 * float(alpha) / 2.0
    hi_q = 100.0 * (1.0 - float(alpha) / 2.0)
    return [float(np.percentile(v, lo_q)), float(np.percentile(v, hi_q))]


def _binary_contrast_auc(pos_scores, neg_scores):
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0:
        return None
    y = np.concatenate([np.ones(pos.size, dtype=np.int64),
                        np.zeros(neg.size, dtype=np.int64)])
    s = np.concatenate([pos, neg])
    return float(E.auroc(y, s))


def auroc_prepare(y, scores) -> dict:
    """Precompute tie-aware sorted structure for fast exact bootstrap AUROC."""
    y = np.asarray(y, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.size != s.size:
        raise E.EvalError("auroc_prepare_length_mismatch", {})
    if not np.all(np.isfinite(s)):
        raise E.EvalError("auroc_prepare_non_finite", {})
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    n = int(s_sorted.size)
    if n == 0:
        return {"order": order, "starts": np.zeros(0, dtype=np.int64),
                "pos_mask": np.zeros(0, dtype=np.float64),
                "neg_mask": np.zeros(0, dtype=np.float64), "n": 0}
    new_group = np.ones(n, dtype=bool)
    new_group[1:] = s_sorted[1:] != s_sorted[:-1]
    starts = np.flatnonzero(new_group).astype(np.int64)
    return {
        "order": order,
        "starts": starts,
        "pos_mask": (y_sorted == 1).astype(np.float64),
        "neg_mask": (y_sorted == 0).astype(np.float64),
        "n": n,
    }


def auroc_from_counts(prep, counts):
    """Exact tie-aware AUROC for a resampled set with integer multiplicities.

    Mathematically identical to the average-rank sklearn roc_auc_score
    (Mann-Whitney U / (P*N)); used only for the bootstrap draws for speed.
    Returns None when either class has zero drawn copies.
    """
    c = np.asarray(counts, dtype=np.float64).ravel()
    if c.size != int(prep["n"]):
        raise E.EvalError("auroc_counts_length_mismatch", {
            "counts": int(c.size), "n": int(prep["n"])})
    if prep["n"] == 0:
        return None
    cs = c[prep["order"]]
    neg = cs * prep["neg_mask"]
    pos = cs * prep["pos_mask"]
    neg_g = np.add.reduceat(neg, prep["starts"])
    pos_g = np.add.reduceat(pos, prep["starts"])
    p_tot = float(pos_g.sum())
    n_tot = float(neg_g.sum())
    if p_tot <= 0.0 or n_tot <= 0.0:
        return None
    cum_before = np.cumsum(neg_g) - neg_g
    num = float(np.sum(pos_g * (cum_before + 0.5 * neg_g)))
    return num / (p_tot * n_tot)


def norm_region(raw) -> str:
    s = str(raw).strip()
    return s if s else "missing"


def norm_img_key(value) -> str:
    s = str(value).strip().replace("\\", "/").split("/")[-1].lower()
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        if s.endswith(ext):
            s = s[:-len(ext)]
            break
    return s


# --------------------------------------------------------------------------- #
# Item 1: Arm C refit on biopsied training rows and scored on all patients
# --------------------------------------------------------------------------- #
def c_mechanism(pids_call, labels_call, scores_call, pids_c, scores_c, records):
    """Mechanism split for the C-all full-cohort scores (protocol 4.2 form)."""
    neg_diag = E.negative_diagnosis_map(records)
    pids_c_set = set(str(p) for p in pids_c)
    mech = E.mechanism_analysis(
        [str(p) for p in pids_call], labels_call, scores_call, pids_c_set,
        neg_diag)
    auc_call = float(E.auroc(labels_call, scores_call))
    auc_retained = mech.get("auc_pos_vs_retained_neg")
    if mech.get("identity_applicable") and auc_retained is not None:
        ident = E.assert_mechanism_identity(
            float(auc_call - float(auc_retained)),
            mech.get("auc_pos_vs_removed_neg"), auc_retained,
            mech.get("n_removed_negatives"), mech.get("n_total_negatives"))
        mech["identity_residual"] = ident["residual"]
        mech["identity_estimate"] = ident["estimate"]
    map_c = {str(p): float(s) for p, s in zip(pids_c, scores_c)}
    map_call = {str(p): float(s) for p, s in zip(pids_call, scores_call)}
    pos_pids = []
    removed = []
    retained = []
    for p, lab in zip(pids_call, labels_call):
        p = str(p)
        if int(lab) == 1:
            pos_pids.append(p)
        else:
            if p in pids_c_set:
                retained.append(p)
            else:
                removed.append(p)
    pos_armc = np.array([map_c[p] for p in pos_pids], dtype=np.float64)
    rem_call = np.array([map_call[p] for p in removed], dtype=np.float64)
    ret_armc = np.array([map_c[p] for p in retained], dtype=np.float64)
    mech["armC_positive_scores_contrast"] = {
        "auc_positives_vs_removed_negatives":
            _binary_contrast_auc(pos_armc, rem_call),
        "auc_positives_vs_retained_negatives":
            _binary_contrast_auc(pos_armc, ret_armc),
        "n_positives": int(len(pos_pids)),
        "n_removed_negatives": int(len(removed)),
        "n_retained_negatives": int(len(retained)),
        "definition": (
            "positives and retained negatives use Arm C (biopsied-image) "
            "patient scores; removed negatives use C-all (all-image) patient "
            "scores (the biopsied-only model applied to all images)"),
    }
    return mech


def run_c_config(features, records, *, salt, pooling, backbone, expected_dim,
                 workers: int = 1, deadline_ts=None, enforce_pins: bool = True,
                 progress=None, lambda_grid=None, inner_seed: int = None,
                 max_iter: int = None, gtol: float = None,
                 ftol: float = None) -> dict:
    """Fit Arm C exactly as fix1 does (biopsied training rows, same lambda
    grid and inner CV), then score ALL images of ALL test-fold patients.

    Returns per-partition in-memory arrays (patient ids, scores, labels) plus
    aggregate points and the mechanism split.  Never writes anything itself.
    """
    if pooling not in POOLINGS:
        raise E.EvalError("pooling_invalid", {"pooling": str(pooling)})
    if salt not in E.SALTS:
        raise E.EvalError("salt_not_allowed", {"salt": str(salt)})
    lambda_grid = E.LAMBDA_GRID if lambda_grid is None else lambda_grid
    inner_seed = E.INNER_SEED if inner_seed is None else int(inner_seed)
    max_iter = E.MAX_ITER if max_iter is None else int(max_iter)
    gtol = E.GTOL if gtol is None else float(gtol)
    ftol = E.FTOL if ftol is None else float(ftol)

    prep = E.prepare_dataset(
        features, records, salt=salt, expected_dim=int(expected_dim),
        enforce_pins=bool(enforce_pins))
    X = prep["X"]
    y_img = prep["y"]
    pids_img = prep["pids"]
    folds_img = prep["folds"]
    bio_idx = prep["bio_idx"]
    y_bio = y_img[bio_idx]
    pids_bio = [pids_img[int(i)] for i in bio_idx]
    folds_bio = folds_img[bio_idx]
    panel_idx = prep["panel_idx"]

    loops = {"C": {"X": X[bio_idx], "y": y_bio, "pids": pids_bio,
                   "folds": folds_bio}}
    outer = E.run_outer_loops(
        loops, pooling=str(pooling), workers=int(workers),
        deadline_ts=deadline_ts, progress=progress, lambda_grid=lambda_grid,
        inner_seed=int(inner_seed), max_iter=int(max_iter), gtol=float(gtol),
        ftol=float(ftol))
    C_prob = outer["C"]["image_prob"]
    lam_entries = outer["C"]["lambda_by_fold"]
    if not np.all(np.isfinite(C_prob)):
        raise E.EvalError("arm_c_probabilities_non_finite", {})

    # Fit the same outer models again and predict on ALL test-fold images
    # (training rows and lambda identical to the C loop above).
    prob_all = np.full(len(y_img), np.nan, dtype=np.float64)
    for entry in lam_entries:
        f = int(entry["fold"])
        lam = float(entry["lambda"])
        tr = folds_bio != f
        va_all = np.flatnonzero(folds_img == f)
        if va_all.size == 0:
            raise E.EvalError("empty_outer_test_fold", {"fold": f})
        p = E.fit_predict_proba(
            X[bio_idx][tr], y_bio[tr], X[va_all], lam,
            max_iter=int(max_iter), gtol=float(gtol), ftol=float(ftol))
        prob_all[va_all] = p
    if not np.all(np.isfinite(prob_all)):
        raise E.EvalError("c_all_probabilities_non_finite", {})
    prob_all_vs_biop_max_abs_diff = float(
        np.max(np.abs(prob_all[bio_idx] - C_prob))) if C_prob.size else 0.0

    pids_C, scores_C, labels_C = E.patient_aggregate(
        pids_bio, y_bio, C_prob, pooling=str(pooling))
    pids_Call, scores_Call, labels_Call = E.patient_aggregate(
        pids_img, y_img, prob_all, pooling=str(pooling))
    panel_patient_ids = sorted(set(pids_img[int(i)] for i in panel_idx))
    if sorted(set(pids_C)) != panel_patient_ids:
        raise E.EvalError("arm_c_panel_patient_set_mismatch", {})
    auroc_C_biop = float(E.auroc(labels_C, scores_C))
    auroc_C_all = float(E.auroc(labels_Call, scores_Call))
    delta_select_C = float(auroc_C_all - auroc_C_biop)

    mech = c_mechanism(pids_Call, labels_Call, scores_Call,
                       pids_C, scores_C, records)
    auroc_call_on_panel = mech.get("auc_pos_vs_retained_neg")
    delta_call_restricted = (
        float(auroc_C_all - float(auroc_call_on_panel))
        if auroc_call_on_panel is not None else None)

    lambda_by_fold = [{
        "fold": int(e["fold"]),
        "lambda": float(e["lambda"]),
        "lambda_index": int(e["lambda_index"]),
        "edge": bool(e["edge"]),
        "inner_auroc": float(e["inner_auroc"]),
    } for e in lam_entries]

    return {
        "salt": str(salt),
        "pooling": str(pooling),
        "backbone": str(backbone),
        "lambda_by_fold": lambda_by_fold,
        "edge_lambda_warnings": int(outer["C"]["edge_lambda_warnings"]),
        "auroc_C_biop": auroc_C_biop,
        "auroc_C_all": auroc_C_all,
        "delta_select_C": delta_select_C,
        "auroc_C_all_on_biopsied_patients": auroc_call_on_panel,
        "delta_select_C_all_restricted": delta_call_restricted,
        "mechanism": mech,
        "prob_all_vs_biop_max_abs_diff": prob_all_vs_biop_max_abs_diff,
        "n_images": int(len(y_img)),
        "n_biopsied_images": int(len(bio_idx)),
        "n_images_biopsied_patients": int(len(panel_idx)),
        "n_patients_full": int(len(pids_Call)),
        "n_patients_biopsied": int(len(pids_C)),
        "n_positive_patients": int(sum(1 for v in labels_Call if int(v) == 1)),
        # in-memory only (never serialised to aggregate result JSON):
        "pids_C": [str(p) for p in pids_C],
        "scores_C": np.asarray(scores_C, dtype=np.float64),
        "labels_C": np.asarray(labels_C, dtype=np.int64),
        "pids_C_all": [str(p) for p in pids_Call],
        "scores_C_all": np.asarray(scores_Call, dtype=np.float64),
        "labels_C_all": np.asarray(labels_Call, dtype=np.int64),
    }


def assemble_c_on_all(per_partition, *, backbone, pooling,
                      n_boot: int = BOOT_N, seed: int = BOOT_SEED,
                      alpha: float = ALPHA, enforce_counts: bool = True,
                      expected_protocol=None) -> dict:
    """Mean over p0-split-01..10 plus protocol bootstrap (fix1 draw spec)."""
    salts = list(P0_SALTS)
    keys = sorted(str(k) for k in per_partition)
    if keys != sorted(salts):
        raise E.EvalError("c_on_all_partitions_mismatch", {
            "missing": sorted(set(salts) - set(keys)),
            "extra": sorted(set(keys) - set(salts))})
    full_sets = [set(str(p) for p in per_partition[s]["pids_full"])
                 for s in salts]
    base = full_sets[0]
    if any(fs != base for fs in full_sets):
        raise E.EvalError("c_on_all_full_patient_set_mismatch", {})
    panel_sets = [set(str(p) for p in per_partition[s]["pids_panel"])
                  for s in salts]
    panel_base = panel_sets[0]
    if any(ps != panel_base for ps in panel_sets):
        raise E.EvalError("c_on_all_panel_patient_set_mismatch", {})
    if not panel_base.issubset(base):
        raise E.EvalError("c_on_all_panel_not_subset", {})
    canon = sorted(base)
    n_full = len(canon)
    panel_canon = [p for p in canon if p in panel_base]
    n_panel = len(panel_canon)
    if enforce_counts:
        if n_full != E.N_PATIENTS:
            raise E.EvalError("c_on_all_n_full", {"observed": n_full})
        if n_panel != E.N_BIOPSIED_PATIENTS:
            raise E.EvalError("c_on_all_n_panel", {"observed": n_panel})
    idx_of = {p: i for i, p in enumerate(canon)}
    full_to_panel = np.full(n_full, -1, dtype=np.int64)
    for j, p in enumerate(panel_canon):
        full_to_panel[idx_of[p]] = j

    labels_full_ref = None
    labels_panel_ref = None
    s_a_full = {}
    s_a_ar = {}
    s_c_all = {}
    s_c_biop = {}
    s_c_all_panel = {}
    for s in salts:
        rec = per_partition[s]
        fmap = {str(p): float(v)
                for p, v in zip(rec["pids_full"], rec["scores_C_all"])}
        lmap = {str(p): int(v)
                for p, v in zip(rec["pids_full"], rec["labels_full"])}
        amap_full = {str(p): float(v)
                     for p, v in zip(rec["pids_full"], rec["scores_A_full"])}
        pmap = {str(p): float(v)
                for p, v in zip(rec["pids_panel"], rec["scores_C_biop"])}
        plmap = {str(p): int(v)
                 for p, v in zip(rec["pids_panel"], rec["labels_panel"])}
        amap_ar = {str(p): float(v)
                   for p, v in zip(rec["pids_panel"], rec["scores_A_ar"])}
        for name, m, want in (("full", fmap, n_full), ("full", lmap, n_full),
                              ("full", amap_full, n_full),
                              ("panel", pmap, n_panel), ("panel", plmap, n_panel),
                              ("panel", amap_ar, n_panel)):
            if len(m) != want:
                raise E.EvalError("c_on_all_duplicate_pid", {
                    "salt": s, "scope": name, "observed": len(m)})
        sf = np.array([fmap[p] for p in canon], dtype=np.float64)
        lf = np.array([lmap[p] for p in canon], dtype=np.int64)
        saf = np.array([amap_full[p] for p in canon], dtype=np.float64)
        sc_all_panel = np.array([fmap[p] for p in panel_canon], dtype=np.float64)
        sc_biop = np.array([pmap[p] for p in panel_canon], dtype=np.float64)
        sa_ar = np.array([amap_ar[p] for p in panel_canon], dtype=np.float64)
        lp = np.array([plmap[p] for p in panel_canon], dtype=np.int64)
        for arr, tag in ((sf, "c_all"), (saf, "a_full"),
                         (sc_biop, "c_biop"), (sa_ar, "a_ar")):
            if not np.all(np.isfinite(arr)):
                raise E.EvalError("c_on_all_non_finite", {"salt": s,
                                                         "arr": tag})
        if labels_full_ref is None:
            labels_full_ref = lf
            labels_panel_ref = lp
        else:
            if not np.array_equal(labels_full_ref, lf):
                raise E.EvalError("c_on_all_full_labels_inconsistent",
                                  {"salt": s})
            if not np.array_equal(labels_panel_ref, lp):
                raise E.EvalError("c_on_all_panel_labels_inconsistent",
                                  {"salt": s})
        s_a_full[s] = saf
        s_a_ar[s] = sa_ar
        s_c_all[s] = sf
        s_c_biop[s] = sc_biop
        s_c_all_panel[s] = sc_all_panel

    per_partition_point = {e: {} for e in C_ESTIMAND_KEYS}
    for s in salts:
        a_af = float(E.auroc(labels_full_ref, s_a_full[s]))
        a_aar = float(E.auroc(labels_panel_ref, s_a_ar[s]))
        a_call = float(E.auroc(labels_full_ref, s_c_all[s]))
        a_cb = float(E.auroc(labels_panel_ref, s_c_biop[s]))
        a_callp = float(E.auroc(labels_panel_ref, s_c_all_panel[s]))
        d_a = float(a_af - a_aar)
        d_c = float(a_call - a_cb)
        per_partition_point["auroc_A_full"][s] = a_af
        per_partition_point["auroc_A_restricted"][s] = a_aar
        per_partition_point["delta_select_A"][s] = d_a
        per_partition_point["auroc_C_all"][s] = a_call
        per_partition_point["auroc_C_biopsied"][s] = a_cb
        per_partition_point["delta_select_C"][s] = d_c
        per_partition_point["auroc_C_all_on_biopsied_patients"][s] = a_callp
        per_partition_point["delta_select_C_all_restricted"][s] = \
            float(a_call - a_callp)
        per_partition_point["paired_diff_A_minus_C"][s] = float(d_a - d_c)
    point = {e: float(np.mean([per_partition_point[e][s] for s in salts]))
             for e in C_ESTIMAND_KEYS}
    point["paired_diff_A_minus_C"] = float(
        point["delta_select_A"] - point["delta_select_C"])

    prep_a_full = {s: auroc_prepare(labels_full_ref, s_a_full[s]) for s in salts}
    prep_a_ar = {s: auroc_prepare(labels_panel_ref, s_a_ar[s]) for s in salts}
    prep_c_all = {s: auroc_prepare(labels_full_ref, s_c_all[s]) for s in salts}
    prep_c_biop = {s: auroc_prepare(labels_panel_ref, s_c_biop[s]) for s in salts}
    prep_c_all_panel = {s: auroc_prepare(labels_panel_ref, s_c_all_panel[s])
                        for s in salts}
    # exactness check of the vectorised bootstrap AUROC vs sklearn E.auroc
    fast_check_max = 0.0
    rng_chk = np.random.default_rng(1234567)
    for s in salts:
        for prep, y_arr, sc_arr in (
                (prep_a_full[s], labels_full_ref, s_a_full[s]),
                (prep_c_all[s], labels_full_ref, s_c_all[s]),
                (prep_a_ar[s], labels_panel_ref, s_a_ar[s]),
                (prep_c_biop[s], labels_panel_ref, s_c_biop[s]),
                (prep_c_all_panel[s], labels_panel_ref, s_c_all_panel[s])):
            fast = auroc_from_counts(prep, np.ones(y_arr.size, dtype=np.float64))
            ref = float(E.auroc(y_arr, sc_arr))
            fast_check_max = max(fast_check_max, abs(float(fast) - ref))
        idx_chk = rng_chk.integers(0, n_full, size=n_full)
        yf_chk = labels_full_ref[idx_chk]
        cf = np.bincount(idx_chk, minlength=n_full).astype(np.float64)
        if yf_chk.size > 0 and yf_chk.min() != yf_chk.max():
            for prep, sc_arr in ((prep_a_full[s], s_a_full[s]),
                                 (prep_c_all[s], s_c_all[s])):
                fast = auroc_from_counts(prep, cf)
                ref = float(E.auroc(yf_chk, sc_arr[idx_chk]))
                fast_check_max = max(fast_check_max, abs(float(fast) - ref))
        sel_chk = idx_chk[full_to_panel[idx_chk] >= 0]
        pidx_chk = full_to_panel[sel_chk]
        yp_chk = labels_panel_ref[pidx_chk]
        cp_chk = np.bincount(pidx_chk, minlength=n_panel).astype(np.float64)
        if yp_chk.size > 0 and yp_chk.min() != yp_chk.max():
            for prep, sc_arr in ((prep_a_ar[s], s_a_ar[s]),
                                 (prep_c_biop[s], s_c_biop[s]),
                                 (prep_c_all_panel[s], s_c_all_panel[s])):
                fast = auroc_from_counts(prep, cp_chk)
                ref = float(E.auroc(yp_chk, sc_arr[pidx_chk]))
                fast_check_max = max(fast_check_max, abs(float(fast) - ref))
    if fast_check_max > 1e-9:
        raise E.EvalError("fast_auroc_mismatch_vs_sklearn",
                          {"max_abs_diff": float(fast_check_max)})

    vals = {e: [] for e in C_ESTIMAND_KEYS}
    n_dropped = {e: 0 for e in C_ESTIMAND_KEYS}
    rng = np.random.default_rng(int(seed))
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n_full, size=n_full)
        yf = labels_full_ref[idx]
        full_ok = bool(yf.size > 0 and yf.min() != yf.max())
        sel = idx[full_to_panel[idx] >= 0]
        pidx = full_to_panel[sel]
        yp = labels_panel_ref[pidx]
        rest_ok = bool(yp.size > 0 and yp.min() != yp.max())
        counts_full = np.bincount(idx, minlength=n_full).astype(np.float64)
        counts_panel = (np.bincount(pidx, minlength=n_panel).astype(np.float64)
                        if rest_ok else None)
        a_af_parts = []
        a_aar_parts = []
        d_a_parts = []
        a_call_parts = []
        a_cb_parts = []
        d_c_parts = []
        a_callp_parts = []
        d_cr_parts = []
        for s in salts:
            if full_ok:
                a_af = auroc_from_counts(prep_a_full[s], counts_full)
                a_call = auroc_from_counts(prep_c_all[s], counts_full)
                a_af_parts.append(a_af)
                a_call_parts.append(a_call)
            if rest_ok:
                a_aar = auroc_from_counts(prep_a_ar[s], counts_panel)
                a_cb = auroc_from_counts(prep_c_biop[s], counts_panel)
                a_callp = auroc_from_counts(prep_c_all_panel[s], counts_panel)
                a_aar_parts.append(a_aar)
                a_cb_parts.append(a_cb)
                a_callp_parts.append(a_callp)
            if full_ok and rest_ok:
                d_a_parts.append(a_af - a_aar)
                d_c_parts.append(a_call - a_cb)
                d_cr_parts.append(a_call - a_callp)
        if full_ok:
            vals["auroc_A_full"].append(float(np.mean(a_af_parts)))
            vals["auroc_C_all"].append(float(np.mean(a_call_parts)))
        else:
            n_dropped["auroc_A_full"] += 1
            n_dropped["auroc_C_all"] += 1
        if rest_ok:
            vals["auroc_A_restricted"].append(float(np.mean(a_aar_parts)))
            vals["auroc_C_biopsied"].append(float(np.mean(a_cb_parts)))
            vals["auroc_C_all_on_biopsied_patients"].append(
                float(np.mean(a_callp_parts)))
        else:
            n_dropped["auroc_A_restricted"] += 1
            n_dropped["auroc_C_biopsied"] += 1
            n_dropped["auroc_C_all_on_biopsied_patients"] += 1
        if full_ok and rest_ok:
            mean_da = float(np.mean(d_a_parts))
            mean_dc = float(np.mean(d_c_parts))
            vals["delta_select_A"].append(mean_da)
            vals["delta_select_C"].append(mean_dc)
            vals["paired_diff_A_minus_C"].append(float(mean_da - mean_dc))
            vals["delta_select_C_all_restricted"].append(
                float(np.mean(d_cr_parts)))
        else:
            for k in ("delta_select_A", "delta_select_C",
                      "paired_diff_A_minus_C",
                      "delta_select_C_all_restricted"):
                n_dropped[k] += 1

    estimands = {}
    for e in C_ESTIMAND_KEYS:
        estimands[e] = {
            "point": point[e],
            "ci": _percentile_ci(vals[e], alpha) if vals[e] else None,
            "n_used": int(len(vals[e])),
            "n_dropped": int(n_dropped[e]),
            "per_partition_point": dict(per_partition_point[e]),
        }
    n_pos_dc = int(sum(1 for s in salts
                       if per_partition_point["delta_select_C"][s] > 0.0))
    n_pos_da = int(sum(1 for s in salts
                       if per_partition_point["delta_select_A"][s] > 0.0))
    n_pos_paired = int(sum(
        1 for s in salts
        if per_partition_point["paired_diff_A_minus_C"][s] > 0.0))

    # Mechanism aggregation across partitions
    mech_list = [per_partition[s].get("mechanism") for s in salts]
    mech_summary = None
    if all(m is not None for m in mech_list):
        fields = ("auc_pos_vs_removed_neg", "auc_pos_vs_retained_neg",
                  "auc_pos_vs_all_neg", "delta_select_from_A_scores",
                  "delta_select_estimate")
        per_part_mech = {}
        for f in fields:
            per_part_mech[f] = {
                s: (None if mech_list[i].get(f) is None
                    else float(mech_list[i][f]))
                for i, s in enumerate(salts)}
        ident_res = [mech_list[i].get("identity_residual")
                     for i in range(len(salts))]
        ident_res = [float(v) for v in ident_res if v is not None]
        by_diag = {}
        classes = sorted(set(
            c for m in mech_list for c in (m.get("by_negative_diagnosis") or {})))
        for cls in classes:
            entry = {}
            for f in ("auc_pos_vs_removed", "auc_pos_vs_retained",
                      "mean_score_removed", "mean_score_retained"):
                vals_f = [mech_list[i]["by_negative_diagnosis"][cls].get(f)
                          for i in range(len(salts))]
                vals_f = [float(v) for v in vals_f if v is not None]
                entry[f] = float(np.mean(vals_f)) if vals_f else None
            entry["n_retained"] = int(
                mech_list[0]["by_negative_diagnosis"][cls].get("n_retained", 0))
            entry["n_removed"] = int(
                mech_list[0]["by_negative_diagnosis"][cls].get("n_removed", 0))
            by_diag[cls] = entry
        armc = {}
        ac_list = [mech_list[i].get("armC_positive_scores_contrast")
                   for i in range(len(salts))]
        if all(x is not None for x in ac_list):
            for f in ("auc_positives_vs_removed_negatives",
                      "auc_positives_vs_retained_negatives"):
                vals_f = [float(x[f]) for x in ac_list if x.get(f) is not None]
                armc[f] = {
                    "mean_over_partitions": (float(np.mean(vals_f))
                                             if vals_f else None),
                    "per_partition": {s: (None if ac_list[i].get(f) is None
                                          else float(ac_list[i][f]))
                                      for i, s in enumerate(salts)},
                }
            armc["n_positives"] = int(ac_list[0].get("n_positives", 0))
            armc["n_removed_negatives"] = int(
                ac_list[0].get("n_removed_negatives", 0))
            armc["n_retained_negatives"] = int(
                ac_list[0].get("n_retained_negatives", 0))
            armc["definition"] = ac_list[0].get("definition")
        def _mean_not_none(d):
            vals_f = [float(v) for v in d.values() if v is not None]
            return float(np.mean(vals_f)) if vals_f else None
        mech_summary = {
            "scores_used": "C-all patient scores (biopsied-only model scored on all images of all patients)",
            "auc_pos_vs_removed_neg": {
                "point": _mean_not_none(per_part_mech["auc_pos_vs_removed_neg"]),
                "per_partition": per_part_mech["auc_pos_vs_removed_neg"]},
            "auc_pos_vs_retained_neg": {
                "point": _mean_not_none(per_part_mech["auc_pos_vs_retained_neg"]),
                "per_partition": per_part_mech["auc_pos_vs_retained_neg"]},
            "auc_pos_vs_all_neg": {
                "point": _mean_not_none(per_part_mech["auc_pos_vs_all_neg"]),
                "per_partition": per_part_mech["auc_pos_vs_all_neg"]},
            "delta_select_from_C_all_scores_restricted_to_biopsied_patients": {
                "point": _mean_not_none(per_part_mech["delta_select_from_A_scores"]),
                "per_partition": per_part_mech["delta_select_from_A_scores"]},
            "identity_estimate": {
                "point": _mean_not_none(per_part_mech["delta_select_estimate"]),
                "per_partition": per_part_mech["delta_select_estimate"]},
            "identity_residual_max_over_partitions": (
                float(max(ident_res)) if ident_res else None),
            "identity_applicable_all_partitions": bool(all(
                mech_list[i].get("identity_applicable") for i in range(len(salts)))),
            "n_positives": int(mech_list[0].get("n_positives", 0)),
            "n_removed_negatives": int(mech_list[0].get("n_removed_negatives", 0)),
            "n_retained_negatives": int(mech_list[0].get("n_retained_negatives", 0)),
            "n_total_negatives": int(mech_list[0].get("n_total_negatives", 0)),
            "fraction_removed": float(mech_list[0].get("fraction_removed") or 0.0),
            "by_negative_diagnosis": by_diag,
            "armC_positive_scores_contrast": armc,
            "note": ("mechanism split uses the C-all full-cohort scores: "
                     "positives vs removed negatives and positives vs "
                     "retained negatives. The identity residual refers to "
                     "AUROC(C-all over all 1,373 patients) - AUROC(C-all "
                     "restricted to the 783 biopsied patients); it is not "
                     "the primary delta_select_C, which contrasts C-all "
                     "with fix1's Arm C (biopsied images only)."),
        }

    checks = {"positive_partitions": {
        "delta_select_C": n_pos_dc, "delta_select_A": n_pos_da,
        "paired_diff_A_minus_C": n_pos_paired, "n_partitions": len(salts)},
        "fast_auroc_vs_sklearn_max_abs_diff": float(fast_check_max)}
    if expected_protocol is not None:
        exp_pt = float(expected_protocol["point"])
        exp_ci = [float(x) for x in expected_protocol["ci"]]
        got = estimands["delta_select_A"]
        got_ci = got["ci"] or [None, None]
        pt_diff = abs(float(got["point"]) - exp_pt)
        ci_diff = max(abs(float(got_ci[i]) - exp_ci[i])
                      for i in range(2)) if (got_ci[0] is not None) else None
        checks["delta_select_A_vs_fix1_protocol_bootstrap"] = {
            "expected_point": exp_pt,
            "recomputed_point": float(got["point"]),
            "point_abs_diff": float(pt_diff),
            "expected_ci": exp_ci,
            "recomputed_ci": got_ci,
            "ci_max_abs_diff": (float(ci_diff) if ci_diff is not None else None),
            "n_used_equal": bool(got["n_used"] == int(expected_protocol["n_used"])),
            "n_dropped_equal": bool(got["n_dropped"] == int(expected_protocol["n_dropped"])),
            "pass_1e_9": bool(pt_diff <= 1e-9 and ci_diff is not None
                              and ci_diff <= 1e-9
                              and got["n_used"] == int(expected_protocol["n_used"])
                              and got["n_dropped"] == int(expected_protocol["n_dropped"])),
        }

    out = {
        "header": POST_PROTOCOL_HEADER,
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "backbone": str(backbone),
        "pooling": str(pooling),
        "partition_salts": salts,
        "n_patients_full": int(n_full),
        "n_patients_biopsied": int(n_panel),
        "n_positive_patients": int(labels_full_ref.sum()),
        "n_negative_patients": int(n_full - labels_full_ref.sum()),
        "n_removed_negatives": int(int((labels_full_ref == 0).sum())
                                   - int((labels_panel_ref == 0).sum())),
        "n_retained_negatives": int((labels_panel_ref == 0).sum()),
        "estimands": estimands,
        "mechanism": mech_summary,
        "checks": checks,
        "n_draws": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
        "point_definition": (
            "mean over the 10 p0-split partitions of the unresampled "
            "per-partition value"),
        "estimand_definitions": {
            "auroc_C_all": ("AUROC over all 1,373 patients of Arm C patient "
                            "scores pooled over ALL images of every patient "
                            "(biopsied-only model applied to all images)"),
            "auroc_C_biopsied": ("fix1 Arm C: AUROC over the 783 biopsied "
                                 "patients of Arm C patient scores pooled over "
                                 "biopsied images only"),
            "delta_select_C": "auroc_C_all - auroc_C_biopsied",
            "auroc_A_full": "fix1 Arm A AUROC (all 1,373 patients)",
            "auroc_A_restricted": "fix1 Arm A-restricted AUROC (783 patients)",
            "delta_select_A": "auroc_A_full - auroc_A_restricted (fix1)",
            "paired_diff_A_minus_C": "delta_select_A - delta_select_C",
            "auroc_C_all_on_biopsied_patients": (
                "AUROC of C-all patient scores (all images) restricted to "
                "the 783 biopsied patients"),
            "delta_select_C_all_restricted": (
                "auroc_C_all - auroc_C_all_on_biopsied_patients"),
        },
        "bootstrap_draw_spec": {
            "n_draws": int(n_boot),
            "seed": int(seed),
            "rng": "numpy.random.default_rng(%d) (PCG64 default)" % int(seed),
            "index_call": "rng.integers(0, n_patients_full, size=n_patients_full)",
            "patient_order": "patient_id strings sorted ascending",
            "shared_index": ("one index vector per draw applied to every "
                             "partition and every estimand; multiplicity preserved"),
            "restricted_subset": ("drawn copies whose patient belongs to the "
                                  "783 biopsied patients, in the same relative order"),
            "per_draw_estimate": "mean over the 10 p0-split partitions",
            "drop_rule": ("drop and count a draw for an estimand if any AUROC "
                          "it needs lacks a class in the resampled set"),
            "ci": "np.percentile linear at 2.5 and 97.5",
            "auroc": ("point values: fix1 auroc (sklearn.metrics.roc_auc_score); "
                      "bootstrap draws: exact tie-aware rank formula "
                      "auroc_from_counts (identical to average-rank "
                      "roc_auc_score; max |diff| vs sklearn reported in checks)"),
        },
    }
    if check_failures := [k for k, v in (checks.get(
            "delta_select_A_vs_fix1_protocol_bootstrap") or {}).items()
            if k == "pass_1e_9" and not v]:
        raise E.EvalError("delta_select_A_bootstrap_check_failed", {
            "detail": checks["delta_select_A_vs_fix1_protocol_bootstrap"]})
    return out


# --------------------------------------------------------------------------- #
# Item 2: pathway probe among negative patients (biopsied 1 vs not 0)
# --------------------------------------------------------------------------- #
def build_probe_features(*, records, region_by_row, img_key_by_row,
                         X_dinov2, sizes_by_key, enforce_counts: bool = True):
    """Patient-level feature sets (a)-(d) for the 730 negative patients."""
    n = len(records)
    if not (len(region_by_row) == len(img_key_by_row) == n):
        raise E.EvalError("probe_metadata_row_mismatch", {
            "n_records": n, "n_region": len(region_by_row),
            "n_keys": len(img_key_by_row)})
    X_dinov2 = np.asarray(X_dinov2, dtype=np.float64)
    if X_dinov2.ndim != 2 or X_dinov2.shape[0] != n:
        raise E.EvalError("probe_embedding_shape_mismatch",
                          {"shape": [int(x) for x in X_dinov2.shape]})
    plabel = {}
    p_bio = {}
    rows_by_pid = {}
    for i, r in enumerate(records):
        p = str(r["patient_id"])
        plabel[p] = max(plabel.get(p, 0), int(r["label"]))
        p_bio[p] = p_bio.get(p, False) or (int(r["biopsied"]) == 1)
        rows_by_pid.setdefault(p, []).append(i)
    neg_pids = sorted(p for p, lab in plabel.items() if int(lab) == 0)
    if enforce_counts:
        if len(plabel) != E.N_PATIENTS:
            raise E.EvalError("probe_n_patients", {"observed": len(plabel)})
        if len(neg_pids) != E.N_NEGATIVE_PATIENTS:
            raise E.EvalError("probe_n_negative_patients",
                              {"observed": len(neg_pids)})
    region_categories = sorted({norm_region(x) for x in region_by_row})
    n_regions = len(region_categories)
    region_index = {c: j for j, c in enumerate(region_categories)}
    feat_a = []
    feat_b = []
    feat_c = []
    y_probe = []
    mixed_region_patients = 0
    region_missing_images = 0
    n_neg_images = 0
    for p in neg_pids:
        ridx = rows_by_pid[p]
        n_neg_images += len(ridx)
        Xa = np.asarray(X_dinov2[ridx], dtype=np.float64).mean(axis=0)
        ws = []
        hs = []
        areas = []
        regs = []
        for i in ridx:
            key = str(img_key_by_row[i])
            if key not in sizes_by_key:
                raise E.EvalError("probe_image_size_missing", {"n_keys": len(sizes_by_key)})
            w, h = sizes_by_key[key]
            ws.append(float(w))
            hs.append(float(h))
            areas.append(float(w) * float(h))
            rg = norm_region(region_by_row[i])
            if rg == "missing":
                region_missing_images += 1
            regs.append(rg)
        Xb = np.array([float(np.mean(ws)), float(np.mean(hs)),
                       float(np.mean(areas))], dtype=np.float64)
        if len(set(regs)) > 1:
            mixed_region_patients += 1
        counts = {}
        for rg in regs:
            counts[rg] = counts.get(rg, 0) + 1
        mode_region = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        onehot = np.zeros(n_regions, dtype=np.float64)
        onehot[region_index[mode_region]] = 1.0
        feat_a.append(Xa)
        feat_b.append(Xb)
        feat_c.append(onehot)
        y_probe.append(1 if p_bio[p] else 0)
    feat_a = np.asarray(feat_a, dtype=np.float64)
    feat_b = np.asarray(feat_b, dtype=np.float64)
    feat_c = np.asarray(feat_c, dtype=np.float64)
    feat_d = np.asarray(np.concatenate([feat_b, feat_c], axis=1), dtype=np.float64)
    y_probe = np.asarray(y_probe, dtype=np.int64)
    if enforce_counts:
        if int(y_probe.sum()) != E.N_BIOPSIED_NEGATIVE_PATIENTS:
            raise E.EvalError("probe_n_biopsied_negative_patients",
                              {"observed": int(y_probe.sum())})
    diagnostics = {
        "n_negative_patients": int(len(neg_pids)),
        "n_pathway_positive_biopsied_negative_patients": int(y_probe.sum()),
        "n_pathway_negative_not_biopsied_negative_patients": int(len(y_probe) - y_probe.sum()),
        "n_negative_images": int(n_neg_images),
        "n_region_categories": int(n_regions),
        "region_categories": list(region_categories),
        "n_mixed_region_negative_patients": int(mixed_region_patients),
        "n_missing_region_negative_images": int(region_missing_images),
        "feature_dims": {
            "a_dinov2ref_mean_embedding": int(feat_a.shape[1]),
            "b_image_size_only": int(feat_b.shape[1]),
            "c_region_onehot_only": int(feat_c.shape[1]),
            "d_size_plus_region": int(feat_d.shape[1]),
        },
        "dinov2ref_mean_embedding_rule": (
            "componentwise mean of the patient's DINOv2-ref image embeddings "
            "(all images of the patient; mean over the rows of the pinned "
            "features_dinov2ref.npz embedding)"),
        "image_size_patient_rule": (
            "per patient: mean width, mean height and mean area (width*height "
            "per image) over the patient's images; sizes read header-only "
            "from the mirror images on the VM (no pixel decoding)"),
        "region_patient_rule": (
            "per patient: modal normalised metadata column `region` over the "
            "patient's images (ties broken by lexicographically smallest "
            "category); one-hot over all region categories observed in "
            "metadata.csv"),
        "fitzpatrick_used": False,
    }
    return {
        "pids": neg_pids,
        "y": y_probe,
        "features": {
            "a_dinov2ref_mean_embedding": feat_a,
            "b_image_size_only": feat_b,
            "c_region_onehot_only": feat_c,
            "d_size_plus_region": feat_d,
        },
        "diagnostics": diagnostics,
    }


def run_probe_partition(feature_mats, y, pids, salt, *, workers: int = 1,
                        deadline_ts=None, progress=None, lambda_grid=None,
                        inner_seed: int = None, max_iter: int = None,
                        gtol: float = None, ftol: float = None) -> dict:
    """One p0-split partition: patient-level grouped 5-fold outer CV with
    inner-CV lambda selection over the same logistic head as fix1."""
    if salt not in E.SALTS:
        raise E.EvalError("salt_not_allowed", {"salt": str(salt)})
    pids = [str(p) for p in pids]
    y = np.asarray(y, dtype=np.int64)
    if len(pids) != y.size or len(set(pids)) != len(pids):
        raise E.EvalError("probe_pid_label_mismatch", {
            "n_pids": len(pids), "n_y": int(y.size)})
    lambda_grid = E.LAMBDA_GRID if lambda_grid is None else lambda_grid
    inner_seed = E.INNER_SEED if inner_seed is None else int(inner_seed)
    max_iter = E.MAX_ITER if max_iter is None else int(max_iter)
    gtol = E.GTOL if gtol is None else float(gtol)
    ftol = E.FTOL if ftol is None else float(ftol)
    folds = np.array([E.fold_of_patient(p, salt) for p in pids], dtype=np.int64)
    loops = {}
    for name, X in feature_mats.items():
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] != y.size:
            raise E.EvalError("probe_feature_shape_mismatch",
                              {"name": name, "shape": [int(x) for x in X.shape]})
        if not np.all(np.isfinite(X)):
            raise E.EvalError("probe_feature_non_finite", {"name": name})
        loops[str(name)] = {"X": X, "y": y, "pids": list(pids), "folds": folds}
    outer = E.run_outer_loops(
        loops, pooling="max", workers=int(workers), deadline_ts=deadline_ts,
        progress=progress, lambda_grid=lambda_grid, inner_seed=int(inner_seed),
        max_iter=int(max_iter), gtol=float(gtol), ftol=float(ftol))
    out = {}
    for name in loops:
        prob = np.asarray(outer[name]["image_prob"], dtype=np.float64)
        if not np.all(np.isfinite(prob)):
            raise E.EvalError("probe_oof_non_finite", {"name": name})
        out[name] = {
            "auroc": float(E.auroc(y, prob)),
            "oof_prob": prob,
            "lambda_by_fold": [{
                "fold": int(e["fold"]), "lambda": float(e["lambda"]),
                "lambda_index": int(e["lambda_index"]), "edge": bool(e["edge"]),
                "inner_auroc": float(e["inner_auroc"])}
                for e in outer[name]["lambda_by_fold"]],
            "edge_lambda_warnings": int(outer[name]["edge_lambda_warnings"]),
        }
    return out


def assemble_probe(per_partition_oof, *, y, pids, n_boot: int = BOOT_N,
                   seed: int = BOOT_SEED, alpha: float = ALPHA) -> dict:
    """Mean over p0-split-01..10 plus 730-negative-patient bootstrap."""
    salts = list(P0_SALTS)
    keys = sorted(str(k) for k in per_partition_oof)
    if keys != sorted(salts):
        raise E.EvalError("probe_partitions_mismatch", {
            "missing": sorted(set(salts) - set(keys)),
            "extra": sorted(set(keys) - set(salts))})
    pids = [str(p) for p in pids]
    if pids != sorted(pids) or len(set(pids)) != len(pids):
        raise E.EvalError("probe_pids_not_sorted_unique", {})
    y = np.asarray(y, dtype=np.int64).ravel()
    if y.size != len(pids):
        raise E.EvalError("probe_y_length_mismatch", {})
    n = int(y.size)
    names = list(PROBE_FEATURE_KEYS)
    mats = {s: {} for s in salts}
    for s in salts:
        for name in names:
            arr = np.asarray(per_partition_oof[s][name], dtype=np.float64).ravel()
            if arr.size != n or not np.all(np.isfinite(arr)):
                raise E.EvalError("probe_oof_invalid", {
                    "salt": s, "name": name, "n": int(arr.size)})
            mats[s][name] = arr

    per_partition_point = {name: {} for name in names}
    for s in salts:
        for name in names:
            per_partition_point[name][s] = float(E.auroc(y, mats[s][name]))
    points = {name: float(np.mean([per_partition_point[name][s]
                                   for s in salts])) for name in names}

    preps = {name: {s: auroc_prepare(y, mats[s][name]) for s in salts}
             for name in names}
    fast_check_max = 0.0
    rng_chk = np.random.default_rng(1234567)
    for s in salts:
        for name in names:
            fast = auroc_from_counts(preps[name][s],
                                     np.ones(n, dtype=np.float64))
            ref = float(E.auroc(y, mats[s][name]))
            fast_check_max = max(fast_check_max, abs(float(fast) - ref))
        idx_chk = rng_chk.integers(0, n, size=n)
        yb_chk = y[idx_chk]
        if yb_chk.size > 0 and yb_chk.min() != yb_chk.max():
            cf = np.bincount(idx_chk, minlength=n).astype(np.float64)
            for name in names:
                fast = auroc_from_counts(preps[name][s], cf)
                ref = float(E.auroc(yb_chk, mats[s][name][idx_chk]))
                fast_check_max = max(fast_check_max, abs(float(fast) - ref))
    if fast_check_max > 1e-9:
        raise E.EvalError("fast_auroc_mismatch_vs_sklearn",
                          {"max_abs_diff": float(fast_check_max)})

    vals = {name: [] for name in names}
    n_dropped = {name: 0 for name in names}
    rng = np.random.default_rng(int(seed))
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        ok = bool(yb.size > 0 and yb.min() != yb.max())
        counts = np.bincount(idx, minlength=n).astype(np.float64)
        for name in names:
            if not ok:
                n_dropped[name] += 1
                continue
            parts = [auroc_from_counts(preps[name][s], counts) for s in salts]
            vals[name].append(float(np.mean(parts)))

    feature_sets = {}
    for name in names:
        feature_sets[name] = {
            "point": points[name],
            "ci": _percentile_ci(vals[name], alpha) if vals[name] else None,
            "n_used": int(len(vals[name])),
            "n_dropped": int(n_dropped[name]),
            "per_partition_point": dict(per_partition_point[name]),
            "n_partitions_above_half": int(sum(
                1 for s in salts if per_partition_point[name][s] > 0.5)),
        }
    out = {
        "header": POST_PROTOCOL_HEADER,
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "target": "biopsied (1) vs not biopsied (0) among negative patients only",
        "n_patients": int(n),
        "n_biopsied_pathway_positive": int(y.sum()),
        "n_not_biopsied_pathway_negative": int(n - y.sum()),
        "partition_salts": salts,
        "feature_sets": feature_sets,
        "checks": {
            "fast_auroc_vs_sklearn_max_abs_diff": float(fast_check_max)},
        "n_draws": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
        "model": {
            "head": ("L2 logistic regression exactly as fix1 rob_engine "
                     "fit_l2_logistic: loss = mean log-loss + 0.5*lambda*||w||^2, "
                     "unpenalised intercept, no class weights, features z-scored "
                     "per fit on training rows (SD floor 1e-8), L-BFGS-B "
                     "max_iter=%d gtol=%g ftol=%g" % (
                         int(E.MAX_ITER), float(E.GTOL), float(E.FTOL))),
            "lambda_grid": [float(x) for x in E.LAMBDA_GRID],
            "lambda_selection": ("per outer fold patient-grouped stratified "
                                 "inner CV (k=max(2,min(4,n_pos,n_neg)), seed=%d) "
                                 "on training patients only, maximising inner "
                                 "patient-level AUROC; ties -> smallest lambda"
                                 % int(E.INNER_SEED)),
            "outer_folds": ("patient-level grouped 5-fold: "
                            "int(sha256(salt+'|'+patient_id).hexdigest(),16) %% 5"),
            "unit": "patient (one row per negative patient)",
            "pooling": ("none needed: one row per patient; run_outer_loops is "
                        "called with pooling='max' and patient_aggregate over "
                        "one row per patient returns that row's probability"),
        },
        "feature_set_definitions": {
            "a_dinov2ref_mean_embedding": (
                "patient mean of the DINOv2-ref image embeddings (768)"),
            "b_image_size_only": (
                "patient mean image width, height and area in px (3)"),
            "c_region_onehot_only": (
                "patient modal anatomical region one-hot (all metadata regions)"),
            "d_size_plus_region": ("concatenation of (b) and (c)"),
            "fitzpatrick_used": False,
        },
        "bootstrap_draw_spec": {
            "n_draws": int(n_boot),
            "seed": int(seed),
            "rng": "numpy.random.default_rng(%d) (PCG64 default)" % int(seed),
            "index_call": "rng.integers(0, n_negative_patients, size=n_negative_patients)",
            "patient_order": "negative patient_id strings sorted ascending",
            "shared_index": ("one index vector per draw applied to every "
                             "partition and feature set; multiplicity preserved"),
            "per_draw_estimate": "mean over the 10 p0-split partitions",
            "drop_rule": ("drop and count a draw for every feature set if the "
                          "resampled negative cohort lacks a pathway class"),
            "ci": "np.percentile linear at 2.5 and 97.5",
            "auroc": ("point values: fix1 auroc (sklearn.metrics.roc_auc_score); "
                      "bootstrap draws: exact tie-aware rank formula "
                      "auroc_from_counts (identical to average-rank "
                      "roc_auc_score; max |diff| vs sklearn reported in checks)"),
        },
    }
    return out


# --------------------------------------------------------------------------- #
# Item 3: fixed-threshold operating point (review M2)
# --------------------------------------------------------------------------- #
def fixed_threshold_operating(*, labels_A, scores_A, pids_A, labels_panel,
                              scores_AR, pids_panel, thresholds_A_by_fold,
                              thresholds_AR_by_fold, salt) -> dict:
    labels_A = np.asarray(labels_A, dtype=np.int64).ravel()
    scores_A = np.asarray(scores_A, dtype=np.float64).ravel()
    labels_panel = np.asarray(labels_panel, dtype=np.int64).ravel()
    scores_AR = np.asarray(scores_AR, dtype=np.float64).ravel()
    pids_A = [str(p) for p in pids_A]
    pids_panel = [str(p) for p in pids_panel]
    if not (labels_A.size == scores_A.size == len(pids_A)):
        raise E.EvalError("operating_arm_A_length_mismatch", {})
    if not (labels_panel.size == scores_AR.size == len(pids_panel)):
        raise E.EvalError("operating_arm_AR_length_mismatch", {})
    thA = {int(k): float(v) for k, v in dict(thresholds_A_by_fold).items()}
    thAR = {int(k): float(v) for k, v in dict(thresholds_AR_by_fold).items()}
    if sorted(thA) != list(range(E.N_FOLDS)):
        raise E.EvalError("operating_thresholds_A_folds", {"folds": sorted(thA)})
    if sorted(thAR) != list(range(E.N_FOLDS)):
        raise E.EvalError("operating_thresholds_AR_folds", {"folds": sorted(thAR)})
    mean_thr_A = float(np.mean([thA[f] for f in range(E.N_FOLDS)]))
    mean_thr_AR = float(np.mean([thAR[f] for f in range(E.N_FOLDS)]))

    op_A = E.evaluate_operating_point(labels_A, scores_A, pids_A, thA, salt)
    op_AR_at_A = E.evaluate_operating_point(
        labels_panel, scores_AR, pids_panel, thA, salt)
    op_AR_at_AR = E.evaluate_operating_point(
        labels_panel, scores_AR, pids_panel, thAR, salt)

    ret_idx = np.flatnonzero(labels_panel == 0)
    n_ret = int(ret_idx.size)
    tn = 0
    for i in ret_idx:
        f = E.fold_of_patient(pids_panel[int(i)], salt)
        if not bool(scores_AR[int(i)] >= thA[int(f)]):
            tn += 1
    specificity_retained = (float(tn) / float(n_ret)) if n_ret else None

    d_sens = abs(float(op_AR_at_A["sensitivity"]) - float(op_A["sensitivity"]))
    d_spec = abs(float(specificity_retained) - float(op_AR_at_A["achieved_specificity"]))

    return {
        "header": POST_PROTOCOL_HEADER,
        "salt": str(salt),
        "mean_threshold_A": mean_thr_A,
        "mean_threshold_A_restricted": mean_thr_AR,
        "thresholds_A_by_fold": {str(f): thA[f] for f in range(E.N_FOLDS)},
        "thresholds_A_restricted_by_fold": {str(f): thAR[f] for f in range(E.N_FOLDS)},
        "arm_A_at_A_threshold": {
            "sensitivity": float(op_A["sensitivity"]),
            "specificity": float(op_A["achieved_specificity"]),
            "n_pos_patients": int(op_A["n_pos_patients"]),
            "n_neg_patients": int(op_A["n_neg_patients"]),
        },
        "arm_A_restricted_at_A_threshold": {
            "sensitivity": float(op_AR_at_A["sensitivity"]),
            "specificity": float(op_AR_at_A["achieved_specificity"]),
            "n_pos_patients": int(op_AR_at_A["n_pos_patients"]),
            "n_neg_patients": int(op_AR_at_A["n_neg_patients"]),
        },
        "arm_A_restricted_at_own_threshold": {
            "sensitivity": float(op_AR_at_AR["sensitivity"]),
            "specificity": float(op_AR_at_AR["achieved_specificity"]),
        },
        "retained_negatives_at_A_threshold": {
            "n_retained_negatives": n_ret,
            "n_true_negative": int(tn),
            "specificity": (float(specificity_retained)
                            if specificity_retained is not None else None),
        },
        "counts": {
            "n_patients_A": int(labels_A.size),
            "n_pos_A": int(labels_A.sum()),
            "n_neg_A": int(labels_A.size - labels_A.sum()),
            "n_patients_A_restricted": int(labels_panel.size),
            "n_pos_A_restricted": int(labels_panel.sum()),
            "n_neg_A_restricted": int(labels_panel.size - labels_panel.sum()),
        },
        "identities": {
            "A_restricted_sensitivity_abs_diff_vs_A": float(d_sens),
            "A_restricted_sensitivity_equals_A_sensitivity": bool(d_sens <= 1e-15),
            "retained_negatives_specificity_abs_diff_vs_A_restricted": float(d_spec),
            "retained_negatives_specificity_equals_A_restricted_specificity":
                bool(d_spec <= 1e-15),
        },
        "threshold_rule": (
            "per outer fold thresholds from fix1 (90th percentile of negative "
            "training-fold patients' inner-CV OOF patient scores within the "
            "same arm and pooling); predict positive iff score >= threshold; "
            "pooled OOF sensitivity and specificity over all evaluation patients"),
    }


def assemble_operating(per_partition, *, backbone, pooling) -> dict:
    salts = list(P0_SALTS)
    keys = sorted(str(k) for k in per_partition)
    if keys != sorted(salts):
        raise E.EvalError("operating_partitions_mismatch", {})
    fields = {
        "mean_threshold_A": lambda r: r["mean_threshold_A"],
        "mean_threshold_A_restricted": lambda r: r["mean_threshold_A_restricted"],
        "arm_A_sensitivity_at_A_threshold":
            lambda r: r["arm_A_at_A_threshold"]["sensitivity"],
        "arm_A_specificity_at_A_threshold":
            lambda r: r["arm_A_at_A_threshold"]["specificity"],
        "arm_A_restricted_sensitivity_at_A_threshold":
            lambda r: r["arm_A_restricted_at_A_threshold"]["sensitivity"],
        "arm_A_restricted_specificity_at_A_threshold":
            lambda r: r["arm_A_restricted_at_A_threshold"]["specificity"],
        "retained_negatives_specificity_at_A_threshold":
            lambda r: r["retained_negatives_at_A_threshold"]["specificity"],
        "arm_A_restricted_sensitivity_at_own_threshold":
            lambda r: r["arm_A_restricted_at_own_threshold"]["sensitivity"],
        "arm_A_restricted_specificity_at_own_threshold":
            lambda r: r["arm_A_restricted_at_own_threshold"]["specificity"],
    }
    per_partition_values = {}
    means = {}
    for fname, getter in fields.items():
        per_partition_values[fname] = {
            s: float(getter(per_partition[s])) for s in salts}
        means[fname] = float(np.mean(
            [per_partition_values[fname][s] for s in salts]))
    identities = {}
    for ident in ("A_restricted_sensitivity_equals_A_sensitivity",
                  "retained_negatives_specificity_equals_A_restricted_specificity"):
        identities[ident] = bool(all(
            per_partition[s]["identities"][ident] for s in salts))
        identities[ident + "_abs_diff_max"] = float(max(
            per_partition[s]["identities"][
                "A_restricted_sensitivity_abs_diff_vs_A"
                if ident == "A_restricted_sensitivity_equals_A_sensitivity"
                else "retained_negatives_specificity_abs_diff_vs_A_restricted"]
            for s in salts))
    out = {
        "header": POST_PROTOCOL_HEADER,
        "banner": BANNER,
        "stamp": STAMP,
        "task": TASK_ID,
        "backbone": str(backbone),
        "pooling": str(pooling),
        "partition_salts": salts,
        "mean_over_partitions": means,
        "per_partition": per_partition_values,
        "identities": identities,
        "per_partition_detail": {s: per_partition[s] for s in salts},
        "definitions": {
            "mean_threshold_A": (
                "per partition: mean over the 5 outer folds of Arm A's fix1 "
                "per-fold 90th-percentile thresholds; then mean over "
                "p0-split-01..10"),
            "mean_threshold_A_restricted": (
                "same for Arm A-restricted's own fix1 thresholds"),
            "arm_A_restricted_*_at_A_threshold": (
                "Arm A-restricted patient scores/labels evaluated at Arm A's "
                "per-fold thresholds (evaluate_operating_point with salt folds)"),
            "retained_negatives_specificity_at_A_threshold": (
                "specificity among the 140 biopsied (retained) negative patients "
                "at Arm A's per-fold thresholds; equals A-restricted specificity"),
            "arm_A_restricted_*_at_own_threshold": (
                "Arm A-restricted at its own fix1 thresholds (context)"),
        },
    }
    return out


# --------------------------------------------------------------------------- #
# Full-precision verification helpers
# --------------------------------------------------------------------------- #
def compare_numeric_leaves(actual, recomputed, path="root", acc=None):
    """Require every numeric leaf of `actual` to equal `recomputed` exactly."""
    if acc is None:
        acc = {"n_numbers_checked": 0, "mismatches": []}
    if isinstance(actual, dict):
        if not isinstance(recomputed, dict):
            acc["mismatches"].append({"path": path, "kind": "type"})
            return acc
        for k, v in actual.items():
            if k not in recomputed:
                if isinstance(v, (int, float, np.integer, np.floating)) \
                        and not isinstance(v, (bool, np.bool_)):
                    acc["mismatches"].append({"path": path + "." + str(k),
                                              "kind": "missing_in_recomputed",
                                              "actual": float(v)})
                continue
            compare_numeric_leaves(v, recomputed[k], path + "." + str(k), acc)
    elif isinstance(actual, (list, tuple)):
        if not isinstance(recomputed, (list, tuple)) or len(actual) != len(recomputed):
            acc["mismatches"].append({
                "path": path, "kind": "list_shape",
                "actual_len": len(actual) if hasattr(actual, "__len__") else None,
                "recomputed_len": len(recomputed) if hasattr(recomputed, "__len__") else None})
            return acc
        for i, (a, b) in enumerate(zip(actual, recomputed)):
            compare_numeric_leaves(a, b, "%s[%d]" % (path, i), acc)
    elif isinstance(actual, (bool, np.bool_)) or actual is None \
            or isinstance(actual, str):
        return acc
    elif isinstance(actual, (int, float, np.integer, np.floating)):
        if isinstance(recomputed, (bool, np.bool_)) or recomputed is None \
                or isinstance(recomputed, str):
            acc["mismatches"].append({"path": path, "kind": "type",
                                      "actual": float(actual),
                                      "recomputed": repr(recomputed)})
            return acc
        a = float(actual)
        try:
            b = float(recomputed)
        except (TypeError, ValueError):
            acc["mismatches"].append({"path": path, "kind": "nonnumeric",
                                      "actual": a, "recomputed": repr(recomputed)})
            return acc
        acc["n_numbers_checked"] += 1
        if not (a == b):
            acc["mismatches"].append({"path": path, "kind": "value",
                                      "actual": a, "recomputed": b})
    return acc
