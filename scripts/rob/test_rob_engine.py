#!/usr/bin/env python3
"""test_rob_engine.py -- synthetic-fixture tests for the Paper 0 robustness engine.

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Synthetic fixtures only: no real dataset, metadata, image, features or label
table is read. Covers fold rule, lambda tie/edge flag, arms A/B/C/A-restricted,
max vs mean pooling, AUROC, hand-checkable nested bootstrap, secondary deltas
and decomposition, AUPRC, sensitivity/specificity at 0.90, calibration,
aggregate-only guard, freeze gate and a full synthetic config run.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rob_engine as E  # noqa: E402


def make_csv(rows, extra=True):
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["patient_id", "lesion_id", "img_id", "diagnostic", "biopsed",
                "extra"])
    for r in rows:
        bio = r.get("biopsed", r.get("biopsied", True))
        w.writerow([r["patient_id"], r.get("lesion_id", "L1"), r["img_id"],
                    r["diagnostic"], str(bio), "x" if extra else ""])
    return out.getvalue()


def make_synthetic_dataset(n_pos=20, n_neg=20, dim=4, seed=0, signal=0.25):
    rng = np.random.default_rng(seed)
    rows = []
    feats = []
    for pi in range(n_pos + n_neg):
        pid = "P%05d" % pi
        positive = pi < n_pos
        diag = "BCC" if positive else "ACK"
        n_img = 1 + (pi % 2)
        biopsied = (pi % 3 != 0)
        for j in range(n_img):
            rows.append({
                "patient_id": pid,
                "img_id": "%s_%d" % (pid, j),
                "diagnostic": diag,
                "label": int(positive),
                "biopsied": int(biopsied),
            })
            feats.append(rng.normal(size=dim)
                         + (signal if positive else -signal))
    return np.asarray(feats, dtype=np.float64), rows


def make_real_shape_records():
    recs = []
    counter = [0]

    def emit(pid, n_bio, n_extra, label, diag):
        for k in range(n_bio + n_extra):
            counter[0] += 1
            recs.append({
                "patient_id": pid,
                "img_id": "IMG%05d" % counter[0],
                "diagnostic": diag,
                "label": int(label),
                "biopsied": int(1 if k < n_bio else 0),
            })

    for i in range(643):
        emit("POS%04d" % i, 2 if i < 557 else 1, 1 if i < 50 else 0, 1, "BCC")
    for i in range(140):
        emit("NEGB%04d" % i, 2 if i < 2 else 1, 1 if i < 86 else 0, 0, "ACK")
    for i in range(590):
        emit("NEGN%04d" % i, 0, 2 if i < 230 else 1, 0, "ACK")
    return recs


def _ref_calibration(labels, scores):
    from scipy.optimize import minimize
    p = np.clip(np.asarray(scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    z = np.log(p / (1.0 - p))
    y = np.asarray(labels, dtype=np.float64).ravel()

    def obj(th):
        s = th[0] * z + th[1]
        return float(np.sum(np.logaddexp(0.0, s) - y * s))

    res = minimize(obj, np.zeros(2), method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def _recompute_op(pids, labels, scores, block, salt):
    folds = [E.fold_of_patient(p, salt) for p in pids]
    thr = {int(e["fold"]): float(e["threshold"])
           for e in block["threshold_by_fold"]}
    pred = np.array([scores[i] >= thr[folds[i]] for i in range(len(pids))],
                    dtype=bool)
    pos = np.asarray(labels) == 1
    sens = float(pred[pos].mean()) if pos.any() else None
    spec = float((~pred[~pos]).mean()) if (~pos).any() else None
    return sens, spec


# --------------------------------------------------------------------------- #
# Fold rule, metadata, dataset pins
# --------------------------------------------------------------------------- #
def test_fold_of_patient_formula_all_salts():
    assert len(E.SALTS) == 11
    assert E.SALTS[0] == "b3-fold"
    assert list(E.SALTS[1:]) == ["p0-split-%02d" % i for i in range(1, 11)]
    assert E.POOLINGS == ("max", "mean")
    for salt in E.SALTS:
        for pid in ("P00001", "PAT_xyz", "7", "patient-abc"):
            want = int(hashlib.sha256(
                (salt + "|" + pid).encode("utf-8")).hexdigest(), 16) % 5
            got = E.fold_of_patient(pid, salt)
            assert got == want
            assert 0 <= got < 5


def test_parse_metadata_labels_and_summary():
    rows = [
        {"patient_id": "A", "img_id": "i1", "diagnostic": "bcc",
         "biopsed": "True"},
        {"patient_id": "A", "img_id": "i2", "diagnostic": "ACK",
         "biopsed": "False"},
        {"patient_id": "B", "img_id": "i3", "diagnostic": "SCC",
         "biopsed": "True"},
        {"patient_id": "B", "img_id": "i4", "diagnostic": "MEL",
         "biopsed": "False"},
        {"patient_id": "C", "img_id": "i5", "diagnostic": "nev",
         "biopsed": "0"},
        {"patient_id": "C", "img_id": "i6", "diagnostic": "SEK",
         "biopsed": "1"},
    ]
    parsed = E.parse_metadata(make_csv(rows))
    recs = {r["img_id"]: r for r in parsed["records"]}
    assert recs["i1"]["label"] == 1 and recs["i1"]["biopsied"] == 1
    assert recs["i2"]["label"] == 0 and recs["i2"]["biopsied"] == 0
    assert recs["i3"]["label"] == 1 and recs["i4"]["label"] == 1
    assert recs["i5"]["label"] == 0 and recs["i6"]["label"] == 0
    s = parsed["summary"]
    assert s["n_images"] == 6
    assert s["n_patients"] == 3
    assert s["n_positive_patients"] == 2
    assert s["n_negative_patients"] == 1
    assert s["n_biopsied_images"] == 3


def test_parse_metadata_rejects_bad_rows():
    good = {"patient_id": "A", "img_id": "i1", "diagnostic": "BCC",
            "biopsed": "True"}
    dup = make_csv([good, dict(good)])
    try:
        E.parse_metadata(dup)
        raise AssertionError("duplicate img_id accepted")
    except E.EvalError as exc:
        assert exc.code == "metadata_duplicate_img_id"
    unknown = make_csv([dict(good, diagnostic="XYZ")])
    try:
        E.parse_metadata(unknown)
        raise AssertionError("unknown diagnostic accepted")
    except E.EvalError as exc:
        assert exc.code == "metadata_unknown_diagnostic"
    bad_bio = make_csv([dict(good, biopsed="maybe")])
    try:
        E.parse_metadata(bad_bio)
        raise AssertionError("bad biopsed accepted")
    except E.EvalError as exc:
        assert exc.code == "metadata_bad_biopsed"
    missing = "patient_id,img_id,diagnostic,biopsed\nA,i1,BCC\n"
    try:
        E.parse_metadata(missing)
        raise AssertionError("ragged row accepted")
    except E.EvalError as exc:
        assert exc.code == "metadata_ragged_row"


def test_verify_frozen_metadata():
    summary = {
        "n_images": 2298, "n_patients": 1373, "n_positive_patients": 643,
        "n_negative_patients": 730, "n_biopsied_images": 1342,
        "class_counts": dict(E.EXPECTED_CLASS_COUNTS),
    }
    E.verify_frozen_metadata(summary)
    bad = dict(summary, n_images=2297)
    try:
        E.verify_frozen_metadata(bad)
        raise AssertionError("bad frozen count accepted")
    except E.EvalError as exc:
        assert exc.code == "metadata_frozen_counts_mismatch"


def test_prepare_dataset_real_shape_pins_and_synthetic():
    recs = make_real_shape_records()
    assert len(recs) == 2298
    X = np.zeros((len(recs), 2), dtype=np.float64)
    prep = E.prepare_dataset(X, recs, salt="b3-fold", expected_dim=2,
                             enforce_pins=True)
    s = prep["summary"]
    assert s["n_images"] == 2298
    assert s["n_patients"] == 1373
    assert s["n_positive_patients"] == 643
    assert s["n_negative_patients"] == 730
    assert s["n_biopsied_images"] == 1342
    assert s["n_biopsied_patients"] == 783
    assert s["n_biopsied_positive_patients"] == 643
    assert s["n_biopsied_negative_patients"] == 140
    assert s["n_images_A_restricted"] == 1478
    assert s["patients_crossing_outer_folds"] == 0
    assert prep["bio_idx"].size == 1342
    assert prep["panel_idx"].size == 1478
    # tampered count refused
    bad = [dict(r) for r in recs]
    for r in bad:
        if r["biopsied"] == 1:
            r["biopsied"] = 0
            break
    try:
        E.prepare_dataset(X, bad, salt="b3-fold", expected_dim=2,
                          enforce_pins=True)
        raise AssertionError("tampered pin accepted")
    except E.EvalError as exc:
        assert exc.code == "frozen_counts_mismatch"
    # synthetic fixture passes only with enforce_pins=False
    Xs, rows = make_synthetic_dataset(n_pos=10, n_neg=10, dim=3, seed=1)
    try:
        E.prepare_dataset(Xs, rows, salt="b3-fold", enforce_pins=True)
        raise AssertionError("synthetic fixture passed real pins")
    except E.EvalError as exc:
        assert exc.code in ("n_images_mismatch", "frozen_counts_mismatch")
    prep_s = E.prepare_dataset(Xs, rows, salt="b3-fold", expected_dim=3,
                               enforce_pins=False)
    assert prep_s["summary"]["n_images"] == len(rows)
    assert prep_s["summary"]["patients_crossing_outer_folds"] == 0
    # dim mismatch refused
    try:
        E.prepare_dataset(Xs, rows, salt="b3-fold", expected_dim=99,
                          enforce_pins=False)
        raise AssertionError("wrong dim accepted")
    except E.EvalError as exc:
        assert exc.code == "feature_dim_mismatch"


# --------------------------------------------------------------------------- #
# Inner folds, model, pooling, AUROC
# --------------------------------------------------------------------------- #
def test_assign_inner_folds_stratified_and_deterministic():
    pids = ["P%02d" % i for i in range(12)]
    labels = [1] * 6 + [0] * 6
    fmap = E.assign_inner_folds(pids, labels, n_folds=4, seed=1)
    assert set(fmap) == set(pids)
    assert fmap == E.assign_inner_folds(pids, labels, n_folds=4, seed=1)
    for cls in (1, 0):
        group = [p for p, l in zip(pids, labels) if l == cls]
        ordered = sorted(group, key=lambda p: hashlib.sha256(
            ("1:" + p).encode("utf-8")).hexdigest())
        counts = [0] * 4
        want = {}
        for p in ordered:
            f = int(np.argmin(counts))
            want[p] = f
            counts[f] += 1
        for p in group:
            assert fmap[p] == want[p]
    try:
        E.assign_inner_folds(["A", "A"], [1, 0], n_folds=2)
        raise AssertionError("inconsistent label accepted")
    except E.EvalError as exc:
        assert exc.code == "patient_label_inconsistent"


def test_prepare_inner_structure_k_cap_and_floor():
    X, rows = make_synthetic_dataset(n_pos=20, n_neg=20, dim=3, seed=2)
    y = np.array([r["label"] for r in rows])
    pids = [r["patient_id"] for r in rows]
    folds = np.array([E.fold_of_patient(p, "b3-fold") for p in pids])
    outer = E._prepare_inner_structure(X, y, pids, folds)
    for f, info in outer.items():
        assert info["k"] == 4
        tr_pids = set(pids[int(i)] for i in info["tr_idx"])
        assert set(info["inner"]) == tr_pids
        seen = {}
        for p in pids:
            if p in info["inner"]:
                seen.setdefault(p, set()).add(info["inner"][p])
        assert all(len(v) == 1 for v in seen.values())
    # floor 2 when a training fold has one positive patient
    pids2 = ["Q0", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9"]
    y2 = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    folds2 = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    X2 = np.zeros((10, 2))
    outer2 = E._prepare_inner_structure(X2, y2, pids2, folds2)
    assert outer2[0]["k"] == 2
    assert outer2[1]["k"] == 2


def test_standardise_train_rows_only_and_sd_floor():
    X_train = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    X_eval = np.array([[100.0, -7.0]])
    Ztr, Zev = E.standardise_train_eval(X_train, X_eval)
    assert np.allclose(Ztr[:, 0], [-1.224744871391589, 0.0, 1.224744871391589])
    assert np.allclose(Ztr[:, 1], 0.0)
    assert np.allclose(Zev[0, 1], -12.0)
    _, Zev2 = E.standardise_train_eval(X_train, np.array([[1.0, 5.0]]))
    assert np.allclose(Zev2[0, 0], Ztr[0, 0])
    assert np.allclose(Zev2[0, 1], 0.0)


def test_logistic_objective_gradient_finite_difference():
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(10, 4))
    y = (rng.uniform(size=10) > 0.5).astype(float)
    theta = rng.normal(size=5)
    lam = 0.3
    loss, grad = E.logistic_objective(theta, Z, y, lam)
    eps = 1e-6
    for i in range(theta.size):
        plus = theta.copy()
        minus = theta.copy()
        plus[i] += eps
        minus[i] -= eps
        num = (E.logistic_objective(plus, Z, y, lam)[0]
               - E.logistic_objective(minus, Z, y, lam)[0]) / (2 * eps)
        assert abs(num - grad[i]) < 1e-5


def test_fit_predict_proba_and_auroc_toy():
    X_pos = np.array([[2.0, 0.0], [2.5, 0.1], [3.0, -0.1]])
    X_neg = np.array([[-2.0, 0.0], [-2.5, 0.1], [-3.0, -0.1]])
    X_train = np.vstack([X_pos, X_neg])
    y_train = np.array([1, 1, 1, 0, 0, 0])
    prob = E.fit_predict_proba(X_train, y_train, X_train, 1e-4)
    assert np.all(np.isfinite(prob))
    assert E.auroc(y_train, prob) > 0.99
    prob2 = E.fit_predict_proba(X_train, y_train, X_train, 1e-4)
    assert np.array_equal(prob, prob2)
    prob_big = E.fit_predict_proba(X_train, y_train, X_train, 1e4)
    assert np.std(prob_big) < np.std(prob)
    assert E.auroc([1, 1, 1], [0.1, 0.2, 0.3]) == 0.5
    rng = np.random.default_rng(3)
    yy = rng.integers(0, 2, size=25)
    if len(set(yy.tolist())) < 2:
        yy[0], yy[1] = 0, 1
    ss = rng.integers(0, 4, size=25).astype(float)
    from sklearn.metrics import roc_auc_score
    assert E.auroc(yy, ss) == float(roc_auc_score(yy, ss))


def test_patient_aggregate_max_and_mean_hand():
    pids = ["B", "A", "B", "C", "A"]
    labels = [0, 1, 1, 0, 0]
    scores = [0.2, 0.3, 0.8, 0.5, 0.4]
    p, s, y = E.patient_aggregate(pids, labels, scores, pooling="max")
    assert p == ["A", "B", "C"]
    assert np.allclose(s, [0.4, 0.8, 0.5])
    assert y.tolist() == [1, 1, 0]
    p2, s2, y2 = E.patient_aggregate(pids, labels, scores, pooling="mean")
    assert p2 == ["A", "B", "C"]
    assert np.allclose(s2, [0.35, 0.5, 0.5])
    assert y2.tolist() == [1, 1, 0]
    try:
        E.patient_aggregate(pids, labels, scores, pooling="median")
        raise AssertionError("invalid pooling accepted")
    except E.EvalError as exc:
        assert exc.code == "pooling_invalid"


def test_select_lambda_from_scores_and_edges():
    grid = list(E.LAMBDA_GRID)
    assert len(grid) == 11
    scores = [0.5] * 11
    scores[3] = 0.9
    e = E.select_lambda_from_scores(scores, 2, grid, 10, 5)
    assert e["lambda_index"] == 3
    assert e["lambda"] == grid[3]
    assert e["edge"] is False
    assert e["inner_auroc"] == 0.9
    assert e["n_train_images"] == 10 and e["n_val_images"] == 5
    ties = [0.8] * 11
    e0 = E.select_lambda_from_scores(ties, 0, grid)
    assert e0["lambda_index"] == 0 and e0["edge"] is True
    last = [0.1] * 10 + [0.95]
    e10 = E.select_lambda_from_scores(last, 1, grid)
    assert e10["lambda_index"] == 10 and e10["edge"] is True


def test_inner_cv_auroc_and_probs_manual_max_and_mean():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(11)
    pids = []
    labels = []
    feats = []
    for i in range(12):
        pid = "Q%02d" % i
        lab = 1 if i < 6 else 0
        for j in range(1 + (i % 2)):
            pids.append(pid)
            labels.append(lab)
            feats.append(rng.normal(size=4) + (0.3 if lab else -0.3))
    X = np.asarray(feats)
    y = np.asarray(labels)
    folds = np.array([E.fold_of_patient(p, "b3-fold") for p in pids])
    outer = E._prepare_inner_structure(X, y, pids, folds)
    for f in sorted(outer):
        info = outer[f]
        lam = 0.1
        tr_idx = info["tr_idx"]
        fmap = np.array([info["inner"][pids[int(i)]] for i in tr_idx])
        # independent per-image inner-fold predictions for the selected lambda
        exp_probs = {}
        fold_probs = {}
        for j in sorted(set(fmap.tolist())):
            gtr = tr_idx[fmap != j]
            gva = tr_idx[fmap == j]
            p = E.fit_predict_proba(X[gtr], y[gtr], X[gva], lam, max_iter=120)
            fold_probs[j] = (gva, p, y[gtr])
            for pidx, pr in zip(gva, p):
                exp_probs[int(pidx)] = float(pr)
        for pooling in ("max", "mean"):
            got_score, val_idx, probs = E.inner_cv_auroc_and_probs(
                X, y, pids, info, lam, pooling=pooling, max_iter=120)
            assert np.array_equal(np.sort(val_idx), tr_idx)
            assert probs.size == tr_idx.size
            got_map = {int(i): float(p) for i, p in zip(val_idx, probs)}
            for i, g in got_map.items():
                assert abs(g - exp_probs[i]) < 1e-12
            # reference: mean over inner folds of validation patient AUROC
            fold_aurocs = []
            for j in sorted(fold_probs):
                gva, p, ytr = fold_probs[j]
                if len(set(int(v) for v in ytr)) < 2:
                    continue
                per = {}
                for pidx, pr in zip(gva, p):
                    per.setdefault(pids[int(pidx)], []).append(
                        (float(pr), int(y[int(pidx)])))
                keys = list(per)
                if pooling == "max":
                    sc = [max(v[0] for v in per[k]) for k in keys]
                else:
                    sc = [float(np.mean([v[0] for v in per[k]]))
                          for k in keys]
                yl = [max(v[1] for v in per[k]) for k in keys]
                fold_aurocs.append(0.5 if len(set(yl)) < 2 else float(
                    roc_auc_score(yl, sc)))
            assert abs(got_score - float(np.mean(fold_aurocs))) < 1e-12


# --------------------------------------------------------------------------- #
# Nested bootstrap (hand-checkable)
# --------------------------------------------------------------------------- #
def test_nested_bootstrap_hand_checkable():
    from sklearn.metrics import roc_auc_score
    pids_full = ["F0", "F1", "F2", "F3", "F4"]
    labels_full = np.array([1, 0, 1, 0, 0])
    scores_full = np.array([0.9, 0.2, 0.7, 0.4, 0.3])
    pids_ar = ["F0", "F1"]
    labels_ar = np.array([1, 0])
    scores_ar = np.array([0.9, 0.2])
    n_boot = 100
    seed = 0
    alpha = 0.05
    got = E.nested_bootstrap_select(
        labels_full, scores_full, pids_full, labels_ar, scores_ar, pids_ar,
        n_boot=n_boot, seed=seed, alpha=alpha, keep_draws=True)
    # manual same-draw loop with the same RNG convention
    rng = np.random.default_rng(seed)
    full_to_ar = np.array([0, 1, -1, -1, -1])
    exp_full = np.full(n_boot, np.nan)
    exp_ar = np.full(n_boot, np.nan)
    exp_delta = np.full(n_boot, np.nan)
    exp_restricted_size = np.zeros(n_boot, dtype=np.int64)
    exp_first_pick = None
    for b in range(n_boot):
        pick = rng.integers(0, 5, size=5)
        if b == 0:
            exp_first_pick = pick.copy()
        assertlen = 5
        assert assertlen == len(scores_full)
        yb = labels_full[pick]
        full_ok = yb.min() != yb.max()
        sel = full_to_ar[pick]
        sel = sel[sel >= 0]
        exp_restricted_size[b] = sel.size
        ar_ok = sel.size > 0 and labels_ar[sel].min() != labels_ar[sel].max()
        if full_ok:
            exp_full[b] = float(roc_auc_score(yb, scores_full[pick]))
        if ar_ok:
            exp_ar[b] = float(roc_auc_score(labels_ar[sel], scores_ar[sel]))
        if full_ok and ar_ok:
            exp_delta[b] = exp_full[b] - exp_ar[b]
    draws = got["draws"]
    assert np.array_equal(draws["full_index"][0], exp_first_pick)
    assert np.array_equal(draws["restricted_size"], exp_restricted_size)
    for b in range(n_boot):
        assert len(draws["full_index"][b]) == 5
    # exact per-draw values (nan-aware)
    assert np.array_equal(draws["a_full"], exp_full, equal_nan=True)
    assert np.array_equal(draws["a_restricted"], exp_ar, equal_nan=True)
    assert np.array_equal(draws["delta"], exp_delta, equal_nan=True)
    # same-draw pairing: delta = a_full - a_restricted on every valid draw
    valid = np.isfinite(exp_delta)
    assert np.allclose(draws["delta"][valid],
                       draws["a_full"][valid] - draws["a_restricted"][valid],
                       rtol=0.0, atol=1e-15)
    # multiplicity is preserved: draws have repeated patient copies
    assert any(len(set(d.tolist())) < 5 for d in draws["full_index"])
    assert int(draws["restricted_size"].max()) >= 2
    # one-class skips happened and are counted
    n_valid = int(valid.sum())
    assert 0 < n_valid < n_boot
    assert got["delta_select"]["n_valid_boot"] == n_valid
    assert got["arm_full"]["n_valid_boot"] == int(np.isfinite(exp_full).sum())
    assert got["arm_restricted"]["n_valid_boot"] == int(
        np.isfinite(exp_ar).sum())
    # point estimates and percentile CIs
    pt_full = float(roc_auc_score(labels_full, scores_full))
    pt_ar = float(roc_auc_score(labels_ar, scores_ar))
    assert got["arm_full"]["point"] == pt_full
    assert got["arm_restricted"]["point"] == pt_ar
    assert got["delta_select"]["point"] == pt_full - pt_ar
    lo_q, hi_q = 100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)
    assert got["delta_select"]["ci"] == [
        float(np.percentile(exp_delta[valid], lo_q)),
        float(np.percentile(exp_delta[valid], hi_q))]
    fv = exp_full[np.isfinite(exp_full)]
    av = exp_ar[np.isfinite(exp_ar)]
    assert got["arm_full"]["ci"] == [
        float(np.percentile(fv, lo_q)), float(np.percentile(fv, hi_q))]
    assert got["arm_restricted"]["ci"] == [
        float(np.percentile(av, lo_q)), float(np.percentile(av, hi_q))]


# --------------------------------------------------------------------------- #
# Paired panel bootstrap and secondary deltas
# --------------------------------------------------------------------------- #
def test_paired_panel_bootstrap_deltas_and_ci():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(123)
    n = 8
    pids = ["G%d" % i for i in range(n)]
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    scores = {
        "A_restricted": rng.uniform(size=n),
        "B": rng.uniform(size=n),
        "C": rng.uniform(size=n),
    }
    n_boot, seed, alpha = 120, 0, 0.05
    got = E.paired_panel_bootstrap(labels, scores, pids, n_boot=n_boot,
                                   seed=seed, alpha=alpha)
    rng2 = np.random.default_rng(seed)
    boots = {k: np.full(n_boot, np.nan) for k in scores}
    for b in range(n_boot):
        pick = rng2.integers(0, n, size=n)
        yb = labels[pick]
        if yb.min() == yb.max():
            continue
        for k in scores:
            boots[k][b] = float(roc_auc_score(yb, scores[k][pick]))
    lo_q, hi_q = 100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)
    for k in scores:
        v = boots[k][np.isfinite(boots[k])]
        assert got["arms"][k]["point"] == float(roc_auc_score(labels, scores[k]))
        assert got["arms"][k]["ci"] == [
            float(np.percentile(v, lo_q)), float(np.percentile(v, hi_q))]
        assert got["arms"][k]["n_valid_boot"] == v.size
    for key, a, b_ in (("delta_images", "A_restricted", "B"),
                       ("delta_train", "B", "C")):
        d = boots[a] - boots[b_]
        d = d[np.isfinite(d)]
        assert got["deltas"][key]["point"] == (
            float(roc_auc_score(labels, scores[a]))
            - float(roc_auc_score(labels, scores[b_])))
        assert got["deltas"][key]["ci"] == [
            float(np.percentile(d, lo_q)), float(np.percentile(d, hi_q))]
        assert got["deltas"][key]["n_valid_boot"] == d.size
    assert got["n_patients"] == n
    assert got["n_positive_patients"] == 4
    assert got["n_negative_patients"] == 4
    # one-class panel draws are skipped (small panel 2 pos / 2 neg)
    small = E.paired_panel_bootstrap(
        np.array([1, 1, 0, 0]),
        {"A_restricted": np.array([0.9, 0.8, 0.2, 0.1]),
         "B": np.array([0.8, 0.7, 0.3, 0.2]),
         "C": np.array([0.7, 0.6, 0.4, 0.3])},
        ["g0", "g1", "g2", "g3"], n_boot=200, seed=0, alpha=0.05)
    assert 0 < small["n_valid_boot"] < 200
    assert small["n_valid_boot"] == small["arms"]["A_restricted"][
        "n_valid_boot"]


def test_percentile_threshold_and_operating_point_hand():
    assert E.percentile_threshold(list(range(11)), 0.90) == float(
        np.percentile(np.arange(11), 90.0))
    assert E.percentile_threshold([0.0] * 10 + [0.9], 0.90) == 0.0
    pids = ["OP0", "OP1", "OP2", "OP3", "OP4", "OP5"]
    labels = np.array([1, 1, 0, 0, 1, 0])
    scores = np.array([0.9, 0.4, 0.8, 0.1, 0.7, 0.6])
    folds = [E.fold_of_patient(p, "b3-fold") for p in pids]
    thr = {}
    for p, f in zip(pids, folds):
        thr[int(f)] = 0.65
    thr[int(folds[1])] = 0.3
    op = E.evaluate_operating_point(labels, scores, pids, thr, "b3-fold",
                                    target_specificity=0.90)
    pred = np.array([scores[i] >= thr[int(folds[i])] for i in range(6)])
    pos = labels == 1
    neg = ~pos
    assert op["sensitivity"] == float(pred[pos].mean())
    assert op["achieved_specificity"] == float((~pred[neg]).mean())
    assert op["target_specificity"] == 0.90
    assert op["threshold_percentile"] == 90.0
    assert op["n_pos_patients"] == 3 and op["n_neg_patients"] == 3
    assert op["tp"] == int((pred & pos).sum())
    assert op["fp"] == int((pred & neg).sum())
    # missing threshold for a fold refused
    try:
        E.evaluate_operating_point(labels, scores, pids,
                                   {0: 0.5, 1: 0.5}, "b3-fold")
        raise AssertionError("missing fold threshold accepted")
    except E.EvalError as exc:
        assert exc.code in ("threshold_missing_for_fold",)


def test_calibration_matches_independent_fit():
    rng = np.random.default_rng(42)
    n = 500
    z = rng.normal(size=n)
    a_true, b_true = 0.2, 1.4
    prob = 1.0 / (1.0 + np.exp(-(a_true + b_true * z)))
    y = (rng.uniform(size=n) < prob).astype(int)
    scores = 1.0 / (1.0 + np.exp(-z))
    got = E.calibration_intercept_slope(y, scores)
    ref_slope, ref_intercept = _ref_calibration(y, scores)
    assert abs(got["slope"] - ref_slope) < 1e-5
    assert abs(got["intercept"] - ref_intercept) < 1e-5
    # clip bounds respected: exact 0 and 1 scores
    g2 = E.calibration_intercept_slope([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0])
    assert np.isfinite(g2["slope"])
    assert np.isfinite(g2["intercept"])


# --------------------------------------------------------------------------- #
# End-to-end synthetic config, private scores, pooling, workers
# --------------------------------------------------------------------------- #
def test_run_config_end_to_end_and_private_scores(tmp_path):
    from sklearn.metrics import roc_auc_score, average_precision_score
    X, rows = make_synthetic_dataset(n_pos=20, n_neg=20, dim=4, seed=3,
                                     signal=0.25)
    npz_path = tmp_path / "private" / "synthbb__b3-fold__max.npz"
    res = E.run_config(
        X, rows, backbone="synthbb", salt="b3-fold", pooling="max",
        metadata_sha256="m" * 12, features_sha256="f" * 12,
        protocol_sha256=None, freeze_sha256=None, n_boot=30, seed=0,
        alpha=0.05, workers=1, enforce_pins=False, expected_dim=4,
        private_scores_path=npz_path, max_iter=150)
    assert E.assert_aggregate_only(res) == []
    for key in ("banner", "stamp", "task", "config_id", "backbone", "salt",
                "pooling", "n_boot", "seed", "alpha", "protocol_sha256",
                "freeze_sha256", "metadata_sha256", "features_sha256",
                "feature_dim", "arm_counts", "arms", "primary_delta_select",
                "secondary_deltas", "method", "elapsed_s", "status"):
        assert key in res, key
    assert res["banner"] == E.BANNER and res["stamp"] == E.STAMP
    assert res["config_id"] == "synthbb__b3-fold__max"
    assert res["backbone"] == "synthbb" and res["salt"] == "b3-fold"
    assert res["pooling"] == "max"
    assert res["feature_dim"] == 4
    assert res["n_boot"] == 30 and res["seed"] == 0 and res["alpha"] == 0.05
    assert res["status"] == "OK"
    assert res["elapsed_s"] >= 0.0

    prep = E.prepare_dataset(X, rows, salt="b3-fold", expected_dim=4,
                             enforce_pins=False)
    sm = prep["summary"]
    c = res["arm_counts"]
    assert c["A"]["n_patients"] == sm["n_patients"]
    assert c["A"]["n_images"] == sm["n_images"]
    assert c["A"]["n_positive_patients"] == sm["n_positive_patients"]
    assert c["A"]["n_negative_patients"] == sm["n_negative_patients"]
    for arm in ("B", "C"):
        assert c[arm]["n_patients"] == sm["n_biopsied_patients"]
        assert c[arm]["n_images"] == sm["n_biopsied_images"]
        assert c[arm]["n_positive_patients"] == sm[
            "n_biopsied_positive_patients"]
        assert c[arm]["n_negative_patients"] == sm[
            "n_biopsied_negative_patients"]
    assert c["A_restricted"]["n_patients"] == sm["n_biopsied_patients"]
    assert c["A_restricted"]["n_images"] == sm["n_images_A_restricted"]

    for arm in ("A", "B", "C", "A_restricted"):
        a = res["arms"][arm]
        for key in ("auroc", "ci", "n_valid_boot", "ci_source", "auprc",
                    "prevalence", "auprc_prevalence_baseline",
                    "sensitivity_at_spec_0_90", "calibration",
                    "lambda_by_fold", "edge_lambda_warnings",
                    "uses_A_fitted_models", "n_patients",
                    "n_positive_patients", "n_negative_patients", "n_images"):
            assert key in a, (arm, key)
        assert 0.0 <= a["auroc"] <= 1.0
        assert len(a["ci"]) == 2
        assert len(a["lambda_by_fold"]) == 5
        for e in a["lambda_by_fold"]:
            for k in ("fold", "lambda", "lambda_index", "edge",
                      "inner_auroc", "inner_scores", "n_train_images",
                      "n_val_images"):
                assert k in e
            assert len(e["inner_scores"]) == 11
        op = a["sensitivity_at_spec_0_90"]
        assert op["target_specificity"] == 0.90
        assert 0.0 <= op["sensitivity"] <= 1.0
        assert 0.0 <= op["achieved_specificity"] <= 1.0
        assert len(op["threshold_by_fold"]) == 5
        cal = a["calibration"]
        assert np.isfinite(cal["slope"]) and np.isfinite(cal["intercept"])
    assert res["arms"]["A"]["uses_A_fitted_models"] is False
    assert res["arms"]["B"]["uses_A_fitted_models"] is True
    assert res["arms"]["C"]["uses_A_fitted_models"] is False
    assert res["arms"]["A_restricted"]["uses_A_fitted_models"] is True
    assert res["arms"]["B"]["lambda_by_fold"] == res["arms"]["A"][
        "lambda_by_fold"]
    assert res["arms"]["C"]["lambda_by_fold"] != [] and \
        res["arms"]["C"]["edge_lambda_warnings"] == sum(
            int(e["edge"]) for e in res["arms"]["C"]["lambda_by_fold"])
    assert res["arms"]["A"]["edge_lambda_warnings"] == sum(
        int(e["edge"]) for e in res["arms"]["A"]["lambda_by_fold"])

    # decomposition identity to FP tolerance
    d = res["secondary_deltas"]
    dec = d["decomposition"]
    assert dec["within_tolerance"] is True
    assert abs(dec["A_minus_B"]
               - (res["arms"]["A"]["auroc"]
                  - res["arms"]["B"]["auroc"])) < 1e-12
    assert abs(dec["abs_error"]) <= dec["tolerance"]

    # private scores npz
    assert npz_path.is_file()
    with np.load(npz_path, allow_pickle=False) as z:
        for k in ("patient_id", "label", "score_A", "panel_patient_id",
                  "panel_label", "score_A_restricted", "score_B",
                  "score_C", "pins"):
            assert k in z.files, k
        pidA = [str(x) for x in z["patient_id"]]
        labA = np.asarray(z["label"])
        scA = np.asarray(z["score_A"])
        pidP = [str(x) for x in z["panel_patient_id"]]
        labP = np.asarray(z["panel_label"])
        scAR = np.asarray(z["score_A_restricted"])
        scB = np.asarray(z["score_B"])
        scC = np.asarray(z["score_C"])
        pins = json.loads(str(z["pins"]))
    assert len(pidA) == c["A"]["n_patients"]
    assert len(pidP) == c["B"]["n_patients"]
    assert pidA == sorted(pidA) and pidP == sorted(pidP)
    assert pins["config_id"] == res["config_id"]
    assert pins["banner"] == E.BANNER and pins["stamp"] == E.STAMP
    assert res["primary_delta_select"]["n_valid_boot"] > 0
    # no private file name/keys in the aggregate JSON
    txt = json.dumps(res)
    assert str(npz_path.name) not in txt
    assert '"patient_id"' not in txt and '"score_A"' not in txt
    assert pidA[0] not in txt and pidP[0] not in txt

    # independent recomputation from the private scores
    aA = float(roc_auc_score(labA, scA))
    aB = float(roc_auc_score(labP, scB))
    aC = float(roc_auc_score(labP, scC))
    aAR = float(roc_auc_score(labP, scAR))
    assert abs(res["arms"]["A"]["auroc"] - aA) < 1e-12
    assert abs(res["arms"]["B"]["auroc"] - aB) < 1e-12
    assert abs(res["arms"]["C"]["auroc"] - aC) < 1e-12
    assert abs(res["arms"]["A_restricted"]["auroc"] - aAR) < 1e-12
    assert abs(res["primary_delta_select"]["point"] - (aA - aAR)) < 1e-12
    assert abs(d["delta_images"]["point"] - (aAR - aB)) < 1e-12
    assert abs(d["delta_train"]["point"] - (aB - aC)) < 1e-12
    for arm, lab, sc in (("A", labA, scA), ("B", labP, scB),
                         ("C", labP, scC), ("A_restricted", labP, scAR)):
        ar = res["arms"][arm]
        assert abs(ar["auprc"] - float(average_precision_score(lab, sc))) < 1e-12
        prev = float(np.mean(lab == 1))
        assert abs(ar["prevalence"] - prev) < 1e-12
        assert abs(ar["auprc_prevalence_baseline"] - prev) < 1e-12
        rs, ri = _ref_calibration(lab, sc)
        assert abs(ar["calibration"]["slope"] - rs) < 1e-4
        assert abs(ar["calibration"]["intercept"] - ri) < 1e-4
    # operating point recomputed from private scores + reported thresholds
    for arm, pids, lab, sc in (("A", pidA, labA, scA), ("B", pidP, labP, scB),
                               ("C", pidP, labP, scC),
                               ("A_restricted", pidP, labP, scAR)):
        sens, spec = _recompute_op(
            pids, lab, sc, res["arms"][arm]["sensitivity_at_spec_0_90"],
            "b3-fold")
        assert abs(res["arms"][arm]["sensitivity_at_spec_0_90"]["sensitivity"]
                   - sens) < 1e-12
        assert abs(res["arms"][arm]["sensitivity_at_spec_0_90"][
            "achieved_specificity"] - spec) < 1e-12
    # primary delta and secondary deltas match independent bootstrap calls
    nested_ref = E.nested_bootstrap_select(
        labA, scA, pidA, labP, scAR, pidP, n_boot=30, seed=0, alpha=0.05)
    assert res["primary_delta_select"]["ci"] == \
        nested_ref["delta_select"]["ci"]
    assert res["primary_delta_select"]["n_valid_boot"] == \
        nested_ref["delta_select"]["n_valid_boot"]
    panel_ref = E.paired_panel_bootstrap(
        labP, {"A_restricted": scAR, "B": scB, "C": scC}, pidP,
        n_boot=30, seed=0, alpha=0.05)
    for key in ("delta_images", "delta_train"):
        assert d[key]["ci"] == panel_ref["deltas"][key]["ci"]
        assert d[key]["n_valid_boot"] == panel_ref["deltas"][key][
            "n_valid_boot"]
    for arm, key in (("B", "B"), ("C", "C"), ("A_restricted", "A_restricted")):
        assert res["arms"][arm]["ci"] == panel_ref["arms"][key]["ci"]
    assert res["arms"]["A"]["ci"] == nested_ref["arm_full"]["ci"]
    assert "max image probability" in res["method"]["patient_score_rule"]
    assert res["method"]["pooling"] == "max"


def test_run_config_mean_pooling_and_workers_equivalence(tmp_path):
    X, rows = make_synthetic_dataset(n_pos=15, n_neg=15, dim=3, seed=5,
                                     signal=0.25)
    kw = dict(n_boot=20, seed=0, alpha=0.05, enforce_pins=False,
              expected_dim=3, max_iter=120)
    path_max = tmp_path / "max.npz"
    path_mean = tmp_path / "mean.npz"
    res_max = E.run_config(X, rows, backbone="sbb", salt="b3-fold",
                           pooling="max", workers=1,
                           private_scores_path=path_max, **kw)
    res_par = E.run_config(X, rows, backbone="sbb", salt="b3-fold",
                           pooling="max", workers=2, **kw)
    res_mean = E.run_config(X, rows, backbone="sbb", salt="b3-fold",
                            pooling="mean", workers=1,
                            private_scores_path=path_mean, **kw)
    for arm in ("A", "B", "C", "A_restricted"):
        assert res_max["arms"][arm]["auroc"] == \
            res_par["arms"][arm]["auroc"]
        assert res_max["arms"][arm]["ci"] == res_par["arms"][arm]["ci"]
        assert res_max["arms"][arm]["lambda_by_fold"] == \
            res_par["arms"][arm]["lambda_by_fold"]
    assert res_max["primary_delta_select"] == \
        res_par["primary_delta_select"]
    assert res_max["secondary_deltas"]["delta_images"] == \
        res_par["secondary_deltas"]["delta_images"]
    assert res_max["config_id"] == "sbb__b3-fold__max"
    assert res_mean["config_id"] == "sbb__b3-fold__mean"
    assert "mean image probability" in \
        res_mean["method"]["patient_score_rule"]
    assert res_max["method"]["patient_score_rule"] != \
        res_mean["method"]["patient_score_rule"]
    assert E.assert_aggregate_only(res_mean) == []
    # mean-pooled scores recomputed AUROC matches the reported arm AUROCs
    from sklearn.metrics import roc_auc_score
    with np.load(path_mean, allow_pickle=False) as z:
        labA = np.asarray(z["label"])
        scA = np.asarray(z["score_A"])
        labP = np.asarray(z["panel_label"])
        scAR = np.asarray(z["score_A_restricted"])
        scB = np.asarray(z["score_B"])
        scC = np.asarray(z["score_C"])
    assert abs(res_mean["arms"]["A"]["auroc"]
               - float(roc_auc_score(labA, scA))) < 1e-12
    assert abs(res_mean["arms"]["B"]["auroc"]
               - float(roc_auc_score(labP, scB))) < 1e-12
    assert abs(res_mean["arms"]["C"]["auroc"]
               - float(roc_auc_score(labP, scC))) < 1e-12
    assert abs(res_mean["arms"]["A_restricted"]["auroc"]
               - float(roc_auc_score(labP, scAR))) < 1e-12
    assert abs(res_mean["primary_delta_select"]["point"]
               - (float(roc_auc_score(labA, scA))
                  - float(roc_auc_score(labP, scAR)))) < 1e-12


def test_run_config_rejects_invalid_parameters():
    X, rows = make_synthetic_dataset(n_pos=10, n_neg=10, dim=3, seed=7)
    base = dict(enforce_pins=False, n_boot=5, workers=1, max_iter=100)
    cases = [
        (dict(pooling="median"), "pooling_invalid"),
        (dict(salt="ad-hoc"), "salt_not_allowed"),
        (dict(alpha=0.0), "alpha_invalid"),
        (dict(alpha=1.0), "alpha_invalid"),
        (dict(n_boot=0), "n_boot_invalid"),
    ]
    for extra, code in cases:
        kw = dict(base)
        kw.update(extra)
        try:
            E.run_config(X, rows, backbone="sbb", **kw)
            raise AssertionError("accepted invalid params: %s" % code)
        except E.EvalError as exc:
            assert exc.code == code, (code, exc.code)


def test_run_config_deadline_guard():
    X, rows = make_synthetic_dataset(n_pos=10, n_neg=10, dim=3, seed=8)
    try:
        E.run_config(X, rows, backbone="sbb", salt="b3-fold", pooling="max",
                     n_boot=5, workers=1, enforce_pins=False, expected_dim=3,
                     max_iter=100, deadline_ts=time.time() - 1.0)
        raise AssertionError("past deadline not stopped")
    except E.EvalError as exc:
        assert exc.code == "wall_clock_guard"


# --------------------------------------------------------------------------- #
# Aggregate-only guard and freeze gate
# --------------------------------------------------------------------------- #
def test_aggregate_only_guard():
    good = {
        "banner": E.BANNER, "arms": {"A": {"auroc": 0.8, "ci": [0.7, 0.9]}},
        "inner_scores": [0.5] * 11,
        "threshold_by_fold": [{"fold": 0, "threshold": 0.4}],
    }
    assert E.assert_aggregate_only(good) == []
    bad = {"arms": {"A": {"patient_id": "P1"}}}
    assert E.assert_aggregate_only(bad) != []
    bad2 = {"rows": [{"x": i} for i in range(150)]}
    assert E.assert_aggregate_only(bad2) != []
    bad3 = {"img_id": "i1"}
    assert E.assert_aggregate_only(bad3) != []
    bad4 = {"score_rows": []}
    assert E.assert_aggregate_only(bad4) != []


def test_freeze_gate_missing_wrong_ok(tmp_path):
    protocol = tmp_path / "PROTOCOL.md"
    protocol.write_text("# protocol\nsome text\n", encoding="utf-8")
    psha = hashlib.sha256(protocol.read_bytes()).hexdigest()
    freeze = tmp_path / "FREEZE.txt"
    # missing
    try:
        E.verify_freeze(freeze_path=freeze, protocol_path=protocol)
        raise AssertionError("missing FREEZE accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_missing"
    # wrong sha
    freeze.write_text("sha256: " + "0" * 64 + "\n", encoding="utf-8")
    try:
        E.verify_freeze(freeze_path=freeze, protocol_path=protocol)
        raise AssertionError("wrong FREEZE accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_sha256_mismatch"
    # no sha at all
    freeze.write_text("frozen tomorrow\n", encoding="utf-8")
    try:
        E.verify_freeze(freeze_path=freeze, protocol_path=protocol)
        raise AssertionError("hashless FREEZE accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_no_recorded_sha256"
    # two hashes, one wrong
    freeze.write_text("a " + psha + "\nb " + "f" * 64 + "\n",
                      encoding="utf-8")
    try:
        E.verify_freeze(freeze_path=freeze, protocol_path=protocol)
        raise AssertionError("mixed FREEZE accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_sha256_mismatch"
    # matching single
    freeze.write_text("frozen 2026-12-20\nprotocol_sha256=" + psha + "\n",
                      encoding="utf-8")
    info = E.verify_freeze(freeze_path=freeze, protocol_path=protocol)
    assert info["ok"] is True
    assert info["protocol_sha256"] == psha
    assert info["freeze_sha256"] == psha
    assert info["n_recorded_hashes"] == 1
    # several identical matching hashes allowed
    freeze.write_text(psha + "\n" + psha + "\n", encoding="utf-8")
    info2 = E.verify_freeze(freeze_path=freeze, protocol_path=protocol)
    assert info2["n_recorded_hashes"] == 2
    # protocol missing
    try:
        E.verify_freeze(freeze_path=freeze,
                        protocol_path=tmp_path / "NOPE.md")
        raise AssertionError("missing protocol accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_protocol_missing"


# --------------------------------------------------------------------------- #
# Fix (a): 90th-percentile threshold gives achieved specificity ~ 0.90
# --------------------------------------------------------------------------- #
def _independent_auroc(y, s):
    """Mann-Whitney AUROC with average ranks for ties (no sklearn)."""
    y = np.asarray(y).ravel()
    s = np.asarray(s, dtype=np.float64).ravel()
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    idx_sorted = order
    while i < len(idx_sorted):
        j = i
        while j + 1 < len(idx_sorted) and s[idx_sorted[j + 1]] == \
                s[idx_sorted[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[idx_sorted[k]] = avg
        i = j + 1
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    r_pos = float(np.sum(ranks[y == 1]))
    return (r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def test_independent_auroc_matches_sklearn_and_bruteforce():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = int(rng.integers(6, 30))
        y = rng.integers(0, 2, size=n)
        if len(set(y.tolist())) < 2:
            continue
        s = rng.integers(0, 5, size=n).astype(float)  # ties
        got = _independent_auroc(y, s)
        assert abs(got - E.auroc(y, s)) < 1e-12
        # brute force pairwise
        pos = s[y == 1]
        neg = s[y == 0]
        wins = np.array([[1.0 if p > q else 0.5 if p == q else 0.0
                          for q in neg] for p in pos])
        assert abs(got - float(wins.mean())) < 1e-12


def test_threshold_90th_percentile_achieved_specificity():
    # 100 negatives 0..99; 90th percentile threshold separates ~10% positive.
    neg_scores = np.arange(100, dtype=np.float64)
    thr = E.percentile_threshold(neg_scores, 0.90)
    assert thr == float(np.percentile(neg_scores, 90.0))
    spec = float(np.mean(neg_scores < thr))
    assert abs(spec - 0.90) <= 0.02, spec
    # old (wrong) rule would use the 10th percentile and fail this test
    old_thr = float(np.percentile(neg_scores, 10.0))
    old_spec = float(np.mean(neg_scores < old_thr))
    assert abs(old_spec - 0.90) > 0.5
    # end-to-end: thresholds set on a clean negative set give ~0.90 in op point
    pids = ["T%03d" % i for i in range(200)]
    labels = np.array([1, 0] * 100)
    scores = np.concatenate([np.linspace(0.9, 1.0, 100),
                             np.arange(100) / 100.0])
    threshold = E.percentile_threshold(scores[labels == 0], 0.90)
    th_by_fold = {f: threshold for f in range(5)}
    op = E.evaluate_operating_point(labels, scores, pids, th_by_fold,
                                    "b3-fold")
    assert abs(op["achieved_specificity"] - 0.90) <= 0.03


# --------------------------------------------------------------------------- #
# Fix (b): protocol bootstrap determinism, spec reproduction, drop rule
# --------------------------------------------------------------------------- #
def _protocol_fixture(n_boot):
    salts = list(E.PROTOCOL_BOOT_SALTS)
    full_pids = ["P%02d" % i for i in range(6)]
    panel_pids = full_pids[:3]
    label_full = np.array([1, 0, 1, 0, 1, 0], dtype=np.int64)
    label_panel = np.array([1, 0, 1], dtype=np.int64)
    rng = np.random.default_rng(999)
    per_partition = {}
    for k, s in enumerate(salts):
        sc_full = rng.uniform(size=6) + 0.01 * k
        per_partition[s] = {
            "pids_full": list(full_pids),
            "labels_full": label_full.tolist(),
            "scores_full": sc_full,
            "pids_panel": list(panel_pids),
            "labels_panel": label_panel.tolist(),
            "scores_ar": np.asarray(sc_full[:3], dtype=np.float64),
            "scores_b": rng.uniform(size=3),
            "scores_c": rng.uniform(size=3),
        }
    return per_partition, salts, full_pids, panel_pids, label_full, \
        label_panel, n_boot


def test_protocol_bootstrap_determinism_and_spec_reproduction():
    per_partition, salts, full_pids, panel_pids, label_full, label_panel, \
        n_boot = _protocol_fixture(300)
    seed = E.PROTOCOL_BOOT_SEED
    alpha = 0.05
    got = E.protocol_bootstrap(per_partition, backbone="bb", pooling="max",
                               n_boot=n_boot, seed=seed, alpha=alpha,
                               enforce_counts=False)
    got2 = E.protocol_bootstrap(per_partition, backbone="bb", pooling="max",
                                n_boot=n_boot, seed=seed, alpha=alpha,
                                enforce_counts=False)
    assert got == got2  # deterministic bit-for-bit
    assert got["n_draws"] == n_boot and got["seed"] == seed
    assert got["partition_salts"] == salts
    # spec reproduction with the documented draw rule (E.auroc tie rule)
    idx_of = {p: i for i, p in enumerate(full_pids)}
    full_to_panel = np.full(6, -1, dtype=np.int64)
    for j, p in enumerate(panel_pids):
        full_to_panel[idx_of[p]] = j
    auroc_fn = E.auroc
    point = {e: 0.0 for e in ("delta_select", "delta_images", "delta_train")}
    per_pt = {e: {} for e in ("delta_select", "delta_images",
                              "delta_train")}
    for s in salts:
        aa = auroc_fn(label_full, per_partition[s]["scores_full"])
        aar = auroc_fn(label_panel, per_partition[s]["scores_ar"])
        ab = auroc_fn(label_panel, per_partition[s]["scores_b"])
        ac = auroc_fn(label_panel, per_partition[s]["scores_c"])
        per_pt["delta_select"][s] = aa - aar
        per_pt["delta_images"][s] = aar - ab
        per_pt["delta_train"][s] = ab - ac
    for e in point:
        point[e] = float(np.mean([per_pt[e][s] for s in salts]))
    rng = np.random.default_rng(seed)
    vals = {e: [] for e in point}
    dropped = {e: 0 for e in point}
    for _ in range(n_boot):
        idx = rng.integers(0, 6, size=6)
        yf = label_full[idx]
        full_ok = bool(yf.min() != yf.max())
        sel = idx[full_to_panel[idx] >= 0]
        pidx = full_to_panel[sel]
        yp = label_panel[pidx]
        rest_ok = bool(yp.size > 0 and yp.min() != yp.max())
        dsel, dimg, dtrn = [], [], []
        for s in salts:
            if rest_ok:
                aar = auroc_fn(yp, per_partition[s]["scores_ar"][pidx])
                ab = auroc_fn(yp, per_partition[s]["scores_b"][pidx])
                ac = auroc_fn(yp, per_partition[s]["scores_c"][pidx])
                dimg.append(aar - ab)
                dtrn.append(ab - ac)
                if full_ok:
                    aa = auroc_fn(yf, per_partition[s]["scores_full"][idx])
                    dsel.append(aa - aar)
        if rest_ok:
            vals["delta_images"].append(float(np.mean(dimg)))
            vals["delta_train"].append(float(np.mean(dtrn)))
        else:
            dropped["delta_images"] += 1
            dropped["delta_train"] += 1
        if full_ok and rest_ok:
            vals["delta_select"].append(float(np.mean(dsel)))
        else:
            dropped["delta_select"] += 1
    assert sum(dropped.values()) > 0  # small cohort exercises the drop rule
    for e in point:
        assert got["estimands"][e]["point"] == point[e]
        assert got["estimands"][e]["n_used"] == len(vals[e])
        assert got["estimands"][e]["n_dropped"] == dropped[e]
        for s in salts:
            assert got["estimands"][e]["per_partition_point"][s] == \
                per_pt[e][s]
        if vals[e]:
            assert got["estimands"][e]["ci"] == [
                float(np.percentile(vals[e], 2.5)),
                float(np.percentile(vals[e], 97.5))]
    # a non-p0-split partition is refused
    bad = dict(per_partition)
    bad["b3-fold"] = bad[E.PROTOCOL_BOOT_SALTS[0]]
    try:
        E.protocol_bootstrap(bad, n_boot=5, enforce_counts=False)
        raise AssertionError("b3-fold partition accepted")
    except E.EvalError as exc:
        assert exc.code == "protocol_bootstrap_partitions"


# --------------------------------------------------------------------------- #
# Fix (c): mechanism identity and tamper
# --------------------------------------------------------------------------- #
def test_mechanism_identity_and_tamper():
    pids = ["A0", "A1", "A2", "A3", "A4", "A5"]
    labels = np.array([1, 1, 1, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.2])
    retained = {"A0", "A1", "A2", "A3"}  # A3 retained neg; A4/A5 removed
    neg_diag = {"A3": "ACK", "A4": "ACK", "A5": "NEV"}
    mech = E.mechanism_analysis(pids, labels, scores, retained, neg_diag)
    assert mech["identity_applicable"] is True
    assert mech["n_positives"] == 3 and mech["n_removed_negatives"] == 2
    assert mech["n_retained_negatives"] == 1
    assert mech["identity_residual"] is not None
    assert mech["identity_residual"] <= 1e-9
    assert abs(mech["auc_pos_vs_retained_neg"]
               - E.auroc([1, 0], [0.9, 0.4])) < 1e-12
    # by diagnosis: ACK retained 1 removed 1; NEV removed 1; SEK absent null
    assert mech["by_negative_diagnosis"]["ACK"]["n_retained"] == 1
    assert mech["by_negative_diagnosis"]["ACK"]["n_removed"] == 1
    assert mech["by_negative_diagnosis"]["NEV"]["n_removed"] == 1
    assert mech["by_negative_diagnosis"]["SEK"]["n_retained"] == 0
    assert mech["by_negative_diagnosis"]["SEK"]["auc_pos_vs_retained"] is None
    # identity assertion passes for the true delta
    true_delta = mech["delta_select_from_A_scores"]
    ident = E.assert_mechanism_identity(
        true_delta, mech["auc_pos_vs_removed_neg"],
        mech["auc_pos_vs_retained_neg"], mech["n_removed_negatives"],
        mech["n_total_negatives"])
    assert ident["applicable"] is True and ident["residual"] <= 1e-9
    # tampered delta raises
    try:
        E.assert_mechanism_identity(
            true_delta + 1e-6, mech["auc_pos_vs_removed_neg"],
            mech["auc_pos_vs_retained_neg"], mech["n_removed_negatives"],
            mech["n_total_negatives"])
        raise AssertionError("tampered identity accepted")
    except E.EvalError as exc:
        assert exc.code == "mechanism_identity_violation"


# --------------------------------------------------------------------------- #
# Fix (d): label-free score file schema, row counts, precision, no labels
# --------------------------------------------------------------------------- #
def test_score_file_schema_and_no_labels(tmp_path):
    import gzip
    X, rows = make_synthetic_dataset(n_pos=12, n_neg=12, dim=4, seed=11,
                                     signal=0.3)
    score_path = tmp_path / "scores" / "synthbb__b3-fold__max.csv.gz"
    E.run_config(
        X, rows, backbone="synthbb", salt="b3-fold", pooling="max",
        n_boot=5, seed=0, alpha=0.05, workers=1, enforce_pins=False,
        expected_dim=4, score_path=score_path, max_iter=120)
    assert score_path.is_file()
    with open(score_path, "rb") as fh:
        assert fh.read(2) == b"\x1f\x8b"  # gzip magic
    parsed = E.read_scores_csv_gz(score_path)
    assert tuple(parsed["header"]) == E.SCORE_COLUMNS
    assert "label" not in parsed["header"]
    assert "diagnostic" not in parsed["header"]
    prep = E.prepare_dataset(X, rows, salt="b3-fold", expected_dim=4,
                             enforce_pins=False)
    sm = prep["summary"]
    arms = parsed["arms"]
    assert len(arms["A"][0]) == sm["n_patients"]
    for arm in ("A_restricted", "B", "C"):
        assert len(arms[arm][0]) == sm["n_biopsied_patients"]
    assert parsed["partitions"] == ["b3-fold"]
    assert parsed["poolings"] == ["max"]
    assert parsed["backbones"] == ["synthbb"]
    assert parsed["n_rows"] == sm["n_patients"] + 3 * sm["n_biopsied_patients"]
    info = E.verify_score_file(
        score_path,
        expected_counts={"A": sm["n_patients"],
                         "A_restricted": sm["n_biopsied_patients"],
                         "B": sm["n_biopsied_patients"],
                         "C": sm["n_biopsied_patients"]},
        expected_backbone="synthbb", expected_pooling="max",
        expected_salt="b3-fold")
    assert info["ok"] is True
    # wrong expected count is refused
    try:
        E.verify_score_file(score_path, expected_counts={"A": 1})
        raise AssertionError("bad count accepted")
    except E.EvalError as exc:
        assert exc.code == "score_file_verify_failed"


# --------------------------------------------------------------------------- #
# Fix (b): per_config_bootstrap=False skips the superseded per-config bootstrap
# --------------------------------------------------------------------------- #
def test_run_config_per_config_bootstrap_off_skips_and_tags():
    X, rows = make_synthetic_dataset(n_pos=12, n_neg=12, dim=3, seed=13,
                                     signal=0.3)
    res = E.run_config(
        X, rows, backbone="sbb", salt="b3-fold", pooling="max", n_boot=20,
        per_config_bootstrap=False, seed=0, alpha=0.05, workers=1,
        enforce_pins=False, expected_dim=3, max_iter=120)
    assert res["status"] == "OK"
    assert res["per_config_bootstrap"] is False
    assert res["primary_delta_select"]["ci"] is None
    assert res["primary_delta_select"]["n_valid_boot"] == 0
    assert res["primary_delta_select"]["superseded_not_protocol_ci"] is True
    assert res["secondary_deltas"]["delta_images"][
        "superseded_not_protocol_ci"] is True
    assert res["n_valid_boot"] == 0 and res["n_valid_boot_panel"] == 0
    assert E.assert_aggregate_only(res) == []


# --------------------------------------------------------------------------- #
# Fix (c) end-to-end: identity holds when every positive is retained
# --------------------------------------------------------------------------- #
def make_identity_dataset(n_pos=15, n_neg=15, dim=4, seed=21, signal=0.3):
    rng = np.random.default_rng(seed)
    rows = []
    feats = []
    for pi in range(n_pos + n_neg):
        pid = "ID%04d" % pi
        positive = pi < n_pos
        if positive:
            biopsied = 1
            diag = "BCC"
        else:
            biopsied = 1 if (pi % 2 == 0) else 0
            diag = "ACK"
        n_img = 1 + (pi % 2)
        for j in range(n_img):
            rows.append({"patient_id": pid, "img_id": "%s_%d" % (pid, j),
                         "diagnostic": diag, "label": int(positive),
                         "biopsied": int(biopsied)})
            feats.append(rng.normal(size=dim)
                         + (signal if positive else -signal))
    return np.asarray(feats, dtype=np.float64), rows


def test_run_config_mechanism_identity_when_all_positives_retained():
    X, rows = make_identity_dataset(n_pos=15, n_neg=15, dim=4, seed=21)
    res = E.run_config(
        X, rows, backbone="idbb", salt="b3-fold", pooling="max", n_boot=5,
        seed=0, alpha=0.05, workers=1, enforce_pins=False, expected_dim=4,
        max_iter=150)
    mech = res["mechanism"]
    assert mech["identity_applicable"] is True
    assert mech["identity_residual"] is not None
    assert mech["identity_residual"] <= 1e-9
    assert mech["n_positives"] == 15
    assert abs(res["primary_delta_select"]["point"]
               - mech["delta_select_estimate"]) <= 1e-9

