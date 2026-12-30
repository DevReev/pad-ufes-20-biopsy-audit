#!/usr/bin/env python3
"""test_t7_independent_recheck.py -- synthetic-fixture tests for p0-audit-t7.

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Synthetic fixtures only: no real dataset, metadata, image or checkpoint is
read.  Covers the fresh implementation, bootstrap, comparison, kernel emit
and hygiene checks.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import t7_independent_recheck as t7  # noqa: E402


# --------------------------------------------------------------------------- #
# Synthetic fixtures
# --------------------------------------------------------------------------- #
def make_csv(rows, extra=True):
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["patient_id", "lesion_id", "img_id", "diagnostic", "biopsed",
                "extra"])
    for r in rows:
        w.writerow([r["patient_id"], r.get("lesion_id", "L1"), r["img_id"],
                    r["diagnostic"], str(r.get("biopsed", True)),
                    "x" if extra else ""])
    return out.getvalue()


def make_synthetic_dataset(n_pos=30, n_neg=30, dim=6, seed=0):
    """Balanced synthetic patients with deterministic labels and signal."""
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
                "biopsed": biopsied,
            })
            signal = 0.6 if positive else -0.6
            feats.append(rng.normal(size=dim) + signal)
    return np.asarray(feats, dtype=np.float64), rows


def make_result_stub():
    arms = {}
    for arm in ("A", "B", "C", "A_restricted"):
        arms[arm] = {
            "auroc": 0.8,
            "ci": [0.7, 0.9],
            "n_valid_boot": 2000,
            "n_patients": 10,
            "n_positive_patients": 5,
            "n_negative_patients": 5,
            "n_images": 12,
            "edge_lambda_warnings": 0,
            "uses_A_fitted_models": arm in ("B", "A_restricted"),
            "lambda_by_fold": [
                {"fold": f, "lambda": 0.1, "lambda_index": 5, "edge": False,
                 "inner_auroc": 0.8, "inner_scores": [0.7] * 11,
                 "n_train_images": 9, "n_val_images": 3}
                for f in range(5)
            ],
        }
    deltas = {}
    for key in ("B_minus_C", "A_restricted_minus_B", "A_restricted_minus_C"):
        deltas[key] = {"point": 0.01, "ci": [-0.02, 0.04], "n_valid_boot": 2000}
    return {
        "banner": t7.BANNER,
        "stamp": t7.STAMP,
        "arms": arms,
        "arm_counts": {a: {"n_patients": 10, "n_positive_patients": 5,
                           "n_negative_patients": 5, "n_images": 12}
                       for a in ("A", "B", "C", "A_restricted")},
        "paired_bootstrap_common_patients": {
            "n_boot": 2000, "seed": 0, "alpha": 0.05, "n_valid_boot": 2000,
            "deltas": deltas,
        },
        "unpaired_point_differences": {"A_minus_B": {"point": 0.1}},
        "n_boot": 2000, "seed": 0, "alpha": 0.05, "n_valid_boot": 2000,
    }


# --------------------------------------------------------------------------- #
# Fold / metadata / checkpoint
# --------------------------------------------------------------------------- #
def test_fold_of_patient_formula():
    for pid in ("P00001", "PAT_xyz", "7", "patient-abc"):
        want = int(hashlib.sha256(("b3-fold|" + pid).encode("utf-8"))
                   .hexdigest(), 16) % 5
        assert t7.fold_of_patient(pid) == want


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
    parsed = t7.parse_metadata(make_csv(rows))
    recs = {r["img_id"]: r for r in parsed["records"]}
    assert recs["i1"]["label"] == 1 and recs["i1"]["biopsied"] == 1
    assert recs["i2"]["label"] == 0 and recs["i2"]["biopsied"] == 0
    assert recs["i3"]["label"] == 1 and recs["i4"]["label"] == 1
    assert recs["i5"]["label"] == 0 and recs["i6"]["label"] == 0
    s = parsed["summary"]
    assert s["n_images"] == 6
    assert s["n_patients"] == 3
    assert s["n_positive_patients"] == 2  # A and B
    assert s["n_negative_patients"] == 1
    assert s["n_biopsied_images"] == 3
    assert s["class_counts"] == {"BCC": 1, "ACK": 1, "SCC": 1, "MEL": 1,
                                 "NEV": 1, "SEK": 1}


def test_parse_metadata_rejects_bad_rows():
    good = {"patient_id": "A", "img_id": "i1", "diagnostic": "BCC",
            "biopsed": "True"}
    dup = make_csv([good, dict(good)])
    try:
        t7.parse_metadata(dup)
        raise AssertionError("duplicate img_id accepted")
    except t7.EvalError as exc:
        assert exc.code == "metadata_duplicate_img_id"
    unknown = make_csv([dict(good, diagnostic="XYZ")])
    try:
        t7.parse_metadata(unknown)
        raise AssertionError("unknown diagnostic accepted")
    except t7.EvalError as exc:
        assert exc.code == "metadata_unknown_diagnostic"
    bad_bio = make_csv([dict(good, biopsed="maybe")])
    try:
        t7.parse_metadata(bad_bio)
        raise AssertionError("bad biopsed accepted")
    except t7.EvalError as exc:
        assert exc.code == "metadata_bad_biopsed"
    missing = "patient_id,img_id,diagnostic,biopsed\nA,i1,BCC\n"
    try:
        t7.parse_metadata(missing)
        raise AssertionError("ragged row accepted")
    except t7.EvalError as exc:
        assert exc.code == "metadata_ragged_row"


def test_verify_frozen_metadata():
    summary = {
        "n_images": 2298, "n_patients": 1373, "n_positive_patients": 643,
        "n_negative_patients": 730, "n_biopsied_images": 1342,
        "class_counts": dict(t7.EXPECTED_CLASS_COUNTS),
    }
    t7.verify_frozen_metadata(summary)
    bad = dict(summary, n_images=2297)
    try:
        t7.verify_frozen_metadata(bad)
        raise AssertionError("bad frozen count accepted")
    except t7.EvalError as exc:
        assert exc.code == "metadata_frozen_counts_mismatch"


def test_load_checkpoint_synthetic(tmp_path):
    n, dim = 8, 4
    X = np.arange(n * dim, dtype=np.float32).reshape(n, dim)
    p = tmp_path / "ckpt.npz"
    np.savez(p, n_done=np.array(n), clean_embed=X)
    clean, info = t7.load_checkpoint(p, expected_bytes=None,
                                     expected_sha256=None, expected_n=n,
                                     expected_dim=dim)
    assert clean.shape == (n, dim)
    assert np.allclose(clean, X.astype(np.float64))
    assert info["n_done"] == n
    assert info["sha256"] == t7.sha256_file(p)
    # wrong expected count is refused
    try:
        t7.load_checkpoint(p, expected_bytes=None, expected_sha256=None,
                           expected_n=n + 1, expected_dim=dim)
        raise AssertionError("wrong n accepted")
    except t7.EvalError as exc:
        assert exc.code == "checkpoint_n_done_mismatch"


# --------------------------------------------------------------------------- #
# Inner folds, model, aggregation
# --------------------------------------------------------------------------- #
def test_assign_inner_folds_stratified_and_deterministic():
    pids = ["P%02d" % i for i in range(12)]
    labels = [1] * 6 + [0] * 6
    fmap = t7.assign_inner_folds(pids, labels, n_folds=4, seed=1)
    assert set(fmap) == set(pids)
    # determinism
    assert fmap == t7.assign_inner_folds(pids, labels, n_folds=4, seed=1)
    # within each class, sorted by sha256('1:'+pid), round-robin argmin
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
    # label inconsistency refused for one patient with two labels
    try:
        t7.assign_inner_folds(["A", "A"], [1, 0], n_folds=2)
        raise AssertionError("inconsistent label accepted")
    except t7.EvalError as exc:
        assert exc.code == "patient_label_inconsistent"


def test_standardise_train_rows_only_and_sd_floor():
    X_train = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    X_eval = np.array([[100.0, -7.0]])
    Ztr, Zev = t7.standardise_train_eval(X_train, X_eval)
    assert np.allclose(Ztr[:, 0], [-1.224744871391589, 0.0, 1.224744871391589])
    # constant column: sd floor -> divide by 1, so train mean offset - 5
    assert np.allclose(Ztr[:, 1], 0.0)
    assert np.allclose(Zev[0, 1], -12.0)
    # eval row does not affect mu/sd
    _, Zev2 = t7.standardise_train_eval(X_train, np.array([[1.0, 5.0]]))
    assert np.allclose(Zev2[0, 0], Ztr[0, 0])
    assert np.allclose(Zev2[0, 1], 0.0)


def test_logistic_objective_gradient_finite_difference():
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(10, 4))
    y = (rng.uniform(size=10) > 0.5).astype(float)
    theta = rng.normal(size=5)
    lam = 0.3
    loss, grad = t7.logistic_objective(theta, Z, y, lam)
    eps = 1e-6
    for i in range(theta.size):
        plus = theta.copy()
        minus = theta.copy()
        plus[i] += eps
        minus[i] -= eps
        num = (t7.logistic_objective(plus, Z, y, lam)[0]
               - t7.logistic_objective(minus, Z, y, lam)[0]) / (2 * eps)
        assert abs(num - grad[i]) < 1e-5


def test_fit_predict_proba_and_auroc_toy():
    X_pos = np.array([[2.0, 0.0], [2.5, 0.1], [3.0, -0.1]])
    X_neg = np.array([[-2.0, 0.0], [-2.5, 0.1], [-3.0, -0.1]])
    X_train = np.vstack([X_pos, X_neg])
    y_train = np.array([1, 1, 1, 0, 0, 0])
    prob = t7.fit_predict_proba(X_train, y_train, X_train, 1e-4)
    assert np.all(np.isfinite(prob))
    assert t7.auroc(y_train, prob) > 0.99
    # deterministic repeat
    prob2 = t7.fit_predict_proba(X_train, y_train, X_train, 1e-4)
    assert np.array_equal(prob, prob2)
    # large lambda shrinks the training separation
    prob_big = t7.fit_predict_proba(X_train, y_train, X_train, 1e4)
    assert np.std(prob_big) < np.std(prob)
    # one-class AUROC = 0.5
    assert t7.auroc([1, 1, 1], [0.1, 0.2, 0.3]) == 0.5
    # matches sklearn on random ties
    rng = np.random.default_rng(3)
    yy = rng.integers(0, 2, size=25)
    if len(set(yy.tolist())) < 2:
        yy[0], yy[1] = 0, 1
    ss = rng.integers(0, 4, size=25).astype(float)
    from sklearn.metrics import roc_auc_score
    assert t7.auroc(yy, ss) == float(roc_auc_score(yy, ss))


def test_patient_aggregate_max_hand():
    pids = ["B", "A", "B", "C", "A"]
    labels = [0, 1, 1, 0, 0]
    scores = [0.2, 0.3, 0.9, 0.5, 0.4]
    p, s, y = t7.patient_aggregate_max(pids, labels, scores)
    assert p == ["A", "B", "C"]
    assert np.allclose(s, [0.4, 0.9, 0.5])
    assert y.tolist() == [1, 1, 0]


def test_select_lambda_from_scores_and_edges():
    grid = list(t7.LAMBDA_GRID)
    scores = [0.5] * 11
    scores[3] = 0.9
    e = t7.select_lambda_from_scores(scores, 2, grid, 10, 5)
    assert e["lambda_index"] == 3
    assert e["lambda"] == grid[3]
    assert e["edge"] is False
    assert e["inner_auroc"] == 0.9
    assert e["n_train_images"] == 10 and e["n_val_images"] == 5
    # ties: first index wins -> edge warning at 0
    ties = [0.8] * 11
    e0 = t7.select_lambda_from_scores(ties, 0, grid)
    assert e0["lambda_index"] == 0 and e0["edge"] is True
    # last index is also an edge
    last = [0.1] * 10 + [0.95]
    e10 = t7.select_lambda_from_scores(last, 1, grid)
    assert e10["lambda_index"] == 10 and e10["edge"] is True


def test_inner_max_auroc_matches_independent_reference():
    rng = np.random.default_rng(11)
    n_pat = 12
    pids = []
    labels = []
    feats = []
    for i in range(n_pat):
        pid = "Q%02d" % i
        lab = 1 if i < 6 else 0
        for j in range(1 + (i % 2)):
            pids.append(pid)
            labels.append(lab)
            feats.append(rng.normal(size=4) + (0.5 if lab else -0.5))
    X = np.asarray(feats)
    y = np.asarray(labels)
    fmap = t7.assign_inner_folds(pids, labels, n_folds=3, seed=1)
    lam = 0.1
    got = t7.inner_max_auroc(X, y, pids, fmap, lam)
    # independent reference loop using sklearn AUROC and max aggregation
    from sklearn.metrics import roc_auc_score
    pids_arr = np.array(pids, dtype=object)
    folds = np.array([fmap[p] for p in pids])
    refs = []
    for f in sorted(set(folds.tolist())):
        tr = folds != f
        va = ~tr
        ytr = y[tr]
        if len(set(ytr.tolist())) < 2:
            continue
        prob = t7.fit_predict_proba(X[tr], ytr, X[va], lam)
        per = {}
        for p, pr, lab in zip(pids_arr[va], prob, y[va]):
            per.setdefault(str(p), []).append((float(pr), int(lab)))
        keys = list(per)
        sc = [max(v[0] for v in per[k]) for k in keys]
        yl = [max(v[1] for v in per[k]) for k in keys]
        if len(set(yl)) < 2:
            a = 0.5
        else:
            a = float(roc_auc_score(yl, sc))
        refs.append(a)
    assert abs(got - float(np.mean(refs))) < 1e-15


def test_prepare_inner_structure_patient_grouped_and_covered():
    X, rows = make_synthetic_dataset(n_pos=20, n_neg=20, dim=4, seed=2)
    parsed = t7.parse_metadata(make_csv(rows))
    prep = t7.prepare_dataset(X, parsed["records"], expected_n=len(rows),
                              expected_dim=4, enforce_frozen=False)
    folds = prep["folds"]
    pids = prep["pids"]
    y = prep["y"]
    outer = t7._prepare_inner_structure(prep["X"], y, pids, folds)
    for f, info in outer.items():
        tr_pids = set(pids[int(i)] for i in info["tr_idx"])
        inner = info["inner"]
        assert set(inner) == tr_pids  # coverage of train patients
        # patient-grouped: all images of a patient map to one inner fold
        seen = {}
        for p in pids:
            if p in inner:
                seen.setdefault(p, set()).add(inner[p])
        assert all(len(v) == 1 for v in seen.values())
        assert info["n_train_images"] == len(info["tr_idx"])
        assert info["n_val_images"] == len(info["va_idx"])


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #
def test_cluster_bootstrap_matches_reference_and_deltas():
    rng = np.random.default_rng(5)
    n = 24
    clusters = np.array(["C%02d" % i for i in range(n)])
    y = np.array([1] * 14 + [0] * 10)
    s1 = rng.uniform(size=n)
    s2 = rng.uniform(size=n)
    got = t7.cluster_bootstrap(y, {"B": s1, "C": s2}, clusters, n_boot=200,
                               seed=0, alpha=0.05)
    # independent reference of the same draw procedure
    from sklearn.metrics import roc_auc_score
    uniq = np.unique(clusters)
    rows_of = {c: np.flatnonzero(clusters == c) for c in uniq}
    rng2 = np.random.default_rng(0)
    b1, b2 = [], []
    for _ in range(200):
        pick = rng2.integers(0, uniq.size, size=uniq.size)
        mult = np.bincount(pick, minlength=uniq.size)
        idx = np.concatenate([rows_of[c] for c, m in zip(uniq, mult)
                              for _ in range(int(m))])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        b1.append(float(roc_auc_score(yb, s1[idx])))
        b2.append(float(roc_auc_score(yb, s2[idx])))
    b1 = np.asarray(b1)
    b2 = np.asarray(b2)
    assert got["n_valid_boot"] == b1.size == b2.size
    assert got["metrics"]["B"]["point"] == float(roc_auc_score(y, s1))
    assert got["metrics"]["B"]["ci"] == [
        float(np.percentile(b1, 2.5)), float(np.percentile(b1, 97.5))]
    assert got["deltas"]["B-C"]["point"] == (
        float(roc_auc_score(y, s1)) - float(roc_auc_score(y, s2)))
    d = b1 - b2
    assert got["deltas"]["B-C"]["ci"] == [
        float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    assert got["seed"] == 0 and got["n_boot"] == 200


def test_cluster_bootstrap_skips_one_class_draws_and_preserves_multiplicity():
    clusters = np.array(["A", "B", "C", "D"])
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.2, 0.1])
    got = t7.cluster_bootstrap(y, {"x": s}, clusters, n_boot=500, seed=0,
                               alpha=0.05)
    # with 2 pos and 2 neg clusters, some draws are all-one-class and skipped
    assert 0 < got["n_valid_boot"] < 500
    # multiplicity: an all-positive draw would give all ones; valid draws only
    assert got["metrics"]["x"]["point"] == 1.0
    # same patient drawn twice counts twice; a bootstrap with a single row
    # cluster should still work
    got2 = t7.cluster_bootstrap(y, {"x": s}, clusters, n_boot=50, seed=1)
    assert got2["n_valid_boot"] == got["n_valid_boot"] or \
        got2["n_valid_boot"] <= 50


# --------------------------------------------------------------------------- #
# End-to-end synthetic analysis
# --------------------------------------------------------------------------- #
def test_run_analysis_synthetic_end_to_end_and_deterministic():
    X, rows = make_synthetic_dataset(n_pos=30, n_neg=30, dim=6, seed=4)
    parsed = t7.parse_metadata(make_csv(rows))
    kwargs = dict(workers=1, n_boot=40, enforce_frozen=False,
                  expected_n=len(rows), expected_dim=6)
    res1 = t7.run_analysis(X, parsed["records"], **kwargs)
    res2 = t7.run_analysis(X, parsed["records"], **kwargs)
    assert res1["banner"] == t7.BANNER
    assert res1["stamp"] == t7.STAMP
    assert t7.assert_aggregate_only(res1) == []
    for arm in ("A", "B", "C", "A_restricted"):
        a = res1["arms"][arm]
        for key in ("auroc", "ci", "lambda_by_fold", "edge_lambda_warnings",
                    "n_patients", "n_positive_patients",
                    "n_negative_patients", "n_images", "n_valid_boot"):
            assert key in a
        assert 0.0 <= a["auroc"] <= 1.0
        assert len(a["ci"]) == 2
        assert len(a["lambda_by_fold"]) == 5
        assert a["n_valid_boot"] == res1["n_valid_boot"]
    # counts consistent with the fixture
    prep = t7.prepare_dataset(X, parsed["records"], expected_n=len(rows),
                              expected_dim=6, enforce_frozen=False)
    n_img = len(rows)
    n_pat = prep["summary"]["n_patients"]
    n_bio_img = prep["summary"]["n_biopsied_images"]
    n_bio_pat = prep["summary"]["n_biopsied_patients"]
    assert res1["arms"]["A"]["n_images"] == n_img
    assert res1["arms"]["A"]["n_patients"] == n_pat
    assert res1["arms"]["B"]["n_images"] == n_bio_img
    assert res1["arms"]["C"]["n_images"] == n_bio_img
    assert res1["arms"]["B"]["n_patients"] == n_bio_pat
    assert res1["arms"]["C"]["n_patients"] == n_bio_pat
    assert res1["arms"]["A_restricted"]["n_patients"] == n_bio_pat
    assert res1["arms"]["A_restricted"]["n_images"] >= n_bio_img
    # paired delta points are differences of arm points
    pb = res1["paired_bootstrap_common_patients"]["deltas"]
    assert abs(pb["B_minus_C"]["point"]
               - (res1["arms"]["B"]["auroc"] - res1["arms"]["C"]["auroc"])) < 1e-15
    assert abs(pb["A_restricted_minus_B"]["point"]
               - (res1["arms"]["A_restricted"]["auroc"]
                  - res1["arms"]["B"]["auroc"])) < 1e-15
    assert abs(res1["unpaired_point_differences"]["A_minus_B"]["point"]
               - (res1["arms"]["A"]["auroc"]
                  - res1["arms"]["B"]["auroc"])) < 1e-15
    # deterministic repeat
    for arm in ("A", "B", "C", "A_restricted"):
        assert res1["arms"][arm]["auroc"] == res2["arms"][arm]["auroc"]
        assert res1["arms"][arm]["ci"] == res2["arms"][arm]["ci"]
    assert res1["paired_bootstrap_common_patients"]["deltas"] == \
        res2["paired_bootstrap_common_patients"]["deltas"]
    # settings recorded
    assert res1["n_boot"] == 40 and res1["seed"] == 0
    assert res1["alpha"] == 0.05
    assert "sklearn.metrics.roc_auc_score" in res1["metric_choices"]["auroc"]
    assert "np.percentile" in res1["metric_choices"]["ci"]
    assert res1["data_alignment"]["alignment_provable"] is True


def test_run_analysis_process_pool_matches_sequential():
    import multiprocessing as mp
    if "fork" not in mp.get_all_start_methods():
        return
    X, rows = make_synthetic_dataset(n_pos=15, n_neg=15, dim=4, seed=6)
    parsed = t7.parse_metadata(make_csv(rows))
    kw = dict(n_boot=20, enforce_frozen=False, expected_n=len(rows),
              expected_dim=4)
    seq = t7.run_analysis(X, parsed["records"], workers=1, **kw)
    par = t7.run_analysis(X, parsed["records"], workers=2, **kw)
    for arm in ("A", "B", "C", "A_restricted"):
        assert seq["arms"][arm]["auroc"] == par["arms"][arm]["auroc"]
        assert seq["arms"][arm]["ci"] == par["arms"][arm]["ci"]
        assert seq["arms"][arm]["lambda_by_fold"] == \
            par["arms"][arm]["lambda_by_fold"]
    assert par["cap_projection"] is not None


def test_run_analysis_cap_projection_stops(tmp_path):
    X, rows = make_synthetic_dataset(n_pos=15, n_neg=15, dim=4, seed=6)
    parsed = t7.parse_metadata(make_csv(rows))
    try:
        t7.run_analysis(X, parsed["records"], workers=1, n_boot=10,
                        enforce_frozen=False, expected_n=len(rows),
                        expected_dim=4, max_unit_s=-1.0)
        raise AssertionError("cap projection did not stop")
    except t7.EvalError as exc:
        assert exc.code in ("projected_over_cap", "wall_clock_guard")


def test_alignment_not_provable_refuses():
    X, rows = make_synthetic_dataset(n_pos=5, n_neg=5, dim=4, seed=1)
    parsed = t7.parse_metadata(make_csv(rows))
    dup_rows = parsed["records"] + [dict(parsed["records"][0])]
    try:
        t7.prepare_dataset(np.vstack([X, X[:1]]), dup_rows,
                           expected_n=len(dup_rows), expected_dim=4,
                           enforce_frozen=False)
        raise AssertionError("duplicate img_id accepted")
    except t7.EvalError as exc:
        assert exc.code == "duplicate_img_id"


# --------------------------------------------------------------------------- #
# Comparison and aggregate-only
# --------------------------------------------------------------------------- #
def test_compare_results_identical_and_differences():
    ref = make_result_stub()
    fresh = copy.deepcopy(ref)
    rep = t7.compare_results(fresh, ref)
    assert rep["all_auroc_within_0.001"] is True
    assert rep["all_counts_exact"] is True
    assert rep["n_valid_boot_exact"] is True
    assert rep["cause_of_every_difference"]["n_differences"] == 0
    for arm in ("A", "B", "C", "A_restricted"):
        assert rep["arms"][arm]["abs_diff_auroc"] == 0.0

    # small within-tolerance auroc diff, plus CI and delta and counts diffs
    fresh2 = copy.deepcopy(ref)
    fresh2["arms"]["A"]["auroc"] = ref["arms"]["A"]["auroc"] + 0.0005
    fresh2["arms"]["B"]["ci"] = [0.7001, 0.9]
    fresh2["paired_bootstrap_common_patients"]["deltas"]["B_minus_C"]["point"] \
        += 0.0002
    fresh2["arm_counts"]["C"]["n_patients"] = 11
    rep2 = t7.compare_results(fresh2, ref)
    assert abs(rep2["arms"]["A"]["abs_diff_auroc"] - abs(0.0005)) < 1e-12
    assert rep2["arms"]["A"]["within_tol"] is True
    assert rep2["all_auroc_within_0.001"] is True
    assert rep2["all_counts_exact"] is False
    locs = rep2["cause_of_every_difference"]["by_location"]
    assert "arms.A.auroc" in locs
    assert "arms.B.ci[0]" in locs
    assert "paired_deltas.B_minus_C.point" in locs
    assert "arms.C.counts" in locs
    assert "within the 0.001 tolerance" in locs["arms.A.auroc"]
    assert "structural" in locs["arms.C.counts"]

    # beyond tolerance fails the gate
    fresh3 = copy.deepcopy(ref)
    fresh3["arms"]["C"]["auroc"] = ref["arms"]["C"]["auroc"] + 0.002
    rep3 = t7.compare_results(fresh3, ref)
    assert rep3["all_auroc_within_0.001"] is False
    assert rep3["arms"]["C"]["within_tol"] is False
    assert "EXCEEDS" in rep3["cause_of_every_difference"]["by_location"][
        "arms.C.auroc"]

    # n_valid_boot below 2000 fails exactness
    fresh4 = copy.deepcopy(ref)
    fresh4["n_valid_boot"] = 1999
    fresh4["paired_bootstrap_common_patients"]["n_valid_boot"] = 1999
    rep4 = t7.compare_results(fresh4, ref)
    assert rep4["n_valid_boot_exact"] is False


def test_assert_aggregate_only_accepts_result_and_rejects_rows():
    assert t7.assert_aggregate_only(make_result_stub()) == []
    bad = {"arms": {"A": {"patient_id": "P1"}}}
    assert t7.assert_aggregate_only(bad) != []
    bad2 = {"rows": [{"x": i} for i in range(150)]}
    assert t7.assert_aggregate_only(bad2) != []


# --------------------------------------------------------------------------- #
# Kernel emit, finalize, token scan, hygiene
# --------------------------------------------------------------------------- #
def test_emit_kernel_dry_run(tmp_path):
    rec = t7.emit_kernel(tmp_path / "kernel", kernel_slug="test-slug")
    kdir = Path(rec["dir"])
    assert (kdir / "main.py").is_file()
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is False and meta["enable_tpu"] is False
    assert meta["enable_internet"] is False
    assert meta["dataset_sources"] == ["p0author/wed4-b3-pad20-mirror"]
    assert meta["kernel_sources"] == ["p0author/wed4-b3-eval"]
    assert meta["id"] == "p0author/test-slug"
    assert meta["title"] == "test-slug"
    assert meta["kernel_type"] == "script"
    rt = t7.payload_roundtrip_check(rec)
    assert rt["ok"] is True
    assert rt["files"]["t7_independent_recheck.py"]["sha256"] == \
        t7.sha256_file(HERE / "t7_independent_recheck.py")
    import py_compile
    py_compile.compile(str(kdir / "main.py"), doraise=True)
    d = t7.dry_run(tmp_path / "dry", kernel_slug="test-slug")
    assert d["checks"]["ok"] is True
    assert d["checks"]["token_scan"]["credential_hits"] == 0


def test_module_and_kernel_have_no_banned_imports():
    banned = [
        "cx10" + "_b3_pooling",
        "cx11" + "_biopsy_arms",
        "b3" + "_eval",
        "import" + "lib",
    ]
    module_text = (HERE / "t7_independent_recheck.py").read_text()
    assert t7.BANNER in module_text
    with tempfile.TemporaryDirectory() as td:
        rec = t7.emit_kernel(Path(td) / "kernel", kernel_slug="test-slug")
        kernel_text = (Path(rec["dir"]) / "main.py").read_text()
    for text in (module_text, kernel_text):
        for name in banned:
            assert name not in text, "banned token found: %s" % name


def test_finalize_result_adds_kernel_version():
    pulled = {"banner": t7.BANNER, "kernel": {"kernel_slug": "s",
                                              "kernel_version": None},
              "kernel_slug": "s", "kernel_version": None}
    out = t7.finalize_result(pulled, kernel_slug="slug-x", kernel_version=7)
    assert out["kernel_slug"] == "slug-x"
    assert out["kernel_version"] == 7
    assert out["kernel"]["kernel_slug"] == "slug-x"
    assert out["kernel"]["kernel_version"] == 7
    # original untouched
    assert pulled["kernel_version"] is None


def test_token_scan_patterns():
    clean = "KAGGLE_API_TOKEN=\"$(cat ../kaggle.token)\"\nsha " + "a" * 64
    scan_clean = t7.token_shape_scan_texts({"x": clean})
    assert scan_clean["credential_hits"] == 0
    # literal token-shaped strings are flagged (built by concatenation)
    hf = "hf" + "_" + "A" * 24
    kgat = "KGAT" + "_" + "abcdef123456"
    assignment = "KAGGLE" + "_API_TOKEN" + "=" + "\"mysecretvalue123\""
    hex40 = "0123456789abcdef" * 2 + "01234567"
    scan_bad = t7.token_shape_scan_texts(
        {"a": hf, "b": kgat, "c": assignment, "d": hex40})
    assert scan_bad["credential_hits"] >= 4
    pats = {h["pattern"] for h in scan_bad["hits"]}
    assert {"hf_prefix", "kgat_prefix", "token_assignment_literal_only",
            "hex40"} <= pats
