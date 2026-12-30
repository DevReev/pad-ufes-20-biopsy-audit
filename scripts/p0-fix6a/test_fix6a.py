#!/usr/bin/env python3
"""test_fix6a.py -- tests for Paper 0 p0-fix6a (size-matched training control).

POST-PROTOCOL ANALYSIS (added 2026-12-21 after external review; results seen; DEVIATIONS rows 7-10)
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Covers:
  * the synthetic-data unit tests for the Arm S sampler (DEVIATIONS 9b);
  * Arm S training rows and the item-3 mask/count checks;
  * the refit path (lambda by inner patient-grouped CV, all-image scores);
  * the exact tie-aware bootstrap AUROC vs sklearn and vs brute force;
  * every number in the assembled results equals its source computation;
  * the pulled result files: tables == render of results, points equal the
    per-partition sources, verify/manifest/checks consistency, out < 50 MB.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
_ROB = _HERE.parent / "rob"
_FIX5A = _HERE.parent / "p0-fix5a"
for _p in (str(_HERE), str(_ROB), str(_FIX5A)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rob_engine as E  # noqa: E402
import fix5a_analysis as A5  # noqa: E402
import fix6a_analysis as A  # noqa: E402

ROOT = _HERE.parents[2]
RUN_ROOT = ROOT / "runs" / "paper0" / "p0-fix6a"


# --------------------------------------------------------------------------- #
# Synthetic cohort helpers (no real data, no pins)
# --------------------------------------------------------------------------- #
def _synthetic_records(n_patients=160, seed=99):
    rng = np.random.default_rng(int(seed))
    diags = ["ACK", "NEV", "SEK", "BCC", "SCC", "MEL"]
    records = []
    idx = 0
    for i in range(int(n_patients)):
        pid = "SYN_%04d" % i
        diag = diags[int(rng.integers(0, len(diags)))]
        positive = diag in ("BCC", "SCC", "MEL")
        biopsied = positive or (rng.random() < 0.2)
        n_img = 1 + int(i % 3 == 0)
        for _ in range(n_img):
            idx += 1
            bio = 1 if (biopsied and (positive or rng.random() < 0.75)) else 0
            records.append({"img_id": "SYNIMG_%05d" % idx, "patient_id": pid,
                            "diagnostic": diag, "label": int(positive),
                            "biopsied": int(bio)})
    return records


def _independent_training_facts(records, salt, fold):
    """Independent (loop-based) recomputation of the Arm S training facts."""
    pat_label = {}
    pat_biop = {}
    pat_imgs = {}
    for r in records:
        p = str(r["patient_id"])
        pat_label[p] = max(pat_label.get(p, 0), int(r["label"]))
        pat_biop[p] = pat_biop.get(p, False) or int(r["biopsied"]) == 1
        pat_imgs.setdefault(p, []).append(r)
    patients = sorted(pat_label)
    fold_of = {p: E.fold_of_patient(p, salt) for p in patients}
    train = [p for p in patients if fold_of[p] != fold]
    neg_train = sorted(p for p in train if pat_label[p] == 0)
    biop_neg_train = sorted(p for p in neg_train if pat_biop[p])
    pos_train = sorted(p for p in train if pat_label[p] == 1)
    test = [p for p in patients if fold_of[p] == fold]
    return {
        "patients": patients, "train": train, "test": test,
        "neg_train": neg_train, "biop_neg_train": biop_neg_train,
        "pos_train": pos_train, "k": len(biop_neg_train),
        "pat_label": pat_label, "pat_biop": pat_biop, "pat_imgs": pat_imgs,
    }


# --------------------------------------------------------------------------- #
# 1. Sampler unit tests (item 3)
# --------------------------------------------------------------------------- #
def test_sampler_seed_formula():
    key = "p0-fix6a|p0-split-03|4|17"
    want = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
    hx = A.draw_seed_hex("p0-split-03", 4, 17)
    assert hx == want
    assert len(hx) == 8
    assert A.draw_seed("p0-split-03", 4, 17) == int(want, 16)
    # different (partition, fold, draw) gives different keys
    keys = {A.draw_seed_hex(s, f, d) for s in A.P0_SALTS
            for f in range(5) for d in range(20)}
    assert len(keys) == 10 * 5 * 20
    # integer range of 8 hex chars
    assert 0 <= A.draw_seed("p0-split-01", 0, 0) < 16 ** 8


def test_sampler_synthetic_properties():
    records = _synthetic_records(160, seed=101)
    plan = A.build_partition_plan(records, "p0-split-02", 6)
    assert plan["n_draws"] == 6 and plan["n_folds"] == 5
    assert plan["patients"] == sorted({str(r["patient_id"])
                                       for r in records})
    for f in range(5):
        facts = _independent_training_facts(records, "p0-split-02", f)
        fr = plan["folds"][f]
        assert fr["k_draw"] == facts["k"]
        assert fr["pos_train_pids"] == facts["pos_train"]
        assert fr["biop_neg_train_pids"] == facts["biop_neg_train"]
        assert fr["neg_candidates"] == facts["neg_train"]
        assert fr["draws"] and len(fr["draws"]) == 6
        for d, drawn in enumerate(fr["draws"]):
            assert len(drawn) == facts["k"]
            assert len(set(drawn)) == len(drawn)             # without replacement
            assert all(p in facts["neg_train"] for p in drawn)  # all neg, train
            assert all(facts["pat_label"][p] == 0 for p in drawn)
            assert all(E.fold_of_patient(p, "p0-split-02") != f
                       for p in drawn)
            # deterministic on the documented seed
            cands = facts["neg_train"]
            rng = np.random.default_rng(A.draw_seed("p0-split-02", f, d))
            pool = list(range(len(cands)))
            picked = []
            for i in range(facts["k"]):
                j = int(rng.integers(i, len(cands)))
                pool[i], pool[j] = pool[j], pool[i]
                picked.append(cands[pool[i]])
            assert drawn == sorted(picked)
        # consecutive draws differ (k > 0, large pool)
        if facts["k"] > 0:
            uniq = {tuple(x) for x in fr["draws"]}
            assert len(uniq) > 1
        # candidates include both biopsied and non-biopsied negatives
        if f == 0:
            negs = set(facts["neg_train"])
            biop = {p for p in negs if facts["pat_biop"][p]}
            nonb = negs - biop
            assert biop and nonb
            # the pool is the whole negative training set, not just one kind
            all_drawn = set(p for d in fr["draws"] for p in d)
            assert all_drawn <= negs
    # independent of encoder/pooling: plan is built from records and salt only
    plan2 = A.build_partition_plan(records, "p0-split-02", 6)
    assert plan2["folds"][0]["draws"] == plan["folds"][0]["draws"]
    # different partition -> different draws
    plan3 = A.build_partition_plan(records, "p0-split-03", 6)
    assert plan3["folds"][0]["draws"] != plan["folds"][0]["draws"]


def test_sampler_covers_both_negative_kinds():
    cands = ["A", "B", "C", "D", "E", "F"]
    seen = {}
    for d in range(60):
        drawn = A.draw_negative_patients("p0-split-01", 1, d, cands, 2)
        seen[tuple(drawn)] = seen.get(tuple(drawn), 0) + 1
    # every patient is picked at least once over 60 draws
    allp = {p for dr in seen for p in dr}
    assert allp == set(cands)
    # draws are ordered ascending
    assert all(list(dr) == sorted(dr) for dr in seen)


def test_sampler_errors():
    with pytest.raises(E.EvalError):
        A.draw_negative_patients("p0-split-01", 0, 0, ["a", "a"], 1)
    with pytest.raises(E.EvalError):
        A.draw_negative_patients("p0-split-01", 0, 0, ["a", "b"], 3)


# --------------------------------------------------------------------------- #
# 2. Training rows and item-3 mask/count checks
# --------------------------------------------------------------------------- #
def test_training_rows_and_checks_synthetic():
    records = _synthetic_records(160, seed=7)
    salt = "p0-split-01"
    n_draws = 4
    plan = A.build_partition_plan(records, salt, n_draws)
    masks = A.build_s_row_masks(records, salt, plan, n_draws)
    checks = A.check_s_masks(plan, masks)
    pids_img = [str(r["patient_id"]) for r in records]
    bio_img = np.array([int(r["biopsied"]) for r in records])
    folds_img = masks["folds_img"]
    for f in range(5):
        facts = _independent_training_facts(records, salt, f)
        chk = checks[str(f)]
        for k in ("s_patient_count_equals_armC",
                  "s_negative_count_equals_armC",
                  "no_test_patient_in_training", "positive_rows_equal_armC",
                  "drawn_from_training_negatives",
                  "drawn_without_replacement",
                  "added_rows_are_negative_patients"):
            assert chk[k] is True, (f, k)
        m = masks["folds"][f]
        armc_idx = np.flatnonzero(m["armc_rows"])
        armc_pat = sorted({pids_img[i] for i in armc_idx})
        want_armc_pat = sorted(set(facts["pos_train"])
                               | set(facts["biop_neg_train"]))
        assert armc_pat == want_armc_pat
        assert np.all(bio_img[armc_idx] == 1)
        assert np.all(folds_img[armc_idx] != f)
        assert chk["armC_n_train_patients"] == len(want_armc_pat)
        assert chk["armC_k_biopsied_negatives"] == facts["k"]
        for d, drawn in enumerate(plan["folds"][f]["draws"]):
            s_idx = np.flatnonzero(m["s_rows"][d])
            s_rows_pats = [pids_img[i] for i in s_idx]
            # Arm C positives kept exactly
            pos_rows_want = set(
                i for i, p in enumerate(pids_img)
                if p in set(facts["pos_train"]) and bio_img[i] == 1)
            s_pos_rows = set(i for i in s_idx if pids_img[i] in
                             set(facts["pos_train"]))
            assert s_pos_rows == pos_rows_want
            # all images of every drawn patient are present
            drawn_rows_want = set(i for i, p in enumerate(pids_img)
                                  if p in set(drawn))
            s_drawn_rows = set(i for i in s_idx
                               if pids_img[i] in set(drawn))
            assert s_drawn_rows == drawn_rows_want
            # no other rows, no test patient
            assert len(s_idx) == len(pos_rows_want) + len(drawn_rows_want)
            assert not (set(s_rows_pats) & set(facts["test"]))
            # patient count equals Arm C's in every (fold, draw)
            assert len(set(s_rows_pats)) == len(want_armc_pat)


# --------------------------------------------------------------------------- #
# 3. Refit path on synthetic data
# --------------------------------------------------------------------------- #
def test_fit_s_config_synthetic_deterministic():
    records = _synthetic_records(150, seed=13)
    salt = "p0-split-01"
    n_draws = 2
    rng = np.random.default_rng(5)
    n_img = len(records)
    pids = [str(r["patient_id"]) for r in records]
    y = np.array([int(r["label"]) for r in records], dtype=np.int64)
    X = rng.normal(size=(n_img, 6)) + 0.8 * y[:, None]
    plan = A.build_partition_plan(records, salt, n_draws)
    masks = A.build_s_row_masks(records, salt, plan, n_draws)
    r1 = A.run_s_config(X, masks["y_img"], masks["pids_img"],
                        masks["folds_img"], masks, plan, salt, 0, pooling="max")
    r2 = A.run_s_config(X, masks["y_img"], masks["pids_img"],
                        masks["folds_img"], masks, plan, salt, 0, pooling="max")
    assert r1["pids"] == r2["pids"] == sorted(set(pids))
    assert np.array_equal(r1["scores"], r2["scores"])
    assert len(r1["lambdas"]) == 5
    assert all(float(l) in E.LAMBDA_GRID for l in r1["lambdas"])
    assert np.all(np.isfinite(r1["scores"]))
    assert all(fi["n_train_patients"] == fi["n_train_patients"]
               for fi in r1["fold_info"])
    # S and Arm C training patient counts equal per fold
    for f in range(5):
        c_pat = len(set(masks["pids_img"][i]
                        for i in np.flatnonzero(
                            masks["folds"][f]["armc_rows"])))
        s_pat = len(set(masks["pids_img"][i]
                        for i in np.flatnonzero(
                            masks["folds"][f]["s_rows"][0])))
        assert c_pat == s_pat == r1["fold_info"][f]["n_train_patients"]
    # pooling changes the patient scores
    rm = A.run_s_config(X, masks["y_img"], masks["pids_img"],
                        masks["folds_img"], masks, plan, salt, 0,
                        pooling="mean")
    assert not np.array_equal(rm["scores"], r1["scores"])


# --------------------------------------------------------------------------- #
# 4. Bootstrap AUROC exactness (ties included)
# --------------------------------------------------------------------------- #
def test_bootstrap_auc_exact_with_ties():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(3)
    n, pos, ret = 400, 150, 60
    labels = np.zeros(n, dtype=np.int64)
    labels[:pos] = 1
    biopsied = np.zeros(n, dtype=bool)
    biopsied[:pos] = True
    biopsied[pos:pos + ret] = True
    pos_idx = np.flatnonzero(labels == 1)
    neg_all = np.flatnonzero(labels == 0)
    ret_idx = np.flatnonzero((labels == 0) & biopsied)
    rem_idx = np.flatnonzero((labels == 0) & (~biopsied))
    s = np.round(rng.random(n), 2)  # many ties
    counts = A.bootstrap_counts(n, n_boot=25, seed=20261220)
    cT = np.ascontiguousarray(counts.T)
    out = A.boot_auc_all_subsets(cT, s, pos_idx, neg_all, ret_idx, rem_idx,
                                 chunk=7)
    for b in range(25):
        w = counts[b]
        idx = np.repeat(np.arange(n), w.astype(int))
        yy = labels[idx]
        ss = s[idx]
        ref_full = roc_auc_score(yy, ss)
        ref_ret = roc_auc_score(yy[biopsied[idx]], ss[biopsied[idx]])
        sel = (yy == 1) | ((yy == 0) & (~biopsied[idx]))
        ref_rem = roc_auc_score(yy[sel], ss[sel])
        assert abs(out["all_neg"][b] - ref_full) <= 1e-12
        assert abs(out["retained_neg"][b] - ref_ret) <= 1e-12
        assert abs(out["removed_neg"][b] - ref_rem) <= 1e-12
        # brute force reference
        ref_bf = A.auroc_from_counts_bruteforce(labels, s, w)
        assert abs(out["all_neg"][b] - ref_bf) <= 1e-12


# --------------------------------------------------------------------------- #
# 5. assemble_estimates: every number equals its source computation
# --------------------------------------------------------------------------- #
def _synthetic_per_partition(n=420, pos=170, ret=60, n_draws=2, seed=17):
    rng = np.random.default_rng(seed)
    pids = sorted("SYN_%04d" % i for i in range(n))
    labels = np.zeros(n, dtype=np.int64)
    labels[:pos] = 1
    biopsied = np.zeros(n, dtype=bool)
    biopsied[:pos] = True
    biopsied[pos:pos + ret] = True
    pp = {}
    for salt in A.P0_SALTS:
        pp[salt] = {
            "pids": pids, "labels": labels.copy(), "biopsied": biopsied.copy(),
            "scores_A": {c: rng.random(n) for c in A.CELLS},
            "scores_C": {c: rng.random(n) for c in A.CELLS},
            "scores_S": {c: rng.random((n_draws, n)) for c in A.CELLS},
        }
    return pp, labels, biopsied


def test_assemble_estimates_full_precision():
    from sklearn.metrics import roc_auc_score
    n_draws = 2
    pp, labels, biopsied = _synthetic_per_partition(n_draws=n_draws)
    res = A.assemble_estimates(pp, n_draws=n_draws, n_boot=30,
                               enforce_counts=False, workers=1)
    salts = list(A.P0_SALTS)
    # recompute every point and per-partition value independently with sklearn
    for cell in A.CELLS:
        est = res["cells"][cell]["estimands"]
        ppp = res["cells"][cell]["per_partition_per_draw_point"]
        gap_a, gap_c, gap_s, rem_a, rem_c, rem_s = [], [], [], [], [], []
        for s in salts:
            rec = pp[s]
            sa, sc = rec["scores_A"][cell], rec["scores_C"][cell]
            af = roc_auc_score(labels, sa)
            ar = roc_auc_score(labels[biopsied], sa[biopsied])
            cf = roc_auc_score(labels, sc)
            cr = roc_auc_score(labels[biopsied], sc[biopsied])
            rem_mask = (labels == 0) & (~biopsied)
            sel = (labels == 1) | rem_mask
            am = roc_auc_score(labels[sel], sa[sel])
            cm = roc_auc_score(labels[sel], sc[sel])
            assert af == est["auroc_A_full"]["per_partition_point"][s]
            assert ar == est["auroc_A_restricted"]["per_partition_point"][s]
            assert (af - ar) == est["gap_A"]["per_partition_point"][s]
            assert cf == est["auroc_C_all"]["per_partition_point"][s]
            assert cr == est["auroc_C_restricted"]["per_partition_point"][s]
            assert (cf - cr) == est["gap_C"]["per_partition_point"][s]
            assert am == est["auc_pos_vs_removed_A"]["per_partition_point"][s]
            assert cm == est["auc_pos_vs_removed_C"]["per_partition_point"][s]
            sf, sr, sm = [], [], []
            for d in range(n_draws):
                ss = rec["scores_S"][cell][d]
                f_ = roc_auc_score(labels, ss)
                r_ = roc_auc_score(labels[biopsied], ss[biopsied])
                m_ = roc_auc_score(labels[sel], ss[sel])
                sf.append(f_)
                sr.append(r_)
                sm.append(m_)
                assert ppp[s]["auroc_S_all"][str(d)] == f_
                assert ppp[s]["auroc_S_restricted"][str(d)] == r_
                assert ppp[s]["gap_S"][str(d)] == (f_ - r_)
                assert ppp[s]["auc_pos_vs_removed_S"][str(d)] == m_
            gap_a.append(af - ar)
            gap_c.append(cf - cr)
            gap_s.append(float(np.mean(sf) - np.mean(sr)))
            rem_a.append(am)
            rem_c.append(cm)
            rem_s.append(float(np.mean(sm)))
            assert float(np.mean(sf)) == est["auroc_S_all"][
                "per_partition_point"][s]
            assert float(np.mean(sr)) == est["auroc_S_restricted"][
                "per_partition_point"][s]
            assert float(np.mean(sf) - np.mean(sr)) == est["gap_S"][
                "per_partition_point"][s]
            assert float(np.mean(sm)) == est["auc_pos_vs_removed_S"][
                "per_partition_point"][s]
        # points are the exact means over partitions
        for name, vals in (("gap_A", gap_a), ("gap_C", gap_c),
                           ("gap_S", gap_s),
                           ("auc_pos_vs_removed_A", rem_a),
                           ("auc_pos_vs_removed_C", rem_c),
                           ("auc_pos_vs_removed_S", rem_s)):
            assert est[name]["point"] == float(np.mean(vals)), name
            assert res["points"][cell][name] == float(np.mean(vals)), name
        assert est["paired_A_minus_C"]["point"] == float(
            np.mean([a - c for a, c in zip(gap_a, gap_c)]))
        assert est["paired_A_minus_S"]["point"] == float(
            np.mean([a - s_ for a, s_ in zip(gap_a, gap_s)]))
        assert est["paired_S_minus_C"]["point"] == float(
            np.mean([s_ - c for s_, c in zip(gap_s, gap_c)]))
        # bootstrap replicates recomputed by brute force from the same draws
        counts = A.bootstrap_counts(len(labels), n_boot=30,
                                    seed=A.BOOT_SEED)
        rep_gap_s = np.zeros(30)
        valid = np.ones(30, dtype=bool)
        for b in range(30):
            w = counts[b]
            idx = np.repeat(np.arange(len(labels)), w.astype(int))
            yy = labels[idx]
            if yy.min() == yy.max():
                valid[b] = False
                continue
            vals_s = []
            for s in salts:
                ss_vec = pp[s]["scores_S"][cell]
                for d in range(n_draws):
                    sv = ss_vec[d][idx]
                    pmask = biopsied[idx]
                    if yy[pmask].min() == yy[pmask].max():
                        valid[b] = False
                        break
                    f_ = roc_auc_score(yy, sv)
                    r_ = roc_auc_score(yy[pmask], sv[pmask])
                    vals_s.append(f_ - r_)
            if valid[b]:
                rep_gap_s[b] = float(np.mean(vals_s))
        ci_ref = A._percentile_ci(rep_gap_s[valid], A.ALPHA)
        ci_got = est["gap_S"]["ci"]
        assert ci_got is not None and ci_ref is not None
        assert abs(ci_got[0] - ci_ref[0]) <= 1e-12
        assert abs(ci_got[1] - ci_ref[1]) <= 1e-12
        assert est["gap_S"]["n_used"] == int(valid.sum())
        break  # one cell recomputed fully by brute force; others above exactly


def test_assemble_estimates_keys_and_checks():
    pp, labels, biopsied = _synthetic_per_partition(n_draws=2)
    res = A.assemble_estimates(pp, n_draws=2, n_boot=20,
                               enforce_counts=False, workers=2)
    assert sorted(res["cells"]) == sorted(A.CELLS)
    for cell in A.CELLS:
        est = res["cells"][cell]["estimands"]
        assert set(est) == set(A.ESTIMAND_KEYS)
        for k in A.ESTIMAND_KEYS:
            assert est[k]["n_used"] + est[k]["n_dropped"] == 20
            assert len(est[k]["per_partition_point"]) == 10
    assert res["checks"]["bootstrap_drop_counts"]["n_draws"] == 20


def test_assemble_estimates_paired_definition():
    pp, labels, biopsied = _synthetic_per_partition(n_draws=2)
    res = A.assemble_estimates(pp, n_draws=2, n_boot=20,
                               enforce_counts=False, workers=1)
    for cell in A.CELLS:
        e = res["cells"][cell]["estimands"]
        assert abs(e["paired_S_minus_C"]["point"]
                   - (e["gap_S"]["point"] - e["gap_C"]["point"])) <= 1e-15
        assert abs(e["paired_A_minus_S"]["point"]
                   - (e["gap_A"]["point"] - e["gap_S"]["point"])) <= 1e-15
        for s in A.P0_SALTS:
            assert abs(e["paired_S_minus_C"]["per_partition_point"][s]
                       - (e["gap_S"]["per_partition_point"][s]
                          - e["gap_C"]["per_partition_point"][s])) <= 1e-15


# --------------------------------------------------------------------------- #
# 6. compare_numeric_leaves full-precision checking
# --------------------------------------------------------------------------- #
def test_compare_numeric_leaves():
    a = {"x": 1.0, "y": [1.0, 2.5], "z": {"b": True, "n": None}}
    b = {"x": 1.0, "y": [1.0, 2.5], "z": {"b": True, "n": None}}
    acc = A.compare_numeric_leaves(a, b, tol=0.0)
    assert acc["mismatches"] == [] and acc["n_numeric"] == 3
    c = {"x": 1.0 + 1e-12, "y": [1.0, 2.5], "z": {"b": True, "n": None}}
    acc2 = A.compare_numeric_leaves(a, c, tol=0.0)
    assert len(acc2["mismatches"]) == 1
    assert acc2["mismatches"][0]["path"] == "root.x"
    d = {"x": 1.0, "y": [1.0, 2.5], "z": {"b": False, "n": None}}
    acc3 = A.compare_numeric_leaves(a, d, tol=0.0)
    assert len(acc3["mismatches"]) == 1


# --------------------------------------------------------------------------- #
# 7. Kernel synthetic smoke (partition save/load + result/verify consistency)
# --------------------------------------------------------------------------- #
def test_kernel_synthetic_partition_and_progress():
    import fix6a_kernel as K
    records, features, fix1_scores, canon, _ = K.make_synthetic_inputs(
        seed=12345, n_patients=150)
    salt = "p0-split-01"
    tmp = tempfile.mkdtemp(prefix="fix6a_test_")
    try:
        events = []
        res = K.compute_partition(
            records, features, fix1_scores, canon, salt, 2, 2,
            {"dinov2ref": 8, "clip": 8, "convnext": 8},
            lambda ev, **kw: events.append((ev, kw)))
        assert res["scores_A"].shape == (6, len(canon))
        assert res["scores_C"].shape == (6, len(canon))
        assert res["scores_S"].shape == (6, 2, len(canon))
        assert res["lambdas_S"].shape == (6, 2, 5)
        assert np.all(np.isfinite(res["scores_S"]))
        p = Path(tmp) / ("part-%s.npz" % salt)
        info = K.save_progress(p, res, canon)
        back = K.load_progress(p, canon, 2)
        assert np.array_equal(back["scores_S"], res["scores_S"])
        assert np.array_equal(back["scores_C"], res["scores_C"])
        assert np.array_equal(back["scores_A"], res["scores_A"])
        assert info["sha256"] == A.sha256_file(p)
        checks = res["mask_checks"]
        assert all(v["s_patient_count_equals_armC"] for v in checks.values())
        assert all(v["no_test_patient_in_training"] for v in checks.values())
        # a wrong n_draws is refused
        with pytest.raises(E.EvalError):
            K.load_progress(p, canon, 3)
        # different canon order is refused
        with pytest.raises(E.EvalError):
            K.load_progress(p, list(reversed(canon)), 2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_tables_render_from_results():
    pp, labels, biopsied = _synthetic_per_partition(n_draws=2)
    res = A.assemble_estimates(pp, n_draws=2, n_boot=20,
                               enforce_counts=False, workers=1)
    plans = {}
    records = _synthetic_records(40, seed=3)
    for s in A.P0_SALTS:
        plans[s] = A.build_partition_plan(records, s, 2)
    tc = A.summarize_training_counts(plans)
    results = {
        "header": A.POST_PROTOCOL_HEADER, "banner": A.BANNER,
        "stamp": A.STAMP, "task": A.TASK_ID,
        "draws": {"n_draws": 2, "n_draws_planned": 20, "reduced": True},
        "item2_estimates": {"cells": res["cells"], "points": res["points"]},
        "training_counts": tc,
        "checks": {"arm_s_mask_checks_all_pass": True,
                   "s_counts_equal_armc_all_pass": True,
                   "no_test_patient_all_pass": True,
                   "fix5a_equality_all_pass": None},
    }
    md = A.render_tables_md(results)
    assert A.POST_PROTOCOL_HEADER in md
    assert A.BANNER in md and A.STAMP in md
    # every gap_S point rendered at 6 decimals equals the results value
    for cell in A.CELLS:
        val = res["cells"][cell]["estimands"]["gap_S"]["point"]
        assert ("%.6f" % val) in md


# --------------------------------------------------------------------------- #
# 8. Pulled result files (skipped if the run has not been finalized yet)
# --------------------------------------------------------------------------- #
def _out_files_ready():
    out = RUN_ROOT / "out"
    need = ["fix6a_results.json", "fix6a_verify.json",
            "fix6a_manifest.json", "fix6a_events.jsonl",
            "fix6a_tables.md", "fix6a_scores.npz", "fix6a_finalize.json"]
    return all((out / n).is_file() for n in need)


@pytest.mark.skipif(not _out_files_ready(),
                    reason="p0-fix6a run not finalized yet")
def test_pulled_result_files_full_precision():
    import fix6a_kernel as K
    out = RUN_ROOT / "out"
    results = json.loads((out / "fix6a_results.json").read_text(
        encoding="utf-8"))
    verify_doc = json.loads((out / "fix6a_verify.json").read_text(
        encoding="utf-8"))
    manifest = json.loads((out / "fix6a_manifest.json").read_text(
        encoding="utf-8"))
    finalize = json.loads((out / "fix6a_finalize.json").read_text(
        encoding="utf-8"))
    # headers / task / banners
    assert results["header"] == A.POST_PROTOCOL_HEADER
    assert verify_doc["header"] == A.POST_PROTOCOL_HEADER
    assert manifest["header"] == A.POST_PROTOCOL_HEADER
    assert results["task"] == verify_doc["task"] == manifest["task"] == "p0-fix6a"
    assert results["banner"] == A.BANNER and results["stamp"] == A.STAMP
    assert "pre-specified" not in (out / "fix6a_results.json").read_text(
        encoding="utf-8").lower()
    # hashes: manifest == files, finalize == manifest
    for name, meta in manifest["files"].items():
        p = out / name
        assert p.is_file(), name
        if name == "fix6a_events.jsonl":
            # manifest was written before the final kernel_done event line
            lines = p.read_bytes().splitlines(keepends=True)
            body = b"".join(lines[:-1])
            assert len(body) == int(meta["bytes"])
            assert hashlib.sha256(body).hexdigest() == meta["sha256"]
            assert json.loads(lines[-1].decode("utf-8"))["event"] == \
                "kernel_done"
            continue
        assert int(p.stat().st_size) == int(meta["bytes"]), name
        assert A.sha256_file(p) == meta["sha256"], name
    assert manifest["results_sha256"] == A.sha256_file(
        out / "fix6a_results.json")
    assert manifest["verify_sha256"] == A.sha256_file(
        out / "fix6a_verify.json")
    assert manifest["tables_sha256"] == A.sha256_file(
        out / "fix6a_tables.md")
    assert manifest["scores_sha256"] == A.sha256_file(
        out / "fix6a_scores.npz")
    assert finalize["ok"] is True, finalize.get("problems")
    for name, meta in finalize["files"].items():
        if name == "fix6a_events.jsonl" or name == "fix6a_manifest.json":
            assert meta["sha256"] == A.sha256_file(out / name)
            continue
        assert meta["sha256"] == manifest["files"][name]["sha256"], name
    # verify record
    assert verify_doc["full_precision_all_equal"] is True
    assert int(verify_doc["n_mismatches"]) == 0
    assert verify_doc["all_mandatory_checks_pass"] is True
    for k, v in verify_doc["mandatory_checks"].items():
        assert v is True, k
    assert verify_doc["source_file"]["sha256"] == manifest["scores_sha256"]
    assert verify_doc["results_file"]["sha256"] == manifest["results_sha256"]
    # checks in results
    c = results["checks"]
    for k in ("arm_s_mask_checks_all_pass", "s_counts_equal_armc_all_pass",
              "no_test_patient_all_pass", "fix5a_equality_all_pass"):
        assert c[k] is True, k
    assert c["fast_auroc_vs_sklearn"]["pass_1e_9"] is True
    assert results["draws"]["auroc_computed_before_decision"] is False
    nd = int(results["draws"]["n_draws"])
    assert nd in (10, 20)
    assert manifest["n_draws"] == nd
    # every point equals the mean of its per-partition sources, full precision
    salts = list(A.P0_SALTS)
    for cell in A.CELLS:
        est = results["item2_estimates"]["cells"][cell]["estimands"]
        pts = results["item2_estimates"]["points"][cell]
        for k in A.ESTIMAND_KEYS:
            vals = [est[k]["per_partition_point"][s] for s in salts]
            mean_exact = float(np.mean(vals))
            assert est[k]["point"] == mean_exact, (cell, k)
            assert pts[k] == mean_exact, (cell, k)
            assert est[k]["n_used"] + est[k]["n_dropped"] == \
                int(results["bootstrap_draw_spec"]["n_draws"])
        # per-draw gap_S mean equals per-partition point
        ppd = results["item2_estimates"]["cells"][cell][
            "per_partition_per_draw_point"]
        for s in salts:
            vals = [ppd[s]["gap_S"][str(d)] for d in range(nd)]
            assert abs(float(np.mean(vals))
                       - est["gap_S"]["per_partition_point"][s]) <= 1e-15
    # tables md equals render from results
    assert (out / "fix6a_tables.md").read_text(encoding="utf-8") == \
        A.render_tables_md(results, "out/fix6a_results.json",
                           manifest["results_sha256"])
    # gap^A and gap^C points equal fix5a to 1e-9
    f5 = json.loads((ROOT / "runs" / "paper0" / "p0-fix5a" / "out" /
                     "fix5a_results.json").read_text(encoding="utf-8"))
    for cell in A.CELLS:
        est = results["item2_estimates"]["cells"][cell]["estimands"]
        assert abs(est["gap_A"]["point"]
                   - float(f5["item1_c_on_all"][cell]["estimands"]
                           ["delta_select_A"]["point"])) <= 1e-9
        assert abs(est["gap_C"]["point"]
                   - float(f5["item1_c_on_all"][cell]["estimands"]
                           ["delta_select_C_all_restricted"]["point"])) <= 1e-9
    # label-free score file schema
    with np.load(str(out / "fix6a_scores.npz"), allow_pickle=False) as z:
        assert tuple(z["scores_S"].shape) == (6, 10, nd, E.N_PATIENTS)
        assert tuple(z["scores_A"].shape) == (6, 10, E.N_PATIENTS)
        assert tuple(z["scores_C"].shape) == (6, 10, E.N_PATIENTS)
        assert [str(x) for x in z["cells"].tolist()] == list(A.CELLS)
        assert [str(x) for x in z["partitions"].tolist()] == list(A.P0_SALTS)
        pids = [str(x) for x in z["patient_ids"].tolist()]
        assert pids == sorted(pids) and len(pids) == E.N_PATIENTS
        for bad in ("label", "labels", "biopsied", "diagnostic"):
            assert bad not in z.files
    # out/ below 50 MB
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    assert total < 50 * 1024 * 1024, total
    # aggregate-only guard on the JSON documents
    for doc in (results, verify_doc, manifest):
        assert E.assert_aggregate_only(doc) == []
    import fix6a_cli as C6
    assert C6.verify_result_doc(results, verify_doc)["ok"] is True
