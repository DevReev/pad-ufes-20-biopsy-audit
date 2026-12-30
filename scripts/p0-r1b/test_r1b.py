#!/usr/bin/env python3
"""test_r1b.py -- synthetic and schema tests for p0-r1b (stage 1).

REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)
EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL

No dataset content is read or written.  The PAD-UFES-20 reproduction test is
present but skipped locally (it runs on the VM kernel where the pinned PAD
files are mounted; see runs/paper0/p0-r1b/out/stage1_pad_check.json).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent / "rob")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rob_engine as E  # noqa: E402
import r1b_core as C  # noqa: E402
import r1b_engine as G  # noqa: E402
import r1b_solver as S  # noqa: E402


def make_cohort(seed=7, n_patients=120, dim=6):
    rng = np.random.default_rng(int(seed))
    records = []
    feats = []
    row = 0
    for i in range(int(n_patients)):
        pid = "SYN_%04d" % i
        y = 1 if (i % 3 == 0) else 0
        n_img = int(rng.integers(1, 5)) if y == 0 else int(rng.integers(2, 5))
        src = ["SRC_A", "SRC_B", "SRC_C", "SRC_D"][i % 4]
        for k in range(n_img):
            row += 1
            lab = y if not (y == 1 and k > 0) else int(rng.random() < 0.4)
            if y == 1 and k == 0:
                lab = 1
            bio = 1 if (y == 1 and k == 0) else (
                1 if (y == 0 and k == 0 and rng.random() < 0.5) else 0)
            records.append({
                "patient_id": pid, "img_id": "SYNIMG_%05d" % row,
                "label": int(lab), "biopsied": int(bio), "source": src,
            })
            feats.append(rng.normal(size=int(dim))
                         + (0.75 if y == 1 else 0.0))
    return records, np.asarray(feats, dtype=np.float64), C.build_cohort(records)


def test_seed_rule_and_arm_s_sampler():
    part = "p0-r1-split-03"
    for fold in range(5):
        for d in range(10):
            key = "p0-r1|%s|%d|%d" % (part, fold, d)
            want = hashlib.sha256(key.encode()).hexdigest()[:8]
            assert C.draw_seed_hex(part, fold, d) == want
            assert C.draw_seed_int(part, fold, d) == int(want, 16)
    cands = ["P%03d" % i for i in range(30)]
    a = C.draw_negative_patients(part, 1, 0, cands, 10)
    b = C.draw_negative_patients(part, 1, 0, list(reversed(cands)), 10)
    assert a == b and len(a) == len(set(a)) == 10
    assert set(a).issubset(set(cands))
    assert C.draw_negative_patients(part, 1, 0, cands, 0) == []
    with pytest.raises(E.EvalError):
        C.draw_negative_patients(part, 1, 0, cands, 31)
    # independent partial Fisher-Yates recomputation
    rng = np.random.default_rng(int(hashlib.sha256(
        ("p0-r1|%s|1|0" % part).encode()).hexdigest()[:8], 16))
    pool = list(range(len(cands)))
    picked = []
    for i in range(10):
        j = int(rng.integers(i, len(cands)))
        pool[i], pool[j] = pool[j], pool[i]
        picked.append(cands[pool[i]])
    assert a == sorted(picked)


def test_arm_s_and_simg_plan_and_masks():
    records, X, cohort = make_cohort(seed=7, n_patients=150)
    salt = "p0-r1-split-01"
    n_draws = 3
    plan = C.build_partition_plan(cohort, salt, n_draws)
    checks = C.check_plan_masks(cohort, salt, plan)
    for f in checks:
        assert checks[f]["all_pass"] is True, checks[f]
        fr = plan["folds"][int(f)]
        assert fr["k_draw"] == len(fr["biop_neg_train_pids"])
        for d in range(n_draws):
            drawn = fr["draws"][d]
            assert len(drawn) == fr["k_draw"] == len(set(drawn))
            assert set(drawn).issubset(set(fr["neg_candidates"]))
            # S and S-img use the same drawn patients
            s_pat = set(cohort["patient_ids"][int(i)] for i in
                        np.unique(cohort["img_pat_idx"][
                            np.flatnonzero(fr["s_masks"][d])]))
            si_pat = set(cohort["patient_ids"][int(i)] for i in
                         np.unique(cohort["img_pat_idx"][
                             np.flatnonzero(fr["simg_masks"][d])]))
            pos_pat = set(cohort["patient_ids"][int(i)] for i in
                          np.unique(cohort["img_pat_idx"][
                              np.flatnonzero(fr["pos_rows"])]))
            assert s_pat - pos_pat == set(drawn) == si_pat - pos_pat
            # S uses all images of drawn patients
            for p in drawn:
                rows = cohort["patient_rows"][cohort["patient_index"][p]]
                assert np.all(fr["s_masks"][d][rows])
            # S-img selected count per drawn patient <= paired biopsied count
            pairs = fr["simg_info"][d]["pairs"]
            assert len(pairs) == fr["k_draw"]
            assert sorted(x[1] for x in pairs) == sorted(
                fr["biop_neg_train_pids"])
            sel = fr["simg_info"][d]["selected_rows"]
            assert len(sel) == len(set(sel.tolist()))
            for dp, rp, ns, na in pairs:
                assert 0 < ns <= na
                assert na == int(cohort["patient_n_biop_images"][
                    cohort["patient_index"][rp]])
            # no test patient in training masks
            test_pats = set(cohort["patient_ids"][i]
                            for i in range(cohort["n_patients"])
                            if C.fold_of_patient(cohort["patient_ids"][i],
                                                 salt) == int(f))
            assert not (s_pat & test_pats)
            assert not (si_pat & test_pats)


def test_engine_no_test_patient_and_torch_matches_scipy_scores():
    records, X, cohort = make_cohort(seed=11, n_patients=130, dim=6)
    salt = "p0-r1-split-01"
    out_s = G.run_partition_shard(
        cohort, X, "dinov2", salt, solver_mode="scipy", n_draws=1,
        poolings=("max", "mean"), include_s=True)
    out_t = G.run_partition_shard(
        cohort, X, "dinov2", salt, solver_mode="torch", device="cpu",
        n_draws=1, poolings=("max", "mean"), include_s=True)
    assert all(v["all_pass"] for v in out_s["mask_checks"].values())
    for key in ("scores_A", "scores_C", "scores_B", "scores_Cbio",
                "scores_S", "scores_Simg"):
        a, b = out_s[key], out_t[key]
        fin = np.isfinite(a) & np.isfinite(b)
        assert np.array_equal(np.isnan(a), np.isnan(b))
        assert float(np.max(np.abs(a[fin] - b[fin]))) < 1e-4
    # fit_loop refuses training rows containing a test-fold patient
    pf = C.patient_folds(cohort, salt)
    folds_img = pf[cohort["img_pat_idx"]]
    solver = S.BatchSolver(X, mode="scipy")
    bad_rows = np.flatnonzero(folds_img == 0)[:5]
    with pytest.raises(E.EvalError):
        G.fit_loop(dict(cohort, _folds_img=folds_img), solver, bad_rows,
                   np.flatnonzero(folds_img == 1), 0, poolings=("max",))


def test_solver_agreement_synthetic():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(160, 12))
    y = (rng.random(160) < 0.35).astype(np.float64)
    X[y == 1] += 0.6
    pids = ["P%03d" % (i % 40) for i in range(160)]
    res = S.solver_agreement_synthetic_and_real(
        X, y, X[:80], (y[:80]).astype(np.int64), pids[:80],
        [float(10.0 ** k) for k in range(-6, 5)], device="cpu",
        pooling=("max", "mean"))
    assert res["pass"] is True
    assert res["max_patient_auroc_abs_diff"] <= 1e-4


def test_multi_pooling_matches_p1_single_pooling():
    records, X, cohort = make_cohort(seed=3, n_patients=120, dim=8)
    out = G.run_partition_shard(
        cohort, X, "dinov2", "p0-split-01", solver_mode="scipy",
        n_draws=0, poolings=("max", "mean"), include_s=False,
        allowed_partitions=("p0-split-01",))
    labels = cohort["patient_label"]
    bio = cohort["patient_biopsied"].astype(bool)
    pos = np.flatnonzero(labels == 1)
    ret = np.flatnonzero((labels == 0) & bio)
    for ci, pl in enumerate(("max", "mean")):
        res = E.run_config(X, records, backbone="dinov2",
                           salt="p0-split-01", pooling=pl,
                           enforce_pins=False, per_config_bootstrap=False)
        sA = out["scores_A"][ci]
        sB = out["scores_B"][ci]
        sCb = out["scores_Cbio"][ci]
        assert abs(E.auroc(labels, sA) - res["arms"]["A"]["auroc"]) < 1e-12
        assert abs(E._binary_contrast_auc(sB[pos], sB[ret])
                   - res["arms"]["B"]["auroc"]) < 1e-12
        assert abs(E._binary_contrast_auc(sCb[pos], sCb[ret])
                   - res["arms"]["C"]["auroc"]) < 1e-12
        thr_rob = np.array([
            e["threshold"] for e in res["arms"]["A"][
                "sensitivity_at_spec_0_90"]["threshold_by_fold"]])
        assert float(np.max(np.abs(
            thr_rob - np.asarray(out["fold_thresholds_A"][ci])))) < 1e-12


def _resume_target(ckpt, out_path):
    records, X, cohort = make_cohort(seed=43, n_patients=110, dim=6)
    out = G.run_partition_shard(
        cohort, X, "dinov2", "p0-split-01", solver_mode="scipy",
        n_draws=2, poolings=("max", "mean"), include_s=True,
        allowed_partitions=("p0-split-01",), checkpoint_path=str(ckpt))
    np.savez(str(out_path), scores_A=out["scores_A"],
             scores_C=out["scores_C"], scores_B=out["scores_B"],
             scores_Cbio=out["scores_Cbio"], scores_S=out["scores_S"],
             scores_Simg=out["scores_Simg"],
             fold_thresholds_A=out["fold_thresholds_A"])


def test_checkpoint_kill_and_resume_equals_clean(tmp_path):
    import multiprocessing as mp
    import time as _time
    clean_out = tmp_path / "clean.npz"
    ckpt = tmp_path / "kill_progress.npz"
    kill_out = tmp_path / "kill.npz"
    # clean run
    p = mp.Process(target=_resume_target, args=(tmp_path / "clean_prog.npz",
                                                clean_out))
    p.start(); p.join(60)
    assert p.exitcode == 0
    # kill after at least 2 tasks completed
    proc = mp.Process(target=_resume_target, args=(ckpt, kill_out))
    proc.start()
    t0 = _time.time()
    while _time.time() - t0 < 30:
        if ckpt.is_file():
            try:
                with np.load(str(ckpt), allow_pickle=False) as z:
                    n = len(__import__("json").loads(str(z["completed"].item())))
            except Exception:  # noqa: BLE001
                n = 0
            if n >= 2:
                break
        _time.sleep(0.2)
    proc.terminate(); proc.join(10)
    if proc.is_alive():
        proc.kill(); proc.join(5)
    # resume
    _resume_target(ckpt, kill_out)
    with np.load(clean_out, allow_pickle=False) as a, np.load(
            kill_out, allow_pickle=False) as b:
        for k in a.files:
            x = np.asarray(a[k], dtype=np.float64)
            y = np.asarray(b[k], dtype=np.float64)
            assert np.array_equal(np.nan_to_num(x, nan=-999.0),
                                  np.nan_to_num(y, nan=-999.0)), k


def test_same_source_auroc_against_brute_force():
    rng = np.random.default_rng(13)
    n = 160
    y = (rng.random(n) < 0.35).astype(int)
    src = np.array(["S%d" % int(x) for x in rng.integers(0, 5, size=n)])
    scores = np.round(rng.normal(size=n) + y * 0.8, 2)  # ties present
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    # brute force same-source pairs
    num = 0.0
    den = 0
    for i in pos:
        for j in neg:
            if src[i] == src[j]:
                den += 1
                if scores[i] > scores[j]:
                    num += 1.0
                elif scores[i] == scores[j]:
                    num += 0.5
    brute = num / den
    got = C.fast_same_source_point(scores, list(src), pos, neg)
    assert abs(got - brute) < 1e-15
    # weighted bootstrap single draw against brute force with multiplicity
    counts = np.zeros((8, n))
    rng2 = np.random.default_rng(99)
    for b in range(8):
        idx = rng2.integers(0, n, size=n)
        counts[b] = np.bincount(idx, minlength=n)
    cT = np.ascontiguousarray(counts.T)
    prep = C.prepare_same_source(scores, list(src), pos, neg)
    boot = C.boot_same_source_auc(prep, cT)
    for b in range(8):
        w = counts[b]
        num_b = 0.0
        den_b = 0.0
        for i in pos:
            for j in neg:
                if src[i] == src[j]:
                    wp = w[i] * w[j]
                    den_b += wp
                    if scores[i] > scores[j]:
                        num_b += wp
                    elif scores[i] == scores[j]:
                        num_b += 0.5 * wp
        assert abs(boot[b] - num_b / den_b) < 1e-12


def test_count_band_and_band_source_auroc_against_brute_force():
    rng = np.random.default_rng(41)
    n = 90
    y = (rng.random(n) < 0.4).astype(int)
    src = np.array(["S%d" % int(x) for x in rng.integers(0, 4, size=n)])
    counts_imgs = rng.integers(1, 60, size=n)
    # derive band keys exactly as the protocol bands (with '1' for single image)
    def band(v):
        return C.count_band(int(v))
    bands = np.array([band(v) for v in counts_imgs])
    keys_cnt = [str(b) for b in bands]
    keys_cntsrc = ["%s||%s" % (bands[i], src[i]) for i in range(n)]
    scores = np.round(rng.normal(size=n) + y * 0.7, 2)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    for keys in (keys_cnt, keys_cntsrc):
        num = 0.0
        den = 0
        for i in pos:
            for j in neg:
                if keys[i] == keys[j]:
                    den += 1
                    if scores[i] > scores[j]:
                        num += 1.0
                    elif scores[i] == scores[j]:
                        num += 0.5
        brute = num / den
        got = C.fast_matched_point(scores, keys, pos, neg)
        assert abs(got - brute) < 1e-15
        # weighted bootstrap single draw vs brute force
        counts = np.zeros((6, n))
        rng2 = np.random.default_rng(77)
        for b in range(6):
            idx = rng2.integers(0, n, size=n)
            counts[b] = np.bincount(idx, minlength=n)
        cT = np.ascontiguousarray(counts.T)
        boot = C.boot_matched_auc(
            C.prepare_matched(scores, keys, pos, neg), cT)
        for b in range(6):
            w = counts[b]
            nb, db = 0.0, 0.0
            for i in pos:
                for j in neg:
                    if keys[i] == keys[j]:
                        wp = w[i] * w[j]
                        db += wp
                        if scores[i] > scores[j]:
                            nb += wp
                        elif scores[i] == scores[j]:
                            nb += 0.5 * wp
            assert abs(boot[b] - nb / db) < 1e-12
    # band edges
    assert C.count_band(1) == "1"
    assert C.count_band(2) == "2-5" and C.count_band(5) == "2-5"
    assert C.count_band(6) == "6-10" and C.count_band(10) == "6-10"
    assert C.count_band(11) == "11-20" and C.count_band(20) == "11-20"
    assert C.count_band(21) == "21-40" and C.count_band(40) == "21-40"
    assert C.count_band(41) == "41+"


def test_bootstrap_auroc_against_sklearn():
    rng = np.random.default_rng(17)
    n = 70
    y = (rng.random(n) < 0.4).astype(int)
    scores = np.round(rng.normal(size=n) + y * 0.5, 2)
    bio = (rng.random(n) < 0.5).astype(int)
    pos = np.flatnonzero(y == 1)
    allneg = np.flatnonzero(y == 0)
    ret = np.flatnonzero((y == 0) & (bio == 1))
    rem = np.flatnonzero((y == 0) & (bio == 0))
    B = 25
    counts = C.bootstrap_counts(n, B, seed=20261220)
    cT = np.ascontiguousarray(counts.T)
    got = C.auroc_three_subsets(cT, scores, pos, allneg, ret, rem)
    for b in range(B):
        idx = np.repeat(np.arange(n), counts[b].astype(int))
        yb = y[idx]
        sb = scores[idx]
        assert abs(got["all_neg"][b]
                   - roc_auc_score(yb, sb)) < 1e-12
        rmask = np.isin(idx, ret)
        assert abs(got["retained_neg"][b]
                   - roc_auc_score(yb[rmask | (yb == 1)],
                                   sb[rmask | (yb == 1)])) < 1e-12
        mmask = np.isin(idx, rem)
        assert abs(got["removed_neg"][b]
                   - roc_auc_score(yb[mmask | (yb == 1)],
                                   sb[mmask | (yb == 1)])) < 1e-12
    b_one = C.boot_auc_plain(cT, scores, pos, ret)
    for b in range(B):
        idx = np.repeat(np.arange(n), counts[b].astype(int))
        yb = y[idx]
        sb = scores[idx]
        rmask = np.isin(idx, ret)
        assert abs(b_one[b] - roc_auc_score(yb[rmask | (yb == 1)],
                                            sb[rmask | (yb == 1)])) < 1e-12


def _fake_per_partition(cohort, n_draws=2, seed=23):
    rng = np.random.default_rng(seed)
    npat = cohort["n_patients"]
    y = cohort["patient_label"]
    bio = cohort["patient_biopsied"]
    per = {}
    for salt in C.PARTITIONS:
        rec = {"scores_A": {}, "scores_C": {}, "scores_S": {},
               "scores_Simg": {}, "scores_B": {}, "scores_Cbio": {},
               "fold_thresholds_A": {}}
        for cell in C.CELLS:
            base = y * 0.8 + rng.normal(size=npat)
            rec["scores_A"][cell] = base
            rec["scores_C"][cell] = base + rng.normal(0, 0.4, size=npat)
            rec["scores_B"][cell] = np.where(
                bio == 1, base + rng.normal(0, 0.2, size=npat), np.nan)
            rec["scores_Cbio"][cell] = np.where(
                bio == 1, base + rng.normal(0, 0.2, size=npat), np.nan)
            rec["scores_S"][cell] = np.stack([
                base + rng.normal(0, 0.2, size=npat)
                for _ in range(n_draws)])
            rec["scores_Simg"][cell] = np.stack([
                base + rng.normal(0, 0.2, size=npat)
                for _ in range(n_draws)])
            rec["fold_thresholds_A"][cell] = [0.5] * C.N_FOLDS
        per[salt] = rec
    return per


def test_assemble_schema_and_bootstrap_ci():
    records, _, cohort = make_cohort(seed=29, n_patients=60, dim=4)
    per = _fake_per_partition(cohort, n_draws=2)
    n_boot = 12
    doc = C.assemble_results(cohort, per, 2, n_boot=n_boot, seed=20261220,
                             workers=1)
    for key in ("counts", "n_draws", "cells", "reading_rules", "bootstrap",
                "sources", "bag_size", "fixed_cutoff", "training_counts"):
        assert key in doc
    assert "count_check" in doc["reading_rules"]
    assert "count_bands" in doc["counts"]
    assert "by_band_group" in doc["counts"]["count_bands"]
    assert "by_band_source_group" in doc["counts"]["count_bands"]
    assert "realised_negative_images" in doc["training_counts"]
    assert doc["n_draws"] == 2
    assert set(doc["cells"].keys()) == set(C.CELLS)
    for cell in C.CELLS:
        assert set(doc["cells"][cell].keys()) == set(C.ESTIMANDS)
        for est in C.ESTIMANDS:
            e = doc["cells"][cell][est]
            assert set(e.keys()) == {"point", "ci_lo", "ci_hi",
                                     "per_partition"}
            assert len(e["per_partition"]) == 10
    # recompute gap_A point from stored per_partition? point must equal mean of
    # non-None per-partition values
    for cell in C.CELLS:
        e = doc["cells"][cell]["gap_A"]
        assert abs(e["point"] - float(np.mean(e["per_partition"]))) < 1e-12
    # fixed cutoff keys per cell
    for cell in C.CELLS:
        fc = doc["fixed_cutoff"][cell]
        for k in ("sensitivity", "specificity_all", "specificity_retained",
                  "mean_cutoff", "per_partition_cutoffs"):
            assert k in fc
        assert len(fc["per_partition_cutoffs"]) == 10
        assert all(len(x) == 5 for x in fc["per_partition_cutoffs"])
    # training counts per arm
    assert set(doc["training_counts"]["arms"].keys()) == {
        "A", "C", "S", "Simg"}
    # aggregate-only guard (no forbidden patient-level keys)
    assert E.assert_aggregate_only(doc) == []
    # tables render
    txt = C.render_tables_md(doc)
    assert "Reading rules" in txt and "gap_A" in txt


def test_schema_scores_npz_and_merge_shards(tmp_path):
    records, _, cohort = make_cohort(seed=31, n_patients=50, dim=4)
    per = _fake_per_partition(cohort, n_draws=2)
    shards = []
    for enc in C.BACKBONES:
        for salt in C.PARTITIONS:
            cells_enc = [enc + "__max", enc + "__mean"]
            rec = per[salt]
            idx_cells = [C.CELLS.index(c) for c in cells_enc]
            sh = {
                "patient_ids": list(cohort["patient_ids"]),
                "encoder": enc, "partition": salt, "cells": cells_enc,
                "scores_A": np.stack([rec["scores_A"][c]
                                      for c in cells_enc]),
                "scores_C": np.stack([rec["scores_C"][c]
                                      for c in cells_enc]),
                "scores_S": np.stack([rec["scores_S"][c]
                                      for c in cells_enc]),
                "scores_Simg": np.stack([rec["scores_Simg"][c]
                                         for c in cells_enc]),
                "scores_B": np.stack([rec["scores_B"][c]
                                      for c in cells_enc]),
                "scores_Cbio": np.stack([rec["scores_Cbio"][c]
                                         for c in cells_enc]),
                "fold_thresholds_A": np.full((2, C.N_FOLDS), 0.5),
            }
            shards.append(sh)
    merged = C.merge_shards(shards, cohort)
    assert set(merged.keys()) == set(C.PARTITIONS)
    for salt in C.PARTITIONS:
        for cell in C.CELLS:
            assert np.array_equal(merged[salt]["scores_A"][cell],
                                  per[salt]["scores_A"][cell])
    # save/load schema npz
    p = tmp_path / "r1_scores.npz"
    info = C.save_schema_scores_npz(p, cohort, merged, 2)
    assert info["bytes"] > 0
    loaded = C.load_schema_scores_npz(p)
    assert loaded["patient_ids"] == cohort["patient_ids"]
    assert loaded["cells"] == list(C.CELLS)
    assert loaded["partitions"] == list(C.PARTITIONS)
    assert loaded["scores_A"].shape == (6, 10, cohort["n_patients"])
    assert loaded["scores_S"].shape == (6, 10, 2, cohort["n_patients"])
    assert loaded["scores_A"].dtype == np.float64
    # no labels / source / biopsy keys in the schema npz
    with np.load(str(p), allow_pickle=False) as z:
        for forbidden in ("label", "labels", "source", "biopsied",
                          "patient_label"):
            assert forbidden not in z.files


def test_realised_negative_images_and_per_partition_cutoffs():
    records, _, cohort = make_cohort(seed=37, n_patients=120, dim=4)
    salt = "p0-r1-split-01"
    plan = C.build_partition_plan(cohort, salt, 2)
    tc = C.summarize_training_counts(cohort, {salt: plan})
    real = tc["realised_negative_images"]
    assert salt in real
    for f in range(5):
        fr = plan["folds"][f]
        got = real[salt]["folds"][str(f)]
        assert got["C"] == fr["counts_C"]["n_negative_images"]
        assert got["S"] == [r["n_negative_images"]
                            for r in fr["counts_S_per_draw"]]
        assert got["Simg"] == [r["n_negative_images"]
                               for r in fr["counts_Simg_per_draw"]]
    assert "overall" in real
    assert "pct_diff_Simg_vs_C" in real["overall"]
    per = _fake_per_partition(cohort, n_draws=2)
    fc = C.compute_fixed_cutoff(cohort, per)
    for cell in C.CELLS:
        assert len(fc[cell]["per_partition_cutoffs"]) == 10
        for pi, s in enumerate(C.PARTITIONS):
            assert fc[cell]["per_partition_cutoffs"][pi] == [
                float(x) for x in per[s]["fold_thresholds_A"][cell]]
    # count band counts sum to the number of patients
    for label, d in C.compute_counts(cohort)["count_bands"][
            "by_band_group"].items():
        assert d["total"] == (d["positive"] + d["retained_negative"]
                              + d["removed_negative"])
    assert sum(d["total"] for d in C.compute_counts(cohort)[
        "count_bands"]["by_band_group"].values()) == cohort["n_patients"]


def test_missing_confirm_type_loader(tmp_path):
    import csv
    meta = tmp_path / "metadata.csv"
    with open(meta, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["patient_id", "image_id", "target", "confirm_type",
                    "attribution"])
        w.writerow(["P1", "I1", "1", "histopathology", "SRC1"])
        w.writerow(["P2", "I2", "0", "", "SRC1"])
    layout = {"format": "csv",
              "columns": {"patient_id": "patient_id", "img_id": "image_id",
                          "label": "target", "confirm_type": "confirm_type",
                          "source": "attribution"}}
    rows = __import__("r1b_kernel")._read_metadata(meta, layout)
    assert rows[0]["biopsied"] == 1 and rows[0]["label"] == 1
    assert rows[1]["biopsied"] == 0 and rows[1]["confirm_missing"] == 1
    assert rows[1]["source"] == "SRC1"


@pytest.mark.skipif(not os.environ.get("R1B_PAD_INPUT_ROOT"),
                    reason="PAD dataset mounted only on the VM kernel")
def test_pad_reproduction_if_mounted():
    import r1b_kernel as K
    embed = {
        "header": HEADER, "pad_metadata_pin": PAD_PINS_LOCAL["metadata"],
        "pad_feature_pin": PAD_PINS_LOCAL["dinov2ref"],
        "expected_gap_A": 0.10204131197633401,
        "expected_gap_C": 0.03319481515523185,
        "expected_gap_A_6dp": "0.102041",
        "expected_gap_C_6dp": "0.033195",
    }
    os.environ["R1B_INPUT_ROOT"] = os.environ["R1B_PAD_INPUT_ROOT"]
    os.environ["R1B_WORK_DIR"] = os.environ["R1B_PAD_WORK_ROOT"]
    assert K.run_pad_repro(embed) == 0


PAD_PINS_LOCAL = {
    "metadata": {"bytes": 316209,
                 "sha256": "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"},
    "dinov2ref": {"bytes": 7072020,
                  "sha256": "becf7696a3b45ac25030a3654e0645bdbbe9d800e7361bdbac1c3f3311f37632"},
}
