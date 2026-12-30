#!/usr/bin/env python3
"""Tests for the independent PROTOCOL-R1 recheck (p0-r1c).

Run:  python3 -m pytest scripts/paper0/p0-r1c/test_recheck.py -q
Synthetic fixtures only; no dataset content.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recheck_core as rc
import synthetic_fixture as sf


# --------------------------------------------------------------------------
# independent math checks
# --------------------------------------------------------------------------
def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = 40
        y = (rng.random(n) < 0.3).astype(int)
        if y.sum() == 0 or y.sum() == n:
            continue
        s = np.round(rng.normal(size=n), 1)  # ties
        pos = y == 1
        neg = y == 0
        ours = rc.auroc_rank(s, pos, neg)
        ref = roc_auc_score(y, s)
        assert abs(ours - ref) < 1e-12


def test_same_source_auroc_matches_brute_force():
    rng = np.random.default_rng(5)
    n = 45
    y = (rng.random(n) < 0.35).astype(int)
    s = np.round(rng.normal(size=n), 1)
    src = np.array(rng.choice(["a", "b", "c", "d"], size=n), dtype=object)
    pos = y == 1
    neg = y == 0
    ours = rc.src_auroc_rank(s, pos, neg, src)
    num = 0.0
    den = 0
    for i in range(n):
        if not pos[i]:
            continue
        for j in range(n):
            if not neg[j] or src[i] != src[j]:
                continue
            den += 1
            if s[i] > s[j]:
                num += 1.0
            elif s[i] == s[j]:
                num += 0.5
    assert abs(ours - num / den) < 1e-12


def test_weighted_bootstrap_matches_sklearn_resampling():
    rng = np.random.default_rng(11)
    n = 30
    y = (rng.random(n) < 0.4).astype(int)
    if y.sum() in (0, n):
        y[0] = 0
        y[1] = 1
    s = np.round(rng.normal(size=n), 2)
    pos = y == 1
    neg = y == 0
    W = rc.build_bootstrap_weights(n, seed=20261220, draws=40)
    vec, _, _ = rc._weighted_auc_parts(s, pos, neg, W, chunk=10)
    # reproduce the exact protocol draw sequence and compare with sklearn
    r = np.random.default_rng(20261220)
    for b in range(40):
        idx = r.integers(0, n, n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            assert np.isnan(vec[b])
        else:
            ref = roc_auc_score(yb, s[idx])
            assert abs(vec[b] - ref) < 1e-12, (b, vec[b], ref)


def test_weighted_same_source_matches_sklearn_with_counts():
    rng = np.random.default_rng(13)
    n = 35
    y = (rng.random(n) < 0.4).astype(int)
    s = np.round(rng.normal(size=n), 1)
    src = np.array(rng.choice(["a", "b"], size=n), dtype=object)
    pos = y == 1
    neg = y == 0
    neg_ret = neg & (rng.random(n) < 0.6)
    neg_rem = neg & ~neg_ret
    W = rc.build_bootstrap_weights(n, seed=20261220, draws=25)
    out = rc.weighted_auc_bundle(s, pos, neg_ret, neg_rem, src, W, same_source=True, chunk=8)
    r = np.random.default_rng(20261220)
    for b in range(25):
        idx = r.integers(0, n, n)
        # brute-force weighted same-source pooled pairs via counts
        w = np.bincount(idx, minlength=n).astype(float)
        num = 0.0
        den = 0.0
        for i in np.flatnonzero(pos):
            for j in np.flatnonzero(neg_ret | neg_rem):
                if src[i] != src[j]:
                    continue
                den += w[i] * w[j]
                if s[i] > s[j]:
                    num += w[i] * w[j]
                elif s[i] == s[j]:
                    num += 0.5 * w[i] * w[j]
        if den > 0:
            assert abs(out["src_all"][b] - num / den) < 1e-12
        # plain all negatives pooled
        num2 = 0.0
        den2 = 0.0
        for i in np.flatnonzero(pos):
            for j in np.flatnonzero(neg_ret | neg_rem):
                den2 += w[i] * w[j]
                if s[i] > s[j]:
                    num2 += w[i] * w[j]
                elif s[i] == s[j]:
                    num2 += 0.5 * w[i] * w[j]
        if den2 > 0:
            assert abs(out["auc_all"][b] - num2 / den2) < 1e-12


# --------------------------------------------------------------------------
# partition, sampler and membership checks
# --------------------------------------------------------------------------
def test_partition_hash_rule():
    pid = "SYN_P0001"
    salt = "p0-r1-split-03"
    h = hashlib.sha256((salt + "|" + pid).encode()).hexdigest()
    assert rc.fold_of(pid, salt) == int(h, 16) % 5
    assert 0 <= rc.fold_of(pid, salt) <= 4


def test_no_test_patient_in_training_guard():
    assert rc.check_no_test_in_training([1, 2], [3, 4]) is True
    with pytest.raises(AssertionError):
        rc.check_no_test_in_training([1, 2], [2, 3])




# --------------------------------------------------------------------------
# amendment 1: same image-count band and band+source checks
# --------------------------------------------------------------------------
def test_band_index_boundaries():
    x = np.array([1, 2, 5, 6, 10, 11, 20, 21, 40, 41, 100])
    b = rc.band_index_array(x)
    assert b.tolist() == [-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert rc.BAND_LABELS == ["2-5", "6-10", "11-20", "21-40", "41+"]


def _band_source_ids(n_images, src):
    b = rc.band_index_array(n_images)
    names = sorted(set(src.tolist()))
    code = {s: i for i, s in enumerate(names)}
    sc = np.array([code[s] for s in src.tolist()])
    return b, np.where(b >= 0, b * max(1, len(names)) + sc, -1)


def test_count_matched_point_matches_bruteforce():
    rng = np.random.default_rng(31)
    n = 70
    y = (rng.random(n) < 0.35).astype(int)
    scores = np.round(rng.normal(size=n), 2)
    n_images = rng.integers(1, 60, n)
    src = np.array(rng.choice(["s1", "s2", "s3"], size=n), dtype=object)
    pos = y == 1
    neg_all = y == 0
    neg_ret = neg_all & (rng.random(n) < 0.6)
    neg_rem = neg_all & ~neg_ret
    band, bsrc = _band_source_ids(n_images, src)
    for group_ids in (band, bsrc):
        got = rc.matched_point_bundle(scores, pos, neg_ret, neg_rem, group_ids)
        for name, neg_mask in (("all", neg_all), ("ret", neg_ret)):
            num = 0.0
            den = 0
            for i in np.flatnonzero(pos):
                for j in np.flatnonzero(neg_mask):
                    if group_ids[i] < 0 or group_ids[i] != group_ids[j]:
                        continue
                    den += 1
                    if scores[i] > scores[j]:
                        num += 1.0
                    elif scores[i] == scores[j]:
                        num += 0.5
            ref = num / den if den else float("nan")
            assert (np.isnan(ref) and np.isnan(got[name])) or abs(got[name] - ref) < 1e-12
    # no eligible pair -> NaN (band under 2 images excluded)
    b1 = rc.band_index_array(np.ones(n, dtype=int))
    assert np.isnan(rc.matched_point_bundle(scores, pos, neg_ret, neg_rem, b1)["all"])


def test_count_matched_weighted_matches_bruteforce():
    rng = np.random.default_rng(37)
    n = 55
    y = (rng.random(n) < 0.4).astype(int)
    scores = np.round(rng.normal(size=n), 1)
    n_images = rng.integers(1, 50, n)
    src = np.array(rng.choice(["s1", "s2"], size=n), dtype=object)
    pos = y == 1
    neg_all = y == 0
    neg_ret = neg_all & (rng.random(n) < 0.65)
    neg_rem = neg_all & ~neg_ret
    band, bsrc = _band_source_ids(n_images, src)
    W = rc.build_bootstrap_weights(n, seed=20261220, draws=18)
    for group_ids in (band, bsrc):
        out = rc.weighted_matched_bundle(scores, pos, neg_ret, neg_rem, W, group_ids, chunk=5)
        r = np.random.default_rng(20261220)
        for b in range(18):
            idx = r.integers(0, n, n)
            w = np.bincount(idx, minlength=n).astype(float)
            for name, neg_mask in (("all", neg_all), ("ret", neg_ret)):
                num = 0.0
                den = 0.0
                for i in np.flatnonzero(pos):
                    for j in np.flatnonzero(neg_mask):
                        if group_ids[i] < 0 or group_ids[i] != group_ids[j]:
                            continue
                        wij = w[i] * w[j]
                        den += wij
                        if scores[i] > scores[j]:
                            num += wij
                        elif scores[i] == scores[j]:
                            num += 0.5 * wij
                got = out[name][b]
                if den == 0:
                    assert np.isnan(got)
                else:
                    assert abs(got - num / den) < 1e-12


# module-scoped fast fixture for planted-error tests
@pytest.fixture(scope="module")
def fast_fixture(tmp_path_factory):
    d = tmp_path_factory.mktemp("p0r1c_fast")
    info = sf.make_fixture(str(d / "fix"), n_pos=10, n_ret=10, n_rem=20,
                           seed=7, scores_seed=11, boot_draws=150)
    state = rc.build_cohort(rc.load_metadata(info["meta"]))
    return {"info": info, "state": state, "boot_draws": 150}


def _run(fixture, mutate=None, boot_draws=None, tag="run"):
    info = fixture["info"]
    tmp = tempfile.mkdtemp(prefix=f"p0r1c_{tag}_")
    paths = {}
    for key in ("meta", "scores", "results"):
        dst = os.path.join(tmp, os.path.basename(info[key]))
        shutil.copyfile(info[key], dst)
        paths[key] = dst
    if mutate is not None:
        mutate(paths, fixture)
    out_dir = os.path.join(tmp, "out")
    out = rc.run_recheck(paths["scores"], paths["results"], paths["meta"],
                         out_dir, synthetic=True,
                         boot_draws=fixture["boot_draws"] if boot_draws is None
                         else boot_draws)
    return out, paths, out_dir


def _load_json(p):
    with open(p) as f:
        return json.load(f)


def _save_json(p, obj):
    with open(p, "w") as f:
        json.dump(obj, f, indent=1)


def _fails_by_category(out):
    return {f.get("category") for f in out["fails"]}


def test_fast_fixture_baseline_passes(fast_fixture):
    out, _, out_dir = _run(fast_fixture, tag="baseline")
    assert out["verdict"] == "PASS", [f["check"] for f in out["fails"][:5]]
    assert out["summary"]["n_fail"] == 0
    assert out["summary"]["n_pass"] > 3500
    assert os.path.exists(os.path.join(out_dir, "recheck.json"))
    assert os.path.exists(os.path.join(out_dir, "recheck.md"))


def test_full_protocol_5000_draws_passes_once():
    # one fixture at the exact protocol bootstrap size (5,000 draws)
    with tempfile.TemporaryDirectory(prefix="p0r1c_full_") as tmp:
        info = sf.make_fixture(tmp, n_pos=8, n_ret=8, n_rem=16, seed=19,
                               scores_seed=23, boot_draws=rc.BOOT_DRAWS)
        out = rc.run_recheck(info["scores"], info["results"], info["meta"],
                             os.path.join(tmp, "out"), synthetic=True,
                             boot_draws=rc.BOOT_DRAWS)
        assert out["verdict"] == "PASS", [f["check"] for f in out["fails"][:5]]
        assert out["summary"]["n_fail"] == 0
        assert out["bootstrap"]["draws"] == 5000
        md = open(os.path.join(tmp, "out", "recheck.md")).read()
        assert "## FAILURES (all first)" in md
        assert "SYN_P" not in md  # no patient ids in output


def test_csv_metadata_loader_matches_npz(fast_fixture):
    info = fast_fixture["info"]
    m_npz = rc.load_metadata(info["meta"])
    m_csv = rc.load_metadata(info["meta_csv"])
    for k in ("image_id", "patient_id", "target", "biopsied", "confirm_type", "source"):
        assert list(m_npz[k]) == list(m_csv[k])
    # csv run also passes
    tmp = tempfile.mkdtemp(prefix="p0r1c_csv_")
    out = rc.run_recheck(info["scores"], info["results"], info["meta_csv"],
                         os.path.join(tmp, "out"), synthetic=True,
                         boot_draws=fast_fixture["boot_draws"])
    assert out["verdict"] == "PASS"


def test_sampler_invariants(fast_fixture):
    state = fast_fixture["state"]
    n = len(state["patients"])
    for part in (rc.PARTITIONS[0], rc.PARTITIONS[5]):
        folds = rc.partition_folds(state["patients"], part)
        for f in range(5):
            _, pos_c, neg_c = rc.arm_c_training_components(state, part, f)
            k = int(neg_c.sum())
            test_idx = set(np.flatnonzero(folds == f).tolist())
            train_neg = set(np.flatnonzero((folds != f) & state["neg"]).tolist())
            for d in range(3):
                drawn = rc.draw_patients_for_s(state, part, f, d)
                assert len(drawn) == k
                assert set(drawn.tolist()).issubset(train_neg)
                assert not (set(drawn.tolist()) & test_idx)
                # all drawn are negative and distinct
                assert state["neg"][drawn].all()
                assert len(set(drawn.tolist())) == len(drawn)
                sel, total = rc.draw_simg_selection(state, part, f, d)
                assert len(sel) == k
                # same drawn patient set as Arm S
                assert set(sel.keys()) == set(drawn.tolist())
                c_neg_img = int(state["n_biopsied_images"][neg_c].sum())
                assert total <= c_neg_img
                s_total = int(state["n_images"][drawn].sum())
                assert total <= s_total
                for di, rows in sel.items():
                    assert len(rows) <= state["n_images"][di]
                    assert set(rows).issubset(set(state["pat_images"][di]))
                    assert len(rows) == len(set(rows))




# --------------------------------------------------------------------------
# exact Arm S and S-img random steps from p0-r1b report section 3 text
# --------------------------------------------------------------------------
def _ref_draw_s(state, partition, fold, draw):
    folds = rc.partition_folds(state["patients"], partition)
    train = folds != fold
    _, _, neg_bio_train = rc.arm_c_training_components(state, partition, fold)
    k = int(neg_bio_train.sum())
    cand = sorted(state["patients"][i]
                  for i in np.flatnonzero(train & state["neg"]).tolist())
    n = len(cand)
    seed_hex = hashlib.sha256(
        f"p0-r1|{partition}|{fold}|{draw}".encode()).hexdigest()[:8]
    rng = np.random.default_rng(int(seed_hex, 16))
    arr = list(cand)
    for i in range(k):
        j = int(rng.integers(i, n))
        arr[i], arr[j] = arr[j], arr[i]
    return sorted(arr[:k])


def test_arm_s_partial_fisher_yates_matches_reference_text(fast_fixture):
    state = fast_fixture["state"]
    for part in (rc.PARTITIONS[0], rc.PARTITIONS[4]):
        for f in (0, 3):
            for d in (0, 2):
                ref = _ref_draw_s(state, part, f, d)
                got = rc.draw_patients_for_s(state, part, f, d)
                got_ids = sorted(state["patients"][i] for i in got.tolist())
                assert got_ids == ref


def test_simg_exact_steps_match_reference_text(fast_fixture):
    state = fast_fixture["state"]
    for part in (rc.PARTITIONS[0], rc.PARTITIONS[4]):
        for f in (0, 3):
            for d in (0, 2):
                drawn_ids = _ref_draw_s(state, part, f, d)
                folds = rc.partition_folds(state["patients"], part)
                _, _, neg_bio_train = rc.arm_c_training_components(state, part, f)
                replaced_ids = sorted(state["patients"][i]
                                      for i in np.flatnonzero(neg_bio_train).tolist())
                k = len(replaced_ids)
                seed_hex = hashlib.sha256(
                    f"p0-r1|{part}|{f}|{d}|simg".encode()).hexdigest()[:8]
                rng = np.random.default_rng(int(seed_hex, 16))
                perm = rng.permutation(k)
                ref_sel = {}
                for i in range(k):
                    d_pid = drawn_ids[i]
                    r_pid = replaced_ids[int(perm[i])]
                    d_i = state["pidx"][d_pid]
                    r_i = state["pidx"][r_pid]
                    cand_rows = sorted(state["pat_images"][d_i],
                                       key=lambda row: str(state["image_id"][row]))
                    allowed = int(state["n_biopsied_images"][r_i])
                    take = min(len(cand_rows), allowed)
                    pos = rng.choice(len(cand_rows), size=take, replace=False)
                    pos_sorted = sorted(int(x) for x in np.asarray(pos).tolist())
                    ref_sel[d_i] = [int(cand_rows[j]) for j in pos_sorted]
                got_sel, total = rc.draw_simg_selection(state, part, f, d)
                assert got_sel == ref_sel
                assert total == sum(len(v) for v in ref_sel.values())


def test_part_a_synthetic_aggregates(fast_fixture, tmp_path):
    out = rc.run_part_a(fast_fixture["info"]["meta"], str(tmp_path), n_draws=3,
                        synthetic=True)
    assert out["checks"]["no_test_patient_in_training"] is True
    assert out["checks"]["n_fold_checks"] == 50
    assert len(out["partitions"]) == 10
    assert out["counts"]["n_patients"]["positive"] == 10
    assert "count_bands" in out["counts"]
    for arm in ("A", "C", "S", "Simg"):
        assert arm in out["training_counts"]
        assert arm in out["training_records"]
    txt = open(os.path.join(str(tmp_path), "part_a.json")).read()
    assert "SYN_P" not in txt and "SYN_IMG" not in txt
    rs = out["realised_summary"]
    assert abs(rs["simg_vs_c_negative_images_pct_diff"]) >= 0
    assert rs["simg_vs_c_flag_gt_5pct"] == (abs(rs["simg_vs_c_negative_images_pct_diff"]) > 5)


def test_reading_rules_met_values_present(fast_fixture):
    out, _, _ = _run(fast_fixture, tag="rules")
    rr = out["recomputed"]["reading_rules"]
    assert isinstance(rr["selection_gap_replicates"], bool)
    assert isinstance(rr["training_dependence_replicates"], bool)
    assert isinstance(rr["feasibility_gate_passed"], bool)
    assert 0 <= rr["selection_partitions_same_sign"] <= 10


# --------------------------------------------------------------------------
# planted errors: each must be caught (recheck FAIL with the right category)
# --------------------------------------------------------------------------
def plant_estimand_point(paths, fx):
    r = _load_json(paths["results"])
    r["cells"][rc.PRIMARY_CELL]["gap_A"]["point"] += 0.0123
    _save_json(paths["results"], r)


def plant_estimand_ci(paths, fx):
    r = _load_json(paths["results"])
    r["cells"][rc.PRIMARY_CELL]["gap_A"]["ci_hi"] -= 0.02
    _save_json(paths["results"], r)


def plant_per_partition(paths, fx):
    r = _load_json(paths["results"])
    r["cells"]["clip__mean"]["gap_C"]["per_partition"][4] += 0.02
    _save_json(paths["results"], r)


def plant_reading_rule(paths, fx):
    r = _load_json(paths["results"])
    r["reading_rules"]["selection_gap_replicates"] = \
        not r["reading_rules"]["selection_gap_replicates"]
    _save_json(paths["results"], r)


def plant_training_counts(paths, fx):
    r = _load_json(paths["results"])
    r["training_counts"]["A"]["mean_over_partitions"]["negative_patients"] += 3
    _save_json(paths["results"], r)


def plant_training_leak_counts(paths, fx):
    r = _load_json(paths["results"])
    r["training_counts"]["A"]["mean_over_partitions"]["patients"] = \
        len(fx["state"]["patients"])
    _save_json(paths["results"], r)


def plant_bag_size(paths, fx):
    r = _load_json(paths["results"])
    r["bag_size"]["auc_all"]["point"] += 0.05
    _save_json(paths["results"], r)


def plant_fixed_cutoff(paths, fx):
    r = _load_json(paths["results"])
    r["fixed_cutoff"][rc.PRIMARY_CELL]["sensitivity"] = \
        1.0 - r["fixed_cutoff"][rc.PRIMARY_CELL]["sensitivity"] + 0.1
    _save_json(paths["results"], r)


def plant_counts(paths, fx):
    r = _load_json(paths["results"])
    r["counts"]["n_patients"]["positive"] += 1
    _save_json(paths["results"], r)


def plant_n_draws(paths, fx):
    r = _load_json(paths["results"])
    r["n_draws"] += 1
    _save_json(paths["results"], r)


def plant_bootstrap_seed(paths, fx):
    r = _load_json(paths["results"])
    r["bootstrap"]["seed"] = 1
    _save_json(paths["results"], r)


def plant_membership_leak(paths, fx):
    r = _load_json(paths["results"])
    state = fx["state"]
    pid = state["patients"][0]
    i = state["pidx"][pid]
    true_fold = int(rc.fold_of(pid, rc.PARTITIONS[0]))
    r["partition_membership"] = {
        rc.PARTITIONS[0]: {"folds": {pid: (true_fold + 1) % 5}}}
    _save_json(paths["results"], r)


def plant_source_ignored(paths, fx):
    r = _load_json(paths["results"])
    for cell in rc.CELLS:
        c = r["cells"][cell]
        for arm in rc.ARMS_ALL:
            c[f"src_auc_all_{arm}"] = copy.deepcopy(c[f"auc_all_{arm}"])
            c[f"src_auc_retained_{arm}"] = copy.deepcopy(c[f"auc_retained_{arm}"])
            c[f"src_gap_{arm}"] = copy.deepcopy(c[f"gap_{arm}"])
        c["src_gap_Simg_minus_C"] = copy.deepcopy(c["gap_Simg_minus_C"])
    _save_json(paths["results"], r)


def plant_scores_tamper(paths, fx):
    z = np.load(paths["scores"], allow_pickle=True)
    data = {k: z[k] for k in z.files}
    arr = data["scores_A"].copy()
    arr[0, 1] = arr[0, 1][::-1]
    data["scores_A"] = arr
    np.savez(paths["scores"], **data)


def plant_bc_nan(paths, fx):
    z = np.load(paths["scores"], allow_pickle=True)
    data = {k: z[k] for k in z.files}
    state = fx["state"]
    nonbio = np.flatnonzero(~state["any_bio"])[0]
    arr = data["scores_B"].copy()
    arr[0, 0, nonbio] = 0.5
    data["scores_B"] = arr
    np.savez(paths["scores"], **data)


def _mutate_meta(paths, fx, mutate_fn):
    z = np.load(paths["meta"], allow_pickle=False)
    cols = {k: np.array([str(x) for x in z[k]], dtype=object)
            if z[k].dtype.kind in ("U", "S", "O") else np.array(z[k])
            for k in z.files}
    mutate_fn(cols)
    save = {}
    for k, v in cols.items():
        if v.dtype.kind == "O":
            save[k] = np.array([str(x) for x in v], dtype=str)
        else:
            save[k] = v
    np.savez(paths["meta"], **save)


def plant_label_flip(paths, fx):
    state = fx["state"]
    pos_i = int(np.flatnonzero(state["pos"])[0])
    pid = state["patients"][pos_i]

    def mut(cols):
        m = cols["patient_id"] == pid
        cols["target"] = cols["target"].astype(int)
        cols["target"][m] = 0
    _mutate_meta(paths, fx, mut)


def plant_biopsy_flip(paths, fx):
    state = fx["state"]
    ret_i = int(np.flatnonzero(state["retained"])[0])
    pid = state["patients"][ret_i]

    def mut(cols):
        m = cols["patient_id"] == pid
        cols["biopsied"] = cols["biopsied"].astype(bool)
        cols["biopsied"][m] = False
        cols["confirm_type"] = cols["confirm_type"].astype(object)
        cols["confirm_type"][m] = "serial imaging"
    _mutate_meta(paths, fx, mut)


def plant_source_flip(paths, fx):
    state = fx["state"]

    def mut(cols):
        cols["source"] = cols["source"].astype(object)
        for pid in state["patients"][:8]:
            m = cols["patient_id"] == pid
            cols["source"][m] = "srcZ"
    _mutate_meta(paths, fx, mut)


def plant_cnt_estimand(paths, fx):
    r = _load_json(paths["results"])
    r["cells"][rc.PRIMARY_CELL]["cnt_gap_A"]["point"] += 0.013
    _save_json(paths["results"], r)


def plant_cntsrc_per_partition(paths, fx):
    r = _load_json(paths["results"])
    r["cells"]["clip__max"]["cntsrc_gap_Simg_minus_C"]["per_partition"][2] -= 0.02
    _save_json(paths["results"], r)


def plant_count_bands(paths, fx):
    r = _load_json(paths["results"])
    bands = r["counts"]["count_bands"]["by_band"]
    label = sorted(bands.keys())[0]
    bands[label]["positive"] += 1
    _save_json(paths["results"], r)


def plant_per_partition_cutoffs(paths, fx):
    r = _load_json(paths["results"])
    cuts = r["fixed_cutoff"][rc.PRIMARY_CELL]["per_partition_cutoffs"]
    for f in range(len(cuts[0])):
        cuts[0][f] = float(cuts[0][f]) + 100.0
    _save_json(paths["results"], r)


def plant_count_reading_rule(paths, fx):
    r = _load_json(paths["results"])
    r["reading_rules"]["count_may_explain_primary_A"] = \
        not r["reading_rules"]["count_may_explain_primary_A"]
    _save_json(paths["results"], r)


PLANTED = [
    ("estimand_point", plant_estimand_point, "estimands"),
    ("estimand_ci", plant_estimand_ci, "estimands"),
    ("per_partition", plant_per_partition, "estimands"),
    ("reading_rule", plant_reading_rule, "reading_rules"),
    ("training_counts", plant_training_counts, "training_counts"),
    ("training_leak_counts", plant_training_leak_counts, "training_counts"),
    ("bag_size", plant_bag_size, "bag_size"),
    ("fixed_cutoff", plant_fixed_cutoff, "fixed_cutoff"),
    ("counts", plant_counts, "counts"),
    ("n_draws", plant_n_draws, "schema"),
    ("bootstrap_seed", plant_bootstrap_seed, "bootstrap"),
    ("membership_leak", plant_membership_leak, "membership"),
    ("source_ignored", plant_source_ignored, "estimands"),
    ("scores_tamper", plant_scores_tamper, "estimands"),
    ("bc_nan_violation", plant_bc_nan, "schema"),
    ("label_flip", plant_label_flip, "counts"),
    ("biopsy_flip", plant_biopsy_flip, "counts"),
    ("source_flip", plant_source_flip, "counts"),
    ("cnt_estimand_point", plant_cnt_estimand, "estimands"),
    ("cntsrc_per_partition", plant_cntsrc_per_partition, "estimands"),
    ("count_bands", plant_count_bands, "counts"),
    ("per_partition_cutoffs", plant_per_partition_cutoffs, "fixed_cutoff"),
    ("count_reading_rule", plant_count_reading_rule, "reading_rules"),
]


@pytest.mark.parametrize("name,mutator,category", PLANTED,
                         ids=[p[0] for p in PLANTED])
def test_planted_error_is_caught(fast_fixture, name, mutator, category):
    out, _, out_dir = _run(fast_fixture, mutate=mutator, tag=name)
    assert out["verdict"] == "FAIL", f"{name}: planted error was not caught"
    assert out["summary"]["n_fail"] > 0
    cats = _fails_by_category(out)
    assert category in cats, f"{name}: expected category {category}, got {cats}"
    md = open(os.path.join(out_dir, "recheck.md")).read()
    assert "## FAILURES (all first)" in md
    first_fail = md.find("1. **")
    assert first_fail >= 0 and first_fail < md.find("## Counts")
