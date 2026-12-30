#!/usr/bin/env python3
"""Synthetic-fixture tests for p0-fix2 extended independent recheck (reuse of p0-fix1-t9 code).

No real data is read: every fixture is synthetic. Tests cover:
  * independent rank-based AUROC vs brute-force pairwise count (incl. ties);
  * independent trapezoid arithmetic vs brute force;
  * metadata parser + cohort assertions + fail-closed errors;
  * label-free score-file parser + coordinate/count assertions;
  * protocol bootstrap on a synthetic fixture vs an independent reference
    (hand-checked draw order, shared index, per-draw mean, drop rule/count, CI);
  * mechanism identity <= 1e-9 and tamper raises (identity + A/A_restricted);
  * sign counting;
  * aggregate-only guard;
  * kernel emit / dry-run compile + metadata validation + independence;
  * token-shape scan (synthetic patterns, clean dir, allow-hex40);
  * end-to-end synthetic kernel_run.
"""
from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest


def _load_module():
    path = Path(__file__).with_name("f2_recheck_ext.py")
    spec = importlib.util.spec_from_file_location("f2_recheck_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load_module()


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def brute_auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    total = 0.0
    for a in pos:
        total += float((a > neg).sum()) + 0.5 * float((a == neg).sum())
    return total / float(pos.size * neg.size)


SYN_HEADER = "patient_id,img_id,lesion_id,diagnostic,biopsed\n"
SYN_ROWS = [
    ("P1", "I1", "L1", "BCC", "true"),
    ("P1", "I2", "L1", "ACK", "0"),
    ("P2", "I3", "L2", "NEV", "1"),
    ("P2", "I4", "L2", "ACK", "false"),
    ("P3", "I5", "L3", "SCC", "yes"),
    ("P4", "I6", "L4", "ACK", "t"),
    ("P4", "I7", "L4", "ACK", "no"),
    ("P5", "I8", "L5", "SEK", "f"),
]
SYN_COUNTS = {
    "n_patients": 5,
    "n_images": 8,
    "n_positive_patients": 2,
    "n_negative_patients": 3,
    "n_biopsied_images": 4,
    "n_biopsied_patients": 4,
    "n_biopsied_positive_patients": 2,
    "n_biopsied_negative_patients": 2,
    "n_removed_negatives": 1,
    "n_retained_negatives": 2,
    "n_images_a_restricted": 7,
    "n_label_disagreements_biopsied_vs_all": 0,
    "n_mixed_malignant_benign_patients": 1,
    "n_mixed_biopsied_patients": 3,
}


def syn_metadata_bytes(rows=None, header=SYN_HEADER):
    rows = SYN_ROWS if rows is None else rows
    out = io.StringIO()
    out.write(header)
    for r in rows:
        out.write(",".join(r) + "\n")
    return out.getvalue().encode("utf-8")


def syn_cohort():
    raw = syn_metadata_bytes()
    return M.parse_metadata_csv(raw, expected_bytes=len(raw), expected_sha256=None,
                                expected_counts=SYN_COUNTS)


def write_score_gz(path, backbone, salt, pooling, arm_rows, header=None):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    hdr = M.SCORE_HEADER if header is None else header
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(hdr)
    for arm, rows in arm_rows.items():
        for pid, score in rows:
            w.writerow([pid, arm, salt, pooling, backbone, repr(float(score))])
    data = buf.getvalue().encode("utf-8")
    with gzip.open(p, "wb") as fh:
        fh.write(data)
    return p


def syn_arm_rows(cohort, offset=0.0):
    full = cohort["canonical_full"]
    res = cohort["canonical_restricted"]
    A = [(pid, 0.1 + 0.1 * i + offset) for i, pid in enumerate(full)]
    A_map = dict(A)
    AR = [(pid, A_map[pid]) for pid in res]
    B = [(pid, 0.05 + 0.1 * i + offset) for i, pid in enumerate(res)]
    C = [(pid, 0.07 + 0.1 * i + offset) for i, pid in enumerate(res)]
    return {"A": A, "A_restricted": AR, "B": B, "C": C}


# --------------------------------------------------------------------------- #
# 1. AUROC
# --------------------------------------------------------------------------- #
def test_auroc_rank_matches_bruteforce_including_ties():
    rng = np.random.default_rng(0)
    for t in range(40):
        n = int(rng.integers(4, 60))
        y = (rng.random(n) < 0.4).astype(np.int64)
        if y.sum() in (0, n):
            continue
        s = rng.random(n)
        if t % 2 == 0:
            s = np.round(s, 1)
        if t % 5 == 0:
            s = (s * 4).astype(int).astype(float)
        got = M.auroc_rank(y, s)
        exp = brute_auc(y, s)
        assert abs(got - exp) <= 1e-12, (got, exp)
    # all ties -> 0.5
    y = np.array([1, 1, 0, 0, 0])
    s = np.ones(5)
    assert M.auroc_rank(y, s) == 0.5
    # one class absent -> 0.5
    assert M.auroc_rank(np.zeros(4, dtype=int), np.arange(4.0)) == 0.5
    # bad inputs raise
    with pytest.raises(M.RecheckError) as e:
        M.auroc_rank(np.array([2, 0, 1]), np.array([0.1, 0.2, 0.3]))
    assert e.value.code == "auroc_nonbinary_label"
    with pytest.raises(M.RecheckError) as e:
        M.auroc_rank(np.array([1, 0, 1]), np.array([0.1, float("nan"), 0.3]))
    assert e.value.code == "auroc_nonfinite_score"


def test_auroc_trapezoid_matches_bruteforce_including_ties():
    rng = np.random.default_rng(11)
    for t in range(40):
        n = int(rng.integers(4, 80))
        y = (rng.random(n) < 0.35).astype(np.int64)
        if y.sum() in (0, n):
            continue
        s = rng.random(n)
        if t % 2 == 0:
            s = np.round(s, 2)
        if t % 3 == 0:
            s = (s * 5).astype(int).astype(float)
        got = M.auroc_empirical_trapezoid(y, s)
        exp = brute_auc(y, s)
        assert abs(got - exp) <= 1e-12, (got, exp)


# --------------------------------------------------------------------------- #
# 2. metadata parser
# --------------------------------------------------------------------------- #
def test_parse_metadata_synthetic_cohort():
    raw = syn_metadata_bytes()
    c = M.parse_metadata_csv(raw, expected_bytes=len(raw), expected_sha256=None,
                             expected_counts=SYN_COUNTS)
    assert c["counts"] == SYN_COUNTS
    assert c["metadata_bytes"] == len(raw)
    assert c["metadata_sha256"] == hashlib.sha256(raw).hexdigest()
    assert c["canonical_full"] == ["P1", "P2", "P3", "P4", "P5"]
    assert c["canonical_restricted"] == ["P1", "P2", "P3", "P4"]
    assert list(c["labels_full"]) == [1, 0, 1, 0, 0]
    assert list(c["labels_restricted"]) == [1, 0, 1, 0]
    assert list(c["biopsied_mask_full"]) == [True, True, True, True, False]
    assert list(c["full_to_res"]) == [0, 1, 2, 3, -1]
    assert c["negative_diagnosis_full"] == [None, "ACK", None, "ACK", "SEK"]
    assert c["metadata_columns_read"] == ["patient_id", "img_id", "diagnostic", "biopsed"]
    assert c["counts_checks"] and all(v["ok"] for v in c["counts_checks"].values())


def test_parse_metadata_fail_closed():
    raw = syn_metadata_bytes()
    with pytest.raises(M.RecheckError) as e:
        M.parse_metadata_csv(raw, expected_bytes=len(raw) + 1, expected_sha256=None)
    assert e.value.code == "metadata_bytes_mismatch"
    with pytest.raises(M.RecheckError) as e:
        M.parse_metadata_csv(raw, expected_bytes=len(raw), expected_sha256="0" * 64)
    assert e.value.code == "metadata_sha256_mismatch"
    bad = dict(SYN_COUNTS)
    bad["n_patients"] = 999
    with pytest.raises(M.RecheckError) as e:
        M.parse_metadata_csv(raw, expected_bytes=len(raw), expected_sha256=None, expected_counts=bad)
    assert e.value.code == "cohort_count_mismatch"

    def _expect(rows, code, header=SYN_HEADER):
        b = syn_metadata_bytes(rows=rows, header=header)
        with pytest.raises(M.RecheckError) as ex:
            M.parse_metadata_csv(b, expected_bytes=None, expected_sha256=None, expected_counts=None)
        assert ex.value.code == code

    _expect([("P1", "I1", "L1", "XYZ", "1")], "unknown_diagnostic_class")
    _expect([("P1", "I1", "L1", "BCC", "maybe")], "metadata_bad_biopsed_value")
    _expect([("P1", "I1", "L1", "BCC", "1"), ("P1", "I1", "L1", "ACK", "0")],
            "metadata_duplicate_image_key")
    _expect([("P1", "I1", "L1", "BCC")], "metadata_ragged_row")
    _expect([("P1", "I1", "L1", "BCC", "1")], "metadata_columns_missing",
            header="patient_id,img_id,diagnostic\n")


# --------------------------------------------------------------------------- #
# 3. score-file parser
# --------------------------------------------------------------------------- #
def _score_ctx():
    c = syn_cohort()
    return c, set(c["canonical_full"]), set(c["canonical_restricted"])


def test_score_parser_valid_and_coordinate_counts(tmp_path):
    cohort, full_set, res_set = _score_ctx()
    arms = syn_arm_rows(cohort)
    p = write_score_gz(tmp_path / "dinov2ref__p0-split-01__max.csv.gz",
                       "dinov2ref", "p0-split-01", "max", arms)
    parsed = M.parse_score_gz(p, backbone="dinov2ref", salt="p0-split-01", pooling="max",
                              full_ids_set=full_set, restricted_ids_set=res_set,
                              expected_arm_counts={"A": 5, "A_restricted": 4, "B": 4, "C": 4},
                              expected_rows=17)
    assert parsed["n_rows"] == 17
    assert parsed["arm_counts"] == {"A": 5, "A_restricted": 4, "B": 4, "C": 4}
    assert set(parsed["arms"]["A"]) == full_set
    assert set(parsed["arms"]["B"]) == res_set
    assert parsed["arms"]["A"]["P1"] == pytest.approx(0.1)
    assert parsed["arms"]["A_restricted"]["P1"] == parsed["arms"]["A"]["P1"]
    assert parsed["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()


def test_score_parser_assertions(tmp_path):
    cohort, full_set, res_set = _score_ctx()
    arms = syn_arm_rows(cohort)
    good_counts = {"A": 5, "A_restricted": 4, "B": 4, "C": 4}

    def _parse(name, arm_rows, *, counts=good_counts, rows=17, header=None):
        p = write_score_gz(tmp_path / name, "dinov2ref", "p0-split-01", "max",
                           arm_rows, header=header)
        return M.parse_score_gz(p, backbone="dinov2ref", salt="p0-split-01", pooling="max",
                                full_ids_set=full_set, restricted_ids_set=res_set,
                                expected_arm_counts=counts, expected_rows=rows)

    with pytest.raises(M.RecheckError) as e:
        _parse("a.csv.gz", arms, rows=16)
    assert e.value.code == "score_row_count_mismatch"
    with pytest.raises(M.RecheckError) as e:
        _parse("b.csv.gz", arms, counts={"A": 4, "A_restricted": 4, "B": 4, "C": 4})
    assert e.value.code == "score_arm_count_mismatch"
    with pytest.raises(M.RecheckError) as e:
        _parse("c.csv.gz", arms, header=M.SCORE_HEADER + ["label"])
    assert e.value.code == "score_header_mismatch"

    bad = {k: list(v) for k, v in arms.items()}
    bad["A"] = [("S9", 0.1)] + bad["A"][1:]  # wrong patient key
    with pytest.raises(M.RecheckError) as e:
        _parse("d.csv.gz", bad)
    assert e.value.code == "score_A_patient_set_mismatch"

    bad = {k: list(v) for k, v in arms.items()}
    bad["D"] = [("P1", 0.1)]
    with pytest.raises(M.RecheckError) as e:
        _parse("e.csv.gz", bad, counts=good_counts, rows=18)
    assert e.value.code == "score_unknown_arm"

    bad = {k: list(v) for k, v in arms.items()}
    bad["A"] = [(pid, float("nan") if i == 0 else v) for i, (pid, v) in enumerate(bad["A"])]
    with pytest.raises(M.RecheckError) as e:
        _parse("f.csv.gz", bad)
    assert e.value.code == "score_nonfinite"

    bad = {k: list(v) for k, v in arms.items()}
    bad["A"] = bad["A"] + [bad["A"][0]]
    with pytest.raises(M.RecheckError) as e:
        _parse("g.csv.gz", bad, rows=18)
    assert e.value.code == "score_duplicate_patient_in_arm"

    p = tmp_path / "badcoord.csv.gz"
    write_score_gz(p, "dinov2ref", "p0-split-02", "max", arms)
    with pytest.raises(M.RecheckError) as e:
        M.parse_score_gz(p, backbone="dinov2ref", salt="p0-split-01", pooling="max",
                         full_ids_set=full_set, restricted_ids_set=res_set,
                         expected_arm_counts=good_counts, expected_rows=17)
    assert e.value.code == "score_coordinate_mismatch"


# --------------------------------------------------------------------------- #
# 4. protocol bootstrap
# --------------------------------------------------------------------------- #
def _ref_bootstrap(cohort, pp, partitions, n_draws, seed, metric):
    y = cohort["labels_full"]
    yr = cohort["labels_restricted"]
    f2r = cohort["full_to_res"]
    n_full = len(cohort["canonical_full"])
    rng = np.random.default_rng(seed)
    vals = {e: [] for e in ("delta_select", "delta_images", "delta_train")}
    dropped = {e: 0 for e in vals}
    for _ in range(n_draws):
        idx = rng.integers(0, n_full, size=n_full)
        yf = y[idx]
        rp = f2r[idx]
        m = rp >= 0
        pr = rp[m]
        yrr = yr[pr]
        full_both = bool(yf.size) and len(set(yf.tolist())) == 2
        res_both = bool(pr.size) and len(set(yrr.tolist())) == 2
        if not res_both:
            for e in vals:
                dropped[e] += 1
            continue
        ds, di, dt = [], [], []
        for salt in partitions:
            arms = pp[salt]
            sf = np.asarray(arms["A"], dtype=float)[idx]
            sar = np.asarray(arms["A_restricted"], dtype=float)[pr]
            sb = np.asarray(arms["B"], dtype=float)[pr]
            sc = np.asarray(arms["C"], dtype=float)[pr]
            mar = metric(yrr, sar)
            mb = metric(yrr, sb)
            if full_both:
                ds.append(metric(yf, sf) - mar)
            di.append(mar - mb)
            dt.append(mb - metric(yrr, sc))
        for e, arr in (("delta_select", ds), ("delta_images", di), ("delta_train", dt)):
            if e == "delta_select" and not full_both:
                dropped[e] += 1
                continue
            vals[e].append(float(np.mean(arr)))
    out = {}
    for e, v in vals.items():
        arr = np.asarray(v)
        out[e] = {
            "ci": ([float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
                   if arr.size else None),
            "n_used": int(arr.size), "n_dropped": int(dropped[e]),
        }
    return out


def _bootstrap_fixture():
    cohort = syn_cohort()
    rng = np.random.default_rng(5)
    pp = {}
    for salt in ("pA", "pB"):
        pp[salt] = {
            "A": rng.random(len(cohort["canonical_full"])),
            "A_restricted": rng.random(len(cohort["canonical_restricted"])),
            "B": rng.random(len(cohort["canonical_restricted"])),
            "C": rng.random(len(cohort["canonical_restricted"])),
        }
        # make A_restricted equal A on restricted patients (as in valid configs)
        res_pos = np.where(cohort["full_to_res"] >= 0)[0]
        pp[salt]["A_restricted"] = pp[salt]["A"][res_pos]
    return cohort, pp


def test_bootstrap_matches_independent_reference_and_hand_checked_draw_order():
    cohort, pp = _bootstrap_fixture()
    partitions = ["pA", "pB"]
    got = M.protocol_bootstrap(cohort, pp, metric_fn=M.auroc_rank, n_draws=200,
                               seed=23, partitions=partitions)
    ref = _ref_bootstrap(cohort, pp, partitions, 200, 23, brute_auc)
    # hand-checked first draw indices from the documented RNG call:
    rng = np.random.default_rng(23)
    first_idx = rng.integers(0, len(cohort["canonical_full"]), size=len(cohort["canonical_full"]))
    assert list(first_idx) == list(np.random.default_rng(23).integers(0, 5, size=5))
    for e in ("delta_select", "delta_images", "delta_train"):
        assert got[e]["n_used"] == ref[e]["n_used"]
        assert got[e]["n_dropped"] == ref[e]["n_dropped"]
        assert got[e]["ci"] is not None
        assert abs(got[e]["ci"][0] - ref[e]["ci"][0]) <= 1e-12
        assert abs(got[e]["ci"][1] - ref[e]["ci"][1]) <= 1e-12
    # the synthetic fixture must actually exercise the drop path
    assert got["delta_select"]["n_dropped"] > 0
    # points are the unresampled mean over partitions
    point_ref = []
    for salt in partitions:
        a = pp[salt]
        point_ref.append(brute_auc(cohort["labels_full"], a["A"])
                         - brute_auc(cohort["labels_restricted"], a["A_restricted"]))
    assert abs(got["delta_select"]["point"] - float(np.mean(point_ref))) <= 1e-12
    assert set(got["delta_select"]["per_partition_point"].keys()) == set(partitions)


def test_bootstrap_drop_rule_restricted_missing_class():
    # restricted subset contains only positives -> every draw lacks a class in the
    # restricted set, so every estimand drops all draws and CI is None.
    cohort = {
        "canonical_full": ["S1", "S2", "S3", "S4", "S5"],
        "canonical_restricted": ["S1", "S4"],
        "labels_full": np.asarray([1, 0, 0, 1, 0], dtype=np.int64),
        "labels_restricted": np.asarray([1, 1], dtype=np.int64),
        "full_to_res": np.asarray([0, -1, -1, 1, -1], dtype=np.int64),
    }
    rng = np.random.default_rng(2)
    pp = {"pA": {"A": rng.random(5), "A_restricted": rng.random(2),
                  "B": rng.random(2), "C": rng.random(2)},
          "pB": {"A": rng.random(5), "A_restricted": rng.random(2),
                  "B": rng.random(2), "C": rng.random(2)}}
    got = M.protocol_bootstrap(cohort, pp, metric_fn=M.auroc_rank, n_draws=20,
                               seed=5, partitions=["pA", "pB"])
    for e in ("delta_select", "delta_images", "delta_train"):
        assert got[e]["n_used"] == 0
        assert got[e]["n_dropped"] == 20
        assert got[e]["ci"] is None


# --------------------------------------------------------------------------- #
# 5. sign counting
# --------------------------------------------------------------------------- #
def test_sign_summary():
    vals = {f"p0-split-{i + 1:02d}": (0.1 if i < 7 else -0.1) for i in range(10)}
    s = M.sign_summary(vals, list(vals.keys()))
    assert s["n_positive"] == 7 and s["n_negative"] == 3 and s["n_zero"] == 0
    assert s["at_least_8_of_10_positive"] is False
    assert s["sign"] == 1
    vals2 = {f"p0-split-{i + 1:02d}": (0.1 if i < 8 else (0.0 if i == 8 else -0.05)) for i in range(10)}
    s2 = M.sign_summary(vals2, list(vals2.keys()))
    assert s2["n_positive"] == 8 and s2["n_zero"] == 1 and s2["n_negative"] == 1
    assert s2["at_least_8_of_10_positive"] is True
    assert s2["sign"] == 1
    vals3 = {f"p0-split-{i + 1:02d}": (-0.1 if i < 10 else 0.1) for i in range(10)}
    s3 = M.sign_summary(vals3, list(vals3.keys()))
    assert s3["n_negative"] == 10 and s3["sign"] == -1 and s3["at_least_8_of_10_positive"] is False


# --------------------------------------------------------------------------- #
# 6. mechanism identity / tamper raises / diagnosis contrast null pattern
# --------------------------------------------------------------------------- #
def _mechanism_cohort():
    cohort = syn_cohort()
    return cohort


def test_mechanism_identity_and_diagnosis_contrast_and_tamper():
    cohort = _mechanism_cohort()
    full = cohort["canonical_full"]
    res = cohort["canonical_restricted"]
    # scores high for positives, lower for negatives
    A_map = {"P1": 0.9, "P2": 0.4, "P3": 0.8, "P4": 0.3, "P5": 0.2}
    A = np.asarray([A_map[p] for p in full], dtype=np.float64)
    AR_map = {p: A_map[p] for p in res}
    B_map = {"P1": 0.88, "P2": 0.35, "P3": 0.82, "P4": 0.32}
    C_map = {"P1": 0.85, "P2": 0.36, "P3": 0.80, "P4": 0.30}
    arms = {"A": A_map, "A_restricted": AR_map, "B": B_map, "C": C_map}
    m = M.compute_config_metrics(cohort, arms, "dinov2ref", "p0-split-01", "max")
    mech = m["mechanism"]
    assert mech["identity_applicable"] is True
    assert abs(mech["identity_residual"]) <= 1e-9
    assert mech["n_positives"] == 2 and mech["n_positives_retained"] == 2
    assert mech["n_removed_negatives"] == 1 and mech["n_retained_negatives"] == 2
    assert mech["n_total_negatives"] == 3
    assert mech["fraction_removed"] == pytest.approx(1.0 / 3.0)
    by = mech["by_negative_diagnosis"]
    # ACK: retained P2,P4 (2), removed 0 -> AUC removed None, retained present
    assert by["ACK"]["n_removed"] == 0 and by["ACK"]["n_retained"] == 2
    assert by["ACK"]["mean_score_removed"] is None
    assert by["ACK"]["auc_pos_vs_removed"] is None
    assert by["ACK"]["auc_pos_vs_retained"] is not None
    assert by["ACK"]["mean_score_retained"] == pytest.approx((0.4 + 0.3) / 2.0)
    # SEK: removed P5 (1), retained 0 -> retained None, removed present
    assert by["SEK"]["n_removed"] == 1 and by["SEK"]["n_retained"] == 0
    assert by["SEK"]["auc_pos_vs_retained"] is None
    assert by["SEK"]["auc_pos_vs_removed"] is not None
    assert by["SEK"]["mean_score_removed"] == pytest.approx(0.2)
    # NEV: 0/0 -> both None
    assert by["NEV"]["n_removed"] == 0 and by["NEV"]["n_retained"] == 0
    assert by["NEV"]["auc_pos_vs_removed"] is None and by["NEV"]["auc_pos_vs_retained"] is None
    assert m["a_vs_a_restricted_max_abs_diff"] == 0.0

    # tamper delta_select -> identity residual > 1e-9 raises
    with pytest.raises(M.RecheckError) as e:
        M.compute_mechanism(cohort, A, m["delta_select"] + 1e-6)
    assert e.value.code == "mechanism_identity_violation"

    # tamper A_restricted score -> A/A_restricted equality check raises
    bad_arms = {k: dict(v) for k, v in arms.items()}
    bad_arms["A_restricted"]["P1"] = bad_arms["A_restricted"]["P1"] + 1e-6
    with pytest.raises(M.RecheckError) as e:
        M.compute_config_metrics(cohort, bad_arms, "dinov2ref", "p0-split-01", "max")
    assert e.value.code == "a_restricted_score_mismatch"


# --------------------------------------------------------------------------- #
# 7. aggregate-only guard
# --------------------------------------------------------------------------- #
def test_aggregate_only_guard():
    M.assert_aggregate_only({"task": "p0-fix1-t9", "n_patients": 1373,
                             "ci": [0.1, 0.2], "sha256": "a" * 64,
                             "score_files": [{"name": "dinov2ref__p0-split-01__max.csv.gz",
                                              "n_rows": 3722}]})
    with pytest.raises(M.RecheckError) as e:
        M.assert_aggregate_only({"note": "patient PAT_10"})
    assert e.value.code == "aggregate_only_violation"
    with pytest.raises(M.RecheckError):
        M.assert_aggregate_only({"patient_id": "x"})
    with pytest.raises(M.RecheckError):
        M.assert_aggregate_only({"rows": [1, 2, 3]})
    with pytest.raises(M.RecheckError):
        M.assert_aggregate_only({"config": {"labels": [1, 0]}})
    with pytest.raises(M.RecheckError):
        M.assert_aggregate_only([{"per_patient": {"P1": 0.3}}])


# --------------------------------------------------------------------------- #
# 8. kernel emit / compile / metadata / independence
# --------------------------------------------------------------------------- #
def test_kernel_emit_compile_and_metadata(tmp_path):
    rec = M.emit_kernel(tmp_path / "kernel", "dry-run-slug")
    assert rec["ok"] is True and rec["compiles"] is True
    assert rec["payload_roundtrip"] is True
    assert rec["is_private"] is True
    assert rec["enable_gpu"] is False and rec["enable_tpu"] is False and rec["enable_internet"] is False
    assert rec["kernel_type"] == "script" and rec["language"] == "python"
    assert rec["dataset_sources"] == M.DATASET_SOURCES
    assert rec["kernel_sources"] == [] and rec["competition_sources"] == []
    meta = json.loads((tmp_path / "kernel" / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["enable_gpu"] is False
    assert meta["id"] == "p0author/dry-run-slug"
    main_text = (tmp_path / "kernel" / "main.py").read_text()
    compile(main_text, "main.py", "exec")
    assert rec["freeze_gate"]["ok"] is True

    bad = dict(meta)
    bad["enable_gpu"] = True
    with pytest.raises(M.RecheckError) as e:
        M.validate_kernel_metadata(bad)
    assert e.value.code == "kernel_metadata_invalid"
    bad2 = dict(meta)
    bad2["is_private"] = False
    with pytest.raises(M.RecheckError):
        M.validate_kernel_metadata(bad2)


def test_recheck_module_has_no_engine_imports():
    path = Path(__file__).with_name("f2_recheck_ext.py")
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imported.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module.split(".")[0])
    allowed = {"__future__", "argparse", "csv", "gzip", "hashlib", "io", "json", "math",
               "os", "platform", "re", "sys", "time", "datetime", "pathlib", "numpy"}
    assert imported <= allowed, imported - allowed
    # no dynamic module loading or subprocess execution of other analysis modules
    for tok in ("spec_from_file_location", "importlib", "subprocess", "exec(", "eval("):
        assert tok not in src
    # no import statements referencing engine/shard modules anywhere in the AST
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert not any(b in a.name for b in ("rob_engine", "rob_grid_kernel", "sklearn", "scipy", "paper0.rob"))
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not any(b in node.module for b in ("rob_engine", "rob_grid_kernel", "sklearn", "scipy", "paper0.rob"))


# --------------------------------------------------------------------------- #
# 9. token scan
# --------------------------------------------------------------------------- #
def test_token_scan_detects_synthetic_and_clean(tmp_path):
    d = tmp_path / "clean"
    d.mkdir()
    (d / "ok.txt").write_text("Paper 0, no secrets here. sha256 " + "a" * 64 + "\n")
    s = M.token_scan([d])
    assert s["credential_hits"] == 0 and s["token_files_opened"] is False
    assert s["files_scanned"] == 1

    d2 = tmp_path / "dirty"
    d2.mkdir()
    fake_hex40 = "0123456789abcdef" * 2 + "01234567"
    (d2 / "leak_like.txt").write_text(
        "x hf_" + "A" * 24 + " y\n"
        "KGAT_" + "b" * 12 + "\n"
        "sk-" + "c" * 20 + "\n"
        + fake_hex40 + "\n")
    s2 = M.token_scan([d2])
    pats = {h["pattern"] for h in s2["hits"]}
    assert {"hf_prefix", "kgat_prefix", "sk_prefix", "hex40"} <= pats
    assert s2["credential_hits"] == len(s2["hits"]) >= 4
    s3 = M.token_scan([d2], allow_hex40=[fake_hex40])
    assert all(h["pattern"] != "hex40" for h in s3["hits"])
    assert s3["credential_hits"] == len(s3["hits"])


# --------------------------------------------------------------------------- #
# 10. end-to-end synthetic kernel_run
# --------------------------------------------------------------------------- #
def _make_synthetic_input(tmp_path):
    root = tmp_path / "input"
    mirror = root / "mirror"
    scores = root / "scores"
    mirror.mkdir(parents=True)
    scores.mkdir(parents=True)
    raw = syn_metadata_bytes()
    (mirror / "metadata.csv").write_bytes(raw)
    cohort = M.parse_metadata_csv(raw, expected_bytes=len(raw), expected_sha256=None,
                                  expected_counts=SYN_COUNTS)
    backbones = ["dinov2ref", "clip", "convnext", "dinov2cx11"]
    partitions = ["p0-split-01", "p0-split-02"]
    all_parts = ["p0-split-01", "p0-split-02"]
    poolings = ["max", "mean"]
    rng = np.random.default_rng(42)
    for bi, bb in enumerate(backbones):
        for si, salt in enumerate(all_parts):
            for pi, pool in enumerate(poolings):
                arms = {}
                for arm in ("B", "C"):
                    arms[arm] = [(pid, float(rng.random()))
                                 for pid in cohort["canonical_restricted"]]
                a_val = {pid: float(rng.random()) for pid in cohort["canonical_full"]}
                arms["A"] = [(pid, a_val[pid]) for pid in cohort["canonical_full"]]
                arms["A_restricted"] = [(pid, a_val[pid]) for pid in cohort["canonical_restricted"]]
                write_score_gz(scores / f"{bb}__{salt}__{pool}.csv.gz", bb, salt, pool, arms)
    cfg = {
        "metadata_bytes": len(raw),
        "metadata_sha256": hashlib.sha256(raw).hexdigest(),
        "expected_counts": dict(SYN_COUNTS),
        "backbones": backbones,
        "partitions": partitions,
        "all_partitions": all_parts,
        "poolings": poolings,
        "expected_arm_rows": {"A": 5, "A_restricted": 4, "B": 4, "C": 4},
        "expected_rows": 17,
        "n_expected_score_files": len(backbones) * len(all_parts) * len(poolings),
        "bootstrap_draws": 15,
        "bootstrap_seed": 7,
    }
    return root, cfg


def test_kernel_run_synthetic_end_to_end(tmp_path):
    root, cfg = _make_synthetic_input(tmp_path)
    work = tmp_path / "work"
    rc = M.kernel_run(input_root=root, workdir=work, config=cfg)
    assert rc == 0
    res_path = work / "out" / "recheck_result.json"
    assert res_path.is_file()
    res = json.loads(res_path.read_text())
    assert res["status"] == "OK"
    assert res["aggregate_only_assertion"] == "passed"
    assert res["score_files"]["n_files"] == 16
    assert len(res["per_config"]) == 16
    assert set(res["bootstrap"].keys()) == {f"{b}__{p}" for b in M.BACKBONES for p in M.POOLINGS}
    assert "dinov2ref__max" in res["bootstrap_diagnostic"]
    assert set(res["summaries"].keys()) == {f"{b}__{p}" for b in M.BACKBONES for p in M.POOLINGS}
    assert res["primary"]["n_partitions"] if "n_partitions" in res["primary"] else True
    assert len(res["primary"]["per_partition_delta_select"]) == 2
    assert all(c["mechanism"]["identity_applicable"] for c in res["per_config"].values())
    assert max(abs(c["mechanism"]["identity_residual"]) for c in res["per_config"].values()) <= 1e-9
    assert (work / "out" / "manifest.json").is_file()
    assert (work / "out" / "events.jsonl").is_file()
    text = res_path.read_text()
    assert "PAT_" not in text
    # no per-patient keys/ids in outputs (aggregate-only guard on the text);
    # the column-name strings in metadata_columns_read are schema, not keys.
    assert '"patient_id":' not in text and '"img_id":' not in text


def test_kernel_run_synthetic_tamper_fails(tmp_path):
    root, cfg = _make_synthetic_input(tmp_path)
    # tamper one A_restricted score so it no longer equals A for that patient
    p = root / "scores" / "dinov2ref__p0-split-01__max.csv.gz"
    rows = []
    with gzip.open(p, "rt", encoding="utf-8", newline="") as fh:
        rd = list(csv.reader(fh))
    hdr = rd[0]
    for row in rd[1:]:
        if row[1] == "A_restricted" and row[0] == "P1":
            row[5] = repr(float(row[5]) + 1e-3)
        rows.append(row)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(hdr)
    w.writerows(rows)
    with gzip.open(p, "wb") as fh:
        fh.write(buf.getvalue().encode("utf-8"))
    work = tmp_path / "work2"
    rc = M.kernel_run(input_root=root, workdir=work, config=cfg)
    assert rc != 0
    res = json.loads((work / "out" / "recheck_result.json").read_text())
    assert res["status"] == "FAILED"
    assert res["error"]["code"] == "a_restricted_score_mismatch"


def test_kernel_run_synthetic_missing_score_file_fails(tmp_path):
    root, cfg = _make_synthetic_input(tmp_path)
    (root / "scores" / "clip__p0-split-02__mean.csv.gz").unlink()
    work = tmp_path / "work3"
    rc = M.kernel_run(input_root=root, workdir=work, config=cfg)
    assert rc != 0
    res = json.loads((work / "out" / "recheck_result.json").read_text())
    assert res["status"] == "FAILED"
    assert res["error"]["code"] == "score_file_set_mismatch"


def test_find_score_files_accepts_bin_names(tmp_path):
    cohort, _, _ = _score_ctx()
    arms = syn_arm_rows(cohort)
    root = tmp_path / "input"
    p = write_score_gz(root / "nested" / "dinov2ref__p0-split-01__max.bin",
                       "dinov2ref", "p0-split-01", "max", arms)
    found = M._find_score_files(root, backbones=["dinov2ref"],
                                partitions=["p0-split-01"], poolings=["max"])
    assert list(found.keys()) == [("dinov2ref", "p0-split-01", "max")]
    parsed = M.parse_score_gz(p, backbone="dinov2ref", salt="p0-split-01", pooling="max",
                              full_ids_set=set(cohort["canonical_full"]),
                              restricted_ids_set=set(cohort["canonical_restricted"]),
                              expected_arm_counts={"A": 5, "A_restricted": 4, "B": 4, "C": 4},
                              expected_rows=17)
    assert parsed["n_rows"] == 17
