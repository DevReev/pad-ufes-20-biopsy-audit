#!/usr/bin/env python3
"""Synthetic-fixture tests for p0-audit-t5 fold leakage audit.

No real dataset, metadata table, image, feature or label file is used here.
All patient ids, labels and CSV rows are synthetic and generated in memory or
in a temporary directory.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location(
    "t5_fold_leakage", _HERE / "t5_fold_leakage.py")
t5 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(t5)

MIRROR_REF = "p0author/wed4-b3-pad20-mirror"
BANNED_RESULT_SUBSTRINGS = (
    "patient_id", "img_id", "img_key", "lesion_id", "PAT_",
)


# --------------------------------------------------------------------------- #
# Synthetic fixtures
# --------------------------------------------------------------------------- #
def make_csv(rows, header=("patient_id", "lesion_id", "img_id",
                           "diagnostic", "biopsed")) -> bytes:
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join(str(x) for x in row))
    return ("\n".join(lines) + "\n").encode("utf-8")


def make_records(n_patients=12, images_per_patient=2):
    recs = []
    for i in range(n_patients):
        pid = "SYN_P_%03d" % i
        lab = 1 if i % 3 == 0 else 0
        for j in range(images_per_patient):
            recs.append({
                "patient": pid,
                "image_key": "syn_img_%03d_%d" % (i, j),
                "diagnostic": "BCC" if lab else "ACK",
                "label": lab,
                "biopsied": 1 if (i + j) % 2 == 0 else 0,
            })
    return recs


def build_synthetic_rows():
    rows = []
    for i in range(12):
        pid = "SYN_P_%02d" % i
        diag = "BCC" if i % 2 == 0 else "ACK"
        rows.append((pid, pid + "_L", "SYN_IMG_%02d_A" % i, diag,
                     "TRUE" if i % 3 == 0 else "FALSE"))
        if i % 4 == 0:
            diag2 = "SCC" if i % 8 == 0 else "NEV"
            rows.append((pid, pid + "_L", "SYN_IMG_%02d_B" % i, diag2,
                         "TRUE" if i % 8 == 0 else "FALSE"))
    return rows


def write_csv(tmp_path, rows):
    raw = make_csv(rows)
    path = tmp_path / "metadata.csv"
    path.write_bytes(raw)
    return path, raw


# --------------------------------------------------------------------------- #
# Constants and forbidden imports
# --------------------------------------------------------------------------- #
def test_constants_module_level_and_fixed():
    assert t5.BANNER == "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
    assert t5.STAMP == "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
    assert t5.TASK_ID == "p0-audit-t5"
    assert t5.METADATA_SHA256 == (
        "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527")
    assert t5.METADATA_BYTES == 316209
    assert t5.N_OUTER_FOLDS == 5
    assert t5.FOLD_SALT == "b3-fold|"
    assert t5.INNER_FOLDS == 4
    assert t5.INNER_SEED == 1
    assert t5.MALIGNANT_CLASSES == ("BCC", "SCC", "MEL")
    assert t5.EXPECTED_N_IMAGES == 2298
    assert t5.EXPECTED_N_PATIENTS == 1373
    assert t5.EXPECTED_OUTER_FOLD_SIZES_ALL == [462, 434, 400, 501, 501]
    assert t5.EXPECTED_OUTER_FOLD_SIZES_BIOPSIED == [281, 270, 223, 281, 287]
    assert t5.EXPECTED_INNER_K == 4
    assert abs(t5.WALL_CAP_S - 0.02 * 3600.0) < 1e-9
    assert t5.KERNEL_SLUG_DEFAULT == "bx-step0"
    assert len(t5.T4_RESULT_SHA256) == 64
    assert len(t5.T4_PULLED_SHA256) == 64
    src = (_HERE / "t5_fold_leakage.py").read_text(encoding="utf-8")
    assert src.index("INNER_SEED = 1") < src.index("def assign_inner_folds")
    assert src.index("N_OUTER_FOLDS = 5") < src.index("def fold_of_patient")


def test_no_forbidden_imports_in_t5_module():
    src = (_HERE / "t5_fold_leakage.py").read_text(encoding="utf-8")
    for banned in ("cx10_b3_pooling", "cx11_biopsy_arms", "b3_eval"):
        assert banned not in src


# --------------------------------------------------------------------------- #
# Outer fold rule and crossing
# --------------------------------------------------------------------------- #
def test_fold_rule_exact_formula():
    for key in ("SYN_P_000", "137", "abc-def"):
        want = int(
            hashlib.sha256(("b3-fold|" + key).encode("utf-8")).hexdigest(),
            16) % 5
        assert t5.fold_of_patient(key) == want
        assert 0 <= want < 5


def test_count_patients_crossing_detector():
    assert t5.count_patients_crossing(
        ["A", "A", "B", "B"], [0, 0, 1, 1]) == 0
    assert t5.count_patients_crossing(
        ["A", "A", "B"], [0, 1, 1]) == 1
    assert t5.count_patients_crossing(
        ["A", "B", "C", "C"], [0, 1, 2, 3]) == 1


def test_compute_outer_block_manual_counts():
    recs = make_records(n_patients=17, images_per_patient=2)
    outer = t5.compute_outer_block(recs)
    assert outer["n_patients"] == 17
    assert outer["n_images"] == 34
    assert outer["n_patients_crossing_outer_folds"] == 0
    folds = [t5.fold_of_patient(r["patient"]) for r in recs]
    want_all = [sum(1 for f in folds if f == k) for k in range(5)]
    want_bio = [sum(1 for r, f in zip(recs, folds)
                    if f == k and r["biopsied"] == 1) for k in range(5)]
    want_pat = [sum(1 for i in range(17)
                    if t5.fold_of_patient("SYN_P_%03d" % i) == k)
                for k in range(5)]
    assert outer["outer_fold_sizes_all"] == want_all
    assert sum(outer["outer_fold_sizes_all"]) == 34
    assert outer["outer_fold_sizes_biopsied"] == want_bio
    assert sum(outer["outer_fold_sizes_biopsied"]) == 17
    assert outer["outer_fold_patient_counts"] == want_pat
    assert sum(outer["outer_fold_patient_counts"]) == 17
    assert sum(outer["outer_fold_biopsied_patient_counts"]) == len(
        {r["patient"] for r in recs if r["biopsied"] == 1})


# --------------------------------------------------------------------------- #
# Inner fold rule (k, ordering, argmin ties, no crossing, coverage)
# --------------------------------------------------------------------------- #
def test_inner_k_rule_edge_cases():
    assert t5.inner_k_for(643, 730, 1373) == 4
    assert t5.inner_k_for(1, 10, 11) == 2
    assert t5.inner_k_for(3, 10, 13) == 3
    assert t5.inner_k_for(10, 3, 13) == 3
    assert t5.inner_k_for(10, 2, 12) == 2
    assert t5.inner_k_for(10, 10, 20) == 4
    assert t5.inner_k_for(0, 10, 10) == 4
    assert t5.inner_k_for(1, 0, 1) == 2
    with pytest.raises(t5.AuditError) as ei:
        t5.inner_k_for(1, 1, 2, n_inner=1)
    assert ei.value.code == "n_folds_invalid"


def _independent_inner_assignment(patient_labels, n_folds, seed):
    out = {}
    for cls in sorted(set(int(v) for v in patient_labels.values())):
        group = sorted(
            (p for p, v in patient_labels.items() if int(v) == cls),
            key=lambda p: hashlib.sha256(
                ("%s:%s" % (seed, p)).encode("utf-8")).hexdigest())
        counts = [0] * n_folds
        for p in group:
            best = 0
            for i in range(1, n_folds):
                if counts[i] < counts[best]:
                    best = i
            out[p] = best
            counts[best] += 1
    return out


def test_assign_inner_folds_matches_independent_formula_and_balance():
    labels = {}
    for i in range(40):
        labels["SYN_P_%03d" % i] = 1 if i < 13 else 0
    for seed in (1, 2):
        got = t5.assign_inner_folds(labels, 4, seed)
        want = _independent_inner_assignment(labels, 4, seed)
        assert got == want
        assert set(got) == set(labels)
        assert len(got) == len(labels)
        for cls in (0, 1):
            counts = [sum(1 for p, v in got.items()
                          if v == f and labels[p] == cls) for f in range(4)]
            assert sum(counts) == sum(1 for v in labels.values() if v == cls)
            assert max(counts) - min(counts) <= 1
        # lowest index on ties: the first four patients of a class hit folds
        # 0,1,2,3 in sha256 order
        first_cls0 = sorted(
            (p for p, v in labels.items() if v == 0),
            key=lambda p: hashlib.sha256(
                ("%s:%s" % (seed, p)).encode("utf-8")).hexdigest())[:4]
        assert [got[p] for p in first_cls0] == [0, 1, 2, 3]


def test_assign_inner_folds_deterministic_and_too_few_patients():
    labels = {"SYN_A": 0, "SYN_B": 0, "SYN_C": 1, "SYN_D": 1}
    a = t5.assign_inner_folds(labels, 2, 1)
    b = t5.assign_inner_folds(labels, 2, 1)
    assert a == b
    assert set(a) == set(labels)
    with pytest.raises(t5.AuditError) as ei:
        t5.assign_inner_folds({"SYN_A": 1}, 4, 1)
    assert ei.value.code == "too_few_patients"


def test_inner_block_no_patient_in_two_folds_and_coverage():
    recs = make_records(n_patients=40, images_per_patient=2)
    blk = t5.compute_inner_block(recs)
    n_pos = sum(1 for i in range(40) if i % 3 == 0)
    n_neg = 40 - n_pos
    assert blk["k"] == max(2, min(4, n_pos, n_neg))
    assert blk["seed"] == 1
    assert blk["n_patients_crossing_inner_folds"] == 0
    assert blk["inner_fold_coverage"] is True
    assert blk["inner_fold_patient_grouped"] is True
    assert sum(blk["inner_fold_patient_counts"]) == 40
    assert len(blk["inner_fold_patient_counts"]) == blk["k"]
    for cls_key, cls_counts in (
            blk["inner_fold_patient_counts_by_class"].items()):
        want_n = sum(1 for i in range(40)
                     if (1 if i % 3 == 0 else 0) == int(cls_key))
        assert sum(cls_counts) == want_n
        assert len(cls_counts) == blk["k"]
    # synthetic check: image-level inner fold list has no patient split
    plab = t5.patient_label_map(recs)
    inner = t5.assign_inner_folds(plab, blk["k"], 1)
    pids_img = [r["patient"] for r in recs]
    folds_img = [inner[p] for p in pids_img]
    assert t5.count_patients_crossing(pids_img, folds_img) == 0
    # detector catches a deliberately split patient
    bad_folds = list(folds_img)
    bad_folds[1] = (bad_folds[0] + 1) % blk["k"]
    assert t5.count_patients_crossing(pids_img, bad_folds) == 1


def test_inner_within_outer_training_only():
    recs = make_records(n_patients=30, images_per_patient=2)
    blocks = t5.compute_inner_within_outer_training(recs)
    assert len(blocks) == 5
    for entry in blocks:
        f = entry["outer_fold_held_out"]
        train = [r for r in recs if t5.fold_of_patient(r["patient"]) != f]
        train_pids = sorted({r["patient"] for r in train})
        held = {r["patient"] for r in recs
                if t5.fold_of_patient(r["patient"]) == f}
        assert entry["n_train_images"] == len(train)
        assert entry["n_train_patients"] == len(train_pids)
        assert entry["held_out_patients_in_training_set"] == 0
        assert not (set(train_pids) & held)
        plab = {p: max(r["label"] for r in train if r["patient"] == p)
                for p in train_pids}
        n_pos = sum(plab.values())
        n_neg = len(plab) - n_pos
        k = max(2, min(4, n_pos, n_neg))
        assert entry["inner_k"] == k
        assert entry["inner_seed"] == 1
        assert entry["n_patients_crossing_inner_folds"] == 0
        assert entry["inner_fold_coverage"] is True
        want = t5.assign_inner_folds(plab, k, 1)
        counts = [sum(1 for v in want.values() if v == i)
                  for i in range(k)]
        assert entry["inner_fold_patient_counts"] == counts
        assert sum(counts) == len(train_pids)


# --------------------------------------------------------------------------- #
# Metadata CSV parsing (synthetic bytes only)
# --------------------------------------------------------------------------- #
def test_parse_metadata_csv_ok():
    raw = make_csv([
        ("SYN_P1", "L1", "SYN_IMG_A", "BCC", "TRUE"),
        ("SYN_P1", "L1", "SYN_IMG_B", "ACK", "FALSE"),
        ("SYN_P2", "L2", "SYN_IMG_C.PNG", "MEL", "1"),
        ("SYN_P3", "L3", "SYN_IMG_D", "SCC", "yes"),
        ("SYN_P4", "L4", "SYN_IMG_E", "NEV", "0"),
    ])
    parsed = t5.parse_metadata_csv(
        raw, expected_bytes=len(raw),
        expected_sha256=hashlib.sha256(raw).hexdigest())
    assert parsed["n_images"] == 5
    assert parsed["n_patients"] == 4
    assert parsed["n_malignant_images"] == 3
    assert parsed["n_biopsied_images"] == 3
    by_key = {r["image_key"]: r for r in parsed["records"]}
    assert by_key["syn_img_a"]["patient"] == "SYN_P1"
    assert by_key["syn_img_a"]["label"] == 1
    assert by_key["syn_img_a"]["biopsied"] == 1
    assert by_key["syn_img_b"]["label"] == 0
    assert by_key["syn_img_b"]["biopsied"] == 0
    assert by_key["syn_img_c"]["label"] == 1
    assert by_key["syn_img_e"]["label"] == 0
    plabel = t5.patient_label_map(parsed["records"])
    assert plabel == {"SYN_P1": 1, "SYN_P2": 1, "SYN_P3": 1, "SYN_P4": 0}


def test_parse_metadata_csv_fail_closed():
    raw = make_csv([("SYN_P1", "L1", "SYN_IMG_A", "BCC", "TRUE")])
    with pytest.raises(t5.AuditError) as ei:
        t5.parse_metadata_csv(raw)
    assert ei.value.code in ("metadata_bytes_mismatch",
                             "metadata_sha256_mismatch")
    with pytest.raises(t5.AuditError) as ei:
        t5.parse_metadata_csv(raw, expected_bytes=len(raw) + 1,
                              expected_sha256=hashlib.sha256(raw).hexdigest())
    assert ei.value.code == "metadata_bytes_mismatch"
    with pytest.raises(t5.AuditError) as ei:
        t5.parse_metadata_csv(raw + b" ",
                              expected_bytes=len(raw) + 1,
                              expected_sha256=hashlib.sha256(raw).hexdigest())
    assert ei.value.code == "metadata_sha256_mismatch"
    bad_header = make_csv(
        [("SYN_P1", "L1", "SYN_IMG_A", "BCC")],
        header=("patient_id", "lesion_id", "img_id", "diagnostic"))
    with pytest.raises(t5.AuditError) as ei:
        t5.parse_metadata_csv(bad_header, expected_bytes=None,
                              expected_sha256=None)
    assert ei.value.code == "metadata_columns_missing"
    ragged = b"patient_id,img_id,diagnostic,biopsed\nSYN_P1,SYN_A,BCC\n"
    with pytest.raises(t5.AuditError) as ei:
        t5.parse_metadata_csv(ragged, expected_bytes=None,
                              expected_sha256=None)
    assert ei.value.code == "metadata_ragged_row"
    unk = make_csv([("SYN_P1", "L1", "SYN_A", "XXX", "TRUE")])
    with pytest.raises(t5.AuditError) as ei:
        t5.parse_metadata_csv(unk, expected_bytes=None,
                              expected_sha256=None)
    assert ei.value.code == "unknown_diagnostic_class"
    missing = make_csv([("SYN_P1", "L1", "SYN_A", "BCC", "")])
    with pytest.raises(t5.AuditError) as ei:
        t5.parse_metadata_csv(missing, expected_bytes=None,
                              expected_sha256=None)
    assert ei.value.code == "metadata_missing_value"
    dup = make_csv([
        ("SYN_P1", "L1", "SYN_A", "BCC", "TRUE"),
        ("SYN_P2", "L2", "syn_a.png", "ACK", "FALSE"),
    ])
    with pytest.raises(t5.AuditError) as ei:
        t5.parse_metadata_csv(dup, expected_bytes=None,
                              expected_sha256=None)
    assert ei.value.code == "metadata_duplicate_image_key"
    badbool = make_csv([("SYN_P1", "L1", "SYN_A", "BCC", "maybe")])
    with pytest.raises(t5.AuditError) as ei:
        t5.parse_metadata_csv(badbool, expected_bytes=None,
                              expected_sha256=None)
    assert ei.value.code == "unexpected_bool_value"


# --------------------------------------------------------------------------- #
# End-to-end synthetic run_audit
# --------------------------------------------------------------------------- #
def test_run_audit_end_to_end_synthetic(tmp_path):
    rows = build_synthetic_rows()
    path, raw = write_csv(tmp_path, rows)
    result = t5.run_audit(
        str(path), kernel_slug="synthetic-slug",
        metadata_bytes=len(raw),
        metadata_sha256=hashlib.sha256(raw).hexdigest(),
        expected_n_images=15, expected_n_patients=12,
        expected_outer_fold_sizes_all=None,
        expected_outer_fold_sizes_biopsied=None,
        wall_cap_s=300.0)
    required = {
        "banner", "stamp", "task", "metadata_sha256", "n_patients",
        "n_images", "fold_rule", "outer_fold_sizes_all",
        "outer_fold_sizes_biopsied", "outer_fold_patient_counts",
        "n_patients_crossing_outer_folds", "inner_k", "inner_seed",
        "n_patients_crossing_inner_folds", "inner_fold_coverage",
        "inner_fold_patient_counts",
        "inner_folds_within_outer_training",
        "elapsed_s", "wall_cap_s", "wall_over_cap",
        "kernel_slug", "kernel_version",
    }
    assert required.issubset(result.keys())
    assert result["banner"] == t5.BANNER
    assert result["stamp"] == t5.STAMP
    assert result["task"] == "p0-audit-t5"
    assert result["n_images"] == 15
    assert result["n_patients"] == 12
    assert sum(result["outer_fold_sizes_all"]) == 15
    assert sum(result["outer_fold_sizes_biopsied"]) == 6
    assert sum(result["outer_fold_patient_counts"]) == 12
    assert result["n_patients_crossing_outer_folds"] == 0
    assert result["inner_k"] == 4
    assert result["inner_seed"] == 1
    assert result["n_patients_crossing_inner_folds"] == 0
    assert result["inner_fold_coverage"] is True
    assert sum(result["inner_fold_patient_counts"]) == 12
    assert len(result["inner_folds_within_outer_training"]) == 5
    assert result["kernel_slug"] == "synthetic-slug"
    assert result["kernel_version"] is None
    assert result["aggregate_only_assertion"] == "passed"
    assert t5.aggregate_only_problems(result) == []
    js = json.dumps(result, sort_keys=True)
    for bad in BANNED_RESULT_SUBSTRINGS:
        assert bad not in js
    assert "SYN_P_00" not in js and "SYN_IMG_" not in js
    assert result["elapsed_s"] >= 0.0
    assert isinstance(result["wall_over_cap"], bool)


def test_run_audit_fails_closed_on_mismatch(tmp_path):
    rows = build_synthetic_rows()
    path, raw = write_csv(tmp_path, rows)
    sha = hashlib.sha256(raw).hexdigest()
    kw = dict(metadata_bytes=len(raw), metadata_sha256=sha,
              expected_outer_fold_sizes_all=None,
              expected_outer_fold_sizes_biopsied=None)
    with pytest.raises(t5.AuditError) as ei:
        t5.run_audit(str(path), expected_n_images=999,
                     expected_n_patients=12, **kw)
    assert ei.value.code == "n_images_mismatch"
    with pytest.raises(t5.AuditError) as ei:
        t5.run_audit(str(path), expected_n_images=15,
                     expected_n_patients=999, **kw)
    assert ei.value.code == "n_patients_mismatch"
    with pytest.raises(t5.AuditError) as ei:
        t5.run_audit(str(path), expected_n_images=15,
                     expected_n_patients=12,
                     expected_outer_fold_sizes_all=[99, 0, 0, 0, 0],
                     expected_outer_fold_sizes_biopsied=None,
                     metadata_bytes=len(raw), metadata_sha256=sha)
    assert ei.value.code == "outer_fold_sizes_all_mismatch"
    with pytest.raises(t5.AuditError) as ei:
        t5.run_audit(str(path), expected_n_images=15,
                     expected_n_patients=12,
                     expected_outer_fold_sizes_all=None,
                     expected_outer_fold_sizes_biopsied=[99, 0, 0, 0, 0],
                     metadata_bytes=len(raw), metadata_sha256=sha)
    assert ei.value.code == "outer_fold_sizes_biopsied_mismatch"
    with pytest.raises(t5.AuditError) as ei:
        t5.run_audit(str(path), expected_n_images=15,
                     expected_n_patients=12,
                     expected_outer_fold_sizes_all=None,
                     expected_outer_fold_sizes_biopsied=None,
                     metadata_bytes=len(raw), metadata_sha256="0" * 64)
    assert ei.value.code == "metadata_sha256_mismatch"


# --------------------------------------------------------------------------- #
# Mac-side t4 verify / finalize
# --------------------------------------------------------------------------- #
def _fake_t4(exact_groups=0, near_groups=0, exact_images=0, near_images=0):
    return {
        "task": "p0-audit-t4",
        "exact": {"n_groups_crossing_outer_folds": exact_groups,
                  "n_images_in_cross_fold_groups": exact_images},
        "near": {"n_groups_crossing_outer_folds": near_groups,
                 "n_images_in_cross_fold_groups": near_images},
    }


def test_load_t4_result_missing_and_sha(tmp_path):
    with pytest.raises(t5.AuditError) as ei:
        t5.load_t4_result(path=str(tmp_path / "nope.json"),
                          expected_sha256=t5.T4_RESULT_SHA256)
    assert ei.value.code == "t4_result_missing"
    p = tmp_path / "t4.json"
    p.write_text(json.dumps(_fake_t4()), encoding="utf-8")
    with pytest.raises(t5.AuditError) as ei:
        t5.load_t4_result(path=str(p), expected_sha256="0" * 64)
    assert ei.value.code == "t4_result_sha_mismatch"
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    loaded = t5.load_t4_result(path=str(p), expected_sha256=sha)
    assert loaded["sha256"] == sha
    assert loaded["result"]["task"] == "p0-audit-t4"
    bad = tmp_path / "t4_bad.json"
    bad.write_text(json.dumps({"task": "p0-audit-t4", "exact": {},
                               "near": {}}), encoding="utf-8")
    with pytest.raises(t5.AuditError) as ei:
        t5.load_t4_result(
            path=str(bad),
            expected_sha256=hashlib.sha256(bad.read_bytes()).hexdigest())
    assert ei.value.code == "t4_result_field_missing"


def test_finalize_copies_t4_fields_and_clean_flag():
    pulled = {
        "banner": t5.BANNER, "stamp": t5.STAMP, "task": "p0-audit-t5",
        "kernel_slug": "synthetic-slug", "kernel_version": None,
        "n_patients": 12, "n_images": 15,
    }
    clean_t4 = _fake_t4(0, 0, 0, 0)
    out = t5.finalize_result(pulled, clean_t4, t4_sha256="a" * 64,
                             kernel_slug="synthetic-slug", kernel_version=9)
    assert out["duplicate_exact_groups_crossing_outer_folds"] == 0
    assert out["duplicate_near_groups_crossing_outer_folds"] == 0
    assert out["duplicate_exact_images_in_cross_fold_groups"] == 0
    assert out["duplicate_near_images_in_cross_fold_groups"] == 0
    assert out["duplicate_claimed_clean"] is True
    assert out["duplicate_clean_requirement_pass"] is True
    assert out["t4_result_sha256"] == "a" * 64
    assert out["kernel_version"] == 9
    assert pulled["kernel_version"] is None
    assert "duplicate_claimed_clean" not in pulled

    dirty_t4 = _fake_t4(0, 2, 0, 4)
    out2 = t5.finalize_result(pulled, dirty_t4, t4_sha256="b" * 64,
                              kernel_slug="synthetic-slug", kernel_version=9)
    assert out2["duplicate_exact_groups_crossing_outer_folds"] == 0
    assert out2["duplicate_near_groups_crossing_outer_folds"] == 2
    assert out2["duplicate_near_images_in_cross_fold_groups"] == 4
    assert out2["duplicate_claimed_clean"] is False
    assert out2["duplicate_clean_requirement_pass"] is False
    assert out2["t4_result_sha256"] == "b" * 64


# --------------------------------------------------------------------------- #
# Kernel emission, token scan, aggregate-only
# --------------------------------------------------------------------------- #
def test_emit_kernel_metadata_and_source(tmp_path):
    info = t5.emit_kernel(tmp_path / "kernel", slug="test-t5-slug")
    main_src = (tmp_path / "kernel" / "main.py").read_text(encoding="utf-8")
    compile(main_src, "main.py", "exec")
    assert "KERNEL_SLUG = 'test-t5-slug'" in main_src
    assert "\nKERNEL_SLUG = None\n" not in main_src
    assert "INNER_SEED = 1" in main_src
    meta = json.loads(
        (tmp_path / "kernel" / "kernel-metadata.json").read_text())
    assert meta["id"] == "p0author/test-t5-slug"
    assert meta["title"] == "test-t5-slug"
    assert meta["code_file"] == "main.py"
    assert meta["language"] == "python"
    assert meta["kernel_type"] == "script"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is False
    assert meta["dataset_sources"] == [MIRROR_REF]
    assert meta["kernel_sources"] == []
    assert meta["competition_sources"] == []
    assert info["compile_ok"] is True
    assert len(info["main_sha256"]) == 64


def test_token_scan_shape_only():
    fake_hf = "hf_" + ("A" * 20)
    scan = t5.token_shape_scan_texts({
        "clean.py": "print('hello')\n",
        "leak.txt": "x = '%s'\n" % fake_hf,
        "cmd.md": 'KAGGLE_API_TOKEN="$(cat ../kaggle.token)" kaggle kernels status x\n',
    })
    assert scan["files_scanned"] == 3
    assert scan["credential_hits"] == 1
    assert scan["hits"][0]["pattern"] == "hf_prefix"
    assert scan["token_files_opened"] is False
    clean = t5.token_shape_scan_texts({"only.py": "value = 123\n"})
    assert clean["credential_hits"] == 0


def test_aggregate_only_problems_detector():
    assert t5.aggregate_only_problems({"n_patients": 12, "ok": True}) == []
    probs = t5.aggregate_only_problems(
        {"patient_id": "x", "nested": {"img_key": "y"}})
    assert len(probs) == 2
    probs2 = t5.aggregate_only_problems({"text": "id PAT_123"})
    assert len(probs2) == 1
