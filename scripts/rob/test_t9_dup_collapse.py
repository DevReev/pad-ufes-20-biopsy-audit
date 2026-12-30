#!/usr/bin/env python3
"""Synthetic-fixture tests for t9_dup_collapse.py (Mac only; no real data).

Banner: Paper 0, frozen protocol v1.0; pre-specified analysis.
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

The allowlisted test file contains no token-shaped literal: the scan test
builds its fake pattern at runtime by concatenation.
"""
from __future__ import annotations

import copy
import hashlib
import io
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.fft import dctn as _dctn

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
for p in (str(HERE),):
    if p not in sys.path:
        sys.path.insert(0, p)

import t9_dup_collapse as T9  # noqa: E402
import rob_engine as E  # noqa: E402


def _tmp_gate(tmp_path, protocol_bytes=b"unit-test-protocol\n",
              freeze_text=None):
    proto = tmp_path / "PROTOCOL.md"
    proto.write_bytes(protocol_bytes)
    psha = hashlib.sha256(protocol_bytes).hexdigest()
    if freeze_text is None:
        freeze_text = "protocol_sha256: %s\n" % psha
    freeze = tmp_path / "FREEZE.txt"
    freeze.write_text(freeze_text, encoding="utf-8")
    return proto, freeze, psha, hashlib.sha256(freeze.read_bytes()).hexdigest()


def _ref_phash(img):
    gray = img.convert("L").resize((32, 32), Image.BILINEAR)
    arr = np.asarray(gray, dtype=np.float64)
    coeff = _dctn(arr, type=2, norm="ortho")
    block = coeff[:8, :8]
    vals = [float(block[r, c]) for r in range(8) for c in range(8)
            if not (r == 0 and c == 0)]
    med = float(np.median(vals))
    h = 0
    for v in vals:
        h = (h << 1) | (1 if v > med else 0)
    return h


# --------------------------------------------------------------------------- #
# Constants, rules, 36-cell enumeration
# --------------------------------------------------------------------------- #
def test_constants_rules_and_36_cell_enumeration():
    assert T9.BANNER == "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
    assert T9.PROTOCOL_BANNER == (
        "Paper 0, frozen protocol v1.0; pre-specified analysis")
    assert T9.STAMP == "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
    assert T9.TASK_ID == "p0-fix1-t7"
    assert T9.MAX_UNIT_S == 2400.0
    assert T9.CAP_TOTAL_S == 4320.0
    assert T9.SESSION_TIMEOUT_S == 2700 <= 2700
    assert T9.SALT == "p0-split-01"
    assert T9.FOLD_RULE == (
        "int(sha256('p0-split-01|' + patient_id).hexdigest(), 16) % 5")
    assert T9.BACKBONES == ("dinov2ref", "clip", "convnext")
    assert tuple(T9.POOLINGS) == ("max", "mean")
    assert T9.ANALYSES == ("group_aware", "duplicate_collapsed")
    assert tuple(T9.PHASH_THRESHOLDS) == (6, 8, 10)
    assert T9.CI_REASON == (
        "single partition p0-split-01; protocol CI is defined only for the "
        "10-partition primary grid")
    assert T9.METADATA_BYTES == 316209
    assert len(T9.METADATA_SHA256) == 64
    assert T9.EXPECTED_N_IMAGES == 2298
    assert T9.PHASH_HAMMING_MAX == 8
    assert T9.PHASH_N_COEFF == 63
    assert T9.PHASH_RESIZE == 32 and T9.PHASH_BLOCK == 8
    assert len(T9.T4_RESULT_SHA256) == 64
    for k in ("phash_algorithm", "phash_thresholds", "exact_duplicate_rule",
              "near_duplicate_group_rule", "collapse_rule",
              "img_id_order_rule", "representative_rule", "family_rule",
              "label_rebuild_rule", "join_rule", "fold_rule",
              "group_aware_fold_rule"):
        assert k in T9.RULES and T9.RULES[k]
    assert "lowest" in T9.REPRESENTATIVE_RULE
    assert "img_id" in T9.REPRESENTATIVE_RULE
    assert "lowest img_id" in T9.REPRESENTATIVE_RULE
    assert "connected components" in T9.GROUP_AWARE_FOLD_RULE
    assert "p0-split-01" in T9.GROUP_AWARE_FOLD_RULE
    assert "any-positive rule" in T9.LABEL_REBUILD_RULE
    assert "b3-fold" not in json.dumps(T9.RULES)
    assert T9.assert_aggregate_only(T9.EXPECTED_T4) == []
    # pins
    assert T9.BACKBONE_CONFIGS["dinov2ref"]["file_sha256"] == (
        "becf7696a3b45ac25030a3654e0645bdbbe9d800e7361bdbac1c3f3311f37632")
    assert T9.BACKBONE_CONFIGS["dinov2ref"]["file_bytes"] == 7072020
    assert T9.BACKBONE_CONFIGS["clip"]["file_sha256"] == (
        "2b21d9ba31dc6417a46cd3f2ca743a75518271a353dcd0af61c0148a28efd934")
    assert T9.BACKBONE_CONFIGS["clip"]["file_bytes"] == 7070290
    assert T9.BACKBONE_CONFIGS["convnext"]["file_sha256"] == (
        "568c4839cd63d368ca7982a40c2fec7640c7c2e5b0be09c3672267a6c0114f09")
    assert T9.BACKBONE_CONFIGS["convnext"]["file_bytes"] == 9423586
    assert T9.BACKBONE_CONFIGS["convnext"]["dim"] == 1024

    cells = T9.enumerate_cells()
    assert len(cells) == 36
    assert len({c["cell_id"] for c in cells}) == 36
    assert sum(1 for c in cells if c["analysis"] == "group_aware") == 18
    assert sum(1 for c in cells
               if c["analysis"] == "duplicate_collapsed") == 18
    assert sum(1 for c in cells if c["pooling"] == "max") == 18
    assert sum(1 for c in cells if c["pooling"] == "mean") == 18
    for b in T9.BACKBONES:
        assert sum(1 for c in cells if c["backbone"] == b) == 12
    for t in T9.PHASH_THRESHOLDS:
        assert sum(1 for c in cells if c["threshold"] == t) == 12
    want = {
        T9.cell_id_of(a, b, t, p)
        for a, b, t, p in itertools.product(
            T9.ANALYSES, T9.BACKBONES, T9.PHASH_THRESHOLDS, T9.POOLINGS)}
    assert {c["cell_id"] for c in cells} == want
    assert T9.expected_cell_ids() == want
    assert all(c["salt"] == "p0-split-01" for c in cells)
    assert all(c["engine_config_id"].endswith("__p0-split-01__" +
                                               c["pooling"])
               for c in cells)
    assert T9.cell_id_of("group_aware", "dinov2ref", 8, "max") == (
        "group_aware__dinov2ref__t8__max")


def test_t4_required_statements():
    ex = T9.EXPECTED_T4["exact"]
    nr = T9.EXPECTED_T4["near"]
    assert ex["n_groups"] == 15 and ex["n_images_in_groups"] == 30
    assert nr["n_groups"] == 26 and nr["n_images_in_groups"] == 68
    assert nr["n_pairs"] == 54
    assert nr["n_groups_crossing_patients"] == 8
    assert nr["n_images_in_cross_patient_groups"] == 32
    assert all(v is True for v in T9.t4_required_statements(
        T9.EXPECTED_T4).values())
    for k in ("exact_15_groups", "exact_30_images", "near_26_groups",
              "near_68_images", "near_54_pairs",
              "near_8_groups_cross_patients",
              "near_32_images_cross_patients"):
        assert k in T9.T4_REQUIRED_STATEMENTS


# --------------------------------------------------------------------------- #
# Fold-independent t4 comparison
# --------------------------------------------------------------------------- #
def test_compare_t4_fold_independent_pass_and_tamper():
    obs = copy.deepcopy(T9.EXPECTED_T4)
    cmp_ok = T9.compare_t4(T9.EXPECTED_T4, obs)
    assert cmp_ok["match"] is True and cmp_ok["mismatches"] == []
    assert all(v is True for v in cmp_ok["checks"].values())
    assert cmp_ok["fold_dependent_fields_excluded"] is True
    assert cmp_ok["n_compared_fields"] > 20
    # fold-only tampering is ignored (fold fields deliberately excluded)
    fold_tamper = copy.deepcopy(obs)
    fold_tamper["near"]["n_groups_crossing_outer_folds"] = 999
    fold_tamper["exact"]["n_pairs_cross_fold"] = 999
    assert T9.compare_t4(T9.EXPECTED_T4, fold_tamper)["match"] is True
    assert T9._strip_fold_fields(fold_tamper) == T9._strip_fold_fields(obs)
    bad = copy.deepcopy(obs)
    bad["near"]["n_pairs"] = 53
    cmp_bad = T9.compare_t4(T9.EXPECTED_T4, bad)
    assert cmp_bad["match"] is False
    assert cmp_bad["checks"]["near_match"] is False
    assert cmp_bad["checks"]["exact_match"] is True
    assert any("near.n_pairs" in m for m in cmp_bad["mismatches"])
    assert T9.t4_required_statements(bad)["near_54_pairs"] is False
    bad2 = copy.deepcopy(obs)
    bad2["phash_image_digest"] = "0" * 64
    cmp_bad2 = T9.compare_t4(T9.EXPECTED_T4, bad2)
    assert cmp_bad2["match"] is False
    assert cmp_bad2["checks"]["digests_match"] is False
    bad3 = copy.deepcopy(obs)
    del bad3["exact"]["n_groups"]
    assert T9.compare_t4(T9.EXPECTED_T4, bad3)["match"] is False
    bad4 = copy.deepcopy(obs)
    bad4["extra_key"] = 1
    assert T9.compare_t4(T9.EXPECTED_T4, bad4)["match"] is False


# --------------------------------------------------------------------------- #
# Freeze gate and pins
# --------------------------------------------------------------------------- #
def test_freeze_gate_missing_wrong_ok_and_multi(tmp_path):
    proto, freeze, psha, fsha = _tmp_gate(tmp_path)
    g = T9.verify_freeze(freeze_path=freeze, protocol_path=proto)
    assert g["ok"] is True
    assert g["protocol_sha256"] == psha
    assert g["freeze_sha256"] == fsha
    assert g["freeze_recorded_sha256"] == [psha]
    with pytest.raises(T9.T9Error) as ei:
        T9.verify_freeze(freeze_path=tmp_path / "NO.txt",
                         protocol_path=proto)
    assert ei.value.code == "freeze_blocked"
    assert ei.value.detail["status"] == "BLOCKED_FREEZE"
    assert ei.value.detail["reason"] == "freeze_missing"
    with pytest.raises(T9.T9Error) as ei:
        T9.verify_freeze(freeze_path=freeze,
                         protocol_path=tmp_path / "NOPROTO.md")
    assert ei.value.detail["reason"] == "protocol_missing"
    bad = tmp_path / "BAD.txt"
    bad.write_text("sha256: %s\n" % ("0" * 64), encoding="utf-8")
    with pytest.raises(T9.T9Error) as ei:
        T9.verify_freeze(freeze_path=bad, protocol_path=proto)
    assert ei.value.detail["reason"] == "freeze_sha_mismatch"
    nosha = tmp_path / "NOSHA.txt"
    nosha.write_text("frozen today\n", encoding="utf-8")
    with pytest.raises(T9.T9Error) as ei:
        T9.verify_freeze(freeze_path=nosha, protocol_path=proto)
    assert ei.value.detail["reason"] == "freeze_no_sha256"
    multi = tmp_path / "MULTI.txt"
    multi.write_text("%s\n%s\n" % (psha, psha.upper()), encoding="utf-8")
    g2 = T9.verify_freeze(freeze_path=multi, protocol_path=proto)
    assert g2["ok"] is True and g2["n_recorded_sha256"] == 2
    badmulti = tmp_path / "BADMULTI.txt"
    badmulti.write_text("%s\n%s\n" % (psha, "1" * 64), encoding="utf-8")
    with pytest.raises(T9.T9Error):
        T9.verify_freeze(freeze_path=badmulti, protocol_path=proto)


def test_freeze_gate_on_live_repo_paths_behaviour():
    freeze_rel = MEDCV / T9.FREEZE_REL
    if freeze_rel.is_file():
        g = T9.verify_freeze()
        assert g["ok"] is True
        assert g["protocol_sha256"] == hashlib.sha256(
            (MEDCV / T9.PROTOCOL_REL).read_bytes()).hexdigest()
    else:
        with pytest.raises(T9.T9Error) as ei:
            T9.verify_freeze()
        assert ei.value.detail["status"] == "BLOCKED_FREEZE"


def test_fixed_engine_and_manifest_pins(tmp_path):
    ep = T9.verify_fixed_engine_pins()
    assert ep["ok"] is True
    assert ep["rob_engine_live_sha256"] == T9.ENGINE_EXPECTED_SHA256
    assert ep["rob_grid_kernel_live_sha256"] == (
        T9.GRID_KERNEL_EXPECTED_SHA256)
    assert ep["change_record"]["rob_engine.py"] == T9.ENGINE_EXPECTED_SHA256
    mp = T9.verify_dinov2ref_manifest()
    assert all(mp["checks"].values())
    fake = tmp_path / "fake.py"
    fake.write_text("# wrong\n", encoding="utf-8")
    with pytest.raises(T9.T9Error) as ei:
        T9.verify_fixed_engine_pins(engine_path=fake)
    assert ei.value.code == "engine_live_sha256_mismatch"
    with pytest.raises(T9.T9Error) as ei:
        T9.verify_fixed_engine_pins(grid_path=fake)
    assert ei.value.code == "grid_kernel_live_sha256_mismatch"
    rec = json.loads((MEDCV / T9.CHANGE_RECORD_REL).read_text())
    bad_rec = copy.deepcopy(rec)
    bad_rec["post_change_files"]["rob_engine.py"]["sha256"] = "0" * 64
    p1 = tmp_path / "change_bad_eng.json"
    p1.write_text(json.dumps(bad_rec), encoding="utf-8")
    with pytest.raises(T9.T9Error) as ei:
        T9.load_change_record_pins(change_record_path=p1)
    assert ei.value.code == "change_record_engine_pin_mismatch"
    bad_rec2 = copy.deepcopy(rec)
    bad_rec2["post_change_files"]["rob_grid_kernel.py"]["sha256"] = "0" * 64
    p2 = tmp_path / "change_bad_grid.json"
    p2.write_text(json.dumps(bad_rec2), encoding="utf-8")
    with pytest.raises(T9.T9Error) as ei:
        T9.load_change_record_pins(change_record_path=p2)
    assert ei.value.code == "change_record_grid_kernel_pin_mismatch"
    man = json.loads((MEDCV / T9.DINOV2REF_MANIFEST_REL).read_text())
    man_bad = copy.deepcopy(man)
    man_bad["feature_file"]["sha256"] = "1" * 64
    mp_bad = tmp_path / "p0f1_bad_manifest.json"
    mp_bad.write_text(json.dumps(man_bad), encoding="utf-8")
    with pytest.raises(T9.T9Error) as ei:
        T9.verify_dinov2ref_manifest(manifest_path=mp_bad)
    assert ei.value.code == "dinov2ref_manifest_pin_mismatch"


# --------------------------------------------------------------------------- #
# pHash, Hamming, pair graph, connected components
# --------------------------------------------------------------------------- #
def test_phash_rule_and_determinism():
    solid = Image.new("RGB", (16, 16), (128, 128, 128))
    assert T9.compute_phash_pil(solid) == 0
    rng = np.random.default_rng(3)
    im = Image.fromarray(rng.integers(0, 256, size=(24, 20, 3),
                                      dtype=np.uint8), "RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    raw = buf.getvalue()
    sha, ph = T9.hash_and_phash_bytes(raw)
    assert sha == hashlib.sha256(raw).hexdigest()
    assert 0 <= ph < (1 << 63)
    assert ph == T9.compute_phash_pil(im)
    assert ph == _ref_phash(im)
    assert T9.hash_and_phash_bytes(raw) == (sha, ph)
    arr = np.asarray(im).copy()
    arr[0, 0, 0] = (int(arr[0, 0, 0]) + 1) % 256
    raw2 = T9._png_bytes(Image.fromarray(arr, "RGB"))
    sha2, ph2 = T9.hash_and_phash_bytes(raw2)
    assert sha2 != sha
    assert T9.hamming64(ph, ph2) <= 8


def test_popcount_hamming_near_pairs_and_thresholds():
    vals = np.array([0, 1, (1 << 8) - 1, (1 << 9) - 1, (1 << 63) - 1],
                    dtype=np.uint64)
    got = T9.popcount_u64(vals)
    want = [int(v).bit_count() for v in vals]
    assert [int(x) for x in got] == want
    assert T9.hamming64(0, (1 << 8) - 1) == 8
    assert T9.hamming64(0, (1 << 9) - 1) == 9
    ph = [0, (1 << 6) - 1, (1 << 8) - 1, (1 << 9) - 1, (1 << 10) - 1]
    pairs6 = T9.near_pairs(ph, 6)
    pairs8 = T9.near_pairs(ph, 8)
    pairs10 = T9.near_pairs(ph, 10)
    assert (0, 1, 6) in pairs6
    assert all(d <= 6 for _i, _j, d in pairs6)
    assert (0, 2, 8) in pairs8 and (0, 2, 8) not in pairs6
    assert (0, 3, 9) in pairs10 and (0, 3, 9) not in pairs8
    assert (0, 4, 10) in pairs10
    all_pairs, by_thr = T9.near_pairs_by_threshold(ph, (6, 8, 10))
    assert set(by_thr.keys()) == {6, 8, 10}
    assert by_thr[6] == pairs6
    assert by_thr[8] == pairs8
    assert by_thr[10] == pairs10
    assert len(all_pairs) == len(pairs10)
    assert set((i, j, d) for i, j, d in by_thr[6]) <= set(
        (i, j, d) for i, j, d in by_thr[8]) <= set(
        (i, j, d) for i, j, d in by_thr[10])
    # brute-force agreement on random phashes for 6, 8, 10
    rng = np.random.default_rng(11)
    arr = [int(x) for x in rng.integers(0, 1 << 63, size=25,
                                        dtype=np.uint64)]
    for thr in (6, 8, 10):
        got_set = set(T9.near_pairs(arr, thr))
        want_set = set()
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                d = T9.hamming64(arr[i], arr[j])
                if d <= thr:
                    want_set.add((i, j, d))
        assert got_set == want_set


def test_connected_groups_and_union_collapse_groups():
    groups = T9.connected_groups(
        6, [(0, 1, 5), (1, 2, 8), (3, 4, 0)])
    assert groups == [[0, 1, 2], [3, 4]]
    assert T9.connected_groups(3, []) == []
    cg = T9.collapse_groups_from_pairs(
        6, [[0, 1], [4, 5]], [(1, 2, 3), (2, 3, 3)])
    assert cg == [[0, 1, 2, 3], [4, 5]]
    cg2 = T9.collapse_groups_from_pairs(
        6, [[0, 1], [4, 5]], [(0, 4, 9)])
    assert cg2 == [[0, 1, 4, 5]]
    assert T9.collapse_groups_from_pairs(4, [[1, 3]], []) == [[1, 3]]


def test_observed_t4_blocks_on_hand_fixture_and_fold_free():
    def _obs(folds):
        items = [
            {"patient": "p1", "fold": folds[0]},
            {"patient": "p1", "fold": folds[1]},
            {"patient": "p2", "fold": folds[2]},
            {"patient": "p3", "fold": folds[3]},
            {"patient": "p2", "fold": folds[4]},
            {"patient": "p4", "fold": folds[5]},
        ]
        shas = ["%064x" % x for x in (1, 1, 2, 3, 4, 5)]
        B = ((1 << 12) - 1) << 4
        C = ((1 << 12) - 1) << 24
        phashes = [0, 0, B, B ^ 0xFF, B ^ 0x0F, C]
        join_counts = {
            "n_images": 6, "n_image_keys_unique": 6,
            "n_duplicate_image_keys": 0, "n_images_unjoined": 0,
            "n_metadata_rows": 6, "n_metadata_without_image": 0,
        }
        return T9.build_t4_observed(
            items, shas, phashes, metadata_bytes=123,
            metadata_sha256="a" * 64, join_counts=join_counts), phashes, shas

    (obs, ex_g, nh, ng), phashes, shas = _obs((0, 0, 1, 2, 1, 3))
    assert ex_g == [[0, 1]]
    assert ng == [[0, 1], [2, 3, 4]]
    assert [(i, j, d) for i, j, d in nh] == [
        (0, 1, 0), (2, 3, 8), (2, 4, 4), (3, 4, 4)]
    ex = obs["exact"]
    assert ex["n_groups"] == 1 and ex["n_images_in_groups"] == 2
    assert ex["n_pairs"] == 1 and ex["n_within_group_pairs"] == 1
    assert ex["group_size_distribution"] == {"2": 1}
    nr = obs["near"]
    assert nr["n_groups"] == 2 and nr["n_images_in_groups"] == 5
    assert nr["n_pairs"] == 4 and nr["n_within_group_pairs"] == 4
    assert nr["group_size_distribution"] == {"2": 1, "3": 1}
    assert nr["n_groups_crossing_patients"] == 1
    assert nr["n_images_in_cross_patient_groups"] == 3
    assert nr["pair_hamming_distribution"] == {
        "0": 1, "1": 0, "2": 0, "3": 0, "4": 2,
        "5": 0, "6": 0, "7": 0, "8": 1}
    want_exact_digest = hashlib.sha256(
        ("\n".join(sorted(shas)) + "\n").encode("utf-8")).hexdigest()
    want_phash_digest = hashlib.sha256(
        ("\n".join(sorted("%016x" % p for p in phashes)) + "\n").encode(
            "utf-8")).hexdigest()
    assert obs["exact_duplicate_image_digest"] == want_exact_digest
    assert obs["phash_image_digest"] == want_phash_digest
    assert T9.compare_t4(obs, obs)["match"] is True
    assert T9.assert_aggregate_only(obs) == []
    # different fold assignment changes only fold-dependent fields
    (obs2, _, _, _), _, _ = _obs(tuple([f % 5 for f in range(6)]))
    assert T9._strip_fold_fields(obs) == T9._strip_fold_fields(obs2)
    assert T9.compare_t4(obs, obs2)["match"] is True


# --------------------------------------------------------------------------- #
# img_id format, collapse, representative lowest img_id, arm recount
# --------------------------------------------------------------------------- #
def test_img_id_format_analysis():
    recs = [{"img_id": "PAT_001_002_003.png"},
            {"img_id": "PAT_004_005_006.png"},
            {"img_id": "PAT_007_008_009.png"}]
    fmt = T9.img_id_format_analysis(recs)
    assert fmt["format_consistent"] is True
    assert fmt["n_ids"] == 3 and fmt["n_unique"] == 3
    assert fmt["checks"]["all_unique"] is True
    assert fmt["checks"]["all_have_image_extension"] is True
    assert fmt["checks"]["safe_unique_tokens"] is True
    assert fmt["checks"]["all_same_shape_template"] is True
    assert fmt["order_rule"] == T9.IMG_ID_ORDER_RULE
    assert "PAT_" not in json.dumps(fmt)
    assert T9.assert_aggregate_only(fmt) == []
    # duplicate ids
    fmt2 = T9.img_id_format_analysis(recs + [recs[0]])
    assert fmt2["checks"]["all_unique"] is False
    assert fmt2["format_consistent"] is False
    # whitespace / path separators / empty / non-ascii
    bad = T9.img_id_format_analysis([
        {"img_id": " a.png"}, {"img_id": "b/c.png"}, {"img_id": ""},
        {"img_id": "\u00e9.png"}])
    assert bad["checks"]["no_whitespace"] is False
    assert bad["checks"]["no_path_separators"] is False
    assert bad["checks"]["all_nonempty"] is False
    assert bad["checks"]["all_ascii"] is False
    assert bad["format_consistent"] is False


def _hand_records():
    return [
        {"patient_id": "pA", "img_id": "i0", "diagnostic": "ACK",
         "label": 0, "biopsied": 1},
        {"patient_id": "pA", "img_id": "i1", "diagnostic": "BCC",
         "label": 1, "biopsied": 1},
        {"patient_id": "pC", "img_id": "i2", "diagnostic": "ACK",
         "label": 0, "biopsied": 1},
        {"patient_id": "pC", "img_id": "i3", "diagnostic": "BCC",
         "label": 1, "biopsied": 0},
        {"patient_id": "pB", "img_id": "i4", "diagnostic": "ACK",
         "label": 0, "biopsied": 1},
        {"patient_id": "pH", "img_id": "i5", "diagnostic": "ACK",
         "label": 0, "biopsied": 0},
        {"patient_id": "pD", "img_id": "i6", "diagnostic": "ACK",
         "label": 0, "biopsied": 1},
        {"patient_id": "pD", "img_id": "i7", "diagnostic": "ACK",
         "label": 0, "biopsied": 1},
        {"patient_id": "pE", "img_id": "i8", "diagnostic": "ACK",
         "label": 0, "biopsied": 0},
        {"patient_id": "pF", "img_id": "i9", "diagnostic": "BCC",
         "label": 1, "biopsied": 1},
        {"patient_id": "pG", "img_id": "i10", "diagnostic": "BCC",
         "label": 1, "biopsied": 1},
    ]


def _block(bits, shift):
    return ((1 << bits) - 1) << shift


def test_collapse_lowest_img_id_representative_and_label_rebuild():
    recs = _hand_records()
    shas = ["%064x" % x for x in (11, 22, 33, 44, 22, 55, 66, 66, 77, 88, 99)]
    P0 = _block(12, 0)
    PC = _block(12, 13)
    PDE = _block(12, 26)
    PFG = _block(12, 39)
    P5 = _block(11, 52)
    ph = [P0, 0, PC, PC ^ 7, 0, P5, PDE, PDE, PDE ^ 7, PFG, PFG ^ 7]
    plan = T9.compute_collapse(recs, shas, ph)
    # groups [1,4], [2,3], [6,7,8], [9,10]; lexicographic lowest img_id in
    # [9,10] is "i10" (row 10), not row 9, so row 10 is kept.
    assert plan["collapse_groups"] == [[1, 4], [2, 3], [6, 7, 8], [9, 10]]
    assert sorted(plan["dropped_rows"]) == [3, 4, 7, 8, 9]
    assert plan["kept_rows"] == [0, 1, 2, 5, 6, 10]
    c = plan["counts"]
    assert c["representative_mode_used"] == "min_img_id"
    assert c["n_groups_representative_differs_from_min_row"] == 1
    assert c["n_groups_representative_same_as_min_row"] == 3
    assert c["representative_differs_from_min_row_rule"] is True
    assert c["n_kept_rows_differ_from_min_row_rule"] == 2
    assert c["kept_rows_digest_min_row_rule"] != c["kept_rows_digest"]
    alt = T9.compute_collapse(recs, shas, ph,
                              representative_rule="min_row_index")
    assert alt["kept_rows"] == [0, 1, 2, 5, 6, 9]
    assert alt["counts"]["n_groups_representative_differs_from_min_row"] == 0
    assert c["n_images_before"] == 11 and c["n_images_after"] == 6
    assert c["n_images_dropped"] == 5
    assert c["n_patients_before"] == 8 and c["n_patients_after"] == 5
    assert c["n_patients_dropped"] == 3
    assert c["n_collapse_groups"] == 4
    assert c["n_groups_by_family"] == {
        "exact_only": 1, "near_only": 2, "both": 1}
    assert c["dropped_by_family"] == {
        "exact_only": 1, "near_only": 2, "both": 2}
    assert c["all_dropped_accounted"] is True
    assert c["n_positive_patients_after"] == 2
    assert c["n_negative_patients_after"] == 3
    assert c["n_patient_label_changes_vs_original_cohort"] == 1
    assert c["biopsied_mask_unchanged"] is True
    assert T9.assert_aggregate_only(c) == []
    kept = [recs[i] for i in plan["kept_rows"]]
    arms = T9.recount_arms(kept)
    assert arms["A"] == {"n_patients": 5, "n_positive_patients": 2,
                         "n_negative_patients": 3, "n_images": 6}
    assert arms["B"] == {"n_patients": 4, "n_positive_patients": 2,
                         "n_negative_patients": 2, "n_images": 5}
    assert arms["C"] == arms["B"]
    assert arms["A_restricted"] == {
        "n_patients": 4, "n_positive_patients": 2,
        "n_negative_patients": 2, "n_images": 5}
    # row-index mode keeps the same counts but different rows
    assert alt["counts"]["n_patients_dropped"] == 3
    assert T9.recount_arms([recs[i] for i in alt["kept_rows"]]) == arms


def test_collapse_empties_patient_and_lexicographic_order():
    recs = [
        {"patient_id": "p1", "img_id": "img_9.png", "diagnostic": "BCC",
         "label": 1, "biopsied": 1},
        {"patient_id": "p2", "img_id": "img_10.png", "diagnostic": "ACK",
         "label": 0, "biopsied": 1},
    ]
    shas = ["%064x" % 1, "%064x" % 2]
    ph = [0, 0]
    plan = T9.compute_collapse(recs, shas, ph)
    assert plan["collapse_groups"] == [[0, 1]]
    # Python str order: "img_10.png" < "img_9.png" ('1' < '9')
    assert plan["kept_rows"] == [1]
    assert plan["dropped_rows"] == [0]
    c = plan["counts"]
    assert c["n_groups_representative_differs_from_min_row"] == 1
    assert c["n_patients_dropped"] == 1
    assert c["n_positive_patients_after"] == 0
    assert c["n_negative_patients_after"] == 1
    alt = T9.compute_collapse(recs, shas, ph,
                              representative_rule="min_row_index")
    assert alt["kept_rows"] == [0]
    assert alt["counts"]["n_patients_dropped"] == 1
    assert alt["counts"]["n_negative_patients_after"] == 0
    # representative order is numeric-parsing-free: numeric lowest would be 9
    with pytest.raises(T9.T9Error) as ei:
        T9.compute_collapse(recs, shas, ph, representative_rule="bad")
    assert ei.value.code == "representative_rule_invalid"


def test_collapse_rejects_bad_img_ids():
    recs = [{"patient_id": "p", "img_id": "", "label": 0, "biopsied": 0},
            {"patient_id": "q", "img_id": "x.png", "label": 0,
             "biopsied": 0}]
    shas = ["%064x" % 1, "%064x" % 2]
    ph = [0, 1]
    with pytest.raises(T9.T9Error) as ei:
        T9.compute_collapse(recs, shas, ph)
    assert ei.value.code == "img_id_missing"
    recs2 = [recs[1], dict(recs[1], patient_id="q2")]
    with pytest.raises(T9.T9Error) as ei:
        T9.compute_collapse(recs2, shas, ph)
    assert ei.value.code == "img_id_not_unique"


def test_recount_arms_full_and_biopsied():
    recs = [
        {"patient_id": "a", "img_id": "1", "diagnostic": "BCC",
         "label": 1, "biopsied": 1},
        {"patient_id": "a", "img_id": "2", "diagnostic": "ACK",
         "label": 0, "biopsied": 0},
        {"patient_id": "b", "img_id": "3", "diagnostic": "ACK",
         "label": 0, "biopsied": 0},
        {"patient_id": "c", "img_id": "4", "diagnostic": "MEL",
         "label": 1, "biopsied": 0},
        {"patient_id": "c", "img_id": "5", "diagnostic": "BCC",
         "label": 1, "biopsied": 1},
    ]
    arms = T9.recount_arms(recs)
    assert arms["A"] == {"n_patients": 3, "n_positive_patients": 2,
                         "n_negative_patients": 1, "n_images": 5}
    assert arms["B"] == {"n_patients": 2, "n_positive_patients": 2,
                         "n_negative_patients": 0, "n_images": 2}
    assert arms["C"] == arms["B"]
    assert arms["A_restricted"] == {
        "n_patients": 2, "n_positive_patients": 2,
        "n_negative_patients": 0, "n_images": 4}
    full = T9._full_cohort_counts(recs)
    assert full["n_images_dropped"] == 0
    assert full["n_patients_dropped"] == 0
    assert full["n_biopsied_images_after"] == 2
    assert T9.engine_counts_consistent(
        {"data": {"n_images": 5, "n_patients": 3,
                  "n_positive_patients": 2, "n_negative_patients": 1,
                  "n_biopsied_images": 2, "n_biopsied_patients": 2,
                  "n_images_A_restricted": 4}}, arms) is True
    assert T9.engine_counts_consistent(
        {"data": {"n_images": 4}}, arms) is False


# --------------------------------------------------------------------------- #
# Threshold group aggregates
# --------------------------------------------------------------------------- #
def test_threshold_group_aggregate_matches_bruteforce():
    recs = [
        {"patient_id": "p1", "img_id": "a"}, {"patient_id": "p1", "img_id": "b"},
        {"patient_id": "p2", "img_id": "c"}, {"patient_id": "p3", "img_id": "d"},
        {"patient_id": "p2", "img_id": "e"}, {"patient_id": "p4", "img_id": "f"},
    ]
    shas = ["%064x" % x for x in (1, 1, 2, 3, 4, 5)]
    B = ((1 << 12) - 1) << 4
    C = ((1 << 12) - 1) << 24
    ph = [0, 0, B, B ^ 0xFF, B ^ 0x0F, C]
    exact = T9.exact_groups_from_shas(shas)
    _, by_thr = T9.near_pairs_by_threshold(ph, (6, 8, 10))
    for thr in (6, 8, 10):
        pairs_t = by_thr[thr]
        agg = T9.threshold_group_aggregate(
            recs, shas, ph, exact_groups_list=exact, near_pairs_t=pairs_t,
            threshold=thr)
        groups = T9.connected_groups(len(recs), pairs_t)
        assert agg["threshold"] == thr
        assert agg["n_exact_groups"] == len(exact)
        assert agg["n_duplicate_groups"] == len(groups)
        assert agg["n_near_pairs"] == len(pairs_t)
        assert agg["near"]["n_groups"] == len(groups)
        assert agg["near"]["n_pairs"] == len(pairs_t)
        assert agg["near"]["n_images_in_groups"] == sum(
            len(g) for g in groups)
        assert set(agg["near"]["pair_hamming_distribution"].keys()) == {
            str(d) for d in range(thr + 1)}
        assert sum(agg["near"]["pair_hamming_distribution"].values()) == len(
            pairs_t)
        cross = [g for g in groups
                 if len({recs[i]["patient_id"] for i in g}) > 1]
        assert agg["n_duplicate_groups_crossing_patients"] == len(cross)
        assert agg["n_images_in_cross_patient_duplicate_groups"] == sum(
            len(g) for g in cross)
        assert not any("fold" in k.lower()
                       for k in json.dumps(agg).replace('"', ' ').split()
                       if ":" in k)
        assert T9.assert_aggregate_only(agg) == []
    assert len(by_thr[6]) <= len(by_thr[8]) <= len(by_thr[10])


# --------------------------------------------------------------------------- #
# Group-aware folds
# --------------------------------------------------------------------------- #
def test_patient_component_folds_group_aware():
    pids = ["PA", "PB", "PC", "PD", "PE", "PF"]
    recs = [{"patient_id": p, "img_id": "i%d.png" % i,
             "label": 1 if i % 2 == 0 else 0, "biopsied": i % 2,
             "diagnostic": "BCC" if i % 2 == 0 else "ACK"}
            for i, p in enumerate(pids)]
    # groups connect PA-PB-PC (via images 0,2 and 1,2) and PD-PE; PF singleton
    groups = [[0, 2], [1, 2], [3, 4]]
    res = T9.patient_component_folds(recs, groups, salt=T9.SALT)
    folds = res["folds"]
    fA = int(E.fold_of_patient("PA", T9.SALT))
    fD = int(E.fold_of_patient("PD", T9.SALT))
    assert folds["PA"] == folds["PB"] == folds["PC"] == fA
    assert folds["PD"] == folds["PE"] == fD
    assert folds["PF"] == int(E.fold_of_patient("PF", T9.SALT))
    st = res["stats"]
    assert st["n_patients"] == 6
    assert st["n_components"] == 3
    assert st["component_size_distribution"] == {"1": 1, "2": 1, "3": 1}
    assert st["n_multi_patient_components"] == 2
    assert st["n_patients_in_multi_patient_components"] == 5
    expected_changed = sum(
        1 for p in pids
        if int(E.fold_of_patient(p, T9.SALT)) != folds[p])
    assert st["n_patients_fold_changed_vs_sha_rule"] == expected_changed
    assert st["n_duplicate_groups_crossing_folds"] == 0
    assert st["n_images_in_cross_fold_duplicate_groups"] == 0
    assert st["all_duplicate_groups_same_fold"] is True
    assert st["all_patients_one_fold"] is True
    assert st["patients_crossing_outer_folds"] == 0
    assert st["fold_rule"] == T9.GROUP_AWARE_FOLD_RULE
    assert sum(st["fold_sizes_patients"]) == 6
    assert sum(st["fold_sizes_images"]) == 6
    assert sum(st["fold_sizes_biopsied_images"]) == 3
    assert sum(st["fold_sizes_biopsied_patients"]) == 3
    assert T9.assert_aggregate_only(st) == []
    # every duplicate group's images share one fold
    for g in groups:
        assert len({folds[recs[i]["patient_id"]] for i in g}) == 1
    # standard fold counts basic sums
    fc = T9.standard_fold_counts(recs, salt=T9.SALT)
    assert fc["fold_rule"] == T9.FOLD_RULE
    assert sum(fc["fold_sizes_patients"]) == 6
    assert sum(fc["fold_sizes_images"]) == 6
    assert T9.assert_aggregate_only(fc) == []


def test_run_config_with_folds_rejects_missing_and_restores(monkeypatch):
    orig = E.fold_of_patient
    records = [{"patient_id": "x", "label": 1, "biopsied": 1,
                "img_id": "a"}, {"patient_id": "y", "label": 0,
                                 "biopsied": 1, "img_id": "b"}]
    with pytest.raises(T9.T9Error) as ei:
        T9.run_config_with_folds(
            np.zeros((2, 1)), records, folds_map={}, salt=T9.SALT,
            backbone="clip", pooling="max")
    assert ei.value.code == "fold_map_missing"
    assert E.fold_of_patient is orig
    # empty map with matching pids? test restoring after an engine error:
    calls = []

    def fake_orig(pid, salt=E.DEFAULT_SALT):
        return 0

    # patch the engine hook with our own to force a clean restore check
    fake_map = {"x": 0, "y": 0}
    # send an intentionally invalid requested_dim so run_config raises after
    # the hook is installed; E.fold_of_patient must be restored.
    with pytest.raises(E.EvalError):
        T9.run_config_with_folds(
            np.zeros((2, 1)), records, folds_map=fake_map, salt=T9.SALT,
            backbone="clip", pooling="max", expected_dim=99)
    assert E.fold_of_patient is orig


# --------------------------------------------------------------------------- #
# Aggregate-only guard
# --------------------------------------------------------------------------- #
def test_aggregate_only_guard_catches_bad_objects():
    assert T9.assert_aggregate_only({"n_images": 2298, "n_patients": 1373}) == []
    assert T9.assert_aggregate_only({"patient_id": "x"})
    assert T9.assert_aggregate_only({"image_id": "x"})
    assert T9.assert_aggregate_only({"nested": {"img_key": "x"}})
    assert T9.assert_aggregate_only({"nested": {"img_id": "x"}})
    assert T9.assert_aggregate_only({"vals": list(range(101))})
    assert T9.assert_aggregate_only({"score_rows": []})
    assert T9.assert_aggregate_only({"oof_rows": []})


# --------------------------------------------------------------------------- #
# Metadata / features / join helpers on the synthetic fixture
# --------------------------------------------------------------------------- #
def test_metadata_features_join_functions(tmp_path):
    fix = T9.make_synthetic_fixture(tmp_path / "input", n_patients=40,
                                    n_pos=20, dim=4, seed=7)
    meta_path = Path(fix["metadata_path"])
    text, nbytes, sha = T9.verify_metadata_file(meta_path,
                                                enforce_pins=False)
    assert nbytes == meta_path.stat().st_size
    assert sha == hashlib.sha256(meta_path.read_bytes()).hexdigest()
    with pytest.raises(T9.T9Error) as ei:
        T9.verify_metadata_file(meta_path, enforce_pins=True)
    assert ei.value.code == "metadata_bytes_mismatch"
    parsed = E.parse_metadata(text)
    recs = parsed["records"]
    assert len(recs) == 80
    assert sum(int(r["biopsied"]) for r in recs) == 40
    assert sum(int(r["label"]) for r in recs) == 20

    root = tmp_path / "input"
    assert Path(T9.resolve_mirror_dir(input_root=str(root))).resolve() == \
        Path(fix["mirror_dir"]).resolve()
    assert Path(T9.resolve_metadata_path(input_root=str(root))).resolve() == \
        meta_path.resolve()
    with pytest.raises(T9.T9Error) as ei:
        T9.resolve_mirror_dir(input_root=str(tmp_path / "empty"))
    assert ei.value.code == "mirror_mount_count"

    for b in T9.BACKBONES:
        fp = T9.resolve_features_file(input_root=str(root), backbone=b)
        assert Path(fp).resolve() == Path(
            fix["features_paths"][b]).resolve()
        feats, finfo = T9.load_features(fp, enforce_pins=False, backbone=b)
        assert feats.shape == (80, 4) and np.all(np.isfinite(feats))
        assert finfo["backbone"] == b
        assert finfo["feature_key"] == "embed" and finfo["n_done"] == 80
        assert finfo["file_bytes"] == Path(fp).stat().st_size
        with pytest.raises(T9.T9Error) as ei:
            T9.load_features(fp, enforce_pins=True, backbone=b)
        assert ei.value.code == "feature_file_bytes_mismatch"
    with pytest.raises(T9.T9Error) as ei:
        T9.backbone_cfg("dinov2cx11")
    assert ei.value.code == "backbone_unknown"
    with pytest.raises(T9.T9Error) as ei:
        T9.resolve_features_file(input_root=str(tmp_path / "noinput"),
                                 backbone="clip")
    assert ei.value.code == "feature_file_match_count"

    imgs = T9.discover_image_files(fix["mirror_dir"],
                                   exclude_path=fix["metadata_path"])
    assert len(imgs) == 80
    paths_by_row, counts = T9.join_images_to_metadata(recs, imgs)
    assert len(paths_by_row) == 80 and all(paths_by_row)
    assert counts == {
        "n_images": 80, "n_image_keys_unique": 80,
        "n_duplicate_image_keys": 0, "n_images_unjoined": 0,
        "n_metadata_rows": 80, "n_metadata_without_image": 0}
    extra = Path(fix["mirror_dir"]) / "unjoined.png"
    extra.write_bytes(b"not-an-image")
    with pytest.raises(T9.T9Error) as ei:
        T9.join_images_to_metadata(recs, imgs + [str(extra)])
    assert ei.value.code == "join_fail_closed"


# --------------------------------------------------------------------------- #
# VM runner on synthetic fixtures (subset smoke + resume)
# --------------------------------------------------------------------------- #
def _run_subset(tmp_path, fixture, out_dir, cell_ids, resume=True,
                max_iter=80, write_private=True, projection_enabled=False):
    return T9.run_vm(
        out_dir, "p0author/test-slug", 5, kernel_title="test-slug",
        input_root=fixture["input_root"], synthetic=True, enforce_pins=False,
        expected_t4=None, private_dir=str(tmp_path / "priv"), max_iter=max_iter,
        workers=1, phash_workers=2, only_cell_ids=cell_ids, resume=resume,
        write_private=write_private, projection_enabled=projection_enabled)


def test_run_vm_synthetic_subset_ci_policy_and_resume(tmp_path):
    fix = T9.make_synthetic_fixture(tmp_path / "input", n_patients=40,
                                    n_pos=20, dim=4, seed=7)
    cids = ["group_aware__dinov2ref__t8__max",
            "duplicate_collapsed__dinov2ref__t8__max"]
    out = tmp_path / "run"
    res = _run_subset(tmp_path, fix, out, cids)
    assert res["status"] == "SYNTHETIC_OK"
    assert res["task"] == T9.TASK_ID
    assert res["banner"] == T9.BANNER
    assert res["protocol_banner"] == T9.PROTOCOL_BANNER
    assert res["stamp"] == T9.STAMP
    assert res["n_cells_expected"] == 36 and res["n_cells_complete"] == 2
    assert len(res["cells"]) == 2
    assert (out / T9.RESULT_NAME).is_file()
    assert (out / T9.MANIFEST_NAME).is_file()
    assert (out / T9.EVENTS_NAME).is_file()
    assert len(list((out / T9.CELLS_DIRNAME).glob("*.json"))) == 2
    assert T9.assert_aggregate_only(res) == []
    assert len(list((tmp_path / "priv").glob("*.npz"))) == 2
    for c in res["cells"]:
        assert c["status"] == "OK"
        assert c["salt"] == "p0-split-01"
        assert c["ci"] is None and c["reason"] == T9.CI_REASON
        assert c["primary_delta_select"]["ci"] is None
        assert c["secondary_deltas"]["delta_images"]["ci"] is None
        assert c["secondary_deltas"]["delta_train"]["ci"] is None
        assert all(c["arms"][a]["ci"] is None
                   for a in ("A", "B", "C", "A_restricted"))
        assert c["arm_recount_match"] is True
        assert c["engine_counts_match"] is True
        assert c["fold_counts_match"] is True
        assert all(isinstance(v, bool) and v is True
                   for v in c["checks"].values())
        arms = c["arms"]
        for a in ("A", "B", "C", "A_restricted"):
            assert 0.0 <= arms[a]["auroc"] <= 1.0
            op = arms[a]["sensitivity_at_spec_0_90"]
            assert op["target_specificity"] == 0.90
            assert op["threshold_percentile"] == 90.0
            assert 0.0 <= op["sensitivity"] <= 1.0
            assert 0.0 <= op["achieved_specificity"] <= 1.0
            assert "90th percentile" in op["threshold_rule"]
        assert abs(c["primary_delta_select"]["point"] - (
            arms["A"]["auroc"] - arms["A_restricted"]["auroc"])) < 1e-12
        assert abs(c["secondary_deltas"]["delta_images"]["point"] - (
            arms["A_restricted"]["auroc"] - arms["B"]["auroc"])) < 1e-12
        assert abs(c["secondary_deltas"]["delta_train"]["point"] - (
            arms["B"]["auroc"] - arms["C"]["auroc"])) < 1e-12
        assert c["secondary_deltas"]["decomposition"]["within_tolerance"]
        assert T9.assert_aggregate_only(c) == []
    ga = [c for c in res["cells"] if c["analysis"] == "group_aware"][0]
    assert ga["fold_counts"]["n_duplicate_groups_crossing_folds"] == 0
    assert ga["fold_counts"]["n_images_in_cross_fold_duplicate_groups"] == 0
    assert ga["fold_counts"]["all_duplicate_groups_same_fold"] is True
    assert ga["fold_counts"]["all_patients_one_fold"] is True
    assert ga["fold_counts"]["patients_crossing_outer_folds"] == 0
    assert ga["fold_counts"]["fold_rule"] == T9.GROUP_AWARE_FOLD_RULE
    assert ga["cohort_counts"]["n_patients_dropped"] == 0
    assert ga["collapse_counts"] is None
    col = [c for c in res["cells"]
           if c["analysis"] == "duplicate_collapsed"][0]
    cc = col["cohort_counts"]
    assert cc["n_images_before"] == 80 and cc["n_images_after"] == 77
    assert cc["n_images_dropped"] == 3
    assert cc["n_patients_before"] == 40 and cc["n_patients_after"] == 40
    assert cc["n_patients_dropped"] == 0
    assert cc["n_collapse_groups"] == 3
    assert cc["dropped_by_family"] == {
        "exact_only": 1, "near_only": 2, "both": 0}
    assert cc["biopsied_mask_unchanged"] is True
    assert cc["representative_mode_used"] == "min_img_id"
    assert isinstance(cc["n_groups_representative_differs_from_min_row"], int)
    assert col["arm_counts"]["A"] == {
        "n_patients": 40, "n_positive_patients": 20,
        "n_negative_patients": 20, "n_images": 77}
    assert col["arm_counts"]["B"]["n_images"] == 40
    assert col["arm_counts"]["A_restricted"]["n_images"] == 77
    assert col["fold_counts"]["fold_rule"] == T9.FOLD_RULE
    res_text = (out / T9.RESULT_NAME).read_text(encoding="utf-8")
    ev_text = (out / T9.EVENTS_NAME).read_text(encoding="utf-8")
    cell_texts = [p.read_text(encoding="utf-8")
                  for p in sorted((out / T9.CELLS_DIRNAME).glob("*.json"))]
    for text in [res_text, ev_text] + cell_texts:
        assert "SYN_P" not in text and "sim_" not in text
        assert "b3-fold" not in text
    assert str(tmp_path) not in res_text
    for line in ev_text.splitlines():
        if line.strip():
            ev = json.loads(line)
            assert T9.assert_aggregate_only(ev) == []
    tga = res["threshold_group_aggregates"]
    assert set(tga.keys()) == {"6", "8", "10"}
    assert tga["6"]["n_near_pairs"] <= tga["8"]["n_near_pairs"] <= \
        tga["10"]["n_near_pairs"]
    assert all("n_duplicate_groups" in tga[k] for k in ("6", "8", "10"))

    # partial resume: delete one cell file, rerun; 1 skipped, 1 recomputed
    ga_path = out / T9.CELLS_DIRNAME / (cids[0] + ".json")
    ga_sha = hashlib.sha256(ga_path.read_bytes()).hexdigest()
    (out / T9.CELLS_DIRNAME / (cids[1] + ".json")).unlink()
    res2 = _run_subset(tmp_path, fix, out, cids, resume=True)
    assert res2["status"] == "SYNTHETIC_OK"
    assert res2["resume"]["n_skipped_completed"] == 1
    assert res2["resume"]["n_computed"] == 1
    assert hashlib.sha256(ga_path.read_bytes()).hexdigest() == ga_sha
    assert res2["n_cells_complete"] == 2


def test_run_vm_real_requires_gate_and_t4_mismatch_stops(tmp_path):
    fix = T9.make_synthetic_fixture(tmp_path / "input", n_patients=40,
                                    n_pos=20, dim=4, seed=7)
    with pytest.raises(T9.T9Error) as ei:
        T9.run_vm(tmp_path / "out0", "p0author/test-slug", 1,
                  input_root=fix["input_root"], synthetic=False,
                  enforce_pins=False, expected_t4=None)
    assert ei.value.code == "freeze_gate_invalid"
    assert not (tmp_path / "out0" / T9.RESULT_NAME).exists()
    out1 = tmp_path / "out1"
    with pytest.raises(T9.T9Error) as ei:
        T9.run_vm(out1, "p0author/test-slug", 1,
                  input_root=fix["input_root"], synthetic=True,
                  enforce_pins=False,
                  expected_t4=copy.deepcopy(T9.EXPECTED_T4),
                  private_dir=str(tmp_path / "priv1"),
                  max_iter=50, phash_workers=2, projection_enabled=False)
    assert ei.value.code == "t4_reproduction_mismatch"
    assert ei.value.detail["mismatches"]
    assert not (out1 / T9.RESULT_NAME).exists()
    assert not (out1 / T9.CELLS_DIRNAME / "group_aware__dinov2ref__t6__max.json"
                ).exists()


# --------------------------------------------------------------------------- #
# Kernel emitter
# --------------------------------------------------------------------------- #
def test_emit_refuses_without_freeze_and_bad_payload(tmp_path):
    proto, freeze, psha, fsha = _tmp_gate(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(T9.T9Error) as ei:
        T9.emit_kernel(out, "test-slug", 7,
                       freeze_path=tmp_path / "NO.txt",
                       protocol_path=proto)
    assert ei.value.code == "freeze_blocked"
    assert ei.value.detail["status"] == "BLOCKED_FREEZE"
    assert not (out / "kernel" / "main.py").exists()
    assert not (out / "kernel" / "kernel-metadata.json").exists()
    bad = tmp_path / "BAD.txt"
    bad.write_text("sha256: %s\n" % ("0" * 64), encoding="utf-8")
    with pytest.raises(T9.T9Error) as ei:
        T9.emit_kernel(out, "test-slug", 8, freeze_path=bad,
                       protocol_path=proto)
    assert ei.value.code == "freeze_blocked"
    assert not (out / "kernel" / "main.py").exists()
    fake_engine = tmp_path / "fake_engine.py"
    fake_engine.write_text("# not fixed\n", encoding="utf-8")
    with pytest.raises(T9.T9Error) as ei:
        T9.emit_kernel(out, "test-slug", 9, freeze_path=freeze,
                       protocol_path=proto, engine_path=fake_engine)
    assert ei.value.code == "engine_payload_sha256_mismatch"
    assert not (out / "kernel" / "main.py").exists()
    ok = T9.emit_kernel(tmp_path / "okout", "test-slug", 7,
                        freeze_path=freeze, protocol_path=proto)
    assert ok["checks"]["ok"] is True


def test_emit_kernel_ok_metadata_payload_compile_and_pins(tmp_path):
    proto, freeze, psha, fsha = _tmp_gate(tmp_path)
    out = tmp_path / "out"
    rec = T9.emit_kernel(out, "test-slug", 7, freeze_path=freeze,
                         protocol_path=proto)
    assert rec["checks"]["ok"] is True
    assert rec["checks"]["payload_roundtrip"]["ok"] is True
    assert set(rec["checks"]["payload_roundtrip"]["files"]) == {
        T9.MODULE_REL, T9.ENGINE_REL}
    assert rec["checks"]["gate_roundtrip"]["ok"] is True
    assert rec["checks"]["gate_ok"] is True
    assert rec["checks"]["engine_pin_ok"] is True
    assert rec["checks"]["grid_kernel_pin_ok"] is True
    assert rec["checks"]["dinov2ref_manifest_pin_ok"] is True
    assert rec["checks"]["n_cells_expected"] == 36
    assert rec["checks"]["token_scan"]["credential_hits"] == 0
    assert rec["protocol_sha256"] == psha
    assert rec["freeze_sha256"] == fsha
    assert rec["protocol_banner"] == T9.PROTOCOL_BANNER
    assert rec["max_unit_s"] == T9.MAX_UNIT_S
    meta = json.loads((out / "kernel" / "kernel-metadata.json").read_text())
    assert meta == {
        "code_file": "main.py",
        "competition_sources": [],
        "dataset_sources": list(T9.DATASET_SOURCES),
        "enable_gpu": False,
        "enable_internet": False,
        "enable_tpu": False,
        "id": "p0author/test-slug",
        "is_private": True,
        "kernel_sources": [],
        "kernel_type": "script",
        "language": "python",
        "session_timeout_seconds": T9.SESSION_TIMEOUT_S,
        "title": "test-slug",
    }
    assert len(meta["dataset_sources"]) == 4
    main_path = out / "kernel" / "main.py"
    assert rec["main_sha256"] == hashlib.sha256(
        main_path.read_bytes()).hexdigest()
    text = main_path.read_text(encoding="utf-8")
    assert "KERNEL_SLUG = 'p0author/test-slug'" in text
    assert "KERNEL_VERSION = 7" in text
    assert "P0T9_ALLOW_LOCAL" in text
    assert "validate_gate_record(GATE)" in text
    assert "dup_summary.json" in text
    assert psha in text and fsha in text
    assert rec["payload_pins"][T9.ENGINE_REL]["sha256"] == (
        T9.ENGINE_EXPECTED_SHA256)
    assert rec["payload_pins"][T9.MODULE_REL]["sha256"] == hashlib.sha256(
        (MEDCV / T9.MODULE_REL).read_bytes()).hexdigest()
    assert (out / "emit_record.json").is_file()
    rec2 = T9.emit_kernel(tmp_path / "full",
                          "p0author/test-slug", 7,
                          freeze_path=freeze, protocol_path=proto)
    assert rec2["checks"]["ok"] is True
    assert rec2["kernel_slug"] == "p0author/test-slug"


def test_emit_rejects_bad_slug_and_version(tmp_path):
    proto, freeze, psha, fsha = _tmp_gate(tmp_path)
    with pytest.raises(T9.T9Error) as ei:
        T9.emit_kernel(tmp_path / "a", "someone-else/test-slug", 7,
                       freeze_path=freeze, protocol_path=proto)
    assert ei.value.code == "slug_owner_mismatch"
    with pytest.raises(T9.T9Error) as ei:
        T9.emit_kernel(tmp_path / "b", "test-slug", 0,
                       freeze_path=freeze, protocol_path=proto)
    assert ei.value.code == "version_positive_int_required"
    with pytest.raises(T9.T9Error) as ei:
        T9.emit_kernel(tmp_path / "c", "", 7, freeze_path=freeze,
                       protocol_path=proto)
    assert ei.value.code == "slug_required"


# --------------------------------------------------------------------------- #
# Dry run (full 36-cell synthetic output + emit checks)
# --------------------------------------------------------------------------- #
def test_dry_run_passes_and_writes_build_record(tmp_path):
    out = tmp_path / "dry"
    rc = T9.main(["--dry-run", "--out", str(out)])
    assert rc == 0
    rec = json.loads((out / "build_record.json").read_text(encoding="utf-8"))
    assert rec["ok"] is True and rec["status"] == "PASS"
    assert rec["banner"] == T9.BANNER
    assert rec["protocol_banner"] == T9.PROTOCOL_BANNER
    assert rec["stamp"] == T9.STAMP
    failed = sorted(k for k, v in rec["checks"].items()
                    if isinstance(v, bool) and not v)
    assert failed == []
    for k in ("live_freeze_gate_ok", "fixed_engine_pins_ok",
              "dinov2ref_manifest_pin_ok", "synthetic_run_status_ok",
              "synthetic_cells_36", "synthetic_aggregate_only",
              "synthetic_no_ids_in_events", "synthetic_no_ids_in_cells",
              "synthetic_ci_null_all", "synthetic_arm_recount_match",
              "synthetic_fold_counts_match",
              "synthetic_group_aware_zero_cross_fold_groups",
              "synthetic_collapse_counts_reported",
              "synthetic_group_aggregates_6_8_10",
              "synthetic_private_scores_written",
              "synthetic_img_id_format",
              "synthetic_resume_skips_completed",
              "synthetic_t4_mismatch_stops", "freeze_refusal_missing",
              "freeze_refusal_wrong", "kernel_emit_checks_ok",
              "kernel_compiles", "kernel_metadata_ok",
              "kernel_payload_roundtrip", "kernel_gate_roundtrip",
              "kernel_engine_pin_ok", "kernel_token_scan_zero",
              "engine_pin_refusal", "kernel_gate_refusals",
              "token_scan_zero"):
        assert rec["checks"][k] is True, k


# --------------------------------------------------------------------------- #
# Pull verifier / finalize
# --------------------------------------------------------------------------- #
def _make_pulled_copy(run_out, pulled_root):
    out = Path(pulled_root) / "out"
    (out / T9.CELLS_DIRNAME).mkdir(parents=True, exist_ok=True)
    for name in (T9.RESULT_NAME, T9.MANIFEST_NAME, T9.EVENTS_NAME):
        (Path(pulled_root) / "out" / name).write_bytes(
            (Path(run_out) / name).read_bytes())
    for f in (Path(run_out) / T9.CELLS_DIRNAME).glob("*.json"):
        (out / T9.CELLS_DIRNAME / f.name).write_bytes(f.read_bytes())
    (Path(pulled_root) / "test-slug.log").write_text(
        "kernel log line\n", encoding="utf-8")
    return Path(pulled_root)


def test_pull_allowlist_verify_and_finalize(tmp_path):
    fix = T9.make_synthetic_fixture(tmp_path / "input", n_patients=40,
                                    n_pos=20, dim=4, seed=7)
    run_out = tmp_path / "run"
    res = T9.run_vm(
        run_out, "p0author/test-slug", 5,
        kernel_title="test-slug", input_root=fix["input_root"],
        synthetic=True, enforce_pins=False, expected_t4=None,
        private_dir=str(tmp_path / "priv"), max_iter=60, workers=1,
        phash_workers=2, write_private=False, projection_enabled=False)
    assert res["status"] == "SYNTHETIC_OK"
    assert res["n_cells_complete"] == 36
    pulled = _make_pulled_copy(run_out, tmp_path / "run" / "pulled")
    allow = T9.check_pulled_allowlist(pulled)
    assert allow["ok"] is True
    verify = T9.verify_pull(pulled)
    assert verify["ok"] is True, verify["problems"]
    assert verify["checks"]["no_b3_fold_reference"] is True
    assert verify["checks"]["raw_id_scan_zero"] is True
    assert verify["checks"]["events_aggregate_only"] is True
    assert verify["checks"]["cell_shas_match_manifest"] is True
    # finalize writes out/ copies and records
    rec = T9.finalize(run_out)
    assert rec["ok"] is True and rec["status"] == "PASS", sorted(
        k for k, v in rec["checks"].items() if isinstance(v, bool) and not v)
    assert (run_out / "out" / "finalize_record.json").is_file()
    assert (run_out / "out" / "verify_record.json").is_file()
    assert (run_out / "out" / "manifest.json").is_file()
    assert (run_out / "out" / T9.RESULT_NAME).is_file()
    assert len(list((run_out / "out" / T9.CELLS_DIRNAME).glob("*.json"))) == 36
    # tamper: private scores file in pulled tree is forbidden
    p2 = _make_pulled_copy(run_out, tmp_path / "pulled2")
    (p2 / "private_scores").mkdir()
    (p2 / "private_scores" / "x.npz").write_bytes(b"not-allowed")
    allow2 = T9.check_pulled_allowlist(p2)
    assert allow2["ok"] is False
    assert any("private" in x or "npz" in x for x in allow2["problems"])
    verify2 = T9.verify_pull(p2)
    assert verify2["ok"] is False
    # tamper: extra CSV in out forbidden
    p3 = _make_pulled_copy(run_out, tmp_path / "pulled3")
    (p3 / "out" / "x.csv").write_text("a,b\n", encoding="utf-8")
    assert T9.check_pulled_allowlist(p3)["ok"] is False
    # tamper: cell byte changed -> hash mismatch vs manifest
    p4 = _make_pulled_copy(run_out, tmp_path / "pulled4")
    cpath = p4 / "out" / T9.CELLS_DIRNAME / "group_aware__dinov2ref__t6__max.json"
    cpath.write_text(cpath.read_text(encoding="utf-8") + " ", encoding="utf-8")
    verify4 = T9.verify_pull(p4)
    assert verify4["ok"] is False
    assert verify4["checks"]["cell_shas_match_manifest"] is False
    # tamper: summary gets a forbidden key -> aggregate guard fails
    p5 = _make_pulled_copy(run_out, tmp_path / "pulled5")
    spath = p5 / "out" / T9.RESULT_NAME
    s = json.loads(spath.read_text(encoding="utf-8"))
    s["patient_id"] = "x"
    spath.write_text(json.dumps(s), encoding="utf-8")
    verify5 = T9.verify_pull(p5)
    assert verify5["ok"] is False
    assert verify5["checks"]["summary_aggregate_only"] is False
    # tamper: raw PAT_ id string in summary -> raw-id scan fails
    p6 = _make_pulled_copy(run_out, tmp_path / "pulled6")
    spath = p6 / "out" / T9.RESULT_NAME
    s = json.loads(spath.read_text(encoding="utf-8"))
    s["note"] = "PAT_" + "123_456.png"
    spath.write_text(json.dumps(s), encoding="utf-8")
    verify6 = T9.verify_pull(p6)
    assert verify6["ok"] is False
    assert verify6["checks"]["raw_id_scan_zero"] is False
    # missing pulled tree
    rec_missing = T9.finalize(tmp_path / "nonexistent_out",
                              pulled_dir=tmp_path / "nope" / "pulled",
                              freeze_path=tmp_path / "no_freeze.txt")
    assert rec_missing["ok"] is False
    assert rec_missing["status"] == "WAITING_FOR_FREEZE"


# --------------------------------------------------------------------------- #
# Token-shape scan
# --------------------------------------------------------------------------- #
def test_token_scan_zero_on_own_files_and_catches_runtime_fake(tmp_path):
    own = [MEDCV / T9.MODULE_REL, HERE / "test_t9_dup_collapse.py"]
    scan_own = T9.token_shape_scan_paths(own)
    assert scan_own["credential_hits"] == 0
    assert scan_own["token_files_opened"] is False
    clean = tmp_path / "clean.txt"
    clean.write_text("no secrets here, just counts 2298\n", encoding="utf-8")
    assert T9.token_shape_scan_paths([clean])["credential_hits"] == 0
    fake = "hf" + "_" + ("A" * 24)
    dirty = tmp_path / "dirty.txt"
    dirty.write_text("value=" + fake + "\n", encoding="utf-8")
    scan = T9.token_shape_scan_paths([dirty])
    assert scan["credential_hits"] >= 1
    assert scan["hits"][0]["pattern"] == "hf_prefix"
    assert "A" * 24 not in json.dumps(scan)
