#!/usr/bin/env python3
"""Synthetic-fixture tests for t6_feature_checkpoint.py (Mac only; no real data).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Fixtures are synthetic CSV/npz files generated at runtime; the only repo files
read are the read-only code anchors and the recorded cx-11 aggregate result.
The fake token used in the scan test is assembled at runtime so no token
pattern appears as a literal here.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import t6_feature_checkpoint as T6  # noqa: E402

HEADER = "patient_id,lesion_id,img_id,diagnostic,biopsed"


def _csv(rows, header=HEADER):
    lines = [header]
    lines.extend(",".join(str(x) for x in r) for r in rows)
    return "\n".join(lines) + "\n"


def _row(pid, lesion, img, diag, bio):
    return (pid, lesion, img, diag, bio)


# --------------------------------------------------------------------------- #
# Citations, consumer record, tamper refusals
# --------------------------------------------------------------------------- #
def test_citation_pins_and_lines_match_disk():
    res = T6.verify_source_citations(MEDCV)
    assert res["ok"] is True
    for rel, meta in res["files"].items():
        assert meta["bytes"] == len((MEDCV / rel).read_bytes())
        assert meta["sha256"] == hashlib.sha256((MEDCV / rel).read_bytes()).hexdigest()
        assert meta["sha256"] == T6.sha256_file(MEDCV / rel)
    assert all(c["ok"] for c in res["line_checks"])
    have = {c["file"]: c["sha256"] for c in [{"file": k, "sha256": v["sha256"]}
                                            for k, v in res["files"].items()]}
    assert have[T6.B3_KERNEL_CORE_REL] == T6.B3_KERNEL_CORE_SHA256
    assert have[T6.B3_EVAL_REL] == T6.B3_EVAL_SHA256
    assert have[T6.B3_LOADER_REL] == T6.B3_LOADER_SHA256
    assert have[T6.B3_KILL_LINES_REL] == T6.B3_KILL_LINES_SHA256
    assert have[T6.CX10_REL] == T6.CX10_SHA256
    assert have[T6.CX11_REL] == T6.CX11_SHA256
    assert have[T6.BUILD_CX11_REL] == T6.BUILD_CX11_SHA256

    cites = res["citations"]
    assert cites
    for c in cites:
        assert set(c) >= {"file", "line_range", "file_sha256", "file_bytes", "states"}
        assert c["file_sha256"] == have[c["file"]]
    pairs = {(c["file"], c["line_range"]) for c in cites}
    assert (T6.B3_KERNEL_CORE_REL, "406-490") in pairs
    assert (T6.B3_KERNEL_CORE_REL, "411") in pairs
    assert (T6.B3_KERNEL_CORE_REL, "438-440") in pairs
    assert (T6.B3_KERNEL_CORE_REL, "418-427") in pairs
    assert (T6.B3_KERNEL_CORE_REL, "465-468") in pairs
    assert (T6.B3_KERNEL_CORE_REL, "483-490") in pairs
    assert (T6.B3_EVAL_REL, "327-330") in pairs
    assert (T6.B3_EVAL_REL, "883-940") in pairs
    assert (T6.B3_EVAL_REL, "1000-1005") in pairs
    assert (T6.CX10_REL, "1170-1222") in pairs
    assert (T6.CX11_REL, "409-425") in pairs
    assert (T6.BUILD_CX11_REL, "322-329") in pairs
    # citation text must be aggregate-only
    assert T6.assert_aggregate_only({"citations": cites}) == []


def test_citation_verification_fails_on_tampered_source(tmp_path):
    src = tmp_path / T6.B3_KERNEL_CORE_REL
    src.parent.mkdir(parents=True, exist_ok=True)
    flipped = bytearray((MEDCV / T6.B3_KERNEL_CORE_REL).read_bytes())
    flipped[0] = flipped[0] ^ 0x01
    src.write_bytes(bytes(flipped))
    with pytest.raises(T6.T6Error) as ei:
        T6.verify_source_citations(tmp_path)
    assert ei.value.code == "b3_kernel_core_source_pin_mismatch"


def test_consumer_record_verifies_and_tamper_fails(tmp_path):
    res = T6.verify_consumer_record(MEDCV)
    assert res["ok"] is True
    assert res["sha256"] == T6.CX11_RESULT_SHA256
    assert res["bytes"] == T6.CX11_RESULT_BYTES
    obs = res["observed"]
    assert obs["features_sha256"] == T6.CHECKPOINT_SHA256
    assert obs["features_bytes"] == T6.CHECKPOINT_BYTES
    assert obs["features_n_degraded"] == T6.EXPECTED_N_DEGRADED
    assert obs["arms_keys"] == ["A", "A_restricted", "B", "C"]

    # tampered cx-11 result (same byte length, flipped byte) -> sha mismatch
    dst = tmp_path / T6.CX11_RESULT_REL
    dst.parent.mkdir(parents=True, exist_ok=True)
    flipped = bytearray((MEDCV / T6.CX11_RESULT_REL).read_bytes())
    flipped[-2] = flipped[-2] ^ 0x01
    dst.write_bytes(bytes(flipped))
    with pytest.raises(T6.T6Error) as ei:
        T6.verify_consumer_record(tmp_path)
    assert ei.value.code == "cx11_result_sha256_mismatch"


def test_arms_evidence_is_aggregate_only():
    ev = T6.arms_evidence()
    assert ev["cx11_recorded_checkpoint_sha256"] == T6.CHECKPOINT_SHA256
    assert ev["cx11_recorded_checkpoint_sha256_matches_audited_checkpoint"] is True
    assert ev["all_arms_use_same_clean_matrix"] is True
    assert T6.assert_aggregate_only(ev) == []
    assert T6.assert_aggregate_only({"meaning": T6.MEANING,
                                     "degradation_rule": T6.DEGRADATION_RULE}) == []


# --------------------------------------------------------------------------- #
# Degradation selection rule and key normalisation
# --------------------------------------------------------------------------- #
def test_norm_image_key_and_degradation_rule():
    assert T6.norm_image_key("sub/IMG_001.PNG") == "img_001"
    assert T6.norm_image_key("PAT_1.JPEG") == "pat_1"
    assert T6.norm_image_key("x\\y\\Z.BMP") == "z"
    assert T6.norm_image_key("noext") == "noext"
    key = "img_abc"
    h = hashlib.sha256(("%d|%s" % (T6.DEGRADE_SEED, key)).encode("utf-8")).hexdigest()
    want = (int(h[:8], 16) % 2) == 0
    assert T6.image_degraded(key) is want
    assert T6.image_degraded(key) is T6.image_degraded(key)
    keys = ["k%03d" % i for i in range(20)]
    vec = T6.recompute_expected_degraded(keys)
    assert all(v in (0, 1) for v in vec)
    assert vec == [1 if T6.image_degraded(k) else 0 for k in keys]


# --------------------------------------------------------------------------- #
# Metadata parsing (row order preserved; fail closed)
# --------------------------------------------------------------------------- #
def test_parse_metadata_preserves_row_order_and_uniqueness():
    rows = [
        _row("S1", "L1", "img1.png", "BCC", "True"),
        _row("S1", "L2", "sub/IMG2.JPEG", "ACK", "False"),
        _row("S2", "L3", "img3.jpg", "SCC", "1"),
        _row("S2", "L4", "img4.png", "NEV", "0"),
        _row("S3", "L5", "img5.png", "MEL", "yes"),
        _row("S4", "L6", "img6.png", "SEK", "no"),
    ]
    parsed = T6.parse_metadata_csv("\ufeff" + _csv(rows), enforce_frozen=False)
    assert parsed["image_keys"] == ["img1", "img2", "img3", "img4", "img5", "img6"]
    s = parsed["summary"]
    assert s["n_images"] == 6
    assert s["n_patients"] == 4
    assert s["n_unique_image_keys"] == 6
    assert s["n_biopsied_images"] == 3
    assert s["n_positive_patients"] == 3
    assert s["n_negative_patients"] == 1
    assert s["n_mixed_patients"] == 2
    assert s["class_image_counts"]["BCC"] == 1
    assert T6.assert_aggregate_only(s) == []


def test_parse_metadata_rejects_bad_inputs():
    with pytest.raises(T6.T6Error) as ei:
        T6.parse_metadata_csv("", enforce_frozen=False)
    assert ei.value.code == "metadata_empty"

    with pytest.raises(T6.T6Error) as ei:
        T6.parse_metadata_csv("patient_id,lesion_id,img_id,diagnostic\nS,L,i,BCC\n",
                              enforce_frozen=False)
    assert ei.value.code == "metadata_columns_missing"

    with pytest.raises(T6.T6Error) as ei:
        T6.parse_metadata_csv(_csv([("S1", "L1", "i1.png", "BCC")]),
                              enforce_frozen=False)
    assert ei.value.code == "metadata_ragged_row"

    with pytest.raises(T6.T6Error) as ei:
        T6.parse_metadata_csv(_csv([_row("S1", "L1", "i1.png", "BCC", "")]),
                              enforce_frozen=False)
    assert ei.value.code == "metadata_missing_values"

    with pytest.raises(T6.T6Error) as ei:
        T6.parse_metadata_csv(_csv([_row("S1", "L1", "i1.png", "XYZ", "True")]),
                              enforce_frozen=False)
    assert ei.value.code == "unknown_diagnostic_class"

    with pytest.raises(T6.T6Error) as ei:
        T6.parse_metadata_csv(_csv([_row("S1", "L1", "i1.png", "BCC", "maybe")]),
                              enforce_frozen=False)
    assert ei.value.code == "unexpected_bool_value"

    with pytest.raises(T6.T6Error) as ei:
        T6.parse_metadata_csv(
            _csv([_row("S1", "L1", "i1.png", "BCC", "True"),
                  _row("S2", "L2", "I1.JPG", "ACK", "False")]),
            enforce_frozen=False)
    assert ei.value.code == "duplicate_image_key_in_metadata"


def test_verify_metadata_file_pins(tmp_path):
    text = _csv([_row("S1", "L1", "a.png", "BCC", "True")])
    raw = text.encode("utf-8")
    p = tmp_path / "metadata.csv"
    p.write_bytes(raw)
    got_text, n, sha = T6.verify_metadata_file(
        p, expected_bytes=len(raw), expected_sha256=hashlib.sha256(raw).hexdigest())
    assert got_text == text and n == len(raw)
    assert sha == hashlib.sha256(raw).hexdigest()
    with pytest.raises(T6.T6Error) as ei:
        T6.verify_metadata_file(p, expected_bytes=len(raw) + 1,
                                expected_sha256=hashlib.sha256(raw).hexdigest())
    assert ei.value.code == "metadata_bytes_mismatch"
    with pytest.raises(T6.T6Error) as ei:
        T6.verify_metadata_file(p, expected_bytes=len(raw),
                                expected_sha256="0" * 64)
    assert ei.value.code == "metadata_sha256_mismatch"
    # default pins are the frozen PAD values and reject this tiny synthetic file
    with pytest.raises(T6.T6Error) as ei:
        T6.verify_metadata_file(p)
    assert ei.value.code == "metadata_bytes_mismatch"


# --------------------------------------------------------------------------- #
# Checkpoint loader / verifier (synthetic npz)
# --------------------------------------------------------------------------- #
def _write_synth_npz(path, *, n=8, d=4, degraded=None, clean=None,
                     seen=None, keys_omit=None, dtype="float32"):
    deg = np.array(degraded if degraded is not None
                   else [1, 1, 1, 0, 0, 0, 0, 0], dtype=np.int64)
    if clean is None:
        clean = np.zeros((n, d), dtype=dtype)
        clean[:, 0] = np.arange(n, dtype=dtype)
    if seen is None:
        seen = clean.copy()
        if dtype == "float32":
            seen[deg == 1, 0] += np.float32(1.0)
    arrays = {
        "n_done": np.array([n]),
        "clean_embed": np.asarray(clean, dtype=dtype),
        "embed_seen": np.asarray(seen, dtype=dtype),
        "physics_clean": np.zeros((n, 5), dtype=np.float64),
        "physics_seen": np.zeros((n, 5), dtype=np.float64),
        "degraded": deg,
    }
    if keys_omit:
        for k in keys_omit:
            arrays.pop(k, None)
    np.savez_compressed(path, **arrays)
    return path


def test_verify_checkpoint_structure_and_counts(tmp_path):
    p = _write_synth_npz(tmp_path / "ck.npz")
    out = T6.verify_checkpoint_file(
        p, enforce_pins=False, expected_n_done=8, expected_shape=(8, 4),
        expected_physics_shape=(8, 5), expected_n_degraded=3)
    info = out["info"]
    assert info["keys"] == list(T6.CHECKPOINT_KEYS)
    assert info["keys_exact"] is True
    assert info["n_done"] == 8 and info["n_done_matches_expected"] is True
    assert info["clean_embed_shape"] == [8, 4]
    assert info["embed_seen_shape"] == [8, 4]
    assert info["clean_embed_dtype_stored"] == "float32"
    assert info["embed_seen_dtype_stored"] == "float32"
    assert info["finite"] is True
    assert info["n_degraded"] == 3 and info["n_degraded_matches_expected"] is True
    assert info["degraded_values_binary"] is True
    assert out["clean_embed"].dtype == np.float64
    assert out["degraded"].tolist() == [1, 1, 1, 0, 0, 0, 0, 0]

    # expected n_done / n_degraded mismatch is REPORTED as booleans (no raise)
    out2 = T6.verify_checkpoint_file(
        p, enforce_pins=False, expected_n_done=99, expected_shape=(8, 4),
        expected_physics_shape=(8, 5), expected_n_degraded=99)
    assert out2["info"]["n_done"] == 8
    assert out2["info"]["n_done_matches_expected"] is False
    assert out2["info"]["n_degraded_matches_expected"] is False


def test_verify_checkpoint_fail_closed(tmp_path):
    p = _write_synth_npz(tmp_path / "ck.npz")
    # pinned bytes/sha reject a non-frozen file
    with pytest.raises(T6.T6Error) as ei:
        T6.verify_checkpoint_file(p)
    assert ei.value.code == "checkpoint_bytes_mismatch"

    # wrong clean shape
    p2 = _write_synth_npz(tmp_path / "ck2.npz", n=8, d=3)
    with pytest.raises(T6.T6Error) as ei:
        T6.verify_checkpoint_file(p2, enforce_pins=False, expected_n_done=8,
                                  expected_shape=(8, 4), expected_physics_shape=(8, 5),
                                  expected_n_degraded=3)
    assert ei.value.code == "checkpoint_clean_shape"

    # missing key
    p3 = _write_synth_npz(tmp_path / "ck3.npz", keys_omit=["embed_seen"])
    with pytest.raises(T6.T6Error) as ei:
        T6.verify_checkpoint_file(p3, enforce_pins=False, expected_n_done=8,
                                  expected_shape=(8, 4), expected_physics_shape=(8, 5),
                                  expected_n_degraded=3)
    assert ei.value.code == "checkpoint_keys_mismatch"

    # non-finite clean embed
    bad = np.zeros((8, 4), dtype=np.float32)
    bad[0, 0] = np.nan
    p4 = _write_synth_npz(tmp_path / "ck4.npz", clean=bad,
                          seen=np.zeros((8, 4), dtype=np.float32))
    with pytest.raises(T6.T6Error) as ei:
        T6.verify_checkpoint_file(p4, enforce_pins=False, expected_n_done=8,
                                  expected_shape=(8, 4), expected_physics_shape=(8, 5),
                                  expected_n_degraded=3)
    assert ei.value.code == "checkpoint_non_finite"

    # non-binary degraded
    p5 = _write_synth_npz(tmp_path / "ck5.npz",
                          degraded=[2, 0, 0, 0, 0, 0, 0, 0])
    with pytest.raises(T6.T6Error) as ei:
        T6.verify_checkpoint_file(p5, enforce_pins=False, expected_n_done=8,
                                  expected_shape=(8, 4), expected_physics_shape=(8, 5),
                                  expected_n_degraded=1)
    assert ei.value.code == "checkpoint_degraded_not_binary"

    # object array must fail because allow_pickle=False is forced
    obj = np.empty((8, 4), dtype=object)
    obj[:] = 0.0
    p6 = tmp_path / "ck6.npz"
    np.savez_compressed(
        p6, n_done=np.array([8]), clean_embed=obj,
        embed_seen=np.zeros((8, 4), dtype=np.float32),
        physics_clean=np.zeros((8, 5)), physics_seen=np.zeros((8, 5)),
        degraded=np.zeros((8,), dtype=np.int64))
    with pytest.raises(T6.T6Error) as ei:
        T6.verify_checkpoint_file(p6, enforce_pins=False, expected_n_done=8,
                                  expected_shape=(8, 4), expected_physics_shape=(8, 5),
                                  expected_n_degraded=0)
    assert ei.value.code == "checkpoint_load_failed"


def test_compare_degraded_vectors_and_clean_seen_rows():
    clean = np.zeros((5, 3), dtype=np.float32)
    clean[:, 0] = np.arange(5, dtype=np.float32)
    seen = clean.copy()
    seen[[0, 1], 0] += np.float32(1.0)
    deg = np.array([1, 1, 0, 0, 0], dtype=np.int64)
    rows = T6.analyze_checkpoint_arrays(clean, seen, deg)
    assert rows["n_rows"] == 5
    assert rows["n_rows_clean_seen_equal"] == 3
    assert rows["n_rows_clean_seen_differ"] == 2
    assert rows["clean_embed_seen_crosstab"] == {
        "degraded_0_equal": 3, "degraded_0_differ": 0,
        "degraded_1_equal": 0, "degraded_1_differ": 2,
    }
    cmp_ok = T6.compare_degraded_vectors([1, 1, 0, 0, 0], deg)
    assert cmp_ok["n_mismatch"] == 0
    assert cmp_ok["degraded_vector_recomputed_match"] is True
    assert cmp_ok["n_recomputed_degraded"] == 2
    cmp_bad = T6.compare_degraded_vectors([1, 0, 0, 0, 0], deg)
    assert cmp_bad["n_mismatch"] == 1
    assert cmp_bad["degraded_vector_recomputed_match"] is False
    with pytest.raises(T6.T6Error) as ei:
        T6.compare_degraded_vectors([1, 0, 0], deg)
    assert ei.value.code == "degraded_vector_length_mismatch"
    # a degraded=0 row that differs is reported honestly in the crosstab
    deg2 = np.array([1, 0, 0, 0, 0], dtype=np.int64)
    rows2 = T6.analyze_checkpoint_arrays(clean, seen, deg2)
    assert rows2["clean_embed_seen_crosstab"]["degraded_0_differ"] == 1
    assert rows2["clean_embed_seen_crosstab"]["degraded_1_equal"] == 0
    assert rows2["clean_embed_seen_crosstab"]["degraded_1_differ"] == 1


# --------------------------------------------------------------------------- #
# Aggregate-only guard and token-shape scan
# --------------------------------------------------------------------------- #
def test_aggregate_only_guard():
    good = {"banner": T6.BANNER, "n_degraded": 1166, "keys": list(T6.CHECKPOINT_KEYS),
            "meaning": T6.MEANING, "citations": T6.citations()}
    assert T6.assert_aggregate_only(good) == []
    assert T6.assert_aggregate_only({"patient_id": "x"})
    assert T6.assert_aggregate_only({"note": "img_key here"})
    assert T6.assert_aggregate_only({"rows": list(range(101))})


def test_token_shape_scan_detects_runtime_token_and_files_are_clean():
    fake = "hf" + "_" + ("A" * 24)
    scan = T6.token_shape_scan_texts({"fake.txt": "token=" + fake})
    assert scan["credential_hits"] == 1
    assert scan["files_scanned"] == 1
    assert scan["token_files_opened"] is False
    clean = T6.token_shape_scan_texts({"clean.txt": "ordinary aggregate text"})
    assert clean["credential_hits"] == 0
    files_scan = T6.token_shape_scan_paths([
        MEDCV / T6.MODULE_REL,
        MEDCV / "scripts/paper0/audit/test_t6_feature_checkpoint.py",
    ])
    assert files_scan["credential_hits"] == 0
    assert files_scan["files_scanned"] == 2


# --------------------------------------------------------------------------- #
# Kernel emit (citations/consumer monkeypatched; synthetic emission only)
# --------------------------------------------------------------------------- #
def test_emit_kernel_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(T6, "verify_source_citations",
                        lambda root=None: {"ok": True, "files": {}, "line_checks": [],
                                           "citations": []})
    monkeypatch.setattr(T6, "verify_consumer_record",
                        lambda root=None: {"ok": True, "file": T6.CX11_RESULT_REL,
                                           "bytes": 0, "sha256": "x", "observed": {}})
    rec = T6.emit_kernel(tmp_path / "out", "demo-slug", 2)
    checks = rec["checks"]
    assert checks["ok"] is True
    assert checks["compiles"] is True
    assert checks["is_private"] is True
    assert checks["enable_gpu"] is False
    assert checks["enable_tpu"] is False
    assert checks["enable_internet"] is False
    assert checks["kernel_type"] == "script"
    assert checks["id"] == "p0author/demo-slug"
    assert checks["title"] == "demo-slug"
    assert checks["dataset_sources"] == [T6.MIRROR_DATASET_REF]
    assert checks["kernel_sources"] == [T6.FEATURE_KERNEL_REF]
    assert checks["competition_sources"] == []
    assert checks["payload_roundtrip"]["ok"] is True
    assert checks["token_scan"]["credential_hits"] == 0
    meta = json.loads((tmp_path / "out" / "kernel" / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["enable_gpu"] is False
    assert meta["kernel_sources"] == [T6.FEATURE_KERNEL_REF]
    assert (tmp_path / "out" / "emit_record.json").is_file()
    # full owner/slug accepted; wrong owner refused
    rec2 = T6.emit_kernel(tmp_path / "out2", "p0author/demo-slug", 3)
    assert rec2["checks"]["ok"] is True
    with pytest.raises(T6.T6Error) as ei:
        T6.emit_kernel(tmp_path / "out3", "someoneelse/demo-slug", 1)
    assert ei.value.code == "slug_owner_mismatch"


# --------------------------------------------------------------------------- #
# Synthetic full-size fixture for run_vm (no real data)
# --------------------------------------------------------------------------- #
def _frozen_rows():
    rows = []

    def add(pid, diag):
        rows.append((pid, diag))

    for i in range(730):
        add("PX%04d" % i, "ACK")
    pos = ["PX%04d" % (730 + i) for i in range(643)]
    for j in range(244):
        add(pos[j % 110], "NEV")
    for j in range(235):
        add(pos[j % 110], "SEK")
    for i in range(52):
        add(pos[i], "MEL")
    for i in range(192):
        add(pos[52 + i], "SCC")
    for i in range(399):
        add(pos[244 + i], "BCC")
    for i in range(446):
        add(pos[i], "BCC")
    assert len(rows) == 2298
    return rows


def _keys_with_n_even(n, target):
    keys = ["im%05d" % i for i in range(n)]
    total = sum(1 for k in keys if T6.image_degraded(k))
    i = 0
    while total != target and i < n:
        cur = 1 if T6.image_degraded(keys[i]) else 0
        want = 1 if target > total else 0
        if cur != want:
            for j in range(1, 400):
                cand = "im%05dx%d" % (i, j)
                if cand not in set(keys) and (1 if T6.image_degraded(cand) else 0) == want:
                    keys[i] = cand
                    total += want - cur
                    break
        i += 1
    assert total == target
    assert len(set(keys)) == n
    return keys


def _write_fixture(tmp_path, *, flip_index=None):
    rows = _frozen_rows()
    keys = _keys_with_n_even(2298, T6.EXPECTED_N_DEGRADED)
    lines = [HEADER]
    for i, ((pid, diag), key) in enumerate(zip(rows, keys)):
        bio = "True" if i < 1342 else "False"
        lines.append(",".join((pid, "L%05d" % i, key + ".png", diag, bio)))
    meta_path = tmp_path / "metadata.csv"
    meta_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    n, d = 2298, 768
    deg = np.array(T6.recompute_expected_degraded(keys), dtype=np.int64)
    clean = np.zeros((n, d), dtype=np.float32)
    clean[:, 0] = np.arange(n, dtype=np.float32)
    seen = clean.copy()
    seen[deg == 1, 0] += np.float32(1.0)
    stored_deg = deg.copy()
    if flip_index is not None:
        stored_deg[flip_index] = 1 - stored_deg[flip_index]
    ck_path = tmp_path / "features_checkpoint.npz"
    np.savez_compressed(
        ck_path, n_done=np.array([n]), clean_embed=clean, embed_seen=seen,
        physics_clean=np.zeros((n, 5), dtype=np.float64),
        physics_seen=np.zeros((n, 5), dtype=np.float64), degraded=stored_deg)
    return meta_path, ck_path


def test_run_vm_end_to_end_synthetic_ok(tmp_path):
    meta_path, ck_path = _write_fixture(tmp_path)
    out_dir = tmp_path / "out"
    res = T6.run_vm(out_dir, "synth-slug", 1, kernel_title="synth-slug",
                    metadata_override=str(meta_path),
                    checkpoint_override=str(ck_path),
                    enforce_pins=False)
    assert res["status"] == "OK"
    assert res["n_done"] == 2298
    assert res["clean_embed_shape"] == [2298, 768]
    assert res["finite"] is True
    assert res["n_degraded"] == 1166
    assert res["degrade_seed"] == 20261218
    assert res["degraded_vector_recomputed_match"] is True
    assert res["n_mismatch"] == 0
    assert res["n_rows_clean_seen_equal"] == 1132
    assert res["n_rows_clean_seen_differ"] == 1166
    assert res["arms_used_clean_embed"] is True
    assert res["meaning"] == T6.MEANING
    assert len(res["citations"]) >= 15
    assert res["metadata_n_images"] == 2298
    assert res["metadata_n_patients"] == 1373
    assert res["metadata_n_unique_image_keys"] == 2298
    assert res["wall_cap_s"] == T6.MAX_UNIT_S
    assert res["wall_over_cap"] is False
    assert res["images_opened"] == 0 and res["pixels_read"] == 0
    assert res["kernel_slug"] == "synth-slug" and res["kernel_version"] == 1
    assert res["checks"]["clean_seen_crosstab_pattern_exact"] is True
    assert T6.assert_aggregate_only(res) == []
    text = json.dumps(res, sort_keys=True)
    for bad in T6.BANNED_SUBSTRINGS:
        assert bad not in text
    out_json = out_dir / "p0t6_result.json"
    out_events = out_dir / "p0t6_events.jsonl"
    assert out_json.is_file() and out_events.is_file()
    pulled = json.loads(out_json.read_text(encoding="utf-8"))
    assert pulled["n_degraded"] == 1166
    for bad in T6.BANNED_SUBSTRINGS:
        assert bad not in out_events.read_text(encoding="utf-8")


def test_run_vm_reports_discrepancy_without_hiding(tmp_path):
    meta_path, ck_path = _write_fixture(tmp_path, flip_index=0)
    out_dir = tmp_path / "out_bad"
    res = T6.run_vm(out_dir, "synth-slug", 2, kernel_title="synth-slug",
                    metadata_override=str(meta_path),
                    checkpoint_override=str(ck_path),
                    enforce_pins=False)
    assert res["status"] == "OBSERVED_MISMATCH"
    assert res["degraded_vector_recomputed_match"] is False
    assert res["n_mismatch"] == 1
    assert abs(res["n_degraded"] - 1166) == 1
    assert res["checks"]["n_degraded_exact"] == (res["n_degraded"] == 1166)
    assert res["checks"]["degraded_vector_recomputed_match"] is False
    assert (out_dir / "p0t6_result.json").is_file()


def test_run_vm_fail_closed_on_wrong_metadata_pin(tmp_path):
    meta_path, ck_path = _write_fixture(tmp_path)
    with pytest.raises(T6.T6Error) as ei:
        T6.run_vm(tmp_path / "out_pin", "synth-slug", 3,
                  metadata_override=str(meta_path),
                  checkpoint_override=str(ck_path), enforce_pins=True)
    assert ei.value.code == "metadata_bytes_mismatch"
