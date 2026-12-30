#!/usr/bin/env python3
"""Synthetic-fixture tests for t3_dinov2_verify.py (Mac only; no real data).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Fixtures are synthetic CSV/npz files generated at runtime; the only repo files
read are the read-only code anchors.  The fake token used in the scan test is
assembled at runtime so no token pattern appears as a literal here.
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

import t3_dinov2_verify as T3  # noqa: E402

HEADER = "patient_id,lesion_id,img_id,diagnostic,biopsed"


def _csv(rows, header=HEADER):
    lines = [header]
    lines.extend(",".join(str(x) for x in r) for r in rows)
    return "\n".join(lines) + "\n"


def _row(pid, lesion, img, diag, bio):
    return (pid, lesion, img, diag, bio)


# --------------------------------------------------------------------------- #
# Citations, provenance blocks, tamper refusals
# --------------------------------------------------------------------------- #
def test_citation_pins_and_lines_match_disk():
    res = T3.verify_source_citations(MEDCV)
    assert res["ok"] is True
    for rel, meta in res["files"].items():
        blob = (MEDCV / rel).read_bytes()
        assert meta["bytes"] == len(blob)
        assert meta["sha256"] == hashlib.sha256(blob).hexdigest()
    assert all(c["ok"] for c in res["line_checks"])
    have = {k: v["sha256"] for k, v in res["files"].items()}
    assert have[T3.B3_KERNEL_CORE_REL] == T3.B3_KERNEL_CORE_SHA256
    assert have[T3.B3_KILL_LINES_REL] == T3.B3_KILL_LINES_SHA256
    assert have[T3.B3_REPORT_REL] == T3.B3_REPORT_SHA256

    cites = res["citations"]
    assert cites
    for c in cites:
        assert set(c) >= {"file", "line_range", "file_sha256", "file_bytes", "states"}
        assert c["file_sha256"] == have[c["file"]]
    pairs = {(c["file"], c["line_range"]) for c in cites}
    assert (T3.B3_KILL_LINES_REL, "114-125") in pairs
    assert (T3.B3_KILL_LINES_REL, "57-70") in pairs
    assert (T3.B3_KERNEL_CORE_REL, "304-329") in pairs
    assert (T3.B3_KERNEL_CORE_REL, "340-386") in pairs
    assert (T3.B3_KERNEL_CORE_REL, "369-370") in pairs
    assert (T3.B3_KERNEL_CORE_REL, "373") in pairs
    assert (T3.B3_KERNEL_CORE_REL, "379-380") in pairs
    assert (T3.B3_KERNEL_CORE_REL, "437") in pairs
    assert (T3.B3_KERNEL_CORE_REL, "406-490") in pairs
    assert (T3.B3_REPORT_REL, "58") in pairs
    assert (T3.B3_REPORT_REL, "79") in pairs

    prov = res["provenance"]
    enc = prov["encoder"]
    assert enc["model"] == "dinov2_vitb14"
    assert enc["licence"] == "Apache-2.0"
    assert enc["revision"] == T3.ENCODER_REVISION
    assert enc["weights_sha256"] == T3.WEIGHTS_SHA256
    assert enc["frozen_pin_citation"]["file"] == T3.B3_KILL_LINES_REL
    assert enc["frozen_pin_citation"]["line_range"] == "114-125"
    pre = prov["preprocessing"]
    assert pre["library"] == "PIL" and pre["colour"] == "RGB"
    assert pre["resize_px"] == 224
    assert pre["mean"] == [0.485, 0.456, 0.406]
    assert pre["std"] == [0.229, 0.224, 0.225]
    assert pre["patch_grid"] == "16x16" and pre["patch_tokens"] == 256
    assert "global mean" in pre["pooling"]
    assert prov["n_failed"]["value"] == "not_recorded"
    assert len(prov["n_failed"]["searched"]) == 3
    assert T3.assert_aggregate_only(res) == []


def test_citation_verification_fails_on_tampered_source(tmp_path):
    src = tmp_path / T3.B3_KERNEL_CORE_REL
    src.parent.mkdir(parents=True, exist_ok=True)
    flipped = bytearray((MEDCV / T3.B3_KERNEL_CORE_REL).read_bytes())
    flipped[0] = flipped[0] ^ 0x01
    src.write_bytes(bytes(flipped))
    with pytest.raises(T3.T3Error) as ei:
        T3.verify_source_citations(tmp_path)
    assert ei.value.code == "b3_kernel_core_source_pin_mismatch"


def test_citation_verification_fails_on_wrong_report_line(tmp_path):
    for rel in (T3.B3_KERNEL_CORE_REL, T3.B3_KILL_LINES_REL,
                T3.B3_REPORT_REL):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((MEDCV / rel).read_bytes())
    rp = tmp_path / T3.B3_REPORT_REL
    text = rp.read_text(encoding="utf-8")
    # keep length identical so only the byte/hash pin can fail (tamper), then
    # with a recomputed sha only the anchor check can fail
    rp.write_text(text.replace("2,298 images", "2,299 images"),
                  encoding="utf-8")
    with pytest.raises(T3.T3Error) as ei:
        T3.verify_source_citations(tmp_path)
    assert ei.value.code == "b3_report_source_pin_mismatch"


# --------------------------------------------------------------------------- #
# Key normalisation and degradation selection rule
# --------------------------------------------------------------------------- #
def test_norm_image_key_and_degradation_rule():
    assert T3.norm_image_key("sub/IMG_001.PNG") == "img_001"
    assert T3.norm_image_key("PAT_1.JPEG") == "pat_1"
    assert T3.norm_image_key("x\\y\\Z.BMP") == "z"
    assert T3.norm_image_key("noext") == "noext"
    key = "syn_abc"
    h = hashlib.sha256(
        ("%d|%s" % (T3.DEGRADE_SEED, key)).encode("utf-8")).hexdigest()
    want = (int(h[:8], 16) % 2) == 0
    assert T3.image_degraded(key) is want
    assert T3.image_degraded(key) is T3.image_degraded(key)
    keys = ["k%03d" % i for i in range(20)]
    vec = T3.recompute_expected_degraded(keys)
    assert all(v in (0, 1) for v in vec)
    assert vec == [1 if T3.image_degraded(k) else 0 for k in keys]


# --------------------------------------------------------------------------- #
# Metadata parsing (image-key order + patient count only; no label columns)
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
    parsed = T3.parse_metadata_csv("\ufeff" + _csv(rows))
    assert parsed["image_keys"] == ["img1", "img2", "img3", "img4", "img5", "img6"]
    assert parsed["summary"] == {
        "n_images": 6, "n_patients": 4, "n_unique_image_keys": 6,
        "labels_columns_read": False,
    }


def test_parse_metadata_needs_no_label_columns():
    text = "patient_id,img_id\nS1,IMG_1.PNG\nS2,sub/img_2.jpg\nS1,img_3.png\n"
    parsed = T3.parse_metadata_csv(text)
    assert parsed["image_keys"] == ["img_1", "img_2", "img_3"]
    assert parsed["summary"]["n_images"] == 3
    assert parsed["summary"]["n_patients"] == 2
    assert parsed["summary"]["labels_columns_read"] is False


def test_parse_metadata_rejects_bad_inputs():
    with pytest.raises(T3.T3Error) as ei:
        T3.parse_metadata_csv("")
    assert ei.value.code == "metadata_empty"
    with pytest.raises(T3.T3Error) as ei:
        T3.parse_metadata_csv("patient_id,img_id\nS1,img1\nS2\n")
    assert ei.value.code == "metadata_ragged_row"
    with pytest.raises(T3.T3Error) as ei:
        T3.parse_metadata_csv("patient_id,img_id\nS1,img1.png\nS2,IMG1.JPG\n")
    assert ei.value.code == "duplicate_image_key_in_metadata"
    with pytest.raises(T3.T3Error) as ei:
        T3.parse_metadata_csv("patient_id,img_id\nS1,img1.png\n,img2.png\n")
    assert ei.value.code == "metadata_missing_values"
    with pytest.raises(T3.T3Error) as ei:
        T3.parse_metadata_csv("img_id\nimg1.png\n")
    assert ei.value.code == "metadata_columns_missing"


def test_verify_metadata_file_pins(tmp_path):
    raw = b"patient_id,img_id\nS1,img1.png\n"
    p = tmp_path / "metadata.csv"
    p.write_text(raw.decode("utf-8"), encoding="utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    text, nbytes, got = T3.verify_metadata_file(
        p, expected_bytes=len(raw), expected_sha256=sha)
    assert nbytes == len(raw) and got == sha and "S1" in text
    with pytest.raises(T3.T3Error) as ei:
        T3.verify_metadata_file(p, expected_bytes=len(raw) + 1,
                                expected_sha256=sha)
    assert ei.value.code == "metadata_bytes_mismatch"
    with pytest.raises(T3.T3Error) as ei:
        T3.verify_metadata_file(p, expected_bytes=len(raw),
                                expected_sha256="0" * 64)
    assert ei.value.code == "metadata_sha256_mismatch"
    with pytest.raises(T3.T3Error) as ei:
        T3.verify_metadata_file(p)
    assert ei.value.code == "metadata_bytes_mismatch"


# --------------------------------------------------------------------------- #
# Checkpoint loader / verifier (synthetic npz)
# --------------------------------------------------------------------------- #
def _write_synth_npz(path, *, n=8, d=4, degraded=None, clean=None,
                     dtype="float32", keys_omit=None, seen_dtype=None):
    deg = np.array(degraded if degraded is not None else [1, 1, 0, 0, 0, 0, 0, 0],
                   dtype=np.int64)
    if clean is None:
        clean = np.zeros((n, d), dtype=dtype)
        clean[:, 0] = np.arange(n, dtype=dtype)
    seen = np.zeros((n, d), dtype=(seen_dtype or dtype))
    seen[:] = clean
    arrays = {
        "n_done": np.array([n]),
        "clean_embed": np.asarray(clean, dtype=dtype),
        "embed_seen": seen,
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
    raw = p.read_bytes()
    out = T3.verify_checkpoint_file(
        p, expected_bytes=len(raw),
        expected_sha256=hashlib.sha256(raw).hexdigest(),
        expected_shape=(8, 4), expected_physics_shape=(8, 5))
    info = out["info"]
    assert info["keys"] == sorted(T3.CHECKPOINT_KEYS)
    assert info["keys_exact"] is True
    assert info["n_done"] == 8
    assert info["clean_embed_shape"] == [8, 4]
    assert info["clean_embed_dtype_stored"] == "float32"
    assert info["finite"] is True
    assert info["n_degraded"] == 2
    assert info["degraded_values_binary"] is True
    assert out["degraded"].tolist() == [1, 1, 0, 0, 0, 0, 0, 0]


def test_verify_checkpoint_fail_closed(tmp_path):
    p = _write_synth_npz(tmp_path / "ck.npz")
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    # wrong byte pin
    with pytest.raises(T3.T3Error) as ei:
        T3.verify_checkpoint_file(p, expected_bytes=len(raw) + 1,
                                  expected_sha256=sha, expected_shape=(8, 4),
                                  expected_physics_shape=(8, 5))
    assert ei.value.code == "checkpoint_bytes_mismatch"
    # wrong sha pin
    with pytest.raises(T3.T3Error) as ei:
        T3.verify_checkpoint_file(p, expected_bytes=len(raw),
                                  expected_sha256="0" * 64,
                                  expected_shape=(8, 4),
                                  expected_physics_shape=(8, 5))
    assert ei.value.code == "checkpoint_sha256_mismatch"
    # wrong clean shape
    p2 = _write_synth_npz(tmp_path / "ck2.npz", n=8, d=3)
    raw2 = p2.read_bytes()
    with pytest.raises(T3.T3Error) as ei:
        T3.verify_checkpoint_file(p2, expected_bytes=len(raw2),
                                  expected_sha256=hashlib.sha256(raw2).hexdigest(),
                                  expected_shape=(8, 4),
                                  expected_physics_shape=(8, 5))
    assert ei.value.code == "checkpoint_clean_shape"
    # missing key
    p3 = _write_synth_npz(tmp_path / "ck3.npz", keys_omit=["embed_seen"])
    raw3 = p3.read_bytes()
    with pytest.raises(T3.T3Error) as ei:
        T3.verify_checkpoint_file(p3, expected_bytes=len(raw3),
                                  expected_sha256=hashlib.sha256(raw3).hexdigest(),
                                  expected_shape=(8, 4),
                                  expected_physics_shape=(8, 5))
    assert ei.value.code == "checkpoint_keys_mismatch"
    # wrong dtype
    p3b = _write_synth_npz(tmp_path / "ck3b.npz", dtype="float64")
    raw3b = p3b.read_bytes()
    with pytest.raises(T3.T3Error) as ei:
        T3.verify_checkpoint_file(p3b, expected_bytes=len(raw3b),
                                  expected_sha256=hashlib.sha256(raw3b).hexdigest(),
                                  expected_shape=(8, 4),
                                  expected_physics_shape=(8, 5))
    assert ei.value.code == "checkpoint_embed_dtype"
    # non-finite clean embed
    bad = np.zeros((8, 4), dtype=np.float32)
    bad[0, 0] = np.nan
    p4 = _write_synth_npz(tmp_path / "ck4.npz", clean=bad)
    raw4 = p4.read_bytes()
    with pytest.raises(T3.T3Error) as ei:
        T3.verify_checkpoint_file(p4, expected_bytes=len(raw4),
                                  expected_sha256=hashlib.sha256(raw4).hexdigest(),
                                  expected_shape=(8, 4),
                                  expected_physics_shape=(8, 5))
    assert ei.value.code == "checkpoint_non_finite"
    # non-binary degraded
    p5 = _write_synth_npz(tmp_path / "ck5.npz",
                          degraded=[2, 0, 0, 0, 0, 0, 0, 0])
    raw5 = p5.read_bytes()
    with pytest.raises(T3.T3Error) as ei:
        T3.verify_checkpoint_file(p5, expected_bytes=len(raw5),
                                  expected_sha256=hashlib.sha256(raw5).hexdigest(),
                                  expected_shape=(8, 4),
                                  expected_physics_shape=(8, 5))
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
    raw6 = p6.read_bytes()
    with pytest.raises(T3.T3Error) as ei:
        T3.verify_checkpoint_file(p6, expected_bytes=len(raw6),
                                  expected_sha256=hashlib.sha256(raw6).hexdigest(),
                                  expected_shape=(8, 4),
                                  expected_physics_shape=(8, 5))
    assert ei.value.code == "checkpoint_load_failed"


def test_compare_degraded_vectors():
    deg = np.array([1, 1, 0, 0, 0], dtype=np.int64)
    ok = T3.compare_degraded_vectors([1, 1, 0, 0, 0], deg, expected_n_rows=5)
    assert ok["n_mismatch"] == 0
    assert ok["degraded_vector_recomputed_match"] is True
    assert ok["n_recomputed_degraded"] == 2
    bad = T3.compare_degraded_vectors([1, 0, 0, 0, 0], deg, expected_n_rows=5)
    assert bad["n_mismatch"] == 1
    assert bad["degraded_vector_recomputed_match"] is False
    with pytest.raises(T3.T3Error) as ei:
        T3.compare_degraded_vectors([1, 0, 0], deg)
    assert ei.value.code == "degraded_vector_length_mismatch"
    with pytest.raises(T3.T3Error) as ei:
        T3.compare_degraded_vectors([1, 1, 0, 0, 0], deg, expected_n_rows=6)
    assert ei.value.code == "degraded_vector_length_mismatch"


# --------------------------------------------------------------------------- #
# Aggregate-only guard and token-shape scan
# --------------------------------------------------------------------------- #
def test_aggregate_only_guard():
    good = {"banner": T3.BANNER, "n_degraded": 1166,
            "keys": list(T3.CHECKPOINT_KEYS),
            "preprocessing": T3.preprocessing_block(),
            "encoder_provenance": T3.encoder_provenance_block(),
            "n_failed_search": T3.n_failed_block(),
            "citations": T3.citations()}
    assert T3.assert_aggregate_only(good) == []
    assert T3.assert_aggregate_only({"patient_id": "x"})
    assert T3.assert_aggregate_only({"note": "img_key here"})
    assert T3.assert_aggregate_only({"rows": list(range(101))})


def test_token_shape_scan_detects_runtime_token_and_allows_public_pin():
    fake = "hf" + "_" + ("A" * 24)
    scan = T3.token_shape_scan_texts({"fake.txt": "token=" + fake})
    assert scan["credential_hits"] == 1
    assert scan["files_scanned"] == 1
    assert scan["token_files_opened"] is False
    random_hex = "0123456789abcdef" * 2 + "01234567"
    scan_hex = T3.token_shape_scan_texts({"fake.txt": random_hex})
    assert scan_hex["credential_hits"] == 1
    # the frozen public DINOv2 commit pin is explicitly allowlisted
    scan_pin = T3.token_shape_scan_texts({"pin.txt": T3.ENCODER_REVISION})
    assert scan_pin["credential_hits"] == 0
    assert scan_pin["allowed_public_pin_hits"] == 1
    assert scan_pin["allowed_public_pins"] == ["dino_v2_repo_commit"]
    files_scan = T3.token_shape_scan_paths([
        MEDCV / T3.MODULE_REL,
        MEDCV / "scripts/paper0/rob/test_t3_dinov2_verify.py",
    ])
    assert files_scan["credential_hits"] == 0
    assert files_scan["files_scanned"] == 2
    assert files_scan["allowed_public_pin_hits"] >= 1


# --------------------------------------------------------------------------- #
# Kernel dry-run / emit (synthetic emission only; citations verified on disk)
# --------------------------------------------------------------------------- #
def test_dry_run_and_emit_checks(tmp_path):
    rec = T3.dry_run(tmp_path / "dry", "demo-slug", 2)
    checks = rec["checks"]
    assert checks["ok"] is True
    assert rec["dry_run"] is True and rec["mode"] == "dry_run"
    assert checks["compiles"] is True
    assert checks["is_private"] is True
    assert checks["enable_gpu"] is False
    assert checks["enable_tpu"] is False
    assert checks["enable_internet"] is False
    assert checks["kernel_type"] == "script"
    assert checks["id"] == T3.KAGGLE_USER + "/demo-slug"
    assert checks["title"] == "demo-slug"
    assert checks["dataset_sources"] == [T3.MIRROR_DATASET_REF]
    assert checks["kernel_sources"] == [T3.FEATURE_KERNEL_REF]
    assert checks["competition_sources"] == []
    assert checks["payload_roundtrip"]["ok"] is True
    assert checks["token_scan"]["credential_hits"] == 0
    assert checks["citations_ok"] is True
    meta = json.loads(
        (tmp_path / "dry" / "kernel" / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is False
    assert meta["dataset_sources"] == [T3.MIRROR_DATASET_REF]
    assert meta["kernel_sources"] == [T3.FEATURE_KERNEL_REF]
    assert "VM_REQUIRED" in (tmp_path / "dry" / "kernel" / "main.py").read_text()

    rec2 = T3.emit_kernel(tmp_path / "emit", "demo-slug", 7)
    assert rec2["checks"]["ok"] is True
    assert rec2["dry_run"] is False and rec2["mode"] == "emit"
    assert rec2["kernel_version"] == 7
    assert rec2["checks"]["payload_roundtrip"]["ok"] is True
    assert rec2["checks"]["token_scan"]["credential_hits"] == 0
    assert (tmp_path / "emit" / "build_record.json").is_file()
    with pytest.raises(T3.T3Error) as ei:
        T3._normalise_slug("someone-else/demo-slug")
    assert ei.value.code == "slug_owner_mismatch"


# --------------------------------------------------------------------------- #
# Synthetic full-size fixture for run_vm (no real data)
# --------------------------------------------------------------------------- #
def _keys_with_n_even(n, target):
    keys = ["im%05d" % i for i in range(n)]
    total = sum(1 for k in keys if T3.image_degraded(k))
    i = 0
    while total != target and i < n:
        cur = 1 if T3.image_degraded(keys[i]) else 0
        want = 1 if target > total else 0
        if cur != want:
            for j in range(1, 400):
                cand = "im%05dx%d" % (i, j)
                if cand not in set(keys) and (1 if T3.image_degraded(cand) else 0) == want:
                    keys[i] = cand
                    total += want - cur
                    break
        i += 1
    assert total == target
    assert len(set(keys)) == n
    return keys


def _write_fixture(tmp_path, *, flip_index=None):
    n = T3.EXPECTED_N_IMAGES
    keys = _keys_with_n_even(n, T3.EXPECTED_N_DEGRADED)
    lines = [HEADER]
    for i, key in enumerate(keys):
        pid = "SY%04d" % (i % T3.EXPECTED_N_PATIENTS)
        # dummy diagnostic/biopsed values; the parser must never read them
        lines.append(",".join((pid, "L%05d" % i, key + ".png", "BCC", "True")))
    meta_path = tmp_path / "metadata.csv"
    meta_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    d = T3.EXPECTED_FEATURE_DIM
    deg = np.array(T3.recompute_expected_degraded(keys), dtype=np.int64)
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
    raw_meta = meta_path.read_bytes()
    raw_ck = ck_path.read_bytes()
    expected = {
        "metadata_bytes": len(raw_meta),
        "metadata_sha256": hashlib.sha256(raw_meta).hexdigest(),
        "checkpoint_bytes": len(raw_ck),
        "checkpoint_sha256": hashlib.sha256(raw_ck).hexdigest(),
    }
    return meta_path, ck_path, expected


def test_run_vm_end_to_end_synthetic_ok(tmp_path):
    meta_path, ck_path, expected = _write_fixture(tmp_path)
    out_dir = tmp_path / "out"
    res = T3.run_vm(out_dir, "synth-slug", 1, kernel_title="synth-slug",
                    metadata_override=str(meta_path),
                    checkpoint_override=str(ck_path), expected=expected)
    assert res["status"] == "OK"
    assert res["usable_as_is"] is True
    assert all(res["checks"].values())
    assert res["n_done"] == 2298
    assert res["n_degraded"] == 1166
    assert res["clean_embed_shape"] == [2298, 768]
    assert res["clean_embed_dtype_stored"] == "float32"
    assert res["clean_embed_finite"] is True
    assert res["n_images"] == 2298
    assert res["n_patients"] == 1373
    assert res["n_unique_image_keys"] == 2298
    assert res["n_unjoined"] == 0
    assert res["n_mismatch"] == 0
    assert res["degrade_seed"] == 20261218
    assert res["degraded_vector_recomputed_match"] is True
    assert res["images_opened"] == 0 and res["pixels_read"] == 0
    assert res["labels_read"] is False
    assert res["revision"] == T3.ENCODER_REVISION
    assert res["weights_sha256"] == T3.WEIGHTS_SHA256
    assert res["model"] == "dinov2_vitb14"
    assert res["licence"] == "Apache-2.0"
    assert res["preprocessing"]["resize_px"] == 224
    assert res["preprocessing"]["mean"] == [0.485, 0.456, 0.406]
    assert res["n_failed"] == "not_recorded"
    assert res["n_failed_search"]["n_done_equals_n_images"] is True
    assert len(res["citations"]) == 11
    assert res["wall_cap_s"] == T3.MAX_UNIT_S
    assert res["wall_over_cap"] is False
    assert res["kernel_slug"] == "synth-slug" and res["kernel_version"] == 1
    assert T3.assert_aggregate_only(res) == []
    text = json.dumps(res, sort_keys=True)
    for bad in T3.BANNED_SUBSTRINGS:
        assert bad not in text
    out_json = out_dir / "p0r3_manifest.json"
    out_events = out_dir / "p0r3_events.jsonl"
    assert out_json.is_file() and out_events.is_file()
    pulled = json.loads(out_json.read_text(encoding="utf-8"))
    assert pulled["usable_as_is"] is True
    assert pulled["checkpoint_sha256"] == expected["checkpoint_sha256"]
    for bad in T3.BANNED_SUBSTRINGS:
        assert bad not in out_events.read_text(encoding="utf-8")


def test_run_vm_reports_discrepancy_usable_false(tmp_path):
    meta_path, ck_path, expected = _write_fixture(tmp_path, flip_index=0)
    out_dir = tmp_path / "out_bad"
    res = T3.run_vm(out_dir, "synth-slug", 2, kernel_title="synth-slug",
                    metadata_override=str(meta_path),
                    checkpoint_override=str(ck_path), expected=expected)
    assert res["usable_as_is"] is False
    assert res["status"] == "USABLE_AS_IS_FALSE"
    assert res["degraded_vector_recomputed_match"] is False
    assert res["n_mismatch"] == 1
    assert res["checks"]["n_mismatch_zero"] is False
    assert res["checks"]["degraded_vector_recomputed_match"] is False
    assert (out_dir / "p0r3_manifest.json").is_file()


def test_run_vm_fail_closed_on_wrong_metadata_pin(tmp_path):
    meta_path, ck_path, _ = _write_fixture(tmp_path)
    with pytest.raises(T3.T3Error) as ei:
        T3.run_vm(tmp_path / "out_pin", "synth-slug", 3,
                  metadata_override=str(meta_path),
                  checkpoint_override=str(ck_path))
    assert ei.value.code == "metadata_bytes_mismatch"


def test_run_vm_fail_closed_on_wrong_checkpoint_sha(tmp_path):
    meta_path, ck_path, expected = _write_fixture(tmp_path)
    expected["checkpoint_sha256"] = "0" * 64
    with pytest.raises(T3.T3Error) as ei:
        T3.run_vm(tmp_path / "out_pin2", "synth-slug", 4,
                  metadata_override=str(meta_path),
                  checkpoint_override=str(ck_path), expected=expected)
    assert ei.value.code == "checkpoint_sha256_mismatch"


# --------------------------------------------------------------------------- #
# Finalize pulled manifest
# --------------------------------------------------------------------------- #
def test_finalize_manifest_sets_kernel_and_checks(tmp_path):
    meta_path, ck_path, expected = _write_fixture(tmp_path)
    res = T3.run_vm(tmp_path / "out", "synth-slug", 1,
                    metadata_override=str(meta_path),
                    checkpoint_override=str(ck_path), expected=expected)
    out = T3.finalize_manifest(res, kernel_slug="cc-pad-smoke", kernel_version=23)
    assert out["kernel_slug"] == "cc-pad-smoke"
    assert out["kernel_version"] == 23
    assert out["usable_as_is"] is True
    assert out["finalized_utc"].endswith("Z")
    assert T3.assert_aggregate_only(out) == []
    # required field removed -> fail closed
    bad = dict(res)
    bad.pop("revision")
    with pytest.raises(T3.T3Error) as ei:
        T3.finalize_manifest(bad, kernel_slug="s", kernel_version=1)
    assert ei.value.code == "pulled_missing_fields"
    # usable_as_is inconsistent with checks -> fail closed
    bad2 = json.loads(json.dumps(res))
    bad2["usable_as_is"] = False
    with pytest.raises(T3.T3Error) as ei:
        T3.finalize_manifest(bad2, kernel_slug="s", kernel_version=1)
    assert ei.value.code == "pulled_usable_as_is_inconsistent"
    # forbidden per-unit key -> fail closed
    bad3 = json.loads(json.dumps(res))
    bad3["patient_id"] = "x"
    with pytest.raises(T3.T3Error) as ei:
        T3.finalize_manifest(bad3, kernel_slug="s", kernel_version=1)
    assert ei.value.code == "pulled_not_aggregate_only"
    # wrong banner -> fail closed
    bad4 = json.loads(json.dumps(res))
    bad4["banner"] = "something else"
    with pytest.raises(T3.T3Error) as ei:
        T3.finalize_manifest(bad4, kernel_slug="s", kernel_version=1)
    assert ei.value.code == "pulled_banner_stamp_mismatch"
