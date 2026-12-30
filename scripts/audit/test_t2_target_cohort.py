#!/usr/bin/env python3
"""Synthetic-fixture tests for t2_target_cohort.py (Mac only; no real data).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

The allowlisted test file contains no token-shaped literal: the scan test
builds its fake pattern at runtime by concatenation.
"""
from __future__ import annotations

import hashlib
import json
import py_compile
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
for p in (str(HERE),):
    if p not in sys.path:
        sys.path.insert(0, p)

import t2_target_cohort as T2  # noqa: E402

HEADER = "patient_id,lesion_id,img_id,diagnostic,biopsed"


def _csv(rows, header=HEADER):
    lines = [header]
    lines.extend(",".join(str(x) for x in r) for r in rows)
    return "\n".join(lines) + "\n"


def _row(pid, lesion, img, diag, bio):
    return (pid, lesion, img, diag, bio)


# --------------------------------------------------------------------------- #
# Citations and provenances
# --------------------------------------------------------------------------- #
def test_citation_pins_and_lines_match_disk():
    res = T2.verify_source_citations(MEDCV)
    assert res["ok"] is True
    assert res["cx10"]["sha256"] == T2.CX10_SHA256
    assert res["cx11"]["sha256"] == T2.CX11_SHA256
    assert res["cx10"]["bytes"] == 57921
    assert res["cx11"]["bytes"] == 29880
    # every line check true
    assert all(c["ok"] for c in res["line_checks"])
    mc = T2.mapping_citation()
    assert mc["positive_classes"] == ["BCC", "SCC", "MEL"]
    assert mc["negative_classes"] == ["ACK", "NEV", "SEK"]
    assert "max image probability" in mc["patient_rule"]
    assert "{BCC,SCC,MEL}" in mc["patient_rule"]
    pairs = {(c["file"], c["line_range"]) for c in mc["citations"]}
    assert (T2.CX10_REL, "65-68") in pairs
    assert (T2.CX10_REL, "74-75") in pairs
    assert (T2.CX10_REL, "781") in pairs
    assert (T2.CX11_REL, "129-145") in pairs
    assert (T2.CX11_REL, "441") in pairs
    for c in mc["citations"]:
        assert set(c) >= {"file", "file_sha256", "line_range", "states"}
        assert c["file_sha256"] in (T2.CX10_SHA256, T2.CX11_SHA256)


def test_citation_verification_fails_on_tampered_source(tmp_path):
    src = tmp_path / T2.CX10_REL
    src.parent.mkdir(parents=True, exist_ok=True)
    flipped = bytearray((MEDCV / T2.CX10_REL).read_bytes())
    flipped[0] = flipped[0] ^ 0x01
    src.write_bytes(bytes(flipped))
    with pytest.raises(T2.T2Error) as ei:
        T2.verify_source_citations(tmp_path)
    assert ei.value.code == "cx10_source_pin_mismatch"


# --------------------------------------------------------------------------- #
# Metadata parsing
# --------------------------------------------------------------------------- #
def test_parse_metadata_mapping_and_bool_strings():
    rows = [
        _row("S1", "L1", "img1.png", "BCC", "True"),
        _row("S1", "L2", "img2.png", "ACK", "False"),
        _row("S2", "L3", "img3.jpg", "SCC", "1"),
        _row("S2", "L4", "img4.png", "NEV", "0"),
        _row("S3", "L5", "sub/img5.JPEG", "MEL", "yes"),
        _row("S4", "L6", "img6.png", "SEK", "no"),
    ]
    parsed = T2.parse_metadata_csv("\ufeff" + _csv(rows), enforce_frozen=False)
    recs = parsed["records"]
    assert len(recs) == 6
    labels = [(r["diagnostic"], r["label"]) for r in recs]
    assert labels == [("BCC", 1), ("ACK", 0), ("SCC", 1), ("NEV", 0),
                      ("MEL", 1), ("SEK", 0)]
    assert [r["biopsied"] for r in recs] == [1, 0, 1, 0, 1, 0]
    # image-key normalisation drops path and extension, lowercases
    assert recs[4]["img_key"] == "img5"
    assert recs[0]["img_key"] == "img1"
    t = parsed["totals"]
    assert t["n_images"] == 6
    assert t["n_patients"] == 4
    assert t["n_biopsied_images"] == 3
    assert t["n_positive_patients"] == 3
    assert t["n_negative_patients"] == 1
    assert t["n_mixed_patients"] == 2  # S1 (BCC+ACK), S2 (SCC+NEV)


def test_parse_rejects_missing_columns():
    text = "patient_id,lesion_id,img_id,diagnostic\nS1,L1,i1,BCC\n"
    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_csv(text, enforce_frozen=False)
    assert ei.value.code == "metadata_columns_missing"


def test_parse_rejects_empty_ragged_missing_unknown_bool_dup():
    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_csv("", enforce_frozen=False)
    assert ei.value.code == "metadata_empty"

    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_csv(_csv([("S1", "L1", "i1.png", "BCC")]),
                              enforce_frozen=False)
    assert ei.value.code == "metadata_ragged_row"

    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_csv(
            _csv([_row("S1", "L1", "i1.png", "BCC", "")]),
            enforce_frozen=False)
    assert ei.value.code == "metadata_missing_values"

    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_csv(
            _csv([_row("S1", "L1", "i1.png", "XYZ", "True")]),
            enforce_frozen=False)
    assert ei.value.code == "unknown_diagnostic_class"

    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_csv(
            _csv([_row("S1", "L1", "i1.png", "BCC", "maybe")]),
            enforce_frozen=False)
    assert ei.value.code == "unexpected_bool_value"

    # same normalised img key under two extensions -> duplicate
    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_csv(
            _csv([_row("S1", "L1", "i1.png", "BCC", "True"),
                  _row("S2", "L2", "i1.jpg", "ACK", "False")]),
            enforce_frozen=False)
    assert ei.value.code == "duplicate_image_key_in_metadata"


def _frozen_synthetic_csv():
    """Synthetic 2,298-row CSV with the exact frozen aggregate totals."""
    rows = []

    def add(pid, diag):
        i = len(rows)
        rows.append((pid, "L%05d" % i, "im%05d.png" % i, diag))

    for i in range(730):                       # 730 benign-only patients (ACK)
        add("PX%04d" % i, "ACK")
    pos = ["PX%04d" % (730 + i) for i in range(643)]
    for j in range(244):                       # NEV 244 to first 110 positives
        add(pos[j % 110], "NEV")
    for j in range(235):                       # SEK 235 to the same 110
        add(pos[j % 110], "SEK")
    for i in range(52):                        # MEL 52
        add(pos[i], "MEL")
    for i in range(192):                       # SCC 192
        add(pos[52 + i], "SCC")
    for i in range(399):                       # BCC 399 (+446 more below = 845)
        add(pos[244 + i], "BCC")
    for i in range(446):
        add(pos[i], "BCC")
    assert len(rows) == 2298
    lines = [HEADER]
    for i, (pid, les, img, diag) in enumerate(rows):
        bio = "True" if i < 1342 else "False"
        lines.append(",".join((pid, les, img, diag, bio)))
    return "\n".join(lines) + "\n"


def test_frozen_totals_pass_on_matching_synthetic_and_fail_on_tamper():
    text = _frozen_synthetic_csv()
    parsed = T2.parse_metadata_csv(text, enforce_frozen=True)
    t = parsed["totals"]
    for k, v in T2.EXPECTED_TOTALS.items():
        assert t[k] == v, k
    assert t["class_counts"] == T2.EXPECTED_CLASS_COUNTS
    tampered = text.replace(",NEV,", ",ACK,", 1)
    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_csv(tampered, enforce_frozen=True)
    assert ei.value.code == "metadata_count_mismatch"


# --------------------------------------------------------------------------- #
# diagnostic x biopsied tables, overlap rule, arm counts
# --------------------------------------------------------------------------- #
def _parse_rows(rows):
    return T2.parse_metadata_csv(_csv(rows), enforce_frozen=False)["records"]


def test_diagnostic_biopsied_tables_and_patient_overlap():
    recs = _parse_rows([
        _row("P1", "L1", "a1.png", "BCC", "True"),
        _row("P1", "L2", "a2.png", "ACK", "False"),
        _row("P2", "L3", "a3.png", "BCC", "True"),
        _row("P3", "L4", "a4.png", "ACK", "False"),
        _row("P4", "L5", "a5.png", "ACK", "True"),
    ])
    img, pat = T2.diagnostic_biopsed_tables(recs)
    assert img["BCC"] == {"n_images": 2, "n_images_biopsied_true": 2,
                          "n_images_biopsied_false": 0}
    assert img["ACK"] == {"n_images": 3, "n_images_biopsied_true": 1,
                          "n_images_biopsied_false": 2}
    assert img["MEL"] == {"n_images": 0, "n_images_biopsied_true": 0,
                          "n_images_biopsied_false": 0}
    # P1 overlaps BCC and ACK; P4 is the only biopsied ACK patient
    assert pat["BCC"] == {"n_patients_with_any_image_of_class": 2,
                          "n_patients_with_any_biopsied_image_of_class": 2}
    assert pat["ACK"] == {"n_patients_with_any_image_of_class": 3,
                          "n_patients_with_any_biopsied_image_of_class": 1}
    assert pat["SEK"] == {"n_patients_with_any_image_of_class": 0,
                          "n_patients_with_any_biopsied_image_of_class": 0}


def test_arm_counts_follow_cx11_rules():
    recs = _parse_rows([
        _row("p1", "L1", "i1.png", "BCC", "True"),   # pos, biopsied
        _row("p1", "L2", "i2.png", "ACK", "False"),
        _row("p2", "L3", "i3.png", "NEV", "True"),
        _row("p2", "L4", "i4.png", "NEV", "True"),
        _row("p3", "L5", "i5.png", "ACK", "False"),  # no biopsied image
        _row("p4", "L6", "i6.png", "MEL", "False"),  # malignant only non-biop
        _row("p4", "L7", "i7.png", "NEV", "True"),   # biopsied image is benign
        _row("p5", "L8", "i8.png", "SEK", "True"),
        _row("p5", "L9", "i9.png", "ACK", "False"),
    ])
    arms, n_disagree = T2.compute_arm_counts(recs)
    assert arms["A"] == {"n_patients": 5, "n_positive_patients": 2,
                         "n_negative_patients": 3, "n_images": 9}
    assert arms["B"] == {"n_patients": 4, "n_positive_patients": 1,
                         "n_negative_patients": 3, "n_images": 5}
    assert arms["C"] == arms["B"]
    assert arms["A_restricted"] == {"n_patients": 4,
                                    "n_positive_patients": 2,
                                    "n_negative_patients": 2,
                                    "n_images": 8}
    assert n_disagree == 1  # p4 rebuilt negative from biopsied vs positive


def test_check_cx11_counts_exact_and_mismatch():
    ok, mism = T2.check_cx11_counts(
        json.loads(json.dumps(T2.EXPECTED_ARM_COUNTS)),
        {"n_images": 2298, "n_patients": 1373, "n_biopsied_images": 1342,
         "n_positive_patients": 643, "n_negative_patients": 730,
         "n_mixed_patients": 110,
         "class_image_counts": dict(T2.EXPECTED_CLASS_COUNTS)})
    assert ok is True and mism == []
    arms = json.loads(json.dumps(T2.EXPECTED_ARM_COUNTS))
    arms["A_restricted"]["n_images"] = 1479
    tot = {"n_images": 2298, "n_patients": 1373, "n_biopsied_images": 1342,
           "n_positive_patients": 643, "n_negative_patients": 730,
           "n_mixed_patients": 110,
           "class_image_counts": dict(T2.EXPECTED_CLASS_COUNTS)}
    ok2, mism2 = T2.check_cx11_counts(arms, tot)
    assert ok2 is False
    assert "arm_counts.A_restricted.n_images" in mism2
    tot["n_mixed_patients"] = 111
    ok3, mism3 = T2.check_cx11_counts(
        json.loads(json.dumps(T2.EXPECTED_ARM_COUNTS)), tot)
    assert ok3 is False and "n_mixed_patients" in mism3


# --------------------------------------------------------------------------- #
# Aggregate-only guard and analysis output
# --------------------------------------------------------------------------- #
def test_assert_aggregate_only_catches_bad_objects():
    assert T2.assert_aggregate_only({"n_images": 2298, "rows": 6}) == []
    assert T2.assert_aggregate_only({"patient_id": "x"})
    assert T2.assert_aggregate_only({"nested": {"img_key": "x"}})
    assert T2.assert_aggregate_only({"vals": list(range(101))})
    assert T2.assert_aggregate_only({"note": "PAT_" + "0001"})
    assert T2.assert_aggregate_only({"note": "img_id"})


def test_analyze_records_aggregate_only_and_required_fields():
    recs = _parse_rows([
        _row("SYN_ONLY_A", "SYN_L1", "synth_1.png", "BCC", "True"),
        _row("SYN_ONLY_A", "SYN_L2", "synth_2.png", "ACK", "False"),
        _row("SYN_ONLY_B", "SYN_L3", "synth_3.png", "NEV", "True"),
    ])
    analysis = T2.analyze_records(recs)
    required = {
        "diagnostic_biopsed_image_counts",
        "diagnostic_biopsed_patient_counts",
        "positive_classes", "negative_classes", "patient_rule",
        "mapping_citation", "arm_counts", "cx11_counts_match",
        "n_images", "n_patients", "n_biopsied_images",
        "n_positive_patients", "n_negative_patients", "n_mixed_patients",
        "n_label_disagreements_B_vs_A_restricted",
    }
    assert required.issubset(analysis.keys())
    assert set(analysis["diagnostic_biopsed_image_counts"]) == set(
        T2.ALL_CLASSES)
    for c in T2.ALL_CLASSES:
        assert set(analysis["diagnostic_biopsed_image_counts"][c]) == {
            "n_images", "n_images_biopsied_true",
            "n_images_biopsied_false"}
        assert set(analysis["diagnostic_biopsed_patient_counts"][c]) == {
            "n_patients_with_any_image_of_class",
            "n_patients_with_any_biopsied_image_of_class"}
    for arm in ("A", "B", "C", "A_restricted"):
        assert set(analysis["arm_counts"][arm]) == {
            "n_patients", "n_positive_patients",
            "n_negative_patients", "n_images"}
    assert analysis["cx11_counts_match"] is False
    assert analysis["cx11_counts_mismatches"]
    assert T2.assert_aggregate_only(analysis) == []
    text = json.dumps(analysis, sort_keys=True)
    assert "SYN_ONLY" not in text and "synth_" not in text
    for bad in T2.BANNED_SUBSTRINGS:
        assert bad not in text


# --------------------------------------------------------------------------- #
# Token-shape scan (shape only; never opens token files)
# --------------------------------------------------------------------------- #
def test_token_scan_zero_on_own_files_and_catches_runtime_fake(tmp_path):
    own = [MEDCV / T2.MODULE_REL, HERE / "test_t2_target_cohort.py"]
    scan_own = T2.token_shape_scan_paths(own)
    assert scan_own["credential_hits"] == 0
    assert scan_own["token_files_opened"] is False

    clean = tmp_path / "clean.txt"
    clean.write_text("no secrets here, just counts 2298\n", encoding="utf-8")
    assert T2.token_shape_scan_paths([clean])["credential_hits"] == 0

    fake = "hf" + "_" + ("A" * 24)  # built at runtime; no literal in source
    dirty = tmp_path / "dirty.txt"
    dirty.write_text("value=" + fake + "\n", encoding="utf-8")
    scan = T2.token_shape_scan_paths([dirty])
    assert scan["credential_hits"] >= 1
    assert scan["hits"][0]["pattern"] == "hf_prefix"
    assert "A" * 24 not in json.dumps(scan)  # never echoes the match


# --------------------------------------------------------------------------- #
# Metadata file pins, mount resolution, VM runner on synthetic fixtures
# --------------------------------------------------------------------------- #
def test_verify_metadata_file_fail_closed(tmp_path):
    p = tmp_path / "metadata.csv"
    p.write_bytes(b"abc")
    with pytest.raises(T2.T2Error) as ei:
        T2.verify_metadata_file(p)
    assert ei.value.code == "metadata_bytes_mismatch"
    p.write_bytes(b"xyz")
    with pytest.raises(T2.T2Error) as ei:
        T2.verify_metadata_file(p, expected_bytes=3,
                                expected_sha256="0" * 64)
    assert ei.value.code == "metadata_sha256_mismatch"
    text, n, sha = T2.verify_metadata_file(
        p, expected_bytes=3,
        expected_sha256=hashlib.sha256(b"xyz").hexdigest())
    assert text == "xyz" and n == 3


def test_resolve_mirror_and_metadata_mount(tmp_path):
    root = tmp_path / "input"
    mirror = root / T2.MIRROR_DATASET_NAME
    (mirror / "nested").mkdir(parents=True)
    meta = mirror / "nested" / "metadata.csv"
    meta.write_text(HEADER + "\n", encoding="utf-8")
    got = T2.resolve_mirror_dir(input_root=str(root))
    assert Path(got).resolve() == mirror.resolve()
    found = T2.find_metadata_file(got)
    assert Path(found).resolve() == meta.resolve()

    # a second metadata.csv -> fail closed
    (mirror / "metadata.csv").write_text(HEADER + "\n", encoding="utf-8")
    with pytest.raises(T2.T2Error) as ei:
        T2.find_metadata_file(got)
    assert ei.value.code == "metadata_file_count"

    # no mirror under input_root -> fail closed
    empty = tmp_path / "empty_input"
    empty.mkdir()
    with pytest.raises(T2.T2Error) as ei:
        T2.resolve_mirror_dir(input_root=str(empty))
    assert ei.value.code == "mirror_mount_count"

    with pytest.raises(T2.T2Error) as ei:
        T2.resolve_metadata_path(metadata_override=str(tmp_path / "missing"))
    assert ei.value.code == "metadata_override_missing"


def test_run_vm_synthetic_result_aggregate_and_wall_fields(
        tmp_path, monkeypatch):
    rows = [
        _row("SYN_ID_1", "SL1", "synth_a1.png", "BCC", "True"),
        _row("SYN_ID_1", "SL2", "synth_a2.png", "ACK", "False"),
        _row("SYN_ID_2", "SL3", "synth_a3.png", "NEV", "True"),
        _row("SYN_ID_3", "SL4", "synth_a4.png", "SCC", "False"),
    ]
    raw = _csv(rows).encode("utf-8")
    root = tmp_path / "input"
    mirror = root / T2.MIRROR_DATASET_NAME
    mirror.mkdir(parents=True)
    (mirror / "metadata.csv").write_bytes(raw)
    monkeypatch.setattr(T2, "METADATA_BYTES", len(raw))
    monkeypatch.setattr(T2, "METADATA_SHA256",
                        hashlib.sha256(raw).hexdigest())
    # patch the frozen totals for the tiny synthetic fixture (module globals are
    # read at call time; the real run keeps the pinned PAD values)
    monkeypatch.setattr(T2, "EXPECTED_TOTALS", {
        "n_images": 4, "n_patients": 3, "n_biopsied_images": 2,
        "n_positive_patients": 2, "n_negative_patients": 1,
        "n_mixed_patients": 1})
    monkeypatch.setattr(T2, "EXPECTED_CLASS_COUNTS", {
        "ACK": 1, "BCC": 1, "MEL": 0, "NEV": 1, "SCC": 1, "SEK": 0})

    out_dir = tmp_path / "out"
    res = T2.run_vm(out_dir, "p0author/test-slug", 4,
                    kernel_title="test-slug", input_root=str(root))
    res_path = out_dir / "p0t2_result.json"
    ev_path = out_dir / "p0t2_events.jsonl"
    assert res_path.is_file() and ev_path.is_file()
    loaded = json.loads(res_path.read_text(encoding="utf-8"))
    assert loaded == res
    required = {
        "banner", "stamp", "task", "metadata_bytes", "metadata_sha256",
        "diagnostic_biopsed_image_counts",
        "diagnostic_biopsed_patient_counts", "positive_classes",
        "negative_classes", "patient_rule", "mapping_citation",
        "arm_counts", "cx11_counts_match", "n_images", "n_patients",
        "n_biopsied_images", "n_positive_patients", "n_negative_patients",
        "n_mixed_patients", "elapsed_s", "wall_cap_s", "wall_over_cap",
        "kernel_slug", "kernel_version",
    }
    assert required.issubset(loaded.keys())
    assert loaded["banner"] == T2.BANNER and loaded["stamp"] == T2.STAMP
    assert loaded["kernel_slug"] == "p0author/test-slug"
    assert loaded["kernel_version"] == 4
    assert loaded["wall_cap_s"] == T2.MAX_UNIT_S == 72.0
    assert loaded["wall_over_cap"] is False
    assert loaded["elapsed_s"] >= 0.0
    assert loaded["n_images"] == 4 and loaded["n_patients"] == 3
    assert loaded["n_biopsied_images"] == 2
    assert loaded["n_positive_patients"] == 2
    assert loaded["n_negative_patients"] == 1
    assert loaded["n_mixed_patients"] == 1
    assert loaded["cx11_counts_match"] is False
    assert loaded["status"] == "CX11_COUNTS_MISMATCH"
    # aggregate-only and no synthetic ids in either output file
    for path in (res_path, ev_path):
        text = path.read_text(encoding="utf-8")
        assert "SYN_ID" not in text and "synth_" not in text
        for bad in T2.BANNED_SUBSTRINGS:
            assert bad not in text
    assert T2.assert_aggregate_only(loaded) == []


def test_run_vm_fails_closed_on_wrong_metadata_pin(tmp_path):
    root = tmp_path / "input"
    mirror = root / T2.MIRROR_DATASET_NAME
    mirror.mkdir(parents=True)
    (mirror / "metadata.csv").write_text(HEADER + "\n", encoding="utf-8")
    with pytest.raises(T2.T2Error) as ei:
        T2.run_vm(tmp_path / "out", "p0author/test-slug", 4,
                  input_root=str(root))
    assert ei.value.code == "metadata_bytes_mismatch"


# --------------------------------------------------------------------------- #
# Kernel emit
# --------------------------------------------------------------------------- #
def test_emit_kernel_metadata_payload_and_compile(tmp_path):
    rec = T2.emit_kernel(tmp_path, "test-slug", 7)
    assert rec["checks"]["ok"] is True
    assert rec["checks"]["payload_roundtrip"]["ok"] is True
    assert rec["checks"]["token_scan"]["credential_hits"] == 0
    meta = json.loads(
        (tmp_path / "kernel" / "kernel-metadata.json").read_text())
    assert meta == {
        "code_file": "main.py",
        "competition_sources": [],
        "dataset_sources": ["p0author/wed4-b3-pad20-mirror"],
        "enable_gpu": False,
        "enable_internet": False,
        "enable_tpu": False,
        "id": "p0author/test-slug",
        "is_private": True,
        "kernel_sources": [],
        "kernel_type": "script",
        "language": "python",
        "session_timeout_seconds": T2.SESSION_TIMEOUT_S,
        "title": "test-slug",
    }
    main_path = tmp_path / "kernel" / "main.py"
    py_compile.compile(str(main_path), doraise=True)
    text = main_path.read_text(encoding="utf-8")
    assert "KERNEL_SLUG = 'p0author/test-slug'" in text
    assert "KERNEL_VERSION = 7" in text
    assert "P0T2_ALLOW_LOCAL" in text
    assert rec["kernel_slug"] == "p0author/test-slug"
    assert rec["kernel_version"] == 7
    assert rec["main_sha256"] == hashlib.sha256(
        main_path.read_bytes()).hexdigest()
    mod_sha = hashlib.sha256(
        (MEDCV / T2.MODULE_REL).read_bytes()).hexdigest()
    assert rec["payload_pins"][T2.MODULE_REL]["sha256"] == mod_sha
    assert (tmp_path / "emit_record.json").is_file()

    # full owner/slug input is accepted and normalised to the same metadata
    rec2 = T2.emit_kernel(tmp_path / "full", "p0author/test-slug", 7)
    assert rec2["checks"]["ok"] is True
    assert rec2["kernel_slug"] == "p0author/test-slug"
    assert rec2["metadata"]["title"] == "test-slug"


def test_emit_rejects_bad_slug_and_version(tmp_path):
    with pytest.raises(T2.T2Error) as ei:
        T2.emit_kernel(tmp_path, "someone-else/test-slug", 7)
    assert ei.value.code == "slug_owner_mismatch"
    with pytest.raises(T2.T2Error) as ei:
        T2.emit_kernel(tmp_path, "test-slug", 0)
    assert ei.value.code == "version_positive_int_required"
    with pytest.raises(T2.T2Error) as ei:
        T2.emit_kernel(tmp_path, "", 7)
    assert ei.value.code == "slug_required"
