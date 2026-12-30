#!/usr/bin/env python3
"""Synthetic-fixture tests for t3_grouping.py (Mac only; no real data).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

The allowlisted test file contains no token-shaped literal: fake token patterns
are built at runtime by concatenation.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
for p in (str(HERE),):
    if p not in sys.path:
        sys.path.insert(0, p)

import t3_grouping as T3  # noqa: E402

HEADER = "patient_id,lesion_id,img_id,diagnostic,biopsed"


def _csv(rows, header=HEADER):
    lines = [header]
    lines.extend(",".join(str(x) for x in r) for r in rows)
    return "\n".join(lines) + "\n"


def _row(pid, lesion, img, diag, bio):
    return (pid, lesion, img, diag, bio)


# --------------------------------------------------------------------------- #
# Parsing and row-count rule
# --------------------------------------------------------------------------- #
def test_parse_basic_and_row_counts():
    rows = [
        _row("P1", "L1", "I1.png", "BCC", "TRUE"),
        _row("P1", "L2", "I2.jpg", "ACK", "FALSE"),
        _row("P2", "L2", "I3.png", "SCC", "true"),
    ]
    parsed = T3.parse_metadata_csv(_csv(rows))
    assert parsed["row_counts"] == {
        "n_rows_total": 3, "n_rows_blank": 0, "n_rows_parsed": 3}
    assert len(parsed["records"]) == 3
    assert parsed["class_counts"] == {
        "ACK": 1, "BCC": 1, "MEL": 0, "NEV": 0, "SCC": 1, "SEK": 0}


def test_parse_blank_rows_counted_not_silently_filtered():
    text = HEADER + "\n" + "P1,L1,I1.png,MEL,true\n\n  , , , , \n" \
        + "P2,L2,I2.png,NEV,false\n"
    parsed = T3.parse_metadata_csv(text)
    assert parsed["row_counts"] == {
        "n_rows_total": 4, "n_rows_blank": 2, "n_rows_parsed": 2}
    assert len(parsed["records"]) == 2


def test_parse_bom_stripped_and_whitespace_trimmed():
    text = "\ufeff " + HEADER + "\n P1 , L1 , I1.png , bcc , yes \n"
    parsed = T3.parse_metadata_csv(text)
    rec = parsed["records"][0]
    assert rec["patient_key"] == "P1"
    assert rec["lesion_key"] == "L1"
    assert rec["img_key"] == "i1"
    assert rec["diagnostic"] == "BCC"
    assert rec["label"] == 1
    assert rec["biopsied"] == 1


def test_parse_missing_required_column_fails():
    with pytest.raises(T3.T3Error) as ei:
        T3.parse_metadata_csv("patient_id,lesion_id,img_id,diagnostic\nP1,L1,I1.png,BCC\n")
    assert ei.value.code == "metadata_columns_missing"


def test_parse_empty_csv_fails():
    with pytest.raises(T3.T3Error) as ei:
        T3.parse_metadata_csv("")
    assert ei.value.code == "metadata_empty"


def test_parse_ragged_row_fails():
    with pytest.raises(T3.T3Error) as ei:
        T3.parse_metadata_csv(HEADER + "\nP1,L1,I1.png,BCC\n")
    assert ei.value.code == "metadata_ragged_row"


def test_parse_missing_required_value_fails():
    with pytest.raises(T3.T3Error) as ei:
        T3.parse_metadata_csv(HEADER + "\nP1,L1,,BCC,true\n")
    assert ei.value.code == "metadata_missing_values"


def test_parse_unknown_diagnostic_fails():
    with pytest.raises(T3.T3Error) as ei:
        T3.parse_metadata_csv(HEADER + "\nP1,L1,I1.png,XYZ,true\n")
    assert ei.value.code == "unknown_diagnostic_class"


def test_parse_bad_bool_fails():
    with pytest.raises(T3.T3Error) as ei:
        T3.parse_metadata_csv(HEADER + "\nP1,L1,I1.png,BCC,maybe\n")
    assert ei.value.code == "unexpected_bool_value"


def test_parse_no_data_rows_fails():
    with pytest.raises(T3.T3Error) as ei:
        T3.parse_metadata_csv(HEADER + "\n\n")
    assert ei.value.code == "metadata_no_data_rows"


# --------------------------------------------------------------------------- #
# Aggregates and distributions
# --------------------------------------------------------------------------- #
def test_distribution_buckets_and_stats():
    dist = T3.distribution([1, 2, 3, 4, 7, 8, 10])
    assert dist["min"] == 1
    assert dist["median"] == 4.0
    assert dist["max"] == 10
    assert dist["n_units_ge2"] == 6
    assert dist["buckets"] == {"1": 1, "2-3": 2, "4-7": 2, ">=8": 2}


def test_distribution_empty_fails():
    with pytest.raises(T3.T3Error) as ei:
        T3.distribution([])
    assert ei.value.code == "empty_distribution"


def test_analyze_grouping_facts():
    rows = [
        _row("P1", "L1", "I1.png", "BCC", "true"),
        _row("P1", "L1", "I2.png", "ACK", "false"),
        _row("P1", "L2", "I3.png", "NEV", "false"),
        _row("P2", "L2", "I4.png", "SCC", "true"),
        _row("P2", "L2", "I5.png", "SEK", "false"),
        _row("P3", "L3", "I6.png", "MEL", "true"),
    ]
    parsed = T3.parse_metadata_csv(_csv(rows))
    agg = T3.analyze_records(parsed["records"], parsed["row_counts"])
    assert agg["n_images"] == 6
    assert agg["n_patients"] == 3
    assert agg["n_rows_total"] == 6
    assert agg["n_rows_blank"] == 0
    assert agg["n_rows_parsed"] == 6
    assert agg["n_unique_img_ids"] == 6
    assert agg["n_unique_lesion_id_strings"] == 3
    assert agg["n_patient_lesion_pairs"] == 4
    assert agg["n_lesion_ids_under_multiple_patients"] == 1
    assert agg["n_patients_referencing_shared_lesion_ids"] == 2
    assert agg["n_img_ids_under_multiple_patients"] == 0
    assert agg["n_img_ids_duplicated"] == 0
    assert agg["images_per_patient"] == {
        "min": 1, "median": 2.0, "max": 3, "n_units_ge2": 2,
        "buckets": {"1": 1, "2-3": 2, "4-7": 0, ">=8": 0},
    }
    assert agg["lesions_per_patient"] == {
        "min": 1, "median": 1.0, "max": 2, "n_units_ge2": 1,
        "buckets": {"1": 2, "2-3": 1, "4-7": 0, ">=8": 0},
    }
    assert agg["images_per_lesion"] == {
        "min": 1, "median": 2.0, "max": 3, "n_units_ge2": 2,
        "buckets": {"1": 1, "2-3": 2, "4-7": 0, ">=8": 0},
    }
    assert agg["n_patients_mixed_biopsied_nonbiopsied"] == 2
    assert agg["n_patients_mixed_malignant_benign"] == 2


def test_analyze_mixed_flags_single_image_patients():
    rows = [
        _row("P1", "L1", "I1.png", "BCC", "true"),
        _row("P2", "L2", "I2.png", "ACK", "false"),
        _row("P3", "L3", "I3.png", "MEL", "false"),
    ]
    parsed = T3.parse_metadata_csv(_csv(rows))
    agg = T3.analyze_records(parsed["records"], parsed["row_counts"])
    assert agg["n_patients_mixed_biopsied_nonbiopsied"] == 0
    assert agg["n_patients_mixed_malignant_benign"] == 0


def test_duplicate_image_ids_and_multi_patient_images():
    rows = [
        _row("P1", "L1", "dir/Foo.PNG", "BCC", "true"),
        _row("P2", "L2", "foo.png", "ACK", "false"),
        _row("P3", "L3", "i3.jpg", "NEV", "false"),
        _row("P3", "L3", "i4.jpg", "NEV", "false"),
    ]
    parsed = T3.parse_metadata_csv(_csv(rows))
    agg = T3.analyze_records(parsed["records"], parsed["row_counts"])
    assert agg["n_img_ids_under_multiple_patients"] == 1
    assert agg["n_img_ids_duplicated"] == 1
    assert agg["n_unique_img_ids"] == 3


def test_images_per_lesion_merges_shared_string_across_patients():
    rows = [
        _row("P1", "L1", "I1.png", "BCC", "true"),
        _row("P1", "L1", "I2.png", "ACK", "false"),
        _row("P2", "L1", "I3.png", "SCC", "true"),
    ]
    parsed = T3.parse_metadata_csv(_csv(rows))
    agg = T3.analyze_records(parsed["records"], parsed["row_counts"])
    assert agg["n_unique_lesion_id_strings"] == 1
    assert agg["n_lesion_ids_under_multiple_patients"] == 1
    assert agg["images_per_lesion"]["max"] == 3
    assert agg["lesions_per_patient"]["max"] == 1


# --------------------------------------------------------------------------- #
# Comparator reporting
# --------------------------------------------------------------------------- #
def test_comparator_match_and_mismatch_reported_with_counts():
    agg = {"n_images": 6, "n_patients": 3,
           "images_per_patient": {"min": 1, "median": 2.0, "max": 3,
                                  "n_units_ge2": 2}}
    comp = {"source": "synthetic", "n_images": 6, "n_patients": 4,
            "images_per_patient": {"min": 1, "median": 2.0, "max": 9,
                                   "n_units_ge2": 2}}
    out = T3.compare_to_comparator(agg, comp)
    assert out["comparator_matches"] is False
    fields = {m["field"]: m for m in out["comparator_mismatches"]}
    assert set(fields) == {"n_patients", "images_per_patient.max"}
    assert fields["n_patients"]["expected"] == 4
    assert fields["n_patients"]["observed"] == 3
    assert fields["images_per_patient.max"]["expected"] == 9
    assert fields["images_per_patient.max"]["observed"] == 3
    good = T3.compare_to_comparator(
        agg, {"source": "synthetic", "n_images": 6, "n_patients": 3})
    assert good["comparator_matches"] is True
    assert good["comparator_mismatches"] == []


def test_default_comparator_constants_are_tx_b3_1_values():
    c = T3.COMPARATOR
    assert c["source"] == "runs/reports/tx-b3-1.md section 4"
    assert c["n_patients"] == 1373
    assert c["n_images"] == 2298
    assert c["n_unique_lesion_id_strings"] == 1641
    assert c["n_patient_lesion_pairs"] == 1891
    assert c["n_lesion_ids_under_multiple_patients"] == 250
    assert c["n_patients_referencing_shared_lesion_ids"] == 417
    assert c["images_per_patient"]["max"] == 10
    assert c["images_per_patient"]["n_units_ge2"] == 544
    assert c["lesions_per_patient"]["max"] == 8
    assert c["lesions_per_patient"]["n_units_ge2"] == 355
    assert c["images_per_lesion"]["max"] == 8
    assert c["images_per_lesion"]["n_units_ge2"] == 512
    assert c["n_patients_mixed_malignant_benign"] == 110


# --------------------------------------------------------------------------- #
# Aggregate-only assertion
# --------------------------------------------------------------------------- #
def test_assert_aggregate_only_accepts_mandated_keys():
    obj = {
        "n_images": 1,
        "n_unique_lesion_id_strings": 1,
        "n_lesion_ids_under_multiple_patients": 0,
        "n_patients_referencing_shared_lesion_ids": 0,
        "n_img_ids_under_multiple_patients": 0,
        "n_img_ids_duplicated": 0,
        "comparator_checks": [
            {"field": "n_unique_lesion_id_strings", "expected": 1,
             "observed": 1, "match": True}
        ],
    }
    assert T3.assert_aggregate_only(obj) == []


def test_assert_aggregate_only_rejects_ids_rows_and_bad_keys():
    assert T3.assert_aggregate_only({"patient_id": 1})
    assert T3.assert_aggregate_only({"score_rows": []})
    assert T3.assert_aggregate_only({"note": "PAT_0001_0002.png"})
    assert T3.assert_aggregate_only({"note": "a,b,c,d,e"})
    assert T3.assert_aggregate_only({"long": list(range(101))})
    assert T3.assert_aggregate_only({"random_lesion_id_map": 1})


# --------------------------------------------------------------------------- #
# Token-shape scan
# --------------------------------------------------------------------------- #
def test_token_scan_detects_shape_and_not_clean_text():
    fake = "hf" + "_" + ("A" * 20)
    res = T3.token_shape_scan_texts({"fake.txt": "value=" + fake})
    assert res["credential_hits"] == 1
    assert res["token_files_opened"] is False
    clean = T3.token_shape_scan_texts({"clean.txt": "n_images=2298"})
    assert clean["credential_hits"] == 0


def test_token_scan_paths_skips_token_scan_file(tmp_path):
    (tmp_path / "a.txt").write_text("ok 123\n", encoding="utf-8")
    (tmp_path / "token_scan.json").write_text(
        json.dumps({"note": "hf" + "_" + "B" * 20}), encoding="utf-8")
    res = T3.token_shape_scan_paths([tmp_path])
    assert res["files_scanned"] == 1
    assert res["credential_hits"] == 0


# --------------------------------------------------------------------------- #
# Metadata pin verification
# --------------------------------------------------------------------------- #
def test_verify_metadata_file_pins(tmp_path):
    p = tmp_path / "metadata.csv"
    blob = "patient_id,lesion_id,img_id,diagnostic,biopsed\n".encode("utf-8")
    p.write_bytes(blob)
    sha = T3.sha256_bytes(blob)
    text, n, got = T3.verify_metadata_file(p, expected_bytes=len(blob),
                                           expected_sha256=sha)
    assert text.startswith("patient_id,")
    assert n == len(blob)
    assert got == sha
    with pytest.raises(T3.T3Error) as ei:
        T3.verify_metadata_file(p, expected_bytes=len(blob) + 1,
                                expected_sha256=sha)
    assert ei.value.code == "metadata_bytes_mismatch"
    with pytest.raises(T3.T3Error) as ei:
        T3.verify_metadata_file(p, expected_bytes=len(blob),
                                expected_sha256="0" * 64)
    assert ei.value.code == "metadata_sha256_mismatch"


# --------------------------------------------------------------------------- #
# VM run path with synthetic fixture
# --------------------------------------------------------------------------- #
def test_run_vm_synthetic_output_aggregate_only(tmp_path):
    rows = [
        _row("P1", "L1", "I1.png", "BCC", "true"),
        _row("P1", "L1", "I2.png", "ACK", "false"),
        _row("P2", "L2", "I3.png", "SCC", "true"),
    ]
    csv_path = tmp_path / "metadata.csv"
    csv_path.write_text(_csv(rows), encoding="utf-8")
    out_dir = tmp_path / "out"
    res = T3.run_vm(
        str(out_dir), "synthetic-cpu", 30, kernel_title="synthetic-cpu",
        metadata_override=str(csv_path), started_ts=time.time() - 0.01,
        enforce_pins=False)
    assert res["banner"] == T3.BANNER
    assert res["stamp"] == T3.STAMP
    assert res["n_images"] == 3
    assert res["n_patients"] == 2
    assert res["comparator_matches"] is False
    assert res["comparator_mismatches"]
    assert res["wall_over_cap"] is False
    assert res["images_opened"] == 0
    assert res["kernel_slug"] == "synthetic-cpu"
    assert res["kernel_version"] == 30
    saved = json.loads((out_dir / "p0t3_result.json").read_text(encoding="utf-8"))
    assert saved == res
    events = (out_dir / "p0t3_events.jsonl").read_text(encoding="utf-8")
    assert "PAT_" not in events
    assert T3.assert_aggregate_only(saved) == []


def test_run_vm_fails_closed_on_sha_mismatch(tmp_path):
    csv_path = tmp_path / "metadata.csv"
    csv_path.write_text(_csv([_row("P1", "L1", "I1.png", "BCC", "true")]),
                        encoding="utf-8")
    with pytest.raises(T3.T3Error) as ei:
        T3.run_vm(str(tmp_path / "out"), "synthetic-cpu", 1,
                  metadata_override=str(csv_path),
                  started_ts=time.time(), enforce_pins=True)
    assert ei.value.code == "metadata_bytes_mismatch"


# --------------------------------------------------------------------------- #
# Kernel emission
# --------------------------------------------------------------------------- #
def test_emit_kernel_private_cpu_metadata_and_roundtrip(tmp_path):
    rec = T3.emit_kernel(tmp_path, "wf-step0", 30,
                         module_path=MEDCV / T3.MODULE_REL)
    assert rec["checks"]["ok"] is True
    meta = json.loads(
        (tmp_path / "kernel" / "kernel-metadata.json").read_text(
            encoding="utf-8"))
    assert meta["id"] == "p0author/wf-step0"
    assert meta["title"] == "wf-step0"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is False
    assert meta["kernel_type"] == "script"
    assert meta["language"] == "python"
    assert meta["dataset_sources"] == ["p0author/wed4-b3-pad20-mirror"]
    assert meta["kernel_sources"] == []
    assert meta["competition_sources"] == []
    assert rec["checks"]["payload_roundtrip"]["ok"] is True
    assert rec["checks"]["token_scan"]["credential_hits"] == 0
    assert (tmp_path / "kernel" / "main.py").is_file()
    assert (tmp_path / "emit_record.json").is_file()


def test_emit_kernel_rejects_foreign_owner(tmp_path):
    with pytest.raises(T3.T3Error) as ei:
        T3.emit_kernel(tmp_path, "someone/wf-step0", 30)
    assert ei.value.code == "slug_owner_mismatch"


def test_module_contains_no_pinned_comparator_typos():
    assert T3.MAX_UNIT_S == 72.0
    assert T3.METADATA_BYTES == 316209
    assert T3.METADATA_SHA256 == (
        "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527")
