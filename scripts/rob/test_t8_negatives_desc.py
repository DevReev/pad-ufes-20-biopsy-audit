#!/usr/bin/env python3
"""Synthetic-fixture tests for t8_negatives_desc.py (Mac only; no real data).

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

import t8_negatives_desc as T8  # noqa: E402

HEADER = ("patient_id,lesion_id,img_id,diagnostic,biopsed,"
          "age,fitspatrick,region")


def _csv(rows, header=HEADER):
    lines = [header]
    lines.extend(",".join(str(x) for x in r) for r in rows)
    return "\n".join(lines) + "\n"


def _row(pid, lesion, img, diag, bio, age="50", fitz="III", region="trunk"):
    return (pid, lesion, img, diag, bio, age, fitz, region)


def _parse_rows(rows, header=HEADER):
    return T8.parse_metadata_csv(_csv(rows, header=header),
                                 enforce_frozen=False)


def _default_sizes(parsed, default=(640, 480)):
    return {r["img_key"]: default for r in parsed["records"]}


def _analyze(parsed, sizes=None):
    if sizes is None:
        sizes = _default_sizes(parsed)
    return T8.analyze_records(parsed["records"], schema=parsed["schema"],
                              image_sizes=sizes)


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


# --------------------------------------------------------------------------- #
# Constants and definitions
# --------------------------------------------------------------------------- #
def test_definitions_and_constants():
    assert T8.BANNER == "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
    assert T8.STAMP == "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
    assert T8.MAX_UNIT_S == 360.0  # 0.10 CPU-h cap
    assert set(T8.TABLE_KEYS) == {
        "diagnosis_mix", "age_band", "fitzpatrick", "region",
        "images_per_patient", "image_size_per_patient",
        "image_size_device"}
    defs = T8.DEFINITIONS
    for k in ("negative_patient", "age_band", "fitzpatrick", "region",
              "images_per_patient", "image_size_per_patient",
              "image_size_device", "patient_class_overlap"):
        assert k in defs and isinstance(defs[k], str) and defs[k]
    assert "expected 140" in defs["negative_patient"]
    assert "expected 590" in defs["negative_patient"]
    assert "730" in defs["negative_patient"]
    assert "fitspatrick" in defs["fitzpatrick"]
    assert "2→II" in defs["fitzpatrick"]
    assert "`age`" in defs["age_band"]
    assert "inconsistent_count" in defs["age_band"]
    assert "image headers" in defs["image_size_per_patient"]
    assert T8.FITZ_NUMERIC_MAP == {"1": "I", "2": "II", "3": "III",
                                   "4": "IV", "5": "V", "6": "VI"}
    assert T8.EXPECTED_TOTALS["n_kept_negative_patients"] == 140
    assert T8.EXPECTED_TOTALS["n_removed_negative_patients"] == 590
    assert T8.EXPECTED_TOTALS["n_biopsied_images"] == 1342
    assert T8.EXPECTED_TOTALS["n_non_biopsied_images"] == 956
    assert T8.EXPECTED_TOTALS["n_kept_positive_patients"] == 643


# --------------------------------------------------------------------------- #
# Metadata parsing
# --------------------------------------------------------------------------- #
def test_parse_mapping_bool_strings_and_schema_absent():
    rows = [
        _row("S1", "L1", "img1.png", "bcc", "True", "35", "ii", "head/neck"),
        _row("S1", "L2", "img2.png", "ACK", "False", "35", "II", "head/neck"),
        _row("S2", "L3", "img3.jpg", "SCC", "1", "50", "III", "trunk"),
        _row("S2", "L4", "img4.png", "NEV", "0", "", "", ""),
        _row("S3", "L5", "sub/img5.JPEG", "MEL", "yes", "80", "VI", "acral"),
        _row("S4", "L6", "img6.png", "SEK", "no", "47", "IV", "acral"),
    ]
    parsed = _parse_rows(rows)
    recs = parsed["records"]
    assert [(r["diagnostic"], r["label"]) for r in recs] == [
        ("BCC", 1), ("ACK", 0), ("SCC", 1), ("NEV", 0), ("MEL", 1), ("SEK", 0)]
    assert [r["biopsied"] for r in recs] == [1, 0, 1, 0, 1, 0]
    assert recs[4]["img_key"] == "img5"
    assert recs[0]["img_key"] == "img1"
    assert recs[0]["age_raw"] == "35" and recs[3]["age_raw"] == ""
    assert recs[0]["fitz_raw"] == "ii" and recs[1]["fitz_raw"] == "II"
    assert recs[2]["region_raw"] == "trunk"
    schema = parsed["schema"]
    assert schema["image_size_device_present"] is False
    assert schema["image_size_device_columns_matched"] == []
    assert schema["n_metadata_columns"] == 8
    t = parsed["totals"]
    assert t["n_images"] == 6
    assert t["n_patients"] == 4
    assert t["n_positive_patients"] == 3
    assert t["n_negative_patients"] == 1
    assert t["n_biopsied_images"] == 3
    assert t["n_non_biopsied_images"] == 3
    assert t["n_biopsied_patients"] == 3
    assert t["n_biopsied_positive_patients"] == 3
    assert t["n_biopsied_negative_patients"] == 0
    assert t["n_kept_negative_patients"] == 0
    assert t["n_removed_negative_patients"] == 1


def test_parse_rejects_bad_metadata():
    with pytest.raises(T8.T8Error) as ei:
        T8.parse_metadata_csv("", enforce_frozen=False)
    assert ei.value.code == "metadata_empty"

    text = "patient_id,lesion_id,img_id,diagnostic,biopsed,age,fitspatrick\nS1,L1,i1,BCC,True,50,I\n"
    with pytest.raises(T8.T8Error) as ei:
        T8.parse_metadata_csv(text, enforce_frozen=False)
    assert ei.value.code == "metadata_columns_missing"

    with pytest.raises(T8.T8Error) as ei:
        T8.parse_metadata_csv(_csv([("S1", "L1", "i1.png", "BCC")]),
                              enforce_frozen=False)
    assert ei.value.code == "metadata_ragged_row"

    with pytest.raises(T8.T8Error) as ei:
        T8.parse_metadata_csv(_csv([_row("S1", "L1", "i1.png", "BCC", "")]),
                              enforce_frozen=False)
    assert ei.value.code == "metadata_missing_values"

    with pytest.raises(T8.T8Error) as ei:
        T8.parse_metadata_csv(
            _csv([_row("S1", "L1", "i1.png", "XYZ", "True")]),
            enforce_frozen=False)
    assert ei.value.code == "unknown_diagnostic_class"

    with pytest.raises(T8.T8Error) as ei:
        T8.parse_metadata_csv(
            _csv([_row("S1", "L1", "i1.png", "BCC", "maybe")]),
            enforce_frozen=False)
    assert ei.value.code == "unexpected_bool_value"

    with pytest.raises(T8.T8Error) as ei:
        T8.parse_metadata_csv(
            _csv([_row("S1", "L1", "i1.png", "BCC", "True"),
                  _row("S2", "L2", "i1.jpg", "ACK", "False")]),
            enforce_frozen=False)
    assert ei.value.code == "duplicate_image_key_in_metadata"


def test_schema_present_with_size_device_fields():
    header = HEADER + ",image_width,image_height,camera_model"
    rows = [
        _row("P1", "L1", "a.png", "ACK", "True") + (1024, 768, "Pixel 5"),
        _row("P2", "L2", "b.png", "ACK", "False") + (2048, 1536, "Pixel 5"),
    ]
    parsed = _parse_rows(rows, header=header)
    schema = parsed["schema"]
    assert schema["image_size_device_present"] is True
    assert schema["image_size_device_columns_matched"] == [
        "image_width", "image_height", "camera_model"]
    assert T8.detect_size_columns(schema) == {
        "width_column": "image_width", "height_column": "image_height",
        "pair_present": True}
    analysis = T8.analyze_records(parsed["records"], schema=schema)
    isd = analysis["tables"]["image_size_device"]
    assert isd["status"] == "present" and isd["present"] is True
    assert isd["denominator"] == 2
    df = isd["device_fields"]
    assert df["present"] is True
    assert df["matched_columns"] == ["image_width", "image_height",
                                    "camera_model"]
    assert df["matched_column_non_null_counts"]["image_width"] == {
        "n_non_null": 2, "n_blank": 0, "denominator": 2}
    assert "image_width" in df["statement"]
    agg = isd["aggregates"]
    assert agg["image_width"]["numeric_summary"]["min"] == 1024.0
    assert agg["image_width"]["numeric_summary"]["max"] == 2048.0
    assert agg["camera_model"]["category_counts"]["by_value"]["Pixel 5"]["n"] == 2
    ispp = analysis["tables"]["image_size_per_patient"]
    assert ispp["derivation"]["source"] == "metadata_columns"
    assert ispp["derivation"]["width_column"] == "image_width"
    assert ispp["derivation"]["height_column"] == "image_height"
    assert ispp["groups"]["all_negatives"]["n_images"] == 2
    assert ispp["groups"]["all_negatives"]["patients_mixed_sizes"]["n"] == 0
    assert ispp["groups"]["all_negatives"]["patients_one_size"]["n"] == 2
    assert ispp["groups"]["kept"]["n_images"] == 1
    assert ispp["groups"]["kept"]["size_distribution"]["width"]["min"] == 1024
    assert ispp["groups"]["removed"]["size_distribution"]["area_px"]["max"] == \
        2048 * 1536
    assert T8.check_tables_consistency(analysis) == []
    assert T8.assert_aggregate_only(analysis) == []


# --------------------------------------------------------------------------- #
# Frozen totals fixture (2,298 rows, synthetic)
# --------------------------------------------------------------------------- #
def test_frozen_synthetic_fixture_passes_and_tamper_fails():
    text = T8._frozen_synthetic_csv()
    parsed = T8.parse_metadata_csv(text, enforce_frozen=True)
    t = parsed["totals"]
    for k, v in T8.EXPECTED_TOTALS.items():
        assert t[k] == v, k
    assert t["class_counts"] == T8.EXPECTED_CLASS_COUNTS
    tampered = text.replace(",NEV,", ",ACK,", 1)
    with pytest.raises(T8.T8Error) as ei:
        T8.parse_metadata_csv(tampered, enforce_frozen=True)
    assert ei.value.code == "metadata_count_mismatch"
    analysis = _analyze(parsed)
    assert T8.check_tables_consistency(analysis) == []
    assert T8.assert_aggregate_only(analysis) == []


# --------------------------------------------------------------------------- #
# Cohort split
# --------------------------------------------------------------------------- #
def test_cohort_split_kept_vs_removed():
    parsed = _parse_rows(T8.SYNTH_ROWS)
    a = _analyze(parsed)
    coh = a["cohort"]
    assert coh["n_images"] == 8
    assert coh["n_patients"] == 5
    assert coh["n_positive_patients"] == 1
    assert coh["n_negative_patients"] == 4
    assert coh["n_biopsied_images"] == 3
    assert coh["n_non_biopsied_images"] == 5
    assert coh["n_biopsied_patients"] == 3
    assert coh["n_biopsied_positive_patients"] == 1
    assert coh["n_biopsied_negative_patients"] == 2
    assert coh["n_kept_negative_patients"] == 2
    assert coh["n_removed_negative_patients"] == 2
    assert coh["n_kept_positive_patients"] == 1
    assert coh["n_negative_kept_plus_removed"] == coh["n_negative_patients"]
    # group sizes in tables
    ipp = a["tables"]["images_per_patient"]["groups"]
    assert ipp["kept"]["n_patients"] == 2
    assert ipp["removed"]["n_patients"] == 2
    assert ipp["all_negatives"]["n_patients"] == 4
    # kept images: p1 (2) + p3 (1) = 3; removed images: p2 (2) + p4 (2) = 4
    di = a["tables"]["diagnosis_mix"]["image_level"]["groups"]
    assert di["kept"]["all"]["n_images"] == 3
    assert di["removed"]["all"]["n_images"] == 4
    assert di["all_negatives"]["all"]["n_images"] == 7
    # biopsied vs non-biopsied split
    assert di["kept"]["biopsied"]["n_images"] == 2
    assert di["kept"]["non_biopsied"]["n_images"] == 1
    assert di["removed"]["biopsied"]["n_images"] == 0
    assert di["removed"]["non_biopsied"]["n_images"] == 4


# --------------------------------------------------------------------------- #
# Age band and Fitzpatrick binning
# --------------------------------------------------------------------------- #
def test_age_band_rules():
    assert T8.age_band_of(39.9) == "<40"
    assert T8.age_band_of(40) == "40-49"
    assert T8.age_band_of(49.9) == "40-49"
    assert T8.age_band_of(50) == "50-59"
    assert T8.age_band_of(60) == "60-69"
    assert T8.age_band_of(70) == "70-79"
    assert T8.age_band_of(79.9) == "70-79"
    assert T8.age_band_of(80) == ">=80"
    assert T8.age_band_of(None) == "missing/invalid"
    assert T8.resolve_patient_age(["35", "35"]) == ("<40", 35.0)
    assert T8.resolve_patient_age(["50", "50.0"])[0] == "50-59"
    assert T8.resolve_patient_age(["", "abc"])[0] == "missing/invalid"
    assert T8.resolve_patient_age([""])[0] == "missing/invalid"
    assert T8.resolve_patient_age(["nan"])[0] == "missing/invalid"
    assert T8.resolve_patient_age(["60", "61"])[0] == "inconsistent"
    assert T8.resolve_patient_age(["60", ""])[0] == "inconsistent"


def test_fitzpatrick_rules():
    assert T8.resolve_patient_fitz(["i", "I"]) == "I"
    assert T8.resolve_patient_fitz([" vi "]) == "VI"
    assert T8.resolve_patient_fitz([""]) == "unknown"
    assert T8.resolve_patient_fitz(["0"]) == "unknown"
    assert T8.resolve_patient_fitz(["VIII"]) == "unknown"
    assert T8.resolve_patient_fitz(["I", "II"]) == "inconsistent"
    assert T8.resolve_patient_fitz(["I", ""]) == "inconsistent"
    assert T8.resolve_patient_fitz(["I", "II"]) not in T8.FITZ_VALUES
    # numeric integral mapping (the real column stores strings like "2.0")
    assert T8.resolve_patient_fitz(["1"]) == "I"
    assert T8.resolve_patient_fitz(["2.0"]) == "II"
    assert T8.resolve_patient_fitz(["3"]) == "III"
    assert T8.resolve_patient_fitz(["4.0"]) == "IV"
    assert T8.resolve_patient_fitz(["5.0"]) == "V"
    assert T8.resolve_patient_fitz(["6"]) == "VI"
    assert T8.resolve_patient_fitz(["02.0"]) == "II"
    assert T8.resolve_patient_fitz(["2.0", "II"]) == "II"
    assert T8.resolve_patient_fitz(["2.0", "2"]) == "II"
    assert T8.resolve_patient_fitz(["2.5"]) == "unknown"
    assert T8.resolve_patient_fitz(["7"]) == "unknown"
    assert T8.resolve_patient_fitz(["-1"]) == "unknown"
    assert T8.resolve_patient_fitz(["nan"]) == "unknown"
    assert T8.resolve_patient_fitz(["2.0", "3.0"]) == "inconsistent"
    assert T8.resolve_patient_fitz(["", "2.0"]) == "inconsistent"
    assert T8.resolve_patient_fitz(["2.0", "III"]) == "inconsistent"


def test_fitz_numeric_fixture_raw_code_counts_and_mapping():
    rows = [
        _row("P1", "L1", "a1.png", "ACK", "True", "50", "2.0", "trunk"),
        _row("P2", "L2", "b1.png", "ACK", "False", "50", "1", "trunk"),
        _row("P2", "L3", "b2.png", "ACK", "False", "50", "6.0", "trunk"),
        _row("P3", "L4", "c1.png", "ACK", "False", "50", "", "trunk"),
        _row("P4", "L5", "d1.png", "ACK", "False", "50", "2.0", "trunk"),
        _row("P4", "L6", "d2.png", "ACK", "False", "50", "II", "trunk"),
    ]
    parsed = _parse_rows(rows)
    a = _analyze(parsed)
    ft = a["tables"]["fitzpatrick"]
    kept = ft["groups"]["kept"]["by_category"]
    removed = ft["groups"]["removed"]["by_category"]
    assert kept["II"]["n"] == 1
    assert kept["unknown"]["n"] == 0
    assert removed["II"]["n"] == 1       # P4: 2.0 and II map to the same value
    assert removed["unknown"]["n"] == 1  # P3 blank
    assert removed["inconsistent"]["n"] == 1  # P2: 1 vs 6.0
    mapping = ft["groups"]["kept"]["mapping"]
    assert mapping["numeric_integral_to_roman"] == T8.FITZ_NUMERIC_MAP
    assert mapping["roman_accepted"] == list(T8.FITZ_VALUES)
    assert mapping["conflict_across_rows"] == "inconsistent"
    assert "2→II" in mapping["rule"]
    rcc = ft["raw_code_counts"]
    all_counts = rcc["all_images"]
    assert all_counts["denominator"] == 6
    assert all_counts["counts_sum"] == 6
    assert all_counts["counts"]["2.0"]["n"] == 2
    assert all_counts["counts"]["1"]["n"] == 1
    assert all_counts["counts"]["6.0"]["n"] == 1
    assert all_counts["counts"]["blank"]["n"] == 1
    assert all_counts["counts"]["II"]["n"] == 1
    assert rcc["groups"]["kept"]["denominator"] == 1
    assert rcc["groups"]["removed"]["denominator"] == 5
    assert rcc["groups"]["all_negatives"]["counts"]["blank"]["n"] == 1
    # raw-code bucket guard: long/control/banned strings collapse to other
    assert T8._fitz_raw_code_key("   ") == "blank"
    assert T8._fitz_raw_code_key("x" * 40) == "other"
    assert T8._fitz_raw_code_key("bad\ncode") == "other"
    assert T8._fitz_raw_code_key("pat" + "ient_id") == "other"
    assert T8.check_tables_consistency(a) == []


def test_age_and_fitz_tables_on_synthetic_fixture():
    parsed = _parse_rows(T8.SYNTH_ROWS)
    a = _analyze(parsed)
    age = a["tables"]["age_band"]["groups"]
    # kept: p1 (<40), p3 (missing/invalid); removed: p2 (40-49), p4 (inconsistent)
    assert age["kept"]["denominator"] == 2
    assert age["kept"]["by_band"]["<40"]["n"] == 1
    assert age["kept"]["by_band"]["missing/invalid"]["n"] == 1
    assert age["kept"]["by_band"]["<40"]["pct"] == 50.0
    assert age["kept"]["inconsistent_count"] == {
        "n": 0, "denominator": 2, "pct": 0.0}
    assert age["removed"]["by_band"]["40-49"]["n"] == 1
    assert age["removed"]["by_band"]["inconsistent"]["n"] == 1
    assert age["removed"]["inconsistent_count"] == {
        "n": 1, "denominator": 2, "pct": 50.0}
    assert age["all_negatives"]["by_band"]["<40"]["n"] == 1
    assert age["all_negatives"]["by_band"]["40-49"]["n"] == 1
    assert age["all_negatives"]["by_band"]["missing/invalid"]["n"] == 1
    assert age["all_negatives"]["by_band"]["inconsistent"]["n"] == 1
    assert age["all_negatives"]["inconsistent_count"] == {
        "n": 1, "denominator": 4, "pct": 25.0}
    assert age["all_negatives"]["by_band"][">=80"]["n"] == 0
    fitz = a["tables"]["fitzpatrick"]["groups"]
    assert fitz["kept"]["by_category"]["II"]["n"] == 1
    assert fitz["kept"]["by_category"]["unknown"]["n"] == 1
    assert fitz["removed"]["by_category"]["III"]["n"] == 1
    assert fitz["removed"]["by_category"]["inconsistent"]["n"] == 1
    assert fitz["all_negatives"]["denominator"] == 4


# --------------------------------------------------------------------------- #
# Region, overlap rule, images per patient
# --------------------------------------------------------------------------- #
def test_region_image_level_counts_and_biopsied_split():
    parsed = _parse_rows(T8.SYNTH_ROWS)
    a = _analyze(parsed)
    reg = a["tables"]["region"]["image_level"]["groups"]
    k = reg["kept"]["all"]
    assert k["denominator"] == 3 and k["n_images"] == 3
    assert k["by_region"]["head/neck"]["n"] == 2
    assert k["by_region"]["missing"]["n"] == 1
    assert k["by_region"]["head/neck"]["pct"] == round(200.0 / 3, 4)
    assert reg["kept"]["biopsied"]["by_region"]["head/neck"]["n"] == 1
    assert reg["kept"]["biopsied"]["by_region"]["missing"]["n"] == 1
    assert reg["kept"]["non_biopsied"]["by_region"]["head/neck"]["n"] == 1
    r = reg["removed"]["all"]
    assert r["denominator"] == 4
    assert r["by_region"]["trunk"]["n"] == 2
    assert r["by_region"]["lower extremity"]["n"] == 2
    assert reg["removed"]["biopsied"]["n_images"] == 0
    assert reg["removed"]["non_biopsied"]["n_images"] == 4


def test_patient_level_overlap_rule():
    rows = [
        _row("P1", "L1", "a1.png", "ACK", "True"),
        _row("P1", "L2", "a2.png", "NEV", "False"),
        _row("P2", "L3", "a3.png", "ACK", "True"),
        _row("P3", "L4", "a4.png", "ACK", "False"),
        _row("P3", "L5", "a5.png", "SEK", "False"),
    ]
    parsed = _parse_rows(rows)
    a = _analyze(parsed)
    pl = a["tables"]["diagnosis_mix"]["patient_level"]["groups"]
    # kept: P1 (ACK+NEV) and P2 (ACK) -> ACK 2, NEV 1, SEK 0 (overlap sums to 3)
    kept = pl["kept"]
    assert kept["n_patients"] == 2 and kept["denominator"] == 2
    assert kept["by_class"]["ACK"]["n"] == 2
    assert kept["by_class"]["NEV"]["n"] == 1
    assert kept["by_class"]["SEK"]["n"] == 0
    assert kept["counts_sum_may_overlap"] == 3
    assert kept["by_class"]["ACK"]["pct"] == 100.0
    assert kept["by_class"]["NEV"]["pct"] == 50.0
    assert "overlap rule" in kept["overlap_rule"].lower()
    removed = pl["removed"]
    assert removed["n_patients"] == 1
    assert removed["by_class"]["ACK"]["n"] == 1
    assert removed["by_class"]["SEK"]["n"] == 1
    assert removed["counts_sum_may_overlap"] == 2


def test_images_per_patient_stats_and_bins():
    # one kept patient with 1 image, one with 2; removed: 3, 5, 10
    rows = []
    img = 0
    spec = {"KK1": (1, "True"), "KK2": (2, "True"),
            "RR1": (3, "False"), "RR2": (5, "False"), "RR3": (10, "False")}
    for pid, (n, bio) in spec.items():
        for j in range(n):
            img += 1
            rows.append(_row(pid, "L%d" % img, "i%d.png" % img, "ACK", bio))
    parsed = _parse_rows(rows)
    a = _analyze(parsed)
    ipp = a["tables"]["images_per_patient"]["groups"]
    k = ipp["kept"]
    assert k["denominator"] == 2
    assert k["min"] == 1 and k["median"] == 1.5 and k["mean"] == 1.5
    assert k["max"] == 2
    assert k["bins"]["1"]["n"] == 1
    assert k["bins"]["2"]["n"] == 1
    assert k["bins"]["1"]["pct"] == 50.0
    assert k["n_images_total"] == 3 and k["n_images_biopsied_total"] == 3
    r = ipp["removed"]
    assert r["denominator"] == 3
    assert r["min"] == 3 and r["median"] == 5.0 and r["max"] == 10
    assert r["mean"] == round(18.0 / 3, 4)
    assert r["bins"]["3"]["n"] == 1
    assert r["bins"]["5-9"]["n"] == 1
    assert r["bins"][">=10"]["n"] == 1
    assert r["n_images_total"] == 18 and r["n_images_biopsied_total"] == 0
    assert r["n_images_non_biopsied_total"] == 18
    alln = ipp["all_negatives"]
    assert alln["denominator"] == 5
    assert alln["bins"]["1"]["n"] == 1
    assert alln["bins"]["2"]["n"] == 1
    assert alln["bins"]["3"]["n"] == 1
    assert alln["bins"]["5-9"]["n"] == 1
    assert alln["bins"][">=10"]["n"] == 1
    assert alln["min"] == 1 and alln["max"] == 10
    assert alln["median"] == 3.0
    assert alln["mean"] == round(21.0 / 5, 4)


# --------------------------------------------------------------------------- #
# Aggregate-only guard, table consistency, percentages
# --------------------------------------------------------------------------- #
def test_analyze_records_all_tables_percentages_and_no_ids():
    parsed = _parse_rows(T8.SYNTH_ROWS)
    a = _analyze(parsed)
    assert set(a["tables"].keys()) == set(T8.TABLE_KEYS)
    assert T8.check_tables_consistency(a) == []
    assert T8.assert_aggregate_only(a) == []
    text = json.dumps(a, sort_keys=True)
    for token in ("SYN_P", "SYN_L", "syn_", "P1", "L1"):
        if token in ("P1", "L1"):
            continue  # too short to be a meaningful leak guard
        assert token not in text
    for bad in T8.BANNED_SUBSTRINGS:
        assert bad not in text
    isd = a["tables"]["image_size_device"]
    assert isd["status"] == "absent" and isd["aggregates"] is None
    df = isd["device_fields"]
    assert df["present"] is False
    assert df["matched_columns"] == []
    assert "No device/size/camera columns exist" in df["statement"]
    ispp = a["tables"]["image_size_per_patient"]
    assert ispp["derivation"]["source"] == "image_headers"
    assert set(ispp["groups"].keys()) == set(T8.GROUP_ORDER)
    assert ispp["groups"]["all_negatives"]["n_images"] == 7


def test_aggregate_only_guard_catches_bad_objects():
    assert T8.assert_aggregate_only({"n_images": 2298, "n_patients": 1373}) == []
    assert T8.assert_aggregate_only({"patient_id": "x"})
    assert T8.assert_aggregate_only({"nested": {"img_key": "x"}})
    assert T8.assert_aggregate_only({"vals": list(range(101))})
    assert T8.assert_aggregate_only({"note": "PAT_" + "0001"})
    assert T8.assert_aggregate_only({"note": "img_id"})
    assert T8.assert_aggregate_only({"rows": [1, 2]})


def test_check_tables_consistency_catches_tamper():
    parsed = _parse_rows(T8.SYNTH_ROWS)
    a = _analyze(parsed)
    assert T8.check_tables_consistency(a) == []
    b = json.loads(json.dumps(a))
    b["tables"]["age_band"]["groups"]["kept"]["by_band"]["<40"]["pct"] = 49.0
    assert any("pct_mismatch" in p
               for p in T8.check_tables_consistency(b))
    c = json.loads(json.dumps(a))
    del c["tables"]["region"]
    assert "table_missing:region" in T8.check_tables_consistency(c)
    d = json.loads(json.dumps(a))
    d["tables"]["image_size_device"]["status"] = "present"
    assert "image_size_device_present_no_aggregates" in \
        T8.check_tables_consistency(d)
    e = json.loads(json.dumps(a))
    del e["tables"]["age_band"]["groups"]["kept"]["inconsistent_count"]
    assert any("age_inconsistent_count_missing" in p
               for p in T8.check_tables_consistency(e))
    f = json.loads(json.dumps(a))
    f["tables"]["age_band"]["groups"]["kept"]["inconsistent_count"]["n"] = 9
    assert any("age_inconsistent_count_mismatch" in p
               for p in T8.check_tables_consistency(f))
    f2 = json.loads(json.dumps(a))
    f2["tables"]["fitzpatrick"]["raw_code_counts"]["all_images"]["counts_sum"] \
        = 999
    assert any("fitz_raw_code_counts_sum" in p
               for p in T8.check_tables_consistency(f2))
    f3 = json.loads(json.dumps(a))
    del f3["tables"]["fitzpatrick"]["raw_code_counts"]
    assert "fitz_raw_code_counts_missing" in \
        T8.check_tables_consistency(f3)
    g = json.loads(json.dumps(a))
    g["tables"]["image_size_device"]["device_fields"]["statement"] = ""
    assert "device_fields_statement_missing" in \
        T8.check_tables_consistency(g)
    g2 = json.loads(json.dumps(a))
    del g2["tables"]["image_size_device"]["device_fields"]["statement"]
    assert "device_fields_statement_missing" in \
        T8.check_tables_consistency(g2)
    h = json.loads(json.dumps(a))
    h["tables"]["image_size_per_patient"]["groups"]["kept"][
        "patients_one_size"]["n"] = 99
    assert any("ispp_one_mixed_sum" in p
               for p in T8.check_tables_consistency(h))
    i2 = json.loads(json.dumps(a))
    i2["tables"]["image_size_per_patient"]["derivation"]["source"] = "guess"
    assert "image_size_per_patient_source" in \
        T8.check_tables_consistency(i2)
    j2 = json.loads(json.dumps(a))
    j2["tables"]["image_size_per_patient"]["groups"]["kept"]["n_images"] = 1
    assert any("ispp_images_vs_ipp" in p
               for p in T8.check_tables_consistency(j2))


# --------------------------------------------------------------------------- #
# Image header parsing, size join, per-patient image size, device fields
# --------------------------------------------------------------------------- #
def test_header_parsers_png_jpeg_bmp_and_errors(tmp_path):
    p = tmp_path / "a.png"
    p.write_bytes(T8.png_header_bytes(123, 456))
    w, h, nb = T8.read_image_size_header(p)
    assert (w, h) == (123, 456) and nb >= 24
    assert T8.parse_png_size(b"notapng" + b"\x00" * 20) is None

    j = tmp_path / "b.jpg"
    j.write_bytes(T8.jpeg_header_bytes(321, 654))
    assert T8.read_image_size_header(j)[:2] == (321, 654)

    # JPEG with an APP0 segment before the SOF marker
    app0 = b"\xff\xe0" + (16).to_bytes(2, "big") + b"JFIF\x00" + b"\x00" * 9
    blob = b"\xff\xd8" + app0 + T8.jpeg_header_bytes(200, 100)[2:]
    j2 = tmp_path / "c.jpeg"
    j2.write_bytes(blob)
    assert T8.read_image_size_header(j2)[:2] == (200, 100)

    bmp = bytearray(32)
    bmp[0:2] = b"BM"
    bmp[18:22] = (77).to_bytes(4, "little", signed=True)
    bmp[22:26] = (-88).to_bytes(4, "little", signed=True)
    b = tmp_path / "d.bmp"
    b.write_bytes(bytes(bmp))
    assert T8.read_image_size_header(b)[:2] == (77, 88)

    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image at all")
    with pytest.raises(T8.T8Error) as ei:
        T8.read_image_size_header(bad)
    assert ei.value.code == "image_header_unreadable"


def test_discover_image_files_and_join_fail_closed(tmp_path):
    d = tmp_path / "mirror"
    T8.write_synthetic_header_images(d / "images" / "part1")
    paths = T8.discover_image_files(d)
    assert len(paths) == 8
    parsed = _parse_rows(T8.SYNTH_ROWS)
    stats = T8.read_image_sizes_for_records(parsed["records"], d)
    assert stats["images_opened"] == 8
    assert stats["n_duplicate_image_keys"] == 0
    assert stats["image_header_bytes_read"] > 0
    assert stats["sizes"]["syn_e1"] == (500, 500)
    assert stats["sizes"]["syn_d2"] == (1024, 768)

    (d / "images" / "part1" / "syn_a1.png").unlink()
    with pytest.raises(T8.T8Error) as ei:
        T8.read_image_sizes_for_records(parsed["records"], d)
    assert ei.value.code == "images_join_missing"

    with pytest.raises(T8.T8Error) as ei:
        T8.discover_image_files(tmp_path / "nope")
    assert ei.value.code == "images_dir_missing"
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(T8.T8Error) as ei:
        T8.read_image_sizes_for_records(parsed["records"], empty)
    assert ei.value.code == "images_missing"


def test_image_size_per_patient_headers_derivation():
    parsed = _parse_rows(T8.SYNTH_ROWS)
    sizes = dict(T8.SYNTH_IMAGE_SIZES)
    a = T8.analyze_records(parsed["records"], schema=parsed["schema"],
                           image_sizes=sizes)
    ispp = a["tables"]["image_size_per_patient"]
    assert ispp["derivation"]["source"] == "image_headers"
    assert ispp["derivation"]["width_column"] is None
    assert ispp["groups_order"] == list(T8.GROUP_ORDER)
    k = ispp["groups"]["kept"]
    assert k["n_patients"] == 2 and k["denominator"] == 2
    assert k["n_images"] == 3
    assert k["patients_one_size"] == {"n": 2, "pct": 100.0}
    assert k["patients_mixed_sizes"] == {"n": 0, "pct": 0.0}
    assert k["distinct_sizes_per_patient"]["min"] == 1
    assert k["distinct_sizes_per_patient"]["max"] == 1
    assert k["distinct_sizes_per_patient"]["mean"] == 1.0
    assert k["distinct_sizes_per_patient"]["by_distinct_count"]["1"]["n"] == 2
    r = ispp["groups"]["removed"]
    assert r["n_patients"] == 2 and r["n_images"] == 4
    assert r["patients_one_size"] == {"n": 1, "pct": 50.0}
    assert r["patients_mixed_sizes"] == {"n": 1, "pct": 50.0}
    assert r["distinct_sizes_per_patient"]["min"] == 1
    assert r["distinct_sizes_per_patient"]["max"] == 2
    assert r["distinct_sizes_per_patient"]["mean"] == 1.5
    assert r["distinct_sizes_per_patient"]["by_distinct_count"]["2"]["n"] == 1
    assert r["size_distribution"]["width"]["min"] == 800
    assert r["size_distribution"]["width"]["max"] == 1024
    assert r["size_distribution"]["height"]["min"] == 600
    assert r["size_distribution"]["area_px"]["max"] == 1024 * 768
    alln = ispp["groups"]["all_negatives"]
    assert alln["n_patients"] == 4 and alln["n_images"] == 7
    assert alln["patients_one_size"]["n"] == 3
    assert alln["patients_mixed_sizes"]["n"] == 1
    cs = alln["common_sizes"]
    assert cs["top"][0] == {"size": "800x600", "width": 800, "height": 600,
                            "n": 3, "pct": round(300.0 / 7, 4)}
    assert cs["n_distinct_sizes"] == 4
    assert cs["n_other_sizes"] == 0
    assert cs["n_images_covered"] == 7
    assert T8.check_tables_consistency(a) == []
    assert T8.assert_aggregate_only(a) == []


def test_metadata_size_columns_invalid_fails_closed():
    header = HEADER + ",image_width,image_height"
    rows = [
        _row("P1", "L1", "a.png", "ACK", "True") + ("640", "480"),
        _row("P2", "L2", "b.png", "ACK", "False") + ("640.5x", "480"),
    ]
    parsed = _parse_rows(rows, header=header)
    with pytest.raises(T8.T8Error) as ei:
        T8.analyze_records(parsed["records"], schema=parsed["schema"])
    assert ei.value.code == "metadata_size_invalid"


def test_analyze_records_requires_a_size_source():
    parsed = _parse_rows(T8.SYNTH_ROWS)
    with pytest.raises(T8.T8Error) as ei:
        T8.analyze_records(parsed["records"], schema=parsed["schema"])
    assert ei.value.code == "image_size_source_unavailable"
    with pytest.raises(T8.T8Error) as ei:
        T8.analyze_records(parsed["records"], schema=parsed["schema"],
                           image_sizes={"syn_a1": (640, 480)})
    assert ei.value.code == "image_size_missing_for_record"


# --------------------------------------------------------------------------- #
# Freeze gate
# --------------------------------------------------------------------------- #
def test_freeze_gate_missing_wrong_ok_and_multi(tmp_path):
    proto, freeze, psha, fsha = _tmp_gate(tmp_path)
    # ok
    g = T8.verify_freeze(freeze_path=freeze, protocol_path=proto)
    assert g["ok"] is True
    assert g["protocol_sha256"] == psha
    assert g["freeze_sha256"] == fsha
    assert g["freeze_recorded_sha256"] == [psha]
    # missing freeze -> refuse
    with pytest.raises(T8.T8Error) as ei:
        T8.verify_freeze(freeze_path=tmp_path / "NO.txt",
                         protocol_path=proto)
    assert ei.value.code == "freeze_blocked"
    assert ei.value.detail["status"] == "BLOCKED_FREEZE"
    assert ei.value.detail["reason"] == "freeze_missing"
    # missing protocol -> refuse
    with pytest.raises(T8.T8Error) as ei:
        T8.verify_freeze(freeze_path=freeze,
                         protocol_path=tmp_path / "NOPROTO.md")
    assert ei.value.detail["reason"] == "protocol_missing"
    # wrong sha -> refuse
    bad = tmp_path / "BAD.txt"
    bad.write_text("sha256: %s\n" % ("0" * 64), encoding="utf-8")
    with pytest.raises(T8.T8Error) as ei:
        T8.verify_freeze(freeze_path=bad, protocol_path=proto)
    assert ei.value.detail["reason"] == "freeze_sha_mismatch"
    # no sha at all -> refuse
    nosha = tmp_path / "NOSHA.txt"
    nosha.write_text("frozen today\n", encoding="utf-8")
    with pytest.raises(T8.T8Error) as ei:
        T8.verify_freeze(freeze_path=nosha, protocol_path=proto)
    assert ei.value.detail["reason"] == "freeze_no_sha256"
    # several shas all matching -> ok; one of them wrong -> refuse
    multi = tmp_path / "MULTI.txt"
    multi.write_text("%s\n%s\n" % (psha, psha.upper()), encoding="utf-8")
    g2 = T8.verify_freeze(freeze_path=multi, protocol_path=proto)
    assert g2["ok"] is True and g2["n_recorded_sha256"] == 2
    badmulti = tmp_path / "BADMULTI.txt"
    badmulti.write_text("%s\n%s\n" % (psha, "1" * 64), encoding="utf-8")
    with pytest.raises(T8.T8Error) as ei:
        T8.verify_freeze(freeze_path=badmulti, protocol_path=proto)
    assert ei.value.detail["reason"] == "freeze_sha_mismatch"


def test_validate_gate_record():
    p = "a" * 64
    f = "b" * 64
    ok = T8.validate_gate_record({
        "ok": True, "protocol_sha256": p, "freeze_sha256": f,
        "freeze_recorded_sha256": [p]})
    assert ok["ok"] is True and ok["protocol_sha256"] == p
    for bad in (None, {}, {"ok": False, "protocol_sha256": p,
                           "freeze_sha256": f},
                {"ok": True, "protocol_sha256": "short",
                 "freeze_sha256": f},
                {"ok": True, "protocol_sha256": p, "freeze_sha256": "x"},
                {"ok": True, "protocol_sha256": p, "freeze_sha256": f,
                 "freeze_recorded_sha256": ["c" * 64]},
                {"ok": True, "protocol_sha256": p, "freeze_sha256": f,
                 "freeze_recorded_sha256": []}):
        with pytest.raises(T8.T8Error) as ei:
            T8.validate_gate_record(bad)
        assert ei.value.code == "freeze_gate_invalid"


def test_freeze_gate_on_live_repo_paths_behaviour():
    """Observe the live gate state without requiring freeze to exist."""
    freeze_rel = MEDCV / T8.FREEZE_REL
    if freeze_rel.is_file():
        g = T8.verify_freeze()
        assert g["ok"] is True
        assert g["protocol_sha256"] == hashlib.sha256(
            (MEDCV / T8.PROTOCOL_REL).read_bytes()).hexdigest()
    else:
        with pytest.raises(T8.T8Error) as ei:
            T8.verify_freeze()
        assert ei.value.detail["status"] == "BLOCKED_FREEZE"


# --------------------------------------------------------------------------- #
# VM runner on synthetic fixtures
# --------------------------------------------------------------------------- #
def test_run_vm_synthetic_result_fields_and_events(tmp_path):
    meta_path = tmp_path / "metadata.csv"
    meta_path.write_text(T8.synthetic_csv(), encoding="utf-8")
    images_dir = T8.write_synthetic_header_images(tmp_path / "images")
    out_dir = tmp_path / "out"
    res = T8.run_vm(out_dir, "p0author/test-slug", 4,
                    kernel_title="test-slug",
                    metadata_override=str(meta_path),
                    images_dir=str(images_dir),
                    synthetic=True, enforce_pins=False)
    res_path = out_dir / "p0r8_result.json"
    ev_path = out_dir / "p0r8_events.jsonl"
    man_path = out_dir / "p0r8_manifest.json"
    assert res_path.is_file() and ev_path.is_file() and man_path.is_file()
    loaded = json.loads(res_path.read_text(encoding="utf-8"))
    assert loaded == res
    required = {
        "banner", "stamp", "task", "status", "platform", "accelerator",
        "images_opened", "pixels_read", "images_decoded",
        "image_header_bytes_read", "image_size_derivation_source",
        "image_size_derivation", "protocol_sha256", "freeze_sha256",
        "freeze_gate", "metadata_bytes", "metadata_sha256", "kernel_slug",
        "kernel_version", "started_utc", "finished_utc", "elapsed_s",
        "wall_cap_s", "wall_over_cap", "definitions", "schema_summary",
        "verification", "cohort", "tables", "tables_present",
        "groups_order", "synthetic",
    }
    assert required.issubset(loaded.keys())
    assert loaded["banner"] == T8.BANNER and loaded["stamp"] == T8.STAMP
    assert loaded["task"] == "p0-fix1-t8"
    assert loaded["status"] == "SYNTHETIC_OK"
    assert loaded["synthetic"] is True
    assert loaded["images_opened"] == 8
    assert loaded["images_decoded"] == 0 and loaded["pixels_read"] == 0
    assert loaded["image_size_derivation_source"] == "image_headers"
    assert loaded["image_header_bytes_read"] > 0
    assert loaded["wall_cap_s"] == T8.MAX_UNIT_S == 360.0
    assert loaded["wall_over_cap"] is False
    assert loaded["elapsed_s"] >= 0.0
    assert len(loaded["protocol_sha256"]) == 64
    assert len(loaded["freeze_sha256"]) == 64
    assert loaded["freeze_gate"]["ok"] is True
    assert set(loaded["tables"].keys()) == set(T8.TABLE_KEYS)
    assert T8.check_tables_consistency(loaded) == []
    assert T8.assert_aggregate_only(loaded) == []
    man = json.loads(man_path.read_text(encoding="utf-8"))
    assert man["files"]["p0r8_result.json"]["sha256"] == \
        hashlib.sha256(res_path.read_bytes()).hexdigest()
    assert man["files"]["p0r8_events.jsonl"]["sha256"] == \
        hashlib.sha256(ev_path.read_bytes()).hexdigest()
    assert man["images_opened"] == 8
    assert man["image_size_derivation_source"] == "image_headers"
    assert T8.assert_aggregate_only(man) == []
    for path in (res_path, ev_path, man_path):
        text = path.read_text(encoding="utf-8")
        assert "SYN_P" not in text and "syn_" not in text
        for bad in T8.BANNED_SUBSTRINGS:
            assert bad not in text


def test_run_vm_synthetic_with_metadata_size_columns(tmp_path):
    header = HEADER + ",image_width,image_height"
    rows = [
        _row("P1", "L1", "a.png", "ACK", "True") + ("640", "480"),
        _row("P2", "L2", "b.png", "ACK", "False") + ("800", "600"),
    ]
    meta_path = tmp_path / "metadata.csv"
    meta_path.write_text(_csv(rows, header=header), encoding="utf-8")
    out_dir = tmp_path / "out"
    res = T8.run_vm(out_dir, "p0author/test-slug", 1,
                    metadata_override=str(meta_path),
                    synthetic=True, enforce_pins=False)
    assert res["status"] == "SYNTHETIC_OK"
    assert res["images_opened"] == 0
    assert res["image_size_derivation_source"] == "metadata_columns"
    assert res["tables"]["image_size_per_patient"]["derivation"]["source"] == \
        "metadata_columns"
    assert res["tables"]["image_size_device"]["device_fields"]["present"] is True


def test_run_vm_fails_closed_when_images_missing(tmp_path):
    meta_path = tmp_path / "metadata.csv"
    meta_path.write_text(T8.synthetic_csv(), encoding="utf-8")
    with pytest.raises(T8.T8Error) as ei:
        T8.run_vm(tmp_path / "out", "p0author/test-slug", 1,
                  metadata_override=str(meta_path), synthetic=True,
                  enforce_pins=False)
    assert ei.value.code == "images_dir_required_with_metadata_override"
    empty = tmp_path / "empty_images"
    empty.mkdir()
    with pytest.raises(T8.T8Error) as ei:
        T8.run_vm(tmp_path / "out2", "p0author/test-slug", 1,
                  metadata_override=str(meta_path),
                  images_dir=str(empty), synthetic=True, enforce_pins=False)
    assert ei.value.code == "images_missing"
    partial = T8.write_synthetic_header_images(tmp_path / "part")
    (partial / "syn_b2.png").unlink()
    with pytest.raises(T8.T8Error) as ei:
        T8.run_vm(tmp_path / "out3", "p0author/test-slug", 1,
                  metadata_override=str(meta_path),
                  images_dir=str(partial), synthetic=True, enforce_pins=False)
    assert ei.value.code == "images_join_missing"


def test_run_vm_real_requires_gate(tmp_path):
    meta_path = tmp_path / "metadata.csv"
    meta_path.write_text(T8.synthetic_csv(), encoding="utf-8")
    with pytest.raises(T8.T8Error) as ei:
        T8.run_vm(tmp_path / "out", "p0author/test-slug", 4,
                  metadata_override=str(meta_path), synthetic=False,
                  enforce_pins=False)
    assert ei.value.code == "freeze_gate_invalid"


def test_run_vm_fails_closed_on_wrong_metadata_pin(tmp_path):
    root = tmp_path / "input"
    mirror = root / T8.MIRROR_DATASET_NAME
    mirror.mkdir(parents=True)
    (mirror / "metadata.csv").write_text(HEADER + "\n", encoding="utf-8")
    proto, freeze, psha, fsha = _tmp_gate(tmp_path)
    gate = {"ok": True, "protocol_sha256": psha, "freeze_sha256": fsha,
            "freeze_recorded_sha256": [psha]}
    with pytest.raises(T8.T8Error) as ei:
        T8.run_vm(tmp_path / "out", "p0author/test-slug", 4,
                  input_root=str(root), gate=gate)
    assert ei.value.code == "metadata_bytes_mismatch"


def test_resolve_mirror_and_metadata_mount(tmp_path):
    root = tmp_path / "input"
    mirror = root / T8.MIRROR_DATASET_NAME
    (mirror / "nested").mkdir(parents=True)
    meta = mirror / "nested" / "metadata.csv"
    meta.write_text(HEADER + "\n", encoding="utf-8")
    got = T8.resolve_mirror_dir(input_root=str(root))
    assert Path(got).resolve() == mirror.resolve()
    found = T8.find_metadata_file(got)
    assert Path(found).resolve() == meta.resolve()
    (mirror / "metadata.csv").write_text(HEADER + "\n", encoding="utf-8")
    with pytest.raises(T8.T8Error) as ei:
        T8.find_metadata_file(got)
    assert ei.value.code == "metadata_file_count"
    empty = tmp_path / "empty_input"
    empty.mkdir()
    with pytest.raises(T8.T8Error) as ei:
        T8.resolve_mirror_dir(input_root=str(empty))
    assert ei.value.code == "mirror_mount_count"
    with pytest.raises(T8.T8Error) as ei:
        T8.resolve_metadata_path(metadata_override=str(tmp_path / "missing"))
    assert ei.value.code == "metadata_override_missing"


# --------------------------------------------------------------------------- #
# Kernel emitter (refusal + successful synthetic emit)
# --------------------------------------------------------------------------- #
def test_emit_refuses_without_freeze_and_writes_no_kernel(tmp_path):
    proto, freeze, psha, fsha = _tmp_gate(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(T8.T8Error) as ei:
        T8.emit_kernel(out, "test-slug", 7,
                       freeze_path=tmp_path / "NO.txt",
                       protocol_path=proto)
    assert ei.value.code == "freeze_blocked"
    assert ei.value.detail["status"] == "BLOCKED_FREEZE"
    assert not (out / "kernel" / "main.py").exists()
    assert not (out / "kernel" / "kernel-metadata.json").exists()
    # stale kernel files from an earlier emit are removed on refusal
    ok = T8.emit_kernel(out, "test-slug", 7, freeze_path=freeze,
                        protocol_path=proto)
    assert ok["checks"]["ok"] is True
    assert (out / "kernel" / "main.py").is_file()
    bad = tmp_path / "BAD.txt"
    bad.write_text("sha256: %s\n" % ("0" * 64), encoding="utf-8")
    with pytest.raises(T8.T8Error):
        T8.emit_kernel(out, "test-slug", 8, freeze_path=bad,
                       protocol_path=proto)
    assert not (out / "kernel" / "main.py").exists()
    assert not (out / "kernel" / "kernel-metadata.json").exists()


def test_emit_kernel_ok_metadata_payload_compile_and_gate(tmp_path):
    proto, freeze, psha, fsha = _tmp_gate(tmp_path)
    out = tmp_path / "out"
    rec = T8.emit_kernel(out, "test-slug", 7, freeze_path=freeze,
                         protocol_path=proto)
    assert rec["checks"]["ok"] is True
    assert rec["checks"]["payload_roundtrip"]["ok"] is True
    assert rec["checks"]["gate_roundtrip"]["ok"] is True
    assert rec["checks"]["gate_ok"] is True
    assert rec["checks"]["token_scan"]["credential_hits"] == 0
    assert rec["protocol_sha256"] == psha
    assert rec["freeze_sha256"] == fsha
    meta = json.loads(
        (out / "kernel" / "kernel-metadata.json").read_text())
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
        "session_timeout_seconds": T8.SESSION_TIMEOUT_S,
        "title": "test-slug",
    }
    main_path = out / "kernel" / "main.py"
    py_compile.compile(str(main_path), doraise=True)
    text = main_path.read_text(encoding="utf-8")
    assert "KERNEL_SLUG = 'p0author/test-slug'" in text
    assert "KERNEL_VERSION = 7" in text
    assert "P0T8_ALLOW_LOCAL" in text
    assert "validate_gate_record(GATE)" in text
    assert psha in text and fsha in text
    assert rec["kernel_slug"] == "p0author/test-slug"
    assert rec["kernel_version"] == 7
    assert rec["main_sha256"] == hashlib.sha256(
        main_path.read_bytes()).hexdigest()
    mod_sha = hashlib.sha256(
        (MEDCV / T8.MODULE_REL).read_bytes()).hexdigest()
    assert rec["payload_pins"][T8.MODULE_REL]["sha256"] == mod_sha
    assert (out / "emit_record.json").is_file()
    # full owner/slug input accepted
    rec2 = T8.emit_kernel(tmp_path / "full", "p0author/test-slug", 7,
                          freeze_path=freeze, protocol_path=proto)
    assert rec2["checks"]["ok"] is True
    assert rec2["kernel_slug"] == "p0author/test-slug"


def test_emit_rejects_bad_slug_and_version(tmp_path):
    proto, freeze, psha, fsha = _tmp_gate(tmp_path)
    with pytest.raises(T8.T8Error) as ei:
        T8.emit_kernel(tmp_path / "a", "someone-else/test-slug", 7,
                       freeze_path=freeze, protocol_path=proto)
    assert ei.value.code == "slug_owner_mismatch"
    with pytest.raises(T8.T8Error) as ei:
        T8.emit_kernel(tmp_path / "b", "test-slug", 0,
                       freeze_path=freeze, protocol_path=proto)
    assert ei.value.code == "version_positive_int_required"
    with pytest.raises(T8.T8Error) as ei:
        T8.emit_kernel(tmp_path / "c", "", 7,
                       freeze_path=freeze, protocol_path=proto)
    assert ei.value.code == "slug_required"


# --------------------------------------------------------------------------- #
# Dry-run and finalize
# --------------------------------------------------------------------------- #
def test_dry_run_passes_and_writes_build_record(tmp_path):
    out = tmp_path / "fix1-t8"
    rec = T8.dry_run(out)
    assert rec["ok"] is True and rec["status"] == "PASS"
    assert (out / "build_record.json").is_file()
    for k in ("synthetic_run_status_ok", "synthetic_tables_present",
              "synthetic_tables_consistent", "synthetic_aggregate_only",
              "synthetic_no_ids_in_events", "synthetic_expected_counts",
              "manifest_written", "manifest_file_sha_matches",
              "fitz_numeric_mapping", "fitz_raw_code_counts_present",
              "age_inconsistent_count_ok", "image_size_per_patient_ok",
              "device_fields_absent_stated", "header_parser_png_jpeg",
              "frozen_fixture_counts_match", "freeze_refusal_missing",
              "freeze_refusal_wrong", "kernel_emit_checks_ok",
              "kernel_compiles", "kernel_metadata_ok",
              "kernel_payload_roundtrip", "kernel_gate_roundtrip",
              "kernel_token_scan_zero", "kernel_gate_refusals",
              "token_scan_zero"):
        assert rec["checks"][k] is True, k
    assert rec["checks"]["synthetic_counts"] == {
        "n_images": 8, "n_patients": 5, "kept": 2, "removed": 2,
        "images_opened": 8}
    cli = T8.main(["--dry-run", "--out", str(tmp_path / "cli_check")])
    assert cli == 0


def _write_frozen_images(meta_text, images_dir):
    import csv as _csv
    import io as _io
    images_dir.mkdir(parents=True, exist_ok=True)
    blob = T8.png_header_bytes(640, 480)
    reader = _csv.reader(_io.StringIO(meta_text))
    header = next(reader)
    idx = header.index("img_id")
    n = 0
    for row in reader:
        if not row or all(not str(x).strip() for x in row):
            continue
        (images_dir / row[idx]).write_bytes(blob)
        n += 1
    return n


def test_finalize_missing_result_and_pass(tmp_path):
    out = tmp_path / "fix1-t8"
    out.mkdir()
    rec = T8.finalize(out, freeze_path=tmp_path / "NO.txt")
    assert rec["ok"] is False and rec["status"] == "WAITING_FOR_FREEZE"
    assert (out / "finalize.json").is_file()

    # Build a result matching the frozen synthetic totals and gate pins.
    proto, freeze, psha, fsha = _tmp_gate(tmp_path)
    meta_text = T8._frozen_synthetic_csv()
    meta_path = tmp_path / "metadata.csv"
    meta_path.write_text(meta_text, encoding="utf-8")
    images_dir = tmp_path / "images"
    n_img = _write_frozen_images(meta_text, images_dir)
    assert n_img == 2298
    gate = {"ok": True, "protocol_sha256": psha, "freeze_sha256": fsha,
            "freeze_recorded_sha256": [psha]}
    pulled = tmp_path / "pulled"
    res = T8.run_vm(pulled, "p0author/test-slug", 1,
                    metadata_override=str(meta_path),
                    images_dir=str(images_dir), gate=gate,
                    enforce_pins=False)
    assert res["status"] == "OK"
    assert res["verification"]["counts_match"] is True
    assert res["images_opened"] == 2298
    assert res["image_size_derivation_source"] == "image_headers"
    rec2 = T8.finalize(pulled.parent, freeze_path=freeze,
                       protocol_path=proto)
    assert rec2["ok"] is True and rec2["status"] == "PASS"
    failed = [k for k, v in rec2["checks"].items()
              if isinstance(v, bool) and not v]
    assert failed == []
    for k in ("all_tables_present", "fitzpatrick_mapped_nonzero",
              "fitzpatrick_raw_code_counts", "age_inconsistency_reported",
              "image_size_per_patient_present", "device_fields_stated",
              "manifest_present", "manifest_matches_files",
              "images_opened_matches_derivation", "images_decoded_zero"):
        assert rec2["checks"][k] is True, k


def test_finalize_fails_on_tampered_manifest_and_fitz_unknown(tmp_path):
    proto, freeze, psha, fsha = _tmp_gate(tmp_path)
    meta_text = T8._frozen_synthetic_csv()
    meta_path = tmp_path / "metadata.csv"
    meta_path.write_text(meta_text, encoding="utf-8")
    images_dir = tmp_path / "images"
    _write_frozen_images(meta_text, images_dir)
    gate = {"ok": True, "protocol_sha256": psha, "freeze_sha256": fsha,
            "freeze_recorded_sha256": [psha]}
    pulled = tmp_path / "pulled"
    res = T8.run_vm(pulled, "p0author/test-slug", 1,
                    metadata_override=str(meta_path),
                    images_dir=str(images_dir), gate=gate,
                    enforce_pins=False)
    assert res["status"] == "OK"
    # tamper manifest
    man_path = pulled / "p0r8_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["files"]["p0r8_result.json"]["sha256"] = "0" * 64
    man_path.write_text(json.dumps(man), encoding="utf-8")
    rec = T8.finalize(pulled.parent, freeze_path=freeze,
                      protocol_path=proto)
    assert rec["ok"] is False
    assert rec["checks"]["manifest_matches_files"] is False
    # restore manifest; remove raw_code_counts -> fails
    man["files"]["p0r8_result.json"]["sha256"] = hashlib.sha256(
        (pulled / "p0r8_result.json").read_bytes()).hexdigest()
    man_path.write_text(json.dumps(man), encoding="utf-8")
    res2 = json.loads((pulled / "p0r8_result.json").read_text(encoding="utf-8"))
    del res2["tables"]["fitzpatrick"]["raw_code_counts"]
    (pulled / "p0r8_result.json").write_text(
        json.dumps(res2, sort_keys=True), encoding="utf-8")
    man["files"]["p0r8_result.json"]["sha256"] = hashlib.sha256(
        (pulled / "p0r8_result.json").read_bytes()).hexdigest()
    man_path.write_text(json.dumps(man), encoding="utf-8")
    rec3 = T8.finalize(pulled.parent, freeze_path=freeze,
                       protocol_path=proto)
    assert rec3["ok"] is False
    assert rec3["checks"]["fitzpatrick_raw_code_counts"] is False


# --------------------------------------------------------------------------- #
# Token-shape scan (shape only; never opens token files)
# --------------------------------------------------------------------------- #
def test_token_scan_zero_on_own_files_and_catches_runtime_fake(tmp_path):
    own = [MEDCV / T8.MODULE_REL, HERE / "test_t8_negatives_desc.py"]
    scan_own = T8.token_shape_scan_paths(own)
    assert scan_own["credential_hits"] == 0
    assert scan_own["token_files_opened"] is False

    clean = tmp_path / "clean.txt"
    clean.write_text("no secrets here, just counts 2298\n", encoding="utf-8")
    assert T8.token_shape_scan_paths([clean])["credential_hits"] == 0

    fake = "hf" + "_" + ("A" * 24)
    dirty = tmp_path / "dirty.txt"
    dirty.write_text("value=" + fake + "\n", encoding="utf-8")
    scan = T8.token_shape_scan_paths([dirty])
    assert scan["credential_hits"] >= 1
    assert scan["hits"][0]["pattern"] == "hf_prefix"
    assert "A" * 24 not in json.dumps(scan)
