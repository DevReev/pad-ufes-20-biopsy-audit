"""Synthetic tests for p0-r1a common logic (no real data, no network, no torch)."""
import csv
import hashlib
import io
import json
import os
import sys
import zipfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r1a_common as rc  # noqa: E402


def _meta_csv(rows):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(rc.META_V2_COLUMNS)
    for r in rows:
        w.writerow([r["image_name"], r["patient_id"], r.get("lesion_id", "L"),
                    "male", "50", "torso", "x", "Benign", r["target"]])
    return buf.getvalue()


class LocalRF:
    def __init__(self, blob):
        self.blob = blob
        self.stats = {"requests": 0, "bytes": 0}

    def size(self):
        return len(self.blob)

    def read_range(self, a, b):
        self.stats["requests"] += 1
        self.stats["bytes"] += b - a
        return self.blob[a:b]


def test_parse_meta_v2_and_duplicates():
    text = _meta_csv([
        {"image_name": "SYN_0000001", "patient_id": "P1", "target": 1},
        {"image_name": "SYN_0000002", "patient_id": "P1", "target": 0},
    ])
    rows = rc.parse_meta_v2(text)
    assert [r["image_name"] for r in rows] == ["SYN_0000001", "SYN_0000002"]
    assert rows[0]["target"] == 1 and rows[1]["patient_id"] == "P1"
    dups = rc.parse_duplicates("image_name_1,image_name_2\nA1,A2\nA2,A3\n")
    assert dups == [("A1", "A2"), ("A2", "A3")]
    with pytest.raises(ValueError):
        rc.parse_duplicates("image_name_1,image_name_2\nA1,A1\n")


def test_sealed_exclusion_and_dup_collapse_label_blind():
    sealed_pid = "PAT_SECRET"
    sealed_hash = hashlib.sha256(sealed_pid.encode()).hexdigest()
    rows = [
        {"image_name": "SYN_0000001", "patient_id": sealed_pid, "lesion_id": "L0", "target": 1},
        {"image_name": "SYN_0000010", "patient_id": "P1", "lesion_id": "L1", "target": 1},
        {"image_name": "SYN_0000011", "patient_id": "P1", "lesion_id": "L1", "target": 1},
        {"image_name": "SYN_0000012", "patient_id": "P2", "lesion_id": "L2", "target": 0},
        {"image_name": "SYN_0000013", "patient_id": "P2", "lesion_id": "L2", "target": 0},
    ]
    pairs = [("SYN_0000010", "SYN_0000011"), ("SYN_0000011", "SYN_0000012")]
    plan = rc.build_plan(rows, pairs, {sealed_hash})
    st = plan["stats"]
    assert st["sealed_overlap_patients_excluded"] == 1
    assert st["sealed_overlap_images_excluded"] == 1
    assert st["sealed_patients_after_exclusion"] == 0
    assert st["duplicate_groups_collapsed"] == 1
    names = [r["image_name"] for r in plan["rows"]]
    assert names == sorted(names)
    assert len(names) == 2  # 4 non-sealed -> chain of 3 collapses to 1, plus untouched
    # kept member is the minimum sha256("p0-r1a-dup|"+name) of the group
    grp = ["SYN_0000010", "SYN_0000011", "SYN_0000012"]
    expected = min(grp, key=lambda n: hashlib.sha256(("p0-r1a-dup|" + n).encode()).hexdigest())
    assert expected in names and "SYN_0000013" in names
    # label-blind: flipping targets does not change the kept set
    rows2 = [dict(r, target=1 - r["target"]) for r in rows]
    plan2 = rc.build_plan(rows2, pairs, {sealed_hash})
    assert [r["image_name"] for r in plan2["rows"]] == names


def test_classify_groups_source_biopsy_gate_and_selfcheck():
    rows = []
    # positive patient: 1 pos biopsied + 1 neg biopsied
    rows += [{"image_name": "I1", "patient_id": "P1", "lesion_id": "L1", "target": 1},
             {"image_name": "I2", "patient_id": "P1", "lesion_id": "L2", "target": 0}]
    # retained negative patient: 1 biopsied neg, 1 non-biopsied neg
    rows += [{"image_name": "I3", "patient_id": "P2", "lesion_id": "L3", "target": 0},
             {"image_name": "I4", "patient_id": "P2", "lesion_id": "L4", "target": 0}]
    # removed negative patient: 2 non-biopsied negatives (missing confirm type)
    rows += [{"image_name": "I5", "patient_id": "P3", "lesion_id": "L5", "target": 0},
             {"image_name": "I6", "patient_id": "P3", "lesion_id": "L6", "target": 0}]
    arch = {
        "I1": {"isic_id": "I1", "diagnosis_confirm_type": "histopathology",
               "attribution": "A", "copyright_license": "CC-BY-NC", "patient_id": "AP1", "diagnosis_1": "Malignant"},
        "I2": {"isic_id": "I2", "diagnosis_confirm_type": "histopathology",
               "attribution": "A", "copyright_license": "CC-BY-NC", "patient_id": "AP1", "diagnosis_1": "Benign"},
        "I3": {"isic_id": "I3", "diagnosis_confirm_type": "histopathology",
               "attribution": "B", "copyright_license": "CC-BY-NC", "patient_id": "AP2", "diagnosis_1": "Benign"},
        "I4": {"isic_id": "I4", "diagnosis_confirm_type": "serial imaging",
               "attribution": "B", "copyright_license": "CC-BY", "patient_id": "AP2", "diagnosis_1": "Benign"},
        "I5": {"isic_id": "I5", "diagnosis_confirm_type": "",
               "attribution": "A", "copyright_license": "CC-0", "patient_id": "AP3", "diagnosis_1": "Indeterminate"},
        "I6": {"isic_id": "I6", "diagnosis_confirm_type": "expert consensus",
               "attribution": "", "copyright_license": "CC-0", "patient_id": "AP3", "diagnosis_1": "Benign"},
    }
    out = rc.classify_cohort(rows, arch)
    c = out["counts"]
    g = c["groups"]
    assert g["patients"] == {"positive": 1, "retained_negative": 1, "removed_negative": 1,
                             "negative_total": 2, "total": 3}
    # images.positive counts target=1 rows; retained/removed count all rows of those
    # patient groups; negative_total = rows with target=0; total = all rows
    assert g["images"] == {"positive": 1, "retained_negative": 2, "removed_negative": 2,
                           "negative_total": 5, "total": 6}
    assert g["by_group"]["positive"]["images"] == 2
    assert g["by_group"]["positive"]["biopsied_images"] == 2
    assert c["missing_fields"]["confirm_type_missing"] == 1
    assert c["missing_fields"]["attribution_missing"] == 1
    assert c["missing_fields"]["licence_missing"] == 0
    assert c["indeterminate"]["diagnosis_1_indeterminate_images"] == 1
    assert c["indeterminate"]["by_target"] == {"0": 1}
    # source by biopsy status
    sb = c["source_by_biopsy_status"]
    assert sb["A"]["biopsied_images"] == 2 and sb["A"]["non_biopsied_images"] == 1
    # gate fails on thresholds for this tiny synthetic set, but biopsy check holds
    assert c["feasibility_gate"]["every_positive_image_biopsied"] is True
    assert c["gate_pass"] is False
    # source most frequent per patient: P3 sources: image I5 'A', I6 missing -> A
    assert sb["(missing)"]["non_biopsied_images"] == 1
    chk = rc.verify_counts_from_rows(out["joined_rows"], c)
    assert chk["ok"] is True


def test_verify_counts_detects_mismatch():
    rows = [{"image_name": "I1", "patient_id": "P1", "lesion_id": "L1", "target": 1}]
    arch = {"I1": {"isic_id": "I1", "diagnosis_confirm_type": "histopathology",
                   "attribution": "A", "copyright_license": "CC-BY", "patient_id": "A1",
                   "diagnosis_1": "Malignant"}}
    out = rc.classify_cohort(rows, arch)
    c = json.loads(json.dumps(out["counts"]))
    c["groups"]["patients"]["positive"] = 99
    chk = rc.verify_counts_from_rows(out["joined_rows"], c)
    assert chk["ok"] is False and any(p["name"] == "patients.positive" for p in chk["problems"])


def test_sealed_manifest_validation():
    hs = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(rc.SEALED_COUNT)]
    obj = {"sealed_count": rc.SEALED_COUNT, "sealed_patient_sha256": hs}
    assert rc.load_sealed_set(obj) == set(hs)
    bad = dict(obj, sealed_count=rc.SEALED_COUNT - 1)
    with pytest.raises(ValueError):
        rc.load_sealed_set(bad)


def test_zip_reader_on_synthetic_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ISIC_2020_Training_JPEG/SYN_0000001.jpg", b"\xff\xd8hello" * 100)
        zf.writestr("ISIC_2020_Training_JPEG/SYN_0000002.jpg", b"\xff\xd8world" * 50)
    blob = buf.getvalue()
    rf = LocalRF(blob)
    info = rc.parse_central_directory(rf)
    idx = rc.image_entry_index(info["entries"])
    assert set(idx) == {"SYN_0000001", "SYN_0000002"}
    assert rc.fetch_member(rf, idx["SYN_0000002"]) == b"\xff\xd8world" * 50


def test_token_scan_shape_only(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("ok clean file\n")
    assert rc.scan_tokens([str(p)])["ok"] is True
    p2 = tmp_path / "y.txt"
    p2.write_text("token " + "hf_" + "abcdefghijklmnopqrstuvwx" + "\n")
    res = rc.scan_tokens([str(p2)])
    assert res["ok"] is False and any(h["pattern"] == "hf_prefix" for h in res["hits"])
