#!/usr/bin/env python3
"""Synthetic-fixture tests for p0-audit-t4 duplicates audit.

No real dataset, metadata table, image, feature or label file is used here.
All images and CSV rows are generated on the fly in a temporary directory.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_HERE = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location(
    "t4_duplicates", _HERE / "t4_duplicates.py")
t4 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(t4)

MIRROR_REF = "p0author/wed4-b3-pad20-mirror"
BANNED_RESULT_SUBSTRINGS = (
    "patient_id", "img_id", "img_key", "lesion_id", "PAT_",
)


# --------------------------------------------------------------------------- #
# Synthetic image / metadata helpers
# --------------------------------------------------------------------------- #
def make_pattern_image(seed: int = 0, size: int = 96) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    arr = (
        128.0
        + 45.0 * np.sin(xx / 7.0 + seed * 0.7)
        + 40.0 * np.cos(yy / 9.0 - seed * 0.4)
        + 60.0 * np.exp(-((xx - size * 0.35) ** 2 + (yy - size * 0.65) ** 2)
                        / (2 * (size * 0.18) ** 2))
        + 35.0 * np.exp(-((xx - size * 0.70) ** 2 + (yy - size * 0.30) ** 2)
                        / (2 * (size * 0.12) ** 2))
    )
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    g = np.clip(arr * 0.8 + 20.0, 0, 255).astype(np.uint8)
    b = arr[::-1].copy()
    rgb = np.stack([arr, g, b], axis=-1)
    return Image.fromarray(rgb)


def make_noise_image(seed: int = 123, size: int = 96) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def make_metadata_csv(rows) -> bytes:
    lines = ["patient_id,img_id,diagnostic,biopsed"]
    for pid, img in rows:
        lines.append("%s,%s,ACK,TRUE" % (pid, img))
    return ("\n".join(lines) + "\n").encode("utf-8")


def write_tree(root: Path, rows, images):
    """Write a synthetic mirror tree: metadata.csv + images/ files."""
    (root / "images").mkdir(parents=True, exist_ok=True)
    raw_meta = make_metadata_csv(rows)
    (root / "metadata.csv").write_bytes(raw_meta)
    paths = []
    for name, pil_img in images:
        p = root / "images" / name
        if name.lower().endswith(".jpg"):
            pil_img.convert("RGB").save(p, format="JPEG", quality=75)
        else:
            pil_img.save(p, format="PNG")
        paths.append(p)
    return raw_meta, sorted(str(p) for p in paths)


# --------------------------------------------------------------------------- #
# Threshold constants fixed before any image read
# --------------------------------------------------------------------------- #
def test_threshold_constants_module_level_and_fixed():
    assert t4.BANNER == "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
    assert t4.STAMP.startswith("RESEARCH ONLY")
    assert t4.PHASH_RESIZE == 32
    assert t4.PHASH_BLOCK == 8
    assert t4.PHASH_N_COEFF == 63
    assert t4.PHASH_HAMMING_MAX == 8
    assert t4.EXPECTED_N_IMAGES == 2298
    assert t4.N_OUTER_FOLDS == 5
    assert t4.MAX_WORKERS == 4
    assert abs(t4.WALL_CAP_S - 0.06 * 3600.0) < 1e-9
    assert "median" in t4.PHASH_ALGORITHM
    assert "Hamming distance" in t4.PHASH_ALGORITHM
    assert t4.PHASH_ALGORITHM.index("\u2264 8") > 0
    # constants are defined at module level before any image-reading function
    src = (_HERE / "t4_duplicates.py").read_text(encoding="utf-8")
    for marker in ("PHASH_HAMMING_MAX = 8", "PHASH_RESIZE = 32",
                   "PHASH_BLOCK = 8", "PHASH_N_COEFF = 63"):
        assert marker in src
    assert src.index("PHASH_HAMMING_MAX = 8") < src.index("def compute_phash_pil")
    assert src.index("PHASH_HAMMING_MAX = 8") < src.index("def run_audit")


def test_no_forbidden_imports_in_t4_module():
    src = (_HERE / "t4_duplicates.py").read_text(encoding="utf-8")
    for banned in ("cx10_b3_pooling", "cx11_biopsy_arms", "b3_eval"):
        assert banned not in src


# --------------------------------------------------------------------------- #
# pHash semantics
# --------------------------------------------------------------------------- #
def test_phash_identical_image_equal_and_in_range():
    img = make_pattern_image(0)
    h1 = t4.compute_phash_pil(img)
    h2 = t4.compute_phash_pil(img.copy())
    assert h1 == h2
    assert 0 <= h1 < (1 << 63)


def test_phash_hamming_popcount_correct():
    vals = [0, 1, 0xFF, 0xFFFF, (1 << 40) - 1, (1 << 63) - 1]
    arr = np.asarray(vals, dtype=np.uint64)
    pc = t4.popcount_u64(arr)
    assert [int(x) for x in pc] == [0, 1, 8, 16, 40, 63]
    assert t4.hamming64(0, 0xFF) == 8
    assert t4.hamming64(0xFF, 0xFFFF) == 8
    assert t4.hamming64(0, 0xFFFF) == 16


def test_near_pair_graph_connected_components_transitive():
    phashes = [0, 0xFF, 0xFFFF, ((1 << 10) - 1) << 20]
    pairs = t4.near_pairs(phashes, t4.PHASH_HAMMING_MAX)
    assert {(i, j, d) for i, j, d in pairs} == {(0, 1, 8), (1, 2, 8)}
    groups = t4.connected_groups(len(phashes), pairs)
    assert groups == [[0, 1, 2]]


# --------------------------------------------------------------------------- #
# Exact duplicates: identical synthetic bytes
# --------------------------------------------------------------------------- #
def test_identical_synthetic_bytes_form_exact_group(tmp_path):
    img = make_pattern_image(3)
    base = tmp_path / "img_a.png"
    img.save(base, format="PNG")
    same = tmp_path / "img_b.png"
    same.write_bytes(base.read_bytes())
    other = tmp_path / "img_c.png"
    make_pattern_image(9).save(other, format="PNG")
    hashed = t4.hash_images([str(base), str(same), str(other)], workers=2)
    shas = [h[0] for h in hashed]
    phashes = [h[1] for h in hashed]
    assert shas[0] == shas[1] != shas[2]
    items = [{"patient": "SAME", "fold": 1},
             {"patient": "SAME", "fold": 1},
             {"patient": "OTHER", "fold": 2}]
    exact, near, _ed, _pd = t4.summarize_duplicates(items, shas, phashes)
    assert exact["n_groups"] == 1
    assert exact["n_images_in_groups"] == 2
    assert exact["n_pairs"] == 1
    assert exact["group_size_distribution"] == {"2": 1}
    assert exact["n_groups_crossing_patients"] == 0
    assert exact["n_groups_crossing_outer_folds"] == 0
    assert near["n_groups"] >= 1

    items2 = [{"patient": "P1", "fold": 1},
              {"patient": "P2", "fold": 2},
              {"patient": "OTHER", "fold": 2}]
    exact2, _near2, _ed2, _pd2 = t4.summarize_duplicates(items2, shas, phashes)
    assert exact2["n_groups_crossing_patients"] == 1
    assert exact2["n_images_in_cross_patient_groups"] == 2
    assert exact2["n_groups_crossing_outer_folds"] == 1
    assert exact2["n_images_in_cross_fold_groups"] == 2


# --------------------------------------------------------------------------- #
# Near duplicates: resized + JPEG-recompressed pair vs distant pair
# --------------------------------------------------------------------------- #
def test_resized_jpeg_recompressed_pair_is_near(tmp_path):
    base = make_pattern_image(0, size=96)
    p_orig = tmp_path / "orig.png"
    base.save(p_orig, format="PNG")
    resized = base.resize((128, 128), t4._BILINEAR)
    p_jpeg = tmp_path / "recomp.jpg"
    resized.save(p_jpeg, format="JPEG", quality=60)
    hashed = t4.hash_images([str(p_orig), str(p_jpeg)], workers=1)
    sha_a, ph_a = hashed[0]
    sha_b, ph_b = hashed[1]
    assert sha_a != sha_b
    dist = t4.hamming64(ph_a, ph_b)
    assert dist <= t4.PHASH_HAMMING_MAX
    items = [{"patient": "PX", "fold": 0}, {"patient": "PY", "fold": 3}]
    exact, near, _ed, _pd = t4.summarize_duplicates(
        items, [sha_a, sha_b], [ph_a, ph_b])
    assert exact["n_groups"] == 0
    assert near["n_groups"] == 1
    assert near["n_images_in_groups"] == 2
    assert near["n_pairs"] == 1
    assert near["n_groups_crossing_patients"] == 1
    assert near["n_groups_crossing_outer_folds"] == 1
    assert near["n_same_patient_near_pairs"] == 0
    assert near["n_cross_patient_near_pairs"] == 1
    assert near["n_same_fold_near_pairs"] == 0
    assert near["n_cross_fold_near_pairs"] == 1


def test_distant_pair_not_grouped(tmp_path):
    p1 = tmp_path / "a.png"
    p2 = tmp_path / "b.png"
    make_pattern_image(0, size=96).save(p1, format="PNG")
    make_noise_image(777, size=96).save(p2, format="PNG")
    hashed = t4.hash_images([str(p1), str(p2)], workers=1)
    dist = t4.hamming64(hashed[0][1], hashed[1][1])
    assert dist > t4.PHASH_HAMMING_MAX
    items = [{"patient": "P1", "fold": 0}, {"patient": "P2", "fold": 1}]
    exact, near, _ed, _pd = t4.summarize_duplicates(
        items, [hashed[0][0], hashed[1][0]], [hashed[0][1], hashed[1][1]])
    assert exact["n_groups"] == 0
    assert near["n_groups"] == 0
    assert near["n_pairs"] == 0


def test_same_patient_same_fold_near_pairs_counted_separately():
    items = [{"patient": "A", "fold": 0}, {"patient": "A", "fold": 0},
             {"patient": "A", "fold": 0}, {"patient": "B", "fold": 0}]
    # indices 0,1,2 all same pHash (same patient, same fold); 3 distinct patient
    phashes = [0, 0, 0, 0]
    shas = ["x0", "x1", "x2", "x3"]
    exact, near, _ed, _pd = t4.summarize_duplicates(items, shas, phashes)
    assert exact["n_groups"] == 0
    # 6 near pairs total: (0,1),(0,2),(1,2) same patient; 3 more cross patient
    assert near["n_pairs"] == 6
    assert near["n_within_group_pairs"] == 6
    assert near["n_same_patient_near_pairs"] == 3
    assert near["n_cross_patient_near_pairs"] == 3
    assert near["n_same_fold_near_pairs"] == 6
    assert near["n_cross_fold_near_pairs"] == 0
    assert near["n_groups"] == 1
    assert near["n_groups_crossing_patients"] == 1
    assert near["n_groups_crossing_outer_folds"] == 0
    assert near["n_groups_same_fold"] == 1
    assert near["group_size_distribution"] == {"4": 1}


# --------------------------------------------------------------------------- #
# Group statistics with mixed crossings
# --------------------------------------------------------------------------- #
def test_group_stats_crossings_and_digests():
    items = [
        {"patient": "A", "fold": 0},
        {"patient": "A", "fold": 0},
        {"patient": "B", "fold": 0},
        {"patient": "C", "fold": 1},
    ]
    shas = ["s0", "s0", "s1", "s2"]
    phashes = [0, 0, 0x3, ((1 << 10) - 1) << 20]
    exact, near, edigest, pdigest = t4.summarize_duplicates(items, shas, phashes)
    assert exact["n_groups"] == 1
    assert exact["n_images_in_groups"] == 2
    assert exact["n_pairs"] == 1
    assert exact["n_pairs_same_patient"] == 1
    assert exact["n_pairs_cross_patient"] == 0
    assert exact["n_pairs_same_fold"] == 1
    assert exact["n_pairs_cross_fold"] == 0
    assert exact["n_groups_same_patient"] == 1
    assert exact["n_groups_same_fold"] == 1

    # near pairs: (0,1) d0, (0,2) d2, (1,2) d2 -> one group of 3; idx3 far
    assert near["n_pairs"] == 3
    assert near["n_within_group_pairs"] == 3
    assert near["n_groups"] == 1
    assert near["n_images_in_groups"] == 3
    assert near["group_size_distribution"] == {"3": 1}
    assert near["n_groups_crossing_patients"] == 1
    assert near["n_images_in_cross_patient_groups"] == 3
    assert near["n_groups_crossing_outer_folds"] == 0
    assert near["n_groups_same_fold"] == 1
    assert near["n_images_in_same_fold_groups"] == 3
    assert near["n_same_patient_near_pairs"] == 1
    assert near["n_cross_patient_near_pairs"] == 2
    assert near["n_same_fold_near_pairs"] == 3
    assert near["n_cross_fold_near_pairs"] == 0
    assert near["pair_hamming_distribution"] == {
        "0": 1, "1": 0, "2": 2, "3": 0, "4": 0,
        "5": 0, "6": 0, "7": 0, "8": 0,
    }

    want_ed = hashlib.sha256(b"s0\ns0\ns1\ns2\n").hexdigest()
    assert edigest == want_ed
    want_pd = hashlib.sha256(
        "".join("%016x\n" % v for v in sorted(phashes)).encode("utf-8")
    ).hexdigest()
    assert pdigest == want_pd


# --------------------------------------------------------------------------- #
# Fold rule, normalisation, join fail-closed
# --------------------------------------------------------------------------- #
def test_fold_rule_exact_formula():
    for key in ("P_0001", "137", "abc-def"):
        want = int(hashlib.sha256(("b3-fold|" + key).encode()).hexdigest(), 16) % 5
        assert t4.fold_of_patient(key) == want
        assert 0 <= want < 5


def test_norm_img_key_and_join_fail_closed():
    assert t4.norm_img_key("Dir/PAT_0001.png") == "pat_0001"
    assert t4.norm_img_key(" A.JPEG ") == "a"
    assert t4.norm_img_key("b.Jpg") == "b"
    mapping = {"a": "P1", "b": "P2"}

    counts, patients = t4.join_images_to_metadata(
        mapping, ["/m/images/A.PNG", "/m/images/b.jpg"])
    assert counts["n_images"] == 2
    assert counts["n_images_unjoined"] == 0
    assert counts["n_metadata_without_image"] == 0
    assert counts["n_duplicate_image_keys"] == 0
    assert patients == ["P1", "P2"]

    with pytest.raises(t4.AuditError) as ei:
        t4.join_images_to_metadata(
            mapping, ["/m/images/A.PNG", "/m/images/b.jpg", "/m/images/c.png"])
    assert ei.value.code == "join_fail_closed"
    assert ei.value.detail["n_images_unjoined"] == 1

    with pytest.raises(t4.AuditError) as ei:
        t4.join_images_to_metadata(mapping, ["/m/images/A.PNG"])
    assert ei.value.code == "join_fail_closed"
    assert ei.value.detail["n_metadata_without_image"] == 1

    with pytest.raises(t4.AuditError) as ei:
        t4.join_images_to_metadata(
            mapping, ["/m/images/A.PNG", "/m/images/a.jpg"])
    assert ei.value.code == "join_fail_closed"
    assert ei.value.detail["n_duplicate_image_keys"] == 1


def test_parse_metadata_pin_and_duplicate_reject():
    raw = make_metadata_csv([("P1", "IMG_A"), ("P2", "IMG_B")])
    parsed = t4.parse_metadata_csv(
        raw, expected_bytes=len(raw),
        expected_sha256=hashlib.sha256(raw).hexdigest())
    assert parsed["mapping"] == {"img_a": "P1", "img_b": "P2"}
    assert parsed["n_rows"] == 2

    # default pinned anchors must reject a synthetic metadata file
    with pytest.raises(t4.AuditError) as ei:
        t4.parse_metadata_csv(raw)
    assert ei.value.code in ("metadata_bytes_mismatch", "metadata_sha256_mismatch")

    # tampered bytes rejected
    with pytest.raises(t4.AuditError) as ei:
        t4.parse_metadata_csv(raw + b" ", expected_bytes=len(raw) + 1,
                              expected_sha256=hashlib.sha256(raw).hexdigest())
    assert ei.value.code == "metadata_sha256_mismatch"

    dup = make_metadata_csv([("P1", "IMG_A"), ("P2", "img_a.png")])
    with pytest.raises(t4.AuditError) as ei:
        t4.parse_metadata_csv(dup, expected_bytes=len(dup),
                              expected_sha256=hashlib.sha256(dup).hexdigest())
    assert ei.value.code == "metadata_duplicate_image_key"


# --------------------------------------------------------------------------- #
# End-to-end synthetic run
# --------------------------------------------------------------------------- #
def test_run_audit_end_to_end_synthetic(tmp_path):
    img0 = make_pattern_image(5, size=64)
    img1 = img0.resize((80, 80), t4._BILINEAR)
    rows = [("SYN_P1", "SYN_A"), ("SYN_P2", "SYN_B")]
    raw_meta, paths = write_tree(
        tmp_path / "mirror", rows, [("SYN_A.png", img0), ("SYN_B.jpg", img1)])
    result = t4.run_audit(
        str(tmp_path / "mirror"),
        kernel_slug="synthetic-slug", workers=2, expected_n_images=2,
        metadata_bytes=len(raw_meta),
        metadata_sha256=hashlib.sha256(raw_meta).hexdigest(),
        wall_cap_s=300.0)
    required = {
        "banner", "stamp", "task", "n_images", "n_images_unjoined",
        "phash_algorithm", "phash_hamming_max", "exact", "near",
        "exact_duplicate_image_digest", "phash_image_digest",
        "elapsed_s", "wall_cap_s", "wall_over_cap",
        "kernel_slug", "kernel_version",
    }
    assert required.issubset(result.keys())
    assert result["banner"] == t4.BANNER
    assert result["n_images"] == 2
    assert result["n_images_unjoined"] == 0
    assert result["phash_hamming_max"] == 8
    assert "median" in result["phash_algorithm"]
    for block in ("exact", "near"):
        for key in ("n_groups", "n_images_in_groups",
                    "group_size_distribution", "n_pairs",
                    "n_groups_crossing_patients",
                    "n_images_in_cross_patient_groups",
                    "n_groups_crossing_outer_folds",
                    "n_images_in_cross_fold_groups",
                    "n_groups_same_patient", "n_groups_same_fold"):
            assert key in result[block]
    assert result["near"]["n_same_patient_near_pairs"] >= 0
    assert result["near"]["n_same_fold_near_pairs"] >= 0
    for k in ("exact_duplicate_image_digest", "phash_image_digest"):
        assert len(result[k]) == 64
        int(result[k], 16)
    assert t4.aggregate_only_problems(result) == []
    assert result["aggregate_only_assertion"] == "passed"
    assert result["elapsed_s"] >= 0.0
    assert isinstance(result["wall_over_cap"], bool)
    js = json.dumps(result, sort_keys=True)
    for bad in BANNED_RESULT_SUBSTRINGS:
        assert bad not in js
    assert "SYN_P1" not in js and "SYN_A" not in js


def test_run_audit_fails_closed_on_count_and_join(tmp_path):
    img = make_pattern_image(2, size=48)
    # duplicate normalised image keys -> join_fail_closed
    rows = [("SYN_P1", "SYN_A")]
    raw_meta, paths = write_tree(
        tmp_path / "m2", rows,
        [("SYN_A.png", img), ("SYN_A.jpg", make_noise_image(1, size=48))])
    with pytest.raises(t4.AuditError) as ei:
        t4.run_audit(
            str(tmp_path / "m2"), kernel_slug="s", workers=1,
            expected_n_images=2, metadata_bytes=len(raw_meta),
            metadata_sha256=hashlib.sha256(raw_meta).hexdigest())
    assert ei.value.code == "join_fail_closed"

    # wrong expected count -> n_images_mismatch
    rows3 = [("SYN_P1", "SYN_A")]
    raw_meta3, _ = write_tree(tmp_path / "m3", rows3, [("SYN_A.png", img)])
    with pytest.raises(t4.AuditError) as ei:
        t4.run_audit(
            str(tmp_path / "m3"), kernel_slug="s", workers=1,
            expected_n_images=2298, metadata_bytes=len(raw_meta3),
            metadata_sha256=hashlib.sha256(raw_meta3).hexdigest())
    assert ei.value.code == "n_images_mismatch"


# --------------------------------------------------------------------------- #
# Kernel emission, finalize, token scan
# --------------------------------------------------------------------------- #
def test_emit_kernel_metadata_and_source(tmp_path):
    info = t4.emit_kernel(tmp_path / "kernel", slug="test-t4-slug")
    main_src = (tmp_path / "kernel" / "main.py").read_text(encoding="utf-8")
    compile(main_src, "main.py", "exec")
    assert "KERNEL_SLUG = 'test-t4-slug'" in main_src
    assert "\nKERNEL_SLUG = None\n" not in main_src
    assert "PHASH_HAMMING_MAX = 8" in main_src
    meta = json.loads((tmp_path / "kernel" / "kernel-metadata.json").read_text())
    assert meta["id"] == "p0author/test-t4-slug"
    assert meta["title"] == "test-t4-slug"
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
    assert "compiles" not in info or info["compile_ok"] is True


def test_finalize_fills_slug_and_version(tmp_path):
    pulled = {"banner": t4.BANNER, "task": t4.TASK_ID,
              "kernel_slug": "test-t4-slug", "kernel_version": None}
    out = t4.finalize_result(pulled, kernel_slug="test-t4-slug",
                             kernel_version=7)
    assert out["kernel_version"] == 7
    assert out["kernel_slug"] == "test-t4-slug"
    assert pulled["kernel_version"] is None


def test_token_scan_shape_only():
    fake_hf = "hf_" + ("A" * 20)
    scan = t4.token_shape_scan_texts({
        "clean.py": "print('hello')\n",
        "leak.txt": "x = '%s'\n" % fake_hf,
        "cmd.md": 'KAGGLE_API_TOKEN="$(cat ../kaggle.token)" kaggle kernels status x\n',
    })
    assert scan["files_scanned"] == 3
    assert scan["credential_hits"] == 1
    assert scan["hits"][0]["pattern"] == "hf_prefix"
    assert scan["token_files_opened"] is False
    clean = t4.token_shape_scan_texts({"only.py": "value = 123\n"})
    assert clean["credential_hits"] == 0
