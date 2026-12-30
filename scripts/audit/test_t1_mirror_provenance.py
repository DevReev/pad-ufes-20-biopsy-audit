"""Synthetic-fixture tests for p0-audit-t1 mirror provenance (no real data)."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import t1_mirror_provenance as m  # noqa: E402


def _make_inner_zip(data: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, blob in data.items():
            zf.writestr(name, blob, compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def _make_sides(tmp_path: Path, data=None, meta=b"patient_id,img_id\nP1,a\n"):
    data = data or {"a.png": b"AAA-synthetic-png-bytes",
                    "b.jpg": b"BBB-synthetic-jpg-bytes"}
    inner = _make_inner_zip(data)
    outer_path = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("metadata.csv", meta, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("images/imgs_part_1.zip", inner,
                    compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("images/imgs_part_2.zip",
                    _make_inner_zip({"c.jpeg": b"CCC-jpeg"}),
                    compress_type=zipfile.ZIP_DEFLATED)
    mount = (tmp_path / "kaggle" / "input" / "datasets" / "p0author"
             / "wed4-b3-pad20-mirror" / "pad-ufes-20")
    (mount / "images").mkdir(parents=True, exist_ok=True)
    (mount / "metadata.csv").write_bytes(meta)
    for name, blob in data.items():
        (mount / "images" / name).write_bytes(blob)
    (mount / "images" / "c.jpeg").write_bytes(b"CCC-jpeg")
    (mount / "notes.txt").write_text("not an image", encoding="utf-8")
    return outer_path.read_bytes(), meta, tmp_path / "kaggle" / "input"


# --------------------------------------------------------------------------- #
# Discovery / hashing / digest
# --------------------------------------------------------------------------- #

def test_locate_mirror_discovers_nested_tree(tmp_path):
    _, _, search_root = _make_sides(tmp_path)
    meta_path, base, images = m.locate_mirror(search_root)
    assert meta_path.name == "metadata.csv"
    assert base.name == "pad-ufes-20"
    assert sorted(p.name for p in images) == ["a.png", "b.jpg", "c.jpeg"]


def test_locate_mirror_missing(tmp_path):
    with pytest.raises(m.ProvenanceError) as exc:
        m.locate_mirror(tmp_path)
    assert "mirror" in str(exc.value)


def test_locate_mirror_prefers_pad20_when_ambiguous(tmp_path):
    root = tmp_path / "input"
    other = root / "other" / "metadata.csv"
    other.parent.mkdir(parents=True)
    other.write_text("x", encoding="utf-8")
    pad = root / "wed4-b3-pad20-mirror" / "metadata.csv"
    pad.parent.mkdir(parents=True)
    pad.write_text("y", encoding="utf-8")
    meta_path, _base, _images = m.locate_mirror(root)
    assert meta_path == pad


def test_inventory_digest_is_order_independent():
    a = [{"name": "a.png", "size": 3, "sha256": "aa"},
         {"name": "b.png", "size": 4, "sha256": "bb"}]
    b = list(reversed(a))
    assert m.inventory_digest(a) == m.inventory_digest(b)
    c = [{"name": "a.png", "size": 3, "sha256": "cc"},
         {"name": "b.png", "size": 4, "sha256": "bb"}]
    assert m.inventory_digest(a) != m.inventory_digest(c)


def test_compare_identical_synthetic_nested_zip_tree(tmp_path):
    outer, _meta, search_root = _make_sides(tmp_path)
    assert outer.startswith(b"PK\x03\x04")
    temp = tmp_path / "temp"
    temp.mkdir()
    official = m.enumerate_zip_tree_images(tmp_path / "outer.zip", temp, None)
    meta_path, _base, images = m.locate_mirror(search_root)
    mirror = m.hash_mirror_images(images, None)
    cmp = m.compare_inventories(official["entries"], mirror)
    assert cmp["n_images_official"] == 3
    assert cmp["n_images_mirror"] == 3
    assert cmp["n_names_matched"] == 3
    assert cmp["n_missing_from_mirror"] == 0
    assert cmp["n_extra_in_mirror"] == 0
    assert cmp["names_identical"] is True
    assert cmp["n_size_mismatches"] == 0
    assert cmp["sizes_identical"] is True
    assert cmp["n_sha256_mismatches"] == 0
    assert cmp["sha256_identical"] is True
    assert cmp["official_image_list_digest"] == cmp["mirror_image_list_digest"]
    assert m.sha256_bytes(official["metadata_raw"]) == m.sha256_bytes(meta_path.read_bytes())


# --------------------------------------------------------------------------- #
# Tamper / difference categories
# --------------------------------------------------------------------------- #

def _official_and_mirror(tmp_path):
    outer, _meta, search_root = _make_sides(tmp_path)
    temp = tmp_path / "temp"
    temp.mkdir(exist_ok=True)
    official = m.enumerate_zip_tree_images(tmp_path / "outer.zip", temp, None)["entries"]
    _mp, _base, images = m.locate_mirror(search_root)
    mirror = m.hash_mirror_images(images, None)
    mount = (tmp_path / "kaggle" / "input" / "datasets" / "p0author"
             / "wed4-b3-pad20-mirror" / "pad-ufes-20")
    return official, mirror, mount


def test_compare_detects_sha256_tamper(tmp_path):
    official, mirror, mount = _official_and_mirror(tmp_path)
    (mount / "images" / "a.png").write_bytes(b"AAA-synthetic-png-byteZ")  # same size
    _mp, _base, images = m.locate_mirror(tmp_path / "kaggle" / "input")
    mirror = m.hash_mirror_images(images, None)
    cmp = m.compare_inventories(official, mirror)
    assert cmp["names_identical"] is True
    assert cmp["sizes_identical"] is True
    assert cmp["n_size_mismatches"] == 0
    assert cmp["n_sha256_mismatches"] == 1
    assert cmp["sha256_identical"] is False
    assert cmp["difference_categories"]["sha256_mismatched_names"] == 1


def test_compare_detects_size_mismatch(tmp_path):
    official, mirror, mount = _official_and_mirror(tmp_path)
    (mount / "images" / "a.png").write_bytes(b"AAA-synthetic-png-bytes-EXTRA")
    _mp, _base, images = m.locate_mirror(tmp_path / "kaggle" / "input")
    mirror = m.hash_mirror_images(images, None)
    cmp = m.compare_inventories(official, mirror)
    assert cmp["n_size_mismatches"] == 1
    assert cmp["sizes_identical"] is False
    assert cmp["n_sha256_mismatches"] == 1
    assert cmp["sha256_identical"] is False


def test_compare_detects_missing_and_extra(tmp_path):
    official, mirror, mount = _official_and_mirror(tmp_path)
    (mount / "images" / "a.png").unlink()
    (mount / "images" / "extra.png").write_bytes(b"extra")
    _mp, _base, images = m.locate_mirror(tmp_path / "kaggle" / "input")
    mirror = m.hash_mirror_images(images, None)
    cmp = m.compare_inventories(official, mirror)
    assert cmp["n_missing_from_mirror"] == 1
    assert cmp["n_extra_in_mirror"] == 1
    assert cmp["names_identical"] is False
    assert cmp["sizes_identical"] is False
    assert cmp["sha256_identical"] is False
    assert cmp["n_names_matched"] == 2


def test_compare_detects_duplicate_basenames():
    official = [{"name": "a.png", "size": 3, "sha256": "aa"}]
    mirror = [{"name": "a.png", "size": 3, "sha256": "aa"},
              {"name": "a.png", "size": 3, "sha256": "aa"}]
    cmp = m.compare_inventories(official, mirror)
    assert cmp["names_identical"] is False
    assert cmp["n_extra_in_mirror"] == 1
    assert cmp["difference_categories"]["duplicate_basenames_mirror"] == 1


def test_no_names_in_compare_output():
    official = [{"name": "SENTINEL_IMAGE_XYZ.png", "size": 1, "sha256": "a" * 64},
                {"name": "OTHER_SENTINEL.png", "size": 2, "sha256": "b" * 64}]
    mirror = [{"name": "SENTINEL_IMAGE_XYZ.png", "size": 9, "sha256": "c" * 64}]
    cmp = m.compare_inventories(official, mirror)
    dumped = json.dumps(cmp)
    assert "SENTINEL_IMAGE_XYZ" not in dumped
    assert "OTHER_SENTINEL" not in dumped


# --------------------------------------------------------------------------- #
# ZIP helper tests
# --------------------------------------------------------------------------- #

def test_zip_central_directory_and_member_decompress(tmp_path):
    outer, _meta, _root = _make_sides(tmp_path)
    p = tmp_path / "outer.zip"
    eo = m.locate_eocd(outer[-m.ZIP_TAIL_BYTES:])
    assert eo["zip64"] is False
    cd = outer[eo["cd_offset"]:eo["cd_offset"] + eo["cd_size"]]
    entries = m.parse_central_directory(cd)
    assert len(entries) == 3
    names = {e["name"] for e in entries}
    assert "metadata.csv" in names
    meta_entry = [e for e in entries if e["name"] == "metadata.csv"][0]
    assert meta_entry["uncomp_size"] == 23
    lho = meta_entry["local_header_offset"]
    lh = m.parse_local_header(outer[lho:lho + 30])
    start = lho + lh["data_offset"]
    comp = outer[start:start + meta_entry["comp_size"]]
    raw = m.decompress_zip_member(comp, meta_entry["method"],
                                  meta_entry["comp_size"],
                                  meta_entry["uncomp_size"],
                                  meta_entry["crc32"])
    assert raw == b"patient_id,img_id\nP1,a\n"


def test_decompress_zip_member_crc_mismatch_refused(tmp_path):
    outer, _meta, _root = _make_sides(tmp_path)
    eo = m.locate_eocd(outer[-m.ZIP_TAIL_BYTES:])
    cd = outer[eo["cd_offset"]:eo["cd_offset"] + eo["cd_size"]]
    entries = m.parse_central_directory(cd)
    meta_entry = [e for e in entries if e["name"] == "metadata.csv"][0]
    lho = meta_entry["local_header_offset"]
    lh = m.parse_local_header(outer[lho:lho + 30])
    start = lho + lh["data_offset"]
    comp = outer[start:start + meta_entry["comp_size"]]
    with pytest.raises(m.ProvenanceError) as exc:
        m.decompress_zip_member(comp, meta_entry["method"],
                                meta_entry["comp_size"],
                                meta_entry["uncomp_size"],
                                meta_entry["crc32"] ^ 0xFFFFFFFF)
    assert str(exc.value) == "zip_member_crc32_mismatch"


# --------------------------------------------------------------------------- #
# End-to-end run_provenance with monkeypatched HTTP (synthetic only)
# --------------------------------------------------------------------------- #

def _wire_network(monkeypatch, outer: bytes, *, slow_probe=False,
                  download_raises=None):
    api = json.dumps({"size": len(outer),
                      "sha256_hash": hashlib.sha256(outer).hexdigest(),
                      "status": "FINISH"}).encode("utf-8")

    def fake_get(url, timeout=60.0, retries=2):
        return 200, api

    def fake_range(url, start, end, timeout=120.0, retries=2):
        return outer[start:end + 1]

    def fake_probe(url, total_size, probe_bytes=m.PROBE_BYTES):
        if slow_probe:
            return {"probe_bytes": 8, "probe_s": 4.0, "mb_per_s": 1e-6,
                    "magic_ok": True}
        return {"probe_bytes": 8, "probe_s": 0.001, "mb_per_s": 100000.0,
                "magic_ok": True}

    def fake_download(url, total_size, dest, deadline, reserve_s=45.0):
        if download_raises is not None:
            raise download_raises
        Path(dest).write_bytes(outer)
        return len(outer), hashlib.sha256(outer).hexdigest()

    monkeypatch.setattr(m, "http_get", fake_get)
    monkeypatch.setattr(m, "http_range", fake_range)
    monkeypatch.setattr(m, "probe_throughput", fake_probe)
    monkeypatch.setattr(m, "download_archive", fake_download)


def _run(tmp_path, search_root):
    out_dir = tmp_path / "out"
    temp_dir = tmp_path / "temp"
    return m.run_provenance(search_root=str(search_root), temp_dir=str(temp_dir),
                            out_dir=str(out_dir), wall_cap_s=468.0,
                            kernel_slug="synthetic-slug", kernel_version=7)


def test_run_provenance_full_path_synthetic(tmp_path, monkeypatch):
    outer, meta, search_root = _make_sides(tmp_path)
    _wire_network(monkeypatch, outer)
    res = _run(tmp_path, search_root)
    out_file = tmp_path / "out" / "p0t1_result.json"
    assert out_file.is_file()
    disk = json.loads(out_file.read_text(encoding="utf-8"))
    assert disk["banner"] == m.BANNER
    assert disk["kernel_slug"] == "synthetic-slug"
    assert disk["kernel_version"] == 7
    assert disk["official_download_possible"] is True
    assert disk["official_archive_bytes"] == len(outer)
    assert disk["official_archive_sha256_matches_api"] is True
    assert disk["metadata_csv_sha256_official"] == m.sha256_bytes(meta)
    assert disk["metadata_csv_sha256_mirror"] == m.sha256_bytes(meta)
    assert disk["metadata_csv_identical"] is True
    assert disk["n_images_official"] == 3
    assert disk["n_images_mirror"] == 3
    assert disk["n_names_matched"] == 3
    assert disk["n_missing_from_mirror"] == 0
    assert disk["n_extra_in_mirror"] == 0
    assert disk["names_identical"] is True
    assert disk["n_size_mismatches"] == 0
    assert disk["sizes_identical"] is True
    assert disk["n_sha256_mismatches"] == 0
    assert disk["sha256_identical"] is True
    assert disk["identical"] is True
    assert disk["wall_over_cap"] is False
    assert disk["fallback"] is None
    # no image names anywhere in the result
    dumped = json.dumps(disk)
    for nm in ("a.png", "b.jpg", "c.jpeg"):
        assert nm not in dumped
    # temp files deleted; nothing extracted sits in out/
    assert not (tmp_path / "temp" / "p0t1_official.zip").exists()
    assert not (tmp_path / "temp" / "p0t1_inner").exists()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "p0t1_result.json"]


def test_run_provenance_fallback_slow_projection(tmp_path, monkeypatch):
    outer, meta, search_root = _make_sides(tmp_path)
    _wire_network(monkeypatch, outer, slow_probe=True)
    res = _run(tmp_path, search_root)
    assert res["official_download_possible"] is False
    assert res["identical"] is False
    assert res["metadata_csv_identical"] is True
    assert res["fallback"]["used"] is True
    assert res["fallback"]["reason"] == "measured_projection_exceeds_wall_cap"
    assert res["fallback"]["image_sha256_compared"] is False
    assert res["fallback"]["metadata_member_crc32_matches_mirror"] is True
    assert res["n_images_mirror"] == 3
    assert res["mirror_image_list_digest"] is None
    assert res["n_sha256_mismatches"] is None
    assert res["sha256_identical"] is False
    assert res["names_identical"] is False
    assert res["sizes_identical"] is False
    assert res["wall_over_cap"] is False


def test_run_provenance_fallback_http_error(tmp_path, monkeypatch):
    outer, meta, search_root = _make_sides(tmp_path)
    api = json.dumps({"size": len(outer),
                      "sha256_hash": hashlib.sha256(outer).hexdigest(),
                      "status": "FINISH"}).encode("utf-8")
    monkeypatch.setattr(m, "http_get", lambda *a, **k: (200, api))

    def bad_range(url, start, end, timeout=120.0, retries=2):
        raise m.FetchError("http_error_403", 403)

    monkeypatch.setattr(m, "http_range", bad_range)
    res = _run(tmp_path, search_root)
    assert res["official_download_possible"] is False
    assert res["identical"] is False
    assert res["fallback"]["used"] is True
    assert "http_error_403" in res["fallback"]["reason"]
    assert res["fallback"]["image_sha256_compared"] is False


def test_run_provenance_fallback_wall_cap_during_download(tmp_path, monkeypatch):
    outer, meta, search_root = _make_sides(tmp_path)
    _wire_network(monkeypatch, outer,
                  download_raises=m.WallCapAbort("wall_cap_during_download"))
    res = _run(tmp_path, search_root)
    assert res["official_download_possible"] is False
    assert res["identical"] is False
    assert res["fallback"]["reason"] == "wall_cap_during_download"
    assert res["fallback"]["image_sha256_compared"] is False
    assert res["metadata_csv_identical"] is True


def test_run_provenance_tampered_mirror_not_identical(tmp_path, monkeypatch):
    outer, meta, search_root = _make_sides(tmp_path)
    mount = (tmp_path / "kaggle" / "input" / "datasets" / "p0author"
             / "wed4-b3-pad20-mirror" / "pad-ufes-20")
    (mount / "images" / "a.png").write_bytes(b"AAA-synthetic-png-byteZ")
    _wire_network(monkeypatch, outer)
    res = _run(tmp_path, search_root)
    assert res["official_download_possible"] is True
    assert res["metadata_csv_identical"] is True
    assert res["names_identical"] is True
    assert res["n_sha256_mismatches"] == 1
    assert res["sha256_identical"] is False
    assert res["identical"] is False


# --------------------------------------------------------------------------- #
# Kernel emission
# --------------------------------------------------------------------------- #

def test_emit_kernel_writes_private_cpu_metadata(tmp_path):
    rc = m.main(["--emit", "--emit-dir", str(tmp_path), "--slug", "wf-step0",
                 "--version", "4"])
    assert rc == 0
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "p0author/wf-step0"
    assert meta["title"] == "wf-step0"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is True
    assert meta["kernel_type"] == "script"
    assert meta["language"] == "python"
    assert meta["dataset_sources"] == ["p0author/wed4-b3-pad20-mirror"]
    assert meta["kernel_sources"] == []
    assert meta["competition_sources"] == []
    src = (tmp_path / "main.py").read_text(encoding="utf-8")
    compile(src, "main.py", "exec")
    assert 'KERNEL_SLUG = "wf-step0"' in src or "KERNEL_SLUG = 'wf-step0'" in src
    assert "KERNEL_VERSION = 4" in src
    assert m.BANNER in src


def test_emitted_main_defaults_are_injected():
    src = m.build_kernel_source("rg-canary", 9)
    compile(src, "main.py", "exec")
    assert "KERNEL_SLUG = 'rg-canary'" in src
    assert "KERNEL_VERSION = 9" in src


def test_emitted_main_imports_from_shallow_kaggle_path(tmp_path):
    """Regression: Kaggle runs the script at /kaggle/src/script.py (shallow)."""
    src = m.build_kernel_source("rg-canary", 9)
    shallow = tmp_path / "src"
    shallow.mkdir()
    (shallow / "script.py").write_text(src, encoding="utf-8")
    import subprocess
    proc = subprocess.run([sys.executable, str(shallow / "script.py"), "--help"],
                          capture_output=True, text=True, timeout=60,
                          cwd=str(tmp_path))
    assert proc.returncode == 0, proc.stderr[-500:]
    assert "p0-audit-t1" in proc.stdout


def test_wall_cap_constant_is_013_cpu_h():
    assert abs(m.WALL_CAP_S - 0.13 * 3600.0) < 1e-9
    assert m.WALL_CAP_S == 468.0
