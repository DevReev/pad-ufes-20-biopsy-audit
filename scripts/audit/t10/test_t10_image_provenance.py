#!/usr/bin/env python3
"""Tests for p0-audit-t10 (synthetic fixtures only; no real data)."""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import sys
import threading
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t10_image_provenance as t10  # noqa: E402


def _mk_mirror(root: Path, files: dict) -> Path:
    """files: {relative_name: bytes}."""
    base = root / "datasets" / "p0author" / "wed4-b3-pad20-mirror"
    base.mkdir(parents=True, exist_ok=True)
    for rel, blob in files.items():
        p = base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
    return base


def _mk_nested_zip(outer: Path, inner_map: dict, metadata: bytes,
                   inner_name="imgs.zip") -> Path:
    """inner_map: {image_name: bytes}. Outer zip holds inner zip + metadata."""
    inner = outer.with_suffix(".inner")
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as izf:
        for name, blob in inner_map.items():
            izf.writestr("images/" + name, blob)
    with zipfile.ZipFile(outer, "w", zipfile.ZIP_DEFLATED) as ozf:
        ozf.write(inner, arcname="images/" + inner_name)
        ozf.writestr("metadata.csv", metadata)
    inner.unlink()
    return outer


def _inv(blobs: dict) -> list:
    return [{"name": n, "size": len(b), "sha256": hashlib.sha256(b).hexdigest()}
            for n, b in blobs.items()]


# --------------------------------------------------------------------------- #
# compare_inventories
# --------------------------------------------------------------------------- #

def test_compare_identical():
    blobs = {"A.png": b"aaa", "B.jpg": b"bbbb"}
    r = t10.compare_inventories(_inv(blobs), _inv(blobs))
    assert r["identical"] is True
    assert r["counts_add_up"] is True
    assert r["n_official"] == r["n_mirror"] == r["n_name_match"] == r["n_byte_identical"] == 2
    assert r["differing_names"] == []
    assert r["n_differing_names"] == 0


def test_compare_size_mismatch():
    a = _inv({"A.png": b"aaa", "B.jpg": b"bbbb"})
    b = _inv({"A.png": b"a", "B.jpg": b"bbbb"})
    r = t10.compare_inventories(a, b)
    assert r["identical"] is False
    assert r["counts_add_up"] is True
    assert r["n_matched_size_mismatch_pairs"] == 1
    assert r["n_byte_identical"] == 1
    assert r["differing_names"] == ["A.png"]


def test_compare_sha_mismatch_same_size():
    a = _inv({"A.png": b"aaa"})
    b = _inv({"A.png": b"aab"})
    r = t10.compare_inventories(a, b)
    assert r["identical"] is False
    assert r["counts_add_up"] is True
    assert r["n_matched_sha_mismatch_pairs"] == 1
    assert r["n_byte_identical"] == 0
    assert r["differing_names"] == ["A.png"]


def test_compare_missing_and_extra_add_up():
    a = _inv({"A.png": b"aaa", "B.png": b"b"})
    b = _inv({"A.png": b"aaa", "C.png": b"c"})
    r = t10.compare_inventories(a, b)
    assert r["n_official"] == 2 and r["n_mirror"] == 2
    assert r["n_name_match"] == 1 and r["n_byte_identical"] == 1
    assert r["n_missing_from_mirror"] == 1 and r["n_extra_in_mirror"] == 1
    assert r["counts_add_up"] is True
    assert r["identical"] is False
    assert sorted(r["differing_names"]) == ["B.png", "C.png"]


def test_compare_duplicate_basenames_multiset():
    a = [
        {"name": "A.png", "size": 1, "sha256": "x"},
        {"name": "A.png", "size": 2, "sha256": "y"},
    ]
    b = [
        {"name": "A.png", "size": 1, "sha256": "x"},
        {"name": "A.png", "size": 3, "sha256": "z"},
    ]
    r = t10.compare_inventories(a, b)
    assert r["n_name_match"] == 2
    assert r["n_byte_identical"] == 1
    assert r["counts_add_up"] is True
    assert r["identical"] is False


# --------------------------------------------------------------------------- #
# locate_mirror
# --------------------------------------------------------------------------- #

def test_locate_mirror_nested(tmp_path):
    blobs = {"metadata.csv": b"id\n1\n", "img/one.png": b"1",
             "img/two.JPG": b"2", "notes.txt": b"n"}
    _mk_mirror(tmp_path, blobs)
    meta, base, images = t10.locate_mirror(str(tmp_path))
    assert meta.name == "metadata.csv"
    assert meta.read_bytes() == b"id\n1\n"
    assert [p.name for p in images] == ["one.png", "two.JPG"]


def test_locate_mirror_ambiguous(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "metadata.csv").write_bytes(b"a")
    (b / "metadata.csv").write_bytes(b"b")
    with pytest.raises(t10.AuditError):
        t10.locate_mirror(str(tmp_path))


def test_locate_mirror_missing_root(tmp_path):
    with pytest.raises(t10.AuditError):
        t10.locate_mirror(str(tmp_path / "nope"))


# --------------------------------------------------------------------------- #
# official archive enumeration
# --------------------------------------------------------------------------- #

def test_enumerate_official_inventory_nested(tmp_path):
    imgs = {"A.png": b"alpha", "B.jpg": b"beta-beta"}
    meta = b"col1,col2\n1,2\n"
    outer = _mk_nested_zip(tmp_path / "official.zip", imgs, meta)
    deadline = 1e18
    off = t10.enumerate_official_inventory(outer, tmp_path, deadline,
                                           hash_workers=2)
    assert off["n_inner_zips"] == 1
    assert off["metadata_bytes"] == len(meta)
    assert off["metadata_sha256"] == hashlib.sha256(meta).hexdigest()
    got = {e["name"]: (e["size"], e["sha256"]) for e in off["entries"]}
    for name, blob in imgs.items():
        assert got[name] == (len(blob), hashlib.sha256(blob).hexdigest())
    assert not list(tmp_path.glob("t10_inner_*.zip"))


def test_enumerate_matches_mirror_inventories(tmp_path):
    imgs = {"A.png": b"alpha", "B.jpg": b"beta"}
    meta = b"x\n"
    outer = _mk_nested_zip(tmp_path / "official.zip", imgs, meta)
    off = t10.enumerate_official_inventory(outer, tmp_path, 1e18, hash_workers=2)
    r = t10.compare_inventories(off["entries"], _inv(imgs))
    assert r["identical"] is True


def test_enumerate_wall_cap_aborts(tmp_path):
    outer = _mk_nested_zip(tmp_path / "official.zip", {"A.png": b"a"}, b"x")
    with pytest.raises(t10.WallCapAbort):
        t10.enumerate_official_inventory(outer, tmp_path, time_past(),
                                         hash_workers=1)


def time_past():
    return 1.0


# --------------------------------------------------------------------------- #
# hash_file_entry + pick_temp_dir
# --------------------------------------------------------------------------- #

def test_hash_file_entry(tmp_path):
    p = tmp_path / "X.png"
    p.write_bytes(b"hello")
    e = t10.hash_file_entry(p)
    assert e == {"name": "X.png", "size": 5,
                 "sha256": hashlib.sha256(b"hello").hexdigest()}


def test_pick_temp_dir(tmp_path):
    d1 = tmp_path / "t1"
    r = t10.pick_temp_dir([str(d1)], 1)
    assert r["dir"] == str(d1)
    with pytest.raises(t10.AuditError):
        t10.pick_temp_dir([str(tmp_path / "t2")], 10 ** 18)


# --------------------------------------------------------------------------- #
# local range server for downloader/probe tests
# --------------------------------------------------------------------------- #

class _RangeServer:
    def __init__(self, blob: bytes, fail_first: int = 0,
                 ignore_range_on_archive: bool = False):
        self.blob = blob
        self.fail_first = fail_first
        self.ignore_range_on_archive = ignore_range_on_archive
        self.requests = 0
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path.startswith("/seed"):
                    self.send_response(302)
                    self.send_header("Location", "/honour")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path.startswith("/redirect"):
                    self.send_response(302)
                    self.send_header("Location", "/archive")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                outer.requests += 1
                if outer.requests <= outer.fail_first:
                    self.send_response(500)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                rng = self.headers.get("Range")
                total = len(outer.blob)
                ignore = (outer.ignore_range_on_archive
                          and self.path.startswith("/archive"))
                if rng and rng.startswith("bytes=") and not ignore:
                    a, _, b = rng[len("bytes="):].partition("-")
                    start = int(a)
                    end = int(b) if b else total - 1
                    end = min(end, total - 1)
                    body = outer.blob[start:end + 1]
                    self.send_response(206)
                    self.send_header("Content-Range",
                                     "bytes %d-%d/%d" % (start, end, total))
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(total))
                    self.end_headers()
                    self.wfile.write(outer.blob)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d/archive" % self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_parallel_download_local_server(tmp_path):
    blob = os.urandom(200_000)
    dest = tmp_path / "dl.bin"
    with _RangeServer(blob) as srv:
        info = t10.parallel_download(srv.url, len(blob), dest, 1e18,
                                     workers=4, chunk_bytes=16384)
    assert dest.read_bytes() == blob
    assert info["bytes"] == len(blob)
    assert info["chunks"] == (len(blob) + 16383) // 16384


def test_parallel_download_retries_server_error(tmp_path):
    blob = os.urandom(50_000)
    dest = tmp_path / "dl.bin"
    with _RangeServer(blob, fail_first=1) as srv:
        info = t10.parallel_download(srv.url, len(blob), dest, 1e18,
                                     workers=2, chunk_bytes=16384)
    assert dest.read_bytes() == blob
    assert info["bytes"] == len(blob)


def test_probe_parallel_local_server():
    blob = os.urandom(100_000)
    with _RangeServer(blob) as srv:
        p = t10.probe_parallel(srv.url, len(blob), 1e18, workers=2,
                               chunk_bytes=16384)
    assert p["probe_bytes"] == min(2 * 16384, len(blob))
    assert p["mb_per_s"] > 0


def test_parallel_download_wall_cap(tmp_path):
    blob = os.urandom(100_000)
    dest = tmp_path / "dl.bin"
    with _RangeServer(blob) as srv:
        with pytest.raises(t10.WallCapAbort) as exc:
            t10.parallel_download(srv.url, len(blob), dest, 1.0,
                                  workers=2, chunk_bytes=16384)
    assert "phase" in (exc.value.detail or {})


def test_parallel_download_follows_redirect(tmp_path):
    blob = os.urandom(80_000)
    dest = tmp_path / "dl.bin"
    with _RangeServer(blob) as srv:
        seed = srv.url.replace("/archive", "/redirect")
        info = t10.parallel_download(seed, len(blob), dest, 1e18,
                                     workers=3, chunk_bytes=16384)
    assert dest.read_bytes() == blob
    assert info["bytes"] == len(blob)


def test_parallel_download_seed_fallback_on_range_200(monkeypatch, tmp_path):
    blob = os.urandom(60_000)
    dest = tmp_path / "dl.bin"
    with _RangeServer(blob, ignore_range_on_archive=True) as srv:
        seed = srv.url.replace("/archive", "/seed")

        def fake_resolve(self, retries=3):
            self._url = srv.url
            return self._url, len(blob)

        monkeypatch.setattr(t10.UrlBox, "resolve", fake_resolve)
        info = t10.parallel_download(seed, len(blob), dest, 1e18,
                                     workers=2, chunk_bytes=16384)
        assert dest.read_bytes() == blob
        assert info["used_seed_fallback"] is True
        assert info["seed_fallback_reason"] == "resolved_url_range_status_200"


# --------------------------------------------------------------------------- #
# aggregate-only guard + token scan
# --------------------------------------------------------------------------- #

def test_aggregate_guard_allows_image_names():
    obj = {"identical": False, "differing_names": ["A.png", "B_1.jpg"],
           "n_official": 2}
    assert t10.assert_aggregate_only(obj) == []


def test_aggregate_guard_rejects_bad_differing_name():
    obj = {"differing_names": ["dir/A.png"]}
    assert t10.assert_aggregate_only(obj)
    obj2 = {"differing_names": ["PAT_1_2.csv"]}
    assert t10.assert_aggregate_only(obj2)


def test_aggregate_guard_rejects_patient_metadata():
    assert t10.assert_aggregate_only({"patient_id": "x"})
    assert t10.assert_aggregate_only({"note": "PAT_123_456"})
    assert t10.assert_aggregate_only({"note": "a,b,c,d,e,f"})


def test_token_scan_detects_and_clean(tmp_path):
    fake = "hf_" + "A" * 20
    hits = t10.token_shape_scan_texts({"x": fake})
    assert hits["credential_hits"] >= 1
    assert hits["token_files_opened"] is False
    clean = t10.token_shape_scan_texts({"y": "ordinary text 123"})
    assert clean["credential_hits"] == 0


# --------------------------------------------------------------------------- #
# kernel metadata + emit
# --------------------------------------------------------------------------- #

def test_kernel_metadata_flags():
    m = t10.kernel_metadata("medcv-fovea-gate")
    assert m["id"] == "p0author/medcv-fovea-gate"
    assert m["title"] == "medcv-fovea-gate"
    assert m["is_private"] is True
    assert m["enable_gpu"] is False and m["enable_tpu"] is False
    assert m["enable_internet"] is True
    assert m["kernel_type"] == "script" and m["language"] == "python"
    assert m["dataset_sources"] == ["p0author/wed4-b3-pad20-mirror"]
    assert m["kernel_sources"] == []
    assert m["session_timeout_seconds"] == t10.SESSION_TIMEOUT_S


def test_emit_kernel_roundtrip(tmp_path):
    rec = t10.emit_kernel(tmp_path, "medcv-fovea-gate", 4)
    assert rec["checks"]["ok"] is True
    assert rec["checks"]["payload_roundtrip"]["ok"] is True
    assert rec["checks"]["compiles"] is True
    assert rec["checks"]["token_scan"]["credential_hits"] == 0
    main = (tmp_path / "kernel" / "main.py").read_text()
    assert "KERNEL_SLUG = 'p0author/medcv-fovea-gate'" in main
    assert "KERNEL_VERSION = 4" in main
    meta = json.loads((tmp_path / "kernel" / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["enable_internet"] is True
    assert rec["main_sha256"] == hashlib.sha256(main.encode()).hexdigest()


def test_emit_slug_owner_mismatch(tmp_path):
    with pytest.raises(t10.AuditError):
        t10.emit_kernel(tmp_path, "other/medcv-fovea-gate", 4)
