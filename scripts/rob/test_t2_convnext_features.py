#!/usr/bin/env python3
"""Synthetic-fixture tests for t2_convnext_features.py (Mac only; no real data).

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Fixtures are synthetic CSV/PNG files generated at runtime in tmp dirs; the
only repo files read are the module and this test file (token-shape scan).
Fake token strings are assembled at runtime so no token pattern appears as a
literal in this file.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
MEDCV = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import t2_convnext_features as T2  # noqa: E402

MODULE_PATH = MEDCV / "scripts" / "paper0" / "rob" / "t2_convnext_features.py"
TEST_PATH = MEDCV / "scripts" / "paper0" / "rob" / "test_t2_convnext_features.py"

HEADER_JUNK = "img_id,diagnostic,biopsed,age,gender,fitspatrick,region"


class _SingleStep:
    def __str__(self):
        return "single"


def _synth_metadata(rows, header=HEADER_JUNK):
    lines = [header]
    lines.extend(",".join(str(x) for x in r) for r in rows)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _row(key, i=0):
    return (key, "NOT_A_CLASS", "maybe", "-999", "NA", "XX", "??/%d" % i)


def _build_synth_work(work, *, n=12, bs=4, dim=T2.EMBED_DIM, interrupt=False,
                      n_failed=0):
    """Synthetic mirror + checkpoint + run_config in ``work``."""
    mirror = T2.make_synth_mirror(work, n_images=n, seed=3)
    raw = Path(mirror["metadata_path"]).read_bytes()
    parsed = T2.parse_metadata_img_id_order(
        raw, expected_bytes=None, expected_sha256=None, expected_n=n)
    tree = T2.discover_mirror_tree(Path(work) / "mirror")
    counts, paths = T2.join_images_in_row_order(
        parsed["keys"], tree["image_paths"], expected_n=n)
    state = Path(work) / "ckpt"
    calls = {"n_encoded": 0}

    def enc(pils):
        calls["n_encoded"] += 1
        return T2.stub_encode_images(pils, dim=dim)

    if interrupt:
        try:
            T2.encode_images_resumable(
                paths, state, enc, dim=dim, batch_size=bs,
                session_start_epoch=time.time(), wall_cap_s=None,
                interrupt_after_batches=1, projection_min_batches=10 ** 9)
        except T2.SimulatedInterrupt:
            pass
    res = T2.encode_images_resumable(
        paths, state, enc, dim=dim, batch_size=bs,
        session_start_epoch=time.time(), wall_cap_s=None,
        projection_min_batches=10 ** 9)
    run_config = {
        "task": T2.TASK_ID, "banner": T2.BANNER, "stamp": T2.STAMP,
        "platform": "Colab (synthetic)", "accelerator": "T4",
        "session_name": "synthetic",
        "dim": dim, "n_images": n, "batch_size": bs,
        "model_id": T2.MODEL_ID, "model_name": T2.MODEL_NAME,
        "model_licence": T2.MODEL_LICENCE,
        "hf_revision": "ab" * 20,
        "hf_revision_source": "synthetic test value",
        "weight_files": [{"name": "model.safetensors", "bytes": 3,
                          "sha256": "cd" * 32}],
        "weight_sha256": "cd" * 32,
        "weight_file_primary": "model.safetensors",
        "preprocessing": {"input_size": [3, 224, 224], "crop_pct": 0.875,
                          "mean": [0.485, 0.456, 0.406],
                          "std": [0.229, 0.224, 0.225],
                          "interpolation": "bicubic",
                          "data_config_verbatim": {
                              "input_size": [3, 224, 224],
                              "crop_pct": 0.875,
                              "mean": [0.485, 0.456, 0.406],
                              "std": [0.229, 0.224, 0.225],
                              "interpolation": "bicubic"}},
        "library_versions": {"python": sys.version.split()[0],
                             "numpy": str(np.__version__)},
        "gpu_type": "cpu (synthetic)", "device": "cpu", "device_count": 0,
        "metadata_sha256": parsed["metadata_sha256"],
        "metadata_bytes": parsed["metadata_bytes"],
        "n_metadata_rows": n, "n_image_files": n,
        "n_unjoined": 0, "n_duplicate_image_keys": 0,
        "synthetic_resume_proof": {"ok": True},
        "token_file": {"present": False},
        "n_failed": int(n_failed),
        "n_batches_resumed": 0, "n_batches_computed": 0,
        "timing": {"started_utc": T2._utcnow()},
    }
    T2.write_json_atomic(Path(work) / "run_config.json", run_config)
    return {"mirror": mirror, "parsed": parsed, "counts": counts,
            "paths": paths, "res": res, "calls": calls}


# --------------------------------------------------------------------------- #
# Constants / helpers
# --------------------------------------------------------------------------- #
def test_constants_and_utc_parse():
    assert T2.BANNER == "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
    assert T2.STAMP == "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"
    assert T2.MODEL_ID == "timm/convnext_base.fb_in22k_ft_in1k"
    assert T2.MODEL_NAME == "convnext_base.fb_in22k_ft_in1k"
    assert T2.EMBED_DIM == 1024 and T2.EXPECTED_N_IMAGES == 2298
    assert T2.FEATURE_DATASET_REF == "p0author/p0-rob-feat-convnext"
    assert abs(T2.WALL_CAP_S - 1080.0) < 1e-9
    ep = T2.utc_to_epoch("2026-12-20T13:58:15Z")
    assert abs(ep - 1797775095.0) < 1.0
    assert T2.utc_to_epoch(None) is None
    with pytest.raises(T2.T2Error) as ei:
        T2.utc_to_epoch("not-a-time")
    assert ei.value.code == "bad_utc_timestamp"


def test_norm_image_key():
    assert T2.norm_img_key("sub/IMG_001.PNG") == "img_001"
    assert T2.norm_img_key("A\\B\\X.JPEG") == "x"
    assert T2.norm_img_key("plain.jpg") == "plain"
    assert T2.norm_img_key("name.bmp") == "name"
    assert T2.norm_img_key("name.webp") == "name"
    assert T2.norm_img_key("noext") == "noext"
    assert T2.norm_img_key("  spaced.Jpg ") == "spaced"


def test_aggregate_only_guard_and_json_safe():
    good = {"task": "p0-rob-t2", "n_done": 2298, "banner": T2.BANNER,
            "columns_read": ["img_id"], "weight_files": [
                {"name": "model.safetensors", "sha256": "ab" * 32}]}
    assert T2.aggregate_only_problems(good) == []
    assert T2.aggregate_only_problems({"img_id": ["a"]})
    assert T2.aggregate_only_problems({"note": "PAT_x"})
    assert T2.aggregate_only_problems({"embed_rows": np.zeros((1, 2))})
    assert T2._json_safe((1, 2.5, "x")) == [1, 2.5, "x"]
    assert T2._json_safe({"a": (3, 4)}) == {"a": [3, 4]}


# --------------------------------------------------------------------------- #
# metadata.csv img_id-only parser
# --------------------------------------------------------------------------- #
def test_parse_metadata_reads_only_img_id():
    rows = [_row("IMG_001.PNG"), _row("sub/IMG_002.jpg"), _row("img3.bmp"),
            _row("Img4.JPEG"), _row("img5.webp")]
    raw = _synth_metadata(rows)
    parsed = T2.parse_metadata_img_id_order(
        raw, expected_bytes=None, expected_sha256=None, expected_n=5)
    assert parsed["keys"] == ["img_001", "img_002", "img3", "img4", "img5"]
    assert parsed["n_rows"] == 5 and parsed["n_unique_keys"] == 5
    assert parsed["columns_read"] == ["img_id"]
    assert parsed["labels_read"] is False
    assert parsed["metadata_bytes"] == len(raw)
    assert parsed["metadata_sha256"] == hashlib.sha256(raw).hexdigest()
    # no other column value leaks into the returned structure
    text = json.dumps(parsed, sort_keys=True)
    assert "NOT_A_CLASS" not in text and "maybe" not in text
    assert "??/" not in text


def test_parse_metadata_bom_blank_rows_and_junk_ignored():
    raw = ("\ufeff" + HEADER_JUNK + "\n"
           "img1.png,ZZZ,zzz,abc,def,ghi,jkl\n"
           "\n"
           "img2.png,!!!,???,-1,x,y,z\n").encode("utf-8")
    parsed = T2.parse_metadata_img_id_order(
        raw, expected_bytes=None, expected_sha256=None, expected_n=2)
    assert parsed["keys"] == ["img1", "img2"]
    assert parsed["n_blank_rows"] == 1


def test_parse_metadata_fail_closed():
    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_img_id_order(b"", expected_bytes=None,
                                       expected_sha256=None, expected_n=None)
    assert ei.value.code == "metadata_empty"

    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_img_id_order(
            b"patient_id,diagnostic\nP1,BCC\n", expected_bytes=None,
            expected_sha256=None, expected_n=None)
    assert ei.value.code == "metadata_img_id_missing"

    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_img_id_order(
            b"img_id,img_id\na.png,b.png\n", expected_bytes=None,
            expected_sha256=None, expected_n=None)
    assert ei.value.code == "metadata_img_id_duplicate_column"

    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_img_id_order(
            b"img_id,diagnostic,biopsed,age,gender,fitspatrick,region\n"
            b"a.png,BCC\n", expected_bytes=None, expected_sha256=None,
            expected_n=None)
    assert ei.value.code == "metadata_ragged_row"

    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_img_id_order(
            _synth_metadata([("", "BCC", "T", "1", "M", "I", "R")]),
            expected_bytes=None, expected_sha256=None, expected_n=None)
    assert ei.value.code == "metadata_missing_img_id"

    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_img_id_order(
            _synth_metadata([_row("A.png"), _row("a.JPG")]),
            expected_bytes=None, expected_sha256=None, expected_n=None)
    assert ei.value.code == "metadata_duplicate_image_key"

    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_img_id_order(
            _synth_metadata([_row("A.png")]), expected_bytes=None,
            expected_sha256=None, expected_n=2)
    assert ei.value.code == "metadata_row_count_mismatch"


def test_metadata_pins_fail_closed():
    raw = _synth_metadata([_row("a.png")])
    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_img_id_order(raw, expected_bytes=1,
                                       expected_sha256=None, expected_n=1)
    assert ei.value.code == "metadata_bytes_mismatch"
    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_img_id_order(raw, expected_bytes=None,
                                       expected_sha256="0" * 64,
                                       expected_n=1)
    assert ei.value.code == "metadata_sha256_mismatch"
    # default frozen pins reject a tiny synthetic file
    with pytest.raises(T2.T2Error) as ei:
        T2.parse_metadata_img_id_order(raw)
    assert ei.value.code == "metadata_bytes_mismatch"


# --------------------------------------------------------------------------- #
# Mirror tree / zip extraction / row-order join and alignment
# --------------------------------------------------------------------------- #
def test_ensure_mirror_tree_and_safe_zip(tmp_path):
    zpath = tmp_path / "mirror.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("pad/metadata.csv", HEADER_JUNK + "\nimg1.png,ZZZ,zzz,1,x,y,z\n")
        zf.writestr("pad/images/IMG1.PNG", b"not-a-real-png")
    out = T2.ensure_mirror_tree(tmp_path, extract_dir=tmp_path / "ex")
    assert out["n_zip_extracted"] == 1
    assert os.path.basename(out["metadata_path"]) == "metadata.csv"
    assert len(out["image_paths"]) == 1

    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(T2.T2Error) as ei:
        T2.safe_extract_zip(bad, tmp_path / "bad_ex")
    assert ei.value.code == "unsafe_zip_member"


def test_join_images_in_row_order_and_alignment(tmp_path):
    mirror = T2.make_synth_mirror(tmp_path, n_images=8, seed=11)
    raw = Path(mirror["metadata_path"]).read_bytes()
    parsed = T2.parse_metadata_img_id_order(
        raw, expected_bytes=None, expected_sha256=None, expected_n=8)
    tree = T2.discover_mirror_tree(tmp_path / "mirror")
    counts, paths = T2.join_images_in_row_order(
        parsed["keys"], tree["image_paths"], expected_n=8)
    assert counts["n_images"] == 8 and counts["n_unjoined"] == 0
    assert counts["n_metadata_without_image"] == 0
    assert counts["n_duplicate_image_keys"] == 0
    # row-order alignment: row i is the image named by metadata row i
    assert [T2.norm_img_key(os.path.basename(p)) for p in paths] == parsed["keys"]
    for p, k in zip(paths, parsed["keys"]):
        assert T2.norm_img_key(os.path.basename(p)) == k

    from PIL import Image
    state = tmp_path / "ckpt"
    res = T2.encode_images_resumable(
        paths, state, lambda pils: T2.stub_encode_images(pils, dim=64),
        dim=64, batch_size=3, session_start_epoch=time.time(),
        wall_cap_s=None, projection_min_batches=10 ** 9)
    assert res["n_done"] == 8 and res["n_failed"] == 0
    assert res["embed"].dtype == np.float32 and res["embed"].shape == (8, 64)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            expect = T2.stub_encode_images([im.convert("RGB")], dim=64)[0]
        assert np.array_equal(res["embed"][i], expect)


def test_join_fail_closed(tmp_path):
    keys = ["a", "b"]
    files = [tmp_path / "A.png", tmp_path / "B.png"]
    for f in files:
        f.write_bytes(b"x")
    counts, paths = T2.join_images_in_row_order(keys, [str(p) for p in files],
                                                expected_n=2)
    assert counts["n_unjoined"] == 0
    # missing image for one metadata key
    with pytest.raises(T2.T2Error) as ei:
        T2.join_images_in_row_order(["a", "b", "c"],
                                    [str(p) for p in files], expected_n=3)
    assert ei.value.code == "join_fail_closed"
    # duplicate image keys
    dup = tmp_path / "A.JPG"
    dup.write_bytes(b"x")
    with pytest.raises(T2.T2Error) as ei:
        T2.join_images_in_row_order(keys, [str(p) for p in files] + [str(dup)],
                                    expected_n=2)
    assert ei.value.code == "join_fail_closed"
    # extra image
    extra = tmp_path / "C.png"
    extra.write_bytes(b"x")
    with pytest.raises(T2.T2Error):
        T2.join_images_in_row_order(keys,
                                    [str(p) for p in files] + [str(extra)],
                                    expected_n=2)


# --------------------------------------------------------------------------- #
# Preprocessing capture
# --------------------------------------------------------------------------- #
def test_preprocessing_capture_and_checks():
    dcfg = {
        "input_size": (3, 224, 224),
        "interpolation": "bicubic",
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "crop_pct": 0.875,
        "crop_mode": "squish",
        "test_input_size": (3, 288, 288),
        "test_crop_pct": 1.0,
    }
    pre = T2.preprocessing_from_data_config(dcfg)
    assert pre["data_config_verbatim"] == {
        "input_size": [3, 224, 224], "interpolation": "bicubic",
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
        "crop_pct": 0.875, "crop_mode": "squish",
        "test_input_size": [3, 288, 288], "test_crop_pct": 1.0}
    assert pre["input_size"] == [3, 224, 224]
    assert pre["crop_pct"] == 0.875 and pre["crop_mode"] == "squish"
    assert pre["interpolation"] == "bicubic"
    assert pre["mean"] == [0.485, 0.456, 0.406]
    assert pre["std"] == [0.229, 0.224, 0.225]
    assert pre["test_input_size"] == [3, 288, 288]
    assert json.loads(json.dumps(pre)) == pre
    assert all(T2.preprocessing_checks(pre).values())
    steps = T2.describe_transform_pipeline(
        T2._FakeTransformPipeline(["Resize", "CenterCrop", "ToTensor"]))
    assert [s["type"] for s in steps] == ["_FakeStep", "_FakeStep", "_FakeStep"]
    assert [s["repr"] for s in steps] == ["Resize", "CenterCrop", "ToTensor"]
    bare = T2.describe_transform_pipeline(_SingleStep())
    assert bare == [{"type": "_SingleStep", "repr": "single"}]
    bad = {"data_config_verbatim": {}, "input_size": None, "crop_pct": None,
           "mean": None, "std": None, "interpolation": None}
    assert not any(T2.preprocessing_checks(bad).values())


# --------------------------------------------------------------------------- #
# Atomic per-batch checkpoint + resume
# --------------------------------------------------------------------------- #
def test_per_batch_resume_in_process_and_corrupt_recovery(tmp_path):
    items = T2.make_synth_images(tmp_path / "imgs", n_items=12)
    state = tmp_path / "ckpt"
    calls = {"n": 0}

    def enc(pils):
        calls["n"] += 1
        return T2.stub_encode_images(pils)

    # interrupted after 1 computed batch (batch_size=4 -> 3 batches)
    with pytest.raises(T2.SimulatedInterrupt):
        T2.encode_images_resumable(
            items, state, enc, dim=T2.EMBED_DIM, batch_size=4,
            session_start_epoch=time.time(), wall_cap_s=None,
            interrupt_after_batches=1, projection_min_batches=10 ** 9)
    assert calls["n"] == 1
    assert len(list(state.glob("batch_*.npz"))) == 1
    # a leftover .tmp file and a corrupt shard must be ignored/recomputed
    (state / "batch_000004_000008.npz").write_bytes(b"corrupt")
    (state / "batch_000008_000012.npz.tmp").write_bytes(b"partial")
    res = T2.encode_images_resumable(
        items, state, enc, dim=T2.EMBED_DIM, batch_size=4,
        session_start_epoch=time.time(), wall_cap_s=None,
        projection_min_batches=10 ** 9)
    assert res["n_done"] == 12 and res["n_failed"] == 0
    assert res["n_batches_skipped"] == 1
    assert res["n_batches_computed"] == 2
    assert res["n_corrupt_checkpoints"] == 1
    assert calls["n"] == 3  # 1 interrupted + 2 recomputed
    clean = T2.encode_images_resumable(
        items, tmp_path / "ckpt_clean",
        lambda pils: T2.stub_encode_images(pils), dim=T2.EMBED_DIM,
        batch_size=4, session_start_epoch=time.time(), wall_cap_s=None,
        projection_min_batches=10 ** 9)
    assert np.array_equal(res["embed"], clean["embed"])


def test_projection_over_cap_and_wall_cap(tmp_path):
    items = T2.make_synth_images(tmp_path / "imgs", n_items=12)
    # fake clock: each call advances by 10 s; session starts at 0
    ticks = {"t": 0.0}

    def clock():
        ticks["t"] += 10.0
        return ticks["t"]

    with pytest.raises(T2.T2Error) as ei:
        T2.encode_images_resumable(
            items, tmp_path / "ckpt1",
            lambda pils: T2.stub_encode_images(pils, dim=16), dim=16,
            batch_size=4, session_start_epoch=0.0, wall_cap_s=95.0,
            reserve_s=10.0, projection_min_batches=2, clock=clock)
    assert ei.value.code == "projected_over_cap"
    d = ei.value.detail
    assert d["over_cap"] is True and d["within_cap"] is False
    assert d["projected_session_s"] > 95.0
    assert d["n_done"] == 8 and d["n_failed"] == 0
    # wall cap reached before starting when already near the cap
    with pytest.raises(T2.T2Error) as ei:
        T2.encode_images_resumable(
            items, tmp_path / "ckpt2",
            lambda pils: T2.stub_encode_images(pils, dim=16), dim=16,
            batch_size=4, session_start_epoch=0.0, wall_cap_s=20.0,
            reserve_s=5.0, projection_min_batches=10 ** 9,
            clock=lambda: 100.0)
    assert ei.value.code == "wall_cap_reached"


def test_synthetic_resume_proof_child_kill(tmp_path):
    rp = T2.synthetic_resume_proof(tmp_path / "rp", n_items=10, batch_size=2,
                                   dim=64)
    assert rp["ok"] is True
    assert rp["child_killed_rc"] == 137
    assert rp["n_batch_files_after_kill"] == 1
    assert rp["resumed_skipped_batches"] == 1
    assert rp["resumed_computed_batches"] == 4
    assert rp["identical"] is True
    assert rp["embed_sha256_resumed"] == rp["embed_sha256_clean"]


# --------------------------------------------------------------------------- #
# Token temp-file path + redaction
# --------------------------------------------------------------------------- #
def test_token_file_consume_delete_and_redact(tmp_path, monkeypatch):
    monkeypatch.delenv(T2.TOKEN_ENV_NAME, raising=False)
    tok = "fake" + "-" + "x" * 24
    p = tmp_path / "kgtok"
    p.write_text(tok + "\n", encoding="utf-8")
    info = T2.consume_token_file(str(p))
    assert info["present"] is True and info["consumed"] is True
    assert os.environ.get(T2.TOKEN_ENV_NAME) == tok
    assert tok not in json.dumps(info)
    assert p.exists()  # deleted right after the download, not at consume time
    d = T2.delete_token_file(str(p))
    assert d["existed_before_delete"] is True
    assert d["deleted_after_download"] is True
    assert not p.exists()
    red = T2._redact("tail " + tok + " end")
    assert tok not in red and "<redacted>" in red
    # fail closed: missing and empty token files
    with pytest.raises(T2.T2Error) as ei:
        T2.consume_token_file(str(tmp_path / "missing"))
    assert ei.value.code == "token_file_missing"
    empty = tmp_path / "empty"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(T2.T2Error) as ei:
        T2.consume_token_file(str(empty))
    assert ei.value.code == "token_file_empty"
    with pytest.raises(T2.T2Error) as ei:
        T2.consume_token_file(None)
    assert ei.value.code == "token_file_path_missing"
    monkeypatch.delenv(T2.TOKEN_ENV_NAME, raising=False)


def test_download_mirror_runner_and_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv(T2.TOKEN_ENV_NAME, "fake-" + "x" * 20)
    captured = {}

    class _P:
        def __init__(self, rc=0):
            self.rc = rc
            self.killed = False

        def wait(self, timeout=None):
            return self.rc

        def kill(self):
            self.killed = True

    def factory(args, env):
        captured["args"] = list(args)
        captured["env_has_token"] = bool(env.get(T2.TOKEN_ENV_NAME))
        return _P(0)

    dl = T2.download_mirror(tmp_path / "mirror", log=lambda *a, **k: None,
                            popen_factory=factory)
    assert dl["rc"] == 0 and dl["dataset"] == T2.MIRROR_DATASET_REF
    assert captured["args"][:5] == [sys.executable, "-m", "kaggle",
                                    "datasets", "download"]
    assert "p0author/wed4-b3-pad20-mirror" in captured["args"]
    assert "--unzip" in captured["args"]
    assert captured["env_has_token"] is True

    class _TimeoutP:
        def __init__(self):
            self.killed = False

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired(cmd="kaggle", timeout=timeout or 0)

        def kill(self):
            self.killed = True

    holder = {}
    tfactory = lambda a, e: holder.get("p") or _TimeoutP()
    with pytest.raises(T2.T2Error) as ei:
        T2.download_mirror(tmp_path / "mirror2", log=lambda *a, **k: None,
                           timeout_s=0.01, heartbeat_s=0.002,
                           popen_factory=tfactory)
    assert ei.value.code == "download_timeout"
    monkeypatch.delenv(T2.TOKEN_ENV_NAME, raising=False)


# --------------------------------------------------------------------------- #
# Finalize, npz, manifest, publish
# --------------------------------------------------------------------------- #
def test_finalize_npz_manifest_aggregate_only(tmp_path):
    work = tmp_path / "work"
    syn = _build_synth_work(work, n=12, bs=4, interrupt=True)
    fake = T2.make_fake_kaggle_runner([T2.FEATURE_NPZ_NAME,
                                       T2.OUT_MANIFEST_NAME])
    manifest = T2.finalize_from_checkpoint(
        work, runner=fake, anonymous_status_fn=lambda u: 403, publish=True,
        log=lambda *a, **k: None)
    assert manifest["status"] == "OK"
    assert manifest["labels_read"] is False
    assert manifest["banner"] == T2.BANNER and manifest["stamp"] == T2.STAMP
    for k in T2.required_manifest_fields():
        assert k in manifest, k
    assert manifest["n_images"] == 12 and manifest["n_done"] == 12
    assert manifest["n_failed"] == 0
    assert manifest["dim"] == T2.EMBED_DIM
    assert manifest["model_id"] == T2.MODEL_ID
    assert manifest["hf_revision"] == "ab" * 20
    assert manifest["weight_sha256"] == "cd" * 32
    assert manifest["preprocessing"]["crop_pct"] == 0.875
    assert manifest["embed_shape"] == [12, T2.EMBED_DIM]
    assert manifest["embed_dtype"] == "float32" and manifest["finite"] is True
    assert manifest["aggregate_only_assertion"] == []
    assert T2.aggregate_only_problems(manifest) == []
    # no synthetic image ids / keys leak into the manifest
    mtext = json.dumps(manifest, sort_keys=True)
    assert "img001" not in mtext and "img011" not in mtext
    # feature file + npz roundtrip
    npz_path = work / "out" / T2.FEATURE_NPZ_NAME
    assert manifest["feature_file"]["bytes"] == os.path.getsize(npz_path)
    assert manifest["feature_file"]["sha256"] == T2.sha256_file(npz_path)
    with np.load(str(npz_path), allow_pickle=False) as z:
        assert sorted(str(k) for k in z.files) == sorted(T2.FEATURE_NPZ_MEMBERS)
        assert z["embed"].dtype == np.float32
        assert list(z["embed"].shape) == [12, T2.EMBED_DIM]
        assert bool(np.isfinite(z["embed"]).all())
        assert int(z["n_done"]) == 12 and int(z["n_failed"]) == 0
        assert int(z["dim"]) == 1024
        assert str(z["model_id"]) == T2.MODEL_ID
        assert str(z["hf_revision"]) == "ab" * 20
        assert np.array_equal(z["embed"], syn["res"]["embed"])
    assert manifest["dataset"]["slug"] == T2.FEATURE_DATASET_REF
    assert manifest["dataset"]["private"] is True
    assert manifest["dataset"]["version"] == 1
    assert manifest["dataset"]["files_exactly_expected"] is True
    assert manifest["publish"]["published"] is True
    # create command carried no public/private flag; private metadata written
    assert all("-u" not in c and "--public" not in c and "--private" not in c
               for c in fake.calls)
    # pulled manifest is valid JSON and aggregate-only
    pulled = json.loads((work / "out" / T2.OUT_MANIFEST_NAME).read_text())
    assert pulled == manifest
    assert T2.aggregate_only_problems(pulled) == []


def test_finalize_fail_closed(tmp_path):
    work = tmp_path / "w"
    _build_synth_work(work, n=8, bs=4)
    # incomplete checkpoint (drop one batch file) -> refuse
    files = sorted((work / "ckpt").glob("batch_*.npz"))
    files[0].unlink()
    with pytest.raises(T2.T2Error) as ei:
        T2.finalize_from_checkpoint(work, publish=False,
                                    log=lambda *a, **k: None)
    assert ei.value.code == "checkpoint_incomplete"

    # n_failed > 0 -> refuse (do not impute)
    work2 = tmp_path / "w2"
    _build_synth_work(work2, n=8, bs=4, n_failed=2)
    with pytest.raises(T2.T2Error) as ei:
        T2.finalize_from_checkpoint(work2, publish=False,
                                    log=lambda *a, **k: None)
    assert ei.value.code == "n_failed_nonzero"

    # missing run_config -> refuse
    with pytest.raises(T2.T2Error) as ei:
        T2.finalize_from_checkpoint(tmp_path / "empty_w", publish=False,
                                    log=lambda *a, **k: None)
    assert ei.value.code == "run_config_missing"


def test_publish_private_flow_and_failures(tmp_path):
    work = tmp_path / "w"
    _build_synth_work(work, n=8, bs=4)
    fake = T2.make_fake_kaggle_runner([T2.FEATURE_NPZ_NAME,
                                       T2.OUT_MANIFEST_NAME])
    manifest = T2.finalize_from_checkpoint(
        work, runner=fake, anonymous_status_fn=lambda u: 403, publish=True,
        log=lambda *a, **k: None)
    assert manifest["status"] == "OK" and manifest["publish"]["published"]

    # not private -> PUBLISH_FAILED and dataset stays null
    fake2 = T2.make_fake_kaggle_runner([T2.FEATURE_NPZ_NAME,
                                        T2.OUT_MANIFEST_NAME],
                                       metadata_is_private=False)
    m2 = T2.finalize_from_checkpoint(
        work, runner=fake2, anonymous_status_fn=lambda u: 403, publish=True,
        log=lambda *a, **k: None)
    assert m2["status"] == "PUBLISH_FAILED"
    assert m2["dataset"] is None
    assert m2["publish"]["metadata_is_private"] is False

    # extra file listed -> fail
    fake3 = T2.make_fake_kaggle_runner([T2.FEATURE_NPZ_NAME,
                                        T2.OUT_MANIFEST_NAME],
                                       files_listed=[T2.FEATURE_NPZ_NAME,
                                                     T2.OUT_MANIFEST_NAME,
                                                     "extra.txt"])
    m3 = T2.finalize_from_checkpoint(
        work, runner=fake3, anonymous_status_fn=lambda u: 403, publish=True,
        log=lambda *a, **k: None)
    assert m3["status"] == "PUBLISH_FAILED"

    # anonymous download returns 200 -> fail
    m4 = T2.finalize_from_checkpoint(
        work, runner=T2.make_fake_kaggle_runner(
            [T2.FEATURE_NPZ_NAME, T2.OUT_MANIFEST_NAME]),
        anonymous_status_fn=lambda u: 200, publish=True,
        log=lambda *a, **k: None)
    assert m4["status"] == "PUBLISH_FAILED"
    assert m4["publish"]["anonymous_refused"] is False

    # create rc 1 -> fail
    m5 = T2.finalize_from_checkpoint(
        work, runner=T2.make_fake_kaggle_runner(
            [T2.FEATURE_NPZ_NAME, T2.OUT_MANIFEST_NAME], create_rc=1),
        anonymous_status_fn=lambda u: 403, publish=True,
        log=lambda *a, **k: None)
    assert m5["status"] == "PUBLISH_FAILED"

    # publish disabled -> FINALIZED_NO_PUBLISH, still writes npz + manifest
    m6 = T2.finalize_from_checkpoint(work, publish=False,
                                     log=lambda *a, **k: None)
    assert m6["status"] == "FINALIZED_NO_PUBLISH"
    assert m6["dataset"] is None
    assert (work / "out" / T2.FEATURE_NPZ_NAME).is_file()


def test_publish_files_json_parser():
    names = [{"name": "b.json"}, {"name": "a.npz"}]
    assert T2._parse_files_json(json.dumps(names)) == ["a.npz", "b.json"]
    assert T2._parse_files_json(json.dumps({"files": names})) == [
        "a.npz", "b.json"]
    assert T2._parse_files_json("not json") is None
    assert T2._parse_files_json(json.dumps([{"bad": 1}])) is None
    doc = {"id": "x/y", "nested": {"isPrivate": True}}
    assert T2._find_bool_key(doc, "isprivate") is True
    assert T2._find_bool_key({"is_private": "false"}, "isprivate") is False


# --------------------------------------------------------------------------- #
# Token-shape scan
# --------------------------------------------------------------------------- #
def test_token_shape_scan_detects_and_allowlists():
    fake_hf = "hf" + "_" + ("A" * 24)
    fake_hex40 = "ab" * 20
    fake64 = "cd" * 32
    fake_assign = "KAGGLE_API_TOKEN" + '="' + ("z" * 20) + '"'
    scan = T2.token_shape_scan_texts({
        "a.txt": "token=" + fake_hf,
        "b.txt": "hex " + fake_hex40,
        "c.txt": "sha " + fake64,
        "d.txt": fake_assign,
    })
    assert scan["credential_hits"] == 3
    assert scan["token_files_opened"] is False
    assert scan["allowlisted_hits"] == 0
    assert sorted(h["pattern"] for h in scan["hits"]) == [
        "hex40", "hf_prefix", "token_assignment"]
    assert not any(h["file"] == "c.txt" for h in scan["hits"])  # 64-hex ignored

    scan2 = T2.token_shape_scan_texts({"b.txt": "hex " + fake_hex40},
                                      allowlisted_hex40=[fake_hex40])
    assert scan2["credential_hits"] == 0
    assert scan2["allowlisted_hits"] == 1
    assert scan2["allowlisted_hex40"] == [fake_hex40]
    # a different 40-hex is still a hit
    scan3 = T2.token_shape_scan_texts(
        {"b.txt": "hex " + ("ef" * 20)},
        allowlisted_hex40=[fake_hex40])
    assert scan3["credential_hits"] == 1


def test_token_scan_module_and_test_clean():
    scan = T2.token_shape_scan_paths([MODULE_PATH, TEST_PATH])
    assert scan["credential_hits"] == 0, scan["hits"]
    assert scan["files_scanned"] == 2
    assert scan["token_files_opened"] is False


# --------------------------------------------------------------------------- #
# Dry run + emit of the Colab job script
# --------------------------------------------------------------------------- #
def test_dry_run_record(tmp_path):
    rec = T2.dry_run(tmp_path)
    assert rec["ok"] is True and rec["status"] == "DRY_RUN_OK"
    assert rec["checks"]["metadata_img_id_only"] is True
    assert rec["checks"]["key_normalisation"] is True
    assert rec["checks"]["row_order_alignment"] is True
    assert rec["checks"]["preprocessing_capture"] is True
    assert rec["checks"]["atomic_resume"] is True
    assert rec["checks"]["resume_proof_child_kill"] is True
    assert rec["checks"]["manifest_fields"] is True
    assert rec["checks"]["manifest_aggregate_only"] is True
    assert rec["checks"]["publish_private"] is True
    assert rec["checks"]["labels_read_false"] is True
    assert (tmp_path / "dry_run_record.json").is_file()


def test_emit_job_script_compiles_and_dry_runs(tmp_path):
    rec = T2.emit_job_script(tmp_path, selftest=True)
    assert rec["checks"]["ok"] is True
    assert rec["checks"]["compiles"] is True
    assert rec["checks"]["payload_roundtrip"]["ok"] is True
    assert rec["checks"]["selftest"]["ran"] is True
    assert rec["checks"]["selftest"]["ok"] is True
    job = tmp_path / T2.COLAB_JOB_NAME
    assert job.is_file()
    assert rec["colab_job_sha256"] == T2.sha256_file(job)
    assert rec["module_sha256"] == T2.sha256_file(MODULE_PATH)
    # explicit subprocess dry-run of the emitted script
    p = subprocess.run([sys.executable, str(job), "--dry-run"],
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    docs = []
    for line in p.stdout.splitlines():
        try:
            docs.append(json.loads(line))
        except ValueError:
            pass
    assert any(d.get("status") == "DRY_RUN_OK" and d.get("ok") is True
               for d in docs)
    assert any(d.get("event") == "job_exit" and d.get("rc") == 0 for d in docs)
    assert (tmp_path / "emit_record.json").is_file()
    # token scan over the emitted dir + module + test
    scan = T2.token_shape_scan_paths([tmp_path, MODULE_PATH, TEST_PATH])
    assert scan["credential_hits"] == 0, scan["hits"]


def test_payload_tamper_detected(tmp_path):
    payload = T2.collect_payload(MODULE_PATH)
    text = T2.render_job_script(payload)
    job = tmp_path / "job.py"
    job.write_text(text.replace('"sha256": "', '"sha256": "0', 1),
                   encoding="utf-8")
    rt = T2.payload_roundtrip_check(job, payload)
    assert rt["ok"] is False
