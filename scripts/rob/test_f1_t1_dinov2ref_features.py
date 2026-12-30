#!/usr/bin/env python3
"""Synthetic-fixture tests for p0-fix1-t1 DINOv2-B/14 reference features.

No real dataset, metadata table, image, feature or label file is used here.
All images, metadata rows and embeddings are generated on the fly in a
temporary directory.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_HERE = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location(
    "f1_t1_dinov2ref_features", _HERE / "f1_t1_dinov2ref_features.py")
t1 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(t1)

BANNER = "EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE"
PROTOCOL_BANNER = "Paper 0, frozen protocol v1.0; pre-specified analysis"
STAMP = "RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED"


# --------------------------------------------------------------------------- #
# Synthetic fixtures
# --------------------------------------------------------------------------- #
def make_synthetic_image(seed: int = 0, size: int = 64) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    arr = (128.0 + 45.0 * np.sin(xx / 6.0 + seed * 0.9)
           + 35.0 * np.cos(yy / 8.0 - seed * 0.5)
           + 50.0 * np.exp(-((xx - size * 0.4) ** 2 + (yy - size * 0.6) ** 2)
                           / (2 * (size * 0.2) ** 2)))
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    rgb = np.stack([arr, np.roll(arr, seed % 5 + 1, axis=1),
                    np.roll(arr, seed % 3 + 1, axis=0)], axis=-1)
    return Image.fromarray(rgb)


def make_metadata_bytes(header, rows) -> bytes:
    lines = [",".join(header)]
    lines.extend(",".join(str(x) for x in r) for r in rows)
    return ("\n".join(lines) + "\n").encode("utf-8")


def make_tree(root: Path, ids, filenames, *, img_header_first=True):
    """Write a synthetic mirror tree: metadata.csv + images/<file>."""
    (root / "images").mkdir(parents=True, exist_ok=True)
    header = ["img_id", "diagnostic", "biopsed", "age", "gender",
              "fitspatrick", "region"]
    rows = []
    for i, img in enumerate(ids):
        rows.append([img, "SENTINEL_DIAG_%d" % i, "SENTINEL_BIOPSED",
                     "SENTINEL_AGE", "SENTINEL_GENDER",
                     "SENTINEL_FITZ", "SENTINEL_REGION"])
    if not img_header_first:
        header = header[1:] + [header[0]]
        rows = [r[1:] + [r[0]] for r in rows]
    raw = make_metadata_bytes(header, rows)
    (root / "metadata.csv").write_bytes(raw)
    for i, name in enumerate(filenames):
        p = root / "images" / name
        make_synthetic_image(i).save(p, format="PNG")
    return raw


class FakeSizeDict:
    """Mapping-like object mimicking transformers SizeDict / CropSize."""

    def __init__(self, data):
        self._data = dict(data)

    def keys(self):
        return self._data.keys()

    def __getitem__(self, k):
        return self._data[k]


class FakeProcessor:
    def __init__(self):
        self.do_resize = True
        self.size = FakeSizeDict({"shortest_edge": 256})
        self.do_center_crop = True
        self.crop_size = FakeSizeDict({"height": 224, "width": 224})
        self.do_rescale = True
        self.rescale_factor = 1.0 / 255.0
        self.do_normalize = True
        self.image_mean = [0.485, 0.456, 0.406]
        self.image_std = [0.229, 0.224, 0.225]
        self.do_convert_rgb = True
        self.resample = 3

    def to_dict(self):
        return {
            "do_resize": self.do_resize,
            "size": dict(self.size._data),
            "do_center_crop": self.do_center_crop,
            "crop_size": dict(self.crop_size._data),
            "do_rescale": self.do_rescale,
            "rescale_factor": self.rescale_factor,
            "do_normalize": self.do_normalize,
            "image_mean": tuple(self.image_mean),
            "image_std": tuple(self.image_std),
            "do_convert_rgb": self.do_convert_rgb,
            "resample": self.resample,
        }

    def to_json_string(self):
        return json.dumps(self.to_dict(), sort_keys=True)


# --------------------------------------------------------------------------- #
# Constants and prohibited imports
# --------------------------------------------------------------------------- #
def test_constants_fixed():
    assert t1.BANNER == BANNER
    assert t1.PROTOCOL_BANNER == PROTOCOL_BANNER
    assert t1.STAMP == STAMP
    assert t1.TASK_ID == "p0-fix1-t1"
    assert t1.MODEL_ID == "facebook/dinov2-base"
    assert t1.MODEL_LICENCE == "apache-2.0"
    assert t1.EMBED_DIM == 768
    assert t1.POOLING == "cls_pooler_output"
    assert t1.ROW_ORDER_DESC == "metadata_csv_data_row_order"
    assert t1.EXPECTED_N_IMAGES == 2298
    assert t1.METADATA_BYTES == 316209
    assert t1.METADATA_SHA256 == (
        "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527")
    assert t1.FEATURE_DATASET_REF == "p0author/p0-fix1-feat-dinov2ref"
    assert t1.FEATURE_DATASET_TITLE == "p0-fix1-feat-dinov2ref"
    assert t1.FEATURE_NPZ_NAME == "features_dinov2ref.npz"
    assert t1.OUT_MANIFEST_NAME == "p0f1_manifest.json"
    assert t1.OUT_MANIFEST_NAME == t1.FEATURE_MANIFEST_NAME
    assert t1.MIRROR_DATASET_REF == "p0author/wed4-b3-pad20-mirror"
    assert abs(t1.WALL_CAP_S - 1080.0) < 1e-9
    assert t1.LABELS_READ is False
    assert "CLS" in t1.POOLING_NOTE
    assert t1.KERNEL_SLUG is None


def test_no_forbidden_imports_or_old_refs():
    src = (_HERE / "f1_t1_dinov2ref_features.py").read_text(encoding="utf-8")
    for banned in ("cx10_b3_pooling", "cx11_biopsy_arms", "b3_eval",
                   "openai/clip-vit-base-patch16", "hf.token", "kaggle.token"):
        assert banned not in src


# --------------------------------------------------------------------------- #
# Key normalisation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,expected", [
    ("PAT_1.PNG", "pat_1"),
    ("/some/dir/Pat_2.JPEG", "pat_2"),
    ("dir\\Pat_3.Jpg", "pat_3"),
    ("x.Bmp", "x"),
    ("x.webp", "x"),
    ("x.jpeg", "x"),
    ("x.tif", "x.tif"),
    ("  Pat_4.png ", "pat_4"),
    ("noext", "noext"),
])
def test_norm_img_key(raw, expected):
    assert t1.norm_img_key(raw) == expected


# --------------------------------------------------------------------------- #
# Metadata parsing: img_id only, labels_read false, fail closed
# --------------------------------------------------------------------------- #
def test_parse_reads_only_img_id_and_labels_false():
    ids = ["PAT_010.png", "PAT_002.JPG", "pat_007"]
    raw = make_metadata_bytes(
        ["patient_id", "img_id", "diagnostic", "biopsed", "age", "gender",
         "fitspatrick", "region"],
        [["P1", ids[0], "SENTINEL_DIAG", "SENTINEL_BIOPSED", "SENTINEL_AGE",
          "SENTINEL_GENDER", "SENTINEL_FITZ", "SENTINEL_REGION"],
         ["P2", ids[1], "SENTINEL_DIAG", "SENTINEL_BIOPSED", "SENTINEL_AGE",
          "SENTINEL_GENDER", "SENTINEL_FITZ", "SENTINEL_REGION"],
         ["P3", ids[2], "SENTINEL_DIAG", "SENTINEL_BIOPSED", "SENTINEL_AGE",
          "SENTINEL_GENDER", "SENTINEL_FITZ", "SENTINEL_REGION"]])
    parsed = t1.parse_metadata_img_id_order(
        raw, expected_bytes=None, expected_sha256=None)
    assert parsed["keys"] == ["pat_010", "pat_002", "pat_007"]
    assert parsed["n_rows"] == 3
    assert parsed["n_unique_keys"] == 3
    assert parsed["columns_read"] == ["img_id"]
    assert parsed["labels_read"] is False
    blob = json.dumps(parsed)
    for sentinel in ("SENTINEL", "diagnostic", "biopsed", "fitspatrick"):
        assert sentinel not in blob


def test_parse_pins_fail_closed():
    raw = make_metadata_bytes(["img_id"], [["a.png"]])
    with pytest.raises(t1.FeatureError) as e1:
        t1.parse_metadata_img_id_order(raw, expected_bytes=999999,
                                       expected_sha256=None)
    assert e1.value.code == "metadata_bytes_mismatch"
    with pytest.raises(t1.FeatureError) as e2:
        t1.parse_metadata_img_id_order(raw, expected_bytes=None,
                                       expected_sha256="0" * 64)
    assert e2.value.code == "metadata_sha256_mismatch"


def test_parse_missing_img_id_and_duplicate_column_raise():
    raw = make_metadata_bytes(["foo", "bar"], [["1", "2"]])
    with pytest.raises(t1.FeatureError) as e1:
        t1.parse_metadata_img_id_order(raw, expected_bytes=None,
                                       expected_sha256=None)
    assert e1.value.code == "metadata_img_id_missing"
    raw2 = make_metadata_bytes(["img_id", "img_id"], [["a.png", "b.png"]])
    with pytest.raises(t1.FeatureError) as e2:
        t1.parse_metadata_img_id_order(raw2, expected_bytes=None,
                                       expected_sha256=None)
    assert e2.value.code == "metadata_img_id_duplicate_column"


def test_parse_duplicate_key_and_ragged_row_raise():
    raw = make_metadata_bytes(["img_id"], [["A.png"], ["a.jpg"]])
    with pytest.raises(t1.FeatureError) as e1:
        t1.parse_metadata_img_id_order(raw, expected_bytes=None,
                                       expected_sha256=None)
    assert e1.value.code == "metadata_duplicate_image_key"
    raw2 = make_metadata_bytes(["img_id", "x"], [["a.png"]])
    with pytest.raises(t1.FeatureError) as e2:
        t1.parse_metadata_img_id_order(raw2, expected_bytes=None,
                                       expected_sha256=None)
    assert e2.value.code == "metadata_ragged_row"


# --------------------------------------------------------------------------- #
# Row-order alignment and join fail-closed
# --------------------------------------------------------------------------- #
def test_join_row_order_alignment(tmp_path):
    ids = ["PAT_C.png", "PAT_A.png", "PAT_B.png"]
    names = ["pat_a.png", "pat_b.png", "pat_c.png"]
    make_tree(tmp_path, ids, names)
    tree = t1.discover_mirror_tree(tmp_path)
    parsed = t1.parse_metadata_img_id_order(
        Path(tmp_path / "metadata.csv").read_bytes(),
        expected_bytes=None, expected_sha256=None)
    counts, ordered = t1.join_images_in_row_order(
        parsed["keys"], tree["image_paths"], expected_n=3)
    assert counts["n_images"] == 3
    assert counts["n_unjoined"] == 0
    assert [Path(p).name for p in ordered] == [
        "pat_c.png", "pat_a.png", "pat_b.png"]
    assert tree["metadata_path"].endswith("metadata.csv")


def test_join_fail_closed(tmp_path):
    keys = ["a", "b"]
    paths = [str(tmp_path / "a.png")]
    with pytest.raises(t1.FeatureError) as e1:
        t1.join_images_in_row_order(keys, paths, expected_n=2)
    assert e1.value.code == "join_fail_closed"
    assert e1.value.detail["n_unjoined"] == 1
    paths = [str(tmp_path / "a.png"), str(tmp_path / "b.png"),
             str(tmp_path / "c.png")]
    with pytest.raises(t1.FeatureError) as e2:
        t1.join_images_in_row_order(keys, paths, expected_n=2)
    assert e2.value.code == "join_fail_closed"
    assert e2.value.detail["n_metadata_without_image"] == 1
    paths = [str(tmp_path / "a.png"), str(tmp_path / "A.jpg")]
    with pytest.raises(t1.FeatureError) as e3:
        t1.join_images_in_row_order(["a"], paths, expected_n=1)
    assert e3.value.code == "join_fail_closed"


def test_discover_mirror_tree_fail_closed(tmp_path):
    make_tree(tmp_path, ["a.png"], ["a.png"])
    tree = t1.discover_mirror_tree(tmp_path)
    assert len(tree["image_paths"]) == 1
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "metadata.csv").write_bytes(b"img_id\nx.png\n")
    with pytest.raises(t1.FeatureError) as e:
        t1.discover_mirror_tree(tmp_path)
    assert e.value.code == "mirror_metadata_count"


def test_stub_row_order_end_to_end(tmp_path):
    ids = ["PAT_B.png", "PAT_A.png", "PAT_C.png"]
    names = ["pat_a.png", "pat_b.png", "pat_c.png"]
    make_tree(tmp_path, ids, names)
    tree = t1.discover_mirror_tree(tmp_path)
    parsed = t1.parse_metadata_img_id_order(
        (tmp_path / "metadata.csv").read_bytes(),
        expected_bytes=None, expected_sha256=None)
    _, ordered = t1.join_images_in_row_order(
        parsed["keys"], tree["image_paths"], expected_n=3)
    res = t1.encode_images_resumable(
        ordered, tmp_path / "state",
        lambda imgs: t1.stub_encode_images(imgs, dim=t1.EMBED_DIM),
        load_fn=t1.load_rgb_image, dim=t1.EMBED_DIM, batch_size=2,
        projection_min_batches=10 ** 9)
    direct_b = t1.stub_encode_images([t1.load_rgb_image(ordered[0])])
    direct_a = t1.stub_encode_images([t1.load_rgb_image(ordered[1])])
    assert np.array_equal(res["embed"][0], direct_b[0])
    assert np.array_equal(res["embed"][1], direct_a[0])
    assert res["embed"].shape == (3, t1.EMBED_DIM)
    assert res["embed"].dtype == np.float32


# --------------------------------------------------------------------------- #
# Preprocessing config capture (DINOv2 reference defaults)
# --------------------------------------------------------------------------- #
def test_capture_preprocessing_verbatim():
    pp = t1.capture_preprocessing(FakeProcessor())
    r = pp["resolved"]
    assert r["resize_shortest_edge"] == 256
    assert r["crop_size"] == {"height": 224, "width": 224}
    assert abs(r["rescale_factor"] - 1.0 / 255.0) < 1e-12
    assert r["do_resize"] and r["do_center_crop"] and r["do_rescale"]
    assert r["do_normalize"] and r["do_convert_rgb"]
    assert len(r["image_mean"]) == 3 and len(r["image_std"]) == 3
    assert pp["config_verbatim"]["size"] == {"shortest_edge": 256}
    assert json.loads(pp["config_json_verbatim"])["crop_size"] == {
        "height": 224, "width": 224}
    json.dumps(pp)
    checks = t1.preprocessing_checks(pp)
    assert checks == {
        "resize_shortest_edge_256": True,
        "center_crop_224": True,
        "rescale_1_255": True,
        "imagenet_mean": True,
        "imagenet_std": True,
        "size_present": True,
    }


# --------------------------------------------------------------------------- #
# Atomic per-batch checkpointing and resume
# --------------------------------------------------------------------------- #
def test_batch_checkpoint_atomic_roundtrip(tmp_path):
    emb = np.arange(4 * t1.EMBED_DIM, dtype=np.float32).reshape(
        4, t1.EMBED_DIM)
    sha = t1.write_batch_checkpoint(tmp_path, 0, 4, emb)
    assert isinstance(sha, str) and len(sha) == 64
    path = t1.batch_checkpoint_path(tmp_path, 0, 4)
    assert path.exists()
    assert not Path(str(path) + ".tmp").exists()
    rec = t1.read_batch_checkpoint(path)
    assert rec["start"] == 0 and rec["end"] == 4
    assert np.array_equal(rec["embed"], emb)


def test_checkpoint_corrupt_and_shape_rejected(tmp_path):
    ranges = [(0, 4), (4, 8), (8, 10)]
    good = np.ones((4, t1.EMBED_DIM), dtype=np.float32)
    t1.write_batch_checkpoint(tmp_path, 0, 4, good)
    (tmp_path / "batch_000004_000008.npz").write_bytes(b"not an npz")
    bad = np.ones((3, t1.EMBED_DIM), dtype=np.float32)
    with open(tmp_path / "batch_000008_000010.npz", "wb") as fh:
        np.savez(fh, start=np.array(8), end=np.array(10), embed=bad)
    done, n_corrupt = t1.load_completed_batches(tmp_path, ranges)
    assert sorted(done.keys()) == [0]
    assert n_corrupt == 2
    embed, covered = t1.assemble_embed(done, ranges, 10)
    assert int(covered[:4].sum()) == 4
    assert int(covered[4:].sum()) == 0
    assert np.array_equal(embed[:4], good)


def test_resumable_encoding_equals_one_shot(tmp_path):
    items = t1.synthetic_pil_images(10, size=32)
    fn = lambda batch: t1.stub_encode_images(batch, dim=t1.EMBED_DIM)  # noqa: E731
    ref = t1.encode_images_resumable(
        items, tmp_path / "s1", fn, load_fn=lambda x: x,
        dim=t1.EMBED_DIM, batch_size=4, projection_min_batches=10 ** 9)
    state2 = tmp_path / "s2"
    t1.write_batch_checkpoint(state2, 0, 4, ref["embed"][:4])
    res = t1.encode_images_resumable(
        items, state2, fn, load_fn=lambda x: x,
        dim=t1.EMBED_DIM, batch_size=4, projection_min_batches=10 ** 9)
    assert res["n_batches_skipped"] == 1
    assert res["n_batches_computed"] == 2
    assert res["n_batches_total"] == 3
    assert res["n_done"] == 10 and res["n_failed"] == 0
    assert np.array_equal(res["embed"], ref["embed"])


def test_kill_restart_resume_proof(tmp_path):
    rp = t1.synthetic_resume_proof(tmp_path / "proof")
    assert rp["ok"] is True
    assert rp["kill_rc"] == 137
    assert rp["checkpoints_after_kill"] == 1
    assert rp["no_final_after_kill"] is True
    assert rp["resumed_batches_skipped"] == 1
    assert rp["resumed_batches_computed"] == 2
    assert rp["resumed_n_done"] == 10
    assert rp["exact_match"] is True
    assert rp["reference_embed_sha256"] == rp["resumed_embed_sha256"]


def test_projection_over_cap_stops(tmp_path):
    items = t1.synthetic_pil_images(24, size=32)

    class Clock:
        t = 0.0

        def __call__(self):
            return self.t

    clock = Clock()

    def slow_fn(batch):
        clock.t += 0.5
        return t1.stub_encode_images(batch, dim=t1.EMBED_DIM)

    with pytest.raises(t1.FeatureError) as e:
        t1.encode_images_resumable(
            items, tmp_path / "state", slow_fn,
            load_fn=lambda x: x, dim=t1.EMBED_DIM, batch_size=4,
            t_kernel_start=0.0, wall_cap_s=2.0, reserve_s=0.0,
            projection_min_batches=1, clock=clock)
    assert e.value.code == "projected_over_cap", e.value.detail
    assert e.value.detail["projected_total_s"] == 3.0
    assert len(list((tmp_path / "state").glob("batch_*.npz"))) == 1


def test_deadline_reached_and_failure_counts(tmp_path):
    items = t1.synthetic_pil_images(8, size=32)
    fn = lambda batch: t1.stub_encode_images(batch, dim=t1.EMBED_DIM)  # noqa: E731
    with pytest.raises(t1.FeatureError) as e0:
        t1.encode_images_resumable(
            items, tmp_path / "d", fn, load_fn=lambda x: x,
            dim=t1.EMBED_DIM, batch_size=4, deadline_ts=0.0)
    assert e0.value.code == "wall_cap_reached"

    def bad_load(x):
        if x is items[5]:
            raise ValueError("corrupt")
        return x
    with pytest.raises(t1.FeatureError) as e1:
        t1.encode_images_resumable(
            items, tmp_path / "d2", fn, load_fn=bad_load,
            dim=t1.EMBED_DIM, batch_size=4, projection_min_batches=10 ** 9)
    assert e1.value.code == "image_load_failed"
    assert e1.value.detail["n_failed"] == 1

    calls = {"n": 0}

    def bad_encode(batch):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return t1.stub_encode_images(batch, dim=t1.EMBED_DIM)
    with pytest.raises(t1.FeatureError) as e2:
        t1.encode_images_resumable(
            items, tmp_path / "d3", bad_encode, load_fn=lambda x: x,
            dim=t1.EMBED_DIM, batch_size=4, projection_min_batches=10 ** 9)
    assert e2.value.code == "encode_batch_failed"
    assert e2.value.detail["n_failed"] == 4
    assert len(list((tmp_path / "d3").glob("batch_*.npz"))) == 1


# --------------------------------------------------------------------------- #
# features_dinov2ref.npz and aggregate-only manifest
# --------------------------------------------------------------------------- #
def test_write_feature_npz_roundtrip(tmp_path):
    embed = np.random.default_rng(0).standard_normal(
        (5, t1.EMBED_DIM)).astype(np.float32)
    out = tmp_path / "features_dinov2ref.npz"
    meta = t1.write_feature_npz(
        out, embed, n_done=5, n_failed=0, model_id=t1.MODEL_ID,
        hf_revision="rev_test_0001", weight_file="model.safetensors",
        weight_sha256="b" * 64,
        preprocessing={"resolved": {}, "config_verbatim": {}},
        library_versions_dict={"numpy": "x"}, gpu_type="Tesla T4")
    assert meta["name"] == "features_dinov2ref.npz"
    assert meta["bytes"] == out.stat().st_size
    assert meta["sha256"] == t1.sha256_file(out)
    with np.load(out, allow_pickle=False) as z:
        assert sorted(z.files) == sorted(t1.FEATURE_NPZ_MEMBERS)
        assert z["embed"].shape == (5, t1.EMBED_DIM)
        assert z["embed"].dtype == np.float32
        assert int(z["n_done"]) == 5
        assert int(z["n_failed"]) == 0
        assert int(z["dim"]) == t1.EMBED_DIM
        assert str(z["model_id"]) == t1.MODEL_ID
        assert str(z["weight_file"]) == "model.safetensors"
        assert str(z["pooling"]) == "cls_pooler_output"
        assert str(z["row_order"]) == "metadata_csv_data_row_order"
        assert str(z["banner"]) == BANNER
        assert str(z["stamp"]) == STAMP
        assert str(z["task"]) == "p0-fix1-t1"
        id_keys = {"img_id", "img_ids", "image_key", "image_keys",
                   "image_path", "image_paths", "patient_id", "patient_ids",
                   "diagnostic", "biopsed", "age", "gender", "fitspatrick",
                   "region"}
        assert not (set(z.files) & id_keys)


def test_aggregate_only_check():
    good = t1.base_manifest(kernel_slug="hd-canary")
    good.update({
        "n_images": 2298, "n_done": 2298, "n_failed": 0,
        "weight_file": "model.safetensors",
        "weight_files": [{"name": "model.safetensors", "bytes": 1,
                          "sha256": "c" * 64}],
        "feature_npz_members": sorted(t1.FEATURE_NPZ_MEMBERS),
        "preprocessing": {"resolved": {"image_mean": [0.1, 0.2, 0.3]}},
        "dataset": {"slug": t1.FEATURE_DATASET_REF,
                    "private_metadata": True},
    })
    assert good["labels_read"] is False
    assert good["columns_read"] == ["img_id"]
    assert good["protocol_banner"] == PROTOCOL_BANNER
    assert t1.aggregate_only_problems(good) == []
    bad = json.loads(json.dumps(good))
    bad["img_ids"] = ["x"]
    assert t1.aggregate_only_problems(bad)
    bad2 = json.loads(json.dumps(good))
    bad2["embed"] = np.zeros((2, 2))
    assert len(t1.aggregate_only_problems(bad2)) >= 1
    assert len(t1.aggregate_only_problems({"nested": {"patient_id": 1}})) == 1


def test_required_manifest_fields_present_in_template_record():
    req = t1.required_manifest_fields()
    for key in ("model_id", "hf_revision", "weight_file", "weight_sha256",
                "preprocessing", "n_images", "n_done", "n_failed",
                "labels_read", "banner", "stamp", "dataset", "timing"):
        assert key in req
    src = (_HERE / "f1_t1_dinov2ref_features.py").read_text(encoding="utf-8")
    for key in ("hf_revision", "weight_file", "weight_sha256",
                "preprocessing", "labels_read", "synthetic_resume_proof",
                "out_manifest"):
        if key == "out_manifest":
            assert "p0f1_manifest.json" in src
        else:
            assert key in src


# --------------------------------------------------------------------------- #
# Private dataset publish path
# --------------------------------------------------------------------------- #
def test_feature_dataset_metadata_private():
    meta = t1.feature_dataset_metadata()
    assert meta["isPrivate"] is True
    assert meta["id"] == t1.FEATURE_DATASET_REF
    assert meta["title"] == t1.FEATURE_DATASET_TITLE
    assert BANNER in meta["description"] and STAMP in meta["description"]
    assert PROTOCOL_BANNER in meta["description"]
    assert isinstance(meta["licenses"], list)
    json.dumps(meta)


def test_publish_create_stages_private_files(tmp_path):
    src_npz = tmp_path / "features_dinov2ref.npz"
    src_npz.write_bytes(b"npz-bytes")
    src_man = tmp_path / "p0f1_manifest.json"
    src_man.write_text('{"labels_read": false}')
    staging = tmp_path / "staging"
    calls = []

    def fake_runner(args, timeout=240):
        calls.append(list(args))
        return {"returncode": 0,
                "stdout": "Starting to create dataset\n"
                          "Dataset version is being created. Please monitor.",
                "stderr": ""}

    rec = t1.publish_feature_dataset(
        staging, t1.FEATURE_DATASET_REF, t1.FEATURE_DATASET_TITLE,
        [str(src_npz), str(src_man)], created=False, runner=fake_runner)
    assert rec["ok"] is True and rec["action"] == "create"
    assert rec["created"] is True and rec["version"] == 1
    assert calls[0][:4] == ["datasets", "create", "-p", str(staging)]
    assert "--dir-mode" in calls[0] and "zip" in calls[0]
    assert sorted(rec["staged_files"]) == [
        "features_dinov2ref.npz", "p0f1_manifest.json"]
    meta = json.loads((staging / "dataset-metadata.json").read_text())
    assert meta["isPrivate"] is True
    assert sorted(p.name for p in staging.iterdir()) == [
        "dataset-metadata.json", "features_dinov2ref.npz",
        "p0f1_manifest.json"]
    assert all("token" not in a.lower() for a in calls[0])


def test_publish_version_fallback_and_failure(tmp_path):
    src = tmp_path / "features_dinov2ref.npz"
    src.write_bytes(b"x")
    staging = tmp_path / "staging"
    seq = [
        {"returncode": 1, "stdout": "dataset already exists", "stderr": ""},
        {"returncode": 0,
         "stdout": "Dataset version 2 successfully created", "stderr": ""},
    ]

    def fake_runner(args, timeout=240):
        return seq.pop(0)

    rec = t1.publish_feature_dataset(
        staging, t1.FEATURE_DATASET_REF, t1.FEATURE_DATASET_TITLE,
        [str(src)], created=False, runner=fake_runner)
    assert rec["ok"] is True and rec["action"] == "version"
    assert rec["created"] is False and rec["version"] == 2

    staging2 = tmp_path / "staging2"
    rec2 = t1.publish_feature_dataset(
        staging2, t1.FEATURE_DATASET_REF, t1.FEATURE_DATASET_TITLE,
        [str(src)], created=False,
        runner=lambda args, timeout=240: {
            "returncode": 1, "stdout": "", "stderr": "error nope"})
    assert rec2["ok"] is False


def test_publish_receipt_redacts_token_shapes(tmp_path):
    src = tmp_path / "features_dinov2ref.npz"
    src.write_bytes(b"x")
    fake_tok = "hf_" + "A" * 24
    rec = t1.publish_feature_dataset(
        tmp_path / "staging", t1.FEATURE_DATASET_REF, t1.FEATURE_DATASET_TITLE,
        [str(src)], created=False,
        runner=lambda args, timeout=240: {
            "returncode": 1, "stdout": "oh no " + fake_tok,
            "stderr": "error"})
    assert fake_tok not in json.dumps(rec)
    assert "<redacted>" in rec["stdout_tail"]


# --------------------------------------------------------------------------- #
# Kernel emit / dry-run / metadata / finalize / token scan
# --------------------------------------------------------------------------- #
def test_emit_kernel_compiles_and_metadata(tmp_path):
    rec = t1.emit_kernel(tmp_path / "kernel", slug="hd-canary")
    kdir = tmp_path / "kernel"
    assert (kdir / "main.py").is_file()
    assert (kdir / "kernel-metadata.json").is_file()
    compile((kdir / "main.py").read_text(), "main.py", "exec")
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is True
    assert meta["kernel_type"] == "script"
    assert meta["language"] == "python"
    assert meta["dataset_sources"] == ["p0author/wed4-b3-pad20-mirror"]
    assert meta["kernel_sources"] == []
    assert meta["competition_sources"] == []
    assert meta["id"] == "p0author/hd-canary"
    assert meta["title"] == "hd-canary"
    assert meta["session_timeout_seconds"] == t1.KERNEL_TIMEOUT_S
    assert rec["compile_ok"] is True
    assert rec["payload_pins"][t1.PAYLOAD_REL]["sha256"] == t1.sha256_file(
        _HERE / "f1_t1_dinov2ref_features.py")
    rt = t1.payload_roundtrip_check(kdir / "main.py")
    assert rt["ok"] is True


def test_boot_selftest_of_emitted_main(tmp_path):
    kdir = tmp_path / "kernel"
    t1.emit_kernel(kdir, slug="hd-canary")
    res = t1.boot_selftest(kdir / "main.py")
    assert res["ok"] is True
    assert res["kernel_slug"] == "hd-canary"
    assert res["payload_sha256"] == t1.sha256_file(
        _HERE / "f1_t1_dinov2ref_features.py")


def test_dry_run_passes_all_checks(tmp_path):
    rec = t1.dry_run(tmp_path / "run", slug="hd-canary")
    c = rec["checks"]
    assert c["ok"] is True
    assert c["compiles"] is True
    assert c["is_private"] is True
    assert c["enable_gpu"] is True
    assert c["enable_tpu"] is False
    assert c["enable_internet"] is True
    assert c["kernel_type"] == "script"
    assert c["language"] == "python"
    assert c["dataset_sources"] == ["p0author/wed4-b3-pad20-mirror"]
    assert c["kernel_sources"] == []
    assert c["competition_sources"] == []
    assert c["payload_roundtrip"]["ok"] is True
    assert c["boot_selftest"]["ok"] is True
    assert c["token_scan"]["credential_hits"] == 0
    assert c["token_scan"]["token_files_opened"] is False
    assert (tmp_path / "run" / "build_record.json").is_file()
    saved = json.loads(
        (tmp_path / "run" / "build_record.json").read_text())
    assert saved["checks"]["ok"] is True
    assert saved["banner"] == BANNER and saved["stamp"] == STAMP
    assert saved["task"] == "p0-fix1-t1"


def test_finalize_manifest_fields():
    pulled = t1.base_manifest(kernel_slug="hd-canary")
    pulled["dataset"] = {"slug": t1.FEATURE_DATASET_REF,
                         "private_metadata": True}
    pulled["n_images"] = 2298
    out = t1.finalize_manifest(
        pulled, kernel_slug="hd-canary", kernel_version=3,
        dataset_verified_private=True,
        dataset_verified_utc="2026-12-20T15:00:00Z")
    assert out["kernel_slug"] == "hd-canary"
    assert out["kernel_version"] == 3
    assert out["dataset"]["verified_private"] is True
    assert out["dataset"]["verified_utc"] == "2026-12-20T15:00:00Z"
    assert pulled["kernel_version"] is None
    assert "verified_private" not in pulled["dataset"]


def test_finalize_cli_writes_output(tmp_path):
    pulled_path = tmp_path / "pulled.json"
    pulled_path.write_text(json.dumps(
        {"dataset": {"slug": t1.FEATURE_DATASET_REF},
         "status": "COMPLETE"}))
    out_path = tmp_path / "out.json"
    rc = t1.main(["--finalize", "--pulled", str(pulled_path),
                  "--out", str(out_path), "--kernel-slug", "hd-canary",
                  "--kernel-version", "7", "--dataset-verified-private",
                  "true"])
    assert rc == 0
    out = json.loads(out_path.read_text())
    assert out["kernel_version"] == 7
    assert out["dataset"]["verified_private"] is True


def test_token_scan_detects_and_clean(tmp_path):
    fake_tok = "hf_" + "B" * 24
    scan_bad = t1.token_shape_scan_texts({"x.txt": "prefix " + fake_tok})
    assert scan_bad["credential_hits"] == 1
    assert scan_bad["token_files_opened"] is False
    fake_sha = "d" * 40
    scan_hex_bad = t1.token_shape_scan_texts({"x.json": fake_sha})
    assert scan_hex_bad["credential_hits"] == 1
    scan_hex_ok = t1.token_shape_scan_texts(
        {"x.json": fake_sha}, allowlist=[fake_sha])
    assert scan_hex_ok["credential_hits"] == 0
    assert scan_hex_ok["allowed_public_pin_hits"] == 1
    scan_ok = t1.token_shape_scan_texts({
        "a.py": "print('hello')",
        "b.json": json.dumps({"sha256": "c" * 64}),
    })
    assert scan_ok["credential_hits"] == 0
    p = tmp_path / "clean.py"
    p.write_text("x = 1\n")
    out = tmp_path / "token_scan.json"
    rc = t1.main(["--token-scan", "--scan-paths", str(p),
                  "--scan-out", str(out)])
    assert rc == 0
    assert json.loads(out.read_text())["credential_hits"] == 0


def test_resume_proof_child_cli_entry(tmp_path):
    p = subprocess.run(
        [sys.executable, str(_HERE / "f1_t1_dinov2ref_features.py"),
         "--resume-proof-child", str(tmp_path / "child")],
        capture_output=True, text=True, timeout=120)
    assert p.returncode == 0
    res = json.loads((tmp_path / "child" / "child_result.json").read_text())
    assert res["n_done"] == 10
    assert res["n_batches_computed"] == 3
    assert res["n_batches_skipped"] == 0
