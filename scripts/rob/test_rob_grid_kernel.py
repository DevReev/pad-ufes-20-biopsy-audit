#!/usr/bin/env python3
"""test_rob_grid_kernel.py -- synthetic-fixture tests for the grid kernel emitter.

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Synthetic fixtures only: no real dataset, metadata, image, features or label
table is read; the local kernel smoke uses a tiny synthetic input tree.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import py_compile
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rob_engine as E  # noqa: E402
import rob_grid_kernel as K  # noqa: E402


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _make_protocol_and_freeze(tmp_path, matching=True):
    pp = tmp_path / "PROTOCOL.md"
    pp.write_text("# protocol v-test\nfrozen text\n", encoding="utf-8")
    psha = E.sha256_file(pp)
    fp = tmp_path / "FREEZE.txt"
    if matching:
        fp.write_text("frozen_utc 2026-12-20\nsha256 " + psha + "\n",
                      encoding="utf-8")
    return pp, fp, psha


def _synthetic_setup(tmp_path, n_pos=8, n_neg=8, dim=3, seed=0, signal=0.25,
                     max_iter=120, n_boot=20, wall_cap_s=300.0,
                     name="testbb", salt="b3-fold", pooling="max",
                     salts=None, poolings=None, protocol_boot_n=None,
                     per_config_bootstrap=None):
    rng = np.random.default_rng(seed)
    rows = []
    feats = []
    for pi in range(n_pos + n_neg):
        pid = "K%04d" % pi
        positive = pi < n_pos
        diag = "BCC" if positive else "ACK"
        n_img = 1 + (pi % 2)
        biopsied = (pi % 3 != 0)
        for j in range(n_img):
            rows.append((pid, "%s_%d" % (pid, j), diag,
                         "True" if biopsied else "False"))
            feats.append(rng.normal(size=dim)
                         + (signal if positive else -signal))
    in_root = tmp_path / "input"
    mirror = in_root / "wed4-b3-pad20-mirror"
    mirror.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["patient_id", "lesion_id", "img_id", "diagnostic", "biopsed"])
    for pid, iid, diag, bio in rows:
        w.writerow([pid, "L1", iid, diag, bio])
    csv_bytes = buf.getvalue().encode("utf-8")
    (mirror / "metadata.csv").write_bytes(csv_bytes)
    feat_dir = in_root / "p0-rob-feat-test"
    feat_dir.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(feats, dtype=np.float32)
    n_images = int(arr.shape[0])
    npz_path = feat_dir / "embed.npz"
    np.savez(npz_path, embed=arr)
    cfg = {
        "name": name,
        "dim": dim,
        "feature_key": "embed",
        "feature_file_glob": ["p0-rob-feat-test/embed.npz"],
        "dataset_sources": [K.MIRROR_DATASET_REF],
        "kernel_sources": [],
        "expected_shape": [n_images, dim],
        "file_sha256": E.sha256_file(npz_path),
        "file_bytes": int(npz_path.stat().st_size),
        "session_timeout_seconds": 600,
        "wall_cap_s": float(wall_cap_s),
        "n_boot": int(n_boot),
        "seed": 0,
        "alpha": 0.05,
        "salts": ([salt] if salts is None else list(salts)),
        "poolings": ([pooling] if poolings is None else list(poolings)),
        "max_iter": int(max_iter),
    }
    if protocol_boot_n is not None:
        cfg["protocol_boot_n"] = int(protocol_boot_n)
    if per_config_bootstrap is not None:
        cfg["per_config_bootstrap"] = bool(per_config_bootstrap)
    embed = K.build_embed(
        cfg, protocol_sha256="1" * 64, freeze_sha256="1" * 64,
        kernel_slug="test-slug",
        metadata_pins={"bytes": len(csv_bytes),
                       "sha256": _sha_text(csv_bytes.decode("utf-8"))},
        enforce_pins=False, synthetic=True, freeze_verified=False)
    out_dir = tmp_path / "out"
    priv_dir = tmp_path / "private_scores"
    env = {
        "ROB_ALLOW_LOCAL": "1",
        "ROB_INPUT_ROOT": str(in_root),
        "ROB_OUT_DIR": str(out_dir),
        "ROB_PRIVATE_DIR": str(priv_dir),
        "ROB_WORKERS": "1",
    }
    return {
        "in_root": in_root, "out_dir": out_dir, "private_dir": priv_dir,
        "cfg": cfg, "embed": embed, "env": env, "csv_bytes": csv_bytes,
        "npz_path": npz_path, "n_images": n_images, "rows": rows,
        "cid": E.config_id_of(name, salt, pooling),
    }


# --------------------------------------------------------------------------- #
# Backbone config, grid enumeration, kernel metadata
# --------------------------------------------------------------------------- #
def test_validate_backbone_config_and_22_config_grid():
    cfg = K.validate_backbone_config(K.dinov2_backbone_config())
    assert cfg["name"] == "dinov2" and cfg["dim"] == 768
    assert cfg["session_timeout_seconds"] <= 2700
    assert cfg["wall_cap_s"] <= cfg["session_timeout_seconds"]
    assert cfg["max_iter"] == E.MAX_ITER
    assert cfg["gtol"] == E.GTOL and cfg["ftol"] == E.FTOL
    wave = K.enumerate_grid_configs(cfg)
    assert len(wave) == 22
    ids = [c["config_id"] for c in wave]
    assert len(set(ids)) == 22
    assert ids[0] == "dinov2__b3-fold__max"
    assert ids[1] == "dinov2__b3-fold__mean"
    assert ids[-1] == "dinov2__p0-split-10__mean"
    assert ids[20] == "dinov2__p0-split-10__max"
    salts_seen = []
    for c in wave:
        assert c["config_id"] == "%s__%s__%s" % (
            c["backbone"], c["salt"], c["pooling"])
        if c["salt"] not in salts_seen:
            salts_seen.append(c["salt"])
    assert salts_seen == list(E.SALTS)
    assert {c["pooling"] for c in wave} == {"max", "mean"}

    bad = [
        ("missing", {"name": "x"}),
        ("dim0", dict(K.dinov2_backbone_config(), dim=0)),
        ("ds", dict(K.dinov2_backbone_config(), dataset_sources=[])),
        ("timeout", dict(K.dinov2_backbone_config(),
                         session_timeout_seconds=2701)),
        ("wall", dict(K.dinov2_backbone_config(), wall_cap_s=9999.0)),
        ("salts", dict(K.dinov2_backbone_config(), salts=["ad-hoc"])),
        ("dupsalts", dict(K.dinov2_backbone_config(),
                          salts=["b3-fold", "b3-fold"])),
        ("pool", dict(K.dinov2_backbone_config(), poolings=["median"])),
        ("sha", dict(K.dinov2_backbone_config(), file_sha256="xyz")),
        ("shape", dict(K.dinov2_backbone_config(), expected_shape=[2298, 7])),
        ("alpha", dict(K.dinov2_backbone_config(), alpha=1.5)),
        ("n_boot", dict(K.dinov2_backbone_config(), n_boot=0)),
    ]
    for label, c in bad:
        try:
            K.validate_backbone_config(c)
            raise AssertionError("invalid config accepted: %s" % label)
        except E.EvalError as exc:
            assert exc.code.startswith("backbone_config"), (label, exc.code)


def test_kernel_metadata_flags():
    cfg = K.validate_backbone_config(K.dinov2_backbone_config())
    meta = K.kernel_metadata("test-slug", cfg)
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is False
    assert meta["kernel_type"] == "script"
    assert meta["language"] == "python"
    assert meta["session_timeout_seconds"] <= 2700
    assert meta["id"] == K.USER + "/test-slug"
    assert meta["title"] == "test-slug"
    assert meta["dataset_sources"] == cfg["dataset_sources"]
    assert meta["kernel_sources"] == cfg["kernel_sources"]
    assert meta["competition_sources"] == []
    assert meta["code_file"] == "main.py"


# --------------------------------------------------------------------------- #
# Emitter, payload roundtrip and freeze gate
# --------------------------------------------------------------------------- #
def test_emit_kernel_payload_and_freeze_gate(tmp_path):
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    cfg = K.dinov2_backbone_config()
    kdir = tmp_path / "kernel"
    rec = K.emit_kernel(kdir, backbone_cfg=cfg, kernel_slug="slug",
                        protocol_path=pp, freeze_path=fp)
    assert (kdir / "main.py").is_file()
    assert (kdir / "kernel-metadata.json").is_file()
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False and meta["enable_internet"] is False
    assert meta["kernel_type"] == "script" and meta["language"] == "python"
    assert meta["session_timeout_seconds"] <= 2700
    assert meta["id"] == K.USER + "/slug" and meta["title"] == "slug"
    pins = rec["embed_pins"]
    assert pins["freeze_verified"] is True and pins["synthetic"] is False
    assert pins["protocol_sha256"] == psha
    assert pins["freeze_sha256"] == psha
    assert pins["enforce_pins"] is True
    assert pins["metadata_pins"] == {"bytes": K.METADATA_BYTES,
                                     "sha256": K.METADATA_SHA256}
    assert pins["n_configs"] == 22
    assert len(rec["config_ids"]) == 22
    rt = K.payload_roundtrip_check(rec)
    assert rt["ok"] is True
    assert rt["files"]["rob_engine.py"]["sha256"] == \
        E.sha256_file(HERE / "rob_engine.py")
    assert rt["files"]["rob_grid_kernel.py"]["sha256"] == \
        E.sha256_file(HERE / "rob_grid_kernel.py")
    text = (kdir / "main.py").read_text()
    assert K.BANNER in text and K.STAMP in text
    with tempfile.TemporaryDirectory() as td:
        py_compile.compile(str(kdir / "main.py"),
                           cfile=str(Path(td) / "main.pyc"), doraise=True)
    # missing FREEZE.txt refuses and writes nothing
    kdir2 = tmp_path / "kernel_missing_freeze"
    try:
        K.emit_kernel(kdir2, backbone_cfg=cfg, kernel_slug="slug",
                      protocol_path=pp, freeze_path=tmp_path / "NOPE.txt")
        raise AssertionError("missing freeze accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_missing"
    assert not (kdir2 / "main.py").exists()
    # wrong recorded sha refuses
    fp_bad = tmp_path / "FREEZE_bad.txt"
    fp_bad.write_text("0" * 64 + "\n", encoding="utf-8")
    try:
        K.emit_kernel(tmp_path / "k_bad", backbone_cfg=cfg,
                      kernel_slug="slug", protocol_path=pp,
                      freeze_path=fp_bad)
        raise AssertionError("wrong freeze accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_sha256_mismatch"
    assert not (tmp_path / "k_bad" / "main.py").exists()
    # missing protocol refuses
    try:
        K.emit_kernel(tmp_path / "k_noproto", backbone_cfg=cfg,
                      kernel_slug="slug", protocol_path=tmp_path / "NO.md",
                      freeze_path=fp)
        raise AssertionError("missing protocol accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_protocol_missing"
    # synthetic needs no FREEZE
    rec_s = K.emit_kernel(tmp_path / "kernel_synth", backbone_cfg=cfg,
                          kernel_slug="slug", protocol_path=pp,
                          freeze_path=tmp_path / "NOPE.txt", synthetic=True)
    assert rec_s["embed_pins"]["synthetic"] is True
    assert rec_s["embed_pins"]["freeze_verified"] is False
    assert K.payload_roundtrip_check(rec_s)["ok"] is True


def test_dry_run_real_synthetic_and_cli(tmp_path, capsys):
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    cfg = K.dinov2_backbone_config()
    rec = K.dry_run(tmp_path / "dry_real", backbone_cfg=cfg,
                    kernel_slug="slug", protocol_path=pp, freeze_path=fp)
    c = rec["checks"]
    assert c["ok"] is True
    assert c["compiles"] is True
    assert c["is_private"] is True
    assert c["enable_gpu"] is False and c["enable_tpu"] is False
    assert c["enable_internet"] is False
    assert c["kernel_type"] == "script" and c["language"] == "python"
    assert c["session_timeout_le_2700"] is True
    assert c["id"] == K.USER + "/slug" and c["title"] == "slug"
    assert c["dataset_sources"] == cfg["dataset_sources"]
    assert c["kernel_sources"] == cfg["kernel_sources"]
    assert c["competition_sources"] == []
    assert len(c["n_configs"]) == 22
    assert c["n_configs"][0] == "dinov2__b3-fold__max"
    assert c["n_configs"][-1] == "dinov2__p0-split-10__mean"
    assert c["payload_roundtrip"]["ok"] is True
    assert c["token_scan"]["credential_hits"] == 0
    assert c["synthetic"] is False
    br = json.loads((tmp_path / "dry_real" / "build_record.json").read_text())
    assert br["banner"] == K.BANNER and br["stamp"] == K.STAMP
    # synthetic dry-run without FREEZE.txt
    rec_s = K.dry_run(tmp_path / "dry_synth", backbone_cfg=cfg,
                      kernel_slug="slug", protocol_path=pp,
                      freeze_path=tmp_path / "NOPE.txt", synthetic=True)
    assert rec_s["checks"]["ok"] is True
    assert rec_s["synthetic"] is True
    assert rec_s["kernel"]["embed_pins"]["freeze_verified"] is False
    # CLI
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    kdir_missing = tmp_path / "cli_missing"
    rc = K.main(["--emit", "--backbone-config", str(cfg_path), "--out",
                 str(kdir_missing), "--kernel-slug", "slug",
                 "--protocol-path", str(pp), "--freeze-path",
                 str(tmp_path / "NOPE.txt")])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 3
    assert out["ok"] is False and out["blocked_freeze"] is True
    assert out["code"] == "freeze_missing"
    assert not (kdir_missing / "main.py").exists()
    rc2 = K.main(["--dry-run", "--backbone-config", str(cfg_path), "--out",
                  str(tmp_path / "cli_dry_missing"), "--kernel-slug", "slug",
                  "--protocol-path", str(pp), "--freeze-path",
                  str(tmp_path / "NOPE.txt")])
    out2 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc2 == 3 and out2["blocked_freeze"] is True
    rc3 = K.main(["--dry-run", "--backbone-config", str(cfg_path), "--out",
                  str(tmp_path / "cli_dry_ok"), "--kernel-slug", "slug",
                  "--protocol-path", str(pp), "--freeze-path", str(fp)])
    out3 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc3 == 0 and out3["ok"] is True
    assert out3["credential_hits"] == 0
    rc4 = K.main(["--dry-run", "--backbone-config", str(cfg_path), "--out",
                  str(tmp_path / "cli_dry_synth"), "--kernel-slug", "slug",
                  "--protocol-path", str(pp), "--freeze-path",
                  str(tmp_path / "NOPE.txt"), "--synthetic"])
    out4 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc4 == 0 and out4["ok"] is True and out4["synthetic"] is True
    rc5 = K.main(["--emit", "--out", str(tmp_path / "x")])
    capsys.readouterr()
    assert rc5 == 2


# --------------------------------------------------------------------------- #
# Input resolution, feature pins, metadata pins
# --------------------------------------------------------------------------- #
def test_resolve_and_load_features_and_metadata(tmp_path):
    in_root = tmp_path / "input"
    mirror = in_root / "wed4-b3-pad20-mirror"
    mirror.mkdir(parents=True)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["patient_id", "img_id", "diagnostic", "biopsed"])
    for i in range(12):
        w.writerow(["P%d" % (i // 2), "I%d" % i, "BCC" if i % 2 else "ACK",
                    "True" if i < 8 else "False"])
    csv_bytes = buf.getvalue().encode("utf-8")
    (mirror / "metadata.csv").write_bytes(csv_bytes)
    feat_dir = in_root / "feat-x"
    feat_dir.mkdir(parents=True)
    arr = np.arange(36, dtype=np.float32).reshape(12, 3)
    npz_path = feat_dir / "f.npz"
    np.savez(npz_path, embed=arr)
    arr_sha = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
    cfg = K.validate_backbone_config({
        "name": "fb", "dim": 3, "feature_key": "embed",
        "feature_file_glob": ["feat-x/f.npz"],
        "dataset_sources": [K.MIRROR_DATASET_REF],
        "kernel_sources": [],
        "expected_shape": [12, 3],
        "file_bytes": int(npz_path.stat().st_size),
        "file_sha256": E.sha256_file(npz_path),
        "array_sha256": arr_sha,
    })
    path = K.resolve_feature_file(str(in_root), cfg)
    assert Path(path) == npz_path.resolve()
    got, info = K.load_features(path, cfg)
    assert got.dtype == np.float64
    assert np.array_equal(got, arr.astype(np.float64))
    assert info["file_sha256"] == cfg["file_sha256"]
    assert info["file_bytes"] == cfg["file_bytes"]
    assert info["array_sha256"] == arr_sha
    assert info["shape"] == [12, 3] and info["n_done"] is None

    meta_path = K.resolve_metadata_file(str(in_root))
    assert Path(meta_path).name == "metadata.csv"
    embed = {"metadata_pins": {
        "bytes": len(csv_bytes),
        "sha256": hashlib.sha256(csv_bytes).hexdigest()},
        "enforce_pins": False}
    records, minfo = K.load_metadata(meta_path, embed)
    assert len(records) == 12
    assert minfo["n_images"] == 12 and minfo["n_patients"] == 6
    assert minfo["n_biopsied_images"] == 8
    # metadata pin mismatches
    try:
        K.load_metadata(meta_path, {"metadata_pins": {
            "bytes": len(csv_bytes), "sha256": "0" * 64}})
        raise AssertionError("bad metadata sha accepted")
    except E.EvalError as exc:
        assert exc.code == "metadata_sha256_mismatch"
    try:
        K.load_metadata(meta_path, {"metadata_pins": {
            "bytes": len(csv_bytes) + 1,
            "sha256": hashlib.sha256(csv_bytes).hexdigest()}})
        raise AssertionError("bad metadata bytes accepted")
    except E.EvalError as exc:
        assert exc.code == "metadata_bytes_mismatch"
    # enforce_pins True refuses synthetic metadata counts
    try:
        K.load_metadata(meta_path, {"metadata_pins": embed["metadata_pins"],
                                    "enforce_pins": True})
        raise AssertionError("synthetic metadata passed real pins")
    except E.EvalError as exc:
        assert exc.code in ("metadata_frozen_counts_mismatch",
                            "frozen_counts_mismatch")
    # feature pin mismatches
    cases = [
        ({"file_sha256": "0" * 64}, "feature_file_sha256_mismatch"),
        ({"file_bytes": 1}, "feature_file_bytes_mismatch"),
        ({"feature_key": "nope"}, "feature_key_missing"),
        ({"expected_shape": [12, 2], "dim": 2}, "feature_shape_mismatch"),
        ({"array_sha256": "0" * 64}, "feature_array_sha256_mismatch"),
    ]
    for override, code in cases:
        c2 = dict(cfg)
        c2.update(override)
        try:
            K.load_features(path, c2)
            raise AssertionError("accepted bad feature pin: %s" % code)
        except E.EvalError as exc:
            assert exc.code == code, (code, exc.code)
    # non-finite features refused
    bad_npz = tmp_path / "nan.npz"
    arr_nan = arr.astype(np.float64).copy()
    arr_nan[0, 0] = np.nan
    np.savez(bad_npz, embed=arr_nan.astype(np.float32) * 1)
    c3 = dict(cfg, file_sha256=None, file_bytes=None, array_sha256=None)
    c3 = K.validate_backbone_config(c3)
    arr_f = np.asarray(arr, dtype=np.float32).copy()
    arr_f[0, 0] = np.float32(np.inf)
    np.savez(bad_npz, embed=arr_f)
    c4 = K.validate_backbone_config({
        "name": "fb", "dim": 3, "feature_key": "embed",
        "feature_file_glob": ["nan.npz"],
        "dataset_sources": [K.MIRROR_DATASET_REF], "kernel_sources": [],
        "expected_shape": [12, 3]})
    try:
        K.load_features(str(bad_npz), c4)
        raise AssertionError("non-finite accepted")
    except E.EvalError as exc:
        assert exc.code == "feature_non_finite"
    # n_done pin
    nd_path = tmp_path / "nd.npz"
    np.savez(nd_path, embed=arr, n_done=np.array(2298))
    c5 = K.validate_backbone_config({
        "name": "fb", "dim": 3, "feature_key": "embed",
        "feature_file_glob": ["nd.npz"],
        "dataset_sources": [K.MIRROR_DATASET_REF], "kernel_sources": [],
        "expected_shape": [12, 3], "n_done_key": "n_done"})
    _, info5 = K.load_features(str(nd_path), c5)
    assert info5["n_done"] == 2298
    np.savez(nd_path, embed=arr, n_done=np.array(12))
    try:
        K.load_features(str(nd_path), c5)
        raise AssertionError("bad n_done accepted")
    except E.EvalError as exc:
        assert exc.code == "feature_n_done_mismatch"
    # resolve: 2 matches refused, 0 matches refused, missing mirror refused
    other = in_root / "other"
    other.mkdir()
    shutil.copy(npz_path, other / "f.npz")
    cmulti = K.validate_backbone_config({
        "name": "fb", "dim": 3, "feature_key": "embed",
        "feature_file_glob": ["*/f.npz"],
        "dataset_sources": [K.MIRROR_DATASET_REF], "kernel_sources": [],
        "expected_shape": [12, 3]})
    try:
        K.resolve_feature_file(str(in_root), cmulti)
        raise AssertionError("multi-match accepted")
    except E.EvalError as exc:
        assert exc.code == "feature_file_match_count"
        assert exc.detail["n_matches"] == 2
    cn = K.validate_backbone_config({
        "name": "fb", "dim": 3, "feature_key": "embed",
        "feature_file_glob": ["nomatch/*.npz"],
        "dataset_sources": [K.MIRROR_DATASET_REF], "kernel_sources": [],
        "expected_shape": [12, 3]})
    try:
        K.resolve_feature_file(str(in_root), cn)
        raise AssertionError("zero-match accepted")
    except E.EvalError as exc:
        assert exc.code == "feature_file_match_count"
        assert exc.detail["n_matches"] == 0
    empty = tmp_path / "empty_input"
    empty.mkdir()
    try:
        K.resolve_metadata_file(str(empty))
        raise AssertionError("missing mirror accepted")
    except E.EvalError as exc:
        assert exc.code == "mirror_mount_count"


# --------------------------------------------------------------------------- #
# Local kernel smoke: one config, private scores, resume
# --------------------------------------------------------------------------- #
def test_kernel_local_smoke_and_resume(tmp_path):
    s = _synthetic_setup(tmp_path)
    rc = K.kernel_main(s["embed"], env=s["env"])
    assert rc == 0
    out_dir = s["out_dir"]
    cid = s["cid"]
    cfg_path = out_dir / (cid + ".json")
    assert cfg_path.is_file()
    obj = json.loads(cfg_path.read_text())
    assert obj["status"] == "OK"
    assert obj["config_id"] == cid
    assert obj["backbone"] == "testbb" and obj["salt"] == "b3-fold"
    assert obj["pooling"] == "max"
    assert obj["protocol_sha256"] == "1" * 64
    assert obj["freeze_sha256"] == "1" * 64
    assert obj["metadata_sha256"] == _sha_text(
        s["csv_bytes"].decode("utf-8"))
    assert obj["features_sha256"] == s["cfg"]["file_sha256"]
    assert obj["feature_dim"] == 3
    assert obj["banner"] == K.BANNER and obj["stamp"] == K.STAMP
    assert E.assert_aggregate_only(obj) == []
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["n_configs"] == 1
    assert manifest["all_complete"] is True
    assert manifest["completed"] == [cid]
    assert manifest["skipped_completed"] == []
    assert manifest["not_run_deadline"] == []
    assert manifest["n_private_scores_written"] == 1
    e0 = manifest["configs"][0]
    assert e0["config_id"] == cid and e0["status"] == "OK"
    assert e0["json_sha256"] == E.sha256_file(cfg_path)
    assert e0["private_scores_written"] is True
    events_path = out_dir / "events.jsonl"
    assert manifest["events_sha256"] == E.sha256_file(events_path)
    evs = [json.loads(line) for line in events_path.read_text().splitlines()
           if line.strip()]
    names = [e["event"] for e in evs]
    assert "grid_start" in names and "config_start" in names
    assert "config_done" in names and "grid_done" in names
    assert "progress" in names
    # private scores only in the VM private directory
    priv_files = sorted(p.name for p in s["private_dir"].glob("*.npz"))
    assert priv_files == [cid + ".npz"]
    assert list(out_dir.glob("*.npz")) == []
    with np.load(s["private_dir"] / (cid + ".npz"),
                 allow_pickle=False) as z:
        for k in ("patient_id", "label", "score_A", "panel_patient_id",
                  "panel_label", "score_A_restricted", "score_B", "score_C",
                  "pins"):
            assert k in z.files, k
        pins = json.loads(str(z["pins"]))
    assert pins["config_id"] == cid
    assert pins["backbone"] == "testbb"
    # no forbidden keys in the pulled aggregate JSON
    txt = json.dumps(obj)
    assert '"patient_id"' not in txt and '"score_A"' not in txt
    # resume: second run skips the completed config
    done = K.existing_completed_configs(out_dir)
    assert cid in done and done[cid]["sha256"] == e0["json_sha256"]
    bytes_before = cfg_path.read_bytes()
    rc2 = K.kernel_main(s["embed"], env=s["env"])
    assert rc2 == 0
    assert cfg_path.read_bytes() == bytes_before
    manifest2 = json.loads(manifest_path.read_text())
    assert manifest2["configs"][0]["status"] == "SKIP_COMPLETED"
    assert manifest2["skipped_completed"] == [cid]
    assert manifest2["completed"] == [cid]
    assert manifest2["all_complete"] is True
    assert manifest2["n_private_scores_written"] == 0
    evs2 = [json.loads(line)
            for line in events_path.read_text().splitlines() if line.strip()]
    assert any(e["event"] == "config_skipped_completed" for e in evs2)
    assert sum(1 for e in evs2 if e["event"] == "config_start") == 1


def test_kernel_deadline_marks_not_run(tmp_path):
    s = _synthetic_setup(tmp_path, wall_cap_s=1e-6)
    rc = K.kernel_main(s["embed"], env=s["env"])
    assert rc == 0
    cid = s["cid"]
    manifest = json.loads((s["out_dir"] / "manifest.json").read_text())
    assert manifest["all_complete"] is False
    assert manifest["not_run_deadline"] == [cid]
    assert manifest["configs"][0]["status"] == "NOT_RUN_DEADLINE"
    assert manifest["completed"] == []
    assert not (s["out_dir"] / (cid + ".json")).exists()
    evs = [json.loads(line)
           for line in (s["out_dir"] / "events.jsonl").read_text().splitlines()
           if line.strip()]
    assert any(e["event"] == "config_not_run_deadline" for e in evs)


def test_kernel_fail_closed_errors(tmp_path):
    # 1) metadata pin mismatch
    s = _synthetic_setup(tmp_path / "a")
    emb = json.loads(json.dumps(s["embed"]))
    emb["metadata_pins"]["sha256"] = "0" * 64
    rc = K.kernel_main(emb, env=s["env"])
    assert rc == 1
    err = json.loads((s["out_dir"] / "kernel_error.json").read_text())
    assert err["status"] == "ERROR"
    assert err["error"]["code"] == "metadata_sha256_mismatch"
    assert list(s["out_dir"].glob("testbb__*.json")) == []
    # 2) feature pin mismatch
    s2 = _synthetic_setup(tmp_path / "b")
    emb2 = json.loads(json.dumps(s2["embed"]))
    emb2["backbone"]["file_sha256"] = "0" * 64
    rc2 = K.kernel_main(emb2, env=s2["env"])
    assert rc2 == 1
    err2 = json.loads((s2["out_dir"] / "kernel_error.json").read_text())
    assert err2["error"]["code"] == "feature_file_sha256_mismatch"
    # 3) non-synthetic embed with missing freeze pins
    s3 = _synthetic_setup(tmp_path / "c")
    emb3 = K.build_embed(
        s3["cfg"], protocol_sha256=None, freeze_sha256=None,
        kernel_slug="test-slug", metadata_pins=s3["embed"]["metadata_pins"],
        enforce_pins=False, synthetic=False, freeze_verified=False)
    env3 = dict(s3["env"])
    env3["KAGGLE_KERNEL_RUN_TYPE"] = "Interactive"
    rc3 = K.kernel_main(emb3, env=env3)
    assert rc3 == 1
    err3 = json.loads((s3["out_dir"] / "kernel_error.json").read_text())
    assert err3["error"]["code"] == "freeze_pin_missing_or_mismatch"
    # 4) synthetic embed refuses outside local mode
    s4 = _synthetic_setup(tmp_path / "d")
    env4 = dict(s4["env"])
    env4.pop("ROB_ALLOW_LOCAL")
    rc4 = K.kernel_main(s4["embed"], env=env4)
    assert rc4 == 1
    err4 = json.loads((s4["out_dir"] / "kernel_error.json").read_text())
    assert "synthetic_embed_local_only" in err4["error"]["message"]
    # 5) non-synthetic embed without VM marker refuses VM_REQUIRED
    s5 = _synthetic_setup(tmp_path / "e")
    emb5 = K.build_embed(
        s5["cfg"], protocol_sha256="1" * 64, freeze_sha256="1" * 64,
        kernel_slug="test-slug", metadata_pins=s5["embed"]["metadata_pins"],
        enforce_pins=False, synthetic=False, freeze_verified=True)
    env5 = dict(s5["env"])
    env5.pop("ROB_ALLOW_LOCAL")
    rc5 = K.kernel_main(emb5, env=env5)
    assert rc5 == 1
    err5 = json.loads((s5["out_dir"] / "kernel_error.json").read_text())
    assert "VM_REQUIRED" in err5["error"]["message"]


# --------------------------------------------------------------------------- #
# Finalize and pull allowlist
# --------------------------------------------------------------------------- #
def _stub_config(cid, salt="b3-fold", pooling="max"):
    return {
        "banner": K.BANNER, "stamp": K.STAMP, "task": K.TASK_ID,
        "config_id": cid, "backbone": "bb", "salt": salt, "pooling": pooling,
        "status": "OK", "n_valid_boot": 2000, "seed": 0,
        "arms": {
            "A": {"auroc": 0.89}, "B": {"auroc": 0.79},
            "C": {"auroc": 0.78}, "A_restricted": {"auroc": 0.78},
        },
        "primary_delta_select": {"point": 0.11, "ci": [0.08, 0.14],
                                 "n_valid_boot": 2000},
    }


def test_finalize_pull_and_allowlist(tmp_path):
    cid = "bb__b3-fold__max"
    pulled = tmp_path / "pulled"
    (pulled / "out").mkdir(parents=True)
    cfg_obj = _stub_config(cid)
    cfg_path = pulled / "out" / (cid + ".json")
    cfg_path.write_text(json.dumps(cfg_obj, indent=2, sort_keys=True) + "\n")
    cfg_sha = E.sha256_file(cfg_path)
    manifest = {
        "banner": K.BANNER, "stamp": K.STAMP, "task": K.TASK_ID,
        "backbone": "bb", "n_configs": 1, "all_complete": True,
        "configs": [{"config_id": cid, "status": "OK",
                     "json_sha256": cfg_sha, "salt": "b3-fold",
                     "pooling": "max"}],
    }
    (pulled / "out" / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (pulled / "out" / "events.jsonl").write_text(
        json.dumps({"event": "grid_done", "ts": "x"}) + "\n")
    (pulled / "kernel.log").write_text("log line\n")
    allow = K.check_pull_allowlist(pulled)
    assert allow["ok"] is True
    assert set(allow["files"]) == {"out/" + cid + ".json",
                                   "out/manifest.json", "out/events.jsonl",
                                   "kernel.log"}
    out_dir = tmp_path / "final"
    rec = K.finalize_pull(pulled, out_dir, kernel_slug="slug-x",
                          kernel_version=7)
    assert rec["allowlist_ok"] is True and rec["aggregate_only_ok"] is True
    assert rec["manifest_found"] is True
    assert rec["n_configs_finalized"] == 1
    assert rec["kernel_slug"] == "slug-x" and rec["kernel_version"] == 7
    final_cfg = json.loads((out_dir / (cid + ".json")).read_text())
    assert final_cfg["kernel_slug"] == "slug-x"
    assert final_cfg["kernel_version"] == 7
    assert final_cfg["kernel"]["kernel_slug"] == "slug-x"
    assert E.assert_aggregate_only(final_cfg) == []
    assert final_cfg["primary_delta_select"]["point"] == 0.11
    assert rec["configs"][0]["final_json_sha256"] == \
        E.sha256_file(out_dir / (cid + ".json"))
    fm = json.loads((out_dir / "manifest.json").read_text())
    assert fm["kernel_slug"] == "slug-x" and fm["kernel_version"] == 7
    assert fm["final_json_sha256"][cid] == rec["configs"][0][
        "final_json_sha256"]
    fr = json.loads((out_dir / "finalize_record.json").read_text())
    assert rec["finalize_record_sha256"] == E.sha256_file(
        out_dir / "finalize_record.json")
    assert fr["n_configs_finalized"] == 1

    # tampered config json fails sha verification against the manifest
    tampered = tmp_path / "pulled_tampered"
    shutil.copytree(pulled, tampered)
    (tampered / "out" / (cid + ".json")).write_text(
        json.dumps(dict(cfg_obj, note="changed")))
    try:
        K.finalize_pull(tampered, tmp_path / "final_t", kernel_slug="s",
                        kernel_version=1)
        raise AssertionError("tampered config accepted")
    except E.EvalError as exc:
        assert exc.code == "pulled_sha256_mismatch"

    # private scores in the pull are refused
    with_priv = tmp_path / "pulled_with_priv"
    shutil.copytree(pulled, with_priv)
    (with_priv / "private_scores").mkdir()
    (with_priv / "private_scores" / (cid + ".npz")).write_bytes(b"PK")
    allow_p = K.check_pull_allowlist(with_priv)
    assert allow_p["ok"] is False
    assert any("private scores forbidden" in p for p in allow_p["problems"])
    try:
        K.finalize_pull(with_priv, tmp_path / "final_p", kernel_slug="s",
                        kernel_version=1)
        raise AssertionError("private scores accepted")
    except E.EvalError as exc:
        assert exc.code == "pull_allowlist_violation"
    npz_flat = tmp_path / "pulled_npz"
    shutil.copytree(pulled, npz_flat)
    (npz_flat / "out" / "x.npz").write_bytes(b"PK")
    assert K.check_pull_allowlist(npz_flat)["ok"] is False

    # unexpected file refused
    extra = tmp_path / "pulled_extra"
    shutil.copytree(pulled, extra)
    (extra / "out" / "notes.txt").write_text("hi\n")
    allow_e = K.check_pull_allowlist(extra)
    assert allow_e["ok"] is False
    try:
        K.finalize_pull(extra, tmp_path / "final_e", kernel_slug="s",
                        kernel_version=1)
        raise AssertionError("unexpected file accepted")
    except E.EvalError as exc:
        assert exc.code == "pull_allowlist_violation"

    # manifest without the config
    missing = tmp_path / "pulled_missing_entry"
    shutil.copytree(pulled, missing)
    m2 = json.loads((missing / "out" / "manifest.json").read_text())
    m2["configs"][0]["config_id"] = "other__b3-fold__max"
    (missing / "out" / "manifest.json").write_text(json.dumps(m2))
    try:
        K.finalize_pull(missing, tmp_path / "final_m", kernel_slug="s",
                        kernel_version=1)
        raise AssertionError("config missing from manifest accepted")
    except E.EvalError as exc:
        assert exc.code == "config_not_in_manifest"

    # no manifest: still finalizes (manifest_found False)
    noman = tmp_path / "pulled_noman"
    (noman / "out").mkdir(parents=True)
    shutil.copy(cfg_path, noman / "out" / (cid + ".json"))
    rec_nm = K.finalize_pull(noman, tmp_path / "final_nm",
                             kernel_slug="s", kernel_version=1)
    assert rec_nm["manifest_found"] is False
    assert rec_nm["n_configs_finalized"] == 1

    # CLI finalize
    rc = K.main(["--finalize", "--pulled", str(pulled), "--out",
                 str(tmp_path / "final_cli"), "--kernel-slug", "slug-x",
                 "--kernel-version", "7"])
    assert rc == 0
    rc_bad = K.main(["--finalize", "--pulled", str(pulled), "--out",
                     str(tmp_path / "final_cli2")])
    assert rc_bad == 2


# --------------------------------------------------------------------------- #
# Token scan, banned imports, banner/stamp
# --------------------------------------------------------------------------- #
def test_token_scan_patterns_and_zero_over_modules_and_kernel(tmp_path):
    clean = ('KAGGLE_API_TOKEN="$(cat ../kaggle.token)"\nsha ' + "a" * 64
             + "\n" + "0" * 64)
    scan_clean = K.token_shape_scan_texts({"x": clean})
    assert scan_clean["credential_hits"] == 0
    assert scan_clean["token_files_opened"] is False
    hf = "hf" + "_" + "A" * 24
    kgat = "KGAT" + "_" + "abcdef123456"
    sk = "sk" + "-" + "A" * 20
    ghp = "ghp" + "_" + "b" * 20
    assignment = "KAGGLE" + "_API_TOKEN" + "=" + '"mysecretvalue123"'
    hex40 = "0123456789abcdef" * 2 + "01234567"
    scan_bad = K.token_shape_scan_texts(
        {"a": hf, "b": kgat, "c": sk, "d": ghp, "e": assignment,
         "f": hex40})
    assert scan_bad["credential_hits"] >= 6
    pats = {h["pattern"] for h in scan_bad["hits"]}
    assert {"hf_prefix", "kgat_prefix", "sk_prefix", "ghp_prefix",
            "token_assignment_literal_only", "hex40"} <= pats
    # modules and an emitted synthetic kernel have 0 credential shapes
    pp, _, _ = _make_protocol_and_freeze(tmp_path, matching=True)
    rec = K.emit_kernel(tmp_path / "kern", backbone_cfg=K.dinov2_backbone_config(),
                        kernel_slug="slug", protocol_path=pp,
                        freeze_path=tmp_path / "NOPE.txt", synthetic=True)
    scan = K.token_shape_scan_paths([HERE / "rob_engine.py",
                                     HERE / "rob_grid_kernel.py",
                                     Path(rec["dir"])])
    assert scan["credential_hits"] == 0
    assert scan["files_scanned"] >= 3
    # CLI token-scan
    out_scan = tmp_path / "token_scan.json"
    rc = K.main(["--token-scan", "--paths", str(HERE / "rob_engine.py"),
                 str(HERE / "rob_grid_kernel.py"), "--out", str(out_scan)])
    assert rc == 0
    doc = json.loads(out_scan.read_text())
    assert doc["credential_hits"] == 0
    assert doc["token_files_opened"] is False
    assert doc["banner"] == K.BANNER and doc["stamp"] == K.STAMP


def test_no_banned_imports_and_banner_stamp_present(tmp_path):
    banned = ["cx10" + "_b3_pooling", "cx11" + "_biopsy_arms",
              "b3" + "_eval", "import" + "lib"]
    eng_text = (HERE / "rob_engine.py").read_text()
    ker_text = (HERE / "rob_grid_kernel.py").read_text()
    assert E.BANNER in eng_text and E.STAMP in eng_text
    assert K.BANNER in ker_text and K.STAMP in ker_text
    pp, _, _ = _make_protocol_and_freeze(tmp_path, matching=True)
    rec = K.emit_kernel(tmp_path / "kern", backbone_cfg=K.dinov2_backbone_config(),
                        kernel_slug="slug", protocol_path=pp,
                        freeze_path=tmp_path / "NOPE.txt", synthetic=True)
    main_text = (Path(rec["dir"]) / "main.py").read_text()
    for text in (eng_text, ker_text, main_text):
        for name in banned:
            assert name not in text, "banned token found: %s" % name
    assert K.BANNER in main_text and K.STAMP in main_text


# --------------------------------------------------------------------------- #
# Fix 5: fix1 backbone registry (dinov2ref, clip, convnext, dinov2cx11)
# --------------------------------------------------------------------------- #
def test_fix1_backbone_configs(tmp_path):
    assert set(K.FIX1_BACKBONES) == {"dinov2ref", "clip", "convnext",
                                     "dinov2cx11"}
    ref = K.fix1_backbone_config("dinov2ref", feature_sha256="a" * 64,
                                 file_bytes=1234)
    assert ref["name"] == "dinov2ref" and ref["dim"] == 768
    assert ref["feature_key"] == "embed"
    assert ref["file_sha256"] == "a" * 64 and ref["file_bytes"] == 1234
    assert K.MIRROR_DATASET_REF in ref["dataset_sources"]
    assert K.FIX1_DINOV2REF_DATASET_REF in ref["dataset_sources"]
    assert ref["kernel_sources"] == []
    assert ref["n_boot"] == E.N_BOOT
    assert ref["per_config_bootstrap"] is False
    assert ref["protocol_boot_n"] == E.PROTOCOL_BOOT_N
    ids = [c["config_id"] for c in K.enumerate_grid_configs(ref)]
    assert len(ids) == 22
    assert ids[0] == "dinov2ref__b3-fold__max"
    assert ids[-1] == "dinov2ref__p0-split-10__mean"
    clip = K.fix1_backbone_config("clip")
    assert clip["dim"] == 768 and clip["feature_key"] == "embed"
    assert clip["file_sha256"] == K.FIX1_CLIP_SHA256
    assert K.FIX1_CLIP_DATASET_REF in clip["dataset_sources"]
    conv = K.fix1_backbone_config("convnext")
    assert conv["dim"] == 1024 and conv["feature_key"] == "embed"
    assert conv["file_sha256"] == K.FIX1_CONVNEXT_SHA256
    assert conv["file_bytes"] == K.FIX1_CONVNEXT_BYTES
    assert conv["expected_shape"] == [E.N_IMAGES, 1024]
    cx = K.fix1_backbone_config("dinov2cx11")
    assert cx["dim"] == 768 and cx["feature_key"] == "clean_embed"
    assert cx["kernel_sources"] == [K.DEFAULT_FEATURE_KERNEL_REF]
    assert cx["dataset_sources"] == [K.MIRROR_DATASET_REF]
    assert cx["file_sha256"] == K.FIX1_CX11_SHA256
    assert cx["n_done_key"] == "n_done"
    try:
        K.fix1_backbone_config("nope")
        raise AssertionError("unknown fix1 backbone accepted")
    except E.EvalError as exc:
        assert exc.code == "backbone_config_invalid"
    # a fix1 config emits a compiling kernel with 22 configs
    rec = K.emit_kernel(tmp_path / "k_clip", backbone_cfg=clip,
                        kernel_slug="slug-fix1", synthetic=True)
    assert len(rec["config_ids"]) == 22
    assert rec["config_ids"][0] == "clip__b3-fold__max"
    assert rec["config_ids"][-1] == "clip__p0-split-10__mean"
    assert K.FIX1_CLIP_DATASET_REF in rec["metadata"]["dataset_sources"]
    assert K.payload_roundtrip_check(rec)["ok"] is True
    assert rec["embed_pins"]["synthetic"] is True


# --------------------------------------------------------------------------- #
# Fix (b)+(d): 22-config grid emits protocol-bootstrap JSON per pooling and
# per-config label-free score files; resume + deadline still work.
# --------------------------------------------------------------------------- #
def test_kernel_full_grid_protocol_bootstrap_and_scores(tmp_path):
    s = _synthetic_setup(tmp_path, n_pos=8, n_neg=8, dim=2, seed=4,
                         n_boot=20, wall_cap_s=600.0, max_iter=60,
                         salts=list(E.SALTS), poolings=list(E.POOLINGS),
                         protocol_boot_n=25, per_config_bootstrap=False)
    rc = K.kernel_main(s["embed"], env=s["env"])
    assert rc == 0
    out_dir = s["out_dir"]
    cfg_files = sorted(out_dir.glob("testbb__*.json"))
    assert len(cfg_files) == 22
    score_files = sorted((out_dir / "scores").glob("testbb__*.csv.gz"))
    assert len(score_files) == 22
    obj = json.loads((out_dir / "testbb__b3-fold__max.json").read_text())
    ac = obj["arm_counts"]
    info = E.verify_score_file(
        out_dir / "scores" / "testbb__b3-fold__max.csv.gz",
        expected_counts={"A": ac["A"]["n_patients"],
                         "A_restricted": ac["A_restricted"]["n_patients"],
                         "B": ac["B"]["n_patients"],
                         "C": ac["C"]["n_patients"]},
        expected_backbone="testbb", expected_pooling="max",
        expected_salt="b3-fold")
    assert info["ok"] is True
    for pooling in ("max", "mean"):
        pf = out_dir / ("protocol_bootstrap__testbb__%s.json" % pooling)
        assert pf.is_file()
        pb = json.loads(pf.read_text())
        assert pb["n_draws"] == 25 and pb["seed"] == E.PROTOCOL_BOOT_SEED
        assert pb["backbone"] == "testbb" and pb["pooling"] == pooling
        assert pb["partition_salts"] == list(E.PROTOCOL_BOOT_SALTS)
        assert set(pb["estimands"]) == {"delta_select", "delta_images",
                                        "delta_train"}
        for e in pb["estimands"]:
            assert "ci" in pb["estimands"][e]
            assert "n_used" in pb["estimands"][e]
            assert "n_dropped" in pb["estimands"][e]
        assert E.assert_aggregate_only(pb) == []
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["n_configs"] == 22
    assert manifest["n_boot"] == 20
    assert manifest["per_config_bootstrap"] is False
    assert manifest["protocol_bootstrap"]["max"]["status"] == "ok"
    assert manifest["protocol_bootstrap"]["mean"]["status"] == "ok"
    assert manifest["n_configs"] == 22
    # resume: second run skips all configs and still emits protocol bootstrap
    rc2 = K.kernel_main(s["embed"], env=s["env"])
    assert rc2 == 0
    manifest2 = json.loads((out_dir / "manifest.json").read_text())
    assert manifest2["all_complete"] is True
    assert all(e["status"] == "SKIP_COMPLETED" for e in manifest2["configs"])
    assert manifest2["protocol_bootstrap"]["max"]["status"] == "ok"


def test_kernel_no_split_configs_skips_protocol_bootstrap(tmp_path):
    # a 1-config (b3-fold only) grid cannot form the 10-partition bootstrap
    s = _synthetic_setup(tmp_path, n_boot=20, per_config_bootstrap=False,
                         protocol_boot_n=40)
    rc = K.kernel_main(s["embed"], env=s["env"])
    assert rc == 0
    manifest = json.loads((s["out_dir"] / "manifest.json").read_text())
    assert manifest["protocol_bootstrap"]["max"]["status"] == "skipped"
    assert manifest["protocol_bootstrap"]["max"]["reason"] == (
        "not_all_p0_split_configs_completed")
    assert not (s["out_dir"] / (
        "protocol_bootstrap__testbb__max.json")).exists()


# --------------------------------------------------------------------------- #
# Finalize verifies score files and protocol-bootstrap JSONs
# --------------------------------------------------------------------------- #
def test_finalize_verifies_score_files_and_protocol(tmp_path):
    cid = "bb__b3-fold__max"
    pulled = tmp_path / "pulled"
    (pulled / "out" / "scores").mkdir(parents=True)
    cfg_obj = _stub_config(cid)
    cfg_obj["arm_counts"] = {
        "A": {"n_patients": 3}, "A_restricted": {"n_patients": 2},
        "B": {"n_patients": 2}, "C": {"n_patients": 2}}
    cfg_path = pulled / "out" / (cid + ".json")
    cfg_path.write_text(json.dumps(cfg_obj, indent=2, sort_keys=True) + "\n")
    rows = [("p0", "A", "b3-fold", "max", "bb", 0.1),
            ("p1", "A", "b3-fold", "max", "bb", 0.2),
            ("p2", "A", "b3-fold", "max", "bb", 0.3)]
    for arm in ("A_restricted", "B", "C"):
        rows += [("p0", arm, "b3-fold", "max", "bb", 0.4),
                 ("p1", arm, "b3-fold", "max", "bb", 0.5)]
    sf = pulled / "out" / "scores" / (cid + ".csv.gz")
    E.write_scores_csv_gz(sf, rows)
    pb = {"banner": K.BANNER, "stamp": K.STAMP, "task": K.TASK_ID,
          "backbone": "bb", "pooling": "max", "estimands": {},
          "n_draws": 5, "seed": E.PROTOCOL_BOOT_SEED}
    (pulled / "out" / "protocol_bootstrap__bb__max.json").write_text(
        json.dumps(pb, indent=2, sort_keys=True) + "\n")
    manifest = {
        "banner": K.BANNER, "stamp": K.STAMP, "task": K.TASK_ID,
        "backbone": "bb", "n_configs": 1, "all_complete": True,
        "configs": [{"config_id": cid, "status": "OK",
                     "json_sha256": E.sha256_file(cfg_path),
                     "salt": "b3-fold", "pooling": "max",
                     "score_file": {"sha256": E.sha256_file(sf),
                                    "n_rows": len(rows),
                                    "arm_counts": {"A": 3, "A_restricted": 2,
                                                   "B": 2, "C": 2}}}],
    }
    (pulled / "out" / "manifest.json").write_text(json.dumps(manifest))
    allow = K.check_pull_allowlist(pulled)
    assert allow["ok"] is True
    assert "out/scores/" + cid + ".csv.gz" in allow["files"]
    rec = K.finalize_pull(pulled, tmp_path / "final", kernel_slug="slug-x",
                          kernel_version=1)
    assert rec["n_score_files_verified"] == 1
    assert rec["score_files"][0]["config_id"] == cid
    assert rec["n_protocol_bootstrap_files"] == 1
    assert (tmp_path / "final" / "protocol_bootstrap__bb__max.json").is_file()
    # tampered score file fails verification
    bad = tmp_path / "pulled_bad"
    shutil.copytree(pulled, bad)
    E.write_scores_csv_gz(bad / "out" / "scores" / (cid + ".csv.gz"),
                          rows[:-1])
    try:
        K.finalize_pull(bad, tmp_path / "final_bad", kernel_slug="s",
                        kernel_version=1)
        raise AssertionError("tampered score accepted")
    except E.EvalError as exc:
        assert exc.code in ("score_sha256_mismatch",
                            "score_arm_count_mismatch",
                            "score_file_verify_failed")
