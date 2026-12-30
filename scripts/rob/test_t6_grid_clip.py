#!/usr/bin/env python3
"""test_t6_grid_clip.py -- synthetic-fixture tests for the CLIP grid shard.

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Synthetic fixtures only: no real dataset, metadata, image, feature or label
table is read; the local kernel smoke uses a tiny synthetic input tree.
"""
from __future__ import annotations

import copy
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
import t6_grid_clip as T6  # noqa: E402


def _t1_manifest_doc():
    return {
        "task": "p0-rob-t1",
        "status": "COMPLETE",
        "banner": E.BANNER,
        "stamp": E.STAMP,
        "dataset": {
            "slug": T6.FEATURE_DATASET_REF,
            "version": 1,
            "private_metadata": True,
            "verified_private": True,
        },
        "feature_file": {
            "name": T6.FEATURE_FILE_NAME,
            "bytes": 7070290,
            "sha256": "1" * 64,
        },
        "dim": T6.FEATURE_DIM,
        "embed_shape": [T6.N_IMAGES, T6.FEATURE_DIM],
        "n_images": T6.N_IMAGES,
        "n_done": T6.N_IMAGES,
        "n_failed": 0,
        "feature_npz_members": ["embed", "n_done", "n_failed", "dim"],
        "feature_reload_ok": True,
        "finite": True,
        "model_id": "openai/clip-vit-base-patch16",
        "hf_revision": "syntheticrev0001",
        "weight_sha256": "2" * 64,
        "model_licence": "MIT",
    }


def _write_t1_manifest(tmp_path, doc=None, name="p0r1_manifest.json"):
    doc = _t1_manifest_doc() if doc is None else doc
    path = Path(tmp_path) / name
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path, E.sha256_file(path)


def _make_protocol_and_freeze(tmp_path, matching=True):
    pp = Path(tmp_path) / "PROTOCOL.md"
    pp.write_text("# protocol v-test\nfrozen text\n", encoding="utf-8")
    psha = E.sha256_file(pp)
    fp = Path(tmp_path) / "FREEZE.txt"
    if matching:
        fp.write_text("frozen_utc 2026-12-20\nsha256 " + psha + "\n",
                      encoding="utf-8")
    return pp, fp, psha


def _synthetic_cfg(tmp_path, **kwargs):
    mpath, msha = _write_t1_manifest(tmp_path)
    cfg = T6.clip_backbone_config(
        manifest_path=mpath, expected_manifest_sha256=msha, **kwargs)
    return mpath, msha, cfg


# --------------------------------------------------------------------------- #
# t1 manifest pins, CLIP backbone config, 22-config grid
# --------------------------------------------------------------------------- #
def test_t1_manifest_pins_and_clip_backbone_config(tmp_path):
    mpath, msha, cfg = _synthetic_cfg(tmp_path)
    pins = T6.load_t1_pins(mpath, msha)
    assert pins["manifest_sha256"] == msha
    assert pins["dataset_ref"] == T6.FEATURE_DATASET_REF
    assert pins["file_sha256"] == "1" * 64
    assert pins["file_bytes"] == 7070290
    assert pins["dim"] == 768
    assert pins["n_done"] == 2298 and pins["n_failed"] == 0
    assert pins["feature_key"] == "embed" and pins["n_done_key"] == "n_done"
    assert pins["hf_revision_prefix"] == "syntheticrev"
    assert cfg["name"] == "clip" and cfg["dim"] == 768
    assert cfg["feature_key"] == T6.FEATURE_KEY
    assert cfg["dataset_sources"] == [K.MIRROR_DATASET_REF,
                                      T6.FEATURE_DATASET_REF]
    assert cfg["kernel_sources"] == []
    assert cfg["file_sha256"] == "1" * 64
    assert cfg["file_bytes"] == 7070290
    assert cfg["expected_shape"] == [2298, 768]
    assert cfg["n_done_key"] == "n_done"
    assert cfg["session_timeout_seconds"] == 2400
    assert cfg["wall_cap_s"] == 2160.0
    assert cfg["n_boot"] == 2000 and cfg["seed"] == 0 and cfg["alpha"] == 0.05
    assert cfg["max_iter"] == E.MAX_ITER
    assert cfg["gtol"] == E.GTOL and cfg["ftol"] == E.FTOL
    # deduped realpath globs include the mounted dataset path form
    assert "*/features_clip.npz" in cfg["feature_file_glob"]
    # only the truncated revision prefix is carried (no full 40-hex literal)
    prov = cfg["feature_provenance"]
    assert prov["t1_manifest_sha256"] == msha
    assert prov["model_id"] == "openai/clip-vit-base-patch16"
    assert "syntheticrev0001" not in json.dumps(cfg)

    # cap-driven in-kernel deadline = min(2400 s, remaining cap)
    cfg_small = T6.clip_backbone_config(
        manifest_path=mpath, expected_manifest_sha256=msha,
        remaining_cap_s=1800.0)
    assert cfg_small["wall_cap_s"] == 1800.0
    cfg_big = T6.clip_backbone_config(
        manifest_path=mpath, expected_manifest_sha256=msha,
        remaining_cap_s=5000.0)
    assert cfg_big["wall_cap_s"] == 2400.0
    try:
        T6.clip_backbone_config(manifest_path=mpath,
                                expected_manifest_sha256=msha,
                                remaining_cap_s=0.0)
        raise AssertionError("zero remaining cap accepted")
    except E.EvalError as exc:
        assert exc.code == "cap_exhausted"
    for kw in ({"wall_cap_s": 9999.0}, {"session_timeout_s": 2701}):
        try:
            T6.clip_backbone_config(manifest_path=mpath,
                                    expected_manifest_sha256=msha, **kw)
            raise AssertionError("bad cfg accepted: %s" % kw)
        except E.EvalError as exc:
            assert exc.code == "backbone_config_invalid"

    # manifest pin failures
    try:
        T6.load_t1_pins(mpath, "0" * 64)
        raise AssertionError("wrong manifest sha accepted")
    except E.EvalError as exc:
        assert exc.code == "t1_manifest_sha256_mismatch"
    try:
        T6.load_t1_pins(mpath, "nothex")
        raise AssertionError("bad manifest pin accepted")
    except E.EvalError as exc:
        assert exc.code == "t1_manifest_pin_invalid"
    try:
        T6.load_t1_pins(tmp_path / "NOPE.json", None)
        raise AssertionError("missing manifest accepted")
    except E.EvalError as exc:
        assert exc.code == "t1_manifest_missing"
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    try:
        T6.load_t1_pins(bad_json, None)
        raise AssertionError("unreadable manifest accepted")
    except E.EvalError as exc:
        assert exc.code == "t1_manifest_unreadable"

    # manifest schema failures (fail closed)
    mutations = [
        ("task", lambda d: d.update(task="other")),
        ("status", lambda d: d.update(status="PARTIAL")),
        ("banner", lambda d: d.update(banner="x")),
        ("stamp", lambda d: d.update(stamp="x")),
        ("slug", lambda d: d["dataset"].update(slug="x/y")),
        ("privmeta", lambda d: d["dataset"].update(private_metadata=False)),
        ("privverified", lambda d: d["dataset"].update(verified_private=False)),
        ("ffname", lambda d: d["feature_file"].update(name="other.npz")),
        ("ffbytes", lambda d: d["feature_file"].update(bytes=0)),
        ("ffsha", lambda d: d["feature_file"].update(sha256="xyz")),
        ("dim", lambda d: d.update(dim=512)),
        ("shape", lambda d: d.update(embed_shape=[2298, 767])),
        ("nimages", lambda d: d.update(n_images=2297)),
        ("ndone", lambda d: d.update(n_done=2297)),
        ("nfailed", lambda d: d.update(n_failed=1)),
        ("noembed", lambda d: d.update(feature_npz_members=["n_done"])),
        ("nondone", lambda d: d.update(feature_npz_members=["embed"])),
        ("reload", lambda d: d.update(feature_reload_ok=False)),
        ("finite", lambda d: d.update(finite=False)),
        ("model", lambda d: d.update(model_id="")),
        ("rev", lambda d: d.update(hf_revision="short")),
        ("wsha", lambda d: d.update(weight_sha256="xyz")),
    ]
    for label, mut in mutations:
        doc = copy.deepcopy(_t1_manifest_doc())
        mut(doc)
        p2 = tmp_path / ("bad_%s.json" % label)
        p2.write_text(json.dumps(doc), encoding="utf-8")
        try:
            T6.load_t1_pins(p2, None)
            raise AssertionError("invalid manifest accepted: %s" % label)
        except E.EvalError as exc:
            assert exc.code == "t1_manifest_invalid", (label, exc.code)

    # invalid backbone configs fail closed
    base = T6.clip_backbone_config(manifest_path=mpath,
                                   expected_manifest_sha256=msha)
    bad_cfgs = [
        ("name", dict(base, name="")),
        ("dim0", dict(base, dim=0)),
        ("ds", dict(base, dataset_sources=[])),
        ("ds_no_mirror", dict(base, dataset_sources=[T6.FEATURE_DATASET_REF])),
        ("timeout", dict(base, session_timeout_seconds=2701)),
        ("wall", dict(base, wall_cap_s=9999.0)),
        ("salts", dict(base, salts=["ad-hoc"])),
        ("dupsalts", dict(base, salts=["b3-fold", "b3-fold"])),
        ("pool", dict(base, poolings=["median"])),
        ("sha", dict(base, file_sha256="xyz")),
        ("shape", dict(base, expected_shape=[2298, 7])),
        ("alpha", dict(base, alpha=1.5)),
        ("n_boot", dict(base, n_boot=0)),
    ]
    for label, c in bad_cfgs:
        try:
            K.validate_backbone_config(c)
            raise AssertionError("invalid config accepted: %s" % label)
        except E.EvalError as exc:
            assert exc.code.startswith("backbone_config"), (label, exc.code)


def test_22_config_enumeration_and_id_schema(tmp_path):
    _, _, cfg = _synthetic_cfg(tmp_path)
    wave = K.enumerate_grid_configs(cfg)
    assert len(wave) == 22
    ids = [c["config_id"] for c in wave]
    assert len(set(ids)) == 22
    assert ids[0] == "clip__b3-fold__max"
    assert ids[1] == "clip__b3-fold__mean"
    assert ids[20] == "clip__p0-split-10__max"
    assert ids[-1] == "clip__p0-split-10__mean"
    import re
    pat = re.compile(r"^clip__(b3-fold|p0-split-\d{2})__(max|mean)$")
    salts_seen = []
    for c in wave:
        assert pat.match(c["config_id"]), c["config_id"]
        assert c["backbone"] == "clip"
        assert c["config_id"] == "%s__%s__%s" % (
            c["backbone"], c["salt"], c["pooling"])
        assert c["salt"] in E.SALTS and c["pooling"] in E.POOLINGS
        if c["salt"] not in salts_seen:
            salts_seen.append(c["salt"])
    assert salts_seen == list(E.SALTS)
    assert {c["pooling"] for c in wave} == {"max", "mean"}
    assert T6.expected_config_ids(cfg) == ids
    assert T6.N_CONFIGS == 22


# --------------------------------------------------------------------------- #
# Kernel metadata and projection gate
# --------------------------------------------------------------------------- #
def test_kernel_metadata_flags(tmp_path):
    _, _, cfg = _synthetic_cfg(tmp_path)
    meta = K.kernel_metadata("test-slug", cfg)
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is False
    assert meta["kernel_type"] == "script"
    assert meta["language"] == "python"
    assert meta["session_timeout_seconds"] == 2400
    assert meta["session_timeout_seconds"] <= 2700
    assert meta["id"] == K.USER + "/test-slug"
    assert meta["title"] == "test-slug"
    assert meta["dataset_sources"] == [K.MIRROR_DATASET_REF,
                                      T6.FEATURE_DATASET_REF]
    assert T6.FEATURE_DATASET_REF in meta["dataset_sources"]
    assert meta["kernel_sources"] == []
    assert meta["competition_sources"] == []
    assert meta["code_file"] == "main.py"


def test_projection_gate(tmp_path, capsys):
    ok = T6.projection_check(22, 70.0, 2160.0)
    assert ok["projected_s"] == 1540.0 and ok["within_cap"] is True
    assert ok["headroom_s"] == 620.0
    over = T6.projection_check(22, 100.0, 2160.0)
    assert over["projected_s"] == 2200.0 and over["within_cap"] is False
    assert over["headroom_s"] == -40.0
    for bad in ((0, 70.0, 2160.0), (22, 0.0, 2160.0), (22, 70.0, 0.0)):
        try:
            T6.projection_check(*bad)
            raise AssertionError("bad projection accepted")
        except E.EvalError as exc:
            assert exc.code == "projection_invalid"
    mpath, msha = _write_t1_manifest(tmp_path)
    out_dir = tmp_path / "emit_over"
    rc = T6.main([
        "--emit", "--out", str(out_dir), "--kernel-slug", "slug",
        "--t1-manifest", str(mpath), "--t1-manifest-sha256", msha,
        "--est-sec-per-config", "100",
        "--protocol-path", str(tmp_path / "NO.md"),
        "--freeze-path", str(tmp_path / "NO.txt")])
    doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 4
    assert doc["ok"] is False and doc["code"] == "projection_exceeds_cap"
    assert doc["projection"]["within_cap"] is False
    assert not (out_dir / "main.py").exists()
    assert not (out_dir / "kernel-metadata.json").exists()
    rc2 = T6.main([
        "--dry-run", "--out", str(tmp_path / "dry_over"),
        "--kernel-slug", "slug", "--t1-manifest", str(mpath),
        "--t1-manifest-sha256", msha, "--est-sec-per-config", "100"])
    doc2 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc2 == 4 and doc2["code"] == "projection_exceeds_cap"
    assert not (tmp_path / "dry_over" / "kernel" / "main.py").exists()


# --------------------------------------------------------------------------- #
# Emitter, dry-run, freeze gate refusal, token scan
# --------------------------------------------------------------------------- #
def test_emit_dry_run_and_freeze_gate(tmp_path, capsys):
    mpath, msha, cfg = _synthetic_cfg(tmp_path)
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)

    rec = T6.dry_run(tmp_path / "dry_real", backbone_cfg=cfg,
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
    assert c["dataset_sources_include_mirror"] is True
    assert c["dataset_sources_include_feature_dataset"] is True
    assert c["feature_sha_pin_present"] is True
    assert c["feature_key"] == "embed" and c["feature_dim"] == 768
    assert len(c["n_configs"]) == 22
    assert c["n_configs"][0] == "clip__b3-fold__max"
    assert c["n_configs"][-1] == "clip__p0-split-10__mean"
    assert c["task"] == "p0-rob-t6"
    assert c["embed_roundtrip"]["ok"] is True
    assert c["embed_roundtrip"]["task"] == "p0-rob-t6"
    assert c["embed_roundtrip"]["file_sha256"] == "1" * 64
    assert c["embed_roundtrip"]["file_bytes"] == 7070290
    assert c["embed_roundtrip"]["wall_cap_s"] == 2160.0
    assert c["projection"]["within_cap"] is True
    assert c["payload_roundtrip"]["ok"] is True
    assert c["token_scan"]["credential_hits"] == 0
    assert c["synthetic"] is False
    rec_pins = rec["kernel"]["embed_pins"]
    assert rec_pins["protocol_sha256"] == psha == rec_pins["freeze_sha256"]
    assert rec_pins["freeze_verified"] is True
    assert rec_pins["task"] == "p0-rob-t6"
    assert rec_pins["n_configs"] == 22
    assert rec_pins["metadata_pins"] == {"bytes": K.METADATA_BYTES,
                                         "sha256": K.METADATA_SHA256}
    br = json.loads((tmp_path / "dry_real" / "build_record.json").read_text())
    assert br["banner"] == E.BANNER and br["stamp"] == E.STAMP
    assert br["task"] == "p0-rob-t6"
    kdir = tmp_path / "dry_real" / "kernel"
    text = (kdir / "main.py").read_text()
    assert E.BANNER in text and E.STAMP in text
    with tempfile.TemporaryDirectory() as td:
        py_compile.compile(str(kdir / "main.py"),
                           cfile=str(Path(td) / "main.pyc"), doraise=True)

    # direct emit
    rec_e = T6.emit_kernel(tmp_path / "kern", backbone_cfg=cfg,
                           kernel_slug="slug", protocol_path=pp,
                           freeze_path=fp)
    assert rec_e["task"] == "p0-rob-t6"
    assert (tmp_path / "kern" / "main.py").is_file()
    assert (tmp_path / "kern" / "kernel-metadata.json").is_file()
    rt = K.payload_roundtrip_check(rec_e)
    assert rt["ok"] is True
    assert rt["files"]["rob_engine.py"]["sha256"] == \
        E.sha256_file(HERE / "rob_engine.py")
    assert rt["files"]["rob_grid_kernel.py"]["sha256"] == \
        E.sha256_file(HERE / "rob_grid_kernel.py")

    # synthetic mode needs no freeze
    rec_s = T6.emit_kernel(tmp_path / "kernel_synth", backbone_cfg=cfg,
                           kernel_slug="slug", protocol_path=pp,
                           freeze_path=tmp_path / "NOPE.txt", synthetic=True)
    assert rec_s["embed_pins"]["synthetic"] is True
    assert rec_s["embed_pins"]["freeze_verified"] is False
    assert K.payload_roundtrip_check(rec_s)["ok"] is True
    assert T6.embed_roundtrip_check(rec_s)["ok"] is True

    # freeze gate refusal paths: no pushable kernel written
    refusals = [
        ("missing", tmp_path / "NOPE.txt", pp, "freeze_missing"),
        ("proto_missing", fp, tmp_path / "NO.md", "freeze_protocol_missing"),
    ]
    fp_bad = tmp_path / "FREEZE_bad.txt"
    fp_bad.write_text("0" * 64 + "\n", encoding="utf-8")
    refusals.append(("wrong_sha", fp_bad, pp, "freeze_sha256_mismatch"))
    fp_none = tmp_path / "FREEZE_none.txt"
    fp_none.write_text("no hash here\n", encoding="utf-8")
    refusals.append(("no_hash", fp_none, pp, "freeze_no_recorded_sha256"))
    fp_mixed = tmp_path / "FREEZE_mixed.txt"
    fp_mixed.write_text("0" * 64 + "\n" + psha + "\n", encoding="utf-8")
    refusals.append(("mixed", fp_mixed, pp, "freeze_sha256_mismatch"))
    for label, frz, proto, code in refusals:
        kdir_r = tmp_path / ("refuse_" + label)
        try:
            T6.emit_kernel(kdir_r, backbone_cfg=cfg, kernel_slug="slug",
                           protocol_path=proto, freeze_path=frz)
            raise AssertionError("freeze refusal accepted: %s" % label)
        except E.EvalError as exc:
            assert exc.code == code, (label, exc.code)
        assert not (kdir_r / "main.py").exists()
        assert not (kdir_r / "kernel-metadata.json").exists()

    # CLI: real dry-run ok, missing freeze refused with rc 3, synthetic ok
    rc = T6.main(["--dry-run", "--out", str(tmp_path / "cli_dry_ok"),
                  "--kernel-slug", "slug", "--t1-manifest", str(mpath),
                  "--t1-manifest-sha256", msha, "--protocol-path", str(pp),
                  "--freeze-path", str(fp)])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 0 and out["ok"] is True
    assert out["task"] == "p0-rob-t6"
    assert out["feature_sha_pin_present"] is True
    assert out["dataset_sources_include_feature_dataset"] is True
    assert out["embed_roundtrip"] is True and out["n_configs"] == 22
    assert out["credential_hits"] == 0
    assert out["metadata"]["is_private"] is True
    assert out["metadata"]["enable_gpu"] is False
    rc2 = T6.main(["--emit", "--out", str(tmp_path / "cli_emit_bad"),
                   "--kernel-slug", "slug", "--t1-manifest", str(mpath),
                   "--t1-manifest-sha256", msha, "--protocol-path", str(pp),
                   "--freeze-path", str(tmp_path / "NOPE.txt")])
    out2 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc2 == 3 and out2["blocked_freeze"] is True
    assert out2["code"] == "freeze_missing"
    assert not (tmp_path / "cli_emit_bad" / "main.py").exists()
    rc3 = T6.main(["--emit", "--out", str(tmp_path / "cli_emit_ok"),
                   "--kernel-slug", "slug", "--t1-manifest", str(mpath),
                   "--t1-manifest-sha256", msha, "--protocol-path", str(pp),
                   "--freeze-path", str(fp)])
    out3 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc3 == 0 and out3["ok"] is True
    assert (tmp_path / "cli_emit_ok" / "main.py").is_file()
    assert out3["embed_pins"]["freeze_verified"] is True
    rc4 = T6.main(["--dry-run", "--out", str(tmp_path / "cli_dry_synth"),
                   "--kernel-slug", "slug", "--t1-manifest", str(mpath),
                   "--t1-manifest-sha256", msha, "--protocol-path", str(pp),
                   "--freeze-path", str(tmp_path / "NOPE.txt"),
                   "--synthetic"])
    out4 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc4 == 0 and out4["ok"] is True and out4["synthetic"] is True
    rc5 = T6.main(["--emit", "--out", str(tmp_path / "x")])
    capsys.readouterr()
    assert rc5 == 2


# --------------------------------------------------------------------------- #
# Local synthetic kernel smoke: task label, private scores, resume skip
# --------------------------------------------------------------------------- #
def _synthetic_setup(tmp_path, n_pos=8, n_neg=8, dim=3, seed=0, signal=0.25,
                     max_iter=80, n_boot=8, wall_cap_s=300.0):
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
        "name": "clip",
        "dim": dim,
        "feature_key": "embed",
        "feature_file_glob": ["p0-rob-feat-test/embed.npz"],
        "dataset_sources": [K.MIRROR_DATASET_REF, T6.FEATURE_DATASET_REF],
        "kernel_sources": [],
        "expected_shape": [n_images, dim],
        "file_sha256": E.sha256_file(npz_path),
        "file_bytes": int(npz_path.stat().st_size),
        "session_timeout_seconds": 600,
        "wall_cap_s": float(wall_cap_s),
        "n_boot": int(n_boot),
        "seed": 0,
        "alpha": 0.05,
        "salts": ["b3-fold"],
        "poolings": ["max"],
        "max_iter": int(max_iter),
    }
    cfg = K.validate_backbone_config(cfg)
    embed = K.build_embed(
        cfg, protocol_sha256="1" * 64, freeze_sha256="1" * 64,
        kernel_slug="test-slug",
        metadata_pins={"bytes": len(csv_bytes),
                       "sha256": E.sha256_bytes(csv_bytes)},
        enforce_pins=False, synthetic=True, freeze_verified=False,
        task_id=T6.TASK_ID)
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
        "out_dir": out_dir, "private_dir": priv_dir, "cfg": cfg,
        "embed": embed, "env": env, "csv_bytes": csv_bytes,
        "cid": E.config_id_of("clip", "b3-fold", "max"),
    }


def test_kernel_local_smoke_task_label_and_resume(tmp_path):
    s = _synthetic_setup(tmp_path)
    assert s["embed"]["task"] == "p0-rob-t6"
    assert s["embed"]["synthetic"] is True
    rc = K.kernel_main(s["embed"], env=s["env"])
    assert rc == 0
    out_dir = s["out_dir"]
    cid = s["cid"]
    assert cid == "clip__b3-fold__max"
    cfg_path = out_dir / (cid + ".json")
    assert cfg_path.is_file()
    obj = json.loads(cfg_path.read_text())
    assert obj["status"] == "OK"
    assert obj["task"] == "p0-rob-t6"
    assert obj["config_id"] == cid
    assert obj["backbone"] == "clip"
    assert obj["salt"] == "b3-fold" and obj["pooling"] == "max"
    assert obj["protocol_sha256"] == "1" * 64
    assert obj["freeze_sha256"] == "1" * 64
    assert obj["metadata_sha256"] == E.sha256_bytes(s["csv_bytes"])
    assert obj["features_sha256"] == s["cfg"]["file_sha256"]
    assert obj["feature_dim"] == 3
    assert obj["banner"] == E.BANNER and obj["stamp"] == E.STAMP
    assert E.assert_aggregate_only(obj) == []
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["task"] == "p0-rob-t6"
    assert manifest["backbone"] == "clip"
    assert manifest["n_configs"] == 1
    assert manifest["all_complete"] is True
    assert manifest["completed"] == [cid]
    assert manifest["skipped_completed"] == []
    assert manifest["n_private_scores_written"] == 1
    e0 = manifest["configs"][0]
    assert e0["config_id"] == cid and e0["status"] == "OK"
    assert e0["json_sha256"] == E.sha256_file(cfg_path)
    # private per-patient scores only in the VM-private directory
    assert sorted(p.name for p in s["private_dir"].glob("*.npz")) == [
        cid + ".npz"]
    assert list(out_dir.glob("*.npz")) == []
    with np.load(s["private_dir"] / (cid + ".npz"),
                 allow_pickle=False) as z:
        for k in ("patient_id", "label", "score_A", "panel_patient_id",
                  "panel_label", "score_A_restricted", "score_B", "score_C",
                  "pins"):
            assert k in z.files, k
        pins = json.loads(str(z["pins"]))
    assert pins["config_id"] == cid and pins["backbone"] == "clip"
    # resume: second run skips the completed config
    done = K.existing_completed_configs(out_dir)
    assert cid in done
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
    evs = [json.loads(line)
           for line in (out_dir / "events.jsonl").read_text().splitlines()
           if line.strip()]
    assert any(e["event"] == "config_skipped_completed" for e in evs)
    assert sum(1 for e in evs if e["event"] == "config_start") == 1
    assert all(e.get("task") == "p0-rob-t6" for e in evs)
    # synthetic embed refuses outside local mode
    env_local_off = dict(s["env"])
    env_local_off.pop("ROB_ALLOW_LOCAL")
    out3 = tmp_path / "out_local_off"
    env_local_off["ROB_OUT_DIR"] = str(out3)
    rc3 = K.kernel_main(s["embed"], env=env_local_off)
    assert rc3 == 1
    err = json.loads((out3 / "kernel_error.json").read_text())
    assert "synthetic_embed_local_only" in err["error"]["message"]


# --------------------------------------------------------------------------- #
# Finalize, pull allowlist, verify results
# --------------------------------------------------------------------------- #
def _stub_config(cid, psha, feature_sha, metadata_sha=K.METADATA_SHA256,
                 n_boot=2000, seed=0):
    parts = cid.split("__")
    arms = {}
    for arm in ("A", "B", "C", "A_restricted"):
        arms[arm] = {
            "auroc": 0.8, "ci": [0.7, 0.9], "n_valid_boot": n_boot,
            "prevalence": 0.5, "edge_lambda_warnings": 0,
            "lambda_by_fold": [
                {"fold": i, "lambda": 1.0, "lambda_index": 6,
                 "edge": False, "inner_auroc": 0.8,
                 "inner_scores": [0.5] * 11} for i in range(E.N_FOLDS)],
        }
    return {
        "banner": E.BANNER, "stamp": E.STAMP, "task": T6.TASK_ID,
        "config_id": cid, "backbone": "clip", "salt": parts[1],
        "pooling": parts[2], "n_boot": n_boot, "seed": seed, "alpha": 0.05,
        "protocol_sha256": psha, "freeze_sha256": psha,
        "metadata_sha256": metadata_sha, "features_sha256": feature_sha,
        "feature_dim": 768, "arm_counts": E.EXPECTED_ARM_COUNTS,
        "arms": arms,
        "primary_delta_select": {"point": 0.1, "ci": [0.05, 0.15],
                                 "n_valid_boot": n_boot},
        "secondary_deltas": {
            "delta_images": {"point": 0.0, "ci": [-0.02, 0.02],
                             "n_valid_boot": n_boot},
            "delta_train": {"point": 0.0, "ci": [-0.02, 0.02],
                            "n_valid_boot": n_boot},
            "decomposition": {
                "A_minus_B": 0.1, "delta_select_plus_delta_images": 0.1,
                "abs_error": 0.0, "tolerance": 1e-12,
                "within_tolerance": True},
        },
        "n_valid_boot": n_boot, "n_valid_boot_panel": n_boot,
        "status": "OK",
    }


def _stub_pulled_intact(pulled, ids, psha, feature_sha):
    (pulled / "out").mkdir(parents=True, exist_ok=True)
    entries = []
    for cid in ids:
        obj = _stub_config(cid, psha, feature_sha)
        p = pulled / "out" / (cid + ".json")
        p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
        entries.append({"config_id": cid, "status": "OK",
                        "json_sha256": E.sha256_file(p),
                        "salt": cid.split("__")[1],
                        "pooling": cid.split("__")[2]})
    manifest = {
        "banner": E.BANNER, "stamp": E.STAMP, "task": T6.TASK_ID,
        "backbone": "clip", "dim": 768, "n_configs": len(ids),
        "all_complete": True, "failed": [], "completed": list(ids),
        "protocol_sha256": psha, "freeze_sha256": psha,
        "metadata_sha256": K.METADATA_SHA256,
        "features_sha256": feature_sha, "n_boot": 2000, "seed": 0,
        "alpha": 0.05, "configs": entries, "events_file": "events.jsonl",
    }
    (pulled / "out" / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    events = {"event": "grid_done", "ts": "2026-12-20T00:00:00Z",
              "task": T6.TASK_ID, "banner": E.BANNER,
              "n_configs": len(ids), "completed": len(ids), "failed": 0}
    (pulled / "out" / "events.jsonl").write_text(
        json.dumps(events, sort_keys=True) + "\n", encoding="utf-8")
    (pulled / "kernel.log").write_text("kernel log\n", encoding="utf-8")
    return manifest


def test_finalize_verify_allowlist_and_refusals(tmp_path, capsys):
    mpath, msha = _write_t1_manifest(tmp_path)
    cfg = T6.clip_backbone_config(manifest_path=mpath,
                                  expected_manifest_sha256=msha)
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    feature_sha = cfg["file_sha256"]
    ids = T6.expected_config_ids(cfg)
    assert len(ids) == 22

    # full 22-config pull -> finalize -> verify through the CLI
    pulled = tmp_path / "pulled"
    _stub_pulled_intact(pulled, ids, psha, feature_sha)
    allow = K.check_pull_allowlist(pulled)
    assert allow["ok"] is True
    assert len(allow["files"]) == 22 + 3
    rc = T6.main(["--finalize", "--pulled", str(pulled), "--out",
                  str(tmp_path / "final"), "--kernel-slug", "slug-x",
                  "--kernel-version", "7", "--t1-manifest", str(mpath),
                  "--t1-manifest-sha256", msha, "--protocol-path", str(pp),
                  "--freeze-path", str(fp)])
    fout = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 0 and fout["ok"] is True
    assert fout["task"] == "p0-rob-t6"
    assert fout["n_configs_finalized"] == 22
    final_dir = tmp_path / "final"
    final_rec = json.loads(
        (final_dir / "finalize_record.json").read_text())
    assert final_rec["task"] == "p0-rob-t6"
    assert fout["finalize_record_sha256"] == \
        E.sha256_file(final_dir / "finalize_record.json")
    fc = json.loads((final_dir / (ids[0] + ".json")).read_text())
    assert fc["kernel_slug"] == "slug-x" and fc["kernel_version"] == 7
    assert fc["kernel"]["kernel_slug"] == "slug-x"
    assert E.assert_aggregate_only(fc) == []
    fm = json.loads((final_dir / "manifest.json").read_text())
    assert fm["kernel_slug"] == "slug-x"
    assert fm["final_json_sha256"][ids[0]] == \
        final_rec["configs"][0]["final_json_sha256"]
    v_out = tmp_path / "verification.json"
    rc_v = T6.main(["--verify", "--out", str(final_dir), "--verify-out",
                    str(v_out), "--t1-manifest", str(mpath),
                    "--t1-manifest-sha256", msha, "--protocol-path", str(pp),
                    "--freeze-path", str(fp)])
    vdoc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc_v == 0 and vdoc["ok"] is True
    assert vdoc["n_checked"] == 22 and vdoc["n_expected"] == 22
    ver = json.loads(v_out.read_text())
    assert ver["ok"] is True and len(ver["configs"]) == 22
    assert ver["configs"][0]["config_id"] == "clip__b3-fold__max"
    assert ver["configs"][0]["kernel_slug"] == "slug-x"
    assert ver["configs"][0]["n_valid_boot"] == 2000

    # verify detects a wrong arm count in one finalized JSON
    p0 = final_dir / (ids[0] + ".json")
    saved = p0.read_text()
    bad = json.loads(saved)
    bad["arm_counts"]["A"]["n_patients"] = 1372
    p0.write_text(json.dumps(bad), encoding="utf-8")
    vr_bad = T6.verify_results(final_dir, ids, backbone_cfg=cfg,
                               protocol_sha256=psha)
    assert vr_bad["ok"] is False
    assert any("arm_counts" in p for p in vr_bad["problems"])
    p0.write_text(saved, encoding="utf-8")

    # (a) missing manifest
    no_man = tmp_path / "pulled_noman"
    (no_man / "out").mkdir(parents=True)
    shutil.copy(pulled / "out" / (ids[0] + ".json"),
                no_man / "out" / (ids[0] + ".json"))
    try:
        T6.finalize_pull(no_man, tmp_path / "f_noman", kernel_slug="s",
                         kernel_version=1, backbone_cfg=cfg,
                         expected_config_ids=ids, protocol_path=pp,
                         freeze_path=fp)
        raise AssertionError("missing manifest accepted")
    except E.EvalError as exc:
        assert exc.code == "manifest_missing"

    # (b) private scores in the pull refused
    with_priv = tmp_path / "pulled_priv"
    shutil.copytree(pulled, with_priv)
    (with_priv / "private_scores").mkdir()
    (with_priv / "private_scores" / (ids[0] + ".npz")).write_bytes(b"PK")
    try:
        T6.finalize_pull(with_priv, tmp_path / "f_priv", kernel_slug="s",
                         kernel_version=1, backbone_cfg=cfg,
                         expected_config_ids=ids, protocol_path=pp,
                         freeze_path=fp)
        raise AssertionError("private scores accepted")
    except E.EvalError as exc:
        assert exc.code == "pull_allowlist_violation"

    # (c) tampered config SHA
    tampered = tmp_path / "pulled_tampered"
    shutil.copytree(pulled, tampered)
    cp = tampered / "out" / (ids[0] + ".json")
    obj = json.loads(cp.read_text())
    obj["note"] = "changed"
    cp.write_text(json.dumps(obj), encoding="utf-8")
    try:
        T6.finalize_pull(tampered, tmp_path / "f_tamp", kernel_slug="s",
                         kernel_version=1, backbone_cfg=cfg,
                         expected_config_ids=ids, protocol_path=pp,
                         freeze_path=fp)
        raise AssertionError("tampered config accepted")
    except E.EvalError as exc:
        assert exc.code == "pulled_sha256_mismatch"

    # (d) forbidden key in a config JSON
    forb = tmp_path / "pulled_forb"
    shutil.copytree(pulled, forb)
    cp = forb / "out" / (ids[0] + ".json")
    obj = json.loads(cp.read_text())
    obj["patient_" + "id"] = "P1"
    cp.write_text(json.dumps(obj), encoding="utf-8")
    try:
        T6.finalize_pull(forb, tmp_path / "f_forb", kernel_slug="s",
                         kernel_version=1, backbone_cfg=cfg,
                         expected_config_ids=ids, protocol_path=pp,
                         freeze_path=fp)
        raise AssertionError("forbidden key accepted")
    except E.EvalError as exc:
        assert exc.code == "aggregate_guard_failed"

    # (e) forbidden key in events
    ev_bad = tmp_path / "pulled_ev"
    shutil.copytree(pulled, ev_bad)
    (ev_bad / "out" / "events.jsonl").write_text(
        json.dumps({"event": "x", "patient_" + "id": "P1"}) + "\n",
        encoding="utf-8")
    try:
        T6.finalize_pull(ev_bad, tmp_path / "f_ev", kernel_slug="s",
                         kernel_version=1, backbone_cfg=cfg,
                         expected_config_ids=ids, protocol_path=pp,
                         freeze_path=fp)
        raise AssertionError("forbidden events key accepted")
    except E.EvalError as exc:
        assert exc.code == "aggregate_guard_failed"

    # (f) freeze mismatch in a config JSON
    frz_bad = tmp_path / "pulled_frz"
    shutil.copytree(pulled, frz_bad)
    cp = frz_bad / "out" / (ids[0] + ".json")
    obj = json.loads(cp.read_text())
    obj["protocol_sha256"] = "0" * 64
    cp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                  encoding="utf-8")
    try:
        T6.finalize_pull(frz_bad, tmp_path / "f_frz", kernel_slug="s",
                         kernel_version=1, backbone_cfg=cfg,
                         expected_config_ids=ids, protocol_path=pp,
                         freeze_path=fp)
        raise AssertionError("freeze mismatch config accepted")
    except E.EvalError as exc:
        assert exc.code == "result_freeze_mismatch"

    # (g) config set mismatch
    try:
        T6.finalize_pull(pulled, tmp_path / "f_set", kernel_slug="s",
                         kernel_version=1, backbone_cfg=cfg,
                         expected_config_ids=ids[:21], protocol_path=pp,
                         freeze_path=fp)
        raise AssertionError("config set mismatch accepted")
    except E.EvalError as exc:
        assert exc.code == "config_set_mismatch"

    # (h) freeze gate missing refuses finalize
    try:
        T6.finalize_pull(pulled, tmp_path / "f_nofreeze", kernel_slug="s",
                         kernel_version=1, backbone_cfg=cfg,
                         expected_config_ids=ids, protocol_path=pp,
                         freeze_path=tmp_path / "NOPE.txt")
        raise AssertionError("missing freeze accepted at finalize")
    except E.EvalError as exc:
        assert exc.code == "freeze_missing"
    rc_nf = T6.main(["--finalize", "--pulled", str(pulled), "--out",
                     str(tmp_path / "f_nf_cli"), "--kernel-slug", "s",
                     "--kernel-version", "1", "--t1-manifest", str(mpath),
                     "--t1-manifest-sha256", msha, "--protocol-path", str(pp),
                     "--freeze-path", str(tmp_path / "NOPE.txt")])
    nf = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc_nf == 3 and nf["blocked_freeze"] is True

    # (i) single-config function-level finalize still works
    one = tmp_path / "pulled_one"
    cid = ids[0]
    _stub_pulled_intact(one, [cid], psha, feature_sha)
    rec1 = T6.finalize_pull(one, tmp_path / "final_one",
                            kernel_slug="slug-y", kernel_version=3,
                            backbone_cfg=cfg, expected_config_ids=[cid],
                            protocol_path=pp, freeze_path=fp)
    assert rec1["n_configs_finalized"] == 1
    assert rec1["task"] == "p0-rob-t6"
    vr1 = T6.verify_results(tmp_path / "final_one", [cid],
                            backbone_cfg=cfg, protocol_sha256=psha)
    assert vr1["ok"] is True and vr1["n_checked"] == 1


# --------------------------------------------------------------------------- #
# Token scan, banned imports, banner/stamp
# --------------------------------------------------------------------------- #
def test_token_scan_and_banner_stamp(tmp_path, capsys):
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

    mpath, msha = _write_t1_manifest(tmp_path)
    cfg = T6.clip_backbone_config(manifest_path=mpath,
                                  expected_manifest_sha256=msha)
    pp, fp, _ = _make_protocol_and_freeze(tmp_path, matching=True)
    rec = T6.emit_kernel(tmp_path / "kern", backbone_cfg=cfg,
                         kernel_slug="slug", protocol_path=pp,
                         freeze_path=fp, synthetic=True)
    scan = K.token_shape_scan_paths(
        [HERE / "rob_engine.py", HERE / "rob_grid_kernel.py",
         Path(__file__).resolve(), Path(rec["dir"])])
    assert scan["credential_hits"] == 0
    assert scan["files_scanned"] >= 4

    t6_text = Path(__file__).resolve().parent.joinpath(
        "t6_grid_clip.py").read_text()
    main_text = (Path(rec["dir"]) / "main.py").read_text()
    assert E.BANNER in t6_text and E.STAMP in t6_text
    assert E.BANNER in main_text and E.STAMP in main_text
    banned = ["cx10" + "_b3_pooling", "cx11" + "_biopsy_arms",
              "b3" + "_eval", "import" + "lib"]
    for text in (t6_text, main_text):
        for name in banned:
            assert name not in text, "banned token found: %s" % name

    out_scan = tmp_path / "token_scan.json"
    rc = T6.main(["--token-scan", "--paths", str(HERE / "t6_grid_clip.py"),
                  str(HERE / "rob_engine.py"),
                  str(HERE / "rob_grid_kernel.py"), "--out", str(out_scan)])
    assert rc == 0
    doc = json.loads(out_scan.read_text())
    assert doc["credential_hits"] == 0
    assert doc["token_files_opened"] is False
    assert doc["banner"] == E.BANNER and doc["stamp"] == E.STAMP
    capsys.readouterr()
