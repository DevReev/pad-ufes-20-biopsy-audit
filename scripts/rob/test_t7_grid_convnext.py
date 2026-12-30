#!/usr/bin/env python3
"""test_t7_grid_convnext.py -- synthetic-fixture tests for the ConvNeXt grid shard.

Banner: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Synthetic fixtures only: no real dataset, metadata, image, features or label
table is read. The local kernel smoke uses a tiny synthetic input tree under
the real mount layout names (mirror dir + p0-rob-feat-convnext dir).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rob_engine as E  # noqa: E402
import rob_grid_kernel as K  # noqa: E402
import t7_grid_convnext as T  # noqa: E402

T2_MEMBERS = ["embed", "n_done", "n_failed", "dim", "n_images"]


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _t2_manifest_dict(*, dim=1024, shape=None, feature_sha="ab" * 32,
                      feature_bytes=1234):
    return {
        "status": "OK",
        "task": "p0-rob-t2",
        "banner": E.BANNER,
        "stamp": E.STAMP,
        "n_done": 2298,
        "n_failed": 0,
        "n_images": 2298,
        "dim": int(dim),
        "embed_shape": list(shape if shape is not None else [2298, dim]),
        "embed_dtype": "float32",
        "finite": True,
        "labels_read": False,
        "feature_npz_members": list(T2_MEMBERS),
        "row_order": ("metadata.csv data-row order (blank rows skipped); "
                      "feature row i = metadata.csv data row i"),
        "feature_file": {"bytes": int(feature_bytes),
                         "name": T.FEATURE_FILE_NAME,
                         "sha256": str(feature_sha)},
        "dataset": {"slug": T.CONVNEXT_DATASET_REF, "private": True,
                    "status": "ready", "version": 1,
                    "files_listed": [T.FEATURE_FILE_NAME,
                                     "p0r2_manifest.json"]},
        "metadata_sha256": K.METADATA_SHA256,
        "model_id": "timm/convnext_base.fb_in22k_ft_in1k",
        "model_name": "convnext_base.fb_in22k_ft_in1k",
        "model_licence": "apache-2.0",
        "weight_sha256": "cd" * 32,
    }


def _write_t2_manifest(path, d):
    p = Path(path)
    p.write_text(json.dumps(d), encoding="utf-8")
    return p


def _t2_info(dim, shape, sha, nbytes, path="synthetic"):
    return {
        "path": str(path),
        "sha256": "ef" * 32,
        "feature_key": "embed",
        "feature_file_name": T.FEATURE_FILE_NAME,
        "feature_sha256": sha,
        "feature_bytes": nbytes,
        "dim": int(dim),
        "expected_shape": [int(x) for x in shape],
        "n_done": int(shape[0]),
        "n_failed": 0,
        "n_images": int(shape[0]),
        "metadata_sha256": K.METADATA_SHA256,
        "dataset_slug": T.CONVNEXT_DATASET_REF,
        "dataset_version": 1,
    }


def _make_protocol_and_freeze(tmp_path, matching=True):
    pp = tmp_path / "PROTOCOL.md"
    pp.write_text("# protocol v-test\nfrozen text\n", encoding="utf-8")
    psha = E.sha256_file(pp)
    fp = tmp_path / "FREEZE.txt"
    if matching:
        fp.write_text("frozen_utc 2026-12-20\nsha256 " + psha + "\n",
                      encoding="utf-8")
    return pp, fp, psha


def _synthetic_grid_setup(tmp_path, n_pos=16, n_neg=16, dim=3, seed=0,
                          signal=0.25, max_iter=10, n_boot=10,
                          wall_cap_s=300.0, session_timeout_seconds=600):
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
    feat_dir = in_root / "p0-rob-feat-convnext"
    feat_dir.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(feats, dtype=np.float32)
    n_images = int(arr.shape[0])
    npz_path = feat_dir / T.FEATURE_FILE_NAME
    np.savez(npz_path, embed=arr)
    feat_sha = E.sha256_file(npz_path)
    feat_bytes = int(npz_path.stat().st_size)
    cfg = {
        "name": T.BACKBONE_NAME,
        "dim": dim,
        "feature_key": "embed",
        "feature_file_glob": list(T.FEATURE_FILE_GLOBS),
        "dataset_sources": [K.MIRROR_DATASET_REF, T.CONVNEXT_DATASET_REF],
        "kernel_sources": [],
        "expected_shape": [n_images, dim],
        "file_sha256": feat_sha,
        "file_bytes": feat_bytes,
        "n_done_key": None,
        "session_timeout_seconds": int(session_timeout_seconds),
        "wall_cap_s": float(wall_cap_s),
        "n_boot": int(n_boot),
        "seed": 0,
        "alpha": 0.05,
        "salts": list(E.SALTS),
        "poolings": list(E.POOLINGS),
        "max_iter": int(max_iter),
    }
    cfg = K.validate_backbone_config(cfg)
    embed = K.build_embed(
        cfg, protocol_sha256="1" * 64, freeze_sha256="1" * 64,
        kernel_slug="p0-rob-t7-synth",
        metadata_pins={"bytes": len(csv_bytes),
                       "sha256": E.sha256_bytes(csv_bytes)},
        enforce_pins=False, synthetic=True, freeze_verified=False,
        task_id=T.TASK_ID)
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
        "feat_sha": feat_sha, "feat_bytes": feat_bytes,
        "t2_info": _t2_info(dim, [n_images, dim], feat_sha, feat_bytes),
        "cid": E.config_id_of(T.BACKBONE_NAME, "b3-fold", "max"),
    }


def _copy_to_pulled(s, dst):
    pulled = Path(dst) / "pulled"
    (pulled / "out").mkdir(parents=True)
    for f in sorted(Path(s["out_dir"]).iterdir()):
        if f.name.endswith(".npz"):
            continue
        shutil.copy2(f, pulled / "out" / f.name)
    (pulled / "p0-rob-t7-synth.log").write_text(
        "kernel log synthetic fixture\n", encoding="utf-8")
    return pulled


@pytest.fixture(scope="module")
def synth_run(tmp_path_factory):
    base = tmp_path_factory.mktemp("t7_synth_run")
    s = _synthetic_grid_setup(base)
    s["rc"] = K.kernel_main(s["embed"], env=s["env"])
    return s


# --------------------------------------------------------------------------- #
# t2 manifest validation and backbone config
# --------------------------------------------------------------------------- #
def test_t2_manifest_validation(tmp_path):
    d = _t2_manifest_dict()
    p = _write_t2_manifest(tmp_path / "valid.json", d)
    info = T.load_t2_manifest(p)
    assert info["feature_sha256"] == "ab" * 32
    assert info["feature_bytes"] == 1234
    assert info["dim"] == 1024 and info["expected_shape"] == [2298, 1024]
    assert info["n_done"] == 2298 and info["n_failed"] == 0
    assert info["dataset_slug"] == T.CONVNEXT_DATASET_REF
    assert info["metadata_sha256"] == K.METADATA_SHA256
    assert info["labels_read"] is False
    assert info["sha256"] == E.sha256_file(p)
    with pytest.raises(E.EvalError) as ei:
        T.load_t2_manifest(tmp_path / "missing.json")
    assert ei.value.code == "t2_manifest_missing"

    def mut(fn):
        dd = json.loads(json.dumps(d))
        fn(dd)
        q = _write_t2_manifest(tmp_path / "mut.json", dd)
        with pytest.raises(E.EvalError) as ex:
            T.load_t2_manifest(q)
        assert ex.value.code == "t2_manifest_invalid"

    mut(lambda x: x.update(status="ERROR"))
    mut(lambda x: x.update(n_done=2297))
    mut(lambda x: x.update(n_failed=1))
    mut(lambda x: x.update(dim=768))
    mut(lambda x: x.update(embed_shape=[2298, 768]))
    mut(lambda x: x.update(embed_dtype="float64"))
    mut(lambda x: x.update(finite=False))
    mut(lambda x: x.update(labels_read=True))
    mut(lambda x: x.update(feature_npz_members=["n_done"]))
    mut(lambda x: x.update(row_order="image order"))
    mut(lambda x: x["feature_file"].update(name="wrong.npz"))
    mut(lambda x: x["feature_file"].update(sha256="nothex"))
    mut(lambda x: x["feature_file"].update(bytes=0))
    mut(lambda x: x["dataset"].update(slug="p0author/other"))
    mut(lambda x: x["dataset"].update(private=False))
    mut(lambda x: x["dataset"].update(status="pending"))
    mut(lambda x: x.update(metadata_sha256="0" * 64))
    # unreadable json
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(E.EvalError) as exb:
        T.load_t2_manifest(bad)
    assert exb.value.code == "t2_manifest_unreadable"


def test_backbone_config_and_22_config_enumeration(tmp_path):
    t2 = _t2_info(1024, T.EXPECTED_SHAPE, "ab" * 32, 9423586)
    cfg = T.convnext_backbone_config(t2)
    assert cfg["name"] == "convnext" and cfg["dim"] == 1024
    assert cfg["feature_key"] == "embed"
    assert cfg["file_sha256"] == "ab" * 32 and cfg["file_bytes"] == 9423586
    assert cfg["expected_shape"] == [2298, 1024]
    assert cfg["n_done_key"] == "n_done"
    assert cfg["dataset_sources"] == [K.MIRROR_DATASET_REF,
                                      T.CONVNEXT_DATASET_REF]
    assert cfg["kernel_sources"] == []
    assert cfg["session_timeout_seconds"] == 2700 <= 2700
    assert cfg["wall_cap_s"] == 2400.0 <= cfg["session_timeout_seconds"]
    assert cfg["n_boot"] == 2000 and cfg["seed"] == 0
    assert abs(cfg["alpha"] - 0.05) < 1e-12
    assert cfg["salts"] == list(E.SALTS)
    assert cfg["poolings"] == ["max", "mean"]
    globs = cfg["feature_file_glob"]
    assert any(g.endswith("p0-rob-feat-convnext/features_convnext.npz")
               for g in globs)
    assert "*/" + T.FEATURE_FILE_NAME in globs
    # remaining-cap deadline rule: min(2400 s, remaining cap)
    assert T.convnext_backbone_config(
        t2, remaining_cap_s=1000.0)["wall_cap_s"] == 1000.0
    assert T.convnext_backbone_config(
        t2, remaining_cap_s=2520.0)["wall_cap_s"] == 2400.0
    for bad in (0.0, -5.0):
        with pytest.raises(E.EvalError) as ex:
            T.convnext_backbone_config(t2, remaining_cap_s=bad)
        assert ex.value.code == "remaining_cap_nonpositive"
    with pytest.raises(E.EvalError) as ex:
        T.convnext_backbone_config(t2, session_timeout_seconds=2701)
    assert ex.value.code == "session_timeout_out_of_range"
    # 22-config enumeration and config id schema
    wave = K.enumerate_grid_configs(cfg)
    ids = [c["config_id"] for c in wave]
    assert len(ids) == 22 and len(set(ids)) == 22
    assert ids == T.expected_config_ids()
    assert ids[0] == "convnext__b3-fold__max"
    assert ids[1] == "convnext__b3-fold__mean"
    assert ids[2] == "convnext__p0-split-01__max"
    assert ids[-1] == "convnext__p0-split-10__mean"
    pat = re.compile(r"^convnext__(b3-fold|p0-split-(0[1-9]|10))__(max|mean)$")
    for c in wave:
        assert pat.match(c["config_id"])
        assert c["backbone"] == "convnext"
        assert c["salt"] in E.SALTS and c["pooling"] in E.POOLINGS
        assert c["config_id"] == E.config_id_of("convnext", c["salt"],
                                                c["pooling"])


# --------------------------------------------------------------------------- #
# Freeze gate refusal and pass (CLI and direct)
# --------------------------------------------------------------------------- #
def test_freeze_gate_refusal_and_pass(tmp_path, capsys):
    t2p = _write_t2_manifest(tmp_path / "t2.json", _t2_manifest_dict())
    pp, fp_ok, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    fp_missing = tmp_path / "NOPE.txt"
    fp_wrong = tmp_path / "wrong.txt"
    fp_wrong.write_text("sha256 " + ("0" * 64) + "\n", encoding="utf-8")
    fp_multi = tmp_path / "multi.txt"
    fp_multi.write_text("sha256 " + psha + "\nsha256 " + ("1" * 64) + "\n",
                        encoding="utf-8")
    fp_nosha = tmp_path / "nosha.txt"
    fp_nosha.write_text("frozen with no hash\n", encoding="utf-8")
    bad_gates = [fp_missing, fp_wrong, fp_multi, fp_nosha]
    for i, fpath in enumerate(bad_gates):
        out = tmp_path / ("refuse_%d" % i)
        rc = T.main(["--dry-run", "--out", str(out), "--kernel-slug",
                     "p0-rob-t7-synth", "--t2-manifest", str(t2p),
                     "--protocol-path", str(pp),
                     "--freeze-path", str(fpath)])
        captured = capsys.readouterr().out
        payload = json.loads(captured.splitlines()[-1])
        assert rc == 3 and payload["ok"] is False
        assert payload["blocked_freeze"] is True
        assert payload["code"].startswith("freeze")
        assert not (out / "build_record.json").exists()
        assert not (out / "kernel" / "main.py").exists()
    # emit refusal too: no pushable kernel written
    out_emit_bad = tmp_path / "emit_bad"
    rc = T.main(["--emit", "--out", str(out_emit_bad), "--kernel-slug",
                 "p0-rob-t7-synth", "--t2-manifest", str(t2p),
                 "--protocol-path", str(pp), "--freeze-path", str(fp_wrong)])
    assert rc == 3
    assert not (out_emit_bad / "main.py").exists()
    assert not (out_emit_bad / "kernel-metadata.json").exists()
    # direct call refusal
    t2_info = T.load_t2_manifest(t2p)
    cfg = T.convnext_backbone_config(t2_info)
    with pytest.raises(E.EvalError) as ei:
        T.emit_convnext_kernel(tmp_path / "direct_bad", backbone_cfg=cfg,
                               kernel_slug="p0-rob-t7-synth",
                               protocol_path=str(pp),
                               freeze_path=str(fp_wrong))
    assert ei.value.code.startswith("freeze")
    assert not (tmp_path / "direct_bad" / "main.py").exists()
    # matching freeze passes dry-run: pins recorded, feature sha in kernel
    out_ok = tmp_path / "dry_ok"
    rc = T.main(["--dry-run", "--out", str(out_ok), "--kernel-slug",
                 "p0-rob-t7-synth", "--t2-manifest", str(t2p),
                 "--protocol-path", str(pp), "--freeze-path", str(fp_ok)])
    payload = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rc == 0 and payload["ok"] is True
    assert payload["freeze_verified"] is True
    assert payload["protocol_sha256"] == payload["freeze_sha256"] == psha
    assert payload["feature_pin"]["feature_sha256"] == "ab" * 32
    assert payload["feature_pin"]["feature_bytes"] == 1234
    assert payload["n_configs"] == 22
    rec = json.loads((out_ok / "build_record.json").read_text())
    assert rec["task"] == "p0-rob-t7" and rec["dry_run"] is True
    assert rec["checks"]["ok"] is True
    assert rec["checks"]["freeze_verified"] is True
    assert rec["checks"]["feature_pin_present"] is True
    assert rec["checks"]["feature_dataset_included"] is True
    assert rec["checks"]["mirror_included"] is True
    assert rec["checks"]["kernel_sources_empty"] is True
    assert rec["checks"]["n_configs_expected_22"] is True
    main_text = (out_ok / "kernel" / "main.py").read_text()
    assert ("ab" * 32) in main_text and T.FEATURE_FILE_NAME in main_text
    assert T.CONVNEXT_DATASET_REF in main_text
    meta = json.loads((out_ok / "kernel" / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False and meta["enable_internet"] is False
    assert meta["kernel_sources"] == []
    assert meta["dataset_sources"] == [K.MIRROR_DATASET_REF,
                                       T.CONVNEXT_DATASET_REF]
    assert meta["kernel_type"] == "script" and meta["language"] == "python"
    assert meta["session_timeout_seconds"] <= 2700
    assert meta["id"] == "p0author/p0-rob-t7-synth"
    # matching freeze passes emit
    out_emit = tmp_path / "emit_ok"
    rc = T.main(["--emit", "--out", str(out_emit), "--kernel-slug",
                 "p0-rob-t7-synth", "--t2-manifest", str(t2p),
                 "--protocol-path", str(pp), "--freeze-path", str(fp_ok)])
    epay = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rc == 0 and epay["ok"] is True and epay["n_configs"] == 22
    assert (out_emit / "main.py").is_file()
    assert (out_emit / "kernel-metadata.json").is_file()


# --------------------------------------------------------------------------- #
# Dry-run synthetic checks
# --------------------------------------------------------------------------- #
def test_dry_run_synthetic(tmp_path):
    t2 = _t2_info(1024, T.EXPECTED_SHAPE, "ab" * 32, 9423586)
    cfg = T.convnext_backbone_config(t2)
    rec = T.dry_run(tmp_path / "synth", backbone_cfg=cfg,
                    kernel_slug="p0-rob-t7-synth",
                    t2_info=t2, synthetic=True)
    c = rec["checks"]
    assert c["ok"] is True and c["compiles"] is True
    assert c["is_private"] is True and c["enable_gpu"] is False
    assert c["enable_tpu"] is False and c["enable_internet"] is False
    assert c["kernel_type"] == "script" and c["language"] == "python"
    assert c["session_timeout_le_2700"] is True
    assert c["n_configs"] == T.expected_config_ids()
    assert c["feature_pin_present"] is True
    assert c["feature_dataset_included"] is True
    assert c["mirror_included"] is True
    assert c["dataset_sources_exact"] is True
    assert c["kernel_sources_empty"] is True
    assert c["payload_roundtrip"]["ok"] is True
    assert c["token_scan"]["credential_hits"] == 0
    assert c["freeze_verified"] is False
    assert c["n_boot"] == 2000 and c["seed"] == 0
    assert c["wall_cap_s"] == 2400.0
    assert rec["synthetic"] is True
    assert rec["task"] == "p0-rob-t7"
    br = json.loads((tmp_path / "synth" / "build_record.json").read_text())
    assert br["banner"] == T.BANNER and br["stamp"] == T.STAMP
    assert br["checks"]["n_configs_expected_22"] is True


# --------------------------------------------------------------------------- #
# Local synthetic kernel: 22 configs, resume, deadline, fail-closed
# --------------------------------------------------------------------------- #
def test_synthetic_kernel_full_22_configs(synth_run):
    s = synth_run
    assert s["rc"] == 0
    out = Path(s["out_dir"])
    priv = Path(s["private_dir"])
    manifest = json.loads((out / "manifest.json").read_text())
    ids = T.expected_config_ids()
    assert manifest["task"] == T.TASK_ID
    assert manifest["banner"] == T.BANNER and manifest["stamp"] == T.STAMP
    assert manifest["backbone"] == "convnext"
    assert manifest["all_complete"] is True and manifest["n_configs"] == 22
    assert manifest["completed"] == ids
    assert manifest["failed"] == [] and manifest["not_run_deadline"] == []
    assert manifest["wall_over_cap"] is False
    assert manifest["n_private_scores_written"] == 22
    assert manifest["protocol_sha256"] == manifest["freeze_sha256"] == "1" * 64
    assert manifest["features_sha256"] == s["feat_sha"]
    assert manifest["metadata_sha256"] == E.sha256_bytes(s["csv_bytes"])
    assert manifest["n_boot"] == 10 and manifest["seed"] == 0
    assert manifest["wall_cap_s"] == 300.0
    assert manifest["features"]["feature_key"] == "embed"
    assert manifest["features"]["shape"] == [s["n_images"], 3]
    files = sorted(p.name for p in out.iterdir())
    assert files == sorted(["manifest.json", "events.jsonl"]
                           + [c + ".json" for c in ids])
    assert not list(out.glob("*.npz"))
    assert not list(out.rglob("private_scores"))
    assert len(list(priv.glob("*.npz"))) == 22
    pat = re.compile(r"^convnext__(b3-fold|p0-split-(0[1-9]|10))__(max|mean)$")
    for cid in ids:
        assert pat.match(cid)
        obj = json.loads((out / (cid + ".json")).read_text())
        assert obj["status"] == "OK" and obj["task"] == T.TASK_ID
        assert obj["config_id"] == cid and obj["backbone"] == "convnext"
        assert obj["n_boot"] == 10 and obj["seed"] == 0
        assert E.assert_aggregate_only(obj) == []
        assert obj["protocol_sha256"] == obj["freeze_sha256"] == "1" * 64
        san = T.check_config_sanity(
            obj, expected_config_id=cid, protocol_sha256="1" * 64,
            freeze_sha256="1" * 64,
            metadata_sha256=manifest["metadata_sha256"],
            features_sha256=manifest["features_sha256"], strict=False)
        assert san["ok"], san["failures"]
        # strict real-data checks catch the synthetic counts / bootstrap
        san_strict = T.check_config_sanity(
            obj, expected_config_id=cid, strict=True)
        assert san_strict["ok"] is False
        assert any(f.startswith("arm_counts.") for f in san_strict["failures"])
        assert "n_boot_2000" in san_strict["failures"]
    events = [json.loads(ln) for ln in
              (out / "events.jsonl").read_text().splitlines() if ln.strip()]
    assert sum(1 for e in events if e["event"] == "config_done") == 22
    gd = [e for e in events if e["event"] == "grid_done"]
    assert gd and gd[-1]["all_complete"] is True
    assert all(e["task"] == T.TASK_ID for e in events)


def test_resume_skips_completed(tmp_path, synth_run):
    s = synth_run
    out2 = tmp_path / "out2"
    shutil.copytree(s["out_dir"], out2)
    orig_manifest = json.loads((out2 / "manifest.json").read_text())
    ids = T.expected_config_ids()
    drop = ids[1]
    junk = ids[7]
    orig_drop = json.loads((out2 / (drop + ".json")).read_text())
    orig_junk = json.loads((out2 / (junk + ".json")).read_text())
    (out2 / (drop + ".json")).unlink()
    (out2 / (junk + ".json")).write_text(
        json.dumps({"status": "ERROR", "config_id": junk}), encoding="utf-8")
    env = dict(s["env"])
    env["ROB_OUT_DIR"] = str(out2)
    env["ROB_PRIVATE_DIR"] = str(tmp_path / "priv2")
    rc = K.kernel_main(s["embed"], env=env)
    assert rc == 0
    m = json.loads((out2 / "manifest.json").read_text())
    assert m["all_complete"] is True and m["completed"] == ids
    assert sorted(m["skipped_completed"]) == sorted(
        set(ids) - {drop, junk})
    stat = {e["config_id"]: e["status"] for e in m["configs"]}
    assert stat[drop] == "OK" and stat[junk] == "OK"
    assert all(stat[c] == "SKIP_COMPLETED"
               for c in ids if c not in (drop, junk))
    # skipped configs untouched; recomputed configs identical except elapsed_s
    for c in (drop, junk):
        new_obj = json.loads((out2 / (c + ".json")).read_text())
        old_obj = orig_drop if c == drop else orig_junk
        assert new_obj["status"] == "OK" and new_obj["config_id"] == c
        new_obj.pop("elapsed_s")
        old_obj.pop("elapsed_s")
        assert new_obj == old_obj
    for c in ids:
        if c in (drop, junk):
            continue
        assert (out2 / (c + ".json")).read_bytes() == (
            Path(s["out_dir"]) / (c + ".json")).read_bytes()
    orig = {e["config_id"]: e["json_sha256"]
            for e in orig_manifest["configs"]}
    new = {e["config_id"]: e["json_sha256"] for e in m["configs"]}
    for c in ids:
        if c not in (drop, junk):
            assert new[c] == orig[c]


def test_kernel_deadline_marks_not_run(tmp_path):
    s = _synthetic_grid_setup(tmp_path, wall_cap_s=1e-6)
    rc = K.kernel_main(s["embed"], env=s["env"])
    assert rc == 0
    m = json.loads((s["out_dir"] / "manifest.json").read_text())
    assert m["all_complete"] is False
    assert len(m["not_run_deadline"]) == 22
    assert m["completed"] == []
    assert not list(Path(s["out_dir"]).glob("convnext__*.json"))
    assert m["wall_cap_s"] == 1e-6


def test_kernel_fail_closed(tmp_path):
    # 1) feature sha mismatch
    s1 = _synthetic_grid_setup(tmp_path / "a")
    emb1 = json.loads(json.dumps(s1["embed"]))
    emb1["backbone"]["file_sha256"] = "0" * 64
    rc1 = K.kernel_main(emb1, env=s1["env"])
    assert rc1 == 1
    err1 = json.loads((s1["out_dir"] / "kernel_error.json").read_text())
    assert err1["status"] == "ERROR"
    assert err1["error"]["code"] == "feature_file_sha256_mismatch"
    # 2) synthetic embed refuses outside local mode
    s2 = _synthetic_grid_setup(tmp_path / "b")
    env2 = dict(s2["env"])
    env2.pop("ROB_ALLOW_LOCAL")
    env2["KAGGLE_KERNEL_RUN_TYPE"] = "Batch"
    rc2 = K.kernel_main(s2["embed"], env=env2)
    assert rc2 == 1
    err2 = json.loads((s2["out_dir"] / "kernel_error.json").read_text())
    assert "synthetic_embed_local_only" in err2["error"]["message"]
    # 3) non-synthetic embed without freeze pins
    s3 = _synthetic_grid_setup(tmp_path / "c")
    emb3 = json.loads(json.dumps(s3["embed"]))
    emb3["synthetic"] = False
    emb3["freeze_verified"] = False
    emb3["protocol_sha256"] = None
    emb3["freeze_sha256"] = None
    env3 = dict(s3["env"])
    env3["KAGGLE_KERNEL_RUN_TYPE"] = "Batch"
    rc3 = K.kernel_main(emb3, env=env3)
    assert rc3 == 1
    err3 = json.loads((s3["out_dir"] / "kernel_error.json").read_text())
    assert err3["error"]["code"] == "freeze_pin_missing_or_mismatch"
    # 4) metadata sha mismatch
    s4 = _synthetic_grid_setup(tmp_path / "d")
    emb4 = json.loads(json.dumps(s4["embed"]))
    emb4["metadata_pins"]["sha256"] = "0" * 64
    rc4 = K.kernel_main(emb4, env=s4["env"])
    assert rc4 == 1
    err4 = json.loads((s4["out_dir"] / "kernel_error.json").read_text())
    assert err4["error"]["code"] == "metadata_sha256_mismatch"


# --------------------------------------------------------------------------- #
# Finalize, verify and pulled-file guards
# --------------------------------------------------------------------------- #
def test_finalize_verify_and_guards(tmp_path, synth_run, capsys):
    s = synth_run
    t2_info = s["t2_info"]
    pulled = _copy_to_pulled(s, tmp_path / "ok")
    out_dir = tmp_path / "out_final"
    rec = T.finalize_pull_t7(
        pulled, out_dir, kernel_slug="p0-rob-t7-synth", kernel_version=7,
        t2_info=t2_info, synthetic=True,
        receipts_path=tmp_path / "receipts" / "verification.json")
    assert rec["ok"] is True
    assert rec["summary"]["n_configs"] == 22
    assert rec["summary"]["all_status_OK"] is True
    assert rec["summary"]["all_sanity_ok"] is True
    assert rec["aggregate_guard"]["ok"] is True
    assert rec["events_check"]["ok"] is True
    assert rec["events_check"]["n_config_done"] == 22
    rp = tmp_path / "receipts" / "verification.json"
    assert rp.is_file()
    rrec = json.loads(rp.read_text())
    assert rrec["task"] == T.TASK_ID and rrec["ok"] is True
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "finalize_record.json").is_file()
    ids = T.expected_config_ids()
    fin_files = sorted(p.name for p in out_dir.glob("convnext__*.json"))
    assert fin_files == sorted(c + ".json" for c in ids)
    fm = json.loads((out_dir / "manifest.json").read_text())
    assert fm["kernel_slug"] == "p0-rob-t7-synth"
    assert fm["kernel_version"] == 7
    assert set(fm["final_json_sha256"]) == set(ids)
    for cid in ids:
        obj = json.loads((out_dir / (cid + ".json")).read_text())
        assert obj["kernel_slug"] == "p0-rob-t7-synth"
        assert obj["kernel_version"] == 7
    ver = T.verify_out_dir(
        out_dir, t2_info=t2_info, kernel_slug="p0-rob-t7-synth",
        kernel_version=7, strict=False)
    assert ver["ok"] is True, ver["failures"]
    assert ver["n_configs"] == 22
    # --verify CLI on the finalized dir (synthetic t2 manifest file)
    t2_manifest_file = _write_t2_manifest(
        tmp_path / "t2_sha.json",
        _t2_manifest_dict(feature_sha=s["feat_sha"],
                          feature_bytes=s["feat_bytes"]))
    rc = T.main(["--verify", "--out", str(out_dir), "--t2-manifest",
                 str(t2_manifest_file), "--kernel-slug", "p0-rob-t7-synth",
                 "--kernel-version", "7", "--synthetic"])
    vpay = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rc == 0 and vpay["ok"] is True and vpay["n_configs"] == 22
    # --verify strict rejects synthetic dims/counts
    rc_strict = T.main(["--verify", "--out", str(out_dir), "--t2-manifest",
                        str(t2_manifest_file)])
    capsys.readouterr()
    assert rc_strict == 1

    # negative: npz / private scores in pulled -> allowlist violation
    p2 = _copy_to_pulled(s, tmp_path / "npz")
    (p2 / "out" / "private_scores").mkdir()
    np.savez(p2 / "out" / "private_scores" / "scores.npz", a=np.zeros(2))
    with pytest.raises(E.EvalError) as e2:
        T.finalize_pull_t7(p2, tmp_path / "o2", kernel_slug="slug",
                           kernel_version=1, t2_info=t2_info, synthetic=True)
    assert e2.value.code in ("pull_allowlist_violation",
                             "pulled_layout_invalid")

    # negative: unexpected file in pulled root -> allowlist violation
    p3 = _copy_to_pulled(s, tmp_path / "extra")
    (p3 / "extra.json").write_text("{}", encoding="utf-8")
    with pytest.raises(E.EvalError) as e3:
        T.finalize_pull_t7(p3, tmp_path / "o3", kernel_slug="slug",
                           kernel_version=1, t2_info=t2_info, synthetic=True)
    assert e3.value.code == "pull_allowlist_violation"

    # negative: missing one config file -> layout invalid
    p4 = _copy_to_pulled(s, tmp_path / "missing")
    (p4 / "out" / (T.expected_config_ids()[0] + ".json")).unlink()
    with pytest.raises(E.EvalError) as e4:
        T.finalize_pull_t7(p4, tmp_path / "o4", kernel_slug="slug",
                           kernel_version=1, t2_info=t2_info, synthetic=True)
    assert e4.value.code == "pulled_layout_invalid"

    # negative: kernel_error.json present -> layout invalid
    p5 = _copy_to_pulled(s, tmp_path / "err")
    (p5 / "out" / "kernel_error.json").write_text(
        json.dumps({"status": "ERROR"}), encoding="utf-8")
    with pytest.raises(E.EvalError) as e5:
        T.finalize_pull_t7(p5, tmp_path / "o5", kernel_slug="slug",
                           kernel_version=1, t2_info=t2_info, synthetic=True)
    assert e5.value.code == "pulled_layout_invalid"

    # negative: tampered config JSON -> sha mismatch against manifest
    p6 = _copy_to_pulled(s, tmp_path / "tamper")
    c0 = T.expected_config_ids()[0]
    obj = json.loads((p6 / "out" / (c0 + ".json")).read_text())
    obj["arms"]["A"]["auroc"] = 0.0
    (p6 / "out" / (c0 + ".json")).write_text(json.dumps(obj),
                                             encoding="utf-8")
    with pytest.raises(E.EvalError) as e6:
        T.finalize_pull_t7(p6, tmp_path / "o6", kernel_slug="slug",
                           kernel_version=1, t2_info=t2_info, synthetic=True)
    assert e6.value.code == "pulled_sha256_mismatch"

    # negative: forbidden key token in pulled file -> aggregate guard fails
    p7 = _copy_to_pulled(s, tmp_path / "forbidden")
    (p7 / "out" / "manifest.json").write_text(
        (p7 / "out" / "manifest.json").read_text().replace(
            '"backbone"', '"patient_id": [], "backbone"'),
        encoding="utf-8")
    guard = T.guard_pulled_files(p7)
    assert guard["ok"] is False
    assert any("patient_id" in x for x in guard["problems"])
    with pytest.raises(E.EvalError) as e7:
        T.finalize_pull_t7(p7, tmp_path / "o7", kernel_slug="slug",
                           kernel_version=1, t2_info=t2_info, synthetic=True)
    assert e7.value.code == "aggregate_guard_failed"

    # negative: forbidden key assignment in a kernel log -> text guard fails
    p8 = _copy_to_pulled(s, tmp_path / "logbad")
    (p8 / "p0-rob-t7-synth.log").write_text(
        "rows: patient_id=K0001\n", encoding="utf-8")
    guard8 = T.guard_pulled_files(p8)
    assert guard8["ok"] is False
    assert any("patient_id" in x for x in guard8["problems"])
    with pytest.raises(E.EvalError) as e8:
        T.finalize_pull_t7(p8, tmp_path / "o8", kernel_slug="slug",
                           kernel_version=1, t2_info=t2_info, synthetic=True)
    assert e8.value.code == "aggregate_guard_failed"
    # a benign log mentioning method prose is not a key assignment
    p9 = _copy_to_pulled(s, tmp_path / "logok")
    (p9 / "p0-rob-t7-synth.log").write_text(
        "fold rule uses patient_id in a description, no rows\n",
        encoding="utf-8")
    assert T.guard_pulled_files(p9)["ok"] is True


# --------------------------------------------------------------------------- #
# Sanity-check mutation coverage
# --------------------------------------------------------------------------- #
def test_config_sanity_mutations(synth_run):
    s = synth_run
    cid = T.expected_config_ids()[0]
    base = json.loads((Path(s["out_dir"]) / (cid + ".json")).read_text())
    kwargs = dict(expected_config_id=cid, protocol_sha256="1" * 64,
                  freeze_sha256="1" * 64,
                  metadata_sha256=base["metadata_sha256"],
                  features_sha256=base["features_sha256"],
                  expected_dim=3, strict=False)
    assert T.check_config_sanity(base, **kwargs)["ok"] is True

    def fails(mutator, field_name, **kw):
        obj = json.loads(json.dumps(base))
        mutator(obj)
        res = T.check_config_sanity(obj, **(kw or kwargs))
        assert res["ok"] is False
        assert any(field_name in f for f in res["failures"]), (
            field_name, res["failures"])

    fails(lambda o: o.update(status="ERROR"), "status_OK")
    fails(lambda o: o.update(task="p0-rob-t4"), "task")
    fails(lambda o: o.update(config_id="convnext__p0-split-99__max"),
          "config_id_matches_filename")
    fails(lambda o: o["arms"]["A"].update(prevalence=0.99),
          "arms.A.prevalence")
    fails(lambda o: o["arms"]["A"].update(edge_lambda_warnings=99),
          "arms.A.edge_count_matches_folds")
    fails(lambda o: o["arm_counts"]["A"].update(n_patients=100),
          "pos_neg_sum")
    fails(lambda o: o["data"].update(patients_crossing_outer_folds=1),
          "data.patients_crossing_outer_folds",
          **{**kwargs, "strict": True})
    fails(lambda o: o["arms"]["B"].update(n_valid_boot=0),
          "arms.B.n_valid_boot_range")
    fails(lambda o: o["primary_delta_select"].update(n_valid_boot=0),
          "primary_delta_select.n_valid_boot_range")
    fails(lambda o: o["secondary_deltas"]["decomposition"].update(
        within_tolerance=False), "decomposition_within_tolerance")
    fails(lambda o: o.update(protocol_sha256="2" * 64),
          "protocol_sha256")
    fails(lambda o: o.update(metadata_sha256="2" * 64),
          "metadata_sha256")
    fails(lambda o: o.update(features_sha256="2" * 64), "features_sha256")
    fails(lambda o: o.update(patient_id=[]), "aggregate_only")
    fails(lambda o: o.update(n_boot=1999), "n_boot_2000",
          **{**kwargs, "strict": True})
    fails(lambda o: o.update(seed=1), "seed_0",
          **{**kwargs, "strict": True})
    fails(lambda o: o.update(n_valid_boot=10), "n_valid_boot_2000",
          **{**kwargs, "strict": True})


# --------------------------------------------------------------------------- #
# Token scan and module hygiene
# --------------------------------------------------------------------------- #
def test_token_scan_and_module_hygiene(tmp_path, capsys):
    scan = K.token_shape_scan_paths([Path(T.__file__).resolve()])
    assert scan["credential_hits"] == 0
    assert scan["files_scanned"] == 1
    assert scan["token_files_opened"] is False
    fake = tmp_path / "fake.txt"
    fake.write_text("token=" + "hf_" + ("A" * 24) + "\n", encoding="utf-8")
    scan_fake = K.token_shape_scan_paths([fake])
    assert scan_fake["credential_hits"] >= 1
    # module carries banner and stamp
    src = Path(T.__file__).resolve().read_text(encoding="utf-8")
    assert T.BANNER in src and T.STAMP in src
    out = tmp_path / "token_scan.json"
    rc = T.main(["--token-scan", "--paths", str(Path(T.__file__).resolve()),
                 "--out", str(out)])
    pay = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rc == 0 and pay["ok"] is True and pay["credential_hits"] == 0
    assert json.loads(out.read_text())["credential_hits"] == 0
