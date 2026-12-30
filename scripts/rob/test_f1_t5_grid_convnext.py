#!/usr/bin/env python3
"""test_f1_t5_grid_convnext.py -- synthetic-fixture tests for the fix1 ConvNeXt shard.

Banner: Paper 0, frozen protocol v1.0; pre-specified analysis
Tier X:  EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:   RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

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
import f1_t5_grid_convnext as T  # noqa: E402


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _make_protocol_and_freeze(tmp_path, matching=True):
    pp = tmp_path / "PROTOCOL.md"
    pp.write_text("# protocol v1.0 test\nfrozen text for t5\n", encoding="utf-8")
    psha = E.sha256_file(pp)
    fp = tmp_path / "FREEZE.txt"
    if matching:
        fp.write_text("frozen_utc 2026-12-20\nsha256 " + psha + "\n",
                      encoding="utf-8")
    return pp, fp, psha


def _synthetic_grid_setup(tmp_path, n_pos=8, n_neg=8, dim=3, seed=0,
                          signal=0.25, max_iter=40, n_boot=10,
                          protocol_boot_n=25, wall_cap_s=600.0,
                          session_timeout_seconds=600):
    rng = np.random.default_rng(seed)
    rows = []
    feats = []
    for pi in range(n_pos + n_neg):
        pid = "K%04d" % pi
        positive = pi < n_pos
        diag = "BCC" if positive else "ACK"
        n_img = 1 + (pi % 2)
        # all positives are biopsied (identity applicable, like the real data);
        # half of the negatives are biopsied (retained) and half removed
        biopsied = True if positive else ((pi - n_pos) % 2 == 0)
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
        "feature_key": T.FEATURE_KEY,
        "feature_file_glob": list(T.FEATURE_FILE_GLOBS),
        "dataset_sources": [T.MIRROR_DATASET_REF, T.FEATURE_DATASET_REF],
        "kernel_sources": [],
        "expected_shape": [n_images, dim],
        "file_sha256": feat_sha,
        "file_bytes": feat_bytes,
        "n_done_key": None,
        "session_timeout_seconds": int(session_timeout_seconds),
        "wall_cap_s": float(wall_cap_s),
        "n_boot": int(n_boot),
        "seed": int(E.PROTOCOL_BOOT_SEED),
        "alpha": float(E.ALPHA),
        "salts": list(E.SALTS),
        "poolings": list(E.POOLINGS),
        "max_iter": int(max_iter),
        "per_config_bootstrap": False,
        "protocol_boot_n": int(protocol_boot_n),
    }
    cfg = K.validate_backbone_config(cfg)
    embed = K.build_embed(
        cfg, protocol_sha256="1" * 64, freeze_sha256="1" * 64,
        kernel_slug="p0-fix1-t5-synth",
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
        "cid": E.config_id_of(T.BACKBONE_NAME, "b3-fold", "max"),
    }


def _copy_to_pulled(s, dst):
    pulled = Path(dst) / "pulled"
    out = pulled / "out"
    (out / "scores").mkdir(parents=True)
    for f in sorted(Path(s["out_dir"]).iterdir()):
        if f.is_dir():
            continue
        if f.name.endswith(".npz"):
            continue
        shutil.copy2(f, out / f.name)
    for f in sorted((Path(s["out_dir"]) / "scores").iterdir()):
        if f.is_file():
            shutil.copy2(f, out / "scores" / f.name)
    (pulled / "p0-fix1-t5-synth.log").write_text(
        "kernel log synthetic fixture\n", encoding="utf-8")
    return pulled


def _make_reference_dir(s, dst):
    ref = Path(dst) / "ref"
    ref.mkdir(parents=True, exist_ok=True)
    for cid in T.expected_config_ids():
        src = Path(s["out_dir"]) / (cid + ".json")
        shutil.copy2(src, ref / (cid + ".json"))
    return ref


@pytest.fixture(scope="module")
def synth_run(tmp_path_factory):
    base = tmp_path_factory.mktemp("t5_synth_run")
    s = _synthetic_grid_setup(base)
    s["rc"] = K.kernel_main(s["embed"], env=s["env"])
    return s


# --------------------------------------------------------------------------- #
# Backbone config, pins, 22-config enumeration, cap/projection refusals
# --------------------------------------------------------------------------- #
def test_shard_config_pins_and_22_config_ids():
    cfg = T.convnext_shard_config()
    assert cfg["name"] == "convnext" and cfg["dim"] == 1024
    assert cfg["feature_key"] == "embed"
    assert cfg["file_sha256"] == T.FEATURE_SHA256 == \
        "568c4839cd63d368ca7982a40c2fec7640c7c2e5b0be09c3672267a6c0114f09"
    assert cfg["file_bytes"] == T.FEATURE_BYTES == 9423586
    assert cfg["expected_shape"] == [2298, 1024]
    assert cfg["dataset_sources"] == [T.MIRROR_DATASET_REF,
                                      T.FEATURE_DATASET_REF]
    assert T.FEATURE_DATASET_REF == "p0author/p0-rob-feat-convnext"
    assert cfg["kernel_sources"] == []
    assert cfg["feature_file_glob"] == list(T.FEATURE_FILE_GLOBS)
    assert cfg["session_timeout_seconds"] == 2700 <= 2700
    assert cfg["wall_cap_s"] == 2400.0
    assert cfg["max_iter"] == 500 and cfg["gtol"] == 1e-6
    assert cfg["ftol"] == 1e-12
    assert cfg["n_boot"] == E.N_BOOT == 2000
    assert cfg["seed"] == E.PROTOCOL_BOOT_SEED == 20261220
    assert cfg["protocol_boot_n"] == E.PROTOCOL_BOOT_N == 5000
    assert abs(cfg["alpha"] - 0.05) < 1e-12
    assert cfg["per_config_bootstrap"] is False
    assert cfg["salts"] == list(E.SALTS) and cfg["poolings"] == ["max", "mean"]

    wave = K.enumerate_grid_configs(cfg)
    ids = [c["config_id"] for c in wave]
    assert len(ids) == 22 and len(set(ids)) == 22
    assert ids == T.EXPECTED_CONFIG_IDS == T.expected_config_ids()
    assert ids[0] == "convnext__b3-fold__max"
    assert ids[1] == "convnext__b3-fold__mean"
    assert ids[2] == "convnext__p0-split-01__max"
    assert ids[-1] == "convnext__p0-split-10__mean"
    for cid in ids:
        assert T.CONFIG_ID_RE.match(cid), cid
    for bad in ("convnext__p0-split-11__max", "convnext__p0-split-00__max",
                "convnext__b3-fold__median", "clip__b3-fold__max",
                "convnext__b3-fold"):
        assert not T.CONFIG_ID_RE.match(bad), bad
    # reference dir from rob-t7 is present and carries the 22 configs
    ref = Path(T.REFERENCE_DIR_DEFAULT)
    assert ref.is_dir()
    for cid in ids:
        assert (ref / (cid + ".json")).is_file()


def test_engine_pins(tmp_path):
    pins = T.load_engine_pins()
    assert pins["ok"] is True
    for rel in T.ENGINE_FILES:
        assert pins["files"][rel]["live_sha256"] == T.EXPECTED_ENGINE_SHA[rel]
        assert pins["files"][rel]["record_sha256"] == \
            T.EXPECTED_ENGINE_SHA[rel]
    rec = Path(T.ENGINE_CHANGE_RECORD_DEFAULT)
    assert rec.is_file()
    data = json.loads(rec.read_text())
    for rel in T.ENGINE_FILES:
        assert data["post_change_files"][rel]["sha256"] == \
            T.EXPECTED_ENGINE_SHA[rel]
    # missing change record -> refuse
    with pytest.raises(E.EvalError) as ei:
        T.load_engine_pins(tmp_path / "missing.json")
    assert ei.value.code == "engine_pin_record_missing"
    # wrong recorded sha -> refuse
    bad = json.loads(json.dumps(data))
    bad["post_change_files"]["rob_engine.py"]["sha256"] = "0" * 64
    pbad = tmp_path / "bad_record.json"
    pbad.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(E.EvalError) as ei2:
        T.load_engine_pins(pbad)
    assert ei2.value.code == "engine_pin_mismatch"
    # altered live module dir -> refuse
    md = tmp_path / "mods"
    md.mkdir()
    for rel in T.ENGINE_FILES:
        shutil.copy2(HERE / rel, md / rel)
    with open(md / "rob_engine.py", "ab") as fh:
        fh.write(b"\n# tamper\n")
    ok_rec = Path(T.ENGINE_CHANGE_RECORD_DEFAULT)
    with pytest.raises(E.EvalError) as ei3:
        T.load_engine_pins(ok_rec, module_dir=md)
    assert ei3.value.code == "engine_pin_mismatch"


def test_wall_cap_and_projection_refusals(tmp_path):
    # deadline = min(2400 s, remaining cap); cap = 4140 s (1.15 CPU-h)
    assert T.version_wall_cap_s(0.0) == 2400.0
    assert T.version_wall_cap_s(2000.0) == 2140.0
    assert T.version_wall_cap_s(0.0, cap_s=10000.0) == 2400.0
    assert T.convnext_shard_config(elapsed_prev_s=3000.0)["wall_cap_s"] \
        == 1140.0
    assert T.convnext_shard_config(elapsed_prev_s=1600.0)["wall_cap_s"] \
        == 2400.0
    cfg = T.convnext_shard_config(elapsed_prev_s=1600.0)
    proj = T.projection_check(cfg, elapsed_prev_s=1600.0,
                              est_per_config_s=20.0)
    assert proj["would_exceed"] is False
    assert proj["projected_total_s"] == 440.0
    # default estimate 22 x 75 = 1650 s inside the 4140 s cap
    default_proj = T.projection_check(cfg, elapsed_prev_s=0.0)
    assert default_proj["would_exceed"] is False
    assert default_proj["projected_total_s"] == 1650.0
    # honest projection exceeding the remaining cap refuses
    with pytest.raises(E.EvalError) as ei:
        T.projection_check(T.convnext_shard_config(), elapsed_prev_s=0.0,
                           est_per_config_s=200.0)
    assert ei.value.code == "projection_exceeds_cap"
    assert ei.value.detail["would_exceed"] is True
    assert ei.value.detail["projected_total_s"] == 4400.0
    assert ei.value.detail["remaining_cap_s"] == 4140.0
    # remaining cap exactly emptied by elapsed -> cap_exhausted
    for bad in (4140.0, 5000.0, -1.0):
        with pytest.raises(E.EvalError) as exc:
            T.remaining_cap_s(bad)
        assert exc.value.code in ("cap_exhausted", "elapsed_prev_s_invalid")
    with pytest.raises(E.EvalError) as eb:
        T.projection_check(cfg, est_per_config_s=0.0)
    assert eb.value.code == "est_per_config_s_invalid"
    # wall cap above hard max / timeout refuses
    with pytest.raises(E.EvalError) as ew:
        T.convnext_shard_config(wall_cap_s=2400.5)
    assert ew.value.code == "t5_wall_cap_invalid"
    with pytest.raises(E.EvalError) as et:
        T.convnext_shard_config(wall_cap_s=3000.0,
                                session_timeout_seconds=3000)
    assert et.value.code == "t5_session_timeout_invalid"
    # per_config_bootstrap True violates the fix1 pin
    with pytest.raises(E.EvalError) as ep:
        T.convnext_shard_config(per_config_bootstrap=True)
    assert ep.value.code == "t5_pin_mismatch"
    # emit refuses on projection exceed and writes nothing
    pp, fp, _ = _make_protocol_and_freeze(tmp_path, matching=True)
    kdir = tmp_path / "kdir"
    with pytest.raises(E.EvalError) as ee:
        T.emit_convnext_kernel(kdir, backbone_cfg=T.convnext_shard_config(),
                               kernel_slug="p0-fix1-t5-synth",
                               protocol_path=pp, freeze_path=fp,
                               est_per_config_s=200.0)
    assert ee.value.code == "projection_exceeds_cap"
    assert not (kdir / "main.py").exists()
    assert not (kdir / "kernel-metadata.json").exists()
    # emit refuses on engine pin mismatch and writes nothing
    bad = json.loads(Path(T.ENGINE_CHANGE_RECORD_DEFAULT).read_text())
    bad["post_change_files"]["rob_grid_kernel.py"]["sha256"] = "0" * 64
    pbad = tmp_path / "bad_rec.json"
    pbad.write_text(json.dumps(bad), encoding="utf-8")
    kdir2 = tmp_path / "kdir2"
    with pytest.raises(E.EvalError) as ee2:
        T.emit_convnext_kernel(kdir2, backbone_cfg=T.convnext_shard_config(),
                               kernel_slug="p0-fix1-t5-synth",
                               protocol_path=pp, freeze_path=fp,
                               change_record_path=pbad)
    assert ee2.value.code == "engine_pin_mismatch"
    assert not (kdir2 / "main.py").exists()


# --------------------------------------------------------------------------- #
# Freeze gate refusal and pass (CLI and direct)
# --------------------------------------------------------------------------- #
def test_freeze_gate_refusal_and_pass(tmp_path, capsys):
    pp, fp_ok, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    fp_missing = tmp_path / "NOPE.txt"
    fp_wrong = tmp_path / "wrong.txt"
    fp_wrong.write_text("sha256 " + ("0" * 64) + "\n", encoding="utf-8")
    fp_multi = tmp_path / "multi.txt"
    fp_multi.write_text("sha256 " + psha + "\nsha256 " + ("1" * 64) + "\n",
                        encoding="utf-8")
    fp_nosha = tmp_path / "nosha.txt"
    fp_nosha.write_text("frozen with no hash\n", encoding="utf-8")
    for i, fpath in enumerate([fp_missing, fp_wrong, fp_multi, fp_nosha]):
        out = tmp_path / ("refuse_%d" % i)
        rc = T.main(["--dry-run", "--out", str(out), "--kernel-slug",
                     "p0-fix1-t5-synth", "--protocol-path", str(pp),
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
                 "p0-fix1-t5-synth", "--protocol-path", str(pp),
                 "--freeze-path", str(fp_wrong)])
    assert rc == 3
    assert not (out_emit_bad / "main.py").exists()
    assert not (out_emit_bad / "kernel-metadata.json").exists()
    # direct call refusal
    with pytest.raises(E.EvalError) as ei:
        T.emit_convnext_kernel(tmp_path / "direct_bad",
                               backbone_cfg=T.convnext_shard_config(),
                               kernel_slug="p0-fix1-t5-synth",
                               protocol_path=str(pp),
                               freeze_path=str(fp_wrong))
    assert ei.value.code.startswith("freeze")
    assert not (tmp_path / "direct_bad" / "main.py").exists()
    # matching freeze passes dry-run: pins recorded, feature sha in kernel
    out_ok = tmp_path / "dry_ok"
    rc = T.main(["--dry-run", "--out", str(out_ok), "--kernel-slug",
                 "p0-fix1-t5-synth", "--protocol-path", str(pp),
                 "--freeze-path", str(fp_ok)])
    payload = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rc == 0 and payload["ok"] is True
    assert payload["freeze_verified"] is True
    assert payload["protocol_sha256"] == payload["freeze_sha256"] == psha
    assert payload["feature_pin"]["feature_sha256"] == T.FEATURE_SHA256
    assert payload["feature_pin"]["feature_bytes"] == T.FEATURE_BYTES
    assert payload["n_configs"] == 22
    assert payload["wall_cap_s"] == 2400.0
    assert payload["projection"]["projected_total_s"] == 1650.0
    rec = json.loads((out_ok / "build_record.json").read_text())
    assert rec["task"] == T.TASK_ID and rec["dry_run"] is True
    assert rec["banner"] == T.BANNER and rec["stamp"] == T.STAMP
    assert rec["checks"]["ok"] is True
    assert rec["checks"]["freeze_verified"] is True
    assert rec["checks"]["feature_dataset_included"] is True
    assert rec["checks"]["mirror_included"] is True
    assert rec["checks"]["dataset_sources_exact"] is True
    assert rec["checks"]["kernel_sources_empty"] is True
    assert rec["checks"]["n_configs_expected_22"] is True
    assert rec["checks"]["engine_pins_ok"] is True
    assert rec["checks"]["per_config_bootstrap"] is False
    assert rec["checks"]["n_boot"] == 2000
    assert rec["checks"]["protocol_boot_n"] == 5000
    assert rec["checks"]["seed"] == 20261220
    main_text = (out_ok / "kernel" / "main.py").read_text()
    assert T.FEATURE_SHA256 in main_text and T.FEATURE_FILE_NAME in main_text
    assert T.FEATURE_DATASET_REF in main_text
    meta = json.loads(
        (out_ok / "kernel" / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False and meta["enable_internet"] is False
    assert meta["kernel_sources"] == []
    assert meta["dataset_sources"] == [T.MIRROR_DATASET_REF,
                                       T.FEATURE_DATASET_REF]
    assert meta["kernel_type"] == "script" and meta["language"] == "python"
    assert meta["session_timeout_seconds"] <= 2700
    assert meta["id"] == "p0author/p0-fix1-t5-synth"
    # matching freeze passes emit
    out_emit = tmp_path / "emit_ok"
    recfile = tmp_path / "emit_record.json"
    rc = T.main(["--emit", "--out", str(out_emit), "--kernel-slug",
                 "p0-fix1-t5-synth", "--protocol-path", str(pp),
                 "--freeze-path", str(fp_ok), "--record", str(recfile)])
    epay = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rc == 0 and epay["ok"] is True and epay["n_configs"] == 22
    assert (out_emit / "main.py").is_file()
    assert (out_emit / "kernel-metadata.json").is_file()
    er = json.loads(recfile.read_text())
    assert er["task"] == T.TASK_ID
    assert er["kernel"]["embed_pins"]["task"] == T.TASK_ID
    assert er["kernel"]["payload_pins"]["rob_engine.py"]["sha256"] == \
        T.EXPECTED_ENGINE_SHA["rob_engine.py"]


# --------------------------------------------------------------------------- #
# Dry-run synthetic checks
# --------------------------------------------------------------------------- #
def test_dry_run_synthetic(tmp_path):
    pp, _, _ = _make_protocol_and_freeze(tmp_path, matching=True)
    cfg = T.convnext_shard_config()
    rec = T.dry_run(tmp_path / "synth", kernel_slug="p0-fix1-t5-synth",
                    protocol_path=str(pp), synthetic=True)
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
    assert c["n_boot"] == 2000 and c["seed"] == 20261220
    assert c["protocol_boot_n"] == 5000
    assert c["per_config_bootstrap"] is False
    assert c["wall_cap_s"] == 2400.0
    assert c["projection"]["would_exceed"] is False
    assert c["projection"]["projected_total_s"] == 1650.0
    assert cfg["wall_cap_s"] == 2400.0
    assert rec["synthetic"] is True
    assert rec["task"] == T.TASK_ID
    br = json.loads((tmp_path / "synth" / "build_record.json").read_text())
    assert br["banner"] == T.BANNER and br["stamp"] == T.STAMP
    assert br["checks"]["n_configs_expected_22"] is True


# --------------------------------------------------------------------------- #
# Local synthetic kernel: 22 configs, protocol bootstrap, scores, resume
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
    assert manifest["n_boot"] == 10 and manifest["seed"] == 20261220
    assert manifest["alpha"] == 0.05
    assert manifest["per_config_bootstrap"] is False
    assert manifest["protocol_boot_n"] == 25
    assert manifest["wall_cap_s"] == 600.0
    assert manifest["features"]["feature_key"] == "embed"
    assert manifest["features"]["shape"] == [s["n_images"], 3]
    assert manifest["payload_sha256"]["rob_engine.py"] == \
        T.EXPECTED_ENGINE_SHA["rob_engine.py"]
    assert manifest["payload_sha256"]["rob_grid_kernel.py"] == \
        T.EXPECTED_ENGINE_SHA["rob_grid_kernel.py"]
    files = sorted(p.name for p in out.iterdir() if p.is_file())
    dirs = sorted(p.name for p in out.iterdir() if p.is_dir())
    expected_jsons = ["manifest.json", "events.jsonl"] + \
        [c + ".json" for c in ids] + [
            "protocol_bootstrap__convnext__max.json",
            "protocol_bootstrap__convnext__mean.json"]
    assert files == sorted(expected_jsons)
    assert dirs == ["scores"]
    assert not list(out.glob("*.npz"))
    assert not list(out.rglob("private_scores"))
    assert len(list(priv.glob("*.npz"))) == 22
    score_files = sorted((out / "scores").glob("*.csv.gz"))
    assert len(score_files) == 22
    for cid in ids:
        obj = json.loads((out / (cid + ".json")).read_text())
        assert obj["status"] == "OK" and obj["task"] == T.TASK_ID
        assert obj["config_id"] == cid and obj["backbone"] == "convnext"
        assert obj["n_boot"] == 10 and obj["seed"] == 20261220
        assert obj["per_config_bootstrap"] is False
        assert obj["n_valid_boot"] == 0
        assert E.assert_aggregate_only(obj) == []
        assert obj["protocol_sha256"] == obj["freeze_sha256"] == "1" * 64
        assert obj["mechanism"]["identity_applicable"] is True
        resid = obj["mechanism"]["identity_residual"]
        assert resid is not None and resid <= 1e-9
        for arm in T.ARMS:
            op = obj["arms"][arm]["sensitivity_at_spec_0_90"]
            assert op["threshold_percentile"] == 90.0
            assert op["target_specificity"] == 0.90
            assert "90th percentile" in op["threshold_rule"]
            assert 0.0 <= op["achieved_specificity"] <= 1.0
            assert 0.0 <= op["sensitivity"] <= 1.0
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
        # score file verifies with the config's arm counts
        sf = out / "scores" / (cid + ".csv.gz")
        info = E.verify_score_file(
            sf,
            expected_counts={arm: int(obj["arm_counts"][arm]["n_patients"])
                             for arm in E.SCORE_ARMS},
            expected_backbone="convnext",
            expected_pooling=obj["pooling"],
            expected_salt=obj["salt"])
        assert info["ok"] is True
        assert info["n_rows"] == sum(
            int(obj["arm_counts"][a]["n_patients"]) for a in E.SCORE_ARMS)
    for pooling in T.POOLINGS:
        pf = out / ("protocol_bootstrap__convnext__%s.json" % pooling)
        pb = json.loads(pf.read_text())
        assert pb["n_draws"] == 25 and pb["seed"] == 20261220
        assert pb["backbone"] == "convnext" and pb["pooling"] == pooling
        assert pb["partition_salts"] == list(E.PROTOCOL_BOOT_SALTS)
        assert "b3-fold" not in pb["partition_salts"]
        assert set(pb["estimands"]) == {"delta_select", "delta_images",
                                        "delta_train"}
        for e in pb["estimands"]:
            blk = pb["estimands"][e]
            assert blk["n_used"] + blk["n_dropped"] == 25
            assert len(blk["ci"]) == 2 and blk["ci"][0] <= blk["ci"][1]
            assert set(blk["per_partition_point"]) == set(
                E.PROTOCOL_BOOT_SALTS)
        assert E.assert_aggregate_only(pb) == []
        san = T.check_protocol_bootstrap(pb, pooling=pooling, strict=False)
        assert san["ok"], san["failures"]
        san_strict = T.check_protocol_bootstrap(pb, pooling=pooling,
                                                strict=True)
        assert san_strict["ok"] is False
        assert "n_draws_5000" in san_strict["failures"]
    events = [json.loads(ln) for ln in
              (out / "events.jsonl").read_text().splitlines() if ln.strip()]
    assert sum(1 for e in events if e["event"] == "config_done") == 22
    assert sum(1 for e in events
               if e["event"] == "protocol_bootstrap_done") == 2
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
    # score files for the skipped and recomputed configs are present
    assert len(list((out2 / "scores").glob("*.csv.gz"))) == 22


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
    for pooling in T.POOLINGS:
        assert m["protocol_bootstrap"][pooling]["status"] == "skipped"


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
# Pull verification / finalize passes and refusals
# --------------------------------------------------------------------------- #
def test_finalize_verify_and_tamper_guards(tmp_path, synth_run, capsys):
    s = synth_run
    pulled = _copy_to_pulled(s, tmp_path / "ok")
    ref_dir = _make_reference_dir(s, tmp_path / "refsrc")
    out_dir = tmp_path / "out_final"
    scores_dir = tmp_path / "scores"
    rec = T.finalize_shard(
        pulled, out_dir, kernel_slug="p0-fix1-t5-synth", kernel_version=7,
        synthetic=True, reference_dir=ref_dir, scores_dir=scores_dir,
        check_reference=True,
        receipts_path=tmp_path / "receipts" / "verification.json")
    assert rec["ok"] is True, rec["problems"]
    assert rec["verify_pulled"]["ok"] is True
    assert rec["finalize"]["n_configs_finalized"] == 22
    assert rec["finalize"]["n_score_files_verified"] == 22
    assert rec["scores"]["ok"] is True and rec["scores"]["n_files"] == 22
    assert rec["reference"]["ok"] is True
    assert rec["reference"]["max_abs_diff_overall"] == 0.0
    assert rec["reference"]["n_arms"] == 88
    assert rec["verification"]["ok"] is True, rec["verification"]["failures"]
    assert rec["verification"]["n_configs"] == 22
    assert rec["verification"]["n_score_files"] == 22
    rp = tmp_path / "receipts" / "verification.json"
    assert rp.is_file()
    rrec = json.loads(rp.read_text())
    assert rrec["task"] == T.TASK_ID
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "finalize_record.json").is_file()
    assert (out_dir / "reference_check.json").is_file()
    assert (out_dir / "verify_record.json").is_file()
    ids = T.expected_config_ids()
    fin = sorted(p.name for p in out_dir.glob("convnext__*.json"))
    assert fin == sorted(c + ".json" for c in ids)
    fm = json.loads((out_dir / "manifest.json").read_text())
    assert fm["kernel_slug"] == "p0-fix1-t5-synth"
    assert fm["kernel_version"] == 7
    assert set(fm["final_json_sha256"]) == set(ids)
    assert set(fm["final_protocol_sha256"]) == {
        "protocol_bootstrap__convnext__max.json",
        "protocol_bootstrap__convnext__mean.json"}
    for cid in ids:
        obj = json.loads((out_dir / (cid + ".json")).read_text())
        assert obj["kernel_slug"] == "p0-fix1-t5-synth"
        assert obj["kernel_version"] == 7
    assert sorted(p.name for p in scores_dir.glob("*.csv.gz")) == sorted(
        c + ".csv.gz" for c in ids)
    refrec = json.loads((out_dir / "reference_check.json").read_text())
    assert refrec["ok"] is True and refrec["max_abs_diff_overall"] == 0.0
    assert len(refrec["per_config"]) == 22
    # --verify CLI on the finalized dir
    rc = T.main(["--verify", "--out", str(out_dir), "--synthetic",
                 "--scores-dir", str(scores_dir),
                 "--reference-dir", str(ref_dir),
                 "--kernel-slug", "p0-fix1-t5-synth",
                 "--kernel-version", "7"])
    vpay = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rc == 0 and vpay["ok"] is True and vpay["n_configs"] == 22

    def _try(p, **kw):
        return T.finalize_shard(
            p, tmp_path / ("o_" + Path(p).name), kernel_slug="slug-x",
            kernel_version=1, synthetic=True, reference_dir=ref_dir,
            check_reference=False, **kw)

    # negative: npz / private scores in pulled -> refused (no finalize)
    p2 = _copy_to_pulled(s, tmp_path / "npz")
    (p2 / "out" / "private_scores").mkdir()
    np.savez(p2 / "out" / "private_scores" / "scores.npz", a=np.zeros(2))
    r2 = _try(p2)
    assert r2["ok"] is False
    assert any("private scores" in x or "allowlist" in x
               for x in r2["problems"])
    assert r2["finalize"] is None

    # negative: unexpected file in pulled root -> refused
    p3 = _copy_to_pulled(s, tmp_path / "extra")
    (p3 / "extra.json").write_text("{}", encoding="utf-8")
    r3 = _try(p3)
    assert r3["ok"] is False and r3["finalize"] is None

    # negative: missing one config file -> refused
    p4 = _copy_to_pulled(s, tmp_path / "missing")
    (p4 / "out" / (T.expected_config_ids()[0] + ".json")).unlink()
    r4 = _try(p4)
    assert r4["ok"] is False and r4["finalize"] is None

    # negative: kernel_error.json present -> refused
    p5 = _copy_to_pulled(s, tmp_path / "err")
    (p5 / "out" / "kernel_error.json").write_text(
        json.dumps({"status": "ERROR"}), encoding="utf-8")
    r5 = _try(p5)
    assert r5["ok"] is False and r5["finalize"] is None
    assert any("kernel_error.json" in x for x in r5["problems"])

    # negative: tampered config JSON -> sha mismatch
    p6 = _copy_to_pulled(s, tmp_path / "tamper")
    c0 = T.expected_config_ids()[0]
    obj = json.loads((p6 / "out" / (c0 + ".json")).read_text())
    obj["arms"]["A"]["auroc"] = 0.0
    (p6 / "out" / (c0 + ".json")).write_text(
        json.dumps(obj), encoding="utf-8")
    r6 = _try(p6)
    assert r6["ok"] is False and r6["finalize"] is None
    assert any("sha" in x or "tamper" in x.lower() or "config" in x
               for x in r6["problems"])

    # negative: tampered score values -> sha/row mismatch vs manifest
    p7 = _copy_to_pulled(s, tmp_path / "scoretamper")
    sf = p7 / "out" / "scores" / (c0 + ".csv.gz")
    parsed = E.read_scores_csv_gz(sf)
    rows = []
    for arm in E.SCORE_ARMS:
        pids, scs = parsed["arms"][arm]
        for pid, sc in zip(pids, scs):
            rows.append((pid, arm, c0.split("__")[1], c0.split("__")[2],
                         "convnext", float(sc) + 1.0))
    E.write_scores_csv_gz(sf, rows)
    r7 = _try(p7)
    assert r7["ok"] is False and r7["finalize"] is None
    assert any("score" in x for x in r7["problems"])

    # negative: score file with a label column -> schema refused
    p8 = _copy_to_pulled(s, tmp_path / "scorelabel")
    sf8 = p8 / "out" / "scores" / (c0 + ".csv.gz")
    import gzip
    with gzip.open(sf8, "wt", encoding="utf-8", newline="") as fh:
        fh.write("patient_id,arm,partition,pooling,backbone,score,label\n")
        fh.write("K0000,A,b3-fold,max,convnext,0.5,1\n")
    r8 = _try(p8)
    assert r8["ok"] is False and r8["finalize"] is None
    assert any("score" in x for x in r8["problems"])

    # negative: missing score file -> refused
    p9 = _copy_to_pulled(s, tmp_path / "nomissing")
    (p9 / "out" / "scores" / (c0 + ".csv.gz")).unlink()
    r9 = _try(p9)
    assert r9["ok"] is False and r9["finalize"] is None

    # negative: forbidden key token in manifest JSON -> aggregate guard fails
    p10 = _copy_to_pulled(s, tmp_path / "forbidden")
    (p10 / "out" / "manifest.json").write_text(
        (p10 / "out" / "manifest.json").read_text().replace(
            '"backbone"', '"patient_id": [], "backbone"'),
        encoding="utf-8")
    r10 = _try(p10)
    assert r10["ok"] is False and r10["finalize"] is None
    assert any("patient_id" in x for x in r10["problems"])

    # negative: forbidden key assignment in a kernel log -> text guard fails
    p11 = _copy_to_pulled(s, tmp_path / "logbad")
    (p11 / "p0-fix1-t5-synth.log").write_text(
        "rows: patient_id=K0001\n", encoding="utf-8")
    r11 = _try(p11)
    assert r11["ok"] is False and r11["finalize"] is None
    assert any("patient_id" in x for x in r11["problems"])
    # benign log mentioning method prose is not a key assignment
    p12 = _copy_to_pulled(s, tmp_path / "logok")
    (p12 / "p0-fix1-t5-synth.log").write_text(
        "fold rule uses patient_id in a description, no rows\n",
        encoding="utf-8")
    assert T.guard_pulled_files(p12)["ok"] is True

    # negative: tampered protocol bootstrap JSON -> sha mismatch
    p13 = _copy_to_pulled(s, tmp_path / "pbtamper")
    pbf = p13 / "out" / "protocol_bootstrap__convnext__max.json"
    pbo = json.loads(pbf.read_text())
    pbo["estimands"]["delta_select"]["point"] += 0.01
    pbf.write_text(json.dumps(pbo), encoding="utf-8")
    r13 = _try(p13)
    assert r13["ok"] is False and r13["finalize"] is None
    assert any("protocol_bootstrap" in x for x in r13["problems"])

    # negative: tampered events.jsonl -> sha mismatch
    p14 = _copy_to_pulled(s, tmp_path / "evtamper")
    evf = p14 / "out" / "events.jsonl"
    evf.write_text(evf.read_text() + "\n", encoding="utf-8")
    r14 = _try(p14)
    assert r14["ok"] is False and r14["finalize"] is None
    assert any("events" in x for x in r14["problems"])

    # negative: wall_over_cap true -> refused
    p15 = _copy_to_pulled(s, tmp_path / "overcap")
    mf = p15 / "out" / "manifest.json"
    mo = json.loads(mf.read_text())
    mo["wall_over_cap"] = True
    mf.write_text(json.dumps(mo), encoding="utf-8")
    r15 = _try(p15)
    assert r15["ok"] is False and r15["finalize"] is None
    assert any("wall" in x for x in r15["problems"])

    # negative: wrong task / backbone in manifest -> refused
    p16 = _copy_to_pulled(s, tmp_path / "wrongtask")
    mf16 = p16 / "out" / "manifest.json"
    mo16 = json.loads(mf16.read_text())
    mo16["task"] = "p0-rob-t4"
    mf16.write_text(json.dumps(mo16), encoding="utf-8")
    r16 = _try(p16)
    assert r16["ok"] is False and r16["finalize"] is None
    assert any("task" in x for x in r16["problems"])

    # negative: protocol sha mismatch at finalize -> refused
    v17 = T.verify_pulled(pulled, strict=False, protocol_sha256_now="2" * 64)
    assert v17["ok"] is False
    assert any("protocol_matches_now" in x for x in v17["problems"])
    # non-synthetic strict verify of the synthetic output fails pins
    v18 = T.verify_pulled(pulled, strict=True)
    assert v18["ok"] is False

    # negative: engine pin mismatch raises at finalize
    bad = json.loads(Path(T.ENGINE_CHANGE_RECORD_DEFAULT).read_text())
    bad["post_change_files"]["rob_engine.py"]["sha256"] = "0" * 64
    pbad = tmp_path / "bad_rec.json"
    pbad.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(E.EvalError) as e19:
        T.finalize_shard(pulled, tmp_path / "o19", kernel_slug="s",
                         kernel_version=1, synthetic=True,
                         change_record_path=pbad, check_reference=False)
    assert e19.value.code == "engine_pin_mismatch"

    # negative: non-synthetic finalize with wrong freeze raises freeze_*
    pp, fp_ok, _ = _make_protocol_and_freeze(tmp_path, matching=True)
    fp_wrong = tmp_path / "wrong_freeze.txt"
    fp_wrong.write_text("sha256 " + ("0" * 64) + "\n", encoding="utf-8")
    with pytest.raises(E.EvalError) as e20:
        T.finalize_shard(pulled, tmp_path / "o20", kernel_slug="s",
                         kernel_version=1, synthetic=False,
                         protocol_path=str(pp), freeze_path=str(fp_wrong),
                         check_reference=False)
    assert e20.value.code.startswith("freeze")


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
    fails(lambda o: o.update(per_config_bootstrap=True),
          "per_config_bootstrap_false")
    fails(lambda o: o["arms"]["A"].update(prevalence=0.99),
          "arms.A.prevalence")
    fails(lambda o: o["arms"]["A"].update(edge_lambda_warnings=99),
          "arms.A.edge_count_matches_folds")
    fails(lambda o: o["arms"]["A"]["sensitivity_at_spec_0_90"].update(
        threshold_percentile=10.0), "arms.A.sensitivity.percentile_90")
    fails(lambda o: o["arms"]["A"]["sensitivity_at_spec_0_90"].update(
        achieved_specificity=1.5),
        "arms.A.sensitivity.achieved_specificity")
    fails(lambda o: o["arms"]["A"].update(n_valid_boot=5),
          "arms.A.n_valid_boot_zero")
    fails(lambda o: o["arm_counts"]["A"].update(n_patients=100),
          "pos_neg_sum")
    fails(lambda o: o["data"].update(patients_crossing_outer_folds=1),
          "data.patients_crossing_outer_folds",
          **{**kwargs, "strict": True})
    fails(lambda o: o["mechanism"].update(identity_residual=1e-6),
          "mechanism.identity_residual_le_1e-9")
    fails(lambda o: o["mechanism"].update(identity_applicable=False),
          "mechanism.identity_applicable")
    fails(lambda o: o["mechanism"].pop("by_negative_diagnosis"),
          "mechanism.by_negative_diagnosis_present")
    fails(lambda o: o["primary_delta_select"].update(
        superseded_not_protocol_ci=False),
        "primary_delta_select.superseded_tag")
    fails(lambda o: o["primary_delta_select"].update(ci=[0.0, 1.0]),
          "primary_delta_select.ci_none")
    fails(lambda o: o["secondary_deltas"]["decomposition"].update(
        within_tolerance=False), "decomposition_within_tolerance")
    fails(lambda o: o.update(protocol_sha256="2" * 64), "protocol_sha256")
    fails(lambda o: o.update(metadata_sha256="2" * 64), "metadata_sha256")
    fails(lambda o: o.update(features_sha256="2" * 64), "features_sha256")
    fails(lambda o: o.update(patient_id=[]), "aggregate_only")
    fails(lambda o: o.update(n_boot=1999), "n_boot_2000",
          **{**kwargs, "strict": True})
    fails(lambda o: o.update(seed=0), "seed_protocol")
    fails(lambda o: o.update(n_valid_boot=10), "n_valid_boot_zero")


def test_protocol_bootstrap_sanity_mutations(synth_run):
    s = synth_run
    p = Path(s["out_dir"]) / "protocol_bootstrap__convnext__max.json"
    base = json.loads(p.read_text())
    kwargs = dict(pooling="max", strict=False)
    assert T.check_protocol_bootstrap(base, **kwargs)["ok"] is True

    def fails(mutator, field_name):
        obj = json.loads(json.dumps(base))
        mutator(obj)
        res = T.check_protocol_bootstrap(obj, **kwargs)
        assert res["ok"] is False
        assert any(field_name in f for f in res["failures"]), (
            field_name, res["failures"])

    fails(lambda o: o.update(seed=0), "seed_20261220")
    fails(lambda o: o.update(partition_salts=list(E.SALTS)),
          "partition_salts_10_p0_split")
    fails(lambda o: o.update(pooling="mean"), "pooling")
    fails(lambda o: o.update(task="p0-rob-t4"), "task")
    fails(lambda o: o["estimands"].pop("delta_train"), "estimands_keys")
    fails(lambda o: o["estimands"]["delta_select"].update(
        n_used=1, n_dropped=0), "used_plus_dropped")
    fails(lambda o: o["estimands"]["delta_select"].update(ci=[0.5, 0.1]),
          "estimands.delta_select.ci_pair")
    fails(lambda o: o["estimands"]["delta_images"]["per_partition_point"].pop(
        "p0-split-10"), "per_partition_point_salts")
    fails(lambda o: o["estimands"]["delta_select"].update(point=9.0),
          "point_is_mean")
    fails(lambda o: o.update(patient_id=[]), "aggregate_only")
    # strict real checks reject the synthetic draw count / sizes
    strict = T.check_protocol_bootstrap(base, pooling="max", strict=True)
    assert strict["ok"] is False
    assert "n_draws_5000" in strict["failures"]


def test_reference_check_compare_and_tolerance(tmp_path, synth_run):
    s = synth_run
    out_dir = Path(s["out_dir"])
    ids = T.expected_config_ids()
    ref_dir = tmp_path / "ref_ok"
    ref_dir.mkdir()
    for cid in ids:
        shutil.copy2(out_dir / (cid + ".json"), ref_dir / (cid + ".json"))
    r = T.reference_check_all(out_dir, ref_dir, write_path=tmp_path / "rc.json")
    assert r["ok"] is True
    assert r["n_configs"] == 22 and r["n_arms"] == 88 and r["n_arms_ok"] == 88
    assert r["max_abs_diff_overall"] == 0.0
    assert (tmp_path / "rc.json").is_file()
    # tolerance boundary
    obj = json.loads((out_dir / (ids[0] + ".json")).read_text())
    ref = json.loads(json.dumps(obj))
    ref["arms"]["A"]["auroc"] += 5e-7
    assert T.compare_auroc_to_reference(obj, ref)["ok"] is True
    ref["arms"]["A"]["auroc"] += 2e-6
    cmp_bad = T.compare_auroc_to_reference(obj, ref)
    assert cmp_bad["ok"] is False
    assert cmp_bad["max_abs_diff"] > 1e-6
    # missing arm
    ref2 = json.loads(json.dumps(obj))
    ref2["arms"]["B"].pop("auroc")
    assert T.compare_auroc_to_reference(obj, ref2)["ok"] is False
    # reference_check_all fails if one reference differs by > 1e-6
    ref_bad = tmp_path / "ref_bad"
    shutil.copytree(ref_dir, ref_bad)
    c0 = ids[0]
    o = json.loads((ref_bad / (c0 + ".json")).read_text())
    o["arms"]["A_restricted"]["auroc"] += 1e-5
    (ref_bad / (c0 + ".json")).write_text(json.dumps(o), encoding="utf-8")
    rb = T.reference_check_all(out_dir, ref_bad)
    assert rb["ok"] is False
    assert rb["n_arms_ok"] == 87
    assert rb["per_config"][c0]["ok"] is False
    assert rb["per_config"][c0]["max_abs_diff"] > 1e-6
    assert rb["max_abs_diff_overall"] > 1e-6
    # missing reference file
    ref_miss = tmp_path / "ref_miss"
    shutil.copytree(ref_dir, ref_miss)
    (ref_miss / (ids[1] + ".json")).unlink()
    rm = T.reference_check_all(out_dir, ref_miss)
    assert rm["ok"] is False
    assert any("missing reference" in x for x in rm["problems"])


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
    src = Path(T.__file__).resolve().read_text(encoding="utf-8")
    assert T.BANNER in src and T.STAMP in src and T.PAPER_BANNER in src
    assert T.TASK_ID == "p0-fix1-t5"
    out = tmp_path / "token_scan.json"
    rc = T.main(["--token-scan", "--paths", str(Path(T.__file__).resolve()),
                 "--out", str(out)])
    pay = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rc == 0 and pay["ok"] is True and pay["credential_hits"] == 0
    doc = json.loads(out.read_text())
    assert doc["credential_hits"] == 0 and doc["task"] == T.TASK_ID
    assert doc["token_files_opened"] is False
