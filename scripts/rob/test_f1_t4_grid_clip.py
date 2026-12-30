#!/usr/bin/env python3
"""test_f1_t4_grid_clip.py -- synthetic-fixture tests for the fix1 CLIP shard.

Banner: Paper 0, frozen protocol v1.0; pre-specified analysis
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE.
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED.

Synthetic fixtures only: no real dataset, metadata, image, feature or label
table is read; the local kernel smoke uses a tiny synthetic input tree.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rob_engine as E  # noqa: E402
import rob_grid_kernel as K  # noqa: E402
import f1_t4_grid_clip as T  # noqa: E402


def _make_protocol_and_freeze(tmp_path, matching=True):
    Path(tmp_path).mkdir(parents=True, exist_ok=True)
    pp = Path(tmp_path) / "PROTOCOL.md"
    pp.write_text("# protocol v-test\nfrozen text\n", encoding="utf-8")
    psha = E.sha256_file(pp)
    fp = Path(tmp_path) / "FREEZE.txt"
    if matching:
        fp.write_text("frozen_utc 2026-12-20\nsha256 " + psha + "\n",
                      encoding="utf-8")
    return pp, fp, psha


def _write_change_record(tmp_path, overrides=None, name="change_record.json"):
    doc = {
        "task": "p0-fix1-t2",
        "post_change_files": {
            "rob_engine.py": {
                "bytes": int((HERE / "rob_engine.py").stat().st_size),
                "sha256": T.ENGINE_PINS["rob_engine.py"],
            },
            "rob_grid_kernel.py": {
                "bytes": int((HERE / "rob_grid_kernel.py").stat().st_size),
                "sha256": T.ENGINE_PINS["rob_grid_kernel.py"],
            },
        },
    }
    if overrides:
        for k, v in overrides.items():
            doc["post_change_files"][k] = v
    p = Path(tmp_path) / name
    p.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n",
                 encoding="utf-8")
    return p


# --------------------------------------------------------------------------- #
# Engine pins, change record, config, 22-config enumeration, cap/projection
# --------------------------------------------------------------------------- #
def test_engine_pins_and_change_record(tmp_path):
    assert T.ENGINE_PINS_OBSERVED == T.ENGINE_PINS
    obs = T.verify_engine_pins(HERE)
    assert obs == T.ENGINE_PINS
    assert obs["rob_engine.py"] == E.sha256_file(HERE / "rob_engine.py")
    assert obs["rob_grid_kernel.py"] == E.sha256_file(
        HERE / "rob_grid_kernel.py")

    # missing / tampered live engine files are refused
    mods = tmp_path / "mods"
    mods.mkdir()
    for name in ("rob_engine.py", "rob_grid_kernel.py"):
        shutil.copy(HERE / name, mods / name)
    assert T.verify_engine_pins(mods) == T.ENGINE_PINS
    (mods / "rob_engine.py").write_text(
        (mods / "rob_engine.py").read_text() + "\n# tamper\n",
        encoding="utf-8")
    try:
        T.verify_engine_pins(mods)
        raise AssertionError("tampered engine accepted")
    except T.EnginePinError as exc:
        assert exc.code == "engine_pin_mismatch"
    (mods / "rob_grid_kernel.py").unlink()
    try:
        T.verify_engine_pins(mods)
        raise AssertionError("missing kernel accepted")
    except T.EnginePinError as exc:
        assert exc.code == "engine_pin_mismatch"
        assert any(p.get("reason") == "missing"
                   for p in exc.detail["problems"])

    # import-time refusal: a tampered copy of rob_engine.py blocks import
    imp_dir = tmp_path / "imp"
    imp_dir.mkdir()
    for name in ("f1_t4_grid_clip.py", "rob_engine.py", "rob_grid_kernel.py"):
        shutil.copy(HERE / name, imp_dir / name)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = ("import sys; sys.path.insert(0, %r); import f1_t4_grid_clip"
            % str(imp_dir))
    ok_run = subprocess.run([sys.executable, "-c", code], env=env,
                            cwd=str(tmp_path), capture_output=True, text=True)
    assert ok_run.returncode == 0, ok_run.stderr[-500:]
    (imp_dir / "rob_engine.py").write_text(
        (imp_dir / "rob_engine.py").read_text() + "\n# tamper\n",
        encoding="utf-8")
    bad_run = subprocess.run([sys.executable, "-c", code], env=env,
                             cwd=str(tmp_path), capture_output=True,
                             text=True)
    assert bad_run.returncode != 0
    assert "engine_pin_mismatch" in (bad_run.stderr + bad_run.stdout)

    # change record checks
    cr = _write_change_record(tmp_path)
    rec = T.verify_change_record(cr)
    assert rec["ok"] is True and rec["engine_pins"] == T.ENGINE_PINS
    bad = _write_change_record(
        tmp_path, {"rob_engine.py": {"bytes": 1, "sha256": "0" * 64}},
        name="bad_record.json")
    try:
        T.verify_change_record(bad)
        raise AssertionError("bad change record accepted")
    except E.EvalError as exc:
        assert exc.code == "change_record_pin_mismatch"
    try:
        T.verify_change_record(tmp_path / "NOPE.json")
        raise AssertionError("missing change record accepted")
    except E.EvalError as exc:
        assert exc.code == "change_record_missing"


def test_clip_config_pins_cap_and_22_configs(tmp_path, capsys):
    cfg = T.clip_backbone_config()
    assert cfg["name"] == "clip" and cfg["dim"] == 768
    assert cfg["feature_key"] == T.FEATURE_KEY == "embed"
    assert cfg["file_sha256"] == (
        "2b21d9ba31dc6417a46cd3f2ca743a75518271a353dcd0af61c0148a28efd934")
    assert cfg["file_bytes"] == 7070290
    assert cfg["expected_shape"] == [2298, 768]
    assert cfg["n_done_key"] == "n_done"
    assert cfg["dataset_sources"] == [K.MIRROR_DATASET_REF,
                                      T.FEATURE_DATASET_REF]
    assert cfg["kernel_sources"] == []
    assert cfg["n_boot"] == 2000 and cfg["seed"] == 20261220
    assert abs(cfg["alpha"] - 0.05) < 1e-12
    assert cfg["per_config_bootstrap"] is False
    assert cfg["protocol_boot_n"] == 5000
    assert cfg["session_timeout_seconds"] == 2400
    assert cfg["wall_cap_s"] == 2400.0
    assert cfg["remaining_cap_s"] == 4140.0
    assert cfg["compute_cap_cpu_s"] == 4140.0
    assert cfg["salts"] == list(E.SALTS)
    assert cfg["poolings"] == ["max", "mean"]
    prov = cfg["feature_provenance"]
    assert prov["model_id"] == "openai/clip-vit-base-patch16"
    assert prov["hf_revision_prefix"] == "57c216476eef"
    assert prov["model_licence"] == "MIT"
    assert prov["dataset_version"] == 1
    # no full 40-hex revision literal in the script
    script_text = (HERE / "f1_t4_grid_clip.py").read_text(encoding="utf-8")
    full_rev = "57c216476eef" + "ef5ab752ec549e440a49ae4ae5f3"
    assert full_rev not in script_text

    # cap-driven in-kernel deadline = min(2400 s, remaining cap)
    assert T.clip_backbone_config(
        remaining_cap_s=1800.0)["wall_cap_s"] == 1800.0
    assert T.clip_backbone_config(
        remaining_cap_s=5000.0)["wall_cap_s"] == 2400.0
    try:
        T.clip_backbone_config(remaining_cap_s=0.0)
        raise AssertionError("zero remaining cap accepted")
    except E.EvalError as exc:
        assert exc.code == "cap_exhausted"
    for kw in ({"wall_cap_s": 9999.0}, {"session_timeout_s": 2701},
               {"feature_sha256": "xyz"}, {"feature_bytes": 0}):
        try:
            T.clip_backbone_config(**kw)
            raise AssertionError("bad cfg accepted: %s" % kw)
        except E.EvalError as exc:
            assert exc.code == "backbone_config_invalid", (kw, exc.code)

    # 22-config enumeration and ids
    wave = K.enumerate_grid_configs(cfg)
    assert len(wave) == 22
    ids = [c["config_id"] for c in wave]
    assert len(set(ids)) == 22
    assert ids[0] == "clip__b3-fold__max"
    assert ids[1] == "clip__b3-fold__mean"
    assert ids[20] == "clip__p0-split-10__max"
    assert ids[-1] == "clip__p0-split-10__mean"
    pat = re.compile(r"^clip__(b3-fold|p0-split-\d{2})__(max|mean)$")
    salts_seen = []
    for c in wave:
        assert pat.match(c["config_id"]), c["config_id"]
        assert c["backbone"] == "clip"
        assert c["config_id"] == "%s__%s__%s" % (
            c["backbone"], c["salt"], c["pooling"])
        if c["salt"] not in salts_seen:
            salts_seen.append(c["salt"])
    assert salts_seen == list(E.SALTS)
    assert {c["pooling"] for c in wave} == {"max", "mean"}
    assert T.expected_config_ids(cfg) == ids
    assert T.N_CONFIGS == 22

    # projection gate: 22 x 130.909 s = 2880 s <= 4140 s cap
    ok = T.projection_check(22, 130.9090909090909, 4140.0)
    assert ok["projected_s"] == 2880.0 and ok["within_cap"] is True
    assert ok["headroom_s"] == 1260.0
    over = T.projection_check(22, 200.0, 4140.0)
    assert over["projected_s"] == 4400.0 and over["within_cap"] is False
    assert over["headroom_s"] == -260.0
    for bad in ((0, 70.0, 4140.0), (22, 0.0, 4140.0), (22, 70.0, 0.0)):
        try:
            T.projection_check(*bad)
            raise AssertionError("bad projection accepted")
        except E.EvalError as exc:
            assert exc.code == "projection_invalid"

    cr = _write_change_record(tmp_path)
    out_dir = tmp_path / "emit_over"
    rc = T.main([
        "--emit", "--out", str(out_dir), "--kernel-slug", "slug",
        "--change-record", str(cr), "--est-sec-per-config", "200",
        "--protocol-path", str(tmp_path / "NO.md"),
        "--freeze-path", str(tmp_path / "NO.txt")])
    doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 4
    assert doc["ok"] is False and doc["code"] == "projection_exceeds_cap"
    assert not (out_dir / "main.py").exists()
    assert not (out_dir / "kernel-metadata.json").exists()
    rc2 = T.main([
        "--dry-run", "--out", str(tmp_path / "dry_over"),
        "--kernel-slug", "slug", "--change-record", str(cr),
        "--est-sec-per-config", "200"])
    doc2 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc2 == 4 and doc2["code"] == "projection_exceeds_cap"
    assert not (tmp_path / "dry_over" / "kernel" / "main.py").exists()


# --------------------------------------------------------------------------- #
# Emitter, dry-run, freeze gate refusals, token scan
# --------------------------------------------------------------------------- #
def test_emit_dry_run_freeze_gate_and_token_scan(tmp_path, capsys):
    cfg = T.clip_backbone_config()
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    cr = _write_change_record(tmp_path)

    rec = T.dry_run(tmp_path / "dry_real", backbone_cfg=cfg,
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
    assert c["dataset_sources"] == [K.MIRROR_DATASET_REF,
                                    T.FEATURE_DATASET_REF]
    assert c["dataset_sources_include_mirror"] is True
    assert c["dataset_sources_include_feature_dataset"] is True
    assert c["kernel_sources"] == [] and c["competition_sources"] == []
    assert c["feature_sha_pin_present"] is True
    assert c["feature_key"] == "embed" and c["feature_dim"] == 768
    assert c["per_config_bootstrap"] is False
    assert c["protocol_boot_n"] == 5000
    assert c["n_boot"] == 2000 and c["seed"] == 20261220
    assert c["wall_cap_s"] == 2400.0
    assert len(c["n_configs"]) == 22
    assert c["n_configs"][0] == "clip__b3-fold__max"
    assert c["n_configs"][-1] == "clip__p0-split-10__mean"
    assert c["task"] == "p0-fix1-t4"
    assert c["engine_pins"] == T.ENGINE_PINS
    assert c["engine_pins_match"] is True
    assert c["engine_payload_ok"] is True
    assert c["embed_roundtrip"]["ok"] is True
    assert c["embed_roundtrip"]["task"] == "p0-fix1-t4"
    assert c["embed_roundtrip"]["file_sha256"] == cfg["file_sha256"]
    assert c["embed_roundtrip"]["file_bytes"] == 7070290
    assert c["embed_roundtrip"]["wall_cap_s"] == 2400.0
    assert c["embed_roundtrip"]["per_config_bootstrap"] is False
    assert c["embed_roundtrip"]["protocol_boot_n"] == 5000
    assert c["embed_roundtrip"]["payload_pins"] == T.ENGINE_PINS
    assert c["projection"]["within_cap"] is True
    assert c["payload_roundtrip"]["ok"] is True
    assert c["token_scan"]["credential_hits"] == 0
    assert c["synthetic"] is False
    rec_pins = rec["kernel"]["embed_pins"]
    assert rec_pins["protocol_sha256"] == psha == rec_pins["freeze_sha256"]
    assert rec_pins["freeze_verified"] is True
    assert rec_pins["task"] == "p0-fix1-t4"
    assert rec_pins["n_configs"] == 22
    assert rec_pins["metadata_pins"] == {"bytes": K.METADATA_BYTES,
                                         "sha256": K.METADATA_SHA256}
    br = json.loads((tmp_path / "dry_real" / "build_record.json").read_text())
    assert br["banner"] == E.BANNER and br["stamp"] == E.STAMP
    assert br["protocol_banner"] == T.PAPER0_BANNER
    assert br["task"] == "p0-fix1-t4"
    assert br["engine_pins"] == T.ENGINE_PINS
    kdir = tmp_path / "dry_real" / "kernel"
    text = (kdir / "main.py").read_text()
    assert E.BANNER in text and E.STAMP in text
    with tempfile.TemporaryDirectory() as td:
        py_compile.compile(str(kdir / "main.py"),
                           cfile=str(Path(td) / "main.pyc"), doraise=True)

    # direct emit
    rec_e = T.emit_kernel(tmp_path / "kern", backbone_cfg=cfg,
                          kernel_slug="slug", protocol_path=pp,
                          freeze_path=fp)
    assert rec_e["task"] == "p0-fix1-t4"
    assert rec_e["engine_pins"] == T.ENGINE_PINS
    assert rec_e["protocol_banner"] == T.PAPER0_BANNER
    assert rec_e["payload_pins"]["rob_engine.py"]["sha256"] == \
        T.ENGINE_PINS["rob_engine.py"]
    assert rec_e["payload_pins"]["rob_grid_kernel.py"]["sha256"] == \
        T.ENGINE_PINS["rob_grid_kernel.py"]
    assert (tmp_path / "kern" / "main.py").is_file()
    assert (tmp_path / "kern" / "kernel-metadata.json").is_file()
    meta = json.loads(
        (tmp_path / "kern" / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is False and meta["enable_tpu"] is False
    assert meta["enable_internet"] is False
    assert meta["kernel_type"] == "script" and meta["language"] == "python"
    assert meta["session_timeout_seconds"] == 2400
    assert meta["dataset_sources"] == [K.MIRROR_DATASET_REF,
                                       T.FEATURE_DATASET_REF]
    assert meta["kernel_sources"] == []
    rt = K.payload_roundtrip_check(rec_e)
    assert rt["ok"] is True
    assert rt["files"]["rob_engine.py"]["sha256"] == \
        E.sha256_file(HERE / "rob_engine.py")
    assert rt["files"]["rob_grid_kernel.py"]["sha256"] == \
        E.sha256_file(HERE / "rob_grid_kernel.py")

    # synthetic mode needs no freeze
    rec_s = T.emit_kernel(tmp_path / "kernel_synth", backbone_cfg=cfg,
                          kernel_slug="slug", protocol_path=pp,
                          freeze_path=tmp_path / "NOPE.txt", synthetic=True)
    assert rec_s["embed_pins"]["synthetic"] is True
    assert rec_s["embed_pins"]["freeze_verified"] is False
    assert K.payload_roundtrip_check(rec_s)["ok"] is True
    assert T.embed_roundtrip_check(rec_s)["ok"] is True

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
            T.emit_kernel(kdir_r, backbone_cfg=cfg, kernel_slug="slug",
                          protocol_path=proto, freeze_path=frz)
            raise AssertionError("freeze refusal accepted: %s" % label)
        except E.EvalError as exc:
            assert exc.code == code, (label, exc.code)
        assert not (kdir_r / "main.py").exists()
        assert not (kdir_r / "kernel-metadata.json").exists()

    # CLI: real dry-run ok, missing freeze refused with rc 3, synthetic ok
    rc = T.main(["--dry-run", "--out", str(tmp_path / "cli_dry_ok"),
                 "--kernel-slug", "slug", "--change-record", str(cr),
                 "--protocol-path", str(pp), "--freeze-path", str(fp)])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 0 and out["ok"] is True
    assert out["task"] == "p0-fix1-t4"
    assert out["feature_sha_pin_present"] is True
    assert out["dataset_sources_include_feature_dataset"] is True
    assert out["engine_payload_ok"] is True
    assert out["embed_roundtrip"] is True and out["n_configs"] == 22
    assert out["credential_hits"] == 0
    assert out["metadata"]["is_private"] is True
    assert out["metadata"]["enable_gpu"] is False
    rc2 = T.main(["--emit", "--out", str(tmp_path / "cli_emit_bad"),
                  "--kernel-slug", "slug", "--change-record", str(cr),
                  "--protocol-path", str(pp),
                  "--freeze-path", str(tmp_path / "NOPE.txt")])
    out2 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc2 == 3 and out2["blocked_freeze"] is True
    assert out2["code"] == "freeze_missing"
    assert not (tmp_path / "cli_emit_bad" / "main.py").exists()
    rc3 = T.main(["--emit", "--out", str(tmp_path / "cli_emit_ok"),
                  "--kernel-slug", "slug", "--change-record", str(cr),
                  "--protocol-path", str(pp), "--freeze-path", str(fp)])
    out3 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc3 == 0 and out3["ok"] is True
    assert (tmp_path / "cli_emit_ok" / "main.py").is_file()
    assert out3["embed_pins"]["freeze_verified"] is True
    assert out3["engine_pins"] == T.ENGINE_PINS
    rc4 = T.main(["--dry-run", "--out", str(tmp_path / "cli_dry_synth"),
                  "--kernel-slug", "slug", "--change-record", str(cr),
                  "--protocol-path", str(pp),
                  "--freeze-path", str(tmp_path / "NOPE.txt"),
                  "--synthetic"])
    out4 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc4 == 0 and out4["ok"] is True and out4["synthetic"] is True
    rc5 = T.main(["--emit", "--out", str(tmp_path / "x"),
                  "--change-record", str(cr)])
    capsys.readouterr()
    assert rc5 == 2

    # engine pin mismatch: CLI exits 5 with code engine_pin_mismatch
    saved_pins = T.ENGINE_PINS
    try:
        T.ENGINE_PINS = {"rob_engine.py": "0" * 64,
                         "rob_grid_kernel.py": "0" * 64}
        rc_pin = T.main(["--dry-run", "--out", str(tmp_path / "pin_bad"),
                         "--kernel-slug", "slug", "--change-record", str(cr),
                         "--protocol-path", str(pp),
                         "--freeze-path", str(fp)])
    finally:
        T.ENGINE_PINS = saved_pins
    out_pin = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc_pin == 5 and out_pin["code"] == "engine_pin_mismatch"
    assert not (tmp_path / "pin_bad" / "kernel" / "main.py").exists()

    # token-shape scan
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

    rec_t = T.emit_kernel(tmp_path / "kern_t", backbone_cfg=cfg,
                          kernel_slug="slug", protocol_path=pp,
                          freeze_path=fp, synthetic=True)
    scan = K.token_shape_scan_paths(
        [HERE / "rob_engine.py", HERE / "rob_grid_kernel.py",
         Path(__file__).resolve(), Path(rec_t["dir"])])
    assert scan["credential_hits"] == 0
    assert scan["files_scanned"] >= 4

    script_text = (HERE / "f1_t4_grid_clip.py").read_text(encoding="utf-8")
    main_text = (Path(rec_t["dir"]) / "main.py").read_text(encoding="utf-8")
    assert E.BANNER in script_text and E.STAMP in script_text
    assert T.PAPER0_BANNER in script_text
    assert E.BANNER in main_text and E.STAMP in main_text
    banned = ["cx10" + "_b3_pooling", "cx11" + "_biopsy_arms",
              "b3" + "_eval", "import" + "lib"]
    for txt in (script_text, main_text):
        for name in banned:
            assert name not in txt, "banned token found: %s" % name

    out_scan = tmp_path / "token_scan.json"
    rc = T.main(["--token-scan", "--paths", str(HERE / "f1_t4_grid_clip.py"),
                 str(HERE / "rob_engine.py"),
                 str(HERE / "rob_grid_kernel.py"), "--out", str(out_scan)])
    assert rc == 0
    doc = json.loads(out_scan.read_text())
    assert doc["credential_hits"] == 0
    assert doc["token_files_opened"] is False
    assert doc["banner"] == E.BANNER and doc["stamp"] == E.STAMP
    assert doc["protocol_banner"] == T.PAPER0_BANNER
    assert doc["task"] == "p0-fix1-t4"
    assert doc["engine_pins"] == T.ENGINE_PINS
    capsys.readouterr()


# --------------------------------------------------------------------------- #
# Local synthetic kernel smoke: fix1 outputs, score file, resume, deadline
# --------------------------------------------------------------------------- #
def _synthetic_setup(tmp_path, n_pos=8, n_neg=8, dim=4, seed=0, signal=0.8,
                     max_iter=120, n_boot=8, wall_cap_s=300.0):
    rng = np.random.default_rng(seed)
    rows = []
    feats = []
    for pi in range(n_pos + n_neg):
        pid = "K%04d" % pi
        positive = pi < n_pos
        diag = "BCC" if positive else "ACK"
        n_img = 1 + (pi % 2)
        # all positives biopsied -> mechanism identity applicable; 4 of 8
        # negatives biopsied -> some negatives removed
        biopsied = True if positive else (pi % 2 == 0)
        for j in range(n_img):
            rows.append((pid, "L%04d" % pi, "%s_%d" % (pid, j), diag,
                         "True" if biopsied else "False"))
            feats.append(rng.normal(scale=0.5, size=dim)
                         + (signal if positive else -signal))
    in_root = tmp_path / "input"
    mirror = in_root / "wed4-b3-pad20-mirror"
    mirror.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["patient_id", "lesion_id", "img_id", "diagnostic",
                "biopsed"])
    for r in rows:
        w.writerow(list(r))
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
        "dataset_sources": [K.MIRROR_DATASET_REF, T.FEATURE_DATASET_REF],
        "kernel_sources": [],
        "expected_shape": [n_images, dim],
        "file_sha256": E.sha256_file(npz_path),
        "file_bytes": int(npz_path.stat().st_size),
        "session_timeout_seconds": 600,
        "wall_cap_s": float(wall_cap_s),
        "n_boot": int(n_boot),
        "protocol_boot_n": 0,
        "per_config_bootstrap": False,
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
        "out_dir": out_dir, "private_dir": priv_dir, "cfg": cfg,
        "embed": embed, "env": env, "csv_bytes": csv_bytes,
        "cscore_bytes": E.sha256_bytes(csv_bytes),
        "feats": arr, "rows": rows,
        "cid": E.config_id_of("clip", "b3-fold", "max"),
    }


def test_kernel_local_smoke_fix1_outputs_and_resume(tmp_path):
    s = _synthetic_setup(tmp_path)
    assert s["embed"]["task"] == "p0-fix1-t4"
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
    assert obj["task"] == "p0-fix1-t4"
    assert obj["config_id"] == cid
    assert obj["backbone"] == "clip"
    assert obj["salt"] == "b3-fold" and obj["pooling"] == "max"
    assert obj["protocol_sha256"] == "1" * 64
    assert obj["freeze_sha256"] == "1" * 64
    assert obj["metadata_sha256"] == s["cscore_bytes"]
    assert obj["features_sha256"] == s["cfg"]["file_sha256"]
    assert obj["feature_dim"] == 4
    assert obj["per_config_bootstrap"] is False
    assert obj["n_boot"] == 8
    assert obj["n_valid_boot"] == 0 and obj["n_valid_boot_panel"] == 0
    assert obj["banner"] == E.BANNER and obj["stamp"] == E.STAMP
    assert E.assert_aggregate_only(obj) == []
    for arm in ("A", "B", "C", "A_restricted"):
        a = obj["arms"][arm]
        assert a["n_valid_boot"] == 0 and a["ci"] is None
        assert "superseded" in a["ci_source"]
        s90 = a["sensitivity_at_spec_0_90"]
        assert abs(float(s90["threshold_percentile"]) - 90.0) < 1e-9
        assert "90th percentile" in s90["threshold_rule"]
        assert s90["sensitivity"] is not None
        assert s90["achieved_specificity"] is not None
        assert isinstance(a["calibration"]["slope"], float)
    assert obj["primary_delta_select"]["superseded_not_protocol_ci"] is True
    assert "protocol_bootstrap" in \
        obj["primary_delta_select"]["protocol_ci_source"]
    assert obj["secondary_deltas"]["decomposition"]["within_tolerance"] is True
    mech = obj["mechanism"]
    assert mech["identity_applicable"] is True
    assert mech["identity_residual"] is not None
    assert float(mech["identity_residual"]) <= 1e-9
    assert mech["n_positives"] == 8
    assert mech["n_removed_negatives"] + mech["n_retained_negatives"] == 8
    for cls in ("ACK", "NEV", "SEK"):
        assert cls in mech["by_negative_diagnosis"]

    # label-free per-config score file
    score_path = out_dir / "scores" / (cid + ".csv.gz")
    assert score_path.is_file()
    info = E.verify_score_file(score_path, expected_backbone="clip",
                               expected_pooling="max",
                               expected_salt="b3-fold")
    parsed = E.read_scores_csv_gz(score_path)
    assert parsed["header"] == list(E.SCORE_COLUMNS)
    assert "label" not in parsed["header"]
    n_rows = sum(len(parsed["arms"][a][0]) for a in E.SCORE_ARMS)
    assert n_rows == info["n_rows"]
    assert len(parsed["arms"]["A"][0]) > len(parsed["arms"]["B"][0])
    assert len(parsed["arms"]["A_restricted"][0]) \
        == len(parsed["arms"]["B"][0]) == len(parsed["arms"]["C"][0])

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["task"] == "p0-fix1-t4"
    assert manifest["backbone"] == "clip"
    assert manifest["n_configs"] == 1
    assert manifest["all_complete"] is True
    assert manifest["completed"] == [cid]
    assert manifest["skipped_completed"] == []
    assert manifest["n_private_scores_written"] == 1
    assert manifest["per_config_bootstrap"] is False
    assert manifest["protocol_boot_n"] == 0
    assert manifest["protocol_bootstrap"]["max"]["status"] == "disabled"
    e0 = manifest["configs"][0]
    assert e0["config_id"] == cid and e0["status"] == "OK"
    assert e0["json_sha256"] == E.sha256_file(cfg_path)
    assert e0["score_file"]["present"] is True
    assert e0["score_file"]["verified"] is True
    assert e0["score_file"]["sha256"] == E.sha256_file(score_path)
    assert manifest["payload_sha256"] == T.ENGINE_PINS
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
    score_bytes_before = score_path.read_bytes()
    rc2 = K.kernel_main(s["embed"], env=s["env"])
    assert rc2 == 0
    assert cfg_path.read_bytes() == bytes_before
    assert score_path.read_bytes() == score_bytes_before
    manifest2 = json.loads((out_dir / "manifest.json").read_text())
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
    assert all(e.get("task") == "p0-fix1-t4" for e in evs)

    # synthetic embed refuses outside local mode
    env_local_off = dict(s["env"])
    env_local_off.pop("ROB_ALLOW_LOCAL")
    out3 = tmp_path / "out_local_off"
    env_local_off["ROB_OUT_DIR"] = str(out3)
    rc3 = K.kernel_main(s["embed"], env=env_local_off)
    assert rc3 == 1
    err = json.loads((out3 / "kernel_error.json").read_text())
    assert "synthetic_embed_local_only" in err["error"]["message"]


def test_kernel_deadline_refusal(tmp_path):
    s = _synthetic_setup(tmp_path)
    records = E.parse_metadata(
        s["csv_bytes"].decode("utf-8-sig").replace("\ufeff", ""))["records"]
    features = np.asarray(s["feats"], dtype=np.float64)
    out_dead = tmp_path / "out_deadline"
    priv_dead = tmp_path / "priv_deadline"
    manifest = K.run_grid(
        records, features, s["cfg"],
        protocol_sha256="1" * 64, freeze_sha256="1" * 64,
        metadata_sha256=s["cscore_bytes"],
        features_sha256=s["cfg"]["file_sha256"],
        out_dir=out_dead, private_dir=priv_dead, workers=1,
        deadline_ts=time.time() - 5.0, t0=time.time() - 10.0,
        task_id=T.TASK_ID, enforce_pins=False, write_private=False)
    cid = s["cid"]
    assert manifest["task"] == "p0-fix1-t4"
    assert manifest["all_complete"] is False
    assert manifest["completed"] == []
    assert manifest["not_run_deadline"] == [cid]
    assert manifest["configs"][0]["status"] == "NOT_RUN_DEADLINE"
    assert not (out_dead / (cid + ".json")).exists()
    assert not (out_dead / "scores" / (cid + ".csv.gz")).exists()
    evs = [json.loads(line)
           for line in (out_dead / "events.jsonl").read_text().splitlines()
           if line.strip()]
    assert any(e["event"] == "config_not_run_deadline" for e in evs)


# --------------------------------------------------------------------------- #
# Finalize / verify / reference-check fixtures (stubs)
# --------------------------------------------------------------------------- #
def _stub_config(cid, psha, cfg):
    parts = cid.split("__")
    arms = {}
    for arm, auroc in (("A", 0.9), ("A_restricted", 0.79),
                       ("B", 0.8), ("C", 0.81)):
        arms[arm] = {
            "auroc": auroc, "ci": None, "n_valid_boot": 0,
            "ci_source": "paired_783_panel_bootstrap (superseded)",
            "auprc": 0.7, "prevalence": 0.5,
            "auprc_prevalence_baseline": 0.5,
            "n_positive_patients": E.EXPECTED_ARM_COUNTS[arm][
                "n_positive_patients"],
            "n_negative_patients": E.EXPECTED_ARM_COUNTS[arm][
                "n_negative_patients"],
            "n_patients": E.EXPECTED_ARM_COUNTS[arm]["n_patients"],
            "n_images": E.EXPECTED_ARM_COUNTS[arm]["n_images"],
            "sensitivity_at_spec_0_90": {
                "target_specificity": 0.9, "sensitivity": 0.85,
                "achieved_specificity": 0.9, "threshold_percentile": 90.0,
                "threshold_by_fold": [
                    {"fold": i, "threshold": 0.5} for i in range(5)],
                "threshold_rule": (
                    "per outer fold: 90th percentile (np.percentile "
                    "linear) of negative training-fold patients' inner-CV "
                    "out-of-fold patient scores; predict positive iff "
                    "score >= threshold"),
                "n_pos_patients": 643, "n_neg_patients": 730,
                "n_predicted_positive": 100, "tp": 50, "fn": 50,
                "tn": 650, "fp": 70,
            },
            "calibration": {"slope": 1.0, "intercept": 0.0,
                            "method": "stub", "n_patients": 1373},
            "lambda_by_fold": [
                {"fold": i, "lambda": 1.0, "lambda_index": 6,
                 "edge": False, "inner_auroc": 0.8,
                 "inner_scores": [0.5] * 11} for i in range(E.N_FOLDS)],
            "edge_lambda_warnings": 0,
            "uses_A_fitted_models": arm in ("B", "A_restricted"),
        }
    by_diag = {
        cls: {"n_retained": 80, "n_removed": 300,
              "mean_score_retained": 0.2, "mean_score_removed": 0.1,
              "auc_pos_vs_retained": 0.8, "auc_pos_vs_removed": 0.9}
        for cls in ("ACK", "NEV", "SEK")}
    return {
        "banner": E.BANNER, "stamp": E.STAMP, "task": T.TASK_ID,
        "config_id": cid, "backbone": "clip", "salt": parts[1],
        "pooling": parts[2], "n_boot": 2000,
        "per_config_bootstrap": False,
        "seed": 20261220, "alpha": 0.05,
        "protocol_sha256": psha, "freeze_sha256": psha,
        "metadata_sha256": K.METADATA_SHA256,
        "features_sha256": cfg["file_sha256"],
        "feature_dim": 768, "arm_counts": E.EXPECTED_ARM_COUNTS,
        "arms": arms,
        "mechanism": {
            "auc_pos_vs_removed_neg": 0.9,
            "auc_pos_vs_retained_neg": 0.8,
            "auc_pos_vs_all_neg": 0.85,
            "n_positives": 643, "n_removed_negatives": 590,
            "n_retained_negatives": 140, "n_total_negatives": 730,
            "n_positives_retained": 643,
            "fraction_removed": 590.0 / 730.0,
            "delta_select_estimate": 0.1,
            "delta_select_from_A_scores": 0.1,
            "identity_applicable": True,
            "identity_residual": 0.0,
            "identity_estimate": 0.1,
            "identity_tolerance": 1e-9,
            "by_negative_diagnosis": by_diag,
            "negative_patient_diagnosis_rule": "stub",
        },
        "primary_delta_select": {
            "point": 0.1, "ci": None, "n_valid_boot": 0,
            "superseded_not_protocol_ci": True,
            "protocol_ci_source":
                "protocol_bootstrap__clip__%s.json" % parts[2],
        },
        "secondary_deltas": {
            "delta_images": {"point": 0.0, "ci": None,
                             "n_valid_boot": 0,
                             "superseded_not_protocol_ci": True},
            "delta_train": {"point": 0.0, "ci": None,
                            "n_valid_boot": 0,
                            "superseded_not_protocol_ci": True},
            "decomposition": {
                "A_minus_B": 0.1, "delta_select_plus_delta_images": 0.1,
                "abs_error": 0.0, "tolerance": 1e-12,
                "within_tolerance": True},
        },
        "n_valid_boot": 0, "n_valid_boot_panel": 0,
        "method": {
            "protocol_ci": (
                "the only protocol CI is protocol_bootstrap over the 10 "
                "p0-split partitions (seed 20261220, 5000 draws); the "
                "per-config nested/paired bootstrap is superseded and "
                "tagged superseded_not_protocol_ci"),
        },
        "status": "OK",
    }


def _stub_protocol_bootstrap(pooling):
    estimands = {}
    for e in ("delta_select", "delta_images", "delta_train"):
        estimands[e] = {
            "point": 0.1 if e == "delta_select" else 0.0,
            "ci": [0.05, 0.15], "n_used": 5000, "n_dropped": 0,
            "per_partition_point": {s: 0.1 for s in E.PROTOCOL_BOOT_SALTS},
        }
    return {
        "banner": E.BANNER, "stamp": E.STAMP, "task": T.TASK_ID,
        "backbone": "clip", "pooling": pooling,
        "estimands": estimands, "n_draws": 5000, "seed": 20261220,
        "alpha": 0.05, "partition_salts": list(E.PROTOCOL_BOOT_SALTS),
        "n_patients_full": 1373, "n_patients_restricted": 783,
        "point_definition": "mean over the 10 p0-split partitions",
        "supersedes": "per-config bootstrap superseded",
        "draw_spec": {"n_draws": 5000, "seed": 20261220},
    }


def _write_stub_score(path, cid):
    parts = cid.split("__")
    salt, pooling = parts[1], parts[2]
    n_rows = 0
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(E.SCORE_COLUMNS))
        for arm, n in (("A", 1373), ("A_restricted", 783),
                       ("B", 783), ("C", 783)):
            for i in range(n):
                w.writerow(["%s%05d" % (arm[0], i), arm, salt, pooling,
                            "clip", "%.6f" % ((i % 100) / 100.0)])
                n_rows += 1
    return {"sha256": E.sha256_file(path),
            "bytes": int(Path(path).stat().st_size),
            "n_rows": n_rows,
            "arm_counts": {"A": 1373, "A_restricted": 783, "B": 783,
                           "C": 783}}


def _build_pulled(tmp_path, cfg=None, parsed=None):
    cfg = cfg or T.clip_backbone_config()
    if parsed is None:
        pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    else:
        pp, fp, psha = parsed
    ids = T.expected_config_ids(cfg)
    pulled = tmp_path / "pulled"
    out = pulled / "out"
    scores = out / "scores"
    scores.mkdir(parents=True, exist_ok=True)
    entries = []
    score_meta = {}
    for cid in ids:
        obj = _stub_config(cid, psha, cfg)
        p = out / (cid + ".json")
        p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
        sm = _write_stub_score(scores / (cid + ".csv.gz"), cid)
        score_meta[cid] = sm
        entries.append({
            "config_id": cid, "status": "OK", "salt": cid.split("__")[1],
            "pooling": cid.split("__")[2],
            "json_sha256": E.sha256_file(p),
            "score_file": {"present": True, "verified": True,
                           "n_rows": sm["n_rows"],
                           "bytes": sm["bytes"], "sha256": sm["sha256"],
                           "arm_counts": sm["arm_counts"]},
        })
    pb_info = {}
    for pooling in E.POOLINGS:
        fname = "protocol_bootstrap__clip__%s.json" % pooling
        pf = out / fname
        obj = _stub_protocol_bootstrap(pooling)
        pf.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
        pb_info[pooling] = {
            "status": "ok", "file": fname, "sha256": E.sha256_file(pf),
            "bytes": int(pf.stat().st_size), "n_draws": 5000,
            "seed": 20261220,
            "n_used": {"delta_select": 5000, "delta_images": 5000,
                       "delta_train": 5000},
            "n_dropped": {"delta_select": 0, "delta_images": 0,
                          "delta_train": 0},
        }
    events = (
        json.dumps({"event": "grid_start", "ts": "2026-12-20T00:00:00Z",
                    "task": T.TASK_ID, "banner": E.BANNER,
                    "backbone": "clip"}) + "\n"
        + json.dumps({"event": "grid_done", "ts": "2026-12-20T00:01:00Z",
                      "task": T.TASK_ID, "banner": E.BANNER,
                      "all_complete": True, "n_configs": len(ids),
                      "completed": len(ids)}) + "\n")
    ev_bytes = events.encode("utf-8")
    (out / "events.jsonl").write_bytes(ev_bytes)
    manifest = {
        "banner": E.BANNER, "stamp": E.STAMP, "task": T.TASK_ID,
        "backbone": "clip", "dim": 768, "n_configs": len(ids),
        "all_complete": True, "failed": [], "completed": list(ids),
        "skipped_completed": [], "not_run_deadline": [],
        "protocol_sha256": psha, "freeze_sha256": psha,
        "metadata_sha256": K.METADATA_SHA256,
        "features_sha256": cfg["file_sha256"],
        "n_boot": 2000, "per_config_bootstrap": False,
        "protocol_boot_n": 5000, "seed": 20261220, "alpha": 0.05,
        "configs": entries, "event_file": "events.jsonl",
        "events_file": "events.jsonl", "events_sha256": E.sha256_bytes(
            ev_bytes), "events_bytes": len(ev_bytes),
        "protocol_bootstrap": pb_info,
        "payload_sha256": dict(T.ENGINE_PINS),
        "kernel_slug": "slug-x", "kernel_version": None,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    (pulled / "slug-x.log").write_text("kernel log\n", encoding="utf-8")
    return {
        "pulled": pulled, "out": out, "scores": scores, "cfg": cfg,
        "pp": pp, "fp": fp, "psha": psha, "ids": ids,
        "score_meta": score_meta,
    }


def test_finalize_verify_and_reference_check(tmp_path, capsys):
    a = _build_pulled(tmp_path)
    cr = _write_change_record(tmp_path)
    final_out = tmp_path / "final_out"
    final_scores = tmp_path / "final_scores"
    rc = T.main(["--finalize", "--pulled", str(a["pulled"]),
                 "--out", str(final_out), "--scores-dir", str(final_scores),
                 "--kernel-slug", "slug-x", "--kernel-version", "7",
                 "--change-record", str(cr),
                 "--protocol-path", str(a["pp"]),
                 "--freeze-path", str(a["fp"])])
    fout = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 0 and fout["ok"] is True
    assert fout["task"] == "p0-fix1-t4"
    assert fout["n_configs_finalized"] == 22
    assert fout["n_protocol_bootstrap_files"] == 2
    assert fout["n_score_files_verified"] == 22
    assert fout["n_scores_copied"] == 22
    assert fout["scores_dir"] == str(final_scores)

    # finalized layout
    for cid in a["ids"]:
        assert (final_out / (cid + ".json")).is_file()
        assert (final_scores / (cid + ".csv.gz")).is_file()
        cj = json.loads((final_out / (cid + ".json")).read_text())
        assert cj["kernel_slug"] == "slug-x" and cj["kernel_version"] == 7
        assert cj["kernel"]["kernel_slug"] == "slug-x"
        assert E.assert_aggregate_only(cj) == []
        assert E.sha256_file(final_scores / (cid + ".csv.gz")) \
            == a["score_meta"][cid]["sha256"]
    for pooling in E.POOLINGS:
        assert (final_out / ("protocol_bootstrap__clip__%s.json"
                             % pooling)).is_file()
    assert (final_out / "manifest.json").is_file()
    assert (final_out / "finalize_record.json").is_file()
    assert (final_out / "events.jsonl").is_file()
    jset = sorted(p.name for p in final_out.glob("*.json"))
    assert set(jset) == set(cid + ".json" for cid in a["ids"]) | {
        "manifest.json", "finalize_record.json",
        "protocol_bootstrap__clip__max.json",
        "protocol_bootstrap__clip__mean.json"}

    frec = json.loads((final_out / "finalize_record.json").read_text())
    assert frec["task"] == "p0-fix1-t4"
    assert frec["engine_pins"] == T.ENGINE_PINS
    assert frec["protocol_banner"] == T.PAPER0_BANNER
    assert frec["extra_jsons_absent"] is True
    assert frec["n_expected_configs"] == 22
    assert frec["n_scores_copied"] == 22
    assert frec["mechanism_max_identity_residual"] == 0.0
    assert frec["mechanism_tolerance"] == 1e-9
    assert frec["scores_schema_check"]["header"] == list(E.SCORE_COLUMNS)
    assert frec["scores_schema_check"]["no_label_column"] is True
    assert len(frec["protocol_bootstrap_verified"]) == 2
    for entry in frec["protocol_bootstrap_verified"]:
        assert entry["n_draws"] == 5000 and entry["seed"] == 20261220
        assert entry["n_used"]["delta_select"] == 5000
        assert entry["n_dropped"]["delta_select"] == 0
    assert frec["events_verified"]["n_lines"] == 2
    assert frec["events_verified"]["aggregate_only"] is True
    assert frec["final_manifest_sha256"] == E.sha256_file(
        final_out / "manifest.json")
    assert fout["final_manifest_sha256"] == E.sha256_file(
        final_out / "manifest.json")
    assert fout["finalize_record_sha256"] == E.sha256_file(
        final_out / "finalize_record.json")
    assert len(frec["files"]["configs"]) == 22
    assert len(frec["files"]["protocol_bootstrap"]) == 2
    assert len(frec["files"]["scores"]) == 22

    fm = json.loads((final_out / "manifest.json").read_text())
    assert fm["kernel_slug"] == "slug-x" and fm["kernel_version"] == 7
    assert fm["finalized_utc"]
    assert fm["protocol_banner"] == T.PAPER0_BANNER
    assert fm["engine_pins"] == T.ENGINE_PINS
    assert fm["mechanism_max_identity_residual"] == 0.0
    assert len(fm["files"]["configs"]) == 22
    assert len(fm["files"]["scores"]) == 22
    assert fm["final_json_sha256"][a["ids"][0]] == \
        frec["configs"][0]["final_json_sha256"]

    # verify CLI writes verify_record.json and passes
    rc_v = T.main(["--verify", "--out", str(final_out),
                   "--scores-dir", str(final_scores),
                   "--verify-out", str(tmp_path / "verification.json"),
                   "--change-record", str(cr),
                   "--protocol-path", str(a["pp"]),
                   "--freeze-path", str(a["fp"])])
    vdoc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc_v == 0 and vdoc["ok"] is True
    assert vdoc["n_expected"] == 22 and vdoc["n_checked"] == 22
    assert vdoc["n_scores_checked"] == 22 and vdoc["events_ok"] is True
    assert vdoc["mechanism_max_identity_residual"] == 0.0
    ver = json.loads((tmp_path / "verification.json").read_text())
    assert ver["ok"] is True and len(ver["configs"]) == 22
    assert ver["n_scores_checked"] == 22 and ver["events_ok"] is True
    assert ver["configs"][0]["config_id"] == "clip__b3-fold__max"
    assert ver["configs"][0]["kernel_slug"] == "slug-x"
    assert ver["protocol_bootstrap"][0]["n_draws"] == 5000
    assert ver["protocol_bootstrap"][0]["seed"] == 20261220
    assert all(s["no_label_column"] for s in ver["scores"])
    assert vdoc["verify_record_sha256"] == E.sha256_file(
        tmp_path / "verification.json")

    # verify default output path writes out/verify_record.json
    rc_vd = T.main(["--verify", "--out", str(final_out),
                    "--scores-dir", str(final_scores),
                    "--change-record", str(cr),
                    "--protocol-path", str(a["pp"]),
                    "--freeze-path", str(a["fp"])])
    assert rc_vd == 0
    capsys.readouterr()
    assert (final_out / "verify_record.json").is_file()
    # remove it again so later extra-json checks stay clean
    (final_out / "verify_record.json").unlink()

    # verify detects tampered mechanism residual and wrong arm counts
    c0 = final_out / (a["ids"][0] + ".json")
    saved = c0.read_text()
    bad = json.loads(saved)
    bad["mechanism"]["identity_residual"] = 1e-6
    c0.write_text(json.dumps(bad), encoding="utf-8")
    vr_bad = T.verify_results(final_out, a["ids"], backbone_cfg=a["cfg"],
                              protocol_sha256=a["psha"],
                              scores_dir=final_scores)
    assert vr_bad["ok"] is False
    assert any("identity_residual" in p for p in vr_bad["problems"])
    c0.write_text(saved, encoding="utf-8")
    bad = json.loads(saved)
    bad["arm_counts"]["A"]["n_patients"] = 1372
    c0.write_text(json.dumps(bad), encoding="utf-8")
    vr_bad2 = T.verify_results(final_out, a["ids"], backbone_cfg=a["cfg"],
                               protocol_sha256=a["psha"],
                               scores_dir=final_scores)
    assert vr_bad2["ok"] is False
    assert any("arm_counts" in p for p in vr_bad2["problems"])
    c0.write_text(saved, encoding="utf-8")
    # verify passes again after restore
    vr_ok = T.verify_results(final_out, a["ids"], backbone_cfg=a["cfg"],
                             protocol_sha256=a["psha"],
                             scores_dir=final_scores)
    assert vr_ok["ok"] is True

    # reference check: build a rob-t6-like reference dir with same AUROCs
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    for cid in a["ids"]:
        o = json.loads((final_out / (cid + ".json")).read_text())
        r = {"arms": {arm: {"auroc": o["arms"][arm]["auroc"]}
                      for arm in ("A", "B", "C", "A_restricted")}}
        (ref_dir / (cid + ".json")).write_text(
            json.dumps(r, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    rc_r = T.main(["--reference-check", "--out", str(final_out),
                   "--reference-dir", str(ref_dir),
                   "--reference-out", str(tmp_path / "reference_check.json"),
                   "--change-record", str(cr)])
    rdoc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc_r == 0 and rdoc["pass"] is True
    assert rdoc["max_abs_diff_overall"] == 0.0
    assert rdoc["n_checked"] == 22
    rfile = json.loads((tmp_path / "reference_check.json").read_text())
    assert rfile["pass"] is True and rfile["tolerance"] == 1e-6
    assert len(rfile["per_config"]) == 22
    # perturb one AUROC by 2e-6 -> reference check fails
    rp = ref_dir / (a["ids"][0] + ".json")
    robj = json.loads(rp.read_text())
    robj["arms"]["A"]["auroc"] += 2e-6
    rp.write_text(json.dumps(robj), encoding="utf-8")
    res_fail = T.reference_check(final_out, reference_dir=ref_dir,
                                 expected_config_ids=a["ids"])
    assert res_fail["pass"] is False
    assert any("diff_exceeds_tol" in p for p in res_fail["problems"])
    assert res_fail["max_abs_diff_overall"] > 1e-6


def test_finalize_pull_refusals(tmp_path):
    a = _build_pulled(tmp_path)
    cfg, ids, psha = a["cfg"], a["ids"], a["psha"]
    pp, fp = a["pp"], a["fp"]

    def _expect(code, pulled, *, expected_ids=None, freeze=None):
        try:
            T.finalize_pull(
                pulled, tmp_path / ("f_" + code),
                kernel_slug="slug-x", kernel_version=7,
                backbone_cfg=cfg,
                expected_config_ids=(ids if expected_ids is None
                                     else expected_ids),
                protocol_path=pp, freeze_path=(fp if freeze is None
                                               else freeze),
                scores_dir=tmp_path / ("s_" + code))
            raise AssertionError("refusal not raised: %s" % code)
        except E.EvalError as exc:
            assert exc.code == code, (code, exc.code, exc.detail)

    # (a) missing manifest
    d = tmp_path / "p_noman"
    shutil.copytree(a["pulled"], d)
    (d / "out" / "manifest.json").unlink()
    _expect("manifest_missing", d)

    # (b) private scores in pull
    d = tmp_path / "p_priv"
    shutil.copytree(a["pulled"], d)
    (d / "private_scores").mkdir()
    (d / "private_scores" / (ids[0] + ".npz")).write_bytes(b"PK")
    _expect("pull_allowlist_violation", d)

    # (c) tampered config SHA
    d = tmp_path / "p_tamp"
    shutil.copytree(a["pulled"], d)
    cp = d / "out" / (ids[0] + ".json")
    obj = json.loads(cp.read_text())
    obj["note"] = "changed"
    cp.write_text(json.dumps(obj), encoding="utf-8")
    _expect("pulled_sha256_mismatch", d)

    # (d) forbidden key in a config JSON
    d = tmp_path / "p_forb"
    shutil.copytree(a["pulled"], d)
    cp = d / "out" / (ids[0] + ".json")
    obj = json.loads(cp.read_text())
    obj["patient_" + "id"] = "P1"
    cp.write_text(json.dumps(obj), encoding="utf-8")
    _expect("aggregate_guard_failed", d)

    # (e) forbidden key in events
    d = tmp_path / "p_ev"
    shutil.copytree(a["pulled"], d)
    (d / "out" / "events.jsonl").write_text(
        json.dumps({"event": "x", "patient_" + "id": "P1"}) + "\n",
        encoding="utf-8")
    _expect("aggregate_guard_failed", d)

    # (f) freeze mismatch in a config JSON
    d = tmp_path / "p_frz"
    shutil.copytree(a["pulled"], d)
    cp = d / "out" / (ids[0] + ".json")
    obj = json.loads(cp.read_text())
    obj["protocol_sha256"] = "0" * 64
    cp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                  encoding="utf-8")
    _expect("result_freeze_mismatch", d)

    # (g) config set mismatch / missing config file
    _expect("manifest_invalid", a["pulled"], expected_ids=ids[:21])
    d = tmp_path / "p_misscfg"
    shutil.copytree(a["pulled"], d)
    (d / "out" / (ids[0] + ".json")).unlink()
    _expect("missing_json_files", d)

    # (h) freeze gate missing at finalize (function + CLI)
    _expect("freeze_missing", a["pulled"], freeze=tmp_path / "NOPE.txt")

    # (i) missing protocol bootstrap file
    d = tmp_path / "p_nopb"
    shutil.copytree(a["pulled"], d)
    (d / "out" / "protocol_bootstrap__clip__mean.json").unlink()
    _expect("missing_json_files", d)

    # (j) invalid protocol bootstrap (wrong n_draws)
    d = tmp_path / "p_badpb"
    shutil.copytree(a["pulled"], d)
    pf = d / "out" / "protocol_bootstrap__clip__max.json"
    obj = json.loads(pf.read_text())
    obj["n_draws"] = 100
    pf.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                  encoding="utf-8")
    _expect("protocol_bootstrap_invalid", d)

    # (k) extra JSON file
    d = tmp_path / "p_extra"
    shutil.copytree(a["pulled"], d)
    (d / "out" / "extra.json").write_text("{}\n", encoding="utf-8")
    _expect("unexpected_json_files", d)

    # (l) missing score file
    d = tmp_path / "p_noscore"
    shutil.copytree(a["pulled"], d)
    (d / "out" / "scores" / (ids[0] + ".csv.gz")).unlink()
    _expect("score_file_match_count", d)

    # (m) tampered score file
    d = tmp_path / "p_badscore"
    shutil.copytree(a["pulled"], d)
    sp = d / "out" / "scores" / (ids[0] + ".csv.gz")
    with gzip.open(sp, "rt", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    rows[1][5] = "0.123456"
    with gzip.open(sp, "wt", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)
    _expect("score_sha256_mismatch", d)

    # (n) score file with a forbidden label column
    d = tmp_path / "p_labscore"
    shutil.copytree(a["pulled"], d)
    sp = d / "out" / "scores" / (ids[0] + ".csv.gz")
    with gzip.open(sp, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["patient_id", "arm", "partition", "pooling",
                    "backbone", "score", "label"])
    _expect("score_file_invalid", d)

    # (o) events sha mismatch
    d = tmp_path / "p_evsha"
    shutil.copytree(a["pulled"], d)
    with open(d / "out" / "events.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "extra"}) + "\n")
    _expect("events_sha256_mismatch", d)

    # (p) manifest engine pins mismatch
    d = tmp_path / "p_pins"
    shutil.copytree(a["pulled"], d)
    mp = d / "out" / "manifest.json"
    m = json.loads(mp.read_text())
    m["payload_sha256"] = {"rob_engine.py": "0" * 64,
                           "rob_grid_kernel.py": "0" * 64}
    mp.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n",
                  encoding="utf-8")
    _expect("engine_pin_mismatch", d)

    # (q) incomplete manifest
    d = tmp_path / "p_incomplete"
    shutil.copytree(a["pulled"], d)
    mp = d / "out" / "manifest.json"
    m = json.loads(mp.read_text())
    m["all_complete"] = False
    mp.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n",
                  encoding="utf-8")
    _expect("manifest_incomplete", d)

    # single-config function-level finalize still works
    one = tmp_path / "pulled_one"
    _write_one = _build_pulled(tmp_path / "one_sub", cfg=cfg)
    cid = _write_one["ids"][0]
    # keep only one config + matching manifest entries
    keep_out = one / "out"
    (keep_out / "scores").mkdir(parents=True, exist_ok=True)
    shutil.copy(_write_one["out"] / (cid + ".json"),
                keep_out / (cid + ".json"))
    shutil.copy(_write_one["out"] / "scores" / (cid + ".csv.gz"),
                keep_out / "scores" / (cid + ".csv.gz"))
    for pooling in E.POOLINGS:
        fname = "protocol_bootstrap__clip__%s.json" % pooling
        shutil.copy(_write_one["out"] / fname, keep_out / fname)
    shutil.copy(_write_one["out"] / "events.jsonl",
                keep_out / "events.jsonl")
    m = json.loads((_write_one["out"] / "manifest.json").read_text())
    m["configs"] = [e for e in m["configs"] if e["config_id"] == cid]
    m["completed"] = [cid]
    m["n_configs"] = 1
    (keep_out / "manifest.json").write_text(
        json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    rec1 = T.finalize_pull(one, tmp_path / "final_one",
                           kernel_slug="slug-y", kernel_version=3,
                           backbone_cfg=cfg, expected_config_ids=[cid],
                           protocol_path=pp, freeze_path=fp,
                           scores_dir=tmp_path / "final_one_scores")
    assert rec1["n_configs_finalized"] == 1
    assert rec1["task"] == "p0-fix1-t4"
    vr1 = T.verify_results(tmp_path / "final_one", [cid],
                           backbone_cfg=cfg, protocol_sha256=psha,
                           scores_dir=tmp_path / "final_one_scores")
    assert vr1["ok"] is True and vr1["n_checked"] == 1
    assert vr1["n_scores_checked"] == 1
