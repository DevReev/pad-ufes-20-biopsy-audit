#!/usr/bin/env python3
"""test_f1_t3_grid_dinov2ref.py -- synthetic-fixture tests for the dinov2ref grid shard.

Banner: Paper 0, frozen protocol v1.0; pre-specified analysis
Tier X: EXPLORATORY - DEV DATA, SEEN - NOT A CERTIFICATE
Stamp:  RESEARCH ONLY - NON-COMMERCIAL - NEVER SHIPPED

Synthetic fixtures only: no real dataset, metadata, image, features or label
table is read; the local kernel smoke uses a tiny synthetic input tree.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rob_engine as E  # noqa: E402
import rob_grid_kernel as K  # noqa: E402
import f1_t3_grid_dinov2ref as T  # noqa: E402


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _make_protocol_and_freeze(tmp_path, matching=True):
    pp = tmp_path / "PROTOCOL.md"
    pp.write_text("# protocol v-test\nfrozen text for t3\n", encoding="utf-8")
    psha = E.sha256_file(pp)
    fp = tmp_path / "FREEZE.txt"
    if matching:
        fp.write_text("frozen_utc 2026-12-20\nsha256 " + psha + "\n",
                      encoding="utf-8")
    return pp, fp, psha


def _synthetic_inputs(tmp_path, *, n_pos=10, n_neg=10, dim=3, seed=0,
                      signal=0.25, max_iter=40, n_boot=4, protocol_boot_n=12,
                      wall_cap_s=300.0):
    """Tiny all-positives-retained fixture with some negatives removed.

    Positives are always biopsied; even-index negatives are biopsied (retained),
    odd-index negatives are not (removed). This makes the mechanism identity
    applicable (all positives retained, both retained and removed negatives
    non-empty) on the synthetic fixture.
    """
    rng = np.random.default_rng(seed)
    rows = []
    feats = []
    for pi in range(n_pos + n_neg):
        pid = "K%04d" % pi
        positive = pi < n_pos
        diag = "BCC" if positive else "ACK"
        n_img = 1 + (pi % 2)
        biopsied = True if positive else (pi % 2 == 0)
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
    feat_dir = in_root / "p0-fix1-feat-dinov2ref"
    feat_dir.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(feats, dtype=np.float32)
    n_images = int(arr.shape[0])
    npz_path = feat_dir / "features_dinov2ref.npz"
    np.savez(npz_path, embed=arr)
    cfg = K.fix1_backbone_config(
        "dinov2ref", feature_sha256=E.sha256_file(npz_path),
        file_bytes=int(npz_path.stat().st_size), feature_key="embed",
        salts=list(T.SALTS), poolings=list(T.POOLINGS), n_boot=int(n_boot),
        protocol_boot_n=int(protocol_boot_n), per_config_bootstrap=False)
    cfg["dim"] = int(dim)
    cfg["expected_shape"] = [n_images, int(dim)]
    cfg["session_timeout_seconds"] = 600
    cfg["wall_cap_s"] = float(wall_cap_s)
    cfg["max_iter"] = int(max_iter)
    cfg = K.validate_backbone_config(cfg)
    embed = K.build_embed(
        cfg, protocol_sha256="1" * 64, freeze_sha256="1" * 64,
        kernel_slug="test-slug",
        metadata_pins={"bytes": len(csv_bytes),
                       "sha256": _sha_text(csv_bytes.decode("utf-8"))},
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
        "n_images": n_images, "rows": rows, "npz_path": npz_path,
    }


# --------------------------------------------------------------------------- #
# Backbone config, pins, 22-config enumeration, cap guard
# --------------------------------------------------------------------------- #
def test_shard_config_pins_and_22_config_ids():
    cfg = T.dinov2ref_shard_config()
    assert cfg["name"] == "dinov2ref" and cfg["dim"] == 768
    assert cfg["feature_key"] == "embed"
    assert cfg["file_bytes"] == 7072020
    assert cfg["file_sha256"] == T.FEATURE_SHA256
    assert cfg["n_done_key"] is None
    assert cfg["expected_shape"] == [2298, 768]
    assert cfg["dataset_sources"] == [
        "p0author/wed4-b3-pad20-mirror",
        "p0author/p0-fix1-feat-dinov2ref"]
    assert cfg["kernel_sources"] == []
    assert cfg["feature_file_glob"][0] == \
        "p0-fix1-feat-dinov2ref/features_dinov2ref.npz"
    assert cfg["session_timeout_seconds"] == 2700
    assert cfg["wall_cap_s"] == 2400.0
    assert cfg["max_iter"] == 500 and cfg["gtol"] == 1e-6
    assert cfg["ftol"] == 1e-12
    assert cfg["per_config_bootstrap"] is False
    assert cfg["protocol_boot_n"] == 5000
    assert cfg["seed"] == E.PROTOCOL_BOOT_SEED == 20261220
    assert cfg["alpha"] == 0.05
    assert cfg["salts"] == list(E.SALTS)
    assert cfg["poolings"] == ["max", "mean"]

    wave = K.enumerate_grid_configs(cfg)
    ids = [c["config_id"] for c in wave]
    assert len(ids) == 22 and len(set(ids)) == 22
    assert ids == T.EXPECTED_CONFIG_IDS
    assert ids[0] == "dinov2ref__b3-fold__max"
    assert ids[1] == "dinov2ref__b3-fold__mean"
    assert ids[2] == "dinov2ref__p0-split-01__max"
    assert ids[-1] == "dinov2ref__p0-split-10__mean"
    assert T.PRIMARY_CONFIG_ID == "dinov2ref__b3-fold__max"
    for cid in ids:
        assert T.CONFIG_ID_RE.match(cid), cid
    for c in wave:
        assert T.CONFIG_ID_RE.match(c["config_id"])
        assert c["config_id"] == "%s__%s__%s" % (
            c["backbone"], c["salt"], c["pooling"])
    for bad in ("dinov2ref__p0-split-11__max", "dinov2ref__p0-split-00__max",
                "dinov2ref__b3-fold__median", "dinov2__b3-fold__max",
                "clip__b3-fold__max", "dinov2ref__b3-fold"):
        assert not T.CONFIG_ID_RE.match(bad), bad

    # live engine/kernel pins equal the post-change change_record pins
    pins = T.check_engine_pins()
    assert pins["ok"] is True
    assert pins["files"]["rob_engine.py"]["sha256"] == \
        T.ENGINE_PINS["rob_engine.py"]
    assert pins["files"]["rob_grid_kernel.py"]["sha256"] == \
        T.ENGINE_PINS["rob_grid_kernel.py"]
    assert pins["files"]["rob_engine.py"]["sha256"] == \
        "ba69d8cdf5546273aa178cb8ce983d8e3d2afc24d2f5f4f00d8aecb24c9409de"
    assert pins["files"]["rob_grid_kernel.py"]["sha256"] == \
        "1a98836dd4452d3aff3463d5d08980a5a1a60a9e7e0014ff1e67ee393330aba2"
    assert pins["change_record"]["ok"] is True

    # feature pin equals the p0-fix1-t1 manifest on disk if present
    fmp = Path(T.FIX1T1_MANIFEST_PATH)
    if fmp.is_file():
        fpins = T.check_feature_pins()
        assert fpins["ok"] is True
        assert fpins["feature_file"]["sha256"] == T.FEATURE_SHA256
        assert fpins["dim"] == 768


def test_pin_refusals_for_tampered_engine_and_feature_manifest(tmp_path):
    pp, fp, _ = _make_protocol_and_freeze(tmp_path, matching=True)
    # tampered engine module -> refuse, nothing emitted
    tdir = tmp_path / "tampered_mod"
    tdir.mkdir()
    for rel in K.PAYLOAD_FILES:
        shutil.copyfile(HERE / rel, tdir / rel)
    with open(tdir / "rob_engine.py", "a", encoding="utf-8") as fh:
        fh.write("\n# tamper\n")
    kdir = tmp_path / "k_tamper"
    try:
        T.emit_shard(kdir, kernel_slug="slug", protocol_path=pp,
                     freeze_path=fp, module_dir=tdir)
        raise AssertionError("tampered engine accepted")
    except E.EvalError as exc:
        assert exc.code == "engine_pin_mismatch"
    assert not (kdir / "main.py").exists()
    assert not (kdir / "kernel-metadata.json").exists()
    # missing engine module -> refuse
    mdir = tmp_path / "empty_mod"
    mdir.mkdir()
    try:
        T.emit_shard(tmp_path / "k_missingmod", kernel_slug="slug",
                     protocol_path=pp, freeze_path=fp, module_dir=mdir)
        raise AssertionError("missing engine accepted")
    except E.EvalError as exc:
        assert exc.code == "engine_pin_missing"
    # tampered feature manifest -> refuse, nothing emitted
    if Path(T.FIX1T1_MANIFEST_PATH).is_file():
        m = json.loads(Path(T.FIX1T1_MANIFEST_PATH).read_text())
        m["feature_file"]["sha256"] = "0" * 64
        bad_manifest = tmp_path / "bad_feature_manifest.json"
        bad_manifest.write_text(json.dumps(m), encoding="utf-8")
        kdir2 = tmp_path / "k_badfeat"
        try:
            T.emit_shard(kdir2, kernel_slug="slug", protocol_path=pp,
                         freeze_path=fp, feature_manifest_path=bad_manifest)
            raise AssertionError("tampered feature manifest accepted")
        except E.EvalError as exc:
            assert exc.code == "feature_pin_mismatch"
        assert not (kdir2 / "main.py").exists()
    try:
        T.check_feature_pins(tmp_path / "NOPE_manifest.json")
        raise AssertionError("missing feature manifest accepted")
    except E.EvalError as exc:
        assert exc.code == "feature_manifest_missing"
    # tampered change_record -> refuse
    cr_bad = tmp_path / "bad_change_record.json"
    cr_bad.write_text(json.dumps({
        "post_change_files": {
            "rob_engine.py": {"sha256": "0" * 64},
            "rob_grid_kernel.py": {"sha256": T.ENGINE_PINS["rob_grid_kernel.py"]},
            "test_rob_engine.py": {"sha256": T.TEST_PINS["test_rob_engine.py"]},
            "test_rob_grid_kernel.py": {
                "sha256": T.TEST_PINS["test_rob_grid_kernel.py"]},
        }}), encoding="utf-8")
    try:
        T.check_engine_pins(change_record_path=cr_bad)
        raise AssertionError("tampered change record accepted")
    except E.EvalError as exc:
        assert exc.code == "change_record_pin_mismatch"


def test_wall_cap_and_projection_refusals(tmp_path):
    # deadline = min(2400, remaining cap)
    assert T.version_wall_cap_s(0.0) == 2400.0
    assert T.version_wall_cap_s(2000.0) == 2140.0
    assert T.version_wall_cap_s(0.0, cap_s=5000.0) == 2400.0
    cfg = T.dinov2ref_shard_config(elapsed_prev_s=2000.0)
    assert cfg["wall_cap_s"] == 2140.0
    proj = T.projection_check(cfg, elapsed_prev_s=2000.0,
                              est_per_config_s=20.0,
                              est_bootstrap_s=100.0)
    assert proj["would_exceed"] is False
    assert proj["projected_total_s"] == 20.0 * 22 + 2 * 100.0
    # default honest projection: 22*70 + 2*300 = 2140 <= 4140 cap
    p_def = T.projection_check(T.dinov2ref_shard_config(), elapsed_prev_s=0.0)
    assert p_def["would_exceed"] is False
    assert p_def["projected_total_s"] == 2140.0
    assert p_def["cap_s"] == 4140.0
    # honest projection exceeding remaining cap refuses
    try:
        T.projection_check(T.dinov2ref_shard_config(), elapsed_prev_s=0.0,
                           est_per_config_s=300.0)
        raise AssertionError("projection over cap accepted")
    except E.EvalError as exc:
        assert exc.code == "projection_exceeds_cap"
        assert exc.detail["would_exceed"] is True
        assert exc.detail["projected_total_s"] == 7200.0
        assert exc.detail["remaining_cap_s"] == 4140.0
    # cap nearly used up -> projection refuses even at default estimate
    try:
        T.projection_check(T.dinov2ref_shard_config(elapsed_prev_s=3000.0),
                           elapsed_prev_s=3000.0)
        raise AssertionError("projection over remaining cap accepted")
    except E.EvalError as exc:
        assert exc.code == "projection_exceeds_cap"
    # exhausted or negative elapsed refuses
    for bad in (4140.0, 4500.0, -1.0):
        try:
            T.remaining_cap_s(bad)
            raise AssertionError("bad elapsed accepted: %s" % bad)
        except E.EvalError as exc:
            assert exc.code in ("cap_exhausted", "elapsed_prev_s_invalid")
    # negative estimate refuses
    try:
        T.projection_check(T.dinov2ref_shard_config(), est_per_config_s=-1.0)
        raise AssertionError("negative estimate accepted")
    except E.EvalError as exc:
        assert exc.code == "est_per_config_s_invalid"
    # wall cap above hard max / timeout refuses
    try:
        T.dinov2ref_shard_config(wall_cap_s=2400.5)
        raise AssertionError("wall over hard max accepted")
    except E.EvalError as exc:
        assert exc.code == "t3_wall_cap_invalid"
    try:
        T.dinov2ref_shard_config(wall_cap_s=3000.0,
                                 session_timeout_seconds=3000)
        raise AssertionError("timeout > 2700 accepted")
    except E.EvalError as exc:
        assert exc.code == "t3_session_timeout_invalid"
    # emit refuses on projection exceed and writes nothing
    pp, fp, _ = _make_protocol_and_freeze(tmp_path, matching=True)
    kdir = tmp_path / "kdir"
    try:
        T.emit_shard(kdir, kernel_slug="slug", protocol_path=pp,
                     freeze_path=fp, est_per_config_s=300.0)
        raise AssertionError("emit accepted over-cap projection")
    except E.EvalError as exc:
        assert exc.code == "projection_exceeds_cap"
    assert not (kdir / "main.py").exists()
    assert not (kdir / "kernel-metadata.json").exists()


# --------------------------------------------------------------------------- #
# Emitter, payload roundtrip, metadata, freeze gate
# --------------------------------------------------------------------------- #
def test_emit_and_dry_run_metadata_and_payload(tmp_path):
    import py_compile
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    kdir = tmp_path / "kernel"
    rec = T.emit_shard(kdir, kernel_slug="slug-t3", protocol_path=pp,
                       freeze_path=fp)
    main = kdir / "main.py"
    meta_path = kdir / "kernel-metadata.json"
    assert main.is_file() and meta_path.is_file()
    meta = json.loads(meta_path.read_text())
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is False and meta["enable_tpu"] is False
    assert meta["enable_internet"] is False
    assert meta["kernel_type"] == "script" and meta["language"] == "python"
    assert meta["session_timeout_seconds"] == 2700
    assert meta["id"] == K.USER + "/slug-t3" and meta["title"] == "slug-t3"
    assert meta["dataset_sources"] == [
        "p0author/wed4-b3-pad20-mirror",
        "p0author/p0-fix1-feat-dinov2ref"]
    assert meta["kernel_sources"] == []
    assert meta["competition_sources"] == []
    assert meta["code_file"] == "main.py"
    pins = rec["embed_pins"]
    assert rec["task"] == T.TASK_ID and pins["task"] == T.TASK_ID
    assert pins["freeze_verified"] is True and pins["synthetic"] is False
    assert pins["protocol_sha256"] == psha == pins["freeze_sha256"]
    assert rec["freeze"]["ok"] is True and rec["freeze"]["all_recorded_match"]
    assert pins["enforce_pins"] is True
    assert pins["metadata_pins"] == {"bytes": 316209,
                                     "sha256": T.METADATA_SHA256}
    assert pins["wall_cap_s"] == 2400.0
    assert pins["n_configs"] == 22 and rec["config_ids"] == \
        T.EXPECTED_CONFIG_IDS
    assert pins["grid"] == {"salts": T.SALTS, "poolings": T.POOLINGS}
    assert rec["projection"]["would_exceed"] is False
    assert rec["projection"]["projected_total_s"] == 2140.0
    assert rec["engine_pins"]["ok"] is True
    assert rec["feature_pins"]["ok"] is True
    assert rec["engine_pins"]["files"]["rob_engine.py"]["sha256"] == \
        T.ENGINE_PINS["rob_engine.py"]
    assert rec["engine_pins"]["files"]["rob_grid_kernel.py"]["sha256"] == \
        T.ENGINE_PINS["rob_grid_kernel.py"]
    rt = K.payload_roundtrip_check(rec)
    assert rt["ok"] is True
    assert rt["files"]["rob_engine.py"]["sha256"] == \
        E.sha256_file(HERE / "rob_engine.py")
    assert rt["files"]["rob_grid_kernel.py"]["sha256"] == \
        E.sha256_file(HERE / "rob_grid_kernel.py")
    assert rt["files"]["rob_grid_kernel.py"]["sha256"] == \
        "1a98836dd4452d3aff3463d5d08980a5a1a60a9e7e0014ff1e67ee393330aba2"
    text = main.read_text()
    assert T.BANNER in text and T.STAMP in text
    assert '"task": "p0-fix1-t3"' in text
    with __import__("tempfile").TemporaryDirectory() as td:
        py_compile.compile(str(main), cfile=str(Path(td) / "main.pyc"),
                           doraise=True)

    # dry_run real (gate verified) writes build_record.json
    rec_d = T.dry_run(tmp_path / "dry_real", kernel_slug="slug-t3",
                      protocol_path=pp, freeze_path=fp)
    c = rec_d["checks"]
    assert c["ok"] is True and c["compiles"] is True
    assert c["is_private"] is True and c["enable_gpu"] is False
    assert c["enable_tpu"] is False and c["enable_internet"] is False
    assert c["kernel_type"] == "script" and c["language"] == "python"
    assert c["session_timeout_le_2700"] is True
    assert c["id"] == K.USER + "/slug-t3" and c["title"] == "slug-t3"
    assert c["dataset_sources"] == [
        "p0author/wed4-b3-pad20-mirror",
        "p0author/p0-fix1-feat-dinov2ref"]
    assert c["kernel_sources"] == [] and c["competition_sources"] == []
    assert c["n_configs"] == T.EXPECTED_CONFIG_IDS
    assert c["config_ids_exact"] is True
    assert c["task"] == T.TASK_ID
    assert c["freeze_pins_ok"] is True and c["pins_exact"] is True
    assert c["payload_roundtrip"]["ok"] is True
    assert c["token_scan"]["credential_hits"] == 0
    assert c["synthetic"] is False
    assert c["banner_stamp_in_main"] is True
    assert c["engine_pins"]["ok"] is True
    assert c["feature_pins"]["ok"] is True
    br = json.loads((tmp_path / "dry_real" / "build_record.json").read_text())
    assert br["banner"] == T.BANNER and br["stamp"] == T.STAMP
    assert br["task"] == T.TASK_ID and br["protocol_banner"] == T.PROTOCOL_BANNER
    assert br["protocol_sha256"] == psha and br["freeze_sha256"] == psha
    assert br["freeze"]["ok"] is True
    # synthetic dry-run passes without FREEZE.txt
    rec_s = T.dry_run(tmp_path / "dry_synth", kernel_slug="slug-t3",
                      protocol_path=pp,
                      freeze_path=tmp_path / "NOPE.txt", synthetic=True)
    assert rec_s["checks"]["ok"] is True
    assert rec_s["synthetic"] is True
    assert rec_s["checks"]["embed_freeze_verified"] is False


def test_freeze_gate_refusals_cli_and_api(tmp_path):
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    sl = dict(kernel_slug="slug-t3", protocol_path=pp)
    target = tmp_path / "k_missing"
    try:
        T.emit_shard(target, freeze_path=tmp_path / "NOPE.txt", **sl)
        raise AssertionError("missing freeze accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_missing"
    assert not (target / "main.py").exists()
    assert not (target / "kernel-metadata.json").exists()
    fp_bad = tmp_path / "FREEZE_bad.txt"
    fp_bad.write_text("0" * 64 + "\n", encoding="utf-8")
    try:
        T.emit_shard(tmp_path / "k_bad", freeze_path=fp_bad, **sl)
        raise AssertionError("wrong freeze accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_sha256_mismatch"
    assert not (tmp_path / "k_bad" / "main.py").exists()
    fp_nosha = tmp_path / "FREEZE_nosha.txt"
    fp_nosha.write_text("no hash here\n", encoding="utf-8")
    try:
        T.emit_shard(tmp_path / "k_nosha", freeze_path=fp_nosha, **sl)
        raise AssertionError("no-sha freeze accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_no_recorded_sha256"
    fp_multi = tmp_path / "FREEZE_multi.txt"
    fp_multi.write_text(
        "sha256 " + psha + "\nsha256 " + "a" * 64 + "\n",
        encoding="utf-8")
    try:
        T.emit_shard(tmp_path / "k_multi", freeze_path=fp_multi, **sl)
        raise AssertionError("mixed freeze accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_sha256_mismatch"
    try:
        T.emit_shard(tmp_path / "k_noproto", freeze_path=fp,
                     kernel_slug="slug-t3",
                     protocol_path=tmp_path / "NO_PROTOCOL.md")
        raise AssertionError("missing protocol accepted")
    except E.EvalError as exc:
        assert exc.code == "freeze_protocol_missing"
    # synthetic emit bypasses the gate (build tests only)
    rec_s = T.emit_shard(tmp_path / "k_synth", freeze_path=tmp_path / "NOPE",
                         synthetic=True, **sl)
    assert rec_s["embed_pins"]["synthetic"] is True
    assert rec_s["embed_pins"]["freeze_verified"] is False
    assert K.payload_roundtrip_check(rec_s)["ok"] is True
    # CLI: --emit and --dry-run refuse with exit 3 and write nothing
    out_missing = tmp_path / "cli_missing"
    rc = T.main(["--emit", "--out", str(out_missing), "--kernel-slug",
                 "slug-t3", "--protocol-path", str(pp), "--freeze-path",
                 str(tmp_path / "NOPE.txt")])
    import io as _io
    from contextlib import redirect_stdout
    buf = _io.StringIO()
    with redirect_stdout(buf):
        rc_bad = T.main(["--dry-run", "--out", str(tmp_path / "cli_dry_bad"),
                         "--kernel-slug", "slug-t3", "--protocol-path",
                         str(pp), "--freeze-path", str(tmp_path / "NOPE.txt")])
    out = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert rc == 3 and rc_bad == 3
    assert out["ok"] is False and out["blocked_freeze"] is True
    assert out["code"] == "freeze_missing"
    assert not (out_missing / "kernel" / "main.py").exists()
    assert not (tmp_path / "cli_dry_bad" / "kernel" / "main.py").exists()
    buf2 = _io.StringIO()
    with redirect_stdout(buf2):
        rc_ok = T.main(["--dry-run", "--out", str(tmp_path / "cli_dry_ok"),
                        "--kernel-slug", "slug-t3", "--protocol-path",
                        str(pp), "--freeze-path", str(fp)])
    out_ok = json.loads(buf2.getvalue().strip().splitlines()[-1])
    assert rc_ok == 0 and out_ok["ok"] is True
    assert out_ok["credential_hits"] == 0 and out_ok["freeze_verified"] is True


# --------------------------------------------------------------------------- #
# Local kernel smoke: 22 configs, protocol bootstrap per pooling, score files,
# resume skip, deadline
# --------------------------------------------------------------------------- #
def test_kernel_local_smoke_22_configs_protocol_scores_and_resume(tmp_path):
    s = _synthetic_inputs(tmp_path, n_pos=10, n_neg=10, dim=3, max_iter=40,
                          n_boot=4, protocol_boot_n=12)
    rc = K.kernel_main(s["embed"], env=s["env"])
    assert rc == 0
    out_dir = s["out_dir"]
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["task"] == T.TASK_ID
    assert manifest["backbone"] == "dinov2ref"
    assert manifest["n_configs"] == 22
    assert manifest["all_complete"] is True
    assert manifest["completed"] == T.EXPECTED_CONFIG_IDS
    assert manifest["failed"] == [] and manifest["not_run_deadline"] == []
    assert manifest["n_private_scores_written"] == 22
    assert manifest["banner"] == K.BANNER and manifest["stamp"] == K.STAMP
    assert manifest["protocol_sha256"] == "1" * 64
    assert manifest["freeze_sha256"] == "1" * 64
    assert manifest["per_config_bootstrap"] is False
    assert manifest["protocol_boot_n"] == 12
    assert manifest["seed"] == E.PROTOCOL_BOOT_SEED
    assert manifest["events_sha256"] == E.sha256_file(
        out_dir / "events.jsonl")

    for cid in T.EXPECTED_CONFIG_IDS:
        p = out_dir / (cid + ".json")
        assert p.is_file(), cid
        obj = json.loads(p.read_text())
        assert obj["status"] == "OK"
        assert obj["task"] == T.TASK_ID
        assert obj["config_id"] == cid
        assert obj["backbone"] == "dinov2ref"
        assert obj["salt"] == cid.split("__")[1]
        assert obj["pooling"] == cid.split("__")[2]
        assert obj["protocol_sha256"] == "1" * 64
        assert obj["freeze_sha256"] == "1" * 64
        assert obj["features_sha256"] == s["cfg"]["file_sha256"]
        assert obj["feature_dim"] == 3
        assert obj["banner"] == K.BANNER and obj["stamp"] == K.STAMP
        assert obj["per_config_bootstrap"] is False
        assert obj["n_boot"] == 4
        assert obj["primary_delta_select"]["superseded_not_protocol_ci"] is True
        assert obj["primary_delta_select"]["ci"] is None
        assert "protocol_bootstrap" in obj["primary_delta_select"][
            "protocol_ci_source"]
        assert obj["secondary_deltas"]["delta_images"][
            "superseded_not_protocol_ci"] is True
        assert obj["secondary_deltas"]["delta_train"][
            "superseded_not_protocol_ci"] is True
        assert "protocol_bootstrap" in obj["method"]["protocol_ci"]
        mech = obj["mechanism"]
        assert mech["identity_applicable"] is True
        assert abs(mech["identity_residual"]) <= 1e-9
        assert abs(mech["identity_residual"]) <= mech["identity_tolerance"]
        assert E.assert_aggregate_only(obj) == []
        txt = json.dumps(obj)
        assert '"patient_id"' not in txt and '"score_A"' not in txt
        # label-free score file per config
        sf = out_dir / "scores" / (cid + ".csv.gz")
        assert sf.is_file(), cid
        info = E.verify_score_file(
            sf, expected_backbone="dinov2ref",
            expected_pooling=cid.split("__")[2],
            expected_salt=cid.split("__")[1])
        assert info["n_rows"] == (20 + 15 * 3)
        assert info["arm_counts"] == {"A": 20, "A_restricted": 15,
                                      "B": 15, "C": 15}
        raw = gzip.open(sf, "rt", encoding="utf-8").readline().strip()
        assert raw == "patient_id,arm,partition,pooling,backbone,score"
        assert "label" not in raw and "diagnostic" not in raw
        ent = {e["config_id"]: e for e in manifest["configs"]}[cid]
        assert ent["score_file"]["present"] is True
        assert ent["score_file"]["verified"] is True
        assert ent["score_file"]["sha256"] == info["sha256"]
        assert ent["score_file"]["n_rows"] == info["n_rows"]

    # protocol bootstrap once per pooling (10 p0-split partitions, no b3-fold)
    for pooling in T.POOLINGS:
        fname = "protocol_bootstrap__dinov2ref__%s.json" % pooling
        pf = out_dir / fname
        assert pf.is_file(), fname
        pb = json.loads(pf.read_text())
        assert pb["banner"] == K.BANNER and pb["stamp"] == K.STAMP
        assert pb["task"] == T.TASK_ID and pb["backbone"] == "dinov2ref"
        assert pb["pooling"] == pooling
        assert pb["n_draws"] == 12
        assert pb["seed"] == E.PROTOCOL_BOOT_SEED == 20261220
        assert pb["partition_salts"] == list(E.PROTOCOL_BOOT_SALTS)
        assert "b3-fold" not in pb["partition_salts"]
        assert pb["n_patients_full"] == 20
        assert pb["n_patients_restricted"] == 15
        for e in ("delta_select", "delta_images", "delta_train"):
            ent = pb["estimands"][e]
            assert ent["n_used"] + ent["n_dropped"] == 12
            assert len(ent["ci"]) == 2 and ent["ci"][0] <= ent["ci"][1]
            assert sorted(ent["per_partition_point"]) == sorted(
                E.PROTOCOL_BOOT_SALTS)
            assert abs(ent["point"] - float(np.mean(
                [ent["per_partition_point"][s]
                 for s in E.PROTOCOL_BOOT_SALTS]))) <= 1e-12
        assert pb["draw_spec"]["seed"] == 20261220
        assert pb["draw_spec"]["n_draws"] == 12
        assert E.assert_aggregate_only(pb) == []
        pinfo = manifest["protocol_bootstrap"][pooling]
        assert pinfo["status"] == "ok" and pinfo["file"] == fname
        assert pinfo["sha256"] == E.sha256_file(pf)
        assert pinfo["n_draws"] == 12 and pinfo["seed"] == 20261220
        assert pinfo["n_used"]["delta_select"] + pinfo["n_dropped"][
            "delta_select"] == 12

    events = [json.loads(line) for line in
              (out_dir / "events.jsonl").read_text().splitlines() if line]
    names = [e["event"] for e in events]
    assert names.count("config_done") == 22
    assert names.count("protocol_bootstrap_done") == 2
    assert "grid_start" in names and "grid_done" in names
    assert all(e["task"] == T.TASK_ID and e["banner"] == K.BANNER
               for e in events)
    # private scores only in the VM-private directory, never in out/
    priv = sorted(p.name for p in s["private_dir"].glob("*.npz"))
    assert priv == sorted(cid + ".npz" for cid in T.EXPECTED_CONFIG_IDS)
    assert list(out_dir.glob("*.npz")) == []

    # resume: second run skips all 22 completed configs
    bytes_before = {cid: (out_dir / (cid + ".json")).read_bytes()
                    for cid in T.EXPECTED_CONFIG_IDS}
    assert len(K.existing_completed_configs(out_dir)) == 22
    rc2 = K.kernel_main(s["embed"], env=s["env"])
    assert rc2 == 0
    for cid in T.EXPECTED_CONFIG_IDS:
        assert (out_dir / (cid + ".json")).read_bytes() == bytes_before[cid]
    m2 = json.loads((out_dir / "manifest.json").read_text())
    assert m2["configs"][0]["status"] == "SKIP_COMPLETED"
    assert m2["skipped_completed"] == T.EXPECTED_CONFIG_IDS
    assert m2["completed"] == T.EXPECTED_CONFIG_IDS
    assert m2["n_private_scores_written"] == 0
    assert m2["all_complete"] is True
    assert m2["protocol_bootstrap"]["max"]["status"] == "ok"
    ev2 = [json.loads(line) for line in
           (out_dir / "events.jsonl").read_text().splitlines() if line]
    assert sum(1 for e in ev2 if e["event"] == "config_skipped_completed") == 22

    # partial resume: drop 2 config jsons -> only those 2 recomputed
    dropped = [T.EXPECTED_CONFIG_IDS[3], T.EXPECTED_CONFIG_IDS[4]]
    for cid in dropped:
        (out_dir / (cid + ".json")).unlink()
    rc3 = K.kernel_main(s["embed"], env=s["env"])
    assert rc3 == 0
    m3 = json.loads((out_dir / "manifest.json").read_text())
    by_id = {c["config_id"]: c for c in m3["configs"]}
    assert m3["all_complete"] is True and len(m3["completed"]) == 22
    assert m3["skipped_completed"] == [cid for cid in T.EXPECTED_CONFIG_IDS
                                       if cid not in dropped]
    for cid in dropped:
        assert by_id[cid]["status"] == "OK"
        assert (out_dir / (cid + ".json")).is_file()
    assert m3["n_private_scores_written"] == 2


def test_kernel_deadline_marks_not_run(tmp_path):
    s = _synthetic_inputs(tmp_path, n_pos=10, n_neg=10, dim=3, max_iter=30,
                          n_boot=4, protocol_boot_n=4, wall_cap_s=1e-6)
    rc = K.kernel_main(s["embed"], env=s["env"])
    assert rc == 0
    manifest = json.loads((s["out_dir"] / "manifest.json").read_text())
    assert manifest["all_complete"] is False
    assert manifest["not_run_deadline"] == T.EXPECTED_CONFIG_IDS
    assert manifest["completed"] == []
    assert list(s["out_dir"].glob("dinov2ref__*.json")) == []
    assert manifest["wall_cap_s"] == 1e-6
    assert manifest["protocol_bootstrap"]["max"]["status"] == "skipped"
    assert manifest["protocol_bootstrap"]["max"]["reason"] == \
        "not_all_p0_split_configs_completed"


# --------------------------------------------------------------------------- #
# Finalize: pull allowlist, sha256 vs manifest, aggregate guard, protocol
# bootstrap, score files, reference check
# --------------------------------------------------------------------------- #
_STUB_AUROC = {
    "A": 0.8892051385841199,
    "A_restricted": 0.7797489446789603,
    "B": 0.7900244390135525,
    "C": 0.7832370584314596,
}


def _stub_arms(auroc=None):
    auroc = dict(auroc or _STUB_AUROC)
    return {a: {"auroc": float(auroc[a]), "ci": None, "n_valid_boot": 0}
            for a in E.SCORE_ARMS}


def _stub_result(cid, *, proto, freeze, auroc=None, counts=None,
                 status="OK", task=T.TASK_ID):
    salt, pooling = cid.split("__")[1], cid.split("__")[2]
    auroc_v = dict(auroc or _STUB_AUROC)
    counts = {a: dict(v) for a, v in
              (counts or T.REFERENCE_ARM_COUNTS).items()}
    d_sel = float(auroc_v["A"] - auroc_v["A_restricted"])
    d_img = float(auroc_v["A_restricted"] - auroc_v["B"])
    d_trn = float(auroc_v["B"] - auroc_v["C"])
    decomp_err = abs(float(auroc_v["A"] - auroc_v["B"]) - (d_sel + d_img))
    return {
        "banner": T.BANNER, "stamp": T.STAMP, "task": task,
        "config_id": cid, "backbone": "dinov2ref", "salt": salt,
        "pooling": pooling, "status": status,
        "protocol_sha256": proto, "freeze_sha256": freeze,
        "metadata_sha256": T.METADATA_SHA256,
        "features_sha256": T.FEATURE_SHA256,
        "feature_dim": 768, "n_boot": 2000, "per_config_bootstrap": False,
        "seed": E.PROTOCOL_BOOT_SEED, "alpha": 0.05,
        "arm_counts": counts, "arms": _stub_arms(auroc_v),
        "mechanism": {
            "identity_applicable": True,
            "identity_residual": 0.0,
            "identity_tolerance": float(E.MECHANISM_TOL),
            "auc_pos_vs_removed_neg": 0.85,
            "auc_pos_vs_retained_neg": 0.80,
            "n_positives": 643, "n_removed_negatives": 590,
            "n_retained_negatives": 140, "n_total_negatives": 730,
            "n_positives_retained": 643,
            "by_negative_diagnosis": {
                c: {"n_retained": 0, "n_removed": 0,
                    "mean_score_retained": None, "mean_score_removed": None,
                    "auc_pos_vs_retained": None, "auc_pos_vs_removed": None}
                for c in E.BENIGN_CLASSES},
        },
        "primary_delta_select": {
            "point": d_sel, "ci": None, "n_valid_boot": 0,
            "superseded_not_protocol_ci": True,
            "protocol_ci_source": (
                "protocol_bootstrap__<backbone>__<pooling>.json"),
        },
        "secondary_deltas": {
            "delta_images": {
                "point": d_img, "ci": None, "n_valid_boot": 0,
                "superseded_not_protocol_ci": True},
            "delta_train": {
                "point": d_trn, "ci": None, "n_valid_boot": 0,
                "superseded_not_protocol_ci": True},
            "decomposition": {
                "A_minus_B": float(auroc_v["A"] - auroc_v["B"]),
                "delta_select_plus_delta_images": float(d_sel + d_img),
                "abs_error": float(decomp_err), "tolerance": 1e-12,
                "within_tolerance": bool(decomp_err <= 1e-12)},
        },
        "method": {"protocol_ci": (
            "the only protocol CI is protocol_bootstrap over the 10 p0-split "
            "partitions (seed 20261220, 5000 draws); per-config bootstrap "
            "superseded")},
        "data": {"n_images": 2298, "n_patients": 1373},
    }


def _stub_pb(pooling, *, task=T.TASK_ID):
    salts = list(E.PROTOCOL_BOOT_SALTS)
    est = {}
    for j, e in enumerate(("delta_select", "delta_images", "delta_train")):
        ppp = {s: float(0.10 - 0.01 * j + 0.0001 * i)
               for i, s in enumerate(salts)}
        pt = float(np.mean([ppp[s] for s in salts]))
        est[e] = {"point": pt, "ci": [pt - 0.01, pt + 0.01],
                  "n_used": E.PROTOCOL_BOOT_N, "n_dropped": 0,
                  "per_partition_point": ppp}
    return {
        "banner": T.BANNER, "stamp": T.STAMP, "task": task,
        "backbone": "dinov2ref", "pooling": pooling,
        "estimands": est, "n_draws": E.PROTOCOL_BOOT_N,
        "seed": E.PROTOCOL_BOOT_SEED, "alpha": E.ALPHA,
        "partition_salts": salts,
        "n_patients_full": E.N_PATIENTS,
        "n_patients_restricted": E.N_BIOPSIED_PATIENTS,
        "point_definition": "mean over the 10 p0-split partitions",
        "supersedes": "per-config bootstrap superseded",
        "draw_spec": {"n_draws": E.PROTOCOL_BOOT_N,
                      "seed": E.PROTOCOL_BOOT_SEED,
                      "partitions": salts},
    }


_SCORE_CACHE = {}


def _score_gz_bytes(cid):
    """Deterministic label-free score file bytes (3,722 rows) for a config."""
    if cid in _SCORE_CACHE:
        return _SCORE_CACHE[cid]
    parts = cid.split("__")
    salt, pooling = parts[1], parts[2]
    pids_A = ["P%04d" % i for i in range(E.N_PATIENTS)]
    panel = pids_A[:E.N_BIOPSIED_PATIENTS]
    sc_A = np.linspace(0.0, 1.0, E.N_PATIENTS)
    sc_p = np.linspace(0.1, 0.9, E.N_BIOPSIED_PATIENTS)
    rows = E.build_score_rows(
        "dinov2ref", salt, pooling, pids_A, sc_A, panel, sc_p, sc_p, sc_p)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(list(E.SCORE_COLUMNS))
    for r in rows:
        w.writerow([r[0], r[1], r[2], r[3], r[4], "%.17g" % float(r[5])])
    blob = gzip.compress(buf.getvalue().encode("utf-8"), mtime=0)
    _SCORE_CACHE[cid] = blob
    return blob


def _build_pulled(root, *, proto, freeze, overrides=None):
    root = Path(root)
    out = root / "out"
    scores = out / "scores"
    scores.mkdir(parents=True, exist_ok=True)
    overrides = overrides or {}
    entries = []
    for cid in T.EXPECTED_CONFIG_IDS:
        blob = _score_gz_bytes(cid)
        sf = scores / (cid + ".csv.gz")
        sf.write_bytes(blob)
        score_sha = hashlib.sha256(blob).hexdigest()
        obj = _stub_result(
            cid, proto=proto, freeze=freeze,
            status=overrides.get(cid, {}).get("status", "OK"),
            auroc=overrides.get(cid, {}).get("auroc"),
            counts=overrides.get(cid, {}).get("counts"))
        if "extra" in overrides.get(cid, {}):
            obj.update(overrides[cid]["extra"])
        p = out / (cid + ".json")
        p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
        entries.append({
            "config_id": cid, "status": "OK",
            "salt": cid.split("__")[1], "pooling": cid.split("__")[2],
            "json_sha256": E.sha256_file(p), "elapsed_s": 1.0,
            "score_file": {
                "present": True, "verified": True, "n_rows": 3722,
                "bytes": len(blob), "sha256": score_sha,
                "arm_counts": {"A": 1373, "A_restricted": 783,
                               "B": 783, "C": 783}},
        })
    ev_lines = [
        {"event": "grid_start", "ts": "2026-12-20T00:00:00Z",
         "task": T.TASK_ID, "banner": T.BANNER, "backbone": "dinov2ref",
         "n_configs": 22},
        {"event": "grid_done", "ts": "2026-12-20T00:10:00Z",
         "task": T.TASK_ID, "banner": T.BANNER, "all_complete": True},
    ]
    ev_bytes = ("\n".join(json.dumps(e, sort_keys=True)
                          for e in ev_lines) + "\n").encode("utf-8")
    (out / "events.jsonl").write_bytes(ev_bytes)
    protocol_info = {}
    for pooling in T.POOLINGS:
        fname = "protocol_bootstrap__dinov2ref__%s.json" % pooling
        pf = out / fname
        pb = _stub_pb(pooling)
        pf.write_text(json.dumps(pb, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
        protocol_info[pooling] = {
            "status": "ok", "file": fname, "sha256": E.sha256_file(pf),
            "bytes": int(pf.stat().st_size), "n_draws": E.PROTOCOL_BOOT_N,
            "seed": E.PROTOCOL_BOOT_SEED,
            "n_used": {e: pb["estimands"][e]["n_used"]
                       for e in pb["estimands"]},
            "n_dropped": {e: pb["estimands"][e]["n_dropped"]
                          for e in pb["estimands"]},
        }
    manifest = {
        "banner": T.BANNER, "stamp": T.STAMP, "task": T.TASK_ID,
        "backbone": "dinov2ref", "n_configs": 22, "all_complete": True,
        "completed": list(T.EXPECTED_CONFIG_IDS), "skipped_completed": [],
        "not_run_deadline": [], "failed": [], "configs": entries,
        "events_file": "events.jsonl",
        "events_sha256": E.sha256_bytes(ev_bytes),
        "events_bytes": len(ev_bytes),
        "protocol_bootstrap": protocol_info,
        "protocol_boot_n": E.PROTOCOL_BOOT_N,
        "n_boot": E.N_BOOT, "per_config_bootstrap": False,
        "seed": E.PROTOCOL_BOOT_SEED, "alpha": E.ALPHA,
        "protocol_sha256": proto, "freeze_sha256": freeze,
        "wall_over_cap": False, "wall_cap_s": 2400.0,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    (root / "test-slug.log").write_text("kernel log line\n", encoding="utf-8")
    return root


def _rewrite_manifest(pulled, mutate):
    mp = Path(pulled) / "out" / "manifest.json"
    m = json.loads(mp.read_text())
    mutate(m)
    mp.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n",
                  encoding="utf-8")


def _rewrite_config(pulled, cid, mutate, *, update_manifest_sha=True):
    cp = Path(pulled) / "out" / (cid + ".json")
    obj = json.loads(cp.read_text())
    mutate(obj)
    cp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                  encoding="utf-8")
    new_sha = E.sha256_file(cp)
    if update_manifest_sha:
        def _m(m):
            for e in m["configs"]:
                if e["config_id"] == cid:
                    e["json_sha256"] = new_sha
        _rewrite_manifest(pulled, _m)


def test_finalize_pass_and_reference_check(tmp_path):
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    pulled = _build_pulled(tmp_path / "pulled", proto=psha, freeze=psha)
    verify = T.verify_pulled(pulled)
    assert verify["ok"] is True, verify["problems"]
    c = verify["checks"]
    assert c["allowlist_ok"] and c["all_22_configs_ok"]
    assert c["events_aggregate_only"] and c["manifest_aggregate_only"]
    assert c["events_sha_matches_manifest"] and c["no_extra_json"]
    assert c["all_score_files_ok"] and c["protocol_bootstrap_ok"]
    assert c["score_files_exact_set"]
    assert len(verify["files"]) == 22 + 3 + 22 + 2
    out_dir = tmp_path / "final"
    rec = T.finalize_shard(pulled, out_dir, kernel_slug="slug-t3",
                           kernel_version=7, protocol_path=pp,
                           freeze_path=fp)
    assert rec["ok"] is True, rec["problems"]
    assert rec["reference"]["ok"] is True
    assert rec["reference"]["arm_counts_exact"] is True
    assert rec["reference"]["consistency_ok"] is True
    assert rec["reference"]["mechanism_identity_ok"] is True
    assert rec["reference"]["protocol_bootstrap_ok"] is True
    assert rec["reference"]["seen_excluded_from_primary"] is True
    assert rec["reference"]["partition_label"] == T.SEEN_LABEL
    assert rec["reference"]["headline_primary"]["delta_select_point"] == \
        _stub_pb("max")["estimands"]["delta_select"]["point"]
    assert rec["reference"]["differences"] == []
    assert rec["partition_labels"]["b3-fold"] == T.SEEN_LABEL
    assert rec["finalize"]["n_configs_finalized"] == 22
    assert rec["finalize"]["kernel_slug"] == "slug-t3"
    assert rec["finalize"]["kernel_version"] == 7
    assert rec["scores_copied"]["n_files"] == 22
    assert rec["scores_copied"]["sha256_verified"] is True
    for cid in T.EXPECTED_CONFIG_IDS:
        assert (out_dir / (cid + ".json")).is_file()
        assert (out_dir / "scores" / (cid + ".csv.gz")).is_file()
    for name in ("manifest.json", "finalize_record.json",
                 "reference_check.json", "verify_record.json",
                 "protocol_bootstrap__dinov2ref__max.json",
                 "protocol_bootstrap__dinov2ref__mean.json"):
        assert (out_dir / name).is_file(), name
    prim = json.loads((out_dir / (T.PRIMARY_CONFIG_ID + ".json")).read_text())
    assert prim["kernel_slug"] == "slug-t3" and prim["kernel_version"] == 7
    assert prim["kernel"]["kernel_version"] == 7
    assert E.assert_aggregate_only(prim) == []
    assert rec["verify_record_sha256"] == E.sha256_file(
        out_dir / "verify_record.json")
    assert rec["reference_check_sha256"] == E.sha256_file(
        out_dir / "reference_check.json")
    assert rec["finalize"]["finalize_record_sha256"] == E.sha256_file(
        out_dir / "finalize_record.json")
    # CLI finalize pass
    buf = __import__("io").StringIO()
    from contextlib import redirect_stdout
    with redirect_stdout(buf):
        rc = T.main(["--finalize", "--pulled", str(pulled), "--out",
                     str(tmp_path / "final_cli"), "--kernel-slug", "slug-t3",
                     "--kernel-version", "7", "--protocol-path", str(pp),
                     "--freeze-path", str(fp)])
    out = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert rc == 0 and out["ok"] is True and out["reference_check_ok"] is True
    assert out["n_configs_finalized"] == 22 and out["scores_copied"] == 22


def test_finalize_refuses_tampered_incomplete_and_private(tmp_path):
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    kw = dict(kernel_slug="slug-t3", kernel_version=7,
              protocol_path=pp, freeze_path=fp)

    # 1) tampered config JSON -> sha mismatch vs manifest
    p1 = _build_pulled(tmp_path / "p1", proto=psha, freeze=psha)
    cp = p1 / "out" / (T.EXPECTED_CONFIG_IDS[2] + ".json")
    obj = json.loads(cp.read_text())
    obj["note"] = "tampered"
    cp.write_text(json.dumps(obj))
    v = T.verify_pulled(p1)
    assert v["ok"] is False
    assert any("sha256 mismatch vs manifest" in x for x in v["problems"])
    r = T.finalize_shard(p1, tmp_path / "o1", **kw)
    assert r["ok"] is False
    assert (tmp_path / "o1" / "verify_record.json").is_file()
    assert not (tmp_path / "o1" / (T.PRIMARY_CONFIG_ID + ".json")).exists()

    # 2) missing config JSON -> 21/22 not complete
    p2 = _build_pulled(tmp_path / "p2", proto=psha, freeze=psha)
    (p2 / "out" / (T.EXPECTED_CONFIG_IDS[0] + ".json")).unlink()
    v = T.verify_pulled(p2)
    assert v["ok"] is False
    assert any("missing config json" in x for x in v["problems"])

    # 3) status not OK (with manifest sha updated so only status fails)
    p3 = _build_pulled(tmp_path / "p3", proto=psha, freeze=psha)
    cid3 = T.EXPECTED_CONFIG_IDS[5]
    _rewrite_config(p3, cid3, lambda o: o.__setitem__("status", "FAILED"))
    v = T.verify_pulled(p3)
    assert v["ok"] is False
    assert any("status not OK" in x for x in v["problems"])

    # 4) forbidden key in a config JSON -> aggregate guard
    p4 = _build_pulled(tmp_path / "p4", proto=psha, freeze=psha)
    cid4 = T.EXPECTED_CONFIG_IDS[6]
    _rewrite_config(p4, cid4, lambda o: o.__setitem__("patient_id", "P1"))
    v = T.verify_pulled(p4)
    assert v["ok"] is False
    assert any("aggregate guard" in x for x in v["problems"])

    # 5) forbidden key in events -> aggregate guard
    p5 = _build_pulled(tmp_path / "p5", proto=psha, freeze=psha)
    evp = p5 / "out" / "events.jsonl"
    lines = evp.read_text().splitlines()
    ev = json.loads(lines[0])
    ev["img_id"] = "I1"
    lines[0] = json.dumps(ev, sort_keys=True)
    ev_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    evp.write_bytes(ev_bytes)
    _rewrite_manifest(p5, lambda m: m.update({
        "events_sha256": E.sha256_bytes(ev_bytes),
        "events_bytes": len(ev_bytes)}))
    v = T.verify_pulled(p5)
    assert v["ok"] is False
    assert any("events guard" in x for x in v["problems"])

    # 6) events sha mismatch vs manifest
    p6 = _build_pulled(tmp_path / "p6", proto=psha, freeze=psha)
    (p6 / "out" / "events.jsonl").write_text(
        (p6 / "out" / "events.jsonl").read_text() + "\n")
    v = T.verify_pulled(p6)
    assert v["ok"] is False
    assert any("events sha256 mismatch" in x for x in v["problems"])

    # 7) private scores in the pull -> allowlist refusal
    p7 = _build_pulled(tmp_path / "p7", proto=psha, freeze=psha)
    (p7 / "private_scores").mkdir()
    (p7 / "private_scores" / (T.PRIMARY_CONFIG_ID + ".npz")).write_bytes(b"PK")
    v = T.verify_pulled(p7)
    assert v["ok"] is False
    assert any("private scores forbidden" in x for x in v["problems"])
    r = T.finalize_shard(p7, tmp_path / "o7", **kw)
    assert r["ok"] is False
    assert (tmp_path / "o7" / "verify_record.json").is_file()
    try:
        K.finalize_pull(p7, tmp_path / "o7b", kernel_slug="slug-t3",
                        kernel_version=7, task_id=T.TASK_ID)
        raise AssertionError("private scores accepted")
    except E.EvalError as exc:
        assert exc.code == "pull_allowlist_violation"

    # 8) manifest entry missing one config
    p8 = _build_pulled(tmp_path / "p8", proto=psha, freeze=psha)
    _rewrite_manifest(p8, lambda m: m.__setitem__(
        "configs", [e for e in m["configs"]
                    if e["config_id"] != T.EXPECTED_CONFIG_IDS[7]]))
    v = T.verify_pulled(p8)
    assert v["ok"] is False
    assert v["checks"]["manifest_entries_count"] is False
    assert any("manifest entry bad" in x for x in v["problems"])

    # 9) extra unexpected JSON in out/
    p9 = _build_pulled(tmp_path / "p9", proto=psha, freeze=psha)
    (p9 / "out" / "extra.json").write_text(json.dumps({"ok": True}))
    v = T.verify_pulled(p9)
    assert v["ok"] is False
    assert any("unexpected json" in x for x in v["problems"])

    # 10) wall_over_cap true -> refused
    p10 = _build_pulled(tmp_path / "p10", proto=psha, freeze=psha)
    _rewrite_manifest(p10, lambda m: m.__setitem__("wall_over_cap", True))
    v = T.verify_pulled(p10)
    assert v["ok"] is False
    assert any("wall_not_over_cap" in x for x in v["problems"])

    # 11) tampered / missing / corrupt score file
    p11 = _build_pulled(tmp_path / "p11", proto=psha, freeze=psha)
    sf = p11 / "out" / "scores" / (T.EXPECTED_CONFIG_IDS[1] + ".csv.gz")
    txt11 = gzip.open(sf, "rt", encoding="utf-8").read()
    lines11 = txt11.splitlines()
    parts11 = lines11[1].split(",")
    parts11[-1] = "0.123456789"
    lines11[1] = ",".join(parts11)
    sf.write_bytes(gzip.compress(
        ("\n".join(lines11) + "\n").encode("utf-8"), mtime=0))
    v = T.verify_pulled(p11)
    assert v["ok"] is False
    assert any("score sha mismatch" in x for x in v["problems"])
    p12 = _build_pulled(tmp_path / "p12", proto=psha, freeze=psha)
    (p12 / "out" / "scores" / (T.EXPECTED_CONFIG_IDS[2] + ".csv.gz")).unlink()
    v = T.verify_pulled(p12)
    assert v["ok"] is False
    assert any("missing score file" in x for x in v["problems"])
    p12b = _build_pulled(tmp_path / "p12b", proto=psha, freeze=psha)
    (p12b / "out" / "scores" / (
        T.EXPECTED_CONFIG_IDS[2] + ".csv.gz")).write_bytes(b"not a gzip file\n")
    v = T.verify_pulled(p12b)
    assert v["ok"] is False
    assert any("score verify failed" in x for x in v["problems"])

    # 12) score file with a forbidden label column -> refuses
    p13 = _build_pulled(tmp_path / "p13", proto=psha, freeze=psha)
    sf13 = p13 / "out" / "scores" / (T.EXPECTED_CONFIG_IDS[3] + ".csv.gz")
    txt13 = gzip.open(sf13, "rt", encoding="utf-8").read()
    lines13 = txt13.splitlines()
    lines13[0] = lines13[0] + ",label"
    new13 = gzip.compress(
        ("\n".join(lines13) + "\n").encode("utf-8"), mtime=0)
    sf13.write_bytes(new13)
    v = T.verify_pulled(p13)
    assert v["ok"] is False
    assert any("score verify failed" in x for x in v["problems"])

    # 13) protocol bootstrap: missing file, wrong seed, b3-fold included,
    #     forbidden key, point != mean(per_partition)
    p14 = _build_pulled(tmp_path / "p14", proto=psha, freeze=psha)
    (p14 / "out" / "protocol_bootstrap__dinov2ref__max.json").unlink()
    v = T.verify_pulled(p14)
    assert v["ok"] is False
    assert any("missing protocol_bootstrap" in x for x in v["problems"])

    p15 = _build_pulled(tmp_path / "p15", proto=psha, freeze=psha)
    pbf = p15 / "out" / "protocol_bootstrap__dinov2ref__max.json"
    pb = json.loads(pbf.read_text())
    pb["seed"] = 0
    pbf.write_text(json.dumps(pb, indent=2, sort_keys=True) + "\n")
    v = T.verify_pulled(p15)
    assert v["ok"] is False
    assert any("seed" in x for x in v["problems"])

    p16 = _build_pulled(tmp_path / "p16", proto=psha, freeze=psha)
    pbf = p16 / "out" / "protocol_bootstrap__dinov2ref__max.json"
    pb = json.loads(pbf.read_text())
    pb["partition_salts"] = ["b3-fold"] + list(
        pb["partition_salts"][1:])
    pbf.write_text(json.dumps(pb, indent=2, sort_keys=True) + "\n")
    _rewrite_manifest(p16, lambda m: m["protocol_bootstrap"]["max"].update(
        {"sha256": E.sha256_file(pbf)}))
    v = T.verify_pulled(p16)
    assert v["ok"] is False
    assert any("partition_salts" in x for x in v["problems"])

    p17 = _build_pulled(tmp_path / "p17", proto=psha, freeze=psha)
    pbf = p17 / "out" / "protocol_bootstrap__dinov2ref__max.json"
    pb = json.loads(pbf.read_text())
    pb["estimands"]["delta_select"]["point"] += 0.01
    pbf.write_text(json.dumps(pb, indent=2, sort_keys=True) + "\n")
    _rewrite_manifest(p17, lambda m: m["protocol_bootstrap"]["max"].update(
        {"sha256": E.sha256_file(pbf)}))
    v = T.verify_pulled(p17)
    assert v["ok"] is False
    assert any("point != mean" in x for x in v["problems"])

    p18 = _build_pulled(tmp_path / "p18", proto=psha, freeze=psha)
    pbf = p18 / "out" / "protocol_bootstrap__dinov2ref__max.json"
    pb = json.loads(pbf.read_text())
    pb["patient_id"] = "P1"
    pbf.write_text(json.dumps(pb, indent=2, sort_keys=True) + "\n")
    _rewrite_manifest(p18, lambda m: m["protocol_bootstrap"]["max"].update(
        {"sha256": E.sha256_file(pbf)}))
    v = T.verify_pulled(p18)
    assert v["ok"] is False
    assert any("aggregate guard" in x for x in v["problems"])

    # 14) protocol bootstrap sha mismatch vs manifest
    p19 = _build_pulled(tmp_path / "p19", proto=psha, freeze=psha)
    _rewrite_manifest(p19, lambda m: m["protocol_bootstrap"]["mean"].update(
        {"sha256": "0" * 64}))
    v = T.verify_pulled(p19)
    assert v["ok"] is False
    assert any("sha256 mismatch vs manifest" in x for x in v["problems"])

    # 15) mechanism identity residual too large -> refuses
    p20 = _build_pulled(tmp_path / "p20", proto=psha, freeze=psha)
    cid20 = T.EXPECTED_CONFIG_IDS[8]

    def _bad_mech(o):
        o["mechanism"]["identity_residual"] = 1e-6

    _rewrite_config(p20, cid20, _bad_mech)
    v = T.verify_pulled(p20)
    assert v["ok"] is False
    assert any("mechanism" in x for x in v["problems"])


def test_reference_check_failures_are_recorded(tmp_path):
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    kw = dict(kernel_slug="slug-t3", kernel_version=7,
              protocol_path=pp, freeze_path=fp)

    # arm-count mismatch -> recorded, not hidden
    bad_counts = {a: dict(v) for a, v in T.REFERENCE_ARM_COUNTS.items()}
    bad_counts["A_restricted"]["n_images"] = 1477
    p1 = _build_pulled(tmp_path / "p1", proto=psha, freeze=psha)
    _rewrite_config(p1, T.PRIMARY_CONFIG_ID,
                    lambda o: o.__setitem__("arm_counts", bad_counts))
    r = T.finalize_shard(p1, tmp_path / "o1", **kw)
    assert r["ok"] is False
    assert r["reference"]["arm_counts_exact"] is False
    assert r["reference"]["arm_counts"]["A_restricted"]["n_images"] == {
        "observed": 1477, "expected": 1478, "ok": False}
    assert "arm_counts.A_restricted.n_images" in \
        r["reference"]["differences"]

    # inconsistent delta point (A - A_restricted != delta_select) -> refused
    # at verify; and reference_check flags consistency directly.
    p2 = _build_pulled(tmp_path / "p2", proto=psha, freeze=psha)

    def _bad_primary(o):
        o["primary_delta_select"]["point"] += 0.01

    _rewrite_config(p2, T.PRIMARY_CONFIG_ID, _bad_primary)
    v2 = T.verify_pulled(p2)
    assert v2["ok"] is False
    assert any("consistency" in x for x in v2["problems"])
    bad_obj = _stub_result(T.PRIMARY_CONFIG_ID, proto=psha, freeze=psha)
    bad_obj["primary_delta_select"]["point"] += 0.01
    ref_bad = T.reference_check(
        bad_obj, protocol_sha256_now=psha,
        protocol_bootstrap_obj=_stub_pb("max"))
    assert ref_bad["ok"] is False
    assert ref_bad["consistency_ok"] is False
    r2 = T.finalize_shard(p2, tmp_path / "o2", **kw)
    assert r2["ok"] is False
    assert r2["reference"] is None

    # mechanism residual > 1e-9 in primary -> refused
    p3 = _build_pulled(tmp_path / "p3", proto=psha, freeze=psha)
    _rewrite_config(p3, T.PRIMARY_CONFIG_ID,
                    lambda o: o["mechanism"].__setitem__(
                        "identity_residual", 1e-6))
    v3 = T.verify_pulled(p3)
    assert v3["ok"] is False
    assert any("mechanism" in x for x in v3["problems"])
    bad_mech_obj = _stub_result(T.PRIMARY_CONFIG_ID, proto=psha, freeze=psha)
    bad_mech_obj["mechanism"]["identity_residual"] = 1e-6
    ref_mech = T.reference_check(
        bad_mech_obj, protocol_sha256_now=psha,
        protocol_bootstrap_obj=_stub_pb("max"))
    assert ref_mech["ok"] is False
    assert ref_mech["mechanism_identity_ok"] is False
    r3 = T.finalize_shard(p3, tmp_path / "o3", **kw)
    assert r3["ok"] is False
    assert r3["reference"] is None

    # protocol pin mismatch (config says a different protocol sha)
    p4 = _build_pulled(tmp_path / "p4", proto="c" * 64, freeze="c" * 64)
    r4 = T.finalize_shard(p4, tmp_path / "o4", **kw)
    assert r4["ok"] is False
    assert "protocol_sha256_matches_now" in r4["reference"]["differences"]

    # missing/failed freeze gate at finalize time -> not ok
    p5 = _build_pulled(tmp_path / "p5", proto=psha, freeze=psha)
    r5 = T.finalize_shard(p5, tmp_path / "o5", kernel_slug="slug-t3",
                          kernel_version=7, protocol_path=pp,
                          freeze_path=tmp_path / "NOPE.txt")
    assert r5["ok"] is False
    assert any("freeze_now" in p for p in r5["problems"])

    # missing protocol bootstrap object -> reference fails
    p6 = _build_pulled(tmp_path / "p6", proto=psha, freeze=psha)
    r6 = T.finalize_shard(p6, tmp_path / "o6", **kw)
    assert r6["ok"] is True
    ref_bad = T.reference_check(
        json.loads((tmp_path / "o6" / (
            T.PRIMARY_CONFIG_ID + ".json")).read_text()),
        protocol_sha256_now=psha, protocol_bootstrap_obj=None)
    assert ref_bad["ok"] is False
    assert ref_bad["protocol_bootstrap_checks"]["present"] is False
    assert any(d.startswith("protocol_bootstrap.")
               for d in ref_bad["differences"])

    # CLI finalize failure returns rc 1
    p7 = _build_pulled(tmp_path / "p7", proto=psha, freeze=psha)
    _rewrite_config(p7, T.PRIMARY_CONFIG_ID, _bad_primary)
    buf = __import__("io").StringIO()
    from contextlib import redirect_stdout
    with redirect_stdout(buf):
        rc = T.main(["--finalize", "--pulled", str(p7), "--out",
                     str(tmp_path / "o7"), "--kernel-slug", "slug-t3",
                     "--kernel-version", "7", "--protocol-path", str(pp),
                     "--freeze-path", str(fp)])
    out = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert rc == 1 and out["ok"] is False
    assert out["reference_check_ok"] is False


# --------------------------------------------------------------------------- #
# Token scan, banner/stamp, banned imports
# --------------------------------------------------------------------------- #
def test_token_scan_patterns_and_zero_over_touched_files(tmp_path):
    clean = ('KAGGLE_API_TOKEN="$(cat ../kaggle.token)"\nsha ' + "a" * 64
             + "\n" + "0" * 64)
    scan_clean = K.token_shape_scan_texts({"x": clean})
    assert scan_clean["credential_hits"] == 0
    assert scan_clean["token_files_opened"] is False
    bad = {
        "a": "hf" + "_" + "A" * 24,
        "b": "KGAT" + "_" + "abcdef123456",
        "c": "sk" + "-" + "A" * 20,
        "d": "ghp" + "_" + "b" * 20,
        "e": "KAGGLE" + "_API_TOKEN" + "=" + '"mysecretvalue123"',
        "f": "0123456789abcdef" * 2 + "01234567",
    }
    scan_bad = K.token_shape_scan_texts(bad)
    assert scan_bad["credential_hits"] >= 6
    pats = {h["pattern"] for h in scan_bad["hits"]}
    assert {"hf_prefix", "kgat_prefix", "sk_prefix", "ghp_prefix",
            "token_assignment_literal_only", "hex40"} <= pats
    pp, fp, _ = _make_protocol_and_freeze(tmp_path, matching=True)
    rec = T.emit_shard(tmp_path / "kern", kernel_slug="slug", protocol_path=pp,
                       freeze_path=fp, synthetic=True)
    scan = T.token_scan([
        HERE / "f1_t3_grid_dinov2ref.py", HERE / "rob_engine.py",
        HERE / "rob_grid_kernel.py", Path(rec["dir"])])
    assert scan["credential_hits"] == 0
    assert scan["files_scanned"] >= 4
    assert scan["token_files_opened"] is False
    assert scan["banner"] == T.BANNER and scan["stamp"] == T.STAMP
    assert scan["protocol_banner"] == T.PROTOCOL_BANNER
    assert scan["task"] == T.TASK_ID
    out_scan = tmp_path / "token_scan.json"
    buf = __import__("io").StringIO()
    from contextlib import redirect_stdout
    with redirect_stdout(buf):
        rc = T.main(["--token-scan", "--paths",
                     str(HERE / "f1_t3_grid_dinov2ref.py"),
                     str(HERE / "rob_engine.py"),
                     str(HERE / "rob_grid_kernel.py"),
                     "--out", str(out_scan)])
    assert rc == 0
    doc = json.loads(out_scan.read_text())
    assert doc["credential_hits"] == 0
    assert doc["task"] == T.TASK_ID and doc["banner"] == T.BANNER
    assert doc["stamp"] == T.STAMP


def test_banner_stamp_and_no_banned_imports(tmp_path):
    banned = ["cx10" + "_b3_pooling", "cx11" + "_biopsy_arms",
              "b3" + "_eval", "import" + "lib"]
    t3_text = Path(__file__).resolve().parent.joinpath(
        "f1_t3_grid_dinov2ref.py").read_text()
    assert T.BANNER in t3_text and T.STAMP in t3_text
    assert T.PROTOCOL_BANNER in t3_text
    pp, fp, _ = _make_protocol_and_freeze(tmp_path, matching=True)
    rec = T.emit_shard(tmp_path / "kern", kernel_slug="slug", protocol_path=pp,
                       freeze_path=fp, synthetic=True)
    main_text = (Path(rec["dir"]) / "main.py").read_text()
    assert T.BANNER in main_text and T.STAMP in main_text
    for text in (t3_text, main_text):
        for name in banned:
            assert name not in text, "banned token found: %s" % name
    meta = json.loads((Path(rec["dir"]) / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == [
        "p0author/wed4-b3-pad20-mirror",
        "p0author/p0-fix1-feat-dinov2ref"]
    assert meta["kernel_sources"] == []
    assert meta["is_private"] is True and meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False and meta["enable_internet"] is False
    # README/NOTES of the shard carry the seen label in artefacts
    assert T.SEEN_LABEL == "SEEN, excluded from primary"


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
