#!/usr/bin/env python3
"""test_t5_grid_dinov2.py -- synthetic-fixture tests for the DINOv2 grid shard.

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
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rob_engine as E  # noqa: E402
import rob_grid_kernel as K  # noqa: E402
import t5_grid_dinov2 as T  # noqa: E402


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _make_protocol_and_freeze(tmp_path, matching=True):
    pp = tmp_path / "PROTOCOL.md"
    pp.write_text("# protocol v-test\nfrozen text for t5\n", encoding="utf-8")
    psha = E.sha256_file(pp)
    fp = tmp_path / "FREEZE.txt"
    if matching:
        fp.write_text("frozen_utc 2026-12-20\nsha256 " + psha + "\n",
                      encoding="utf-8")
    return pp, fp, psha


def _synthetic_inputs(tmp_path, *, n_pos=8, n_neg=8, dim=3, seed=0,
                      signal=0.25, salts=None, poolings=None,
                      max_iter=40, n_boot=8, wall_cap_s=300.0,
                      name="dinov2"):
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
    np.savez(npz_path, embed=arr, n_done=np.array(n_images))
    cfg = {
        "name": name,
        "dim": dim,
        "feature_key": "embed",
        "feature_file_glob": ["p0-rob-feat-test/embed.npz"],
        "dataset_sources": [K.MIRROR_DATASET_REF],
        "kernel_sources": [],
        "expected_shape": [n_images, dim],
        "n_done_key": None,
        "file_sha256": E.sha256_file(npz_path),
        "file_bytes": int(npz_path.stat().st_size),
        "session_timeout_seconds": 600,
        "wall_cap_s": float(wall_cap_s),
        "n_boot": int(n_boot),
        "seed": 0,
        "alpha": 0.05,
        "salts": list(salts if salts is not None else T.SALTS),
        "poolings": list(poolings if poolings is not None else T.POOLINGS),
        "max_iter": int(max_iter),
    }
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
        "n_images": n_images, "rows": rows,
    }


# --------------------------------------------------------------------------- #
# Backbone config, pins, 22-config enumeration, config id schema, cap guard
# --------------------------------------------------------------------------- #
def test_shard_config_pins_and_22_config_ids():
    cfg = T.dinov2_shard_config()
    assert cfg["name"] == "dinov2" and cfg["dim"] == 768
    assert cfg["feature_key"] == "clean_embed"
    assert cfg["file_bytes"] == 13274198
    assert cfg["file_sha256"] == T.FEATURE_SHA256
    assert cfg["n_done_key"] == "n_done"
    assert cfg["expected_shape"] == [2298, 768]
    assert cfg["dataset_sources"] == ["p0author/wed4-b3-pad20-mirror"]
    assert cfg["kernel_sources"] == ["p0author/wed4-b3-eval"]
    assert cfg["feature_file_glob"] == [
        "wed4-b3-eval/features_checkpoint.npz",
        "*/features_checkpoint.npz",
        "*/*/features_checkpoint.npz"]
    assert cfg["session_timeout_seconds"] <= 2700
    assert cfg["wall_cap_s"] == 2160.0
    assert cfg["max_iter"] == 500 and cfg["gtol"] == 1e-6
    assert cfg["ftol"] == 1e-12
    assert cfg["n_boot"] == 2000 and cfg["seed"] == 0 and cfg["alpha"] == 0.05
    assert cfg["salts"] == list(E.SALTS) and cfg["poolings"] == ["max", "mean"]

    wave = K.enumerate_grid_configs(cfg)
    ids = [c["config_id"] for c in wave]
    assert len(ids) == 22 and len(set(ids)) == 22
    assert ids == T.EXPECTED_CONFIG_IDS
    assert ids[0] == "dinov2__b3-fold__max"
    assert ids[1] == "dinov2__b3-fold__mean"
    assert ids[2] == "dinov2__p0-split-01__max"
    assert ids[-1] == "dinov2__p0-split-10__mean"
    assert T.PRIMARY_CONFIG_ID == "dinov2__b3-fold__max"
    for cid in ids:
        assert T.CONFIG_ID_RE.match(cid), cid
    for c in wave:
        assert T.CONFIG_ID_RE.match(c["config_id"])
        assert c["config_id"] == "%s__%s__%s" % (
            c["backbone"], c["salt"], c["pooling"])
    # config id schema rejects malformed ids
    for bad in ("dinov2__p0-split-11__max", "dinov2__p0-split-00__max",
                "dinov2__b3-fold__median", "clip__b3-fold__max",
                "dinov2__b3-fold"):
        assert not T.CONFIG_ID_RE.match(bad), bad

    # reference constants agree with the t7 reference file if present
    t7 = Path(T.REFERENCE_T7_PATH)
    if t7.is_file():
        ref = json.loads(t7.read_text(encoding="utf-8"))
        for arm, want in T.REFERENCE_AUROC.items():
            assert abs(float(ref["arms"][arm]["auroc"]) - want) <= 1e-12
        for arm, want in T.REFERENCE_ARM_COUNTS.items():
            assert ref["arm_counts"][arm] == want


def test_wall_cap_and_projection_refusals(tmp_path):
    # deadline = min(2400, remaining cap)
    assert T.version_wall_cap_s(0.0) == 2160.0
    assert T.version_wall_cap_s(1000.0) == 1160.0
    assert T.version_wall_cap_s(0.0, cap_s=5000.0) == 2400.0
    cfg = T.dinov2_shard_config(elapsed_prev_s=1600.0)
    assert cfg["wall_cap_s"] == 560.0
    proj = T.projection_check(cfg, elapsed_prev_s=1600.0,
                              est_per_config_s=20.0)
    assert proj["would_exceed"] is False
    # honest projection exceeding remaining cap refuses
    try:
        T.projection_check(T.dinov2_shard_config(), elapsed_prev_s=0.0,
                           est_per_config_s=100.0)
        raise AssertionError("projection over cap accepted")
    except E.EvalError as exc:
        assert exc.code == "projection_exceeds_cap"
        assert exc.detail["would_exceed"] is True
        assert exc.detail["projected_total_s"] == 2200.0
        assert exc.detail["remaining_cap_s"] == 2160.0
    # exhausted or negative elapsed refuses
    for bad in (2160.0, 2500.0, -1.0):
        try:
            T.remaining_cap_s(bad)
            raise AssertionError("bad elapsed accepted: %s" % bad)
        except E.EvalError as exc:
            assert exc.code in ("cap_exhausted", "elapsed_prev_s_invalid")
    # wall cap above hard max / timeout refuses
    try:
        T.dinov2_shard_config(wall_cap_s=2400.5)
        raise AssertionError("wall over hard max accepted")
    except E.EvalError as exc:
        assert exc.code == "t5_wall_cap_invalid"
    try:
        T.dinov2_shard_config(wall_cap_s=3000.0,
                              session_timeout_seconds=3000)
        raise AssertionError("timeout > 2700 accepted")
    except E.EvalError as exc:
        assert exc.code == "t5_session_timeout_invalid"
    # emit refuses on projection exceed and writes nothing
    pp, fp, _ = _make_protocol_and_freeze(tmp_path, matching=True)
    kdir = tmp_path / "kdir"
    try:
        T.emit_shard(kdir, kernel_slug="slug", protocol_path=pp,
                     freeze_path=fp, est_per_config_s=200.0)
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
    rec = T.emit_shard(kdir, kernel_slug="slug-t5", protocol_path=pp,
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
    assert meta["id"] == K.USER + "/slug-t5" and meta["title"] == "slug-t5"
    assert meta["dataset_sources"] == ["p0author/wed4-b3-pad20-mirror"]
    assert meta["kernel_sources"] == ["p0author/wed4-b3-eval"]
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
    assert pins["wall_cap_s"] == 2160.0
    assert pins["n_configs"] == 22 and rec["config_ids"] == \
        T.EXPECTED_CONFIG_IDS
    assert pins["grid"] == {"salts": T.SALTS, "poolings": T.POOLINGS}
    assert rec["projection"]["would_exceed"] is False
    assert rec["projection"]["projected_total_s"] == 1540.0
    rt = K.payload_roundtrip_check(rec)
    assert rt["ok"] is True
    assert rt["files"]["rob_engine.py"]["sha256"] == \
        E.sha256_file(HERE / "rob_engine.py")
    assert rt["files"]["rob_grid_kernel.py"]["sha256"] == \
        E.sha256_file(HERE / "rob_grid_kernel.py")
    assert rt["files"]["rob_grid_kernel.py"]["sha256"] == \
        "f700f36188850e98926353481077bebde24cb19a87ef9e941a09d4354d37ce95"
    text = main.read_text()
    assert T.BANNER in text and T.STAMP in text
    assert '"task": "p0-rob-t5"' in text
    with __import__("tempfile").TemporaryDirectory() as td:
        py_compile.compile(str(main), cfile=str(Path(td) / "main.pyc"),
                           doraise=True)
    # shared t4 module files were not modified
    assert E.sha256_file(HERE / "rob_engine.py") == \
        "d942fe8e5d82c18d5a2e582fd887c41d7914181fb8f34a766e979361f5c57d90"
    t4_build = Path("runs/paper0/rob-t4/build_record.json")
    if t4_build.is_file():
        b = json.loads(t4_build.read_text())
        assert b["kernel"]["payload_pins"]["rob_engine.py"]["sha256"] == \
            "d942fe8e5d82c18d5a2e582fd887c41d7914181fb8f34a766e979361f5c57d90"
        assert b["kernel"]["payload_pins"]["rob_grid_kernel.py"]["sha256"] == \
            "f700f36188850e98926353481077bebde24cb19a87ef9e941a09d4354d37ce95"

    # dry_run real (gate verified) writes build_record.json
    rec_d = T.dry_run(tmp_path / "dry_real", kernel_slug="slug-t5",
                      protocol_path=pp, freeze_path=fp)
    c = rec_d["checks"]
    assert c["ok"] is True and c["compiles"] is True
    assert c["is_private"] is True and c["enable_gpu"] is False
    assert c["enable_tpu"] is False and c["enable_internet"] is False
    assert c["kernel_type"] == "script" and c["language"] == "python"
    assert c["session_timeout_le_2700"] is True
    assert c["id"] == K.USER + "/slug-t5" and c["title"] == "slug-t5"
    assert c["dataset_sources"] == ["p0author/wed4-b3-pad20-mirror"]
    assert c["kernel_sources"] == ["p0author/wed4-b3-eval"]
    assert c["competition_sources"] == []
    assert c["n_configs"] == T.EXPECTED_CONFIG_IDS
    assert c["config_ids_exact"] is True
    assert c["task"] == T.TASK_ID
    assert c["freeze_pins_ok"] is True and c["pins_exact"] is True
    assert c["payload_roundtrip"]["ok"] is True
    assert c["token_scan"]["credential_hits"] == 0
    assert c["synthetic"] is False
    assert c["banner_stamp_in_main"] is True
    br = json.loads((tmp_path / "dry_real" / "build_record.json").read_text())
    assert br["banner"] == T.BANNER and br["stamp"] == T.STAMP
    assert br["task"] == T.TASK_ID
    assert br["protocol_sha256"] == psha and br["freeze_sha256"] == psha
    assert br["freeze"]["ok"] is True
    # synthetic dry-run passes without FREEZE.txt
    rec_s = T.dry_run(tmp_path / "dry_synth", kernel_slug="slug-t5",
                      protocol_path=pp,
                      freeze_path=tmp_path / "NOPE.txt", synthetic=True)
    assert rec_s["checks"]["ok"] is True
    assert rec_s["synthetic"] is True
    assert rec_s["checks"]["embed_freeze_verified"] is False


def test_freeze_gate_refusals_cli_and_api(tmp_path):
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    sl = dict(kernel_slug="slug-t5", protocol_path=pp)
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
                     kernel_slug="slug-t5",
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
                 "slug-t5", "--protocol-path", str(pp), "--freeze-path",
                 str(tmp_path / "NOPE.txt")])
    import io as _io
    from contextlib import redirect_stdout
    buf = _io.StringIO()
    with redirect_stdout(buf):
        rc_bad = T.main(["--dry-run", "--out", str(tmp_path / "cli_dry_bad"),
                         "--kernel-slug", "slug-t5", "--protocol-path",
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
                        "--kernel-slug", "slug-t5", "--protocol-path",
                        str(pp), "--freeze-path", str(fp)])
    out_ok = json.loads(buf2.getvalue().strip().splitlines()[-1])
    assert rc_ok == 0 and out_ok["ok"] is True
    assert out_ok["credential_hits"] == 0 and out_ok["freeze_verified"] is True


# --------------------------------------------------------------------------- #
# Local kernel smoke: 22 configs from the embedded t5 payload, private
# scores, resume skip, deadline
# --------------------------------------------------------------------------- #
def test_kernel_local_smoke_22_configs_and_resume(tmp_path):
    s = _synthetic_inputs(tmp_path, n_pos=8, n_neg=8, dim=3, max_iter=40,
                          n_boot=8)
    rc = K.kernel_main(s["embed"], env=s["env"])
    assert rc == 0
    out_dir = s["out_dir"]
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["task"] == T.TASK_ID
    assert manifest["backbone"] == "dinov2"
    assert manifest["n_configs"] == 22
    assert manifest["all_complete"] is True
    assert manifest["completed"] == T.EXPECTED_CONFIG_IDS
    assert manifest["failed"] == [] and manifest["not_run_deadline"] == []
    assert manifest["n_private_scores_written"] == 22
    assert manifest["banner"] == K.BANNER and manifest["stamp"] == K.STAMP
    assert manifest["protocol_sha256"] == "1" * 64
    assert manifest["freeze_sha256"] == "1" * 64
    for cid in T.EXPECTED_CONFIG_IDS:
        p = out_dir / (cid + ".json")
        assert p.is_file(), cid
        obj = json.loads(p.read_text())
        assert obj["status"] == "OK"
        assert obj["task"] == T.TASK_ID
        assert obj["config_id"] == cid
        assert obj["backbone"] == "dinov2"
        assert obj["salt"] == cid.split("__")[1]
        assert obj["pooling"] == cid.split("__")[2]
        assert obj["protocol_sha256"] == "1" * 64
        assert obj["freeze_sha256"] == "1" * 64
        assert obj["features_sha256"] == s["cfg"]["file_sha256"]
        assert obj["feature_dim"] == 3
        assert obj["banner"] == K.BANNER and obj["stamp"] == K.STAMP
        assert E.assert_aggregate_only(obj) == []
        txt = json.dumps(obj)
        assert '"patient_id"' not in txt and '"score_A"' not in txt
    events = [json.loads(line) for line in
              (out_dir / "events.jsonl").read_text().splitlines() if line]
    names = [e["event"] for e in events]
    assert names.count("config_done") == 22
    assert "grid_start" in names and "grid_done" in names
    assert all(e["task"] == T.TASK_ID and e["banner"] == K.BANNER
               for e in events)
    assert manifest["events_sha256"] == E.sha256_file(
        out_dir / "events.jsonl")
    # private scores only in the VM-private directory, never in out/
    priv = sorted(p.name for p in s["private_dir"].glob("*.npz"))
    assert priv == sorted(cid + ".npz" for cid in T.EXPECTED_CONFIG_IDS)
    assert list(out_dir.glob("*.npz")) == []
    with np.load(s["private_dir"] / (T.PRIMARY_CONFIG_ID + ".npz"),
                 allow_pickle=False) as z:
        for k in ("patient_id", "label", "score_A", "panel_patient_id",
                  "panel_label", "score_A_restricted", "score_B", "score_C",
                  "pins"):
            assert k in z.files, k
        pins = json.loads(str(z["pins"]))
    assert pins["config_id"] == T.PRIMARY_CONFIG_ID
    assert pins["backbone"] == "dinov2"
    assert pins["salt"] == "b3-fold" and pins["pooling"] == "max"
    assert (out_dir / "manifest.json").read_text().count("json_sha256") >= 22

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
    ev2 = [json.loads(line) for line in
           (out_dir / "events.jsonl").read_text().splitlines() if line]
    assert sum(1 for e in ev2 if e["event"] == "config_skipped_completed") == 22
    assert sum(1 for e in ev2 if e["event"] == "config_start") == 22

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
    s = _synthetic_inputs(tmp_path, n_pos=8, n_neg=8, dim=3, max_iter=30,
                          n_boot=4, wall_cap_s=1e-6)
    rc = K.kernel_main(s["embed"], env=s["env"])
    assert rc == 0
    manifest = json.loads((s["out_dir"] / "manifest.json").read_text())
    assert manifest["all_complete"] is False
    assert manifest["not_run_deadline"] == T.EXPECTED_CONFIG_IDS
    assert manifest["completed"] == []
    assert list(s["out_dir"].glob("dinov2__*.json")) == []
    assert manifest["wall_cap_s"] == 1e-6


# --------------------------------------------------------------------------- #
# Finalize: pull allowlist, sha256 vs manifest, aggregate guard, reference
# --------------------------------------------------------------------------- #
def _stub_arms(auroc=None, counts=None):
    auroc = dict(auroc or T.REFERENCE_AUROC)
    counts = {a: dict(v) for a, v in (counts or T.REFERENCE_ARM_COUNTS).items()}
    arms = {a: {"auroc": float(auroc[a]), "ci": [0.0, 1.0],
                "n_valid_boot": 10}
            for a in ("A", "B", "C", "A_restricted")}
    return arms, counts


def _stub_result(cid, *, proto, freeze, auroc=None, counts=None,
                 status="OK", task=T.TASK_ID):
    salt, pooling = cid.split("__")[1], cid.split("__")[2]
    arms, counts = _stub_arms(auroc, counts)
    return {
        "banner": T.BANNER, "stamp": T.STAMP, "task": task,
        "config_id": cid, "backbone": "dinov2", "salt": salt,
        "pooling": pooling, "status": status,
        "protocol_sha256": proto, "freeze_sha256": freeze,
        "metadata_sha256": T.METADATA_SHA256,
        "features_sha256": T.FEATURE_SHA256,
        "feature_dim": 768, "n_boot": 2000, "seed": 0, "alpha": 0.05,
        "arm_counts": counts, "arms": arms,
        "primary_delta_select": {"point": 0.1, "ci": [0.05, 0.15],
                                 "n_valid_boot": 2000},
    }


def _build_pulled(root, *, proto, freeze, overrides=None):
    root = Path(root)
    out = root / "out"
    out.mkdir(parents=True, exist_ok=True)
    overrides = overrides or {}
    entries = []
    for cid in T.EXPECTED_CONFIG_IDS:
        obj = _stub_result(cid, proto=proto, freeze=freeze,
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
        })
    ev_lines = [
        {"event": "grid_start", "ts": "2026-12-20T00:00:00Z",
         "task": T.TASK_ID, "banner": T.BANNER, "backbone": "dinov2",
         "n_configs": 22},
        {"event": "grid_done", "ts": "2026-12-20T00:10:00Z",
         "task": T.TASK_ID, "banner": T.BANNER, "all_complete": True},
    ]
    ev_bytes = ("\n".join(json.dumps(e, sort_keys=True)
                          for e in ev_lines) + "\n").encode("utf-8")
    (out / "events.jsonl").write_bytes(ev_bytes)
    manifest = {
        "banner": T.BANNER, "stamp": T.STAMP, "task": T.TASK_ID,
        "backbone": "dinov2", "n_configs": 22, "all_complete": True,
        "completed": list(T.EXPECTED_CONFIG_IDS), "skipped_completed": [],
        "not_run_deadline": [], "failed": [], "configs": entries,
        "events_file": "events.jsonl",
        "events_sha256": E.sha256_bytes(ev_bytes),
        "events_bytes": len(ev_bytes),
        "wall_over_cap": False, "wall_cap_s": 2160.0,
        "n_boot": 2000, "seed": 0, "alpha": 0.05,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    (root / "kernel.log").write_text("kernel log line\n", encoding="utf-8")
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
    assert len(verify["files"]) == 22 + 3
    out_dir = tmp_path / "final"
    rec = T.finalize_shard(pulled, out_dir, kernel_slug="slug-t5",
                           kernel_version=5, protocol_path=pp,
                           freeze_path=fp)
    assert rec["ok"] is True, rec["problems"]
    assert rec["reference"]["ok"] is True
    assert rec["reference"]["arm_counts_exact"] is True
    assert rec["reference"]["auroc_within_tolerance"] is True
    assert rec["reference"]["differences"] == []
    assert rec["finalize"]["n_configs_finalized"] == 22
    assert rec["finalize"]["kernel_slug"] == "slug-t5"
    assert rec["finalize"]["kernel_version"] == 5
    prim = json.loads((out_dir / (T.PRIMARY_CONFIG_ID + ".json")).read_text())
    assert prim["kernel_slug"] == "slug-t5" and prim["kernel_version"] == 5
    assert prim["kernel"]["kernel_version"] == 5
    assert E.assert_aggregate_only(prim) == []
    for cid in T.EXPECTED_CONFIG_IDS:
        assert (out_dir / (cid + ".json")).is_file()
    for name in ("manifest.json", "finalize_record.json",
                 "reference_check.json", "verify_record.json"):
        assert (out_dir / name).is_file(), name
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
                     str(tmp_path / "final_cli"), "--kernel-slug", "slug-t5",
                     "--kernel-version", "5", "--protocol-path", str(pp),
                     "--freeze-path", str(fp)])
    out = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert rc == 0 and out["ok"] is True and out["reference_check_ok"] is True
    assert out["n_configs_finalized"] == 22


def test_finalize_refuses_tampered_incomplete_and_private(tmp_path):
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    kw = dict(kernel_slug="slug-t5", kernel_version=5,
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
        K.finalize_pull(p7, tmp_path / "o7b", kernel_slug="slug-t5",
                        kernel_version=5, task_id=T.TASK_ID)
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


def test_reference_check_failures_are_recorded(tmp_path):
    pp, fp, psha = _make_protocol_and_freeze(tmp_path, matching=True)
    kw = dict(kernel_slug="slug-t5", kernel_version=5,
              protocol_path=pp, freeze_path=fp)

    # wrong primary AUROC (off by 0.01 > 0.001 tolerance)
    p1 = _build_pulled(tmp_path / "p1", proto=psha, freeze=psha)
    bad_auroc = dict(T.REFERENCE_AUROC)
    bad_auroc["A"] = T.REFERENCE_AUROC["A"] + 0.01
    _rewrite_config(p1, T.PRIMARY_CONFIG_ID,
                    lambda o: o.__setitem__("arms", _stub_arms(bad_auroc)[0]))
    r = T.finalize_shard(p1, tmp_path / "o1", **kw)
    assert r["ok"] is False
    ref = r["reference"]
    assert ref["ok"] is False and ref["auroc_within_tolerance"] is False
    assert ref["auroc"]["A"]["ok"] is False
    assert abs(ref["auroc"]["A"]["abs_diff"] - 0.01) < 1e-9
    assert any(d.startswith("auroc.A") for d in ref["differences"])
    saved = json.loads((tmp_path / "o1" / "reference_check.json").read_text())
    assert saved["ok"] is False
    assert abs(saved["auroc"]["A"]["abs_diff"] - 0.01) < 1e-9
    buf = __import__("io").StringIO()
    from contextlib import redirect_stdout
    with redirect_stdout(buf):
        rc = T.main(["--finalize", "--pulled", str(p1), "--out",
                     str(tmp_path / "o1b"), "--kernel-slug", "slug-t5",
                     "--kernel-version", "5", "--protocol-path", str(pp),
                     "--freeze-path", str(fp)])
    out = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert rc == 1 and out["ok"] is False and out["reference_check_ok"] is False

    # tolerance: inside passes, outside fails
    edge = dict(T.REFERENCE_AUROC)
    edge["B"] = T.REFERENCE_AUROC["B"] + 0.0009
    assert T.reference_check(
        _stub_result(T.PRIMARY_CONFIG_ID, proto=psha, freeze=psha,
                     auroc=edge), protocol_sha256_now=psha)["ok"] is True
    edge2 = dict(T.REFERENCE_AUROC)
    edge2["B"] = T.REFERENCE_AUROC["B"] + 0.002
    assert T.reference_check(
        _stub_result(T.PRIMARY_CONFIG_ID, proto=psha, freeze=psha,
                     auroc=edge2), protocol_sha256_now=psha)["ok"] is False

    # wrong arm counts -> recorded as differences
    bad_counts = {a: dict(v) for a, v in T.REFERENCE_ARM_COUNTS.items()}
    bad_counts["A_restricted"]["n_images"] = 1477
    p2 = _build_pulled(tmp_path / "p2", proto=psha, freeze=psha)
    _rewrite_config(p2, T.PRIMARY_CONFIG_ID,
                    lambda o: o.__setitem__(
                        "arm_counts", _stub_arms(counts=bad_counts)[1]))
    r2 = T.finalize_shard(p2, tmp_path / "o2", **kw)
    assert r2["ok"] is False
    assert r2["reference"]["arm_counts_exact"] is False
    assert r2["reference"]["arm_counts"]["A_restricted"]["n_images"] == {
        "observed": 1477, "expected": 1478, "ok": False}
    assert "arm_counts.A_restricted.n_images" in \
        r2["reference"]["differences"]

    # protocol pin mismatch (config says a different protocol sha)
    p3 = _build_pulled(tmp_path / "p3", proto="c" * 64, freeze="c" * 64)
    r3 = T.finalize_shard(p3, tmp_path / "o3", **kw)
    assert r3["ok"] is False
    assert "protocol_sha256_matches_now" in r3["reference"]["differences"]

    # missing/failed freeze gate at finalize time -> not ok
    p4 = _build_pulled(tmp_path / "p4", proto=psha, freeze=psha)
    r4 = T.finalize_shard(p4, tmp_path / "o4", kernel_slug="slug-t5",
                          kernel_version=5, protocol_path=pp,
                          freeze_path=tmp_path / "NOPE.txt")
    assert r4["ok"] is False
    assert any("freeze_now" in p for p in r4["problems"])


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
        HERE / "t5_grid_dinov2.py", HERE / "rob_engine.py",
        HERE / "rob_grid_kernel.py", Path(rec["dir"])])
    assert scan["credential_hits"] == 0
    assert scan["files_scanned"] >= 4
    assert scan["token_files_opened"] is False
    assert scan["banner"] == T.BANNER and scan["stamp"] == T.STAMP
    assert scan["task"] == T.TASK_ID
    out_scan = tmp_path / "token_scan.json"
    buf = __import__("io").StringIO()
    from contextlib import redirect_stdout
    with redirect_stdout(buf):
        rc = T.main(["--token-scan", "--paths",
                     str(HERE / "t5_grid_dinov2.py"),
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
    t5_text = Path(__file__).resolve().parent.joinpath(
        "t5_grid_dinov2.py").read_text()
    assert T.BANNER in t5_text and T.STAMP in t5_text
    pp, fp, _ = _make_protocol_and_freeze(tmp_path, matching=True)
    rec = T.emit_shard(tmp_path / "kern", kernel_slug="slug", protocol_path=pp,
                       freeze_path=fp, synthetic=True)
    main_text = (Path(rec["dir"]) / "main.py").read_text()
    assert T.BANNER in main_text and T.STAMP in main_text
    for text in (t5_text, main_text):
        for name in banned:
            assert name not in text, "banned token found: %s" % name
    # emitted kernel metadata pins the ticket's data/kernel sources
    meta = json.loads((Path(rec["dir"]) / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == ["p0author/wed4-b3-pad20-mirror"]
    assert meta["kernel_sources"] == ["p0author/wed4-b3-eval"]
    assert meta["is_private"] is True and meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False and meta["enable_internet"] is False


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
